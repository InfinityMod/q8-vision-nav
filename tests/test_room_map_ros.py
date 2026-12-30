"""Which unseen place comes next, and where the live map sits in the stored room."""

import threading
from collections import deque
from types import SimpleNamespace

import torch  # noqa: F401  before cv2
import cv2
import numpy as np
import pytest

pytest.importorskip("rclpy")
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseArray
from rclpy.time import Time
from scipy.spatial.transform import Rotation

from localization.room_fix_ros import RoomFixStream
from localization.room_map_tracking import LocalXFeatBridge, RoomPoseBridge

from localization.room_map import Opening, RoomMap, _K, _points
from localization.memor_alignment import apply_sim3_pose, fit_rigid_with_scale, umeyama_sim3
from localization.room_map_ros import (
    Discovery,
    LiveBridge,
    LiveObstacleMap,
    RoomMapRos,
    SeededMemorUpdater,
    live_depth_points,
    live_in_room,
    voxel_downsample,
)
from localization.map_frames import camera_pose_from_matrix
from tests.test_room_map import BOARD_WALL, DIVIDER, FLOOR, camera, mapped, see

A, B = Opening((3.0, 0.0), 1.0), Opening((0.0, 3.0), 0.5)


class Hall:
    """Free everywhere but x > 5, from where nothing can be reached."""

    def __init__(self):
        self.sees = []

    def looked_into(self, camera):
        return self.sees

    def route(self, start, goal):
        return None if start[0] > 5 else np.array([start, goal])

    def discover(self, start, seen=()):
        left = [o for o in (A, B) if o not in seen]
        return None if start[0] > 5 or not left else (left[0], self.route(start, np.array([*left[0].spot, 1.0])))


def test_it_keeps_its_choice_until_the_camera_has_looked_into_it() -> None:
    plan = Discovery(Hall())
    plan.at(pose(0, (0, 0, 1)))
    assert plan.next is A
    plan.at(pose(0, (5.5, 0, 1)))  # too close to something for a moment
    assert plan.next is A and plan.way is None
    plan.at(pose(0, (3, 0, 1)))  # there, but looking elsewhere
    assert plan.next is A and plan.way[0][0] == 3.0
    plan.room.sees = [A]
    plan.at(pose(0, (2, 0, 1)))
    assert plan.next is B
    plan.room.sees = [A, B]
    plan.at(pose(0, (2, 0, 1)))
    assert plan.next is None and plan.way is None and len(plan.seen) == 2


def pose(turn, move) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = Rotation.from_euler("z", turn, degrees=True).as_matrix(), move
    return out


def test_the_live_map_puts_the_drone_at_its_place_and_does_not_jump() -> None:
    in_room, in_live = pose(90, (1, 2, 1)), pose(-20, (30, 5, 0))
    first = live_in_room(in_room, in_live, None)
    assert first @ in_live == pytest.approx(in_room)
    off = pose(100, (1.2, 2, 1))  # one place 20 cm and 10 degrees off
    then = live_in_room(off, in_live, first) @ in_live
    assert np.linalg.norm(then[:3, 3] - in_room[:3, 3]) == pytest.approx(0.06, abs=0.001)
    for _ in range(20):
        first = live_in_room(off, in_live, first)
    assert first @ in_live == pytest.approx(off, abs=0.01)


def test_the_live_map_is_drawn_where_the_drone_steers_by_it() -> None:
    """Without a transform: the way over the odometry left the drawn map up to 0.2 m beside the one used for steering."""
    in_room = np.array([[1, 0, 0, 0.5], [0, 0, 1, -1.5], [0, -1, 0, 1.0], [0, 0, 0, 1]], float)  # optical axes
    in_live = np.eye(4)
    in_live[:3, 3] = 0.2, 0.0, 0.4
    bridge = LiveBridge()
    bridge.observe_live(10.0, 1, in_live)
    bridge.anchor(10.0, in_room)
    node = SimpleNamespace(_lock=threading.Lock(), _bridge=bridge, _live=None)
    RoomMapRos._attach(node, in_room, None)
    drawn = camera_pose_from_matrix(0, in_live)  # as live_memor_ros puts it into the live map
    assert (node._live @ [*drawn.position, 1])[:3] == pytest.approx(in_room[:3, 3])
    ahead = Rotation.from_quat(drawn.orientation).apply([1, 0, 0])
    assert node._live[:3, :3] @ ahead == pytest.approx(in_room[:3, 2])


def test_one_bad_match_at_the_end_does_not_move_the_live_map() -> None:
    bridge, in_live = LiveBridge(), np.eye(4)
    right = np.array([[1, 0, 0, 0.5], [0, 0, 1, -1.5], [0, -1, 0, 1.0], [0, 0, 0, 1]], float)
    for i in range(21):
        bridge.observe_live(10 + 0.1 * i, 1, in_live)
        place = right.copy()
        if i == 20:  # while it turns away
            place[:3, 3] += 0.2, 0.0, 0.1
        bridge.anchor(10 + 0.1 * i, place)
    assert np.linalg.norm((bridge.align @ in_live - right)[:3, 3]) < 0.02


def test_anchor_resets_after_expired_dropout() -> None:
    bridge, in_live = LiveBridge(), np.eye(4)
    first = np.array([[1, 0, 0, 0.5], [0, 0, 1, -1.5], [0, -1, 0, 1.0], [0, 0, 0, 1]], float)
    for i in range(21):
        bridge.observe_live(10 + 0.1 * i, 1, in_live)
        bridge.anchor(10 + 0.1 * i, first)
    moved = first.copy()
    moved[:3, 3] += 0.3, 0.0, 0.0
    later = 10 + 2.0 + bridge.BRIDGE_MAX_AGE_S + 0.5
    bridge.observe_live(later, 1, in_live)
    bridge.anchor(later, moved)
    assert np.linalg.norm((bridge.align @ in_live - moved)[:3, 3]) < 0.01


def test_local_xfeat_bridge_tracks_unmapped_viewpoint_with_depth_and_expires_cleanly() -> None:
    things = [FLOOR, BOARD_WALL, DIVIDER]
    small = _K * [[0.5], [0.5], [1.0]]
    # Viewpoints that see true 3D room depth (floor + divider edge + back board wall), not a single close flat plane.
    p0 = camera(-1.1, -2.5, 1.0, 26, 15)
    p1 = camera(-0.85, -2.4, 1.0, 20, 15)
    room = mapped(things, [p0, p1])
    bridge = LocalXFeatBridge()

    for t, pl in ((100.0, p0), (100.4, p1)):
        pic = see(pl, things)[0]
        depth = see(pl, things, small, None, (320, 180))[1]
        px, feat = room.describe(pic)
        bridge.anchor(t, px, feat, depth, pl, dev=room._xfeat.dev)

    assert bridge.fresh(100.5)
    # Track a shifted & turned viewpoint not in the anchor set.
    q_pose = camera(-0.65, -2.25, 1.02, 14, 16)
    q_pic = see(q_pose, things)[0]
    q_depth = see(q_pose, things, small, None, (320, 180))[1]
    q_px, q_feat = room.describe(q_pic)
    tracked = bridge.track(100.8, q_px, q_feat, q_depth, dev=room._xfeat.dev)
    assert tracked is not None
    assert np.linalg.norm(tracked[:3, 3] - q_pose[:3, 3]) < 0.08
    assert np.degrees(np.arccos(np.clip(tracked[:3, 2] @ q_pose[:3, 2], -1.0, 1.0))) < 2.5

    # After MAX_AGE_S without a stored-room anchor, the local bridge must expire.
    assert not bridge.fresh(100.4 + bridge.MAX_AGE_S + 0.5)
    assert bridge.track(100.4 + bridge.MAX_AGE_S + 0.5, q_px, q_feat, q_depth, dev=room._xfeat.dev) is None


def test_live_obstacle_map_projects_moge_depth_into_360_clearance_grid() -> None:
    places = [
        camera(x, -2.5, 1.0, h, dip)
        for x in (-0.8, 0.0, 0.8)
        for h in (-25, 0, 25)
        for dip in (0, 20)
    ]
    room = mapped([FLOOR, BOARD_WALL], places)
    probe = np.array([0.0, -0.85, 1.0])
    stored_clr, _ = room.clearance_and_push(probe)
    assert stored_clr >= 0.70

    # Render a live MoGe-2 depth map seeing a newly-placed divider right beside probe at x=+0.38.
    new_box = (
        np.full((1500, 2000, 3), 128, np.uint8),
        (0.38, -1.15, 1.35),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.7, 0.85),
    )
    small = _K * [[0.5], [0.5], [1.0]]
    view_pose = camera(-0.55, -0.85, 1.0, 90, 0)  # looking +X toward the new obstacle
    depth_m = see(view_pose, [FLOOR, BOARD_WALL, new_box], small, None, (320, 180))[1]

    obs = LiveObstacleMap()
    assert obs.update_depth(depth_m, view_pose, stamp_s=100.0)
    clr, push = obs.clearance_and_push(room, probe, now_s=101.0)
    assert 0.25 <= clr <= 0.50
    assert push[0] < -0.7  # pushes left (-X), away from the new obstacle at x=+0.38


def test_live_depth_points_projects_moge_wall_directly_in_stored_room_without_offset() -> None:
    small = _K * [[0.5], [0.5], [1.0]]
    view = camera(0.0, -1.5, 1.0, 0, 0)  # looking straight at BOARD_WALL at y = 0.0
    bgr = see(view, [FLOOR, BOARD_WALL])[0]
    depth = see(view, [FLOOR, BOARD_WALL], small, None, (320, 180))[1]
    pts, cols = live_depth_points(bgr, depth, view)
    assert len(pts) == len(cols) > 50
    # BOARD_WALL lies at y = 0.0 in stored_room: projected live wall must have zero offset.
    wall_pts = pts[pts[:, 2] > 0.35]
    assert len(wall_pts) > 30
    assert float(np.median(np.abs(wall_pts[:, 1]))) < 0.02


def test_umeyama_sim3_recovers_exact_scale_rotation_and_translation() -> None:
    rng = np.random.default_rng(17)
    dst_poses = [
        camera(x, y, z, h, 14)
        for x, y, z, h in (
            (-0.8, -2.0, 0.9, 15),
            (0.0, -1.5, 1.0, 0),
            (0.7, -1.8, 1.1, -25),
            (0.4, -0.8, 0.95, 60),
            (-0.5, -1.1, 1.05, -75),
            (0.1, -2.4, 1.2, 130),
        )
    ]
    true_scale = 2.65
    true_R = Rotation.from_euler("xyz", (11.0, -14.0, 47.0), degrees=True).as_matrix()
    true_t = np.array([1.2, -0.7, 0.4])
    # Invert Sim(3) to synthesize source Memor poses + tiny 5 mm noise.
    src_poses = []
    for p in dst_poses:
        s = np.eye(4)
        s[:3, :3] = true_R.T @ p[:3, :3]
        s[:3, 3] = (true_R.T @ (p[:3, 3] - true_t)) / true_scale + rng.normal(0.0, 0.002, 3)
        src_poses.append(s)
    fit = umeyama_sim3(src_poses, dst_poses)
    assert fit is not None
    scale, rigid, residual = fit
    assert scale == pytest.approx(true_scale, rel=0.02)
    assert residual < 0.02
    for sp, dp in zip(src_poses, dst_poses):
        aligned = apply_sim3_pose(scale, rigid, sp)
        assert np.linalg.norm(aligned[:3, 3] - dp[:3, 3]) < 0.02
        assert np.degrees(np.arccos(np.clip(aligned[:3, 2] @ dp[:3, 2], -1.0, 1.0))) < 1.5
    # Verify fixed-scale rigid fit (used when anchor depth scale locks metric scale).
    rf = fit_rigid_with_scale(src_poses, dst_poses, true_scale)
    assert rf is not None and rf[1] < 0.015


def test_voxel_downsample_collapses_overlapping_sheets_into_single_surface() -> None:
    xs = np.linspace(-0.5, 0.5, 40)
    zs = np.linspace(0.5, 1.5, 40)
    gx, gz = np.meshgrid(xs, zs)
    base = np.column_stack([gx.ravel(), np.zeros(gx.size), gz.ravel()]).astype(np.float32)
    pts = np.vstack([base, base + [0.0, 0.008, 0.0], base + [0.0, 0.015, 0.0]])
    cols = np.vstack(
        [
            np.full((len(base), 3), 50, np.uint8),
            np.full((len(base), 3), 120, np.uint8),
            np.full((len(base), 3), 240, np.uint8),
        ]
    )
    out_pts, out_cols = voxel_downsample(pts, cols, voxel_m=0.05)
    assert len(out_pts) < len(base)  # deduplicated to 5 cm grid
    assert float(out_cols[:, 0].mean()) > 200  # newest sheet wins each voxel


def _small_room() -> RoomMap:
    base = [camera(x, -2.0, 1.0, 0, 10) for x in (-0.6, 0.0, 0.6, 0.2, -0.3, 0.4)]
    return mapped([FLOOR, BOARD_WALL], base)


def _decoded_room(room: RoomMap, scale: float = 1.0) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
    # Simulate the worker's lower-resolution, unscaled frame with one disconnected outlier.
    decoded = []
    for i, pose in enumerate(room.places):
        raw = pose.copy()
        raw[:3, 3] /= scale
        if i == 5:
            raw[0, 3] += 1.1
        decoded.append((i, float(i), room.depths[i] / scale, raw))
    return decoded


def _check_board_wall(room: RoomMap) -> None:
    points = np.concatenate([_points(d, p, step=2) for d, p in zip(room.depths, room.places)])
    wall = points[(points[:, 2] > 0.5) & (points[:, 2] < 1.3) & (np.abs(points[:, 0]) < 0.7) & (points[:, 1] > -0.4)]
    assert len(wall) > 200
    lo, med, hi = np.percentile(wall[:, 1], [10, 50, 90])
    assert abs(med) < 0.025 and hi - lo < 0.03


def test_latent_extension_preserves_base_and_adds_landmarks_without_a_second_wall() -> None:
    room = _small_room()
    room.find(room.pictures[0])
    room.space()
    old = room.pictures, room.depths, room.places
    updater = SeededMemorUpdater(room, threading.Lock())
    poses = [camera(-0.7, -2.3, 1.0, 18, 12), camera(0.4, -2.35, 1.0, -14, 12)]
    live = mapped([FLOOR, BOARD_WALL, DIVIDER], poses)
    decoded = _decoded_room(room, 2.4)
    decoded += [(6 + i, t + 10, d, p) for i, t, d, p in _decoded_room(live, 2.4)]
    batch = [(10.0 + i, pic, None) for i, pic in enumerate(live.pictures)]
    assert updater.apply_latent_extension(decoded, batch) == 2
    for original, expanded in zip(old, (room.pictures, room.depths, room.places)):
        np.testing.assert_array_equal(expanded[:6], original)
    np.testing.assert_allclose(room.places[6:], poses, atol=1e-5)
    _check_board_wall(room)
    found = room.find(see(poses[0], [FLOOR, BOARD_WALL, DIVIDER])[0])
    assert found is not None and np.linalg.norm(found.matrix[:3, 3] - poses[0][:3, 3]) < 0.08
    assert room.clearance_and_push(np.array([0.0, -1.6, 1.0]))[0] < 0.55


def test_rejected_batch_cannot_shift_next_image_to_an_earlier_pose() -> None:
    room = _small_room()
    updater = SeededMemorUpdater(room, threading.Lock())
    decoded = _decoded_room(room)
    pic = room.pictures[0]
    invalid = (6, 10.0, room.depths[0], np.eye(4))
    bad = [(i, st, d, np.eye(4)) for i, st, d, _ in decoded] + [invalid]
    assert updater.apply_latent_extension(bad, [(10.0, pic, None)]) == 0
    assert len(room.pictures) == 6
    next_pose = camera(-1.0, -2.0, 1.0, 10, 12)
    valid = (7, 11.0, room.depths[1][::2, ::2], next_pose)
    assert updater.apply_latent_extension(decoded + [invalid, valid], [(11.0, pic, None)]) == 1
    np.testing.assert_allclose(room.places[-1], next_pose, atol=1e-6)
    assert room.depths[-1].shape == (180, 320)
    with pytest.raises(ValueError, match="ordered indices"):
        updater.apply_latent_extension(decoded, [(12.0, pic, None)])


def test_quiet_batches_bound_backlog_and_stop_at_worker_capacity() -> None:
    room = _small_room()
    updater = SeededMemorUpdater(room, threading.Lock())
    updater.MAX_LIVE_VIEWS = 3
    updater._ready = True
    assert not updater.consider(room.pictures[0], 0.0, room.places[0], 40)
    for i in range(6):
        assert updater.consider(room.pictures[i], 3.0 * i, None, 0)
    batch = updater._take_batch(10.0)
    assert [st for st, _, _ in batch] == [0.0, 3.0, 6.0]
    decoded = _decoded_room(room) + [(6 + i, st, room.depths[i], room.places[i]) for i, (st, _, _) in enumerate(batch)]
    assert updater.apply_latent_extension(decoded, batch) == 3
    assert not updater.consider(room.pictures[0], 20.0, None, 0)
    assert len(room.places) == 9


def test_a_dim_room_grows_the_map_with_its_sharp_pictures_only() -> None:
    # In a test flight with a fixed sharpness limit the map got 3 new views in 100 s.
    room = _small_room()
    updater = SeededMemorUpdater(room, threading.Lock())
    updater._ready = True
    dim = [(picture * 0.12 + 30).astype(np.uint8) for picture in room.pictures[:3]]
    assert updater.consider(dim[0], 0.0, None, 0)
    assert updater.consider(dim[1], 3.0, None, 0)
    assert not updater.consider(cv2.GaussianBlur(dim[2], (0, 0), 3), 6.0, None, 0)
    assert updater.consider(dim[2], 6.2, None, 0)


class FakeFixPublisher:
    """Deliver the real wire representation to a controller without starting DDS."""

    def __init__(self) -> None:
        self.stream = RoomFixStream()

    def publish(self, message: PoseArray) -> None:
        """Forward a pose or loss report, e.g. publisher.publish(fix)."""
        stamp = message.header.stamp
        self.stream.receive(message, stamp.sec + stamp.nanosec * 1e-9 + 0.01)


class ReplayRoomNode(RoomMapRos):
    """Run the matching path with recorded pictures and no live mapper or depth."""

    def __init__(self, room: RoomMap) -> None:
        self.bridge = CvBridge()
        self._lock = threading.Lock()
        self._plan = Discovery(room)
        self._bridge = LiveBridge()
        self._gaps = RoomPoseBridge()
        self._live_obstacles = LiveObstacleMap()
        self._memor_updater = self._latest_live_cloud = None
        self._recent_solved = deque()
        self._last_fix_t = self._last_plan_t = 0.0
        self._last_plan_xyz = None
        self._publish_live_cloud, self._bg_memor_enabled = True, False
        self.fix_pub = FakeFixPublisher()


def test_room_loss_and_recovery_use_real_camera_motion_without_depth() -> None:
    scene = [FLOOR, BOARD_WALL, DIVIDER]
    poses = [camera(x, -2.5, 1, 25, 15) for x in (-1.12, -1.08, -1.15)]
    node = ReplayRoomNode(mapped(scene, poses))
    msg = node.bridge.cv2_to_imgmsg(see(poses[0], scene)[0], encoding="bgr8")
    for t in (10.0, 10.1):
        msg.header.stamp = Time(seconds=t).to_msg()
        node._match(msg, allow_global=True)
    stream = node.fix_pub.stream
    assert stream.latest is not None and stream.latest.source == "memor"
    msg.header.stamp = Time(seconds=10.2).to_msg()
    node._track_gap(msg, 10.2, see(poses[1], scene)[0], (None, float("inf")))
    assert stream.latest is not None and stream.latest.source == "live" and stream.latest.pose_ok
    np.testing.assert_allclose(stream.latest.position, poses[1][:3, 3], atol=0.025)
    assert len(node._recent_solved) == 1 and not node._gaps.local.anchored
    msg.header.stamp = Time(seconds=10.3).to_msg()
    node._track_gap(msg, 10.3, np.zeros((360, 640, 3), np.uint8), (None, float("inf")))
    assert stream.latest is None


def test_local_match_takes_priority_over_flow_and_stale_losses_are_ignored() -> None:
    local = camera(-1.12, -2.5, 1, 25, 15)
    flow = camera(-1.08, -2.5, 1, 25, 15)
    scene = [BOARD_WALL, FLOOR]
    node = ReplayRoomNode(mapped(scene, [local, flow]))
    msg = node.bridge.cv2_to_imgmsg(see(local, scene)[0], encoding="bgr8")
    msg.header.stamp = Time(seconds=2).to_msg()
    node._gap_fix(msg, 2.0, local, flow)
    fix = node.fix_pub.stream.latest
    assert fix is not None and fix.source == "live"
    np.testing.assert_allclose(fix.position, local[:3, 3])
    msg.header.stamp = Time(seconds=1).to_msg()
    node._gap_fix(msg, 1.0, None, None)
    assert node._last_fix_t == 2.0


def test_stamped_tracking_depth_reaches_local_xfeat_in_metres() -> None:
    from localization.room_map_ros import receive_tracking_depth

    things = [FLOOR, BOARD_WALL, DIVIDER]
    poses = [camera(-1.1, -2.5, 1, 26, 15), camera(-0.85, -2.4, 1, 20, 15)]
    room = mapped(things, poses)
    node = ReplayRoomNode(room)
    for t, image, depth in zip((1.0, 1.4), room.pictures, room.depths, strict=True):
        msg = node.bridge.cv2_to_imgmsg(np.rint(depth * 1000).astype(np.uint16), encoding="16UC1")
        msg.header.stamp = Time(seconds=t).to_msg()
        receive_tracking_depth(node, node.bridge, node._gaps, msg)
        candidate, _ = node._gaps.depth_near(t + 0.05)
        np.testing.assert_allclose(candidate, depth, atol=0.0006)
        node._gaps.anchor(room, t, image, room.find(image), candidate)
    unseen = camera(-0.65, -2.25, 1.02, 14, 16)
    local, _, _ = node._gaps.recover(room, 1.8, see(unseen, things)[0], None)
    assert local is not None
    np.testing.assert_allclose(local[:3, 3], unseen[:3, 3], atol=0.08)

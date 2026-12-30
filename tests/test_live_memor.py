"""Unit, IPC, XFeat tracking, and launcher tests for --live-memor streaming mapping."""

from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("rclpy")
pytest.importorskip("mlx")
from localization.live_memor_ros import LiveMemorClient, LiveMemorPlanner, LiveMemorTracker
from localization.live_memor_worker import read_packet, write_packet
from localization.room_map import _K, RoomMap, _floor
from tests.test_room_map import BOARD_WALL, DIVIDER, FLOOR, camera, see

ROOT = Path(__file__).resolve().parents[1]


def test_binary_packet_framing_roundtrip_and_eof() -> None:
    buf = io.BytesIO()
    write_packet(buf, {"type": "ready", "max_views": 32})
    write_packet(buf, {"type": "blob", "n": 4}, b"\x01\x02\x03\x04")
    buf.seek(0)
    assert read_packet(buf) == ({"type": "ready", "max_views": 32}, b"")
    assert read_packet(buf) == ({"type": "blob", "n": 4}, b"\x01\x02\x03\x04")
    assert read_packet(buf) is None


def test_live_memor_client_and_serve_ipc_roundtrip(tmp_path: Path) -> None:
    fake_worker = tmp_path / "fake_worker.py"
    fake_worker.write_text(
        f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import numpy as np
from localization.live_memor_worker import serve

class FakeSession:
    _max_views = 8
    def __init__(self):
        self.pictures = []
        self._first = None
        self.closed = False
    def add(self, bgr, stamp):
        print("noisy library log that must not corrupt stdout")
        if self._first is None and not self.pictures:
            self._first = (stamp, bgr.copy())
            return []
        if self._first is not None:
            st0, _ = self._first
            self._first = None
            d0 = np.full((6, 8), 1.5, np.float32)
            d1 = np.full((6, 8), 2.25, np.float32)
            p0 = np.eye(4, dtype=np.float64)
            p1 = np.eye(4, dtype=np.float64); p1[0, 3] = 0.5
            self.pictures.extend([0, 1])
            return [(0, st0, d0, p0), (1, stamp, d1, p1)]
        idx = len(self.pictures)
        self.pictures.append(idx)
        d = np.full((6, 8), 3.0, np.float32)
        p = np.eye(4, dtype=np.float64); p[1, 3] = -0.75
        return [(idx, stamp, d, p)]
    def seed(self, bgrs, stamps):
        out = []
        for i, st in enumerate(stamps):
            self.pictures.append(i)
            d = np.full((6, 8), 1.2 + i, np.float32) if i < 2 else np.empty((0, 0), np.float32)
            p = np.eye(4, dtype=np.float64); p[0, 3] = 0.25 * i
            out.append((i, st, d, p))
        return out
    def save_room(self, rooms_dir):
        return "room_test.npz"
    def close(self):
        self.closed = True

serve(FakeSession(), sys.stdin.buffer, sys.stdout.buffer)
"""
    )
    client = LiveMemorClient(cmd=[sys.executable, str(fake_worker)])
    try:
        ready = client.wait_ready()
        assert ready["type"] == "ready" and ready["max_views"] == 8

        frame = np.zeros((36, 64, 3), dtype=np.uint8)
        assert client.add(frame, 100.0) == []

        two = client.add(frame, 101.2)
        assert len(two) == 2
        assert two[0][0] == 0 and two[0][1] == pytest.approx(100.0)
        assert two[0][2].shape == (6, 8) and float(two[0][2][0, 0]) == pytest.approx(1.5)
        assert two[1][0] == 1 and two[1][3][0, 3] == pytest.approx(0.5)

        third = client.add(frame, 104.0)
        assert len(third) == 1
        assert third[0][0] == 2 and float(third[0][2][0, 0]) == pytest.approx(3.0)
        assert third[0][3][1, 3] == pytest.approx(-0.75)

        assert client.save(tmp_path) == "room_test.npz"
        assert os.getsid(client._proc.pid) != os.getsid(os.getpid())
    finally:
        client.close()
    assert client._proc.poll() is not None

    # Also verify seed() binary IPC roundtrip (including empty depth slots for non-decoded seed anchors).
    client2 = LiveMemorClient(cmd=[sys.executable, str(fake_worker)])
    try:
        client2.wait_ready()
        frames = [np.zeros((36, 64, 3), dtype=np.uint8) for _ in range(4)]
        seeded = client2.seed(frames, [0.0, 1.0, 2.0, 3.0])
        assert len(seeded) == 4
        assert seeded[0][2].shape == (6, 8) and seeded[3][2].shape == (0, 0)
        assert seeded[3][3][0, 3] == pytest.approx(0.75)
    finally:
        client2.close()


def test_live_memor_tracker_grows_cloud_and_tracks_live_frames() -> None:
    things = [FLOOR, BOARD_WALL, DIVIDER]
    small = _K * [[0.5], [0.5], [1.0]]
    tracker = LiveMemorTracker(square_m=0.02)

    # Blank wall must not be queued as a Memor keyframe.
    blank = np.full((360, 640, 3), 120, dtype=np.uint8)
    assert not tracker.should_queue(blank, 10.0)

    # Add 4 textured room views in optical camera-0 axes (origin at 0,0,0, z forward, y down — exact Memor output frame).
    world_poses = [
        camera(-0.3, -1.3, 1.0, 10, 5),
        camera(0.0, -1.2, 1.0, 0, 5),
        camera(0.3, -1.3, 1.0, -10, 5),
        camera(0.1, -1.0, 1.0, 5, 5),
    ]
    cam0_inv = np.linalg.inv(world_poses[0])
    poses = [cam0_inv @ p for p in world_poses]
    prev_pts = 0
    for idx, (world_pose, pose) in enumerate(zip(world_poses, poses)):
        pic = see(world_pose, things)[0]
        depth = see(world_pose, things, small, None, (320, 180))[1]
        if idx == 0:
            # Stationary frames (sitting on the ground) must be skipped until camera motion is seen.
            other = see(world_poses[1], things)[0]
            assert not tracker.should_queue(pic, 19.5)
            assert not tracker.should_queue(pic, 19.75)
            assert tracker.should_queue(other, 19.9)  # the camera has moved
            assert not tracker.should_queue(pic, 20.2)  # respects keyframe gap
        tracker.update([(idx, depth, pose)], [pic])
        pts, cols = tracker.cloud()
        assert len(pts) == len(cols) > prev_pts
        prev_pts = len(pts)

    # Track an unseen intermediate viewpoint against the live Memor keyframes (even near origin (0,0,0)).
    assert not tracker.locked
    query_world = camera(0.05, -1.15, 1.0, 3, 5)
    query_pose = cam0_inv @ query_world
    query_pic = see(query_world, things)[0]
    found = tracker.track(query_pic, 30.0, allow_global=True)
    assert not tracker.locked  # first unconfirmed match does not mark tracker locked yet
    # Second consecutive call confirms the initial pose in RoomMap.follow().
    found = tracker.track(query_pic, 30.1, allow_global=True)
    assert found is not None
    assert tracker.locked
    assert np.linalg.norm(found[:3, 3] - query_pose[:3, 3]) < 0.10
    # After FORGET_S without a match, locked clears so global relocalization runs at fast 0.25s cadence.
    assert tracker.track(blank, 35.0, allow_global=True) is None
    assert not tracker.locked


class FakeFlightLauncher:
    """Capture ROS and teleop arguments without starting hardware or a worker."""

    def __init__(self, tmp_path: Path) -> None:
        self.folder = tmp_path
        shutil.copy(ROOT / "launch_mac.sh", tmp_path)
        (tmp_path / "pkill").symlink_to("/usr/bin/true")
        self._executables()
        worker = tmp_path / "localization/third_party/memor/env/bin/python"
        worker.parent.mkdir(parents=True)
        worker.symlink_to("/usr/bin/true")
        (tmp_path / "localization/memor_worker.py").write_text("")
        (tmp_path / "flight_live").mkdir()
        (tmp_path / "flight_live/log.csv").write_text("0.0,frame\n")

    def _executables(self) -> None:
        ros_args = self.folder / "ros.args"
        teleop_args = self.folder / "teleop.args"
        (self.folder / "ros2").write_text(f'#!/bin/sh\necho "$@" > {ros_args}\n')
        (self.folder / "python3").write_text(
            f'#!/bin/sh\necho "$@" > {teleop_args}\ni=0\nwhile [ ! -s {ros_args} ] && [ $i -lt 50 ]; do sleep 0.02; i=$((i+1)); done\n'
        )
        self.idle("90.0")
        (self.folder / "ros2").chmod(0o755)
        (self.folder / "python3").chmod(0o755)

    def idle(self, percent: str) -> None:
        top = self.folder / "top"
        top.write_text(f"#!/bin/sh\necho 'CPU usage: 3.0% user, 4.0% sys, 99.0% idle'\necho 'CPU usage: 3.0% user, 4.0% sys, {percent}% idle'\n")
        top.chmod(0o755)

    def launch(self, mode: str, recording: str = "flight_live") -> tuple[str, str]:
        """Run the real exit hook, e.g. launch("--fresh-memor")."""
        subprocess.run(
            ["/bin/bash", "launch_mac.sh", "explore", mode, "--record", recording],
            cwd=self.folder,
            env=dict(os.environ, PATH=f"{self.folder}:/usr/bin:/bin"),
            check=True,
            timeout=5,
        )
        return (self.folder / "ros.args").read_text(), (self.folder / "teleop.args").read_text()


def test_a_busy_mac_does_not_start_a_flight(tmp_path: Path) -> None:
    launch = FakeFlightLauncher(tmp_path)
    launch.idle("18.7")
    with pytest.raises(subprocess.CalledProcessError):
        launch.launch("--fresh-memor")
    assert not (tmp_path / "teleop.args").exists() and not (tmp_path / "ros.args").exists()
    assert not (tmp_path / "runs").exists()


def test_the_window_learns_that_the_map_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    """In a test flight the worker died with its drive, and nobody told the pilot."""
    import time

    from explore_relay import ExploreConfig
    from localization import live_memor_ros
    from ros_link import RosLink

    class DeadWorker(LiveMemorClient):
        def __init__(self, **_) -> None:
            super().__init__(cmd=["/usr/bin/true"])

    monkeypatch.setattr(live_memor_ros, "LiveMemorClient", DeadWorker)
    monkeypatch.setenv("ROS_DOMAIN_ID", "87")

    class Camera:
        latest_frame = None

    link = RosLink(Camera(), ExploreConfig())
    node = live_memor_ros.LiveMemorRos(standalone=True)
    try:
        until = time.monotonic() + 8
        while not link.map_stopped and time.monotonic() < until:
            time.sleep(0.05)
        assert link.map_stopped
    finally:
        node.destroy_node()
        link.close()


def test_fresh_memor_isolates_both_live_input_and_offline_output(tmp_path: Path) -> None:
    launch = FakeFlightLauncher(tmp_path)
    rooms = tmp_path / "runs/room"
    rooms.mkdir(parents=True)
    (rooms / "room_existing.npz").write_bytes(b"existing")
    ros, teleop = launch.launch("--fresh-memor")
    assert "live_map:=memor" in ros and "stored_room:=" not in ros
    assert "--fresh-memor" not in teleop and "--explore" in teleop
    assert not (rooms / "waiting.txt").exists()
    queues = list((tmp_path / "runs/fresh").glob("*/rooms/waiting.txt"))
    assert [q.read_text() for q in queues] == ["flight_live\n"]


def test_explore_uses_the_stored_room_or_else_a_live_map(tmp_path: Path) -> None:
    launch = FakeFlightLauncher(tmp_path)
    (tmp_path / "localization/third_party/memor/env/bin/python").unlink()
    ros, _ = launch.launch("--debug-ctrl")
    assert "live_map:=memor" in ros and "stored_room:=" not in ros
    assert (tmp_path / "runs/room/waiting.txt").read_text() == "flight_live\n"  # waits for install_memor.sh
    (tmp_path / "runs/room/room_existing.npz").touch()
    ros, _ = launch.launch("--debug-ctrl")
    assert "live_map:=false" in ros and "stored_room:=runs/room/room_existing.npz" in ros


def test_explore_without_ros_says_so_and_does_not_start(tmp_path: Path) -> None:
    FakeFlightLauncher(tmp_path)
    (tmp_path / "ros2").unlink()
    done = subprocess.run(
        ["/bin/bash", "launch_mac.sh", "explore"],
        cwd=tmp_path,
        env=dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin"),
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1 and "ros2 was not found" in done.stderr
    assert not (tmp_path / "teleop.args").exists()


def test_launch_mac_starts_live_memor_and_merges_the_flight_afterwards(tmp_path: Path) -> None:
    launch = FakeFlightLauncher(tmp_path)
    ros_cmd, teleop_cmd = launch.launch("--live-memor")
    assert "live_map:=memor" in ros_cmd
    assert "save_live_memor:=true" not in ros_cmd  # it would replace the stored room instead of growing it
    assert (tmp_path / "runs/room/waiting.txt").read_text() == "flight_live\n"
    # Exiting before a recording log exists must not enqueue an empty flight.
    launch.launch("--live-memor", "never_recorded")
    assert (tmp_path / "runs/room/waiting.txt").read_text() == "flight_live\n"
    assert "--live-memor" not in teleop_cmd
    assert "--explore" in teleop_cmd and "--record flight_live" in teleop_cmd
    assert "--depth-timeout 0.8" in teleop_cmd


def test_live_memor_planner_scales_from_board_and_plans_frontiers_live() -> None:
    # Build synthetic Memor-scale views (arbitrary 0.65x scale + optical view-0 axes) with floor & board visible.
    things = [FLOOR, BOARD_WALL]
    small = _K * [[0.5], [0.5], [1.0]]
    world_poses = [
        camera(-0.3, -1.2, 1.0, 10, 3),
        camera(0.0, -1.0, 1.0, 0, 3),
        camera(0.3, -1.1, 1.0, -12, 3),
        camera(0.0, -2.0, 1.0, 0, 35),
        camera(0.3, -2.0, 1.0, 10, 40),
        camera(-0.4, -2.2, 1.0, -20, 15),
    ]
    cam0_inv = np.linalg.inv(world_poses[0])
    scale = 0.65  # arbitrary unscaled Memor units
    pics, depths, places = [], [], []
    for wp in world_poses:
        pics.append(see(wp, things)[0])
        depths.append(see(wp, things, small, None, (320, 180))[1] * scale)
        rel = cam0_inv @ wp
        rel[:3, 3] *= scale
        places.append(rel)

    planner = LiveMemorPlanner(square_m=0.02, min_boards=2)
    assert not planner.calibrated
    room = planner.rebuild(pics, depths, places)
    assert room is not None and planner.calibrated

    # Check live XFeat pose transformation into floor-up stored_room metres & 3D guidance output.
    query_rel = places[0]  # world_poses[0] = (-0.3, -1.2, 1.0, heading=10, dip=3)
    guided = planner.guidance(query_rel, stamp_s=100.0)
    assert guided is not None
    in_room, target, target_z, clearance, push = guided
    assert np.linalg.norm(in_room[:3, 3] - world_poses[0][:3, 3]) < 0.12
    assert 0.80 <= target_z <= 1.35
    assert clearance >= 0.0
    assert planner.markers(in_room, lost_s=0.1) is not None
    assert planner.live_tf is not None


def test_live_memor_planner_keeps_cameras_above_floor_on_pitched_early_views() -> None:
    # Regression: 3 early pitched-down board views must not tilt the floor into the wall or put cameras underground.
    things = [FLOOR, BOARD_WALL]
    small = _K * [[0.5], [0.5], [1.0]]
    world_poses = [
        camera(-0.25, -1.6, 1.45, 8, 18),
        camera(0.0, -1.5, 1.40, 0, 18),
        camera(0.25, -1.6, 1.42, -8, 18),
    ]
    cam0_inv = np.linalg.inv(world_poses[0])
    scale = 0.65
    pics, depths, places = [], [], []
    for wp in world_poses:
        pics.append(see(wp, things)[0])
        depths.append(see(wp, things, small, None, (320, 180))[1] * scale)
        rel = cam0_inv @ wp
        rel[:3, 3] *= scale
        places.append(rel)

    planner = LiveMemorPlanner(square_m=0.02, min_boards=2)
    room = planner.rebuild(pics, depths, places)
    assert room is not None and planner.calibrated
    for idx, (rel, true_pose) in enumerate(zip(places, world_poses)):
        guided = planner.guidance(rel, stamp_s=200.0 + idx * 0.1)
        assert guided is not None
        in_room = guided[0]
        assert 0.4 < in_room[2, 3] < 1.8
        assert -in_room[2, 1] > 0.9
        # Even when no floor pixels are in view yet, board-vertical alignment keeps X/Y accurate and cameras upright.
        assert np.linalg.norm(in_room[:2, 3] - true_pose[:2, 3]) < 0.15


def test_live_memor_planner_ignores_bent_far_views_when_aligning_world() -> None:
    things = [FLOOR, BOARD_WALL]
    small = _K * [[0.5], [0.5], [1.0]]
    start_poses = [camera(-0.25 + 0.1 * i, -1.5, 1.0, 10 - 4 * i, 5) for i in range(4)]
    start_poses += [camera(-0.4 + 0.2 * i, -2.3, 1.0, 10 - 5 * i, 28) for i in range(2)]  # these see the floor
    cam0_inv = np.linalg.inv(start_poses[0])
    pics, depths, places = [], [], []
    for wp in start_poses:
        pics.append(see(wp, things)[0])
        depths.append(see(wp, things, small, None, (320, 180))[1])
        places.append(cam0_inv @ wp)

    planner = LiveMemorPlanner(square_m=0.02, min_boards=2)
    room6 = planner.rebuild(pics, depths, places)
    assert room6 is not None
    world6 = planner._world.copy()

    # Append 6 far views tilted 14 deg (matching the bent far room that swung z by 0.87 m in replay).
    bend = np.eye(4)
    bend[:3, :3] = Rotation.from_euler("x", 14, degrees=True).as_matrix()
    far_pics = [pics[0]] * 6
    far_depths = [depths[0]] * 6
    far_places = [bend @ (cam0_inv @ camera(0.0, -3.5 - 0.1 * i, 0.9, 0, 5)) for i in range(6)]
    room12 = planner.rebuild(pics + far_pics, depths + far_depths, places + far_places)
    assert room12 is not None
    assert np.allclose(planner._world, world6, atol=1e-6)
    assert np.allclose(room12.places[:6], room6.places, atol=1e-6)


def test_live_memor_tracker_skips_ground_duplicates_and_stops_at_max_views() -> None:
    things = [FLOOR, BOARD_WALL, DIVIDER]
    small = _K * [[0.5], [0.5], [1.0]]
    tracker = LiveMemorTracker(max_views=2)

    p0 = camera(-0.3, -1.4, 1.0, 10, 5)
    p1 = camera(-0.15, -1.2, 1.0, 4, 5)
    p2 = camera(0.05, -1.0, 1.0, -2, 5)
    pic0, pic1, pic2 = see(p0, things)[0], see(p1, things)[0], see(p2, things)[0]
    d0 = see(p0, things, small, None, (320, 180))[1]
    d1 = see(p1, things, small, None, (320, 180))[1]

    # Repeated static ground frames (even with tiny sensor noise) never queue.
    rng = np.random.default_rng(7)
    for k in range(6):
        noisy = np.clip(pic0.astype(np.int16) + rng.integers(-1, 2, size=pic0.shape), 0, 255).astype(np.uint8)
        assert not tracker.should_queue(noisy, 10.0 + k * 0.2)

    # Real motion from p0 -> p1 queues view #1.
    assert tracker.should_queue(pic1, 11.25)
    tracker.update([(0, d1, np.eye(4))], [pic1])

    # Even after the time gap, returning to the exact same pic1 view fails parallax novelty.
    assert not tracker.should_queue(pic0, 13.0)  # refreshes motion history cleanly
    assert not tracker.should_queue(pic1, 13.25)  # same as last queued keyframe -> skipped

    # Moving to a genuinely new viewpoint (p2) queues view #2 and hits max_views=2.
    assert tracker.should_queue(pic2, 13.5)
    tracker.update([(1, d0, np.eye(4))], [pic2])
    assert tracker.is_full
    assert not tracker.should_queue(pic0, 20.0)


def test_resolve_mlx_weights_and_default_worker_cmd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from localization import live_memor_ros
    from localization.live_memor_worker import resolve_mlx_weights

    base = tmp_path / "weights"
    base.mkdir()
    assert resolve_mlx_weights(base) is None
    monkeypatch.setattr(live_memor_ros, "_MEMOR_PYTHON", tmp_path / "python")
    with pytest.raises(FileNotFoundError, match="install_memor.sh"):
        LiveMemorClient._default_worker_cmd(base, None, None)
    (tmp_path / "python").touch()
    torch_cmd = LiveMemorClient._default_worker_cmd(base, None, None)
    assert "--backend" in torch_cmd and "torch" in torch_cmd

    q8 = tmp_path / "weights_mlx_q8"
    q8.mkdir()
    (q8 / "config.json").write_text("{}")
    (q8 / "mlx_meta.json").write_text('{"bits": 8, "group_size": 64, "shards": []}')
    assert resolve_mlx_weights(base) == q8
    mlx_cmd = LiveMemorClient._default_worker_cmd(base, None, None)
    assert mlx_cmd[3] == sys.executable
    assert "--backend" in mlx_cmd and "mlx" in mlx_cmd


def test_mlx_memor_helpers_size_and_pose_matrix() -> None:
    from localization.memor_port.memor_mlx import _pose_7d_to_matrix, inference_size_hw

    assert inference_size_hw(360, 640, long_side=320) == (176, 320)
    assert inference_size_hw(360, 640, long_side=256) == (144, 256)
    # 90-degree yaw around Z: q = (0, 0, sin(45°), cos(45°))
    s = float(np.sin(np.pi / 4))
    mats = _pose_7d_to_matrix(np.array([[1.2, -0.5, 0.8, 0.0, 0.0, s, s]]))
    assert mats.shape == (1, 4, 4)
    assert np.allclose(mats[0, :3, 3], [1.2, -0.5, 0.8])
    assert np.allclose(mats[0, :3, :3] @ mats[0, :3, :3].T, np.eye(3), atol=1e-6)
    assert np.allclose(mats[0, :3, :3] @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-6)


def test_mlx_save_room_succeeds_with_two_boards_and_surfaces_rejection_reason(tmp_path: Path) -> None:
    from localization.memor_port.memor_mlx import MlxMemorSession
    from localization.room_map import RoomMap

    # 1. Rejection reason propagates cleanly over IPC in LiveMemorClient.save().
    fake_worker = tmp_path / "reject_worker.py"
    fake_worker.write_text(
        f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
from localization.live_memor_worker import serve

class RejectSession:
    _max_views = 4
    pictures = []
    def add(self, bgr, stamp): return []
    def save_room(self, rooms_dir):
        raise ValueError("board scale spread too high (31.2% across 3 boards)")
    def close(self): pass

serve(RejectSession(), sys.stdin.buffer, sys.stdout.buffer)
"""
    )
    client = LiveMemorClient(cmd=[sys.executable, str(fake_worker)])
    try:
        client.wait_ready()
        assert client.save(tmp_path) is None
        assert client.last_save_reason is not None and "31.2%" in client.last_save_reason
    finally:
        client.close()

    # 2. MlxMemorSession.save_room() saves cleanly with 2 checkerboard views (+ 1 non-board view) using synthetic room.
    things = [FLOOR, BOARD_WALL, DIVIDER]
    small = _K * [[0.5], [0.5], [1.0]]
    world_poses = [
        camera(-0.25, -1.2, 1.0, 8, 5),
        camera(0.25, -1.1, 1.0, -8, 5),
        camera(0.0, -2.0, 1.0, 150, 5),  # looking away from board
    ]
    inv0 = np.linalg.inv(world_poses[0])
    sess = MlxMemorSession(engine=None, long_side=256, max_views=8)  # type: ignore[arg-type]
    for wp in world_poses:
        rel = inv0 @ wp
        rel[:3, 3] /= 1.4
        sess.pictures.append(see(wp, things)[0])
        sess.depths.append((see(wp, things, small, None, (320, 180))[1] / 1.4).astype(np.float32))
        sess.places.append(rel)

    out_dir = tmp_path / "rooms"
    saved_name = sess.save_room(out_dir, square_m=0.02)
    assert saved_name is not None and saved_name.startswith("room_") and saved_name.endswith(".npz")
    loaded = RoomMap.load(out_dir / saved_name)
    assert len(loaded.pictures) == 3
    assert (loaded.places[:, 2, 3] > 0.2).all()


def test_tracker_update_keyframe_replaces_in_place_with_step2_density(monkeypatch) -> None:
    from localization.room_map import RoomMap
    from localization.room_map_ros import stored_cloud

    tracker = LiveMemorTracker()
    pic = np.full((360, 640, 3), 140, dtype=np.uint8)
    depth_256 = np.full((144, 256), 1.5, dtype=np.float32)
    pose0 = np.eye(4)
    pose1 = np.eye(4)
    pose1[0, 3] = 0.5
    pose2 = pose1.copy()
    pose2[0, 3] = 1.0
    monkeypatch.setattr("localization.live_memor_ros._ENOUGH", 3)  # shown although no picture has the board
    tracker.update([(0, depth_256, pose0), (1, depth_256, pose1), (2, depth_256, pose2)], [pic] * 3)
    assert tracker.num_keyframes == 3
    pts_before, _ = tracker.cloud()
    # step=2 on 144x256 => 72*128 = 9216 pts/view
    assert len(pts_before) == 3 * (144 // 2) * (256 // 2)

    # Refresh view 0 in place to a shifted pose & scaled depth; keyframe count must stay 3.
    pose0_new = np.eye(4)
    pose0_new[2, 3] = 0.4
    tracker.update([(0, depth_256 * 1.2, pose0_new)])
    assert tracker.num_keyframes == 3
    pts_after, _ = tracker.cloud()
    assert len(pts_after) == len(pts_before)
    assert pts_after[:9216, 2].mean() > pts_before[:9216, 2].mean() + 0.5

    # stored_cloud also uses step=2 density for <=320px depth maps.
    floor_up_pose = np.array([[1, 0, 0, 0.0], [0, 0, 1, -1.5], [0, -1, 0, 1.0], [0, 0, 0, 1.0]], dtype=float)
    room = RoomMap(np.array([pic]), np.array([depth_256]), np.array([floor_up_pose]))
    cloud_msg = stored_cloud(room)
    assert cloud_msg.width * cloud_msg.height > 4000


def _memor_views(world_poses, size: float):
    """What Memor makes of them: (picture, depth, place) in its own unit, from the first camera."""
    small = _K * [[0.5], [0.5], [1.0]]
    for place in world_poses:
        own = np.linalg.inv(world_poses[0]) @ place
        own[:3, 3] *= size
        yield see(place, [FLOOR, BOARD_WALL])[0], see(place, [FLOOR, BOARD_WALL], small, None, (320, 180))[1] * size, own


def test_the_live_map_keeps_its_size_when_memor_changes_its_guess() -> None:
    world = [camera(-0.3, -1.2, 1.0, 10, 3), camera(0.0, -1.0, 1.0, 0, 3), camera(0.3, -1.1, 1.0, -12, 3)]
    tracker = LiveMemorTracker(max_views=24, square_m=0.02)
    initial_generation = tracker.generation
    for guess in (0.8, 1.3):  # it changes for all views with every new one
        views = list(_memor_views(world, guess))
        new = [picture for picture, _, _ in views[tracker.num_keyframes :]]
        tracker.update([(i, depth, place) for i, (_, depth, place) in enumerate(views)], new)
        assert tracker.generation == initial_generation  # board cancels Memor's unit change; metric scale is unchanged
        for _ in range(2):  # the second one confirms the first
            found = tracker.track(see(camera(0.1, -1.1, 1.0, 2, 3), [FLOOR, BOARD_WALL])[0], 10 + guess)
        wanted = np.linalg.inv(world[0]) @ camera(0.1, -1.1, 1.0, 2, 3)
        assert np.linalg.norm(found[:3, 3] - wanted[:3, 3]) < 0.05
        points = tracker.cloud()[0] @ world[0][:3, :3].T + world[0][:3, 3]
        off_the_surfaces = np.minimum(abs(points[:, 1]), abs(points[:, 2]))  # the wall is y = 0, the floor z = 0
        assert np.percentile(off_the_surfaces, 95) < 0.04


def test_real_metric_scale_jump_bumps_generation_and_disagreeing_boards_wait() -> None:
    from localization.room_map import board_place, board_size

    world = [camera(-0.3, -1.2, 1.0, 10, 3), camera(0.0, -1.0, 1.0, 0, 3), camera(0.3, -1.1, 1.0, -12, 3)]
    views = list(_memor_views(world, 1.0))

    # inf depths must not turn board_size() into 0.0
    seen = board_place(views[0][0], 0.02)
    assert seen is not None
    assert board_size(seen, np.full_like(views[0][1], np.inf)) is None

    # Two views whose board sizes disagree by > 25% must hold off initializing until consistent or _ENOUGH.
    waiting = LiveMemorTracker(max_views=24, square_m=0.02)
    bad = [(0, views[0][1], views[0][2]), (1, views[1][1] * 1.5, views[1][2])]
    assert not waiting.update(bad, [views[0][0], views[1][0]])
    assert waiting.cloud()[0].size == 0

    # Real > 10% metric scale jump (e.g., first 6 views lacked the board so size defaulted to 1.0,
    # then a board view sets true metric scale 1.25) bumps generation so LiveBridge drops stale alignment.
    beside = camera(-0.2, -1.2, 1.0, 45, 5)
    no_board_pic, no_board_depth, no_board_pose = next(_memor_views([beside], 0.8))
    assert board_place(no_board_pic, 0.02) is None and (no_board_depth > 0).any()
    tracker = LiveMemorTracker(max_views=24, square_m=0.02)
    for i in range(6):
        shown = tracker.update([(i, no_board_depth, no_board_pose)], [no_board_pic])
    assert shown and tracker.size == 1.0
    gen = tracker.generation
    board_pic, board_depth, board_pose = next(_memor_views([camera(0.0, -1.2, 1.0, 0, 3)], 0.8))
    assert tracker.update([(6, board_depth, board_pose)], [board_pic])
    assert tracker.size == pytest.approx(1.25, rel=0.05)
    assert tracker.generation == gen + 1


def test_every_map_picture_is_described_only_once(monkeypatch) -> None:
    world = [camera(-0.3, -1.2, 1.0, 10, 3), camera(0.0, -1.0, 1.0, 0, 3), camera(0.3, -1.1, 1.0, -12, 3)]
    views = list(_memor_views(world, 1.0))
    calls = 0
    orig = RoomMap._describe

    def counted(room, bgr):
        nonlocal calls
        calls += 1
        return orig(room, bgr)

    monkeypatch.setattr(RoomMap, "_describe", counted)
    tracker = LiveMemorTracker(max_views=24, square_m=0.02)
    tracker.update([(i, d, p) for i, (_, d, p) in enumerate(views[:2])], [pic for pic, _, _ in views[:2]])
    tracker.track(views[2][0], 10.0)
    assert calls == 3  # 2 map pictures + 1 query image in follow()
    tracker.update([(2, views[2][1], views[2][2])], [views[2][0]])
    assert calls == 4  # only the 1 new keyframe


def test_cameras_and_depths_of_the_live_map_fit_each_other() -> None:
    # In test flights Memor put the cameras 5 to 33 % too far apart for its depths, and new batches had depths
    # 5 to 20 % off the map. Every map picture then gave another place for the same frame.
    world = [
        camera(x, y, 1.0, turn, 5)
        for x, y, turn in [(-0.4, -1.3, 12), (0, -1, 0), (0.4, -1.2, -14), (0.1, -1.7, 4), (-0.2, -1.5, 8), (0.3, -1.4, -6)]
    ]
    views = list(_memor_views(world, 1.0))
    for _, _, place in views:
        place[:3, 3] *= 1.25
    tracker = LiveMemorTracker(max_views=24, square_m=0.02)
    assert tracker.update([(i, d, p) for i, (_, d, p) in enumerate(views[:4])], [picture for picture, _, _ in views[:4]])

    def wrong() -> np.ndarray:
        places = np.array(tracker.snapshot()[2])
        apart = np.linalg.norm(places[:, None, :3, 3] - places[None, :, :3, 3], axis=2)
        true = np.array(world[: len(places)])[:, :3, 3]
        return abs(apart - np.linalg.norm(true[:, None] - true[None], axis=2))

    assert wrong().max() < 0.04

    here = tracker.snapshot()[2][0]
    new = [(picture, depth * 0.85, here @ place) for picture, depth, place in views[4:]]  # its cameras still 1.25 apart
    tracker.append_aligned(new)
    assert wrong().max() < 0.04
    for (_, depth, _), fitted in zip(views[4:], tracker.snapshot()[1][4:]):
        assert np.median(fitted[depth > 0] / depth[depth > 0]) == pytest.approx(1.0, abs=0.03)


def test_the_room_frame_does_not_follow_every_new_guess_of_memor() -> None:
    world = [camera(-0.25 + 0.1 * i, -1.5, 1.0, 10 - 4 * i, 5) for i in range(5)]
    world += [camera(-0.4 + 0.2 * i, -2.3, 1.0, 10 - 5 * i, 28) for i in range(2)]  # these see the floor
    pictures, depths, places = map(list, zip(*_memor_views(world, 1.0)))
    planner = LiveMemorPlanner(square_m=0.02)
    before = planner.rebuild(pictures[:6], depths[:6], places[:6]).places
    after = planner.rebuild(pictures, [depth * 1.05 for depth in depths], places).places
    assert np.linalg.norm(after[:6, :3, 3] - before[:, :3, 3], axis=1).max() < 0.01


def test_the_room_stands_on_the_first_floor_that_is_seen(monkeypatch) -> None:
    """At a high board the camera sees no floor: the lowest thing in view was taken for it, and the drone flew 0.4 m too high."""
    board = (BOARD_WALL[0], (-1, 0, 1.35), *BOARD_WALL[2:])
    monkeypatch.setitem(_memor_views.__globals__, "BOARD_WALL", board)
    world = [camera(-0.2 + 0.08 * i, -1.7 - 0.02 * i, 1.22, 6 - 2.4 * i, 14) for i in range(6)]
    world += [camera(-0.4 + 0.2 * i, -2.3, 1.0, 10 - 5 * i, 28) for i in range(4)]
    pictures, depths, places = map(list, zip(*_memor_views(world, 1.0)))
    planner = LiveMemorPlanner(square_m=0.02)
    assert planner.rebuild(pictures[:6], depths[:6], places[:6]).places[0, 2, 3] < 1.1  # guessed
    for count in (8, 10):
        room = planner.rebuild(pictures[:count], depths[:count], places[:count])
        np.testing.assert_allclose(room.places[:, 2, 3], np.array(world)[:count, 2, 3], atol=0.03)


def test_new_views_that_share_nothing_with_the_map_keep_their_size() -> None:
    world = [camera(-0.4, -1.3, 1.0, 12, 5), camera(0, -1, 1.0, 0, 5), camera(0.4, -1.2, 1.0, -14, 5)]
    views = list(_memor_views(world, 1.0))
    tracker = LiveMemorTracker(max_views=24, square_m=0.02)
    assert tracker.update([(i, d, p) for i, (_, d, p) in enumerate(views)], [picture for picture, _, _ in views])
    # Three pictures of one other spot; their cameras are some cm off, as Memor's always are.
    picture = np.random.default_rng(3).integers(0, 255, (45, 80, 3), np.uint8).repeat(8, 0).repeat(8, 1)
    new = []
    for shift in (0.0, 0.05, -0.05):
        place = np.eye(4)
        place[:3, 3] = 3 + shift, 0, shift
        new.append((picture, np.full_like(views[0][1], 1.5), place))
    tracker.append_aligned(new)
    for depth in tracker.snapshot()[1][3:]:
        assert np.median(depth) == pytest.approx(1.5, rel=0.03)


def test_a_sloping_thing_is_not_the_floor() -> None:
    # In a test flight a plane 14 deg off level had more points than the little floor in view: the drone's height jumped 0.5 m.
    x, y = np.meshgrid(np.linspace(-1, 1, 60), np.linspace(-1, 1, 60))
    slope = np.column_stack([x.ravel(), y.ravel(), 0.4 + np.tan(np.radians(12)) * y.ravel()])
    floor = np.column_stack([x.ravel() + 2, y.ravel(), np.zeros(x.size)])[::9]
    up, at = _floor(np.concatenate([slope, floor]), np.array([0.0, 0.0, 1.0]), cameras=np.array([[0.0, 0.0, 1.2]]))
    assert up[2] > np.cos(np.radians(3)) and at @ up < 0.05


def test_a_few_tilted_points_are_not_a_late_floor() -> None:
    # In a test flight 1.7 % of the points, 8 deg off level, tilted a good room in flight.
    chance = np.random.default_rng(0)
    x, y = chance.uniform(-1, 1, (2, 14700))
    wall = np.column_stack([x, np.full(x.size, 2.0), chance.uniform(1.1, 2.2, x.size)])

    def with_plane(count: int, tilt: float) -> np.ndarray:
        return np.concatenate([wall, np.column_stack([x, y, np.tan(np.radians(tilt)) * y])[:count]])

    up, cameras = np.array([0.0, 0.0, 1.0]), np.array([[0.0, 0.0, 1.2]])
    for count, tilt in ((250, 0.0), (1500, 7.5)):
        with pytest.raises(ValueError, match="no floor"):
            _floor(with_plane(count, tilt), up, cameras=cameras, need_floor=True)
    found, at = _floor(with_plane(1500, 3.0), up, cameras=cameras, need_floor=True)
    assert at @ found == pytest.approx(0, abs=0.02)


def test_the_live_map_starts_with_pictures_of_the_board() -> None:
    beside, board = ([see(camera(x, -1.2, 1.0, turn, 5), [FLOOR, BOARD_WALL])[0] for turn in turns] for x, turns in ((-0.2, (45, 55)), (0, (0, 5))))
    tracker = LiveMemorTracker(square_m=0.02)
    assert not any(tracker.should_queue(beside[i % 2], 20 + 0.2 * i) for i in range(20))
    assert tracker.should_queue(board[0], 24.0)

    unreadable = LiveMemorTracker(square_m=0.02)
    assert not unreadable.should_queue(beside[0], 0.0)
    assert not any(unreadable.should_queue(beside[i % 2], 0.2 * i) for i in range(1, 49))
    assert unreadable.flying_since == 0.0  # stamp_s == 0.0 must not be treated as unset
    assert any(unreadable.should_queue(beside[i % 2], 20 + 0.2 * i) for i in range(100))  # it does not wait for ever


def test_one_view_of_the_board_is_not_enough_for_the_live_map() -> None:
    world = [camera(0, -1.2, 1.0, 0, 5), camera(-0.2, -1.2, 1.0, 45, 5), camera(0.1, -1.2, 1.0, 5, 5)]
    beside = [see(camera(-0.2, -1.2, 1.0, turn, 5), [FLOOR, BOARD_WALL])[0] for turn in (45, 55)]
    tracker = LiveMemorTracker(square_m=0.02)
    views = list(_memor_views(world, 1.0))
    tracker.update([(i, *view[1:]) for i, view in enumerate(views[:2])], [view[0] for view in views[:2]])
    assert not any(tracker.should_queue(beside[i % 2], 0.2 * i) for i in range(40))
    assert tracker.should_queue(views[2][0], 8.0)
    tracker.update([(2, *views[2][1:])], [views[2][0]])
    assert any(tracker.should_queue(beside[i % 2], 8.2 + 0.2 * i) for i in range(20))  # now it may look around


def test_the_live_map_waits_for_the_board() -> None:
    world = [camera(0.8, -1.6, 1.0, 100, 25), camera(0.8, -1.5, 1.0, 80, 25), camera(0.0, -1.2, 1.0, 0, 3)]
    views = list(_memor_views(world, 0.8))
    tracker = LiveMemorTracker(square_m=0.02)
    for i, (picture, depth, place) in enumerate(views):
        shown = tracker.update([(i, depth, place)], [picture])
        assert shown == (i == 2) == (len(tracker.cloud()[0]) > 0)  # only the third one shows the board
    points = tracker.cloud()[0] @ world[0][:3, :3].T + world[0][:3, 3]
    assert np.percentile(np.minimum(abs(points[:, 1]), abs(points[:, 2])), 95) < 0.04  # wall and floor, also of the first two

    without = LiveMemorTracker(square_m=0.02)
    shown = [without.update([(i, *views[0][1:])], [views[0][0]]) for i in range(6)]
    assert shown == [False] * 5 + [True]  # better a map in Memor's own size than none at all


def test_the_live_map_does_not_swing_around_its_first_view() -> None:
    world = [camera(-0.4 + 0.2 * i, -1.2, 1.0, 8 - 4 * i, 3) for i in range(5)]
    views = list(_memor_views(world, 1.0))
    tracker = LiveMemorTracker(square_m=0.02)
    tracker.update([(i, depth, place) for i, (_, depth, place) in enumerate(views)], [picture for picture, _, _ in views])
    before = tracker.snapshot()[2]
    swing = np.eye(4)  # Memor corrects the first, blurred view by 8 degrees and still counts from it
    swing[:3, :3] = Rotation.from_euler("y", 8, degrees=True).as_matrix()
    tracker.update([(i, depth, swing @ place if i else place) for i, (_, depth, place) in enumerate(views)])
    after = tracker.snapshot()[2]
    for old, new in list(zip(before, after))[1:]:
        assert np.linalg.norm(old[:3, 3] - new[:3, 3]) < 0.03
        assert np.degrees(np.arccos(np.clip(old[:3, 2] @ new[:3, 2], -1, 1))) < 2


def test_the_live_map_keeps_the_start_when_far_views_bend_or_one_flips() -> None:
    world = [camera(-0.4 + 0.15 * i, -1.2 - 0.1 * (i >= 6), 1.0, 8 - 3 * i, 3) for i in range(13)]
    views = list(_memor_views(world, 1.0))
    tracker = LiveMemorTracker(max_views=24, square_m=0.02)
    tracker.update([(i, depth, place) for i, (_, depth, place) in enumerate(views)], [picture for picture, _, _ in views])
    before = tracker.snapshot()[2]

    def turn(deg: float, axis: str = "y") -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = Rotation.from_euler(axis, deg, degrees=True).as_matrix()
        return m

    # As in a test flight: views 0..5 stay rigid and turn +16 deg while 6..12 swing -20 deg.
    moved = [(i, depth, turn(-16 if i < 6 else 20) @ place) for i, (_, depth, place) in enumerate(views)]
    tracker.update(moved)
    for old, new in zip(before[:6], tracker.snapshot()[2][:6]):
        assert np.linalg.norm(old[:3, 3] - new[:3, 3]) < 0.02
        assert np.degrees(np.arccos(np.clip(old[:3, 2] @ new[:3, 2], -1, 1))) < 1

    # One of the first 6 views flips 90 deg; the other 5 hold the front of the map still.
    flipped = [(i, depth, turn(90, "x") @ place if i == 5 else place) for i, (_, depth, place) in enumerate(moved)]
    tracker.update(flipped)
    for old, new in zip(before[:5], tracker.snapshot()[2][:5]):
        assert np.linalg.norm(old[:3, 3] - new[:3, 3]) < 0.02
        assert np.degrees(np.arccos(np.clip(old[:3, 2] @ new[:3, 2], -1, 1))) < 1


def test_old_views_follow_memors_new_unit() -> None:
    import mlx.core as mx

    from localization.memor_port.memor_mlx import MlxMemorSession

    class Engine:
        """Every view changes its unit, and its guess of the size makes up for only a part of that."""

        def unit(self):
            return {2: 1.0, 3: 1.4}[len(session.pictures)]

        def decode_scale(self, k, v):
            return {2: 0.2, 3: 0.25}[len(session.pictures)]

        def decode_poses_7d(self, features, k, v):
            return np.array([[i * self.unit(), 0, 0, 0, 0, 0, 1] for i in range(len(features))], float)

        def decode_local_points(self, features, k, v):
            x, y = np.meshgrid(np.linspace(-1, 1, 16), np.linspace(-0.6, 0.6, 9))
            return np.stack([np.stack([x, y, np.ones_like(x)], -1) * 2 * self.unit()] * len(features)).astype(np.float32)

    session = MlxMemorSession(Engine(), max_views=4)
    session._vct_k = session._vct_v = 0

    def grow() -> None:
        session.pictures.append(None)
        session.depths.append(np.empty((0, 0), np.float32))
        session.places.append(np.eye(4))
        session.stamps.append(float(len(session.pictures)))
        session._decoded_at_views.append(0)
        session._patch_feats.append(mx.zeros((1, 1)))

    grow()
    grow()
    session._decode_indices([0, 1])
    grow()
    views = session._decode_indices([0, 2])  # the depth of 1 is from before
    assert [i for i, *_ in views] == [0, 1, 2]
    for i, _, depth, place in views:
        assert np.median(depth) == pytest.approx(2 * 1.4 * 0.25)
        assert place[0, 3] == pytest.approx(i * 1.4 * 0.25)


def test_mlx_unit_picks_tightest_spread_view_instead_of_drifting_far_view() -> None:
    import mlx.core as mx

    from localization.memor_port.memor_mlx import MlxMemorSession

    class DriftingEngine:
        """View 0 stays uniformly scaled (x1.01); view 1 drifts unevenly (0.94..0.98) with more pixels."""

        step = 0

        def decode_scale(self, k, v):
            return 1.0

        def decode_poses_7d(self, features, k, v):
            return np.array([[i, 0, 0, 0, 0, 0, 1] for i in range(len(features))], float)

        def decode_local_points(self, features, k, v):
            x, y = np.meshgrid(np.linspace(-1, 1, 16), np.linspace(-0.6, 0.6, 9))
            base = np.stack([x, y, np.ones_like(x)], -1).astype(np.float32)
            if self.step == 0:
                return np.stack([base] * len(features))
            ramp = np.linspace(0.94, 0.98, 16, dtype=np.float32)[None, :, None]
            return np.stack([base * 1.01, base * ramp])  # view 0 tight, view 1 drifting

    engine = DriftingEngine()
    session = MlxMemorSession(engine, max_views=4)
    session._vct_k = session._vct_v = 0
    for _ in range(3):
        session.pictures.append(None)
        session.depths.append(np.empty((0, 0), np.float32))
        session.places.append(np.eye(4))
        session.stamps.append(float(len(session.pictures)))
        session._decoded_at_views.append(0)
        session._patch_feats.append(mx.zeros((1, 1)))
    session._decode_indices([0, 1, 2])
    engine.step = 1
    views = session._decode_indices([0, 1])  # view 2 stays unrefreshed and must follow tight view 0 (1.01)
    assert np.median(views[2][2]) == pytest.approx(1.01, abs=0.002)


def test_hovering_at_the_board_does_not_use_up_the_views() -> None:
    hover = [camera(0.03 * i, -1.2, 1.0, i, 3) for i in range(6)]
    tracker = LiveMemorTracker(max_views=24, square_m=0.02)
    views = list(_memor_views(hover, 1.0))
    for i, (picture, depth, place) in enumerate(views[:5]):
        tracker.update([(i, depth, place)], [picture])
    assert not tracker.seen_from(views[2][2])  # the size and the saved map need a few views of the board
    tracker.update([(5, *views[5][1:])], [views[5][0]])
    assert tracker.seen_from(views[2][2])
    for elsewhere in (camera(0.1, -1.2, 1.0, 25, 3), camera(0.1, -1.9, 1.0, 2, 3)):  # turned; further back
        assert not tracker.seen_from(np.linalg.inv(hover[0]) @ elsewhere)


@pytest.fixture
def queued_stamps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Observe keyframe requests without loading the GPU worker, e.g. assert not queued_stamps."""
    from localization import live_memor_ros

    added: list[float] = []

    class FakeMemorClient:
        def __init__(self, *, standalone: bool = False) -> None:
            self.max_views = 84 if standalone else 24

        def wait_ready(self) -> dict[str, int]:
            return {"max_views": self.max_views}

        def add(self, bgr: np.ndarray, stamp: float) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
            added.append(stamp)
            return []

        def close(self) -> None:
            pass

    monkeypatch.setattr(live_memor_ros, "LiveMemorClient", FakeMemorClient)
    return added


@pytest.mark.usefixtures("queued_stamps")
@pytest.mark.parametrize(
    ("standalone", "expected"),
    [(True, "/drone/stored_room_points"), (False, "/drone/live_map_points")],
)
def test_memor_exposes_one_room_cloud_to_rviz(standalone: bool, expected: str) -> None:
    import rclpy

    from localization.live_memor_ros import LiveMemorRos

    rclpy.init(domain_id=88)
    node = LiveMemorRos(standalone=standalone)
    try:
        clouds = [pub.topic_name for pub in node.publishers if pub.topic_name.endswith("_points")]
        assert clouds == [expected]
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_carried_pictures_stay_out_of_the_live_map(monkeypatch: pytest.MonkeyPatch, queued_stamps: list[float]) -> None:
    import time

    import rclpy
    from cv_bridge import CvBridge
    from std_msgs.msg import Bool

    from localization import live_memor_ros

    added = queued_stamps
    monkeypatch.setattr(live_memor_ros, "_BOARD_S", 2.0)  # no picture here has the board
    rng = np.random.default_rng(0)
    bridge, clock = CvBridge(), 0.0
    rclpy.init(domain_id=88)
    node = live_memor_ros.LiveMemorRos()

    def look_around() -> None:
        nonlocal clock
        for _ in range(12):  # another sharp view every 0.4 s
            clock += 0.4
            view = np.kron(rng.integers(0, 255, (36, 64, 3), np.uint8), np.ones((10, 10, 1), np.uint8))
            msg = bridge.cv2_to_imgmsg(view, "bgr8")
            msg.header.stamp.sec, msg.header.stamp.nanosec = int(clock), int(clock % 1 * 1e9)
            node._on_picture(msg)
            time.sleep(0.1)  # the search for the board takes longest on noise

    try:
        look_around()
        assert not added
        node._on_mapping(Bool(data=True))
        took_off = clock
        look_around()
        assert added and min(added) > took_off + 2
        node._on_mapping(Bool(data=False))
        time.sleep(0.1)
        landed = len(added)
        look_around()
        assert len(added) == landed
        node._on_mapping(Bool(data=True))
        again = clock
        look_around()
        assert added[landed:] and added[landed] > again + 2  # it waits for the board in every flight
    finally:
        node.destroy_node()
        rclpy.shutdown()

"""Fresh flights must keep their board-aligned map when streaming turns into latent batches."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rclpy")
from rclpy.time import Time

from localization.live_memor_ros import LiveMemorPlanner, LiveMemorRos, LiveMemorTracker
from localization.room_fix_ros import ROOM_FRAME
from localization.room_map import Place, RoomMap
from localization.seeded_memor import SeededMemorUpdater, Views
from tests.test_live_memor import _memor_views
from tests.test_room_map import camera
from tests.test_room_map_ros import FakeFixPublisher


class CompactWorker:
    """Replay the MLX response after two redundant views have been fused into other anchors."""

    def __init__(self) -> None:
        self.decoded: Views = []

    def consolidate(self, poses: np.ndarray, depths: np.ndarray) -> tuple[list[int], bool]:
        """Keep four geometrically distributed views, e.g. worker.consolidate(poses, depths)."""
        kept = [0, 1, 2, 4]
        self.decoded = [(j, float(i), depths[i], poses[i]) for j, i in enumerate(kept)]
        return kept, True

    def extend_batch(self, pictures: list[np.ndarray], stamps: list[float]) -> Views:
        """Simulate a newly seen wall at fixed depth, e.g. worker.extend_batch(frames, times)."""
        for stamp in stamps:
            pose = camera(0.65, -1.7, 1.0, -20, 10)
            depth = np.full((180, 320), 1.2, np.float32)
            self.decoded.append((len(self.decoded), stamp, depth, pose))
        return list(self.decoded)


def _elsewhere(count: int) -> list[np.ndarray]:
    """Pictures that share nothing with the room, so nothing but the worker says where they are."""
    return list(np.random.default_rng(1).integers(0, 255, (count, 360, 640, 3), np.uint8))


def _calibrated_flight() -> tuple[LiveMemorTracker, LiveMemorPlanner, RoomMap]:
    world = [
        camera(x, y, 1, yaw, dip)
        for x, y, yaw, dip in [
            (-0.3, -1.2, 10, 3),
            (0, -1, 0, 3),
            (0.3, -1.1, -12, 3),
            (0, -2, 0, 35),
            (0.3, -2, 10, 40),
            (-0.4, -2.2, -20, 15),
        ]
    ]
    views = list(_memor_views(world, 0.65))
    tracker = LiveMemorTracker(max_views=10, square_m=0.02)
    assert tracker.update([(i, d, p) for i, (_, d, p) in enumerate(views)], [v[0] for v in views])
    planner = LiveMemorPlanner(square_m=0.02)
    room = planner.rebuild(*tracker.snapshot())
    assert room is not None
    return tracker, planner, room


def test_fresh_extension_tracks_new_views_without_replacing_the_board_frame() -> None:
    tracker, planner, room = _calibrated_flight()
    original = room.places.copy()
    worker = CompactWorker()
    updater = planner.extension(tracker.num_keyframes, tracker.append_aligned, None)
    updater.adopt_live_prefix(worker, 10)
    new = _elsewhere(2)
    batch = [(9.0, new[0], None), (11.0, new[1], None)]
    decoded = worker.extend_batch(new, [9.0, 11.0])
    assert updater.apply_latent_extension(decoded, batch) == 2
    pictures, depths, poses = tracker.snapshot()
    assert len(pictures) == len(room.places) == 8
    np.testing.assert_allclose(room.places[:6], original, atol=0.01)
    np.testing.assert_allclose(planner.to_stored_room(poses[-1]), camera(0.65, -1.7, 1, -20, 10), atol=1e-6)
    assert np.median(depths[-1]) == pytest.approx(1.2, abs=0.1)
    assert tracker.seen_from(poses[-1])


def test_handoff_requires_the_exact_calibrated_camera_count() -> None:
    tracker, planner, room = _calibrated_flight()
    with pytest.raises(ValueError, match="7"):
        planner.extension(7, tracker.append_aligned, None)
    assert tracker.num_keyframes == len(room.pictures) == 6


def test_worker_capacity_counts_latent_rows_even_for_rejected_views() -> None:
    _, _, room = _calibrated_flight()
    updater = SeededMemorUpdater(room, threading.Lock())
    worker = CompactWorker()
    updater.adopt_live_prefix(worker, 6)
    assert updater.ready
    batch = [(12.0, room.pictures[0], np.eye(4)), (13.0, room.pictures[1], np.eye(4))]
    decoded = worker.extend_batch(list(room.pictures[:2]), [12.0, 13.0])
    assert updater.apply_latent_extension(decoded, batch) == 0
    assert not updater.ready
    assert len(room.pictures) == 6


def _finish_batch(updater: SeededMemorUpdater, worker: CompactWorker, busy: threading.Event) -> None:
    loop = threading.Thread(target=updater.run_batches, args=(worker, busy), daemon=True)
    loop.start()
    loop.join(timeout=3)
    if loop.is_alive():
        updater.stop()
        pytest.fail("The three available worker slots should have been consumed by the first batch")
    assert not busy.is_set() and not updater.ready


def test_fresh_batch_reaches_both_cloud_and_saved_room(tmp_path: Path) -> None:
    tracker, planner, room = _calibrated_flight()
    before = room.pictures.copy()
    published: list[RoomMap] = []
    worker, busy = CompactWorker(), threading.Event()
    updater = planner.extension(tracker.num_keyframes, tracker.append_aligned, published.append)
    updater.adopt_live_prefix(worker, 7)
    new = _elsewhere(4)
    for i, image in enumerate(new):
        assert updater.consider(image, 3.0 * i, None, 0)
    _finish_batch(updater, worker, busy)
    assert len(published) == 1
    assert len(published[0].pictures) == tracker.num_keyframes == 9
    saved = RoomMap.load(tmp_path / planner.save(tmp_path))
    np.testing.assert_array_equal(saved.pictures[:6], before)
    np.testing.assert_array_equal(saved.pictures[6:], new[:3])
    np.testing.assert_allclose(saved.places[-1], camera(0.65, -1.7, 1, -20, 10), atol=1e-6)
    np.testing.assert_allclose(saved.depths[-1], 1.2, atol=1e-5)


def test_gap_tracking_uses_floor_coordinates_and_expires_on_loss() -> None:
    from tests.test_room_map import BOARD_WALL, DIVIDER, FLOOR, mapped, see

    _, planner, _ = _calibrated_flight()
    things = [FLOOR, BOARD_WALL, DIVIDER]
    poses = [camera(x, -2.5, 1, 25, 15) for x in (-1.12, -1.08)]
    features = mapped(things, poses)
    start, moved = [see(p, things)[0] for p in poses]
    fix = features.find(start)
    assert fix is not None
    local = fix._replace(matrix=planner.to_live_frame(fix.matrix))
    assert planner.bridge_pose(features, 10.0, start, local) is None
    gap = planner.bridge_pose(features, 10.1, moved, None)
    assert gap is not None
    np.testing.assert_allclose(planner.to_stored_room(gap)[:3, 3], poses[1][:3, 3], atol=0.03)
    assert planner.bridge_pose(features, 10.2, np.zeros_like(moved), None) is None
    assert planner.bridge_pose(features, 11.5, moved, None) is None


def test_a_moved_map_takes_the_anchors_and_the_last_place_along(monkeypatch) -> None:
    tracker, planner, room = _calibrated_flight()
    updater = planner.extension(tracker.num_keyframes, tracker.append_aligned, None)
    fix = Place(tracker.snapshot()[2][0], 40)
    tracker._room._last = 10.0, fix
    backup = planner.gaps
    before, old = room.places.copy(), tracker.snapshot()[2][0]
    aside = np.eye(4)
    aside[0, 3] = 0.3
    monkeypatch.setattr(tracker._links, "settle", lambda depths, places, first: (aside @ places, 1.0))
    assert updater._merge([(_elsewhere(1)[0], room.depths[0], room.places[0])], 0.0) == 1
    assert np.linalg.norm(room.places[:6, :3, 3] - before[:, :3, 3], axis=1) == pytest.approx(0.3 * planner._size)
    np.testing.assert_allclose(updater._poses, room.places[:6])
    np.testing.assert_allclose(tracker._room._last[1].matrix, aside @ old)
    assert planner.gaps is not backup


def test_depth_bridge_uses_only_frames_close_to_the_camera_stamp() -> None:
    from localization.room_map_tracking import RoomPoseBridge

    bridge = RoomPoseBridge()
    bridge.remember_depth(1.0, np.full((2, 2), 1.5, np.float32))
    bridge.remember_depth(1.3, np.full((2, 2), 3.0, np.float32))
    np.testing.assert_array_equal(bridge.depth_near(1.05)[0], np.full((2, 2), 1.5))
    assert bridge.depth_near(1.6)[0] is None


class FreshFixNode(LiveMemorRos):
    """Use the production fix transport with an in-process receiver."""

    def __init__(self, planner: LiveMemorPlanner) -> None:
        self._planner = planner
        self.room_fix_pub = FakeFixPublisher()
        self._standalone, self._mapping, self._trail = True, True, []
        self.drawn = []
        self.trail_pub = SimpleNamespace(publish=self.drawn.append)


def test_temporary_room_fix_is_labelled_and_does_not_replace_a_direct_match() -> None:
    tracker, planner, _ = _calibrated_flight()
    node = FreshFixNode(planner)
    direct, gap = tracker.snapshot()[2][:2]
    node._publish_standalone_fix(Time(seconds=1).to_msg(), 1.0, None, gap)
    assert node.room_fix_pub.stream.latest.source == "live"
    node._publish_standalone_fix(Time(seconds=2).to_msg(), 2.0, direct, gap)
    match = node.room_fix_pub.stream.latest
    assert match.source == "memor"
    np.testing.assert_allclose(match.position, planner.to_stored_room(direct)[:3, 3])
    node._publish_standalone_fix(Time(seconds=3).to_msg(), 3.0, None)
    assert node.room_fix_pub.stream.latest is None
    assert len(node.drawn) == 2 and node.drawn[-1].markers[0].header.frame_id == ROOM_FRAME
    np.testing.assert_allclose(node._trail[-1].position, match.position)  # what it draws is what it flies by

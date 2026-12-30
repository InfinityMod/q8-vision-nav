"""Known camera motion and rejected observations for the RGB tracking bridge."""

import math

import numpy as np
import pytest

pytest.importorskip("rclpy")
from explore import RoomFix, _Pose3D
from localization.live_memor_ros import LiveMemorTracker
from localization.room_map import Place, RoomMap
from localization.room_map_tracking import LandmarkFlow, SteadyPlace
from tests.test_room_map import BOARD_WALL, DIVIDER, FLOOR, camera, mapped, see

SCENE = [FLOOR, BOARD_WALL, DIVIDER]


@pytest.fixture(scope="module")
def locked_view() -> tuple[np.ndarray, Place]:
    cameras = [camera(x, -2.5, 1, 25, 15) for x in (-1.12, -1.08, -1.15)]
    room: RoomMap = mapped(SCENE, cameras)
    picture = see(cameras[0], SCENE)[0]
    fix = room.find(picture)
    assert fix is not None
    return picture, fix


def test_recover_motion_from_saved_map_inliers_without_new_depth(locked_view: tuple[np.ndarray, Place]) -> None:
    tracker = LandmarkFlow()
    tracker.anchor(10.0, *locked_view)
    for i in range(1, 5):
        expected = camera(-1.12 + 0.02 * i, -2.5 + 0.01 * i, 1.0, 25 - 0.45 * i, 15)
        pose = tracker.track(10 + 0.07 * i, see(expected, SCENE)[0])
        assert pose is not None
        assert np.linalg.norm(pose[:3, 3] - expected[:3, 3]) < 0.035
        assert np.dot(pose[:3, 2], expected[:3, 2]) > np.cos(np.radians(1))


def test_flow_requires_a_recent_anchor_and_paired_frames(locked_view: tuple[np.ndarray, Place]) -> None:
    picture, fix = locked_view
    tracker = LandmarkFlow()
    assert tracker.track(9.9, picture) is None
    tracker.anchor(10, picture, fix)
    assert tracker.track(10, picture) is None
    assert tracker.track(10.08, picture) is not None
    assert tracker.track(10.5, picture) is None
    tracker.anchor(11.0, picture, fix)
    for i in range(1, 11):
        assert tracker.track(11.0 + i / 10, picture) is not None
    assert tracker.track(12.05, picture) is None


def test_flow_cannot_coast_over_missing_features_or_bad_depth(locked_view: tuple[np.ndarray, Place]) -> None:
    picture, fix = locked_view
    tracker = LandmarkFlow()
    tracker.anchor(5, picture, fix)
    assert tracker.track(5.07, np.zeros_like(picture)) is None
    assert tracker.track(5.13, picture) is None
    tracker.anchor(6, picture, fix._replace(inlier_depths=None))
    assert tracker.track(6.07, picture) is None
    tracker.anchor(7, picture, fix._replace(inlier_depths=np.zeros_like(fix.inlier_depths)))
    assert tracker.track(7.07, picture) is None


def test_new_map_fix_resets_the_motion_reference(locked_view: tuple[np.ndarray, Place]) -> None:
    picture, fix = locked_view
    tracker = LandmarkFlow()
    tracker.anchor(1.0, picture, fix)
    moved = fix.matrix.copy()
    moved[0, 3] += 0.75
    tracker.anchor(1.1, picture, fix._replace(matrix=moved))
    pose = tracker.track(1.17, picture)
    assert pose is not None
    np.testing.assert_allclose(pose, moved, atol=1e-4)


def test_impossible_camera_jump_loses_the_track(locked_view: tuple[np.ndarray, Place]) -> None:
    picture, fix = locked_view
    tracker = LandmarkFlow()
    tracker.anchor(1.0, picture, fix)
    jumped = see(camera(-0.88, -2.5, 1, 25, 15), SCENE)[0]
    assert tracker.track(1.02, jumped) is None
    assert tracker.track(1.09, picture) is None


def test_a_wrong_place_hardly_moves_a_flying_drone_and_a_corrected_map_soon_does(monkeypatch) -> None:
    """In a test flight places 0.3 to 1.4 m off for a picture or two pushed the drone, although the pictures stood still."""
    room = mapped(SCENE, [camera(x, -2.5, 1, 25, 15) for x in (-1.12, -1.08, -1.15)])
    tracker = LiveMemorTracker(room=room)
    tracker._pictures = list(room.pictures)
    room._features = [room._landmarks(*view) for view in zip(room.pictures, room.depths, room.places)]
    off = np.zeros(26)
    off[7] = 0.07  # the usual unrest
    off[8] = 0.6  # one wrong place
    off[14:] = 0.4  # new views moved the map
    missed = []
    for i, error in enumerate(off):
        true = camera(-1.12 + 0.02 * i, -2.5, 1.0, 25 - 0.4 * i, 15)  # 0.25 m/s
        picture = see(true, SCENE)[0]
        fix = room.find(picture)
        assert fix is not None
        said = true.copy()
        said[1, 3] -= error
        monkeypatch.setattr(room, "follow", lambda *_, fix=fix, said=said, **__: fix._replace(matrix=said))
        place = tracker.track(picture, 10 + 0.08 * i)
        assert place is not None
        missed.append(float(np.linalg.norm(place[:3, 3] - true[:3, 3])))
    assert max(missed[:8]) < 0.03  # it does not lag behind the flight
    assert max(missed[8:14]) < 0.12
    assert max(np.diff(missed)) < 0.12
    assert abs(missed[-1] - 0.4) < 0.06


def test_wrong_first_places_after_a_loss_do_not_pull_the_drone(monkeypatch) -> None:
    room = mapped(SCENE, [camera(x, -2.5, 1, 25, 15) for x in (-1.12, -1.08, -1.15)])
    tracker = LiveMemorTracker(room=room)
    tracker._pictures = list(room.pictures)
    here = camera(-1.12, -2.5, 1, 25, 15)
    picture = see(here, SCENE)[0]
    fix = room.find(picture)
    wrong = here.copy()
    wrong[1, 3] -= 0.6
    # Two wrong matches agree with each other, so follow() believes the second one.
    said = iter([here] * 10 + [None] * 30 + [wrong] * 2 + [here] * 10)
    find = lambda *_: None if (place := next(said)) is None else fix._replace(matrix=place)  # noqa: E731
    monkeypatch.setattr(room, "find", find)
    monkeypatch.setattr(room, "nearest", lambda *_: None)
    room._last = room._maybe = None
    pose, before = _Pose3D(), None
    for i in range(52):
        now = 10 + 0.08 * i
        place = tracker.track(picture, now, allow_global=not tracker.locked)
        seen = None if place is None else RoomFix(now, tuple(place[:3, 3]), (place[0, 2], place[1, 2]), None)
        pose.observe(None if seen is None else seen.confirmed_by(before), 1.0, 0.0)
        before = seen
        if pose.fix is not None and i > 41:
            assert math.dist((pose.x.value, pose.y.value, pose.z.value), here[:3, 3]) < 0.05
    assert pose.fix is not None


def test_the_place_goes_slowly_after_small_corrections_and_at_once_after_far_ones() -> None:
    """Explore keeps its spot when the place jumps far, but flies after one that glides there."""
    blank, steady = np.zeros((360, 640, 3), np.uint8), SteadyPlace()  # nothing to follow in the pictures
    here = camera(0, -2, 1, 0)

    def at(i: int, off: float) -> float:
        said = here.copy()
        said[0, 3] += off
        return float(steady.at(10 + 0.1 * i, blank, Place(said, 30), None)[0, 3])

    assert [at(i, 0.0) for i in range(8)][-1] == 0.0
    assert at(8, 0.5) == pytest.approx(0.1)  # 1 m/s
    for i in range(9, 14):
        at(i, 0.0)
    far = [at(i, 1.5) for i in range(14, 20)]
    assert far[:3] == [0.0] * 3 and far[-1] == 1.5

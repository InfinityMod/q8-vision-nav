"""Headless tests of the Q8 dashboard on both sides of the live/replay boundary."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

pytest.importorskip("rclpy")
from cv_bridge import CvBridge

from board_hold import Calibration, Sighting, Sticks
from explore import Advice, Explorer, Moved, RoomFix, display_fix
from flight_dashboard import FlightDashboard, FlightReadout
from mac_teleop import Pilot
from ros_link import RosLink


class ScreenText:
    """Capture the captions OpenCV is asked to draw without requiring an active desktop."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.lines: list[str] = []
        monkeypatch.setattr(cv2, "putText", self.write)

    def write(self, image: np.ndarray, text: str, *style: object) -> np.ndarray:
        self.lines.append(text)
        return image

    def read(self) -> str:
        caption = "\n".join(self.lines)
        self.lines.clear()
        return caption


class OfflineDepthLink(RosLink):
    """Use the real ROS image conversion without opening a network connection."""

    def __init__(self) -> None:
        self.delivered: tuple[float, np.ndarray] | None = None

    def _measured(self, stamp: float, metres: np.ndarray) -> None:
        self.delivered = stamp, metres


@pytest.fixture
def view() -> FlightReadout:
    fix = RoomFix(10.0, (0.0, 0.1, 0.8), (0.0, 1.0), (1.0, 2.0), 0.85, 0.61, pose_ok=True)
    advice = Advice(0.5, 0.0, "ok", 1, 1.91, fix=fix)
    return FlightReadout(10.1, "LIVE", advice, None, Sticks(yaw=-0.2), "exploring", "key 'x' received")


def test_ros_depth_reaches_both_dashboards_and_tracker_without_drawing_on_inputs(view: FlightReadout) -> None:
    msg = CvBridge().cv2_to_imgmsg(np.array([[250, 0, 3500]], np.uint16), encoding="16UC1")
    msg.header.stamp.sec, msg.header.stamp.nanosec = 10, 50_000_000
    link = OfflineDepthLink()
    link._on_depth(msg)
    camera = np.full((360, 640, 3), 77, np.uint8)
    live = FlightDashboard(live=True).render(camera, link.latest_depth, view)
    replay = FlightDashboard(live=False).render(camera, link.latest_depth, view)
    assert live.shape == replay.shape == (360, 1280, 3)
    np.testing.assert_array_equal(live[35:320], replay[35:320])
    assert live[185, 680, 2] > live[185, 680, 0] and live[185, 1240, 2] < live[185, 1240, 0]
    assert not live[185, 960].any()
    assert np.all(camera == 77)
    assert link.delivered is not None and link.delivered[0] == pytest.approx(10.05)
    np.testing.assert_allclose(link.delivered[1], [[0.25, 0.0, 3.5]])


def test_live_shortcuts_cannot_be_mistaken_for_playback(view: FlightReadout, monkeypatch: pytest.MonkeyPatch) -> None:
    screen = ScreenText(monkeypatch)
    frame = np.zeros((360, 640, 3), np.uint8)
    FlightDashboard(live=True).render(frame, None, view)
    live = screen.read()
    assert "[SPACE] E-STOP" in live and "[G] land" in live and "[X] explore" in live
    assert "key 'x' received" in live and "y=-0.20" in live
    assert "z=0.80m" in live and "clr=0.61m" in live and "route=YES" in live and "ahead=1.91m" in live
    FlightDashboard(live=False).render(frame, None, replace(view, title="PAUSED"))
    replay = screen.read()
    assert "PAUSED" in replay and "[SPACE] pause" in replay and "[R] restart" in replay
    assert "E-STOP" not in replay and "key 'x' received" not in replay


def test_lock_counts_camera_frames_once_and_expires_old_fixes(
    view: FlightReadout, monkeypatch: pytest.MonkeyPatch
) -> None:
    screen = ScreenText(monkeypatch)
    dashboard = FlightDashboard(live=True)
    frame = np.zeros((360, 640, 3), np.uint8)
    for _ in range(4):
        dashboard.render(frame, None, view)
    assert "LOCK: MEMOR (100%)" in screen.read()
    dashboard.render(frame.copy(), None, replace(view, now=10.8))
    captions = screen.read()
    assert "LOCK: LOST (50%)" in captions and "z=-" in captions
    assert "route=YES" not in captions


def test_vo_bridge_is_visible_but_does_not_count_as_a_map_match(
    view: FlightReadout, monkeypatch: pytest.MonkeyPatch
) -> None:
    screen = ScreenText(monkeypatch)
    moved = Moved(10, 0, 0, 0, path=(0.0, 0.0, 1.0, 0.0))
    tracker = Explorer(moved, Calibration(), Sticks())
    tracker.localize(view.advice.fix)
    tracker.look(moved._replace(time=10.1, path=(0.0, 0.02, 1.0, 0.0)))
    tracker.localize(None)
    without_match = view.advice._replace(fix=None)
    readout = replace(view, advice=without_match, explorer=tracker)
    FlightDashboard(live=True).render(np.zeros((360, 640, 3), np.uint8), None, readout)
    assert "LOCK: VO (0%)" in screen.read()
    assert display_fix(11.0, without_match, tracker) is None


def test_old_depth_and_frozen_video_are_distinct(view: FlightReadout, monkeypatch: pytest.MonkeyPatch) -> None:
    screen = ScreenText(monkeypatch)
    dashboard = FlightDashboard(live=True, depth_timeout_s=0.8)
    frame = np.zeros((360, 640, 3), np.uint8)
    depth = (9.5, np.ones((4, 4), np.float32))
    assert dashboard.render(frame, depth, view)[150, 780].any()
    assert "stale" not in screen.read()
    assert not dashboard.render(frame, depth, replace(view, now=10.4))[150, 780].any()
    assert "Depth stale" in screen.read()
    dashboard.render(frame, depth, replace(view, now=10.7))
    captions = screen.read()
    assert "VIDEO STALE" in captions and "LOCK: LOST" in captions


def test_keyboard_warning_works_even_before_video(view: FlightReadout, monkeypatch: pytest.MonkeyPatch) -> None:
    screen = ScreenText(monkeypatch)
    panel = FlightDashboard(live=True).render(None, None, replace(view, in_front=False))
    captions = screen.read()
    assert "CLICK HERE: KEYS DO NOT WORK" in captions and "Waiting for video" in captions
    assert tuple(panel[190, 5]) == (0, 0, 255)
    assert "MAP STOPPED" not in captions
    FlightDashboard(live=True).render(None, None, replace(view, map_stopped=True))
    captions += screen.read()
    assert "MAP STOPPED" in captions
    assert "[SPACE] E-STOP" in captions and "LOCK: MEMOR" not in captions


def test_manual_view_and_nonmetric_fallback(view: FlightReadout, monkeypatch: pytest.MonkeyPatch) -> None:
    screen = ScreenText(monkeypatch)
    dashboard = FlightDashboard(live=True)
    frame = np.zeros((360, 640, 3), np.uint8)
    manual = replace(view, advice=None)
    assert dashboard.render(frame, None, manual, depth_name=None).shape == frame.shape
    panel = dashboard.render(frame, (10.0, np.full((2, 2), 128, np.uint8)), manual, depth_name="Relative depth")
    captions = screen.read()
    assert "Relative depth" in captions and panel[150, 930].any()
    assert "[X] explore" not in captions and "0.25 m" not in captions and "LOCK" not in captions


def test_live_title_follows_mode_and_board_age() -> None:
    pilot = Pilot()
    board = Sighting(10.0, 1.4, 0.0, 0.0, 0.0)
    assert pilot.dashboard_title(10.2, board) == "LIVE | MANUAL | board 1.40 m"
    pilot.took_off = 0.0
    pilot.explore(Moved(11, 0.0, 0.0, 0.0), 11)
    assert pilot.dashboard_title(11.0, board) == "LIVE | EXPLORE ON | no board"
    pilot.pause()
    assert "EXPLORE PAUSED" in pilot.dashboard_title(11.0, None)


def test_unconfirmed_match_does_not_display_a_route(view: FlightReadout, monkeypatch: pytest.MonkeyPatch) -> None:
    screen = ScreenText(monkeypatch)
    candidate = view.advice.fix._replace(pose_ok=False)
    readout = replace(view, advice=view.advice._replace(fix=candidate))
    FlightDashboard(live=True).render(np.zeros((360, 640, 3), np.uint8), None, readout)
    captions = screen.read()
    assert "LOCK: LOST" in captions and "z=-" in captions and "route=no" in captions

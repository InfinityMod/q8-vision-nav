"""One display for Q8 flights and recordings. Feed FlightDashboard.render a FlightReadout and camera snapshots.

Only the window owns keyboard input. Drawing never steps the pilot or writes into a camera or depth buffer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from board_hold import Sticks
from explore import Advice, Explorer, RoomFix, display_fix

_INK = (16, 18, 24)
_WHITE = (235, 235, 235)
_RED = (80, 90, 245)
_GREEN = (80, 235, 120)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class FlightReadout:
    """Values from one control tick. Example: FlightReadout(now, "MANUAL", None, None, sent, pilot.message)."""

    now: float
    title: str
    advice: Advice | None
    explorer: Explorer | None
    sticks: Sticks | None
    message: str
    command: str = ""
    in_front: bool = True
    map_stopped: bool = False


def _line(
    panel: np.ndarray, text: str, y: int, color: tuple[int, int, int] = _WHITE, scale: float = 0.52, weight: int = 1
) -> None:
    # Fit the whole message, including the recovery key at the end of long pilot warnings.
    (width, _), _baseline = cv2.getTextSize(text, _FONT, scale, weight)
    scale *= min(1.0, max(1, panel.shape[1] - 22) / max(1, width))
    cv2.putText(panel, text, (10, y), _FONT, scale, color, weight, cv2.LINE_AA)


def _depth_colors(depth: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if depth.dtype == np.uint8:
        colored = cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)
    else:
        clipped = np.clip(depth, 0.25, 3.5)
        norm = ((1.0 - (clipped - 0.25) / 3.25) * 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        colored[depth <= 0.05] = 0
    return cv2.resize(colored, size, interpolation=cv2.INTER_NEAREST)


def _distances(fix: RoomFix | None, advice: Advice) -> str:
    info = "z=- | clr=- | route=no"
    if fix is not None:
        z = f"z={fix.position[2]:.2f}m"
        if fix.target_z is not None:
            z += f" (tz={fix.target_z:.2f})"
        clearance = f"clr={fix.clearance:.2f}m" if fix.clearance is not None else "clr=-"
        info = f"{z} | {clearance} | route={'YES' if fix.target is not None else 'no'}"
    if advice.why != "stale depth" and math.isfinite(advice.ahead):
        return f"{info} | ahead={advice.ahead:.2f}m"
    return f"{info} | ahead=-"


def _instruments(left: np.ndarray, view: FlightReadout, fix: RoomFix | None, percentage: float) -> None:
    # Top translucent banner on left view
    offset = 0 if view.advice is not None else 48
    banner = left[: 123 - offset]
    cv2.addWeighted(np.full_like(banner, _INK), 0.72, banner, 0.28, 0, banner)
    _line(left, view.title, 22, scale=0.56)
    if view.advice is not None:
        source = fix.source.upper() if fix else "LOST"
        color = _RED if source == "LOST" else _GREEN if source == "MEMOR" else (240, 180, 60)
        _line(left, f"LOCK: {source} ({percentage:.0f}%) | why: {view.advice.why}", 46, color, 0.56, 2)
        _line(left, _distances(fix, view.advice), 70)
    _line(left, f"CTRL: {view.message or '-'}", 94 - offset, (120, 230, 255))
    sticks = view.sticks
    if sticks is not None:
        line = f"sticks r={sticks.roll:+.2f} p={sticks.pitch:+.2f} t={sticks.throttle:+.2f} y={sticks.yaw:+.2f}"
        if view.explorer is not None:
            line += f" | trim={view.explorer.drift.throttle:+.3f}"
        _line(left, line, 114 - offset, (195, 205, 215), 0.45)


def _flight_warnings(left: np.ndarray, view: FlightReadout, stale: bool) -> None:
    h, w = left.shape[:2]
    left[-34:] = _INK
    _line(left, view.command, h - 11, _GREEN, 0.61, 2)
    if stale:
        left[124:154] = (0, 0, 190)
        _line(left, "VIDEO STALE - last camera frame", 145, _WHITE, 0.56, 2)
    if view.map_stopped:
        left[154:184] = (0, 0, 190)
        _line(left, "MAP STOPPED: explore has no new map. G lands", 175, _WHITE, 0.56, 2)
    if not view.in_front:
        cv2.rectangle(left, (0, h // 2 - 25), (w, h // 2 + 60), (0, 0, 255), -1)
        _line(left, "CLICK HERE: KEYS DO NOT WORK", h // 2 + 26, _WHITE, 1.15, 3)


class FlightDashboard:
    """Keep lock statistics per camera frame. Example: panel = FlightDashboard(live=True).render(bgr, depth, view)."""

    def __init__(self, *, live: bool, depth_timeout_s: float = 0.5) -> None:
        self._live = live
        self._depth_timeout_s = depth_timeout_s
        self._frame: np.ndarray | None = None
        self._frame_at = -math.inf
        self._frames = self._locks = 0

    def _keys(self, explore: bool) -> str:
        if not self._live:
            return "[SPACE] pause   [ / ] seek 10s   [R] restart   [Q] quit"
        modes = "[X] explore  [P] pause  " if explore else ""
        return f"[SPACE] E-STOP  [G] land  {modes}[B] board  [Q] quit"

    def _depth_panel(
        self, size: tuple[int, int], sample: tuple[float, np.ndarray] | None, view: FlightReadout, name: str
    ) -> np.ndarray:
        w, h = size
        if sample is None or not sample[1].size or not 0 <= view.now - sample[0] <= self._depth_timeout_s:
            right = np.zeros((h, w, 3), dtype=np.uint8)
            status = "Depth stale" if sample is not None else "Waiting for depth..."
            _line(right, status, h // 2, (160, 160, 160), 0.7, 2)
        else:
            right = _depth_colors(sample[1], size)
            if sample[1].dtype != np.uint8:
                name += "  |  0.25 m red  ->  3.5 m blue"
        # Depth header
        right[:32] = right[-34:] = _INK
        _line(right, name, 22, scale=0.55)
        _line(right, self._keys(view.advice is not None), h - 11, scale=0.48)
        return right

    def _observe(self, frame: np.ndarray | None, view: FlightReadout) -> tuple[RoomFix | None, bool]:
        if frame is None:
            return None, False
        fix = display_fix(view.now, view.advice, view.explorer)
        if frame is not self._frame:
            self._frame, self._frame_at = frame, view.now
            self._frames += 1
            # A VO bridge keeps the pose moving without adding a successful map match.
            self._locks += int(fix is not None and fix.source != "vo")
        if self._live and view.now - self._frame_at > 0.5:
            return None, True
        return fix, False

    def render(
        self,
        frame: np.ndarray | None,
        depth: tuple[float, np.ndarray] | None,
        view: FlightReadout,
        *,
        depth_name: str | None = "MoGe-2 metric depth",
    ) -> np.ndarray:
        """Render a snapshot. Example: dashboard.render(drone.latest_frame, link.latest_depth, view)."""
        fix, stale = self._observe(frame, view)
        left = frame.copy() if frame is not None else np.zeros((360, 640, 3), dtype=np.uint8)
        _instruments(left, view, fix, 100 * self._locks / max(1, self._frames))
        if frame is None:
            _line(left, "Waiting for video...", left.shape[0] // 2, scale=0.7)
        if self._live:
            _flight_warnings(left, view, stale)
        if depth_name is None:
            return left
        right = self._depth_panel((left.shape[1], left.shape[0]), None if stale else depth, view, depth_name)
        return np.hstack([left, right])

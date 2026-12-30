"""Hold the drone in front of localization/checkerboard.pdf and learn from it. Used by mac_teleop.py.

BoardWatcher finds the board, BoardHold turns what it sees into small stick movements. Neither sends anything:
mac_teleop.py decides whether the sticks go to the drone, and any flight key takes over.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

GRID = (9, 6)  # inner corners of the 10 x 7 board
SQUARE_M = 0.017  # side of one square when the PDF is printed at full size; the room map takes its metres from it
CALIBRATION_FILE = Path(__file__).with_name("calibration.json")


class Sticks(NamedTuple):
    """Fractions of full deflection: right, forward, up, turn right."""

    roll: float = 0.0
    pitch: float = 0.0
    throttle: float = 0.0
    yaw: float = 0.0


class Sighting(NamedTuple):
    time: float
    distance: float  # m
    right: float  # m, how far right of the picture's centre the board is
    below: float  # m, how far below the picture's centre the board is
    turn: float  # rad, camera turned right of facing the board squarely


class Tilt:
    """How far the camera dips because the drone flies forward: things in the picture then rise without any climb.

    Uncorrected, forward and up stick rocked each other until the board was lost in a test flight.
    """

    PER_STICK, AFTER_S = 0.42, 0.28  # rad at full stick and until it shows, fitted to two flights (correlation 0.9)

    def __init__(self):
        self._sent: deque = deque(maxlen=400)  # some seconds

    def sent(self, now: float, pitch: float):
        self._sent.append((now, pitch))

    def at(self, stamp: float) -> float:
        """rad, in a picture taken at this time."""
        return self.PER_STICK * next((pitch for now, pitch in reversed(self._sent) if now <= stamp - self.AFTER_S), 0.0)


class BoardFinder:
    FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    # no FAST_CHECK: in flight it rejected 7 of 10 pictures that show the board
    PAPER = np.array([(0, 0), (0.210, 0), (0.210, 0.297), (0, 0.297)])  # m, A4
    SQUARES = 4.0  # of _saddles on a sheet that is cut off
    ALIKE = 0.65  # to 4 x 4 printed squares: cut-off boards reach 0.78 to 0.92, windows on a monitor at most 0.49
    CELL, RIM = 17, 10  # pixels: a square of _printed and the white around its board

    def __init__(self, square_m: float, hfov_deg: float):
        self._square = square_m
        self._board = (np.mgrid[: GRID[0], : GRID[1]].T.reshape(-1, 2) - (np.array(GRID) - 1) / 2) * square_m
        cells = (np.indices((GRID[1] + 1, GRID[0] + 1)).sum(axis=0) % 2 * 255).astype(np.uint8)
        printed = np.pad(np.kron(cells, np.ones((self.CELL, self.CELL), np.uint8)), self.RIM, constant_values=255)
        self._printed = cv2.GaussianBlur(printed, (0, 0), 4)  # as soft as a picture from 3 m
        self._focal_ratio = 0.5 / math.tan(math.radians(hfov_deg) / 2)
        self._last: np.ndarray | None = None
        self._last_time = self._found_time = 0.0
        self._gray: np.ndarray | None = None  # the picture before this one
        self._seen: Sighting | None = None
        self._edge: tuple[float, float, float] | None = None  # like cut_off, seen in one picture only
        self.cut_off: tuple[float, float, float] | None = None  # time, and how far right and below the middle (-1 to 1)

    @staticmethod
    def _paper_light(bgr: np.ndarray) -> np.ndarray:
        """Blue, because wood has almost none. Lamp light has none either: there green still shows the paper."""
        blue, green = bgr[:, :, 0], bgr[:, :, 1]
        return cv2.GaussianBlur(blue if 3 * blue.mean() > green.mean() else green, (0, 0), 1)

    @staticmethod
    def _saddles(gray: np.ndarray) -> np.ndarray:
        """High where dark and bright squares meet at their corners."""
        soft = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)
        xx, yy, xy = (cv2.Sobel(soft, cv2.CV_32F, *order) for order in ((2, 0), (0, 2), (1, 1)))
        return np.sqrt(np.maximum(0, xy * xy - xx * yy))

    def _find_cut_off(self, bgr: np.ndarray, stamp: float):
        """A white sheet with squares on it that the picture's edge cuts off: too little to measure, enough to turn to.

        Counts from the second picture that shows it in the same place: a desk or monitor can look like it for a moment.
        """
        blue = self._paper_light(bgr)
        bright = cv2.adaptiveThreshold(blue, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 151, -12)
        outlines, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        high, wide = blue.shape
        saddles, best, edge = None, self.SQUARES, None
        for outline in outlines:
            x, y, w, h = cv2.boundingRect(outline)
            side, low, top = x < 4 or x + w > wide - 4, y + h > high - 4, y < 4
            if (top and (side or not 0.6 * w < h < 1.4 * w)) or (side and not low and w > 0.75 * h) or (not side and w < 50):
                continue  # not what is left of an upright A4 sheet
            if not (side or low or top) or not 25 < w < 200 or not 25 < h < 280 or cv2.contourArea(cv2.convexHull(outline)) < 0.75 * w * h:
                continue
            saddles = self._saddles(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) if saddles is None else saddles
            inside = saddles[y : y + h, x : x + w]
            size = min(30, w, h)
            squares = cv2.blur(inside, (size, size)).max()
            # the uncut side of the A4 sheet tells how large a square is; with both cut it is at least this
            if side and (low or top):
                sizes = [max(h * 17 / 297, w * 17 / 210) * more for more in (1, 1.25, 1.5)]
            else:
                sizes = [h * 17 / 297 if side else w * 17 / 210]
            if squares > best and self._printed_on(bgr[y : y + h, x : x + w, 1], sizes) > self.ALIKE:
                best, edge = squares, (stamp, (2 * x + w) / wide - 1, (2 * y + h) / high - 1)
        if edge is None:
            return
        before, self._edge = self._edge, edge
        if before is not None and stamp - before[0] < 0.5 and max(abs(a - b) for a, b in zip(edge[1:], before[1:])) < 0.4:
            self.cut_off = edge

    @staticmethod
    def _printed_on(sheet: np.ndarray, sizes: list[float]) -> float:
        """How much some part of the sheet looks like 4 x 4 squares of about one of these sizes in pixels."""
        soft, best = cv2.GaussianBlur(sheet, (0, 0), 0.7), 0.0
        for size in (size * more for size in sizes for more in (0.9, 1.0, 1.1)):
            cells = (np.arange(max(6, round(4 * size))) / size).astype(int)
            if len(cells) > min(sheet.shape):
                continue
            squares = ((cells[:, None] + cells) % 2 * 255).astype(np.uint8)
            squares = cv2.GaussianBlur(squares, (0, 0), max(0.7, size / 5))
            best = max(best, float(np.abs(cv2.matchTemplate(soft, squares, cv2.TM_CCOEFF_NORMED)).max()))
        return best

    @classmethod
    def _checkered(cls, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Corners of the part of the picture that looks most like a checkerboard. Wood and ribbed surfaces have none."""
        saddles = cls._saddles(gray)
        _, _, _, (x, y) = cv2.minMaxLoc(cv2.blur(saddles, (50, 50)))
        near = cv2.blur(saddles, (40, 40))  # wider than the largest square, or the board falls apart
        if near[y, x] < 1.5:
            return None
        _, labels, boxes, _ = cv2.connectedComponentsWithStats((near > 0.35 * near[y, x]).astype(np.uint8))
        left, top, width, height, _ = boxes[labels[y, x]]
        margin = 0.25 * max(width, height) + 8
        return np.array([left - margin, top - margin]), np.array([left + width + margin, top + height + margin])

    def _on_paper(self, bgr: np.ndarray, stamp: float) -> np.ndarray | None:
        """Corners of the board on its white sheet: works from 3 m, where a square is only 6 pixels wide."""
        blue = self._paper_light(bgr)
        bright = cv2.adaptiveThreshold(blue, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 151, -12)
        outlines, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        way = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        for outline in outlines:
            hull = cv2.convexHull(outline)
            sheet = cv2.approxPolyDP(hull, 0.05 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float32)
            if len(sheet) != 4 or cv2.contourArea(sheet) < 1500:
                continue
            if sheet.min() < 3 or np.any(sheet > np.array(blue.shape[::-1]) - 4):  # cut off: its shape is unknown
                continue
            sheet = np.roll(sheet, -sheet.sum(axis=1).argmin(), axis=0)  # upright: from the top left corner clockwise
            top, right, bottom, left = np.linalg.norm(sheet - np.roll(sheet, -1, axis=0), axis=1)
            if not 1 < (left + right) / (top + bottom) < 2:
                continue
            flat = (self.PAPER * self.CELL / self._square + 2 * self.RIM).astype(np.float32)
            view = cv2.getPerspectiveTransform(flat, sheet)
            size = (int(flat[2, 0]) + 2 * self.RIM, int(flat[2, 1] * 0.7))
            # green: red is overexposed, blue is coarse
            upper = cv2.warpPerspective(bgr[:, :, 1], view, size, flags=way)
            _, first, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(upper, self._printed, cv2.TM_CCOEFF_NORMED))
            if first < 0.3:  # a rug or a screen: spares the slow fit
                continue
            place = np.array([[1, 0, x], [0, 1, y]], np.float32)
            stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4)
            try:
                _, place = cv2.findTransformECC(self._printed, upper, place, cv2.MOTION_AFFINE, stop, None, 5)
                board = cv2.warpAffine(upper, place, self._printed.shape[::-1], flags=way)
                inside = (slice(self.RIM, -self.RIM),) * 2  # any dark block on white resembles the whole print
                alike = cv2.matchTemplate(board[inside], self._printed[inside], cv2.TM_CCOEFF_NORMED)[0, 0]
                if alike < 0.35 or np.abs(np.linalg.norm(place[:, :2], axis=0) - 1).max() > 0.1:
                    continue
                place = np.vstack((place, [0, 0, 1])).astype(np.float32)
                sharp = alike > 0.92
                if sharp:
                    _, place = cv2.findTransformECC(self._printed, upper, place, cv2.MOTION_HOMOGRAPHY, stop, None, 5)
            except cv2.error:  # nothing like the board there
                continue
            printed = (self._board / self._square + (np.array(GRID) + 1) / 2) * self.CELL + self.RIM - 0.5
            corners = cv2.perspectiveTransform(printed[None], view @ place)[0]
            if sharp:
                self._found_time = stamp
                return corners
            plain = np.column_stack((printed, np.ones(len(printed))))
            return plain @ np.linalg.lstsq(plain, corners, rcond=None)[0]  # without the perspective: blurred, it is noise
        return None

    def _corners(self, gray: np.ndarray, stamp: float) -> np.ndarray | None:
        """Searches only where the board was or may be: a whole picture without a board takes up to 2 s."""
        places = []
        if self._last is not None and abs(stamp - self._last_time) < 0.5:
            low, high = self._last.min(axis=0), self._last.max(axis=0)
            margin = 0.8 * (high - low).max()
            places.append((low - margin, high + margin))
        places.append(self._checkered(gray))
        for place in places:
            if place is None:
                continue
            left, top = np.maximum(place[0], 0).astype(int)
            right, bottom = np.minimum(place[1], (gray.shape[1], gray.shape[0])).astype(int)
            scale = min(2.0, max(1.0, 300 / (right - left)))
            image = cv2.resize(gray[top:bottom, left:right], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            found, corners = cv2.findChessboardCorners(image, GRID, flags=self.FLAGS)
            if found:
                stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
                corners = cv2.cornerSubPix(image, corners, (3, 3), (-1, -1), stop).reshape(-1, 2)
                # resize keeps the picture's edges in place, not the centres of its first pixels
                corners = (corners + 0.5) / scale - 0.5 + (left, top)
                if corners[0, 0] > corners[GRID[0] - 1, 0]:  # the board looks the same upside down
                    corners = corners[::-1].copy()
                self._found_time = stamp
                return corners
        return self._follow(gray) if 0 <= stamp - self._found_time < 1.5 else None

    def _follow(self, gray: np.ndarray) -> np.ndarray | None:
        """Where the corners of the last picture went: works when the board is blurred or partly out of the picture."""
        if self._last is None or self._gray is None or self._gray.shape != gray.shape:
            return None
        flow = {"winSize": (25, 25), "maxLevel": 4}
        old = self._last.astype(np.float32)
        new, ok, _ = cv2.calcOpticalFlowPyrLK(self._gray, gray, old, None, **flow)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self._gray, new, None, **flow)
        inside = np.all((new > 3) & (new < np.array(gray.shape[::-1]) - 3), axis=1)
        good = (ok.ravel() == 1) & (ok_back.ravel() == 1) & inside & (np.linalg.norm(back - old, axis=1) < 1.5)
        if good.sum() < 12:
            return None
        view, fits = cv2.findHomography(self._board[good], new[good], cv2.RANSAC, 3.5)
        if view is None or fits.sum() < max(12, 0.6 * good.sum()):
            return None
        return cv2.perspectiveTransform(self._board[None].astype(np.float64), view)[0]

    def find(self, bgr: np.ndarray, stamp: float) -> Sighting | None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        found_before = self._found_time
        corners = self._on_paper(bgr, stamp)
        if corners is None:
            corners = self._corners(gray, stamp)
        seen = None if corners is None else self._sighting(corners, gray.shape, stamp)
        if seen is None:  # the next picture follows from the last good one, not from this smeared one
            self._found_time = found_before
            self._find_cut_off(bgr, stamp)
            return None
        self._gray, self._last, self._last_time, self._seen = gray, corners, stamp, seen
        return seen

    def _sighting(self, corners: np.ndarray, shape: tuple[int, int], stamp: float) -> Sighting | None:
        height, width = shape
        rays = (corners - (width / 2, height / 2)) / (self._focal_ratio * width)
        view, _ = cv2.findHomography(self._board, rays)
        if view is None:
            return None
        across, down = np.linalg.norm(view[:, 0]), np.linalg.norm(view[:, 1])
        if not 0.8 < across / down < 1.25:  # not a flat board of square cells
            return None
        # From the board's height in the picture: turning does not change it, and it scatters by 1 cm in flight.
        # The size out of the homography scatters by 4 cm.
        tall = np.linalg.norm(rays[-GRID[0] :] - rays[: GRID[0]], axis=1).mean()
        z = (GRID[1] - 1) * self._square / tall
        x, y = z * view[:2, 2] / view[2, 2]
        # From the board's near side looking larger, not from solvePnP: a small board seen almost straight on
        # has two mirrored solutions there, and steering by the wrong one turns the drone away for good.
        turn = math.asin(max(-1.0, min(1.0, z * view[2, 0] / view[2, 2])))
        if self._found_time != stamp:  # only followed: too blurred for the turn, and cut off it can read 1 m too far
            if self._seen is None or abs(z - self._seen.distance) > 0.1 + stamp - self._seen.time:  # faster than 1 m/s
                return None
            turn = 0.9 * self._seen.turn if stamp - self._seen.time < 1.0 else 0.0  # an old turn must not steer for long
        return Sighting(stamp, float(z), float(x), float(y), turn)


class BoardWatcher:
    """Looks for the board in its own thread: a picture without one takes 0.1 s, too long for the key loop.

    explore.py runs its Scenery in a second one.
    """

    def __init__(self, drone, finder):
        self._drone, self._finder = drone, finder
        self.latest = None
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        last = None
        while self.running:
            frame = self._drone.latest_frame
            if frame is None or frame is last:
                time.sleep(0.005)
                continue
            last, stamp = frame, time.time()
            try:
                self.latest = self._finder.find(frame, stamp) or self.latest
            except cv2.error as exc:  # a broken picture must not end the hold's eyesight for good
                print(f"[VIDEO] {type(self._finder).__name__} skipped a picture: {exc}")


class _Smooth:
    """Position and speed from noisy positions."""

    def __init__(self, value: float):
        self.value, self.speed = value, 0.0

    def update(self, measured: float, dt: float):
        self.value += self.speed * dt
        miss = measured - self.value
        self.value += 0.5 * miss
        self.speed += 0.17 * miss / max(dt, 0.05)  # after a slow search two pictures come 10 ms apart


class Level:
    """Up/down stick that brings the board to the middle of the picture."""

    KP, KD, KI = 0.50, 0.30, 0.15  # stick per m, per m/s, per m*s
    # with a full battery it needs -0.15 to stay level, with an empty one it sinks at 0 (measured in flight)
    LIMIT, MAX_TRIM = 0.50, 0.35
    BACK, BACK_SPEED = 0.35, 0.21  # stick, and the m/s it gives: full stick gave 0.45 to 0.8 m/s

    def __init__(self, seen: Sighting, trim: float = 0.0, scale: float = 1.0):
        self._below, self._time = _Smooth(seen.below), seen.time
        self.trim, self._scale = trim, scale  # trim: without it the drone hangs 20 to 35 cm too low

    def stick(self, seen: Sighting) -> float:
        dt, self._time = seen.time - self._time, seen.time
        if dt > BoardHold.STALE_S:
            self._below = _Smooth(seen.below)
        elif dt > 0:
            self._below.update(seen.below, dt)
            self.trim = _clamp(self.trim - self._scale * self.KI * self._below.value * dt, self.MAX_TRIM)
        push = -self.KP * self._below.value - self.KD * self._below.speed
        return _clamp(self._scale * push + self.trim, self.LIMIT)

    def back(self, age: float) -> float:
        """Without the board: as long up or down as the last height and climb rate say it takes to have it back in view."""
        below = self._below.value + 0.5 * self._below.speed  # it goes on rising or sinking for a moment
        if abs(below) < 0.1 or age > (abs(below) + 0.1) / self.BACK_SPEED:
            return self.trim
        return self.trim - math.copysign(self.BACK, below)

    @property
    def below(self) -> float:
        return self._below.value


PUSH_S, PUSH_PAUSE_S = 0.4, 2.2
# axis: strength and how often. Each push is followed by the same push back, so the board stays in view.
# yaw more often: learn_response needs it in more than two of its 5 s windows
PUSHES = {"pitch": (0.2, 4), "roll": (0.2, 4), "yaw": (0.12, 8), "throttle": (0.2, 4)}
AXIS_NAMES = {"pitch": "forward", "roll": "right", "yaw": "turn", "throttle": "up"}  # in learn_response


class TurnPulses:
    """Sends small turns as short pushes that add up to the same turn.

    The Q8 ignores turn sticks up to 0.135 and turns 30 deg/s at 0.2: 893 stick steps. In a test
    flight it was to look around with 0.10 and did not turn.
    """

    STICK, PUSH_S = 0.2, 0.16  # s; 0.25 turned it 12 deg on average, too much for a view of 39

    def __init__(self):
        self._owed, self._side, self._until, self._at = 0.0, 0, -math.inf, -math.inf  # owed: stick * s not turned yet

    def shape(self, sticks: Sticks, now: float) -> Sticks:
        passed, self._at = max(0.0, min(now - self._at, 0.1)), now
        if abs(sticks.yaw) >= self.STICK or not sticks.yaw:
            self._owed, self._until = 0.0, -math.inf
            return sticks
        one = self.STICK * self.PUSH_S
        self._owed = _clamp(self._owed + sticks.yaw * passed, one)
        if now >= self._until and abs(self._owed) >= one / 2:
            self._side, self._until = math.copysign(1, self._owed), now + self.PUSH_S
        if now >= self._until:
            return sticks._replace(yaw=0.0)
        self._owed -= self._side * self.STICK * passed
        return sticks._replace(yaw=self._side * self.STICK)


@dataclass
class Calibration:
    """What is known about the drone. Kept in calibration.json, so the next start goes on from there."""

    drift: Sticks = Sticks()  # the sticks that cancel it
    drift_known: bool = False
    pushes: dict[str, int] = field(default_factory=dict)  # done so far, per axis
    recordings: list[str] = field(default_factory=list)  # that contain pushes
    response: dict[str, dict] = field(default_factory=dict)  # reliable results of learn_response

    @property
    def next_axis(self) -> str | None:
        return next((axis for axis, (_, wanted) in PUSHES.items() if self.pushes.get(axis, 0) < wanted), None)

    def scale(self, axis: str) -> float:
        """Weaker sticks for a drone that reacts more than the one the hold was tuned for, and the other way round."""
        found = self.response.get(AXIS_NAMES[axis])
        return 1.0 if found is None else max(0.6, min(1.6, BoardHold.TUNED_FOR[axis] / max(found["gain"], 0.01)))

    def save(self, path: Path | None = None):
        path = path or CALIBRATION_FILE
        fresh = path.with_suffix(".tmp")
        fresh.write_text(json.dumps({**asdict(self), "drift": self.drift._asdict()}, indent=2) + "\n")
        fresh.replace(path)  # never a half-written file

    @classmethod
    def load(cls, path: Path | None = None) -> Calibration:
        path = path or CALIBRATION_FILE
        if not path.exists():
            return cls()
        data = json.loads(path.read_text())
        known = cls(**{**data, "drift": Sticks(**data["drift"])})
        limits = known.drift._replace(roll=BoardHold.MAX_BIAS, pitch=BoardHold.MAX_BIAS, throttle=Level.MAX_TRIM, yaw=BoardHold.MAX_TURN_BIAS)
        if not all(abs(v) <= limit for v, limit in zip(known.drift, limits)):
            raise ValueError(f"{path.name}: drift too large, delete the file and learn it again")
        if not all(axis in PUSHES and type(done) is int and done >= 0 for axis, done in known.pushes.items()):
            raise ValueError(f"{path.name}: impossible number of pushes, delete the file and learn it again")
        if type(known.recordings) is not list or not all(type(folder) is str for folder in known.recordings):
            raise ValueError(f"{path.name}: recordings must be a list of folders")
        for name, found in known.response.items():
            if name not in AXIS_NAMES.values() or not found["gain"] > 0:
                raise ValueError(f"{path.name}: impossible reaction for {name}, delete the file and learn it again")
        return known


class BoardHold:
    """Flies to 1.7 m in front of the board, facing it, and stays there. Looks for the board when it is lost."""

    DISTANCE = 1.7  # m; nearer, a little turn or climb already loses the board
    KP, KD, KI = 0.20, 0.35, 0.05  # stick per m, per m/s, per m*s
    KP_AIM, KP_TURN = 0.12, 0.08  # stick per rad: keep the board in the picture, face it squarely
    # part of that per s goes into the trim: after a crash it turned by itself, up to 5 deg/s (0.04 stick)
    KI_TURN, MAX_TURN_BIAS = 0.10, 0.08
    TUNED_FOR = {"pitch": 3.0, "roll": 3.0, "yaw": 340.0, "throttle": 1.2}  # m/s2 (yaw: deg/s2) at full stick
    REACH = 0.9  # m; from further away it does not come faster
    LIMIT, MAX_BIAS, MAX_TURN = 0.35, 0.15, 0.15
    STALE_S, LOST_S = 0.8, 8.0  # a picture takes up to 0.3 s to search, so sightings are often 0.6 s old
    PULL_S = 2.0  # after losing the board it steers back from where it was last seen, the second half brakes
    SETTLE_S = 5.0

    def __init__(self, seen: Sighting, known: Calibration | None = None, approach: float = 0.0, drift: Sticks | None = None,
                 tilt: Tilt | None = None):
        self._tilt = tilt or Tilt()
        seen = self._level_view(seen)
        self.stopped = ""  # why it gave up; empty while holding
        self.started = seen.time
        self.known = known or Calibration()
        self._scale = {axis: self.known.scale(axis) for axis in PUSHES}
        self._distance, self._right, self._turn = _Smooth(seen.distance), _Smooth(seen.right), _Smooth(seen.turn)
        self._distance.speed = -approach
        drift = self.known.drift if drift is None else drift
        self._level = Level(seen, drift.throttle, self._scale["throttle"])
        self._bias, self._turn_bias = [drift.pitch, drift.roll], drift.yaw
        self.last, self._sticks, self._pull = seen, drift, drift
        self.measuring = False
        self._push: tuple[str, float] | None = None  # axis and signed strength
        self._push_age = 0.0
        self._now = seen.time
        self._errors, self._calm, self._calm_seen = (0.0, 0.0), False, 0
        self._used: deque = deque(maxlen=200)  # about 15 s

    def lost_young(self, now: float) -> bool:
        """Lost right after it was caught, so the way it left is not known."""
        return now - self.last.time > self.STALE_S and self.last.time - self.started < 2.0

    def lost_below(self, now: float) -> bool:
        """The drone rose above the board, and steering back did not bring it into view again."""
        return now - self.last.time > self.PULL_S and self.last.below > 0.1 * self.last.distance

    @property
    def drift(self) -> Sticks:
        """The sticks that cancel the drift, as far as known."""
        return Sticks(roll=self._bias[1], pitch=self._bias[0], throttle=self._level.trim, yaw=self._turn_bias)

    @property
    def steady(self) -> bool:
        """Has been staying put for about 3 s."""
        return self._calm_seen >= 40

    def _level_view(self, seen: Sighting) -> Sighting:
        return seen._replace(below=seen.below + self._tilt.at(seen.time) * seen.distance)

    def sticks(self, seen: Sighting | None, now: float, guessed: bool = False) -> Sticks:
        """guessed: the board is out of view and its place comes from the scenery, good enough to fly but not to measure."""
        if guessed:
            self._push, self._calm_seen = None, 0
        sticks = self._sticks_for(seen, now, guessed)
        if guessed:
            self._calm = False
        self._tilt.sent(now, sticks.pitch)
        return sticks

    def _sticks_for(self, seen: Sighting | None, now: float, guessed: bool) -> Sticks:
        if seen is not None and seen.time > self.last.time:
            self._steer(self._level_view(seen), guessed)
        passed, self._now = max(0.0, now - self._now), now
        age = now - self.last.time
        if age > self.LOST_S:
            self.stopped = "board lost"
        if self.stopped:
            return self.drift
        if age > self.STALE_S:
            self._push, self._calm_seen = None, 0  # a push without pictures is repeated
            return self._search(age)
        return self._measure(passed) if self.measuring and not guessed else self._sticks

    def _measure(self, passed: float) -> Sticks:
        """One push after the other, each only when the drone stays put, and towards the middle if it is off."""
        if self._push is None:
            axis = self.known.next_axis
            if axis is None:
                self.measuring = False
            if axis is None or not self._calm:
                return self._sticks
            off = {
                "pitch": self._errors[0], "roll": self._errors[1], "throttle": -self._level.below,
                "yaw": math.atan2(self._right.value, self._distance.value),
            }[axis]
            sign = math.copysign(1, off) if abs(off) > 0.08 else (-1) ** self.known.pushes.get(axis, 0)
            self._push, self._push_age = (axis, sign * PUSHES[axis][0]), 0.0
        axis, strength = self._push
        self._push_age += passed
        if self._push_age > PUSH_PAUSE_S:
            self.known.pushes[axis] = self.known.pushes.get(axis, 0) + 1
            self._push = None
        elif self._push_age < 2 * PUSH_S:
            way = 1 if self._push_age < PUSH_S else -1
            return self._sticks._replace(**{axis: getattr(self._sticks, axis) + way * strength})
        return self._sticks

    def _search(self, age: float) -> Sticks:
        """Back from where the drone was, and a short turn towards the side where the board left the picture."""
        aside = self.last.right / self.last.distance
        drift = self.drift
        way = 0 if age >= self.PULL_S else 1 if age < self.PULL_S / 2 else -1  # without the brake it flew 1 m too far
        roll, pitch = (d + way * (p - d) for d, p in ((drift.roll, self._pull.roll), (drift.pitch, self._pull.pitch)))
        yaw = math.copysign(0.10, aside) if abs(aside) > 0.15 and age < 1.5 else 0.0
        back = -0.06 if self.last.distance < self.DISTANCE and age < self.PULL_S / 2 else 0.0  # sees more from further away
        if way == 0:  # on the way to the board it may have learned to fly forward, which ended at the furniture
            pitch = min(pitch, self.known.drift.pitch) - 0.02
        return Sticks(roll, pitch + back, self._level.back(age), drift.yaw + yaw)

    def _steer(self, seen: Sighting, guessed: bool):
        dt = seen.time - self.last.time
        self.last = seen
        if dt > self.STALE_S:  # speeds from before the gap are worthless
            self._distance, self._right = _Smooth(seen.distance), _Smooth(seen.right)
            self._turn = _Smooth(seen.turn)
            dt = 0.0
        else:
            self._distance.update(seen.distance, dt)
            self._right.update(seen.right, dt)
            self._turn.update(seen.turn, dt)
        errors = [_clamp(self._distance.value - self.DISTANCE, self.REACH), _clamp(self._right.value, self.REACH)]
        speeds = self._distance.speed, self._right.speed
        out, pull = [], []
        for i, (error, speed, scale) in enumerate(zip(errors, speeds, (self._scale["pitch"], self._scale["roll"]))):
            # on the way there the push is not drift; stuck or pushed away it is, however far off
            if abs(error) < 0.35 or speed * math.copysign(1, error) > -0.05:
                self._bias[i] = _clamp(self._bias[i] + scale * self.KI * error * dt, self.MAX_BIAS)
            pull.append(_clamp(scale * self.KP * error + self._bias[i], self.LIMIT))
            out.append(_clamp(scale * (self.KP * error + self.KD * speed) + self._bias[i], self.LIMIT))
        aim = math.atan2(self._right.value, self._distance.value)
        face = self._scale["yaw"] * (self.KP_AIM * aim - self.KP_TURN * self._turn.value)
        self._turn_bias = _clamp(self._turn_bias + self.KI_TURN * face * dt, self.MAX_TURN_BIAS)
        yaw = _clamp(face + self._turn_bias, self.MAX_TURN)
        self._sticks = Sticks(roll=out[1], pitch=out[0], throttle=self._level.stick(seen), yaw=yaw)
        self._pull = Sticks(roll=pull[1], pitch=pull[0])
        self._errors = errors[0], errors[1]
        # 0.3 rad: a slow steady turn leaves the drone at an angle, which is still staying put
        self._calm = max(map(abs, errors)) < 0.35 and max(map(abs, speeds)) < 0.25 and abs(self._turn.value) < 0.30
        self._calm_seen = self._calm_seen + 1 if self._calm else 0
        if self._calm and not self.measuring and seen.time - self.started > self.SETTLE_S and not guessed:
            self._used.append(self._sticks)

    def learned(self) -> Sticks | None:
        """The average stick it took to stay put, or None if it did not stay put for long enough."""
        if len(self._used) < 100:  # with a weak rotor it swings: 113 and 124 in holds of 40 and 65 s
            return None
        roll, pitch, throttle, yaw = map(float, np.mean(self._used, axis=0))
        limits = self.MAX_BIAS, self.MAX_BIAS, Level.MAX_TRIM, self.MAX_TURN_BIAS
        return Sticks(*map(_clamp, (roll, pitch, throttle, yaw), limits))


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))

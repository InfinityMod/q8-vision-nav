"""Explore with the Q8: fly on while the way ahead is clear and X is on, stay in place otherwise. Used by mac_teleop.py.

Scenery measures the drone's own movement from the picture, without the checkerboard. Explorer turns it into sticks.
With metric depth it also tells turning and sliding apart: in turns the Q8 slides at 0.2 to 0.5 m/s.
display_fix selects a fresh observation or a short odometry bridge for the dashboard.
Advice can include a RoomFix from Memor's stored map. Only Explorer.sticks decides whether to use it for yaw.
The stick sets an acceleration, so without a measured speed "a little forward" gets faster and faster.
"""

from __future__ import annotations

import math
from collections import deque
from typing import NamedTuple

import cv2
import numpy as np

from board_hold import Calibration, Level, Sighting, Sticks, Tilt, _clamp, _Smooth
from perception.q8_depth import CAMERA_DOWN, HFOV_DEG, in_the_way, is_blank


class Moved(NamedTuple):
    """How far the drone has moved since the start, in units of the distance to the scenery."""

    time: float
    right: float  # a turn to the right looks the same
    up: float
    closer: float  # logarithm of the scenery's growth: 0.1 is 10 % nearer
    path: tuple[float, float, float, float] | None = None  # m east, north, up and rad to the right; None without depth
    things: np.ndarray | None = None  # (n, 2) m right and ahead of the drone: seen lately, also beside and behind it
    floor: float | None = None  # where the floor is on the path's way up, None unless it was seen lately
    blank: bool = False  # nothing to see straight ahead, so its distance is a guess


class RoomFix(NamedTuple):
    """Matched camera in the stored room. The horizontal optical axis points forward."""

    stamp: float
    position: tuple[float, float, float]
    forward: tuple[float, float]
    target: tuple[float, float] | None
    target_z: float | None = None
    clearance: float | None = None
    push: tuple[float, float] = (0.0, 0.0)
    source: str = "memor"
    pose_ok: bool = False

    def raw_bearing(self, now: float) -> float | None:
        """Signed radians toward the route target without deadband, positive right."""
        if self.target is None or not 0 <= now - self.stamp <= 0.6:
            return None  # allow one matching cycle, never coast on the RViz marker
        x, y, _ = self.position
        dx, dy = self.target[0] - x, self.target[1] - y
        if math.hypot(dx, dy) < 0.2:  # small errors in position can reverse the bearing
            return None
        fx, fy = self.forward
        return math.atan2(fy * dx - fx * dy, fx * dx + fy * dy)

    def bearing(self, now: float) -> float | None:
        """Signed radians to look toward the route, positive right. Example: fix.bearing(now)."""
        angle = self.raw_bearing(now)
        if angle is None:
            return None
        # Ignore small corrections and ambiguous turns directly behind.
        return angle if math.radians(15) < abs(angle) < math.radians(170) else None

    def confirmed_by(self, previous: RoomFix | None) -> RoomFix:
        """Confirm continuous 3D pose and suppress an uncertain target. Example: fix.confirmed_by(last_fix)."""
        dt = self.stamp - previous.stamp if previous else -1.0
        pose_ok = (
            previous is not None
            and 0 < dt <= 0.6
            and math.dist(self.position, previous.position) <= 0.4 + 1.5 * dt
        )
        angle = self.raw_bearing(self.stamp)
        before = (
            previous.raw_bearing(self.stamp)
            if previous and previous.stamp < self.stamp
            else None
        )
        target_ok = (
            angle is not None
            and before is not None
            and abs(math.remainder(angle - before, math.tau)) <= math.pi / 4
            and (
                abs(angle) <= math.radians(15)
                or abs(angle) >= math.radians(165)
                or angle * before > 0
            )
        )
        return self._replace(
            target=self.target if target_ok else None,
            pose_ok=pose_ok,
        )


class Advice(NamedTuple):
    forward: float  # 0 to 1
    turn: float  # stick, right is positive
    why: str  # "ok", "obstacle", or what is missing
    freer: int  # side with more room: 1 right, -1 left
    ahead: float = math.inf  # m to the nearest thing ahead
    view: float = 2.0  # m to what the picture shows; 2 when there is no metric depth
    fix: RoomFix | None = None
    max_yaw: float = 0.3


class Things:
    """Where the drone saw something in its way in the last seconds: the camera shows only 39 degrees."""

    # In a test flight, after turning, 12 s old points of low furniture blocked a clear view.
    KEEP_S, FAR_M = 2.0, 2.0
    CONFIRM_S = 0.5

    def __init__(self) -> None:
        self._seen: deque[tuple[float, np.ndarray]] = deque()  # time, (n, 2) m east and north
        self._before = np.zeros((0, 2))
        self._before_stamp = -math.inf

    def add(self, stamp: float, path: tuple, right_ahead: np.ndarray) -> None:
        """Confirm nearby points on successive depth frames. Example: memory.add(t, path, points)."""
        if stamp <= self._before_stamp:
            return
        turn = path[3]
        axes = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])  # right, ahead
        near = right_ahead[np.linalg.norm(right_ahead, axis=1) < self.FAR_M]
        here, before = near @ axes + path[:2], self._before
        gap = stamp - self._before_stamp
        self._before, self._before_stamp = here, stamp
        # A single blurred picture can read 0.4 m, so two in a row must agree.
        if len(before) and gap <= self.CONFIRM_S:
            again = np.linalg.norm(here[:, None] - before, axis=2).min(1) < 0.25
            self._seen.append((stamp, here[again]))

    def around(self, now: float, path: tuple) -> np.ndarray:
        """Return recent points in body axes. Example: obstacles = memory.around(now, path)."""
        while self._seen and now - self._seen[0][0] > self.KEEP_S:
            self._seen.popleft()
        if not self._seen:
            return np.zeros((0, 2))
        turn = path[3]
        axes = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
        return (np.concatenate([places for _, places in self._seen]) - path[:2]) @ axes.T


def nearest_things(metres: np.ndarray) -> np.ndarray:
    """(n, 2) m right and ahead of what is at the drone's height, one per 16th of the picture."""
    ahead, w = in_the_way(metres), metres.shape[1]
    right = (np.arange(w) + 0.5 - w / 2) * 2 * math.tan(math.radians(HFOV_DEG) / 2) / w
    near = [(float(np.percentile(ahead[:, part], 10, method="lower")), part) for part in np.array_split(np.arange(w), 16)]
    return np.array([(far * right[part].mean(), far) for far, part in near if math.isfinite(far)]).reshape(-1, 2)


def above_floor(metres: np.ndarray) -> float | None:
    """m from the camera down to the floor, None when no large level plane is the lowest thing in the picture."""
    metres = metres[::7, ::7]
    h, w = metres.shape
    size = 2 * math.tan(math.radians(HFOV_DEG) / 2) / w
    right, down = (np.arange(w) + 0.5 - w / 2) * size, ((np.arange(h) + 0.5 - h / 2) * size)[:, None]
    below = (metres * (math.sin(CAMERA_DOWN) + down * math.cos(CAMERA_DOWN))).ravel()
    ahead = (metres * (math.cos(CAMERA_DOWN) - down * math.sin(CAMERA_DOWN))).ravel()
    ground = np.column_stack(((metres * right).ravel(), ahead, np.ones(metres.size)))
    use = (below > 0.1) & (ahead < 4.0)
    ground, below, slack = ground[use], below[use], 0.03 * np.maximum(1.0, ahead[use])
    if len(below) < 0.15 * metres.size:
        return None
    flat = below > 0.85 * np.percentile(below, 98)
    for _ in range(5):
        if flat.sum() < 0.12 * metres.size:
            return None
        plane = np.linalg.lstsq(ground[flat], below[flat], rcond=None)[0]
        off = below - ground @ plane
        flat = np.abs(off) < slack
        if math.hypot(plane[0], plane[1]) > math.tan(math.radians(10)):
            return None
    if flat.sum() < 0.15 * metres.size or (off > 2.7 * slack).mean() > 0.03 or np.ptp(ground[flat, 1]) < 0.35:
        return None
    nearest = flat & (ground[:, 1] <= np.percentile(ground[flat, 1], 40))  # further away the camera's tilt counts more
    return float(np.median(below[nearest]))  # 3 % off in the two best mapped flights, up to 0.2 m in the others


class Scenery:
    """Follows whatever is in the picture. Checked on a flight in front of the board: 0.48 m of 0.52 m climb seen."""

    WIDTH = 320  # pixels are enough, and it takes a few ms
    LEVEL_S = 4.0  # it swings by some degrees within a second
    BLANK = 10.0  # brightness steps: a plain wall gives 7, in five flights a free way gave less than 10 in 0 to 7 %
    FLOOR_OLD_S = 2.0  # in a test flight a floor last seen 11 s before made it climb into the ceiling
    DEPTH_OLD_S = 1.0  # what the picture shows is where it was, only the drone turned since

    def __init__(self, hfov_deg: float):
        self._focal = 0.5 * self.WIDTH / math.tan(math.radians(hfov_deg) / 2)
        self._gray: np.ndarray | None = None
        self._moved, self._before = Moved(0.0, 0.0, 0.0, 0.0), 0.0
        self._metres: tuple[float, np.ndarray] | None = None  # set from the ROS thread
        self._place, self._axes = np.zeros(3), np.eye(3)  # of the camera since the start; right, down, ahead
        self._history: deque = deque(maxlen=30)  # time, axes, path of the last pictures
        self._path_at = 0.0
        self._things, self._added = Things(), 0.0
        self._floor: float | None = None
        self._floor_at = -math.inf
        self._detail: deque = deque(maxlen=5)

    def measured(self, stamp: float, metres: np.ndarray):
        """The newest depth picture in metres and when its picture was taken."""
        self._metres = None if is_blank(metres) else (stamp, metres)

    def forget(self):
        """On the ground, in your hand and in the takeoff the floor is in the way: what it saw there is no obstacle."""
        self._things, self._floor = Things(), None

    def find(self, bgr: np.ndarray, stamp: float) -> Moved | None:
        """None when there is not enough to follow, e.g. on a blank wall."""
        height = round(bgr.shape[0] * self.WIDTH / bgr.shape[1])
        gray = cv2.cvtColor(cv2.resize(bgr, (self.WIDTH, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        old, self._gray = self._gray, gray
        middle = cv2.GaussianBlur(gray[height // 5 : 4 * height // 5, self.WIDTH // 4 : 3 * self.WIDTH // 4].astype(np.float32), (0, 0), 1)
        self._detail.append(np.percentile(np.hypot(cv2.Sobel(middle, cv2.CV_32F, 1, 0), cv2.Sobel(middle, cv2.CV_32F, 0, 1)), 90))
        before, self._before = self._before, stamp
        spots = None if old is None else cv2.goodFeaturesToTrack(old, 200, 0.005, 7)
        if spots is None or len(spots) < 12:
            return None
        flow = {"winSize": (21, 21), "maxLevel": 3}
        new, ok, _ = cv2.calcOpticalFlowPyrLK(old, gray, spots, None, **flow)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, old, new, None, **flow)
        ok = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (np.linalg.norm((back - spots)[:, 0], axis=1) < 0.7)
        if ok.sum() < 12:
            return None
        middle = np.array([self.WIDTH / 2, height / 2])
        path = self._follow_path((spots[ok, 0] - middle) / self._focal, (new[ok, 0] - middle) / self._focal, before, stamp)
        view, fits = cv2.estimateAffinePartial2D(spots[ok], new[ok], ransacReprojThreshold=2)
        if view is None or fits.sum() < max(10, 0.4 * ok.sum()):
            return None
        x, y = view[:, :2] @ middle + view[:, 2] - middle
        growth = math.log(max(0.5, min(2.0, math.hypot(view[0, 0], view[1, 0]))))
        last, right, up, closer = self._moved[:4]
        # after unreadable pictures: it went on at this speed in between, otherwise it seems slower than it is
        gap = max(1.0, min(3.0, (stamp - last) / max(stamp - before, 0.01))) if last else 1.0
        self._moved = Moved(stamp, right - gap * x / self._focal, up + gap * y / self._focal, closer + gap * growth,
                            path, None if path is None else self._things.around(stamp, path),
                            self._floor if stamp - self._floor_at <= self.FLOOR_OLD_S else None,
                            bool(np.median(self._detail) < self.BLANK))
        return self._moved

    def _follow_path(self, old: np.ndarray, new: np.ndarray, before: float, stamp: float) -> tuple | None:
        """Place and heading after this picture, from where things of known distance went. None when it cannot tell."""
        depth = self._metres
        self._history.append((before, self._axes, self._path()))
        then = None if depth is None else min(self._history, key=lambda one: abs(one[0] - depth[0]))
        if then is None or abs(then[0] - depth[0]) > 0.1 or stamp - depth[0] > self.DEPTH_OLD_S:
            return None
        metres = depth[1]
        if depth[0] != self._added:
            self._added = depth[0]
            self._things.add(depth[0], then[2], nearest_things(metres))
            high = above_floor(metres)
            if high is not None:
                self._floor, self._floor_at = then[2][2] - high, depth[0]
        rays = np.column_stack((old, np.ones(len(old))))
        look = rays @ (then[1].T @ self._axes).T  # the same directions in the picture the distances belong to
        size = np.array(metres.shape[::-1])
        spot = (look[:, :2] / look[:, 2:] * self._focal / self.WIDTH * size[0] + size / 2).astype(int)
        known = ((spot >= 0) & (spot < size)).all(1)
        if known.sum() < 15:
            return None
        spot, rays, new = spot[known], rays[known], new[known]
        step = _step(rays * metres[spot[:, 1], spot[:, 0]].clip(0.25, 8.0)[:, None].astype(float), new, 0.5 / self._focal)
        if step is None:
            return None
        turn, shift = step
        gap = max(1.0, min(3.0, (stamp - self._path_at) / max(stamp - before, 0.01))) if self._path_at else 1.0
        if stamp - self._path_at > 0.5:  # it may have turned unseen, and then everything remembered is somewhere else
            self._things = Things()
        self._path_at = stamp
        self._place = self._place - gap * self._axes @ turn.T @ shift
        self._axes = self._axes @ turn.T
        # it hovers level: small errors in the turn would add up, and then flying ahead looks like sinking
        level = cv2.Rodrigues(self._path()[3] * np.array([0.0, math.cos(CAMERA_DOWN), math.sin(CAMERA_DOWN)]))[0]
        lean = cv2.Rodrigues(level @ self._axes.T)[0]
        self._axes = cv2.Rodrigues(lean * min(1.0, (stamp - before) / self.LEVEL_S))[0] @ self._axes
        return self._path()

    def _path(self) -> tuple[float, float, float, float]:
        """The start looks CAMERA_DOWN below level."""
        ahead, down = self._place[2], self._place[1]
        north = ahead * math.cos(CAMERA_DOWN) - down * math.sin(CAMERA_DOWN)
        sinks = ahead * math.sin(CAMERA_DOWN) + down * math.cos(CAMERA_DOWN)
        look = self._axes[:, 2]
        level = look[2] * math.cos(CAMERA_DOWN) - look[1] * math.sin(CAMERA_DOWN)
        return float(self._place[0]), float(north), float(-sinks), math.atan2(look[0], level)


def _step(points: np.ndarray, new: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Turn and shift that take points (n, 3) in m to where they are seen now, (n, 2); wrong matches count little."""
    x = np.zeros(6)
    for _ in range(6):
        turned = points @ cv2.Rodrigues(x[:3])[0].T + x[3:]
        px, py, pz = turned[:, 0], turned[:, 1], np.maximum(turned[:, 2], 0.05)
        miss = np.column_stack((px / pz, py / pz)) - new
        slope = np.zeros((len(points), 2, 6))
        slope[:, 0] = np.column_stack((-px * py / pz**2, 1 + px**2 / pz**2, -py / pz, 1 / pz, 0 * pz, -px / pz**2))
        slope[:, 1] = np.column_stack((-1 - py**2 / pz**2, px * py / pz**2, px / pz, 0 * pz, 1 / pz, -py / pz**2))
        far = np.linalg.norm(miss, axis=1)
        weight = np.repeat(1 / (1 + (far / (2 * max(1.4 * np.median(far), noise / 5))) ** 2), 2)[:, None]
        slope = slope.reshape(-1, 6)
        x -= np.linalg.solve((slope * weight).T @ slope + np.diag([1e-3] * 3 + [1e-2] * 3), (slope * weight).T @ miss.ravel())
    if not np.isfinite(x).all() or (far < 3 * noise).sum() < max(12, 0.4 * len(points)):
        return None
    return cv2.Rodrigues(x[:3])[0], x[3:]


class _Height(Level):
    """Firmer than at the board, where a dip of the camera looks like a change of height.

    There 0.5 swung 0.3 m up and down for 35 s: a full stick climbs only 0.2 to 0.8 m/s.
    KP=1.0 with an untethered trim swung throttle from -0.50 to +0.37 across scale updates.
    """

    KP, KD, KI = 0.75, 0.35, 0.08


class _Pose3D:
    """Fused 3D room pose estimator & altitude tracker for continuous map and Memor control."""

    MAX_AGE_S = 0.6
    VO_BRIDGE_MAX_S = 2.0  # 15 Hz Scenery VO stays <= 0.17 m / 4.5 deg inside 2 s blur spikes, drifts beyond 2 s
    VO_ANCHOR_SYNC_S = 0.35
    VO_CLEARANCE_RADIUS_M = 0.30
    HOLD_Z = (0.65, 1.45)
    CRUISE_Z = (0.80, 1.35)
    MAX_ALT_DELTA = 0.20  # stick around the trim; wider swings caused -0.50 dives

    def __init__(self) -> None:
        self.x: _Smooth | None = None
        self.y: _Smooth | None = None
        self.z: _Smooth | None = None
        self.stamp = -math.inf
        self.forward = (0.0, 1.0)
        self.fix: RoomFix | None = None
        self.hold_xy: list[float] | None = None
        self.hold_z: float | None = None
        self.level: Level | None = None
        self._last_throttle = 0.0
        self._throttle_stamp = -math.inf
        self._anchor_stamp = -math.inf
        self._vo_anchor: tuple[float, float, float, float, float, float, float, float, float, RoomFix] | None = None

    def _apply(self, fix: RoomFix, scale_throttle: float, fallback_trim: float) -> None:
        fx, fy = fix.forward
        norm = math.hypot(fx, fy)
        if norm < 1e-4:
            return
        fx, fy = fx / norm, fy / norm
        px, py, pz = fix.position
        dt = fix.stamp - self.stamp
        reset = (
            self.x is None
            or dt > self.MAX_AGE_S
            or math.dist((px, py, pz), (self.x.value, self.y.value, self.z.value)) > 0.45 + 1.5 * max(0.0, dt)
        )
        if reset:
            self.x, self.y, self.z = _Smooth(px), _Smooth(py), _Smooth(pz)
            self.hold_xy = [px, py]
            # After a gap never up: where it drifted to may be the ceiling, and a map that now reads too low would lift it.
            here = min(max(pz, self.HOLD_Z[0]), self.HOLD_Z[1])
            self.hold_z = here if self.hold_z is None else min(self.hold_z, here)
            self.level = _Height(Sighting(fix.stamp, 1.0, 0.0, 0.0, 0.0), fallback_trim, scale_throttle)
            self._last_throttle = fallback_trim
            self._throttle_stamp = fix.stamp
        else:
            step_dt = dt if dt > 0 else 0.05
            self.x.update(px, step_dt)
            self.y.update(py, step_dt)
            self.z.update(pz, step_dt)
        self.stamp = max(self.stamp, fix.stamp)
        self.forward = (fx, fy)
        self.fix = fix

    def _bridge_vo(
        self,
        vo_path: tuple[float, float, float, float] | None,
        vo_time: float | None,
        scale_throttle: float,
        fallback_trim: float,
    ) -> bool:
        if self._vo_anchor is None or vo_path is None or vo_time is None:
            return False
        at, arx, ary, arz, aryaw, avx, avy, avz, avyaw, anchor_fix = self._vo_anchor
        gap = vo_time - at
        if not 0.0 < gap <= self.VO_BRIDGE_MAX_S:
            self._vo_anchor = None
            return False
        if vo_time <= self.stamp:
            return self.fix is not None
        vx, vy, vz, vyaw = vo_path
        dyaw = aryaw - avyaw
        c, s = math.cos(dyaw), math.sin(dyaw)
        dx_v, dy_v, dz_v = vx - avx, vy - avy, vz - avz
        px = arx + c * dx_v + s * dy_v
        py = ary - s * dx_v + c * dy_v
        pz = arz + dz_v
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)) or not 0.2 < pz < 2.4:
            return False
        if self.x is not None and self.y is not None and self.z is not None:
            dt = max(0.0, vo_time - self.stamp)
            if math.dist((px, py, pz), (self.x.value, self.y.value, self.z.value)) > 0.35 + 1.2 * dt:
                self._vo_anchor = None
                return False
        pyaw = vyaw + dyaw
        moved_from_anchor = math.hypot(px - arx, py - ary)
        keep_clr = moved_from_anchor <= self.VO_CLEARANCE_RADIUS_M
        bridged = anchor_fix._replace(
            stamp=vo_time,
            position=(px, py, pz),
            forward=(math.sin(pyaw), math.cos(pyaw)),
            clearance=anchor_fix.clearance if keep_clr else None,
            push=anchor_fix.push if keep_clr else (0.0, 0.0),
            source="vo",
        )
        self._apply(bridged, scale_throttle, fallback_trim)
        return True

    def observe(
        self,
        fix: RoomFix | None,
        scale_throttle: float,
        fallback_trim: float,
        *,
        vo_path: tuple[float, float, float, float] | None = None,
        vo_time: float | None = None,
    ) -> None:
        if fix is None:
            if self._bridge_vo(vo_path, vo_time, scale_throttle, fallback_trim):
                return
            self.stamp = -math.inf
            self.fix = None
            self._vo_anchor = None
            return
        if not fix.pose_ok:
            return
        if fix.stamp <= self._anchor_stamp:
            # No new verified fix yet; allow VO propagation only once the last fix is aging out.
            if vo_time is not None and vo_time - self._anchor_stamp > 0.20:
                self._bridge_vo(vo_path, vo_time, scale_throttle, fallback_trim)
            return
        self._apply(fix, scale_throttle, fallback_trim)
        self._anchor_stamp = fix.stamp
        if vo_path is not None and vo_time is not None and abs(vo_time - fix.stamp) <= self.VO_ANCHOR_SYNC_S:
            fx, fy = self.forward
            px, py, pz = fix.position
            self._vo_anchor = (
                fix.stamp,
                px,
                py,
                pz,
                math.atan2(fx, fy),
                float(vo_path[0]),
                float(vo_path[1]),
                float(vo_path[2]),
                float(vo_path[3]),
                fix,
            )

    def fresh(self, now: float) -> bool:
        return (
            self.x is not None
            and self.fix is not None
            and self.level is not None
            and 0 <= now - self.stamp <= self.MAX_AGE_S
        )

    def body(self, wx: float, wy: float) -> tuple[float, float]:
        """Project world XY vector into drone (ahead, right) body axes."""
        fx, fy = self.forward
        return fx * wx + fy * wy, fy * wx - fx * wy

    def latch_here(self, new_height: bool, scale_throttle: float, fallback_trim: float) -> None:
        if self.x is None or self.y is None or self.z is None:
            return
        if new_height and self.fix is None:  # you moved it while the map was lost: the next fix tells the height
            self.hold_z = None
            return
        self.hold_xy = [self.x.value, self.y.value]
        if new_height:
            self.hold_z = min(max(self.z.value, 0.6), 1.6)
            trim = self.level.trim if self.level is not None else fallback_trim
            self.level = _Height(Sighting(self.stamp, 1.0, 0.0, 0.0, 0.0), trim, scale_throttle)
            self._last_throttle = trim
            self._throttle_stamp = self.stamp

    def throttle_for(
        self,
        target_z: float,
        bound_trim=None,
        bound_throttle=None,
    ) -> float:
        assert self.level is not None and self.z is not None
        if self.stamp > self._throttle_stamp:
            dt = self.stamp - self._throttle_stamp
            prev_trim = self.level.trim
            raw = self.level.stick(
                Sighting(self.stamp, 1.0, 0.0, self.z.value - target_z, 0.0)
            )
            if bound_trim is not None:
                self.level.trim = bound_trim(prev_trim, self.level.trim, dt)
            trim = self.level.trim
            out = trim + _clamp(raw - trim, self.MAX_ALT_DELTA)
            if bound_throttle is not None:
                out = bound_throttle(out)
            self._last_throttle = _clamp(out, Level.LIMIT)
            self._throttle_stamp = self.stamp
        return self._last_throttle


def display_fix(now: float, advice: Advice | None, explorer: Explorer | None) -> RoomFix | None:
    """Get the current camera pose without advancing control. Example: display_fix(now, advice, pilot.explorer)."""
    direct = advice.fix if advice else None
    if direct is not None and direct.pose_ok and 0 <= now - direct.stamp <= _Pose3D.MAX_AGE_S:
        return direct
    pose = explorer._pose3d if explorer else None
    if pose is not None and pose.fresh(now) and pose.fix is not None and pose.fix.source == "vo":
        return pose.fix
    return None


class Explorer:
    """Keeps speed, height and place by the scenery. It cannot see beside, above, below or behind the drone.

    When continuous 10-15 Hz 3D fixes from the map are available, holds 3D position and metric altitude,
    maintains wall-standoff clearance, and tracks 3D route corridors while keeping live depth as the hard safety veto.
    """

    SCENERY_M = 2.0  # until room() says how far away the scenery is
    VIEW_M = 0.4, 4.0  # further away the picture moves too little to tell the speed
    CLOSE_M = 0.75  # veto even a route with inconsistent live advice
    # stick around the trim: with a full battery the trim itself is -0.18 to -0.25, limiting that would fly it to the ceiling
    CLIMB = 0.20
    CLIMB_BLIND = 0.08  # cap unlocalized ok=0 throttle swing around frozen trim so blank walls never launch into ceiling
    LOW_M, HIGH_M = 0.7, 1.5  # above the floor: lower it flies between chair legs and against furniture
    BIAS_OFF = 0.05  # from the drift known at the start: a wound up one pushed it 1 m sideways
    TRIM_OFF = 0.12  # downward trim floor below start trim (a battery never gets fuller mid-flight)
    TRIM_UP_MAX = 0.22  # upward trim ceiling so a fading battery after 4-5 min still hovers
    TRIM_SLEW_PER_S = 0.006  # max trim change per second: tracks battery sag smoothly, blocks 10 s optical-flow runaway
    THROTTLE_DOWN = 0.26  # downward throttle margin below start trim (prevents -0.50 dives on scale jumps)
    MAP_OFF_MAX = 0.42  # reject furniture-as-floor spikes (-0.85 m gave a climb to 2.25 m and a ceiling crash)
    CEILING_Z = 1.45  # hard ceiling guard in verified Memor z: forbid upward climb above this height
    FLOOR_STEP_M = 0.25  # a floor that much higher than before is a piece of furniture, unless the map agrees
    TOO_HIGH = 0.30  # stick below the trim 0.25 m above CEILING_Z; 0.08 left it at 1.8 m. A wrong map height must not dive it
    # Stick below the trim while neither map nor floor tells the height: the camera never sees what is above, and at
    # 0.16 below the trim it still rose. Without a height it lands in the end.
    SINK, SINK_GROWS, HEIGHT_LOST_S = 0.40, 0.10, 6.0
    COMMIT_S, COMMIT_CLEAR_S = 12.0, 5.0  # commit to one turn side if obstacle turns ping-pong without clean cruise
    KEEP_M, KEEP_SPEED = CLOSE_M, 0.25  # from the drone's middle to things seen lately, and m/s away from nearer ones
    IN_WAY_M, HALF_WIDE_M = 0.9, 0.25  # it stops for things seen lately in the strip it is about to fly through
    SPEED = 0.15  # m/s. In 200 simulated rooms 4 % of the flights hit something, with 0.2 it was 5 to 9 %
    # half of this let it slide 1 m sideways. Needs room(): with a guessed distance it swings
    KP, KD, KI = 0.16, 0.30, 0.03  # stick per m, per m/s, per m*s
    KD_MEASURED = 0.45  # with speeds in real metres it can brake harder
    LIMIT = 0.25
    LEASH, LEASH_SIDE = 0.4, 0.8  # m; the goal does not run further ahead of the drone
    OLD_S, BRAKE_S = 0.3, 0.3  # with an older picture it only brakes, once: more pushed it into a wall
    BLIND_S, LOST_S = 0.8, 4.0  # close up and blurred it saw nothing for up to 3.6 s
    NEARER = 0.5  # growth: after 40 % of the way to what is ahead it turns
    CLEAR_S, BLOCKED_S = 0.5, 1.5  # full braking time before yawing so momentum never carries it sideways into walls
    TURN, TURN_S = 0.2, 3.0  # a quarter turn takes about that long
    FREE_M, TURN_LEAST_S = 1.5, 1.0  # with this much room ahead the turn ends early
    BACK_FOR_S = 10.0  # after a turn: facing a blank wall it turns back to where it could see
    TURNED_S = 1.0  # until the picture tells turning and moving apart again. Speed ahead was 0.2 to 0.3 m/s wrong before
    WALL_STANDOFF_M = 0.45  # stay clear of mapped vertical walls without false triggers in open corridors
    SCAN_SECTORS = 12  # 30 deg heading bins around the drone
    SCAN_NEED = 10  # require >= 300 deg observed in place before cruising forward without a mapped 3D route
    SCAN_RADIUS_M = 1.0  # re-scan after translating this far into new unobserved space
    SCAN_MAX_S = 180.0  # cap one observation sweep so a stalled yaw never loops forever; the map needs 5 to 10 s per step
    SCAN_YAW = 0.10  # about 12 deg/s: it swings on for 10 deg after a stop, and further it is out of the map
    KNOWN_S = 0.4  # so long after the map's last own match it stands still until the map has caught up
    EDGE_TRIES = 3  # so often it loses the place at the same edge, e.g. a blank wall, then it looks the other way

    def __init__(self, moved: Moved, known: Calibration, drift: Sticks, tilt: Tilt | None = None, had_map: bool = False):
        self._tilt = tilt or Tilt()
        moved = self._level_view(moved)
        self._scale = {axis: known.scale(axis) for axis in ("pitch", "roll", "throttle")}
        self._bias = [drift.pitch, drift.roll]
        self._known_bias = drift.pitch, drift.roll
        self._known_trim = drift.throttle
        self._measured = False  # speeds are in metres and hold in turns too
        self._real_speed = 0.0, 0.0  # m/s ahead and right, the last ones measured in metres
        self._view, self._nearest = self.SCENERY_M, math.inf
        self._way_m = np.zeros(3)  # m flown ahead, right, up
        self._ahead, self._right = _Smooth(0.0), _Smooth(0.0)
        self._last, self._now = moved, moved.time
        self._goal = [self._ahead.value, self._right.value]
        self._level, self._height = _Height(self._below(0.0), drift.throttle, self._scale["throttle"]), 0.0
        self._throttle = drift.throttle
        self._going, self._leg = False, moved.closer
        self._blocked_from: float | None = None
        self._clear_from: float | None = None
        self._turn_until, self._side, self._turned = -math.inf, 1, -math.inf
        self._commit_side, self._commit_until = 0, -math.inf
        self._memor_turn_side = 0
        self._last_turn_side, self._last_turn_at, self._reversals = 0, -math.inf, 0
        self._map_started = -math.inf
        self._standing_off = False
        self._scan_center: tuple[float, float] | None = None
        self._seen_sectors: set[int] = set()
        self._scan_started = -math.inf
        self._scan_side = 0  # not chosen yet
        self._edge_losses, self._placed = 0, False
        self._matched = -math.inf  # the map itself knew the picture, without a bridge
        self._known_turn: float | None = None  # rad, where it looked then, some degrees behind: the way back into the map
        self._no_way: set[int] = set()  # the sides where it saw nothing
        self._pose3d = _Pose3D()
        self._ever_localized = False  # True once a real 3D room map fix (with clearance) has locked in this session
        self._last_yaw_sign = 1  # remember turn direction before lock loss so relocalization reverses back to the room
        self._map_off: float | None = None  # m the stored room's heights are too low here
        self._map_seen = -math.inf
        # s without a height from map or floor, running down again while there is one. None before the map's first fix.
        self._no_height_s: float | None = 0.0 if had_map else None
        self._height_checked = moved.time
        self._raw_z: float | None = None  # unshifted Memor z for the hard ceiling guard
        self._last_high: float | None = None  # m above the floor by map or floor, kept while neither tells it
        self._floor: float | None = None  # the last one believed, see _real_floor
        self.message = ""

    @property
    def drift(self) -> Sticks:
        return Sticks(roll=self._bias[1], pitch=self._bias[0], throttle=self._level.trim)

    def lost(self, now: float) -> bool:
        return now - self._last.time > self.LOST_S

    @property
    def height_lost(self) -> bool:
        return self._no_height_s is not None and self._no_height_s > self.HEIGHT_LOST_S

    @property
    def had_map(self) -> bool:
        return self._no_height_s is not None

    def _level_view(self, moved: Moved) -> Moved:
        return moved._replace(up=moved.up + self._tilt.at(moved.time))

    def _below(self, height: float) -> Sighting:
        return Sighting(self._last.time, self._view, 0.0, self._way_m[2] - height, 0.0)

    def room(self, ahead: float, view: float):
        """Metres to the nearest thing ahead and to what the picture shows."""
        self._nearest = ahead
        self._view += 0.3 * (min(max(view, self.VIEW_M[0]), self.VIEW_M[1]) - self._view)

    def localize(self, fix: RoomFix | None) -> None:
        """Feed the latest confirmed 3D pose from the map (also while hovering with X off)."""
        path, floor = self._last.path, self._last.floor
        if fix is not None and fix.pose_ok:
            if fix.source == "memor":
                if path is not None and fix.stamp > self._matched:
                    off = 0.0 if self._known_turn is None else math.remainder(path[3] - self._known_turn, math.tau)
                    self._known_turn = path[3] - 0.9 * off
                self._matched = fix.stamp
            self._raw_z = float(fix.position[2])
            if fix.clearance is not None:
                self._ever_localized = True
        if fix is not None and fix.stamp != self._map_seen and path is not None and floor is not None:
            # one map was tilted: 0.4 m too low here, 0.4 m too high there. The measured floor decides,
            # but reject large negative/positive spikes where above_floor() mistook furniture for the floor.
            off = path[2] - floor - fix.position[2]
            if abs(off) <= self.MAP_OFF_MAX:
                self._map_off = (
                    off
                    if self._map_off is None
                    else _clamp(self._map_off + 0.2 * (off - self._map_off), self.MAP_OFF_MAX)
                )
            self._map_seen = fix.stamp
        if fix is not None and self._map_off is not None:
            x, y, z = fix.position
            fix = fix._replace(position=(x, y, z + self._map_off))
        self._pose3d.observe(
            fix,
            self._scale["throttle"],
            self._level.trim,
            vo_path=path,
            vo_time=self._last.time,
        )
        if self._pose3d.fix is None:
            self._raw_z = None
        elif self._pose3d.fix.source == "vo" and self._map_off is not None:
            self._raw_z = float(self._pose3d.fix.position[2]) - self._map_off
        elif self._pose3d.fix.source == "vo":
            self._raw_z = float(self._pose3d.fix.position[2])

    def stay_here(self, new_height: bool):
        """Your keys moved it: this is the place to stay at now."""
        self._goal = [self._ahead.value, self._right.value]
        self._leg = self._last.closer
        self._pose3d.latch_here(new_height, self._scale["throttle"], self._level.trim)
        if new_height:
            self._height = self._way_m[2]
            self._level = _Height(self._below(self._height), self._level.trim, self._scale["throttle"])
            self._throttle = self._level.trim

    def steered(self, moved: Moved | None, now: float, keys: str):
        """While your keys steer: keep the speeds up to date for when you let go."""
        if self.had_map or self._pose3d.fresh(now):
            self._no_height_s, self._height_checked, self._last_high = 0.0, now, None  # you see how high it is
        self._no_way.clear()
        self._commit_side, self._commit_until = 0, -math.inf
        self._memor_turn_side = 0
        self._last_turn_side, self._last_turn_at, self._reversals = 0, -math.inf, 0
        if "j" in keys or "l" in keys:
            self._turned, self._turn_until = now, -math.inf
        self.look(moved, hold_height="i" not in keys and "k" not in keys)

    def look(self, moved: Moved | None, hold_height: bool = True):
        """Take in a new picture."""
        if moved is None or moved.time <= self._last.time:
            return
        if moved.path is None and self._last.path is not None and moved.time - self._last.time < self.OLD_S:
            return  # without metres a turn looks like sliding: the next picture that has them covers this one too
        moved = self._real_floor(self._level_view(moved))
        last, self._last = self._last, moved
        dt = moved.time - last.time
        before, self._measured = self._measured, moved.path is not None and last.path is not None
        if self._measured:
            east, north, up, turn = np.subtract(moved.path, last.path)
            self._turn_places(math.remainder(turn, math.tau))
            sine, cosine = math.sin(moved.path[3]), math.cos(moved.path[3])
            if moved.floor is not None:
                up -= moved.floor - last.floor if last.floor is not None else 0.0  # the way up drifts, the floor does not
                high = moved.path[2] - moved.floor
                if not self.LOW_M <= high <= self.HIGH_M:
                    self._height = self._way_m[2] + up + _clamp(min(max(high, self.LOW_M), self.HIGH_M) - high, 0.3)
            self._way_m += (sine * east + cosine * north, cosine * east - sine * north, up)
        else:
            self._way_m += self._view * np.array([moved.closer - last.closer, moved.right - last.right, moved.up - last.up])
        if dt > self.BLIND_S:  # it moved an unknown way in between
            self._ahead, self._right = _Smooth(self._way_m[0]), _Smooth(self._way_m[1])
            self._real_speed = 0.0, 0.0
            map_height = self._pose3d.hold_z
            self.stay_here(new_height=True)
            self._pose3d.hold_z = map_height  # the map still knows how high it was meant to be
            return
        if self._measured and not before and moved.time - self._turned < self.TURNED_S:
            # without metres the turn had looked like sliding: go on from the last speeds that were real
            self._ahead, self._right = _Smooth(self._way_m[0]), _Smooth(self._way_m[1])
            self._ahead.speed, self._right.speed = self._real_speed
            self._goal = [self._ahead.value, self._right.value]
        else:
            self._ahead.update(self._way_m[0], dt)
            self._right.update(self._way_m[1], dt)
        if self._measured:
            self._real_speed = self._ahead.speed, self._right.speed
        if hold_height:
            prev_trim = self._level.trim
            stick = self._level.stick(self._below(self._height))
            unlocalized = self.had_map and not self._pose3d.fresh(moved.time) and moved.floor is None
            if unlocalized:
                # Without RoomFix or visible floor (e.g. a blank wall), freeze trim and cap climb tightly.
                self._level.trim = prev_trim
                out = prev_trim + _clamp(stick - prev_trim, self.CLIMB_BLIND)
            else:
                self._level.trim = self._bound_trim(prev_trim, self._level.trim, dt)
                out = self._level.trim + _clamp(stick - self._level.trim, self.CLIMB)
            self._throttle = self._bound_throttle(out)

    def _turn_places(self, turn: float):
        """The goal and the speeds stay where they are in the room while the drone turns to the right."""
        sine, cosine = math.sin(turn), math.cos(turn)
        ahead, right = self._goal[0] - self._ahead.value, self._goal[1] - self._right.value
        self._goal = [self._ahead.value + cosine * ahead + sine * right, self._right.value + cosine * right - sine * ahead]
        ahead, right = self._ahead.speed, self._right.speed
        self._ahead.speed, self._right.speed = cosine * ahead + sine * right, cosine * right - sine * ahead

    def _keep_off(self) -> tuple[float, float]:
        """m/s ahead and right, away from things seen lately that are too near, also beside and behind the drone."""
        things = self._last.things
        if not self._measured or things is None or not len(things):
            return 0.0, 0.0
        far = np.linalg.norm(things, axis=1)
        near = (far < self.KEEP_M) & (far > 0.05)
        if not near.any():
            return 0.0, 0.0
        weight = (self.KEEP_M - far[near]) / self.KEEP_M
        right, ahead = -(things[near] / far[near, None] * weight[:, None]).sum(0) / weight.sum()
        speed = self.KEEP_SPEED * min(1.0, 3 * weight.max())
        return speed * float(ahead), speed * float(right)

    @staticmethod
    def _not_into(error: tuple[float, float], away: tuple[float, float]) -> tuple[float, float]:
        """The way back to the goal, without its part towards the things to keep off."""
        size = math.hypot(*away)
        if not size:
            return error
        into = min(0.0, (error[0] * away[0] + error[1] * away[1]) / size) / size
        return error[0] - into * away[0], error[1] - into * away[1]

    def _avoid_nearby(
        self, error: tuple[float, float], wanted: tuple[float, float]
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        ahead, right = self._keep_off()
        # When live depth allows forward travel, door posts beside it must not stop it.
        if wanted[0] > 0:
            ahead = max(0.0, ahead)
        # No rear view. Limit the requested velocity, leaving braking and hover trim intact.
        velocity = max(0.0, wanted[0] + ahead), wanted[1] + right
        projected = self._not_into(error, (ahead, right))
        if projected[0] < min(0.0, error[0]):
            # Sliding along a diagonal obstacle would turn lateral error into blind retreat.
            projected = (0.0, 0.0)
        return projected, velocity

    def _learn_bias(self, i: int, change: float) -> None:
        self._bias[i] = self._known_bias[i] + _clamp(self._bias[i] + change - self._known_bias[i], self.BIAS_OFF)

    def _bound_trim(self, prev_trim: float, new_trim: float, dt: float) -> float:
        low = max(-Level.MAX_TRIM, self._known_trim - self.TRIM_OFF)
        high = min(Level.MAX_TRIM, max(self.TRIM_UP_MAX, self._known_trim + self.TRIM_OFF))
        if math.isfinite(dt) and dt > 0:
            step = self.TRIM_SLEW_PER_S * min(dt, 0.5)
            new_trim = prev_trim + _clamp(new_trim - prev_trim, step)
        return min(max(new_trim, low), high)

    def _bound_throttle(self, raw: float) -> float:
        floor = max(-Level.LIMIT, self._known_trim - self.THROTTLE_DOWN)
        return min(max(raw, floor), Level.LIMIT)

    def sticks(self, moved: Moved | None, now: float, advice: Advice | None) -> Sticks:
        """Apply live vetoes before guidance. Example: explorer.sticks(moved, now, advice if active else None)."""
        if (
            advice is not None
            and advice.why == "ok"
            and (min(self._nearest, advice.ahead) < self.CLOSE_M or self._shut(moved))
        ):
            advice = advice._replace(why="obstacle")
        sticks = self._mind_height(self._sticks_for(moved, now, advice), now)
        self._tilt.sent(now, sticks.pitch)
        return sticks

    def _mind_height(self, sticks: Sticks, now: float) -> Sticks:
        """Every stick passes here, also the bare trim in turns: down when too high, and never up without a height.

        The floor counts only after the map's first fix: a flight without a map goes on by the picture alone.
        """
        passed, self._height_checked = max(0.0, now - self._height_checked), now
        last, by_map = self._last, self._pose3d.fresh(now)
        by_floor = last.floor is not None and last.path is not None and now - last.time <= self.BLIND_S
        if by_map and self._raw_z is not None:
            self._last_high = self._raw_z
        elif by_floor:
            self._last_high = last.path[2] - last.floor
        if by_map:
            self._no_height_s = self._no_height_s or 0.0
        if self._no_height_s is None:
            return sticks
        high, down = self._last_high, 0.0
        if high is not None:
            down = self.TOO_HIGH * min(1.0, max(0.0, high - self.CEILING_Z) / 0.25)
        if by_map or by_floor:
            # twice as fast, not at once: with a map that comes and goes it would never land
            self._no_height_s = max(0.0, self._no_height_s - 2 * passed)
            if not down:
                return sticks
        else:
            self._no_height_s += passed
            low = 1.0 if high is None else min(1.0, max(0.05, (high - self.LOW_M) / 0.5))  # or gap by gap it sinks onto the furniture
            down = max(down, low * min(self.SINK, self.SINK_GROWS * self._no_height_s))
            self.message += ", height unknown: sinking"
        return sticks._replace(throttle=min(sticks.throttle, self._level.trim - down))

    def _real_floor(self, moved: Moved) -> Moved:
        """In a test flight the floor rose by 1.1 m onto the furniture, and the drone rose with it."""
        if moved.floor is None or moved.path is None:
            return moved._replace(floor=None)
        by_map = self._raw_z if self._pose3d.fresh(moved.time) else None
        if self._floor is None:  # the first one it sees may be furniture too, and without the map nothing tells
            if self.had_map and (by_map is None or by_map - (moved.path[2] - moved.floor) > self.MAP_OFF_MAX):
                return moved._replace(floor=None)
            self._floor = moved.floor
        elif moved.floor < self._floor + self.FLOOR_STEP_M:
            self._floor += 0.1 * (moved.floor - self._floor)
        elif by_map is not None and abs(moved.path[2] - moved.floor - by_map) < self.FLOOR_STEP_M:
            self._floor = moved.floor  # the measured way up had drifted
        else:
            return moved._replace(floor=None)
        return moved._replace(floor=self._floor)

    def _shut(self, moved: Moved | None) -> bool:
        """The live distance says the way is free, but it sees nothing there or has seen something there before.

        In a test flight a white wall read 1.2 to 2.2 m all the way until the drone touched it.
        """
        seen = moved or self._last
        if seen.blank:
            return True
        if seen.things is None or not len(seen.things):
            return False
        right, ahead = seen.things.T
        return bool(((np.abs(right) < self.HALF_WIDE_M) & (ahead > 0.05) & (ahead < self.IN_WAY_M)).any())

    def _sticks_for(self, moved: Moved | None, now: float, advice: Advice | None) -> Sticks:
        self.look(moved)
        if advice is not None:
            self.localize(advice.fix)
        passed, self._now = _clamp(now - self._now, 0.1), now
        blind = now - self._last.time
        # the picture's time: an old one does not get better. With measured speeds a turn hides nothing
        swinging = not self._measured and self._last.time - self._turned < self.TURNED_S
        if blind > self.BLIND_S:
            self._going = False
            self._pose3d.hold_xy = None
            self.message = "SEES TOO LITTLE, steer it or press G"
            if blind > self.BLIND_S + self.BRAKE_S:
                if self._last.time - self._turn_until > self.BACK_FOR_S:
                    if len(self._no_way) >= 2:
                        self.message = "blank walls on both sides, steer it yourself"
                    return self.drift
                self._no_way.add(self._side)
                self._turned = now
                self.message = "SEES TOO LITTLE, turning back"
                return self.drift._replace(yaw=-self._side * self.TURN)
            return self.drift
        if len(self._no_way) >= 2:
            self._turn_until = -math.inf
        placed, self._placed = self._placed, self._pose3d.fresh(now)
        if placed and not self._placed and self._scan_started > 0:
            self._edge_losses += 1
            if self._edge_losses >= self.EDGE_TRIES:
                self._scan_side, self._edge_losses = -self._scan_side, 0
        if blind <= self.OLD_S and self._placed:
            sticks_3d = self._sticks_3d(advice, now, passed)
            if sticks_3d is not None:
                if abs(sticks_3d.yaw) > 0.03:
                    self._last_yaw_sign = 1 if sticks_3d.yaw > 0 else -1
                return sticks_3d
        speed, turn = self._way(advice, now)
        if blind > self.OLD_S:
            self._going, self._goal = False, [self._ahead.value, self._right.value]
            if swinging or blind > self.OLD_S + self.BRAKE_S:
                return self.drift
            stop = [_clamp(self._scale[axis] * place.speed / 3.0, self.LIMIT) for axis, place in (("pitch", self._ahead), ("roll", self._right))]
            return self.drift._replace(pitch=self._bias[0] - stop[0], roll=self._bias[1] - stop[1])
        going = speed != 0
        if speed > 0:
            self._no_way.clear()
        if self._going and not going:
            self._goal[0] = self._ahead.value + 0.5 * self._ahead.speed  # it needs that far to stop
        self._going = going
        self._goal[0] = self._ahead.value + _clamp(self._goal[0] + speed * passed - self._ahead.value, self.LEASH)
        if turn:
            self._turned = now
            swinging = not self._measured
        if swinging:
            self._goal = [self._ahead.value, self._right.value]
        out, brake = [], self.KD_MEASURED if self._measured else self.KD
        offset = self._goal[0] - self._ahead.value, self._goal[1] - self._right.value
        errors, velocity = self._avoid_nearby(offset, (speed, 0.0))
        if (
            not swinging
            and advice is not None
            and advice.why == "obstacle"
            and self._pose3d.fresh(now)
            and self._pose3d.fix is not None
            and self._pose3d.fix.clearance is not None
            and self._pose3d.fix.clearance < self.WALL_STANDOFF_M
            and self._pose3d.fix.push != (0.0, 0.0)
        ):
            _, pr = self._pose3d.body(*self._pose3d.fix.push)
            strength = min(1.0, max(0.35, (self.WALL_STANDOFF_M - self._pose3d.fix.clearance) / 0.20))
            velocity = (velocity[0], velocity[1] + _clamp(0.10 * strength * pr, 0.10))
        if advice is not None and advice.why != "ok":
            # A remembered rear wall must not override a stop. Keep position feedback for drift.
            velocity = (0.0, velocity[1])
        self._goal = [self._ahead.value + errors[0], self._right.value + errors[1]]  # or it rocks between goal and thing
        for i, (place, axis) in enumerate(((self._ahead, "pitch"), (self._right, "roll"))):
            error = _clamp(errors[i], self.LEASH_SIDE if i else self.LEASH)
            if not swinging and (i or not going):  # on the way the push ahead is not drift
                self._learn_bias(i, self._scale[axis] * self.KI * error * passed)
            push = self._scale[axis] * (self.KP * error + brake * (velocity[i] - place.speed))
            if swinging:  # yaw without measured motion cannot distinguish sliding from turning
                push = 0.0
            out.append(self._bias[i] + _clamp(push, self.LIMIT))
        throttle = self._level.trim if swinging else self._throttle
        return Sticks(roll=out[1], pitch=out[0], throttle=throttle, yaw=turn)

    def _pd_3d(
        self,
        err_ahead: float,
        err_right: float,
        vel_ahead: float,
        vel_right: float,
        wanted_ahead: float,
        wanted_right: float,
        passed: float,
        *,
        learn_pitch: bool,
        learn_roll: bool,
        throttle: float,
        yaw: float,
    ) -> Sticks:
        out, brake = [], self.KD_MEASURED if self._measured else self.KD
        offset = err_ahead, err_right
        (err_ahead, err_right), (wanted_ahead, wanted_right) = self._avoid_nearby(
            offset, (wanted_ahead, wanted_right)
        )
        pose = self._pose3d
        if (err_ahead, err_right) != offset and pose.hold_xy is not None:  # the place to hold moves along
            east, north = pose.body(err_ahead, err_right)  # body() is its own inverse
            pose.hold_xy = [pose.x.value + east, pose.y.value + north]
        for i, (err, vel, wanted, axis, learn, leash) in enumerate(
            (
                (err_ahead, vel_ahead, wanted_ahead, "pitch", learn_pitch, self.LEASH),
                (err_right, vel_right, wanted_right, "roll", learn_roll, self.LEASH_SIDE),
            )
        ):
            clamped = _clamp(err, leash)
            if learn:
                self._learn_bias(i, self._scale[axis] * self.KI * clamped * passed)
            push = self._scale[axis] * (self.KP * clamped + brake * (wanted - vel))
            out.append(self._bias[i] + _clamp(push, self.LIMIT))
        return Sticks(roll=out[1], pitch=out[0], throttle=throttle, yaw=yaw)

    def _sticks_3d(self, advice: Advice | None, now: float, passed: float) -> Sticks | None:
        """Continuous 3D position, altitude, wall-standoff, and route controller while the place in the map is known."""
        pose = self._pose3d
        assert pose.x is not None and pose.y is not None and pose.z is not None and pose.fix is not None
        fix = pose.fix
        # Keep Scenery goal synced so fallback on fix loss is bumpless.
        self._goal = [self._ahead.value, self._right.value]
        # the picture tells speeds better than places that jump by some cm between two matches
        vel_ahead, vel_right = (self._ahead.speed, self._right.speed) if self._measured else pose.body(pose.x.speed, pose.y.speed)

        if pose.hold_z is None:
            pose.hold_z = min(max(pose.z.value, pose.HOLD_Z[0]), pose.HOLD_Z[1])

        if advice is None:
            # X off: hold exact 3D (x, y, z) in the stored room.
            self._blocked_from = self._clear_from = None
            self._turn_until = -math.inf
            self._memor_turn_side = 0
            self._scan_started = -math.inf
            self._leg = self._last.closer
            if pose.hold_xy is None:
                pose.hold_xy = [pose.x.value, pose.y.value]
            err_ahead, err_right = pose.body(pose.hold_xy[0] - pose.x.value, pose.hold_xy[1] - pose.y.value)
            throttle = pose.throttle_for(pose.hold_z, self._bound_trim, self._bound_throttle)
            self._height = self._way_m[2] + pose.hold_z - pose.z.value  # the same height when the room fix is lost
            self._level.trim = pose.level.trim
            self._throttle = throttle
            self.message = "holding 3D place. Press X to explore"
            return self._pd_3d(
                err_ahead,
                err_right,
                vel_ahead,
                vel_right,
                0.0,
                0.0,
                passed,
                learn_pitch=True,
                learn_roll=True,
                throttle=throttle,
                yaw=0.0,
            )

        # Live obstacle avoidance ALWAYS has priority over the 3D control by the map.
        # Still keep metric altitude hold active so the drone does not sag during avoidance or pauses.
        # Without a route target_z is only where it is now: following that, each rise became the new height.
        on_route = advice.why == "ok" and fix.target is not None and fix.target_z is not None
        target_z = min(max(fix.target_z if on_route else pose.hold_z, pose.CRUISE_Z[0]), pose.CRUISE_Z[1])
        throttle = pose.throttle_for(target_z, self._bound_trim, self._bound_throttle)
        self._height = self._way_m[2] + target_z - pose.z.value  # the same height when the room fix is lost
        if on_route:
            pose.hold_z = target_z  # and when X goes off
        self._level.trim = pose.level.trim
        self._throttle = throttle

        blocked = advice.why == "obstacle"
        if fix.clearance is not None and (blocked or advice.why == "ok") and now - self._matched > self.KNOWN_S:
            # New views reach the map 5 to 20 s late: in a test flight it turned on, lost its place and landed.
            self._turn_until = -math.inf
            return self._stand(vel_ahead, vel_right, passed, throttle, "waiting for the map")

        # In front of something it may still look around in place: from the board the wall is always too near to fly on.
        look_first = blocked and fix.clearance is not None and fix.target is None and len(self._seen_sectors) < self.SCAN_NEED
        if (
            now < self._turn_until
            or not (look_first or advice.why == "ok")
            or not math.isfinite(advice.ahead)
            or not (look_first or 0 < advice.forward <= 1)
            or not 0 < advice.max_yaw <= 1
            or self._no_way
        ):
            pose.hold_xy = None
            self._memor_turn_side = 0
            self._scan_started = -math.inf
            return None

        self._blocked_from = None
        # Track 360-degree observation sectors around the current neighborhood whenever depth sees clearly ahead.
        px, py = pose.x.value, pose.y.value
        heading = math.atan2(pose.forward[0], pose.forward[1])
        sector = int(((heading % math.tau) / math.tau) * self.SCAN_SECTORS) % self.SCAN_SECTORS
        if self._scan_center is None or math.hypot(px - self._scan_center[0], py - self._scan_center[1]) > self.SCAN_RADIUS_M:
            self._scan_center = (px, py)
            self._seen_sectors = set()
            self._scan_started = -math.inf
        if advice.ahead > self.CLOSE_M and sector not in self._seen_sectors:
            self._seen_sectors.add(sector)
            self._edge_losses = 0

        # 1. Proactive wall-standoff geofence with 5 cm hysteresis: gentle inward nudge + turn toward open space.
        standoff_limit = self.WALL_STANDOFF_M + (0.05 if self._standing_off else 0.0)
        if (
            fix.clearance is not None
            and fix.clearance < standoff_limit
            and fix.push != (0.0, 0.0)
        ):
            self._standing_off = True
            self._memor_turn_side = 0
            self._scan_started = -math.inf
            strength = min(1.0, max(0.35, (standoff_limit - fix.clearance) / 0.20))
            pa, pr = pose.body(fix.push[0], fix.push[1])
            # Gentle lateral centering (<= 0.13 m/s) so we clear walls smoothly without jerking blindly.
            wanted_right = _clamp(0.13 * strength * pr, 0.13)
            wanted_ahead = (
                _clamp(0.12 * strength * max(0.0, pa), 0.12)
                if advice.ahead > self.CLOSE_M + 0.45 and not blocked
                else 0.0
            )
            yaw = 0.0
            angle = fix.bearing(now)
            if angle is not None:
                yaw = math.copysign(min(0.10, advice.max_yaw), angle)
            elif pa < -0.4:
                yaw = math.copysign(
                    min(0.08, advice.max_yaw), pr if abs(pr) > 0.2 else advice.freer
                )
            pose.hold_xy = None
            self._clear_from = None
            self._going = True
            if yaw:
                self._turned = now
            self.message = "exploring, Memor wall standoff"
            return self._pd_3d(
                0.0,
                0.0,
                vel_ahead,
                vel_right,
                wanted_ahead,
                wanted_right,
                passed,
                learn_pitch=False,
                learn_roll=False,
                throttle=throttle,
                yaw=yaw,
            )
        self._standing_off = False

        # 2. Turning toward the route: hold 3D (x, y, z) in place while yawing toward the waypoint.
        angle = fix.bearing(now)
        raw = fix.raw_bearing(now)
        if angle is None and raw is not None and abs(raw) >= math.radians(170):
            side = self._memor_turn_side or self._commit_side or (1 if advice.freer >= 0 else -1)
            angle = math.copysign(abs(raw), side)
            self._commit_side, self._commit_until = side, now + self.COMMIT_S
        if angle is not None:
            # Lock turn direction while target is in the rear hemisphere so +-180 wrap never twitches left/right.
            if self._memor_turn_side == 0:
                self._memor_turn_side = 1 if angle > 0 else -1
            elif abs(angle) >= math.radians(120):
                angle = math.copysign(abs(angle), self._memor_turn_side)
            else:
                self._memor_turn_side = 1 if angle > 0 else -1
            self._scan_started = -math.inf
            if pose.hold_xy is None:
                pose.hold_xy = [pose.x.value, pose.y.value]
            if now - self._map_started >= self.TURN_S + self.TURNED_S + self.BRAKE_S:
                self._map_started = now
            self._clear_from = None
            err_ahead, err_right = pose.body(pose.hold_xy[0] - pose.x.value, pose.hold_xy[1] - pose.y.value)
            if now - self._map_started >= self.TURN_S:
                self.message = "exploring, settling after Memor turn"
                return self._pd_3d(
                    err_ahead,
                    err_right,
                    vel_ahead,
                    vel_right,
                    0.0,
                    0.0,
                    passed,
                    learn_pitch=False,
                    learn_roll=False,
                    throttle=throttle,
                    yaw=0.0,
                )
            max_y = min(0.12, advice.max_yaw)
            scale_y = min(1.0, abs(angle) / math.radians(30))
            yaw = math.copysign(max(min(0.06, max_y), max_y * scale_y), angle)
            self._turned = now
            self.message = f"exploring, Memor turn {'right' if angle > 0 else 'left'}"
            return self._pd_3d(
                err_ahead,
                err_right,
                vel_ahead,
                vel_right,
                0.0,
                0.0,
                passed,
                learn_pitch=False,
                learn_roll=False,
                throttle=throttle,
                yaw=yaw,
            )
        self._memor_turn_side = 0

        # 3. Aligned with 3D route waypoint: cruise forward, center laterally on corridor, hold altitude.
        if fix.target is not None:
            dx, dy = fix.target[0] - pose.x.value, fix.target[1] - pose.y.value
            dist = math.hypot(dx, dy)
            if dist >= 0.2:
                self._scan_started = -math.inf
                target_ahead, target_right = pose.body(dx, dy)
                wanted_ahead = min(self.SPEED * advice.forward, 0.4 * max(0.0, target_ahead))
                wanted_right = _clamp(0.35 * target_right, 0.12)
                raw = fix.raw_bearing(now)
                yaw = (
                    _clamp(0.25 * raw, min(0.08, advice.max_yaw))
                    if raw is not None and abs(raw) > math.radians(6)
                    else 0.0
                )
                pose.hold_xy = None
                if advice.ahead > self.CLOSE_M + 0.4:
                    self._leg = self._last.closer
                self._going = wanted_ahead > 0
                if self._going:
                    self._no_way.clear()
                self._clear_from = now if self._clear_from is None else self._clear_from
                if now - self._clear_from >= self.COMMIT_CLEAR_S:
                    self._commit_side, self._commit_until = 0, -math.inf
                    self._reversals = 0
                self.message = "exploring, Memor 3D route"
                return self._pd_3d(
                    0.0,
                    0.0,
                    vel_ahead,
                    vel_right,
                    wanted_ahead,
                    wanted_right,
                    passed,
                    learn_pitch=False,
                    learn_roll=False,
                    throttle=throttle,
                    yaw=yaw,
                )

        # 4. No active 3D route target inside the mapped room: observe 360 degrees in place first so MoGe-2
        # maps walls/furniture around the narrow 39 deg FOV before translating into unobserved space.
        if fix.clearance is not None and len(self._seen_sectors) < self.SCAN_NEED:
            if self._scan_started < 0:
                self._scan_started = now
                self._scan_side = self._scan_side or (1 if advice.freer >= 0 else -1)
            if now - self._scan_started < self.SCAN_MAX_S:
                self._turned = now
                doing = f"scanning surroundings ({len(self._seen_sectors)}/{self.SCAN_SECTORS})"
                yaw = self._scan_side * min(self.SCAN_YAW, advice.max_yaw)
                return self._stand(vel_ahead, vel_right, passed, throttle, doing, yaw)
            self._seen_sectors = set(range(self.SCAN_SECTORS))  # time is up
        self._scan_started = -math.inf

        # Surroundings observed and no mapped opening target left: hold 3D place safely instead of cruising blind.
        if fix.clearance is not None and abs(advice.turn) < 1e-4 and not blocked:
            return self._stand(vel_ahead, vel_right, passed, throttle, "area mapped — holding 3D place")

        # Bare fix without clearance metadata: let live advice lead with 3D altitude hold.
        pose.hold_xy = None
        return None

    def _stand(
        self, vel_ahead: float, vel_right: float, passed: float, throttle: float, doing: str, yaw: float = 0.0
    ) -> Sticks:
        """Stay at this place of the map, turning or not."""
        pose = self._pose3d
        if self._scan_started > 0:  # the place where it began: a new one after every gap let it creep into the wall
            pose.hold_xy = [*self._scan_center]
        elif pose.hold_xy is None:
            pose.hold_xy = [pose.x.value, pose.y.value]
        err_ahead, err_right = pose.body(pose.hold_xy[0] - pose.x.value, pose.hold_xy[1] - pose.y.value)
        self.message = f"exploring, {doing}"
        return self._pd_3d(
            err_ahead, err_right, vel_ahead, vel_right, 0.0, 0.0, passed,
            learn_pitch=False, learn_roll=False, throttle=throttle, yaw=yaw,
        )

    def _face_route(self, advice: Advice, now: float) -> tuple[float, float] | None:
        if advice.fix is None or not 0 < advice.forward <= 1 or self._no_way:
            return None
        if not math.isfinite(advice.ahead) or not 0 < advice.max_yaw <= 1:
            return None
        angle = advice.fix.bearing(now)
        if angle is None or now - self._last.time > self.OLD_S:
            return None
        # During yaw we cannot distinguish sliding from turning. Pause to measure motion again.
        if now - self._map_started >= self.TURN_S + self.TURNED_S + self.BRAKE_S:
            self._map_started = now
        self._clear_from = None
        if now - self._map_started >= self.TURN_S:
            self.message = "exploring, settling after Memor turn"
            return 0.0, 0.0
        self.message = f"exploring, Memor turn {'right' if angle > 0 else 'left'}"
        return 0.0, math.copysign(min(0.12, advice.max_yaw), angle)

    def _way(self, advice: Advice | None, now: float) -> tuple[float, float]:
        """Speed ahead and turn. It flies on while the way is clear; in front of an obstacle it stops, then turns to the side with more room."""
        if advice is None:
            self._blocked_from, self._clear_from, self._turn_until = None, None, -math.inf
            self._commit_side, self._commit_until = 0, -math.inf
            self._last_turn_side, self._last_turn_at, self._reversals = 0, -math.inf, 0
            self._leg = self._last.closer
            self.message = "holding this place. Press X to explore"
            return 0.0, 0.0
        if self._ever_localized and not self._pose3d.fresh(now) and advice.why in ("ok", "obstacle"):
            # Lost stored-room lock (e.g. turned onto a blank wall): never fly forward or turn on blind.
            # Hold position and calmly yaw back toward the last known room landmarks to relocalize.
            self._blocked_from = self._clear_from = None
            self._turn_until = -math.inf
            self.message = "exploring, relocalizing in room"
            side = -self._last_yaw_sign
            if self._known_turn is not None and self._last.path is not None:
                # the last turn alone does not tell: turning back it may have left the map on the other side
                back = math.remainder(self._known_turn - self._last.path[3], math.tau)
                side = 0 if abs(back) < math.radians(5) else math.copysign(1, back)
            return 0.0, side * min(0.14, advice.max_yaw)
        avoiding = self._avoidance(now)
        if avoiding is not None:
            return avoiding
        if advice.why not in ("ok", "obstacle"):
            self._blocked_from = self._clear_from = None
            self.message = f"waiting, {advice.why}"
            return 0.0, 0.0
        if advice.why == "obstacle" or self._last.closer - self._leg > self.NEARER:
            return self._blocked(advice, now)
        self._blocked_from = None
        # The map may suggest where to look, never that the path is clear.
        return self._face_route(advice, now) or self._fly_on(advice, now)

    def _avoidance(self, now: float) -> tuple[float, float] | None:
        turning_for = now - self._turn_until + self.TURN_S
        if now < self._turn_until and not (turning_for > self.TURN_LEAST_S and self.FREE_M < self._nearest < math.inf
                                             and not self._shut(None)):
            self._leg = self._last.closer
            if self._side:
                self._last_yaw_sign = 1 if self._side > 0 else -1
            self.message = f"exploring, turning {'right' if self._side > 0 else 'left'}"
            return 0.0, self._side * self.TURN
        self._turn_until = min(self._turn_until, now)
        return None

    def _choose_turn_side(self, advice: Advice, now: float) -> int:
        if self._no_way:
            return -next(iter(self._no_way))
        if self._commit_side and now < self._commit_until:
            return self._commit_side
        wanted: int | None = None
        if advice.fix is not None:
            raw = advice.fix.raw_bearing(now)
            if raw is not None and math.radians(15) < abs(raw) < math.radians(170):
                wanted = 1 if raw > 0 else -1
            elif advice.fix.push != (0.0, 0.0) and self._pose3d.fresh(now):
                _, pr = self._pose3d.body(*advice.fix.push)
                if abs(pr) > 0.3:
                    wanted = 1 if pr > 0 else -1
        if wanted is None:
            wanted = 1 if advice.freer >= 0 else -1
        # Only commit when consecutive obstacle turns start reversing back and forth (ping-pong),
        # never on a normal first turn around a single piece of furniture.
        if self._last_turn_side and now - self._last_turn_at <= self.COMMIT_S and wanted == -self._last_turn_side:
            self._reversals += 1
            if self._reversals >= 2:
                self._commit_side, self._commit_until = self._last_turn_side, now + self.COMMIT_S
                return self._last_turn_side
        elif now - self._last_turn_at > self.COMMIT_S:
            self._reversals = 0
        return wanted

    def _blocked(self, advice: Advice, now: float) -> tuple[float, float]:
        self._clear_from = None
        self._blocked_from = now if self._blocked_from is None else self._blocked_from
        self.message = "exploring, something is ahead"
        if now - self._blocked_from <= self.BLOCKED_S:
            return 0.0, 0.0
        if len(self._no_way) == 2:
            self.message = "blank walls on both sides, steer it yourself"
            return 0.0, 0.0
        self._blocked_from, self._turn_until = None, now + self.TURN_S
        self._side = self._choose_turn_side(advice, now)
        self._last_turn_side, self._last_turn_at = self._side, now
        return 0.0, 0.0

    def _fly_on(self, advice: Advice, now: float) -> tuple[float, float]:
        self._clear_from = now if self._clear_from is None else self._clear_from
        if now - self._clear_from >= self.COMMIT_CLEAR_S:
            self._commit_side, self._commit_until = 0, -math.inf
            self._reversals = 0
        self.message = "exploring"
        turn = advice.turn if abs(advice.turn) > 0.05 else 0.0
        return (self.SPEED * advice.forward if now - self._clear_from > self.CLEAR_S else 0.0), turn

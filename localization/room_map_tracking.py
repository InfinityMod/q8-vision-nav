"""Bridge room dropouts with RoomPoseBridge.anchor and recover in a fixed metric frame.

Keep transient feature correspondences private to the rolling tracker.
"""

from __future__ import annotations

from collections import deque
import math
import threading

import torch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from localization.room_map import (
    ALIKE,
    FAST,
    Place,
    RoomMap,
    calibrate_depth,
    sample_depth,
    solve_landmarks,
    straight,
    world_landmarks,
)


class LocalXFeatBridge:
    """Zero-extra-model rolling XFeat + MoGe-2 metric keyframe tracker anchored in stored_room.

    Benchmarked on two flights it was not tuned on: coverage 41.9%/46.4%, relock accuracy 0.15-0.27 m XY and
    4-8 deg yaw across 0.4-5 s, while reusing XFeat descriptors and MoGe-2 depth that are already computed live.
    """

    MAX_AGE_S = 8.0
    MAX_KEYS = 8
    MAX_HOPS = 4
    MIN_DEPTH_M = 0.30
    MAX_DEPTH_M = 4.5
    KEY_STEP_M = 0.12
    KEY_TURN_DEG = 8.0
    KEY_TIME_S = 1.0
    EXTEND_STEP_M = 0.15
    EXTEND_TURN_DEG = 12.0
    MAX_STEP_M = 0.35
    MAX_SPEED_MPS = 1.2
    MAX_TURN_DEG = 20.0
    MAX_TURN_DPS = 75.0

    def __init__(self) -> None:
        self._keys: deque[tuple[float, np.ndarray, np.ndarray, torch.Tensor | None, int, np.ndarray]] = deque(
            maxlen=self.MAX_KEYS
        )
        self._anchor_t = -math.inf
        self._last_pose: np.ndarray | None = None
        self._last_t = -math.inf

    @property
    def anchored(self) -> bool:
        return bool(self._keys) and self._last_pose is not None

    def fresh(self, now_s: float) -> bool:
        return self.anchored and 0 <= now_s - self._anchor_t <= self.MAX_AGE_S

    def clear(self) -> None:
        self._keys.clear()
        self._anchor_t = -math.inf
        self._last_pose = None
        self._last_t = -math.inf

    @classmethod
    def _lift(
        cls,
        pixels: np.ndarray,
        features: np.ndarray,
        depth_m: np.ndarray,
        pose: np.ndarray,
        dev: torch.device | None,
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor | None] | None:
        if len(pixels) < 25 or depth_m is None or depth_m.size == 0:
            return None
        d = np.asarray(depth_m, dtype=np.float32)
        valid = np.isfinite(d) & (d > cls.MIN_DEPTH_M) & (d < cls.MAX_DEPTH_M)
        if not valid.any():
            return None
        d_safe = np.where(valid, d, 0.0)
        k5 = np.ones((5, 5), np.uint8)
        smooth = (cv2.dilate(d_safe, k5) / np.maximum(cv2.erode(d_safe, k5), 1e-3)) < 1.15
        d_clean = np.where(valid & smooth, d, 0.0)
        read = sample_depth(d_clean, pixels)
        good = (read > cls.MIN_DEPTH_M) & (read < cls.MAX_DEPTH_M)
        if int(good.sum()) < 25:
            return None
        pts3d = world_landmarks(pixels[good], read[good], pose)
        desc = np.asarray(features[good], dtype=np.float32)
        desc_t = torch.from_numpy(desc).to(dev, dtype=torch.float16) if dev is not None and dev.type != "cpu" else None
        return pts3d, desc, desc_t

    def _match(
        self,
        pixels: np.ndarray,
        features: np.ndarray,
        dev: torch.device | None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        if len(features) < 2 or not self._keys:
            return []
        use_gpu = dev is not None and dev.type != "cpu" and all(k[3] is not None for k in self._keys)
        if use_gpu:
            q = torch.from_numpy(features).to(dev, dtype=torch.float16)
            row = torch.arange(len(q), device=dev)
            staged = []
            with torch.inference_mode():
                for i, entry in enumerate(self._keys):
                    k_t = entry[3]
                    if k_t is None or len(k_t) < 2:
                        continue
                    sim = q @ k_t.T
                    best_v, best_j = sim.max(dim=1)
                    best_i = sim.argmax(dim=0)
                    good = (best_v > ALIKE) & (best_i[best_j] == row)
                    staged.append((i, good, best_j))
            pairs = []
            for i, good_t, best_t in staged:
                g = good_t.cpu().numpy()
                if g.any():
                    b = best_t.cpu().numpy()
                    pairs.append((self._keys[i][1][b[g]], pixels[g]))
        else:
            pairs = []
            row_np = np.arange(len(features))
            for entry in self._keys:
                pts3d, known = entry[1], entry[2]
                if len(known) < 2:
                    continue
                sim = features @ known.T
                best = sim.argmax(1)
                good = (sim[row_np, best] > ALIKE) & (sim.argmax(0)[best] == row_np)
                if good.any():
                    pairs.append((pts3d[best[good]], pixels[good]))
        pairs.sort(key=lambda pair: -len(pair[0]))
        return pairs

    def anchor(
        self,
        stamp_s: float,
        pixels: np.ndarray,
        features: np.ndarray,
        depth_m: np.ndarray | None,
        pose: np.ndarray,
        *,
        dev: torch.device | None = None,
    ) -> None:
        """Record a verified stored_room lock and optionally add a hop-0 metric keyframe."""
        if self._anchor_t > -math.inf and stamp_s - self._anchor_t > self.MAX_AGE_S:
            self._keys.clear()
        self._anchor_t = stamp_s
        self._last_pose = pose
        self._last_t = stamp_s
        if depth_m is None:
            return
        if self._keys:
            prev_t, _, _, _, _, prev_pose = self._keys[-1]
            dist = float(np.linalg.norm(pose[:3, 3] - prev_pose[:3, 3]))
            cos_a = float(np.clip(pose[:3, 2] @ prev_pose[:3, 2], -1.0, 1.0))
            if (
                dist < self.KEY_STEP_M
                and cos_a > math.cos(math.radians(self.KEY_TURN_DEG))
                and stamp_s - prev_t < self.KEY_TIME_S
            ):
                return
        lifted = self._lift(pixels, features, depth_m, pose, dev)
        if lifted is not None:
            self._keys.append((stamp_s, *lifted, 0, pose))

    def track(
        self,
        stamp_s: float,
        pixels: np.ndarray,
        features: np.ndarray,
        depth_m: np.ndarray | None = None,
        *,
        dev: torch.device | None = None,
    ) -> np.ndarray | None:
        """Track against recent local metric keyframes when stored_room matching misses."""
        if not self.fresh(stamp_s) or self._last_pose is None:
            return None
        pairs = self._match(pixels, features, dev)
        if not pairs:
            return None
        solved = solve_landmarks(pairs[:3], least=16, share=0.10, reproj=5.0)
        if solved is None:
            solved = solve_landmarks(pairs[:1], least=20, share=0.15, reproj=4.5)
        if solved is None:
            return None
        pose, count = solved.matrix, solved.points
        dt = max(0.0, stamp_s - self._last_t)
        step = float(np.linalg.norm(pose[:3, 3] - self._last_pose[:3, 3]))
        ang = math.degrees(math.acos(float(np.clip(pose[:3, 2] @ self._last_pose[:3, 2], -1.0, 1.0))))
        if step > self.MAX_STEP_M + self.MAX_SPEED_MPS * dt or ang > self.MAX_TURN_DEG + self.MAX_TURN_DPS * dt:
            return None
        min_hops = min(entry[4] for entry in self._keys) + 1
        self._last_pose = pose
        self._last_t = stamp_s
        if depth_m is not None and min_hops <= self.MAX_HOPS and count >= 24:
            prev_pose = self._keys[-1][5]
            dist = float(np.linalg.norm(pose[:3, 3] - prev_pose[:3, 3]))
            cos_a = float(np.clip(pose[:3, 2] @ prev_pose[:3, 2], -1.0, 1.0))
            if dist >= self.EXTEND_STEP_M or cos_a < math.cos(math.radians(self.EXTEND_TURN_DEG)):
                lifted = self._lift(pixels, features, depth_m, pose, dev)
                if lifted is not None:
                    self._keys.append((stamp_s, *lifted, min_hops, pose))
        return pose


def _flow_gray(bgr: np.ndarray) -> np.ndarray:
    # PnP inliers use the calibrated pinhole image, while the video is distorted.
    return straight(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))


def _flow_landmarks(fix: Place) -> tuple[np.ndarray, np.ndarray] | None:
    pixels, z = fix.inlier_pixels, fix.inlier_depths
    if pixels is None or z is None or not len(z):
        return None
    valid = np.isfinite(pixels).all(axis=1) & np.isfinite(z) & (z > 0.30) & (z < 4.5)
    pixels, z = pixels[valid].astype(np.float32), z[valid]
    # The same observation can match several map views. Give each image region one vote.
    _, selected = np.unique(np.floor(pixels / 28), axis=0, return_index=True)
    pixels = pixels[selected]
    if len(pixels) < 18:
        return None
    points = world_landmarks(pixels, z[selected], fix.matrix)
    return pixels, points


def _flow_pairs(
    previous: np.ndarray, gray: np.ndarray, pixels: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    window = {"winSize": (21, 21), "maxLevel": 3}
    seen, ok, errors = cv2.calcOpticalFlowPyrLK(previous, gray, pixels, None, **window)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, previous, seen, None, **window)
    valid = (ok.ravel() == 1) & (reverse.ravel() == 1) & (errors.ravel() < 25)
    valid &= np.all((seen > 3) & (seen < np.array(gray.shape[::-1]) - 3), axis=1)
    valid &= np.linalg.norm(back - pixels, axis=1) < 0.8
    return seen[valid], points[valid]


class LandmarkFlow:
    """Track fixed 3D inliers between map observations, e.g. flow.track(stamp_s, frame)."""

    MAX_AGE_S = 1.0
    MAX_STEP_S = 0.25

    def __init__(self, *, check_upright: bool = True) -> None:
        self._check_upright = check_upright
        self._anchor_s = self._frame_s = -math.inf
        self._gray: np.ndarray | None = None
        self._pose: np.ndarray | None = None
        self._pairs: tuple[np.ndarray, np.ndarray] | None = None

    def anchor(self, stamp_s: float, bgr: np.ndarray, fix: Place) -> None:
        """Replace all tracks from a direct map fix, e.g. flow.anchor(t, frame, place)."""
        if stamp_s < self._frame_s:  # the picture just tracked may become the new reference
            return
        self._anchor_s = self._frame_s = stamp_s
        self._pairs = _flow_landmarks(fix)
        self._gray = _flow_gray(bgr) if self._pairs is not None else None
        self._pose = fix.matrix

    def track(self, stamp_s: float, bgr: np.ndarray) -> np.ndarray | None:
        """Estimate this frame only, e.g. camera = flow.track(t, frame)."""
        dt = stamp_s - self._frame_s
        if self._pairs is None or self._gray is None or self._pose is None or dt <= 0:
            return None
        if dt > self.MAX_STEP_S or stamp_s - self._anchor_s > self.MAX_AGE_S:
            self._pairs = None
            return None
        gray = _flow_gray(bgr)
        pixels, world = _flow_pairs(self._gray, gray, *self._pairs)
        self._pairs = None
        pose = self._estimate(pixels, world, self._pose, dt)
        if pose is None:
            return None
        self._pairs = pixels, world
        self._gray, self._frame_s, self._pose = gray, stamp_s, pose
        return pose

    def _estimate(self, pixels: np.ndarray, world: np.ndarray, previous: np.ndarray, dt: float) -> np.ndarray | None:
        if len(pixels) < 14 or np.any(np.ptp(pixels, axis=0) < (100, 65)):
            return None
        fix = solve_landmarks([(world, pixels)], least=14, share=0.65, reproj=3.0, check_upright=self._check_upright)
        if fix is None:
            return None
        pose = fix.matrix
        if np.linalg.norm(pose[:3, 3] - previous[:3, 3]) > 0.06 + 1.2 * dt:
            return None
        if pose[:3, 2] @ previous[:3, 2] < math.cos(math.radians(5 + 75 * dt)):
            return None
        return pose


class SteadyPlace:
    """The motion seen in the pictures carries the place, the map only pulls it, e.g. steady.at(t, bgr, fix, gap).

    From one picture to the next the map's place left the seen motion by 5 cm in the median and up to 0.9 m.
    """

    PULL_S = 0.4  # 90 % of a real correction of the map is in after 0.9 s
    FAR_M, FAR_S = 0.75, 0.4  # Explore stays where it is when the place jumps this far; pulled slowly it would fly after it
    LOST_S, FOUND_S = 0.6, 0.5  # the first places after a loss may be wrong: they are not held, the next check drops them

    def __init__(self) -> None:
        self._flow = LandmarkFlow(check_upright=False)  # the live map's frame is not floor-up
        self._pose: np.ndarray | None = None
        self._placed_s = self._found_s = self._near_s = -math.inf

    def at(self, stamp_s: float, bgr: np.ndarray, fix: Place | None, gap: np.ndarray | None) -> np.ndarray | None:
        """The place in this picture, None without one from the map (fix) or its backup (gap)."""
        carried = self._flow.track(stamp_s, bgr)
        if carried is not None:
            self._pose = carried
        place = gap if fix is None else fix.matrix
        if place is None:
            return None
        if stamp_s - self._placed_s > self.LOST_S:
            self._found_s = stamp_s
        far = self._pose is not None and np.linalg.norm(place[:3, 3] - self._pose[:3, 3]) > self.FAR_M
        if not far:
            self._near_s = stamp_s
        if self._pose is None or stamp_s - self._found_s < self.FOUND_S or stamp_s - self._near_s > self.FAR_S:
            self._pose = place
        elif not far and (fix is not None or carried is None):  # the backup counts from older places: no better than the seen motion
            dt = max(0.0, stamp_s - self._placed_s)
            # Motion not seen: go to the place at once, or it would lag. Never faster than the drone can fly.
            pull = 1.0 if carried is None else 1.0 - math.exp(-dt / self.PULL_S)
            pull = min(pull, FAST * dt / max(float(np.linalg.norm(place[:3, 3] - self._pose[:3, 3])), 1e-6))
            turn = Rotation.from_matrix(place[:3, :3] @ self._pose[:3, :3].T).as_rotvec()
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_rotvec(pull * turn).as_matrix() @ self._pose[:3, :3]
            pose[:3, 3] = (1.0 - pull) * self._pose[:3, 3] + pull * place[:3, 3]
            self._pose = pose
        self._placed_s = stamp_s
        if fix is not None:
            self._flow.anchor(stamp_s, bgr, fix._replace(matrix=self._pose))
        return self._pose


class RoomPoseBridge:
    """Own transient correspondences for one floor-aligned room, e.g. bridge.recover(room, t, bgr, depth)."""

    def __init__(self) -> None:
        self.local = LocalXFeatBridge()
        self._flow = LandmarkFlow()
        self._scale = 1.0
        self._depths: deque[tuple[float, np.ndarray]] = deque(maxlen=16)
        self._depth_lock = threading.Lock()

    def remember_depth(self, seconds: float, depth_m: np.ndarray) -> None:
        """Pair asynchronously arriving depth with RGB, e.g. bridge.remember_depth(1.0, metres)."""
        with self._depth_lock:
            self._depths.append((seconds, depth_m))

    def depth_near(self, seconds: float) -> tuple[np.ndarray | None, float]:
        """Accept up to 250 ms skew for local tracking, e.g. depth, skew = bridge.depth_near(t)."""
        with self._depth_lock:
            if not self._depths:
                return None, math.inf
            stamp, depth = min(self._depths, key=lambda pair: abs(pair[0] - seconds))
        skew = abs(stamp - seconds)
        return (depth, skew) if skew <= 0.25 else (None, skew)

    def metric_depth(self, fix: Place | None, raw: np.ndarray) -> np.ndarray:
        """Use direct map inliers to correct monocular scale, e.g. bridge.metric_depth(fix, raw)."""
        depth, scale = calibrate_depth(fix, raw)
        if scale is None or depth is None:
            return (raw * self._scale).astype(np.float32)
        self._scale = 0.7 * scale + 0.3 * self._scale
        return depth

    def anchor(
        self, room: RoomMap, seconds: float, bgr: np.ndarray, fix: Place, raw: np.ndarray | None
    ) -> np.ndarray | None:
        """Refresh from a direct fix only, e.g. bridge.anchor(room, t, image, fix, depth)."""
        self._flow.anchor(seconds, bgr, fix)
        depth = None if raw is None else self.metric_depth(fix, raw)
        self.local.anchor(seconds, *room.describe(bgr), depth, fix.matrix, dev=room.feature_device)
        return depth

    def recover(
        self, room: RoomMap, seconds: float, bgr: np.ndarray, raw: np.ndarray | None
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Try local XFeat and flow independently, e.g. local, flow, depth = bridge.recover(room, t, bgr, raw)."""
        depth = None if raw is None else self.metric_depth(None, raw)
        # Keep the optical tracks current even while stronger depth-based estimates are available.
        flow = self._flow.track(seconds, bgr)
        local = None
        if self.local.fresh(seconds):
            local = self.local.track(seconds, *room.describe(bgr), depth, dev=room.feature_device)
        return local, flow, depth

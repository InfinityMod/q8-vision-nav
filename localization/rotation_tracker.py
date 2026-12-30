"""Camera rotation between video frames."""

from __future__ import annotations

import cv2
import numpy as np


class RotationTracker:
    """Accumulates frame-to-frame rotation from feature tracks, assuming translation is negligible.

    An essential matrix (perception.visual_odometry) is ill-conditioned at that baseline: against a map
    of recorded clips its rotation was no better than holding still, at any field of view.

    shortcut: sliding sideways by 0.1-0.2 of the distance to the scene reads as extra turn (up to
    ~1.5x seen on a hand-held clip); use the drone's gyro if the heading must hold for long.
    """

    def __init__(self, horizontal_fov_deg: float) -> None:
        if not 1.0 <= horizontal_fov_deg < 179.0:
            raise ValueError("horizontal_fov_deg must be between 1 and 179")
        self.focal_ratio = 0.5 / np.tan(np.radians(horizontal_fov_deg) / 2)  # focal length / width
        self._previous: np.ndarray | None = None
        self._rotation = np.eye(3)

    def update(self, bgr: np.ndarray) -> np.ndarray:
        """Camera-to-start rotation in optical axes; unchanged when too few features survive."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        previous, self._previous = self._previous, gray
        if previous is None or previous.shape != gray.shape:
            return self._rotation
        source = cv2.goodFeaturesToTrack(previous, maxCorners=300, qualityLevel=0.01, minDistance=8)
        if source is None:
            return self._rotation
        flow = {"winSize": (21, 21), "maxLevel": 4}
        target, found, _ = cv2.calcOpticalFlowPyrLK(previous, gray, source, None, **flow)
        back, found_back, _ = cv2.calcOpticalFlowPyrLK(gray, previous, target, None, **flow)
        # tracks that do not lead back to their start show up as false roll
        kept = (
            (found.ravel() == 1)
            & (found_back.ravel() == 1)
            & (np.linalg.norm((back - source).reshape(-1, 2), axis=1) < 1.0)
        )
        if int(kept.sum()) >= 12:
            height, width = gray.shape
            step = fit_rotation(
                source.reshape(-1, 2)[kept],
                target.reshape(-1, 2)[kept],
                self.focal_ratio * width,
                (width, height),
            )
            self._rotation = self._rotation @ step.T
        return self._rotation


def fit_rotation(
    source: np.ndarray, target: np.ndarray, focal: float, size: tuple[int, int]
) -> np.ndarray:
    """Rotation taking the source pixels' rays to the target's, by L1 (reweighted) Kabsch."""
    centre = (np.asarray(size) - 1) / 2.0
    before, after = (
        np.column_stack(((points - centre) / focal, np.ones(len(points))))
        for points in (source, target)
    )
    before /= np.linalg.norm(before, axis=1, keepdims=True)
    after /= np.linalg.norm(after, axis=1, keepdims=True)
    weights = np.ones(len(before))
    for _ in range(10):
        u, _, vt = np.linalg.svd((after * weights[:, None]).T @ before)
        rotation = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
        residual = np.linalg.norm(after - before @ rotation.T, axis=1)
        weights = 1.0 / np.maximum(residual, 1.0 / focal)  # one-pixel floor
    return rotation

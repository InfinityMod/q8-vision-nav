"""Estimate a short relative camera trajectory from successive RGB frames."""

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np

from localization.rotation_tracker import RotationTracker

_OPTICAL_TO_LINK = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
)
_RELATIVE_NEAR = 0.5
_RELATIVE_FAR = 5.0


@dataclass(frozen=True)
class CameraPose:
    stamp_ns: int
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]


class VisualOdometry:
    """Track camera motion in relative, arbitrary units using feature parallax."""

    def __init__(
        self,
        horizontal_fov_deg: float,
        assumed_scene_depth: float = 2.5,
        history_limit: int = 1200,
    ) -> None:
        if assumed_scene_depth <= 0.0:
            raise ValueError("assumed_scene_depth must be positive")
        if history_limit < 2:
            raise ValueError("history_limit must be at least 2")
        self._tracker = RotationTracker(horizontal_fov_deg)
        self.assumed_scene_depth = assumed_scene_depth
        self._previous_gray: np.ndarray | None = None
        self._rotation = np.eye(3)
        self._position = np.zeros(3)
        self._trajectory: deque[CameraPose] = deque(maxlen=history_limit)

    @property
    def trajectory(self) -> tuple[CameraPose, ...]:
        return tuple(self._trajectory)

    def update(
        self, bgr: np.ndarray, stamp_ns: int, depth_u8: np.ndarray | None = None
    ) -> CameraPose:
        if (
            bgr.ndim != 3
            or bgr.shape[2] != 3
            or not bgr.shape[0]
            or not bgr.shape[1]
        ):
            raise ValueError("camera frame must be a non-empty HxWx3 image")
        if depth_u8 is not None and (
            depth_u8.ndim != 2 or not depth_u8.shape[0] or not depth_u8.shape[1]
        ):
            raise ValueError(
                "relative-depth image must be a non-empty single-channel image"
            )

        rotation = self._tracker.update(bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self._previous_gray is None or self._previous_gray.shape != gray.shape:
            self._previous_gray = gray
            pose = self._pose(stamp_ns)
            if not self._trajectory:
                self._trajectory.append(pose)
            return pose

        self._integrate_motion(gray, depth_u8)  # still in the previous frame's heading
        self._rotation = rotation
        self._previous_gray = gray
        pose = self._pose(stamp_ns)
        if not self._trajectory or np.linalg.norm(
            np.asarray(pose.position) - self._trajectory[-1].position
        ) >= 0.005:
            self._trajectory.append(pose)
        return pose

    def _integrate_motion(
        self, gray: np.ndarray, depth_u8: np.ndarray | None
    ) -> None:
        previous = self._previous_gray
        if previous is None:
            return
        height, width = previous.shape
        focal = self._tracker.focal_ratio * width
        camera = np.array(
            [
                [focal, 0.0, (width - 1) / 2.0],
                [0.0, focal, (height - 1) / 2.0],
                [0.0, 0.0, 1.0],
            ]
        )
        source = cv2.goodFeaturesToTrack(
            previous, maxCorners=500, qualityLevel=0.01, minDistance=8
        )
        if source is None or len(source) < 12:
            return
        target, status, errors = cv2.calcOpticalFlowPyrLK(
            previous, gray, source, None, winSize=(21, 21), maxLevel=3
        )
        if target is None or status is None or errors is None:
            return
        target_coordinates = target.reshape(-1, 2)
        valid = (
            (status.ravel() == 1)
            & np.isfinite(target_coordinates).all(axis=1)
            & (target_coordinates[:, 0] >= 0)
            & (target_coordinates[:, 0] < width)
            & (target_coordinates[:, 1] >= 0)
            & (target_coordinates[:, 1] < height)
            & (errors.ravel() < 20.0)
        )
        source_points = source.reshape(-1, 2)[valid]
        target_points = target_coordinates[valid]
        if len(source_points) < 12:
            return
        essential, mask = cv2.findEssentialMat(
            source_points,
            target_points,
            camera,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0,
        )
        if essential is None or mask is None:
            return
        _, rotation, translation, pose_mask = cv2.recoverPose(
            essential, source_points, target_points, camera, mask=mask
        )
        inliers = pose_mask.ravel() == 1
        if int(inliers.sum()) < 12 or float(inliers.mean()) < 0.25:
            return

        source_normalized = cv2.undistortPoints(
            source_points[inliers].reshape(-1, 1, 2), camera, None
        ).reshape(-1, 2)
        target_normalized = cv2.undistortPoints(
            target_points[inliers].reshape(-1, 1, 2), camera, None
        ).reshape(-1, 2)
        rays = np.column_stack((source_normalized, np.ones(len(source_normalized))))
        rotated_rays = (rotation @ rays.T).T
        predicted = rotated_rays[:, :2] / rotated_rays[:, 2, None]
        residual_px = np.linalg.norm((target_normalized - predicted) * focal, axis=1)
        parallax_px = float(np.median(residual_px))
        if math.isfinite(parallax_px) and parallax_px >= 0.35:
            if depth_u8 is None:
                scale = parallax_px / focal * self.assumed_scene_depth
            else:
                depths = _relative_depth_at_points(
                    depth_u8, target_points[inliers], width, height
                )
                scale = float(np.median(residual_px / focal * depths))
            scale = min(0.25, max(0.0, scale))
            camera_delta = -rotation.T @ translation.reshape(3)
            self._position += self._rotation @ camera_delta * scale

    def _pose(self, stamp_ns: int) -> CameraPose:
        position = _OPTICAL_TO_LINK @ self._position
        rotation = _OPTICAL_TO_LINK @ self._rotation @ _OPTICAL_TO_LINK.T
        return CameraPose(
            stamp_ns=int(stamp_ns),
            position=tuple(float(value) for value in position),
            orientation=_rotation_to_quaternion(rotation),
        )


def _rotation_to_quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
        w = 0.25 * scale
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        x = 0.25 * scale
        y = (rotation[0, 1] + rotation[1, 0]) / scale
        z = (rotation[0, 2] + rotation[2, 0]) / scale
        w = (rotation[2, 1] - rotation[1, 2]) / scale
    elif rotation[1, 1] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        x = (rotation[0, 1] + rotation[1, 0]) / scale
        y = 0.25 * scale
        z = (rotation[1, 2] + rotation[2, 1]) / scale
        w = (rotation[0, 2] - rotation[2, 0]) / scale
    else:
        scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        x = (rotation[0, 2] + rotation[2, 0]) / scale
        y = (rotation[1, 2] + rotation[2, 1]) / scale
        z = 0.25 * scale
        w = (rotation[1, 0] - rotation[0, 1]) / scale
    quaternion = np.array([x, y, z, w], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    return tuple(float(value) for value in quaternion)


def _relative_depth_at_points(
    depth_u8: np.ndarray, points: np.ndarray, image_width: int, image_height: int
) -> np.ndarray:
    depth_height, depth_width = depth_u8.shape
    image_x = np.clip(points[:, 0], 0, image_width - 1)
    image_y = np.clip(points[:, 1], 0, image_height - 1)
    depth_x = np.rint(
        image_x * (depth_width - 1) / max(1, image_width - 1)
    ).astype(int)
    depth_y = np.rint(
        image_y * (depth_height - 1) / max(1, image_height - 1)
    ).astype(int)
    values = depth_u8[depth_y, depth_x].astype(np.float64) / 255.0
    return _RELATIVE_NEAR + (1.0 - values) * (_RELATIVE_FAR - _RELATIVE_NEAR)

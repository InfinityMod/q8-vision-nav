import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from localization.rotation_tracker import RotationTracker, fit_rotation

_SIZE = (640, 360)


def _camera(focal: float) -> np.ndarray:
    return np.array([[focal, 0, (_SIZE[0] - 1) / 2], [0, focal, (_SIZE[1] - 1) / 2], [0, 0, 1.0]])


def _scene(seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).integers(0, 255, (45, 80), np.uint8)
    return cv2.cvtColor(cv2.resize(noise, _SIZE, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)


def test_tracker_turns_as_far_as_a_camera_with_the_given_field_of_view() -> None:
    # a distant scene; the camera pans 12 deg right, then pitches 12 deg about its own axis
    fov = 70.0
    scene, camera = _scene(0), _camera(_SIZE[0] / 2 / np.tan(np.radians(fov / 2)))
    tracker = RotationTracker(fov)

    for frame in range(17):
        true = Rotation.from_euler(
            "YX", (1.5 * min(frame, 8), 1.5 * max(frame - 8, 0)), degrees=True
        )
        homography = camera @ true.as_matrix().T @ np.linalg.inv(camera)
        rotation = tracker.update(cv2.warpPerspective(scene, homography, _SIZE))

    error = true.inv() * Rotation.from_matrix(rotation)
    assert np.degrees(error.magnitude()) < 0.5


def test_fit_rotation_ignores_a_minority_of_wrong_tracks() -> None:
    rng = np.random.default_rng(1)
    source = rng.uniform((0, 0), _SIZE, (100, 2))
    camera, true = _camera(686.0), Rotation.from_euler("xyz", (2, -5, 3), degrees=True)
    projected = np.column_stack((source, np.ones(100))) @ (
        camera @ true.as_matrix() @ np.linalg.inv(camera)
    ).T
    target = projected[:, :2] / projected[:, 2:]
    target[:25] += (60.0, 40.0)

    fitted = Rotation.from_matrix(fit_rotation(source, target, 686.0, _SIZE))

    assert np.degrees((true.inv() * fitted).magnitude()) == pytest.approx(0, abs=0.3)


def test_heading_holds_when_the_view_goes_blank() -> None:
    tracker = RotationTracker(39.0)
    tracker.update(_scene(0))
    blank = np.full((360, 640, 3), 128, np.uint8)
    for _ in range(2):  # tracks lost, then nothing to track
        np.testing.assert_array_equal(tracker.update(blank), np.eye(3))

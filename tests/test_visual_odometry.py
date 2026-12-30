import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("rclpy")
from perception.trail_markers import visual_trajectory_markers
from perception.visual_odometry import (
    CameraPose,
    VisualOdometry,
    _relative_depth_at_points,
)


_SCENE_FOV_DEG = 90.0  # focal length 160 px at 320 px width, see _scene_sequence


def _texture() -> np.ndarray:
    rng = np.random.default_rng(42)
    gray = rng.integers(0, 256, (240, 320), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _scene_sequence() -> list[np.ndarray]:
    rng = np.random.default_rng(42)
    height, width = 240, 320
    focal, center_x, center_y = 160.0, (width - 1) / 2, (height - 1) / 2
    points = [
        (rng.uniform(-3.0, 3.0), rng.uniform(-2.0, 2.0), rng.uniform(2.0, 8.0))
        for _ in range(160)
    ]
    patches = [
        rng.integers(0, 256, (9, 9), dtype=np.uint8)
        for _ in points
    ]
    frames = []
    for frame_index in range(9):
        gray = np.zeros((height, width), dtype=np.uint8)
        camera_x = frame_index * 0.1
        for (world_x, world_y, depth), patch in zip(points, patches):
            x = round(center_x + focal * (world_x - camera_x) / depth)
            y = round(center_y + focal * world_y / depth)
            if 5 <= x < width - 5 and 5 <= y < height - 5:
                gray[y - 4 : y + 5, x - 4 : x + 5] = patch
        frames.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    return frames


def test_visual_odometry_accumulates_a_camera_translation() -> None:
    odometry = VisualOdometry(_SCENE_FOV_DEG)

    for frame_index, frame in enumerate(_scene_sequence()):
        odometry.update(frame, frame_index * 100_000_000)

    positions = np.asarray([pose.position for pose in odometry.trajectory])
    assert len(positions) > 2
    assert np.ptp(positions, axis=0).max() > 0.05


def test_heading_follows_a_panning_camera() -> None:
    fov, (height, width) = 39.0, (240, 320)
    focal = width / 2 / np.tan(np.radians(fov / 2))
    camera = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    odometry = VisualOdometry(fov)

    for frame_index in range(9):
        pan, _ = cv2.Rodrigues(np.radians((0.0, 1.5 * frame_index, 0.0)))  # to the right
        homography = camera @ pan.T @ np.linalg.inv(camera)
        frame = cv2.warpPerspective(_texture(), homography, (width, height))
        pose = odometry.update(frame, frame_index * 100_000_000)

    heading = Rotation.from_quat(pose.orientation).as_rotvec(degrees=True)
    np.testing.assert_allclose(heading, (0, 0, -12), atol=0.5)  # link z points up


def test_static_camera_frames_do_not_create_a_trail() -> None:
    image = _texture()
    odometry = VisualOdometry(_SCENE_FOV_DEG)

    for frame_index in range(6):
        odometry.update(image, frame_index * 100_000_000)

    assert len(odometry.trajectory) == 1


def test_relative_depth_scales_camera_translation() -> None:
    close_depth = np.full((30, 40), 255, np.uint8)
    far_depth = np.zeros((30, 40), np.uint8)
    close = VisualOdometry(_SCENE_FOV_DEG)
    far = VisualOdometry(_SCENE_FOV_DEG)

    for frame_index, frame in enumerate(_scene_sequence()):
        stamp = frame_index * 100_000_000
        close.update(frame, stamp, close_depth)
        far.update(frame, stamp, far_depth)

    close_positions = np.asarray([pose.position for pose in close.trajectory])
    far_positions = np.asarray([pose.position for pose in far.trajectory])
    close_span = np.ptp(close_positions, axis=0).max()
    far_span = np.ptp(far_positions, axis=0).max()
    assert far_span > close_span * 3


def test_depth_lookup_clamps_tracks_outside_the_image() -> None:
    depth = np.zeros((252, 448), np.uint8)
    points = np.asarray([[640.0, 360.0], [-1.0, -1.0]])

    sampled = _relative_depth_at_points(depth, points, 640, 360)

    np.testing.assert_array_equal(sampled, (5.0, 5.0))


def test_rviz_draws_camera_history_in_a_fixed_frame_with_rainbow_time() -> None:
    identity = (0.0, 0.0, 0.0, 1.0)
    history = (
        CameraPose(1, (0.0, 0.0, 0.0), identity),
        CameraPose(2, (0.5, 0.1, 0.0), identity),
        CameraPose(3, (1.0, 0.2, 0.1), identity),
    )

    line, dots, legend = visual_trajectory_markers(history, 4).markers

    assert line.header.frame_id == "odom"
    assert line.type == line.LINE_LIST and len(line.points) == 4
    assert line.points[-1].x == 1.0
    assert line.colors[0].b > line.colors[0].r
    assert line.colors[-1].r > line.colors[-1].b
    assert dots.type == dots.SPHERE_LIST and len(dots.points) == 3
    assert "violet older" in legend.text and "red newer" in legend.text


def test_the_flown_way_has_no_line_across_a_gap_and_no_single_wrong_place() -> None:
    way = [(0.0, 0.0), (0.2, 0.1), (0.4, 0.2), (0.6, 3.0), (0.8, 0.4), (1.0, 0.5), (11.0, 2.5), (11.2, 2.6)]  # s, m
    history = [CameraPose(int(t * 1e9), (x, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)) for t, x in way]
    line, dots, _ = visual_trajectory_markers(history, 0, in_metres=True).markers
    assert [p.x for p in dots.points] == [0.0, 0.1, 0.2, 0.4, 0.5, 2.5, 2.6]
    assert [(a.x, b.x) for a, b in zip(line.points[::2], line.points[1::2])] == [(0.0, 0.1), (0.1, 0.2), (0.4, 0.5), (2.5, 2.6)]
    assert len(dots.colors) == 7 and len(line.colors) == 8

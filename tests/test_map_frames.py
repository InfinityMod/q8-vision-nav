import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("rclpy")
from localization.map_frames import camera_pose_from_matrix, odom_in_map


def test_camera_pose_is_converted_from_optical_axes_to_ros_link_axes() -> None:
    matrix = np.eye(4)
    matrix[:3, 3] = (1.0, 2.0, 3.0)
    matrix[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()

    pose = camera_pose_from_matrix(123, matrix)

    assert pose.stamp_ns == 123
    np.testing.assert_allclose(pose.position, (3.0, -1.0, -2.0))
    np.testing.assert_allclose(
        pose.orientation,
        Rotation.from_euler("z", -90, degrees=True).as_quat(),
        atol=1e-7,
    )


def test_the_odometry_frame_moves_so_that_the_camera_stands_in_the_room() -> None:
    def pose(euler, place):
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = Rotation.from_euler("xyz", euler).as_matrix(), place
        return matrix

    in_room, in_odom = pose((0.1, 0.2, 1.5), (2, 1, 0.5)), pose((0, 0.1, -0.7), (0.3, -2, 0))
    assert np.allclose(odom_in_map(in_room, in_odom) @ in_odom, in_room)

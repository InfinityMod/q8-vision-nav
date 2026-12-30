"""Frame names and axis changes shared by the map programs. Optical axes: z ahead, y down. ROS link axes: x ahead, z up."""

import numpy as np
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from perception.visual_odometry import _OPTICAL_TO_LINK, CameraPose

MAP_FRAME, ODOM_FRAME, CAMERA_FRAME = "room_map", "odom", "camera_link"
_OPTICAL_TO_LINK_4X4 = np.eye(4)
_OPTICAL_TO_LINK_4X4[:3, :3] = _OPTICAL_TO_LINK
_MAP_FIELDS = [
    PointField(name=name, offset=4 * index, datatype=PointField.FLOAT32, count=1)
    for index, name in enumerate(("x", "y", "z", "rgb"))
]


def camera_pose_from_matrix(stamp_ns: int, camera_to_world: np.ndarray) -> CameraPose:
    """Convert an optical-frame camera pose to the ROS camera-link convention."""
    matrix = np.asarray(camera_to_world, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Camera pose must be a finite 4x4 matrix")
    position = _OPTICAL_TO_LINK @ matrix[:3, 3]
    orientation_matrix = (
        _OPTICAL_TO_LINK @ matrix[:3, :3] @ _OPTICAL_TO_LINK.T
    )
    quaternion = Rotation.from_matrix(orientation_matrix).as_quat()
    return CameraPose(
        stamp_ns=int(stamp_ns),
        position=tuple(float(value) for value in position),
        orientation=tuple(float(value) for value in quaternion),
    )


def odom_in_map(camera_in_map: np.ndarray, camera_in_odom: np.ndarray) -> np.ndarray:
    """Where the odometry frame must sit so that the camera shows up at its place in the room."""
    return camera_in_map @ np.linalg.inv(camera_in_odom)


def _matrix(position, orientation) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = Rotation.from_quat(orientation).as_matrix(), position
    return matrix


def room_cloud(points: np.ndarray, colors: np.ndarray, stamp) -> PointCloud2:
    """RViz cloud in link axes (x ahead, z up) from optical-axis points and RGB bytes."""
    cloud = np.empty(len(points), dtype=point_cloud2.dtype_from_fields(_MAP_FIELDS))
    cloud["x"], cloud["y"], cloud["z"] = (points @ _OPTICAL_TO_LINK.T).T
    rgb = colors.astype(np.uint32)
    cloud["rgb"] = ((rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]).view(np.float32)
    return point_cloud2.create_cloud(Header(frame_id=MAP_FRAME, stamp=stamp), _MAP_FIELDS, cloud)

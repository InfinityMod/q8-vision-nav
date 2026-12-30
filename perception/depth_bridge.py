#!/usr/bin/env python3
"""Turns camera pictures into the depth, room and camera-path topics. Started by launch/hasakee_stack.launch.py."""

import os
import threading

# torch must load before cv2/rclpy: the env ships two OpenMP runtimes and the other order segfaults at model load
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:
    import torch  # noqa: F401
except ImportError:
    pass
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, Header
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import MarkerArray

from perception.q8_depth import DEFAULT_DEPTH, MogeDepth, Pixels, RelativeDepth, load_depth
from perception.trail_markers import visual_trajectory_markers
from perception.visual_odometry import CameraPose, VisualOdometry


class DepthBridge(Node):
    def __init__(self) -> None:
        super().__init__("depth_bridge")
        declare = self.declare_parameter
        self.bridge = CvBridge()
        self.visual_odometry = VisualOdometry(float(declare("camera_hfov_deg", 39.0).value))
        # newest unprocessed frame; older ones are dropped
        self._pending: tuple[Image, Pixels] | None = None
        self._visual_lock = threading.Lock()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self.tf_broadcaster = TransformBroadcaster(self)
        self.depth_model = self._init_depth_model(
            str(declare("depth_model_id", DEFAULT_DEPTH).value),
            bool(declare("use_mps", True).value),
            int(declare("depth_input_height", 252).value),
        )
        self._connect_images()
        self.visual_trajectory_pub = self.create_publisher(
            MarkerArray, "/drone/visual_trajectory_markers", 1
        )
        self.create_timer(0.1, self._publish_visual_trajectory)
        self._depth_thread = threading.Thread(target=self._worker, daemon=True)
        self._depth_thread.start()
        self.get_logger().info(f"Depth device: {self.depth_model.device if self.depth_model else 'cpu'}")

    def _connect_images(self) -> None:
        self.img_sub = self.create_subscription(
            Image, "/camera/image_raw", self.image_cb, qos_profile_sensor_data
        )
        self.depth_pub = self.create_publisher(
            Image, "/camera/depth_raw", qos_profile_sensor_data
        )
        # metres to the nearest things ahead, left, right, and to the whole view
        self.room_pub = self.create_publisher(Float32MultiArray, "/drone/room", qos_profile_sensor_data)
        # the whole picture in millimetres, for the live map
        self.depth_mm_pub = self.create_publisher(Image, "/camera/depth_mm", qos_profile_sensor_data)

    def _publish_visual_trajectory(self) -> None:
        with self._visual_lock:
            trajectory = self.visual_odometry.trajectory
        if trajectory:
            stamp_ns = self.get_clock().now().nanoseconds
            self.visual_trajectory_pub.publish(visual_trajectory_markers(trajectory, stamp_ns))

    def _publish_camera_transform(self, pose: CameraPose, header: Header) -> None:
        transform = TransformStamped()
        transform.header.stamp = header.stamp
        transform.header.frame_id = "odom"
        transform.child_frame_id = header.frame_id or "camera_link"
        transform.transform.translation.x = pose.position[0]
        transform.transform.translation.y = pose.position[1]
        transform.transform.translation.z = pose.position[2]
        (
            transform.transform.rotation.x,
            transform.transform.rotation.y,
            transform.transform.rotation.z,
            transform.transform.rotation.w,
        ) = pose.orientation
        self.tf_broadcaster.sendTransform(transform)

    def _init_depth_model(self, model_id: str, use_mps: bool, height: int) -> RelativeDepth | MogeDepth | None:
        try:
            return load_depth(model_id, use_mps, height, local_files_only=False)
        except Exception as exc:
            self.get_logger().error(
                f"No depth model, so explore will not fly forward (showing brightness instead): {exc}"
            )
            return None

    def _estimate_depth(self, bgr: Pixels) -> Pixels:
        if self.depth_model is not None:
            return self.depth_model(bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.equalizeHist(gray)

    def image_cb(self, msg: Image) -> None:
        """Queue a camera message. Example: node.image_cb(frame)."""
        self._pending = (msg, self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8"))
        self._wake.set()

    def _worker(self) -> None:
        while rclpy.ok() and not self._stopping.is_set():
            self._wake.wait()
            self._wake.clear()
            pending, self._pending = self._pending, None
            if self._stopping.is_set():
                return
            if pending is None:
                continue
            msg, bgr = pending
            depth_u8 = self._estimate_depth(bgr)
            with self._visual_lock:
                pose = self.visual_odometry.update(
                    bgr, Time.from_msg(msg.header.stamp).nanoseconds, depth_u8
                )
            self._publish_camera_transform(pose, msg.header)
            depth_msg = self.bridge.cv2_to_imgmsg(depth_u8, encoding="mono8")
            depth_msg.header = msg.header
            if self._stopping.is_set() or not rclpy.ok():
                return
            if self.depth_model is not None and self.depth_model.room is not None:
                self.room_pub.publish(Float32MultiArray(data=self.depth_model.room))
            self.depth_pub.publish(depth_msg)
            if self.depth_model is not None and self.depth_model.metres is not None and self.depth_mm_pub.get_subscription_count():
                millimetres = (self.depth_model.metres * 1000).clip(0, 65535).astype(np.uint16)
                self.depth_mm_pub.publish(self.bridge.cv2_to_imgmsg(millimetres, encoding="16UC1", header=msg.header))

    def destroy_node(self) -> None:
        """Stop background work before tearing down ROS. Example: node.destroy_node()."""
        self._stopping.set()
        self._wake.set()
        self._depth_thread.join()
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = DepthBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

"""RosLink.advice supplies live depth and the latest room fix to mac_teleop.py --explore.

latest_depth pairs the RGB camera stamp with its metric image for display. Readers leave it untouched.
The window stays the only program that talks to the drone. Nothing here can move it.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseArray
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from std_msgs.msg import Bool

from explore import Advice
from explore_relay import ExploreConfig, Inputs
from localization.room_fix_ros import FIX_TOPIC, LATCHED, MAP_STOPPED_TOPIC, MAPPING_TOPIC, RoomFixStream


class RosLink:
    def __init__(self, drone, cfg: ExploreConfig, measured=None):
        """measured(stamp, metres) gets every depth picture, with the time of the camera picture it belongs to."""
        self._drone, self._cfg, self._last, self._bridge = drone, cfg, None, CvBridge()
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)  # Ctrl-C must still land the drone
        self._node = rclpy.create_node("hasakee_window")
        self._inputs = Inputs(self._node)
        self._fixes = RoomFixStream()
        self._node.create_subscription(PoseArray, FIX_TOPIC, self._on_fix, 1)
        self._measured = measured
        self.latest_depth: tuple[float, np.ndarray] | None = None
        if measured is not None:
            self._node.create_subscription(Image, "/camera/depth_mm", self._on_depth, qos_profile_sensor_data)
        self._pictures = self._node.create_publisher(Image, "/camera/image_raw", qos_profile_sensor_data)
        self.mapping, self._told = False, None  # set by the window; sent from the ROS thread, which may hang
        self._may_map = self._node.create_publisher(Bool, MAPPING_TOPIC, LATCHED)
        self.map_stopped, self._had_map = False, False
        self._node.create_subscription(Bool, MAP_STOPPED_TOPIC, self._on_map_stopped, LATCHED)
        self._node.create_timer(1.0, self._check_map)
        self._node.create_timer(0.01, self._publish)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self):
        while rclpy.ok():
            try:
                self._executor.spin()
                return
            except ExternalShutdownException:
                return
            except Exception as exc:  # one bad message must not end the advice for the whole flight
                print(f"[ROS] {exc!r}")

    def _publish(self):
        frame = self._drone.latest_frame
        if frame is None or frame is self._last:
            return
        self._last = frame
        if self.mapping != self._told:
            self._told = self.mapping
            self._may_map.publish(Bool(data=self._told))
        picture = self._bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        picture.header.stamp = self._node.get_clock().now().to_msg()
        picture.header.frame_id = "camera_link"
        self._pictures.publish(picture)

    def _on_map_stopped(self, msg: Bool) -> None:
        self.map_stopped |= msg.data

    def _check_map(self) -> None:
        """The whole map program may have ended, then nobody sends the message."""
        there = self._node.count_publishers(MAP_STOPPED_TOPIC) > 0
        self.map_stopped |= self._had_map and not there
        self._had_map |= there

    def _on_depth(self, msg: Image) -> None:
        if msg.encoding != "16UC1":
            return
        millimetres = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, : msg.width]
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        metres = millimetres.astype(np.float32) / 1000
        # A single assignment keeps the picture and timestamp together across the two threads.
        self.latest_depth = stamp, metres
        self._measured(stamp, metres)

    def _on_fix(self, msg: PoseArray) -> None:
        # Compare camera stamps in ROS time, separately from transport timeouts.
        ros_now = self._node.get_clock().now().nanoseconds * 1e-9
        self._fixes.receive(msg, ros_now)

    def advice(self) -> Advice:
        """One snapshot for the control loop. Example: pilot.sticks(seen, now, moved, link.advice())."""
        received = time.monotonic()
        fresh_metres = 0 <= received - self._inputs.room_rx <= self._cfg.depth_timeout_s
        room = self._inputs.room
        # The depth is the fast reactive brake: straight on while it is clear. The map leads, see Explorer.
        if not fresh_metres or room is None or received - self._inputs.depth_rx > self._cfg.depth_timeout_s:
            why = "stale depth"
        elif self._inputs.obstacle:
            why = "obstacle"
        else:
            why = "ok"
        return Advice(
            1.0 if why == "ok" else 0.0,
            0.0,
            why,
            self._inputs.freer,
            room[0] if room else math.inf,
            room[3] if room else 2.0,
            fix=self._fixes.latest if fresh_metres else None,
            max_yaw=self._cfg.max_yaw,
        )

    def close(self) -> bool:
        """False when ROS hangs, as FastDDS did: then leave without it."""
        closing = threading.Thread(target=self._close, daemon=True)
        closing.start()
        closing.join(timeout=3)
        return not closing.is_alive()

    def _close(self):
        self._executor.shutdown()
        self._thread.join(timeout=2)
        self._node.destroy_node()
        rclpy.try_shutdown()

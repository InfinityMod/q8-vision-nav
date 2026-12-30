"""The newest depth pictures from ROS and what they say about the way ahead. ros_link.RosLink turns them into advice."""

import math
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

STOP_M = 1.20  # nearer than this ahead is an obstacle; gives extra braking room before turning


@dataclass
class ExploreConfig:
    max_yaw: float = 0.3
    depth_timeout_s: float = 0.5


class Inputs:
    """The newest depth picture and distances, each with the time it arrived."""

    def __init__(self, node) -> None:
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from std_msgs.msg import Float32MultiArray

        self.depth_rx = self.room_rx = -math.inf
        self.obstacle = True
        self.freer = 1  # side with more room: 1 right, -1 left
        self.rooms: deque = deque(maxlen=5)  # a blurred picture can read 0.4 m
        self.room: tuple[float, ...] | None = None  # metres ahead, left, right, whole view; None without a metric model
        # best effort matches reliable and best-effort publishers alike
        node.create_subscription(Image, "/camera/depth_raw", self._on_depth, qos_profile_sensor_data)
        node.create_subscription(Float32MultiArray, "/drone/room", self._on_room, qos_profile_sensor_data)

    def _on_room(self, msg) -> None:
        if len(msg.data) == 4 and all(math.isfinite(m) and m > 0 for m in msg.data):
            self.rooms.append(msg.data)
            self.room = tuple(float(m) for m in np.median(self.rooms, axis=0))
            self.room_rx = time.monotonic()

    def _on_depth(self, msg) -> None:
        if msg.encoding != "mono8":
            return
        self.depth_rx = time.monotonic()
        if self.room is not None:  # the room message comes just before its depth picture
            ahead, left, right, _ = self.room
            self.obstacle, self.freer = ahead < STOP_M, 1 if right > left else -1

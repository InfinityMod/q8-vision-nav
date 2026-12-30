"""Transport confirmed 6-DoF camera poses, 3D targets, and poses of the live map over ROS.

live_memor_ros publishes live_pose_message on LIVE_FIX_TOPIC.
room_map_ros fuses Memor and anchored poses of the live map and publishes fix_message on FIX_TOPIC.
RosLink feeds RoomFixStream.receive and reads latest. No model or route planning runs on the control thread.
"""

from __future__ import annotations

import math

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Pose, PoseArray, Quaternion
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from std_msgs.msg import Header

from explore import RoomFix

ROOM_FRAME = "stored_room"
LIVE_FRAME_PREFIX = "room_map:"
FIX_TOPIC = "/drone/stored_room_fix"
LIVE_FIX_TOPIC = "/drone/live_map_fix"
NO_WALL_M = 99.0
MAPPING_TOPIC = "/drone/mapping"  # Bool from the window: it flies under control, so its pictures may go into a map
MAP_STOPPED_TOPIC = "/drone/map_stopped"  # Bool from the live map: true once it cannot grow any more
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def _camera_pose(camera: np.ndarray) -> Pose:
    x, y, z = map(float, camera[:3, 3])
    qx, qy, qz, qw = map(float, Rotation.from_matrix(camera[:3, :3]).as_quat())
    return Pose(position=Point(x=x, y=y, z=z), orientation=Quaternion(x=qx, y=qy, z=qz, w=qw))


def live_pose_message(stamp: Time, camera: np.ndarray | None, generation: int) -> PoseArray:
    """Stamp an optical camera pose in the live map's current generation. Empty poses signal loss."""
    msg = PoseArray(header=Header(frame_id=f"{LIVE_FRAME_PREFIX}{generation}", stamp=stamp))
    if camera is not None:
        msg.poses.append(_camera_pose(camera))
    return msg


def decode_live_pose(msg: PoseArray) -> tuple[float, int, np.ndarray | None] | None:
    """Decode LIVE_FIX_TOPIC into (stamp_s, generation, camera_4x4 | None), or None if invalid."""
    frame = msg.header.frame_id
    if not frame.startswith(LIVE_FRAME_PREFIX):
        return None
    try:
        generation = int(frame[len(LIVE_FRAME_PREFIX) :])
    except ValueError:
        return None
    t = msg.header.stamp
    if t.nanosec >= 1_000_000_000:
        return None
    stamp = t.sec + t.nanosec * 1e-9
    if stamp <= 0:
        return None
    if len(msg.poses) == 0:
        return stamp, generation, None
    if len(msg.poses) != 1:
        return None
    p, q = msg.poses[0].position, msg.poses[0].orientation
    rotation = (q.x, q.y, q.z, q.w)
    if not all(map(math.isfinite, (p.x, p.y, p.z, *rotation))):
        return None
    if not math.isclose(math.hypot(*rotation), 1.0, abs_tol=1e-5):
        return None
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(rotation).as_matrix()
    matrix[:3, 3] = (p.x, p.y, p.z)
    if not np.isfinite(matrix).all():
        return None
    return stamp, generation, matrix


def fix_message(
    stamp: Time,
    camera: np.ndarray | None,
    target: tuple[float, float] | None,
    *,
    target_z: float | None = None,
    clearance: float | None = None,
    push: tuple[float, float] | None = None,
    source: str = "memor",
) -> PoseArray:
    """Stamp the optical camera, optional 3D route target, and clearance metadata together.

    Example: fix_message(stamp, None, None) reports loss.
    """
    msg = PoseArray(header=Header(frame_id=ROOM_FRAME, stamp=stamp))
    if camera is None:
        return msg
    msg.poses.append(_camera_pose(camera))
    z = float(camera[2, 3])
    tz = float(z if target_z is None else target_z)
    has_meta = (
        clearance is not None
        or push is not None
        or source != "memor"
        or (target is None and target_z is not None)
    )
    if target is not None:
        msg.poses.append(Pose(position=Point(x=float(target[0]), y=float(target[1]), z=tz)))
    elif has_meta:
        msg.poses.append(Pose(position=Point(x=float(camera[0, 3]), y=float(camera[1, 3]), z=tz)))
    if has_meta:
        px, py = (0.0, 0.0) if push is None else (float(push[0]), float(push[1]))
        # inf: the map knows no wall near here, as every young map. Sent like None it had switched the looking around off.
        clr = -1.0 if clearance is None or math.isnan(clearance) else min(float(clearance), NO_WALL_M)
        flags = Quaternion(
            x=1.0 if target is not None else 0.0,
            y=1.0 if source == "live" else 0.0,
            z=1.0 if target_z is not None else 0.0,
            w=1.0,
        )
        msg.poses.append(Pose(position=Point(x=px, y=py, z=clr), orientation=flags))
    return msg


def _decode(msg: PoseArray, stamp: float) -> RoomFix | None:
    if msg.header.frame_id != ROOM_FRAME or len(msg.poses) not in (1, 2, 3):
        return None
    p, q = msg.poses[0].position, msg.poses[0].orientation
    rotation = (q.x, q.y, q.z, q.w)
    if not math.isclose(math.hypot(*rotation), 1.0, abs_tol=1e-5):
        return None
    matrix = Rotation.from_quat(rotation).as_matrix()
    if not 0 < p.z < 2.6 or not np.isfinite(matrix).all() or -matrix[2, 1] < 0.8:
        return None
    if not all(map(math.isfinite, (p.x, p.y, p.z))):
        return None
    forward = (float(matrix[0, 2]), float(matrix[1, 2]))
    target: tuple[float, float] | None = None
    target_z: float | None = None
    clearance: float | None = None
    push = (0.0, 0.0)
    source = "memor"
    if len(msg.poses) >= 2:
        goal = msg.poses[1].position
        if not all(map(math.isfinite, (goal.x, goal.y, goal.z))):
            return None
        if len(msg.poses) == 2:
            target = (goal.x, goal.y)
            target_z = goal.z
        else:
            meta_p, flags = msg.poses[2].position, msg.poses[2].orientation
            if not all(map(math.isfinite, (meta_p.x, meta_p.y, meta_p.z, flags.x, flags.y, flags.z))):
                return None
            if flags.x > 0.5:
                target = (goal.x, goal.y)
            if flags.z > 0.5 or target is not None:
                target_z = goal.z
            if meta_p.z >= 0.0:
                clearance = float(meta_p.z)
            push = (float(meta_p.x), float(meta_p.y))
            source = "live" if flags.y > 0.5 else "memor"
    return RoomFix(
        stamp,
        (p.x, p.y, p.z),
        forward,
        target,
        target_z=target_z,
        clearance=clearance,
        push=push,
        source=source,
    )


class RoomFixStream:
    """Keep ordered observations. An empty array invalidates the previous fix immediately."""

    def __init__(self) -> None:
        self._stamp = -math.inf
        self._candidate: RoomFix | None = None
        self.latest: RoomFix | None = None

    def receive(self, msg: PoseArray, now: float) -> None:
        """Ignore reordering and reject clock faults. Example: stream.receive(msg, ros_now)."""
        t = msg.header.stamp
        stamp = t.sec + t.nanosec * 1e-9
        if stamp <= self._stamp:
            return
        if not 0 < stamp <= now or t.nanosec >= 1_000_000_000:
            self.latest = self._candidate = None
            return
        self._stamp = stamp
        found = _decode(msg, stamp)
        self.latest = found.confirmed_by(self._candidate) if found else None
        self._candidate = found

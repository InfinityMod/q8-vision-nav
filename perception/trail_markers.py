"""Draws the flown way in RViz."""

import colorsys
import math
from collections.abc import Sequence

from geometry_msgs.msg import Point, Vector3
from rclpy.time import Time
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray

from perception.visual_odometry import CameraPose


def _marker(index: int, shape: int, size: float, color: ColorRGBA) -> Marker:
    marker = Marker(ns="visual_odometry", id=index, type=shape, color=color)
    marker.pose.orientation.w = 1.0
    marker.scale = Vector3(x=size, y=size, z=size)
    return marker


def _joined(before: CameraPose, after: CameraPose) -> bool:
    """Could it have flown there? After a gap or a wrong match a straight line shows a way it never took."""
    seconds = min(0.6, (after.stamp_ns - before.stamp_ns) * 1e-9)
    return math.dist(before.position, after.position) <= 0.2 + 0.8 * seconds


def visual_trajectory_markers(
    trajectory: Sequence[CameraPose],
    stamp_ns: int,
    frame_id: str = "odom",
    path_label: str = "Camera path",
    in_metres: bool = False,
) -> MarkerArray:
    """Render camera history. in_metres: leave out impossible jumps."""
    header = Header(
        frame_id=frame_id, stamp=Time(nanoseconds=stamp_ns).to_msg()
    )
    line = _marker(0, Marker.LINE_LIST, 0.035, ColorRGBA(a=1.0))
    dots = _marker(1, Marker.SPHERE_LIST, 0.075, ColorRGBA(a=1.0))
    legend = _marker(
        2, Marker.TEXT_VIEW_FACING, 0.11, ColorRGBA(r=0.9, g=0.96, b=1.0, a=1.0)
    )
    points = [
        Point(x=pose.position[0], y=pose.position[1], z=pose.position[2])
        for pose in trajectory
    ]
    colors = []
    for index in range(len(points)):
        progress = 1.0 if len(points) == 1 else index / (len(points) - 1)
        red, green, blue = colorsys.hsv_to_rgb(0.75 * (1.0 - progress), 1.0, 1.0)
        colors.append(ColorRGBA(r=red, g=green, b=blue, a=1.0))
    joined = [not in_metres or _joined(*pair) for pair in zip(trajectory, trajectory[1:])]
    for index, one_flight in enumerate(joined):
        if one_flight:
            line.points.extend(points[index : index + 2])
            line.colors.extend(colors[index : index + 2])
    # A place that fits neither the one before nor the one after is a wrong match, not a flight.
    kept = [i for i in range(len(points)) if len(points) == 1 or any(joined[max(0, i - 1) : i + 1])]
    dots.points = [points[i] for i in kept]
    dots.colors = [colors[i] for i in kept]
    legend.text = f"{path_label}: violet older -> red newer"
    if trajectory:
        last = trajectory[-1].position
        legend.pose.position = Point(x=last[0], y=last[1], z=last[2] + 0.3)
    for marker in (line, dots, legend):
        marker.header = header
    return MarkerArray(markers=[line, dots, legend])

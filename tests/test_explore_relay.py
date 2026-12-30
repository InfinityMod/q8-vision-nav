import time
from types import SimpleNamespace

import pytest

pytest.importorskip("rclpy")
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

from explore_relay import ExploreConfig, Inputs
from ros_link import RosLink


def test_metres_decide_about_obstacles_and_one_blurred_picture_does_not():
    inputs = Inputs(SimpleNamespace(create_subscription=lambda *_: None))
    picture = Image(encoding="mono8", height=20, width=30, step=30, data=bytes(600))
    for room in ([2.0, 3.0, 2.0, 3.0], [2.0, 3.0, 2.0, 3.0], [0.4, 0.4, 0.4, 0.4]):
        inputs._on_room(Float32MultiArray(data=room))
        inputs._on_depth(picture)
    assert not inputs.obstacle and inputs.freer == -1
    for _ in range(3):
        inputs._on_room(Float32MultiArray(data=[0.7, 0.7, 1.5, 1.0]))
        inputs._on_depth(picture)
    assert inputs.obstacle and inputs.freer == 1


@pytest.mark.parametrize(
    ("ahead", "room_age", "depth_age", "expected"),
    [
        (3.0, 0.0, 0.0, (1.0, "ok", "fix")),
        (0.7, 0.0, 0.0, (0.0, "obstacle", "fix")),
        (3.0, 0.6, 0.0, (0.0, "stale depth", None)),
        (3.0, 0.0, 0.6, (0.0, "stale depth", "fix")),
    ],
)
def test_advice_goes_forward_only_with_fresh_depth_and_a_clear_way(ahead, room_age, depth_age, expected):
    link = RosLink.__new__(RosLink)  # without a ROS node
    link._cfg, link._fixes = ExploreConfig(), SimpleNamespace(latest="fix")
    link._inputs = Inputs(SimpleNamespace(create_subscription=lambda *_: None))
    link._inputs._on_room(Float32MultiArray(data=[ahead, 1.0, 1.0, 2.0]))
    link._inputs._on_depth(Image(encoding="mono8"))
    link._inputs.room_rx = time.monotonic() - room_age
    link._inputs.depth_rx = time.monotonic() - depth_age
    advice = link.advice()
    assert (advice.forward, advice.why, advice.fix) == expected

"""Explore's response to a matched camera, without starting a driver or sending controls."""

import math

import numpy as np
import pytest

pytest.importorskip("rclpy")
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseArray

from board_hold import Calibration, Sticks
from explore import Advice, Explorer, Moved
from localization.room_fix_ros import RoomFixStream, fix_message
from localization.room_map_ros import Discovery
from mac_teleop import Pilot
from tests.test_explore import Flight
from tests.test_room_map import camera
from tests.test_room_map_ros import Hall


def observation(
    heading: float = 0.0, x: float = 0.0, stamp: float = 110.0
) -> PoseArray:
    """Make a sighting looking toward +Y. Example: observation(90) looks right."""
    plan = Discovery(Hall())
    place = camera(x, 0, 1, heading, dip=12)
    plan.at(place)
    when = Time(sec=int(stamp), nanosec=round((stamp % 1) * 1e9))
    return fix_message(when, place, plan.look_at(place))


def guided(heading: float = 0.0, x: float = 0.0) -> Advice:
    """Replay the room topic at a fixed time. Example: guided(90)."""
    stream = RoomFixStream()
    stream.receive(observation(heading, x, 109.6), 109.7)
    stream.receive(observation(heading, x), 110.1)
    return Advice(1.0, 0.0, "ok", -1, 2.0, 2.0, fix=stream.latest)


def sticks_for(advice: Advice, now: float = 110.2) -> Sticks:
    """Start with no apparent motion. Example: sticks_for(guided())."""
    moved = Moved(now, 0, 0, 0)
    pilot = Explorer(moved, Calibration(), Sticks())
    pilot.room(advice.ahead, advice.view)
    return pilot.sticks(moved, now, advice)


def test_same_opening_turns_opposite_ways_from_opposite_places() -> None:
    right = sticks_for(guided())
    left = sticks_for(guided(x=4.0))
    assert 0 < right.yaw <= 0.12 and -0.12 <= left.yaw < 0
    assert right.pitch == left.pitch == right.throttle == left.throttle == 0
    assert sticks_for(guided(90)).yaw == 0
    assert sticks_for(guided(135)).yaw < 0
    assert sticks_for(guided()._replace(max_yaw=0.07)).yaw == pytest.approx(0.07)


def test_target_is_first_route_leg_then_the_opening_at_arrival() -> None:
    plan = Discovery(Hall())
    place = camera(0, 0, 1, 0)
    plan.at(place)
    plan.way = np.array([[0, 0, 1], [0.02, 0, 1], [-1, 1, 1], [2.8, 0, 1]])
    assert plan.look_at(place) == (-1.0, 1.0)
    assert plan.look_at(camera(2.7, 0, 1, 0)) == (3.0, 0.0)
    plan.at(camera(6, 0, 1, 0))
    assert plan.look_at(place) is None


@pytest.mark.parametrize(
    "reason", ["obstacle", "stale depth", "old cmd stamp", "stale tf", "bad cmd"]
)
def test_pose_never_overrides_live_stop(reason: str) -> None:
    blocked = guided()._replace(why=reason)
    assert sticks_for(blocked) == Sticks()
    assert sticks_for(blocked._replace(ahead=0.4)) == Sticks()


def test_wall_directly_ahead_turns_toward_open_side_without_reversing() -> None:
    advice = guided(90)
    fix = advice.fix._replace(clearance=0.25, push=(-1.0, 0.0), target=None)
    sticks = sticks_for(advice._replace(fix=fix, freer=-1))
    assert sticks.pitch == 0.0
    assert sticks.yaw < 0


def test_expired_fix_no_route_and_missing_metres_keep_live_advice() -> None:
    live = guided()._replace(turn=-0.08)
    assert sticks_for(live, 110.8).yaw == pytest.approx(-0.08)
    assert sticks_for(live._replace(ahead=math.inf)).yaw == pytest.approx(-0.08)
    assert sticks_for(live._replace(forward=0.0, turn=0.0)) == Sticks()
    assert sticks_for(guided(x=6)).yaw == 0


def test_loss_is_immediate_and_delayed_matching_cannot_restore_old_pose() -> None:
    stream = RoomFixStream()
    stream.receive(observation(), 110.1)
    assert stream.latest is not None
    stream.receive(fix_message(Time(sec=111), None, None), 111.05)
    stream.receive(observation(), 111.1)
    assert stream.latest is None


def test_one_match_or_a_repeated_frame_cannot_reverse_a_turn() -> None:
    stream = RoomFixStream()
    live = guided()
    for stamp, x, sign in (
        (110.0, 0, 0),
        (110.0, 0, 0),
        (110.4, 0, 1),
        (110.8, 4, 0),
        (111.2, 4, -1),
    ):
        stream.receive(observation(x=x, stamp=stamp), stamp + 0.1)
        yaw = sticks_for(live._replace(fix=stream.latest), stamp + 0.1).yaw
        assert np.sign(yaw) == sign
    stream.receive(observation(), 110.1)
    assert sticks_for(live._replace(fix=stream.latest), 111.3).yaw < 0


def test_a_persistent_bearing_pauses_for_motion_feedback() -> None:
    pilot = Explorer(Moved(110, 0, 0, 0), Calibration(), Sticks())
    advice = guided()
    turns = []
    for tick in range(50):
        now = 110 + tick / 10
        update = advice._replace(fix=advice.fix._replace(stamp=now))
        turns.append(pilot.sticks(Moved(now, 0, 0, 0), now, update).yaw)
    assert turns[0] > 0 and max(map(abs, turns[31:42])) == 0
    assert turns[-1] > 0


def test_rejects_bad_frame_future_time_invalid_pose_and_target() -> None:
    wrong, future, corrupt, bad_target = [observation() for _ in range(4)]
    wrong.header.frame_id = "odom"
    future.header.stamp.sec = 120
    corrupt.poses[0].orientation.w = math.nan
    bad_target.poses[1].position.x = math.inf
    for msg in (wrong, future, corrupt, bad_target):
        stream = RoomFixStream()
        stream.receive(msg, 110.1)
        assert stream.latest is None


def test_only_while_x_held_and_manual_control_always_wins() -> None:
    pilot = Pilot(Calibration(), None, True)
    pilot.key("t", None, 100, 0.7, 1.0, 0.25)
    moved = Moved(110.1, 0, 0, 0)
    pilot.explore(moved, 110.1)
    assert pilot._decide(None, 110.1, moved, guided()).yaw > 0
    assert "Memor" in pilot.message
    pilot.key("j", None, 110.2, 0.7, 1.0, 0.25)
    assert pilot.sticks(None, 110.2, moved, guided()).yaw < 0
    still = Moved(111, 0, 0, 0)
    advice = guided()
    fresh = advice._replace(fix=advice.fix._replace(stamp=110.9))
    assert pilot.sticks(None, 111, still, fresh).yaw == 0


def test_heading_converges_with_delayed_observations_and_drift() -> None:
    flight = Flight(room=8, drift=(0.02, 0.01, 0.0))
    pilot = Explorer(flight.seen, Calibration(), Sticks())
    plan, stream = Discovery(Hall()), RoomFixStream()
    for tick in range(800):
        if tick % 40 == 0:
            stamp = Time(sec=100 + tick // 100, nanosec=(tick % 100) * 10_000_000)
            pose = camera(*flight.place[:2], 1, math.degrees(flight.turn))
            plan.at(pose)
            pending = fix_message(stamp, pose, plan.look_at(pose))
        if tick % 40 == 15:
            stream.receive(pending, flight.now)
        depth = flight.ahead()
        pilot.room(depth, depth)
        live = Advice(1, 0, "ok", -1, depth, depth, fix=stream.latest)
        flight.step(pilot.sticks(flight.seen, flight.now, live))
    assert 70 < math.degrees(flight.turn) < 110
    assert flight.nearest > 2.5


def test_a_fresh_map_cannot_keep_exploring_through_lost_video() -> None:
    moved = Moved(110.1, 0, 0, 0)
    pilot = Explorer(moved, Calibration(), Sticks())
    pilot.sticks(moved, 110.1, guided())
    renewed = guided().fix._replace(stamp=114.3)
    assert pilot.sticks(None, 114.4, guided()._replace(fix=renewed)).yaw == 0
    assert pilot.lost(114.4)

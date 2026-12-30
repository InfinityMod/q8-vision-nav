"""Closed-loop 3D physics, live map bridge, altitude hold, and wall-standoff tests (offline)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("rclpy")
from builtin_interfaces.msg import Time

from board_hold import Calibration, Sighting, Sticks, TurnPulses
from explore import Advice, Explorer, Moved, RoomFix
from localization.room_fix_ros import (
    RoomFixStream,
    decode_live_pose,
    fix_message,
    live_pose_message,
)
from localization.room_map_ros import LiveBridge, LiveObstacleMap
from localization.map_frames import _OPTICAL_TO_LINK
from mac_teleop import Pilot
from tests.test_explore import Flight, Seen
from tests.test_room_map import BOARD_WALL, DIVIDER, FLOOR, camera, mapped


def _ros_time(seconds: float) -> Time:
    sec = int(seconds)
    return Time(sec=sec, nanosec=round((seconds - sec) * 1_000_000_000))


def test_live_pose_roundtrip_and_generation_reset_clears_bridge() -> None:
    pose_live = camera(0.5, -0.3, 0.2, 15.0)
    msg = live_pose_message(_ros_time(100.1), pose_live, generation=1)
    decoded = decode_live_pose(msg)
    assert decoded is not None
    stamp, gen, mat = decoded
    assert stamp == pytest.approx(100.1) and gen == 1
    assert mat is not None and np.allclose(mat, pose_live, atol=1e-5)

    # Empty pose reports explicit tracking loss.
    loss = decode_live_pose(live_pose_message(_ros_time(100.2), None, generation=1))
    assert loss is not None and loss[2] is None

    # Invalid frame or non-unit quaternion is rejected.
    bad = live_pose_message(_ros_time(100.3), pose_live, generation=1)
    bad.header.frame_id = "stored_room"
    assert decode_live_pose(bad) is None

    # Anchor the live map gen=1 to Memor in stored_room, then bridge through Memor dropout.
    world_offset = np.eye(4)
    world_offset[:3, :3] = Rotation.from_euler("z", 30.0, degrees=True).as_matrix()
    world_offset[:3, 3] = (1.2, -0.8, 0.9)

    bridge = LiveBridge()
    assert bridge.observe_live(100.0, 1, pose_live) is None  # not anchored yet
    true_room_0 = world_offset @ pose_live
    bridge.anchor(100.0, true_room_0)
    assert bridge.anchored

    pose_live_1 = camera(0.6, -0.2, 0.22, 18.0)
    bridged = bridge.observe_live(100.1, 1, pose_live_1)
    assert bridged is not None
    assert np.allclose(bridged, world_offset @ pose_live_1, atol=1e-4)

    # A sudden 1.2 m SLAM teleport jump is rejected.
    teleport = camera(1.9, -0.2, 0.22, 18.0)
    assert bridge.observe_live(100.2, 1, teleport) is None

    # A live map that starts over increments generation -> bridge drops anchor immediately.
    assert bridge.observe_live(100.3, 2, pose_live_1) is None
    assert not bridge.anchored


def test_extended_fix_message_roundtrip_with_clearance_push_and_source() -> None:
    stream = RoomFixStream()
    p0 = camera(0.0, -1.0, 0.95, 0.0)
    p1 = camera(0.02, -0.98, 0.96, 0.0)
    for t, p in ((110.0, p0), (110.08, p1)):
        msg = fix_message(
            _ros_time(t),
            p,
            (0.0, 0.5),
            target_z=1.05,
            clearance=0.55,
            push=(-1.0, 0.0),
            source="live",
        )
        stream.receive(msg, t + 0.02)
    fix = stream.latest
    assert fix is not None and fix.pose_ok
    assert fix.target == pytest.approx((0.0, 0.5))
    assert fix.target_z == pytest.approx(1.05)
    assert fix.clearance == pytest.approx(0.55)
    assert fix.push == pytest.approx((-1.0, 0.0))
    assert fix.source == "live"

    # Metadata roundtrips even when target is None (e.g. hovering with all openings visited).
    p2 = camera(0.03, -0.97, 0.97, 0.0)
    no_target = fix_message(
        _ros_time(110.16),
        p2,
        None,
        target_z=1.0,
        clearance=0.62,
        push=(0.0, 1.0),
        source="memor",
    )
    stream.receive(no_target, 110.18)
    assert stream.latest is not None and stream.latest.pose_ok
    assert stream.latest.target is None
    assert stream.latest.target_z == pytest.approx(1.0)
    assert stream.latest.clearance == pytest.approx(0.62)
    assert stream.latest.push == pytest.approx((0.0, 1.0))

    # Corrupt metadata is rejected.
    corrupt = fix_message(_ros_time(110.24), p2, (0.0, 0.5), clearance=0.5, push=(math.nan, 0.0))
    stream.receive(corrupt, 110.26)
    assert stream.latest is None


def test_room_map_clearance_and_push_points_away_from_divider() -> None:
    places = [
        camera(x, y, 1.0, h, dip)
        for x in (-1.2, 0.0, 1.2)
        for y in (-2.4, -0.6)
        for h in (0, 180)
        for dip in (0, 20)
    ]
    room = mapped([FLOOR, BOARD_WALL, DIVIDER], places)
    # Divider sits at y = -1.5, x in [-0.6, 0.6].
    clr_south, push_south = room.clearance_and_push(np.array([0.0, -1.75, 1.0]))
    clr_open, _ = room.clearance_and_push(np.array([0.0, -2.25, 1.0]))
    assert clr_south < clr_open
    assert push_south[1] < -0.5  # pushes toward -Y, away from divider at y = -1.5


def test_altitude_hold_lifts_sagging_drone_under_downward_drift() -> None:
    flight = Flight(room=6.0, start=(0.0, 0.0), drift=(0.0, 0.0, -0.06), seed=1)
    flight.place[2] = 0.45  # started sagged, as at the end of a test flight
    pilot = Explorer(flight.seen, Calibration(), Sticks())
    stream = RoomFixStream()

    for tick in range(1200):  # 12 seconds at 100 Hz, 12.5 Hz fixes from the map
        if tick % 8 == 0:
            pose = camera(
                float(flight.place[0]),
                float(flight.place[1]),
                float(flight.place[2]),
                math.degrees(flight.turn),
            )
            msg = fix_message(
                _ros_time(flight.now),
                pose,
                (0.0, 2.5),
                target_z=1.0,
                clearance=2.0,
                push=(0.0, 0.0),
                source="memor",
            )
            stream.receive(msg, flight.now)
        depth = flight.ahead()
        pilot.room(depth, depth)
        advice = Advice(1.0, 0.0, "ok", 1, depth, depth, fix=stream.latest)
        flight.step(pilot.sticks(flight.seen, flight.now, advice))

    assert 0.85 <= flight.place[2] <= 1.15
    assert abs(flight.speed[2]) < 0.12


def test_3d_hover_hold_cancels_horizontal_and_vertical_drift_when_x_released() -> None:
    flight = Flight(room=6.0, start=(0.2, -0.3), drift=(0.04, -0.04, -0.05), seed=2)
    flight.place[2] = 1.0
    pilot = Pilot(Calibration(), None, True)
    pilot.key("t", None, flight.now - 20.0, 0.7, 1.0, 0.25)
    pilot.explore(flight.seen, flight.now)
    stream = RoomFixStream()

    # Toggle X ON, then toggle X OFF after debounce -> Pilot holds 3D place for 12 s under 3D drift.
    start_xy = flight.place[:2].copy()
    max_yaw = 0.0
    for tick in range(1200):
        if tick == 75:  # 0.75 s > GO_TOGGLE_DEBOUNCE_S: second X press pauses explore
            pilot.explore(flight.seen, flight.now)
        if tick % 7 == 0:  # ~14.3 Hz
            pose = camera(
                float(flight.place[0]),
                float(flight.place[1]),
                float(flight.place[2]),
                math.degrees(flight.turn),
            )
            msg = fix_message(
                _ros_time(flight.now),
                pose,
                (2.0, 0.0),  # route is to the right, but X is NOT held -> must not yaw
                target_z=1.0,
                clearance=2.0,
                push=(0.0, 0.0),
            )
            stream.receive(msg, flight.now)
        depth = flight.ahead()
        advice = Advice(1.0, 0.0, "ok", 1, depth, depth, fix=stream.latest)
        sticks = pilot.sticks(None, flight.now, flight.seen, advice)
        if flight.now > 101.1:
            max_yaw = max(max_yaw, abs(sticks.yaw))
        flight.step(sticks)

    assert max_yaw == 0.0
    assert np.linalg.norm(flight.place[:2] - start_xy) < 0.30
    assert abs(flight.place[2] - 1.0) < 0.15


def test_wall_standoff_geofence_pushes_drone_away_before_blank_wall_trap() -> None:
    # Right wall is at x = +2.0; drone starts at x = 1.66 (0.34 m clearance < 0.50 m standoff).
    flight = Flight(room=4.0, start=(1.66, -1.0), drift=(0.02, 0.0, 0.0), seed=3)
    flight.place[2] = 1.0
    pilot = Explorer(flight.seen, Calibration(), Sticks())
    stream = RoomFixStream()
    saw_standoff = False

    for tick in range(800):  # 8 s at ~14 Hz
        if tick % 7 == 0:
            x, y, z = map(float, flight.place)
            clearance = max(0.05, 2.0 - x)
            push = (-1.0, 0.0) if clearance < 0.8 else (0.0, 0.0)
            pose = camera(x, y, z, math.degrees(flight.turn))
            msg = fix_message(
                _ros_time(flight.now),
                pose,
                (1.66, 1.5),  # even if target stays near wall, standoff pushes inward first
                target_z=1.0,
                clearance=clearance,
                push=push,
            )
            stream.receive(msg, flight.now)
        depth = flight.ahead()
        pilot.room(depth, depth)
        advice = Advice(1.0, 0.0, "ok", -1, depth, depth, fix=stream.latest)
        flight.step(pilot.sticks(flight.seen, flight.now, advice))
        if "wall standoff" in pilot.message:
            saw_standoff = True

    assert saw_standoff
    assert 2.0 - flight.place[0] > 0.42  # pushed away from the right wall to the 0.45 m geofence
    assert flight.nearest > 0.25  # never slid closer into the wall


def test_3d_route_following_flies_corridor_with_altitude_and_cross_track() -> None:
    flight = Flight(room=8.0, start=(-0.45, -1.5), drift=(0.02, 0.01, -0.04), seed=4)
    flight.place[2] = 0.55
    flight.turn = math.radians(8.0)
    pilot = Explorer(flight.seen, Calibration(), Sticks())
    stream = RoomFixStream()

    for tick in range(1500):  # 15 s
        if tick % 7 == 0:
            pose = camera(
                float(flight.place[0]),
                float(flight.place[1]),
                float(flight.place[2]),
                math.degrees(flight.turn),
            )
            msg = fix_message(
                _ros_time(flight.now),
                pose,
                (0.0, 1.2),
                target_z=1.05,
                clearance=2.0,
                push=(0.0, 0.0),
                source="live" if (tick // 7) % 3 == 0 else "memor",
            )
            stream.receive(msg, flight.now)
        depth = flight.ahead()
        pilot.room(depth, depth)
        advice = Advice(1.0, 0.0, "ok", 1, depth, depth, fix=stream.latest)
        flight.step(pilot.sticks(flight.seen, flight.now, advice))

    assert flight.place[1] > 0.2  # made steady forward progress down the corridor
    assert abs(flight.place[0]) < 0.25  # corrected cross-track offset from -0.45 toward 0.0
    assert 0.90 <= flight.place[2] <= 1.20  # lifted from 0.55 m to 1.05 m target altitude
    assert flight.nearest > 2.0


def test_single_frame_slam_teleport_rejected_without_stick_kick() -> None:
    flight = Flight(room=6.0, start=(0.0, 0.0), drift=(0.0, 0.0, 0.0), seed=5)
    flight.place[2] = 1.0
    pilot = Explorer(flight.seen, Calibration(), Sticks())
    stream = RoomFixStream()

    for tick in range(300):
        if tick % 7 == 0:
            # Inject a wild 1.8 m single-frame SLAM teleport at tick == 140.
            x = 1.8 if tick == 140 else float(flight.place[0])
            pose = camera(x, float(flight.place[1]), float(flight.place[2]), 0.0)
            msg = fix_message(_ros_time(flight.now), pose, None, target_z=1.0, clearance=2.0)
            stream.receive(msg, flight.now)
        depth = flight.ahead()
        pilot.room(depth, depth)
        pilot.localize(stream.latest)
        sticks = pilot.sticks(flight.seen, flight.now, None)
        if 140 <= tick <= 160:
            assert abs(sticks.roll) < 0.05 and abs(sticks.pitch) < 0.05
        flight.step(sticks)

    assert np.linalg.norm(flight.place[:2]) < 0.10


def test_live_obstacle_veto_overrides_3d_route_and_geofence() -> None:
    stream = RoomFixStream()
    for t in (110.0, 110.07):
        pose = camera(0.0, 0.0, 1.0, 0.0)
        msg = fix_message(
            _ros_time(t), pose, (0.0, 2.0), target_z=1.0, clearance=2.0, push=(0.0, 0.0)
        )
        stream.receive(msg, t + 0.01)

    now = 110.1
    moved = Moved(now, 0.0, 0.0, 0.0)
    pilot = Explorer(moved, Calibration(), Sticks())
    pilot.room(0.45, 0.45)  # sudden unmapped obstacle despite a clear route
    advice = Advice(1.0, 0.0, "ok", 1, 0.45, 0.45, fix=stream.latest)
    sticks = pilot.sticks(moved, now, advice)
    assert sticks.pitch == 0.0
    assert "something is ahead" in pilot.message


def test_map_push_towards_unseen_rear_keeps_sideways_clearance() -> None:
    stream = RoomFixStream()
    for stamp in (110.0, 110.07):
        pose = camera(0.0, 0.0, 1.0, 0.0)
        msg = fix_message(
            _ros_time(stamp), pose, (0.0, 2.0), clearance=0.25, push=(-0.6, -0.8)
        )
        stream.receive(msg, stamp + 0.01)
    moved = Moved(110.1, 0.0, 0.0, 0.0)
    pilot = Explorer(moved, Calibration(), Sticks())
    pilot.room(2.5, 2.5)
    advice = Advice(1.0, 0.0, "ok", 1, 2.5, 2.5, fix=stream.latest)
    sticks = pilot.sticks(moved, moved.time, advice)
    assert sticks.pitch == 0.0
    assert sticks.roll < 0.0


def test_live_obstacle_map_remembers_new_chair_outside_fov_and_ignores_floor_and_noise() -> None:
    places = [
        camera(x, -2.5, 1.0, h, dip)
        for x in (-0.8, 0.0, 0.8)
        for h in (-25, 0, 25)
        for dip in (0, 20)
    ]
    room = mapped([FLOOR, BOARD_WALL], places)
    probe = np.array([0.0, -0.85, 1.0])
    stored_clr, _ = room.clearance_and_push(probe)
    assert stored_clr >= 0.70  # open center of room in stored Memor map

    # Arbitrary rotated alignment between room_map optical axes and stored_room.
    align = np.eye(4)
    align[:3, :3] = Rotation.from_euler("xyz", (12.0, -8.0, 42.0), degrees=True).as_matrix()
    align[:3, 3] = (0.7, -1.2, 0.9)
    align_inv = np.linalg.inv(align)

    # New moved chair to the right at (x=+0.35, y=-0.85, z in [0.5, 1.3]) + floor/ceiling/2-pt noise.
    rng = np.random.default_rng(11)
    chair = np.column_stack(
        [
            rng.uniform(0.32, 0.42, 60),
            rng.uniform(-0.90, -0.80, 60),
            rng.uniform(0.5, 1.3, 60),
        ]
    )
    floor_pts = np.column_stack([rng.uniform(-0.1, 0.1, 40), rng.uniform(-0.95, -0.75, 40), np.full(40, 0.08)])
    ceil_pts = np.column_stack([rng.uniform(-0.1, 0.1, 40), rng.uniform(-0.95, -0.75, 40), np.full(40, 2.0)])
    stray_noise = np.array([[-0.05, -0.85, 1.0], [-0.05, -0.85, 1.02]])  # only 2 pts < MIN_CELL_POINTS
    pts_room = np.vstack([chair, floor_pts, ceil_pts, stray_noise])
    # Convert stored_room -> optical room_map -> link room_map (exact /drone/live_map_points format).
    pts_opt = pts_room @ align_inv[:3, :3].T + align_inv[:3, 3]
    pts_link = pts_opt @ _OPTICAL_TO_LINK.T

    obs = LiveObstacleMap()
    assert obs.update(pts_link, align, generation=1, stamp_s=100.0)
    clr, push = obs.clearance_and_push(room, probe, now_s=101.0)
    assert 0.20 <= clr <= 0.45
    assert push[0] < -0.7  # pushes left (-X), away from the chair at +0.35

    # Stale (> MAX_AGE_S) or cleared on a live map reset falls back cleanly to stored clearance.
    stale_clr, _ = obs.clearance_and_push(room, probe, now_s=120.0)
    assert stale_clr == pytest.approx(stored_clr)
    obs.clear()
    assert obs.clearance_and_push(room, probe, now_s=101.0)[0] == pytest.approx(stored_clr)


def test_sideways_avoidance_repels_from_recently_seen_live_obstacle_outside_fov() -> None:
    places = [
        camera(x, -2.5, 1.0, h, dip)
        for x in (-0.8, 0.0, 0.8)
        for h in (-25, 0, 25)
        for dip in (0, 20)
    ]
    room = mapped([FLOOR, BOARD_WALL], places)
    align = np.eye(4)
    # Place a newly seen obstacle to the RIGHT of the drone at x = +0.36, y in [-1.1, -0.4].
    rng = np.random.default_rng(19)
    side_chair_room = np.column_stack(
        [
            rng.uniform(0.34, 0.44, 160),
            rng.uniform(-1.1, -0.4, 160),
            rng.uniform(0.5, 1.3, 160),
        ]
    )
    pts_link = side_chair_room @ _OPTICAL_TO_LINK.T
    obs = LiveObstacleMap()
    assert obs.update(pts_link, align, generation=1, stamp_s=100.0)

    # Drone faces +Y (forward camera sees 2.5 m clear ahead, chair is out of the 39 deg FOV to the right).
    flight = Flight(room=6.0, start=(0.05, -0.85), drift=(0.02, 0.0, 0.0), seed=9)
    flight.place[2] = 1.0
    pilot = Explorer(flight.seen, Calibration(), Sticks())
    stream = RoomFixStream()
    saw_standoff = False

    for tick in range(700):  # 7 s at ~14 Hz
        if tick % 7 == 0:
            x, y, z = map(float, flight.place)
            clr, push = obs.clearance_and_push(room, flight.place, now_s=flight.now)
            pose = camera(x, y, z, math.degrees(flight.turn))
            msg = fix_message(
                _ros_time(flight.now),
                pose,
                (0.05, -0.2),
                target_z=1.0,
                clearance=clr,
                push=push,
            )
            stream.receive(msg, flight.now)
        # Forward live depth is completely clear (chair is off to the side!).
        pilot.room(2.5, 2.5)
        advice = Advice(1.0, 0.0, "ok", -1, 2.5, 2.5, fix=stream.latest)
        flight.step(pilot.sticks(flight.seen, flight.now, advice))
        if "wall standoff" in pilot.message:
            saw_standoff = True

    assert saw_standoff
    assert flight.place[0] < 0.03  # strafed left, away from the chair, although drift and route pull right (start=+0.05)


def test_throttle_trim_stays_tethered_under_live_memor_scale_jumps() -> None:
    """A test flight wound trim from -0.21 to +0.24 and slammed -0.50 across live scale updates."""
    flight = Flight(room=8.0, start=(0.0, 0.0), drift=(0.0, 0.0, 0.126), fade=4.0, seed=12)
    flight.place[2] = 0.95
    known_trim = -0.21
    pilot = Explorer(flight.seen, Calibration(), Sticks(throttle=known_trim))
    stream = RoomFixStream()
    sent_throttles = []

    for tick in range(1500):  # 15 s
        if tick % 7 == 0:
            # Inject a prolonged -0.45 m z bias like Live Memor's scale shift (1.00 -> 1.39).
            z_bias = -0.45 if 300 <= tick <= 1100 else 0.35
            pose = camera(
                float(flight.place[0]),
                float(flight.place[1]),
                max(0.25, float(flight.place[2]) + z_bias),
                math.degrees(flight.turn),
            )
            msg = fix_message(
                _ros_time(flight.now),
                pose,
                (0.0, 2.0),
                target_z=1.0,
                clearance=2.0,
                push=(0.0, 0.0),
            )
            stream.receive(msg, flight.now)
        depth = flight.ahead()
        pilot.room(depth, depth)
        advice = Advice(1.0, 0.0, "ok", 1, depth, depth, fix=stream.latest)
        sticks = pilot.sticks(flight.seen, flight.now, advice)
        sent_throttles.append(sticks.throttle)
        flight.step(sticks)

    assert abs(pilot.drift.throttle - known_trim) <= pilot.TRIM_OFF + 1e-9
    assert min(sent_throttles) > -0.49  # no longer pegs -0.500 dive limit
    assert max(sent_throttles) < 0.25  # no longer launches to +0.368


def test_target_directly_behind_drone_survives_sign_wrap_and_turns_toward_room() -> None:
    """Right after facing the calibration board, the open room is ~180 deg behind (+178 <-> -178)."""
    stream = RoomFixStream()
    p0 = camera(0.0, 0.0, 1.0, 0.0)
    # Bearing wraps from +178.6 deg to -178.6 deg (only 2.8 deg apart).
    stream.receive(fix_message(_ros_time(110.0), p0, (0.05, -2.0), target_z=1.0, clearance=2.0), 110.02)
    stream.receive(fix_message(_ros_time(110.08), p0, (-0.05, -2.0), target_z=1.0, clearance=2.0), 110.10)
    assert stream.latest is not None and stream.latest.pose_ok
    assert stream.latest.target == pytest.approx((-0.05, -2.0))

    moved = Moved(110.12, 0.0, 0.0, 0.0)
    pilot = Explorer(moved, Calibration(), Sticks())
    pilot.room(2.5, 2.5)
    advice = Advice(1.0, 0.0, "ok", 1, 2.5, 2.5, fix=stream.latest)
    sticks = pilot.sticks(moved, 110.12, advice)
    assert abs(sticks.yaw) > 0.05
    assert "Memor turn" in pilot.message


def test_blocked_turn_uses_memor_route_bearing_over_noisy_freer() -> None:
    """When blocked ahead, turn toward Memor's known opening on the left even if depth freer says right."""
    flight = Flight(room=8.0, start=(0.0, 0.0), drift=(0.0, 0.0, 0.0), seed=7)
    flight.place[2] = 1.0
    pilot = Explorer(flight.seen, Calibration(), Sticks())
    stream = RoomFixStream()

    for tick in range(320):  # 3.2 s: BLOCKED_S (1.5 s) + turn
        if tick % 7 == 0:
            pose = camera(
                float(flight.place[0]),
                float(flight.place[1]),
                float(flight.place[2]),
                math.degrees(flight.turn),
            )
            # Route opening is directly LEFT (-X), while noisy freer claims RIGHT (+1).
            msg = fix_message(_ros_time(flight.now), pose, (-2.5, 0.0), target_z=1.0, clearance=2.0)
            stream.receive(msg, flight.now)
        pilot.room(0.55, 0.55)
        advice = Advice(0.0, 0.0, "obstacle", 1, 0.55, 0.55, fix=stream.latest)
        flight.step(pilot.sticks(flight.seen, flight.now, advice))

    assert flight.turn < -0.3  # turned left toward Memor route, ignoring noisy freer=+1


def test_battery_fade_raises_trim_smoothly_without_sinking() -> None:
    """A test flight sank below the furniture at 4:30 when battery sag hit known_trim + TRIM_OFF."""
    known_trim = -0.11
    flight = Flight(room=8.0, start=(0.0, 0.0), drift=(0.0, 0.0, 0.0), fade=4.0, seed=21)
    flight.place[2] = 1.0
    pilot = Explorer(flight.seen, Calibration(), Sticks(throttle=known_trim))
    stream = RoomFixStream()
    min_z = math.inf

    # Gradually increase downward sag (battery fade) over 35 s of 3D flight.
    for tick in range(3500):
        # Smoothly ramp downward vertical drift so hover needs ~+0.12 trim by the end (past -0.11 + 0.12 = +0.01).
        flight.wind[2] = 0.066 - 0.15 * min(1.0, tick / 2500.0)
        if tick % 7 == 0:
            pose = camera(
                float(flight.place[0]),
                float(flight.place[1]),
                float(flight.place[2]),
                math.degrees(flight.turn),
            )
            msg = fix_message(
                _ros_time(flight.now), pose, None, target_z=1.0, clearance=2.0, push=(0.0, 0.0)
            )
            stream.receive(msg, flight.now)
        depth = flight.ahead()
        pilot.room(depth, depth)
        advice = Advice(1.0, 0.0, "ok", 1, depth, depth, fix=stream.latest)
        sticks = pilot.sticks(flight.seen, flight.now, advice)
        flight.step(sticks)
        if tick > 100:
            min_z = min(min_z, float(flight.place[2]))

    assert pilot._pose3d.level is not None
    # Trim rose smoothly above the old -0.11 + 0.12 = +0.01 cap while staying below TRIM_UP_MAX.
    assert pilot._pose3d.level.trim > known_trim + pilot.TRIM_OFF
    assert pilot._pose3d.level.trim <= pilot.TRIM_UP_MAX + 1e-9
    assert min_z > 0.65  # stayed safely above the furniture


def test_short_scenery_vo_bridges_brief_blur_dropouts_and_post_corrects_on_relock() -> None:
    """15 Hz Scenery VO bridges <= 2.0 s blur dropouts, expires past 2.0 s, and snaps back on relock."""
    moved0 = Moved(100.0, 0.0, 0.0, 0.0, path=(0.0, 0.0, 1.0, 0.0))
    pilot = Explorer(moved0, Calibration(), Sticks())
    stream = RoomFixStream()
    for t, y in ((99.9, -1.5), (100.0, -1.5)):
        msg = fix_message(
            _ros_time(t), camera(0.0, y, 1.0, 0.0), (0.0, 0.0), target_z=1.0, clearance=0.35, push=(-1.0, 0.0)
        )
        stream.receive(msg, t + 0.01)
    pilot.localize(stream.latest)
    assert pilot._pose3d.fresh(100.0)
    assert pilot._pose3d.fix.source == "memor"

    # Drop RoomFix (blurry turn) for 1.5 s while Scenery VO tracks forward +0.45 m and +20 deg right turn.
    stream.receive(fix_message(_ros_time(100.1), None, None), 100.11)
    assert stream.latest is None
    for i in range(1, 16):
        t = 100.0 + 0.1 * i
        vo_path = (0.01 * i, 0.03 * i, 1.0, math.radians(1.2 * i))
        moved = Moved(t, 0.0, 0.0, 0.0, path=vo_path)
        pilot.look(moved)
        pilot.localize(stream.latest)
        assert pilot._pose3d.fresh(t)
        assert pilot._pose3d.fix.source == "vo"
    assert pilot._pose3d.x.value == pytest.approx(0.15, abs=0.08)
    assert pilot._pose3d.y.value == pytest.approx(-1.05, abs=0.08)
    # After moving > 0.30 m from anchor, stale wall push is cleared conservatively.
    assert pilot._pose3d.fix.clearance is None

    # Fresh verified RoomFix relocks and post-corrects the pose cleanly.
    t_relock = 101.6
    relock_msg = fix_message(
        _ros_time(t_relock), camera(0.18, -1.00, 1.02, 18.0), (0.0, 0.0), target_z=1.0, clearance=1.2
    )
    stream.receive(relock_msg, t_relock + 0.01)
    stream.receive(
        fix_message(
            _ros_time(t_relock + 0.08), camera(0.18, -0.99, 1.02, 18.0), (0.0, 0.0), target_z=1.0, clearance=1.2
        ),
        t_relock + 0.09,
    )
    assert stream.latest is not None and stream.latest.source == "memor"
    pilot.look(Moved(t_relock + 0.08, 0.0, 0.0, 0.0, path=(0.18, 0.50, 1.02, math.radians(18.0))))
    pilot.localize(stream.latest)
    assert pilot._pose3d.fix.source == "memor"
    assert pilot._pose3d.y.value == pytest.approx(-1.00, abs=0.06)

    # Past VO_BRIDGE_MAX_S (2.0 s) without a new RoomFix, VO bridge must expire strictly.
    t_expired = t_relock + 0.08 + pilot._pose3d.VO_BRIDGE_MAX_S + 0.2
    pilot.look(Moved(t_expired, 0.0, 0.0, 0.0, path=(0.20, 0.55, 1.02, math.radians(18.0))))
    pilot.localize(None)
    assert not pilot._pose3d.fresh(t_expired)
    assert pilot._pose3d.fix is None


def test_furniture_floor_spike_cannot_launch_drone_into_ceiling() -> None:
    """A test flight mistook furniture for the floor, driving +0.31 climb to z=2.25 m."""
    flight = Flight(room=8.0, start=(0.0, 0.0), drift=(0.0, 0.0, 0.0), fade=4.0, seed=31)
    flight.place[2] = 1.35
    pilot = Explorer(flight.seen, Calibration(), Sticks(throttle=0.05))
    stream = RoomFixStream()
    max_z = 0.0

    for tick in range(1000):  # 10 s
        if tick % 7 == 0:
            z = float(flight.place[2])
            pose = camera(float(flight.place[0]), float(flight.place[1]), z, math.degrees(flight.turn))
            msg = fix_message(_ros_time(flight.now), pose, (0.0, 2.0), target_z=1.15, clearance=1.5)
            stream.receive(msg, flight.now)
        # Simulate above_floor() mistaking 0.80 m high furniture for the floor (path_z - floor = 0.55 m while true z = 1.35 m).
        seen = flight.seen._replace(
            path=(float(flight.place[0]), float(flight.place[1]), float(flight.place[2]), flight.turn),
            floor=float(flight.place[2]) - 0.55,
        )
        depth = flight.ahead()
        pilot.room(depth, depth)
        advice = Advice(1.0, 0.0, "ok", 1, depth, depth, fix=stream.latest)
        sticks = pilot.sticks(seen, flight.now, advice)
        flight.step(sticks)
        max_z = max(max_z, float(flight.place[2]))

    assert max_z < 1.50  # never launched toward the 2.25 m ceiling
    assert flight.place[2] < 1.30  # descended calmly toward target_z=1.15 m


def test_observe_before_fly_scans_360_in_place_before_cruising_unmapped() -> None:
    """Without a mapped 3D route, hover in place and scan surroundings before translating into blind space."""
    flight = Flight(room=8.0, start=(0.0, 0.0), drift=(0.0, 0.0, 0.0), fade=4.0, seed=32)
    flight.place[2] = 1.0
    pilot = Explorer(flight.seen, Calibration(), Sticks())
    stream = RoomFixStream()
    saw_scan = False
    max_radius_while_scanning = 0.0

    for tick in range(3000):  # 30 s
        if tick % 7 == 0:
            pose = camera(
                float(flight.place[0]),
                float(flight.place[1]),
                float(flight.place[2]),
                math.degrees(flight.turn),
            )
            msg = fix_message(_ros_time(flight.now), pose, None, target_z=1.0, clearance=2.0)
            stream.receive(msg, flight.now)
        depth = flight.ahead()
        pilot.room(depth, depth)
        advice = Advice(1.0, 0.0, "ok", 1, depth, depth, fix=stream.latest)
        flight.step(pilot.sticks(flight.seen, flight.now, advice))
        if "scanning surroundings" in pilot.message:
            saw_scan = True
            max_radius_while_scanning = max(max_radius_while_scanning, float(np.linalg.norm(flight.place[:2])))

    assert saw_scan
    assert max_radius_while_scanning < 0.35  # stayed safely in place while sweeping
    assert len(pilot._seen_sectors) >= pilot.SCAN_NEED  # swept >= 300 degrees around itself


@pytest.mark.parametrize("late, plain, wall, wind, seed", [
    (5.0, None, 1.3, 0.01, 1), (12.0, None, 1.3, 0.01, 1), (6.0, 80, 1.3, 0.01, 1),
    (6.0, None, 1.0, 0.04, 0), (6.0, None, 1.0, 0.04, 1), (12.0, None, 1.0, 0.04, 2), (12.0, None, 1.0, 0.04, 3),
])
def test_it_looks_around_only_as_fast_as_the_map_grows(late, plain, wall, wind, seed) -> None:
    """In a test flight it three times turned out of the young map, knew no height any more and landed after 7 to 11 s.

    late: s until a new view is in the map. plain: deg, the middle of a wall without anything to match. wall: m ahead.
    """
    flight = Seen(room=5.0, start=(0.0, 2.5 - wall), drift=(wind, wind, 0.0))
    flight.place[2] = 1.0
    pilot, stream, chance = Explorer(flight.seen, Calibration(), Sticks()), RoomFixStream(), np.random.default_rng(seed)
    views, coming, begin, sent, pulses = [0.0], [], flight.now, -math.inf, TurnPulses()
    apart = lambda a, b: abs(math.remainder(a - b, 360.0))
    for tick in range(18000):
        views += [heading for at, heading in coming if at <= flight.now]
        coming = [view for view in coming if view[0] > flight.now]
        if tick % 8 == 0 and flight.seen.path is not None:
            x, y, z, turn = flight.seen.path
            heading = math.degrees(turn)
            readable = plain is None or apart(heading, plain) > 25
            is_new = all(apart(heading, view) > 12 for view in views + [view for _, view in coming])
            if readable and is_new and flight.now - sent > 2.5 and abs(flight.turn_speed) < math.radians(12):
                coming.append((flight.now + late, heading))
                sent = flight.now
            known = readable and min(apart(heading, view) for view in views) < 20 and chance.random() > 0.3
            pose = camera(x, y, z, heading) if known else None
            stream.receive(fix_message(_ros_time(flight.seen.time), pose, None, target_z=1.0, clearance=math.inf), flight.now)
        ahead = flight.ahead()
        pilot.room(ahead, ahead)
        near = ahead < 1.2
        advice = Advice(0.0 if near else 1.0, 0.0, "obstacle" if near else "ok", 1, ahead, ahead, fix=stream.latest)
        sticks = pulses.shape(pilot.sticks(flight.seen, flight.now, advice), flight.now)
        flight.step(sticks if abs(sticks.yaw) > 0.14 else sticks._replace(yaw=0.0))  # the Q8 does not feel less
        assert not pilot.height_lost, f"it lands after {flight.now - begin:.0f} s with {len(views)} views"
    assert len({int(view % 360 // 30) for view in views}) >= 6
    assert flight.nearest > 0.55


def test_looking_around_never_flies_towards_what_is_ahead() -> None:
    """Something seen lately stops it although the distance ahead reads free, and the map pushes it that way."""
    pilot, now = Explorer(Moved(110.0, 0.0, 0.0, 0.0), Calibration(), Sticks()), 110.0
    fix = RoomFix(now, (0.0, 0.0, 1.0), (0.0, 1.0), None, 1.0, clearance=0.2, push=(0.0, 1.0), pose_ok=True)
    for _ in range(20):
        now += 0.05
        sticks = pilot.sticks(Moved(now, 0.0, 0.0, 0.0), now, Advice(0.0, 0.0, "obstacle", 1, 2.5, 2.5, fix=fix._replace(stamp=now)))
        assert sticks.pitch <= 0.0


@pytest.mark.parametrize("beyond", [-30, 30])
def test_lost_it_turns_back_to_where_the_map_knew_it(beyond) -> None:
    """Turning back it swung through the known part and out on the other side, and there it turned on the wrong way."""
    pilot, now = Explorer(Moved(110.0, 0.0, 0.0, 0.0), Calibration(), Sticks()), 110.0
    fix = RoomFix(now, (0.0, 0.0, 1.0), (0.0, 1.0), None, 1.0, clearance=9.0, pose_ok=True)
    advice = Advice(0.0, 0.0, "obstacle", 1, 1.0, 2.0)
    for step in range(100):
        now += 0.05
        turn = 0.0 if step < 20 else math.radians(beyond)
        seen = Moved(now, 0.0, 0.0, 0.0, path=(0.0, 0.0, 1.0, turn))
        sticks = pilot.sticks(seen, now, advice._replace(fix=fix._replace(stamp=now) if step < 20 else None))
    assert "relocalizing" in pilot.message
    assert sticks.yaw * beyond < 0


def test_after_looking_around_it_waits_for_the_map_where_it_is() -> None:
    """Not back at the place where it had looked around: it has no eyes behind."""
    pilot, now, y = Explorer(Moved(110.0, 0.0, 0.0, 0.0), Calibration(), Sticks()), 110.0, 0.0
    fix = RoomFix(now, (0.0, 0.0, 1.0), (0.0, 1.0), None, 1.0, clearance=9.0, pose_ok=True)

    def look(source: str, heading: float = 0.0) -> Sticks:
        way = math.sin(heading), math.cos(heading)
        advice = Advice(1.0, 0.06, "ok", 1, 3.0, 3.0, fix=fix._replace(stamp=now, position=(0.0, y, 1.0), forward=way, source=source))
        return pilot.sticks(Moved(now, 0.0, 0.0, 0.0), now, advice)

    for step in range(240):  # once around
        now += 0.05
        look("memor", math.radians(1.5 * step))
    for _ in range(80):
        now, y = now + 0.05, y + 0.01
        look("memor")
    for _ in range(20):
        now += 0.05
        sticks = look("live")
    assert "waiting for the map" in pilot.message
    assert sticks.pitch > -0.02  # 0.06 back to there


def test_x_stays_at_the_board_until_the_map_knows_the_place() -> None:
    pilot, now = Pilot(Calibration(drift=Sticks(), drift_known=True), to_board=True), 160.0
    pilot.took_off = 100.0
    moved = lambda: Moved(now, 0.0, 0.0, 0.0)
    known = lambda: Advice(1.0, 0.0, "ok", 1, 2.0, 2.0, fix=RoomFix(now, (0.0, 0.0, 1.0), (0.0, 1.0), None, pose_ok=True))
    board = lambda: Sighting(now, 1.3, 0.0, 0.0, 0.0)
    pilot.auto = True
    pilot.sticks(board(), now, moved(), known())
    now += 3.0
    pilot.sticks(board(), now, moved(), known()._replace(fix=None))
    pilot.explore(moved(), now)
    assert pilot.explorer is None and pilot.hold is not None
    now += 2.0
    pilot.sticks(board(), now, moved(), known())
    pilot.explore(moved(), now)
    assert pilot.explorer is not None


def test_memor_turn_commits_direction_without_twitching_near_180_deg() -> None:
    """Target bearings wobbling across +-180 deg must keep one smooth turn side instead of left/right twitching."""
    moved = Moved(110.0, 0.0, 0.0, 0.0)
    pilot = Explorer(moved, Calibration(), Sticks())
    pilot.room(2.5, 2.5)
    stream = RoomFixStream()
    p0 = camera(0.0, 0.0, 1.0, 0.0)
    # Seed initial confirmed rear-right target (+165 deg).
    stream.receive(fix_message(_ros_time(110.0), p0, (0.5, -1.9), target_z=1.0, clearance=2.0), 110.01)
    stream.receive(fix_message(_ros_time(110.08), p0, (0.4, -1.9), target_z=1.0, clearance=2.0), 110.09)

    yaws = []
    # Wobble target slightly across straight-behind (+168 deg -> -168 deg -> +172 deg -> -170 deg).
    for i, tx in enumerate((0.4, 0.2, -0.2, -0.4, 0.3, -0.3)):
        t = 110.16 + 0.08 * i
        stream.receive(fix_message(_ros_time(t), p0, (tx, -1.9), target_z=1.0, clearance=2.0), t + 0.01)
        m = Moved(t + 0.01, 0.0, 0.0, 0.0)
        advice = Advice(1.0, 0.0, "ok", 1, 2.5, 2.5, fix=stream.latest)
        sticks = pilot.sticks(m, t + 0.01, advice)
        yaws.append(sticks.yaw)

    assert all(y > 0.05 for y in yaws), f"Expected consistent right turn without twitching, got {yaws}"


def test_blank_wall_lock_loss_freezes_trim_and_relocalizes_without_flying_forward() -> None:
    """A test flight turned right onto a blank wall (ok=0, depth=2.5m), wound trim +0.12 and climbed into the ceiling."""
    flight = Flight(room=8.0, start=(0.0, 0.0), drift=(0.0, 0.0, 0.0), fade=4.0, seed=41)
    flight.place[2] = 1.10
    pilot = Explorer(flight.seen, Calibration(), Sticks(throttle=0.05))
    stream = RoomFixStream()

    # Phase 1 (2 s): locked onto stored room while turning right toward a route target on the right.
    for tick in range(200):
        if tick % 7 == 0:
            pose = camera(
                float(flight.place[0]),
                float(flight.place[1]),
                float(flight.place[2]),
                math.degrees(flight.turn),
            )
            msg = fix_message(_ros_time(flight.now), pose, (2.0, 0.0), target_z=1.0, clearance=1.5)
            stream.receive(msg, flight.now)
        depth = flight.ahead()
        pilot.room(depth, depth)
        flight.step(pilot.sticks(flight.seen, flight.now, Advice(1.0, 0.0, "ok", 1, depth, depth, fix=stream.latest)))

    assert pilot._ever_localized
    assert pilot._last_yaw_sign == 1  # turned right into the blank wall
    trim_at_loss = pilot.drift.throttle
    pos_at_loss = flight.place.copy()
    turn_at_loss = flight.turn

    # Phase 2 (10 s): lost lock on a blank wall (fix=None, MoGe-2 hallucinates 2.2 m clear, optical flow drifts down).
    stream.receive(fix_message(_ros_time(flight.now), None, None), flight.now + 0.01)
    max_thr = -1.0
    reloc_yaws = []
    for tick in range(1000):
        # Inject downward optical-flow drift on blank wall (floor=None, path=None).
        drifted = flight.seen._replace(up=flight.seen.up - 0.004 * tick, path=None, floor=None)
        pilot.room(2.2, 2.2)
        advice = Advice(1.0, 0.0, "ok", 1, 2.2, 2.2, fix=None)
        sticks = pilot.sticks(drifted, flight.now, advice)
        max_thr = max(max_thr, sticks.throttle)
        if "relocalizing" in pilot.message:
            reloc_yaws.append(sticks.yaw)
        flight.step(sticks)

    # Trim stayed frozen (no +0.066 -> +0.187 runaway) and blind climb stayed strictly bounded.
    assert pilot.drift.throttle == pytest.approx(trim_at_loss, abs=1e-6)
    assert max_thr <= trim_at_loss + pilot.CLIMB_BLIND + 1e-6
    # Reversed yaw left back toward the textured room without flying forward blind into the wall.
    assert reloc_yaws and all(y < -0.05 for y in reloc_yaws)
    assert flight.turn < turn_at_loss - 0.5
    assert np.linalg.norm(flight.place[:2] - pos_at_loss[:2]) < 0.35



def _fly_by_the_map(lift: float, seconds: float, lost=lambda since: False, start: float = 1.0, map_off=lambda since: 0.0,
                    metres: bool = True, why: str = "ok"):
    """lift: m/s the drone rises at the stick thought to be level. Returns pilot, flight, and (time, height) tuples."""
    flight = Seen(room=8.0, drift=(0.0, 0.0, lift), seed=7)
    flight.place[2] = start
    pilot, stream, heights = Pilot(Calibration(drift=Sticks(), drift_known=True), to_board=True), RoomFixStream(), []
    pilot.took_off = flight.now - 60.0
    pilot.explore(flight.seen, flight.now)
    begin = flight.now
    sank = 0.0
    for tick in range(round(seconds * 100)):
        since = flight.now - begin
        if tick % 7 == 0 and not lost(since):
            x, y, z = map(float, flight.place)
            pose = camera(x, y, z + map_off(since), math.degrees(flight.turn))
            stream.receive(fix_message(_ros_time(flight.now), pose, None, target_z=pose[2, 3], clearance=2.0), flight.now)
        elif tick % 7 == 0:
            stream.receive(fix_message(_ros_time(flight.now), None, None), flight.now + 0.01)
        seen = flight.seen
        if lost(since):  # a blank wall: the picture seems to sink and tells no metres
            sank += 0.002
        if lost(since) or not metres:
            seen = seen._replace(up=seen.up - sank, path=None)
        sticks = pilot.sticks(None, flight.now, seen, Advice(1.0, 0.0, why, 1, 2.2, 2.2, fix=stream.latest))
        if pilot.explorer is None:
            break  # it lands
        flight.step(sticks)
        heights.append((flight.now - begin, float(flight.place[2])))
    return pilot, flight, heights


@pytest.mark.parametrize("lift", [0.0, 0.1, 0.15])
def test_when_it_cannot_tell_its_height_it_sinks_and_lands(lift) -> None:
    """In a test flight: 14 s without a height, pushing up, although it had been above the limit before."""
    pilot, _, heights = _fly_by_the_map(lift, seconds=20.0, lost=lambda t: t >= 6.0)
    at_loss = next(z for t, z in heights if t >= 6.0)
    assert max(z for t, z in heights if t >= 6.0) < at_loss + 0.25
    assert heights[-1][1] < at_loss
    assert pilot.explorer is None and "HEIGHT UNKNOWN" in pilot.message
    assert heights[-1][0] < 6.0 + 3.0 + Explorer.HEIGHT_LOST_S  # the map's last place counts for up to 2.6 s


@pytest.mark.parametrize("every", [1.0, 2.0, 4.0])
def test_a_map_that_comes_and_goes_above_the_limit_does_not_let_it_climb(every) -> None:
    """Each short return of the map had sent the plain trim and started the sinking and the 6 s anew."""
    _, _, heights = _fly_by_the_map(0.15, seconds=30.0, lost=lambda t: t % every > 0.2, start=1.6)
    assert max(z for _, z in heights) < 1.85


def test_turning_without_metres_it_still_comes_down_from_above_the_limit() -> None:
    _, _, heights = _fly_by_the_map(0.12, seconds=20.0, start=1.6, metres=False, why="obstacle")
    assert max(z for _, z in heights) < 1.75


def test_a_map_that_comes_and_goes_does_not_sink_it_to_the_ground() -> None:
    _, _, heights = _fly_by_the_map(0.0, seconds=40.0, lost=lambda t: t % 6.0 > 1.5, start=1.1)
    assert min(z for _, z in heights) > 0.5


def test_a_map_that_reads_too_low_after_a_gap_does_not_lift_it() -> None:
    """In that flight the map went from 1.82 to 1.33 m while the picture showed no movement."""
    _, _, heights = _fly_by_the_map(0.0, seconds=25.0, lost=lambda t: 5.0 < t < 8.0, start=1.25, map_off=lambda t: -0.4 * (t > 5.0))
    assert max(z for _, z in heights) < 1.4


def test_a_first_map_fix_while_you_steer_counts() -> None:
    explorer = Explorer(Moved(100.0, 0.0, 0.0, 0.0), Calibration(), Sticks())
    explorer.localize(RoomFix(100.1, (0.0, 0.0, 1.0), (0.0, 1.0), None, pose_ok=True))
    explorer.steered(Moved(100.1, 0.0, 0.0, 0.0), 100.1, "w")
    explorer.localize(None)
    assert explorer.had_map


def test_your_keys_are_never_taken_over_by_the_height_landing() -> None:
    pilot, flight, _ = _fly_by_the_map(0.0, seconds=11.0, lost=lambda t: t >= 6.0)
    for _ in range(1000):
        pilot.key("w", None, flight.now, 0.3, 1.0, 0.3)
        sticks = pilot.sticks(None, flight.now, flight.seen._replace(path=None), None)
        flight.step(sticks)
    assert pilot.explorer is not None
    assert sticks.pitch > 0.2


def test_without_a_route_a_rise_does_not_become_the_new_height() -> None:
    """The target went from 0.85 to 1.35 m because the drone had drifted up to there."""
    _, _, heights = _fly_by_the_map(0.06, seconds=60.0, start=0.9)
    assert max(z for _, z in heights) < 1.15
    assert heights[-1][1] < 1.0


def test_above_the_limit_it_comes_down_although_the_trim_is_too_high() -> None:
    """At 1.8 m by the map it got 0.08 less than the trim, and that still did not bring it down."""
    _, _, heights = _fly_by_the_map(0.12, seconds=12.0, start=1.8)
    assert heights[-1][1] < Explorer.CEILING_Z + 0.15

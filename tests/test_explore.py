import math
from collections import deque

import cv2
import numpy as np
import pytest

from board_hold import Calibration, Sighting, Sticks
from perception.q8_depth import CAMERA_DOWN, _room
from board_hold import _Smooth
from explore import Advice, Explorer, Moved, RoomFix, Scenery, Things, above_floor
from explore_relay import STOP_M
from mac_teleop import Pilot, after_freeze

GO = Advice(1.0, 0.0, "ok", 1)


@pytest.fixture(autouse=True)
def _keep_the_real_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr("board_hold.CALIBRATION_FILE", tmp_path / "c.json")


class Flight:
    """A drifting drone in a square room, seen only through how the wall in front of it moves in the picture.

    fade: seconds until it has lost 63 % of its speed by itself, 3 to 6 in the test flights.
    """

    def __init__(self, room=4.0, start=(0.0, 0.0), gain=3.66, delay=0.3, drift=(0.05, 0.04, 0.05), fade=4.0, seed=0):
        self.half, self.gain, self.delay, self.fade = room / 2, gain, delay, fade
        self.wind = np.array(drift)  # m/s2 to the drone's right and ahead, m/s up
        self.place, self.speed = np.array([*start, 0.0]), np.zeros(3)  # x, y, up; heading 0 looks along y
        self.turn = self.turn_speed = 0.0
        self.now, self.sent, self.pictures, self.noise = 100.0, [], [], np.random.default_rng(seed)
        self.seen = Moved(self.now, 0.0, 0.0, 0.0)
        self.moved, self.next_picture, self.nearest = np.zeros(3), self.now, self.half
        self.blind = False

    def ahead(self) -> float:
        way = np.array([math.sin(self.turn), math.cos(self.turn)])
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.min(np.where(way != 0, (self.half * np.sign(way) - self.place[:2]) / way, np.inf)))

    def step(self, sticks: Sticks, dt=0.01):
        self.now += dt
        self.sent.append((self.now, sticks))
        s = self.sent[max(0, len(self.sent) - 1 - int(self.delay / 2 / dt))][1]
        side, way = np.array([math.cos(self.turn), -math.sin(self.turn)]), np.array([math.sin(self.turn), math.cos(self.turn)])
        push = self.gain * (s.roll * side + s.pitch * way) + self.wind[0] * side + self.wind[1] * way - self.speed[:2] / self.fade
        self.speed[:2] += dt * push
        self.speed[2] += dt * (0.6 * s.throttle + self.wind[2] - self.speed[2]) / 0.3
        self.turn_speed += dt * (8.3 * s.yaw - self.turn_speed / 0.3)  # 2.5 to 3.1 rad/s at full stick in the recordings
        self.turn += dt * self.turn_speed
        self.place += dt * self.speed
        far = max(0.1, self.ahead())
        self.moved += dt * np.array([self.speed[:2] @ side / far + self.turn_speed, self.speed[2] / far, self.speed[:2] @ way / far])
        self.nearest = min(self.nearest, self.half - float(np.abs(self.place[:2]).max()))
        if self.now >= self.next_picture:
            self.next_picture = self.now + 0.07
            self.moved += self.noise.normal(size=3) * 0.002
            self.pictures.append(Moved(self.now, *map(float, self.moved)))
        while not self.blind and self.pictures and self.pictures[0].time <= self.now - self.delay / 2:
            self.seen = self.pictures.pop(0)

    def fly(self, explorer: Explorer, seconds: float, advice=None):
        until = self.now + seconds
        while self.now < until:
            if advice is None or advice.ahead == math.inf:
                explorer.room(math.inf, self.ahead())  # the metric model runs all the time
            self.step(explorer.sticks(self.seen, self.now, advice))


@pytest.mark.parametrize("wall", [0.6, 2.0, 4.0])
def test_it_stays_in_place_and_height_against_the_drift(wall) -> None:
    flight = Flight(room=2 * wall)
    flight.speed[:] = 0.2, 0.2, 0.1
    flight.fly(Explorer(flight.seen, Calibration(), Sticks()), 30)
    assert np.linalg.norm(flight.place) < 0.2 + 0.2 * wall  # further away the same way looks smaller
    assert np.linalg.norm(flight.speed) < 0.08


def test_holding_x_keeps_a_steady_speed_and_letting_go_stops_it() -> None:
    flight = Flight(room=8.0, start=(0.0, -3.0), drift=(0.0, 0.05, 0.0))
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    flight.fly(explorer, 6, GO)
    assert flight.place[1] > -2.75
    assert flight.speed[1] < 0.38
    fast = flight.speed[1]
    flight.fly(explorer, 4)
    assert abs(flight.speed[1]) < 0.35 * fast


@pytest.mark.parametrize("room, room_left", [(3.0, 0.25), (5.0, 0.45)])
@pytest.mark.parametrize("seed", [0, 1])
def test_it_turns_before_the_wall_although_the_advice_always_says_forward(room, room_left, seed) -> None:
    flight = Flight(room=room, seed=seed)
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    flight.fly(explorer, 60, GO)
    assert flight.nearest > room_left
    assert abs(flight.turn) > 1.0


@pytest.mark.parametrize("fade", [3.0, 6.0])
def test_it_brakes_when_it_sees_nothing_any_more(fade) -> None:
    flight = Flight(room=4.0, start=(0.0, -1.0), drift=(0, 0, 0), fade=fade)
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    flight.fly(explorer, 4, GO)
    before, flight.blind = flight.speed[1], True
    flight.fly(explorer, 2, GO)
    assert before > 0.1 and abs(flight.speed[1]) < 0.7 * before


def test_with_the_wall_far_away_it_does_not_swing_wider_and_wider() -> None:
    flight = Flight(room=12.0, fade=6.0)
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    flight.fly(explorer, 60)
    places = []
    for _ in range(30):
        flight.fly(explorer, 1)
        places.append(flight.place[:2].copy())
    assert np.ptp(places, axis=0).max() < 1.2


@pytest.mark.parametrize("seconds", [0.25, 1.0])
def test_turning_by_hand_is_not_taken_for_flying_sideways(seconds) -> None:
    flight = Flight(room=6.0, drift=(0, 0, 0), fade=3.0)
    pilot = _airborne(flight.now - 20)
    pilot.explore(flight.seen, flight.now)
    start = flight.now
    while flight.now < start + 6:
        if 0.5 < flight.now - start < 0.5 + seconds:
            pilot.key("j", None, flight.now, 0.7, 1.0, 0.05)
        flight.step(pilot.sticks(None, flight.now, flight.seen, None))
    assert flight.turn < -0.2
    assert np.linalg.norm(flight.place[:2]) < 0.5  # it was 2 to 3 m


def test_back_to_the_board_holds_the_place_until_the_board_is_in_view(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    flight = Flight(room=4.0, start=(0.0, -1.0), drift=(0, 0, 0))
    pilot = _airborne(flight.now - 20)
    until = flight.now + 4
    while flight.now < until:
        pilot.explore(flight.seen, flight.now)
        flight.step(pilot.sticks(None, flight.now, flight.seen, GO))
    pilot.key("b", None, flight.now, 0.7, 1.0, 0.25)
    until = flight.now + 6
    while flight.now < until:
        flight.step(pilot.sticks(None, flight.now, flight.seen, GO))
    assert np.linalg.norm(flight.speed) < 0.1
    pilot.sticks(Sighting(flight.now, 1.7, 0.0, 0.0, 0.0), flight.now, flight.seen, GO)
    assert pilot.hold is not None and pilot.explorer is None


def test_old_keys_after_a_freeze_only_stop(monkeypatch) -> None:
    for pressed, wanted in (("xxx x", " "), ("xxgx", "g"), ("xxwt", "p"), ("tt", None)):
        waiting = [ord(key) for key in pressed[1:]]
        monkeypatch.setattr("mac_teleop.cv2.waitKey", lambda _: waiting.pop(0) if waiting else -1)
        assert after_freeze(ord(pressed[0])) == (0xFF if wanted is None else ord(wanted))
        assert not waiting


class Furnished(Flight):
    """A 5 m room with four round things, 0.7 m wide. Every metre reading is off by about 12 %."""

    def __init__(self, seed):
        super().__init__(room=5.0, seed=seed)
        places = np.random.default_rng(seed + 7).uniform(-2.2, 2.2, (40, 2))
        self.things = places[np.linalg.norm(places, axis=1) > 1.2][:4]
        self.gap, self.rooms = 9.0, deque(maxlen=5)

    def ray(self, turn: float) -> float:
        way = np.array([math.sin(turn), math.cos(turn)])
        far = min((self.half * np.sign(w) - p) / w for w, p in zip(way, self.place) if abs(w) > 1e-9)
        for thing in self.things - self.place[:2]:
            along = thing @ way
            aside = thing @ thing - along**2
            if along > 0 and aside < 0.35**2:
                far = min(far, along - math.sqrt(0.35**2 - aside))
        return max(far, 0.05)

    def view(self) -> np.ndarray:
        return np.array([self.ray(self.turn + a) for a in np.radians(np.linspace(-19, 19, 9))])

    def ahead(self) -> float:
        return float(np.median(self.view()))

    def step(self, sticks: Sticks, dt=0.01):
        super().step(sticks, dt)
        self.gap = min(self.gap, self.nearest, *(np.linalg.norm(self.things - self.place[:2], axis=1) - 0.35))

    def advice(self) -> Advice:
        self.rooms.append(_room(np.tile(np.repeat(self.view() * np.exp(self.noise.normal(0, 0.12)), 3), (20, 1))))
        ahead, left, right, view = np.median(self.rooms, axis=0)
        return Advice(1.0, 0.0, "obstacle" if ahead < STOP_M else "ok", 1 if right > left else -1, ahead, view)


@pytest.mark.parametrize("seed", [1, 4, 5, 16, 39, 45])  # without metres it hit something in all of these
def test_it_keeps_away_from_furniture(seed) -> None:
    flight = Furnished(seed)
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    for _ in range(600):
        advice = flight.advice()
        explorer.room(advice.ahead, advice.view)
        flight.fly(explorer, 0.1, advice)
    assert flight.gap > 0.08  # half the drone's width


def test_close_front_with_a_wall_behind_brakes_then_turns_in_place() -> None:
    flight = Flight(room=4.0, start=(0.0, -1.8), drift=(0, 0, 0))
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    explorer.room(0.4, 0.4)
    blocked = Advice(0.0, 0.0, "obstacle", 1, 0.4, 0.4)
    flight.fly(explorer, 1.0, blocked)
    assert flight.turn == 0.0
    flight.fly(explorer, 3.0, blocked)
    assert flight.nearest > 0.15
    assert flight.turn > 0.3


def test_with_a_wrong_compensation_it_does_not_slide_sideways_on_the_way() -> None:
    flight = Flight(room=7.0, start=(0.0, -2.7), drift=(0, 0, 0))
    explorer = Explorer(flight.seen, Calibration(), Sticks(roll=-0.065))  # as in a test flight
    flight.fly(explorer, 10, GO)
    assert abs(flight.place[0]) < 0.6  # it was 1 to 2 m


def test_an_obstacle_stops_it_and_it_turns_to_the_freer_side() -> None:
    for side in (1, -1):
        flight = Flight(room=8.0, drift=(0, 0, 0))
        explorer = Explorer(flight.seen, Calibration(), Sticks())
        flight.fly(explorer, 4, Advice(0.0, 0.3, "obstacle", side))
        assert flight.turn * side > 0.4
        assert np.linalg.norm(flight.place) < 0.2


def test_missing_advice_or_picture_stops_it() -> None:
    flight = Flight(room=8.0, drift=(0, 0.03 * 3.66, 0))
    explorer = Explorer(flight.seen, Calibration(), Sticks(pitch=-0.03))
    flight.fly(explorer, 5, GO)
    fast = np.linalg.norm(flight.speed)
    flight.fly(explorer, 5, GO._replace(why="stale depth"))
    assert np.linalg.norm(flight.speed) < 0.4 * fast
    blind = explorer.sticks(flight.seen, flight.now + 2.0, GO)
    assert blind == explorer.drift
    assert not explorer.lost(flight.now + 2.0) and explorer.lost(flight.now + 5.0)


def test_scenery_reads_climb_sideways_and_approach_from_pictures() -> None:
    noise = np.random.default_rng(0).integers(0, 255, (90, 160, 3), np.uint8)
    wall = cv2.GaussianBlur(cv2.resize(noise, (1280, 720), interpolation=cv2.INTER_CUBIC), (0, 0), 3)
    focal = 320 / math.tan(math.radians(39) / 2)

    def picture(right=0.0, up=0.0, closer=0.0):
        size = math.exp(closer)
        shift = [[size, 0, 320 - size * (640 + right * focal)], [0, size, 180 - size * (360 - up * focal)]]
        return cv2.warpAffine(wall, np.array(shift), (640, 360))

    for way in ({"right": 0.05}, {"up": 0.05}, {"closer": 0.05}):
        scenery = Scenery(39.0)
        assert scenery.find(picture(), 1.0) is None
        for part in (0.25, 0.5, 0.75, 1.0):
            moved = scenery.find(picture(**{k: v * part for k, v in way.items()}), 1.0 + part)
        for name in ("right", "up", "closer"):
            assert getattr(moved, name) == pytest.approx(way.get(name, 0.0), abs=0.006)
    assert Scenery(39.0).find(np.full((360, 640, 3), 200, np.uint8), 1.0) is None


def _airborne(took_off: float = 100.0) -> Pilot:
    pilot = Pilot(Calibration(Sticks(pitch=-0.02), True), None, True)
    pilot.key("t", None, took_off, 0.7, 1.0, 0.25)
    return pilot


def test_x_toggles_explore_and_every_manual_or_landing_key_stops_it(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot = _airborne()
    pilot.explore(Moved(103.2, 0, 0, 0), 103.2)
    assert pilot.explorer is None  # still climbing
    for key in "gt u":
        pilot = _airborne()
        # First press of X turns explore ON and stays ON even without holding/repeating.
        pilot.explore(Moved(110.0, 0, 0, 0), 110.0)
        # Rapid key-repeat within debounce window must NOT toggle it back OFF.
        pilot.explore(Moved(110.1, 0, 0, 0), 110.1)
        for i in range(1, 20):
            now = 110.1 + i * 0.05
            sticks = pilot.sticks(None, now, Moved(now, 0, 0, 0), GO)
        assert sticks.pitch > 0.0 and pilot._exploring
        # Second press of X (after debounce) pauses explore and holds in place.
        now += 0.8
        pilot.explore(Moved(now, 0, 0, 0), now)
        assert not pilot._exploring
        sticks = pilot.sticks(None, now + 0.05, Moved(now + 0.05, 0, 0, 0), GO)
        assert "Press X" in pilot.message
        pilot.key(key, None, now + 0.1, 0.7, 1.0, 0.25)
        assert pilot.explorer is None


def test_exploring_goes_on_when_the_window_gets_the_keys_again() -> None:
    """In a test flight a click elsewhere switched it off for good, twice, and it landed without a place."""
    moved = lambda now: Moved(now, 0.0, 0.0, 0.0)
    pilot = _airborne()
    pilot.explore(moved(110.0), 110.0)
    pilot.pause(away=True)
    pilot.sticks(None, 111.0, moved(111.0), GO)
    assert "Press X" in pilot.message
    pilot.back(112.0)
    pilot.explore(moved(112.5), 112.5)  # X right after the click
    pilot.sticks(None, 112.6, moved(112.6), GO)
    assert pilot._exploring

    pilot.pause(away=True)
    pilot.key("w", None, 116.0, 0.7, 1.0, 0.25)
    pilot.back(116.1)
    assert not pilot._exploring  # you had taken over
    pilot.explore(moved(120.0), 120.0)
    pilot.explore(moved(122.0), 122.0)
    pilot.back(123.0)
    assert not pilot._exploring  # you had switched it off


def test_memor_gets_pictures_only_from_a_steady_flight() -> None:
    pilot, seen = Pilot(Calibration(), to_board=True), []

    def then(key: str, now: float, moved=None) -> None:
        if key == "x":
            pilot.explore(moved, now)
        elif key:
            pilot.key(key, None, now, 0.5, 1.0, 0.3)
        pilot.sticks(None, now, moved, None)
        seen.append(pilot.mapping())

    then("", 100.0)  # carried to its place
    then("x", 101.0)  # X on the ground
    then("t", 102.0)
    then("", 104.0)  # climbing
    then("x", 107.0, Moved(107.0, 0.0, 0.0, 0.0))
    then("a", 108.0, Moved(108.0, 0.0, 0.0, 0.0))  # steered by hand
    then("g", 109.0)
    then("", 115.0)  # carried back
    then("t", 116.0)  # the next takeoff
    assert seen == [False, False, False, False, True, True, False, False, False]


def test_forward_momentum_still_needs_braking_without_a_rear_view() -> None:
    flight = Flight(room=6.0, drift=(0, 0, 0))
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    flight.fly(explorer, 4, GO)
    assert flight.speed[1] > 0.1
    before = flight.place[1]
    explorer.room(0.5, 0.5)
    flight.fly(explorer, 1.4, Advice(0, 0, "obstacle", 1, 0.5, 0.5))
    assert 0 < flight.place[1] - before < 0.25
    assert abs(flight.speed[1]) < 0.07


def test_old_low_points_cannot_block_a_clear_path_after_turning() -> None:
    # In a test flight low furniture seen at 148.66 s blocked the clear view at 162.27 s.
    memory = Things()
    path = (0.0, 0.0, 1.0, 0.0)
    low = np.array([[-0.083, 0.368], [-0.062, 0.378]])
    memory.add(148.59, path, low)
    memory.add(148.66, path, low)
    assert len(memory.around(149.0, path)) == 2
    assert len(memory.around(162.25, path)) == 0
    memory.add(162.26, path, low)
    assert len(memory.around(162.27, path)) == 0
    memory.add(162.33, path, low)
    assert len(memory.around(162.34, path)) == 2


@pytest.mark.parametrize("active", [True, False])
def test_recent_obstacle_can_stop_but_cannot_push_back_from_hover(active: bool) -> None:
    path = (0.0, 0.0, 1.0, 0.0)
    moved = Moved(162.19, 0, 0, 0, path, np.array([[0.0, 0.4]]))
    trim = Sticks(pitch=0.035)
    explorer = Explorer(moved, Calibration(), trim)
    explorer.room(2.94, 3.0)
    advice = GO._replace(ahead=2.94) if active else None
    for tick in range(1, 36):
        now = moved.time + tick * 0.07
        sticks = explorer.sticks(moved._replace(time=now), now, advice)
        assert sticks.pitch == pytest.approx(trim.pitch)
    assert (sticks.yaw > 0) == active


@pytest.mark.parametrize("point", [(0.0, -0.3), (0.2, 0.35)])
def test_blocked_pitch_ignores_rear_pressure_and_sideways_position_error(
    point: tuple[float, float],
) -> None:
    moved = Moved(10.0, 0, 0, 0, (0.0, 0.0, 1.0, 0.0), np.array([point]))
    explorer = Explorer(moved, Calibration(), Sticks())
    explorer.room(0.45, 1.2)
    blocked = Advice(0.0, 0.0, "obstacle", 1, ahead=0.45)
    for tick in range(1, 30):
        now = 10.0 + tick * 0.06
        shifted = moved._replace(time=now, path=(-0.25, 0.0, 1.0, 0.0))
        assert explorer.sticks(shifted, now, blocked).pitch == pytest.approx(0.0)


def test_one_depth_frame_cannot_confirm_itself_or_bridge_a_tracking_gap() -> None:
    memory = Things()
    path = (0.0, 0.0, 1.0, 0.0)
    points = np.array([[0.0, 0.45]])
    for stamp in (10.0, 10.0, 9.99, 11.0):
        memory.add(stamp, path, points)
    assert not len(memory.around(11.0, path))
    memory.add(11.07, path, points)
    assert len(memory.around(11.1, path)) == 1
    assert not len(memory.around(13.1, path))


def test_manual_reverse_still_takes_over_from_automatic_braking() -> None:
    pilot = _airborne()
    pilot.explore(Moved(110.0, 0, 0, 0), 110.0)
    blocked = Advice(0.0, 0.0, "obstacle", 1, ahead=0.4)
    pilot.key("s", None, 110.1, 0.7, 1.0, 0.25)
    sticks = pilot.sticks(None, 110.2, Moved(110.2, 0, 0, 0), blocked)
    assert sticks.pitch < -0.65
    assert pilot.message == "you steer"


def test_your_keys_steer_while_exploring_and_it_stays_where_you_let_go(monkeypatch) -> None:
    pilot = _airborne()
    pilot.explore(Moved(110.0, 0, 0, 0), 110.0)
    pilot.key("d", None, 110.1, 0.7, 1.0, 0.25)
    assert pilot.sticks(None, 110.2, Moved(110.2, 0.05, 0, 0), GO).roll == pytest.approx(0.7)
    now = 110.2
    for _ in range(60):  # 0.6 m further right now, and not moving any more
        now += 0.07
        sticks = pilot.sticks(None, now, Moved(now, 0.3, 0, 0), GO)
    assert abs(sticks.roll) < 0.1


def test_exploring_without_a_picture_lands(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot = _airborne()
    pilot.explore(Moved(110.0, 0, 0, 0), 110.0)
    pilot.sticks(None, 110.1, Moved(110.0, 0, 0, 0), GO)
    pilot.sticks(None, 114.5, Moved(110.0, 0, 0, 0), GO)
    assert pilot.landing_due(114.6)


def test_facing_a_blank_wall_after_a_turn_it_turns_back_and_then_tries_the_other_side() -> None:
    flight = Flight(room=8.0, drift=(0, 0, 0))
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    left = Advice(0.0, 0.0, "obstacle", -1)
    flight.fly(explorer, 5, left)
    turned = flight.turn
    assert turned < -0.6
    flight.blind = True
    flight.fly(explorer, 3, left)
    assert flight.turn > turned + 0.5
    flight.blind, flight.pictures = False, []
    before = flight.turn
    flight.fly(explorer, 5, left)
    assert flight.turn > before + 0.4


def test_with_blank_walls_on_both_sides_it_stops_turning() -> None:
    flight, sides = Flight(room=4.0, drift=(0, 0, 0)), Advice(0.0, 0.0, "obstacle", 1)
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    for _ in range(600):
        flight.blind = abs(flight.turn) > 0.7
        flight.fly(explorer, 0.1, sides)
    assert explorer.message.startswith("blank walls") and abs(flight.turn) < 0.7 and flight.nearest > 0.7


# time, right, up, closer as read from the video of a test flight: a left turn from 70.5 to 71.5, then nothing readable
INTO_THE_WALL = """69.03 -.026 .052 .111, 69.17 -.013 .087 .129, 69.30 .005 .111 .128, 69.44 .019 .091 .152, 69.56 .030 .064 .176,
69.69 .032 .062 .184, 69.83 .024 .060 .202, 69.97 .012 .079 .217, 70.10 .005 .087 .217, 70.23 .010 .085 .207, 70.36 .010 .052 .195,
70.49 .023 .016 .189, 70.56 .030 .011 .199, 70.63 .028 .009 .190, 70.70 .005 .008 .191, 70.82 -.051 .028 .187, 70.89 -.078 .028 .192,
70.97 -.097 .027 .193, 71.04 -.115 .032 .197, 71.10 -.132 .038 .206, 71.16 -.148 .049 .208, 71.23 -.161 .057 .208,
71.30 -.173 .062 .203, 71.36 -.184 .063 .203, 71.43 -.195 .058 .198, 71.49 -.203 .050 .186, 71.56 -.211 .039 .177,
71.90 -.111 -.001 .142, 71.95 -.081 -.019 .139, 72.23 -.004 -.109 .261"""


def test_after_a_turn_the_swinging_picture_does_not_push_it_into_the_wall() -> None:
    seen = [Moved(*map(float, line.split())) for line in INTO_THE_WALL.split(",")]
    explorer, pushes, turned = Explorer(seen[0], Calibration(), Sticks()), [], False
    for now in np.arange(69.03, 73.5, 0.02):
        advice = Advice(1.0, 0.0, "obstacle", -1, 0.85, 2.6) if now < 70.6 else Advice(1.0, 0.0, "ok", -1, 2.6, 2.6)
        explorer.room(advice.ahead, advice.view)
        sticks = explorer.sticks([m for m in seen if m.time <= now][-1], now, advice)
        turned = turned or sticks.yaw < 0
        if now > 71.5:
            pushes.append((sticks.pitch, sticks.roll))
    assert turned
    assert np.abs(pushes).max() < 0.05  # it was 0.25 ahead and 0.23 to the left


def test_an_old_picture_brakes_it_only_once() -> None:
    flight = Flight(room=6.0, drift=(0, 0, 0))
    flight.speed[:2] = -0.3, 0.2
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    flight.fly(explorer, 0.7)
    flight.blind, before = True, flight.speed[:2].copy()
    sent = []
    for _ in range(140):
        flight.fly(explorer, 0.01)
        sent.append(flight.sent[-1][1])
    assert np.linalg.norm(flight.speed[:2]) < 0.6 * np.linalg.norm(before)
    assert flight.speed[0] < 0.05 and flight.speed[1] > -0.05  # and not flown back by it
    assert all(sticks == explorer.drift for sticks in sent[-50:])


class Seen(Flight):
    """A Flight whose pictures also tell metres. slip: m/s2 to the right while it turns, as the real one slides."""

    def __init__(self, *args, slip=0.0, **more):
        super().__init__(*args, **more)
        self.slip, self.known = slip, True

    def step(self, sticks: Sticks, dt=0.01):
        turning, wind = abs(self.turn_speed) > 0.15, self.wind[0]
        self.wind[0] += self.slip if turning else 0.0
        super().step(sticks, dt)
        self.wind[0] = wind
        if self.pictures and self.pictures[-1].path is None and self.pictures[-1].time == self.now:
            place = (*map(float, self.place), float(self.turn)) if self.known else None
            self.pictures[-1] = self.pictures[-1]._replace(path=place)


@pytest.mark.parametrize("kind, turns", [(Flight, False), (Seen, True)])
def test_a_full_battery_neither_lifts_nor_sinks_it(kind, turns) -> None:
    flight = kind(room=6.0, drift=(0.0, 0.0, 0.126), fade=4.0)  # climbs 12 cm/s at neutral: it needs -0.21
    explorer = Explorer(flight.seen, Calibration(), Sticks(throttle=-0.21))
    heights = []
    for _ in range(40):
        flight.fly(explorer, 1, GO._replace(why="obstacle", ahead=1.0, view=2.0) if turns else None)
        heights.append(flight.place[2])
    assert not turns or abs(flight.turn) > 1.0
    assert np.abs(heights).max() < (0.2 if turns else 0.6)  # with a limited trim it rose 2 m


@pytest.mark.parametrize("gaps", [False, True])
def test_it_does_not_slide_away_while_it_turns(gaps) -> None:
    flight = Seen(room=8.0, drift=(0.0, 0.0, 0.0), slip=0.3)
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    far = 0.0
    for tick in range(100):
        flight.known = not gaps or tick % 5 != 0  # now and then a picture tells no metres
        flight.fly(explorer, 0.1, Advice(1.0, 0.0, "obstacle", 1, 1.0, 2.0))
        far = max(far, float(np.linalg.norm(flight.place[:2])))
    assert abs(flight.turn) > 1.5
    assert far < 0.6  # 3 m without the metres


def test_it_moves_away_from_a_thing_beside_it_that_it_saw_before() -> None:
    flight, memory = Seen(room=8.0, drift=(0.0, 0.0, 0.0)), Things()
    memory.add(
        flight.now - 0.14, (0.0, 0.0, 0.0, 0.0), np.array([[0.0, 0.3]])
    )  # one blurred picture
    for stamp in (flight.now - 0.07, flight.now):  # seen while it looked left
        memory.add(stamp, (0.0, 0.0, 0.0, -math.pi / 2), np.array([[0.0, 0.4]]))
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    for _ in range(1000):
        seen = flight.seen if flight.seen.path is None else flight.seen._replace(things=memory.around(flight.now, flight.seen.path))
        explorer.room(3.0, 3.0)
        flight.step(explorer.sticks(seen, flight.now, None))
    assert flight.place[0] > 0.2 and abs(flight.place[1]) < 0.1
    assert np.linalg.norm(flight.speed) < 0.1


def _room_picture(east: float, north: float, turn: float, walls) -> tuple[np.ndarray, np.ndarray]:
    """Picture and metres of upright textured walls from a camera that looks CAMERA_DOWN below level."""
    focal, (h, w) = 320 / math.tan(math.radians(39) / 2), (360, 640)
    lean = cv2.Rodrigues(np.array([-CAMERA_DOWN, 0.0, 0.0]))[0]
    axes = cv2.Rodrigues(np.array([0.0, turn, 0.0]))[0] @ lean
    x, y = np.meshgrid(np.arange(w) - w / 2 + 0.5, np.arange(h) - h / 2 + 0.5)
    rays = np.stack((x / focal, y / focal, np.ones_like(x)), -1) @ axes.T
    metres, picture = np.full((h, w), 9.0, np.float32), np.zeros((h, w), np.uint8)
    for at, left, right, print_ in walls:
        far = (at - north) / np.maximum(rays[..., 2], 1e-6)
        side, down = east + far * rays[..., 0], far * rays[..., 1]
        there = (side > left) & (side < right) & (far < metres)
        paint = cv2.remap(print_, ((side + 6) * 80).astype(np.float32), ((down + 3) * 80).astype(np.float32), cv2.INTER_LINEAR)
        metres[there], picture[there] = far[there], paint[there]
    return cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR), metres


def test_scenery_tells_sliding_from_turning_when_it_knows_distances() -> None:
    noise = np.random.default_rng(1)
    prints = [cv2.GaussianBlur(noise.integers(0, 255, (480, 960), np.uint8), (0, 0), 1.5) for _ in range(2)]
    prints = [cv2.normalize(one, None, 0, 255, cv2.NORM_MINMAX) for one in prints]
    walls = [(2.6, -5, 5, prints[0]), (1.4, -0.3, 0.4, prints[1])]
    scenery = Scenery(39.0)
    for i in range(16):  # to the left while it turns to the right, which the picture alone cannot tell from standing still
        t = i * 0.07
        picture, metres = _room_picture(-0.3 * t, 0.1 * t, 0.5 * t, walls)
        moved = scenery.find(picture, 10.0 + t)
        scenery.measured(10.0 + t, metres)
    east, north, up, turn = moved.path
    assert (east, north, up, turn) == pytest.approx((-0.3 * t, 0.1 * t, 0.0, 0.5 * t), abs=0.05)
    assert moved.things is not None and np.abs(moved.things[:, 1].min() - 1.3) < 0.2


def test_the_floor_is_no_obstacle_but_a_wall_is() -> None:
    down = CAMERA_DOWN + np.arctan((np.arange(252) - 125.5) / 224 * math.tan(math.radians(19.5)))[:, None]
    look = np.cos(down - CAMERA_DOWN)
    floor = np.minimum(0.5 / np.sin(np.maximum(down, 0.01)) * look, 3.0) * np.ones((252, 448))  # flying 0.5 m high
    assert _room(floor.astype(np.float32))[0] > 1.8
    wall = np.minimum(floor, 0.8 / np.cos(down) * look)
    assert _room(wall.astype(np.float32))[0] == pytest.approx(0.8, abs=0.05)


    assert above_floor(np.where(floor < 3.0, floor, 9.0)) == pytest.approx(0.5, abs=0.03)
    assert above_floor(np.full((252, 448), 1.5)) is None  # a wall


@pytest.mark.parametrize("start, low, high", [(0.6, 0.5, 0.75), (0.2, 0.4, 0.75)])
def test_it_keeps_its_height_above_the_floor_although_the_measured_way_up_drifts(start, low, high) -> None:
    flight = Seen(room=8.0, drift=(0.0, 0.0, 0.0))
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    flight.place[2], begin = start, flight.now
    for _ in range(4000):
        seen, sinks = flight.seen, 0.02 * (flight.seen.time - begin)  # looks like sinking by 2 cm/s: 0.8 m in the end
        if seen.path is not None:
            seen = seen._replace(path=(*seen.path[:2], seen.path[2] - sinks, seen.path[3]), floor=-sinks)
        flight.step(explorer.sticks(seen, flight.now, None))
    assert low < flight.place[2] < high


def test_a_floor_seen_long_ago_does_not_tell_the_height(monkeypatch) -> None:
    """In a test flight a floor last seen 11 s before made it climb into the ceiling."""
    scenery, high = Scenery(39.0), 1.2
    monkeypatch.setattr("explore.above_floor", lambda metres: high)
    picture = np.random.default_rng(1).integers(0, 255, (360, 640, 3), np.uint8)
    metres = np.tile(np.linspace(1.5, 2.5, 448, dtype=np.float32), (252, 1))
    floors = []
    for tick in range(90):  # 6 s
        high = 1.2 if tick < 45 else None
        scenery.measured(1.0 + tick / 15, metres)
        seen = scenery.find(picture, 1.0 + tick / 15)
        floors.append(seen and seen.floor)
    assert floors[44] == pytest.approx(-1.2, abs=0.05)
    assert floors[-1] is None


@pytest.mark.parametrize("by_map, believed", [(None, False), (1.2, False), (0.7, True)])
def test_a_floor_that_jumps_up_is_a_bed_unless_the_map_agrees(by_map, believed) -> None:
    explorer = Explorer(Moved(100.0, 0.0, 0.0, 0.0), Calibration(), Sticks())
    for tick in range(1, 40):
        now, floor = 100.0 + tick / 15, 0.0 if tick < 20 else 0.5
        if by_map is not None:
            explorer.localize(RoomFix(now, (0.0, 0.0, by_map), (0.0, 1.0), None, pose_ok=True))
        explorer.look(Moved(now, 0.0, 0.0, 0.0, path=(0.0, 0.0, 1.2, 0.0), floor=floor))
        if tick == 19:
            assert explorer._last.floor == pytest.approx(0.0)
    assert (explorer._last.floor is not None) == believed


@pytest.mark.parametrize("by_map, believed", [(None, False), (1.3, False), (0.8, True)])
def test_the_first_floor_it_sees_may_be_a_bed(by_map, believed) -> None:
    explorer = Explorer(Moved(100.0, 0.0, 0.0, 0.0), Calibration(), Sticks(), had_map=True)
    if by_map is not None:
        explorer.localize(RoomFix(100.1, (0.0, 0.0, by_map), (0.0, 1.0), None, pose_ok=True))
    explorer.look(Moved(100.1, 0.0, 0.0, 0.0, path=(0.0, 0.0, 1.3, 0.0), floor=0.6))  # 0.7 m below it
    assert (explorer._last.floor is not None) == believed


def test_without_the_keyboard_it_stops_exploring_and_stays() -> None:
    pilot = _airborne()
    pilot.explore(Moved(110.0, 0, 0, 0), 110.0)
    pilot.pause()
    pilot.sticks(None, 110.1, Moved(110.1, 0, 0, 0), GO)
    assert not pilot._exploring and "holding" in pilot.message


def test_beside_a_wall_it_neither_creeps_along_it_nor_goes_nearer() -> None:
    flight, memory = Seen(room=8.0, drift=(0.1, 0.1, 0.0)), Things()  # an unknown push to the wall and along it
    wall = np.column_stack((np.full(21, 0.6), np.linspace(-2.0, 2.0, 21)))
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    for tick in range(3000):
        if tick % 20 == 0 and flight.seen.path is not None:
            east, north = flight.seen.path[:2]
            memory.add(flight.now, (*flight.seen.path[:3], 0.0), wall - (east, north))
        seen = flight.seen if flight.seen.path is None else flight.seen._replace(things=memory.around(flight.now, flight.seen.path))
        flight.step(explorer.sticks(seen, flight.now, None))
    assert flight.place[0] < 0.1 and abs(flight.place[1]) < 0.5


def test_door_posts_do_not_stop_it() -> None:
    flight = Seen(room=12.0, start=(0.0, 0.0), drift=(0.0, 0.0, 0.0))
    posts = np.array([[-0.45, 1.2], [0.45, 1.2]])
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    for _ in range(1600):  # 16 s, 2.4 m without the posts
        seen = flight.seen
        if seen.path is not None:
            seen = seen._replace(things=posts - seen.path[:2])
        explorer.room(4.0, 3.0)
        flight.step(explorer.sticks(seen, flight.now, GO._replace(ahead=4.0, view=3.0)))
    assert flight.place[1] > 1.8 and abs(flight.place[0]) < 0.2


def test_a_held_x_does_not_switch_exploring_on_again() -> None:
    pilot = _airborne()
    pilot.explore(Moved(110.0, 0, 0, 0), 110.0)
    for late in (0.0, 0.5, 0.58, 0.67, 0.75, 1.2):  # macOS repeats a held key after 0.5 s
        pilot.explore(Moved(112.0 + late, 0, 0, 0), 112.0 + late)
    assert not pilot._exploring


def test_when_metres_come_back_in_a_turn_the_turn_is_not_braked_as_sliding() -> None:
    explorer = Explorer(Moved(10.0, 0, 0, 0, (0.0, 0.0, 0.0, 0.0)), Calibration(), Sticks())
    turning, now = GO._replace(why="obstacle", ahead=1.0, view=2.0), 10.0
    explorer._turn_until = 20.0
    for i in range(1, 40):
        now = 10.0 + 0.07 * i
        path = None if i < 25 else (0.0, 0.0, 0.0, 0.5 * (now - 10.0))
        sticks = explorer.sticks(Moved(now, 0.5 * (now - 10.0), 0, 0, path), now, turning)
        assert abs(sticks.roll) < 0.05


def test_metres_that_come_and_go_in_a_turn_do_not_push_it_away() -> None:
    flight = Seen(room=8.0, drift=(0.0, 0.0, 0.0))
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    far = 0.0
    for tick in range(200):
        flight.known = tick % 8 < 4  # 0.4 s with, 0.4 s without
        flight.fly(explorer, 0.1, Advice(1.0, 0.0, "obstacle", 1, 1.0, 2.0))
        far = max(far, float(np.linalg.norm(flight.place[:2])))
    assert abs(flight.turn) > 1.5
    assert far < 0.25  # 1 to 2 m when the turn is taken for sliding


def test_an_x_held_through_a_freeze_does_not_start_it_again() -> None:
    pilot = _airborne()
    pilot.explore(Moved(110.0, 0, 0, 0), 110.0)
    pilot.explore(Moved(112.0, 0, 0, 0), 112.0)  # off, then the window hangs for a second
    pilot.pause(113.0)
    pilot.explore(Moved(113.1, 0, 0, 0), 113.1)
    assert not pilot._exploring


def test_the_held_place_in_a_known_room_moves_away_from_a_thing_and_does_not_rock() -> None:
    explorer = Explorer(Moved(10.0, 0, 0, 0, (0.0, 0.0, 0.0, 0.0)), Calibration(), Sticks())
    pose = explorer._pose3d
    pose.x, pose.y, pose.hold_xy, pose.forward = _Smooth(2.0), _Smooth(5.0), [2.0, 5.0], (0.6, 0.8)
    explorer._measured = True
    explorer._last = explorer._last._replace(things=np.array([[-0.5, 0.0]]))  # to the left
    still = dict(vel_ahead=0.0, vel_right=0.0, wanted_ahead=0.0, wanted_right=0.0, passed=0.01, learn_pitch=False, learn_roll=False, throttle=0.0, yaw=0.0)
    # it was pushed 0.2 m to its right and 0.1 m ahead: right is (0.8, -0.6) in the room
    pose.x.value, pose.y.value = 2.0 + 0.16 + 0.06, 5.0 - 0.12 + 0.08
    explorer._pd_3d(-0.1, -0.2, **still)
    assert np.allclose(pose.hold_xy, [2.16, 4.88])  # not back to the thing, but back along it


@pytest.mark.parametrize("wall", ["remembered", "blank"])
def test_it_does_not_fly_into_a_wall_whose_live_distance_reads_too_far(wall) -> None:
    """A white wall in a test flight: 1.7 m according to the live distance until the drone touched it."""
    flight = Seen(room=12.0, start=(0.0, 0.0), drift=(0.0, 0.0, 0.0))
    points = np.column_stack((np.linspace(-6.0, 6.0, 121), np.full(121, 1.5)))
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    for _ in range(2000):
        seen = flight.seen
        if seen.path is not None and wall == "remembered":
            turn = seen.path[3]
            axes = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
            seen = seen._replace(things=(points - seen.path[:2]) @ axes.T)
        elif seen.path is not None:
            seen = seen._replace(blank=flight.place[1] > 0.4 and abs(flight.turn) < 0.8)
        explorer.room(1.7, 1.7)
        flight.step(explorer.sticks(seen, flight.now, GO._replace(ahead=1.7, view=1.7)))
        assert flight.place[1] < 0.9
        if abs(flight.turn) > 0.8:
            break
    else:
        pytest.fail("it does not look for another way")


def test_a_plain_wall_counts_as_blank_and_a_patterned_one_does_not() -> None:
    rng = np.random.default_rng(1)
    plain = np.clip(150 + rng.normal(0, 2, (360, 640, 3)), 0, 255).astype(np.uint8)
    plain[:, :110] = rng.integers(0, 255, (360, 110, 3), np.uint8)  # the edge of a poster, enough to follow
    pattern = cv2.resize(rng.integers(0, 255, (36, 64, 3), np.uint8), (640, 360))
    for picture, blank in ((plain, True), (pattern, False)):
        scenery = Scenery(39.0)
        for i in range(6):
            seen = scenery.find(np.roll(picture, i, axis=1), 1.0 + i / 15)
        assert seen is not None and seen.blank == blank


@pytest.mark.parametrize("wrong", [-0.4, 0.4])
def test_a_tilted_room_map_does_not_change_the_height(wrong) -> None:
    """One map was 0.4 m too low at the board and 0.4 m too high across the room."""
    flight = Seen(room=12.0, drift=(0.0, 0.0, 0.0))
    explorer, heights = Explorer(flight.seen, Calibration(), Sticks()), []
    for tick in range(2000):
        seen, fix = flight.seen, None
        if seen.path is not None:
            seen = seen._replace(floor=-1.0)  # it starts 1 m above the floor
            right, ahead, up, _ = seen.path
            fix = RoomFix(seen.time, (right, ahead, 1.0 + up + wrong * (tick / 1000 - 1)), (0.0, 1.0), None, target_z=1.0, pose_ok=True)
        explorer.room(3.0, 3.0)
        flight.step(explorer.sticks(seen, flight.now, GO._replace(ahead=1.0, view=3.0, why="obstacle", fix=fix)))
        heights.append(1.0 + flight.place[2])
    assert explorer._pose3d.stamp > 0  # the map was used
    assert 0.85 < min(heights) and max(heights) < 1.15


def test_obstacle_corner_commits_turn_direction_instead_of_ping_ponging() -> None:
    """A test flight ping-ponged right/left 6 times in 32 s as noisy freer flipped."""
    flight = Flight(room=10.0, drift=(0, 0, 0))
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    turn_signs = []
    for cycle in range(5):
        freer = 1 if cycle % 2 == 0 else -1
        # Obstacle ahead -> brakes for BLOCKED_S, then begins turning.
        before = flight.turn
        flight.fly(explorer, 2.5, Advice(0.0, 0.0, "obstacle", freer, 0.6, 1.5))
        turn_signs.append(1 if flight.turn > before else -1)
        # Brief 3.5 s forward clearance (as in a test flight), not long enough to escape corner.
        flight.fly(explorer, 3.5, Advice(1.0, 0.0, "ok", freer, 2.5, 2.5))
    # Allows at most one natural reversal (for real furniture), then commits to escape the corner.
    assert len(set(turn_signs[2:])) == 1
    assert abs(flight.turn) > 1.2


def test_blank_walls_on_both_sides_does_not_yaw_blindly_on_later_dropouts() -> None:
    """A test flight kept firing 'turning back' at 127.8 s and 129.1 s after both sides were blank."""
    flight, sides = Flight(room=4.0, drift=(0, 0, 0)), Advice(0.0, 0.0, "obstacle", 1)
    explorer = Explorer(flight.seen, Calibration(), Sticks())
    for _ in range(300):
        flight.blind = abs(flight.turn) > 0.7
        flight.fly(explorer, 0.1, sides)
    assert explorer.message.startswith("blank walls")
    # Vision is back at center, then a new 2.0 s blind dropout happens: must hold level with zero yaw.
    flight.blind = True
    yaws = []
    for _ in range(200):
        flight.step(explorer.sticks(flight.seen, flight.now, sides))
        yaws.append(flight.sent[-1][1].yaw)
    assert max(map(abs, yaws)) == 0.0
    assert explorer.message.startswith("blank walls")


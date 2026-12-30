import json
import math
import threading
import time

import cv2
import numpy as np
import pytest

from board_hold import PUSHES, BoardFinder, BoardHold, Calibration, Sighting, Sticks, TurnPulses
from explore import Moved
from learn_response import learn, read_log
from learn_response import main as learn_main
from mac_teleop import BACK_STICK, DISK, TAKEOFF_APPROACH, Guard, Pilot, learn_sticks, leave


@pytest.fixture(autouse=True)
def _keep_the_real_calibration(tmp_path, monkeypatch):
    """A simulated flight that holds for long enough saves what it learned."""
    monkeypatch.setattr("board_hold.CALIBRATION_FILE", tmp_path / "c.json")


class Room:
    """A drifting drone in front of the board. Position: right of the board, in front of it, up; turn to the right."""

    def __init__(self, gain=3.0, fade=1.0, delay=0.3, drift=(0.10, -0.07), signs=(1, 1), seed=0, tilt=0.0):
        self.tilt = tilt  # rad the camera dips per full forward stick
        self.gain, self.fade, self.delay, self.drift, self.signs = gain, fade, delay, drift, signs
        self.place, self.speed = np.array([0.1, 1.5, 0.0]), np.zeros(3)  # right, distance, up
        self.turn, self.turn_speed = 0.0, 0.0
        self.now, self.sent, self.seen, self.noise = 100.0, [(0.0, Sticks())], [], np.random.default_rng(seed)

    def step(self, sticks: Sticks, dt=0.01):
        self.now += dt
        self.sent.append((self.now, sticks))
        s = next(s for t, s in reversed(self.sent) if t <= self.now - self.delay)
        ahead = np.array([math.sin(self.turn), -math.cos(self.turn)])  # (right, distance) when flying forward
        side = np.array([math.cos(self.turn), math.sin(self.turn)])
        push = self.gain * (self.signs[0] * s.pitch * ahead + self.signs[1] * s.roll * side)
        push = np.append(push + [self.drift[1], -self.drift[0]], self.gain * s.throttle)
        self.speed += dt * (push - self.speed / self.fade)
        self.place += dt * self.speed
        self.turn_speed += dt * (6.0 * s.yaw - self.turn_speed / 0.3)
        self.turn += dt * self.turn_speed

    def look(self) -> Sighting:
        right, distance, up = self.place
        z = distance * math.cos(self.turn) - right * math.sin(self.turn)
        x = -right * math.cos(self.turn) - distance * math.sin(self.turn)
        # scatter measured on a test flight, including its blurred pictures
        n = self.noise.normal(size=4) * (0.010, 0.003, 0.003, 0.045) * (5 if self.noise.random() < 0.05 else 1)
        dips = self.tilt * next(s for t, s in reversed(self.sent) if t <= self.now - self.delay).pitch
        return Sighting(self.now - 0.1, z + n[0], x + n[1], up - z * dips + n[2], self.turn + n[3])


def fly(room: Room, hold: BoardHold, seconds: float, log=None):
    seen = room.look()
    for i in range(int(seconds / 0.01)):
        if i % 7 == 0 and room.noise.random() > 0.15:
            seen = room.look()
            if log is not None:
                log[1].append(seen)
        sticks = hold.sticks(seen, room.now)
        if log is not None:
            log[0].append((room.now, *sticks))
        room.step(sticks)


def test_drifting_without_hold_leaves_the_place() -> None:
    room = Room()
    for _ in range(900):
        room.step(Sticks())
    assert np.linalg.norm(room.place[:2] - (0.1, 1.5)) > 0.6  # today's real drift was 0.88 m in 9 s


@pytest.mark.parametrize("gain", [1.5, 3.0, 5.0])
@pytest.mark.parametrize("fade", [0.6, 1.0, 3.0])
@pytest.mark.parametrize("delay", [0.15, 0.4])
def test_hold_stays_put_and_learns_the_drift(gain, fade, delay) -> None:
    room = Room(gain, fade, delay)
    hold = BoardHold(room.look())
    fly(room, hold, 40)
    assert hold.stopped == ""
    assert abs(room.look().distance - 1.7) < 0.2 and abs(room.look().right) < 0.2
    learned = hold.learned()
    # the stick that cancels the drift exactly is -drift / gain; at least 60 % of the drift has to go
    assert gain * math.hypot(learned.pitch + 0.10 / gain, learned.roll - 0.07 / gain) < 0.05


@pytest.mark.parametrize("signs", [(-1, 1), (1, -1)])
def test_a_reversed_stick_teaches_nothing(signs) -> None:
    room = Room(signs=signs)
    hold = BoardHold(room.look())
    fly(room, hold, 30)
    assert hold.learned() is None


def test_the_search_goes_to_the_side_where_the_board_left_and_ends() -> None:
    for right, below, yaw, throttle in ((0.4, 0.0, 1, 0), (-0.4, 0.0, -1, 0), (0.0, 0.2, 0, -1), (0.0, -0.2, 0, 1)):
        last = Sighting(100.0, 1.2, right, below, 0.0)
        hold = BoardHold(last, Calibration(Sticks(pitch=-0.02, yaw=0.01)))
        look = hold.sticks(last, 100.9)
        assert (np.sign(round(look.yaw - 0.01, 6)), np.sign(look.throttle)) == (yaw, throttle) and look.pitch < -0.02
        assert hold.sticks(last, 105.0) == Sticks(pitch=-0.04, yaw=0.01)  # then it waits, slightly backwards: the wall is in front
        assert not hold.stopped
        hold.sticks(last, 108.1)
        assert hold.stopped == "board lost"


def test_pictures_10_ms_apart_do_not_jerk_the_sticks() -> None:
    noise = np.random.default_rng(0)
    now, hold = 100.0, BoardHold(Sighting(100.0, 1.7, 0.0, 0.0, 0.0))
    biggest = 0.0
    for i in range(400):
        now += 0.01 if i % 2 else 0.13
        seen = Sighting(now, 1.7 + noise.normal() * 0.010, noise.normal() * 0.003, 0.0, 0.0)
        biggest = max(biggest, abs(hold.sticks(seen, now).pitch))
    assert hold.stopped == "" and biggest < 0.08


@pytest.mark.parametrize("gain", [1.5, 3.0, 5.0])
@pytest.mark.parametrize("distance", [0.8, 1.2, 1.5])
def test_the_takeoff_towards_the_board_is_caught(gain, distance) -> None:
    room = Room(gain=gain)
    room.place[:2], room.speed[:], room.turn = (0.0, distance), (0.1, -0.45, 0.2), 0.2  # as filmed
    hold, nearest = BoardHold(room.look(), approach=TAKEOFF_APPROACH), 9.0
    for _ in range(200):  # slow with a weak drone: the drift eats most of the push
        fly(room, hold, 0.2)
        nearest = min(nearest, room.place[1])
        assert abs(math.atan2(room.look().right, room.look().distance)) < math.radians(15)  # stays in the picture
    assert nearest > 0.35 and room.place[1] == pytest.approx(1.7, abs=0.2) and abs(room.turn) < 0.15


@pytest.mark.parametrize("turn", [0.04, -0.04])
def test_the_hold_learns_a_steady_turn(turn, tmp_path) -> None:
    # In test flights: after a crash it turned by itself, stood 0.8 m aside and learned no drift at all.
    class Turning(Room):
        def step(self, sticks, dt=0.01):
            super().step(sticks._replace(yaw=sticks.yaw + turn), dt)

    room = Turning()
    hold = BoardHold(room.look())
    fly(room, hold, 40)
    assert hold.stopped == "" and abs(room.turn) < math.radians(8) and abs(room.place[0]) < 0.25
    known = Calibration(hold.learned())
    assert known.drift.yaw == pytest.approx(-turn, abs=0.015)
    known.save(tmp_path / "turn.json")
    assert Calibration.load(tmp_path / "turn.json").drift == known.drift


def test_a_known_turn_is_cancelled_in_every_way_of_flying() -> None:
    def yaws(turn: float) -> list[float]:
        pilot = Pilot(Calibration(Sticks(yaw=turn), drift_known=True), to_board=True)
        press(pilot, "t", None, 100.0)
        out = []
        for now in (101.8, 104.0):
            out.append(pilot._decide(None, now, Moved(now, 0, 0, 0), None).yaw)  # looks for the board
        press(pilot, "w", None, 104.1)
        out.append(pilot._decide(None, 104.2, Moved(104.2, 0, 0, 0), None).yaw)  # you steer
        pilot.explore(Moved(108.0, 0, 0, 0), 108.0)
        for now in np.arange(108.1, 109.0, 0.1):
            out.append(pilot._decide(None, now, Moved(now, 0, 0, 0), None).yaw)
        press(pilot, "w", None, 109.0)
        out += [pilot._decide(None, 109.1, Moved(109.1, 0, 0, 0), None).yaw, pilot.hover.yaw]  # you steer while exploring; the guard
        assert pilot.explorer is not None
        return out

    assert np.subtract(yaws(0.04), yaws(0.0)) == pytest.approx(0.04)


@pytest.mark.parametrize("wanted", [0.02, -0.1, 0.16])
def test_small_turns_become_pushes_the_drone_feels(wanted) -> None:
    pulses = TurnPulses()
    yaws = [pulses.shape(Sticks(yaw=wanted), 100.0 + 0.04 * i).yaw for i in range(1500)]
    assert set(np.abs(yaws)) == {0.0, 0.2}
    assert np.mean(yaws) == pytest.approx(wanted, abs=0.01)
    assert pulses.shape(Sticks(yaw=0.7), 200.0).yaw == 0.7  # your own keys
    assert pulses.shape(Sticks(), 200.04).yaw == 0.0


@pytest.mark.parametrize("turn", [0.04, -0.06])
def test_it_holds_a_drone_that_turns_by_itself_and_ignores_small_turn_sticks(turn) -> None:
    """Measured: up to 0.135 the Q8 does not turn. The hold steered with less and stood 1 m aside, turned by 35 deg."""
    class Deaf(Room):
        def step(self, sticks, dt=0.01):
            super().step(sticks._replace(yaw=(sticks.yaw if abs(sticks.yaw) > 0.14 else 0.0) + turn), dt)

    room, pilot = Deaf(), Pilot(Calibration(), to_board=True)
    press(pilot, "t", None, room.now - 20.0)
    for tick in range(5000):
        if tick % 7 == 0:
            seen = room.look()
        room.step(pilot.sticks(seen, room.now))
    assert pilot.hold is not None and not pilot.hold.stopped
    assert abs(room.turn) < math.radians(10) and abs(room.place[0]) < 0.25


def test_the_pushes_reveal_each_stick_also_when_split_over_two_flights(tmp_path) -> None:
    known, flights = Calibration(), []
    for name in ("one", "two"):
        room, log = Room(gain=3.0, fade=1.0, delay=0.3, seed=len(flights), tilt=0.42), ([], [])
        room.now += 1000 * len(flights)
        hold = BoardHold(room.look(), known)
        fly(room, hold, 6, log=log)
        hold.measuring = True
        fly(room, hold, 28 if name == "one" else 60, log=log)
        assert (known.next_axis is None) == (name == "two")  # the second flight only does what is left
        lines = [f"{t:.3f},sticks " + " ".join(f"{v:.3f}" for v in s) for t, *s in log[0]]
        lines += [f"{t:.3f},board " + " ".join(f"{v:.4f}" for v in s) for t, *s in log[1]]
        flights.append(tmp_path / name)
        flights[-1].mkdir()
        (flights[-1] / "log.csv").write_text("\n".join(["1.0,frame", "1.0,key 98", *lines]))
    assert known.pushes == {axis: often for axis, (_, often) in PUSHES.items()}
    result = learn_main(*flights)
    assert json.loads((flights[-1] / "response.json").read_text()) == result
    for name, gain in (("forward", 3.0), ("right", 3.0), ("up", 3.0), ("turn", math.degrees(6.0))):
        found = result[name]
        assert found["trust"] and abs(found["gain"] - gain) < min(3 * found["gain_error"], 0.4 * gain), (name, found)
        assert found["delay_s"] == pytest.approx(0.2, abs=0.11), (name, found)  # sightings are stamped 0.1 s late


def test_what_could_not_be_measured_is_pushed_again_next_time(tmp_path, monkeypatch) -> None:
    good, bad = {"gain": 3.6, "trust": True}, {"gain": 9.0, "trust": False}
    monkeypatch.setattr("mac_teleop.learn_response", lambda *_: {"forward": good, "right": bad, "turn": None, "up": good})
    known = Calibration(pushes={"pitch": 4, "roll": 4, "yaw": 3}, recordings=[str(tmp_path / "deleted")])
    (tmp_path / "log.csv").touch()
    known.recordings.append(str(tmp_path))
    learn_sticks(known)
    again = Calibration.load()
    assert again.pushes == {"pitch": 4, "roll": 0, "yaw": 3} and set(again.response) == {"forward", "up"}
    assert again.recordings == [str(tmp_path)]


def test_a_strongly_reacting_drone_gets_weaker_sticks() -> None:
    seen = Sighting(100.0, 2.2, 0.0, 0.0, 0.0)
    normal, strong = (BoardHold(seen, Calibration(response=r)) for r in ({}, {"forward": {"gain": 5.0}}))
    later = seen._replace(time=100.07)
    assert strong.sticks(later, 100.07).pitch == pytest.approx(0.6 * normal.sticks(later, 100.07).pitch, rel=0.05)


@pytest.mark.parametrize("tilt", [0.35, 0.5])
def test_flying_forward_is_not_taken_for_a_change_of_height(tilt, monkeypatch) -> None:
    def highest() -> float:
        room = Room(gain=3.5, fade=4.0, delay=0.3, drift=(0.0, 0.0), tilt=tilt)
        room.place[1] = 2.9
        hold, seen, high = BoardHold(room.look()), room.look(), 0.0
        for i in range(1500):
            if i % 7 == 0:
                seen = room.look()
            room.step(hold.sticks(seen, room.now))
            high = max(high, abs(room.place[2]))
        return high

    corrected = highest()
    monkeypatch.setattr("board_hold.Tilt.PER_STICK", 0.0)
    assert corrected < 0.10 and corrected < 0.6 * highest()


def _sheet(left: int, top: int) -> np.ndarray:
    """A front with the printed sheet on it, its upper left corner there."""
    big = np.full((560, 840, 3), (40, 90, 170), np.uint8)
    x, y = left + 100, top + 100
    big[y : y + 127, x : x + 90] = 235
    for row in range(7):
        for column in range(10):
            if (row + column) % 2 == 0:
                big[y + 10 + 7 * row : y + 17 + 7 * row, x + 10 + 7 * column : x + 17 + 7 * column] = 30
    return cv2.GaussianBlur(big, (0, 0), 0.8)[100:460, 100:740]


def test_a_cut_off_board_tells_where_to_turn() -> None:
    for left, top, right, below in ((590, 150, 1, 0), (-40, 150, -1, 0), (280, 320, 0, 1)):
        finder = BoardFinder(0.017, 39.0)
        assert finder.find(_sheet(left, top), 1.0) is None
        assert finder.cut_off is None  # one picture is not enough to turn the drone
        assert finder.find(_sheet(left, top), 1.1) is None
        assert finder.cut_off[0] == 1.1
        assert (round(finder.cut_off[1]), round(finder.cut_off[2])) == (right, below)
    plain = _sheet(590, 150)
    plain[:, 595:][plain[:, 595:, 0] < 200] = 235  # a white thing without squares
    wide = np.full((360, 640, 3), (40, 90, 170), np.uint8)  # a monitor with a pattern like the board's
    wide[60:200, 0:190] = 235
    wide[80:180, 20:170] = (np.indices((100, 150)) // 10).sum(0)[..., None] % 2 * 205 + 30
    window = np.full((360, 640, 3), 40, np.uint8)
    window[230:, 300:400] = 235
    for row, column in np.random.default_rng(0).integers((235, 305), (350, 385), (60, 2)):
        window[row : row + 6, column : column + 14] = 60  # text and pictures
    for other in (plain, cv2.GaussianBlur(wide, (0, 0), 0.8), cv2.GaussianBlur(window, (0, 0), 0.8)):
        finder = BoardFinder(0.017, 39.0)
        for stamp in (1.0, 1.1, 1.2):
            finder.find(other, stamp)
        assert finder.cut_off is None


def test_the_board_is_found_and_seen_at_the_edge_in_yellow_lamp_light() -> None:
    lamp = np.array([0.06, 0.6, 1.0])  # blue, green, red
    finder = BoardFinder(0.017, 39.0)
    for stamp in (1.0, 1.1):
        finder.find((_sheet(590, 150) * lamp).astype(np.uint8), stamp)
    assert finder.cut_off is not None and finder.cut_off[1] > 0.7
    assert BoardFinder(0.017, 39.0).find((_sheet(280, 100) * lamp).astype(np.uint8), 2.0) is not None


def test_after_takeoff_it_turns_back_to_where_it_pointed_and_towards_a_cut_off_board() -> None:
    pilot = Pilot(Calibration(), to_board=True)
    pilot.key("t", None, 100.0, 0.7, 1.0, 0.25)
    pilot._decide(None, 101.8, Moved(101.8, 0.02, 0, 0), None)
    assert pilot._decide(None, 104.0, Moved(104.0, -0.18, 0, 0), None).yaw == pytest.approx(0.12)
    assert pilot._decide(None, 106.0, Moved(104.0, -0.18, 0, 0), None).yaw == 0  # an old picture tells nothing
    pilot.cut_off = 106.0, 0.8, -0.5
    look = pilot._decide(None, 106.1, Moved(106.1, -0.18, 0, 0), None)
    assert look.yaw == pytest.approx(0.12) and look.throttle > 0  # the board is to the right and above
    assert pilot._decide(None, 107.0, Moved(107.0, -0.18, 0, 0), None).yaw == pytest.approx(0)  # stays at the new direction


def test_the_search_keeps_the_direction_you_turned_to() -> None:
    pilot = Pilot(Calibration(), to_board=True)
    press(pilot, "t", None, 100.0)
    pilot.sticks(None, 101.8, Moved(101.8, 0.0, 0, 0))
    press(pilot, "l", None, 102.8)
    for now in np.arange(102.9, 107.0, 0.1):
        sticks = pilot.sticks(None, now, Moved(now, 0.4, 0, 0))
    assert pilot.message == "looking for the board" and sticks.yaw == pytest.approx(0, abs=0.01)


def test_out_of_view_the_hold_flies_back_by_the_scenery_and_later_searches(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot = Pilot(Calibration(), to_board=True)
    press(pilot, "t", None, 100.0)
    for now in np.arange(104.0, 108.0, 0.1):
        last = Sighting(now, 1.7, 0.0, 0.0, 0.0)
        pilot.sticks(last, now, Moved(now, 0.0, 0.0, 0.0))
    # it drifts to the right, up and nearer, too fast for a picture in between
    looks = {i: pilot.sticks(last, now + i / 10, Moved(now + i / 10, 0.3, 0.2, 0.4)) for i in range(8, 75)}
    back = looks[40]
    assert back.roll < -0.05 and back.throttle < -0.05 and back.pitch < -0.05
    assert pilot.message == "looking for the board"


def test_board_and_scenery_of_one_picture_arrive_in_any_order(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot = Pilot(Calibration(), to_board=True)
    press(pilot, "t", None, 90.0)
    first = Sighting(104.0, 1.7, 0.0, 0.0, 0.0)
    pilot.sticks(first, 104.1, Moved(104.002, 0.0, 0.0, 0.0))
    pilot.sticks(first, 104.2, Moved(104.102, 0.1, 0.0, 0.0))
    late = Sighting(104.1, 1.7, -0.17, 0.0, 0.0)
    pilot.sticks(late, 104.25, Moved(104.102, 0.1, 0.0, 0.0))  # the scenery of this picture was here before
    for i in range(3, 12):
        sticks = pilot.sticks(late, 104.0 + i / 10, Moved(104.002 + i / 10, 0.3, 0.0, 0.0))
    assert sticks.roll < -0.05  # the board is 0.5 m to the left by now


def test_after_you_turned_away_it_does_not_fly_to_where_the_board_was_before(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot, still = Pilot(Calibration(), to_board=True), Moved(105.0, 0.0, 0.0, 0.0)
    press(pilot, "t", None, 90.0)
    last = Sighting(105.0, 1.7, 0.0, 0.0, 0.0)
    pilot.sticks(last, 105.05, still)
    for now in np.arange(105.1, 106.1, 0.1):  # turning blurs the board and the scenery
        press(pilot, "j", last, now)
        pilot.sticks(last, now, still)
    for now in np.arange(106.1, 109.0, 0.1):
        pilot.sticks(last, now, Moved(now, -0.1, 0.0, 0.0))
        assert pilot.hold is None


@pytest.mark.parametrize("backwards, pushes_s, stays_m", [(-0.45, 1.2, 0.6), (0.9, 0.7, 1.0)])
def test_the_push_backwards_ends_early_when_the_takeoff_already_threw_it_back(backwards, pushes_s, stays_m) -> None:
    """In a test flight the drone already flew backwards when the push began, and hit what was behind it."""
    pilot, room = Pilot(Calibration(), to_board=True), Room(delay=0.1, drift=(0.0, 0.0))
    press(pilot, "t", None, 100.0)
    room.now, room.place[1], room.speed[1] = 101.75, 2.0, backwards
    pushed, farthest, moved = 0.0, 0.0, None
    for i in range(300):
        if i % 7 == 0:
            moved = Moved(room.now - 0.06, 0, 0, -math.log(room.place[1]))
        sticks = pilot.sticks(None, room.now, moved)
        pushed += 0.01 * (sticks.pitch == BACK_STICK)
        room.step(sticks)
        farthest = max(farthest, room.place[1] - 2.0)
    assert pushed == pytest.approx(pushes_s, abs=0.1)
    assert farthest < stays_m


def test_the_search_stays_away_from_what_comes_nearer() -> None:
    pilot = Pilot(Calibration(), to_board=True)
    press(pilot, "t", None, 100.0)
    for i in range(20):
        sticks = pilot.sticks(None, 103.0 + i / 10, Moved(103.0 + i / 10, 0, 0, 0.02 * i))  # 0.35 m/s at 1.7 m
    assert sticks.pitch < -0.15


@pytest.mark.parametrize("below, sinks", [(0.4, True), (0.0, False), (-0.4, False)])
def test_when_it_rose_above_the_board_it_searches_downwards_until_it_lands(monkeypatch, below, sinks) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot = Pilot(Calibration(), to_board=True)
    press(pilot, "t", None, 100.0)
    for now in np.arange(104.0, 110.0, 0.1):
        pilot.sticks(Sighting(now, 1.7, 0.0, below, 0.0), now)
    lost = Sighting(now, 1.7, 0.0, below, 0.0)
    looks = [pilot.sticks(lost, now + wait).throttle for wait in np.arange(0.1, 7.0, 0.1)]
    assert (looks[-1] < looks[30] - 0.2) == sinks
    for wait in np.arange(7.0, 14.0, 0.1):
        pilot.sticks(lost, now + wait)
    assert pilot.landing_due(now + 14.0)


def test_a_stick_without_effect_is_not_called_reliable() -> None:
    for seed in range(4):
        room, sticks, board = Room(seed=seed), [], []
        hold = BoardHold(room.look())
        fly(room, hold, 6, log=(sticks, board))
        hold.measuring = True
        step = room.step
        room.step = lambda s, step=step: step(s._replace(throttle=0.0))
        fly(room, hold, 60, log=(sticks, board))
        assert not learn(np.array(sticks), np.array(board))["up"]["trust"]


def test_finder_reads_position_and_turn_from_a_picture() -> None:
    square, focal = 0.017, 320 / math.tan(math.radians(19.5))
    cells = (np.kron(np.indices((9, 12)).sum(0) % 2, np.ones((40, 40))) * 255).astype(np.uint8)
    page = np.full_like(cells, 255)
    page[40:-40, 40:-40] = cells[40:-40, 40:-40]  # 10 x 7 squares with a white margin
    turn, camera = 0.2, np.array([-0.05, 0.08, -0.9])  # 11 deg to the right; 5 cm left of, 8 cm below, 90 cm off
    world_to_camera = np.array([[math.cos(turn), 0, -math.sin(turn)], [0, 1, 0], [math.sin(turn), 0, math.cos(turn)]])
    to_metres = np.array([[square / 40, 0, -6 * square], [0, square / 40, -4.5 * square], [0, 0, 1]])
    lens = np.array([[focal, 0, 320], [0, focal, 180], [0, 0, 1]])
    plane = np.column_stack([world_to_camera[:, 0], world_to_camera[:, 1], -world_to_camera @ camera])
    picture = cv2.warpPerspective(cv2.GaussianBlur(page, (0, 0), 4), lens @ plane @ to_metres, (640, 360), borderValue=130)

    seen = BoardFinder(square, 39.0).find(cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR), 1.0)
    if seen is None:
        pytest.fail("board not found")
    expected = -world_to_camera @ camera
    assert (seen.right, seen.below, seen.distance) == pytest.approx(tuple(expected), abs=0.02)
    assert seen.turn == pytest.approx(turn, abs=0.06)


def press(pilot: Pilot, key: str, seen, now: float):
    pilot.key(key, seen, now, speed=0.7, throttle_scale=1.0, hold_s=0.25)


def test_a_flight_key_steers_at_once_and_letting_go_gives_the_drone_back(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)

    def seen(now):
        return Sighting(now, 1.5, 0.3, 0.0, 0.0)

    for key, expected, again in (("d", Sticks(roll=0.7), True), ("g", Sticks(), False), (" ", Sticks(), False)):
        pilot = Pilot(Calibration())
        press(pilot, "b", seen(100.0), 100.0)
        pilot.sticks(seen(100.0), 100.0)
        assert pilot.hold is None  # on the ground
        press(pilot, "t", None, 101.0)
        press(pilot, "b", None, 109.0)  # the board may come into view later
        assert pilot.sticks(None, 109.5) == Sticks() and pilot.hold is None
        pilot.sticks(seen(110.0), 110.0)
        assert pilot.sticks(seen(110.05), 110.05).roll > 0  # steering towards the board
        press(pilot, key, seen(110.1), 110.1)
        assert pilot.hold is None and pilot.sticks(seen(110.1), 110.1) == pytest.approx(expected, abs=0.01)
        assert pilot.sticks(seen(110.8), 110.8) == pytest.approx(Sticks(), abs=0.01)
        pilot.sticks(seen(111.2), 111.2)
        assert (pilot.hold is not None) == again


def test_the_known_drift_applies_only_in_the_air_and_adds_to_the_keys() -> None:
    pilot = Pilot(Calibration(Sticks(roll=0.02, pitch=-0.03, throttle=0.05), drift_known=True))
    assert pilot.sticks(None, 100.0) == Sticks()
    press(pilot, "t", None, 100.0)
    assert pilot.sticks(None, 101.0) == Sticks()  # still climbing
    assert pilot.sticks(None, 104.0) == Sticks(roll=0.02, pitch=-0.03)  # up/down depends on the battery: learned anew
    press(pilot, "w", None, 105.0)
    assert pilot.sticks(None, 105.1) == pytest.approx((0.02, 0.67, 0, 0))
    press(pilot, "g", None, 106.0)
    assert pilot.sticks(None, 106.0) == Sticks()


def test_the_calibration_survives_a_restart_and_absurd_values_are_refused(tmp_path) -> None:
    file = tmp_path / "c.json"
    assert Calibration.load(file) == Calibration()
    known = Calibration(Sticks(0.01, -0.04, 0.05), True, {"pitch": 4, "roll": 2}, ["a"], {"forward": {"gain": 3.6}})
    known.save(file)
    assert Calibration.load(file) == known and known.next_axis == "roll"
    for bad in (Calibration(Sticks(0.9)), Calibration(response={"forward": {"gain": -1.0}})):
        bad.save(file)
        with pytest.raises(ValueError):
            Calibration.load(file)


def test_a_hop_repeats_the_landing_the_drone_ignored_and_a_held_t_does_not_restart_it() -> None:
    pilot = Pilot(Calibration(), hop_s=1.5)
    press(pilot, "t", None, 100.0)
    sent = [t for t in np.arange(100.0, 115.0, 0.02) if pilot.landing_due(t)]
    assert sent == pytest.approx([101.5 + 0.5 * i for i in range(16)], abs=0.03)
    assert not pilot.may_take_off(108.0) and pilot.may_take_off(112.0)
    assert pilot.maybe_up  # nobody has confirmed that it is down


def test_a_hop_pushes_down_during_the_climb_unless_you_steer_or_stop() -> None:
    pilot = Pilot(Calibration(), hop_s=0.1)
    press(pilot, "t", None, 100.0)
    assert pilot.sticks(None, 100.9) == Sticks()  # motors still starting: that stick would mean something else
    assert pilot.sticks(None, 101.1) == Sticks(throttle=-0.7)
    longer = Pilot(Calibration(), hop_s=1.5)
    press(longer, "t", None, 100.0)
    assert longer.sticks(None, 101.4) == Sticks() and longer.sticks(None, 101.6) == Sticks(throttle=-0.7)
    press(longer, "i", None, 102.0)
    assert longer.sticks(None, 102.5) == Sticks()  # you chose to climb: no more pushing down
    press(pilot, "i", None, 102.0)
    assert pilot.sticks(None, 102.1) == Sticks(throttle=0.7)
    assert pilot.sticks(None, 104.1) == Sticks()
    press(pilot, " ", None, 101.5)
    assert pilot.sticks(None, 101.6) == Sticks()


@pytest.mark.parametrize("key", ["g", " "])
def test_your_own_landing_or_stop_replaces_the_hop(key) -> None:
    pilot = Pilot(Calibration(), hop_s=1.5)
    press(pilot, "t", None, 100.0)
    assert pilot.landing_due(101.6)
    press(pilot, key, None, 102.0)
    sent = [t for t in np.arange(102.0, 115.0, 0.02) if pilot.landing_due(t)]
    assert len(sent) == (16 if key == "g" else 0)  # G is repeated as well, SPACE cancels every landing
    assert pilot.sticks(None, 102.1) == Sticks()


@pytest.mark.parametrize(
    ("key", "expected"),
    [("w", (0, 0.7, 0, 0)), ("s", (0, -0.7, 0, 0)), ("a", (-0.7, 0, 0, 0)), ("d", (0.7, 0, 0, 0)),
     ("i", (0, 0, 0.7, 0)), ("k", (0, 0, -0.7, 0)), ("j", (0, 0, 0, -0.7)), ("l", (0, 0, 0, 0.7))],
)
def test_each_flight_key_moves_its_stick(key, expected) -> None:
    pilot = Pilot(Calibration())
    press(pilot, key, None, 100.0)
    assert pilot.sticks(None, 100.1) == pytest.approx(expected)


def test_it_learns_the_drift_then_measures_and_a_restart_goes_on_from_there(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    room, pilot = Room(), Pilot(Calibration(), recording="flight 1")
    press(pilot, "t", None, room.now - 10)
    press(pilot, "b", None, room.now)
    fly(room, pilot, 40)
    DISK.submit(int).result()
    known = Calibration.load()
    assert known.drift == pytest.approx((0.07 / 3, -0.10 / 3, 0, 0), abs=0.015) and known.drift_known
    assert 0 < known.pushes["pitch"] <= 4 and pilot.hold.measuring

    room, pilot = Room(), Pilot(known, recording="flight 2")  # quit, new start
    before = sum(known.pushes.values())
    press(pilot, "t", None, room.now - 10)
    press(pilot, "b", None, room.now)
    fly(room, pilot, 12)
    assert sum(known.pushes.values()) > before  # does not learn the drift from zero first
    fly(room, pilot, 60)
    assert known.next_axis is None and pilot.hold is not None
    fly(room, pilot, 1)
    DISK.submit(int).result()
    assert Calibration.load().pushes == known.pushes and "DONE" in pilot.message or "learned" in pilot.message


@pytest.mark.parametrize("lift", [-0.08, 0.15])  # an empty battery sinks, a full one rises; measured
@pytest.mark.parametrize("gain", [0.8, 1.5])  # measured: 0.8 m/s at full stick
def test_a_steady_rise_or_sinking_is_cancelled_before_the_board_is_lost(lift, gain) -> None:
    room, highest = Room(), 0.0
    step = room.step
    room.step = lambda s: step(s._replace(throttle=(s.throttle + lift) * gain / room.gain))
    hold = BoardHold(room.look())
    for _ in range(45):
        fly(room, hold, 1)
        highest = max(highest, abs(room.place[2]))
    assert highest < 0.3  # the picture ends 0.34 m from its middle there
    assert abs(room.place[2]) < 0.05 and hold.drift.throttle == pytest.approx(-lift, abs=0.03)


def test_before_the_board_is_seen_it_lets_the_climb_end_then_comes_down() -> None:
    pilot = Pilot(Calibration(), to_board=True)
    press(pilot, "t", None, 100.0)
    looks = {t: pilot.sticks(None, 100.0 + t) for t in (1.7, 2.0, 3.0, 3.8, 9.0)}
    assert looks[1.7] == Sticks() and looks[2.0] == Sticks(pitch=-0.2) and looks[3.0] == Sticks()
    assert -0.7 < looks[9.0].throttle < looks[3.8].throttle < 0


def test_the_board_is_followed_through_blur_and_when_partly_out_of_the_picture() -> None:
    cells = (np.kron(np.indices((9, 12)).sum(0) % 2, np.ones((12, 12))) * 255).astype(np.uint8)
    cells[:12], cells[-12:], cells[:, :12], cells[:, -12:] = 255, 255, 255, 255
    scene = np.full((700, 900), 130, np.uint8)
    scene[200:308, 300:444] = cells
    scene = cv2.GaussianBlur(scene, (0, 0), 1.2)

    def look(top, blur=1):
        return cv2.cvtColor(cv2.blur(scene, (blur, 1))[top : top + 360, 50:690], cv2.COLOR_GRAY2BGR)

    finder = BoardFinder(0.017, 39.0)
    first = finder.find(look(150), 1.0)
    for i, top in enumerate(range(155, 250, 5)):  # the drone sinks until the board's upper part is out of the picture
        seen = finder.find(look(top, 9 if i % 3 == 0 else 1), 1.0 + 0.07 * (i + 1))
        assert seen is not None and seen.distance == pytest.approx(first.distance, rel=0.06), top
    metre_per_pixel = first.distance / (320 / math.tan(math.radians(19.5)))
    assert seen.below == pytest.approx(first.below - (top - 150) * metre_per_pixel, abs=0.02)
    assert BoardFinder(0.017, 39.0).find(look(top), 1.0) is None  # a new search cannot see it there


class Link:
    """Stands in for the driver: remembers what it was told."""

    def __init__(self):
        self.told = []

    def set_controls(self, *sticks):
        self.told.append(Sticks(*sticks))

    def land(self):
        self.told.append("land")

    def trigger_action(self, flag, duration):
        self.told.append({0x02: "land"}[flag])


def test_a_frozen_key_loop_still_ends_a_hop() -> None:
    link, pilot = Link(), Pilot(Calibration(), hop_s=1.5)
    press(pilot, "t", None, time.time() - 1.4)
    guard = Guard(link, pilot, lambda now, _: link.set_controls(*pilot.sticks(None, now)), threading.Lock())
    time.sleep(0.15)
    assert link.told == []  # the loop is still fresh
    time.sleep(0.5)
    guard.running = False
    assert link.told.count("land") >= 1


def test_a_frozen_key_loop_keeps_the_hover_stick() -> None:
    """Neutral sticks let the Q8 climb with a full battery, and the window hangs up to 1.1 s."""
    link, pilot = Link(), Pilot(Calibration())
    press(pilot, "t", None, time.time() - 20)
    pilot._drift = Sticks(throttle=-0.2)
    guard = Guard(link, pilot, lambda now, _: link.set_controls(*pilot.sticks(None, now)), threading.Lock())
    time.sleep(0.5)
    guard.running = False
    assert link.told and all(sticks == Sticks(throttle=-0.2) for sticks in link.told)


def test_a_loop_that_hangs_while_steering_does_not_leave_the_last_push_on() -> None:
    """In a test flight it stayed on for 2.3 s and flew the drone into the wall."""
    link, lock, pilot = Link(), threading.Lock(), Pilot(Calibration())
    pilot._drift = Sticks(roll=0.01, pitch=0.02, throttle=-0.2)
    link.set_controls(0.28, 0.18, -0.25, 0.0)
    guard = Guard(link, pilot, lambda now, _: None, lock)
    with lock:
        time.sleep(0.9)
        assert link.told[-1] == pytest.approx(pilot._drift)
        guard.running = False


def test_the_guard_says_nothing_after_it_was_stopped() -> None:
    """leave() sends neutral sticks once before the landing: a late push would last until the ground."""
    link, lock = Link(), threading.Lock()
    guard = Guard(link, Pilot(Calibration()), lambda now, _: link.set_controls(0.1, 0.1), lock)
    with lock:
        time.sleep(0.5)  # it wants to step in and waits
        guard.running = False
    time.sleep(0.15)
    assert link.told == []


@pytest.mark.parametrize(("keys", "lands"), [("", False), ("t", True), ("ui", True), ("tg", True), ("t ", False)])
def test_quitting_lands_only_if_the_drone_may_be_up(keys, lands) -> None:
    link, pilot = Link(), Pilot(Calibration())
    for key in keys:
        press(pilot, key, None, 100.0)
    leave(link, pilot)
    assert ("land" in link.told) == lands and link.told[0] == Sticks()


def test_quitting_right_after_takeoff_lands_until_the_drone_listens(monkeypatch) -> None:
    clock = [1000.0]
    monkeypatch.setattr("mac_teleop.time.time", lambda: clock[0])
    monkeypatch.setattr("mac_teleop.time.sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    link, pilot, landed = Link(), Pilot(Calibration()), []
    link.trigger_action = lambda flag, duration: landed.append(clock[0])
    press(pilot, "t", None, 999.0)
    leave(link, pilot)
    assert landed[0] == 1000.0 and landed[-1] - 999.0 > 3.4  # it ignores a landing until about 3.3 s after T


def test_a_held_climb_survives_arming() -> None:
    seen, pilot = Sighting(99.9, 1.5, 0.0, 0.0, 0.0), Pilot(Calibration(Sticks(0.05, 0.05)))
    press(pilot, "t", seen, 90.0)
    press(pilot, "u", seen, 101.0)
    assert pilot.sticks(seen, 101.5) == Sticks(-1, -1, -1, 1)
    for now in (101.6, 102.1, 102.3):
        press(pilot, "i", seen, now)
    assert pilot.sticks(seen, 102.4).throttle == pytest.approx(0.7)


def climb_and_level(ceiling: float, board_visible=True, strength=0.8, board=0.9, delay=0.2):
    """Takeoff as recorded: lifts off after 1 s, climbs 1.2 m/s to its own height, sticks change the climb rate."""
    pilot, now, height, speed, seen, highest = Pilot(Calibration(), to_board=True), 100.0, 0.0, 0.0, None, 0.0
    press(pilot, "t", None, now)
    sent = [0.0] * (int(delay * 100) + 1)
    for i in range(2500):
        now += 0.01
        above = height - board  # seen from 1.7 m
        if board_visible and i % 7 == 0 and abs(above) < 0.3 and abs(speed) < 0.6:  # blurred when faster
            seen = Sighting(now, 1.7, 0.0, above, 0.0)
        sent.append(pilot.sticks(seen, now).throttle)
        stick = sent[-1 - int(delay * 100)]
        climbing = 1.0 < now - 100.0 < 3.3 and height < ceiling
        speed += 0.01 * ((1.2 if climbing else 0.0) + strength * stick - speed) / 0.25
        assert height > 0 or speed > -0.6 or now - 100.0 < 1.0, "hit the floor hard"
        height = max(0.0, height + 0.01 * speed)
        highest = max(highest, height)
        if pilot.landing_due(now):
            break
    return pilot, height, highest


@pytest.mark.parametrize("strength", [0.5, 0.8, 1.3])  # m/s at full stick; 0.8 measured
@pytest.mark.parametrize("ceiling", [1.0, 1.4, 1.8])  # where its own climb ends
def test_takeoff_ends_in_front_of_the_board_holding(ceiling, strength, monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot, height, highest = climb_and_level(ceiling, strength=strength)
    assert abs(height - 0.9) < 0.15 and pilot.hold is not None
    assert highest < ceiling + 0.3


def test_takeoff_without_a_board_lands_by_itself(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot, *_ = climb_and_level(2.0, board_visible=False)
    assert pilot.took_off is None and "NOT FOUND" in pilot.message


def test_the_hold_brings_the_board_to_the_middle_of_the_picture() -> None:
    room = Room()
    room.place[2] = 0.2  # 20 cm too high
    hold = BoardHold(room.look())
    fly(room, hold, 15)
    assert hold.stopped == "" and abs(room.place[2]) < 0.05


def test_a_held_t_does_not_start_again(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot = Pilot(Calibration(), to_board=True)
    press(pilot, "t", None, 100.0)
    assert not pilot.may_take_off(100.5) and not pilot.may_take_off(120.0)
    press(pilot, " ", None, 121.0)
    assert pilot.may_take_off(121.1)


@pytest.mark.parametrize(("gain", "drift"), [(1.5, 0.15), (3.0, 0.35), (5.0, 0.45)])
def test_a_strong_drift_does_not_park_the_drone_near_the_wall(gain, drift) -> None:
    room = Room(gain=gain, drift=(drift, 0.0))
    room.speed[1] = -0.45
    hold = BoardHold(room.look(), approach=TAKEOFF_APPROACH)
    fly(room, hold, 60)
    assert room.place[1] == pytest.approx(1.7, abs=0.2) and hold.learned() is not None


def test_cancelling_a_landing_keeps_the_drone_in_the_air_for_b_and_refuses_t(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot = Pilot(Calibration(Sticks(pitch=-0.03)), to_board=True)
    press(pilot, "t", None, 100.0)
    press(pilot, "g", None, 110.0)
    assert pilot.landing_due(110.0)
    press(pilot, "i", None, 111.0)
    assert not pilot.landing_due(111.6) and not pilot.may_take_off(112.0)
    press(pilot, "b", None, 113.0)
    pilot.sticks(Sighting(114.0, 1.5, 0.0, 0.0, 0.0), 114.0)
    assert pilot.hold is not None


def test_the_landing_of_a_hop_ends_the_hold(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    pilot, seen = Pilot(Calibration(), hop_s=6.0), Sighting(105.0, 1.5, 0.0, 0.0, 0.0)
    press(pilot, "t", None, 100.0)
    press(pilot, "b", None, 104.0)
    pilot.sticks(seen, 105.0)
    assert pilot.hold is not None and pilot.landing_due(106.0)
    pilot.sticks(seen._replace(time=106.0), 106.0)
    assert pilot.hold is None


def test_the_takeoff_climb_is_not_taken_for_a_stick_reaction(tmp_path) -> None:
    (tmp_path / "log.csv").write_text("100.0,key 116\n103.0,board 1 0 0 0\n105.0,board 2 0 0 0\n")
    assert read_log(tmp_path / "log.csv")[1][:, 1].tolist() == [2.0]


def test_a_lost_board_ends_in_a_landing_but_not_while_you_steer(monkeypatch) -> None:
    monkeypatch.setattr("mac_teleop.beep", lambda *_: None)
    for steer in (False, True):
        pilot, last, landed = Pilot(Calibration(), to_board=True), Sighting(102.0, 1.8, 0.0, 0.0, 0.0), None
        press(pilot, "t", None, 100.0)
        pilot.sticks(last, 102.0)
        assert pilot.hold is not None  # caught during the climb
        if steer:
            press(pilot, "i", last, 103.0)
        for now in np.arange(103.0, 140.0, 0.05):
            pilot.sticks(last, now)
            if landed is None and pilot.landing_due(now):
                landed = now
        assert landed is None if steer else landed == pytest.approx(113.5, abs=0.1)


@pytest.mark.parametrize("distance", [1.0, 2.6])
def test_a_board_lost_for_good_does_not_send_the_drone_past_its_place(distance) -> None:
    room = Room(gain=3.7, drift=(0.0, 0.0))
    room.place[:] = 0.0, distance, 0.0
    hold = BoardHold(room.look())
    fly(room, hold, 0.3)
    seen, places = hold.last, []
    while not hold.stopped:
        room.step(hold.sticks(seen, room.now))
        places.append(room.place[1])
    assert min(places) > min(distance, 1.7) - 0.1 and max(places) < max(distance, 1.7) + 0.3
    assert min(abs(place - 1.7) for place in places) < abs(distance - 1.7) - 0.1  # and it did go back a little


def test_without_a_recording_it_holds_but_does_not_use_up_the_pushes() -> None:
    for recording in (None, "flight"):
        room, pilot = Room(), Pilot(Calibration(), recording=recording)
        pilot.took_off, pilot.auto = room.now - 20, True
        fly(room, pilot, 40)
        DISK.submit(int).result()  # everything before it is written
        saved = Calibration.load()
        assert saved.drift_known and bool(saved.pushes) == bool(recording)
        assert saved.recordings == [recording][: bool(recording)]  # already known if the program is killed now


def test_measuring_again_forgets_the_old_flights_at_once() -> None:
    drift = Sticks(roll=0.02)
    old = Calibration(drift, True, {"pitch": 4}, ["old"], {"forward": {"gain": 3.0}})
    old.save()
    press(Pilot(old, recording="new"), "m", None, 100.0)
    DISK.submit(int).result()
    assert Calibration.load() == Calibration(drift, True)


@pytest.mark.parametrize("damage", [{"pushes": None}, {"pushes": {"pitch": None}}, {"pushes": {"x": 1}}, {"recordings": None}])
def test_a_damaged_calibration_is_refused_before_the_flight(tmp_path, damage) -> None:
    Calibration().save(tmp_path / "c.json")
    (tmp_path / "c.json").write_text(json.dumps(json.loads((tmp_path / "c.json").read_text()) | damage))
    with pytest.raises((ValueError, AttributeError)):  # main() ignores the file then
        Calibration.load(tmp_path / "c.json")


def test_sticks_of_one_flight_do_not_reach_into_the_next(tmp_path, monkeypatch) -> None:
    for name, start in (("late", 2000.0), ("early", 1000.0)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "log.csv").write_text(f"{start},frame\n{start + 5},sticks 0.1 0.2 0.0 0.0\n")
    fitted = []
    monkeypatch.setattr("learn_response.learn", lambda sticks, board: fitted.extend(sticks[:, :2].tolist()) or {})
    learn_main(tmp_path / "late", tmp_path / "early")
    assert fitted == [[1000.0, 0.0], [1005.0, 0.1], [2000.0, 0.0], [2005.0, 0.1]]


def picture_from_3_m(roll, turn, blank=False):
    """A4 sheet with the board on brown wood, 3 m away, 0.4 m right and 0.2 m above, as the drone's camera shows it."""
    k = 4000  # pixels per metre; the sheet, with 0.2 m of wood around
    page = np.full((int(0.697 * k), int(0.61 * k), 3), (20, 110, 210), np.uint8)
    page[int(0.2 * k):int(0.497 * k), int(0.2 * k):int(0.41 * k)] = (80, 235, 255)
    if not blank:
        for r in range(7):
            for c in range(r % 2, 10, 2):
                y, x = (int((v + 0.017 * i) * k) for v, i in ((0.2215, r), (0.22, c)))
                page[y:y + 68, x:x + 68] = (25, 60, 110)
    centre = np.array([0.22 + 0.085, 0.2215 + 0.0595]) * k
    f, a, b = 320 / math.tan(math.radians(19.5)), math.radians(roll), turn
    face = np.array([[math.cos(b), 0, 0.4], [0, 1, -0.2], [math.sin(b), 0, 3.0]])
    spin = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    to_m = np.array([[1 / k, 0, -centre[0] / k], [0, 1 / k, -centre[1] / k], [0, 0, 1]])
    big = np.array([[4, 0, 1.5], [0, 4, 1.5], [0, 0, 1]])  # drawn 4 times larger, or thin squares alias
    lens = np.array([[f, 0, 320], [0, f, 180], [0, 0, 1]])
    im = cv2.warpPerspective(page, big @ lens @ spin @ face @ to_m, (2560, 1440), borderValue=(20, 110, 210))
    im = cv2.GaussianBlur(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA), (0, 0), 1.3).astype(float)
    return np.clip(im + np.random.default_rng(1).normal(0, 4, im.shape), 0, 255).astype(np.uint8), spin @ [0.4, -0.2, 3]


@pytest.mark.parametrize("roll", (-25, 0, 25))
@pytest.mark.parametrize("turn", (-0.4, 0, 0.4))
def test_finder_sees_the_board_on_its_sheet_from_3_m_also_when_rolled(roll, turn) -> None:
    picture, (right, below, distance) = picture_from_3_m(roll, turn)
    seen = BoardFinder(0.017, 39.0).find(picture, 1.0)
    assert seen.distance == pytest.approx(distance, abs=0.08)
    assert (seen.right, seen.below) == pytest.approx((right, below), abs=0.01)
    assert abs(abs(seen.turn) - abs(turn)) < 0.25 and seen.turn * turn >= 0


def test_finder_ignores_a_blank_sheet() -> None:
    finder = BoardFinder(0.017, 39.0)
    finder.find(picture_from_3_m(0, 0)[0], 1.0)
    assert finder.find(picture_from_3_m(0, 0, blank=True)[0], 9.0) is None


@pytest.mark.parametrize(("below", "speed"), [(0.3, 0.1), (-0.3, -0.1), (0.05, 0.4)])
def test_a_board_lost_above_or_below_is_brought_back_into_view(below, speed) -> None:
    """The picture shows 0.34 m up and down from 1.7 m."""
    for strength in (0.45, 0.8):  # m/s at full stick, as measured
        hold = BoardHold(Sighting(100.0, 1.7, 0.0, below - 0.5 * speed, 0.0))
        for i in range(1, 8):
            last = Sighting(100.0 + 0.07 * i, 1.7, 0.0, below - 0.5 * speed + 0.07 * i * speed, 0.0)
            hold.sticks(last, last.time)
        height, rising, now, trim = last.below, speed, last.time, hold.drift.throttle
        for _ in range(500):
            now += 0.01
            rising += 0.01 * (strength * (hold.sticks(last, now).throttle - trim) - rising) / 0.4
            height += 0.01 * rising
        assert abs(height) < 0.25


def test_a_sideways_key_does_not_end_the_search_but_climbing_does() -> None:
    for key, searching in (("s", True), ("i", False)):
        pilot = Pilot(Calibration(), to_board=True)
        press(pilot, "t", None, 100.0)
        press(pilot, key, None, 104.0)
        assert pilot.sticks(None, 104.5).throttle >= 0  # not while your hand is still on the keys
        assert (pilot.sticks(None, 106.0).throttle < 0) == searching

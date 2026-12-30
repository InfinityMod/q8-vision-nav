#!/usr/bin/env python3
import argparse
import ctypes
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import cv2
import numpy as np
import yaml
import board_hold
from board_hold import AXIS_NAMES, PUSHES, SQUARE_M, BoardFinder, BoardHold, BoardWatcher, Calibration, Sighting, Sticks, Tilt, TurnPulses
from explore import Advice, Explorer, Moved, Scenery
from flight_dashboard import FlightDashboard, FlightReadout
from hasakee_driver import HasakeeDrone
from learn_response import main as learn_response


def load_config(path: str) -> dict:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


class DepthWorker:
    """Runs depth inference on the newest frame in its own thread, so the RGB view and controls never wait on it."""

    def __init__(self, drone, model_id: str, use_mps: bool, height: int):
        self.drone, self.model_id, self.use_mps, self.height = drone, model_id, use_mps, height
        self.latest_depth: tuple[float, np.ndarray] | None = None
        self.depth_name = "Depth"
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _load(self):
        try:
            from perception.q8_depth import load_depth

            return load_depth(self.model_id, self.use_mps, self.height, local_files_only=False)
        except Exception as exc:
            print(f"[DEPTH] model unavailable, using luma proxy: {exc}")
            return None

    def _loop(self):
        estimate = self._load()
        while self.running:
            frame = self.drone.get_frame()
            if frame is None:
                time.sleep(0.02)
                continue
            stamp = time.time()
            if estimate is None:
                self.depth_name = "Brightness proxy (depth unavailable)"
                self.latest_depth = stamp, cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                time.sleep(0.03)
                continue
            relative = estimate(frame)
            self.depth_name = "Relative depth" if estimate.metres is None else "Metric depth"
            self.latest_depth = stamp, relative if estimate.metres is None else estimate.metres


# Writes files and starts sounds one after the other. While the Mac swapped, one write to the disk took 2.3 s; it was done
# with the steering locked, so the last push stayed on and flew the drone into the wall.
DISK = ThreadPoolExecutor(1, "disk")


class FlightRecorder:
    """Saves every new video frame and key press. It must never raise or wait: the drone may be in the air."""

    MAX_WAITING = 150  # pictures, 10 s and 100 MB: a disk that hangs longer costs pictures, not memory

    def __init__(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        self.folder, self._writer, self._last, self._waiting = folder, None, None, 0
        self._log = open(os.path.join(folder, "log.csv"), "w", buffering=1)  # noqa: SIM115

    def frame(self, frame):
        if frame is None or frame is self._last:
            return
        self._last = frame
        if self._waiting >= self.MAX_WAITING:
            return
        self._waiting += 1
        DISK.submit(self._save_frame, frame, time.time())

    def _save_frame(self, frame, stamp: float):
        self._waiting -= 1
        if self._writer is None:
            size = (frame.shape[1], frame.shape[0])
            path = os.path.join(self.folder, "video.avi")
            self._writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, size)
        self._save("frame", stamp)
        self._writer.write(frame)

    def key(self, key: int):
        self._write(f"key {key}")

    def command(self, name: str):
        self._write(f"command {name}")

    def note(self, message: str):
        self._write("note " + message.replace(",", ";"))

    def sticks(self, sticks):
        self._write("sticks " + " ".join(f"{v:.3f}" for v in sticks))

    def board(self, seen):
        self._write("board " + " ".join(f"{v:.4f}" for v in seen[1:]), seen.time)

    def fix(self, advice, explorer):
        f = advice.fix if advice is not None else None
        why = advice.why if advice is not None else "none"
        ok = int(f is not None and f.pose_ok)
        tgt = int(f is not None and f.target is not None)
        z = f"{f.position[2]:.2f}" if f is not None else "-"
        tz = f"{f.target_z:.2f}" if (f is not None and f.target_z is not None) else "-"
        clr = f"{f.clearance:.2f}" if (f is not None and f.clearance is not None and math.isfinite(f.clearance)) else "-"
        ahead = f"{advice.ahead:.2f}" if (advice is not None and math.isfinite(advice.ahead)) else "-"
        trim = f"{explorer.drift.throttle:+.3f}" if explorer is not None else "-"
        self._write(f"fix ok={ok} tgt={tgt} z={z} tz={tz} clr={clr} ahead={ahead} trim={trim} why={why}")

    def _write(self, event: str, stamp: float | None = None):
        DISK.submit(self._save, event, stamp or time.time())

    def _save(self, event: str, stamp: float):
        try:
            self._log.write(f"{stamp:.3f},{event}\n")
        except (OSError, ValueError) as exc:
            print(f"[RECORD] log stopped: {exc}")

    def close(self):
        """Waits until everything before it is written, calibration included."""
        DISK.submit(self._close).result()

    def _close(self):
        if self._writer is not None:
            self._writer.release()
        self._log.close()


def window_in_front() -> bool:
    """Whether this app gets the key presses. macOS only; elsewhere it always says yes."""
    if sys.platform != "darwin":
        return True
    objc = ctypes.CDLL("/usr/lib/libobjc.dylib")
    objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]

    def send(result, target, message: bytes):
        call = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        return call(target, objc.sel_registerName(message))

    app = send(ctypes.c_void_p, objc.objc_getClass(b"NSApplication"), b"sharedApplication")
    # keyWindow is missing when the window is minimised, although the app still counts as active
    return send(ctypes.c_bool, app, b"isActive") and bool(send(ctypes.c_void_p, app, b"keyWindow"))


_player, _player_started = None, 0.0
SOUND_STUCK_S = 5.0  # afplay hangs when coreaudiod does, and these sounds last about 2 s


def beep(sound: str = "Sosumi"):
    DISK.submit(_beep, sound)


def _beep(sound: str):
    global _player, _player_started
    if sys.platform == "darwin":
        if _player is not None and _player.poll() is None:
            if time.monotonic() - _player_started < SOUND_STUCK_S:
                return
            _player.kill()  # or one hung player would silence every later warning
        try:
            _player = subprocess.Popen(["afplay", f"/System/Library/Sounds/{sound}.aiff"])
            _player_started = time.monotonic()
        except OSError as exc:
            print(f"[SOUND] {exc}")


STICK_KEYS = {
    "w": (0, 1, 0, 0), "s": (0, -1, 0, 0), "a": (-1, 0, 0, 0), "d": (1, 0, 0, 0),
    "i": (0, 0, 1, 0), "k": (0, 0, -1, 0), "j": (0, 0, 0, -1), "l": (0, 0, 0, 1),
}
TAKEOFF_S = 3.0  # hands off while the drone climbs by itself
ARM_S = 1.2
# Recorded: the Q8 lifts off 1.0 s after T, climbs until about 3.3 s and ignores a landing until then.
LANDINGS, LAND_AGAIN_S = 16, 0.5
HOP_PUSH = -0.7  # as strong as the K key
HOP_LIFT_OFF_S, HOP_PUSH_S = 1.0, 3.0
# --to-board: hands off the throttle during the climb. A push down there ended the drone's own climb and often dropped it
# below the board, sometimes to the floor. Left alone it stops by itself well above the board: search from there down.
CLIMBED_S = 1.75  # from here on the board can be in the picture
SEARCH_FROM_S, SEARCH_S = 3.5, 10.0
SEARCH_STICK, SEARCH_GROWS, SEARCH_MOST = 0.25, 0.10, 0.60  # growing: with a full battery the first 0.15 only stop its climb
TAKEOFF_APPROACH = 0.45  # m/s towards the board, measured in 5 takeoffs; without a stick it does not stop
BACK_STICK, BACK_S = -0.2, 1.2  # at 3.6 m/s2 for a full stick 0.6 s stop it; the rest backs off, it came close to what was there
BACK_STOPS_S = 0.6
BACK_FAR = 0.2  # of Moved.closer: in a test flight the takeoff itself threw it back, the push went on and it hit what was behind
# after T the drone turned or slid 0.2 to 0.3 rad to the left within 5 s, which put the board out of the picture
AIM_KP, AIM_MOST = 0.6, 0.15  # stick per rad
GUESS_FROM_S, GUESS_S = 0.5, 6.0  # without the board for this long, the hold goes by the scenery; then it searches
CUT_OFF_S = 0.7  # as long as the board was seen at the picture's edge this recently, turn and sink towards it
HANDS_OFF_S = 0.7  # after your last flight key the program catches the board again
MAP_LOST_S = 1.0  # X waits at the board when the map has not known the place for longer
GO_TOGGLE_DEBOUNCE_S = 0.7  # a held X repeats after 0.5 s: that must not switch exploring on again
FROZEN_S = 0.3  # the key loop normally comes round every 10 to 30 ms


class LastPlace:
    """Where the board must be now while it is out of view: from the last sighting and how the scenery moved since."""

    def __init__(self):
        self._seen: Sighting | None = None
        self._then: Moved | None = None  # when it was seen
        self._path: deque = deque(maxlen=60)  # the scenery of the last seconds

    def update(self, seen: Sighting | None, moved: Moved | None):
        if seen is not None and (self._seen is None or seen.time > self._seen.time):
            self._seen, self._then = seen, None
        if moved is not None and (not self._path or moved.time > self._path[-1].time):
            self._path.append(moved)
        if self._seen is None or self._then is not None:
            return
        # board and scenery come from two threads and never at the same moment; while blurred, seconds apart
        for a, b in zip(self._path, list(self._path)[1:]):
            if a.time <= self._seen.time <= b.time and b.time - a.time < BoardHold.PULL_S:
                part = (self._seen.time - a.time) / (b.time - a.time)
                self._then = Moved(*(x + part * (y - x) for x, y in zip(a[:4], b[:4])))

    def expired(self, now: float) -> bool:
        """Flown by the scenery for so long that its errors have grown too large."""
        return self._then is not None and now - self._seen.time > GUESS_S

    def guess(self, moved: Moved | None) -> Sighting | None:
        if self._then is None or moved is None or not 0 < moved.time - self._seen.time < GUESS_S:
            return None
        distance = self._seen.distance * math.exp(max(-1.5, min(1.5, self._then.closer - moved.closer)))
        aside = math.atan2(self._seen.right, self._seen.distance) + self._then.right - moved.right
        low = self._seen.below / self._seen.distance + moved.up - self._then.up
        # no turn: a single misread one would lead it around the board
        return Sighting(moved.time, distance, distance * math.tan(max(-1.0, min(1.0, aside))), distance * low, 0.0)


class Pilot:
    """Decides the sticks: your keys first, then the board hold, then the known drift correction.

    With `auto` on (B, or T with --to-board) it catches the board whenever it sees it, learns the drift, then
    measures the sticks, going on from what is already known. A flight key steers for as long as you press it.
    X turns exploring on and off; when off it stays in place by the scenery. B goes back to the board.
    """

    def __init__(self, known: Calibration | None = None, hop_s: float | None = None, to_board: bool = False,
                 recording: str | None = None):
        self.known, self.hop_s, self.to_board = known or Calibration(), hop_s, to_board
        self.recording = recording  # its folder; without one no stick pushes, they are measured from it
        self.hold: BoardHold | None = None
        self.explorer: Explorer | None = None
        self._exploring = False
        self._had_map = False  # in this flight: from then on it does not fly without knowing its height
        self._last_x_t = -math.inf
        self._map_at = -math.inf  # when the map last knew where it is
        self._turns = TurnPulses()
        self._goes_on = False  # exploring stopped only because the window was not in front
        self._steered = ""  # flight keys pressed since the explorer last held the place
        self.auto = False
        self.took_off: float | None = None
        self.maybe_up = False  # also after arming with U and climbing with I
        self._steady = False  # see mapping()
        self.message = ""
        self._hop_from: float | None = None
        self._pushing = False  # hop: down again after the climb
        self._land_from: float | None = None
        self._landings = 0
        self._searching = False  # after T with --to-board, until the board is seen or you steer
        self._search_from = 0.0
        self._drift = self.known.drift  # as far as known in this flight
        self._tilt = Tilt()
        self._aim: float | None = None  # Moved.right that keeps the direction of the takeoff
        self.cut_off: tuple[float, float, float] | None = None  # from BoardFinder
        self._place = LastPlace()
        self._away: BoardHold | None = None  # keeps the distance to the scenery during the search
        self._away_from = 0.0
        self._back_from: Moved | None = None  # where the push backwards after takeoff began
        self._saved = False  # the drift, in this flight
        self._keys, self._keys_until = Sticks(), 0.0

    def dashboard_title(self, now: float, seen: Sighting | None) -> str:
        """Show live control mode and board range. Example: pilot.dashboard_title(now, watcher.latest)."""
        mode = "MANUAL"
        if self.hold is not None:
            mode = "HOLD"
        elif self.explorer is not None:
            mode = "EXPLORE ON" if self._exploring else "EXPLORE PAUSED"
        board = f"board {seen.distance:.2f} m" if seen and 0 <= now - seen.time < 0.5 else "no board"
        return f"LIVE | {mode} | {board}"

    def may_take_off(self, now: float) -> bool:
        """A held-down T must not start the drone again after a hop, nor restart the way to the board."""
        if self.to_board:
            return self.took_off is None  # G, SPACE and the automatic landing clear it
        return self.hop_s is None or self._hop_from is None or now - self._hop_from > self.hop_s + 10.0

    def landing_due(self, now: float) -> bool:
        """True each time a landing has to be sent. The drone ignores it early on, so it is repeated."""
        if self._land_from is None or self._landings >= LANDINGS:
            return False
        if now - self._land_from < self._landings * LAND_AGAIN_S:
            return False
        if self._landings == 0:  # a hold would fly against the landing
            self.end_hold("landing")
            self.auto, self.explorer, self._exploring = False, None, False
        self._landings += 1
        self.took_off = None
        return True

    def _land(self, start: float):
        self._land_from, self._landings, self._searching, self.auto = start, 0, False, False
        self.explorer = None

    def _give_up(self, now: float, why: str = "BOARD NOT FOUND") -> Sticks:
        self.message = why + ", landing"
        beep()
        self._land(now)
        return Sticks()

    def _turn_back(self, moved: Moved | None, now: float) -> float:
        """Yaw stick towards the board at the picture's edge, otherwise back to where the drone pointed at takeoff.

        Where you steered it, or where a hold turned it, is the new direction to keep.
        """
        if now < self._keys_until + HANDS_OFF_S:
            self._aim = self._away = None
            return 0.0
        at_edge = self.cut_off is not None and now - self.cut_off[0] < CUT_OFF_S
        fresh = moved is not None and now - moved.time < CUT_OFF_S
        if fresh and (at_edge or self._aim is None):
            self._aim = moved.right
        if at_edge:
            return AIM_MOST * self.cut_off[1]
        if not fresh:
            return 0.0
        return max(-AIM_MOST, min(AIM_MOST, AIM_KP * (self._aim - moved.right)))

    def _keep_away(self, moved: Moved | None, now: float) -> float:
        """Pitch stick that keeps the distance to what is in front, by its size: uncorrected it flew up to it."""
        if moved is None or now - moved.time > CUT_OFF_S:
            return self._drift.pitch
        if self._away is None:
            self._away_from = moved.closer
        distance = BoardHold.DISTANCE * math.exp(max(-1.0, min(2.0, self._away_from - moved.closer)))
        seen = Sighting(moved.time, distance, 0.0, 0.0, 0.0)
        if self._away is None:
            start, speed = self._back_from, 0.0
            if start is not None and start.closer - moved.closer >= BACK_FAR and moved.time - start.time < BACK_S:  # brake at once
                speed = BoardHold.DISTANCE * (moved.closer - start.closer) / (moved.time - start.time)
            self._away = BoardHold(seen, self.known, speed, self._drift)
        return self._away.sticks(seen, now).pitch

    def _find_board(self, now: float, moved: Moved | None) -> Sticks:
        """After takeoff, until the board has been in view for a moment."""
        age = now - self.took_off
        if age < CLIMBED_S:
            return Sticks()
        steady = self._drift._replace(yaw=self._drift.yaw + self._turn_back(moved, now))
        if age < CLIMBED_S + BACK_S and self._away is None:
            if moved is not None and moved.time > self.took_off + CLIMBED_S:
                self._back_from = self._back_from or moved
            if self._back_from is None or moved is None or self._back_from.closer - moved.closer < BACK_FAR:
                return steady._replace(pitch=BACK_STICK, throttle=0.0)
        since = now - self._search_from
        if since < 0:
            return steady._replace(pitch=self._keep_away(moved, now), throttle=0.0)
        if since > SEARCH_S:
            return self._give_up(now)
        self.message = "looking for the board"
        push = min(SEARCH_MOST, SEARCH_STICK + SEARCH_GROWS * since)
        if self.cut_off is not None and now - self.cut_off[0] < CUT_OFF_S:
            push *= self.cut_off[2]  # up again when it is above the middle
        # slightly backwards: it sees more from there, and an error in the known drift must not take it to the wall
        return steady._replace(pitch=self._keep_away(moved, now) - 0.02, throttle=steady.throttle - push)

    def _catch(self, seen, now: float):
        """Start the hold as soon as the board is in view, also during the climb: the takeoff throws the drone forward."""
        ready = self.took_off is not None and now - self.took_off > CLIMBED_S
        if ready and now > self._keys_until + HANDS_OFF_S and seen is not None and now - seen.time < BoardHold.STALE_S:
            braked = min(1.0, (now - self.took_off - CLIMBED_S) / BACK_STOPS_S)
            self.hold = BoardHold(seen, self.known, TAKEOFF_APPROACH * (1 - braked), self._drift, self._tilt)
            self._aim = self._away = None
            self.message = "CAUGHT the board"
            beep("Glass")

    def _calibrate(self, done_before: int):
        """While holding: save the drift once it is known, then measure how the drone reacts to each stick."""
        done = sum(self.known.pushes.values())
        if done != done_before:
            if self.recording not in self.known.recordings:
                self.known.recordings.append(self.recording)  # now, so that it counts even if the program is killed
            self._store()
        if self.hold.measuring:
            total = sum(often for _, often in PUSHES.values())
            self.message = f"measuring the sticks, {done} of {total} pushes done"
            return
        if self.known.next_axis is None and self.message.startswith("measuring"):
            self.message = "CALIBRATION DONE, still holding. G lands"
            beep("Glass")
        learned = None if self._saved else self.hold.learned()
        if learned is not None:
            self._saved = True
            self._learn_drift(learned)
            beep("Glass")
        # a drift known from an earlier flight is good enough to start pushing
        if self.recording and self.known.next_axis is not None and (self._saved or self.known.drift_known and self.hold.steady):
            self.hold.measuring = True

    def explore(self, moved: Moved | None, now: float):
        """X toggles autonomous exploration ON/OFF (with debounce against macOS key-repeat)."""
        if now - self._last_x_t < GO_TOGGLE_DEBOUNCE_S:
            self._last_x_t = now  # keep refreshing while held so a long press never double-toggles
            return
        if self.explorer is not None and self._exploring:
            self._last_x_t = now
            self.pause()
            return
        climbing = self.took_off is None or now - self.took_off < SEARCH_FROM_S
        if self._land_from is not None or climbing or moved is None or now - moved.time > Explorer.BLIND_S:
            self.message = "X works in the air and with a picture"
            return
        if self.hold is not None and MAP_LOST_S < now - self._map_at < math.inf:
            # In a test flight it left the board without a place in the map, knew no height and landed after 7 s.
            self._last_x_t = now
            self.message = "the map does not know this place yet, still holding. Press X again in a moment"
            return
        self.end_hold("")
        self.auto = self._searching = False
        self._place = LastPlace()
        if self.explorer is None:
            self.explorer, self._steered = Explorer(moved, self.known, self._drift, self._tilt, self._had_map), ""
        self._exploring = True
        self._last_x_t = now

    def pause(self, pressed: float = -math.inf, away: bool = False):
        """Stay here instead of exploring on. pressed: a stop key came then, and an X still held must not start it again.

        away: only until back(), when the window is in front again.
        """
        self._last_x_t = max(self._last_x_t, pressed)
        if self._exploring:
            self._goes_on = away
            self._exploring = False
            self.explorer.stay_here(new_height=False)

    def back(self, now: float):
        """The window gets the keys again: explore on. In a test flight it stayed off, lost its place and landed."""
        if self._goes_on and self.explorer is not None and not self.auto:
            self._exploring = True
            self._last_x_t = now + 2.0  # an X right after the click is meant to start it, not to stop it
        self._goes_on = False

    def _explore(self, moved: Moved | None, now: float, advice: Advice | None) -> Sticks:
        explorer = self.explorer
        # the explorer learns no turn drift, the last hold did
        self._drift, self._had_map = explorer.drift._replace(yaw=self._drift.yaw), explorer.had_map
        if advice is not None:
            explorer.room(advice.ahead, advice.view)
            explorer.localize(advice.fix)
        if explorer.lost(now):
            self._exploring = False
            return self._give_up(now, "NO PICTURE TO FLY BY")
        if not self._steered and explorer.height_lost:
            self._exploring = False
            return self._give_up(now, "HEIGHT UNKNOWN")
        if self._steered:
            explorer.steered(moved, now, self._steered)
            if now < self._keys_until:
                self.message = "you steer"
                return Sticks(*(a + b for a, b in zip(self._keys, self._drift)))
            explorer.stay_here(new_height="i" in self._steered or "k" in self._steered)
            self._steered = ""
        sticks = explorer.sticks(moved, now, advice if self._exploring else None)
        self.message = "holding this place, turn to the board with J or L" if self.auto else explorer.message
        return sticks._replace(yaw=sticks.yaw + self._drift.yaw)

    def flying(self, now: float) -> bool:
        return self.took_off is not None and now - self.took_off > TAKEOFF_S

    def mapping(self) -> bool:
        """From the first hold or exploring of a flight until it lands: carried by hand it would spoil Memor's map."""
        in_control = self._steady or self.hold is not None or self.explorer is not None
        self._steady = self.took_off is not None and in_control
        return self._steady

    def key(self, key: str, seen, now: float, speed: float, throttle_scale: float, hold_s: float):
        """Flight keys always win over the hold."""
        self._goes_on = False
        if key != "b":
            self._place = LastPlace()
        if key in ("t", "u", "i"):
            self.maybe_up = True
        if key == "b":
            if self.took_off is None:
                self.message = "take off first"
            elif not self.auto:
                self.auto, self.message = True, "waiting for the board"
                self._exploring = False  # an explorer holds the place until the board is in view
            return
        if key == "m":
            if self.recording is None:
                self.message = "start with --to-board to measure the sticks"
                return
            self.message = "will measure the sticks again from the start"
            for known in (self.known.pushes, self.known.recordings, self.known.response):
                known.clear()
            self._store()
            return
        if key in STICK_KEYS:
            self.end_hold("")
            self._steered, self._exploring = self._steered + key, False
            if key in "ik":
                self._searching = False
            if self._searching:  # goes on searching where you let go
                self._search_from = max(self._search_from, now + HANDS_OFF_S)
                self.message = "you steer, let go in front of the board"
            elif self.auto:
                self.message = "you steer, let go near the board. It does not land by itself"
            if key == "i":  # climbing means you do not want to land after all
                if self._land_from is not None and self.took_off is None:
                    self.took_off = self._hop_from  # still in the air: B works again and T does not
                    self.message = "landing cancelled, B catches the board"
                self._land_from, self._pushing = None, False
            roll, pitch, throttle, yaw = (speed * v for v in STICK_KEYS[key])
            self._keys, self._keys_until = Sticks(roll, pitch, throttle * throttle_scale, yaw), now + hold_s
        elif key == "t":
            self.end_hold("")
            self.message = ""
            self.took_off, self.explorer, self._exploring, self._had_map = now, None, False, False
            self._hop_from = now
            self._land_from = None if self.hop_s is None else now + self.hop_s
            self._landings, self._pushing = 0, self.hop_s is not None
            self.auto = self._searching = self.to_board
            self._aim = self.cut_off = self._away = self._back_from = None
            self._search_from = now + SEARCH_FROM_S
            self._drift, self._saved = self.known.drift._replace(throttle=0.0), False  # that one depends on the battery
        elif key == "u":  # sticks down and in arms the motors
            self.end_hold("hold off")
            self.took_off, self.auto, self._searching, self.explorer, self._exploring = None, False, False, None, False
            self._keys, self._keys_until = Sticks(-1.0, -1.0, -1.0, 1.0), now + ARM_S
        elif key in ("g", " "):
            self.end_hold("hold off")
            self.took_off, self.maybe_up, self.explorer, self._exploring = None, False, None, False
            self.auto = self._searching = self._pushing = False
            self._keys_until = 0.0
            self._land_from = None
            if key == "g":
                self._land(now)

    def end_hold(self, why: str):
        if self.hold is None:
            return
        hold, self.hold, self.message = self.hold, None, why
        self._drift = hold.drift
        learned = hold.learned()
        if learned is not None:
            self._learn_drift(learned, why + ", ")

    def _learn_drift(self, learned: Sticks, why: str = ""):
        self.known.drift = self._drift = learned
        self.known.drift_known = True
        self.message = f"{why}learned forward {learned.pitch:+.3f} right {learned.roll:+.3f} up {learned.throttle:+.3f} turn {learned.yaw:+.3f}"
        self._store()

    @property
    def hover(self) -> Sticks:
        """The sticks that keep it level and still, as far as known."""
        if self.explorer:
            return self.explorer.drift._replace(yaw=self._drift.yaw)
        return self.hold.drift if self.hold else self._drift

    def _store(self):
        DISK.submit(self._save, deepcopy(self.known), board_hold.CALIBRATION_FILE)

    def _save(self, known: Calibration, path):
        try:
            known.save(path)
        except OSError as exc:
            self.message = f"calibration not saved: {exc}"

    def sticks(self, seen, now: float, moved: Moved | None = None, advice: Advice | None = None) -> Sticks:
        sticks = self._decide(seen, now, moved, advice)
        self._tilt.sent(now, sticks.pitch)
        return self._turns.shape(sticks, now)

    def _decide(self, seen, now: float, moved: Moved | None, advice: Advice | None) -> Sticks:
        if advice is not None and advice.fix is not None and advice.fix.pose_ok:
            self._map_at = advice.fix.stamp
        if seen is not None and seen.time < max(self._keys_until, self.took_off or 0.0):
            seen = None  # from before you steered or took off
        if self.explorer is not None:
            if self.auto:
                self._catch(seen, now)
            if self.hold is None:
                return self._explore(moved, now, advice)
            self.explorer = None
        self._place.update(seen, moved)
        blind = seen is None or now - seen.time > GUESS_FROM_S
        guess = self._place.guess(moved) if blind and self.auto else None
        if self.auto and self.hold is None:
            self._catch(guess or seen, now)
        # caught during the climb and lost again: it climbed past the board, so search downwards
        if self.hold is not None and self._searching and self.hold.last.time > self._search_from:
            self._searching = False
        if self.hold is not None and self._searching and self.hold.lost_young(now):
            self.end_hold("board lost")
        # only downwards: a search upwards could end at the ceiling
        if self.hold is not None and self.auto and self.took_off is not None and (self.hold.lost_below(now) or self._place.expired(now)):
            self.end_hold("board lost")
            self._place = LastPlace()
            self._searching, self._search_from = True, now
        if self.hold is not None:
            done = sum(self.known.pushes.values())
            sticks = self.hold.sticks(guess or seen, now, guessed=guess is not None)
            if not self.hold.stopped:
                self._calibrate(done)
                climbing = self.took_off is not None and now - self.took_off < SEARCH_FROM_S
                return sticks._replace(throttle=0.0) if climbing else sticks
            self.end_hold("")
            return self._give_up(now)
        steady = self._drift if self.flying(now) else Sticks()
        if self._pushing and 0 <= now - self._hop_from - max(self.hop_s, HOP_LIFT_OFF_S) < HOP_PUSH_S:
            steady = Sticks(throttle=HOP_PUSH)
        elif self._searching and self.took_off is not None:
            steady = self._find_board(now, moved)
        if now < self._keys_until:
            return Sticks(*(a + b for a, b in zip(self._keys, self._drift if self.flying(now) else Sticks())))
        return steady


class Guard:
    """Steps in when the key loop hangs, e.g. while a menu or dialog is open: the driver repeats the last stick.

    It holds the place. Neutral sticks let the Q8 climb and drift, and the window hangs up to 1.1 s beside the live map.
    """

    def __init__(self, drone, pilot: Pilot, steer, lock):
        self._drone, self._pilot, self._steer, self._lock = drone, pilot, steer, lock
        self.alive, self.running = time.time(), True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            time.sleep(0.05)
            now = time.time()
            if now - self.alive <= FROZEN_S:
                continue
            if not self._lock.acquire(timeout=FROZEN_S):  # the key loop hangs in the middle of steering
                if self.running:
                    self._drone.set_controls(*self._pilot.hover)
                continue
            try:
                if not self.running:
                    return  # leave() has sent neutral sticks, the last word before the landing
                try:
                    self._steer(now, None)  # no advice: it never explores on while nobody can stop it
                except Exception as exc:  # the drone must still land when told to
                    print(f"[GUARD] {exc!r}")
                    self._drone.set_controls()
                if self._pilot.landing_due(now):
                    print("[CMD] Land (0x02), window frozen")
                    self._drone.land()
            finally:
                self._lock.release()


def learn_sticks(known: Calibration):
    """Fit the stick reactions from all recordings with pushes and keep the reliable ones for the next flight."""
    known.recordings = [r for r in known.recordings if os.path.exists(os.path.join(r, "log.csv"))]
    try:
        result = learn_response(*known.recordings) if known.recordings else {}
    except (OSError, ValueError) as exc:
        print(f"[CALIBRATION] the recordings could not be read, the next start tries again: {exc!r}")
        return
    for axis, name in AXIS_NAMES.items():
        found = result.get(name)
        if found is not None and found["trust"] and found["gain"] > 0:
            known.response[name] = found
        elif name not in known.response and known.pushes.get(axis, 0) >= PUSHES[axis][1]:
            known.pushes[axis] = 0  # all pushes done but not enough to tell: the next flight adds more
    known.save()


def after_freeze(code: int) -> int:
    """Keys pressed while the window was frozen are old: only landing, stopping and quitting still count."""
    keys = [code]
    while len(keys) < 300 and (code := cv2.waitKey(1) & 0xFF) != 0xFF:
        keys.append(code)
    # X or a flight key was meant to stop exploring; p does that and never starts it
    return next((ord(stop) for stop in " gGqQ" if ord(stop) in keys), ord("p") if set(keys) & set(b"xXwasdijklWASDIJKL") else 0xFF)


def quit_landing(number, _frame):
    """The terminal was closed or the program told to end: go through leave() like Q does."""
    if number == signal.SIGHUP:  # printing to a closed terminal would fail and stop the landing
        nowhere = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nowhere, 1)
        os.dup2(nowhere, 2)
    sys.exit(0)


def leave(drone, pilot: Pilot):
    """Neutral sticks, and landings if the drone may be flying: after this it hears nothing more from here."""
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, signal.SIG_IGN)  # a second Ctrl-C must not cut the landings short
    drone.set_controls()
    if pilot.maybe_up or pilot._land_from is not None:
        print("[CMD] Land (0x02) before quitting")
        until = max(time.time() + 1.2, (pilot._hop_from or 0.0) + 4.5)  # ignored until about 3.3 s after T
        while time.time() < until:
            drone.trigger_action(0x02, duration=0.3)
            time.sleep(LAND_AGAIN_S)
    time.sleep(0.1)
    pilot.end_hold("quit")  # keeps what it learned


def main():
    default_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    parser = argparse.ArgumentParser(description="HASAKEE Q8 macOS Teleop & FPV Viewer")
    parser.add_argument("--config", default=default_cfg, help="Path to config.yaml")
    parser.add_argument("--ip", default=None, help="Override drone IP address")
    parser.add_argument("--speed", type=float, default=None, help="Override stick deflection [0.1 - 1.0]")
    parser.add_argument("--no-video", action="store_true", help="Disable video decoding (control only)")
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="Disable local depth inference. Explore uses ROS depth in the dashboard.",
    )
    parser.add_argument("--record", metavar="FOLDER", help="Save video and key presses, show the last command")
    parser.add_argument("--board-mm", type=float, default=170.0, help="Width across the checkerboard's 10 squares")
    parser.add_argument("--hop", type=float, metavar="SECONDS", help="Push the drone down and land it this long after T; it lifts off after 1 s")
    parser.add_argument("--to-board", action="store_true", help="After T, catch the checkerboard, hold in front of it and calibrate")
    parser.add_argument("--explore", action="store_true", help="With --to-board, and X turns exploring on and off: it flies on while the way ahead is clear. ./launch_mac.sh explore also starts the ROS part")
    parser.add_argument("--depth-timeout", type=float, default=None, help="Override explore.depth_timeout_s (seconds)")
    parser.add_argument("--debug-ctrl", action="store_true", help="Print every 25 Hz control packet")
    args = parser.parse_args()
    args.to_board |= args.explore
    if args.hop is not None and args.to_board:
        parser.error("--hop and --to-board do not go together")
    if args.explore and args.board_mm / 10_000 != SQUARE_M:
        parser.error(f"--explore needs the board at its full size: {SQUARE_M * 10_000:.0f} mm across 10 squares, the room map measures by it")
    if args.to_board and args.record is None:  # the stick measurement is read from the recording
        args.record = os.path.join(os.path.dirname(default_cfg), "runs", "hover", time.strftime("%Y%m%d-%H%M%S"))
    if args.hop is not None and not 0.1 <= args.hop <= 10:
        parser.error("--hop must be 0.1 to 10 seconds")

    cfg = load_config(args.config)
    d_cfg = cfg.get("drone", {})
    t_cfg = cfg.get("teleop", {})

    ip = args.ip if args.ip is not None else d_cfg.get("ip", "192.168.1.1")
    rtsp_port = int(d_cfg.get("rtsp_port", 7070))
    client_rtp_port = int(d_cfg.get("client_rtp_port", 27448))
    enable_video = False if args.no_video else bool(d_cfg.get("enable_video", True))
    debug_ctrl = True if args.debug_ctrl else bool(d_cfg.get("debug_ctrl", False))
    trim = d_cfg.get("trim", [0, 0, 0])

    speed = float(args.speed if args.speed is not None else t_cfg.get("speed", 0.7))
    throttle_scale = float(t_cfg.get("throttle_scale", 1.0))
    stick_hold_sec = float(t_cfg.get("stick_hold_sec", 0.25))

    drone = HasakeeDrone(
        ip=ip,
        rtsp_port=rtsp_port,
        client_rtp_port=client_rtp_port,
        enable_video=enable_video,
        debug_ctrl=debug_ctrl,
        trim=trim,
    )
    try:
        known = Calibration.load()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"[CALIBRATION] ignoring the saved file: {exc!r}")
        known = Calibration()
    if any(known.pushes.get(axis, 0) >= often and AXIS_NAMES[axis] not in known.response for axis, (_, often) in PUSHES.items()):
        learn_sticks(known)  # the last flight was cut off before this
    pilot = Pilot(known, args.hop, args.to_board, os.path.abspath(args.record) if args.record else None)
    finder = BoardFinder(args.board_mm / 10_000, float(d_cfg.get("camera_hfov_deg", 39.0)))
    if args.explore:
        from explore_relay import ExploreConfig
        from ros_link import RosLink  # only here: flying by hand needs no ROS
    recorder = FlightRecorder(args.record) if args.record else None
    try:
        drone.start()
    except OSError as exc:
        sys.exit(f"No connection to the drone at {ip}: {exc}. Switch it on and join its Wi-Fi first")
    except RuntimeError as exc:
        sys.exit(str(exc))
    watcher = BoardWatcher(drone, finder)
    scenery = link = None
    depth_timeout_s = 0.5
    if args.to_board:
        tracker = Scenery(float(d_cfg.get("camera_hfov_deg", 39.0)))
        scenery = BoardWatcher(drone, tracker)
    if args.explore:
        explore_opts = dict(cfg.get("explore") or {})
        if args.depth_timeout is not None:
            explore_opts["depth_timeout_s"] = args.depth_timeout
        explore_config = ExploreConfig(**explore_opts)
        link = RosLink(drone, explore_config, tracker.measured)
        depth_timeout_s = explore_config.depth_timeout_s
    lock, sent, known_advice = threading.Lock(), Sticks(), None

    def steer(now: float, advice: Advice | None):
        nonlocal sent, known_advice
        if advice is not None:
            known_advice = advice
        elif known_advice is not None:  # a turn away from a wall goes on, but it does not fly on
            advice = known_advice._replace(why="the window hangs", fix=link.advice().fix)
        sticks = pilot.sticks(watcher.latest, now, scenery.latest if scenery is not None else None, advice)
        drone.set_controls(*sticks)  # every time, also when they are the same
        if recorder is not None and sticks != sent:
            recorder.sticks(sticks)
        sent = sticks

    guard = Guard(drone, pilot, steer, lock)
    dd_cfg = cfg.get("depth", {})
    depth = None
    if link is None and enable_video and not args.no_depth and dd_cfg.get("enabled", True):
        depth = DepthWorker(drone, dd_cfg.get("depth_model_id", "depth-anything/Depth-Anything-V2-Small-hf"),
                            bool(dd_cfg.get("use_mps", True)), int(dd_cfg.get("depth_input_height", 252)))

    dashboard = FlightDashboard(live=True, depth_timeout_s=depth_timeout_s)
    depth_source = link or depth
    depth_name = None
    if link is not None:
        depth_name = "MoGe-2 metric depth" if dd_cfg.get("depth_model_id") == "moge-2-vitb" else "Metric depth"
    window = "HASAKEE Q8 FPV"

    print("Click the HASAKEE Q8 FPV window, then use:")
    print("  W/S: Pitch | A/D: Roll | I/K: Throttle | J/L: Yaw")
    print("  U: Arm (down-and-in) | T: Takeoff | G: Land | SPACE: E-Stop")
    print("  C: Calibrate (0x80) | H: Light toggle candidate (0x40)")
    print("  B: Catch the board whenever it is in view | M: Measure the sticks again from the start")
    if link is not None:
        print("  X: Toggle explore ON/OFF (any flight key stops it) | B: Back to the board")
    print("  + / -: Adjust speed | Q: Quit")
    if known.drift_known:
        done, total = sum(known.pushes.values()), sum(often for _, often in PUSHES.values())
        print(f"[CALIBRATION] going on from last time: drift forward {known.drift.pitch:+.3f} right {known.drift.roll:+.3f} turn {known.drift.yaw:+.3f}, "
              f"{done} of {total} stick pushes done, reactions known: {', '.join(known.response) or 'none'}")

    signal.signal(signal.SIGTSTP, signal.SIG_IGN)  # Ctrl-Z would leave the drone in the air without a pilot
    signal.signal(signal.SIGTERM, quit_landing)
    signal.signal(signal.SIGHUP, quit_landing)
    told, shown_command = "", "click here, then press - to check the keys"
    logged, next_beep, last_fix_log, map_told = None, 0.0, 0.0, False

    try:
        if depth_source is not None:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1280, 390)
        while True:
            now, seen, in_front = time.time(), watcher.latest, window_in_front()
            advice = link.advice() if link is not None else None
            if link is not None:
                link.mapping = pilot.mapping()
            frozen, guard.alive = now - guard.alive > FROZEN_S, now
            if link is not None and link.map_stopped and not map_told:
                map_told = True
                print("[MAP] stopped, see runs/explore.log")
                beep()
            if not in_front and now > next_beep and pilot.maybe_up:
                beep()  # the hold goes on: letting go would send the drone into the wall
                next_beep = now + 1.5
            if not in_front and pilot._exploring:
                with lock:  # X stays on by itself, but without the keyboard nobody could stop it
                    pilot.pause(away=True)
            elif in_front and pilot._goes_on:
                with lock:
                    pilot.back(now)
            # The decoder replaces this array. Keep its identity for the recorder and the per-frame lock rate.
            frame = drone.latest_frame
            if recorder is not None:
                recorder.frame(frame)
                if seen is not None and seen is not logged:
                    recorder.board(seen)
                    logged = seen
                if pilot.explorer is not None and now - last_fix_log >= 1.0:
                    recorder.fix(advice, pilot.explorer)
                    last_fix_log = now
            title = pilot.dashboard_title(now, seen) if frame is not None else f"LIVE | Connected to {ip}"
            view = FlightReadout(now, title, advice, pilot.explorer, sent, pilot.message, shown_command, in_front,
                                 link is not None and link.map_stopped)
            sample = depth_source.latest_depth if depth_source is not None else None
            name = depth.depth_name if depth is not None else depth_name
            cv2.imshow(window, dashboard.render(frame, sample, view, depth_name=name))

            code = cv2.waitKey(10) & 0xFF
            if frozen:
                code = after_freeze(code)
            key = "" if code == 0xFF else chr(code).lower()  # Caps Lock must not disable landing
            now = time.time()
            if key == "t" and not pilot.may_take_off(now):
                key, shown_command = "", "T ignored, press G or SPACE first"
            if key == "c" and pilot.maybe_up:  # next to X; what it does in the air is unknown
                key, shown_command = "", "C ignored, press G first"
            if key:
                shown_command = {"t": "TAKEOFF sent", "g": "LAND sent", " ": "EMERGENCY STOP sent"}.get(
                    key, f"key {key!r} received"
                )
                if recorder is not None:
                    recorder.key(ord(key))

            if key == "q":
                break
            elif key == "+" or key == "=":
                speed = min(1.0, round(speed + 0.1, 1))
                print(f"[SPEED] {speed:.1f}")
            elif key == "-":
                speed = max(0.1, round(speed - 0.1, 1))
                print(f"[SPEED] {speed:.1f}")
            elif key == "u":
                print("[CMD] Manual motor arming (down-and-in)")
            elif key == "t":
                print("[CMD] Takeoff (0x01)")
                drone.takeoff()
            elif key == "g":
                print("[CMD] Land (0x02)")
            elif key == " ":
                print("[CMD] Emergency Stop (0x04)")
                drone.emergency_stop()
            elif key == "c":
                print("[CMD] Gyro Calibration (0x80)")
                drone.calibrate()
            elif key == "h":
                print("[CMD] Light toggle candidate (0x40)")
                drone.toggle_lights()

            with lock:
                if key == "x" and link is not None:
                    pilot.explore(scenery.latest, now)
                elif key == "p":
                    pilot.pause(now)
                elif key:
                    pilot.key(key, watcher.latest, now, speed, throttle_scale, stick_hold_sec)
                pilot.cut_off = finder.cut_off
                if pilot.explorer is None and scenery is not None:
                    tracker.forget()
                steer(now, advice)
                if pilot.landing_due(now):
                    drone.trigger_action(0x02, duration=0.3)  # short, so that every repeat is a new command
                    shown_command = "LAND sent"
                    if recorder is not None:
                        recorder.command("land")
                if recorder is not None and pilot.message != told:
                    told = pilot.message
                    recorder.note(told)

    finally:
        if depth is not None:
            depth.running = False
        watcher.running = False
        with lock:
            guard.running = False
        if scenery is not None:
            scenery.running = False
        try:
            leave(drone, pilot)
        finally:
            drone.stop()
        if recorder is not None:
            recorder.close()
            if pilot.recording in known.recordings:
                learn_sticks(known)
        cv2.destroyAllWindows()
        if link is not None and not link.close():
            print("[ROS] did not close, leaving anyway")
            os._exit(0)  # everything is saved


if __name__ == "__main__":
    main()

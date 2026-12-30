"""Which parts of a recording go into the room map. Runs in Memor's own Python, where the worker lives."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "localization/third_party/memor/env/bin/python"


class FakeExplore:
    """Run the real launcher's exit hook in an empty directory without ROS or a drone."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        shutil.copy(ROOT / "launch_mac.sh", folder)
        for program in ("ros2", "pkill", "python3"):
            (folder / program).symlink_to("/usr/bin/true")
        (folder / "top").symlink_to("/usr/bin/true")  # how busy this Mac is does not matter here
        worker = folder / PYTHON.relative_to(ROOT)
        worker.parent.mkdir(parents=True)
        worker.symlink_to(sys.executable)
        # A conflicting package on the ROS path must not shadow the worker's own Python packages.
        (folder / "ros").mkdir()
        (folder / "ros/json.py").write_text(
            "raise ImportError('incompatible ROS package')\n"
        )
        (folder / "localization/memor_worker.py").write_text(
            "import json, pathlib\nprint(json.dumps(pathlib.Path('runs/room/waiting.txt').read_text().splitlines()))\n"
        )
        (folder / "flight").mkdir()
        (folder / "flight/log.csv").write_text("0.0,frame\n")

    def finish(self) -> str:
        """Return the queued flights read by the child. Example: FakeExplore(tmp_path).finish()."""
        env = dict(
            os.environ,
            PATH=f"{self.folder}:/usr/bin:/bin",
            PYTHONPATH=str(self.folder / "ros"),
        )
        subprocess.run(
            ["/bin/bash", "launch_mac.sh", "explore", "--record", "flight"],
            cwd=self.folder,
            env=env,
            check=True,
            timeout=5,
        )
        log = self.folder / "runs/room/worker.log"
        until = time.monotonic() + 3
        while time.monotonic() < until and (not log.exists() or not log.stat().st_size):
            time.sleep(0.01)
        return log.read_text().strip()


def test_mapping_after_explore_uses_the_workers_python_packages(tmp_path: Path) -> None:
    launch = FakeExplore(tmp_path)
    queued = launch.finish()
    assert queued == '["flight"]'


CHECK = """
import numpy as np
from types import SimpleNamespace
from localization.memor_worker import flown, from_the_air, spread, why_wrong
from localization.room_map import RoomMap

log = [(1, "note CAUGHT"), (5, "key 116"), (9, "command land"),            # carried by hand, then a hop without the board
       (20, "key 116"), (23, "note CAUGHT at 2 m"), (40, "note exploring"), (45, "note exploring again"), (60, "command land"),
       (61, "key 113"), (70, "key 116"), (72, "note CAUGHT"), (80, "key 103")]
assert flown(log) == [(23, 40, 60), (72, 80, 80)], flown(log)
assert flown(log[4:7] + [(50, "frame")]) == []
assert flown(log[3:7] + [(50, "frame")]) == [(23, 40, 50)]  # Ctrl-C

places = np.tile(np.eye(4), (5, 1, 1))
places[:, 0, 3] = [0, 0.01, 0.02, 3, 1.5]
assert sorted(spread(places, 3)) == [0, 3, 4]
assert sorted(spread(places, 9)) == [0, 1, 2, 3, 4]

places[:, 2, 3] = [1.0, 0.18, 0.9, 0.35, 0.6]  # two from the floor
room = RoomMap(np.arange(5), np.ones((5, 2, 2)) * np.arange(5)[:, None, None], places)
room.sizes = np.array([1.0])
kept = from_the_air(room)
assert kept.pictures.tolist() == [0, 2, 4] and kept.depths[:, 0, 0].tolist() == [0, 2, 4] and kept.places[:, 2, 3].tolist() == [1.0, 0.9, 0.6]

assert "size" in why_wrong(SimpleNamespace(sizes=np.array([1.0, 1.0, 1.3, 1.3])), None)
def looking(down, graph=(1,)):
    places = np.tile(np.eye(4), (5, 1, 1))
    places[:, 2, 2] = -np.sin(np.radians(down))
    return SimpleNamespace(sizes=np.array([1.0, 1.02]), places=places, _graph=lambda: (graph,))
assert "space" in why_wrong(looking(15, ()), None)
assert why_wrong(looking(15), None) is None
assert "tilted" in why_wrong(looking(8.6), None)
assert "no pictures" in why_wrong(SimpleNamespace(sizes=np.array([1.0]), places=np.empty((0, 4, 4))), None)

low_places = np.tile(np.eye(4), (2, 1, 1))
low_places[:, 2, 3] = [0.1, 0.2]
low_room = RoomMap(np.zeros((2, 4, 4, 3), np.uint8), np.ones((2, 2, 2), np.float32), low_places)
low_room.sizes = np.array([1.0])
try:
    from_the_air(low_room)
    raise AssertionError("from_the_air must reject a room with no views above LOW")
except ValueError:
    pass

blank_places = np.tile(np.eye(4), (2, 1, 1))
blank_places[:, 2, 2] = -np.sin(np.radians(15))
blank_room = RoomMap(np.zeros((2, 10, 10, 3), np.uint8), np.ones((2, 2, 2), np.float32), blank_places)
blank_room.sizes = np.array([1.0, 1.02])
assert "board" in why_wrong(blank_room, blank_room)
"""


@pytest.mark.skipif(not PYTHON.exists(), reason="localization/install_memor.sh has not been run")
def test_only_flights_that_saw_the_board_and_only_good_maps_count() -> None:
    done = subprocess.run([PYTHON, "-c", CHECK], cwd=ROOT, env={"PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(not PYTHON.exists(), reason="localization/install_memor.sh has not been run")
def test_a_recording_without_a_flight_does_not_hold_up_the_next(tmp_path) -> None:
    (tmp_path / "waiting.txt").write_text("runs/hover/gone\n")
    (tmp_path / "carried").mkdir()
    (tmp_path / "carried/log.csv").write_text("1.0,frame\n2.0,note CAUGHT\n")
    command = [PYTHON, "localization/memor_worker.py", tmp_path / "carried", "--rooms", tmp_path]
    done = subprocess.run(command, cwd=ROOT, env={"PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
    assert (tmp_path / "waiting.txt").exists(), done.stderr
    if "No Memor weights" in done.stderr:
        pytest.skip("the Memor weights have not been downloaded")
    assert (tmp_path / "waiting.txt").read_text() == ""
    assert "gone: not used" in done.stdout and "carried: not used" in done.stdout
    assert not list(tmp_path.glob("room_*"))


@pytest.mark.skipif(not PYTHON.exists(), reason="localization/install_memor.sh has not been run")
def test_holding_slots_prefer_readable_checkerboard_frames(tmp_path: Path) -> None:
    script = f"""
from pathlib import Path
import cv2, numpy as np
from localization.memor_worker import flight_pictures, SQUARE_M
from localization.room_map import board_place

run = Path({str(tmp_path)!r})
# Build a crisp 10x7 checkerboard frame (board_place succeeds) and a sharper random-noise frame (board_place fails).
board = np.full((360, 640, 3), 240, np.uint8)
for r in range(7):
    for c in range(10):
        if (r + c) % 2 == 0:
            board[60 + r * 32 : 92 + r * 32, 160 + c * 32 : 192 + c * 32] = 15
assert board_place(board, SQUARE_M) is not None

rng = np.random.default_rng(7)
noisy = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
assert board_place(noisy, SQUARE_M) is None

writer = cv2.VideoWriter(str(run / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
lines = ["10.0,key 116", "11.0,note CAUGHT the board"]
for i in range(10):
    t = 11.2 + i * 0.6
    writer.write(board if i % 2 == 0 else noisy)
    lines.append(f"{{t:.2f}},frame")
lines.append("17.0,command land")
writer.release()
(run / "log.csv").write_text("\\n".join(lines) + "\\n")

picked = flight_pictures(run)
assert len(picked) == 5
assert all(board_place(pic, SQUARE_M) is not None for pic in picked)
"""
    done = subprocess.run(
        [PYTHON, "-c", script],
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr

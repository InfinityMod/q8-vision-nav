import threading
import time

import cv2
import numpy as np

from mac_teleop import DISK, FlightRecorder


def test_recorder_saves_each_new_frame_once_and_every_key(tmp_path) -> None:
    recorder = FlightRecorder(str(tmp_path / "flight"))
    frames = [np.full((36, 64, 3), 80 * i, np.uint8) for i in range(3)]
    for frame in (None, frames[0], frames[0], frames[1], frames[2]):  # the UI loop outruns the video
        recorder.frame(frame)
    recorder.key(ord("t"))
    recorder.close()

    events = [line.split(",")[1] for line in (tmp_path / "flight/log.csv").read_text().splitlines()]
    assert events == ["frame", "frame", "frame", "key 116"]
    assert int(cv2.VideoCapture(str(tmp_path / "flight/video.avi")).get(cv2.CAP_PROP_FRAME_COUNT)) == 3


def test_a_dead_log_does_not_interrupt_the_flight(tmp_path) -> None:
    recorder = FlightRecorder(str(tmp_path))
    recorder._log.close()  # stands in for a full or removed disk
    recorder.key(ord("g"))
    recorder.frame(np.zeros((36, 64, 3), np.uint8))


def test_a_disk_that_hangs_holds_nothing_up_and_the_times_stay_right(tmp_path) -> None:
    recorder, free = FlightRecorder(str(tmp_path)), threading.Event()
    DISK.submit(free.wait, 10)
    start = time.time()
    for i in range(200):
        recorder.frame(np.full((36, 64, 3), i, np.uint8))
        recorder.sticks((0.1, 0.0, 0.0, 0.0))
    told = time.time()
    assert told - start < 0.5
    time.sleep(0.6)
    free.set()
    recorder.close()
    lines = [line.split(",") for line in (tmp_path / "log.csv").read_text().splitlines()]
    assert all(float(stamp) <= told + 0.01 for stamp, _ in lines)
    pictures = sum(event == "frame" for _, event in lines)
    assert pictures == recorder.MAX_WAITING == cv2.VideoCapture(str(tmp_path / "video.avi")).get(cv2.CAP_PROP_FRAME_COUNT)
    assert len(lines) == pictures + 200

"""Measure the Q8 camera's horizontal field of view with localization/checkerboard.pdf.

    python localization/calibrate_camera.py             # film with the drone held in the hand
    python localization/calibrate_camera.py clip.avi    # redo the measurement from a recording

The drone only streams video here: no control packets are sent, so it cannot arm or fly.
Print size does not matter, and a curled sheet is fine as long as it keeps its shape while filming.
Tilt the camera against it by 20 deg or more in different directions.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRID = (9, 6)  # inner corners of the 10 x 7 board
VIEWS = 30


def find_corners(bgr: np.ndarray) -> np.ndarray | None:
    # not findChessboardCornersSB: it rejected every frame of a pale, streaky laser print
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, GRID, flags=flags)
    if not found:
        return None
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.001)
    return cv2.cornerSubPix(gray, corners, (6, 6), (-1, -1), stop).reshape(-1, 2)


class ViewPicker:
    """Keeps sharp, clearly different views: motion blur and repeats both bias the result."""

    def __init__(self) -> None:
        self.views: list[np.ndarray] = []
        self._previous: np.ndarray | None = None

    def offer(self, corners: np.ndarray | None) -> None:
        previous, self._previous = self._previous, corners
        if corners is None or previous is None:
            return

        def moved(other: np.ndarray) -> float:
            return float(np.linalg.norm(corners - other, axis=1).mean())

        if moved(previous) < 2.0 and all(moved(view) > 20.0 for view in self.views):
            self.views.append(corners)


def horizontal_fov(views: list[np.ndarray], size: tuple[int, int]) -> tuple[float, float, float, np.ndarray]:
    """Field of view (deg), reprojection error (px), median board tilt (deg), distortion."""
    board = np.zeros((GRID[0] * GRID[1], 3), np.float32)
    board[:, :2] = np.mgrid[: GRID[0], : GRID[1]].T.reshape(-1, 2)
    # also solves for the sheet's real shape: a 2.5 mm bow taken as flat costs about 2 deg
    error, camera, distortion, turns, *_ = cv2.calibrateCameraRO(
        [board] * len(views),
        [view.astype(np.float32) for view in views],
        size,
        GRID[0] - 1,
        None,
        None,
        flags=cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3,
    )
    fov = float(np.degrees(2 * np.arctan(size[0] / 2 / camera[0, 0])))
    facing = [abs(cv2.Rodrigues(turn)[0][2, 2]) for turn in turns]
    tilt = float(np.degrees(np.arccos(np.clip(np.median(facing), 0, 1))))
    return fov, float(error), tilt, distortion.ravel()


def measure(views: list[np.ndarray], size: tuple[int, int]) -> float:
    """The field of view, or SystemExit with what to film differently."""
    if len(views) < 12:
        raise SystemExit(f"Only {len(views)} usable views, need 12: hold still longer in each position.")
    fov, error, tilt, distortion = horizontal_fov(views, size)
    halves = [horizontal_fov(views[start::2], size)[0] for start in (0, 1)]
    print(f"{len(views)} views, reprojection error {error:.2f} px, median tilt {tilt:.0f} deg, distortion k1 k2 {distortion[:2].round(3)}")
    print(f"horizontal field of view {fov:.1f} deg (separate halves: {halves[0]:.1f}, {halves[1]:.1f})")
    if error > 0.5:
        raise SystemExit("Not reliable: the corners do not fit one rigid board. Fix the sheet in place and hold still.")
    if not 20 < fov < 150 or tilt < 12 or abs(halves[0] - halves[1]) > 0.03 * fov:
        raise SystemExit("Not reliable: too little tilt. Tilt the camera more against the board.")
    return fov


def film(output: Path, seconds: float) -> tuple[ViewPicker, tuple[int, int]]:
    sys.path.insert(0, str(ROOT))
    import yaml
    from hasakee_driver import HasakeeDrone

    config = yaml.safe_load((ROOT / "config.yaml").read_text())["drone"]

    def connect() -> HasakeeDrone:
        while True:
            drone = HasakeeDrone(config["ip"], config["rtsp_port"], config["client_rtp_port"])
            drone._control_loop = lambda: None  # video only
            try:
                drone.start()
                return drone
            except (OSError, RuntimeError) as exc:
                drone.stop()
                if time.monotonic() > deadline:
                    raise SystemExit(f"The drone does not answer: {exc}") from exc
                print("drone does not answer, trying again", flush=True)
                time.sleep(1.0)

    picker, writer, last, size = ViewPicker(), None, None, None
    output.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + seconds
    drone = connect()
    try:
        arrived = time.monotonic()
        while time.monotonic() < deadline and len(picker.views) < VIEWS:
            frame = drone.latest_frame
            if frame is None or frame is last:
                if time.monotonic() - arrived > 4.0:
                    # without control packets the drone ends the video after ~22 s
                    print("video stopped, reconnecting", flush=True)
                    drone.stop()
                    drone, arrived = connect(), time.monotonic()
                cv2.waitKey(5)  # keeps the preview window responsive
                continue
            last, arrived = frame, time.monotonic()
            if writer is None:
                size = (frame.shape[1], frame.shape[0])
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"MJPG"), 15, size)
            writer.write(frame)
            corners = find_corners(frame)
            picker.offer(corners)
            shown = frame.copy()
            for view in picker.views:  # covered area, so the gaps are visible
                cv2.polylines(shown, [cv2.convexHull(view.astype(np.int32))], True, (0, 160, 255), 1)
            if corners is not None:
                cv2.drawChessboardCorners(shown, GRID, corners.reshape(-1, 1, 2), True)
            hint = "hold still, then tilt or move" if corners is not None else "whole board not visible"
            cv2.putText(shown, f"{len(picker.views)}/{VIEWS}  {hint}", (10, 25), 0, 0.7, (0, 255, 0), 2)
            cv2.imshow("Camera calibration", cv2.resize(shown, None, fx=2, fy=2))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        drone.stop()
        cv2.destroyAllWindows()
        if writer is not None:
            writer.release()
    if size is None:
        raise SystemExit("No video arrived from the drone.")
    print(f"recorded {output}")
    return picker, size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("video", nargs="?", help="use this recording instead of the drone")
    parser.add_argument("--seconds", type=float, default=90.0, help="longest time to film")
    args = parser.parse_args()
    if args.video:
        capture, picker = cv2.VideoCapture(args.video), ViewPicker()
        while (read := capture.read())[0]:
            frame = read[1]
            picker.offer(find_corners(frame))
            size = (frame.shape[1], frame.shape[0])
        if picker._previous is None and not picker.views:
            raise SystemExit("The board was not found in this recording.")
    else:
        output = ROOT / "runs" / "calibration" / f"{time.strftime('%Y%m%d-%H%M%S')}.avi"
        picker, size = film(output, args.seconds)
    measure(picker.views, size)


if __name__ == "__main__":
    main()

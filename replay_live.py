#!/usr/bin/env python3
"""Replay a recorded Q8 flight live through the real ROS 2 stack (MoGe-2, room_map_ros, RViz2).

Shows a side-by-side FPV + live MoGe-2 depth + Explorer HUD window alongside RViz2 so you can inspect
3D pose locks, zero-offset live MoGe-2 walls, Dijkstra routes, and controller decisions without flying.

Keys in the HUD window:
  SPACE : pause / resume
  [ / ] : seek -10 s / +10 s
  R     : restart current recording
  Q/ESC : quit cleanly (stops ROS stack & RViz2)
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from board_hold import Calibration, Sticks
from explore import Explorer, Moved, Scenery
from explore_relay import ExploreConfig
from flight_dashboard import FlightDashboard, FlightReadout
from ros_link import RosLink

ROOT = Path(__file__).resolve().parent


class ReplayDrone:
    """Minimal frame source compatible with RosLink."""

    def __init__(self) -> None:
        self.latest_frame: np.ndarray | None = None


def load_frame_times(run_dir: Path) -> list[float]:
    log_path = run_dir / "log.csv"
    if not log_path.exists():
        return []
    rows = [line.rstrip("\n").split(",", 1) for line in log_path.read_text().splitlines() if "," in line]
    if not rows:
        return []
    t0 = float(rows[0][0])
    return [float(a) - t0 for a, ev in rows if ev == "frame"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording",
        help="Recording directory containing video.avi and log.csv",
    )
    parser.add_argument("--room", default="", help="Stored room .npz (defaults to newest in runs/room)")
    parser.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    parser.add_argument("--no-stack", action="store_true", help="Do not launch ROS stack / RViz2 (attach to existing)")
    args = parser.parse_args()
    rec_dir = Path(args.recording)
    if not (rec_dir / "video.avi").is_file():
        parser.error(f"no video.avi in {rec_dir}")

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text()) or {}
    hfov_deg = float((cfg.get("drone") or {}).get("camera_hfov_deg", 39.0))
    room_path = args.room
    if not room_path:
        rooms = sorted((ROOT / "runs/room").glob("room_*.npz"))
        if not rooms:
            raise SystemExit("No stored room found in runs/room/")
        room_path = str(rooms[-1])

    stack_proc = None
    if not args.no_stack:
        env = dict(os.environ)
        env["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
        env["CYCLONEDDS_URI"] = f"file://{ROOT / 'cyclonedds_local.xml'}"
        log_file = open(ROOT / "runs/replay_stack.log", "w")
        stack_proc = subprocess.Popen(
            [
                "ros2",
                "launch",
                str(ROOT / "launch/hasakee_stack.launch.py"),
                f"config:={ROOT / 'config.yaml'}",
                f"stored_room:={room_path}",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        print(f"[REPLAY] Launched ROS stack + RViz2 (room={Path(room_path).name})", flush=True)
        # Wait briefly for room_map + MoGe-2 + RViz2 to initialize
        deadline = time.monotonic() + 18.0
        while time.monotonic() < deadline:
            txt = (ROOT / "runs/replay_stack.log").read_text(errors="ignore")
            if "Stored room ready" in txt and "Depth device:" in txt:
                break
            time.sleep(0.3)
        print("[REPLAY] Stack ready — opening live replay HUD window.", flush=True)

    drone = ReplayDrone()
    scenery = Scenery(hfov_deg)

    def on_depth(stamp_s: float, metres: np.ndarray) -> None:
        scenery.measured(stamp_s, metres)

    explore_opts = dict(cfg.get("explore") or {})
    explore_config = ExploreConfig(**explore_opts)
    link = RosLink(drone, explore_config, on_depth)
    link.mapping = True

    try:
        known = Calibration.load()
    except Exception:
        known = Calibration()

    win = "HASAKEE Q8 Live Replay (FPV + MoGe-2 Depth + Explorer HUD)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 390)

    def open_recording(
        path: Path, start_s: float
    ) -> tuple[cv2.VideoCapture, list[float], int, Scenery, FlightDashboard]:
        cap = cv2.VideoCapture(str(path / "video.avi"))
        fts = load_frame_times(path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if len(fts) < total_frames:
            fts = [i / 15.0 for i in range(total_frames)]
        idx = int(np.searchsorted(fts, start_s))
        idx = max(0, min(idx, max(0, len(fts) - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        sc = Scenery(hfov_deg)
        return cap, fts, idx, sc, FlightDashboard(live=False, depth_timeout_s=explore_config.depth_timeout_s)

    cap, frame_ts, fidx, scenery, dashboard = open_recording(rec_dir, args.start)
    explorer: Explorer | None = None
    paused = False
    last_wall = time.monotonic()

    try:
        while True:
            if not paused or explorer is None:
                ok, bgr = cap.read()
                if not ok:
                    # Loop cleanly from start_s
                    cap.release()
                    cap, frame_ts, fidx, scenery, dashboard = open_recording(rec_dir, 0.0)
                    explorer = None
                    continue
                t_vid = frame_ts[fidx] if fidx < len(frame_ts) else fidx / 15.0
                dt_vid = (
                    (frame_ts[fidx] - frame_ts[fidx - 1])
                    if 0 < fidx < len(frame_ts)
                    else 1.0 / 15.0
                )
                fidx += 1

                # Publish frame to real ROS 2 stack (MoGe-2, room_map_ros, RViz2)
                drone.latest_frame = bgr
                now_ros = link._node.get_clock().now().nanoseconds * 1e-9
                moved = scenery.find(bgr, now_ros)
                if moved is None:
                    moved = Moved(now_ros, 0.0, 0.0, 0.0)
                if explorer is None:
                    explorer = Explorer(moved, known, Sticks(throttle=-0.10))

                advice = link.advice()
                if math.isfinite(advice.ahead) and math.isfinite(advice.view):
                    explorer.room(advice.ahead, advice.view)
                sticks = explorer.sticks(moved, now_ros, advice)

                # Freeze camera, depth, pose and clock together when playback is paused.
                sample = link.latest_depth

            status = "PAUSED" if paused else "LIVE REPLAY"
            title = f"{status} | {rec_dir.name} | {t_vid:5.1f}s / {frame_ts[-1] if frame_ts else 0.0:5.1f}s"
            view = FlightReadout(now_ros, title, advice, explorer, sticks, explorer.message)
            cv2.imshow(win, dashboard.render(bgr, sample, view))
            if paused:
                wait_ms = 50
                last_wall = time.monotonic()
            else:
                # Pace to real-time playback speed
                target_dt = max(0.01, min(0.25, dt_vid / max(0.2, args.speed)))
                elapsed = time.monotonic() - last_wall
                wait_ms = max(1, int((target_dt - elapsed) * 1000))
                last_wall = time.monotonic() + max(0.0, target_dt - elapsed)

            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("r"):
                cap.release()
                cap, frame_ts, fidx, scenery, dashboard = open_recording(rec_dir, 0.0)
                explorer = None
            elif key in (ord("["), ord("]")):
                cur_t = frame_ts[min(fidx, len(frame_ts) - 1)] if frame_ts else 0.0
                new_t = max(0.0, cur_t + (-10.0 if key == ord("[") else 10.0))
                cap.release()
                cap, frame_ts, fidx, scenery, dashboard = open_recording(rec_dir, new_t)
                explorer = None
    finally:
        cap.release()
        cv2.destroyAllWindows()
        link.close()
        if stack_proc is not None:
            try:
                os.killpg(os.getpgid(stack_proc.pid), signal.SIGINT)
                stack_proc.wait(timeout=5.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(stack_proc.pid), signal.SIGKILL)
                except Exception:
                    pass


if __name__ == "__main__":
    main()

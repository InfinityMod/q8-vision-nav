#!/usr/bin/env python3
"""Live streaming META Memor mapper + XFeat tracker + optional standalone live frontier planner.

Started by `./launch_mac.sh explore --live-memor` or `--fresh-memor` for a new, isolated room.
Standalone MLX hands the calibrated prefix to SeededMemorUpdater at 24 views.
- Always publishes `/drone/live_map_trail`, `room_map -> odom` TF,
  and `/drone/live_map_fix` (tracked by fp16 MPS XFeat+PnP against the live Memor keyframes).
- With a stored map, publishes `/drone/live_map_points` for alignment and obstacle updates.
- With `--standalone` (no stored `.npz` map loaded), also runs live checkerboard scaling + floor
  alignment (`LiveMemorPlanner`), live 3D Dijkstra `Discovery` frontier planning, RViz route markers
  (`/drone/stored_room_plan`, `/drone/stored_room_points`), `start_place -> stored_room -> room_map` TF,
  and `/drone/stored_room_fix` so full 3D control & frontier exploration work live on Flight 1.
"""

from __future__ import annotations

import argparse
from collections import deque
import importlib.util
from io import BytesIO
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import yaml

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")  # see room_map_ros.py

import torch  # noqa: F401  before cv2, see perception/depth_bridge.py
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from builtin_interfaces.msg import Time as Stamp
from geometry_msgs.msg import PoseArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from visualization_msgs.msg import MarkerArray

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from board_hold import SQUARE_M
from localization.map_frames import (
    CAMERA_FRAME,
    MAP_FRAME,
    ODOM_FRAME,
    _matrix,
    camera_pose_from_matrix,
    odom_in_map,
    room_cloud,
)
from perception.trail_markers import visual_trajectory_markers
from perception.visual_odometry import CameraPose
from localization.live_memor_planner import (
    ALIGNMENT_VIEWS as _ENOUGH,
    AlignedViews,
    LiveMemorPlanner,
)
from localization.seeded_memor import SeededMemorUpdater, Views
from localization.live_memor_worker import (
    DEFAULT_MLX_LONG_SIDE,
    MAX_MLX_LIVE_VIEWS,
    read_packet,
    resolve_mlx_weights,
    write_packet,
)
from localization.room_fix_ros import (
    FIX_TOPIC,
    LATCHED,
    LIVE_FIX_TOPIC,
    MAP_STOPPED_TOPIC,
    MAPPING_TOPIC,
    ROOM_FRAME,
    fix_message,
    live_pose_message,
)
from localization.room_map import RoomMap, _points, board_place, board_size, straight
from localization.room_map_ros import (
    START_FRAME,
    _transform,
    receive_tracking_depth,
    stored_cloud,
)
from localization.room_map_tracking import SteadyPlace
from localization.view_links import ViewLinks

_MEMOR_PYTHON = _ROOT / "localization" / "third_party" / "memor" / "env" / "bin" / "python"
_WORKER_SCRIPT = _ROOT / "localization" / "live_memor_worker.py"
_INIT_GAP_S = 1.0
_KEY_GAP_S = 2.5
_MOTION_MIN_S = 0.15
_MOTION_MAX_S = 0.60
_MIN_MOTION = 3.0  # mean abs gray diff (160x90) over ~0.25 s; static ground is 1.2-1.8, flying is 5-25
_MIN_KEY_DIFF = 6.0  # require visual parallax from the last queued keyframe so hovering doesn't waste slots
_NEAR_M, _NEAR_DEG = 0.3, 12.0  # views; after these only from new places: hovering at the board took 17 of 24
_BOARD_S = 10.0  # so long a view waits for a picture with the board, until two have it; in one of ten flights it was never readable
_TRACK_EVERY_S = 0.08  # ~12 Hz while Memor is idle
_TRACK_BUSY_S = 0.16  # yield MPS headroom to MoGe-2 while Memor extend(1) runs
_SEARCH_EVERY_S = 0.25  # faster global relocalization when tracking is lost (matches room_map_ros.py)
_SEARCH_BUSY_S = 0.35  # global relocalization cadence while Memor extend(1) runs (< FORGET_S/2 = 1.0 s)
_GLOBAL_EVERY_S = 0.6
_MARKER_EVERY_S = 0.25


def _held(before: list[np.ndarray], now: np.ndarray) -> np.ndarray:
    """The move that brings the first views back to where they were.

    Memor counts from the first view, often a blurred one, and later views far from the start bend together and
    pulled the front of the map 16 deg off the room twice in one flight. Hold by the first _ENOUGH
    views, dropping any single view whose turn disagrees with the rest.
    """
    keep = min(len(before), _ENOUGH)
    old, new = np.asarray(before[:keep]), np.asarray(now[:keep])
    turns = old[:, :3, :3] @ new[:, :3, :3].transpose(0, 2, 1)
    if keep >= 3:
        dots = np.einsum("aij,bij->ab", turns, turns)
        angles = np.degrees(np.arccos(np.clip((dots - 1.0) / 2.0, -1.0, 1.0)))
        best = int(np.argmin(np.median(angles, axis=1)))
        dist = angles[best]
        inliers = dist <= max(2.0, 2.5 * float(np.median(dist)))
        old, new, turns = old[inliers], new[inliers], turns[inliers]
    move = np.eye(4)
    move[:3, :3] = Rotation.from_matrix(turns).mean().as_matrix()
    move[:3, 3] = np.median(old[:, :3, 3] - new[:, :3, 3] @ move[:3, :3].T, axis=0)
    return move


class LiveMemorTracker:
    """Incrementally grows a Memor keyframe store and tracks camera frames via fp16 MPS XFeat+PnP."""

    def __init__(self, *, room: RoomMap | None = None, max_views: int = 12, square_m: float = SQUARE_M) -> None:
        self._lock = threading.Lock()
        self._room = room
        self.max_views = int(max_views)
        self.generation = 1
        self._square_m = square_m
        self.size = 1.0  # metres per unit of Memor
        self._pictures: list[np.ndarray] = []
        self._boards: list[tuple[np.ndarray, np.ndarray] | None] = []  # per picture, from board_place
        self._looks: list[np.ndarray] = []  # per picture: colours of its points
        self._described: list[tuple[np.ndarray, np.ndarray]] = []  # per picture: XFeat's features
        self._links = ViewLinks()
        self._raw: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # depth and place as Memor gave them
        self._depths: list[np.ndarray] = []
        self._places: list[np.ndarray] = []
        self._cloud_pts: list[np.ndarray] = []
        self._cloud_cols: list[np.ndarray] = []
        self._sharpness: list[float] = []
        self._motion_hist: deque[tuple[float, np.ndarray]] = deque()
        self._last_queued_thumb: np.ndarray | None = None
        self.last_inliers = 0
        self.gap_pose: np.ndarray | None = None
        self._steady = SteadyPlace()
        self._last_sent = -math.inf
        self.flying_since: float | None = None

    @property
    def num_keyframes(self) -> int:
        with self._lock:
            return len(self._pictures)

    @property
    def is_full(self) -> bool:
        with self._lock:
            return len(self._pictures) >= self.max_views

    def snapshot(self) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        with self._lock:
            return list(self._pictures), list(self._depths), list(self._places)

    def should_queue(self, bgr: np.ndarray, stamp_s: float) -> bool:
        """Gate sharp, textured, airborne-moving frames with visual parallax, capped at max_views."""
        if self.is_full:
            return False
        with self._lock:
            if self.flying_since is None:
                self.flying_since = stamp_s
            since = self.flying_since
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        while self._motion_hist and stamp_s - self._motion_hist[0][0] > _MOTION_MAX_S:
            self._motion_hist.popleft()
        ref = next(
            (img for ts, img in reversed(self._motion_hist) if stamp_s - ts >= _MOTION_MIN_S),
            None,
        )
        motion = None if ref is None else float(np.mean(np.abs(thumb - ref)))
        self._motion_hist.append((stamp_s, thumb))
        # Reject stationary ground / pre-takeoff / landed frames until real camera motion is seen.
        if motion is None or motion < _MIN_MOTION:
            return False
        gap = _INIT_GAP_S if self.num_keyframes < 2 else _KEY_GAP_S
        if stamp_s - self._last_sent < gap:
            return False
        if self._last_queued_thumb is not None:
            if float(np.mean(np.abs(thumb - self._last_queued_thumb))) < _MIN_KEY_DIFF:
                return False
        sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        self._sharpness = (self._sharpness + [sharp])[-14:]
        if sharp < 0.8 * float(np.median(self._sharpness)):
            return False
        spots = cv2.goodFeaturesToTrack(gray, 60, 0.01, 8)
        if spots is None or len(spots) < 40:
            return False
        # Memor builds on the first two. Blurred ones, from while the drone still swings after the takeoff, made the whole
        # map bend: 61 % of it within 5 cm of the stored room at the end of a flight, 95 % when it started with the board.
        # Two views must show it, or the map gets no metres and the window no place, as in a whole test flight.
        with self._lock:
            boards = sum(board is not None for board in self._boards)
        if boards < 2 and stamp_s - max(since, self._last_sent) < _BOARD_S and board_place(bgr, self._square_m) is None:
            return False
        self._last_sent = stamp_s
        self._last_queued_thumb = thumb
        return True

    def seen_from(self, camera: np.ndarray) -> bool:
        """There are enough views, and one of them is from about this place and direction."""
        with self._lock:
            if len(self._places) < _ENOUGH:
                return False
            places = np.asarray(self._places)
        near = np.linalg.norm(places[:, :3, 3] - camera[:3, 3], axis=1) < _NEAR_M
        return bool((near & (places[:, :3, 2] @ camera[:3, 2] > math.cos(math.radians(_NEAR_DEG)))).any())

    def update(self, views: list[tuple[int, np.ndarray, np.ndarray]], new: list[np.ndarray] | tuple = ()) -> bool:
        """New pictures, and what Memor now says about its views: (number, depth, place), in its own unit.

        All change in one step, and the board gives the metres: Memor's guess was up to 25 % off, and different in every flight.
        False while no picture shows the board yet: a map without metres lies beside the room, and the drone would steer by it.
        """
        boards = [board_place(picture, self._square_m) for picture in new]
        with self._lock:
            self._pictures += [picture.copy() for picture in new]
            self._boards += boards
            self._raw.update({i: (depth, place) for i, depth, place in views})
            sizes = [board_size(board, self._raw[i][0]) for i, board in enumerate(self._boards) if board is not None]
            known = [size for size in sizes if size is not None]
            if not known and len(self._pictures) < _ENOUGH:
                return False
            if self._room is None and len(known) >= 2 and len(self._pictures) < _ENOUGH:
                low, high = np.percentile(known, [10, 90]) / np.median(known)
                if high - low > 0.25:
                    return False
            self.size = float(np.median(known)) if known else 1.0
        depths = [self._raw[i][0] * np.float32(self.size) for i in range(len(self._pictures))]
        places = np.array([self._raw[i][1] for i in range(len(depths))], float)
        places[:, :3, 3] *= self.size
        # Live Memor poses live in view-0 optical axes (z forward, y down), not floor-up stored_room.
        room = self._room or RoomMap(np.asarray(self._pictures), np.asarray(depths), places, check_upright=False)
        self._link(room, self._pictures)
        places, _ = self._links.settle(depths, places)  # takes up to 0.5 s; tracking goes on in the old map
        if self._places:
            places = _held(self._places, places) @ places
        ratios = [
            float(np.median(now[both] / old[both]))
            for old, now in zip(self._depths, depths)
            if (both := np.isfinite(old) & np.isfinite(now) & (old > 0) & (now > 0)).any()
        ]
        rescaled = bool(ratios) and abs(float(np.median(ratios)) - 1.0) > 0.10
        self._install(room, depths, places, rescaled=rescaled)
        return True

    def _link(self, room: RoomMap, pictures: list[np.ndarray]) -> None:
        for picture in pictures[len(self._links) :]:
            with self._lock:  # tracking uses the GPU too
                self._described.append(room._describe(picture))
                self._links.add(self._described[-1], room.feature_device)
            time.sleep(0.01)  # or the next picture takes the lock again before tracking gets it: up to 0.26 s without a place

    def append_aligned(self, views: AlignedViews) -> AlignedViews:
        """Add accepted views, fit all views to each other, and return all, e.g. tracker.append_aligned(views)."""
        if self._room is None:
            raise ValueError(f"Got {len(views)} additional views, expected a calibrated tracking room")
        pictures, depths, places = zip(*views)
        first = len(self._places)
        self._link(self._room, [*self._pictures, *pictures])
        places, size = self._links.settle([*self._depths, *depths], np.array([*self._places, *places]), first)
        self._pictures += pictures
        self._install(self._room, [*self._depths, *(depth * np.float32(size) for depth in depths)], places, first)
        return list(zip(self._pictures, self._depths, self._places))

    def _install(
        self, room: RoomMap, depths: list[np.ndarray], places: np.ndarray, kept: int = 0, rescaled: bool = False
    ) -> None:
        """Swap the map in one step. The depths of the first kept views are the old ones."""
        # Prepared before the lock is taken: tracking waited for it up to 0.28 s.
        shifted = any(np.linalg.norm(now[:3, 3] - old[:3, 3]) > 0.10 for now, old in zip(places, self._places))
        parts = [np.asarray(part) for part in (self._pictures, depths, places)]
        # the features stay, only their places change
        features = [room._lifted(*seen, depth, place) for seen, depth, place in zip(self._described, depths, places)]
        on_gpu = room._torch_features
        if on_gpu is not None:
            new = [torch.from_numpy(known).to(room.feature_device, torch.float16) for _, known in features[kept:]]
            on_gpu = on_gpu[:kept] + new
        with self._lock:
            if rescaled:
                room._last = room._maybe = None  # its last place was in the old map
            elif shifted and room._last is not None:  # goes along with the view it saw, or there is no place for 0.6 s
                seen_s, fix = room._last
                near = room.nearest(fix.matrix, 1)[0]
                moved = places[near] @ np.linalg.inv(self._places[near]) @ fix.matrix
                room._last, room._maybe = (seen_s, fix._replace(matrix=moved)), None
            self._room, self._depths, self._places = room, depths, list(places)
            room.pictures, room.depths, room.places = parts
            room._features, room._torch_features = features, on_gpu
            if rescaled:
                self.generation += 1  # LiveBridge must drop an alignment anchored to the old metric scale
                self._steady = SteadyPlace()  # it counts in the old metres
        self._refresh_cloud()

    def _refresh_cloud(self) -> None:
        height, width = self._depths[0].shape
        step = 2 if width <= 320 else 4
        for picture in self._pictures[len(self._looks) :]:
            small = cv2.resize(straight(picture), (width, height), interpolation=cv2.INTER_AREA)
            self._looks.append(small[::step, ::step, ::-1])
        points = [_points(depth, place, step=step) for depth, place in zip(self._depths, self._places)]
        colours = [look[depth[::step, ::step] > 0] for look, depth in zip(self._looks, self._depths)]
        with self._lock:
            self._cloud_pts, self._cloud_cols = points, colours

    def cloud(self) -> tuple[np.ndarray, np.ndarray]:
        """Return accumulated optical-frame (N, 3) points and (N, 3) RGB colors."""
        with self._lock:
            non_empty_pts = [p for p in self._cloud_pts if len(p)]
            non_empty_cols = [c for c in self._cloud_cols if len(c)]
            if not non_empty_pts:
                return np.empty((0, 3), float), np.empty((0, 3), np.uint8)
            return np.concatenate(non_empty_pts), np.concatenate(non_empty_cols)

    @property
    def locked(self) -> bool:
        """True while XFeat tracking holds a recent pose lock."""
        with self._lock:
            return self._room is not None and self._room._last is not None

    def track(
        self, bgr: np.ndarray, stamp_s: float, *, allow_global: bool = True, fixed_frame: LiveMemorPlanner | None = None
    ) -> np.ndarray | None:
        """Return direct fixes only, e.g. tracker.track(frame, t). Temporary poses stay in gap_pose."""
        self.gap_pose = None
        with self._lock:
            if self._room is None or len(self._pictures) < 2:
                return None
            found = self._room.follow(bgr, stamp_s, allow_global=allow_global)
            self.last_inliers = 0 if found is None else found.points
            if fixed_frame is not None:
                self.gap_pose = fixed_frame.bridge_pose(self._room, stamp_s, bgr, found)
            place = self._steady.at(stamp_s, bgr, found, self.gap_pose)
            if found is None:
                self.gap_pose = place
                return None
            return place


class LiveMemorClient:
    """Manages the isolated live_memor_worker.py subprocess over binary stdin/stdout pipes."""

    @staticmethod
    def _default_worker_cmd(
        weights: Path | None, max_views: int | None, long_side: int | None, *, standalone: bool = False
    ) -> list[str]:
        base_weights = weights
        if base_weights is None:
            cfg = yaml.safe_load((_ROOT / "config.yaml").read_text())
            base_weights = _ROOT / cfg["localization"]["memor_weights"]
        mlx_dir = resolve_mlx_weights(base_weights)
        if mlx_dir is not None and importlib.util.find_spec("mlx") is not None:
            budget = MAX_MLX_LIVE_VIEWS + (SeededMemorUpdater.MAX_LIVE_VIEWS if standalone else 0)
            cmd = [
                "nice",
                "-n",
                "10",
                sys.executable,
                str(_WORKER_SCRIPT),
                "--backend",
                "mlx",
                "--weights",
                str(mlx_dir),
                "--max-views",
                str(max_views or budget),
                "--long-side",
                str(long_side or DEFAULT_MLX_LONG_SIDE),
            ]
            return cmd
        if not _MEMOR_PYTHON.exists():
            raise FileNotFoundError(
                f"No MLX export of Memor beside {base_weights} (see localization/memor_port/memor_mlx_export.py) "
                "and no Memor environment (see localization/install_memor.sh)"
            )
        cmd = ["nice", "-n", "10", str(_MEMOR_PYTHON), str(_WORKER_SCRIPT), "--backend", "torch"]
        if weights is not None:
            cmd += ["--weights", str(weights)]
        if max_views is not None:
            cmd += ["--max-views", str(max_views)]
        if long_side is not None:
            cmd += ["--long-side", str(long_side)]
        return cmd

    def __init__(
        self,
        *,
        cmd: list[str] | None = None,
        weights: Path | None = None,
        max_views: int | None = None,
        long_side: int | None = None,
        standalone: bool = False,
    ) -> None:
        if cmd is None:
            cmd = self._default_worker_cmd(weights, max_views, long_side, standalone=standalone)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # inherit stderr so worker timings appear in explore.log
            start_new_session=True,  # isolate from launch_mac.sh SIGINT so destroy_node() can save cleanly
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._in = self._proc.stdin
        self._out = self._proc.stdout

    @property
    def ended(self) -> bool:
        return self._proc.poll() is not None

    def wait_ready(self) -> dict:
        packet = read_packet(self._out)
        if packet is None:
            raise RuntimeError("live_memor_worker exited before becoming ready")
        header, _ = packet
        if header.get("type") != "ready":
            raise RuntimeError(f"live_memor_worker failed to start: {header}")
        return header

    @staticmethod
    def _unpack_views(header: dict, payload: bytes) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
        out = []
        offset = 0
        for item in header["views"]:
            d_bytes = int(item["depth_bytes"])
            p_bytes = int(item["pose_bytes"])
            h, w = item["depth_shape"]
            if d_bytes > 0 and h > 0 and w > 0:
                depth = np.frombuffer(payload, dtype=np.float32, count=h * w, offset=offset).reshape(h, w).copy()
            else:
                depth = np.empty((0, 0), dtype=np.float32)
            offset += d_bytes
            pose = np.frombuffer(payload, dtype=np.float64, count=16, offset=offset).reshape(4, 4).copy()
            offset += p_bytes
            out.append((int(item["index"]), float(item["stamp"]), depth, pose))
        return out

    def _send_batch(
        self, cmd: str, bgrs: list[np.ndarray], stamps: list[float]
    ) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
        arr = np.ascontiguousarray(np.stack([np.asarray(b, dtype=np.uint8) for b in bgrs], axis=0))
        write_packet(
            self._in,
            {
                "cmd": cmd,
                "count": int(arr.shape[0]),
                "h": int(arr.shape[1]),
                "w": int(arr.shape[2]),
                "stamps": [float(s) for s in stamps],
            },
            arr.tobytes(),
        )
        packet = read_packet(self._out)
        if packet is None:
            raise RuntimeError(f"live_memor_worker closed unexpectedly during {cmd}")
        header, payload = packet
        if header.get("type") == "error":
            raise RuntimeError(header.get("error", f"unknown worker {cmd} error"))
        if header.get("type") != "views":
            raise RuntimeError(f"unexpected worker {cmd} reply: {header}")
        return self._unpack_views(header, payload)

    def seed(
        self, bgrs: list[np.ndarray], stamps: list[float]
    ) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
        return self._send_batch("seed", bgrs, stamps)

    def extend_batch(
        self, bgrs: list[np.ndarray], stamps: list[float]
    ) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
        return self._send_batch("extend_batch", bgrs, stamps)

    def consolidate(self, poses: np.ndarray, depths: np.ndarray) -> tuple[list[int], bool]:
        """Get retained camera indices and whether the bank changed, e.g. client.consolidate(poses, depths)."""
        with BytesIO() as packet:
            np.savez(packet, poses=poses, depths=depths)
            write_packet(self._in, {"cmd": "consolidate"}, packet.getvalue())
        reply = read_packet(self._out)
        if reply is None or reply[0].get("type") != "consolidated":
            raise RuntimeError(f"Expected consolidated camera indices, got {None if reply is None else reply[0]}")
        header, _ = reply
        return header["indices"], header["changed"]

    def load_latent(self, path: Path) -> int:
        write_packet(self._in, {"cmd": "load_latent", "path": str(path)})
        packet = read_packet(self._out)
        if packet is None:
            raise RuntimeError("live_memor_worker closed unexpectedly during load_latent")
        header, _ = packet
        if header.get("type") == "error":
            raise RuntimeError(header.get("error", "unknown load_latent error"))
        if header.get("type") != "latent_loaded":
            raise RuntimeError(f"unexpected load_latent reply: {header}")
        return int(header["count"])

    def save_latent(self, path: Path) -> Path:
        write_packet(self._in, {"cmd": "save_latent", "path": str(path)})
        packet = read_packet(self._out)
        if packet is None:
            raise RuntimeError("live_memor_worker closed unexpectedly during save_latent")
        header, _ = packet
        if header.get("type") == "error":
            raise RuntimeError(header.get("error", "unknown save_latent error"))
        if header.get("type") != "latent_saved":
            raise RuntimeError(f"unexpected save_latent reply: {header}")
        return Path(header["path"])

    def add(self, bgr: np.ndarray, stamp: float) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
        raw = np.ascontiguousarray(bgr, dtype=np.uint8)
        write_packet(
            self._in,
            {"cmd": "add", "h": int(raw.shape[0]), "w": int(raw.shape[1]), "stamp": float(stamp)},
            raw.tobytes(),
        )
        packet = read_packet(self._out)
        if packet is None:
            raise RuntimeError("live_memor_worker closed unexpectedly")
        header, payload = packet
        kind = header.get("type")
        if kind == "buffered":
            return []
        if kind == "error":
            raise RuntimeError(header.get("error", "unknown worker error"))
        if kind != "views":
            raise RuntimeError(f"unexpected worker reply: {header}")
        return self._unpack_views(header, payload)

    def save(self, rooms_dir: Path) -> str | None:
        self.last_save_reason: str | None = None
        write_packet(self._in, {"cmd": "save", "rooms": str(rooms_dir)})
        packet = read_packet(self._out)
        if packet is None:
            self.last_save_reason = "worker closed before replying to save"
            return None
        header, _ = packet
        self.last_save_reason = header.get("reason")
        return header.get("file")

    def close(self) -> None:
        try:
            write_packet(self._in, {"cmd": "quit"})
        except (OSError, ValueError):  # ValueError: the other thread closed it first
            pass
        try:
            self._in.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class LiveMemorRos(Node):
    """Drop-in ROS 2 node for live streaming META Memor mapping, XFeat tracking, and standalone planning."""

    def __init__(self, *, save_dir: Path | None = None, standalone: bool = False) -> None:
        super().__init__("live_map")
        self.bridge = CvBridge()
        self._save_dir = save_dir
        self._standalone = standalone
        self._client: LiveMemorClient | None = None
        self._extension: SeededMemorUpdater | None = None
        self._tracker = LiveMemorTracker()
        self._planner = LiveMemorPlanner() if standalone else None
        self._odom = np.eye(4)
        self._trail: list[CameraPose] = []
        self._last_place = -math.inf, np.eye(4)
        self._stored_cloud_msg: PointCloud2 | None = None
        self._last_room_place: np.ndarray | None = None
        self._last_room_seen_at = 0.0
        self._track_msg: Image | None = None
        self._memor_msg: Image | None = None
        self._buffered_first: tuple[float, np.ndarray] | None = None
        self._memor_busy = threading.Event()
        self._wake_track = threading.Event()
        self._wake_memor = threading.Event()
        self._stopping = threading.Event()
        self._broadcaster = TransformBroadcaster(self)
        self._buffer = Buffer()
        self._listener = TransformListener(self._buffer, self)
        # In a test flight RViz kept the first camera-frame board beside the calibrated one.
        cloud_topic = "/drone/stored_room_points" if standalone else "/drone/live_map_points"
        self.map_pub = self.create_publisher(PointCloud2, cloud_topic, LATCHED)
        self.stopped_pub = self.create_publisher(Bool, MAP_STOPPED_TOPIC, LATCHED)
        self.trail_pub = self.create_publisher(MarkerArray, "/drone/live_map_trail", 1)
        self.fix_pub = self.create_publisher(PoseArray, LIVE_FIX_TOPIC, 1)
        self.room_plan_pub = self.create_publisher(MarkerArray, "/drone/stored_room_plan", 1) if standalone else None
        self.room_fix_pub = self.create_publisher(PoseArray, FIX_TOPIC, 1) if standalone else None
        if standalone:
            self.create_timer(5.0, self._republish_stored_cloud)
            self.create_subscription(Image, "/camera/depth_mm", self._on_depth, qos_profile_sensor_data)
        self.create_timer(0.05, self._publish_transform)
        self._mapping = False  # until the window says that it flies
        self.create_subscription(Bool, MAPPING_TOPIC, self._on_mapping, LATCHED)
        self.create_subscription(Image, "/camera/image_raw", self._on_picture, qos_profile_sensor_data)
        self._memor_thread = threading.Thread(target=self._memor_loop, daemon=True)
        self._track_thread = threading.Thread(target=self._track_loop, daemon=True)
        self._memor_thread.start()
        self._track_thread.start()

    def _on_picture(self, msg: Image) -> None:
        self._track_msg = msg
        self._wake_track.set()
        if self._mapping and self._extension is None:
            self._memor_msg = msg
            self._wake_memor.set()

    def _on_depth(self, msg: Image) -> None:
        if self._planner is None or self._extension is None:
            return
        receive_tracking_depth(self, self.bridge, self._planner.gaps, msg)

    def _on_mapping(self, msg: Bool) -> None:
        with self._tracker._lock:
            self._tracker.flying_since = None  # counts from the first picture of every flight
        # Keep self._buffered_first intact so it stays paired with the worker subprocess's _first frame.
        if msg.data and not self._mapping:
            self._trail = []  # a new flight: it was carried in between
        self._mapping = msg.data
        self.get_logger().info("Live Memor maps from here" if msg.data else "Live Memor waits for the flight")

    def _republish_stored_cloud(self) -> None:
        if self._stored_cloud_msg is not None:
            self.map_pub.publish(self._stored_cloud_msg)

    def _publish_room(self, room: RoomMap) -> None:
        self._stored_cloud_msg = stored_cloud(room)
        self._republish_stored_cloud()

    def _refresh_live_room_plan(self, last_pose_live: np.ndarray, stamp_s: float) -> bool:
        if self._planner is None:
            return False
        pics, depths, places = self._tracker.snapshot()
        was_calibrated = self._planner.calibrated
        room = self._planner.rebuild(pics, depths, places)
        if room is None:
            return False
        if not was_calibrated:
            self.get_logger().info(
                f"Live Memor board-scaled ({len(pics)} views, {len(room.openings())} unseen openings)"
            )
        self._publish_room(room)
        # Prime TF and RViz markers immediately without publishing a delayed stamp on FIX_TOPIC.
        guided = self._planner.guidance(last_pose_live, stamp_s)
        if guided is not None:
            self._last_room_place = guided[0]
            self._last_room_seen_at = stamp_s
        return True

    def _publish_standalone_fix(
        self, stamp_msg: Stamp, stamp_s: float, camera_in_live: np.ndarray | None, gap: np.ndarray | None = None
    ) -> None:
        if self._planner is None or self.room_fix_pub is None or not self._planner.calibrated:
            return
        pose = camera_in_live if camera_in_live is not None else gap
        guided = None if pose is None else self._planner.guidance(pose, stamp_s)
        if guided is None:
            self.room_fix_pub.publish(fix_message(stamp_msg, None, None))
            return
        in_room, target, target_z, clearance, push = guided
        self._last_room_place = in_room
        self._last_room_seen_at = stamp_s
        source = "memor" if camera_in_live is not None else "live"
        message = fix_message(
            stamp_msg, in_room, target, target_z=target_z, clearance=clearance, push=push, source=source
        )
        self.room_fix_pub.publish(message)
        if self._mapping:  # the places Explore flies by; the live ones kept the size of the first few pictures
            self._trail.append(CameraPose(int(stamp_s * 1e9), tuple(map(float, in_room[:3, 3])), (0.0, 0.0, 0.0, 1.0)))
            self._show_trail(ROOM_FRAME, 0)

    def _memor_loop(self) -> None:
        try:
            self.get_logger().info("Loading live Memor streaming worker...")
            self._client = LiveMemorClient(standalone=self._standalone)
            self._stream(self._client)
        except Exception as exc:
            if not self._stopping.is_set():
                self.get_logger().error(f"Live Memor worker failed: {exc!r}")
                self.stopped_pub.publish(Bool(data=True))
        finally:
            if self._client is not None:
                self._save_and_close(self._client)

    def _stream(self, client: LiveMemorClient) -> None:
        info = client.wait_ready()
        backend = str(info.get("backend", "torch"))
        self._tracker.max_views = int(info.get("max_views", self._tracker.max_views))
        self.get_logger().info(
            f"Live Memor ready (backend={backend}, long_side={info.get('long_side', 512)}, "
            f"max_views={self._tracker.max_views}, standalone={self._standalone})"
        )
        while not self._stopping.is_set() and not self._tracker.is_full:
            if not self._wake_memor.wait(timeout=0.2):
                continue
            self._wake_memor.clear()
            msg, self._memor_msg = self._memor_msg, None
            if msg is None or not self._mapping or not self._bootstrap(client, msg):
                continue
            if backend.startswith("mlx") and self._tracker.num_keyframes >= MAX_MLX_LIVE_VIEWS:
                return self._continue_map(client, self._tracker.max_views)
        if not self._stopping.is_set():
            self.get_logger().info(f"Live Memor full at {self._tracker.num_keyframes} views, tracking continues")
            self._stopping.wait()

    def _bootstrap(self, client: LiveMemorClient, msg: Image) -> bool:
        stamp_s = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        placed_at, camera = self._last_place
        if abs(stamp_s - placed_at) < 0.5 and self._tracker.seen_from(camera):
            return False
        if not self._tracker.should_queue(bgr, stamp_s):
            return False
        self._memor_busy.set()
        try:
            decoded = client.add(bgr, stamp_s)
        except Exception as exc:
            if client.ended:
                raise
            self.get_logger().error(f"Live Memor skipped a keyframe: {exc!r}")
            return False
        finally:
            self._memor_busy.clear()
        if not decoded:
            self._buffered_first = (stamp_s, bgr.copy())
            return False
        return self._integrate_decoded(decoded, bgr)

    def _integrate_decoded(self, decoded: Views, bgr: np.ndarray) -> bool:
        new = [bgr]
        if len(decoded) == 2 and self._buffered_first is not None:
            new.insert(0, self._buffered_first[1])
            self._buffered_first = None
        if not self._tracker.update([(idx, depth, pose) for idx, _, depth, pose in decoded], new):
            self.get_logger().info(f"Live Memor: {self._tracker.num_keyframes} views, waits for one with the board")
            return False
        self.get_logger().info(f"Live Memor: {self._tracker.num_keyframes} views, size {self._tracker.size:.2f}")
        if not self._standalone:
            points, colors = self._tracker.cloud()
            if len(points):
                self.map_pub.publish(room_cloud(points, colors, self.get_clock().now().to_msg()))
        last_pose = self._tracker.snapshot()[2][-1]
        last_ns = int(decoded[-1][1] * 1e9)
        self._place(camera_pose_from_matrix(last_ns, last_pose))
        return self._refresh_live_room_plan(last_pose, decoded[-1][1])

    def _continue_map(self, client: LiveMemorClient, capacity: int) -> None:
        assert self._planner is not None
        log = self.get_logger().info
        updater = self._planner.extension(self._tracker.num_keyframes, self._tracker.append_aligned, self._publish_room, log)
        self._extension = updater
        if self._stopping.is_set():
            return
        self._memor_busy.set()
        try:
            updater.adopt_live_prefix(client, capacity)
        finally:
            self._memor_busy.clear()
        updater.run_batches(client, self._memor_busy)
        if not self._stopping.is_set():
            log(f"Memor extension budget used; tracking continues with {self._tracker.num_keyframes} views")
            self._stopping.wait()

    def _save_and_close(self, client: LiveMemorClient) -> None:
        try:
            if self._save_dir is None or self._tracker.num_keyframes < 3:
                return
            # A compressed MLX session contains placeholders. Only the planner has all accepted RGBs.
            if self._extension is not None and self._planner is not None:
                saved = self._planner.save(self._save_dir)
            else:
                saved = client.save(self._save_dir)
            if saved:
                self.get_logger().info(f"Live Memor saved {saved}")
            else:
                reason = getattr(client, "last_save_reason", None) or "unknown reason"
                self.get_logger().warn(f"Live Memor map not saved: {reason}")
        except Exception as exc:
            self.get_logger().warn(f"Live Memor map not saved: {exc!r}")
        finally:
            client.close()

    def _offer_matched_frame(self, bgr: np.ndarray, seconds: float, camera: np.ndarray | None) -> None:
        if not self._mapping or self._extension is None or not self._extension.ready:
            return
        assert self._planner is not None
        pose = None if camera is None else self._planner.to_stored_room(camera)
        self._extension.consider(bgr, seconds, pose, self._tracker.last_inliers)

    def _track_loop(self) -> None:
        last_run = last_global = last_marker = 0.0
        while not self._stopping.is_set():
            cadence = _TRACK_BUSY_S if self._memor_busy.is_set() else _TRACK_EVERY_S
            wait_s = max(0.0, cadence - (time.monotonic() - last_run))
            if wait_s > 0 and self._stopping.wait(wait_s):
                return
            if self._track_msg is None:
                self._wake_track.wait(timeout=0.2)
                self._wake_track.clear()
                continue
            msg, self._track_msg = self._track_msg, None
            if self._tracker.num_keyframes < 2:
                continue
            now_mono = time.monotonic()
            last_run = now_mono
            stamp = Time.from_msg(msg.header.stamp)
            seconds = stamp.nanoseconds * 1e-9
            global_every = (
                _GLOBAL_EVERY_S
                if self._tracker.locked
                else (_SEARCH_BUSY_S if self._memor_busy.is_set() else _SEARCH_EVERY_S)
            )
            allow_global = now_mono - last_global >= global_every
            if allow_global:
                last_global = now_mono
            try:
                bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
                # Bridges use a fixed floor frame, which is not available during the moving bootstrap.
                fixed_frame = self._planner if self._extension is not None else None
                camera = self._tracker.track(bgr, seconds, allow_global=allow_global, fixed_frame=fixed_frame)
                self.fix_pub.publish(
                    live_pose_message(msg.header.stamp, camera, self._tracker.generation)
                )
                # TF lookup for the RViz trail can block. Publish the stamped fix first.
                self._publish_standalone_fix(msg.header.stamp, seconds, camera, self._tracker.gap_pose)
                self._offer_matched_frame(bgr, seconds, camera)
                if camera is not None:
                    self._last_place = seconds, camera
                    self._place(camera_pose_from_matrix(stamp.nanoseconds, camera))
                if (
                    self._planner is not None
                    and self.room_plan_pub is not None
                    and now_mono - last_marker >= _MARKER_EVERY_S
                ):
                    last_marker = now_mono
                    now_s = self.get_clock().now().nanoseconds * 1e-9
                    markers = self._planner.markers(
                        self._last_room_place, now_s - self._last_room_seen_at
                    )
                    if markers is not None:
                        self.room_plan_pub.publish(markers)
            except Exception as exc:
                if self._stopping.is_set() or not rclpy.ok():
                    return
                self.fix_pub.publish(
                    live_pose_message(msg.header.stamp, None, self._tracker.generation)
                )
                self._publish_standalone_fix(msg.header.stamp, seconds, None)
                self.get_logger().error(f"Live Memor tracker skipped a picture: {exc!r}")

    def _place(self, pose: CameraPose) -> None:
        if not self._standalone:
            self._trail.append(pose)
        try:
            seen = self._buffer.lookup_transform(
                ODOM_FRAME, CAMERA_FRAME, Time(nanoseconds=pose.stamp_ns), Duration(seconds=0.1)
            ).transform
        except TransformException:
            return
        p, q = seen.translation, seen.rotation
        self._odom = odom_in_map(
            _matrix(pose.position, pose.orientation), _matrix((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
        )
        if not self._standalone:
            self._show_trail(MAP_FRAME, pose.stamp_ns)

    def _show_trail(self, frame_id: str, stamp_ns: int) -> None:
        self.trail_pub.publish(
            visual_trajectory_markers(
                self._trail[::3],
                stamp_ns,
                frame_id=frame_id,
                path_label="Drone in the room (Memor)",
                in_metres=self._standalone,
            )
        )

    def _publish_transform(self) -> None:
        stamp = self.get_clock().now().to_msg()
        transforms = [_transform(MAP_FRAME, ODOM_FRAME, self._odom, stamp)]
        if self._standalone:
            board = _matrix((2.0, 0.0, 0.0), Rotation.from_euler("z", -90, degrees=True).as_quat())
            live = self._planner.live_tf if self._planner is not None else None
            live = np.linalg.inv(board) if live is None else live
            transforms.append(_transform(START_FRAME, ROOM_FRAME, board, stamp))
            transforms.append(_transform(ROOM_FRAME, MAP_FRAME, live, stamp))
        self._broadcaster.sendTransform(transforms)

    def destroy_node(self) -> None:
        self._stopping.set()
        self._wake_track.set()
        self._wake_memor.set()
        if self._extension is not None:
            self._extension.stop()
        if self._save_dir is None and self._client is not None:
            self._client.close()
        self._track_thread.join(timeout=5.0)
        self._memor_thread.join(timeout=25.0 if self._save_dir is not None else 5.0)
        super().destroy_node()


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--standalone", action="store_true")
    parsed, ros_args = parser.parse_known_args(args)
    rclpy.init(args=ros_args)
    node = LiveMemorRos(save_dir=parsed.save_dir, standalone=parsed.standalone)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Shows the stored room map while flying: where the drone is in it, what nobody has seen yet, and a safe way there.

Started by ./launch_mac.sh explore when there is a map in runs/room (memor_worker.py). Only the stamped fix goes to
Explore. Display transforms and markers can outlive a match and must never steer the drone.
"""

from __future__ import annotations

from collections import deque
import math
import os
import sys
import threading
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# a pip torch bundles its own libomp next to conda OpenBLAS's; once both start a thread team the
# process deadlocks or segfaults. Guard for envs where torch/lib/libomp.dylib is not linked to conda's copy
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # noqa: F401  before cv2, see perception/depth_bridge.py
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseArray, TransformStamped, Vector3
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import ColorRGBA, Header
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from localization.map_frames import _OPTICAL_TO_LINK, _OPTICAL_TO_LINK_4X4, CAMERA_FRAME, MAP_FRAME, _matrix, room_cloud
from localization.room_fix_ros import (
    FIX_TOPIC,
    LIVE_FIX_TOPIC,
    ROOM_FRAME,
    decode_live_pose,
    fix_message,
)
from localization.memor_latent import mlx_latent_path_for
from localization.room_map_tracking import (
    LandmarkFlow as LandmarkFlow,
    LocalXFeatBridge as LocalXFeatBridge,
    RoomPoseBridge,
)
from localization.seeded_memor import SeededMemorUpdater
from localization.room_map import (
    CELL,
    HIGH,
    LOW,
    SLICE_HALF_M,
    Opening,
    Place,
    RoomMap,
    _points,
    straight,
)

START_FRAME = "start_place"  # 2 m in front of the board, x ahead: RViz's saved view looks at the drone from there
_TRACK_EVERY_S = 0.06  # up to ~15 Hz while locked on (matches Q8 camera rate)
_SEARCH_EVERY_S = 0.25  # slower global search when lost so MoGe-2 depth keeps GPU priority
_GLOBAL_EVERY_S = 0.45  # avoid full-map search on every single blurred frame
_PLAN_EVERY_S = 0.30  # Dijkstra route replanning cadence; pose & clearance run at full frame rate
_MARKER_EVERY_S = 0.25
_LOST_S = 1.5
_THERE_M = 0.4  # from the end of the way: only the look into it is missing
_SETTLE = 0.3  # share of a new place in where the live map is drawn: single places are 7 cm off and jump
_STEADY = 0.05  # least share of a new match in the mean of all: single ones are up to 9 degrees off
_WAY, _HERE, _LOST, _UNSEEN = (0.1, 1.0, 0.3), (1.0, 0.15, 0.1), (0.6, 0.6, 0.6), (1.0, 0.75, 0.0)
_CRUISE_Z = (0.85, 1.35)


class Discovery:
    """Which opening to visit, and the way there from wherever the drone is."""

    def __init__(self, room: RoomMap) -> None:
        self.room, self.seen = room, []
        self.next: Opening | None = None
        self.goal: np.ndarray | None = None  # from where to look into it
        self.way: np.ndarray | None = None

    def at(self, camera: np.ndarray) -> None:
        place = camera[:3, 3]
        self.seen += [opening for opening in self.room.looked_into(camera) if opening not in self.seen]
        if self.next in self.seen:
            self.next = None
        self.way = None if self.next is None else self.room.route(place, self.goal)
        if self.way is None:
            found = self.room.discover(place, self.seen)
            if found is not None:  # otherwise the choice stays: it is only too close to something for a moment
                self.next, self.way = found
                self.goal = self.way[-1]

    def look_at(self, camera: np.ndarray) -> tuple[float, float] | None:
        """Where to point, never a translation command. Example: plan.at(pose) then plan.look_at(pose)."""
        wp = self.waypoint_3d(camera)
        return None if wp is None else (wp[0], wp[1])

    def waypoint_3d(self, camera: np.ndarray) -> tuple[float, float, float] | None:
        """Next 3D route waypoint (x, y, z) at least 0.2 m away, or the opening spot on arrival."""
        if self.next is None or self.way is None:
            return None
        if np.linalg.norm(self.way[-1] - camera[:3, 3]) < _THERE_M:
            tz = float(min(max(self.way[-1, 2], _CRUISE_Z[0]), _CRUISE_Z[1]))
            return float(self.next.spot[0]), float(self.next.spot[1]), tz
        # A route often starts at the grid cell under the camera. Its bearing is dominated by noise.
        for corner in self.way:
            if np.linalg.norm(corner[:2] - camera[:2, 3]) >= 0.2:
                tz = float(min(max(corner[2], _CRUISE_Z[0]), _CRUISE_Z[1]))
                return float(corner[0]), float(corner[1]), tz
        return None


class LiveBridge:
    """Bridge Memor dropouts with generation-checked poses of the live map anchored in stored_room."""

    BRIDGE_MAX_AGE_S = 8.0
    MATCH_WINDOW_S = 0.20
    MAX_STEP_M = 0.45

    def __init__(self) -> None:
        self._generation: int | None = None
        self._align: np.ndarray | None = None
        self._anchor_t = -math.inf
        self._anchor_count = 0
        self._recent: deque[tuple[float, np.ndarray]] = deque(maxlen=24)
        self._last_room: np.ndarray | None = None
        self._last_room_t = -math.inf

    @property
    def anchored(self) -> bool:
        return self._align is not None

    @property
    def settled(self) -> bool:
        """True once >= 3 Memor matches have converged the live map -> stored_room alignment."""
        return self._align is not None and self._anchor_count >= 3

    @property
    def align(self) -> np.ndarray | None:
        return self._align

    @property
    def generation(self) -> int | None:
        return self._generation

    def observe_live(
        self, stamp_s: float, generation: int, camera_in_live: np.ndarray | None
    ) -> np.ndarray | None:
        """Record a pose of the live map and transform it into stored_room if validly anchored."""
        if self._generation is not None and generation != self._generation:
            # The live map started over; drop the old alignment immediately.
            self._align = None
            self._anchor_t = -math.inf
            self._anchor_count = 0
            self._recent.clear()
            self._last_room = None
            self._generation = generation
        elif self._generation is None:
            self._generation = generation
        if camera_in_live is None:
            return None
        self._recent.append((stamp_s, camera_in_live))
        if self._align is None or not 0 <= stamp_s - self._anchor_t <= self.BRIDGE_MAX_AGE_S:
            return None
        in_room = self._align @ camera_in_live
        if not np.isfinite(in_room).all() or not 0 < in_room[2, 3] < 2.6 or -in_room[2, 1] < 0.8:
            return None
        if self._last_room is not None:
            dt = max(0.0, stamp_s - self._last_room_t)
            if np.linalg.norm(in_room[:3, 3] - self._last_room[:3, 3]) > self.MAX_STEP_M + 1.5 * dt:
                return None
        self._last_room = in_room
        self._last_room_t = stamp_s
        return in_room

    def anchor(self, stamp_s: float, camera_in_room: np.ndarray) -> None:
        """Align the live map's current generation to a verified Memor pose."""
        self._last_room = camera_in_room
        self._last_room_t = stamp_s
        if not self._recent or self._generation is None:
            return
        best_dt, best_live = min(
            ((abs(t - stamp_s), pose) for t, pose in self._recent),
            key=lambda item: item[0],
        )
        if best_dt > self.MATCH_WINDOW_S:
            return
        if self._anchor_t > -math.inf and stamp_s - self._anchor_t > self.BRIDGE_MAX_AGE_S:
            # Expired alignment: the live map may have drifted or rescaled while unanchored.
            self._align = None
            self._anchor_count = 0
        share = max(_STEADY, 1 / (self._anchor_count + 1))
        self._align = live_in_room(camera_in_room, best_live, self._align, share)
        self._anchor_t = stamp_s
        self._anchor_count += 1

    def pose_near(self, stamp_s: float) -> np.ndarray | None:
        """Return a bridged stored_room pose if the live map has a fresh pose near stamp_s."""
        if self._align is None or not self._recent:
            return None
        if not 0 <= stamp_s - self._anchor_t <= self.BRIDGE_MAX_AGE_S:
            return None
        t, live = self._recent[-1]
        if abs(stamp_s - t) > self.MATCH_WINDOW_S:
            return None
        in_room = self._align @ live
        if not np.isfinite(in_room).all() or not 0 < in_room[2, 3] < 2.6 or -in_room[2, 1] < 0.8:
            return None
        if self._last_room is not None:
            dt = max(0.0, stamp_s - self._last_room_t)
            if np.linalg.norm(in_room[:3, 3] - self._last_room[:3, 3]) > self.MAX_STEP_M + 1.5 * dt:
                return None
        self._last_room = in_room
        self._last_room_t = stamp_s
        return in_room


class LiveObstacleMap:
    """Fuses newly seen points of the live map or calibrated MoGe-2 depth into stored_room's drone-height slice clearance grid."""

    MIN_CELL_POINTS = 5  # >= 5 points in a 5x5x50 cm drone-height voxel column (matches 10/m density, rejects 2-pt noise)
    MAX_AGE_S = 15.0
    DEPTH_MAX_FRAMES = 16
    DEPTH_RANGE_M = (0.35, 3.5)

    def __init__(self) -> None:
        self._live_pts: np.ndarray | None = None  # (N, 3) points in stored_room
        self._generation: int | None = None
        self._updated_at = -math.inf
        self._depth_frames: deque[tuple[float, np.ndarray]] = deque(maxlen=self.DEPTH_MAX_FRAMES)

    @property
    def active(self) -> bool:
        return self._live_pts is not None and len(self._live_pts) > 0

    def clear(self) -> None:
        self._live_pts = None
        self._generation = None
        self._updated_at = -math.inf
        self._depth_frames.clear()

    def update(
        self,
        points_link: np.ndarray,
        align: np.ndarray,
        generation: int | None,
        stamp_s: float,
    ) -> bool:
        """Project room_map link-axis points into stored_room for drone-height slice clearance."""
        if generation is None or len(points_link) == 0:
            self.clear()
            return False
        # /drone/live_map_points uses link axes; align maps optical room_map -> stored_room.
        pts_opt = np.asarray(points_link, dtype=np.float64) @ _OPTICAL_TO_LINK
        pts_room = pts_opt @ align[:3, :3].T + align[:3, 3]
        valid = np.isfinite(pts_room).all(axis=1) & (pts_room[:, 2] >= LOW) & (pts_room[:, 2] <= HIGH)
        self._generation = generation
        kept = pts_room[valid].astype(np.float32)
        if len(kept) == 0:
            self._live_pts = None
            self._updated_at = stamp_s
            return False
        self._live_pts = kept
        self._updated_at = stamp_s
        return True

    def update_depth(
        self,
        depth_m: np.ndarray,
        camera_in_room: np.ndarray,
        stamp_s: float,
    ) -> bool:
        """Project a calibrated MoGe-2 depth map from camera_in_room into stored_room's rolling 3D obstacle points."""
        if depth_m is None or depth_m.size == 0 or not np.isfinite(camera_in_room).all():
            return False
        d = np.asarray(depth_m, dtype=np.float32)
        lo, hi = self.DEPTH_RANGE_M
        valid = np.isfinite(d) & (d >= lo) & (d <= hi)
        if not valid.any():
            return False
        d_safe = np.where(valid, d, 0.0)
        k5 = np.ones((5, 5), np.uint8)
        smooth = (cv2.dilate(d_safe, k5) / np.maximum(cv2.erode(d_safe, k5), 1e-3)) < 1.15
        d_clean = np.where(valid & smooth, d, 0.0)
        step = 3 if d_clean.shape[1] <= 320 else 4
        pts = _points(d_clean, camera_in_room, step=step)
        if len(pts) == 0:
            return False
        in_band = np.isfinite(pts).all(axis=1) & (pts[:, 2] >= LOW) & (pts[:, 2] <= HIGH)
        if not in_band.any():
            return False
        self._depth_frames.append((stamp_s, pts[in_band].astype(np.float32)))
        while self._depth_frames and stamp_s - self._depth_frames[0][0] > self.MAX_AGE_S:
            self._depth_frames.popleft()
        self._live_pts = np.concatenate([frame_pts for _, frame_pts in self._depth_frames], axis=0)
        self._updated_at = stamp_s
        return True

    def clearance_and_push(
        self, room: RoomMap, point: np.ndarray, now_s: float, *, slice_half: float = SLICE_HALF_M
    ) -> tuple[float, tuple[float, float]]:
        """Return (distance_m, unit_xy_push) in the drone-height slice [z - slice_half, z + slice_half]."""
        pt = np.asarray(point, float)
        if (
            self._live_pts is None
            or len(self._live_pts) == 0
            or not 0 <= now_s - self._updated_at <= self.MAX_AGE_S
        ):
            clr_fn = getattr(room, "clearance_and_push", None)
            return clr_fn(pt) if clr_fn else (math.inf, (0.0, 0.0))
        _, origin = room.space()
        z_m = float(pt[2]) if len(pt) >= 3 and math.isfinite(pt[2]) else 1.0
        stored = room.slice_clearance(z_m, half_m=slice_half) if hasattr(room, "slice_clearance") else room._wall_clear
        if stored is None:
            return math.inf, (0.0, 0.0)
        # Slice live 3D points to the drone's actual vertical slab [z_m - slice_half, z_m + slice_half].
        in_slab = (self._live_pts[:, 2] >= z_m - slice_half) & (self._live_pts[:, 2] <= z_m + slice_half)
        clear = stored
        if in_slab.any():
            pts_xy = self._live_pts[in_slab, :2]
            cells = ((pts_xy - origin[:2]) / CELL).round().astype(int)
            nx, ny = stored.shape
            inside = (cells[:, 0] >= 0) & (cells[:, 0] < nx) & (cells[:, 1] >= 0) & (cells[:, 1] < ny)
            cells = cells[inside]
            if len(cells) > 0:
                counts = np.zeros((nx, ny), dtype=np.int32)
                np.add.at(counts, (cells[:, 0], cells[:, 1]), 1)
                live_wall = counts >= self.MIN_CELL_POINTS
                if live_wall.any():
                    live_clear = distance_transform_edt(~live_wall) * CELL
                    clear = np.minimum(stored, live_clear)
        cell = ((pt[:2] - origin[:2]) / CELL).round().astype(int)
        if not ((cell >= 0) & (cell < clear.shape)).all():
            return math.inf, (0.0, 0.0)
        ix, iy = int(cell[0]), int(cell[1])
        dist = float(clear[ix, iy])
        if not math.isfinite(dist):
            return math.inf, (0.0, 0.0)
        nx, ny = clear.shape
        gx = float(clear[min(nx - 1, ix + 2), iy] - clear[max(0, ix - 2), iy])
        gy = float(clear[ix, min(ny - 1, iy + 2)] - clear[ix, max(0, iy - 2)])
        norm = math.hypot(gx, gy)
        return dist, ((gx / norm, gy / norm) if norm > 1e-4 else (0.0, 0.0))


def voxel_downsample(
    pts: np.ndarray, cols: np.ndarray, voxel_m: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Keep one representative point per 3D voxel cell so RViz renders crisp single surfaces instead of stacked sheets."""
    if len(pts) == 0:
        return pts, cols
    keys = np.floor(pts / voxel_m).astype(np.int32)
    # Reverse order so the newest frame wins each voxel.
    rev_keys = keys[::-1]
    _, uniq_idx = np.unique(rev_keys, axis=0, return_index=True)
    orig_idx = len(pts) - 1 - uniq_idx
    return pts[orig_idx], cols[orig_idx]


def live_in_room(
    camera_in_room: np.ndarray, camera_in_live: np.ndarray, before: np.ndarray | None, share: float = _SETTLE
) -> np.ndarray:
    """Where the live map must sit so that the camera shows up at its place in the stored room."""
    new = camera_in_room @ np.linalg.inv(camera_in_live)
    if before is None:
        return new
    out = np.eye(4)
    out[:3, :3] = Slerp([0, 1], Rotation.from_matrix([before[:3, :3], new[:3, :3]]))(share).as_matrix()
    here = camera_in_live[:3, 3]  # blend at the drone, not at the far away origin of the live map
    moved = (1 - share) * (before[:3, :3] @ here + before[:3, 3]) + share * (new[:3, :3] @ here + new[:3, 3])
    out[:3, 3] = moved - out[:3, :3] @ here
    return out


def _marker(number: int, kind: int, size: float, colour) -> Marker:
    marker = Marker(ns="stored_room", id=number, type=kind, header=Header(frame_id=ROOM_FRAME))  # time 0: RViz
    # takes the newest transform; with the real time it is often newer than that and nothing is drawn
    marker.pose.orientation.w = 1.0
    marker.scale = Vector3(x=size, y=size, z=size)
    marker.color = ColorRGBA(r=colour[0], g=colour[1], b=colour[2], a=1.0)
    return marker


def room_markers(place: np.ndarray | None, lost_s: float, plan: Discovery) -> MarkerArray:
    """place: camera in the room, optical axes; None before it was ever found."""
    known = place is not None and lost_s < _LOST_S
    openings = _marker(0, Marker.SPHERE_LIST, 0.12, _UNSEEN)
    openings.points = [Point(x=float(o.spot[0]), y=float(o.spot[1]), z=0.8) for o in plan.room.openings() if o not in plan.seen]
    drone = _marker(1, Marker.ARROW, 0.1, _HERE if known else _LOST)
    text = _marker(2, Marker.TEXT_VIEW_FACING, 0.2, (1.0, 1.0, 1.0))
    way = _marker(3, Marker.LINE_STRIP, 0.04, _WAY)
    text.pose.position = Point(x=0.0, y=-1.5, z=2.0)
    if place is None:
        drone.action = Marker.DELETE
        text.text = "Place in the stored map not known yet"
    else:
        at, ahead = place[:3, 3], place[:3, 2]
        drone.points = [Point(**dict(zip("xyz", map(float, p)))) for p in (at, at + 0.35 * ahead)]
        drone.scale = Vector3(x=0.06, y=0.14, z=0.12)
        text.pose.position = Point(x=float(at[0]), y=float(at[1]), z=float(at[2]) - 0.4)  # the live track has its label above
        text.text = f"PLACE NOT KNOWN for {lost_s:.0f} s"
    if known and plan.way is not None and len(plan.way) > 1:
        way.points = [Point(**dict(zip("xyz", map(float, p)))) for p in plan.way]
        long = float(np.linalg.norm(np.diff(plan.way, axis=0), axis=1).sum())
        there = np.linalg.norm(plan.way[-1] - place[:3, 3]) < _THERE_M
        text.text = "Turn to the unseen place" if there else f"Next unseen place: {long:.1f} m"
    else:
        way.action = Marker.DELETE
        if known:
            text.text = "No safe way to an unseen place from here"
    return MarkerArray(markers=[openings, drone, text, way])


def stored_cloud(room: RoomMap) -> PointCloud2:
    """Darker than the live map, and without the ceiling, which would hide the room."""
    points, colors = [], []
    for picture, depth, place in zip(room.pictures, room.depths, room.places):
        step = 2 if depth.shape[1] <= 320 else 4
        found = _points(depth, place, step=step)
        small = cv2.resize(straight(picture), depth.shape[::-1], interpolation=cv2.INTER_AREA)[::step, ::step]
        points.append(found)
        colors.append(small[depth[::step, ::step] > 0][:, ::-1])
    points, colors = np.concatenate(points), np.concatenate(colors)
    low = points[:, 2] < 1.7
    # room_cloud takes optical axes
    cloud = room_cloud(points[low] @ _OPTICAL_TO_LINK, (colors[low] * 0.85).astype(np.uint8), Time().to_msg())
    cloud.header.frame_id = ROOM_FRAME
    return cloud


def _transform(parent: str, child: str, matrix: np.ndarray, stamp) -> TransformStamped:
    message = TransformStamped(header=Header(frame_id=parent, stamp=stamp), child_frame_id=child)
    move, turn = message.transform.translation, message.transform.rotation
    move.x, move.y, move.z = (float(v) for v in matrix[:3, 3])
    turn.x, turn.y, turn.z, turn.w = (float(v) for v in Rotation.from_matrix(matrix[:3, :3]).as_quat())
    return message


def live_depth_points(
    bgr: np.ndarray, depth_m: np.ndarray, camera_in_room: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project one edge-filtered live MoGe-2 RGBD frame into stored_room (points_xyz, rgb_uint8)."""
    if depth_m is None or depth_m.size == 0 or not np.isfinite(camera_in_room).all():
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d >= 0.35) & (d <= 3.5)
    if not valid.any():
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
    d_safe = np.where(valid, d, 0.0)
    k5 = np.ones((5, 5), np.uint8)
    smooth = (cv2.dilate(d_safe, k5) / np.maximum(cv2.erode(d_safe, k5), 1e-3)) < 1.15
    d_clean = np.where(valid & smooth, d, 0.0)
    step = 4 if d_clean.shape[1] <= 320 else 6
    pts = _points(d_clean, camera_in_room, step=step)
    if len(pts) == 0:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
    small = cv2.resize(straight(bgr), d_clean.shape[::-1], interpolation=cv2.INTER_AREA)[::step, ::step]
    cols = small[d_clean[::step, ::step] > 0][:, ::-1]
    keep = np.isfinite(pts).all(axis=1) & (pts[:, 2] >= 0.15) & (pts[:, 2] < 1.7)
    return pts[keep].astype(np.float32), cols[keep].astype(np.uint8)


def receive_tracking_depth(
    node: Node, bridge: CvBridge, gaps: RoomPoseBridge, msg: Image
) -> tuple[float, np.ndarray] | None:
    """Store stamped depth in metres, e.g. receive_tracking_depth(node, cv_bridge, gaps, msg)."""
    try:
        depth_mm = bridge.imgmsg_to_cv2(msg, "16UC1")
    except Exception as exc:
        node.get_logger().warn(f"Ignored unreadable depth image: {exc!r}")
        return None
    stamp_s = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
    if stamp_s <= 0:
        stamp_s = node.get_clock().now().nanoseconds * 1e-9
    depth_m = depth_mm.astype(np.float32) * 1e-3
    gaps.remember_depth(stamp_s, depth_m)
    return stamp_s, depth_m


class RoomMapRos(Node):
    def __init__(
        self,
        room: RoomMap,
        *,
        publish_live_cloud: bool = False,
        bg_memor: bool = False,
        room_path: str | None = None,
    ) -> None:
        super().__init__("room_map")
        self.bridge = CvBridge()
        self._plan = Discovery(room)
        self._bridge = LiveBridge()
        self._gaps = RoomPoseBridge()
        self._live_obstacles = LiveObstacleMap()
        self._publish_live_cloud = publish_live_cloud
        self._bg_memor_enabled = bg_memor
        self._room_path = room_path
        self._live_rgbd_frames: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=6)
        self._last_live_cloud_pub = -math.inf
        self._latest_live_cloud: tuple[float, np.ndarray] | None = None
        self._recent_solved: deque[tuple[float, np.ndarray, np.ndarray, Place | None]] = deque(maxlen=24)
        self._lock = threading.Lock()
        self._memor_updater: SeededMemorUpdater | None = None
        self._stored_cloud_msg: PointCloud2 | None = None
        self._live: np.ndarray | None = None
        self._picture: Image | None = None
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._ready = False
        self._last_fix_t = -math.inf
        self._last_plan_t = -math.inf
        self._last_plan_xyz: np.ndarray | None = None
        self._broadcaster = TransformBroadcaster(self)
        self._buffer = Buffer()
        self._listener = TransformListener(self._buffer, self)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(PointCloud2, "/drone/stored_room_points", latched)
        self.live_cloud_pub = (
            self.create_publisher(PointCloud2, "/drone/live_map_points", latched)
            if self._publish_live_cloud
            else None
        )
        self.plan_pub = self.create_publisher(MarkerArray, "/drone/stored_room_plan", 1)
        self.fix_pub = self.create_publisher(PoseArray, FIX_TOPIC, 1)
        self._stored_cloud_msg = stored_cloud(room)
        self.create_timer(5.0, self._publish_stored_cloud)  # again and again: RViz drops one that comes before the transform
        self.create_timer(0.05, self._publish_transform)  # from the start: RViz draws nothing without start_place
        self.create_subscription(Image, "/camera/image_raw", self._on_picture, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth_mm", self._on_depth, qos_profile_sensor_data)
        self.create_subscription(PoseArray, LIVE_FIX_TOPIC, self._on_live_pose, 1)
        if not self._publish_live_cloud:
            self.create_subscription(PointCloud2, "/drone/live_map_points", self._on_live_cloud, latched)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _on_picture(self, msg: Image) -> None:
        self._picture = msg  # only the newest
        self._wake.set()

    def _on_depth(self, msg: Image) -> None:
        sample = receive_tracking_depth(self, self.bridge, self._gaps, msg)
        if sample is None:
            return
        stamp_s, depth_m = sample
        matched = None
        with self._lock:
            if self._ready and self._recent_solved:
                best = min(self._recent_solved, key=lambda item: abs(item[0] - stamp_s))
                if abs(best[0] - stamp_s) <= 0.04:
                    matched = best
            if matched is not None:
                _, bgr, pose, found_place = matched
                depth_cal = self._gaps.metric_depth(found_place, depth_m)
                self._live_obstacles.update_depth(depth_cal, pose, stamp_s)
                self._publish_live_depth_cloud(bgr, depth_cal, pose, stamp_s)

    def _publish_stored_cloud(self) -> None:
        with self._lock:
            msg = self._stored_cloud_msg
        if msg is not None:
            self.map_pub.publish(msg)

    def _on_memor_merged(self) -> None:
        with self._lock:
            self._plan.way = None
            self._last_plan_t = -math.inf
            self._stored_cloud_msg = stored_cloud(self._plan.room)
        self._publish_stored_cloud()

    def _on_live_cloud(self, msg: PointCloud2) -> None:
        try:
            pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"))
            pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
        except Exception as exc:
            self.get_logger().warn(f"Ignored unreadable live map cloud: {exc!r}")
            return
        stamp_s = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if stamp_s <= 0:
            stamp_s = self.get_clock().now().nanoseconds * 1e-9
        with self._lock:
            self._latest_live_cloud = (stamp_s, pts)
            if self._ready and self._bridge.settled and self._bridge.align is not None:
                self._live_obstacles.update(
                    self._plan.room, pts, self._bridge.align, self._bridge.generation, stamp_s
                )

    def _on_live_pose(self, msg: PoseArray) -> None:
        decoded = decode_live_pose(msg)
        if decoded is None:
            return
        stamp_s, generation, camera = decoded
        with self._lock:
            prev_gen = self._bridge.generation
            bridged = self._bridge.observe_live(stamp_s, generation, camera)
            if prev_gen is not None and generation != prev_gen:
                self._live_obstacles.clear()
                self._latest_live_cloud = None
            if not self._ready or bridged is None or stamp_s <= self._last_fix_t:
                return
            self._publish_fix(msg.header.stamp, stamp_s, bridged, source="live")

    def _publish_fix(
        self, stamp_msg, stamp_s: float, camera: np.ndarray, *, source: str
    ) -> None:
        need_plan = (
            self._plan.way is None
            or stamp_s - self._last_plan_t >= _PLAN_EVERY_S
            or self._last_plan_xyz is None
            or float(np.linalg.norm(camera[:3, 3] - self._last_plan_xyz)) > 0.15
        )
        if need_plan:
            self._plan.at(camera)
            self._last_plan_t = stamp_s
            self._last_plan_xyz = camera[:3, 3].copy()
        wp = self._plan.waypoint_3d(camera)
        target = None if wp is None else (wp[0], wp[1])
        target_z = float(min(max(camera[2, 3], _CRUISE_Z[0]), _CRUISE_Z[1])) if wp is None else wp[2]
        clearance, push = self._live_obstacles.clearance_and_push(
            self._plan.room, camera[:3, 3], stamp_s
        )
        self.fix_pub.publish(
            fix_message(
                stamp_msg,
                camera,
                target,
                target_z=target_z,
                clearance=clearance,
                push=push,
                source=source,
            )
        )
        self._last_fix_t = stamp_s

    def _publish_live_depth_cloud(
        self, bgr: np.ndarray, depth_m: np.ndarray, camera_in_room: np.ndarray, stamp_s: float
    ) -> None:
        if self.live_cloud_pub is None or stamp_s - self._last_live_cloud_pub < 0.45:
            return
        pts, cols = live_depth_points(bgr, depth_m, camera_in_room)
        if len(pts) == 0:
            return
        self._live_rgbd_frames.append((stamp_s, pts, cols))
        while self._live_rgbd_frames and stamp_s - self._live_rgbd_frames[0][0] > 8.0:
            self._live_rgbd_frames.popleft()
        all_pts = np.concatenate([p for _, p, _ in self._live_rgbd_frames], axis=0)
        all_cols = np.concatenate([c for _, _, c in self._live_rgbd_frames], axis=0)
        all_pts, all_cols = voxel_downsample(all_pts, all_cols, voxel_m=0.05)
        cloud = room_cloud(all_pts @ _OPTICAL_TO_LINK, all_cols, Time().to_msg())
        cloud.header.frame_id = ROOM_FRAME
        self.live_cloud_pub.publish(cloud)
        self._last_live_cloud_pub = stamp_s

    def _track_gap(
        self, msg: Image, seconds: float, bgr: np.ndarray, depth_sample: tuple[np.ndarray | None, float]
    ) -> tuple[np.ndarray, float] | None:
        raw_depth, depth_dt = depth_sample
        local, flow, depth = self._gaps.recover(self._plan.room, seconds, bgr, raw_depth)
        if self._memor_updater is not None:
            self._memor_updater.consider(bgr, seconds, local, 0)
        with self._lock:
            if local is not None:
                self._record_depth_pose(seconds, bgr, local, None, depth, depth_dt)
            return self._gap_fix(msg, seconds, local, flow)

    def _gap_fix(
        self, msg: Image, seconds: float, local: np.ndarray | None, flow: np.ndarray | None
    ) -> tuple[np.ndarray, float] | None:
        # Flow may supply a temporary pose. It must never seed the map, depth scaling or another bridge.
        pose = local if local is not None else self._bridge.pose_near(seconds)
        if pose is None:
            pose = flow
        if pose is not None:
            if seconds > self._last_fix_t:
                self._publish_fix(msg.header.stamp, seconds, pose, source="live")
            return pose, seconds
        if seconds > self._last_fix_t:
            self.fix_pub.publish(fix_message(msg.header.stamp, None, None))
            self._last_fix_t = seconds
        return None

    def _match(self, msg: Image, *, allow_global: bool) -> tuple[np.ndarray, float] | None:
        stamp = Time.from_msg(msg.header.stamp)
        seconds = stamp.nanoseconds * 1e-9
        bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        with self._lock:
            found = self._plan.room.follow(bgr, seconds, allow_global=allow_global)
        # Depth for LocalXFeatBridge anchoring can tolerate up to 0.25 s lag; RViz & LiveObstacleMap
        # project exact-frame (<=40 ms) matched depth inside _on_depth() when MoGe-2 finishes that frame.
        depth_sample = self._gaps.depth_near(seconds)
        if found is None:
            return self._track_gap(msg, seconds, bgr, depth_sample)
        raw_depth, depth_dt = depth_sample
        depth = self._anchor_trackers(seconds, bgr, found, raw_depth)
        with self._lock:
            self._bridge.anchor(seconds, found.matrix)
            self._record_depth_pose(seconds, bgr, found.matrix, found, depth, depth_dt)
            if seconds > self._last_fix_t:
                self._publish_fix(msg.header.stamp, seconds, found.matrix, source="memor")
        self._attach(found.matrix, stamp)  # display TF can block, send the fix first
        return found.matrix, seconds

    def _anchor_trackers(
        self, seconds: float, bgr: np.ndarray, found: Place, raw_depth: np.ndarray | None
    ) -> np.ndarray | None:
        depth = self._gaps.anchor(self._plan.room, seconds, bgr, found, raw_depth)
        if self._memor_updater is not None:
            self._memor_updater.consider(bgr, seconds, found.matrix, found.points)
        return depth

    def _record_depth_pose(
        self,
        seconds: float,
        bgr: np.ndarray,
        pose: np.ndarray,
        found: Place | None,
        depth: np.ndarray | None,
        depth_dt: float,
    ) -> None:
        self._recent_solved.append((seconds, bgr, pose, found))
        if depth is not None and depth_dt <= 0.04:
            self._live_obstacles.update_depth(depth, pose, seconds)
            self._publish_live_depth_cloud(bgr, depth, pose, seconds)
            return
        if found is None or self._latest_live_cloud is None or not self._bridge.settled or self._bridge.align is None:
            return
        cloud_t, cloud_pts = self._latest_live_cloud
        self._live_obstacles.update(cloud_pts, self._bridge.align, self._bridge.generation, cloud_t)

    def _worker(self) -> None:
        room = self._plan.room
        try:
            room.find(room.pictures[0])  # learns all map pictures
            room.space()  # precompute occupancy & wall-clearance distance transform before flight
        except Exception as exc:
            self.get_logger().error(f"No place in the stored room: {exc}")
            return
        with self._lock:
            self._ready = True
        self.get_logger().info("Stored room ready")
        if self._bg_memor_enabled:
            from pathlib import Path

            latent_path = mlx_latent_path_for(Path(self._room_path)) if self._room_path is not None else None
            self._memor_updater = SeededMemorUpdater(
                room,
                self._lock,
                on_merged=self._on_memor_merged,
                log=self.get_logger().info,
                latent_path=latent_path,
            )
            self._memor_updater.start()
        self._track_room()

    def _track_room(self) -> None:
        place, seen_at = None, 0.0
        last_run = last_global = last_marker = 0.0
        while not self._stopping.is_set():
            now_s = self.get_clock().now().nanoseconds * 1e-9
            locked = place is not None and (now_s - seen_at) < _LOST_S
            cadence = (
                _TRACK_EVERY_S if locked or self._bridge.anchored or self._gaps.local.fresh(now_s) else _SEARCH_EVERY_S
            )
            wait_s = max(0.0, cadence - (time.monotonic() - last_run))
            if wait_s > 0 and self._stopping.wait(wait_s):
                return
            if self._picture is None:
                self._wake.wait(timeout=_MARKER_EVERY_S)
                self._wake.clear()
                if self._stopping.is_set():
                    return
            msg, self._picture = self._picture, None
            now_mono = time.monotonic()
            now = self.get_clock().now()
            try:
                if msg is not None:
                    last_run = now_mono
                    allow_global = (not locked) or (now_mono - last_global >= _GLOBAL_EVERY_S)
                    if allow_global:
                        last_global = now_mono
                    if (match := self._match(msg, allow_global=allow_global)) is not None:
                        place, seen_at = match
                if now_mono - last_marker >= _MARKER_EVERY_S:
                    last_marker = now_mono
                    with self._lock:
                        self.plan_pub.publish(
                            room_markers(place, now.nanoseconds * 1e-9 - seen_at, self._plan)
                        )
            except Exception as exc:
                if self._stopping.is_set() or not rclpy.ok():
                    return
                if msg is not None:
                    self.fix_pub.publish(fix_message(msg.header.stamp, None, None))
                self.get_logger().error(f"Stored room skipped a picture: {exc!r}")

    def _attach(self, place: np.ndarray, stamp: Time) -> None:
        with self._lock:
            align = self._bridge.align
        if align is not None:  # the same picture placed in both maps; the way below drifts while the live map is lost
            self._live = align @ np.linalg.inv(_OPTICAL_TO_LINK_4X4)
            return
        # Only the separate live mapper broadcasts room_map -> odom. Waiting for
        # this display-only transform in stored-room mode stalls tracking on every fix.
        if self._publish_live_cloud or self._bg_memor_enabled:
            return
        try:
            seen = self._buffer.lookup_transform(MAP_FRAME, CAMERA_FRAME, stamp, Duration(seconds=0.4)).transform
        except TransformException:
            return
        p, q = seen.translation, seen.rotation
        camera = place @ np.linalg.inv(_OPTICAL_TO_LINK_4X4)
        self._live = live_in_room(camera, _matrix((p.x, p.y, p.z), (q.x, q.y, q.z, q.w)), self._live)

    def _publish_transform(self) -> None:
        board = _matrix((2.0, 0.0, 0.0), Rotation.from_euler("z", -90, degrees=True).as_quat())
        # until it is found the live map is drawn at the place where the drone usually starts
        live = np.linalg.inv(board) if self._live is None else self._live
        stamp = self.get_clock().now().to_msg()
        self._broadcaster.sendTransform([_transform(START_FRAME, ROOM_FRAME, board, stamp), _transform(ROOM_FRAME, MAP_FRAME, live, stamp)])

    def destroy_node(self) -> None:
        self._stopping.set()
        self._wake.set()
        if self._memor_updater is not None:
            self._memor_updater.stop()
        self._thread.join(timeout=5.0)
        super().destroy_node()


def main() -> None:
    rclpy.init()
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    publish_live = "--publish-live-cloud" in sys.argv[1:]
    bg_memor = "--live-memor-bg" in sys.argv[1:]
    node = RoomMapRos(
        RoomMap.load(args[0]),
        publish_live_cloud=publish_live,
        bg_memor=bg_memor,
        room_path=args[0],
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:  # Ctrl-C can also show up as one of several ROS errors
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

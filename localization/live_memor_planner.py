"""Board calibration and floor-aligned frontier planning for a new Memor room.

Use LiveMemorPlanner.rebuild during bootstrap, then call extension to keep the
calibrated frame fixed during causal batches. Only the planner mutates its route state.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
import threading
import time

import numpy as np
from visualization_msgs.msg import MarkerArray

from board_hold import SQUARE_M
from localization.map_frames import _OPTICAL_TO_LINK_4X4
from localization.room_map import Place, RoomMap, align_memor_frame
from localization.room_map_tracking import RoomPoseBridge
from localization.room_map_ros import Discovery, _CRUISE_Z, _PLAN_EVERY_S, live_in_room, room_markers
from localization.seeded_memor import SeededMemorUpdater

ALIGNMENT_VIEWS = 6
AlignedViews = list[tuple[np.ndarray, np.ndarray, np.ndarray]]


class LiveMemorPlanner:
    """Scales live Memor keyframes from checkerboard views and runs live Discovery frontier planning."""

    def __init__(self, *, square_m: float = SQUARE_M, min_boards: int = 2) -> None:
        self.gaps = RoomPoseBridge()
        self._lock = threading.Lock()
        self._square_m = square_m
        self._min_boards = min_boards
        self._size: float | None = None
        self._world: np.ndarray | None = None
        self._on_floor = False  # the room frame stands on a floor that was seen, not on a guessed one
        self._room: RoomMap | None = None
        self._plan: Discovery | None = None
        self._seen_spots: list[tuple[float, float]] = []
        self._last_plan_t = -math.inf
        self._last_plan_xyz: np.ndarray | None = None
        self._live_tf: np.ndarray | None = None

    @property
    def calibrated(self) -> bool:
        with self._lock:
            return self._room is not None and self._plan is not None

    @property
    def live_tf(self) -> np.ndarray | None:
        with self._lock:
            return None if self._live_tf is None else self._live_tf.copy()

    def _board_transform(
        self, pictures: list[np.ndarray], depths: list[np.ndarray], places: list[np.ndarray]
    ) -> tuple[float, np.ndarray, np.ndarray] | None:
        # Fit scale and floor alignment near the board so bent far-room views cannot re-tilt
        # stored_room (in a test flight the far room swung 0.44 -> 1.31 m in z).
        if len(pictures) < self._min_boards:
            return None
        stops = dict.fromkeys((min(len(pictures), ALIGNMENT_VIEWS), len(pictures)))
        for need_floor, stop in ((need_floor, stop) for need_floor in (True, False) for stop in stops):
            try:
                alignment = align_memor_frame(
                    pictures[:stop],
                    depths[:stop],
                    places[:stop],
                    self._square_m,
                    min_boards=self._min_boards,
                    cameras_above_floor=True,
                    need_floor=need_floor,
                )
                self._on_floor = need_floor
                return alignment
            except ValueError:
                continue
        return None

    def rebuild(self, pictures: list[np.ndarray], depths: list[np.ndarray], places: list[np.ndarray]) -> RoomMap | None:
        """Fit a floor-up metric room during bootstrap, e.g. planner.rebuild(*tracker.snapshot())."""
        size, world = self._size, self._world
        # The tracker holds the first ALIGNMENT_VIEWS views in place. Fitting the room again for every new picture moved
        # it under the drone by up to 0.9 m. But in front of the board there is often no floor in view, and a guessed one
        # is up to 0.2 m too high: then the first floor that is seen still counts.
        if world is None or not self._on_floor or len(self._room.places) < ALIGNMENT_VIEWS:
            alignment = self._board_transform(pictures, depths, places)
            if alignment is None:
                return None
            size, world, sizes = alignment
            low, high = np.percentile(sizes, [10, 90]) / np.median(sizes)
            if high - low > 0.25:
                return None
        scaled_depths = np.asarray(depths, dtype=np.float32) * float(size)
        scaled_places = np.asarray(places, dtype=float).copy()
        scaled_places[:, :3, 3] *= float(size)
        room = RoomMap(np.asarray(pictures), scaled_depths, world @ scaled_places)
        room.space()
        self._install_room(room, size, world)
        return room

    def _install_room(self, room: RoomMap, size: float, world: np.ndarray) -> None:
        plan = Discovery(room)
        with self._lock:
            # Preserve openings already visited during earlier live keyframes.
            for opening in room.openings():
                if any(math.dist(opening.spot, spot) < 0.4 for spot in self._seen_spots):
                    plan.seen.append(opening)
            self._size = float(size)
            self._world = world
            self._room = room
            self._plan = plan
            self._last_plan_t = -math.inf
            self._last_plan_xyz = None

    def to_stored_room(self, camera_in_live: np.ndarray) -> np.ndarray | None:
        """Map a live pose to floor-up metres, e.g. planner.to_stored_room(camera)."""
        with self._lock:
            size, world = self._size, self._world
        if size is None or world is None:
            return None
        scaled = np.asarray(camera_in_live, dtype=float).copy()
        scaled[:3, 3] *= size
        in_room = world @ scaled
        if not np.isfinite(in_room).all() or not 0 < in_room[2, 3] < 2.6 or -in_room[2, 1] < 0.8:
            return None
        return in_room

    def to_live_frame(self, poses: np.ndarray) -> np.ndarray:
        """Invert the fixed board transform, e.g. planner.to_live_frame(room.places)."""
        if self._world is None or self._size is None:
            raise ValueError(f"Got scale={self._size}, expected a calibrated room transform")
        live = np.linalg.inv(self._world) @ poses
        live[..., :3, 3] /= self._size
        return live

    def bridge_pose(self, features: RoomMap, seconds: float, bgr: np.ndarray, match: Place | None) -> np.ndarray | None:
        """Bridge short gaps after bootstrap, e.g. planner.bridge_pose(tracker_room, t, image, match)."""
        depth, _ = self.gaps.depth_near(seconds)
        if match is None:
            local, flow, _ = self.gaps.recover(features, seconds, bgr, depth)
            fallback = local if local is not None else flow
            return None if fallback is None else self.to_live_frame(fallback)
        # XFeat landmarks use the optical tracking frame. Flow and local PnP require floor-up metres.
        pose = self.to_stored_room(match.matrix)
        if pose is not None and self._size is not None:
            z = match.inlier_depths
            metric = match._replace(matrix=pose, inlier_depths=None if z is None else z * self._size)
            self.gaps.anchor(features, seconds, bgr, metric, depth)
        return None

    def _refresh_route(self, plan: Discovery, in_room: np.ndarray, stamp_s: float) -> None:
        if (
            plan.way is not None
            and stamp_s - self._last_plan_t < _PLAN_EVERY_S
            and self._last_plan_xyz is not None
            and np.linalg.norm(in_room[:3, 3] - self._last_plan_xyz) <= 0.15
        ):
            return
        plan.at(in_room)
        self._last_plan_t = stamp_s
        self._last_plan_xyz = in_room[:3, 3].copy()
        for opening in plan.seen:
            if not any(math.dist(opening.spot, spot) < 0.4 for spot in self._seen_spots):
                self._seen_spots.append(opening.spot)

    def guidance(
        self, camera_in_live: np.ndarray, stamp_s: float
    ) -> tuple[np.ndarray, tuple[float, float] | None, float, float, tuple[float, float]] | None:
        """Return pose, target and clearance, e.g. planner.guidance(camera, stamp_s)."""
        in_room = self.to_stored_room(camera_in_live)
        if in_room is None:
            return None
        with self._lock:
            room, plan = self._room, self._plan
            if room is None or plan is None:
                return None
            self._refresh_route(plan, in_room, stamp_s)
            wp = plan.waypoint_3d(in_room)
            target = None if wp is None else (wp[0], wp[1])
            target_z = float(np.clip(in_room[2, 3], *_CRUISE_Z)) if wp is None else wp[2]
            clearance, push = room.clearance_and_push(in_room[:3, 3])
            link = np.linalg.inv(_OPTICAL_TO_LINK_4X4)
            self._live_tf = live_in_room(in_room @ link, camera_in_live @ link, self._live_tf)
            return in_room, target, target_z, clearance, push

    def markers(self, place_in_room: np.ndarray | None, lost_s: float) -> MarkerArray | None:
        """Draw the current route, e.g. planner.markers(camera, lost_s=0.1)."""
        with self._lock:
            if self._plan is None:
                return None
            return room_markers(place_in_room, lost_s, self._plan)

    def extension(
        self,
        count: int,
        append: Callable[[AlignedViews], AlignedViews],
        publish: Callable[[RoomMap], None] | None,
        log: Callable[[str], None] | None = None,
    ) -> SeededMemorUpdater:
        """Freeze the board frame, e.g. planner.extension(tracker.num_keyframes, tracker.append_aligned, publish)."""
        room, size = self._room, self._size
        if room is None or self._world is None or size is None or len(room.places) != count:
            raise ValueError(f"Got {0 if room is None else len(room.places)} calibrated views, expected {count}")

        def merge(views: AlignedViews) -> None:
            # The tracker fits all views to each other first, in the original tracking frame.
            views = append([(picture, depth / size, self.to_live_frame(pose)) for picture, depth, pose in views])
            pictures, depths, places = (np.asarray(part) for part in zip(*views))
            places[:, :3, 3] *= size
            places = self._world @ places
            if (np.linalg.norm(places[: len(room.places), :3, 3] - room.places[:, :3, 3], axis=1) > 0.10).any():
                self.gaps = RoomPoseBridge()  # its places were in the old map
            grown = RoomMap(pictures, depths * np.float32(size), places)
            grown.space()  # up to a second; the drone keeps its way in the old room until then
            with self._lock:
                vars(room).update(vars(grown))
                if self._plan is not None:
                    self._plan.way = None
                    self._last_plan_t = -math.inf
            if publish is not None:
                publish(room)

        return SeededMemorUpdater(room, self._lock, log=log, merge=merge)

    def save(self, directory: Path) -> str:
        """Export the accepted full room after compression, e.g. planner.save(run_dir)."""
        if self._room is None:
            raise ValueError("Got no calibrated room, expected a board-aligned live map")
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / time.strftime("room_%Y%m%d-%H%M%S.npz")
        temporary = target.with_name("." + target.name)
        self._room.save(temporary)
        temporary.replace(target)
        return target.name

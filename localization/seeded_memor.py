"""Grow a RoomMap in quiet MLX batches. Call SeededMemorUpdater.start, consider and stop.

Standalone mapping calls adopt_live_prefix and run_batches on its existing worker.
Only the verified offline room is cached for the next flight. Unverified live views
stay in memory until the flight recording passes the offline board checks.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from localization.memor_alignment import apply_sim3_pose, fit_rigid_with_scale, ransac_umeyama_sim3
from localization.memor_latent import matching_mlx_cache
from localization.room_map import LOW, RoomMap

if TYPE_CHECKING:
    from localization.live_memor_ros import LiveMemorClient

Frame = tuple[float, np.ndarray, np.ndarray | None]
Views = list[tuple[int, float, np.ndarray, np.ndarray]]
Aligned = list[tuple[np.ndarray, np.ndarray, np.ndarray]]
Transform = tuple[float, np.ndarray, float]


def _anchor_depth_scale(rebuilt_depths: list[np.ndarray], stored_depths: list[np.ndarray]) -> float | None:
    """Exact metric scale from comparing rebuilt anchor depths directly against stored Memor anchor depths."""
    view_ratios = []
    for reb, sto in zip(rebuilt_depths, stored_depths):
        if reb is None or reb.size == 0 or sto is None or sto.size == 0:
            continue
        reb_r = (
            cv2.resize(reb, (sto.shape[1], sto.shape[0]), interpolation=cv2.INTER_NEAREST)
            if reb.shape != sto.shape
            else reb
        )
        valid = np.isfinite(reb_r) & np.isfinite(sto) & (reb_r > 0.2) & (sto > 0.2) & (sto < 5.0)
        if int(valid.sum()) >= 100:
            view_ratios.append(float(np.median(sto[valid] / reb_r[valid])))
    if len(view_ratios) < 3:
        return None
    scale = float(np.median(view_ratios))
    return scale if math.isfinite(scale) and 0.05 < scale < 50.0 else None


def _fit_anchors(decoded: Views, poses: np.ndarray, depths: np.ndarray) -> Transform | None:
    src = np.stack([view[3] for view in decoded[: len(poses)]])
    fit = ransac_umeyama_sim3(src, poses, min_inliers=max(3, len(poses) // 2 + 1))
    if fit is None:
        return None
    scale, rigid, residual, _ = fit
    predicted = apply_sim3_pose(scale, rigid, src)
    good = np.linalg.norm(predicted[:, :3, 3] - poses[:, :3, 3], axis=1) <= 0.22
    indices = np.flatnonzero(good)
    # Use only freshly decoded base depths. Earlier live estimates must not compound drift.
    metric = _anchor_depth_scale([decoded[i][2] for i in indices], [depths[i] for i in indices])
    if metric is not None:
        fixed = fit_rigid_with_scale(src[good], poses[good], metric)
        if fixed is not None and fixed[1] <= 0.22:
            return metric, *fixed
    return (scale, rigid, residual) if residual <= 0.22 else None


def _airborne(
    view: tuple[int, float, np.ndarray, np.ndarray], frame: Frame, fit: Transform
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    _, _, depth, raw_pose = view
    _, picture, verified = frame
    scale, rigid, _ = fit
    pose = apply_sim3_pose(scale, rigid, raw_pose)
    if not np.isfinite(pose).all() or not (LOW < pose[2, 3] < 2.2):
        return None
    if -pose[2, 1] <= math.cos(math.radians(35)):
        return None
    if verified is not None and np.linalg.norm(pose[:3, 3] - verified[:3, 3]) > 0.45:
        return None
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return None
    return picture, np.where(valid, depth * scale, 0).astype(np.float32), pose


class SeededMemorUpdater:
    """Extend a cached room while retaining all existing XFeat landmarks and voxel votes."""

    SEED_CHUNK_VIEWS = 36
    MAX_LIVE_VIEWS = 60
    WINDOW_S = 2.5
    FIRST_BATCH_VIEWS = 3
    BATCH_VIEWS = 6
    MAX_WAIT_S = 14.0
    COOLDOWN_S = 8.0
    MIN_CORNERS = 40
    NOVEL_DIST_M = 0.35
    NOVEL_TURN_DEG = 22.0

    def __init__(
        self,
        room: RoomMap,
        lock: threading.Lock,
        on_merged: Callable[[], None] | None = None,
        log: Callable[[str], None] | None = None,
        *,
        latent_path: Path | None = None,
        merge: Callable[[Aligned], None] | None = None,
    ) -> None:
        self._room, self._lock = room, lock
        self._on_merged, self._log = on_merged, log
        self._latent_path, self._merge_views = latent_path, merge
        # RoomMap appends by replacing arrays, so the original prefix remains immutable.
        self._pictures, self._poses, self._depths = room.pictures, room.places, room.depths
        self._anchors = list(range(len(room.places)))  # views the worker still decodes
        self._stopping, self._wake = threading.Event(), threading.Event()
        self._ready = False
        self._win_start = -math.inf
        self._best: tuple[float, Frame] | None = None
        self._sharpness: deque[float] = deque(maxlen=14)
        self._pending: list[Frame] = []
        self._first_pending = self._last_extend = -math.inf
        self._consumed = 0
        self._capacity: int | None = None
        self._frame_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def ready(self) -> bool:
        """Indicate when collection can start, e.g. if updater.ready."""
        return self._ready and self._remaining > 0 and not self._stopping.is_set()

    @property
    def _remaining(self) -> int:
        budget = self.MAX_LIVE_VIEWS if self._capacity is None else min(self._capacity, self.MAX_LIVE_VIEWS)
        return budget - self._consumed

    def start(self) -> None:
        """Warm the stored prefix in the background, e.g. updater.start()."""
        if len(self._pictures) >= 3:
            self._thread.start()

    def stop(self) -> None:
        """Stop collecting and release the worker, e.g. updater.stop()."""
        self._stopping.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def _report(self, message: str) -> None:
        if self._log is not None:
            self._log(message)

    def _novel(self, pose: np.ndarray) -> bool:
        with self._lock:
            places = self._room.places
        distances = np.linalg.norm(places[:, :3, 3] - pose[:3, 3], axis=1)
        cosine = places[:, :3, 2] @ pose[:3, 2]
        close = (distances < self.NOVEL_DIST_M) & (cosine > math.cos(math.radians(self.NOVEL_TURN_DEG)))
        return not bool(close.any())

    def _commit_window(self) -> None:
        if self._best is None:
            return
        _, frame = self._best
        self._best = None
        self._win_start = -math.inf
        with self._frame_lock:
            if len(self._pending) >= min(self.BATCH_VIEWS, self._remaining):
                return
            if not self._pending:
                self._first_pending = time.monotonic()
            self._pending.append(frame)
        self._wake.set()

    def consider(self, bgr: np.ndarray, stamp_s: float, pose_in_room: np.ndarray | None, inliers: int) -> bool:
        """Keep the sharpest novel frame per window, e.g. updater.consider(bgr, seconds, pose, 30)."""
        if not self.ready:
            return False
        # Promote a finished window even if the drone has stopped moving.
        if stamp_s - self._win_start >= self.WINDOW_S:
            self._commit_window()
        if pose_in_room is not None and inliers >= 28 and not self._novel(pose_in_room):
            return False
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        # Compared with the last pictures: a fixed 28 let only 5 % of a dim room through, and its map did not grow
        # (measured in a test flight).
        self._sharpness.append(sharp)
        if sharp < 0.8 * float(np.median(self._sharpness)) or (self._best is not None and sharp <= self._best[0]):
            return False
        corners = cv2.goodFeaturesToTrack(gray, 60, 0.01, 8)
        if corners is None or len(corners) < self.MIN_CORNERS:
            return False
        if self._best is None:
            self._win_start = stamp_s
        known = None if pose_in_room is None or inliers < 20 else pose_in_room.copy()
        self._best = sharp, (stamp_s, bgr.copy(), known)
        return True

    def _take_batch(self, now: float) -> list[Frame]:
        with self._frame_lock:
            if now - self._last_extend < self.COOLDOWN_S:
                return []
            size = self.FIRST_BATCH_VIEWS if not self._consumed else self.BATCH_VIEWS
            size = min(size, self._remaining)
            if len(self._pending) < size and (len(self._pending) < 2 or now - self._first_pending < self.MAX_WAIT_S):
                return []
            batch, self._pending = self._pending[:size], self._pending[size:]
            self._first_pending = now if self._pending else -math.inf
            return batch

    def apply_latent_extension(self, decoded: Views, batch: list[Frame]) -> int:
        """Append new airborne views in the stored frame, e.g. updater.apply_latent_extension(reply, batch)."""
        start = len(self._poses) + self._consumed
        end = start + len(batch)
        if not batch or len(decoded) != end or any(v[0] != i for i, v in enumerate(decoded)):
            raise ValueError(f"Got {len(decoded)} decoded views, expected ordered indices 0..{end-1}")
        if [v[1] for v in decoded[start:]] != [frame[0] for frame in batch]:
            raise ValueError(f"Got stamps {[v[1] for v in decoded[start:]]}, expected {[f[0] for f in batch]}")
        # The worker already consumed these slots, even if every pose fails alignment.
        self._consumed += len(batch)
        fit = _fit_anchors(decoded, self._poses, self._depths)
        if fit is None:
            self._report("Skipped batch because the stored camera poses disagree")
            return 0
        accepted = [_airborne(view, frame, fit) for view, frame in zip(decoded[start:], batch)]
        return self._merge([v for v in accepted if v is not None], fit[2])

    def _merge(self, views: Aligned, residual: float) -> int:
        if not views or self._stopping.is_set():
            return 0
        if self._merge_views is not None:
            self._merge_views(views)
        with self._lock:
            if self._merge_views is None:
                self._room.append_views(views)
            else:
                self._poses = self._room.places[self._anchors]  # fitting the views moved the anchors too
            count = len(self._room.places)
        self._report(f"Memor appended {len(views)} views, {count} total, anchor error {residual:.3f} m")
        if self._on_merged is not None:
            self._on_merged()
        return len(views)

    def _load_prefix(self, client: LiveMemorClient) -> int:
        if self._latent_path is None:
            return 0
        match = matching_mlx_cache(self._latent_path, self._pictures)
        if match is None:
            return 0
        path, count = match
        try:
            restored = client.load_latent(path)
        except RuntimeError as exc:
            self._report(f"Cannot restore {path.name}, encoding stored views again ({exc})")
            return 0
        if restored != count:
            self._report(f"Cache has {restored} views, expected {count}. Rebuilding.")
            return 0
        self._report(f"Restored {count} MLX views from {path.name}")
        return count

    def _encode_missing(self, client: LiveMemorClient, count: int) -> None:
        while count < len(self._pictures) and not self._stopping.is_set():
            end = min(len(self._pictures), count + (16 if count else self.SEED_CHUNK_VIEWS))
            encode = client.extend_batch if count else client.seed
            stamps = list(map(float, range(count, end)))
            result = encode(list(self._pictures[count:end]), stamps)
            # A compressed prefix has fewer decoded cameras than source images.
            if [view[1] for view in result[-len(stamps) :]] != stamps:
                raise ValueError(f"Prepared {len(result)} views, expected final source stamps {stamps}")
            count = end

    def _prepare(self, client: LiveMemorClient) -> None:
        info = client.wait_ready()
        if not str(info.get("backend")).startswith("mlx"):
            raise RuntimeError(f"Got {info.get('backend')}, expected MLX for background extension")
        count = self._load_prefix(client)
        self._encode_missing(client, count)
        if self._stopping.is_set():
            return
        changed = self._consolidate(client)
        if self._latent_path is not None and (count != len(self._pictures) or changed) and not self._stopping.is_set():
            try:
                client.save_latent(self._latent_path)
            except RuntimeError as exc:
                self._report(f"Cannot save MLX cache ({exc}). Continuing in memory.")

    def _consolidate(self, client: LiveMemorClient) -> bool:
        total = len(self._pictures)
        poses, depths = self._room.places[:total], self._room.depths[:total]
        active, changed = client.consolidate(poses, depths)
        if len(active) < 3 or active != sorted(set(active)) or active[0] != 0 or active[-1] >= total:
            raise ValueError(f"Got {active}, expected at least three ordered source indices in [0, {total})")
        self._anchors = active
        self._poses, self._depths = poses[active], depths[active]
        return changed

    def adopt_live_prefix(self, client: LiveMemorClient, capacity: int) -> None:
        """Continue an already encoded live room, e.g. updater.adopt_live_prefix(client, 84)."""
        if self._ready or self._consumed or capacity < len(self._pictures):
            raise ValueError(
                f"Got capacity={capacity}, consumed={self._consumed}, expected a fresh worker with room for {len(self._pictures)} views"
            )
        self._consolidate(client)
        # MLX compacts latent rows while XFeat keeps every original RGB reference.
        self._capacity = capacity - len(self._poses)
        self._ready = True

    def run_batches(self, client: LiveMemorClient, busy: threading.Event | None = None) -> None:
        """Serve the live MLX worker on its owning thread, e.g. updater.run_batches(client, busy)."""
        self._ready = True
        self._report(f"Background Memor ready with {len(self._poses)} anchors for {len(self._pictures)} stored views")
        try:
            while self.ready:
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                batch = self._take_batch(time.monotonic())
                if batch and not self._stopping.is_set():
                    self._extend(client, batch, busy)
        finally:
            self._ready = False

    def _extend(self, client: LiveMemorClient, batch: list[Frame], busy: threading.Event | None) -> None:
        if busy is not None:
            busy.set()
        try:
            decoded = client.extend_batch([bgr for _, bgr, _ in batch], [st for st, _, _ in batch])
            self.apply_latent_extension(decoded, batch)
            self._last_extend = time.monotonic()
        finally:
            if busy is not None:
                busy.clear()

    def _run(self) -> None:
        from localization.live_memor_ros import LiveMemorClient

        client = None
        try:
            client = LiveMemorClient(max_views=len(self._pictures) + self.MAX_LIVE_VIEWS)
            self._prepare(client)
            self.run_batches(client)
        except Exception as exc:
            # After an incomplete worker reply the view indices are unknown. Retain the last good map.
            self._report(f"Background Memor stopped, continuing with stored room ({exc!r})")
        finally:
            self._ready = False
            if client is not None:
                client.close()

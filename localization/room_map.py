"""A finished room map: where can the drone fly, where is it, and what has it not seen yet?

RoomMap.load(file), then route(start, goal), find(bgr) and discover(start).
Trackers use sample_depth and world_landmarks to lift observations, then solve_landmarks for camera poses.
The map comes from recorded flights through Memor, after landing: memor_worker.py. Its size comes from the board.
World: metres, z up from the floor, y towards the board's wall, x to the right along it, origin on the floor below the board.
Nothing here steers the drone.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import NamedTuple

import torch  # before cv2, see perception/depth_bridge.py
import cv2
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from board_hold import BoardFinder

_LENS = np.array([[845.0, 0, 320], [0, 845.0, 180], [0, 0, 1]])
_BEND = np.array([0.14, 0, 0, 0])
_K = cv2.getOptimalNewCameraMatrix(_LENS, _BEND, (640, 360), 0)[0]  # straightened, no black rims
_STRAIGHTEN = cv2.initUndistortRectifyMap(_LENS, _BEND, None, _K, (640, 360), cv2.CV_16SC2)
GRID = (9, 6)  # inner corners of the board
_XFEAT = Path(__file__).resolve().parent / "third_party" / "xfeat"  # install_room_map.sh
FEATURES, ALIKE = 1500, 0.80  # per picture; cosine of a pair
# chance pairs from all map pictures together outvote the right ones: up to 1.6 m wrong on a drawn room, with 6 a few cm.
# Below 20 pairs 8 of 10 places were more than 0.7 m wrong in a test flight.
# Trying top-2, top-3, then top-6 views prevents weaker views from diluting the inlier share while rejecting single-view flips.
BEST, LEAST, SHARE, REPROJ_PX = 6, 20, 0.08, 6.0  # map pictures used; pairs, share, and PnP reprojection px
SUBSETS = (2, 3, BEST)
# Memor's map pictures lie some cm beside each other, and 1 cm at 1.4 m is 6 px. The pairs within REPROJ_PX are then only a
# chance part of the right ones: on flat things they fitted a camera turned by 10-17 deg and 0.3-0.8 m off just as well.
# So they only find the place, and all pairs settle it: the weight falls to 0 at SPREAD_M, or at TIMES the median distance.
SPREAD_M, TIMES, ROUNDS = 0.10, 4.0, 5
FAST, WOBBLE, FORGET_S = 1.0, 0.15, 2.0  # m/s and m a place may be from the last one, and for how long that counts
FAST_DEG, WOBBLE_DEG = 90.0, 25.0  # deg/s and deg heading step allowed between consecutive fixes

CELL = 0.05  # m
LOW, HIGH = 0.4, 1.6  # m above the floor, where it may fly
SLICE_HALF_M = 0.25  # drone body + vertical margin: obstacles are checked in [z - 0.25, z + 0.25]
ROOM_M = 0.25  # to the nearest thing: 0.08 for half the drone, the rest for errors of the map and its place in it
UNSEEN_M = 0.10  # to space no picture has looked into
HALF_VIEW = math.radians(19)  # of the camera, sideways
OPENING_M, LOOK_M = 0.25, 1.2  # an opening to unseen space worth a visit: how wide, and from how far to look into it


class Place(NamedTuple):
    matrix: np.ndarray  # camera to world
    points: int  # features that agree
    inlier_pixels: np.ndarray | None = None  # (k, 2) RANSAC inlier 2D pixels in straightened 640x360
    inlier_depths: np.ndarray | None = None  # (k,) true camera-frame Z depth (m) of each inlier


def solve_landmarks(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    *,
    least: int = LEAST,
    share: float = SHARE,
    reproj: float = REPROJ_PX,
    check_upright: bool = True,
    voters: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> Place | None:
    """Recover a camera from verified correspondences, e.g. solve_landmarks([(world_xyz, pixels)]).

    voters: all pairs of a map with errors of some cm; they settle the place that pairs have found.
    """
    if not pairs or sum(len(pair[0]) for pair in pairs) < least:
        return None
    points, seen = (np.concatenate(side) for side in zip(*pairs, strict=True))
    initial = _camera_consensus(points, seen, reproj, share)
    if initial is None:
        return None
    turn, shift, good = initial
    if voters is None:
        turn, shift = cv2.solvePnPRefineLM(points[good], seen[good], _K, None, turn, shift)
    else:
        settled = _settle(*(np.concatenate(side) for side in zip(*voters, strict=True)), turn, shift, least)
        if settled is None:
            return None
        turn, shift = settled
    return _checked_place(points[good], seen[good], turn, shift, least, check_upright)


def _camera_consensus(
    points: np.ndarray, seen: np.ndarray, reproj: float, share: float, tries: int = 1000
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    ok, turn, shift, good = cv2.solvePnPRansac(
        points,
        seen,
        _K,
        None,
        iterationsCount=tries,
        reprojectionError=reproj,
        confidence=0.999,
        flags=cv2.SOLVEPNP_AP3P,
    )
    if not ok or good is None or len(good) < share * len(points):
        return None
    return turn, shift, good.ravel()


def _settle(
    points: np.ndarray, seen: np.ndarray, turn: np.ndarray, shift: np.ndarray, least: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Least squares over all pairs, in metres at the thing, the nearer the more weight."""
    for _ in range(ROUNDS):
        shown, slopes = cv2.projectPoints(points, turn, shift, _K, None)
        off = shown.reshape(-1, 2) - seen
        away = points @ cv2.Rodrigues(turn)[0][2] + shift[2]
        apart = np.where(away > 0.1, np.linalg.norm(off, axis=1) * away / _K[0, 0], np.inf)
        near = apart[apart < SPREAD_M]
        if len(near) < least:
            return None
        limit = min(SPREAD_M, max(0.01, TIMES * float(np.median(near))))  # a map without errors keeps chance pairs out
        weight = (away * np.clip(1 - (apart / limit) ** 2, 0, None)).repeat(2)
        step = np.linalg.lstsq(slopes[:, :6] * weight[:, None], -off.ravel() * weight, rcond=None)[0]
        turn, shift = turn + step[:3, None], shift + step[3:, None]
    return turn, shift


def _checked_place(
    points: np.ndarray, seen: np.ndarray, turn: np.ndarray, shift: np.ndarray, least: int, check_upright: bool
) -> Place | None:
    count = len(np.unique(seen.round(), axis=0))
    if count < least:
        return None
    place = np.eye(4)
    place[:3, :3] = cv2.Rodrigues(turn)[0].T
    place[:3, 3] = -place[:3, :3] @ shift.ravel()
    upright = -place[2, 1] > math.cos(math.radians(35))
    if not np.isfinite(place).all() or (check_upright and not (upright and 0.0 < place[2, 3] < 2.6)):
        return None
    inlier_z = ((points - place[:3, 3]) @ place[:3, 2]).astype(np.float32)
    return Place(place, count, seen.astype(np.float32), inlier_z)


def calibrate_depth(place: Place | None, depth_m: np.ndarray | None) -> tuple[np.ndarray | None, float | None]:
    """Scale a monocular depth map to match PnP RANSAC inlier landmarks (removes 0.92x-1.29x per-frame scale drift)."""
    if (
        place is None
        or depth_m is None
        or depth_m.size == 0
        or place.inlier_pixels is None
        or place.inlier_depths is None
        or len(place.inlier_pixels) < 10
    ):
        return depth_m, None
    d = np.asarray(depth_m, dtype=np.float32)
    read = sample_depth(d, place.inlier_pixels)
    true_z = np.asarray(place.inlier_depths, dtype=np.float32)
    valid = np.isfinite(read) & np.isfinite(true_z) & (read > 0.25) & (read < 6.0) & (true_z > 0.25) & (true_z < 6.0)
    if int(valid.sum()) < 10:
        return d, None
    scale = float(np.clip(np.median(true_z[valid] / read[valid]), 0.55, 1.65))
    return (d * scale).astype(np.float32), scale


class Opening(NamedTuple):
    spot: tuple[float, float]  # x, y at the edge of what has been seen
    wide: float  # m


def straight(bgr: np.ndarray) -> np.ndarray:
    return cv2.remap(bgr, *_STRAIGHTEN, cv2.INTER_LINEAR)


def patch_intrinsics(grid: tuple[int, int]) -> np.ndarray:
    """Project straight camera rays onto patch centres, e.g. patch_intrinsics((18, 32))."""
    h, w = grid
    scale = np.array([w / 640, h / 360])
    camera = _K.copy()
    camera[:2] *= scale[:, None]
    camera[:2, 2] += (scale - 1) / 2
    return camera


def world_landmarks(pixels: np.ndarray, depths: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Lift pinhole measurements into the room, e.g. world_landmarks(pixels, axial_depth_m, pose)."""
    rays = np.column_stack([(pixels - _K[[0, 1], 2]) / _K[[0, 1], [0, 1]], np.ones(len(pixels))])
    return (rays * depths[:, None]) @ pose[:3, :3].T + pose[:3, 3]


def _corners(gray: np.ndarray) -> np.ndarray | None:
    ok, corners = cv2.findChessboardCorners(gray, GRID, flags=BoardFinder.FLAGS)
    if not ok:
        # Twice as large it is also found in a dim room: in 1 of 4 pictures of a test flight instead of 1 of 7.
        box = BoardFinder._checkered(gray)
        if box is None:
            return None
        left, top = np.maximum(box[0], 0).astype(int)
        right, bottom = box[1].astype(int)
        large = cv2.resize(gray[top:bottom, left:right], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        ok, corners = cv2.findChessboardCorners(large, GRID, flags=BoardFinder.FLAGS)
        if not ok:
            return None
        corners = ((corners + 0.5) / 2 - 0.5 + (left, top)).astype(np.float32)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), (3, 40, 0.001)).reshape(-1, 2)


def board_place(bgr: np.ndarray, square_m: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Corners of the board in the camera's metres (54, 3) and their pixels in the straightened picture."""
    corners = _corners(cv2.cvtColor(straight(bgr), cv2.COLOR_BGR2GRAY))
    if corners is None:
        return None
    flat = np.array([(x * square_m, y * square_m, 0) for y in range(GRID[1]) for x in range(GRID[0])], np.float32)
    _, turn, shift = cv2.solvePnP(flat, corners, _K, None)
    return flat @ cv2.Rodrigues(turn)[0].T + shift.ravel(), corners


def sample_depth(image: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Read depth under straightened 640x360 coordinates, e.g. sample_depth(depth_m, pixels)."""
    x, y = ((pixels + 0.5) * image.shape[1] / 640).astype(int).T
    return image[np.clip(y, 0, image.shape[0] - 1), np.clip(x, 0, image.shape[1] - 1)]


class RoomMap:
    def __init__(
        self,
        pictures: np.ndarray,
        depths: np.ndarray,
        places: np.ndarray,
        *,
        check_upright: bool = True,
    ):
        """Raw camera pictures (n, 360, 640, 3), their depths in m (n, h, w; 0: unknown) and camera-to-world (n, 4, 4)."""
        self.pictures, self.depths, self.places = pictures, depths.astype(np.float32), places.astype(float)
        self._check_upright = check_upright
        self._xfeat = None
        self._features: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._torch_features: list[torch.Tensor] | None = None
        self._cached_desc: tuple[np.ndarray, tuple[np.ndarray, np.ndarray]] | None = None
        self._space: tuple[np.ndarray, np.ndarray] | None = None
        self._ways: tuple[np.ndarray, csr_matrix] | None = None
        self._openings: list[Opening] = []
        self._solid: np.ndarray | None = None
        self._wall_clear: np.ndarray | None = None
        self._slice_cache: dict[tuple[int, int], np.ndarray] = {}
        self._grid_meta: tuple[np.ndarray, tuple[int, int, int], np.ndarray, np.ndarray, np.ndarray] | None = None
        self._last: tuple[float, Place] | None = None  # accepted
        self._maybe: tuple[float, Place] | None = None

    @classmethod
    def from_memor(
        cls, pictures, depths, places, square_m: float, *, min_boards: int = 3
    ) -> RoomMap:
        """Give Memor's result the board's real size and stand it upright on the floor."""
        size, world, sizes = align_memor_frame(
            pictures, depths, places, square_m, min_boards=min_boards
        )
        depths = np.array(depths, float) * size
        places = np.array(places, float)
        places[:, :3, 3] *= size
        room = cls(np.asarray(pictures), depths, world @ places)
        room.sizes = sizes
        return room

    def save(self, file: Path) -> None:
        np.savez_compressed(file, pictures=self.pictures, depths=self.depths, places=self.places)

    @classmethod
    def load(cls, file: Path) -> RoomMap:
        with np.load(file) as f:
            return cls(f["pictures"], f["depths"], f["places"])

    # where can it fly

    @staticmethod
    def _accumulate_ray_votes(
        centres: np.ndarray, through: np.ndarray, hit: np.ndarray, depth: np.ndarray, place: np.ndarray
    ) -> None:
        seen = (centres - place[:3, 3]) @ place[:3, :3]
        z = seen[:, 2]
        front = np.nonzero(z > 0.1)[0]
        if not len(front):
            return
        pixels = seen[front, :2] / z[front, None] * _K[[0, 1], [0, 1]] + _K[[0, 1], 2]
        inside = ((pixels >= 0) & (pixels <= [639, 359])).all(1)
        front = front[inside]
        if not len(front):
            return
        read = sample_depth(depth, pixels[inside])
        known = read > 0
        front, read = front[known], read[known]
        if not len(front):
            return
        off = read - z[front]
        slack = CELL + 0.03 * z[front]
        through[front] += off > slack
        hit[front] += abs(off) <= slack

    def _finalize_space(
        self, origin: np.ndarray, shape: tuple[int, int, int], through: np.ndarray, hit: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        solid = (hit > 0) & (hit * 3 >= through)  # one wrong depth must not hide a thing, nor put one into free space
        seen_free = (through > 0) & ~solid
        solid, seen_free = solid.reshape(shape), seen_free.reshape(shape)
        clear = distance_transform_edt(~solid) * CELL
        edge = distance_transform_edt(solid | seen_free) * CELL  # to unseen space
        height = np.arange(shape[2]) * CELL
        allowed = seen_free & (clear >= ROOM_M) & (edge >= UNSEEN_M) & (height >= LOW) & (height <= HIGH)
        flying = (height >= LOW) & (height <= HIGH)
        # from above: the camera looks down, so there is unseen space over nearly everything
        unseen = ~(solid | seen_free)[:, :, flying].any(2)
        edges = seen_free[:, :, flying].any(2) & ~solid[:, :, flying].any(2) & binary_dilation(unseen)
        parts, count = label(edges, np.ones((3, 3)))
        openings: list[Opening] = []
        for part in range(1, count + 1):
            cells = np.argwhere(parts == part)
            wide = float(np.ptp(cells, axis=0).max() + 1) * CELL
            if wide >= OPENING_M:
                spot = cells[np.linalg.norm(cells - cells.mean(0), axis=1).argmin()] * CELL + origin[:2]
                openings.append(Opening((float(spot[0]), float(spot[1])), wide))
        self._openings = openings
        self._solid = solid
        # Horizontal clearance to vertical obstacles (>= 15 cm tall in flying band), ignoring floor/ceiling & 1-voxel noise.
        wall_2d = solid[:, :, flying].sum(axis=2) >= 3
        self._wall_clear = distance_transform_edt(~wall_2d) * CELL if wall_2d.any() else np.full(solid.shape[:2], math.inf)
        self._slice_cache.clear()
        self._ways = None
        self._space = np.where(allowed, clear, 0.0), origin
        return self._space

    def space(self) -> tuple[np.ndarray, np.ndarray]:
        """Clearance in m of every cell (0: not allowed), and the world place of cell (0, 0, 0)."""
        if self._space is not None:
            return self._space
        points = np.concatenate([_points(d, p) for d, p in zip(self.depths, self.places)])
        low, high = np.percentile(points[:, :2], [0.5, 99.5], axis=0)
        origin = np.array([*(low - 0.1), 0.0])
        shape = tuple(int(v) for v in (np.ceil((np.array([*(high + 0.1), HIGH + ROOM_M]) - origin) / CELL).astype(int) + 1))
        centres = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), -1).reshape(-1, 3) * CELL + origin
        through, hit = np.zeros(len(centres), int), np.zeros(len(centres), int)
        for depth, place in zip(self.depths, self.places):
            self._accumulate_ray_votes(centres, through, hit, depth, place)
        self._grid_meta = (origin, shape, centres, through, hit)
        return self._finalize_space(origin, shape, through, hit)

    def append_views(self, views: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        """Extend landmarks and occupancy once per batch, e.g. room.append_views([(bgr, depth, pose)])."""
        if not views:
            return
        h, w = self.depths.shape[1:]
        pictures, depths, poses = zip(*views)
        aligned = np.stack(
            [
                depth if depth.shape == (h, w) else cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
                for depth in depths
            ]
        ).astype(np.float32)
        new_pics = np.concatenate([self.pictures, np.asarray(pictures, np.uint8)])
        new_depths = np.concatenate([self.depths, aligned])
        new_poses = np.concatenate([self.places, np.asarray(poses, float)])
        if self._features is not None:
            self._append_landmarks(list(zip(pictures, aligned, poses)))
        self.pictures, self.depths, self.places = new_pics, new_depths, new_poses
        self._extend_occupancy(aligned, np.asarray(poses))

    def _append_landmarks(self, views: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        assert self._features is not None
        added = [self._landmarks(*view) for view in views]
        if self._torch_features is not None and self._xfeat is not None and self._xfeat.dev.type != "cpu":
            tensors = [torch.from_numpy(desc).to(self._xfeat.dev, dtype=torch.float16) for _, desc in added]
            self._torch_features.extend(tensors)
        self._features.extend(added)

    def _extend_occupancy(self, depths: np.ndarray, poses: np.ndarray) -> None:
        self._space = None
        self._ways = None
        self._slice_cache.clear()
        if self._grid_meta is None:
            return
        origin, shape, centres, through, hit = self._grid_meta
        pts = np.concatenate([_points(d, p, step=4) for d, p in zip(depths, poses)])
        hi_xy = origin[:2] + (np.asarray(shape[:2]) - 1) * CELL
        if len(pts) and (
            (pts[:, :2].min(axis=0) < origin[:2] - 0.15).any() or (pts[:, :2].max(axis=0) > hi_xy + 0.15).any()
        ):
            # Newly explored views beyond the original room need expanded voxel bounds.
            self._grid_meta = None
            self.space()
            return
        for depth, pose in zip(depths, poses):
            self._accumulate_ray_votes(centres, through, hit, depth, pose)
        self._finalize_space(origin, shape, through, hit)

    def slice_clearance(self, z_m: float, half_m: float = SLICE_HALF_M) -> np.ndarray | None:
        """2D horizontal obstacle clearance (m) in the drone-height slab [z_m - half_m, z_m + half_m]."""
        self.space()
        if self._solid is None:
            return self._wall_clear
        nz = self._solid.shape[2]
        z_lo = max(1, int(math.floor((z_m - half_m) / CELL)))
        z_hi = min(nz - 1, int(math.ceil((z_m + half_m) / CELL)))
        if z_hi < z_lo:
            return self._wall_clear
        key = (z_lo, z_hi)
        cached = self._slice_cache.get(key)
        if cached is not None:
            return cached
        slab = self._solid[:, :, z_lo : z_hi + 1]
        # Require >= 2 occupied voxels in the vertical slab column (or >= 1 if slab is 1 voxel thin) to reject noise.
        min_vox = 2 if slab.shape[2] >= 3 else 1
        occ = slab.sum(axis=2) >= min_vox
        clear = distance_transform_edt(~occ) * CELL if occ.any() else np.full(self._solid.shape[:2], math.inf)
        self._slice_cache[key] = clear
        return clear

    def clearance_and_push(
        self, point, *, slice_half: float | None = SLICE_HALF_M
    ) -> tuple[float, tuple[float, float]]:
        """Horizontal distance in m to the nearest mapped obstacle at drone altitude and unit XY push away."""
        _, origin = self.space()
        pt = np.asarray(point, float)
        if slice_half is not None and len(pt) >= 3 and math.isfinite(pt[2]):
            clear = self.slice_clearance(float(pt[2]), half_m=slice_half)
        else:
            clear = self._wall_clear
        cell = ((pt[:2] - origin[:2]) / CELL).round().astype(int)
        if clear is None or not ((cell >= 0) & (cell < clear.shape)).all():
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

    def openings(self) -> list[Opening]:
        """Where free space ends without a wall or a thing: nobody has looked further there."""
        self.space()
        return self._openings

    def discover(self, start, seen=()) -> tuple[Opening, np.ndarray] | None:
        """The opening to visit next, wide and near first, and the way to where the drone can look into it.

        seen: openings it has been to. None: nothing left that it can reach.
        """
        where, graph = self._graph()
        first = self._begin(start)
        if first is None:
            return None
        far = dijkstra(graph, indices=first)
        best = 0.0, None, None
        for opening in self.openings():
            if any(math.dist(opening.spot, other.spot) < 0.4 for other in seen):
                continue
            off = np.linalg.norm(where[:, :2] - opening.spot, axis=1)
            near = np.nonzero(np.isfinite(far) & (off < LOOK_M))[0]
            near = near[self._nothing_between(where[near], opening.spot)]
            if not len(near):
                continue
            goal = near[(off[near] + 0.1 * abs(where[near, 2] - np.asarray(start)[2])).argmin()]
            worth = opening.wide / (1 + far[goal])
            if worth > best[0]:
                best = worth, opening, where[goal]
        if best[1] is None:
            return None
        way = self.route(start, best[2])
        return None if way is None else (best[1], way)

    def _cell(self, place, reach: float) -> int | None:
        """The allowed cell nearest to a place."""
        where, _ = self._graph()
        if not len(where):
            return None
        off = np.linalg.norm(where - np.asarray(place, float), axis=1)
        return int(off.argmin()) if off.min() <= reach else None

    def _begin(self, start) -> int | None:
        """The nearest allowed cell the drone can go to in a straight line."""
        where, _ = self._graph()
        start = np.asarray(start, float)
        near = np.nonzero(np.linalg.norm(where - start, axis=1) <= 0.4)[0]
        near = near[self._nothing_between(where[near], start)]
        return int(near[np.linalg.norm(where[near] - start, axis=1).argmin()]) if len(near) else None

    def _nothing_between(self, places: np.ndarray, spot) -> np.ndarray:
        """For each place (n, 3): is the straight line to the spot free? A spot x, y is looked at level."""
        _, origin = self.space()
        ends = np.tile(spot, (len(places), 1)) if len(spot) == 3 else np.column_stack([np.tile(spot, (len(places), 1)), places[:, 2]])
        shares = np.linspace(0, 1, 2 * math.ceil(LOOK_M / CELL))[:, None, None]
        points = places + shares * (ends - places)
        cells = ((points - origin) / CELL).round().astype(int)
        inside = ((cells >= 0) & (cells < self._solid.shape)).all(2)
        hit = inside & self._solid[tuple(np.moveaxis(np.where(inside[:, :, None], cells, 0), 2, 0))]
        # the spot itself may sit in a thing: a place in the map is 7 cm off
        return ~(hit & (np.linalg.norm(points - ends, axis=2) > 2 * CELL)).any(0)

    def looked_into(self, camera: np.ndarray) -> list[Opening]:
        """The openings a camera at this place sees."""
        at, ahead = camera[:3, 3], camera[:2, 2]
        found = []
        for opening in self.openings():
            to = np.subtract(opening.spot, at[:2])
            off = abs(math.remainder(math.atan2(to[1], to[0]) - math.atan2(ahead[1], ahead[0]), math.tau))
            if np.linalg.norm(to) < LOOK_M + CELL and off < HALF_VIEW and self._nothing_between(at[None], opening.spot)[0]:
                found.append(opening)
        return found

    def _graph(self) -> tuple[np.ndarray, csr_matrix]:
        """World places of the allowed cells, and what it costs to go from one to its neighbours."""
        if self._ways is not None:
            return self._ways
        clear, origin = self.space()
        cells = np.argwhere(clear > 0)
        number = np.full(clear.shape, -1)
        number[tuple(cells.T)] = np.arange(len(cells))
        # half as fast at the limit as with twice the room: it keeps to the middle where there is space
        cost = 1 + np.clip(2 - clear[tuple(cells.T)] / ROOM_M, 0, 1)
        rows, columns, lengths = [], [], []
        for step in np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3):
            if not step.any():
                continue
            to = cells + step
            inside = ((to >= 0) & (to < clear.shape)).all(1)
            there = np.where(inside, number[tuple(np.where(inside[:, None], to, 0).T)], -1)
            ok = there >= 0
            rows.append(np.nonzero(ok)[0])
            columns.append(there[ok])
            lengths.append(CELL * math.sqrt(step @ step) * (cost[ok] + cost[there[ok]]) / 2)
        graph = csr_matrix((np.concatenate(lengths), (np.concatenate(rows), np.concatenate(columns))), (len(cells),) * 2)
        self._ways = cells * CELL + origin, graph
        return self._ways

    def route(self, start, goal) -> np.ndarray | None:
        """Corner points (n, 3) from start to goal, ROOM_M away from everything, or None when there is no such way.

        The start may be too close to something: the way then begins at the nearest allowed cell it can go straight to.
        The goal may not.
        """
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        where, graph = self._graph()
        first, last = self._begin(start), self._cell(goal, CELL)
        if first is None or last is None:
            return None
        far, before = dijkstra(graph, indices=first, return_predecessors=True)
        if not np.isfinite(far[last]):
            return None
        way = [last]
        while way[-1] != first:
            way.append(before[way[-1]])
        way = where[way[::-1]]
        corners, at = [way[0]], 0
        while at < len(way) - 1:  # as far straight ahead as the way itself would allow
            ahead = next(i for i in range(len(way) - 1, at, -1) if i == at + 1 or self._straight_ok(way[at : i + 1]))
            corners.append(way[ahead])
            at = ahead
        begin = [start] if np.linalg.norm(start - corners[0]) > CELL else []
        return np.array([*begin, *corners])

    def _straight_ok(self, way: np.ndarray) -> bool:
        clear, origin = self.space()

        def least(points):
            return clear[tuple(((points - origin) / CELL).round().astype(int).T)].min()

        steps = max(2, int(np.linalg.norm(way[-1] - way[0]) / (CELL / 2)))
        return least(np.linspace(way[0], way[-1], steps)) >= max(CELL, min(least(way), 2 * ROOM_M))

    # where is it

    def follow(self, bgr: np.ndarray, t: float, *, allow_global: bool = True) -> Place | None:
        """Place in a picture taken at t seconds of a flight. A place far from the last one counts once the next agrees."""
        if self._last is not None and t - self._last[0] > FORGET_S:
            self._last = None
        place = None if self._last is None else self.find(bgr, self.nearest(self._last[1].matrix))
        if place is None and allow_global:
            place = self.find(bgr)
        if place is None:
            return None

        def _close(old: tuple[float, Place] | None) -> bool:
            if old is None:
                return False
            dt = max(0.0, t - old[0])
            if np.linalg.norm(place.matrix[:3, 3] - old[1].matrix[:3, 3]) >= WOBBLE + FAST * dt:
                return False
            cos_a = float(np.clip(place.matrix[:3, 2] @ old[1].matrix[:3, 2], -1.0, 1.0))
            return math.degrees(math.acos(cos_a)) < WOBBLE_DEG + FAST_DEG * dt

        fits = _close(self._last) or (
            self._maybe is not None and t - self._maybe[0] < FORGET_S / 2 and _close(self._maybe)
        )
        self._maybe = t, place
        if not fits:
            return None
        self._last = t, place
        return place

    def _match_pairs(
        self, pixels: np.ndarray, features: np.ndarray, indices
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        if len(features) < 2:
            return []
        dev = self.feature_device
        if dev is not None and dev.type != "cpu":
            if self._torch_features is None or len(self._torch_features) != len(self._features):
                self._torch_features = [
                    torch.from_numpy(known).to(dev, dtype=torch.float16)
                    for _, known in self._features
                ]
            q = torch.from_numpy(features).to(dev, dtype=torch.float16)
            row = torch.arange(len(q), device=dev)
            staged = []
            with torch.inference_mode():
                for i in indices:
                    k = self._torch_features[i]
                    if len(k) < 2:
                        continue
                    alike = q @ k.T
                    best_v, best_j = alike.max(dim=1)
                    best_i = alike.argmax(dim=0)
                    good = (best_v > ALIKE) & (best_i[best_j] == row)
                    staged.append((i, good, best_j))
            pairs = []
            for i, good_t, best_t in staged:
                good = good_t.cpu().numpy()
                if good.any():
                    best = best_t.cpu().numpy()
                    landmarks = self._features[i][0]
                    pairs.append((landmarks[best[good]], pixels[good]))
            return pairs
        pairs = []
        row_np = np.arange(len(features))
        for i in indices:
            landmarks, known = self._features[i]
            if len(known) < 2:
                continue
            alike = features @ known.T
            best = alike.argmax(1)
            good = (alike[row_np, best] > ALIKE) & (alike.argmax(0)[best] == row_np)
            pairs.append((landmarks[best[good]], pixels[good]))
        return pairs

    def find(self, bgr: np.ndarray, near: np.ndarray | None = None) -> Place | None:
        """Place of the camera that took this raw picture; near: only compare with these map pictures (see nearest)."""
        if self._features is None:
            self._features = [self._landmarks(*x) for x in zip(self.pictures, self.depths, self.places)]
            self._torch_features = None
        pixels, features = self.describe(bgr)
        indices = range(len(self._features)) if near is None else near
        pairs = sorted(self._match_pairs(pixels, features, indices), key=lambda pair: -len(pair[0]))[:BEST]
        if not pairs:
            return None
        min_views = 2 if len(self._features) >= 2 else 1
        if len(pairs) < min_views:
            return None
        tried: set[int] = set()
        for k in SUBSETS:
            n = min(k, len(pairs))
            if n < min_views or n in tried:
                continue
            tried.add(n)
            place = solve_landmarks(pairs[:n], check_upright=self._check_upright, voters=pairs)
            if place is not None:
                return place
        return None

    def nearest(self, place: np.ndarray, count: int = BEST) -> np.ndarray:
        """Map pictures that look at the same things from about there."""
        far = np.linalg.norm(self.places[:, :3, 3] - place[:3, 3], axis=1) - 2 * self.places[:, :3, 2] @ place[:3, 2]
        return np.argsort(far)[:count]

    @property
    def feature_device(self) -> torch.device | None:
        """Share the active feature device with short-term trackers, e.g. dev = room.feature_device."""
        return None if self._xfeat is None else self._xfeat.dev

    def describe(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """XFeat keypoints and descriptors for a raw camera frame, cached for repeated queries on the same array."""
        if self._cached_desc is not None and self._cached_desc[0] is bgr:
            return self._cached_desc[1]
        desc = self._describe(bgr)
        self._cached_desc = bgr, desc
        return desc

    def _describe(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._xfeat is None:
            if not _XFEAT.is_dir():
                raise FileNotFoundError(f"{_XFEAT} is missing; run localization/install_room_map.sh")
            sys.path.insert(0, str(_XFEAT))
            from modules.xfeat import XFeat

            self._xfeat = XFeat(torch.load(_XFEAT / "weights/xfeat.pt", map_location="cpu", weights_only=True))
            self._xfeat.dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            self._xfeat.net.to(self._xfeat.dev)
        x = torch.from_numpy(straight(bgr)[:, :, ::-1].copy()).to(self._xfeat.dev).permute(2, 0, 1)[None].float() / 255
        found = self._xfeat.detectAndCompute(x, top_k=FEATURES)[0]
        return found["keypoints"].cpu().numpy().astype(float), found["descriptors"].cpu().numpy()

    def _landmarks(self, picture, depth, place) -> tuple[np.ndarray, np.ndarray]:
        return self._lifted(*self._describe(picture), depth, place)

    @staticmethod
    def _lifted(pixels, features, depth, place) -> tuple[np.ndarray, np.ndarray]:
        read = sample_depth(depth, pixels)
        good = read > 0
        return world_landmarks(pixels[good], read[good], place), features[good]


def _points(depth: np.ndarray, place: np.ndarray, step: int = 4) -> np.ndarray:
    v, u = (step * a for a in np.nonzero(depth[::step, ::step] > 0))
    pixels = (np.column_stack([u, v]) + 0.5) * 640 / depth.shape[1] - 0.5
    return world_landmarks(pixels, depth[v, u], place)


def board_size(seen: tuple[np.ndarray, np.ndarray], depth: np.ndarray) -> float | None:
    """How many times too small this depth is. seen: the board in the same picture, from board_place."""
    read = sample_depth(np.asarray(depth, np.float32), seen[1])
    good = np.isfinite(read) & (read > 0)
    if good.sum() < 20:
        return None
    size = float(np.median(seen[0][good, 2] / read[good]))
    return size if math.isfinite(size) and size > 0 else None


def align_memor_frame(
    pictures,
    depths,
    places,
    square_m: float,
    *,
    min_boards: int = 3,
    cameras_above_floor: bool = False,
    need_floor: bool = False,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute metric scale factor and 4x4 floor-up stored_room transform from Memor outputs + checkerboard."""
    depths_arr, places_arr = np.array(depths, float), np.array(places, float)
    sizes, boards = [], []
    for picture, depth, place in zip(pictures, depths_arr, places_arr):
        seen = board_place(picture, square_m)
        size = None if seen is None else board_size(seen, depth)
        if size is not None:
            sizes.append(size)
            boards.append((place, seen[0]))
    if len(sizes) < min_boards:
        raise ValueError(
            f"the board is readable in only {len(sizes)} pictures of the map, too few to know its size"
        )
    size = float(np.median(sizes))
    depths_arr *= size
    places_arr[:, :3, 3] *= size
    corners = np.median(
        [seen @ place[:3, :3].T + place[:3, 3] for place, seen in boards], axis=0
    )
    points = np.concatenate([_points(d, p) for d, p in zip(depths_arr, places_arr)])
    cam_up = -places_arr[:, :3, 1].mean(0)
    if cameras_above_floor:
        grid = corners.reshape(GRID[1], GRID[0], 3)
        board_up = (grid[0] - grid[-1]).mean(0)
        board_up *= np.sign(board_up @ cam_up)
        up, floor = _floor(points, board_up, cameras=places_arr[:, :3, 3], need_floor=need_floor)
    else:
        up, floor = _floor(points, cam_up)
    middle = corners.mean(0)
    away = np.linalg.svd(corners - middle)[2][2]  # across the board's sheet
    ahead = away * np.sign(away @ np.mean([place[:3, 2] for place, _ in boards], axis=0))
    ahead -= ahead @ up * up
    ahead /= np.linalg.norm(ahead)
    turn = np.stack([np.cross(ahead, up), ahead, up])
    origin = middle - ((middle - floor) @ up) * up
    world = np.eye(4)
    world[:3, :3], world[:3, 3] = turn, -turn @ origin
    return size, world, np.array(sizes)


def _floor(
    points: np.ndarray, up: np.ndarray, *, cameras: np.ndarray | None = None, need_floor: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Upward direction and a point of the lowest large level plane."""
    chance = np.random.default_rng(0)
    some = points[chance.choice(len(points), min(len(points), 15000), replace=False)]
    up = up / np.linalg.norm(up)
    if cameras is not None:
        cam_min = float((cameras @ up).min())
        below = some[(some @ up) < cam_min - 0.15]
        pool = below if len(below) >= 50 else some
        # up comes from the board, which was up to 5 deg off the real floor
        cos_limit = math.cos(math.radians(5 if need_floor else 8))
    else:
        pool = some
        cos_limit = math.cos(math.radians(20))
    best = -1, up, pool[0]
    for _ in range(1500):
        a, b, c = pool[chance.choice(len(pool), 3, replace=False)]
        across = np.cross(b - a, c - a)
        size = np.linalg.norm(across)
        if size < 1e-6:
            continue
        across *= np.sign(across @ up) / size
        if across @ up < cos_limit:
            continue
        if cameras is not None and float(((cameras - a) @ across).min()) < 0.15:
            continue
        height = (some - a) @ across
        count = int((abs(height) < 0.02).sum()) - 3 * int((height < -0.1).sum())  # a table has things below it
        if count > best[0]:
            best = count, across, a
    # In a test flight 1.7 % of the points, 8 deg off, were taken for a late floor and tilted a good room.
    if cameras is not None and best[0] <= (0.03 * len(some) if need_floor else 50):
        if need_floor:
            raise ValueError("no floor in these pictures")
        proj = some @ up
        z0 = float(np.percentile(proj, 2))
        if cam_min - z0 < 0.25:
            z0 = cam_min - 0.9
        return up, up * z0
    near = some[abs((some - best[2]) @ best[1]) < 0.03]
    middle = near.mean(0)
    across = np.linalg.svd(near - middle, full_matrices=False)[2][2]
    return across * np.sign(across @ up), middle

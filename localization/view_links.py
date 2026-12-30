"""Make the views of a live map agree, by what two of its pictures both show.

Memor gives depths and camera places in one unit, but the places are 3 to 30 % too far apart for the depths, and by
another share after every picture. The board gives the size of the depths; the cameras then have to follow:
links.add(described, device) for every picture, places, size = links.settle(depths, places).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from localization.room_map import _K, ALIKE, REPROJ_PX, _camera_consensus, sample_depth, world_landmarks

_FOCAL, _MIDDLE = _K[[0, 1], [0, 1]], _K[[0, 1], 2]
_HOLD_M, _HOLD_DEG = 0.10, 3.0  # Memor's usual error of a camera; keeps views that share little with others in place
_HOLD_SIZE = 0.10  # of the depths new views come with: a batch that shares nothing with the map got up to 3.7 times too large
_SAME, _SHARE = 20, 0.3  # matches one camera must explain, and their share: with 14 to 20 a third of the pairs was chance
_SPOTS = 40  # matches used per pair of pictures: all of them would let views from one place outvote the rest


class ViewLinks:
    """Matches between map pictures. They stay when Memor moves its views, so every picture is compared only once."""

    def __init__(self) -> None:
        self._views: list[tuple[np.ndarray, torch.Tensor]] = []
        self._unchecked: list[tuple[int, int, np.ndarray, np.ndarray]] = []  # two views and the pixels in both
        self._links: list[tuple[int, int, np.ndarray, np.ndarray]] = []

    def __len__(self) -> int:
        return len(self._views)

    def add(self, described: tuple[np.ndarray, np.ndarray], dev: torch.device) -> None:
        """Compare one more picture with all before, e.g. links.add(room.describe(bgr), room.feature_device)."""
        pixels, features = described
        new = torch.from_numpy(features).to(dev, torch.float32 if dev.type == "cpu" else torch.float16)
        for i, (old_pixels, old) in enumerate(self._views):
            if min(len(old), len(new)) < _SAME:
                continue
            alike = new @ old.T
            best, there = alike.max(1)
            good = (best > ALIKE) & (alike.argmax(0)[there] == torch.arange(len(new), device=dev))
            good, there = good.cpu().numpy(), there.cpu().numpy()
            if good.sum() >= _SAME:
                self._unchecked.append((len(self._views), i, pixels[good], old_pixels[there[good]]))
        self._views.append((pixels, new))

    def _check(self, depths: list[np.ndarray]) -> None:
        """Keep the matches that one camera explains: chance pairs would pull views together that share nothing."""
        for a, b, here, there in self._unchecked:
            z = sample_depth(depths[a], here)
            here, there, z = here[z > 0], there[z > 0], z[z > 0]
            if len(z) < _SAME:
                continue
            found = _camera_consensus(world_landmarks(here, z, np.eye(4)), there, REPROJ_PX, _SHARE, tries=250)
            if found is not None and len(found[2]) >= _SAME:
                some = found[2][np.linspace(0, len(found[2]) - 1, _SPOTS).astype(int)]
                self._links += [(a, b, here[some], there[some]), (b, a, there[some], here[some])]
        self._unchecked = []

    def settle(self, depths: list[np.ndarray], places: np.ndarray, first: int = 0) -> tuple[np.ndarray, float]:
        """Corrected places of all views, and what to multiply the depths of the views from first on by.

        first = 0: the depths have their size, and the distances between the cameras follow it.
        Otherwise the depths of the new views follow the map before them.
        """
        self._check(depths)
        places = np.array(places, float)
        if not self._links:
            return places, 1.0
        a, b = np.array([link[:2] for link in self._links]).T
        z = np.stack([sample_depth(depths[link[0]], link[2]) for link in self._links])
        known = z > 0
        z[~known] = 1.0
        points = np.stack([world_landmarks(link[2], far, np.eye(4)) for link, far in zip(self._links, z)])
        seen = (np.stack([link[3] for link in self._links]) - _MIDDLE) / _FOCAL
        if not first:
            places[:, :3, 3] /= _spread(places[a], places[b], points, seen, known)
        return _bundle(a, b, points, seen, known, places, first)


def _spread(a: np.ndarray, b: np.ndarray, points: np.ndarray, seen: np.ndarray, known: np.ndarray) -> float:
    """How many times too far apart the cameras a and b are for the depths of the points between them."""
    move = np.linalg.inv(b) @ a
    turned = points @ move[:, :3, :3].transpose(0, 2, 1)
    rays = np.concatenate([seen, np.ones((*seen.shape[:2], 1))], 2)
    across, along = np.cross(rays, turned), np.cross(rays, move[:, None, :3, 3])
    share = -(across * along).sum(2) / np.maximum((along**2).sum(2), 1e-12)  # 1 / spread: a wrong turn only adds noise here
    wide = np.linalg.norm(along, axis=2) / turned[:, :, 2] * _FOCAL[0] > 3 * REPROJ_PX  # enough parallax to tell
    good = share[known & wide]
    return 1 / max(0.2, float(np.median(good))) if len(good) >= _SPOTS else 1.0


def _cross(v: np.ndarray) -> np.ndarray:
    out = np.zeros((*v.shape, 3))
    out[..., [2, 0, 1], [1, 2, 0]], out[..., [1, 2, 0], [2, 0, 1]] = v, -v
    return out


def _bundle(
    a: np.ndarray,
    b: np.ndarray,
    points: np.ndarray,
    seen: np.ndarray,
    known: np.ndarray,
    places: np.ndarray,
    first: int,
) -> tuple[np.ndarray, float]:
    """Move the cameras until what a sees, points (n, k, 3) in its axes, lies in b where b sees it."""
    begin, count, size = places.copy(), len(places), 1.0
    hold = np.tile(np.repeat([1 / _HOLD_M, 1 / math.radians(_HOLD_DEG)], 3) ** 2, (count, 1))
    if first:
        hold[first:] /= 9  # the new views give way, not the map the drone flies in
    fresh = (a >= first) & (first > 0)
    for _ in range(10):
        turned = points @ places[a, :3, :3].transpose(0, 2, 1) * np.where(fresh, size, 1.0)[:, None, None]
        off = turned + (places[a, :3, 3] - places[b, :3, 3])[:, None]
        there = off @ places[b, :3, :3]
        z = np.maximum(there[..., 2:], 0.05)
        miss = (there[..., :2] / z - seen) * _FOCAL
        weigh = (known & (there[..., 2] > 0.05)) / (REPROJ_PX**2 / 4 + (miss**2).sum(2))  # far off counts little
        slope = np.zeros((*z.shape[:2], 2, 3))
        slope[..., [0, 1], [0, 1]] = _FOCAL / z
        slope[..., 2] = -there[..., :2] / z**2 * _FOCAL
        slope = slope @ places[b, None, :3, :3].transpose(0, 1, 3, 2)
        grow = slope @ (turned * fresh[:, None, None])[..., None]
        parts = np.concatenate([slope, -slope @ _cross(turned), -slope, slope @ _cross(off), grow], 3)
        heavy = parts * weigh[..., None, None]
        where = np.column_stack([6 * a[:, None] + np.arange(6), 6 * b[:, None] + np.arange(6)])
        where = np.column_stack([where, np.full(len(a), 6 * count)])
        left, right = np.zeros((6 * count + 1,) * 2), np.zeros(6 * count + 1)
        np.add.at(left, (where[:, :, None], where[:, None]), np.einsum("lkij,lkim->ljm", heavy, parts))
        np.add.at(right, where, -np.einsum("lkij,lki->lj", heavy, miss))
        turn = Rotation.from_matrix(places[:, :3, :3] @ begin[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
        gone = np.column_stack([places[:, :3, 3] - begin[:, :3, 3], turn])
        left[np.diag_indices(6 * count)] += hold.ravel()
        right[:-1] -= (gone * hold).ravel()
        left[-1, -1] += 1 / _HOLD_SIZE**2
        right[-1] -= math.log(size) / _HOLD_SIZE**2
        step = np.linalg.solve(left, right)  # the last one is the size of the new depths
        move = step[:-1].reshape(-1, 6)
        places[:, :3, 3] += move[:, :3]
        places[:, :3, :3] = Rotation.from_rotvec(move[:, 3:]).as_matrix() @ places[:, :3, :3]
        size *= math.exp(step[-1])
        if abs(step).max() < 1e-3:
            break
    return places, size

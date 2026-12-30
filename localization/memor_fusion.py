"""Shared AAT patch association for the two Memor runtimes.

Use fuse_patches on private CPU tensors and validate_history on checkpoints.
Visibility and feature tests stay internal.
"""

from __future__ import annotations

import numpy as np
import torch


class _PatchGrid:
    def __init__(self, poses: np.ndarray, depths: np.ndarray, grid: tuple[int, int], camera: np.ndarray) -> None:
        self.poses = poses
        self.height, self.width = grid
        self.camera = camera
        y, x = np.indices(grid).reshape(2, -1)
        self.depth = depths[
            :,
            ((y + 0.5) * depths.shape[1] / self.height).astype(int),
            ((x + 0.5) * depths.shape[2] / self.width).astype(int),
        ]
        self.depth = np.where(np.isfinite(self.depth), self.depth, 0)
        rays = np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(camera).T
        local = self.depth[..., None] * rays
        self.world = local @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3]

    def neighbors(self, kept: list[int], donor: int) -> list[int]:
        poses, source = self.poses[kept], self.poses[donor]
        distances = np.linalg.norm(poses[:, :3, 3] - source[:3, 3], axis=1)
        facing = poses[:, :3, 2] @ source[:3, 2]
        close = (distances <= 0.45) & (facing >= 0.96)
        return [kept[i] for i in np.argsort(distances + 1 - facing) if close[i]]

    def matches(self, anchor: int, donor: int) -> tuple[np.ndarray, np.ndarray]:
        pose = self.poses[donor]
        local = (self.world[anchor] - pose[:3, 3]) @ pose[:3, :3]
        z = local[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = np.floor((local @ self.camera.T)[:, :2] / z[:, None] + 0.5).T
        valid = (self.depth[anchor] > 0) & (z > 0) & (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        dst = np.flatnonzero(valid)
        src = (y[dst] * self.width + x[dst]).astype(int)
        observed = self.depth[donor, src]
        visible = (observed > 0) & (np.abs(z[dst] - observed) <= 0.04 + 0.04 * z[dst])
        return dst[visible], src[visible]


class _PatchFusion:
    def __init__(self, grid: _PatchGrid, tokens: torch.Tensor, support: torch.Tensor) -> None:
        self.grid = grid
        self.tokens = tokens
        self.support = support

    def _merge(self, anchor: int, donor: int) -> bool:
        # Only the matching spatial patches vote. The representative retains its CLS token.
        dst, src = self.grid.matches(anchor, donor)
        patches = self.support.shape[1]
        # Count distinct donor patches too. A small crop can fill an entire closer camera.
        if min(len(dst), len(np.unique(src))) < 0.60 * patches:
            return False
        a, b = self.tokens[anchor, dst].float(), self.tokens[donor, src].float()
        agree = torch.nn.functional.cosine_similarity(a, b) >= 0.75
        if int(agree.sum()) < 0.35 * patches:
            return False
        indices = agree.numpy()
        dst, src = dst[indices], src[indices]
        wa, wb = self.support[anchor, dst], self.support[donor, src]
        weight = (wb / (wa + wb))[:, None]
        fused = torch.lerp(a[agree], b[agree], weight)
        self.tokens[anchor, dst] = fused.to(self.tokens.dtype)
        self.support[anchor, dst] = wa + wb
        return True

    def fuse(self) -> list[int]:
        kept: list[int] = []
        for donor in range(len(self.tokens)):
            # Metric alignment needs at least three cameras, including the frame origin.
            if len(kept) < 3 or not any(self._merge(i, donor) for i in self.grid.neighbors(kept, donor)):
                kept.append(donor)
        return kept


def fuse_patches(
    tokens: torch.Tensor,
    support: torch.Tensor,
    grid: tuple[int, int],
    poses: np.ndarray,
    depths: np.ndarray,
    camera: np.ndarray,
) -> list[int]:
    """Fuse patches in place and return kept rows, e.g. fuse_patches(raw, counts, grid, c2w, z, intrinsics)."""
    n, patches = len(tokens), grid[0] * grid[1]
    if tokens.ndim != 3 or tokens.shape[1] != patches + 1 or support.shape != (n, patches):
        raise ValueError(f"Got {tokens.shape}, {support.shape}, expected ({n},{patches+1},C), ({n},{patches})")
    _check_geometry(n, poses, depths, camera)
    geometry = _PatchGrid(poses, depths, grid, camera)
    return _PatchFusion(geometry, tokens, support).fuse()


def _check_geometry(n: int, poses: np.ndarray, depths: np.ndarray, camera: np.ndarray) -> None:
    if (
        poses.shape != (n, 4, 4)
        or depths.ndim != 3
        or len(depths) != n
        or min(depths.shape) < 1
        or camera.shape != (3, 3)
    ):
        raise ValueError(f"Got {poses.shape}, {depths.shape}, {camera.shape}, expected ({n},4,4), ({n},H,W), (3,3)")
    if not np.isfinite(poses).all() or not np.isfinite(camera).all() or np.linalg.det(camera) <= 0:
        raise ValueError(f"Got poses {poses} and camera {camera}, expected finite poses and positive intrinsics")


def validate_history(indices: np.ndarray, counts: np.ndarray, total: int, shape: tuple[int, int]) -> None:
    """Check compact rows against the source sequence, e.g. validate_history(ids, support, 61, (45, 576))."""
    if indices.shape != (shape[0],) or indices.dtype.kind != "i" or not indices.size:
        raise ValueError(f"source_indices {indices}, expected {shape[0]} integer indices")
    if indices[0] != 0 or indices[-1] >= total or np.any(np.diff(indices) <= 0):
        raise ValueError(f"source_indices {indices}, expected increasing indices from 0 below {total}")
    if counts.shape != shape or counts.dtype.kind != "i" or np.any(counts < 1) or np.any(counts > total):
        raise ValueError(f"patch_support {counts}, expected {shape} integer counts in [1, {total}]")

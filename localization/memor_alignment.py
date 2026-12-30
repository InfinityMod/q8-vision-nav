"""Fit Memor camera poses to a metric room. Both workers use the same similarity transform.

Call umeyama_sim3 for paired anchors, ransac_umeyama_sim3 for noisy observations,
and apply_sim3_pose for new cameras. Rotation fitting stays internal.
"""

from __future__ import annotations

from itertools import combinations
from collections.abc import Iterable, Sequence

import numpy as np

Poses = Sequence[np.ndarray] | np.ndarray
Fit = tuple[float, np.ndarray, float]


def _rotation(src: np.ndarray, dst: np.ndarray, ds: np.ndarray, dd: np.ndarray) -> np.ndarray:
    # Camera axes resolve rotation even for collinear camera centres.
    arm = np.sqrt(np.mean(ds**2))
    x = np.concatenate([ds, src[:, :3, 0] * arm, src[:, :3, 2] * arm])
    y = np.concatenate([dd, dst[:, :3, 0] * arm, dst[:, :3, 2] * arm])
    u, _, vt = np.linalg.svd(y.T @ x)
    if np.linalg.det(u @ vt) < 0:
        u[:, 2] *= -1
    return u @ vt


def umeyama_sim3(src_poses: Poses, dst_poses: Poses, *, fixed_scale: float | None = None) -> Fit | None:
    """Return scale, rigid transform and median error in metres, e.g. umeyama_sim3(decoded, stored)."""
    src, dst = np.asarray(src_poses, float), np.asarray(dst_poses, float)
    if src.shape != dst.shape or src.shape[1:] != (4, 4) or len(src) < 3:
        return None
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        return None
    a, b = src[:, :3, 3], dst[:, :3, 3]
    ds, dd = a - a.mean(0), b - b.mean(0)
    if np.mean(ds**2) < 1e-6 / 3:
        return None
    rigid = np.eye(4)
    rot = _rotation(src, dst, ds * (fixed_scale or 1.0), dd)
    scale = fixed_scale if fixed_scale is not None else float((dd * (ds @ rot.T)).sum() / (ds**2).sum())
    if not 0.05 < scale < 50.0:
        return None
    rigid[:3, :3], rigid[:3, 3] = rot, b.mean(0) - scale * (rot @ a.mean(0))
    return scale, rigid, float(np.median(np.linalg.norm(scale * (ds @ rot.T) - dd, axis=1)))


def apply_sim3_pose(scale: float, rigid: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Transform camera poses without scaling rotation, e.g. apply_sim3_pose(2, world, poses)."""
    scaled = np.array(pose, dtype=float, copy=True)
    scaled[..., :3, 3] *= scale
    return rigid @ scaled


def fit_rigid_with_scale(src_poses: Poses, dst_poses: Poses, scale: float) -> tuple[np.ndarray, float] | None:
    """Use depth to constrain baselines, e.g. fit_rigid_with_scale(decoded, stored, depth_scale)."""
    fit = umeyama_sim3(src_poses, dst_poses, fixed_scale=scale)
    return None if fit is None else fit[1:]


def _samples(count: int) -> Iterable[tuple[int, ...]]:
    # Keep exhaustive triples for small maps, bounded samples for longer flights.
    if count <= 14:
        return combinations(range(count), 3)
    rng = np.random.default_rng(0)
    return (tuple(rng.choice(count, 3, replace=False)) for _ in range(300))


def _inliers(src: np.ndarray, dst: np.ndarray, limit: float) -> np.ndarray:
    best = np.empty(0, dtype=int)
    best_error = np.inf
    for sample in _samples(len(src)):
        fit = umeyama_sim3(src[list(sample)], dst[list(sample)])
        if fit is None:
            continue
        scale, rigid, _ = fit
        delta = apply_sim3_pose(scale, rigid, src)[:, :3, 3] - dst[:, :3, 3]
        errors = np.linalg.norm(delta, axis=1)
        good = np.flatnonzero(errors <= limit)
        if len(good) and (len(good), -np.median(errors[good])) > (len(best), -best_error):
            best, best_error = good, np.median(errors[good])
    return best


def ransac_umeyama_sim3(
    src_poses: Poses, dst_poses: Poses, *, inlier_thresh_m: float = 0.22, min_inliers: int = 4
) -> tuple[float, np.ndarray, float, int] | None:
    """Fit noisy live anchors, e.g. ransac_umeyama_sim3(decoded, stored, min_inliers=4)."""
    src, dst = np.asarray(src_poses), np.asarray(dst_poses)
    if len(src) < max(3, min_inliers) or src.shape != dst.shape:
        return None
    full = umeyama_sim3(src, dst)
    if full is not None:
        delta = apply_sim3_pose(*full[:2], src)[:, :3, 3] - dst[:, :3, 3]
        if np.all(np.linalg.norm(delta, axis=1) <= inlier_thresh_m):
            return *full, len(src)
    good = _inliers(src, dst, inlier_thresh_m)
    if len(good) < min_inliers:
        return None
    fit = umeyama_sim3(src[good], dst[good])
    return None if fit is None else (*fit, len(good))

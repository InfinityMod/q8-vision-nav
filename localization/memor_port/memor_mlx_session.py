# Derived from Memor, Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# Modified: edge masks, sizes and poses rewritten in NumPy, with a streaming session around the MLX model.
# FAIR Noncommercial Research License, see LICENSE in this folder.
#
# The edge masks follow utils3d, through Memor: MIT License, Copyright (c) 2022 EasternJournalist.
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""Streaming MLX state, exposed via memor_mlx.MlxMemorSession.

Seed or restore an ordered prefix, then use extend_batch for new views.
KV projection and stale depth bookkeeping stay internal to the session.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from typing import TYPE_CHECKING

import torch
import cv2
import mlx.core as mx
import numpy as np

from board_hold import SQUARE_M
from localization.memor_fusion import fuse_patches, validate_history
from localization.memor_latent import view_id

if TYPE_CHECKING:
    from localization.memor_port.memor_mlx import MlxMemorGeometry

DecodedViews = list[tuple[int, float, np.ndarray, np.ndarray]]


def inference_size_hw(height: int, width: int, *, long_side: int = 256, patch_size: int = 16) -> tuple[int, int]:
    """Patch-aligned (H, W) preserving aspect ratio."""
    if long_side % patch_size != 0:
        raise ValueError(f"long_side ({long_side}) must be a multiple of patch_size ({patch_size})")
    scale = long_side / max(height, width)
    out_h = max(patch_size, math.floor(height * scale / patch_size + 0.5) * patch_size)
    out_w = max(patch_size, math.floor(width * scale / patch_size + 0.5) * patch_size)
    return (out_h, out_w)


def _pose_7d_to_matrix(pose_7d: np.ndarray) -> np.ndarray:
    """(V, 7) [tx, ty, tz, qx, qy, qz, qw] -> (V, 4, 4) float64 c2w matrices."""
    V = pose_7d.shape[0]
    out = np.zeros((V, 4, 4), dtype=np.float64)
    out[:, 3, 3] = 1.0
    out[:, :3, 3] = pose_7d[:, :3]
    q = pose_7d[:, 3:]
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    out[:, 0, 0] = 1 - 2 * (y * y + z * z)
    out[:, 0, 1] = 2 * (x * y - w * z)
    out[:, 0, 2] = 2 * (x * z + w * y)
    out[:, 1, 0] = 2 * (x * y + w * z)
    out[:, 1, 1] = 1 - 2 * (x * x + z * z)
    out[:, 1, 2] = 2 * (y * z - w * x)
    out[:, 2, 0] = 2 * (x * z - w * y)
    out[:, 2, 1] = 2 * (y * z + w * x)
    out[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def _non_edge_masks(
    world_points: np.ndarray, c2w: np.ndarray, normal_tol: float = 5.0, depth_rtol: float = 0.03
) -> np.ndarray:
    """Exact numpy equivalent of memor.utils.edges.non_edge_masks."""

    def max_pool_3x3(vals: np.ndarray, pad: float) -> np.ndarray:
        padded = np.pad(vals, [(0, 0)] * (vals.ndim - 2) + [(1, 1), (1, 1)], constant_values=pad)
        h, w = vals.shape[-2:]
        return np.max([padded[..., dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3)], axis=0)

    keep = np.ones(world_points.shape[:-1], dtype=bool)
    for idx, (world, pose) in enumerate(zip(world_points, c2w)):
        rot, center = pose[:3, :3].astype(np.float32), pose[:3, 3].astype(np.float32)
        with np.errstate(invalid="ignore", over="ignore"):
            depth = (world - center) @ rot[:, 2]
        mask = np.isfinite(world).all(axis=-1) & np.isfinite(depth) & (depth > 0)
        if not mask.any():
            continue
        h, w = mask.shape
        valid = np.zeros((h + 2, w + 2), dtype=bool)
        valid[1:-1, 1:-1] = mask
        pts = np.zeros((h + 2, w + 2, 3), dtype=np.float32)
        pts[1:-1, 1:-1] = np.where(mask[..., None], world, 0.0)
        c = pts[1:-1, 1:-1]
        up, left, down, right = pts[:-2, 1:-1] - c, pts[1:-1, :-2] - c, pts[2:, 1:-1] - c, pts[1:-1, 2:] - c
        normals = np.stack([np.cross(up, left), np.cross(left, down), np.cross(down, right), np.cross(right, up)])
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12
        pv = (
            np.stack(
                [
                    valid[:-2, 1:-1] & valid[1:-1, :-2],
                    valid[1:-1, :-2] & valid[2:, 1:-1],
                    valid[2:, 1:-1] & valid[1:-1, 2:],
                    valid[1:-1, 2:] & valid[:-2, 1:-1],
                ]
            )
            & valid[None, 1:-1, 1:-1]
        )
        n = (normals * pv[..., None]).sum(axis=0)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        n_mask = pv.any(axis=0)
        n = np.where(n_mask[..., None], n, 0.0)
        n_pad = np.pad(n, ((1, 1), (1, 1), (0, 0)), mode="edge")
        m_pad = np.pad(n_mask, 1, mode="edge")
        angle = np.zeros((h, w), dtype=np.float32)
        for dy in range(3):
            for dx in range(3):
                other = n_pad[dy : dy + h, dx : dx + w]
                ov = m_pad[dy : dy + h, dx : dx + w]
                cos = np.clip((n * other).sum(axis=-1), -1.0, 1.0)
                angle = np.maximum(angle, np.where(ov, np.arccos(cos), 0.0))
        norm_edge = max_pool_3x3(angle, -np.inf) > np.deg2rad(normal_tol)
        with np.errstate(invalid="ignore", divide="ignore"):
            hi = max_pool_3x3(np.where(mask, depth, -np.inf), -np.inf)
            lo = max_pool_3x3(np.where(mask, -depth, -np.inf), -np.inf)
            d_edge = mask & ((hi + lo) / depth > depth_rtol)
        keep[idx] = ~(norm_edge & d_edge)
    return keep


class MlxMemorSession:
    """Drop-in MLX streaming session with the exact same interface as LiveMemorSession."""

    def __init__(
        self,
        engine: MlxMemorGeometry,
        *,
        long_side: int = 256,
        max_views: int = 24,
    ) -> None:
        self._engine = engine
        self._size_hw = inference_size_hw(360, 640, long_side=long_side)
        self._max_views = int(max_views)
        self._grid_hw: tuple[int, int] | None = None
        self._aat_ks: list[mx.array] | None = None
        self._aat_vs: list[mx.array] | None = None
        self._vct_k: mx.array | None = None
        self._vct_v: mx.array | None = None
        self._raw_embeddings: list[mx.array] = []
        self._view_ids: list[str] = []
        self._retained: list[int] = []
        self._support: np.ndarray | None = None
        self._patch_feats: list[mx.array] = []
        self._decoded_at_views: list[int] = []
        self._refresh_per_extend = 2
        self._base_count = 0
        self._first: tuple[float, np.ndarray] | None = None
        self.pictures: list[np.ndarray] = []
        self.depths: list[np.ndarray] = []
        self.places: list[np.ndarray] = []
        self.stamps: list[float] = []

    def _prep(self, bgrs: list[np.ndarray]) -> mx.array:
        from localization.room_map import straight

        h, w = self._size_hw
        small = np.stack([cv2.resize(straight(p), (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1] for p in bgrs])
        return mx.array(small.astype(np.float32) / 255.0)

    def _decode_indices(self, indices: list[int]) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
        """Decode the depths of these views. The places and the unit of all follow, and all are returned.

        Every new view changes Memor's unit, its guess of the size (0.11 to 0.18 in one flight) and its frame:
        views kept from before did not fit the new ones.
        """
        assert self._vct_k is not None and self._vct_v is not None
        num_views = len(self.pictures)
        scale = self._engine.decode_scale(self._vct_k, self._vct_v)
        poses_7d = self._engine.decode_poses_7d(mx.concatenate(self._patch_feats, axis=0), self._vct_k, self._vct_v)
        poses_7d[:, :3] *= scale
        c2w_abs = _pose_7d_to_matrix(poses_7d)
        anchor_inv = np.linalg.inv(c2w_abs[0])
        self.places = list(np.einsum("ij,vjk->vik", anchor_inv, c2w_abs))

        pf_pts = mx.concatenate([self._patch_feats[i] for i in indices], axis=0)
        local_pts = self._engine.decode_local_points(pf_pts, self._vct_k, self._vct_v) * float(scale)
        c2w_sel = np.stack([self.places[i] for i in indices], axis=0)
        world_pts = np.einsum("vij,vhwj->vhwi", c2w_sel[:, :3, :3], local_pts) + c2w_sel[:, None, None, :3, 3]
        depth = local_pts[..., 2].astype(np.float32)
        valid = np.isfinite(world_pts).all(axis=-1) & np.isfinite(local_pts).all(axis=-1) & (depth > 0.0)
        valid &= _non_edge_masks(world_pts.astype(np.float32), c2w_sel)
        masked_depths = (depth * valid).astype(np.float32)

        # The guess does not follow the unit well (old views lay 0.3 to 0.7 m off): what the views decoded again show counts.
        # Pick the refreshed view with the tightest relative spread (p90-p10)/med instead of pooling pixels across views:
        # in a test flight, drifting far-room views (v8-v12, 1.6-4.8% spread) pulled unit off start-room views (0.3-0.4% spread).
        grown = [
            (i, new[both] / self.depths[i][both])
            for i, new in zip(indices, masked_depths)
            if self.depths[i].size and (both := (new > 0) & (self.depths[i] > 0)).any()
        ]
        stats = []
        for i, ratios in grown:
            p10, med, p90 = (float(x) for x in np.percentile(ratios, [10, 50, 90]))
            stats.append((len(ratios), (p90 - p10) / med, p10, med, p90, i))
        eligible = [s for s in stats if s[0] >= 20] or stats
        chosen = min(eligible, key=lambda s: s[1]) if eligible else None
        unit = np.float32(chosen[3] if chosen is not None else 1.0)
        if stats:
            parts = [
                f"v{i}(age={num_views - self._decoded_at_views[i]},n={n}):{p10:.3f}/{med:.3f}/{p90:.3f}"
                + ("*" if i == chosen[5] else "")
                for n, _, p10, med, p90, i in stats
            ]
            print(
                f"[live_memor_mlx] unit v={num_views} scale={scale:.4f} unit={float(unit):.4f} {' '.join(parts)}",
                file=sys.stderr,
                flush=True,
            )
        for i in set(range(num_views)) - set(indices):
            self.depths[i] = self.depths[i] * unit
        for pos, idx in enumerate(indices):
            self.depths[idx] = masked_depths[pos]
            self._decoded_at_views[idx] = num_views
        return [(i, self.stamps[i], self.depths[i], self.places[i]) for i in range(num_views)]

    def _record_views(
        self,
        features: mx.array,
        pictures: list[np.ndarray],
        stamps: list[float],
        ids: list[str],
    ) -> None:
        for i, (picture, stamp) in enumerate(zip(pictures, stamps, strict=True)):
            self._patch_feats.append(features[i : i + 1])
            self.pictures.append(picture.copy())
            self.depths.append(np.empty((0, 0), dtype=np.float32))
            self.places.append(np.eye(4, dtype=np.float64))
            self.stamps.append(float(stamp))
            self._decoded_at_views.append(0)
        self._view_ids.extend(ids)

    def _encode_group(self, bgrs: list[np.ndarray], stamps: list[float]) -> None:
        if len(stamps) != len(bgrs) or len(self.pictures) + len(bgrs) > self._max_views:
            raise ValueError(
                f"Got {len(bgrs)} views and {len(stamps)} stamps, expected equal counts within {self._max_views} views"
            )
        features, tokens, grid = self._engine.encode_views(self._prep(bgrs))
        if self._aat_ks is None:
            result = self._engine.build_initial_with_emb(tokens, grid)
            self._base_count = len(bgrs)
        else:
            result = self._engine.extend_group(tokens, grid, self._aat_ks, self._aat_vs, self._vct_k, self._vct_v)
        emb, keys, values, vk, vv = result
        features = features.astype(mx.bfloat16)
        mx.eval(features, emb, *keys, *values, vk, vv)
        self._grid_hw = grid
        self._aat_ks, self._aat_vs, self._vct_k, self._vct_v = keys, values, vk, vv
        self._raw_embeddings.append(emb)
        self._record_views(features, bgrs, stamps, [view_id(p) for p in bgrs])

    def _prefix(self) -> tuple[list[int], np.ndarray]:
        if self._grid_hw is None:
            raise ValueError("Got zero MLX grids, expected one encoded room")
        n = len(self._patch_feats)
        new = n - len(self._retained)
        ids = self._retained + list(range(len(self._view_ids) - new, len(self._view_ids)))
        counts = np.ones((n, math.prod(self._grid_hw)), dtype=np.int64)
        if self._support is not None:
            counts[: len(self._retained)] = self._support
        return ids, counts

    def consolidate(self, poses: np.ndarray, depths: np.ndarray) -> list[int]:
        """Fuse the verified prefix before live extension, e.g. session.consolidate(room.places, room.depths)."""
        from localization.room_map import patch_intrinsics

        ids, counts = self._prefix()
        if len(poses) != len(self._view_ids) or len(depths) != len(poses):
            raise ValueError(f"Got {len(poses)} poses, {len(depths)} depths, expected {len(self._view_ids)} of each")
        grid = self._grid_hw
        assert grid is not None
        raw = mx.concatenate(self._raw_embeddings).astype(mx.float32)
        tokens = torch.from_numpy(np.array(raw, copy=True)).reshape(len(ids), -1, self._engine.dim)
        kept = fuse_patches(tokens, torch.from_numpy(counts), grid, poses[ids], depths[ids], patch_intrinsics(grid))
        if len(kept) < len(ids):
            emb = mx.array(tokens[kept].flatten(0, 1).numpy()).astype(mx.bfloat16)
            features = mx.concatenate([self._patch_feats[i] for i in kept])
            self._install_prefix(emb, features, grid, [self.stamps[i] for i in kept], self._view_ids.copy())
        self._base_count = len(kept)
        self._retained, self._support = [ids[i] for i in kept], counts[kept]
        return self._retained.copy()

    def _install_prefix(
        self, raw: mx.array, features: mx.array, grid: tuple[int, int], stamps: list[float], ids: list[str]
    ) -> None:
        # Project before replacing the current session so a failed load keeps its old KV pages.
        keys, values, vk, vv = self._engine.project_from_embeddings(raw, grid, len(stamps))
        mx.eval(raw, features, *keys, *values, vk, vv)
        self.close()
        self._base_count = len(stamps)
        self._grid_hw, self._raw_embeddings = grid, [raw]
        self._aat_ks, self._aat_vs, self._vct_k, self._vct_v = keys, values, vk, vv
        placeholders = [np.empty((0, 0, 3), np.uint8)] * len(stamps)
        self._record_views(features, placeholders, stamps, ids)

    def save_latent(self, path: Path) -> Path:
        """Cache the MLX prefix without RGB or KV pages, e.g. session.save_latent(path)."""
        if not self._raw_embeddings:
            raise RuntimeError("Got zero latent views, expected an initialized session")
        retained, counts = self._prefix()
        tensors = {
            "raw_embeddings": mx.concatenate(self._raw_embeddings),
            "patch_feats": mx.concatenate(self._patch_feats),
            "patch_support": mx.array(counts.astype(np.int32)),
        }
        meta = {
            "format_version": "3",
            "bits": str(self._engine.bits),
            "size_hw": json.dumps(self._size_hw),
            "view_ids": " ".join(self._view_ids),
            "source_indices": json.dumps(retained),
            "stamps": json.dumps(self.stamps),
        }
        return self._write_cache(path, tensors, meta)

    @staticmethod
    def _write_cache(path: Path, tensors: dict[str, mx.array], meta: dict[str, str]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        # MLX auto-appends the extension if the temporary filename ends in .tmp.
        with TemporaryDirectory(dir=path.parent) as temp:
            part = Path(temp) / "cache.safetensors"
            mx.save_safetensors(str(part), tensors, metadata=meta)
            part.replace(path)
        return path

    def _validate_cache(self, arrays: dict[str, mx.array], meta: dict[str, str], count: int) -> tuple[int, int]:
        expected = {"bits": str(self._engine.bits), "size_hw": json.dumps(self._size_hw)}
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(f"MLX {key} {meta.get(key)!r}, expected {value!r}")
        h, w = (n // self._engine.patch_size for n in self._size_hw)
        if not 2 <= count <= self._max_views or len(json.loads(meta["stamps"])) != count:
            raise ValueError(f"Got {count} cached views, expected 2..{self._max_views} timestamped views")
        shapes = {
            "patch_feats": (count, h, w, self._engine.dim),
            "raw_embeddings": (count * (h * w + 1), self._engine.dim),
        }
        for key, shape in shapes.items():
            if arrays[key].shape != shape or arrays[key].dtype != mx.bfloat16:
                raise ValueError(f"MLX {key} {arrays[key].shape} {arrays[key].dtype}, expected {shape} bfloat16")
        return h, w

    def load_latent(self, path: Path) -> int:
        """Return the number of source images covered, e.g. count = session.load_latent(path)."""
        arrays, meta = mx.load(str(path), return_metadata=True)
        ids = meta["view_ids"].split()
        version = meta.get("format_version")
        if version not in ("2", "3"):
            raise ValueError(f"MLX format {version!r}, expected 2 or 3")
        retained = list(range(len(ids))) if version == "2" else json.loads(meta["source_indices"])
        grid = self._validate_cache(arrays, meta, len(retained))
        shape = (len(retained), math.prod(grid))
        counts = np.ones(shape, np.int64) if version == "2" else np.asarray(arrays["patch_support"])
        validate_history(np.asarray(retained), counts, len(ids), shape)
        stamps = [float(t) for t in json.loads(meta["stamps"])]
        self._install_prefix(arrays["raw_embeddings"], arrays["patch_feats"], grid, stamps, ids)
        self._retained, self._support = retained, counts
        return len(ids)

    def extend_batch(
        self,
        bgrs: list[np.ndarray],
        stamps: list[float],
        *,
        anchor_depth_indices: list[int] | None = None,
    ) -> DecodedViews:
        """Encode just the new causal group, e.g. session.extend_batch(frames, stamps)."""
        old = len(self._patch_feats)
        if not bgrs or old >= self._max_views:
            return []
        if not old:
            return self.seed(bgrs, stamps)
        self._encode_group(bgrs, stamps)
        if anchor_depth_indices is None:
            # Keep the refreshed views inside the original metric prefix even on long flights.
            n = self._base_count
            anchor_depth_indices = sorted({0, n // 3, 2 * n // 3, n - 1})
        refreshed = [i for i in anchor_depth_indices if 0 <= i < old]
        indices = refreshed + list(range(old, len(self.pictures)))
        decoded = self._decode_indices(indices)
        # Stale depths help the standalone tracker, but must never vote on the current metric scale.
        empty = np.empty((0, 0), np.float32)
        return [(i, st, d if i in indices else empty, pose) for i, st, d, pose in decoded]

    def seed(self, bgrs: list[np.ndarray], stamps: list[float]) -> DecodedViews:
        """Start a fresh anchored session, e.g. session.seed(pictures, stamps)."""
        if len(bgrs) < 2:
            raise ValueError(f"Got {len(bgrs)} pictures, expected at least two")
        self.close()
        self._encode_group(bgrs[: self._max_views], stamps[: self._max_views])
        # Two anchors give the rolling scale refresh a valid reference.
        return self._decode_indices([0, 1])

    def add(self, bgr: np.ndarray, stamp: float) -> DecodedViews:
        """Stream a standalone view, e.g. session.add(frame, stamp)."""
        if len(self.pictures) >= self._max_views:
            return []
        if self._aat_ks is None:
            if self._first is None:
                self._first = stamp, bgr.copy()
                return []
            first_stamp, first = self._first
            return self.seed([first, bgr], [first_stamp, stamp])
        # Rolling VCT refresh keeps the standalone tracker in the new unit.
        idx = len(self.pictures)
        stale = sorted(range(idx), key=self._decoded_at_views.__getitem__)[: self._refresh_per_extend]
        self._encode_group([bgr], [stamp])
        return self._decode_indices(stale + [idx])

    def save_room(self, rooms_dir: Path, *, square_m: float = SQUARE_M) -> str | None:
        if len(self.pictures) < 3:
            raise ValueError(f"only {len(self.pictures)} live keyframes captured (need >= 3)")
        if any(pic.size == 0 for pic in self.pictures):
            raise ValueError(f"Cannot export {len(self.pictures)} latent views without their original RGB frames")
        from localization.room_map import RoomMap, align_memor_frame

        # Re-decode all cached views jointly against the final VCT memory bank before saving
        # so every view shares one consistent scale and coordinate frame (offline-grade sharpness).
        if self._engine is not None and self._vct_k is not None and len(self._patch_feats) == len(self.pictures):
            t0 = time.perf_counter()
            self._decode_indices(list(range(len(self.pictures))))
            print(
                f"[live_memor_mlx] joint re-decode ({len(self.pictures)} views) in {time.perf_counter() - t0:.2f} s",
                file=sys.stderr,
                flush=True,
            )

        rooms_dir.mkdir(parents=True, exist_ok=True)
        size, world, sizes = align_memor_frame(
            self.pictures, self.depths, self.places, square_m, min_boards=2, cameras_above_floor=True
        )
        low, high = np.percentile(sizes, [10, 90]) / np.median(sizes)
        if high - low > 0.25:
            raise ValueError(f"board scale spread too high ({(high - low) * 100:.1f}% across {len(sizes)} boards)")
        scaled_depths = np.asarray(self.depths, dtype=np.float32) * float(size)
        scaled_places = np.asarray(self.places, dtype=float).copy()
        scaled_places[:, :3, 3] *= float(size)
        room = RoomMap(np.asarray(self.pictures), scaled_depths, world @ scaled_places)
        room.sizes = sizes
        target = rooms_dir / time.strftime("room_%Y%m%d-%H%M%S.npz")
        part = target.with_name("." + target.name)
        room.save(part)
        part.rename(target)
        return target.name

    def close(self) -> None:
        self._aat_ks = self._aat_vs = None
        self._vct_k = self._vct_v = None
        self._first = None
        self._grid_hw = None
        self._base_count = 0
        self._view_ids.clear()
        self._retained.clear()
        self._support = None
        self.pictures.clear()
        self.depths.clear()
        self.places.clear()
        self.stamps.clear()
        self._decoded_at_views.clear()
        self._raw_embeddings.clear()
        self._patch_feats.clear()
        mx.clear_cache()

# Derived from Memor, Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# Modified: a scene memory that merges the patches of known places.
# FAIR Noncommercial Research License, see LICENSE in this folder.
"""Memor SceneMemory for aligned flights. Call consolidate before extend and after decoding.

The AAT bank owns fused patch tokens. Encoder queries stay tied to a real camera.
Projection, association and replacement of derived caches are internal.
"""

from __future__ import annotations

import numpy as np
import torch
from memor import InferenceConfig, Memor, SceneMemory
from memor._device import is_unified_memory_device
from memor.engine.accelerated import AcceleratedMemoryBackend

from localization.memor_port.memor_dense import DenseSceneBackend
from localization.memor_fusion import fuse_patches

Tensors = dict[str, torch.Tensor]


def _backend(raw: torch.Tensor, model: Memor, config: InferenceConfig) -> AcceleratedMemoryBackend:
    name = config.resolve_backend(model.device)
    weights, kv = config.resolve_quantization(name)
    device = model.device if is_unified_memory_device(model.device) else torch.device("cpu")

    dense = weights and config.aat_cache_bytes == 0 and config.routing != "sparse"
    backend = DenseSceneBackend if dense else AcceleratedMemoryBackend
    return backend(
        name=name,
        model=model,
        config=config,
        accel_config=config.resolve_accelerated_config(name),
        compute_dtype=config.resolve_compute_dtype(model.device),
        embedding_bank=None,
        pending_raw_embeddings=raw.to(device=device, dtype=config.embedding_dtype).contiguous(),
        uses_w8a16=weights,
        uses_kv_int8=kv,
        folded_scales=int(model.is_folded),
        used_host_residual=False,
    )


def restore(tensors: Tensors, model: Memor, config: InferenceConfig) -> AlignedSceneMemory:
    """Restore a fresh attention bank, e.g. restore(checkpoint, model, config)."""
    offload = config.offload_query_features_to_cpu and not is_unified_memory_device(model.device)
    device = torch.device("cpu") if offload else model.device
    query = tensors["query_features"].to(device=device, dtype=config.resolve_compute_dtype(model.device))
    cls = tensors["cls_tokens"].to(device)
    return _assemble(tensors, query, cls, model, config)


def _assemble(
    tensors: Tensors, query: torch.Tensor, cls: torch.Tensor, model: Memor, config: InferenceConfig
) -> AlignedSceneMemory:
    n, _, h, w = query.shape
    patch = model.config.patch_size
    memory = AlignedSceneMemory(
        model=model,
        image_hw=(h * patch, w * patch),
        patch_grid_hw=(h, w),
        tokens_per_view=h * w + 1,
        inference_config=config,
        backend=_backend(tensors["raw_embeddings"], model, config),
        query_features=list(query.split(1)),
        query_groups=[(0, n, query)],
        cls_tokens=cls if cls.numel() else None,
        frame_summaries=tensors["frame_summaries"],
        view_images_u8=None,
    )
    memory.patch_support = tensors["patch_support"]
    memory.source_indices = tensors["source_indices"]
    memory.source_count = int(tensors["source_count"].item())
    return memory


class AlignedSceneMemory(SceneMemory):
    """Accelerated Memor with geometry-aware AAT fusion, e.g. scene.consolidate(poses, depths, camera)."""

    patch_support: torch.Tensor
    source_indices: torch.Tensor
    source_count: int

    def extend(self, new_images: torch.Tensor) -> AlignedSceneMemory:
        """Append a causal group, e.g. scene.extend(flight[:5])."""
        super().extend(new_images)
        added = self.num_views - len(self.source_indices)
        ids = torch.arange(self.source_count, self.source_count + added)
        self.source_indices = torch.cat((self.source_indices, ids))
        self.source_count += added
        fresh = self.patch_support.new_ones((added, self.tokens_per_view - 1))
        self.patch_support = torch.cat((self.patch_support, fresh))
        return self

    @torch.no_grad()
    def consolidate(self, poses: np.ndarray, depths: np.ndarray, camera: np.ndarray) -> None:
        """Fuse aligned historical patches, e.g. scene.consolidate(c2w, metric_depth, patch_intrinsics)."""
        n = self.num_views
        # Work on a private CPU copy so an interrupted merge never changes old KV banks.
        raw = self.memory_tokens_slice(0, self.total_memory_tokens).to("cpu", copy=True)
        tokens = raw.reshape(n, self.tokens_per_view, self.embed_dim)
        support = self.patch_support.clone()
        kept = fuse_patches(tokens, support, self.patch_grid_hw, poses, depths, camera)
        if len(kept) < n:
            self._replace_views(kept, tokens[kept].flatten(0, 1), support[kept])

    def _replace_views(self, kept: list[int], raw: torch.Tensor, support: torch.Tensor) -> None:
        query = self.load_query_features(kept).to(self._query_features[0].device)
        cls = self.cls_tokens[kept] if self.cls_tokens is not None else None
        backend = _backend(raw, self._model, self.config)
        # Both AAT and persistent VCT projections refer to the old token order and values.
        self.clear_cached()
        self._backend.close()
        self._backend = backend
        self._num_views = len(kept)
        self._query_features = list(query.split(1))
        self._query_groups = [(0, len(kept), query)]
        self._frame_summaries = self._frame_summaries[kept]
        self._cls_tokens = cls
        self._cached_patch_means = None
        self.source_indices = self.source_indices[kept]
        self.patch_support = support
        self._version += 1

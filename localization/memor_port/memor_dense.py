# Derived from Memor, Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# Modified: keeps the keys and values of only one attention site in memory.
# FAIR Noncommercial Research License, see LICENSE in this folder.
"""Bound the working set of dense Memor extension for the offline W8A16 worker.

Use DenseSceneBackend through memor_latent.load_scene_memory. Memor still owns the
causal group, projections and attention kernels. Only one site's KV is resident.
"""

from __future__ import annotations

from functools import partial

import torch
from memor.engine.accelerated import AcceleratedMemoryBackend
from memor.engine.quantization import W8A16PackedKVExporter
from memor.kernels.rope import apply_rope_2d_single
from memor.models.blocks import linear_in_dtype


def _project_rows(exporter: W8A16PackedKVExporter, slot: int, tokens: torch.Tensor, heads: int) -> torch.Tensor:
    rows = slice(slot * exporter.dim, (slot + 1) * exporter.dim)
    weight, bias = exporter.dequantize(tokens.dtype, row_slice=rows)
    projected = linear_in_dtype(tokens, weight, bias, tokens.dtype)
    return projected.reshape(1, len(tokens), heads, -1)


def _dense_queries(q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, scale: float) -> torch.Tensor:
    # Bound each score tile as the room grows. Above 32K keys the MPS fallback
    # can materialize full FP32 scores (59 x 577 tokens).
    chunk = max(1, min(256, (64 * 32_768) // keys.shape[1]))
    if q.device.type == "mps":
        # Different history lengths leave large inactive Metal heaps between groups.
        torch.mps.empty_cache()
    kh, vh = keys.transpose(1, 2).contiguous(), values.transpose(1, 2).contiguous()
    chunks = []
    for part in q.split(chunk):
        query = part[None].transpose(1, 2).contiguous()
        result = torch.nn.functional.scaled_dot_product_attention(query, kh, vh, scale=scale)
        chunks.append(result[0].transpose(0, 1))
        if q.device.type == "mps" and keys.shape[1] > 32_768:
            torch.mps.synchronize()
    return torch.cat(chunks)


class DenseSceneBackend(AcceleratedMemoryBackend):
    """Stream folded KV projections into fused dense attention on Apple Silicon."""

    def _attend(
        self,
        history: torch.Tensor,
        grid: tuple[int, int],
        site: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        topk: int,
        use_sparse: bool,
        scale: float,
    ) -> torch.Tensor:
        consolidator = self._model.consolidator
        exporter = consolidator.kv_exporter
        heads = self._model.config.num_heads
        keys = _project_rows(exporter, site, history, heads)
        rotated = apply_rope_2d_single(
            keys, consolidator.rope_periods, grid, tokens_per_view=grid[0] * grid[1] + 1, specials_first=False
        )
        all_keys = torch.cat((rotated, k[None]), dim=1)
        del keys, rotated
        values = _project_rows(exporter, site + exporter.num_sites, history, heads)
        all_values = torch.cat((values, v[None]), dim=1)
        del values
        return _dense_queries(q, all_keys, all_values, scale)

    @torch.no_grad()
    def extend(self, memory_tokens: torch.Tensor, *, tokens_per_view: int, patch_grid_hw: tuple[int, int]) -> None:
        """Append one causal group, called by e.g. memory.extend(flight_images)."""
        trunk = self._model.consolidator
        if not trunk.exporter_norm_folded or not isinstance(trunk.kv_exporter, W8A16PackedKVExporter):
            raise ValueError(f"Expected folded W8A16 exporter, got {type(trunk.kv_exporter).__name__}")
        raw = self.memory_tokens_slice(0, self.total_memory_tokens)
        history = torch.nn.functional.layer_norm(raw.float(), (raw.shape[1],), eps=self._model.config.norm_eps).to(
            self.compute_dtype
        )
        added = trunk.forward_causal_group(
            memory_tokens,
            tokens_per_view=tokens_per_view,
            patch_grid_hw=patch_grid_hw,
            cache_tokens=len(raw),
            global_attention_fn=partial(self._attend, history, patch_grid_hw),
            compute_dtype=self.compute_dtype,
            routing="dense",
        )
        self._pending_raw_embeddings = torch.cat([raw, added.reshape(-1, raw.shape[1]).to(raw.dtype)])

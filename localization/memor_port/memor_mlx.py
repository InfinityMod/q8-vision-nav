#!/usr/bin/env python3
# Derived from Memor, Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# Modified: rewritten from PyTorch for MLX with 8-bit and 4-bit weights.
# FAIR Noncommercial Research License, see LICENSE in this folder.
# The encoder follows DINOv3 (Meta Platforms, https://github.com/facebookresearch/dinov3), through Memor:
# DINOv3 License, see LICENSE-DINOv3 in this folder.
#
# The convolution head follows MoGe, through Memor: MIT License, Copyright (c) Microsoft Corporation.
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
"""Native Apple Silicon MLX Q8/Q4 implementation of META Memor's 3D geometry streaming stack.

Implements the exact geometry pipeline of META Memor:
- DINOv3Encoder (20 blocks, specials-first 2D RoPE)
- SparseAAT (16 alternating local/global blocks, patch-first 2D RoPE, causal 8-site KV cache)
- VCTKVExporter (shared VCT KV cache with ZeroCenteredHeadwiseRMSNorm)
- PointmapDecoder (4 CA-only VCT blocks + FP32 MoGeV2ConvHead)
- PoseDecoder (uniform bin-center subsampling + 4 CA-then-SA VCT blocks + FP32 CameraHead)
- ScaleDecoder (scale_token + 4 CA-only VCT blocks + FP32 ScaleMLPHead)

Loads pre-folded MLX Q8/Q4 safetensors shards produced by `memor_mlx_export.py` in ~3-5 s
and runs incremental streaming `extend(1)` + `decode([idx])` in ~0.4-0.7 s at 256px-320px.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from localization.memor_port.memor_mlx_session import (
    MlxMemorSession as MlxMemorSession,
    _pose_7d_to_matrix as _pose_7d_to_matrix,
    inference_size_hw as inference_size_hw,
)

_TWO_PI = 2.0 * math.pi


def _layer_norm_f32(x: mx.array, weight: mx.array | None, bias: mx.array | None, eps: float) -> mx.array:
    return mx.fast.layer_norm(x.astype(mx.float32), weight, bias, eps)


def _zero_centered_rmsnorm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """Head-wise RMSNorm with zero-centered gain (1 + weight) in FP32, cast back to x.dtype."""
    work = x.astype(mx.float32)
    inv_rms = mx.rsqrt(mx.mean(work * work, axis=-1, keepdims=True) + eps)
    return (work * inv_rms * (1.0 + weight.astype(mx.float32))).astype(x.dtype)


def _rope_sincos(
    periods: mx.array,
    grid_hw: tuple[int, int],
    *,
    tokens_per_view: int,
    specials_first: bool,
    num_views: int,
) -> tuple[mx.array, mx.array]:
    h, w = grid_hw
    patch_count = h * w
    half_dim = int(periods.shape[0]) * 2
    special_len = tokens_per_view - patch_count

    cy = (np.arange(h, dtype=np.float32) + 0.5) / h * 2.0 - 1.0
    cx = (np.arange(w, dtype=np.float32) + 0.5) / w * 2.0 - 1.0
    gy, gx = np.meshgrid(cy, cx, indexing="ij")
    coords = np.stack([gy.reshape(-1), gx.reshape(-1)], axis=-1)  # (H*W, 2)
    per = np.asarray(periods, dtype=np.float32)
    angles = (_TWO_PI * coords[:, :, None] / per[None, None, :]).reshape(patch_count, half_dim)
    sin_np = np.sin(angles)
    cos_np = np.cos(angles)
    if special_len > 0:
        z = np.zeros((special_len, half_dim), dtype=np.float32)
        o = np.ones((special_len, half_dim), dtype=np.float32)
        if specials_first:
            sin_np = np.concatenate([z, sin_np], axis=0)
            cos_np = np.concatenate([o, cos_np], axis=0)
        else:
            sin_np = np.concatenate([sin_np, z], axis=0)
            cos_np = np.concatenate([cos_np, o], axis=0)
    if num_views > 1:
        sin_np = np.tile(sin_np, (num_views, 1))
        cos_np = np.tile(cos_np, (num_views, 1))
    # Shape (1, 1, N, D//2) for head-major (B, H, N, D) tensors
    return mx.array(sin_np[None, None, :, :]), mx.array(cos_np[None, None, :, :])


def _apply_rope_head_major(x: mx.array, sin: mx.array, cos: mx.array) -> mx.array:
    """Apply precomputed (1, 1, N, D//2) 2D RoPE to (B, H, N, D) tensor in FP32, cast back."""
    xf = x.astype(mx.float32)
    a, b = mx.split(xf, 2, axis=-1)
    out = mx.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)
    return out.astype(x.dtype)


def _pad_replicate_nhwc(x: mx.array, pad: int) -> mx.array:
    if pad <= 0:
        return x
    return mx.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="edge")


class _RepConv2d(nn.Module):
    """FP32 Conv2d with replicate (edge) padding matching PyTorch padding_mode='replicate'."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, pad: int = 1) -> None:
        super().__init__()
        self._pad = pad
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=1, padding=0, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(_pad_replicate_nhwc(x, self._pad))


class _SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, *, bits: int, group_size: int) -> None:
        super().__init__()
        self.w12 = nn.QuantizedLinear(dim, 2 * hidden, bias=True, group_size=group_size, bits=bits)
        self.w3 = nn.QuantizedLinear(hidden, dim, bias=True, group_size=group_size, bits=bits)

    def __call__(self, x: mx.array) -> mx.array:
        gv = self.w12(x)
        g, v = mx.split(gv, 2, axis=-1)
        return self.w3(nn.silu(g) * v)


class _SelfAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int, *, bits: int, group_size: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.QuantizedLinear(dim, 3 * dim, bias=False, group_size=group_size, bits=bits)
        self.proj = nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)

    def project_qkv(
        self, x: mx.array, sin: mx.array | None, cos: mx.array | None
    ) -> tuple[mx.array, mx.array, mx.array]:
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)  # (B, H, N, D)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        if sin is not None and cos is not None:
            q = _apply_rope_head_major(q, sin, cos)
            k = _apply_rope_head_major(k, sin, cos)
        return q, k, v

    def __call__(self, x: mx.array, sin: mx.array | None = None, cos: mx.array | None = None) -> mx.array:
        B, N, _ = x.shape
        q, k, v = self.project_qkv(x, sin, cos)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(B, N, self.dim)
        return self.proj(out)


class _SelfAttnBlock(nn.Module):
    """Folded-LayerScale Pre-LN self-attention + SwiGLU block with FP32 residual stream."""

    def __init__(self, dim: int, num_heads: int, hidden: int, eps: float, *, bits: int, group_size: int) -> None:
        super().__init__()
        self.eps = eps
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = _SelfAttn(dim, num_heads, bits=bits, group_size=group_size)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = _SwiGLU(dim, hidden, bits=bits, group_size=group_size)

    def __call__(self, x_f32: mx.array, sin: mx.array | None = None, cos: mx.array | None = None) -> mx.array:
        h = _layer_norm_f32(x_f32, self.norm1.weight, self.norm1.bias, self.eps).astype(mx.bfloat16)
        x_f32 = x_f32 + self.attn(h, sin, cos).astype(mx.float32)
        h2 = _layer_norm_f32(x_f32, self.norm2.weight, self.norm2.bias, self.eps).astype(mx.bfloat16)
        return x_f32 + self.mlp(h2).astype(mx.float32)

    def finish(self, x_f32: mx.array, attended_bhnd: mx.array) -> mx.array:
        B, _, N, _ = attended_bhnd.shape
        out = attended_bhnd.transpose(0, 2, 1, 3).reshape(B, N, self.attn.dim)
        x_f32 = x_f32 + self.attn.proj(out).astype(mx.float32)
        h2 = _layer_norm_f32(x_f32, self.norm2.weight, self.norm2.bias, self.eps).astype(mx.bfloat16)
        return x_f32 + self.mlp(h2).astype(mx.float32)


class _CrossAttnReader(nn.Module):
    def __init__(self, dim: int, num_heads: int, qk_norm_eps: float, *, bits: int, group_size: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qk_norm_eps = qk_norm_eps
        self.projq = nn.QuantizedLinear(dim, dim, bias=False, group_size=group_size, bits=bits)
        self.q_norm_weight = mx.zeros((self.head_dim,), dtype=mx.float32)
        self.proj = nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)

    def __call__(self, x: mx.array, kv_k: mx.array, kv_v: mx.array) -> mx.array:
        """x: (B, Q, D), kv_k/kv_v: (1, H, K_total, head_dim)."""
        B, Q, _ = x.shape
        q = self.projq(x).reshape(B, Q, self.num_heads, self.head_dim)
        q = _zero_centered_rmsnorm(q, self.q_norm_weight, self.qk_norm_eps)
        q = q.transpose(0, 2, 1, 3)  # (B, H, Q, head_dim)
        # Broadcast shared (1, H, K, D) bank across batch B
        k = mx.broadcast_to(kv_k, (B, *kv_k.shape[1:]))
        v = mx.broadcast_to(kv_v, (B, *kv_v.shape[1:]))
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        att = att.transpose(0, 2, 1, 3).reshape(B, Q, self.dim)
        return self.proj(att)


class _VCTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        hidden: int,
        norm_eps: float,
        qk_norm_eps: float,
        *,
        with_self_attention: bool,
        bits: int,
        group_size: int,
    ) -> None:
        super().__init__()
        self.norm_eps = norm_eps
        self.with_self_attention = with_self_attention
        if with_self_attention:
            self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
            self.attn = _SelfAttn(dim, num_heads, bits=bits, group_size=group_size)
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.cross_attn = _CrossAttnReader(dim, num_heads, qk_norm_eps, bits=bits, group_size=group_size)
        self.norm3 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = _SwiGLU(dim, hidden, bits=bits, group_size=group_size)

    def __call__(self, x_f32: mx.array, kv_k: mx.array, kv_v: mx.array) -> mx.array:
        # Cross-attention runs first in both CA-only and CA-then-SA decoders.
        h2 = _layer_norm_f32(x_f32, self.norm2.weight, self.norm2.bias, self.norm_eps).astype(mx.bfloat16)
        x_f32 = x_f32 + self.cross_attn(h2, kv_k, kv_v).astype(mx.float32)
        if self.with_self_attention:
            h1 = _layer_norm_f32(x_f32, self.norm1.weight, self.norm1.bias, self.norm_eps).astype(mx.bfloat16)
            x_f32 = x_f32 + self.attn(h1).astype(mx.float32)
        h3 = _layer_norm_f32(x_f32, self.norm3.weight, self.norm3.bias, self.norm_eps).astype(mx.bfloat16)
        return x_f32 + self.mlp(h3).astype(mx.float32)


class _ResidualConvBlock(nn.Module):
    """MoGeV2 pre-activation ReLU residual conv block (no norm, replicate padding)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.c1 = _RepConv2d(channels, channels, kernel_size=3, pad=1)
        self.c2 = _RepConv2d(channels, channels, kernel_size=3, pad=1)

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.c2(nn.relu(self.c1(nn.relu(x))))


class _ConvStack(nn.Module):
    """FP32 MoGeV2 multi-level pyramid stack in NHWC layout."""

    def __init__(self, dim_in: list[int], dim_res: list[int], num_res: list[int], final_out: int | None) -> None:
        super().__init__()
        self.input_blocks = [nn.Conv2d(di, dr, kernel_size=1, stride=1, padding=0) for di, dr in zip(dim_in, dim_res)]
        self.res_blocks = [[_ResidualConvBlock(dr) for _ in range(nr)] for dr, nr in zip(dim_res, num_res)]
        # Levels 0, 1, 2 use ConvTranspose2d(2, 2) + 3x3 rep conv; level 3 uses bilinear 2x + 3x3 rep conv.
        self.up_deconv = [nn.ConvTranspose2d(dim_res[i], dim_res[i + 1], kernel_size=2, stride=2) for i in range(3)]
        self.up_conv = [_RepConv2d(dim_res[i + 1], dim_res[i + 1], kernel_size=3, pad=1) for i in range(3)]
        self.last_up = nn.Upsample(scale_factor=2, mode="linear", align_corners=False)
        self.last_conv = _RepConv2d(dim_res[3], dim_res[4], kernel_size=3, pad=1)
        self.out_conv = None if final_out is None else nn.Conv2d(dim_res[-1], final_out, kernel_size=1, stride=1, padding=0)

    def forward_hidden(self, inputs: list[mx.array]) -> list[mx.array]:
        hidden = []
        x = None
        for i in range(len(self.res_blocks)):
            feat = self.input_blocks[i](inputs[i])
            x = feat if x is None else (x + feat)
            for rb in self.res_blocks[i]:
                x = rb(x)
            hidden.append(x)
            if i < 3:
                x = self.up_conv[i](self.up_deconv[i](x))
            elif i == 3:
                x = self.last_conv(self.last_up(x))
        return hidden

    def forward_last(self, inputs: list[mx.array]) -> mx.array:
        last = self.forward_hidden(inputs)[-1]
        assert self.out_conv is not None
        return self.out_conv(last)


def _normalized_uv_nhwc(batch: int, h: int, w: int, aspect_ratio: float) -> mx.array:
    span_x = aspect_ratio / math.sqrt(1.0 + aspect_ratio * aspect_ratio)
    span_y = 1.0 / math.sqrt(1.0 + aspect_ratio * aspect_ratio)
    u = np.linspace(-span_x * (w - 1) / w, span_x * (w - 1) / w, w, dtype=np.float32)
    v = np.linspace(-span_y * (h - 1) / h, span_y * (h - 1) / h, h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v, indexing="xy")
    uv = np.stack([uu, vv], axis=-1)[None, :, :, :]  # (1, H, W, 2)
    return mx.array(np.broadcast_to(uv, (batch, h, w, 2)).copy())


class MlxMemorGeometry:
    """Complete MLX Q8/Q4 META Memor geometry engine (encoder + causal AAT + VCT geometry decoders)."""

    def __init__(self, weights_dir: Path) -> None:
        self.weights_dir = Path(weights_dir)
        cfg = json.loads((self.weights_dir / "config.json").read_text())
        meta = json.loads((self.weights_dir / "mlx_meta.json").read_text())
        self.cfg = cfg
        self.bits = int(meta["bits"])
        self.group_size = int(meta["group_size"])
        self.dim = int(cfg["embed_dim"])
        self.num_heads = int(cfg["num_heads"])
        self.head_dim = self.dim // self.num_heads
        self.patch_size = int(cfg["patch_size"])
        self.num_storage = int(cfg["num_storage_tokens"])
        self.enc_depth = int(cfg["encoder_depth"])
        self.aat_depth = int(cfg["consolidator_depth"])
        self.num_sites = self.aat_depth // 2
        self.vct_depth = int(cfg["vct_depth"])
        self.norm_eps = float(cfg["norm_eps"])
        self.qk_norm_eps = float(cfg["qk_norm_eps"])
        self.pose_downsample = int(cfg["pose_query_downsample"])
        self.hidden = int(cfg["mlp_hidden_dim"])
        self.img_mean = mx.array(np.array(cfg["image_mean"], dtype=np.float32).reshape(1, 1, 1, 3))
        self.img_std = mx.array(np.array(cfg["image_std"], dtype=np.float32).reshape(1, 1, 1, 3))

        # Load all shard tensors lazily into a flat dict, then assign into structured modules
        raw: dict[str, mx.array] = {}
        for shard in meta["shards"]:
            raw.update(mx.load(str(self.weights_dir / shard)))

        def _load_qlinear(mod: nn.QuantizedLinear, prefix: str) -> None:
            mod.weight = raw[f"{prefix}.weight"]
            mod.scales = raw[f"{prefix}.scales"]
            mod.biases = raw[f"{prefix}.biases"]
            if f"{prefix}.bias" in raw:
                mod.bias = raw[f"{prefix}.bias"]

        def _load_linear(mod: nn.Linear, prefix: str) -> None:
            mod.weight = raw[f"{prefix}.weight"]
            if f"{prefix}.bias" in raw:
                mod.bias = raw[f"{prefix}.bias"]

        def _load_ln(mod: nn.LayerNorm, prefix: str) -> None:
            mod.weight = raw[f"{prefix}.weight"]
            mod.bias = raw[f"{prefix}.bias"]

        def _load_conv(mod: nn.Conv2d | nn.ConvTranspose2d, prefix: str) -> None:
            mod.weight = raw[f"{prefix}.weight"]
            mod.bias = raw[f"{prefix}.bias"]

        def _load_sa_block(prefix: str) -> _SelfAttnBlock:
            b = _SelfAttnBlock(self.dim, self.num_heads, self.hidden, self.norm_eps, bits=self.bits, group_size=self.group_size)
            _load_ln(b.norm1, f"{prefix}.norm1")
            _load_qlinear(b.attn.qkv, f"{prefix}.attn.qkv")
            _load_qlinear(b.attn.proj, f"{prefix}.attn.proj")
            _load_ln(b.norm2, f"{prefix}.norm2")
            _load_qlinear(b.mlp.w12, f"{prefix}.mlp.w12")
            _load_qlinear(b.mlp.w3, f"{prefix}.mlp.w3")
            return b

        def _load_vct_block(prefix: str, *, with_sa: bool) -> _VCTBlock:
            b = _VCTBlock(
                self.dim,
                self.num_heads,
                self.hidden,
                self.norm_eps,
                self.qk_norm_eps,
                with_self_attention=with_sa,
                bits=self.bits,
                group_size=self.group_size,
            )
            if with_sa:
                _load_ln(b.norm1, f"{prefix}.norm1")
                _load_qlinear(b.attn.qkv, f"{prefix}.attn.qkv")
                _load_qlinear(b.attn.proj, f"{prefix}.attn.proj")
            _load_ln(b.norm2, f"{prefix}.norm2")
            _load_qlinear(b.cross_attn.projq, f"{prefix}.cross_attn.projq")
            b.cross_attn.q_norm_weight = raw[f"{prefix}.cross_attn.q_norm.weight"]
            _load_qlinear(b.cross_attn.proj, f"{prefix}.cross_attn.proj")
            _load_ln(b.norm3, f"{prefix}.norm3")
            _load_qlinear(b.mlp.w12, f"{prefix}.mlp.w12")
            _load_qlinear(b.mlp.w3, f"{prefix}.mlp.w3")
            return b

        def _load_conv_stack(stack: _ConvStack, prefix: str, num_res: list[int]) -> None:
            for i in range(5):
                _load_conv(stack.input_blocks[i], f"{prefix}.input_blocks.{i}")
            for i, nr in enumerate(num_res):
                for j in range(nr):
                    _load_conv(stack.res_blocks[i][j].c1.conv, f"{prefix}.res_blocks.{i}.{j}.layers.2")
                    _load_conv(stack.res_blocks[i][j].c2.conv, f"{prefix}.res_blocks.{i}.{j}.layers.5")
            for i in range(3):
                _load_conv(stack.up_deconv[i], f"{prefix}.resamplers.{i}.0")
                _load_conv(stack.up_conv[i].conv, f"{prefix}.resamplers.{i}.1")
            _load_conv(stack.last_conv.conv, f"{prefix}.resamplers.3.1")
            if stack.out_conv is not None:
                _load_conv(stack.out_conv, f"{prefix}.output_blocks.4")

        # 1. Encoder
        self.patch_embed = nn.Conv2d(3, self.dim, kernel_size=self.patch_size, stride=self.patch_size, bias=True)
        _load_conv(self.patch_embed, "encoder.patch_embed.proj")
        self.cls_token = raw["encoder.cls_token"]
        self.storage_tokens = raw["encoder.storage_tokens"]
        self.enc_rope_periods = raw["encoder.rope_periods"]
        self.enc_blocks = [_load_sa_block(f"encoder.blocks.{i}") for i in range(self.enc_depth)]

        # 2. Consolidator
        self.aat_rope_periods = raw["consolidator.rope_periods"]
        self.aat_blocks = [_load_sa_block(f"consolidator.blocks.{i}") for i in range(self.aat_depth)]
        self.aat_kv_exporter = nn.QuantizedLinear(
            self.dim, 2 * self.num_sites * self.dim, bias=True, group_size=self.group_size, bits=self.bits
        )
        _load_qlinear(self.aat_kv_exporter, "consolidator.kv_exporter.proj")

        # 3. Shared VCT KV Exporter
        self.vct_projk = nn.QuantizedLinear(self.dim, self.dim, bias=True, group_size=self.group_size, bits=self.bits)
        self.vct_projv = nn.QuantizedLinear(self.dim, self.dim, bias=True, group_size=self.group_size, bits=self.bits)
        _load_qlinear(self.vct_projk, "vct_kv_exporter.projk")
        _load_qlinear(self.vct_projv, "vct_kv_exporter.projv")
        self.vct_k_norm_weight = raw["vct_kv_exporter.k_norm.weight"]

        # 4. PointmapDecoder
        self.pm_blocks = [_load_vct_block(f"pointmap_decoder.blocks.{i}", with_sa=False) for i in range(self.vct_depth)]
        self.pm_norm = nn.LayerNorm(self.dim, eps=self.norm_eps)
        _load_ln(self.pm_norm, "pointmap_decoder.norm")
        dim_res = [1024, 256, 128, 64, 32]
        self.pm_neck = _ConvStack([self.dim + 2, 2, 2, 2, 2], dim_res, [0, 2, 2, 2, 0], final_out=None)
        self.pm_points = _ConvStack(dim_res, dim_res, [0, 1, 1, 1, 0], final_out=3)
        _load_conv_stack(self.pm_neck, "pointmap_decoder.head.neck", [0, 2, 2, 2, 0])
        _load_conv_stack(self.pm_points, "pointmap_decoder.head.sub_heads.points", [0, 1, 1, 1, 0])

        # 5. PoseDecoder
        self.pose_blocks = [_load_vct_block(f"pose_decoder.blocks.{i}", with_sa=True) for i in range(self.vct_depth)]
        self.pose_norm = nn.LayerNorm(self.dim, eps=self.norm_eps)
        _load_ln(self.pose_norm, "pose_decoder.norm")
        pose_h = int(cfg["pose_head_hidden_dim"])
        self.pose_mlp = [nn.Linear(self.dim, pose_h), nn.Linear(pose_h, pose_h), nn.Linear(pose_h, 7)]
        _load_linear(self.pose_mlp[0], "pose_decoder.camera_head.mlp.0")
        _load_linear(self.pose_mlp[1], "pose_decoder.camera_head.mlp.2")
        _load_linear(self.pose_mlp[2], "pose_decoder.camera_head.mlp.4")

        # 6. ScaleDecoder
        self.scale_token = raw["scale_decoder.scale_token"].reshape(1, 1, self.dim)
        self.scale_blocks = [_load_vct_block(f"scale_decoder.blocks.{i}", with_sa=False) for i in range(self.vct_depth)]
        self.scale_norm = nn.LayerNorm(self.dim, eps=self.norm_eps)
        _load_ln(self.scale_norm, "scale_decoder.norm")
        scale_h = int(cfg["scale_head_hidden_dim"])
        self.scale_proj = nn.Linear(self.dim, scale_h)
        self.scale_mlp = [nn.Linear(scale_h, scale_h), nn.Linear(scale_h, scale_h)]
        self.scale_out = nn.Linear(scale_h, 1)
        _load_linear(self.scale_proj, "scale_decoder.mlp.proj")
        _load_linear(self.scale_mlp[0], "scale_decoder.mlp.mlp.0.0")
        _load_linear(self.scale_mlp[1], "scale_decoder.mlp.mlp.1.0")
        _load_linear(self.scale_out, "scale_decoder.mlp.output_proj")

        self._rope_cache: dict[tuple, tuple[mx.array, mx.array]] = {}

    def _get_rope(self, which: str, grid_hw: tuple[int, int], tokens_per_view: int, specials_first: bool, num_views: int):
        key = (which, grid_hw, tokens_per_view, specials_first, num_views)
        if key not in self._rope_cache:
            periods = self.enc_rope_periods if which == "enc" else self.aat_rope_periods
            self._rope_cache[key] = _rope_sincos(
                periods,
                grid_hw,
                tokens_per_view=tokens_per_view,
                specials_first=specials_first,
                num_views=num_views,
            )
        return self._rope_cache[key]

    def encode_views(self, rgb_nhwc_01: mx.array) -> tuple[mx.array, mx.array, tuple[int, int]]:
        """Encode (V, H, W, 3) float32 RGB [0, 1] -> (patch_features (V, H_p, W_p, C), aat_tokens (V, H_p*W_p+1, C), grid_hw)."""
        V = int(rgb_nhwc_01.shape[0])
        normed = (rgb_nhwc_01 - self.img_mean) / self.img_std
        proj = self.patch_embed(normed)  # (V, H_p, W_p, C) FP32
        H_p, W_p = int(proj.shape[1]), int(proj.shape[2])
        patch_tokens = proj.reshape(V, H_p * W_p, self.dim)
        cls_exp = mx.broadcast_to(self.cls_token, (V, 1, self.dim))
        sto_exp = mx.broadcast_to(self.storage_tokens, (V, self.num_storage, self.dim))
        tokens = mx.concatenate([cls_exp, sto_exp, patch_tokens], axis=1)  # FP32
        tpv = int(tokens.shape[1])
        sin, cos = self._get_rope("enc", (H_p, W_p), tpv, True, 1)
        for blk in self.enc_blocks:
            tokens = blk(tokens, sin, cos)
        special_len = 1 + self.num_storage
        cls_out = tokens[:, :1, :]
        patches_out = tokens[:, special_len:, :]  # (V, H_p*W_p, C)
        aat_in = mx.concatenate([patches_out, cls_out], axis=1)  # patch-first + trailing CLS
        patch_feat = patches_out.reshape(V, H_p, W_p, self.dim)
        return patch_feat, aat_in, (H_p, W_p)

    def _export_aat_kv(self, emb_f32: mx.array, grid_hw: tuple[int, int], tpv: int, num_views: int) -> tuple[list[mx.array], list[mx.array]]:
        """Project final AAT output (N, C) -> per-site (K_site, V_site) in (1, H, N, D) bf16."""
        N = int(emb_f32.shape[0])
        std = _layer_norm_f32(emb_f32, None, None, self.norm_eps).astype(mx.bfloat16)
        packed = self.aat_kv_exporter(std)  # (N, 2 * S * C)
        packed = packed.reshape(N, 2, self.num_sites, self.num_heads, self.head_dim)
        sin, cos = self._get_rope("aat", grid_hw, tpv, False, num_views)
        ks, vs = [], []
        for s in range(self.num_sites):
            k_s = packed[:, 0, s].transpose(1, 0, 2)[None]  # (1, H, N, D)
            k_s = _apply_rope_head_major(k_s, sin, cos)
            v_s = packed[:, 1, s].transpose(1, 0, 2)[None]  # (1, H, N, D)
            ks.append(k_s)
            vs.append(v_s)
        return ks, vs

    def _export_vct_kv(self, emb_f32: mx.array) -> tuple[mx.array, mx.array]:
        """Project final AAT output (N, C) -> shared VCT (K, V) in (1, H, N, D) bf16."""
        N = int(emb_f32.shape[0])
        std = _layer_norm_f32(emb_f32, None, None, self.norm_eps).astype(mx.bfloat16)
        k = self.vct_projk(std).reshape(N, self.num_heads, self.head_dim)
        k = _zero_centered_rmsnorm(k, self.vct_k_norm_weight, self.qk_norm_eps)
        k = k.transpose(1, 0, 2)[None]  # (1, H, N, D)
        v = self.vct_projv(std).reshape(N, self.num_heads, self.head_dim).transpose(1, 0, 2)[None]
        return k, v

    def project_from_embeddings(
        self, emb: mx.array, grid_hw: tuple[int, int], num_views: int
    ) -> tuple[list[mx.array], list[mx.array], mx.array, mx.array]:
        """Reconstruct 8-site AAT KV caches and shared VCT KV bank directly from saved raw AAT tokens."""
        emb_f32 = emb.astype(mx.float32)
        tpv = grid_hw[0] * grid_hw[1] + 1
        aat_ks, aat_vs = self._export_aat_kv(emb_f32, grid_hw, tpv, num_views)
        vct_k, vct_v = self._export_vct_kv(emb_f32)
        return aat_ks, aat_vs, vct_k, vct_v

    def build_initial_with_emb(
        self, aat_in: mx.array, grid_hw: tuple[int, int]
    ) -> tuple[mx.array, list[mx.array], list[mx.array], mx.array, mx.array]:
        """Run 16-layer bidirectional AAT on (V, T, C) and return (emb_bf16, aat_ks, aat_vs, vct_k, vct_v)."""
        V, T, C = int(aat_in.shape[0]), int(aat_in.shape[1]), int(aat_in.shape[2])
        res = aat_in.reshape(1, V * T, C).astype(mx.float32)
        sin_local, cos_local = self._get_rope("aat", grid_hw, T, False, 1)
        sin_glob, cos_glob = self._get_rope("aat", grid_hw, T, False, V)
        for i, blk in enumerate(self.aat_blocks):
            if i % 2 == 0:
                res = blk(res.reshape(V, T, C), sin_local, cos_local).reshape(1, V * T, C)
            else:
                res = blk(res, sin_glob, cos_glob)
        emb = res.reshape(V * T, C).astype(mx.bfloat16)
        return emb, *self.project_from_embeddings(emb, grid_hw, V)

    def extend_group(
        self,
        aat_in_group: mx.array,
        grid_hw: tuple[int, int],
        aat_ks: list[mx.array],
        aat_vs: list[mx.array],
        vct_k: mx.array,
        vct_v: mx.array,
    ) -> tuple[mx.array, list[mx.array], list[mx.array], mx.array, mx.array]:
        """Run 16-layer causal group AAT for G new views (G, T, C) against cached KV (bidirectional within group)."""
        G, T, C = int(aat_in_group.shape[0]), int(aat_in_group.shape[1]), int(aat_in_group.shape[2])
        res = aat_in_group.reshape(1, G * T, C).astype(mx.float32)
        sin_local, cos_local = self._get_rope("aat", grid_hw, T, False, 1)
        sin_glob, cos_glob = self._get_rope("aat", grid_hw, T, False, G)
        for i, blk in enumerate(self.aat_blocks):
            if i % 2 == 0:
                res = blk(res.reshape(G, T, C), sin_local, cos_local).reshape(1, G * T, C)
            else:
                site = i // 2
                h = _layer_norm_f32(res, blk.norm1.weight, blk.norm1.bias, blk.eps).astype(mx.bfloat16)
                q, k_new, v_new = blk.attn.project_qkv(h, sin_glob, cos_glob)
                k_all = mx.concatenate([aat_ks[site], k_new], axis=2)
                v_all = mx.concatenate([aat_vs[site], v_new], axis=2)
                att = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=blk.attn.scale)
                res = blk.finish(res, att)
        emb = res.reshape(G * T, C).astype(mx.bfloat16)
        new_ks, new_vs, nk, nv = self.project_from_embeddings(emb, grid_hw, G)
        out_ks = [mx.concatenate([a, b], axis=2) for a, b in zip(aat_ks, new_ks)]
        out_vs = [mx.concatenate([a, b], axis=2) for a, b in zip(aat_vs, new_vs)]
        return emb, out_ks, out_vs, mx.concatenate([vct_k, nk], axis=2), mx.concatenate([vct_v, nv], axis=2)

    def decode_scale(self, vct_k: mx.array, vct_v: mx.array) -> float:
        tok = self.scale_token.astype(mx.float32)
        for blk in self.scale_blocks:
            tok = blk(tok, vct_k, vct_v)
        tok = _layer_norm_f32(tok, self.scale_norm.weight, self.scale_norm.bias, self.norm_eps).reshape(1, self.dim)
        x = self.scale_proj(tok)
        for layer in self.scale_mlp:
            x = nn.relu(layer(x))
        raw = self.scale_out(x)
        val = float(mx.exp(raw).reshape(()).item())
        return max(0.0, val)

    def decode_poses_7d(self, patch_feats: mx.array, vct_k: mx.array, vct_v: mx.array) -> np.ndarray:
        """Decode (V, H_p, W_p, C) query patches -> (V, 7) FP64-normalized [tx, ty, tz, qx, qy, qz, qw]."""
        V, H_p, W_p, C = int(patch_feats.shape[0]), int(patch_feats.shape[1]), int(patch_feats.shape[2]), int(patch_feats.shape[3])
        out_h = max(1, H_p // self.pose_downsample)
        out_w = max(1, W_p // self.pose_downsample)
        hi = np.minimum(np.floor((np.arange(out_h, dtype=np.float32) + 0.5) * H_p / out_h).astype(np.int32), H_p - 1)
        wi = np.minimum(np.floor((np.arange(out_w, dtype=np.float32) + 0.5) * W_p / out_w).astype(np.int32), W_p - 1)
        sub = patch_feats[:, mx.array(hi), :, :][:, :, mx.array(wi), :].reshape(V, out_h * out_w, C)
        tok = sub.astype(mx.float32)
        for blk in self.pose_blocks:
            tok = blk(tok, vct_k, vct_v)
        tok = _layer_norm_f32(tok, self.pose_norm.weight, self.pose_norm.bias, self.norm_eps)
        pooled = mx.mean(tok, axis=1)  # (V, C)
        x = nn.relu(self.pose_mlp[0](pooled))
        x = nn.relu(self.pose_mlp[1](x))
        raw = np.asarray(self.pose_mlp[2](x), dtype=np.float64)
        trans = raw[:, :3]
        quat = raw[:, 3:]
        quat = quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)
        return np.concatenate([trans, quat], axis=-1)

    def decode_local_points(self, patch_feats: mx.array, vct_k: mx.array, vct_v: mx.array) -> np.ndarray:
        """Decode (V, H_p, W_p, C) query patches -> (V, H, W, 3) FP32 up-to-scale local points."""
        V, H_p, W_p, C = int(patch_feats.shape[0]), int(patch_feats.shape[1]), int(patch_feats.shape[2]), int(patch_feats.shape[3])
        tok = patch_feats.reshape(V, H_p * W_p, C).astype(mx.float32)
        for blk in self.pm_blocks:
            tok = blk(tok, vct_k, vct_v)
        tok = _layer_norm_f32(tok, self.pm_norm.weight, self.pm_norm.bias, self.norm_eps)
        base = tok.reshape(V, H_p, W_p, C)
        target_h, target_w = H_p * self.patch_size, W_p * self.patch_size
        aspect = target_w / target_h
        neck_in = []
        for level in range(5):
            uv = _normalized_uv_nhwc(V, H_p * (2**level), W_p * (2**level), aspect)
            neck_in.append(mx.concatenate([base, uv], axis=-1) if level == 0 else uv)
        neck_feats = self.pm_neck.forward_hidden(neck_in)
        pts = self.pm_points.forward_last(neck_feats)  # (V, H, W, 3)
        mx.eval(pts)
        return np.asarray(pts, dtype=np.float32)

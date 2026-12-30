#!/usr/bin/env python3
# Derived from Memor, Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# Modified: folding rewritten in NumPy, writes MLX weights in 8 or 4 bits.
# FAIR Noncommercial Research License, see LICENSE in this folder.
"""Stream-export META Memor geometry weights from 31 GiB FP32 safetensors into folded MLX Q8/Q4 shards.

Folds LayerScale gains and AAT/VCT KV-exporter LayerNorm affines in FP32 one block at a time
(keeping peak RAM under ~4 GiB), quantizes all transformer 2D projection matrices to MLX Q8 or Q4
(group_size=64), and keeps patch_embed, norms, RoPE periods, and MoGeV2/Pose/Scale heads in FP32.

Usage:
    python localization/memor_port/memor_mlx_export.py --src localization/third_party/memor/weights
It writes weights_mlx_q8 beside the source, where the live map looks for it.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np
from safetensors import safe_open

_SHARD_LIMIT_BYTES = 2_800_000_000  # ~2.8 GiB per shard keeps export peak RAM modest


def _quantize_linear_weight(
    w_f32: np.ndarray, *, bits: int, group_size: int
) -> tuple[mx.array, mx.array, mx.array]:
    w_bf16 = mx.array(w_f32).astype(mx.bfloat16)
    wq, scales, biases = mx.quantize(w_bf16, group_size=group_size, bits=bits)
    mx.eval(wq, scales, biases)
    return wq, scales, biases


def _fold_layer_scale(w: np.ndarray, b: np.ndarray | None, gamma: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    w_out = w * gamma[:, None]
    b_out = None if b is None else b * gamma
    return w_out, b_out


def _transpose_conv_weight(key: str, arr: np.ndarray) -> np.ndarray:
    """Convert PyTorch Conv2d (O, I, kH, kW) or ConvTranspose2d (I, O, kH, kW) to MLX (O, kH, kW, I)."""
    if arr.ndim != 4:
        return arr
    # ConvTranspose2d layers in MoGeV2ConvHead are resamplers.{0,1,2}.0.weight
    if ".resamplers." in key and key.endswith(".0.weight") and ".resamplers.3." not in key:
        return np.ascontiguousarray(arr.transpose(1, 2, 3, 0))
    return np.ascontiguousarray(arr.transpose(0, 2, 3, 1))


class _ShardWriter:
    def __init__(self, dst: Path) -> None:
        self._dst = dst
        self._buf: dict[str, mx.array] = {}
        self._buf_bytes = 0
        self._shards: list[str] = []
        self._weight_map: dict[str, str] = {}

    def put(self, key: str, arr: mx.array) -> None:
        mx.eval(arr)
        self._buf[key] = arr
        self._buf_bytes += int(arr.nbytes)
        if self._buf_bytes >= _SHARD_LIMIT_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        idx = len(self._shards) + 1
        name = f"weights-{idx:03d}.safetensors"
        mx.save_safetensors(str(self._dst / name), self._buf)
        for k in self._buf:
            self._weight_map[k] = name
        self._shards.append(name)
        self._buf.clear()
        self._buf_bytes = 0
        gc.collect()
        mx.clear_cache()

    def finish(self, meta: dict) -> list[str]:
        self.flush()
        meta = dict(meta)
        meta["shards"] = self._shards
        meta["weight_map"] = self._weight_map
        (self._dst / "mlx_meta.json").write_text(json.dumps(meta, indent=2))
        return self._shards


def _export_block(
    reader,
    writer: _ShardWriter,
    prefix: str,
    *,
    has_self_attn: bool,
    has_cross_attn: bool,
    bits: int,
    group_size: int,
) -> None:
    def get(suffix: str) -> np.ndarray:
        return reader.get_tensor(f"{prefix}.{suffix}").astype(np.float32)

    def maybe(suffix: str) -> np.ndarray | None:
        k = f"{prefix}.{suffix}"
        return reader.get_tensor(k).astype(np.float32) if k in reader.keys() else None

    def save_quant(suffix: str, w: np.ndarray, b: np.ndarray | None) -> None:
        wq, sc, qb = _quantize_linear_weight(w, bits=bits, group_size=group_size)
        writer.put(f"{prefix}.{suffix}.weight", wq)
        writer.put(f"{prefix}.{suffix}.scales", sc)
        writer.put(f"{prefix}.{suffix}.biases", qb)
        if b is not None:
            writer.put(f"{prefix}.{suffix}.bias", mx.array(b).astype(mx.bfloat16))

    # Norms (FP32)
    if has_self_attn:
        writer.put(f"{prefix}.norm1.weight", mx.array(get("norm1.weight")))
        writer.put(f"{prefix}.norm1.bias", mx.array(get("norm1.bias")))
        save_quant("attn.qkv", get("attn.qkv.weight"), maybe("attn.qkv.bias"))
        pw, pb = _fold_layer_scale(get("attn.proj.weight"), maybe("attn.proj.bias"), get("ls1.gamma"))
        save_quant("attn.proj", pw, pb)

    if has_cross_attn:
        writer.put(f"{prefix}.norm2.weight", mx.array(get("norm2.weight")))
        writer.put(f"{prefix}.norm2.bias", mx.array(get("norm2.bias")))
        save_quant("cross_attn.projq", get("cross_attn.projq.weight"), maybe("cross_attn.projq.bias"))
        writer.put(f"{prefix}.cross_attn.q_norm.weight", mx.array(get("cross_attn.q_norm.weight")))
        cw, cb = _fold_layer_scale(
            get("cross_attn.proj.weight"), maybe("cross_attn.proj.bias"), get("ls2.gamma")
        )
        save_quant("cross_attn.proj", cw, cb)
        mlp_norm, mlp_ls = "norm3", "ls3.gamma"
    else:
        mlp_norm, mlp_ls = "norm2", "ls2.gamma"

    writer.put(f"{prefix}.{mlp_norm}.weight", mx.array(get(f"{mlp_norm}.weight")))
    writer.put(f"{prefix}.{mlp_norm}.bias", mx.array(get(f"{mlp_norm}.bias")))
    save_quant("mlp.w12", get("mlp.w12.weight"), maybe("mlp.w12.bias"))
    mw, mb = _fold_layer_scale(get("mlp.w3.weight"), maybe("mlp.w3.bias"), get(mlp_ls))
    save_quant("mlp.w3", mw, mb)


def export_memor_mlx(src: Path, dst: Path, *, bits: int = 8, group_size: int = 64) -> Path:
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    t0 = time.perf_counter()
    cfg = json.loads((src / "config.json").read_text())
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    writer = _ShardWriter(dst)

    dim = int(cfg["embed_dim"])
    enc_depth = int(cfg["encoder_depth"])
    aat_depth = int(cfg["consolidator_depth"])
    vct_depth = int(cfg["vct_depth"])
    num_sites = aat_depth // 2

    with safe_open(str(src / "model.safetensors"), framework="numpy") as reader:
        all_keys = set(reader.keys())

        # 1. Encoder (patch_embed + tokens + 20 blocks)
        print(f"[export] encoder ({enc_depth} blocks)...", flush=True)
        for k in (
            "encoder.cls_token",
            "encoder.storage_tokens",
            "encoder.rope_periods",
            "encoder.patch_embed.proj.weight",
            "encoder.patch_embed.proj.bias",
        ):
            if k in all_keys:
                arr = _transpose_conv_weight(k, reader.get_tensor(k).astype(np.float32))
                writer.put(k, mx.array(arr))
        for i in range(enc_depth):
            _export_block(
                reader,
                writer,
                f"encoder.blocks.{i}",
                has_self_attn=True,
                has_cross_attn=False,
                bits=bits,
                group_size=group_size,
            )

        # 2. Consolidator (16 blocks + folded PackedKVExporter)
        print(f"[export] consolidator ({aat_depth} blocks + {num_sites}-site kv_exporter)...", flush=True)
        writer.put("consolidator.rope_periods", mx.array(reader.get_tensor("consolidator.rope_periods").astype(np.float32)))
        for i in range(aat_depth):
            _export_block(
                reader,
                writer,
                f"consolidator.blocks.{i}",
                has_self_attn=True,
                has_cross_attn=False,
                bits=bits,
                group_size=group_size,
            )

        # Fold per-site LayerNorm affine into consolidator.kv_exporter (16 x [4096, 4096] -> 1 quantized linear)
        exp_w = reader.get_tensor("consolidator.kv_exporter.weight").astype(np.float32)
        exp_b = (
            reader.get_tensor("consolidator.kv_exporter.bias").astype(np.float32)
            if "consolidator.kv_exporter.bias" in all_keys
            else np.zeros(exp_w.shape[0], dtype=np.float32)
        )
        gamma = reader.get_tensor("consolidator.kv_exporter.norm_weight").astype(np.float32)
        beta = reader.get_tensor("consolidator.kv_exporter.norm_bias").astype(np.float32)
        for s in range(num_sites):
            sg = gamma[s * dim : (s + 1) * dim]
            sb = beta[s * dim : (s + 1) * dim]
            for bank_site in (s, num_sites + s):
                rows = slice(bank_site * dim, (bank_site + 1) * dim)
                exp_b[rows] += exp_w[rows] @ sb
                exp_w[rows] *= sg[None, :]
        # Quantize site-by-site and concatenate along output dim so peak RAM stays tiny
        wqs, scs, qbs = [], [], []
        for bank_site in range(2 * num_sites):
            rows = slice(bank_site * dim, (bank_site + 1) * dim)
            wq, sc, qb = _quantize_linear_weight(exp_w[rows], bits=bits, group_size=group_size)
            wqs.append(wq)
            scs.append(sc)
            qbs.append(qb)
        writer.put("consolidator.kv_exporter.proj.weight", mx.concatenate(wqs, axis=0))
        writer.put("consolidator.kv_exporter.proj.scales", mx.concatenate(scs, axis=0))
        writer.put("consolidator.kv_exporter.proj.biases", mx.concatenate(qbs, axis=0))
        writer.put("consolidator.kv_exporter.proj.bias", mx.array(exp_b).astype(mx.bfloat16))
        del exp_w, exp_b, gamma, beta, wqs, scs, qbs
        gc.collect()

        # 3. Shared VCT KV Exporter (fold norm_y affine into projk and projv)
        print("[export] vct_kv_exporter + geometry decoders...", flush=True)
        ny_w = reader.get_tensor("vct_kv_exporter.norm_y.weight").astype(np.float32)
        ny_b = reader.get_tensor("vct_kv_exporter.norm_y.bias").astype(np.float32)
        for proj_name in ("projk", "projv"):
            w = reader.get_tensor(f"vct_kv_exporter.{proj_name}.weight").astype(np.float32)
            b = (
                reader.get_tensor(f"vct_kv_exporter.{proj_name}.bias").astype(np.float32)
                if f"vct_kv_exporter.{proj_name}.bias" in all_keys
                else np.zeros(dim, dtype=np.float32)
            )
            b = b + w @ ny_b
            w = w * ny_w[None, :]
            wq, sc, qb = _quantize_linear_weight(w, bits=bits, group_size=group_size)
            writer.put(f"vct_kv_exporter.{proj_name}.weight", wq)
            writer.put(f"vct_kv_exporter.{proj_name}.scales", sc)
            writer.put(f"vct_kv_exporter.{proj_name}.biases", qb)
            writer.put(f"vct_kv_exporter.{proj_name}.bias", mx.array(b).astype(mx.bfloat16))
        writer.put("vct_kv_exporter.k_norm.weight", mx.array(reader.get_tensor("vct_kv_exporter.k_norm.weight").astype(np.float32)))

        # 4. PointmapDecoder (4 CA-only blocks + norm + FP32 MoGeV2ConvHead points branch)
        for i in range(vct_depth):
            _export_block(
                reader,
                writer,
                f"pointmap_decoder.blocks.{i}",
                has_self_attn=False,
                has_cross_attn=True,
                bits=bits,
                group_size=group_size,
            )
        writer.put("pointmap_decoder.norm.weight", mx.array(reader.get_tensor("pointmap_decoder.norm.weight").astype(np.float32)))
        writer.put("pointmap_decoder.norm.bias", mx.array(reader.get_tensor("pointmap_decoder.norm.bias").astype(np.float32)))
        for k in sorted(all_keys):
            if k.startswith("pointmap_decoder.head.") and "sub_heads.mask." not in k:
                arr = _transpose_conv_weight(k, reader.get_tensor(k).astype(np.float32))
                writer.put(k, mx.array(arr))

        # 5. PoseDecoder (4 CA-then-SA blocks + norm + FP32 CameraHead)
        for i in range(vct_depth):
            _export_block(
                reader,
                writer,
                f"pose_decoder.blocks.{i}",
                has_self_attn=True,
                has_cross_attn=True,
                bits=bits,
                group_size=group_size,
            )
        for k in sorted(all_keys):
            if k.startswith(("pose_decoder.norm.", "pose_decoder.camera_head.")):
                writer.put(k, mx.array(reader.get_tensor(k).astype(np.float32)))

        # 6. ScaleDecoder (scale_token + 4 CA-only blocks + norm + FP32 ScaleMLPHead)
        writer.put("scale_decoder.scale_token", mx.array(reader.get_tensor("scale_decoder.scale_token").astype(np.float32)))
        for i in range(vct_depth):
            _export_block(
                reader,
                writer,
                f"scale_decoder.blocks.{i}",
                has_self_attn=False,
                has_cross_attn=True,
                bits=bits,
                group_size=group_size,
            )
        for k in sorted(all_keys):
            if k.startswith(("scale_decoder.norm.", "scale_decoder.mlp.")):
                writer.put(k, mx.array(reader.get_tensor(k).astype(np.float32)))

    shards = writer.finish({"bits": bits, "group_size": group_size, "source": src.name})
    total_gb = sum((dst / s).stat().st_size for s in shards) / (1024**3)
    print(
        f"[export] finished MLX Q{bits} export to {dst} ({len(shards)} shards, {total_gb:.2f} GiB) in {time.perf_counter() - t0:.1f} s",
        flush=True,
    )
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="folder with model.safetensors and config.json")
    parser.add_argument("--dst", type=Path, default=None)
    parser.add_argument("--bits", type=int, default=8, choices=(4, 8))
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()
    dst = args.dst or args.src.with_name(f"{args.src.name}_mlx_q{args.bits}")
    export_memor_mlx(args.src, dst, bits=args.bits, group_size=args.group_size)


if __name__ == "__main__":
    main()

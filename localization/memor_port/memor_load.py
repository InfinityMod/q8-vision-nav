# Derived from Memor, Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# Modified: loads and quantizes one block at a time.
# FAIR Noncommercial Research License, see LICENSE in this folder.
"""Load the Memor weights in 8 bits, one block at a time."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from memor import GeometryDecoder, Memor, MemorConfig
from memor.engine.quantization import (
    quantize_linear_module_w8a16,
    quantize_model_weights,
    quantize_packed_kv_exporter_w8a16,
)
from memor.models.folding import _fold_linear_layer_scale, fold_aat_exporter_norm, fold_model_weights
from safetensors import safe_open


def load(folder: Path, device: str) -> tuple[Memor, GeometryDecoder]:
    """What Memor/GeometryDecoder.from_checkpoint(quantize="w8a16") give, one block at a time.

    The official way first puts all 23.5 GiB of 32-bit weights on the GPU.
    """
    config = MemorConfig.from_dict(json.loads((folder / "config.json").read_text()))
    with torch.device("meta"):
        model, geometry = Memor(config), GeometryDecoder.from_config(config)
    parts = {"encoder": model.encoder, "consolidator": model.consolidator}
    parts |= {name: getattr(geometry, name) for name in ("vct_kv_exporter", "pointmap_decoder", "pose_decoder", "scale_decoder")}
    with safe_open(str(folder / "model.safetensors"), framework="pt", device="cpu") as weights, torch.no_grad():
        keys = [k for k in weights.keys() if not k.startswith("pointmap_decoder.linear_head.")]  # spare second head

        def fill(module, prefix, later=None):
            # clone: folding writes in place, and a private copy is freed with its block
            state = {k[len(prefix) :]: weights.get_tensor(k).clone() for k in keys if k.startswith(prefix) and not (later and k.startswith(later))}
            left = module.load_state_dict(state, strict=False, assign=True)
            bad = left.unexpected_keys + [k for k in left.missing_keys if not (later and (prefix + k).startswith(later))]
            if bad:
                raise ValueError(f"{prefix}: weights do not fit the model: {bad[:5]}")
            module.requires_grad_(False)

        for name, part in parts.items():
            part.eval()
            fill(part, name + ".", name + ".blocks.")
            if name == "consolidator":
                fold_aat_exporter_norm(part.kv_exporter)
                quantize_packed_kv_exporter_w8a16(part.kv_exporter)
                part.kv_exporter.to(device)
            for i, block in enumerate(getattr(part, "blocks", ())):
                fill(block, f"{name}.blocks.{i}.")
                if hasattr(block, "cross_attn"):
                    folds = [(block.cross_attn.proj, block.ls2), (block.mlp.w3, block.ls3)]
                    folds += [(block.attn.proj, block.ls1)] if block.with_self_attention else []
                else:
                    folds = [(block.attn.proj, block.ls1), (block.mlp.w3, block.ls2)]
                for linear, scale in folds:
                    _fold_linear_layer_scale(linear, scale, label=name)
                for module in block.modules():
                    if isinstance(module, torch.nn.Linear):
                        quantize_linear_module_w8a16(module)
                block.to(device)
    for name in ("mean", "std"):
        value = torch.tensor(getattr(config, "image_" + name), dtype=torch.float32).view(1, 3, 1, 1)
        model.encoder.register_buffer("_image_" + name, value, persistent=False)
    model.eval()
    geometry.eval()
    fold_model_weights(model)
    geometry.fold_weights_()
    quantize_model_weights(model)
    geometry.quantize_w8a16_()
    return model.to(device), geometry.to(device)

"""Store the offline SceneMemory beside its room. Use save_scene_memory and load_scene_memory.

The full camera history indexes the active latent views. Projected KV pages are transient.
The separate MLX cache uses a different resolution and feature layout.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from localization.memor_fusion import validate_history

if TYPE_CHECKING:
    from memor import InferenceConfig, Memor, SceneMemory
    from localization.memor_port.memor_scene import AlignedSceneMemory

_VERSION = "3"
Tensors = dict[str, torch.Tensor]


def latent_path_for(room_npz: Path) -> Path:
    """Locate the offline checkpoint, e.g. latent_path_for(Path("room_1.npz"))."""
    return room_npz.with_suffix(".memor.safetensors")


def mlx_latent_path_for(room_npz: Path) -> Path:
    """Locate the live cache, e.g. mlx_latent_path_for(Path("room_1.npz"))."""
    return room_npz.with_suffix(".mlx_latent.safetensors")


def _archive(memory: SceneMemory) -> Tensors:
    # Preserve the model's actual dtypes, including FP32 queries in CPU parity tests.
    from localization.memor_port.memor_scene import AlignedSceneMemory

    cls = memory.cls_tokens
    tensors = {
        "raw_embeddings": memory.memory_tokens_slice(0, memory.total_memory_tokens).cpu().contiguous(),
        "query_features": memory.load_query_features().cpu().contiguous(),
        "cls_tokens": cls.cpu().contiguous() if cls is not None else torch.empty(0, memory.embed_dim),
        "frame_summaries": memory.frame_summaries.cpu().contiguous(),
    }
    if isinstance(memory, AlignedSceneMemory):
        tensors.update(
            source_indices=memory.source_indices,
            patch_support=memory.patch_support,
            source_count=torch.tensor([memory.source_count]),
        )
    else:
        _identity_history(tensors)
    return tensors


def _identity_history(tensors: Tensors) -> None:
    n, _, h, w = tensors["query_features"].shape
    tensors["source_indices"] = torch.arange(n)
    tensors["source_count"] = torch.tensor([n])
    tensors["patch_support"] = torch.ones(n, h * w, dtype=torch.int64)


def _check_history(tensors: Tensors, count: int, patches: int) -> int:
    total = tensors.get("source_count")
    if total is None or total.shape != (1,) or total.dtype != torch.int64 or total.item() < count:
        raise ValueError(f"source_count {total}, expected one integer >= {count}")
    for key in ("source_indices", "patch_support"):
        if key not in tensors or tensors[key].dtype != torch.int64:
            raise ValueError(f"{key} {tensors.get(key)}, expected int64 tensor")
    size = int(total.item())
    validate_history(tensors["source_indices"].numpy(), tensors["patch_support"].numpy(), size, (count, patches))
    return size


def _check_calibration(tensors: Tensors) -> None:
    if (
        not all(torch.isfinite(tensors[k]).all() for k in ("world", "scale", "ref_places"))
        or tensors["scale"].item() <= 0
    ):
        raise ValueError(f"Expected finite room poses and positive scale, got scale {tensors['scale'].item()}")


def _check_shapes(tensors: Tensors, count: int, dim: int, grid: tuple[int, int]) -> None:
    h, w = grid
    total = _check_history(tensors, count, h * w)
    shapes = {
        "raw_embeddings": ((count * (h * w + 1), dim),),
        "query_features": ((count, dim, h, w),),
        "cls_tokens": ((count, dim), (0, dim)),
        "frame_summaries": ((count, dim),),
        "world": ((4, 4),),
        "scale": ((1,),),
        "ref_places": ((total, 4, 4), (0, 4, 4)),
    }
    for key, expected in shapes.items():
        actual = tuple(tensors[key].shape) if key in tensors else None
        if actual not in expected:
            raise ValueError(f"{key} shape {actual}, expected one of {expected}")
    _check_calibration(tensors)


@torch.no_grad()
def save_scene_memory(
    memory: SceneMemory,
    path: Path,
    *,
    world: np.ndarray | None = None,
    scale: float = 1.0,
    ref_places: np.ndarray | None = None,
) -> Path:
    """Atomically store latent views and calibration, e.g. save_scene_memory(memory, path, ref_places=poses)."""
    tensors = _archive(memory)
    tensors["world"] = torch.tensor(np.eye(4) if world is None else world, dtype=torch.float64)
    tensors["scale"] = torch.tensor([scale], dtype=torch.float64)
    refs = np.empty((0, 4, 4)) if ref_places is None else ref_places
    tensors["ref_places"] = torch.tensor(refs, dtype=torch.float64)
    _check_shapes(tensors, memory.num_views, memory.embed_dim, memory.patch_grid_hw)
    meta = {"format_version": _VERSION, "backend": memory.backend, "patch_size": str(memory.patch_size)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        part = Path(temp) / path.name
        save_file(tensors, str(part), metadata=meta)
        part.replace(path)
    return path


def _read_archive(path: Path, model: Memor, config: InferenceConfig) -> Tensors:
    from memor.config import ACCELERATED_BACKENDS

    backend = config.resolve_backend(model.device)
    if backend not in ACCELERATED_BACKENDS:
        raise ValueError(f"Backend {backend!r}, expected accelerated Memor")
    expected = {"format_version": _VERSION, "backend": backend, "patch_size": str(model.config.patch_size)}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        legacy = handle.metadata() == {**expected, "format_version": "2"}
        if not legacy and handle.metadata() != expected:
            raise ValueError(f"Checkpoint {path} metadata {handle.metadata()}, expected {expected}")
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    query = tensors.get("query_features")
    if query is None or query.ndim != 4 or min(query.shape) < 1:
        raise ValueError(f"Query shape {None if query is None else query.shape}, expected nonempty (V,C,H,W)")
    if legacy:
        _identity_history(tensors)
    _check_shapes(tensors, len(query), model.config.embed_dim, tuple(query.shape[-2:]))
    return tensors


@torch.no_grad()
def build_aligned_memory(images: torch.Tensor, model: Memor, config: InferenceConfig) -> AlignedSceneMemory:
    """Seed one room, e.g. build_aligned_memory(images, model, config)."""
    from localization.memor_port.memor_scene import restore

    with model.build_memory(images, config=config) as seed:
        encoded = _archive(seed)
    return restore(encoded, model, config)


@torch.no_grad()
def load_scene_memory(
    path: Path, model: Memor, config: InferenceConfig
) -> tuple[AlignedSceneMemory, np.ndarray, float, np.ndarray]:
    """Restore without encoding RGB, e.g. memory, world, scale, poses = load_scene_memory(path, model, config)."""
    from localization.memor_port.memor_scene import restore

    tensors = _read_archive(path, model, config)
    memory = restore(tensors, model, config)
    return memory, tensors["world"].numpy(), float(tensors["scale"].item()), tensors["ref_places"].numpy()


def view_id(picture: np.ndarray) -> str:
    """Identify one RGB observation across room generations, e.g. view_id(room.pictures[0])."""
    from hashlib import sha256

    return sha256(np.ascontiguousarray(picture)).hexdigest()


def matching_mlx_cache(target: Path, pictures: np.ndarray) -> tuple[Path, int] | None:
    """Reuse only an exact RGB prefix, e.g. matching_mlx_cache(cache_path, room.pictures)."""
    from safetensors import SafetensorError

    ids = [view_id(pic) for pic in pictures]
    candidates = sorted(target.parent.glob("room_*.mlx_latent.safetensors"), reverse=True)
    for path in dict.fromkeys([target, *candidates]):
        if not path.is_file():
            continue
        try:
            with safe_open(str(path), framework="np") as handle:
                saved = (handle.metadata() or {}).get("view_ids", "").split()
        except (SafetensorError, OSError):
            continue
        if saved and saved == ids[: len(saved)]:
            return path, len(saved)
    return None

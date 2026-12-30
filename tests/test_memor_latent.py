"""Round-trip and extend() parity tests for persistent latent SceneMemory."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
_MEMOR_PKG = _ROOT / "localization" / "third_party" / "memor"
if str(_MEMOR_PKG) not in sys.path:
    sys.path.insert(0, str(_MEMOR_PKG))

pytest.importorskip("memor", reason="localization/install_memor.sh has not been run")
from localization.memor_latent import build_aligned_memory, load_scene_memory, save_scene_memory


from memor import AcceleratedConfig, GeometryDecoder, InferenceConfig, Memor, MemorConfig, SceneMemory
from localization import memor_worker
from localization.memor_latent import latent_path_for
from localization.room_map import RoomMap
from tests.test_room_map import BOARD_WALL, FLOOR, camera, mapped


@pytest.fixture
def model() -> Memor:
    torch.manual_seed(7)
    cfg = MemorConfig(
        patch_size=16,
        embed_dim=64,
        num_heads=4,
        encoder_depth=2,
        consolidator_depth=4,
        num_storage_tokens=2,
        vct_depth=2,
        pose_head_hidden_dim=32,
        scale_head_hidden_dim=32,
        pointmap_head_type="linear",
    )
    return Memor(cfg).eval()


@pytest.fixture
def config() -> InferenceConfig:
    return InferenceConfig(
        aat_cache_bytes=0,
        backend="accelerated",
        compute_dtype=torch.float32,
        embedding_dtype=torch.bfloat16,
        accelerated=AcceleratedConfig.from_preset(
            "accelerated", encode_batch_views=2, projection_chunk_views=2, query_chunk_tokens=128, decode_chunk_views=2
        ),
    )


def _observations(memory: SceneMemory, geometry: GeometryDecoder) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    poses = geometry.decode_poses(memory, view_indices=[0, 3, 4]).to_numpy()["camera_to_world"]
    raw = memory.memory_tokens_slice(0, memory.total_memory_tokens)
    return raw.clone(), memory.load_query_features().clone(), poses


@torch.no_grad()
def test_scene_memory_save_load_extend_matches_in_memory_exactly(
    tmp_path: Path, model: Memor, config: InferenceConfig
) -> None:
    geometry = GeometryDecoder.from_config(model.config).eval()
    imgs_init, imgs_new = torch.rand(3, 3, 32, 32), torch.rand(2, 3, 32, 32)
    world = np.eye(4)
    world[:3, 3] = [0.4, -1.2, 0.9]
    target = tmp_path / "room.memor.safetensors"
    with model.build_memory(imgs_init, config=config) as reference:
        save_scene_memory(reference, target, world=world, scale=1.37)
        reference.extend(imgs_new)
        expected = _observations(reference, geometry)
    loaded, transform, scale, refs = load_scene_memory(target, model, config)
    with loaded:
        np.testing.assert_array_equal(transform, world)
        assert scale == pytest.approx(1.37) and not len(refs)
        loaded.extend(imgs_new)
        actual = _observations(loaded, geometry)
    for result, wanted in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(
            np.asarray(result.float() if isinstance(result, torch.Tensor) else result),
            np.asarray(wanted.float() if isinstance(wanted, torch.Tensor) else wanted),
        )


def test_unpaired_room_is_never_published(tmp_path: Path, model: Memor, config: InferenceConfig) -> None:
    room = RoomMap(np.zeros((3, 4, 4, 3)), np.ones((3, 4, 4)), np.tile(np.eye(4), (3, 1, 1)))
    with model.build_memory(torch.rand(3, 3, 32, 32), config=config) as memory:
        with pytest.raises(ValueError, match="ref_places shape"):
            memor_worker._save_room(tmp_path, room, memory, 1.0, np.eye(4), room.places[:2])
    assert memor_worker.newest(tmp_path) is None
    assert not list(tmp_path.glob("*.safetensors"))


class FakePrediction:
    def __init__(self, poses: np.ndarray) -> None:
        self.poses = poses

    def to_numpy(self) -> dict[str, np.ndarray]:
        shape = (len(self.poses), 32, 32)
        return {"depth": np.ones(shape, np.float32), "mask": np.ones(shape, bool), "camera_to_world": self.poses}


class FakeGeometryDecoder:
    """The model's coordinate unit doubles relative to the original stored room."""

    def __init__(self, refs: np.ndarray) -> None:
        self.anchors = refs.copy()
        self.anchors[:, :3, 3] /= 2

    def decode_poses(self, memory: SceneMemory, view_indices: list[int]) -> FakePrediction:
        return FakePrediction(self.anchors[view_indices])

    def decode(self, memory: SceneMemory, view_indices: list[int], filter_edges: bool) -> FakePrediction:
        poses = np.stack([camera(i * 0.01, -1.0, 0.5, 0, 15) for i in view_indices])
        poses[0, 2, 3] = 0.05
        return FakePrediction(poses)


def _board_room() -> RoomMap:
    poses = [camera(x, -1.2, 1.0, -x * 30, 3) for x in (-0.2, 0, 0.2)]
    return mapped([BOARD_WALL, FLOOR], poses)


@torch.no_grad()
def test_flight_reuses_ground_history_and_only_appends_airborne_images(
    tmp_path: Path, model: Memor, config: InferenceConfig
) -> None:
    room = _board_room()
    refs = np.concatenate([room.places, [camera(0.1, -1.2, 0.1, 0, 15)]])
    decoder = FakeGeometryDecoder(refs)
    pictures = np.stack([np.full_like(room.pictures[0], i) for i in range(25)])
    with build_aligned_memory(torch.rand(4, 3, 32, 32), model, config) as memory:
        new, scale, world, all_refs = memor_worker._extend_room(room, pictures, memory, decoder, refs)
        path = memor_worker._save_room(tmp_path, new, memory, scale, world, all_refs)
    saved = RoomMap.load(path)
    np.testing.assert_array_equal(saved.pictures[:3], room.pictures)
    np.testing.assert_array_equal(saved.pictures[3:], pictures[1:])
    np.testing.assert_allclose(saved.depths[3:], 2.0)
    restored, _, saved_scale, stored = load_scene_memory(latent_path_for(path), model, config)
    with restored:
        assert saved_scale == pytest.approx(2.0) and restored.num_views == 29
        np.testing.assert_array_equal(stored[:4], refs)
        assert stored[4, 2, 3] == pytest.approx(0.1)
        np.testing.assert_array_equal(stored[5:], saved.places[3:])


@torch.no_grad()
def test_streamed_w8_attention_preserves_causal_group_results(tmp_path: Path, model: Memor) -> None:
    config = memor_worker._memor_config()
    seed, flight = torch.rand(4, 3, 80, 80), torch.rand(21, 3, 80, 80)
    target = tmp_path / "flight.safetensors"
    with model.build_memory(seed, config=config) as reference:
        save_scene_memory(reference, target)
        reference.extend(flight)
        expected = reference.memory_tokens_slice(104, 650).float().clone()
    restored, _, _, _ = load_scene_memory(target, model, config)
    with restored:
        restored.extend(flight)
        assert restored.num_views == 25
        actual = restored.memory_tokens_slice(104, 650).float()
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)


def _plane_memory(target: Path, model: Memor, config: InferenceConfig) -> np.ndarray:
    """A legacy checkpoint with a known latent ramp and a donor shifted one patch to the right."""
    from safetensors.torch import load_file, save_file

    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:, 0, 3] = [0, -2, 2, 0.2, 0]
    poses[:, 2, 3] = 1
    with model.build_memory(torch.rand(5, 3, 64, 64), config=config) as seed:
        save_scene_memory(seed, target, ref_places=poses)
    tensors = load_file(str(target))
    for key in ("source_count", "source_indices", "patch_support"):
        del tensors[key]
    raw = tensors["raw_embeddings"].reshape(5, 17, -1)
    raw[:, :16] = 0
    raw[:, :16, 0] = 2
    raw[3, :16, 0] = torch.arange(4, 8).repeat(4)
    raw[3, :16, 1] = 2
    raw[4, :16, 0] = -2
    save_file(tensors, str(target), metadata={"format_version": "2", "patch_size": "16", "backend": "accelerated"})
    return poses


def _plane_camera() -> np.ndarray:
    return np.array([[10.0, 0, 1.5], [0, 10.0, 1.5], [0, 0, 1.0]])


@torch.no_grad()
def test_scene_reprojects_before_fusing_and_preserves_queries(
    tmp_path: Path, model: Memor, config: InferenceConfig
) -> None:
    path = tmp_path / "legacy.safetensors"
    poses = _plane_memory(path, model, config)
    scene, _, _, _ = load_scene_memory(path, model, config)
    with scene:
        queries = scene.load_query_features([0, 1, 2, 4]).clone()
        cls = scene.memory_tokens_slice(16, 17).clone()
        depths = np.full((5, 4, 4), 2.0)
        depths[3, 0, 0] = 0.5
        scene.consolidate(poses, depths, _plane_camera())
        assert scene.source_indices.tolist() == [0, 1, 2, 4]
        assert scene.total_memory_tokens == 68
        actual = scene.memory_tokens_slice(0, 4)[:, :2].float()
        torch.testing.assert_close(actual, torch.tensor([[2.0, 0], [2.0, 0], [3.5, 1], [4.0, 1]]))
        torch.testing.assert_close(scene.memory_tokens_slice(16, 17), cls)
        torch.testing.assert_close(scene.load_query_features(), queries)
        assert scene.patch_support[0].tolist() == [1, 1, 2, 2] + [1, 2, 2, 2] * 3


@torch.no_grad()
def test_unsupported_views_keep_their_own_tokens(tmp_path: Path, model: Memor, config: InferenceConfig) -> None:
    path = tmp_path / "separate.safetensors"
    poses = _plane_memory(path, model, config)
    scene, _, _, _ = load_scene_memory(path, model, config)
    with scene:
        before = scene.memory_tokens_slice(0, 85).clone()
        depths = np.full((5, 4, 4), 2.0)
        depths[3] = 3.0
        scene.consolidate(poses, depths, _plane_camera())
        assert scene.num_views == 5
        torch.testing.assert_close(scene.memory_tokens_slice(0, 85), before)
        with pytest.raises(ValueError, match="expected"):
            scene.consolidate(poses, depths[:-1], _plane_camera())


@torch.no_grad()
def test_merged_scene_reloads_and_extends_without_stale_banks(
    tmp_path: Path, model: Memor, config: InferenceConfig
) -> None:
    path, compact = tmp_path / "legacy.safetensors", tmp_path / "compact.safetensors"
    poses = _plane_memory(path, model, config)
    scene, _, _, _ = load_scene_memory(path, model, config)
    decoder = GeometryDecoder.from_config(model.config).eval()
    flight = torch.rand(1, 3, 64, 64)
    with scene:
        decoder.decode_poses(scene)
        scene.consolidate(poses, np.full((5, 4, 4), 2.0), _plane_camera())
        save_scene_memory(scene, compact, ref_places=poses)
        assert compact.stat().st_size < path.stat().st_size
        scene.extend(flight)
        expected = _observations(scene, decoder)
    restored, _, _, refs = load_scene_memory(compact, model, config)
    with restored:
        np.testing.assert_array_equal(refs, poses)
        assert restored.patch_support[0, 1].item() == 2
        restored.extend(flight)
        assert restored.source_indices.tolist() == [0, 1, 2, 4, 5]
        for got, wanted in zip(_observations(restored, decoder), expected, strict=True):
            torch.testing.assert_close(got, wanted, rtol=0, atol=0)


@torch.no_grad()
def test_corrupt_fusion_history_never_becomes_an_anchor(tmp_path: Path, model: Memor, config: InferenceConfig) -> None:
    path = tmp_path / "invalid.safetensors"
    with build_aligned_memory(torch.rand(3, 3, 64, 64), model, config) as scene:
        scene.source_indices[2] = 1
        with pytest.raises(ValueError, match="source_indices"):
            save_scene_memory(scene, path)
        scene.source_indices[2] = 2
        scene.patch_support[0, 0] = 0
        with pytest.raises(ValueError, match="patch_support"):
            save_scene_memory(scene, path)
    assert not path.exists()


@torch.no_grad()
def test_donor_features_affect_the_next_causal_group(tmp_path: Path, model: Memor, config: InferenceConfig) -> None:
    path = tmp_path / "source.safetensors"
    poses = _plane_memory(path, model, config)
    flight = torch.rand(1, 3, 64, 64)
    results = []
    for sign in (-1, 1, -1):
        scene, _, _, _ = load_scene_memory(path, model, config)
        with scene:
            # Flip a donor channel without changing the similarity or retained camera set.
            scene.memory_tokens_slice(51, 67)[:, 1] = sign * 2
            scene.consolidate(poses, np.full((5, 4, 4), 2.0), _plane_camera())
            assert scene.source_indices.tolist() == [0, 1, 2, 4]
            scene.extend(flight)
            results.append(scene.memory_tokens_slice(68, 85).float().clone())
    # The untrained tiny model initializes residual gates close to zero.
    torch.testing.assert_close(results[0], results[2], atol=0, rtol=0)
    assert not torch.equal(results[0], results[1])


def test_fusion_weights_survive_multiple_observations_and_protect_distant_views() -> None:
    from localization.memor_fusion import fuse_patches

    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:, 0, 3] = [0, -2, 2, 0, 4]
    tokens = torch.ones(5, 17, 2)
    tokens[3, :, 0] = 5
    support = torch.ones(5, 16, dtype=torch.int64)
    support[0] = 3
    kept = fuse_patches(tokens, support, (4, 4), poses, np.ones((5, 4, 4)), _plane_camera())
    assert kept == [0, 1, 2, 4]
    torch.testing.assert_close(tokens[0, 0], torch.tensor([2.0, 1.0]))
    assert support[0, 0].item() == 4
    torch.testing.assert_close(tokens[0, -1], torch.ones(2))

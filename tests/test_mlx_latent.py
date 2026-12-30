"""Stored-room MLX checkpoint integration without the multi-gigabyte weights."""

from pathlib import Path
import threading

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("rclpy")

from localization.memor_latent import matching_mlx_cache, mlx_latent_path_for
from localization.memor_port.memor_mlx import MlxMemorSession
from localization.room_map import RoomMap
from localization.seeded_memor import SeededMemorUpdater


class FakeGeometry:
    """Encode brightness and let the prefix influence the next depth."""

    dim, bits, patch_size = 1, 8, 16

    def __init__(self) -> None:
        self.encoded = 0

    def encode_views(self, images: mx.array) -> tuple[mx.array, mx.array, tuple[int, int]]:
        self.encoded += len(images)
        brightness = images.mean(axis=(1, 2, 3)).reshape(-1, 1, 1, 1)
        features = mx.broadcast_to(brightness, (len(images), 9, 16, 1))
        tokens = mx.broadcast_to(brightness, (len(images), 145, 1, 1)).reshape(-1, 1)
        return features, tokens, (9, 16)

    def project_from_embeddings(
        self, emb: mx.array, grid: tuple[int, int], count: int
    ) -> tuple[list[mx.array], list[mx.array], mx.array, mx.array]:
        return [emb], [emb], emb, emb

    def build_initial_with_emb(self, tokens: mx.array, grid: tuple[int, int]) -> tuple:
        emb = tokens.astype(mx.bfloat16)
        return emb, *self.project_from_embeddings(emb, grid, len(tokens) // 145)

    def extend_group(
        self,
        tokens: mx.array,
        grid: tuple[int, int],
        keys: list[mx.array],
        values: list[mx.array],
        k: mx.array,
        v: mx.array,
    ) -> tuple:
        emb = (tokens + keys[0].mean()).astype(mx.bfloat16)
        total = mx.concatenate([k, emb])
        return emb, *self.project_from_embeddings(total, grid, len(total) // 145)

    def decode_scale(self, k: mx.array, v: mx.array) -> float:
        return 1.0 + k.astype(mx.float32).mean().item()

    def decode_poses_7d(self, features: mx.array, k: mx.array, v: mx.array) -> np.ndarray:
        return np.array([[i, 0, 0, 0, 0, 0, 1] for i in range(len(features))], float)

    def decode_local_points(self, features: mx.array, k: mx.array, v: mx.array) -> np.ndarray:
        x, y = np.meshgrid(np.linspace(-1, 1, 16), np.linspace(-0.6, 0.6, 9))
        return np.stack([np.stack([x, y, np.ones_like(x)], -1)] * len(features)).astype(np.float32)


@pytest.fixture
def pictures() -> list[np.ndarray]:
    return [np.full((360, 640, 3), v, np.uint8) for v in (10, 30, 50, 80, 100, 150, 180)]


def test_restored_groups_match_continuous_depth_without_reencoding(tmp_path: Path, pictures: list[np.ndarray]) -> None:
    cache = mlx_latent_path_for(tmp_path / "room_a.npz")
    original = MlxMemorSession(FakeGeometry())
    original.seed(pictures[:3], [1.0, 2.0, 3.0])
    original.save_latent(cache)
    expected = original.extend_batch(pictures[3:5], [4.0, 5.0])
    engine = FakeGeometry()
    resumed = MlxMemorSession(engine)
    assert resumed.load_latent(cache) == 3
    actual = resumed.extend_batch(pictures[3:5], [4.0, 5.0])
    assert engine.encoded == 2
    for restored, continuous in zip(actual[-2:], expected[-2:], strict=True):
        np.testing.assert_array_equal(restored[2], continuous[2])
        np.testing.assert_array_equal(restored[3], continuous[3])
    resumed.save_latent(cache)
    assert resumed.load_latent(cache) == 5
    later = resumed.extend_batch(pictures[5:], [6.0, 7.0])
    assert [t for _, t, _, _ in later] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    assert engine.encoded == 4


def test_stale_or_incompatible_cache_does_not_replace_session(tmp_path: Path, pictures: list[np.ndarray]) -> None:
    cache = mlx_latent_path_for(tmp_path / "room_a.npz")
    session = MlxMemorSession(FakeGeometry())
    session.seed(pictures[:3], [1.0, 2.0, 3.0])
    session.save_latent(cache)
    assert matching_mlx_cache(cache, np.stack(pictures[::-1])) is None
    other = MlxMemorSession(FakeGeometry(), long_side=320)
    with pytest.raises(ValueError, match="size_hw"):
        other.load_latent(cache)
    cache.write_bytes(b"incomplete")
    assert matching_mlx_cache(cache, np.stack(pictures)) is None


class FakeLiveWorker:
    def __init__(self, engine: FakeGeometry) -> None:
        self.session = MlxMemorSession(engine)

    def wait_ready(self) -> dict[str, str]:
        return {"backend": "mlx_q8"}

    def consolidate(self, poses: np.ndarray, depths: np.ndarray) -> tuple[list[int], bool]:
        before = len(self.session.pictures)
        active = self.session.consolidate(poses, depths)
        return active, len(active) < before

    def load_latent(self, path: Path) -> int:
        return self.session.load_latent(path)

    def save_latent(self, path: Path) -> Path:
        return self.session.save_latent(path)

    def extend_batch(
        self, bgrs: list[np.ndarray], stamps: list[float]
    ) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
        return self.session.extend_batch(bgrs, stamps)


def test_next_room_reuses_only_the_verified_rgb_prefix(tmp_path: Path, pictures: list[np.ndarray]) -> None:
    original = MlxMemorSession(FakeGeometry())
    original.seed(pictures[:3], [0.0, 1.0, 2.0])
    original.save_latent(mlx_latent_path_for(tmp_path / "room_a.npz"))
    target = mlx_latent_path_for(tmp_path / "room_b.npz")
    room = RoomMap(np.stack(pictures), np.ones((7, 9, 16)), np.tile(np.eye(4), (7, 1, 1)))
    updater = SeededMemorUpdater(room, threading.Lock(), latent_path=target)
    engine = FakeGeometry()
    updater._prepare(FakeLiveWorker(engine))
    assert engine.encoded == 4
    assert matching_mlx_cache(target, room.pictures) == (target, 7)
    updater._prepare(FakeLiveWorker(engine))
    assert engine.encoded == 4


def test_mlx_merges_repeated_views_and_extends_the_compact_prefix(tmp_path: Path, pictures: list[np.ndarray]) -> None:
    cache = mlx_latent_path_for(tmp_path / "room_test.npz")
    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:, 0, 3] = [0, -1, 1, 0, 0]
    depths = np.full((5, 9, 16), 2.0)
    original = MlxMemorSession(FakeGeometry())
    original.seed(pictures[:4], [1.0, 2.0, 3.0, 4.0])
    assert original.consolidate(poses[:4], depths[:4]) == [0, 1, 2]
    original.save_latent(cache)
    assert matching_mlx_cache(cache, np.stack(pictures)) == (cache, 4)
    engine = FakeGeometry()
    resumed = MlxMemorSession(engine)
    assert resumed.load_latent(cache) == 4
    decoded = resumed.extend_batch(pictures[4:5], [5.0])
    assert [v[1] for v in decoded] == [1.0, 2.0, 3.0, 5.0]
    assert engine.encoded == 1
    assert resumed.consolidate(poses, depths) == [0, 1, 2]
    resumed.save_latent(cache)
    saved = mx.load(str(cache))
    assert saved["raw_embeddings"].shape == (435, 1)
    assert saved["patch_support"][0, 0].item() == 3
    assert saved["raw_embeddings"][0, 0].item() > 0.25
    assert saved["raw_embeddings"][144, 0].item() < 0.05

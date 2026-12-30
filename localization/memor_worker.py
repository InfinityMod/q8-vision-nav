#!/usr/bin/env python3
"""Adds recorded flights to the stored room map with Memor: memor_worker.py [runs/hover/<flight>]

It works through runs/room/waiting.txt, oldest first; a recording leaves the list when it is done, so a stop loses nothing.
Its own process, in Memor's own Python (install_memor.sh). ./launch_mac.sh explore starts it when the flying window
closes: beside a flight Memor cut the live obstacle readings from 13 to 3 a second, with gaps of 1 s, and one picture took
7 s. launch_mac.sh stops it before
every flight and starts it again after the next explore flight.
"""

from __future__ import annotations

import argparse
import fcntl
import math
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch  # before cv2, see perception/depth_bridge.py
import cv2
import numpy as np
import yaml
from memor import (
    AcceleratedConfig,
    GeometryDecoder,
    InferenceConfig,
    Memor,
    SceneMemory,
    inference_size_hw,
)

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
from board_hold import SQUARE_M  # noqa: E402
from localization.memor_alignment import apply_sim3_pose, umeyama_sim3
from localization.memor_latent import (  # noqa: E402
    build_aligned_memory,
    latent_path_for,
    load_scene_memory,
    save_scene_memory,
)
from localization.memor_port.memor_load import load  # noqa: E402
from localization.memor_port.memor_scene import AlignedSceneMemory  # noqa: E402
from localization.room_map import (  # noqa: E402
    LOW,
    RoomMap,
    align_memor_frame,
    board_place,
    board_size,
    patch_intrinsics,
    straight,
)

HOLDING, EXPLORING = 5, 20  # target pictures in front of the board and on the way
MEMORY_GIB = 16  # an error beyond this is better than a frozen Mac


def flown(events: list[tuple[float, str]]) -> list[tuple[float, float, float]]:
    """(start, first exploring, end) of every flight in a recording that caught the board. Not while it is carried."""
    flights, start, explored, caught = [], None, None, False
    for t, event in events:
        if start is not None and (event in ("command land", "key 103", "key 32", "key 113", "key 116")):
            if caught:
                flights.append((start, explored or t, t))
            start = None
        if event == "key 116":
            start, explored, caught = t, None, False
        elif event.startswith("note CAUGHT") and not caught:
            start, caught = t if start is not None else None, True
        elif event.startswith("note exploring"):
            explored = explored or t
    if caught and start is not None:  # ended with Ctrl-C or a crash: nobody wrote down the landing
        flights.append((start, explored or t, t))
    return flights


def flight_pictures(run: Path) -> np.ndarray:
    rows = [line.rstrip("\n").split(",", 1) for line in (run / "log.csv").read_text().splitlines() if "," in line]
    events = [(float(t), event) for t, event in rows]
    stamps = [t for t, event in events if event == "frame"]
    board_times = np.array([t for t, event in events if event.startswith("board ")], dtype=float)
    slots: list[tuple[float, float, bool]] = []
    flights = flown(events)
    for start, explored, end in flights:
        for a, b, count, holding in ((start, explored, HOLDING, True), (explored, end, EXPLORING, False)):
            if b - a > 1:
                edges = np.linspace(a, b, max(1, round(count / len(flights))) + 1)
                slots += [(float(u), float(v), holding) for u, v in zip(edges, edges[1:])]
    best: dict[int, tuple[float, np.ndarray]] = {}
    holding_cands: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    video = cv2.VideoCapture(str(run / "video.avi"))
    for t in stamps:
        ok, picture = video.read()
        if not ok:
            break
        hit = next(((i, h) for i, (a, b, h) in enumerate(slots) if a <= t < b), None)
        if hit is None:
            continue
        slot, is_holding = hit
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        if not is_holding:
            if sharp > best.get(slot, (0,))[0]:
                spots = cv2.goodFeaturesToTrack(gray, 60, 0.01, 8)
                if spots is not None and len(spots) >= 40:  # a blank wall says nothing about the room
                    best[slot] = sharp, picture
            continue
        near_board = int(len(board_times) > 0 and float(np.abs(board_times - t).min()) <= 0.15)
        cands = holding_cands.setdefault(slot, [])
        if len(cands) < 15 or (near_board, sharp) > (cands[-1][0], cands[-1][1]):
            spots = cv2.goodFeaturesToTrack(gray, 60, 0.01, 8)
            if spots is not None and len(spots) >= 40:
                cands.append((near_board, sharp, picture))
                cands.sort(key=lambda item: (item[0], item[1]), reverse=True)
                del cands[15:]
    video.release()
    for slot, cands in holding_cands.items():
        chosen = next((pic for _, _, pic in cands if board_place(pic, SQUARE_M) is not None), cands[0][2])
        best[slot] = cands[0][1], chosen
    if not best:
        raise ValueError("no flight in front of the board in this recording")
    return np.array([best[slot][1] for slot in sorted(best)])


def spread(places: np.ndarray, count: int) -> list[int]:
    """The map pictures that differ most in where they are and where they look."""
    views = np.concatenate([places[:, :3, 3], places[:, :3, 2]], axis=1)
    chosen = [0]
    while len(chosen) < min(count, len(views)):
        chosen.append(int(np.linalg.norm(views[:, None] - views[chosen], axis=2).min(1).argmax()))
    return chosen


def _memor_config() -> InferenceConfig:
    chunks = AcceleratedConfig.from_preset(
        "accelerated_w8a16_kv8",
        encode_batch_views=2,
        projection_chunk_views=2,
        query_chunk_tokens=2048,
        decode_chunk_views=1,
    )
    # Retaining projected KV pages across causal groups starves
    # the 16 GiB MPS process during the 36 + 25 view flight.
    return InferenceConfig(backend="accelerated_w8a16_kv8", accelerated=chunks, aat_cache_bytes=0)


def _prep_images(pictures: np.ndarray, size_hw: tuple[int, int]) -> torch.Tensor:
    height, width = size_hw
    small = np.stack(
        [cv2.resize(straight(p), (width, height), interpolation=cv2.INTER_AREA)[:, :, ::-1] for p in pictures]
    )
    return torch.from_numpy(small.copy()).permute(0, 3, 1, 2).float() / 255


def _offline_model(weights: Path) -> tuple[Memor, GeometryDecoder]:
    fraction = MEMORY_GIB * 2**30 / torch.mps.recommended_max_memory()
    torch.mps.set_per_process_memory_fraction(fraction)
    return load(weights, "mps")


def _metric_frame(poses: np.ndarray, refs: np.ndarray) -> tuple[float, np.ndarray]:
    fit = umeyama_sim3(poses, refs)
    if fit is None:
        raise ValueError(
            f"Cannot align {len(poses)} decoded poses to {len(refs)} anchors, expected matching camera baselines"
        )
    scale, world, residual = fit
    if not 0.25 < scale < 4.0 or residual > 0.14:
        raise ValueError(
            f"Anchor scale {scale:.3f}, error {residual:.3f} m, expected scale (0.25,4) and error <= 0.14 m"
        )
    return scale, world


@torch.no_grad()
def _seed_room(room: RoomMap, target: Path, model: Memor, geometry: GeometryDecoder) -> Path:
    size_hw = inference_size_hw(*room.pictures.shape[1:3])
    with build_aligned_memory(_prep_images(room.pictures, size_hw), model, _memor_config()) as memory:
        poses = geometry.decode_poses(memory).to_numpy()["camera_to_world"]
        scale, world = _metric_frame(poses, room.places)
        _consolidate_room(memory, room, room.places)
        return save_scene_memory(memory, target, world=world, scale=scale, ref_places=room.places)


def seed_latent_from_room(room_path: Path, weights: Path) -> Path:
    """Migrate a legacy room once, e.g. seed_latent_from_room(room_path, weights)."""
    target = latent_path_for(room_path)
    if target.exists():
        return target
    room = RoomMap.load(room_path)
    out = _seed_room(room, target, *_offline_model(weights))
    print(f"Seeded {out.name} from all {len(room.pictures)} stored views", flush=True)
    return out


def board_height(room: RoomMap) -> float:
    boards = [(board_place(picture, SQUARE_M), place) for picture, place in zip(room.pictures, room.places)]
    return float(np.median([(b[0] @ p[:3, :3].T + p[:3, 3])[:, 2].mean() for b, p in boards if b is not None]))


def newest(folder: Path) -> Path | None:
    return max(folder.glob("room_*.npz"), default=None)


def from_the_air(room: RoomMap) -> RoomMap:
    """Without pictures from the floor: after it had sunk in a test flight they put layers of blurred floor into the room.

    Keeps room.sizes from all views so why_wrong() still rejects a map whose dropped floor boards disagreed in scale.
    """
    up = room.places[:, 2, 3] > LOW
    if not up.any():
        raise ValueError("no pictures left above the floor")
    kept = RoomMap(room.pictures[up], room.depths[up], room.places[up])
    kept.sizes = room.sizes
    return kept


def why_wrong(room: RoomMap, old: RoomMap | None) -> str | None:
    """A map with another size or floor than the last one must not replace it."""
    low, high = np.percentile(room.sizes, [10, 90]) / np.median(room.sizes)
    if high - low > 0.15:
        return f"its size differs by {high - low:.0%} between pictures of the board"
    if not len(room.places):
        return "there are no pictures left in it"
    if old is not None:
        height, old_height = board_height(room), board_height(old)
        if not math.isfinite(height):
            return "no readable board left above the floor"
        if math.isfinite(old_height) and abs(height - old_height) > 0.10:
            return f"the floor is {abs(height - old_height):.2f} m off the last map's"
    looks_down = math.degrees(np.median(np.arcsin(np.clip(-room.places[:, 2, 2], -1.0, 1.0))))
    if not math.isfinite(looks_down):
        return "it is tilted: camera pitch is unknown"
    if abs(looks_down - 15) > 4.5:  # 14 to 19 in the good maps, 2 to 9 in three that were 0.4 m off in height
        return f"it is tilted: the camera would look {looks_down:.0f} degrees down instead of 15"
    if not len(room._graph()[0]):
        return "there is no space to fly in it"
    return None


def _save_room(
    rooms: Path,
    room: RoomMap,
    memory: SceneMemory,
    scale: float,
    world: np.ndarray,
    refs: np.ndarray,
) -> Path:
    # The launcher only discovers room_*.npz. Publish it last, after both writes succeed.
    target = rooms / time.strftime("room_%Y%m%d-%H%M%S.npz")
    if target.exists():
        raise FileExistsError(f"Room {target} already exists, expected a new generation")
    with TemporaryDirectory(dir=rooms) as staging:
        part = Path(staging) / target.name
        room.save(part)
        save_scene_memory(memory, latent_path_for(target), scale=scale, world=world, ref_places=refs)
        part.rename(target)
    return target


def _initial_room(
    pictures: np.ndarray, memory: SceneMemory, geometry: GeometryDecoder
) -> tuple[RoomMap, float, np.ndarray, np.ndarray]:
    seen = geometry.decode(memory, filter_edges=True).to_numpy()
    depth = np.where(seen["mask"], seen["depth"], 0).astype(np.float32)
    poses = seen["camera_to_world"]
    scale, world, sizes = align_memor_frame(pictures, depth, poses, SQUARE_M)
    refs = apply_sim3_pose(scale, world, poses)
    full = RoomMap(pictures, depth * scale, refs)
    full.sizes = sizes
    return from_the_air(full), scale, world, refs


def _measured_sizes(room: RoomMap) -> np.ndarray:
    sizes = [
        size
        for pic, depth in zip(room.pictures, room.depths)
        if (board := board_place(pic, SQUARE_M)) is not None and (size := board_size(board, depth)) is not None
    ]
    if not sizes:
        raise ValueError("Measured 0 board scales, expected a readable checkerboard")
    return np.asarray(sizes)


def _append_airborne(old: RoomMap, pictures: np.ndarray, depths: np.ndarray, poses: np.ndarray) -> RoomMap:
    keep = poses[:, 2, 3] > LOW
    if not keep.any():
        raise ValueError(f"All {len(poses)} new cameras below minimum height {LOW} m")
    room = RoomMap(old.pictures, old.depths, old.places)
    room.append_views(list(zip(pictures[keep], depths[keep], poses[keep])))
    room.sizes = _measured_sizes(room)
    return room


def _consolidate_room(memory: AlignedSceneMemory, room: RoomMap, refs: np.ndarray) -> None:
    # Validate all original cameras, even when only some remain in the attention bank.
    air = refs[:, 2, 3] > LOW
    if len(refs) != memory.source_count or not np.array_equal(refs[air], room.places):
        raise ValueError(f"Checkpoint has {len(refs)} poses, expected {memory.source_count} matching the stored room")
    ids = memory.source_indices.numpy()
    # Floor cameras have no navigation depth. Zero depth excludes them from fusion.
    depths = np.zeros((len(ids), *room.depths.shape[1:]), dtype=room.depths.dtype)
    rows = (np.cumsum(air) - 1)[ids]
    depths[air[ids]] = room.depths[rows[air[ids]]]
    memory.consolidate(refs[ids], depths, patch_intrinsics(memory.patch_grid_hw))


def _extend_aligned(
    memory: AlignedSceneMemory, geometry: GeometryDecoder, pictures: np.ndarray, fixed: np.ndarray
) -> tuple[float, np.ndarray]:
    # Keep peak QKV allocations inside the worker's 16 GiB MPS limit.
    for group in _prep_images(pictures, memory.image_hw).split(5):
        memory.extend(group)
    anchors = geometry.decode_poses(memory, view_indices=list(range(len(fixed)))).to_numpy()
    # Decoding can change the unit. This fit is absolute, never compound it with a previous scale.
    return _metric_frame(anchors["camera_to_world"], fixed)


def _extend_room(
    old: RoomMap,
    pictures: np.ndarray,
    memory: AlignedSceneMemory,
    geometry: GeometryDecoder,
    refs: np.ndarray,
) -> tuple[RoomMap, float, np.ndarray, np.ndarray]:
    _consolidate_room(memory, old, refs)
    n = memory.num_views
    scale, world = _extend_aligned(memory, geometry, pictures, refs[memory.source_indices.numpy()])
    indices = list(range(n, memory.num_views))
    seen = geometry.decode(memory, view_indices=indices, filter_edges=True).to_numpy()
    depths = np.where(seen["mask"], seen["depth"] * scale, 0).astype(np.float32)
    poses = apply_sim3_pose(scale, world, seen["camera_to_world"])
    room = _append_airborne(old, pictures, depths, poses)
    return room, scale, world, np.concatenate([refs, poses])


@torch.no_grad()
def add_flight(run: Path, rooms: Path, weights: Path) -> str:
    """Persist one checked generation, e.g. add_flight(recording, rooms_dir, weights)."""
    start, last = time.monotonic(), newest(rooms)
    pictures = flight_pictures(run)
    model, geometry = _offline_model(weights)
    old = RoomMap.load(last) if last is not None else None
    if last is not None and old is not None:
        path = latent_path_for(last)
        if not path.exists():
            _seed_room(old, path, model, geometry)
        memory, _, _, refs = load_scene_memory(path, model, _memor_config())
    else:
        size = inference_size_hw(*pictures.shape[1:3])
        memory = build_aligned_memory(_prep_images(pictures, size), model, _memor_config())
    with memory:
        if old is None:
            result = _initial_room(pictures, memory, geometry)
        else:
            result = _extend_room(old, pictures, memory, geometry, refs)
        return _publish_checked(rooms, memory, old, result, start)


def _publish_checked(
    rooms: Path,
    memory: AlignedSceneMemory,
    old: RoomMap | None,
    result: tuple[RoomMap, float, np.ndarray, np.ndarray],
    start: float,
) -> str:
    room, scale, world, refs = result
    wrong = why_wrong(room, old)
    if wrong:
        raise ValueError(wrong)
    _consolidate_room(memory, room, refs)
    target = _save_room(rooms, room, memory, scale, world, refs)
    return (
        f"{target.name} ready with {memory.num_views} latent and {len(room.places)} airborne views "
        f"after {time.monotonic() - start:.0f} s, {len(room.openings())} openings"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="add this recording to the list first")
    parser.add_argument("--rooms", type=Path, default=_ROOT / "runs" / "room")
    parser.add_argument(
        "--seed-latent", type=Path, default=None, help="build sibling .memor.safetensors for an existing room_*.npz"
    )
    args = parser.parse_args()
    args.rooms.mkdir(parents=True, exist_ok=True)
    if args.seed_latent is not None:
        weights = _ROOT / yaml.safe_load((_ROOT / "config.yaml").read_text())["localization"]["memor_weights"]
        seed_latent_from_room(args.seed_latent, weights)
        return
    waiting = args.rooms / "waiting.txt"
    if args.run:
        with open(waiting, "a") as file:
            file.write(f"{args.run}\n")
    with open(args.rooms / ".worker", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one at a time: each needs 13 GB
        runs = waiting.read_text().splitlines() if waiting.exists() else []
        if not runs:
            return
        weights = _ROOT / yaml.safe_load((_ROOT / "config.yaml").read_text())["localization"]["memor_weights"]
        if not (weights / "model.safetensors").exists():
            raise SystemExit(f"No Memor weights in {weights}, see localization/install_memor.sh. {len(runs)} recordings wait")
        try:
            print(f"{runs[0]}: {add_flight(Path(runs[0]), args.rooms, weights)}", flush=True)
        except Exception as exc:  # it would fail again: the next one must not wait behind it
            print(f"{runs[0]}: not used, the room map stays as it is: {exc!r}", flush=True)
        waiting.write_text("".join(f"{run}\n" for run in waiting.read_text().splitlines()[1:]))
    os.execv(sys.executable, [sys.executable, sys.argv[0], "--rooms", str(args.rooms)])  # the next one, with all memory free


if __name__ == "__main__":
    main()

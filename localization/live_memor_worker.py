#!/usr/bin/env python3
"""Incremental META Memor streaming worker (runs inside Memor's own Python venv).

Speaks a length-prefixed binary packet protocol on stdin/stdout so live_memor_ros.py
can stream sharp keyframes in and receive 3D depths + 6-DoF poses out without ROS
and Memor sharing a Python environment. Logs go strictly to stderr.
"""

from __future__ import annotations

import argparse
import contextlib
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import time
from typing import BinaryIO

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

MAX_LIVE_VIEWS = 12
MAX_MLX_LIVE_VIEWS = 24
DEFAULT_MLX_LONG_SIDE = 256
_HEADER_FMT = struct.Struct("!II")


def write_packet(stream: BinaryIO, header: dict, payload: bytes = b"") -> None:
    """Write one length-prefixed JSON header + raw bytes payload."""
    head = json.dumps(header, separators=(",", ":")).encode("utf-8")
    stream.write(_HEADER_FMT.pack(len(head), len(payload)))
    stream.write(head)
    if payload:
        stream.write(payload)
    stream.flush()


def _read_exact(stream: BinaryIO, count: int) -> bytes | None:
    chunks = []
    remaining = count
    while remaining > 0:
        part = stream.read(remaining)
        if not part:
            return None
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def read_packet(stream: BinaryIO) -> tuple[dict, bytes] | None:
    """Read one length-prefixed packet, or return None on EOF."""
    prefix = _read_exact(stream, _HEADER_FMT.size)
    if prefix is None:
        return None
    head_len, pay_len = _HEADER_FMT.unpack(prefix)
    head_raw = _read_exact(stream, head_len)
    if head_raw is None:
        return None
    payload = _read_exact(stream, pay_len) if pay_len else b""
    if payload is None:
        return None
    return json.loads(head_raw.decode("utf-8")), payload


class LiveMemorSession:
    """Incremental SceneMemory builder using single-view streaming chunks."""

    def __init__(
        self,
        model,
        geometry,
        size_hw: tuple[int, int],
        config,
        *,
        max_views: int = MAX_LIVE_VIEWS,
    ) -> None:
        self._model = model
        self._geometry = geometry
        self._size_hw = size_hw
        self._config = config
        self._max_views = max_views
        self._memory = None
        self._first: tuple[float, np.ndarray] | None = None
        self.pictures: list[np.ndarray] = []
        self.depths: list[np.ndarray] = []
        self.places: list[np.ndarray] = []
        self.stamps: list[float] = []

    def _prep(self, bgrs: list[np.ndarray]):
        import torch
        from localization.room_map import straight

        h, w = self._size_hw
        small = np.stack(
            [cv2.resize(straight(p), (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1] for p in bgrs]
        )
        return torch.from_numpy(small.copy()).permute(0, 3, 1, 2).float() / 255.0

    def add(self, bgr: np.ndarray, stamp: float) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
        """Add one raw 640x360 BGR keyframe. Returns newly decoded (index, stamp, depth_f32, pose_4x4) items."""
        import torch

        if len(self.pictures) >= self._max_views:
            return []

        if self._memory is None:
            if self._first is None:
                self._first = (stamp, bgr.copy())
                return []
            first_stamp, first_bgr = self._first
            self._first = None
            t0 = time.perf_counter()
            with torch.no_grad():
                self._memory = self._model.build_memory(
                    self._prep([first_bgr, bgr]), config=self._config
                )
                seen = self._geometry.decode(self._memory, filter_edges=True).to_numpy()
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
            print(
                f"[live_memor] init 2 views in {time.perf_counter() - t0:.2f} s",
                file=sys.stderr,
                flush=True,
            )
            depths = (seen["depth"] * seen["mask"]).astype(np.float32)
            poses = np.asarray(seen["camera_to_world"], dtype=np.float64)
            results = []
            for i, (st, pic) in enumerate(((first_stamp, first_bgr), (stamp, bgr))):
                self.pictures.append(pic)
                self.depths.append(depths[i])
                self.places.append(poses[i])
                self.stamps.append(st)
                results.append((i, st, depths[i], poses[i]))
            return results

        t0 = time.perf_counter()
        with torch.no_grad():
            self._memory.extend(self._prep([bgr]))
            idx = self._memory.num_views - 1
            seen = self._geometry.decode(
                self._memory, view_indices=[idx], filter_edges=True
            ).to_numpy()
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        print(
            f"[live_memor] extend view #{idx + 1} in {time.perf_counter() - t0:.2f} s",
            file=sys.stderr,
            flush=True,
        )
        depth = (seen["depth"][0] * seen["mask"][0]).astype(np.float32)
        pose = np.asarray(seen["camera_to_world"][0], dtype=np.float64)
        self.pictures.append(bgr.copy())
        self.depths.append(depth)
        self.places.append(pose)
        self.stamps.append(stamp)
        return [(idx, stamp, depth, pose)]

    def save_room(self, rooms_dir: Path) -> str | None:
        """Attempt to scale from checkerboard views and atomically save a RoomMap .npz."""
        if len(self.pictures) < 3:
            return None
        from board_hold import SQUARE_M
        from localization.memor_worker import newest, why_wrong
        from localization.room_map import RoomMap

        rooms_dir.mkdir(parents=True, exist_ok=True)
        last = newest(rooms_dir)
        old = None if last is None else RoomMap.load(last)
        room = RoomMap.from_memor(
            np.asarray(self.pictures),
            np.asarray(self.depths),
            np.asarray(self.places),
            SQUARE_M,
        )
        wrong = why_wrong(room, old)
        if wrong:
            raise ValueError(wrong)
        target = rooms_dir / time.strftime("room_%Y%m%d-%H%M%S.npz")
        part = target.with_name("." + target.name)
        room.save(part)
        part.rename(target)
        return target.name

    def close(self) -> None:
        if self._memory is not None:
            self._memory.close()
            self._memory = None


def resolve_mlx_weights(base_weights: Path) -> Path | None:
    """Return an MLX pre-quantized Memor directory if present (self, *_mlx_q8, or *_mlx_q4)."""
    candidates = [
        base_weights,
        base_weights.with_name(f"{base_weights.name}_mlx_q8"),
        base_weights.with_name(f"{base_weights.name}_mlx_q4"),
    ]
    for path in candidates:
        if (path / "mlx_meta.json").is_file() and (path / "config.json").is_file():
            return path
    return None


def _build_mlx_session(weights: Path, max_views: int, long_side: int):
    import mlx.core as mx
    from localization.memor_port.memor_mlx import MlxMemorGeometry, MlxMemorSession

    # Each new view changes attention buffer sizes. Leave memory for tracking and depth
    # instead of retaining every unused allocation for the rest of the flight.
    mx.set_cache_limit(512 * 1024**2)
    t0 = time.perf_counter()
    engine = MlxMemorGeometry(weights)
    # Touch one shard tensor so weights begin paging in cleanly before ready.
    mx.eval(engine.cls_token)
    print(
        f"[live_memor_mlx] loaded MLX Q{engine.bits} ({long_side}px) from {weights.name} in {time.perf_counter() - t0:.2f} s",
        file=sys.stderr,
        flush=True,
    )
    return MlxMemorSession(engine, long_side=long_side, max_views=max_views)


def _build_real_session(weights: Path, max_views: int, long_side: int = 512) -> LiveMemorSession:
    import torch
    from memor import AcceleratedConfig, InferenceConfig, inference_size_hw
    from localization.memor_port.memor_load import load
    from localization.memor_worker import MEMORY_GIB

    t0 = time.perf_counter()
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(
            MEMORY_GIB * 2**30 / torch.mps.recommended_max_memory()
        )
        device = "mps"
    else:
        device = "cpu"
    model, geometry = load(weights, device)
    if device == "mps":
        torch.mps.synchronize()
    print(
        f"[live_memor] loaded weights on {device} in {time.perf_counter() - t0:.1f} s",
        file=sys.stderr,
        flush=True,
    )
    chunks = AcceleratedConfig.from_preset(
        "accelerated_w8a16_kv8",
        encode_batch_views=1,
        projection_chunk_views=1,
        query_chunk_tokens=2048,
        decode_chunk_views=1,
    )
    cfg = InferenceConfig(backend="accelerated_w8a16_kv8", accelerated=chunks)
    size_hw = inference_size_hw(360, 640, long_side=long_side)
    return LiveMemorSession(model, geometry, size_hw, cfg, max_views=max_views)


def serve(
    session,
    in_stream: BinaryIO,
    out_stream: BinaryIO,
    *,
    backend_label: str = "torch",
    long_side: int = 512,
) -> None:
    """Serve add/save/quit commands over binary pipes until EOF or quit."""
    write_packet(
        out_stream,
        {
            "type": "ready",
            "max_views": session._max_views,
            "backend": backend_label,
            "long_side": int(long_side),
        },
    )

    def write_views(decoded) -> None:
        meta = []
        blobs = []
        for idx, st, depth, pose in decoded:
            d_bytes = np.ascontiguousarray(depth, dtype=np.float32).tobytes()
            p_bytes = np.ascontiguousarray(pose, dtype=np.float64).tobytes()
            meta.append(
                {
                    "index": idx,
                    "stamp": st,
                    "depth_shape": [int(depth.shape[0]), int(depth.shape[1])] if depth.ndim == 2 else [0, 0],
                    "depth_bytes": len(d_bytes),
                    "pose_bytes": len(p_bytes),
                }
            )
            blobs.append(d_bytes)
            blobs.append(p_bytes)
        write_packet(
            out_stream,
            {"type": "views", "views": meta, "count": len(session.pictures)},
            b"".join(blobs),
        )

    try:
        while True:
            packet = read_packet(in_stream)
            if packet is None:
                break
            header, payload = packet
            cmd = header.get("cmd")
            if cmd == "quit":
                break
            if cmd == "consolidate":
                try:
                    before = len(session.pictures)
                    with np.load(BytesIO(payload), allow_pickle=False) as views, contextlib.redirect_stdout(sys.stderr):
                        indices = session.consolidate(views["poses"], views["depths"])
                    write_packet(
                        out_stream, {"type": "consolidated", "indices": indices, "changed": len(indices) != before}
                    )
                except Exception as exc:
                    write_packet(out_stream, {"type": "error", "error": repr(exc)})
                continue
            if cmd == "load_latent":
                path = Path(header["path"])
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        count = session.load_latent(path)
                    write_packet(out_stream, {"type": "latent_loaded", "count": int(count)})
                except Exception as exc:
                    write_packet(out_stream, {"type": "error", "error": repr(exc)})
                continue
            if cmd == "save_latent":
                path = Path(header["path"])
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        saved = session.save_latent(path)
                    write_packet(out_stream, {"type": "latent_saved", "path": str(saved)})
                except Exception as exc:
                    write_packet(out_stream, {"type": "error", "error": repr(exc)})
                continue
            if cmd in ("seed", "extend_batch"):
                h, w, count = int(header["h"]), int(header["w"]), int(header["count"])
                stamps = [float(s) for s in header["stamps"]]
                arr = np.frombuffer(payload, dtype=np.uint8).reshape((count, h, w, 3))
                bgrs = [arr[i] for i in range(count)]
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        if cmd == "extend_batch":
                            decoded = session.extend_batch(bgrs, stamps)
                        else:
                            decoded = session.seed(bgrs, stamps)
                except Exception as exc:
                    write_packet(out_stream, {"type": "error", "error": repr(exc)})
                    continue
                write_views(decoded)
                continue
            if cmd == "add":
                h, w = int(header["h"]), int(header["w"])
                stamp = float(header["stamp"])
                bgr = np.frombuffer(payload, dtype=np.uint8).reshape((h, w, 3))
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        decoded = session.add(bgr, stamp)
                except Exception as exc:
                    write_packet(out_stream, {"type": "error", "error": repr(exc)})
                    continue
                if not decoded:
                    write_packet(out_stream, {"type": "buffered", "count": len(session.pictures)})
                    continue
                write_views(decoded)
            elif cmd == "save":
                rooms_dir = Path(header["rooms"])
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        saved = session.save_room(rooms_dir)
                    if saved:
                        print(f"[live_memor] saved {saved}", file=sys.stderr, flush=True)
                        write_packet(out_stream, {"type": "saved", "file": saved})
                    else:
                        reason = "fewer than 3 keyframes captured"
                        print(f"[live_memor] save skipped: {reason}", file=sys.stderr, flush=True)
                        write_packet(out_stream, {"type": "saved", "file": None, "reason": reason})
                except Exception as exc:
                    reason = str(exc) or repr(exc)
                    print(f"[live_memor] save rejected: {reason}", file=sys.stderr, flush=True)
                    write_packet(out_stream, {"type": "saved", "file": None, "reason": reason})
    finally:
        session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--backend", choices=("auto", "mlx", "torch"), default="auto")
    parser.add_argument("--long-side", type=int, default=None)
    args = parser.parse_args()

    weights = args.weights
    if weights is None:
        import yaml

        cfg = yaml.safe_load((_ROOT / "config.yaml").read_text())
        weights = _ROOT / cfg["localization"]["memor_weights"]

    use_mlx = False
    mlx_dir = resolve_mlx_weights(weights)
    if args.backend == "mlx":
        use_mlx = True
    elif args.backend == "auto" and mlx_dir is not None:
        try:
            import mlx.core  # noqa: F401

            use_mlx = True
        except ImportError:
            use_mlx = False

    if use_mlx:
        if mlx_dir is None:
            write_packet(
                sys.stdout.buffer,
                {"type": "fatal", "error": f"No MLX Memor export found near {weights}"},
            )
            raise SystemExit(1)
        max_views = args.max_views or MAX_MLX_LIVE_VIEWS
        long_side = args.long_side or DEFAULT_MLX_LONG_SIDE
        with contextlib.redirect_stdout(sys.stderr):
            session = _build_mlx_session(mlx_dir, max_views, long_side)
        label = f"mlx_q{session._engine.bits}"
        serve(session, sys.stdin.buffer, sys.stdout.buffer, backend_label=label, long_side=long_side)
        return

    if not (weights / "model.safetensors").exists():
        write_packet(
            sys.stdout.buffer,
            {"type": "fatal", "error": f"No Memor weights in {weights}"},
        )
        raise SystemExit(1)

    max_views = args.max_views or MAX_LIVE_VIEWS
    long_side = args.long_side or 512
    with contextlib.redirect_stdout(sys.stderr):
        session = _build_real_session(weights, max_views, long_side=long_side)
    serve(session, sys.stdin.buffer, sys.stdout.buffer, backend_label="torch", long_side=long_side)


if __name__ == "__main__":
    main()

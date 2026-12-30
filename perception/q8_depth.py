"""Depth from one camera picture, for the ROS depth bridge and the flying window. Use load_depth.

All resizing and normalization stay here, independent of ROS.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from transformers import PreTrainedModel

DEFAULT_DEPTH = "depth-anything/Depth-Anything-V2-Small-hf"
# the metric indoor model reads the board 16 % too near, at 1.3 to 2.8 m in two flights
TOO_NEAR = 0.84
MOGE = "moge-2-vitb"
_MOGE = Path(__file__).resolve().parents[1] / "localization" / "third_party" / "moge"  # install_moge.sh
Pixels = NDArray[np.uint8]
# A blank wall filling the picture reads 4 to 14 m; everything else in five flights had something within 3.3 m.
# shortcut: in a hall with nothing within 4 m it would not fly on, raise it there
BLANK_M = 4.0
HFOV_DEG = 39.0
CAMERA_DOWN = math.radians(14.0)  # below level: 13.8 to 15.7 in four mapped flights
BELOW_M = 0.35  # things lower than this below the camera are flown over; the floor looked like an obstacle from 0.5 m up


class RelativeDepth:
    """Estimate relative closeness with a loaded model. Example: depth = estimate(bgr).

    With a metric model, room holds the metres to the nearest things ahead, left and right, and to the whole view.
    """

    def __init__(self, model: PreTrainedModel, device: str, height: int) -> None:
        import torch

        self.device = device
        self._metric = getattr(getattr(model, "config", None), "depth_estimation_type", "") == "metric"
        self.room: tuple[float, float, float, float] | None = None
        self.metres: NDArray[np.float32] | None = None
        self._model = model
        self._height = height
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, bgr: Pixels) -> Pixels:
        import torch

        h, w = bgr.shape[:2]
        ih, iw = self._height, max(14, round(self._height * w / h / 14) * 14)
        small = cv2.resize(bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        x = (
            torch.from_numpy(small[:, :, ::-1].copy())
            .to(self.device)
            .permute(2, 0, 1)[None]
        )
        x = ((x.float() / 255.0 - self._mean) / self._std).to(self._model.dtype)
        with torch.inference_mode():
            d = self._model(pixel_values=x).predicted_depth.float()
            if self._metric:
                self.metres = d[0].cpu().numpy() / TOO_NEAR
                self.room = _room(self.metres)
                d = 1 / d.clamp(min=0.05)  # bright stays near
            d = (d - d.min()) / (d.max() - d.min() + 1e-6)
            # published at inference resolution: RViz scales it, and it avoids a full-res GPU resize
            return (d[0] * 255).to(torch.uint8).cpu().numpy()


class MogeDepth:
    """RelativeDepth's answers from MoGe-2, which tells close things better. Example: MogeDepth(model, "mps", 252)(bgr).

    Of the pictures with something nearer than 0.9 m in the test flights it stopped the drone in
    15 of 15 and 18 of 28 that the curve below was not fitted to; the metric indoor model in 8 and 4.
    """

    # It reads 0.6 m as 0.7 and 2 m as 1.9: a line through log distances, fitted on two of the flights
    SIZE, BEND = 0.94, 1.18
    TOKENS = 600  # 1200 is no better near things and takes 3.5 times as long
    HFOV_DEG = 41.5  # of the straightened picture

    def __init__(self, model, device: str, height: int) -> None:
        self.device, self._model, self._height = device, model, height
        self.room: tuple[float, float, float, float] | None = None
        self.metres: NDArray[np.float32] | None = None

    def __call__(self, bgr: Pixels) -> Pixels:
        import torch

        h, w = bgr.shape[:2]
        x = torch.from_numpy(bgr[:, :, ::-1].copy()).to(self.device).permute(2, 0, 1).to(self._model.dtype) / 255
        depth = self._model.infer(
            x, num_tokens=self.TOKENS, fov_x=self.HFOV_DEG, force_projection=False, apply_mask=False, use_fp16=False
        )["depth"]
        # what it cannot read counts as near: the drone stops
        depth = np.nan_to_num(depth.float().cpu().numpy(), nan=0.0, posinf=100.0).clip(0.05, 100.0)
        size = max(14, round(self._height * w / h / 14) * 14), self._height
        self.metres = cv2.resize(self.SIZE * depth**self.BEND, size, interpolation=cv2.INTER_AREA)
        self.room = _room(self.metres)
        if is_blank(self.metres):  # wall filling the view: near enough to back off gently and turn away
            self.room = 0.55, self.room[1], self.room[2], 1.0
        near = 1 / self.metres
        return ((near - near.min()) / (near.max() - near.min() + 1e-6) * 255).astype(np.uint8)


def _load_moge(device: str, height: int) -> MogeDepth:
    if str(_MOGE) not in sys.path:
        sys.path.insert(0, str(_MOGE))
    if not (_MOGE / "model.pt").is_file():
        raise FileNotFoundError(f"{_MOGE / 'model.pt'} is missing; run localization/install_moge.sh")
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(str(_MOGE / "model.pt")).to(device).eval()
    del model.normal_head  # surface directions nobody uses, a seventh of the time
    return MogeDepth(model.half() if device == "mps" else model, device, height)


def in_the_way(metres: NDArray[np.float32]) -> NDArray[np.float64]:
    """Level distance ahead of every pixel in m; infinite for the floor and what else the drone flies over."""
    h, w = metres.shape
    down = ((np.arange(h) + 0.5 - h / 2) * 2 * math.tan(math.radians(HFOV_DEG) / 2) / w)[:, None]
    below = metres * (math.sin(CAMERA_DOWN) + down * math.cos(CAMERA_DOWN))
    return np.where(below < BELOW_M, metres * (math.cos(CAMERA_DOWN) - down * math.sin(CAMERA_DOWN)), np.inf)


def is_blank(metres: NDArray[np.float32]) -> bool:
    """A blank wall fills the picture: then the distances are wrong. Low things in front of it do not count."""
    return float(np.percentile(metres[: len(metres) // 3], 10)) > BLANK_M


def _room(metres: NDArray[np.float32]) -> tuple[float, float, float, float]:
    # 0.9 m ahead the whole picture is only 0.64 m wide, so its edges are in the drone's way too
    parts = np.array_split(in_the_way(metres), 3, axis=1)
    # finite: explore_relay drops anything else, and then the drone would wait for a reading
    left, middle, right = (min(BLANK_M, float(np.percentile(part, 10, method="lower"))) for part in parts)
    return min(left, middle, right), left, right, float(np.median(metres))


def load_depth(
    model_id: str, use_mps: bool, height: int, *, local_files_only: bool
) -> RelativeDepth | MogeDepth:
    """Load one estimator. Example: load_depth(DEFAULT_DEPTH, True, 252, local_files_only=True)."""
    import torch

    device = "mps" if use_mps and torch.backends.mps.is_available() else "cpu"
    height = max(14, height // 14 * 14)
    if model_id == MOGE:
        return _load_moge(device, height)
    from transformers import AutoModelForDepthEstimation

    model = AutoModelForDepthEstimation.from_pretrained(
        model_id, local_files_only=local_files_only
    )
    if device == "mps":
        model = model.half()
    return RelativeDepth(model.to(device).eval(), device, height)

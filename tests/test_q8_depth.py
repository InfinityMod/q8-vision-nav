"""Depth models with known answers in place of the real ones."""

import os
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np
import pytest

from perception.q8_depth import DEFAULT_DEPTH, MogeDepth, RelativeDepth, load_depth
from explore import Explorer
from explore_relay import STOP_M


class FakeDepthModel(torch.nn.Module):
    dtype = torch.float32

    @classmethod
    def from_pretrained(cls, name: str, *, local_files_only: bool) -> "FakeDepthModel":
        if name != DEFAULT_DEPTH or not local_files_only:
            raise OSError(f"{name}, {local_files_only}: expected cached Q8 depth model")
        return cls()

    def forward(self, *, pixel_values: torch.Tensor) -> SimpleNamespace:
        # A red-sensitive estimator detects a mistaken BGR/RGB conversion.
        return SimpleNamespace(predicted_depth=pixel_values[:, 0])


def test_depth_preserves_color_order_and_scales_to_live_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(
        transformers.AutoModelForDepthEstimation, "from_pretrained", FakeDepthModel.from_pretrained
    )
    estimate = load_depth(DEFAULT_DEPTH, True, 252, local_files_only=True)
    bgr = np.zeros((360, 640, 3), dtype=np.uint8)
    bgr[:, :320, 0] = 255
    bgr[:, 320:, 2] = 255
    depth = estimate(bgr)
    assert depth.shape == (252, 448)
    assert depth.dtype == np.uint8
    assert depth[80, 60] == 0
    assert depth[80, 380] >= 254
    assert not estimate(np.zeros_like(bgr)).any()


def test_a_metric_model_tells_the_metres_and_keeps_near_bright() -> None:
    class Metric(FakeDepthModel):
        config = SimpleNamespace(depth_estimation_type="metric")

        def forward(self, *, pixel_values: torch.Tensor) -> SimpleNamespace:
            metres = torch.full(pixel_values[:, 0].shape, 2.52)
            metres[:, :, -100:] = 0.42  # something near on the right
            return SimpleNamespace(predicted_depth=metres)

    estimate = RelativeDepth(Metric(), "cpu", 252)
    depth = estimate(np.zeros((360, 640, 3), dtype=np.uint8))
    assert estimate.room == pytest.approx((0.5, 3.0, 0.5, 3.0), rel=0.07)  # level distances; the camera looks down
    assert depth[100, 440] >= 254 and depth[100, 10] == 0


class FakeMoge:
    dtype = torch.float32

    def __init__(self, depth: torch.Tensor) -> None:
        self.depth = depth

    def infer(self, image: torch.Tensor, **_) -> dict[str, torch.Tensor]:
        assert image.shape == (3, 360, 640) and image[0].max() == 1 and image[2].max() == 0  # red first
        return {"depth": self.depth}


def test_moge_reads_known_distances_right_and_stops_for_what_it_cannot_read() -> None:
    red = np.zeros((360, 640, 3), dtype=np.uint8)
    red[..., 2] = 255
    depth = torch.full((360, 640), 1.93)  # what it says about things 2 m away, median of two flights
    depth[:, :200] = 0.75  # and 0.65 m
    estimate = MogeDepth(FakeMoge(depth), "cpu", 252)
    near = estimate(red)
    ahead, left, right, view = estimate.room
    assert (ahead, left) == pytest.approx((0.65, 0.65), abs=0.05) and (right, view) == pytest.approx((2.0, 2.0), abs=0.1)
    assert near.shape == estimate.metres.shape == (252, 448) and near[100, 10] >= 254 and near[100, 440] == 0
    depth[:, 500:] = torch.nan
    estimate(red)
    assert estimate.room[2] < 0.1
    depth[:] = 9.8  # a blank wall 0.96 m away
    estimate(red)
    assert estimate.room[0] < Explorer.CLOSE_M < STOP_M

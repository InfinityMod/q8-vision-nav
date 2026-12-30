import cv2
import numpy as np
import pytest

from localization.calibrate_camera import GRID, measure

_SIZE = (640, 360)


def _views(tilt_deg: float, bend: float = 0.0) -> list[np.ndarray]:
    """Board corners seen by a 50 deg camera, with corner noise like a real detector's."""
    rng = np.random.default_rng(0)
    focal = _SIZE[0] / 2 / np.tan(np.radians(25))
    camera = np.array([[focal, 0, 320], [0, focal, 180], [0, 0, 1]])
    board = np.zeros((GRID[0] * GRID[1], 3))
    board[:, :2] = np.mgrid[: GRID[0], : GRID[1]].T.reshape(-1, 2) - (4, 2.5)
    board[:, 2] = bend * board[:, 0] ** 2
    views = []
    for _ in range(24):
        turn = np.radians(rng.uniform(-tilt_deg, tilt_deg, 3))
        shift = np.array([*rng.uniform(-1.5, 1.5, 2), rng.uniform(16, 24)])
        corners, _ = cv2.projectPoints(board, turn, shift, camera, None)
        views.append(corners.reshape(-1, 2) + rng.normal(0, 0.1, (len(board), 2)))
    return views


@pytest.mark.parametrize("bend", [0.0, 0.01], ids=["flat", "curled sheet"])
def test_field_of_view_is_recovered_from_tilted_views(bend) -> None:
    assert measure(_views(tilt_deg=35, bend=bend), _SIZE) == pytest.approx(50.0, abs=0.5)


@pytest.mark.parametrize(
    "views",
    [
        _views(tilt_deg=0),
        _views(tilt_deg=35)[:12] + _views(tilt_deg=35, bend=0.03)[12:],
        _views(tilt_deg=35)[:11],
    ],
    ids=["never tilted", "sheet moved while filming", "too few views"],
)
def test_footage_that_cannot_give_a_reliable_answer_is_refused(views) -> None:
    with pytest.raises(SystemExit):
        measure(views, _SIZE)

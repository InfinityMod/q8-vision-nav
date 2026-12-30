"""Routes and place in a finished room map, on a drawn room whose true measurements are known."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401  before cv2
import cv2
import numpy as np
import pytest

from localization import room_map
from localization.room_map import ROOM_M, Place, RoomMap, calibrate_depth

SQUARE_M = 0.02


def _pattern(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    wall = np.full((1500, 2000, 3), 128, np.uint8)
    for _ in range(1200):
        x, y, w, h = rng.integers(0, 2000), rng.integers(0, 1500), *rng.integers(8, 70, 2)
        cv2.rectangle(wall, (int(x), int(y)), (int(x + w), int(y + h)), rng.integers(0, 255, 3).tolist(), -1)
    return cv2.GaussianBlur(wall, (3, 3), 0)


def _with_board() -> np.ndarray:
    """10 x 7 squares, middle 1 m above the floor and in the middle of the wall."""
    wall = _pattern(1)
    wall[460:640, 880:1120] = 255
    for row in range(7):
        for column in range(10):
            if (row + column) % 2 == 0:
                wall[480 + 20 * row : 500 + 20 * row, 900 + 20 * column : 920 + 20 * column] = 0
    return wall


# 1000 or 500 pixels a metre: texture, one corner, along its columns, along its rows, size in m
FLOOR = (_pattern(2), (-2, -3, 0), (1, 0, 0), (0, 1, 0), (4, 3))
BOARD_WALL = (_with_board(), (-1, 0, 1.55), (1, 0, 0), (0, 0, -1), (2, 1.5))
DIVIDER = (_pattern(3), (-0.6, -1.5, 1.9), (1, 0, 0), (0, 0, -1), (1.2, 1.9))  # in the middle, across the room


def see(place: np.ndarray, things, lens=room_map._LENS, bend=room_map._BEND, size=(640, 360)):
    """Picture and depth of the room from a camera at this place."""
    pixels = np.stack(np.meshgrid(np.arange(size[0]), np.arange(size[1])), 2).reshape(-1, 1, 2).astype(np.float64)
    rays = np.column_stack([cv2.undistortPoints(pixels, lens, bend)[:, 0], np.ones(len(pixels))]) @ place[:3, :3].T
    picture, depth = np.zeros((len(rays), 3), np.uint8), np.zeros(len(rays), np.float32)
    for texture, corner, along, down, (wide, high) in things:
        corner, along, down = (np.array(v, float) for v in (corner, along, down))
        across = np.cross(along, down)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (corner - place[:3, 3]) @ across / (rays @ across)
            hit = rays * z[:, None] + place[:3, 3] - corner
        u, v = hit @ along, hit @ down
        near = (z > 0) & (u >= 0) & (u < wide) & (v >= 0) & (v < high) & ((depth == 0) | (z < depth))
        scale = 2000 / max(wide, 2 if high < 1.8 else 4)
        at = [np.nan_to_num(a, nan=0, posinf=0, neginf=0).clip(0, 9).astype(np.float32).reshape(size[1], size[0]) * scale for a in (u, v)]
        colour = cv2.remap(texture, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).reshape(-1, 3)
        picture[near], depth[near] = colour[near], z[near]
    return picture.reshape(size[1], size[0], 3), depth.reshape(size[1], size[0])


def camera(x: float, y: float, z: float, heading: float, dip: float = 0.0) -> np.ndarray:
    """heading 0 looks towards the board's wall, positive to the right; in degrees."""
    h, d = np.radians([heading, dip])
    ahead = np.array([np.sin(h) * np.cos(d), np.cos(h) * np.cos(d), -np.sin(d)])
    right = np.array([np.cos(h), -np.sin(h), 0])
    place = np.eye(4)
    place[:3, :3], place[:3, 3] = np.stack([right, np.cross(ahead, right), ahead], 1), (x, y, z)
    return place


def mapped(things, places) -> RoomMap:
    small = room_map._K * [[0.5], [0.5], [1]]
    seen = [(see(p, things)[0], see(p, things, small, None, (320, 180))[1]) for p in places]
    return RoomMap(*(np.array(x) for x in zip(*seen)), np.array(places))


STANDS = [(x, y) for x in (-1.5, 1.5) for y in (-2.6, -1.4, -0.4)] + [(0, -2.9), (0, -0.1)]
AROUND = [camera(x, y, 1.0, heading, dip) for x, y in STANDS for heading in range(0, 360, 30) for dip in (0, 25)]


@pytest.fixture(scope="module")
def divided() -> RoomMap:
    return mapped([FLOOR, BOARD_WALL, DIVIDER], AROUND)


@pytest.fixture(scope="module")
def one_side() -> RoomMap:
    """Nobody has looked behind the divider."""
    return mapped([FLOOR, BOARD_WALL, DIVIDER], [camera(x, -2.9, 1.0, h, dip) for x in (-1.5, 0, 1.5) for h in range(-40, 41, 20) for dip in (0, 20)])


def from_divider(way: np.ndarray) -> float:
    points = np.concatenate([np.linspace(a, b, 100) for a, b in zip(way, way[1:])])
    return float(np.hypot(np.maximum(abs(points[:, 0]) - 0.6, 0), points[:, 1] + 1.5).min())


def test_the_route_goes_around_a_thing_in_the_way(divided) -> None:
    start, goal = np.array([0.0, -2.3, 1.0]), np.array([0.0, -0.7, 1.0])
    assert from_divider(np.array([start, goal])) == pytest.approx(0, abs=0.01)
    way = divided.route(start, goal)
    assert np.linalg.norm(way[0] - start) < 0.1 and np.linalg.norm(way[-1] - goal) < 0.1
    assert from_divider(way) > ROOM_M - room_map.CELL
    assert np.linalg.norm(np.diff(way, axis=0), axis=1).sum() < 3.2  # straight it is 1.6


def test_there_is_no_route_into_things_or_to_places_nobody_saw(divided, one_side) -> None:
    start = np.array([0.0, -2.3, 1.0])
    for goal in ((0.0, -1.5, 1.0), (0.0, -1.35, 1.0), (0.0, 1.0, 1.0), (6.0, -1.0, 1.0)):
        assert divided.route(start, np.array(goal)) is None
    beside, behind = np.array([1.0, -1.2, 1.0]), np.array([0.0, -1.1, 1.0])
    assert one_side.route(start, beside) is not None and one_side.route(start, behind) is None
    assert divided.route(start, behind) is not None


def test_the_board_is_measured_in_a_dim_blurred_picture() -> None:
    # In a test flight no view of a whole flight in a dim room had a readable board, so its map had no metres.
    things, place = [FLOOR, BOARD_WALL], camera(0.1, -2.6, 1.1, 4, 3)
    sharp, straight_depth = see(place, things)[0], see(place, things, room_map._K, None)[1]
    noise = np.random.default_rng(0).normal(0, 3, sharp.shape)
    dim = (cv2.GaussianBlur(sharp, (0, 0), 2) * 0.15 + 40 + noise).clip(0, 255).astype(np.uint8)
    seen = room_map.board_place(dim, 0.02)
    assert seen is not None
    assert room_map.board_size(seen, straight_depth) == pytest.approx(1, abs=0.02)


def test_the_board_gives_the_map_its_real_size_and_stands_it_up() -> None:
    places = [camera(x, y, 1.0, heading, 3) for x, y, heading in ((-0.3, -1.2, 10), (0, -1.0, 0), (0.3, -1.1, -12))]
    places += [camera(0, -2.0, 1.0, 0, 40), camera(0.3, -2.0, 1.0, 10, 50)]  # the floor
    true = mapped([FLOOR, BOARD_WALL], places)
    tilt = np.eye(4)
    tilt[:3, :3], tilt[:3, 3] = cv2.Rodrigues(np.array([0.4, -0.7, 0.2]))[0], (3, -2, 5)
    wrong = tilt @ true.places
    wrong[:, :3, 3] *= 0.7
    room = RoomMap.from_memor(true.pictures, true.depths * 0.7, wrong, SQUARE_M)
    assert np.abs(room.depths[true.depths > 0] / true.depths[true.depths > 0] - 1).max() < 0.02
    assert np.linalg.norm(room.places[:, :3, 3] - true.places[:, :3, 3], axis=1).max() < 0.05
    with pytest.raises(ValueError, match="board"):
        RoomMap.from_memor(true.pictures[:2], true.depths[:2], wrong[:2], SQUARE_M)


def test_it_finds_its_place_from_a_new_picture_but_not_on_a_blank_wall(divided, tmp_path) -> None:
    divided.save(tmp_path / "room.npz")
    room = RoomMap.load(tmp_path / "room.npz")
    for here in (camera(-1.4, -2.3, 0.9, 38, 14), camera(0.9, -2.7, 1.1, -20, 18)):  # up to 0.6 m from any picture of the map
        place = room.find(see(here, [FLOOR, BOARD_WALL, DIVIDER])[0])
        assert np.linalg.norm(place.matrix[:3, 3] - here[:3, 3]) < 0.08
        assert np.degrees(np.arccos(place.matrix[:3, 2] @ here[:3, 2])) < 2
    assert room.find(np.full((360, 640, 3), 190, np.uint8)) is None


def test_one_wrong_place_is_dropped_and_a_real_move_is_accepted(monkeypatch) -> None:
    room = RoomMap(np.zeros((1, 360, 640, 3), np.uint8), np.zeros((1, 180, 320)), np.eye(4)[None])
    answers = []
    monkeypatch.setattr(room, "find", lambda bgr, near=None: answers[-1])

    def follow(x, t):
        answers.append(None if x is None else Place(camera(x, 0, 1, 0), 50))
        found = room.follow(None, t)
        return None if found is None else round(float(found.matrix[0, 3]), 2)

    assert [follow(x, t) for x, t in ((0.0, 0.0), (0.05, 0.1), (3.0, 0.2), (0.1, 0.3))] == [None, 0.05, None, 0.1]
    assert [follow(x, t) for x, t in ((2.0, 0.4), (2.05, 0.5), (None, 0.6))] == [None, 2.05, None]
    assert [follow(x, t) for x, t in ((-1.0, 5.0), (-1.0, 5.1))] == [None, -1.0]  # after a while without a place


def test_it_wants_to_look_behind_the_divider(divided, one_side) -> None:
    def behind(openings):
        return [o for o in openings if abs(o.spot[0]) < 0.6 and -1.5 < o.spot[1] < -0.3]

    assert not behind(divided.openings())
    here, seen = np.array([0.0, -2.3, 1.0]), []
    while found := one_side.discover(here, seen):
        opening, way = found
        assert np.linalg.norm(way[-1][:2] - opening.spot) < room_map.LOOK_M
        assert from_divider(way) > ROOM_M - room_map.CELL
        assert from_divider(np.array([way[-1], (*opening.spot, way[-1][2])])) > 0  # nothing hides it from there
        seen.append(opening)
    assert len(seen) > 1 and behind(seen)


def test_only_a_camera_that_looks_into_an_opening_has_seen_it(one_side) -> None:
    opening = next(o for o in one_side.openings() if abs(o.spot[0]) < 0.6 and -1.5 < o.spot[1] < -0.3)
    x, y = opening.spot
    assert opening in one_side.looked_into(camera(x, y + 0.6, 1.0, 180))
    assert opening not in one_side.looked_into(camera(x, y + 0.6, 1.0, 0))  # its back to it
    assert opening not in one_side.looked_into(camera(x, y - 1.15, 1.0, 0))  # the divider is between them


def test_the_way_does_not_begin_through_a_thing() -> None:
    room = RoomMap(np.zeros((1, 360, 640, 3), np.uint8), np.zeros((1, 180, 320)), np.eye(4)[None])
    solid, origin = np.zeros((20, 20, 40), bool), np.zeros(3)
    solid[10] = True
    clear = np.zeros(solid.shape)
    clear[13, 10, 20] = clear[2, 10, 20] = 1.0  # the nearer one is behind the wall
    room._solid, room._space = solid, (clear, origin)
    here = np.array([7, 10, 20]) * room_map.CELL
    assert room._graph()[0][room._begin(here)] == pytest.approx(np.array([2, 10, 20]) * room_map.CELL)


def test_follow_rejects_180_degree_yaw_flip_at_same_position(monkeypatch) -> None:
    room = RoomMap(np.zeros((2, 360, 640, 3), np.uint8), np.zeros((2, 180, 320)), np.stack([np.eye(4), np.eye(4)]))
    answers = []
    monkeypatch.setattr(room, "find", lambda bgr, near=None: answers[-1])

    def follow(heading, t):
        answers.append(Place(camera(0.0, -1.0, 1.0, heading), 50))
        return room.follow(None, t)

    assert follow(0.0, 0.0) is None
    assert follow(4.0, 0.1) is not None  # confirmed normal pose
    assert follow(175.0, 0.2) is None  # same XYZ but 171 deg flip must be rejected
    assert follow(8.0, 0.3) is not None  # true heading still fits


def test_anti_dilution_pnp_recovers_pose_when_extra_views_dilute_top_matches(divided) -> None:
    here = camera(0.4, -2.2, 1.0, -12, 12)
    pic = see(here, [FLOOR, BOARD_WALL, DIVIDER])[0]
    found = divided.find(pic)
    assert found is not None
    assert np.linalg.norm(found.matrix[:3, 3] - here[:3, 3]) < 0.08
    assert np.degrees(np.arccos(np.clip(found.matrix[:3, 2] @ here[:3, 2], -1.0, 1.0))) < 2.0
    # Verify describe() caches identical array queries without changing descriptors.
    p1, f1 = divided.describe(pic)
    p2, f2 = divided.describe(pic)
    assert p1 is p2 and f1 is f2


def test_the_place_stays_put_when_the_map_pictures_lie_some_cm_beside_each_other(monkeypatch) -> None:
    """Flat things 1.5 m away: 1 cm in the map is 6 px, a turn of the camera and a step aside look nearly the same."""
    chance = np.random.default_rng(0)
    room = RoomMap(np.zeros((6, 360, 640, 3), np.uint8), np.zeros((6, 180, 320)), np.stack([camera(0, -1.5, 1.0, 0)] * 6))
    room._features = [None] * 6
    turned = [cv2.Rodrigues(chance.normal(0, np.radians(1.0), 3))[0] for _ in range(6)]
    beside = chance.normal(0, 0.015, (6, 3))
    off = []
    for _ in range(40):
        here, pairs = camera(*chance.uniform(-0.05, 0.05, 3) + (0, -1.5, 1.0), chance.uniform(-3, 3)), []
        for turn, shift in zip(turned, beside):
            pixels = chance.uniform((0, 0), (640, 360), (300, 2))
            true = room_map.world_landmarks(pixels, 1.5 + chance.uniform(-0.1, 0.1, 300), here)
            pixels[:100] = chance.uniform((0, 0), (640, 360), (100, 2))  # chance pairs
            pairs.append(((true - (0, 0, 1)) @ turn.T + (0, 0, 1) + shift + chance.normal(0, 0.01, true.shape), pixels))
        monkeypatch.setattr(room, "describe", lambda bgr: (None, None))
        monkeypatch.setattr(room, "_match_pairs", lambda *_, pairs=pairs: pairs)
        off.append(room.find(None).matrix[:3, 3] - here[:3, 3])
    assert np.linalg.norm(off - np.median(off, axis=0), axis=1).max() < 0.10  # 0.19 from the pairs within 6 px alone


def test_calibrate_depth_removes_monocular_scale_error_using_pnp_inliers(divided) -> None:
    here = camera(0.4, -2.2, 1.0, -12, 12)
    small = room_map._K * [[0.5], [0.5], [1.0]]
    pic = see(here, [FLOOR, BOARD_WALL, DIVIDER])[0]
    true_depth = see(here, [FLOOR, BOARD_WALL, DIVIDER], small, None, (320, 180))[1]
    found = divided.find(pic)
    assert found is not None and found.inlier_pixels is not None and found.inlier_depths is not None
    # Simulate MoGe-2 reading 1.30x too far on this frame (like View 6's 1.29x).
    wrong_depth = (true_depth * 1.30).astype(np.float32)
    cal_depth, scale = calibrate_depth(found, wrong_depth)
    assert scale is not None and scale == pytest.approx(1.0 / 1.30, rel=0.05)
    valid = true_depth > 0.3
    assert float(np.median(np.abs(cal_depth[valid] - true_depth[valid]))) < 0.04


def test_drone_height_slice_clearance_distinguishes_low_furniture_from_high_cruise() -> None:
    # Low bench at y = -1.2 rising only from z = 0.0 to z = 0.50 m.
    low_bench = (_pattern(4), (-0.6, -1.2, 0.50), (1, 0, 0), (0, 0, -1), (1.2, 0.50))
    places = [
        camera(x, -2.6, 1.0, h, dip)
        for x in (-0.8, 0.0, 0.8)
        for h in (-25, 0, 25)
        for dip in (10, 28)
    ]
    room = mapped([FLOOR, BOARD_WALL, low_bench], places)
    low_clr, _ = room.clearance_and_push(np.array([0.0, -1.55, 0.45]))
    high_clr, _ = room.clearance_and_push(np.array([0.0, -1.55, 1.15]))
    assert low_clr < 0.45  # bench is right in front at z=0.45 m
    assert high_clr > 0.85  # flying at z=1.15 m clears the 0.50 m bench cleanly


def test_append_view_grows_xfeat_landmarks_and_renders_unseen_area_live() -> None:
    things = [FLOOR, BOARD_WALL, DIVIDER]
    small = room_map._K * [[0.5], [0.5], [1.0]]
    base_places = [
        camera(x, -2.9, 1.0, h, dip)
        for x in (-1.5, 0, 1.5)
        for h in range(-40, 41, 20)
        for dip in (0, 20)
    ]
    room = mapped(things, base_places)
    room.space()
    room.find(room.pictures[0])  # initialize XFeat feature bank
    before_feats = len(room._features)

    # Append 2 live Memor views looking behind the divider (previously unrendered space).
    new_places = [camera(-1.3, -0.7, 1.0, 95, 12), camera(-1.3, -0.5, 1.0, 110, 12)]
    for pl in new_places:
        pic = see(pl, things)[0]
        dep = see(pl, things, small, None, (320, 180))[1]
        room.append_views([(pic, dep, pl)])
    assert len(room._features) == before_feats + 2

    # Fast XFeat PnP now immediately localizes a new query pose looking into the newly rendered area.
    query = camera(-1.25, -0.60, 1.02, 102, 12)
    found = room.find(see(query, things)[0])
    assert found is not None
    assert np.linalg.norm(found.matrix[:3, 3] - query[:3, 3]) < 0.12

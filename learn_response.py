"""How the drone reacts to each stick, from a recorded flight in front of the board.

    python learn_response.py runs/hover/<flight> [more recordings]

Fits acceleration = gain * stick(t - delay) - speed / fade + steady drift, for each stick on its own.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

STEP = 0.02
WINDOW_S = 5.0
FADES = (0.2, 0.35, 0.6, 1.0, 1.7, 3.0, 6.0)
DELAYS = np.arange(0.0, 0.81, 0.1)


def read_log(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Sticks (time, roll, pitch, throttle, yaw) and board sightings (time, distance, right, below, turn)."""
    lines = path.read_text().splitlines()
    start = float(lines[0].partition(",")[0]) if lines else 0.0
    rows: dict[str, list[list[float]]] = {"sticks": [[start] + [0.0] * 4], "board": []}  # logs changes, from neutral
    climbing_until = 0.0  # the drone's own climb is not a reaction to a stick
    for line in lines:
        stamp, _, event = line.partition(",")
        name, *values = event.split()
        if event == "key 116":  # T
            climbing_until = float(stamp) + 4.5
        if name in rows and len(values) == 4 and not (name == "board" and float(stamp) < climbing_until):
            rows[name].append([float(stamp), *map(float, values)])
    return tuple(np.array(rows[name]).reshape(-1, 5) for name in ("sticks", "board"))


def _moved(stick: np.ndarray, fade: float) -> np.ndarray:
    """Position over time for gain 1, starting at rest."""
    speed = np.zeros(len(stick))
    for i in range(1, len(stick)):
        speed[i] = speed[i - 1] + STEP * (stick[i - 1] - speed[i - 1] / fade)
    return np.concatenate([[0.0], np.cumsum(speed[:-1]) * STEP])


def fit(
    sticks: np.ndarray,
    times: np.ndarray,
    places: np.ndarray,
    columns: tuple[int, ...],
    reach: np.ndarray | None = None,
    beside: list[np.ndarray] | tuple = (),
) -> list[dict | None]:
    """Reaction of `places` to each of the stick columns, which may both move it but fade differently.

    With `reach` (m), places are angles and the first column is a sideways flight seen from that distance.
    `beside` are other things that may shift the places directly.
    """
    windows = []
    for part in np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > 1.0) + 1):
        for start in np.arange(times[part[0]], times[part[-1]], WINDOW_S):
            rows = part[(times[part] >= start) & (times[part] < start + WINDOW_S)]
            if len(rows) < 25 or np.ptp(times[rows]) < 2.5:
                continue
            grid = np.arange(start - 1.0, start + WINDOW_S + STEP, STEP)
            held = sticks[np.clip(np.searchsorted(sticks[:, 0], grid, side="right") - 1, 0, None)]
            if any(np.ptp(held[:, c]) >= 0.1 for c in columns):
                if reach is not None:
                    held = held.copy()
                    held[:, columns[0]] /= np.median(reach[rows])
                windows.append((times[rows], places[rows], grid, held, [other[rows] for other in beside]))
    moving = [int(sum(np.ptp(held[:, c]) >= 0.05 for *_, held, _ in windows)) for c in columns]
    if max(moving) < 2:
        return [None] * len(columns)

    # per window and per option: what least squares needs, so leaving windows out costs nothing
    options = list(itertools.product(DELAYS, *[FADES] * len(columns)))
    sums = np.zeros((len(options), len(windows), len(columns) + 1, len(columns) + 1))
    for w, (t, z, g, held, extra) in enumerate(windows):
        # each window starts from its own place and speed and has its own steady drift, so other forces stay out
        free = [np.ones(len(t)), t - t[0], *extra]
        drift = {fade: np.interp(t, g, _moved(np.ones(len(g)), fade)) for fade in FADES}
        paths = {(c, fade): _moved(held[:, c], fade) for c in columns for fade in FADES}
        for o, (delay, *fades) in enumerate(options):
            driven = [np.interp(t - delay, g, paths[c, fade]) for c, fade in zip(columns, fades)]
            table = np.column_stack([*driven, z])
            basis, _ = np.linalg.qr(np.column_stack([*free, drift[fades[0]]]))
            table = table - basis @ (basis.T @ table)
            sums[o, w] = table.T @ table

    def solve(keep) -> tuple[np.ndarray, tuple]:
        total = sums[:, keep].sum(axis=1)
        ridge = 1e-9 * np.eye(len(columns))
        gains = np.linalg.solve(total[:, :-1, :-1] + ridge, total[:, :-1, -1:])[..., 0]
        left = total[:, -1, -1] - np.einsum("ij,ij->i", gains, total[:, :-1, -1])
        return gains[np.argmin(left)], options[int(np.argmin(left))]

    everything = np.arange(len(windows))
    gains, (delay, *_) = solve(everything)
    # leave out one window at a time: neighbouring pictures are too alike for the textbook error
    each = np.array([solve(everything[everything != i])[0] for i in everything])
    errors = np.sqrt((len(each) - 1) / len(each) * np.sum((each - each.mean(axis=0)) ** 2, axis=0))
    errors = np.hypot(errors, 0.1 * np.abs(gains))  # the coarse steps of FADES and DELAYS
    return [
        None
        if count < 2
        else {
            "gain": round(float(gain), 4),
            "gain_error": round(float(error), 4),
            "delay_s": round(float(delay), 2),
            "windows": count,
            # 95 % limits for so few stretches (Student's t)
            "trust": bool(abs(gain) > {2: 12.7, 3: 4.3, 4: 3.2}.get(count, 3.0) * error),
        }
        for gain, error, count in zip(gains, errors, moving)
    ]


def learn(sticks: np.ndarray, board: np.ndarray) -> dict:
    if len(sticks) < 2 or len(board) == 0:
        return dict.fromkeys(("forward", "right", "up", "turn"))
    times, distance, right, below, _ = board.T
    # the camera dips when the drone flies forward, which looks like a climb; how much and how late is fitted too
    held = [np.maximum(np.searchsorted(sticks[:, 0], times - late, side="right") - 1, 0) for late in (0.2, 0.3)]
    dips = [distance * sticks[rows, 2] for rows in held]
    # Turning is read from the board's shift in the picture, about ten times finer than the measured angle.
    # Flying sideways shifts it too, so both are fitted together.
    shift = -np.arctan2(right, distance)
    sideways, turn = fit(sticks, times, shift, columns=(1, 4), reach=distance)
    if turn is not None:
        for key in ("gain", "gain_error"):
            turn[key] = round(float(np.degrees(turn[key])), 2)
    return {
        "forward": fit(sticks, times, -distance, columns=(2,))[0],
        "right": sideways,
        "up": fit(sticks, times, below, columns=(3,), beside=dips)[0],
        "turn": turn,
    }


def main(*folders: str) -> dict:
    """Fits all recordings together and writes the result into the last one."""
    logs = sorted((read_log(Path(folder) / "log.csv") for folder in folders), key=lambda log: log[0][0, 0])
    result = learn(*(np.concatenate(parts) for parts in zip(*logs)))
    (Path(folders[-1]) / "response.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, r in result.items():
        unit = "deg" if name == "turn" else "m"
        if r is None:
            print(f"{name:8s} not enough stick movement with the board in view")
            continue
        note = "" if r["trust"] else "   NOT RELIABLE yet, the next flight adds more pushes"
        print(
            f"{name:8s} full stick: {r['gain']:.1f} +-{r['gain_error']:.1f} {unit}/s2, "
            f"reacts after {r['delay_s']:.2f} s ({r['windows']} stretches){note}"
        )
    return result


if __name__ == "__main__":
    main(*sys.argv[1:])

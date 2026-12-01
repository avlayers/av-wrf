"""Limit the steepest neighbouring-cell steps of model terrain."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

type ArrF64 = npt.NDArray[np.float64]

_MAX_ITERATIONS = 2000
_TOLERANCE_M = 0.5
_STALL_M = 0.01
# Limits on a land cell as shares of the step limit. Along a line through the cell, the
# second difference (both neighbours minus twice the cell) may not exceed VALLEY_FRACTION
# at a valley floor or CREST_FRACTION at a crest; diagonal lines are longer and get twice
# that. PIT_FRACTION caps how far a cell sits below the mean of its four neighbours.
VALLEY_FRACTION = 2.0 / 3.0
CREST_FRACTION = 1.0
PIT_FRACTION = 2.0 / 9.0
_LINES = ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 2.0), (1, -1, 2.0))


def max_neighbour_step_m(hgt_m: ArrF64) -> float:
    """Return the largest height difference between cells sharing an edge."""
    return max(float(np.abs(np.diff(hgt_m, axis=axis)).max()) for axis in (0, 1))


def slope_step_m(dx_m: float, max_slope_deg: float) -> float:
    """Return the neighbouring-cell height step that one grid length makes at a slope."""
    if not 5.0 <= max_slope_deg <= 45.0:
        raise ValueError("terrain_max_slope_deg must be between 5 and 45")
    return dx_m * math.tan(math.radians(max_slope_deg))


def _excess(hgt_m: ArrF64, land: npt.NDArray[np.bool_], axis: int, limit_m: float) -> ArrF64:
    """Return each cell's height change from the over-steep pairs along one axis."""
    low = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
    high = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
    step = hgt_m[high] - hgt_m[low]
    over = np.sign(step) * np.maximum(np.abs(step) - limit_m, 0.0)
    # Two land cells meet halfway. Beside water only the land cell moves.
    both = land[low] & land[high]
    change = np.zeros_like(hgt_m)
    change[low] += over * np.where(both, 0.5, land[low].astype(np.float64))
    change[high] -= over * np.where(both, 0.5, land[high].astype(np.float64))
    return change


def _line_breaches(hgt_m: ArrF64, limit_m: float) -> list[tuple[ArrF64, ArrF64]]:
    """Return, per line through each interior cell, the valley and crest breach in metres."""
    rows, cols = hgt_m.shape
    centre = hgt_m[1:-1, 1:-1]
    found = []
    for dy, dx, scale in _LINES:
        ahead = hgt_m[1 + dy : rows - 1 + dy, 1 + dx : cols - 1 + dx]
        behind = hgt_m[1 - dy : rows - 1 - dy, 1 - dx : cols - 1 - dx]
        second = ahead + behind - 2.0 * centre
        valley = np.maximum(second - scale * limit_m * VALLEY_FRACTION, 0.0)
        found.append((valley, np.maximum(-second - scale * limit_m * CREST_FRACTION, 0.0)))
    return found


def _pit_breach(hgt_m: ArrF64, limit_m: float) -> ArrF64:
    """Return how far each interior cell sits below the pit-depth limit."""
    mean = (hgt_m[:-2, 1:-1] + hgt_m[2:, 1:-1] + hgt_m[1:-1, :-2] + hgt_m[1:-1, 2:]) / 4.0
    return np.asarray(np.maximum(mean - hgt_m[1:-1, 1:-1] - limit_m * PIT_FRACTION, 0.0))


def _shape(hgt_m: ArrF64, land: npt.NDArray[np.bool_], limit_m: float) -> ArrF64:
    """Return each interior land cell's height change from sharp floors, crests and pits."""
    total = 0.5 * _pit_breach(hgt_m, limit_m)
    # A cell lies on four lines, so an eighth of each second-difference breach is safe.
    for valley, crest in _line_breaches(hgt_m, limit_m):
        total += 0.0625 * (valley - crest)
    change = np.zeros_like(hgt_m)
    change[1:-1, 1:-1] = np.where(land[1:-1, 1:-1], total, 0.0)
    return change


def _inland(land: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Return the land cells with no water among their eight neighbours."""
    padded = np.pad(land, 1, constant_values=True)
    rows, cols = land.shape
    out = land.copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out &= padded[dy : dy + rows, dx : dx + cols]
    return out


def terrain_excess_m(
    hgt_m: ArrF64, land: npt.NDArray[np.bool_], limit_m: float, *, inland_only: bool = False
) -> float:
    """Return the largest breach, in metres, of a step, curvature or pit limit at a land cell.

    A step counts when either cell is land. With `inland_only`, only land cells with no
    water among their eight neighbours count, and a step counts when both cells are such.
    """
    cells = _inland(land) if inland_only else land
    worst = 0.0
    for axis in (0, 1):
        step = np.abs(np.diff(hgt_m, axis=axis)) - limit_m
        low = cells[:-1, :] if axis == 0 else cells[:, :-1]
        high = cells[1:, :] if axis == 0 else cells[:, 1:]
        counted = (low & high) if inland_only else (low | high)
        worst = max(worst, float(np.where(counted, step, 0.0).max()))
    inner = cells[1:-1, 1:-1]
    breaches = [_pit_breach(hgt_m, limit_m)]
    for valley, crest in _line_breaches(hgt_m, limit_m):
        breaches += [valley, crest]
    return max(worst, *(float(np.where(inner, breach, 0.0).max()) for breach in breaches))


def limit_terrain_step(
    hgt_m: ArrF64, land: npt.NDArray[np.bool_], limit_m: float
) -> tuple[ArrF64, int]:
    """Move land cells toward the step, curvature and pit limits; water cells never move.

    A step is the difference between two cells sharing an edge and may not exceed `limit_m`.
    The curvature and pit limits are the module constants. Land beside fixed water, and a
    saddle that is a floor one way and a crest the other, can be left past a limit;
    `terrain_excess_m` reports by how much. Returns the new terrain and
    the number of cells changed.
    """
    if hgt_m.shape != land.shape or hgt_m.ndim != 2 or min(hgt_m.shape) < 3 or limit_m <= 0.0:
        raise ValueError("terrain and land mask must be matching 2D grids with a positive limit")
    if not bool(np.all(np.isfinite(hgt_m))):
        raise ValueError("terrain height must be finite")
    out = hgt_m.astype(np.float64, copy=True)
    for _ in range(_MAX_ITERATIONS):
        if terrain_excess_m(out, land, limit_m) <= _TOLERANCE_M:
            break
        # A cell can sit in four pairs, so a quarter of the summed correction never overshoots.
        move = 0.25 * (_excess(out, land, 0, limit_m) + _excess(out, land, 1, limit_m))
        move += _shape(out + move, land, limit_m)
        out += move
        # Land pinned beside fixed water stops improving; the caller judges what is left.
        if float(np.abs(move).max()) < _STALL_M:
            break
    if not np.array_equal(out[~land], hgt_m[~land]):
        raise ValueError("Terrain slope limit moved a water cell")
    return out, int(np.count_nonzero(np.abs(out - hgt_m) > _TOLERANCE_M))


__all__ = [
    "CREST_FRACTION",
    "PIT_FRACTION",
    "VALLEY_FRACTION",
    "limit_terrain_step",
    "max_neighbour_step_m",
    "slope_step_m",
    "terrain_excess_m",
]

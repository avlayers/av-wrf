"""Limit the steepest neighbouring-cell steps of model terrain."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

type ArrF64 = npt.NDArray[np.float64]

_MAX_ITERATIONS = 2000
_TOLERANCE_M = 0.5
_STALL_M = 0.01
# A cell may stand above or below its four-neighbour mean by this share of the step limit.
BUMP_FRACTION = 1.0 / 3.0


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


def _bump(hgt_m: ArrF64, land: npt.NDArray[np.bool_], cap_m: float) -> ArrF64:
    """Return each interior land cell's height change toward its four-neighbour mean."""
    mean = (hgt_m[:-2, 1:-1] + hgt_m[2:, 1:-1] + hgt_m[1:-1, :-2] + hgt_m[1:-1, 2:]) / 4.0
    bump = hgt_m[1:-1, 1:-1] - mean
    over = np.sign(bump) * np.maximum(np.abs(bump) - cap_m, 0.0)
    change = np.zeros_like(hgt_m)
    change[1:-1, 1:-1] = np.where(land[1:-1, 1:-1], -over, 0.0)
    return change


def terrain_excess_m(hgt_m: ArrF64, land: npt.NDArray[np.bool_], limit_m: float) -> float:
    """Return how far the worst land cell still is from the step and bump limits."""
    steps = np.abs(_excess(hgt_m, land, 0, limit_m)) + np.abs(_excess(hgt_m, land, 1, limit_m))
    return float(max(steps.max(), np.abs(_bump(hgt_m, land, limit_m * BUMP_FRACTION)).max()))


def limit_terrain_step(
    hgt_m: ArrF64, land: npt.NDArray[np.bool_], limit_m: float
) -> tuple[ArrF64, int]:
    """Move over-steep land cells until every step and bump is within its limit.

    A step is the difference between two cells sharing an edge and may not exceed `limit_m`.
    A bump is a cell's height above or below the mean of its four neighbours and may not
    exceed `limit_m * BUMP_FRACTION`. Water cells never move. Returns the new terrain and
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
        move += 0.5 * _bump(out + move, land, limit_m * BUMP_FRACTION)
        out += move
        # A land cell pinned between fixed water levels cannot improve; leave it as it is.
        if float(np.abs(move).max()) < _STALL_M:
            break
    else:
        raise ValueError(f"Terrain slope limit {limit_m:.1f} m did not converge")
    if not np.array_equal(out[~land], hgt_m[~land]):
        raise ValueError("Terrain slope limit moved a water cell")
    return out, int(np.count_nonzero(np.abs(out - hgt_m) > _TOLERANCE_M))


__all__ = [
    "BUMP_FRACTION",
    "limit_terrain_step",
    "max_neighbour_step_m",
    "slope_step_m",
    "terrain_excess_m",
]

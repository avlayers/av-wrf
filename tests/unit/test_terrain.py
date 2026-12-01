"""Terrain slope limiter: step, curvature and pit limits, fixed water, convergence."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from av_wrf.core import (  # noqa: E402
    limit_terrain_step,
    max_neighbour_step_m,
    slope_step_m,
    terrain_excess_m,
)

_LIMIT = 700.0


class TestTerrain(unittest.TestCase):
    def test_slope_step_follows_grid_spacing(self) -> None:
        self.assertAlmostEqual(slope_step_m(1500.0, 24.0), 667.8, delta=0.1)
        self.assertAlmostEqual(slope_step_m(4500.0, 24.0), 2003.5, delta=0.1)
        for degrees in (4.0, 46.0):
            with self.subTest(degrees=degrees), self.assertRaises(ValueError):
                slope_step_m(1500.0, degrees)

    def test_single_peak_is_lowered_and_neighbours_raised(self) -> None:
        hgt = np.zeros((7, 7))
        hgt[3, 3] = 2000.0
        out, changed = limit_terrain_step(hgt, np.ones(hgt.shape, dtype=np.bool_), _LIMIT)
        self.assertLessEqual(max_neighbour_step_m(out), _LIMIT + 0.5)
        self.assertLessEqual(terrain_excess_m(out, np.ones(hgt.shape, dtype=np.bool_), _LIMIT), 0.5)
        # Along each axis a crest stands at most half the step limit above its neighbours.
        self.assertLessEqual(2.0 * out[3, 3] - out[3, 2] - out[3, 4], _LIMIT + 1.0)
        self.assertLessEqual(2.0 * out[3, 3] - out[2, 3] - out[4, 3], _LIMIT + 1.0)
        self.assertGreater(out[2, 3], 0.0)
        self.assertGreaterEqual(changed, 5)
        self.assertGreaterEqual(float(out.min()), 0.0)

    def test_water_never_moves_and_land_beside_it_takes_the_whole_step(self) -> None:
        hgt = np.zeros((5, 5))
        hgt[2, 2] = 2000.0
        land = np.ones(hgt.shape, dtype=np.bool_)
        for y, x in ((1, 2), (3, 2), (2, 1), (2, 3)):
            land[y, x] = False
        out, _ = limit_terrain_step(hgt, land, _LIMIT)
        np.testing.assert_array_equal(out[~land], 0.0)
        self.assertLessEqual(out[2, 2], _LIMIT / 2.0 + 0.5)

    def test_narrow_valley_floor_is_raised_and_the_ridges_stay(self) -> None:
        # Every step is under the limit; only the one-cell floor is too sharp.
        row = np.array([2000.0, 2000.0, 1700.0, 1400.0, 1700.0, 2000.0, 2000.0])
        hgt = np.tile(row, (6, 1))
        land = np.ones(hgt.shape, dtype=np.bool_)
        out, changed = limit_terrain_step(hgt, land, 600.0)
        # The outermost rows and columns get the step limit only.
        floor_curve = out[1:-1, 2] + out[1:-1, 4] - 2.0 * out[1:-1, 3]
        self.assertLessEqual(float(floor_curve.max()), 400.0 + 1.0)
        self.assertGreater(float(out[1:-1, 3].min()), 1400.0 + 50.0)
        np.testing.assert_array_equal(out[:, (0, 6)], hgt[:, (0, 6)])
        self.assertGreater(changed, 0)
        self.assertLessEqual(terrain_excess_m(out, land, 600.0), 0.5)

    def test_diagonal_valley_and_shallow_pit_are_raised(self) -> None:
        # A one-cell floor running corner to corner: axis lines see little, diagonals do.
        y, x = np.indices((9, 9))
        hgt = 2500.0 - 600.0 * np.maximum(2 - np.abs(y - x), 0).astype(np.float64)
        land = np.ones(hgt.shape, dtype=np.bool_)
        self.assertLessEqual(max_neighbour_step_m(hgt), 600.0)
        out, changed = limit_terrain_step(hgt, land, 600.0)
        cross = out[3, 5] + out[5, 3] - 2.0 * out[4, 4]
        self.assertLessEqual(cross, 2.0 * 400.0 + 1.0)
        self.assertGreater(out[4, 4], hgt[4, 4] + 50.0)
        self.assertGreater(changed, 0)
        pit = np.full((5, 5), 1000.0)
        pit[2, 2] = 800.0
        out, _ = limit_terrain_step(pit, np.ones(pit.shape, dtype=np.bool_), 600.0)
        mean = (out[1, 2] + out[3, 2] + out[2, 1] + out[2, 3]) / 4.0
        self.assertLessEqual(mean - out[2, 2], 600.0 * 2.0 / 9.0 + 0.5)
        self.assertGreater(out[2, 2], 800.0)

    def test_terrain_within_limits_is_returned_unchanged(self) -> None:
        hgt = np.add.outer(np.arange(6.0), np.arange(8.0)) * 100.0
        out, changed = limit_terrain_step(hgt, np.ones(hgt.shape, dtype=np.bool_), _LIMIT)
        np.testing.assert_array_equal(out, hgt)
        self.assertEqual(changed, 0)

    def test_steps_between_water_cells_and_pinned_land_do_not_fail(self) -> None:
        water = np.zeros((4, 4))
        water[:, 2:] = 1000.0
        out, changed = limit_terrain_step(water, np.zeros(water.shape, dtype=np.bool_), _LIMIT)
        np.testing.assert_array_equal(out, water)
        self.assertEqual(changed, 0)
        pinned = np.tile(np.array([0.0, 800.0, 1600.0]), (3, 1))
        land = np.zeros(pinned.shape, dtype=np.bool_)
        land[:, 1] = True
        out, _ = limit_terrain_step(pinned, land, _LIMIT)
        np.testing.assert_array_equal(out[~land], pinned[~land])
        # The pinned steps are reported as they are, but not as land away from water.
        self.assertAlmostEqual(terrain_excess_m(out, land, _LIMIT), 100.0, delta=1.0)
        self.assertEqual(terrain_excess_m(out, land, _LIMIT, inland_only=True), 0.0)

    def test_coast_cell_under_a_high_neighbour_settles_within_the_limits(self) -> None:
        hgt = np.array([[600.0, 0.0, 0.0], [300.0, 0.0, 0.0], [2000.0, 0.0, 0.0]])
        land = np.array([[True, False, False], [True, False, False], [True, True, False]])
        out, _ = limit_terrain_step(hgt, land, _LIMIT)
        self.assertLessEqual(terrain_excess_m(out, land, _LIMIT), 0.5)
        np.testing.assert_array_equal(out[~land], 0.0)

    def test_rough_terrain_with_water_converges_without_new_extremes(self) -> None:
        rng = np.random.default_rng(1)
        hgt = rng.uniform(0.0, 3000.0, (40, 50))
        land = rng.uniform(size=hgt.shape) > 0.2
        hgt[~land] = 0.0
        out, changed = limit_terrain_step(hgt, land, _LIMIT)
        self.assertGreater(changed, 0)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 3000.0)
        self.assertLess(terrain_excess_m(out, land, _LIMIT), terrain_excess_m(hgt, land, _LIMIT))
        np.testing.assert_array_equal(out[~land], 0.0)
        all_land = np.ones(hgt.shape, dtype=np.bool_)
        dry = rng.uniform(0.0, 3000.0, hgt.shape)
        out, _ = limit_terrain_step(dry, all_land, _LIMIT)
        # White noise leaves saddles, a floor one way and a crest the other, a little past.
        self.assertLessEqual(terrain_excess_m(out, all_land, _LIMIT), 0.05 * _LIMIT)

    def test_bad_inputs_are_rejected(self) -> None:
        hgt, land = np.zeros((4, 4)), np.ones((4, 4), dtype=np.bool_)
        bad_height = hgt.copy()
        bad_height[1, 1] = np.nan
        cases = (
            (hgt, land[:3], _LIMIT),
            (hgt[0], land[0], _LIMIT),
            (hgt[:2], land[:2], _LIMIT),
            (hgt, land, 0.0),
            (bad_height, land, _LIMIT),
        )
        for height, mask, limit in cases:
            with self.subTest(shape=height.shape, limit=limit), self.assertRaises(ValueError):
                limit_terrain_step(height, mask, limit)


if __name__ == "__main__":
    unittest.main()

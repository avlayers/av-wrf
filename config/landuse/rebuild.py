# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.1", "pyproj>=3.7", "shapely>=2.1"]
# ///
"""Offline rebuild of the NZ Alps MODIS tiles.

Run with uv run rebuild.py fort.71 LINZ_DIR MODIS_DIR OUTPUT.json.
See README.md for the WPS membership trace and source layers.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyproj
import shapely as s

TILES = ("40801-42000.04801-06000", "42001-43200.04801-06000")
LAYERS = ("lakes-50293", "ponds-50310", "river_polygons-50328")
LCC = "+proj=lcc +lat_1=-46 +lat_2=-42.5 +lon_0=169.18 +lat_0=-44.35 +R=6370000 +units=m"
NY, NX, STEP = 222, 285, 1500
OCEAN, LAKE = 17, 21


def water_fraction(linz):
    """Measure LINZ Topo50 water polygons on the WRF spherical Lambert grid."""
    project = pyproj.Transformer.from_crs("EPSG:4326", LCC, always_xy=True).transform
    y, x = np.indices((NY, NX)).reshape(2, -1)
    x, y = (x - NX / 2) * STEP, (y - NY / 2) * STEP
    grid = s.box(x, y, x + STEP, y + STEP)
    tree = s.STRtree(grid)
    wet = np.zeros(len(grid))
    for name in LAYERS:
        features = json.loads((linz / f"{name}.geojson").read_bytes())["features"]
        shapes = np.array([s.geometry.shape(f["geometry"]) for f in features])
        polygons = s.transform(shapes, project, interleaved=False)
        bad = ~s.is_valid(polygons)
        polygons[bad] = s.make_valid(polygons[bad])
        p, g = tree.query(polygons, predicate="intersects")
        area = s.area(s.intersection(polygons[p], grid[g]))
        wet += np.bincount(g, weights=area, minlength=len(grid)) / STEP**2
    return wet.reshape(NY, NX)


def adjust_parent(target, size, wet):
    """Match the 4.5 km majority with minimum added squared error, preserving child votes."""
    goal = wet.mean() >= 0.5
    direction = 1 if goal else -1
    while (2 * target.sum() >= size.sum()) != goal:
        proposed = target + direction
        valid = (proposed >= 0) & (proposed <= size) & ((2 * proposed >= size) == (wet >= 0.5))
        if not valid.any():
            raise ValueError("Incompatible parent and child majorities")
        cost = direction * (target + 0.5 * direction - size * wet)
        target.flat[np.where(valid, cost, np.inf).argmin()] += direction


def lake_targets(size, ocean, lake, wet):
    """Protect marine donors and one cell around the ocean. Keep matching counts when possible."""
    sea = (2 * (ocean + lake) >= size) & (ocean >= lake)
    nearby = np.lib.stride_tricks.sliding_window_view(np.pad(sea, 1), (3, 3))
    eligible = (ocean == 0) & ~nearby.any(axis=(2, 3))
    changed = eligible & ((2 * lake >= size) != (wet >= 0.5))
    n = np.rint(wet * size).astype(int)
    half = (size + 1) // 2
    corrected = np.where(wet >= 0.5, np.maximum(n, half), np.minimum(n, half - 1))
    target = np.where(changed, corrected, lake)
    for y in range(0, NY, 3):
        for x in range(0, NX, 3):
            block = np.s_[y : y + 3, x : x + 3]
            if eligible[block].all():
                adjust_parent(target[block], size[block], wet[block])
    return target


def land_class(stock, y, x):
    """Use the most frequent stock land class in the smallest surrounding square."""
    for r in range(1, 100):
        patch = stock[y - r : y + r + 1, x - r : x + r + 1]
        land = patch[patch < OCEAN]
        if land.size:
            return np.bincount(land).argmax()
    raise ValueError(f"No land near pixel {x},{y}")


def write_patch(modis, result, output):
    """Emit sorted zero-based byte edits with exact source and index digests."""

    def pin(name):
        return hashlib.sha256((modis / name).read_bytes()).hexdigest()

    lines = ["{", f'  "index_sha256": "{pin("index")}",', '  "tiles": {']
    for name, tile in zip(TILES, np.hsplit(result, 2), strict=True):
        lines.extend([f'    "{name}": {{', f'      "sha256": "{pin(name)}",', '      "edits": ['])
        data = tile.ravel()
        ids = np.flatnonzero(data != np.fromfile(modis / name, "u1"))
        lines.append(
            ",\n".join(
                "        " + ", ".join(f"[{i}, {data[i]}]" for i in ids[k : k + 5])
                for k in range(0, len(ids), 5)
            )
        )
        lines.extend(["      ]", "    },"])
    lines[-1] = "    }"
    output.write_text("\n".join([*lines, "  }", "}", ""]), encoding="utf-8")
    print(hashlib.sha256(output.read_bytes()).hexdigest())


def rebuild(mapping, linz, modis, output):
    stock = np.hstack([np.fromfile(modis / name, "u1").reshape(1200, 1200) for name in TILES])
    # Fortran indices include halo points. Restrict to native mass cells, then
    # translate global MODIS coordinates into the two adjacent 1200-pixel tiles.
    w, x, y, i, j, c = np.loadtxt(mapping, dtype="i4").T
    k = (w == NX + 3) & (i > 0) & (i <= NX) & (j > 0) & (j <= NY)
    x, y, i, j, c = x[k] - 40801, y[k] - 4801, i[k] - 1, j[k] - 1, c[k]
    if not np.array_equal(c, stock[y, x]):
        raise ValueError("Membership and stock MODIS categories disagree")
    cell = j * NX + i

    def count(mask):
        return np.bincount(cell[mask], minlength=NX * NY).reshape(NY, NX)

    size, ocean, lake = count(slice(None)), count(c == OCEAN), count(c == LAKE)
    if size.min() == 0:
        raise ValueError("Incomplete d02 membership")
    target = lake_targets(size, ocean, lake, water_fraction(linz))
    # Stable row-major source order within each cell determines ties.
    indices = np.lexsort((x, y, cell))
    groups = np.split(indices, np.cumsum(size)[:-1])
    result = stock.copy()
    for k in np.flatnonzero(target != lake):
        group = groups[k]
        n, current = target.flat[k], lake.flat[k]
        if n < current:
            for a in group[c[group] == LAKE][n:]:
                result[y[a], x[a]] = land_class(stock, y[a], x[a])
        else:
            add = group[c[group] != LAKE][: n - current]
            result[y[add], x[add]] = LAKE
    write_patch(modis, result, output)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    rebuild(*map(Path, sys.argv[1:]))

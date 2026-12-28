"""Apply a domain's pinned MODIS lake corrections before WPS masks other fields."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from av_wrf.contracts import DomainProfile

_MODIS = "modis_landuse_20class_30s_with_lakes"


def _read_pinned(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path}: land-use SHA-256 mismatch")
    return data


def read_landuse_patch(config_root: Path, domain: DomainProfile) -> bytes:
    """Verify the profile's patch at config admission and again before native execution."""
    if domain.landuse_source != "default":
        raise ValueError("Land-use patches require the default MODIS source")
    path = config_root / "landuse" / f"{domain.profile_id}.json"
    return _read_pinned(path, domain.landuse_patch_sha256)


def _apply_edits(data: bytes, edits: list[list[int]]) -> bytearray:
    # UCAR's one-byte MODIFIED_IGBP_MODIS_NOAH index reserves 17 for ocean and 21 for
    # inland water. Only lake <-> land transitions are valid, once per source pixel.
    result = bytearray(data)
    previous = -1
    for offset, category in edits:
        if not previous < offset < len(data):
            raise ValueError(f"Invalid or repeated land-use offset {offset}")
        old = data[offset]
        if not ((old == 21 and 1 <= category <= 16) or (1 <= old <= 16 and category == 21)):
            raise ValueError(f"Invalid land-use transition {old} -> {category} at {offset}")
        result[offset] = category
        previous = offset
    return result


@contextmanager
def geogrid_domain(config_root: Path, domain: DomainProfile) -> Iterator[DomainProfile]:
    """Expose private corrected tiles to both nests, leaving the shared mount read-only."""
    if not domain.landuse_patch_sha256:
        yield domain
        return
    patch = json.loads(read_landuse_patch(config_root, domain))
    source = Path(domain.geog_data_path).resolve()
    _read_pinned(source / _MODIS / "index", patch["index_sha256"])
    # geogrid derives LANDMASK from LANDUSEF before interpolating masked fields.
    # https://github.com/wrf-model/WPS/blob/v4.7.0/geogrid/src/process_tile_module.F#L569
    with TemporaryDirectory(prefix="geog-") as tmp:
        root = Path(tmp)
        (root / _MODIS).mkdir()
        for entry in source.iterdir():
            if entry.name != _MODIS:
                (root / entry.name).symlink_to(entry)
        tiles = patch["tiles"]
        for tile in (source / _MODIS).iterdir():
            dest = root / _MODIS / tile.name
            if tile.name in tiles:
                spec = tiles.pop(tile.name)
                data = _read_pinned(tile, spec["sha256"])
                dest.write_bytes(_apply_edits(data, spec["edits"]))
            else:
                dest.symlink_to(tile)
        if tiles:
            raise FileNotFoundError(f"Missing MODIS tiles: {sorted(tiles)}")
        yield replace(domain, geog_data_path=str(root))


__all__ = ["geogrid_domain", "read_landuse_patch"]

"""Geogrid sees private, pinned MODIS tiles only on opted-in domains."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from av_wrf.contracts import DomainProfile
from av_wrf.runner.geog import verify_geog_sources
from av_wrf.runner.landuse import geogrid_domain
from tests.integration.test_netcdf_boundary import _small_domain_and_science

_MODIS = "modis_landuse_20class_30s_with_lakes"
_TILE = "00001-00004.00001-00001"
_ORIGINAL = bytes([21, 17, 7, 21])


def _domain(root: Path, edits: list[list[int]]) -> DomainProfile:
    domain, _ = _small_domain_and_science()
    geog = root / "stock"
    source = geog / _MODIS
    source.mkdir(parents=True)
    (source / "index").write_bytes(b"wordsize=1")
    (source / _TILE).write_bytes(_ORIGINAL)
    (source / "other").write_bytes(b"unchanged")
    (geog / "terrain").mkdir()
    patch = {
        "index_sha256": hashlib.sha256(b"wordsize=1").hexdigest(),
        "tiles": {_TILE: {"sha256": hashlib.sha256(_ORIGINAL).hexdigest(), "edits": edits}},
    }
    data = json.dumps(patch).encode()
    (root / "landuse").mkdir()
    (root / "landuse" / f"{domain.profile_id}.json").write_bytes(data)
    return replace(
        domain,
        geog_data_path=str(geog),
        landuse_source="default",
        landuse_patch_sha256=hashlib.sha256(data).hexdigest(),
    )


def test_private_geography_preserves_stock_ocean_lakes_and_unrelated_fields(tmp_path: Path) -> None:
    domain = _domain(tmp_path, [[0, 10], [2, 21]])
    stock = Path(domain.geog_data_path)
    with geogrid_domain(tmp_path, domain) as active:
        root = Path(active.geog_data_path)
        assert (root / _MODIS / _TILE).read_bytes() == bytes([10, 17, 21, 21])
        assert (stock / _MODIS / _TILE).read_bytes() == _ORIGINAL
        for item in ("terrain", f"{_MODIS}/index", f"{_MODIS}/other"):
            assert (root / item).samefile(stock / item)
    assert not root.exists()
    plain = replace(domain, landuse_patch_sha256="")
    with geogrid_domain(tmp_path, plain) as active:
        assert active is plain


@pytest.mark.parametrize("file", ["patch", "index", _TILE])
def test_patch_and_source_are_pinned(tmp_path: Path, file: str) -> None:
    domain = _domain(tmp_path, [[0, 10]])
    if file == "patch":
        path = tmp_path / "landuse" / f"{domain.profile_id}.json"
    else:
        path = Path(domain.geog_data_path) / _MODIS / file
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"), geogrid_domain(tmp_path, domain):
        pytest.fail("accepted unpinned geography")


@pytest.mark.parametrize(
    "edits",
    [[[-1, 7]], [[4, 7]], [[0, 7], [0, 21]], [[0, 17]], [[1, 10]], [[2, 5]], [[0, 0]]],
)
def test_only_inland_lake_transitions_are_allowed(tmp_path: Path, edits: list[list[int]]) -> None:
    domain = _domain(tmp_path, edits)
    with pytest.raises(ValueError, match="land-use"), geogrid_domain(tmp_path, domain):
        pytest.fail("accepted invalid edits")


def test_patch_requires_modis_for_every_nest(tmp_path: Path) -> None:
    domain = _domain(tmp_path, [[0, 10]])
    log = (
        "Using modis_lai data source for LAI12M. Using 30s data source for VAR_SSO. "
        "Using default data source for HGT_M. Using default data source for LANDUSEF."
    )
    verify_geog_sources(log, domain)
    with pytest.raises(ValueError, match="MODIS"):
        verify_geog_sources(log + " Using 30s data source for LANDUSEF.", domain)

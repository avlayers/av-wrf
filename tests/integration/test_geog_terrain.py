"""Geogrid terrain reporting and the slope limit on sealed geography."""

from dataclasses import replace
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from av_wrf.contracts import DomainProfile
from av_wrf.core import slope_step_m, terrain_excess_m
from av_wrf.runner.geog import limit_geo_em_slope, terrain_steepness_line, validate_geo_em
from tests.integration.test_geog_water import _read_fields, geography

__all__ = ["geography"]


def test_admitted_geography_reports_terrain_steepness(
    geography: tuple[Path, DomainProfile], capsys: pytest.CaptureFixture[str]
) -> None:
    path, domain = geography
    validate_geo_em(path, domain, lake_depth=True, repair=True)
    assert f"{path.name} terrain: max " in capsys.readouterr().err
    hgt = np.array([[0.0, 100.0, 900.0], [0.0, 50.0, 200.0]])
    line = terrain_steepness_line("geo", hgt)
    assert line == "geo terrain: max 900.0 m, steepest neighbour step 800.0 m"


def test_slope_limit_moves_only_over_steep_land_and_reports_it(
    geography: tuple[Path, DomainProfile], capsys: pytest.CaptureFixture[str]
) -> None:
    path, domain = geography
    limited = replace(domain, terrain_max_slope_deg=24.0)
    with netCDF4.Dataset(str(path), "r+") as ds:
        ds["HGT_M"][0, 4, 6] = 4000.0
    before = _read_fields(path)
    limit_geo_em_slope(path, limited)
    after = _read_fields(path)
    land = before["LANDMASK"] == 1
    limit_m = slope_step_m(domain.dx_m, 24.0)
    assert terrain_excess_m(before["HGT_M"].astype(np.float64), land, limit_m) > 1000.0
    assert terrain_excess_m(after["HGT_M"].astype(np.float64), land, limit_m) <= 1.0
    assert after["HGT_M"][4, 6] < 4000.0
    np.testing.assert_array_equal(after["HGT_M"][~land], before["HGT_M"][~land])
    for name in ("LU_INDEX", "LANDUSEF", "LANDMASK", "LAKE_DEPTH"):
        np.testing.assert_array_equal(after[name], before[name])
    assert "cells changed" in capsys.readouterr().err
    sealed = path.read_bytes()
    limit_geo_em_slope(path, limited)
    assert path.read_bytes() == sealed


def test_slope_limit_fails_when_inland_terrain_stays_past_the_limit(
    geography: tuple[Path, DomainProfile], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, domain = geography
    with netCDF4.Dataset(str(path), "r+") as ds:
        ds["HGT_M"][0, 4, 6] = 4000.0
    before = _read_fields(path)["HGT_M"].astype(np.float64)
    monkeypatch.setattr("av_wrf.runner.geog.limit_terrain_step", lambda *_: (before, 0))
    with pytest.raises(ValueError, match="past the slope limit"):
        limit_geo_em_slope(path, replace(domain, terrain_max_slope_deg=24.0))
    with pytest.raises(ValueError, match="between 5 and 45"):
        limit_geo_em_slope(path, replace(domain, terrain_max_slope_deg=-1.0))

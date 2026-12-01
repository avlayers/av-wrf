"""Exercise normalized ICON GRIB conversion and WPS admission."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from av_wrf.codecs import (
    WpsIntermediateField,
    read_wps_intermediate_fields,
    write_wps_intermediate_field,
)
from av_wrf.runner.forcing_icon import (
    ICON_EU,
    ICON_MODELS,
)
from av_wrf.runner.icon_intermediate import (
    _expected,
    _inventory_rows,
    _vtable_rows,
    validate_icon_intermediate,
    write_icon_intermediate,
)
from tests.integration import bundle_for_recipe

ec = pytest.importorskip("eccodes")
CONFIG = Path(__file__).resolve().parents[2] / "config"
CYCLE = datetime(2026, 11, 11, 18, tzinfo=UTC)
assert ICON_EU.vtable_text is not None
VTABLE = ICON_EU.vtable_text
EU_LEVELS = ICON_MODELS["icon-eu"].levels


def _message(
    codes: tuple[int, int, int, int], level: int, values: list[float], bottom: int | None = None
) -> bytes:
    gid = ec.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        if codes[3] == 150:
            ec.codes_set(gid, "NV", 6)
        for key, value in {
            "Ni": 2,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 40,
            "latitudeOfLastGridPointInDegrees": 40.0625,
            "longitudeOfFirstGridPointInDegrees": 44,
            "longitudeOfLastGridPointInDegrees": 44.0625,
            "iDirectionIncrementInDegrees": 0.0625,
            "jDirectionIncrementInDegrees": 0.0625,
            "jScansPositively": 1,
            "discipline": codes[0],
            "parameterCategory": codes[1],
            "parameterNumber": codes[2],
            "typeOfFirstFixedSurface": codes[3],
            "scaleFactorOfFirstFixedSurface": 2 if codes[3] == 106 else 0,
            "scaledValueOfFirstFixedSurface": level,
        }.items():
            ec.codes_set(gid, key, value)
        if bottom is not None:
            ec.codes_set(gid, "typeOfSecondFixedSurface", 106)
            ec.codes_set(gid, "scaleFactorOfSecondFixedSurface", 2)
            ec.codes_set(gid, "scaledValueOfSecondFixedSurface", bottom)
        ec.codes_set_values(gid, np.asarray(values, dtype=np.float64))
        return bytes(ec.codes_get_message(gid))
    finally:
        ec.codes_release(gid)


def test_icon_grib_to_wps_golden() -> None:
    assert _inventory_rows() == _vtable_rows(VTABLE)
    messages = (
        _message((0, 3, 0, 150), 42, [10000, 20000, 30000, 40000]),
        _message((0, 3, 6, 150), 42, [4, 3, 2, 1]),
        _message((0, 1, 0, 150), 42, [0.001, 0.002, 0.003, 0.004]),
        _message((0, 2, 2, 103), 10, [1, 2, 3, 4]),
        _message((0, 3, 1, 101), 0, [101000] * 4),
        _message((2, 3, 18, 106), 5, [270, 271, 272, 273]),
        _message((2, 3, 20, 106), 1, [2, 4, 6, 8], 3),
    )
    out = BytesIO()
    write_icon_intermediate(BytesIO(b"".join(messages)), out, CYCLE, 7, VTABLE)
    out.seek(0)
    slabs = list(read_wps_intermediate_fields(out))
    assert [(s.field.name, s.field.level, s.field.units) for s in slabs] == [
        ("PRESSURE", 42, "Pa"),
        ("HGT", 42, "m"),
        ("SPECHUMD", 42, "kg kg-1"),
        ("UU", 200100, "m s-1"),
        ("PMSL", 201300, "Pa"),
        ("SOILT001", 200100, "K"),
        ("SOILM002", 200100, "m3 m-3"),
    ]
    assert slabs[0].field.valid_time == "2026-11-12_01:00:00"
    assert slabs[0].field.forecast_hours == 7
    assert slabs[0].field.wind_grid_relative is False
    assert (slabs[0].field.south, slabs[0].field.west) == (40, 44)
    np.testing.assert_allclose(slabs[0].values, [[10000, 20000], [30000, 40000]])
    np.testing.assert_allclose(slabs[2].values, [[0.001, 0.002], [0.003, 0.004]], rtol=1e-5)
    np.testing.assert_allclose(slabs[-1].values, [[0.1, 0.2], [0.3, 0.4]])


def _inventory(
    path: Path, *, missing: bool = False, bad_units: bool = False, mixed_grid: bool = False
) -> None:
    field = WpsIntermediateField(
        "2026-11-12_01:00:00",
        7,
        "DWD",
        "TT",
        "K",
        "test",
        1,
        40,
        44,
        0.0625,
        0.0625,
        6371.229,
        False,
    )
    with path.open("wb") as out:
        for i, ((name, level), units) in enumerate(_expected(VTABLE, EU_LEVELS).items()):
            if missing and i == 0:
                continue
            slab = replace(
                field,
                name=name,
                level=level,
                units="bad" if bad_units and i == 0 else units,
                west=45 if mixed_grid and i == 1 else 44,
            )
            write_wps_intermediate_field(out, slab, np.ones((2, 2)))


def test_icon_direct_validator_rejects_incomplete_or_changed_metadata(tmp_path: Path) -> None:
    bundle = bundle_for_recipe(CONFIG, ICON_EU)
    path = tmp_path / "FILE:2026-11-12_01"
    with patch(
        "av_wrf.runner.icon_intermediate.computational_latlon_bounds",
        return_value=(44, 40, 44.0625, 40.0625),
    ):
        _inventory(path)
        validate_icon_intermediate(
            path, CYCLE, bundle.primary_source, bundle.domain, 7, VTABLE, EU_LEVELS
        )
        for flags in ({"missing": True}, {"bad_units": True}, {"mixed_grid": True}):
            _inventory(path, **flags)
            with pytest.raises(ValueError):
                validate_icon_intermediate(
                    path, CYCLE, bundle.primary_source, bundle.domain, 7, VTABLE, EU_LEVELS
                )
        _inventory(path)
        with pytest.raises(ValueError, match="timestamp"):
            validate_icon_intermediate(
                path, CYCLE, bundle.primary_source, bundle.domain, 6, VTABLE, EU_LEVELS
            )

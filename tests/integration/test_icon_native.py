"""Native ICON objects assemble into the direct WPS inventory."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from av_wrf.codecs import (
    IconGribCutout,
    read_wps_intermediate_fields,
    verify_icon_object,
)
from av_wrf.core import icon_dewpoint_to_spfh_vec
from av_wrf.runner.forcing_icon import (
    _SOIL_LAYERS,
    _SOIL_TEMP_SELECTORS,
    ICON_EU,
    ICON_GLOBAL,
    ICON_INPUT_SELECTORS,
    ICON_INVARIANT_FIELDS,
    ICON_MODELS,
    icon_input_metadata,
)
from av_wrf.runner.icon_acquire import _assemble
from av_wrf.runner.icon_intermediate import (
    _expected,
    validate_icon_intermediate,
    write_icon_intermediate,
)
from av_wrf.runner.store import LocalFileStore, sha256_hex
from tests.integration import bundle_for_recipe

ec = pytest.importorskip("eccodes")
CONFIG = Path(__file__).resolve().parents[2] / "config"
CYCLE = datetime(2026, 11, 11, 18, tzinfo=UTC)
assert ICON_EU.vtable_text is not None
VTABLE = ICON_EU.vtable_text
EU_LEVELS = ICON_MODELS["icon-eu"].levels


def _native_message(key: str) -> bytes:
    hour, selector, level, process = icon_input_metadata(key)
    name = key.split("/")[3]
    levels = ICON_MODELS[key.split("/")[1]].levels
    gid = ec.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        if selector[3] == 150:
            ec.codes_set(gid, "NV", 6)
        for code, value in {
            "gridType": "unstructured_grid",
            "uuidOfHGrid": "00112233445566778899aabbccddeeff",
            "centre": 78,
            "generatingProcessIdentifier": process,
            "dataDate": 20261111,
            "dataTime": 1800,
            "indicatorOfUnitOfTimeRange": 0,
            "forecastTime": hour * 60,
            "discipline": selector[0],
            "parameterCategory": selector[1],
            "parameterNumber": selector[2],
            "typeOfFirstFixedSurface": selector[3],
            "scaleFactorOfFirstFixedSurface": 0,
            "scaledValueOfFirstFixedSurface": int(level),
        }.items():
            ec.codes_set(gid, code, value)
        if name == "T_G":
            ec.codes_set(gid, "indicatorOfUnitOfTimeRange", 1)
            ec.codes_set(gid, "forecastTime", hour)
        if name == "T_SO":
            ec.codes_set(gid, "scaleFactorOfFirstFixedSurface", 3 if level == 0.005 else 2)
            ec.codes_set(gid, "scaledValueOfFirstFixedSurface", _SOIL_TEMP_SELECTORS[level])
        if name == "W_SO":
            top = round(level * 100)
            bottom = dict(_SOIL_LAYERS)[top]
            for code, value in {
                "scaleFactorOfFirstFixedSurface": 2,
                "scaledValueOfFirstFixedSurface": top,
                "typeOfSecondFixedSurface": 106,
                "scaleFactorOfSecondFixedSurface": 2,
                "scaledValueOfSecondFixedSurface": bottom,
            }.items():
                ec.codes_set(gid, code, value)
        elif name in {"P", "T", "QV", "U", "V"}:
            ec.codes_set(gid, "typeOfSecondFixedSurface", 150)
            ec.codes_set(gid, "scaleFactorOfSecondFixedSurface", 0)
            ec.codes_set(gid, "scaledValueOfSecondFixedSurface", int(level) + 1)
        values = {
            "CLAT": [40, 40, 40.125, 40.125],
            "CLON": [44, 44.125, 44, 44.125],
            "FR_LAND": [1, 0, 1, 0],
            "HSURF": [100] * 4,
            "HHL": [100 + (levels.stop - level) * 200] * 4,
            "P": [1000 + (level - levels.start + 1) * 1200] * 4,
            "PS": [90000] * 4,
            "TD_2M": [280] * 4,
            "H_ICE": [0, 0.3, 0, 0],
            "T_G": [275, 285, 275, 285],
        }.get(name, [0.002] * 4 if name.startswith("QV") else [270] * 4)
        if name == "W_SO":
            thickness = (dict(_SOIL_LAYERS)[round(level * 100)] - level * 100) / 100
            values = [300 * thickness, 10 * thickness, 300 * thickness, 10 * thickness]
        ec.codes_set_values(gid, np.asarray(values, dtype=np.float64))
        return bytes(ec.codes_get_message(gid))
    finally:
        ec.codes_release(gid)


def test_assemble_realistic_native_grib_and_inventory(tmp_path: Path) -> None:
    bundle = bundle_for_recipe(CONFIG, ICON_EU)
    keys = ICON_EU.file_keys(CYCLE, (7,))["7"]
    assert not isinstance(keys, str)
    raw = {key: _native_message(key) for key in keys}
    out = tmp_path / "out"
    with (
        patch(
            "av_wrf.runner.icon_acquire._download",
            side_effect=lambda _cycle, key, **_kwargs: (key, sha256_hex(raw[key])),
        ),
        patch.object(LocalFileStore, "get_bytes", lambda _self, key: raw.get(key)),
        patch("av_wrf.codecs.icon_grib._encode", side_effect=AssertionError("unexpected encoding")),
    ):
        files = _assemble(
            bundle, CYCLE, (44, 40, 44.125, 40.125), {7: list(keys)}, tmp_path / "cache", out, 1
        )
    path = out / files[7]
    with patch(
        "av_wrf.runner.icon_intermediate.computational_latlon_bounds",
        return_value=(44, 40, 44.125, 40.125),
    ):
        validate_icon_intermediate(
            path, CYCLE, bundle.primary_source, bundle.domain, 7, VTABLE, EU_LEVELS
        )
    slabs = {(s.field.name, s.field.level): s for s in read_wps_intermediate_fields(path)}
    assert len(slabs) == len(_expected(VTABLE, EU_LEVELS)) == 472
    assert {level for name, level in slabs if name == "PRESSURE"} == set(range(1, 75))
    land = slabs["LANDSEA", 200100].values
    np.testing.assert_allclose(land[:, (0, 2)], [[1, 0]] * 3)
    np.testing.assert_allclose(slabs["SKINTEMP", 200100].values, np.where(land, 275, 285))
    # Only the southeast water donor is iced. Water targets read water donors only, so the
    # mixed middle column gets full cover where plain weights would give half.
    np.testing.assert_allclose(
        slabs["SEAICE", 200100].values, np.array([[0, 1, 1], [0, 0, 0.5], [0, 0, 0.0]]), atol=1e-12
    )
    for suffix in ("001", "002", "006", "018", "054", "162", "486", "999"):
        soil = slabs[f"SOILM{suffix}", 200100]
        np.testing.assert_allclose(soil.values, [[0.3, 0.3, 0.01]] * 3, rtol=1e-5)
        assert soil.field.units == "m3 m-3"
    inventory = json.loads((out / f"icon-eu.{CYCLE:%Y%m%d%H}.sources-f007.json").read_text())
    assert inventory["source_sha256s"] == {key: sha256_hex(value) for key, value in raw.items()}
    assert inventory["normalized_sha256s"] == {path.name: sha256_hex(path.read_bytes())}

    with (
        patch(
            "av_wrf.runner.icon_acquire._download",
            side_effect=lambda _cycle, key, **_kwargs: (key, sha256_hex(raw[key])),
        ),
        patch.object(LocalFileStore, "get_bytes", lambda _self, key: raw.get(key)),
    ):
        historical = _assemble(
            bundle,
            CYCLE,
            (44, 40, 44.125, 40.125),
            {7: list(keys)},
            tmp_path / "cache",
            tmp_path / "grib",
            1,
            grib=True,
        )
    old = BytesIO()
    with (tmp_path / "grib" / historical[7]).open("rb") as source:
        while gid := ec.codes_grib_new_from_file(source):
            try:
                assert ec.codes_get_long(gid, "validityDate") == 20261112
                assert ec.codes_get_long(gid, "validityTime") == 100
            finally:
                ec.codes_release(gid)
        source.seek(0)
        write_icon_intermediate(source, old, CYCLE, 7, VTABLE)
    old.seek(0)
    for direct, packed in zip(
        read_wps_intermediate_fields(path), read_wps_intermediate_fields(old), strict=True
    ):
        assert direct.field == packed.field
        np.testing.assert_allclose(direct.values, packed.values, rtol=1e-5, atol=1e-5)


def test_global_model_prunes_levels_and_derives_2m_humidity(tmp_path: Path) -> None:
    bundle = bundle_for_recipe(CONFIG, ICON_GLOBAL)
    levels = ICON_MODELS["icon"].levels
    keys = ICON_GLOBAL.file_keys(CYCLE, (6,))["6"]
    assert not isinstance(keys, str)
    raw = {key: _native_message(key) for key in keys}
    humidity = next(key for key in keys if "/TD_2M/" in key)
    with pytest.raises(ValueError, match="Wrong DWD ICON GRIB2 identity"):
        verify_icon_object(raw[humidity], humidity, CYCLE, 6, (0, 0, 6, 103), 2.0, 2)
    verify_icon_object(raw[humidity], humidity, CYCLE, 6, (0, 0, 6, 103), 2.0, 1)
    bounds = (44, 40, 44.125, 40.125)
    with (
        patch(
            "av_wrf.runner.icon_acquire._download",
            side_effect=lambda _cycle, key, **_kwargs: (key, sha256_hex(raw[key])),
        ),
        patch.object(LocalFileStore, "get_bytes", lambda _self, key: raw.get(key)),
    ):
        files = _assemble(bundle, CYCLE, bounds, {6: list(keys)}, tmp_path / "cache", tmp_path, 1)
    path = tmp_path / files[6]
    with patch("av_wrf.runner.icon_intermediate.computational_latlon_bounds", return_value=bounds):
        ICON_GLOBAL.validate_file(path, CYCLE, bundle.primary_source, bundle.domain, 6)
    slabs = {(s.field.name, s.field.level): s for s in read_wps_intermediate_fields(path)}
    assert {level for name, level in slabs if name == "PRESSURE"} == set(levels)
    assert {level for name, level in slabs if name == "HGT"} == set(levels)
    # Each height is the mean of its two interfaces; the lowest interface is the terrain.
    np.testing.assert_allclose(slabs["HGT", levels.stop - 1].values, 200.0)
    expected = icon_dewpoint_to_spfh_vec(np.array([280.0]), np.array([90000.0]))
    np.testing.assert_allclose(slabs["SPECHUMD", 200100].values, expected[0], rtol=1e-6)
    assert (tmp_path / f"icon.{CYCLE:%Y%m%d%H}.sources-f006.json").is_file()


def test_invariant_slabs_survive_cache_removal_and_remain_unchanged() -> None:
    keys = ICON_EU.file_keys(CYCLE, (7,))["7"]
    raw = {key: _native_message(key) for key in keys}
    fixed: dict[str, list[str]] = {}
    hourly: dict[str, list[str]] = {}
    for key in keys:
        name = key.split("/")[3]
        group = fixed if name in ICON_INVARIANT_FIELDS else hourly
        group.setdefault(name, []).append(key)
    with patch.object(ec, "codes_get_values", wraps=ec.codes_get_values) as decode:
        cutout = IconGribCutout.from_native(
            fixed,
            raw.__getitem__,
            CYCLE,
            (44, 40, 44.125, 40.125),
            0.0625,
            ICON_INPUT_SELECTORS,
            2,
            1,
        )
        assert decode.call_count == 79  # Coordinates, land, terrain and 75 height interfaces.
        for names in fixed.values():
            for key in names:
                del raw[key]
        first = list(cutout.fields(hourly, 7, 5000))
        second = list(cutout.fields(hourly, 7, 5000))
        assert decode.call_count == 79 + 2 * len(raw)
    for old, new in zip(first, second, strict=True):
        np.testing.assert_array_equal(old.values, new.values)
    with pytest.raises(ValueError, match="read-only"):
        first[2].values[0, 0] = -1
    one, two = BytesIO(), BytesIO()
    cutout.write_hour(one, hourly, 7, 5000)
    cutout.write_hour(two, hourly, 7, 5000)
    assert one.getvalue() == two.getvalue()

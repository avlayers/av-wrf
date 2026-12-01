"""Plan DWD ICON native input and admit normalized model-level WPS GRIB2."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from itertools import pairwise
from pathlib import Path

from av_wrf.contracts import DomainProfile, ForcingProfile
from av_wrf.core import computational_latlon_bounds, forcing_domain
from av_wrf.runner.forcing_recipe import ForcingRecipe
from av_wrf.runner.grib import (
    GRIB_FIELD_KEYS,
    GRIB_KEYS,
    checked_grib_grid,
    grib_number,
    inspect_grib,
)


@dataclass(frozen=True)
class IconModel:
    """One DWD ICON configuration on the v1 open-data tree."""

    path: str  # Directory under https://opendata.dwd.de/weather/nwp/v1/m/.
    process: int  # GRIB2 generatingProcessIdentifier.
    levels: range  # Native full levels read, top first.
    humidity_2m: str  # Published 2 m humidity object.
    interval_seconds: int
    grid_spacing_deg: float


_EU = IconModel("icon-eu", 2, range(1, 75), "QV_2M", 3600, 0.0625)
# The global column tops out at 75 km. Level 44 lies near 24.5 km, where pressure stays
# under 32 hPa worldwide, so six kept levels sit above the 50 hPa WRF lid. The mesh is
# 13 km; 0.125 degrees is its equatorial equivalent for the nest gate and the cutout.
_GLOBAL = IconModel("icon", 1, range(44, 121), "TD_2M", 10800, 0.125)
ICON_MODELS = {model.path: model for model in (_EU, _GLOBAL)}
# DWD model-level inventory and corresponding WPS v4.7 GRIB2 selectors.
# https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/
# https://github.com/wrf-model/WPS/blob/v4.7.0/ungrib/Variable_Tables/Vtable.ICONm
_AIR = (
    ("P", "PRESSURE", "Pa", (0, 3, 0, 150)),
    ("T", "TT", "K", (0, 0, 0, 150)),
    ("QV", "SPECHUMD", "kg kg-1", (0, 1, 0, 150)),
    ("U", "UU", "m s-1", (0, 2, 2, 150)),
    ("V", "VV", "m s-1", (0, 2, 3, 150)),
)
_HEIGHT = ("HHL", "HGT", "m", (0, 3, 6, 150))
_FIXED = (
    ("FR_LAND", "LANDSEA", "proprtn", (2, 0, 0, 1), 0),
    ("HSURF", "SOILHGT", "m", (0, 3, 6, 1), 0),
)
ICON_INVARIANT_FIELDS = frozenset(("CLAT", "CLON", _HEIGHT[0], *(row[0] for row in _FIXED)))
_SURFACE = (
    ("PS", "PSFC", "Pa", (0, 3, 0, 1), 0),
    ("PMSL", "PMSL", "Pa", (0, 3, 1, 101), 0),
    ("T_G", "SKINTEMP", "K", (0, 0, 0, 1), 0),
    ("T_2M", "TT", "K", (0, 0, 0, 103), 2),
    ("QV_2M", "SPECHUMD", "kg kg-1", (0, 1, 0, 103), 2),
    ("U_10M", "UU", "m s-1", (0, 2, 2, 103), 10),
    ("V_10M", "VV", "m s-1", (0, 2, 3, 103), 10),
    ("W_SNOW", "SNOW", "kg m-2", (0, 1, 60, 1), 0),
    ("H_SNOW", "SNOWH", "m", (0, 1, 11, 1), 0),
    ("H_ICE", "SEAICE", "proprtn", (10, 2, 0, 1), 0),
)
_SOIL_INTERFACES_CM = (0, 1, 3, 9, 27, 81, 243, 729, 2187)
_SOIL_LAYERS = tuple(pairwise(_SOIL_INTERFACES_CM))
_SOIL_CENTERS_CM = tuple((top + bottom) / 2 for top, bottom in _SOIL_LAYERS)
_SOIL_TEMP = (2, 3, 18, 106)
_SOIL_WATER = (2, 3, 20, 106)
ICON_INPUT_SELECTORS = {
    "CLAT": (0, 191, 1, 1),
    "CLON": (0, 191, 2, 1),
    **{field: codes for field, _, _, codes in (*_AIR, _HEIGHT)},
    **{field: codes for field, _, _, codes, _ in (*_FIXED, *_SURFACE)},
    "H_ICE": (10, 2, 1, 1),  # Native thickness, normalized as ice fraction.
    "TD_2M": (0, 0, 6, 103),  # Native dewpoint, normalized as specific humidity.
    "T_SO": _SOIL_TEMP,
    "W_SO": _SOIL_WATER,
}
_SURFACE_LEVELS = {"TD_2M": 2, **{field: level for field, _, _, _, level in _SURFACE}}
# With a missing second surface WPS uses the raw value, including 5 for 0.005 m.
# https://github.com/wrf-model/WPS/blob/v4.7.0/ungrib/src/rd_grib2.F#L721-L744
_SOIL_TEMP_SELECTORS = {
    depth / 100: 5 if depth == 0.5 else int(depth) for depth in _SOIL_CENTERS_CM
}


def _required(levels: range) -> frozenset[tuple[float, ...]]:
    """Return the normalized GRIB2 message keys for one boundary time."""
    return frozenset(
        (
            *((*codes, k, k + 1) for _, _, _, codes in (*_AIR, _HEIGHT) for k in levels),
            *((*codes, level, level) for _, _, _, codes, level in (*_FIXED, *_SURFACE)),
            *((*_SOIL_TEMP, depth / 100, 0) for depth in _SOIL_CENTERS_CM),
            *((*_SOIL_WATER, top / 100, bottom / 100) for top, bottom in _SOIL_LAYERS),
        )
    )


_IDENTITY_KEYS = (
    "edition",
    "centre",
    "generatingProcessIdentifier",
    "productDefinitionTemplateNumber",
    "dataDate",
    "dataTime",
    "validityDate",
    "validityTime",
)
_SOIL_SELECTOR_KEYS = (
    "typeOfSecondFixedSurface",
    "scaleFactorOfSecondFixedSurface",
    "scaledValueOfSecondFixedSurface",
    "scaledValueOfFirstFixedSurface",
)


def _icon_inputs(
    model: IconModel, cycle: datetime, hours: tuple[int, ...]
) -> dict[str, tuple[str, ...]]:
    """Return ordered DWD v1 object keys for each boundary hour, with invariant keys reused."""
    levels = model.levels
    invariant = (
        *sorted(ICON_INVARIANT_FIELDS - {_HEIGHT[0]}),
        *(f"HHL/lvt1/150/lv1/{level}" for level in (*levels, levels.stop)),
    )
    hourly = (
        *(model.humidity_2m if field == "QV_2M" else field for field, *_ in _SURFACE),
        *(f"{field}/lvt1/150/lv1/{level}" for field, *_ in _AIR for level in levels),
        *(f"T_SO/lvt1/106/lv1/{depth / 100}" for depth in _SOIL_CENTERS_CM),
        *(f"W_SO/lvt1/106/lv1/{top / 100}" for top, _ in _SOIL_LAYERS),
    )
    run = f"{cycle:%Y-%m-%dT%H}%3A00"
    root = f"m/{model.path}/p"
    fixed = tuple(f"{root}/{field}/r/{run}/s/PT000H00M.grib2" for field in invariant)
    return {
        str(hour): (
            *fixed,
            *(f"{root}/{field}/r/{run}/s/PT{hour:03d}H00M.grib2" for field in hourly),
        )
        for hour in hours
    }


def icon_input_metadata(key: str) -> tuple[int, tuple[int, int, int, int], float, int]:
    """Return lead hour, GRIB selector, first level and process id for a planned object key."""
    parts = key.split("/")
    field = parts[3]
    level = float(parts[7]) if parts[4] == "lvt1" else float(_SURFACE_LEVELS.get(field, 0))
    return int(parts[-1][2:5]), ICON_INPUT_SELECTORS[field], level, ICON_MODELS[parts[1]].process


def _vtable() -> str:
    """Render the GRIB2 Vtable from the same selectors used to admit input."""
    rows: list[str] = []
    for field, name, units, codes in (*_AIR, _HEIGHT):
        rows.append(f" | 109 | * | | {name} | {units} | {field} | {' | '.join(map(str, codes))} |")
    for field, name, units, codes, level in (*_FIXED, *_SURFACE):
        level_type = {1: 1, 101: 102, 103: 105}[codes[3]]
        rows.append(
            f" | {level_type} | {level} | | {name} | {units} | {field} | "
            f"{' | '.join(map(str, codes))} |"
        )
    t_code = " | ".join(map(str, _SOIL_TEMP))
    w_code = " | ".join(map(str, _SOIL_WATER))
    for depth, (top, bottom) in zip(_SOIL_CENTERS_CM, _SOIL_LAYERS, strict=True):
        cm = int(depth + 0.5)
        suffix = min(cm, 999)
        selector = _SOIL_TEMP_SELECTORS[depth / 100]
        rows.extend(
            (
                f" | 111 | {selector} | | SOILT{suffix:03d} | K | T_SO | {t_code} |",
                f" | 112 | {top} | {bottom} | SOILM{suffix:03d} | kg m-2 | W_SO | {w_code} |",
            )
        )
    return "\n".join(("---", *rows, "---", ""))


def _check_window(
    model: IconModel,
    source: ForcingProfile,
    _domain: DomainProfile,
    cycle: datetime,
    hours: tuple[int, ...],
) -> None:
    if cycle.hour not in (0, 6, 12, 18):
        raise ValueError(f"No qualified {cycle:%H}Z forcing cycle for {source.profile_id}")
    # Both models publish every hour through f078 and every third hour after it.
    if hours[-1] > 78:
        raise ValueError(f"ICON hourly cadence ends at f078; cycle requires f{hours[-1]:03d}")
    # WPS adds a surface level to the native mass levels; soil temperature uses layer centers.
    expected = (len(model.levels) + 1, len(_SOIL_LAYERS))
    if (source.metgrid_levels, source.metgrid_soil_levels) != expected:
        raise ValueError(
            f"{model.path} requires {expected[0]} metgrid levels and {expected[1]} soil layers"
        )
    if not source.use_sh_qv:
        raise ValueError("ICON requires use_sh_qv for native model-level specific humidity")


def _field_key(row: Mapping[str, object], path: Path) -> tuple[object, ...]:
    field = tuple(row.get(key) for key in GRIB_FIELD_KEYS)
    if field[:4] != _SOIL_TEMP:
        return field
    selector = _SOIL_TEMP_SELECTORS.get(grib_number(row, "level"))
    raw = tuple(row.get(key) for key in _SOIL_SELECTOR_KEYS)
    if selector is None or raw != (255, "MISSING", "MISSING", selector):
        raise ValueError(f"Wrong ICON soil-temperature selector in {path}")
    # ecCodes synthesizes bottomLevel for a single depth; GRIB2 has no second surface.
    return (*field[:5], 0)


def _validate_file(
    model: IconModel,
    path: Path,
    cycle: datetime,
    source: ForcingProfile,
    domain: DomainProfile,
    fhr: int,
) -> None:
    with path.open("rb") as stream:
        signature = stream.read(4)
    if signature == b"\x00\x00\x00\x04":
        from av_wrf.runner.icon_intermediate import validate_icon_intermediate

        validate_icon_intermediate(path, cycle, source, domain, fhr, _vtable(), model.levels)
        return
    valid = cycle + timedelta(hours=fhr)
    expected = (
        2,
        78,
        model.process,
        0,
        int(cycle.strftime("%Y%m%d")),
        int(cycle.strftime("%H%M")),
        int(valid.strftime("%Y%m%d")),
        int(valid.strftime("%H%M")),
    )
    messages = inspect_grib(
        path,
        GRIB_KEYS
        + ",uvRelativeToGrid:i,bitmapPresent:i,numberOfValues:i,"
        + ",".join(f"{key}:i" for key in _SOIL_SELECTOR_KEYS),
    )
    spacing = source.grid_spacing_deg
    rows = checked_grib_grid(
        path,
        messages,
        computational_latlon_bounds(forcing_domain(domain, spacing), snap_deg=spacing),
        spacing,
        ("grid_simple",),
    )
    fields: set[tuple[object, ...]] = set()
    required = _required(model.levels)
    for row in rows:
        identity = tuple(row.get(key) for key in _IDENTITY_KEYS)
        if identity != expected:
            raise ValueError(f"Wrong ICON source, cycle or valid time in {path} for f{fhr:03d}")
        if (
            row.get("uvRelativeToGrid") != 0
            or row.get("bitmapPresent") != 0
            or row.get("numberOfValues") != row.get("numberOfDataPoints")
        ):
            raise ValueError(f"ICON grid needs earth-relative winds and complete values: {path}")
        field = _field_key(row, path)
        if field in fields or field not in required:
            raise ValueError(f"Duplicate or unexpected ICON field {field} in {path}")
        fields.add(field)
    if missing := required - fields:
        raise ValueError(f"Missing {len(missing)} ICON messages in {path}: {sorted(missing)[:4]}")


def _recipe(model: IconModel) -> ForcingRecipe:
    return ForcingRecipe(
        identity=("DWD", "Vtable.ICONm", model.interval_seconds, model.grid_spacing_deg),
        check_window=partial(_check_window, model),
        file_keys=partial(_icon_inputs, model),
        validate_file=partial(_validate_file, model),
        metgrid_fields=(
            "PRES",
            "GHT",
            "TT",
            "SPECHUMD",
            "UU",
            "VV",
            "PSFC",
            "PMSL",
            "SKINTEMP",
            "SOILHGT",
            "LANDSEA",
            "SOILM",
            "SOILT",
            "SOILT001",
            "SOIL_LEVELS",
            "SNOW",
            "SNOWH",
            "SEAICE",
        ),
        metgrid_soil_dimensions=("num_soilt_levels", "num_soilm_levels"),
        vtable_text=_vtable(),
    )


ICON_EU = _recipe(_EU)
ICON_GLOBAL = _recipe(_GLOBAL)

__all__ = [
    "ICON_EU",
    "ICON_GLOBAL",
    "ICON_INPUT_SELECTORS",
    "ICON_INVARIANT_FIELDS",
    "ICON_MODELS",
    "IconModel",
    "icon_input_metadata",
]

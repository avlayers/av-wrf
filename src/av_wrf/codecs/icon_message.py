"""Open one DWD native ICON GRIB2 object and admit its identity."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from math import isclose, isfinite
from typing import cast

type _Field = tuple[int, int, int, int]


@contextmanager
def icon_message(raw: bytes, name: str = "normalized invariant") -> Iterator[int]:
    import eccodes as ec

    try:
        gid = cast(int, ec.codes_new_from_message(raw))
        try:
            if ec.codes_get_message_size(gid) != len(raw):
                raise ValueError("Expected one complete ICON GRIB2 message per object")
            yield gid
        finally:
            ec.codes_release(gid)
    except (ec.CodesInternalError, ValueError) as exc:
        raise ValueError(f"Invalid ICON GRIB2 object {name}: {exc}") from exc


def icon_identity(gid: int, cycle: datetime, hour: int, process: int) -> tuple[str, int]:
    import eccodes as ec

    valid = cycle + timedelta(hours=hour)
    expected = {
        "edition": 2,
        "centre": 78,
        # DWD numbers each ICON domain: 1 is the global mesh, 2 the EU nest.
        "generatingProcessIdentifier": process,
        "productDefinitionTemplateNumber": 0,
        "dataDate": int(cycle.strftime("%Y%m%d")),
        "dataTime": int(cycle.strftime("%H%M")),
        "validityDate": int(valid.strftime("%Y%m%d")),
        "validityTime": int(valid.strftime("%H%M")),
    }
    if any(ec.codes_get_long(gid, key) != value for key, value in expected.items()):
        raise ValueError(f"Wrong DWD ICON GRIB2 identity or valid time for f{hour:03d}")
    if ec.codes_get_string(gid, "gridType") != "unstructured_grid":
        raise ValueError("Expected the DWD native triangular grid")
    uuid = cast(str, ec.codes_get_string(gid, "uuidOfHGrid"))
    return uuid, int(ec.codes_get_long(gid, "numberOfDataPoints"))


def icon_field(gid: int) -> _Field:
    import eccodes as ec

    return (
        int(ec.codes_get_long(gid, "discipline")),
        int(ec.codes_get_long(gid, "parameterCategory")),
        int(ec.codes_get_long(gid, "parameterNumber")),
        int(ec.codes_get_long(gid, "typeOfFirstFixedSurface")),
    )


def verify_icon_object(
    raw: bytes,
    key: str,
    cycle: datetime,
    hour: int,
    selector: _Field,
    level: float,
    process: int,
) -> None:
    """Unpack native ICON data and check its key identity before cache admission."""
    import eccodes as ec

    with icon_message(raw, key) as gid:
        _, count = icon_identity(gid, cycle, hour, process)
        if icon_field(gid) != selector or not isclose(ec.codes_get_double(gid, "level"), level):
            raise ValueError("Wrong ICON GRIB2 selector or level")
        if (
            count < 1
            or ec.codes_get_size(gid, "values") != count
            or ec.codes_get_long(gid, "numberOfMissing") != 0
            or not all(isfinite(ec.codes_get_double(gid, k)) for k in ("min", "max", "average"))
        ):
            raise ValueError("Incomplete or nonfinite ICON native field")


__all__ = ["icon_field", "icon_identity", "icon_message", "verify_icon_object"]

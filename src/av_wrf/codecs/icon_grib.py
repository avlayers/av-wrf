"""Remap DWD cell-centered GRIB2 to a WPS regular latitude/longitude cutout."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import BinaryIO, cast

import numpy as np
from numpy.typing import NDArray

from av_wrf.codecs.icon_grid import IconGrid, icon_grid
from av_wrf.codecs.icon_message import icon_field, icon_identity, icon_message
from av_wrf.codecs.wrf_nc_grid import masked_weights
from av_wrf.core import icon_dewpoint_to_spfh_vec

type _FloatArray = NDArray[np.float64]
type _Field = tuple[int, int, int, int]


def _coordinates(
    key: str, read_object: Callable[[str], bytes], cycle: datetime, code: _Field, process: int
) -> tuple[str, _FloatArray]:
    import eccodes as ec

    with icon_message(read_object(key), key) as gid:
        uuid, count = icon_identity(gid, cycle, 0, process)
        values = np.asarray(ec.codes_get_values(gid), dtype=np.float64)
        if icon_field(gid) != code or values.shape != (count,) or not np.isfinite(values).all():
            raise ValueError("Invalid ICON coordinates")
    return uuid, values


def _values(gid: int, cutout: IconGrid, cycle: datetime, hour: int, process: int) -> _FloatArray:
    import eccodes as ec

    if icon_identity(gid, cycle, hour, process) != (cutout.uuid, cutout.count):
        raise ValueError("ICON field grid differs from the coordinate grid")
    values = np.asarray(ec.codes_get_values(gid), dtype=np.float64)
    if values.shape != (cutout.count,) or ec.codes_get_long(gid, "numberOfMissing") != 0:
        raise ValueError("Incomplete ICON native field")
    donors = values[cutout.donors]
    if not np.isfinite(donors).all():
        raise ValueError("Nonfinite ICON values in the WPS cutout")
    return donors


def _encode(gid: int, cutout: IconGrid, values: _FloatArray) -> bytes:
    import eccodes as ec

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite values in the normalized ICON field")
    for key, value in {
        "gridType": "regular_ll",
        "Ni": cutout.nx,
        "Nj": cutout.ny,
        "latitudeOfFirstGridPointInDegrees": cutout.south,
        "latitudeOfLastGridPointInDegrees": cutout.north,
        "longitudeOfFirstGridPointInDegrees": cutout.west % 360.0,
        "longitudeOfLastGridPointInDegrees": cutout.east % 360.0,
        "iDirectionIncrementInDegrees": cutout.spacing,
        "jDirectionIncrementInDegrees": cutout.spacing,
        "iScansNegatively": 0,
        "jScansPositively": 1,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 0,
        "uvRelativeToGrid": 0,
        "packingType": "grid_simple",
        "bitsPerValue": 24,
        "bitmapPresent": 0,
    }.items():
        ec.codes_set(gid, key, value)
    ec.codes_set_values(gid, values)
    return cast(bytes, ec.codes_get_message(gid))


def _weighted(donors: _FloatArray, weights: _FloatArray) -> _FloatArray:
    return np.asarray(np.einsum("ni,ni->n", donors, weights), dtype=np.float64)


@dataclass(frozen=True)
class IconField:
    """One remapped slab and its original GRIB selector and grid metadata."""

    selector: _Field
    level: float
    bottom: float
    raw_top: int
    radius_km: float
    grid: IconGrid
    values: _FloatArray


def _slab(gid: int, grid: IconGrid, values: _FloatArray) -> IconField:
    import eccodes as ec

    selector = icon_field(gid)
    # ecCodes decodes surface 150 as a six-value general vertical coordinate.
    if selector[3] == 150 and ec.codes_get_long(gid, "NV") != 6:
        raise ValueError("ICON hybrid field requires six vertical coordinate values")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite values in the normalized ICON field")
    return IconField(
        selector,
        float(ec.codes_get_double(gid, "level")),
        float(ec.codes_get_double(gid, "bottomLevel")),
        int(ec.codes_get_long(gid, "scaledValueOfFirstFixedSurface")),
        6371.229,  # ecCodes regular_ll template uses the WMO GRIB2 spherical Earth radius.
        grid,
        values.reshape(grid.ny, grid.nx),
    )


def _fixed_slabs(
    fields: Mapping[str, Sequence[str]],
    read: Callable[[str], bytes],
    cycle: datetime,
    grid: IconGrid,
    selector: _Field,
    land: _FloatArray,
    terrain: _FloatArray,
    process: int,
    top_interface: int,
) -> tuple[tuple[bytes, IconField], ...]:
    import eccodes as ec

    slabs = []
    previous: _FloatArray | None = None
    keys = (fields["FR_LAND"][0], fields["HSURF"][0], *fields["HHL"])
    for index, key in enumerate(keys):
        with icon_message(read(key), key) as gid:
            values = land if index == 0 else terrain
            if index >= 2:
                # Interfaces start at the recipe's first kept level; the last is the surface.
                level = top_interface + index - 2
                height = _weighted(_values(gid, grid, cycle, 0, process), grid.weights)
                if icon_field(gid) != selector or ec.codes_get_long(gid, "level") != level:
                    raise ValueError(f"Wrong ICON height interface {level}")
                if previous is None:
                    previous = height
                    continue
                if np.any(height >= previous):
                    raise ValueError("ICON height interfaces must descend toward the surface")
                values, previous = 0.5 * (previous + height), height
                ec.codes_set(gid, "scaledValueOfFirstFixedSurface", level - 1)
                ec.codes_set(gid, "typeOfSecondFixedSurface", 150)
                ec.codes_set(gid, "scaledValueOfSecondFixedSurface", level)
            slab = _slab(gid, grid, values)
            slab.values.setflags(write=False)
            # Keep only cropped data and a constant-size template for legacy GRIB output.
            ec.codes_set_values(gid, np.zeros(1))
            slabs.append((cast(bytes, ec.codes_get_message(gid)), slab))
    if previous is None or not np.allclose(previous, terrain, rtol=0.0, atol=0.25):
        raise ValueError("ICON bottom height interface disagrees with source terrain")
    return tuple(slabs)


def _ice_cover(gid: int, thickness: _FloatArray) -> _FloatArray:
    """Turn donor ice thickness into cover and relabel the message as cover."""
    import eccodes as ec

    # ICON v1 publishes ice thickness only; WPS SEAICE is cover. Each iced
    # donor is full cover, so the same-surface remap gives the iced share.
    # Partly iced sea cells therefore read as full cover (no FR_ICE on v1).
    if np.any(thickness < 0.0):
        raise ValueError("Negative ICON ice thickness")
    ec.codes_set(gid, "parameterNumber", 0)
    return (thickness > 0.0).astype(np.float64)


def _specific_humidity(
    gid: int, dewpoint: _FloatArray, pressure: _FloatArray | None
) -> _FloatArray:
    """Turn 2 m dewpoint into the specific humidity WPS reads and relabel the message."""
    import eccodes as ec

    if pressure is None:
        raise ValueError("ICON 2 m dewpoint requires surface pressure first")
    ec.codes_set(gid, "parameterCategory", 1)
    ec.codes_set(gid, "parameterNumber", 0)
    return icon_dewpoint_to_spfh_vec(dewpoint, pressure)


@dataclass(frozen=True)
class IconGribCutout:
    """Remapping weights and cropped immutable invariants for one DWD cycle."""

    _cutout: IconGrid
    _cycle: datetime
    _surface_weights: _FloatArray
    _soil_weights: _FloatArray
    _fixed: tuple[tuple[bytes, IconField], ...]
    _selectors: Mapping[str, _Field]
    _read_object: Callable[[str], bytes]
    _process: int

    @classmethod
    def from_native(
        cls,
        fields: Mapping[str, Sequence[str]],
        read_object: Callable[[str], bytes],
        cycle: datetime,
        bounds: tuple[float, float, float, float],
        spacing: float,
        selectors: Mapping[str, _Field],
        process: int,
        top_interface: int,
    ) -> IconGribCutout:
        """Read DWD invariant fields by object key and precompute interpolation weights."""
        lat_uuid, lat = _coordinates(
            fields["CLAT"][0], read_object, cycle, selectors["CLAT"], process
        )
        lon_uuid, lon = _coordinates(
            fields["CLON"][0], read_object, cycle, selectors["CLON"], process
        )
        if lat_uuid != lon_uuid or lat.shape != lon.shape or np.max(np.abs(lat)) > 90.0:
            raise ValueError("Mismatched ICON latitude and longitude grid")
        cutout = icon_grid(lat_uuid, lat, lon, bounds, spacing)
        land_key = fields["FR_LAND"][0]
        with icon_message(read_object(land_key), land_key) as gid:
            land = _values(gid, cutout, cycle, 0, process)
            if icon_field(gid) != selectors["FR_LAND"] or np.min(land) < 0.0 or np.max(land) > 1.0:
                raise ValueError("Invalid ICON land fraction")
            target_land = _weighted(land, cutout.weights) >= 0.5
        same_surface = (land >= 0.5) == target_land[:, None]
        surface_weights = masked_weights(cutout.weights, same_surface.astype(bool))
        soil_weights = masked_weights(cutout.weights, land > 0.0)
        terrain_key = fields["HSURF"][0]
        with icon_message(read_object(terrain_key), terrain_key) as gid:
            if icon_field(gid) != selectors["HSURF"]:
                raise ValueError("Invalid ICON terrain field")
            terrain = _weighted(_values(gid, cutout, cycle, 0, process), cutout.weights)
        return cls(
            cutout,
            cycle,
            surface_weights,
            soil_weights,
            _fixed_slabs(
                fields,
                read_object,
                cycle,
                cutout,
                selectors["HHL"],
                target_land.astype(np.float64),
                terrain,
                process,
                top_interface,
            ),
            selectors,
            read_object,
            process,
        )

    def write_hour(
        self,
        stream: BinaryIO,
        fields: Mapping[str, Sequence[str]],
        hour: int,
        top_pa: float,
    ) -> None:
        """Write a normalized WPS GRIB2 stream for one boundary hour."""
        import eccodes as ec

        for gid, slab in self._slabs(fields, hour, top_pa):
            ec.codes_set(gid, "indicatorOfUnitOfTimeRange", 0)
            ec.codes_set(gid, "forecastTime", hour * 60)
            stream.write(_encode(gid, self._cutout, slab.values.ravel()))

    def fields(
        self, fields: Mapping[str, Sequence[str]], hour: int, top_pa: float
    ) -> Iterator[IconField]:
        """Return a lazy iterator of remapped slabs for a boundary hour."""
        return (slab for _, slab in self._slabs(fields, hour, top_pa))

    def _slabs(
        self, fields: Mapping[str, Sequence[str]], hour: int, top_pa: float
    ) -> Iterator[tuple[int, IconField]]:

        for template, slab in self._fixed:
            with icon_message(template) as gid:
                yield gid, slab
        last_pressure: _FloatArray | None = None
        surface_pressure: _FloatArray | None = None
        for field, keys in fields.items():
            for key in keys:
                with icon_message(self._read_object(key), key) as gid:
                    if icon_field(gid) != self._selectors[field]:
                        raise ValueError(f"Wrong ICON GRIB2 selector for {field} at f{hour:03d}")
                    donors = _values(gid, self._cutout, self._cycle, hour, self._process)
                    if field == "H_ICE":
                        donors = _ice_cover(gid, donors)
                    weights = (
                        self._soil_weights
                        if field in {"T_SO", "W_SO"}
                        else self._surface_weights
                        if field in {"T_G", "H_SNOW", "W_SNOW", "H_ICE"}
                        else self._cutout.weights
                    )
                    values = _weighted(donors, weights)
                    if field == "PS":
                        surface_pressure = values
                    if field == "TD_2M":
                        values = _specific_humidity(gid, values, surface_pressure)
                    if field == "P":
                        valid = (
                            np.min(values) > 0.0 and np.max(values) < top_pa
                            if last_pressure is None
                            else np.all(values > last_pressure)
                        )
                        if not valid:
                            raise ValueError("ICON pressures must bracket model top and increase")
                        last_pressure = values
                    yield gid, _slab(gid, self._cutout, values)


__all__ = ["IconField", "IconGribCutout"]

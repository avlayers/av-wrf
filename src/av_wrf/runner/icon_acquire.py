"""Fetch and normalize native DWD ICON inputs for an existing av-wrf prep plan."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from functools import partial
from io import BytesIO
from pathlib import Path
from time import monotonic

import httpx

from av_wrf.codecs import IconGribCutout, verify_icon_object
from av_wrf.runner.bundle import LoadedBundle, load_forcing_plan
from av_wrf.runner.forcing_icon import (
    ICON_EU,
    ICON_GLOBAL,
    ICON_INPUT_SELECTORS,
    ICON_INVARIANT_FIELDS,
    ICON_MODELS,
    icon_input_metadata,
)
from av_wrf.runner.http_request import _request
from av_wrf.runner.icon_intermediate import write_icon_fields
from av_wrf.runner.mirrors import ForcingSubset
from av_wrf.runner.store import LocalFileStore, json_bytes, put_idempotent, sha256_hex

_WORKERS = 24
type _Bounds = tuple[float, float, float, float]
type _ObjectKeysByHour = dict[int, list[str]]


def _read_plan(
    plan_path: Path, config_root: Path
) -> tuple[LoadedBundle, datetime, _Bounds, _ObjectKeysByHour]:
    bundle, cycle, expected = load_forcing_plan(plan_path, config_root, ICON_EU, ICON_GLOBAL)
    bounds, groups = _icon_plan(expected)
    return bundle, cycle, bounds, groups


def _icon_plan(plan: ForcingSubset) -> tuple[_Bounds, _ObjectKeysByHour]:
    groups: _ObjectKeysByHour = {}
    for hour, keys in plan["file_keys"].items():
        if isinstance(keys, str):
            raise ValueError("Expected an ICON object inventory per boundary hour")
        groups[int(hour)] = keys
    west, south, east, north = plan["bbox_wsen_deg"]
    return (west, south, east, north), groups


def _has_grib2_frame(raw: bytes) -> bool:
    # DWD serves one field per object. Section 2 is optional.
    # https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/
    if (
        len(raw) < 20
        or not raw.startswith(b"GRIB")
        or raw[7] != 2
        or int.from_bytes(raw[8:16], "big") != len(raw)
        or not raw.endswith(b"7777")
    ):
        return False
    offset, end = 16, len(raw) - 4
    for section, minimum in ((1, 21), (2, 5), (3, 14), (4, 9), (5, 11), (6, 6), (7, 5)):
        if offset + 5 > end:
            return False
        number = raw[offset + 4]
        if section == 2 and number == 3:
            continue
        size = int.from_bytes(raw[offset : offset + 4], "big")
        if number != section or not minimum <= size <= end - offset:
            return False
        offset += size
    return offset == end


def _download(
    cycle: datetime,
    key: str,
    *,
    client: httpx.Client,
    mirrors: tuple[str, ...],
    cache: LocalFileStore,
    root: Path,
) -> tuple[str, str]:
    if (root / key).is_file():
        raw = cache.get_bytes(key)
        if raw is None or not _has_grib2_frame(raw):
            raise ValueError(f"Missing or malformed cached ICON object: {key}")
        verify_icon_object(raw, key, cycle, *icon_input_metadata(key))
        return key, sha256_hex(raw)
    last_error: httpx.HTTPError | ValueError | None = None
    for mirror in mirrors:
        url = f"{mirror.rstrip('/')}/{key}"
        try:
            raw = _request(client, "GET", url).content
            if not _has_grib2_frame(raw):
                raise ValueError(f"Expected one complete DWD GRIB2 message from {url}")
            verify_icon_object(raw, key, cycle, *icon_input_metadata(key))
        except (httpx.HTTPError, ValueError) as exc:
            last_error = exc
            continue
        return key, put_idempotent(cache, key, raw)
    raise RuntimeError(f"ICON forcing object unavailable: {key}") from last_error


def _fetch_all(
    pool: ThreadPoolExecutor, fetch: Callable[[str], tuple[str, str]], keys: list[str]
) -> dict[str, str]:
    # The job log streams stderr, so a prepare that hits its cap shows how far DWD got.
    shas: dict[str, str] = {}
    step, started = max(1, len(keys) // 10), monotonic()
    # Count in completion order; one slow early key must not hide later downloads.
    futures = [pool.submit(fetch, key) for key in keys]
    try:
        for done, future in enumerate(as_completed(futures), 1):
            key, sha = future.result()
            shas[key] = sha
            if done % step == 0 or done == len(keys):
                line = f"ICON objects {done}/{len(keys)} in {monotonic() - started:.0f} s"
                print(line, file=sys.stderr, flush=True)
    except BaseException:
        # Fail fast like Executor.map: drop queued downloads instead of draining them.
        for pending in futures:
            pending.cancel()
        raise
    return shas


def _group_keys(keys: Iterable[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        grouped[key.split("/", 4)[3]].append(key)
    return grouped


def _assemble(
    bundle: LoadedBundle,
    cycle: datetime,
    bounds: _Bounds,
    keys_by_hour: _ObjectKeysByHour,
    cache_root: Path,
    out: Path,
    workers: int,
    *,
    grib: bool = False,
) -> dict[int, str]:
    source = bundle.primary_source
    fixed_fields = {
        field: keys
        for field, keys in _group_keys(next(iter(keys_by_hour.values()))).items()
        if field in ICON_INVARIANT_FIELDS
    }
    fixed_set = {key for keys in fixed_fields.values() for key in keys}
    model = ICON_MODELS[next(iter(fixed_set)).split("/")[1]]
    hourly_keys = [key for keys in keys_by_hour.values() for key in keys if key not in fixed_set]
    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    cache = LocalFileStore(cache_root)
    raw_shas: dict[str, str] = {}

    def read_object(key: str) -> bytes:
        raw = cache.get_bytes(key)
        # Admission decoded these exact bytes; a hash fence rejects cache replacement.
        if raw is None or sha256_hex(raw) != raw_shas.get(key):
            raise ValueError(f"Cached ICON object changed after admission: {key}")
        return raw

    with httpx.Client(limits=limits, timeout=30) as client, ThreadPoolExecutor(workers) as pool:
        fetch = partial(
            _download, cycle, client=client, mirrors=source.mirrors, cache=cache, root=cache_root
        )
        raw_shas.update(_fetch_all(pool, fetch, sorted(fixed_set)))
        cutout = IconGribCutout.from_native(
            fixed_fields,
            read_object,
            cycle,
            bounds,
            source.grid_spacing_deg,
            ICON_INPUT_SELECTORS,
            model.process,
            model.levels.start,
        )
        raw_shas.update(_fetch_all(pool, fetch, hourly_keys))
    prefix = f"{model.path}.{cycle:%Y%m%d%H}"
    return _write_outputs(
        bundle, prefix, cycle, keys_by_hour, fixed_set, cutout, raw_shas, out, grib
    )


def _write_outputs(
    bundle: LoadedBundle,
    prefix: str,
    cycle: datetime,
    keys_by_hour: _ObjectKeysByHour,
    fixed_set: set[str],
    cutout: IconGribCutout,
    raw_shas: dict[str, str],
    out: Path,
    grib: bool,
) -> dict[int, str]:
    dest = LocalFileStore(out)
    files: dict[int, str] = {}
    normalized_shas: dict[str, str] = {}
    for hour, keys in keys_by_hour.items():
        fields = _group_keys(key for key in keys if key not in fixed_set)
        stream = BytesIO()
        if grib:
            cutout.write_hour(stream, fields, hour, bundle.domain.p_top_pa)
            name = f"{prefix}.f{hour:03d}.grib2"
        else:
            name = f"FILE:{cycle + timedelta(hours=hour):%Y-%m-%d_%H}"
            write_icon_fields(cutout, fields, stream, cycle, hour, bundle.domain.p_top_pa)
        normalized_shas[name] = put_idempotent(dest, name, stream.getvalue())
        files[hour] = name
    inventory = {
        "forcing_cycle_utc": cycle.isoformat(),
        "source_sha256s": raw_shas,
        "normalized_sha256s": normalized_shas,
    }
    put_idempotent(dest, f"{prefix}.sources-f{max(keys_by_hour):03d}.json", json_bytes(inventory))
    return files


def main(argv: list[str] | None = None) -> int:
    """Print the normalized hour-to-filename inventory for forcing-manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="Path to forcing_subset.json")
    parser.add_argument("--config-dir", type=Path, default=Path("config"))
    parser.add_argument("--cache", type=Path, required=True, help="Retain DWD source objects here")
    parser.add_argument("--grib-dir", type=Path, required=True, help="Write normalized GRIB2 here")
    parser.add_argument("--workers", type=int, default=_WORKERS, help="Concurrent DWD downloads")
    parser.add_argument("--through-hour", type=int, help="Last boundary lead for a smoke run")
    parser.add_argument("--grib", action="store_true", help="Write historical normalized GRIB2")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    bundle, cycle, bounds, keys_by_hour = _read_plan(args.plan, args.config_dir)
    if args.through_hour is not None:
        keys_by_hour = {
            hour: keys for hour, keys in keys_by_hour.items() if hour <= args.through_hour
        }
        if not keys_by_hour:
            parser.error("--through-hour precedes the first required forecast hour")
    files = _assemble(
        bundle, cycle, bounds, keys_by_hour, args.cache, args.grib_dir, args.workers, grib=args.grib
    )
    print(json.dumps(files))
    return 0


__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())

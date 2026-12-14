"""Bounded upstream cycle and abandoned-attempt pruning with latest.json preservation."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from av_wrf.contracts import parse_iso_utc
from av_wrf.runner.s3 import StoredObject
from av_wrf.runner.store import ObjectStore, published_cycle_prefix

DEFAULT_RETENTION_DAYS = 7
MIN_CYCLE_EXEMPT_HOURS = 48
DEFAULT_ATTEMPT_GRACE_HOURS = 6
DEFAULT_MAX_PRUNE_CYCLES = 8
DEFAULT_MAX_PRUNE_ATTEMPTS = 16

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PruneReport:
    """Summary of an upstream pruning pass (live or dry-run)."""

    model_id: str
    dry_run: bool
    kept_cycles: tuple[str, ...]
    pruned_cycles: tuple[str, ...]
    deferred_cycles: tuple[str, ...]
    pruned_attempts: tuple[str, ...]
    deleted_objects: int


def _parse_cycle_partition(date_part: str, hour_part: str) -> tuple[str, datetime] | None:
    if (
        len(date_part) != 8
        or len(hour_part) != 2
        or not (date_part.isascii() and date_part.isdecimal())
        or not (hour_part.isascii() and hour_part.isdecimal())
    ):
        return None
    try:
        dt = datetime.strptime(f"{date_part}/{hour_part}", "%Y%m%d/%H").replace(tzinfo=UTC)
    except ValueError:
        return None
    return f"{date_part}/{hour_part}", dt


def parse_latest_pointer(raw: bytes, model_id: str) -> tuple[datetime, str, str]:
    """Validate latest.json bytes and return (publish_origin_utc, cycle_partition, ready_key)."""
    doc = json.loads(raw)
    origin = doc.get("publish_origin_utc") if isinstance(doc, dict) else None
    if not isinstance(origin, str):
        raise ValueError("Invalid publish origin in latest.json")
    timestamp = parse_iso_utc(origin)
    partition = timestamp.strftime("%Y%m%d/%H")
    key = f"{published_cycle_prefix(model_id, partition)}/_ready.json"
    if (doc.get("model_id"), doc.get("cycle_partition"), doc.get("ready_key")) != (
        model_id,
        partition,
        key,
    ):
        raise ValueError("Invalid cycle identity in latest.json")
    return timestamp, partition, key


def _latest_cycle_partition(store: ObjectStore, model_id: str) -> str | None:
    raw = store.get_bytes(f"upstream/{model_id}/latest.json")
    return None if raw is None else parse_latest_pointer(raw, model_id)[1]


def _collect_cycles(
    objects: tuple[StoredObject, ...], model_id: str
) -> tuple[dict[str, list[StoredObject]], dict[str, datetime]]:
    model_prefix = f"upstream/{model_id}/"
    cycles: dict[str, list[StoredObject]] = {}
    cycle_times: dict[str, datetime] = {}
    for obj in objects:
        if not obj.key.startswith(model_prefix):
            continue
        parts = obj.key.removeprefix(model_prefix).split("/")
        # Skip latest.json and any non-cycle top-level object under upstream/<model>/.
        if len(parts) < 3:
            continue
        parsed = _parse_cycle_partition(parts[0], parts[1])
        if parsed is None:
            continue
        partition, cycle_dt = parsed
        cycles.setdefault(partition, []).append(obj)
        cycle_times[partition] = cycle_dt
    return cycles, cycle_times


def _delete_cycle_objects(
    store: ObjectStore, cycle_prefix: str, objs: list[StoredObject], *, dry_run: bool
) -> int:
    ready_key = f"{cycle_prefix}/_ready.json"
    keys = [obj.key for obj in objs]
    has_ready = ready_key in keys
    other_keys = [key for key in keys if key != ready_key]
    if not dry_run:
        with store.cycle_lock(cycle_prefix):
            # Delete _ready.json first so no consumer can discover a half-deleted cycle.
            if has_ready:
                store.delete_objects((ready_key,))
            if other_keys:
                store.delete_objects(other_keys)
    return len(keys)


def _referenced_attempt_prefix(store: ObjectStore, cycle_prefix: str) -> tuple[bool, str | None]:
    raw = store.get_bytes(f"{cycle_prefix}/_ready.json")
    if raw is None:
        return True, None
    try:
        doc = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _LOGGER.warning(
            "Skipping attempt sweep in %s due to unreadable _ready.json: %s", cycle_prefix, exc
        )
        return False, None
    relpath = doc.get("zarr_relpath") if isinstance(doc, dict) else None
    if not isinstance(relpath, str):
        _LOGGER.warning("Skipping attempt sweep in %s due to invalid _ready.json", cycle_prefix)
        return False, None
    if not relpath.startswith("attempts/"):
        return True, None
    parts = relpath.split("/")
    if len(parts) < 3 or not parts[1] or not parts[2]:
        return False, None
    return True, f"{cycle_prefix}/attempts/{parts[1]}/{parts[2]}"


def _group_cycle_attempts(
    cycle_prefix: str, objs: list[StoredObject]
) -> dict[str, list[StoredObject]]:
    attempts_root = f"{cycle_prefix}/attempts/"
    by_attempt: dict[str, list[StoredObject]] = {}
    for obj in objs:
        if not obj.key.startswith(attempts_root):
            continue
        parts = obj.key.removeprefix(attempts_root).split("/")
        if len(parts) >= 3 and parts[0] and parts[1]:
            by_attempt.setdefault(f"{attempts_root}{parts[0]}/{parts[1]}", []).append(obj)
    return by_attempt


def _sweep_abandoned_attempts(
    store: ObjectStore,
    model_id: str,
    kept_cycles: list[str],
    cycles: dict[str, list[StoredObject]],
    *,
    now: datetime,
    grace: timedelta,
    max_delete_attempts: int,
    dry_run: bool,
) -> tuple[list[str], int]:
    model_prefix = f"upstream/{model_id}/"
    pruned: list[str] = []
    deleted = 0
    for partition in kept_cycles:
        if len(pruned) >= max_delete_attempts:
            break
        cycle_prefix = published_cycle_prefix(model_id, partition)
        by_attempt = _group_cycle_attempts(cycle_prefix, cycles[partition])
        if not by_attempt:
            continue
        ok, active = _referenced_attempt_prefix(store, cycle_prefix)
        if not ok:
            continue
        for attempt_prefix, attempt_objs in sorted(by_attempt.items()):
            if len(pruned) >= max_delete_attempts:
                break
            newest = max(obj.last_modified_utc for obj in attempt_objs)
            # Protect referenced attempts and in-flight/clock-skewed writes inside the grace period.
            if attempt_prefix == active or now - newest < grace:
                continue
            if not dry_run:
                store.delete_objects([obj.key for obj in attempt_objs])
            pruned.append(attempt_prefix.removeprefix(model_prefix))
            deleted += len(attempt_objs)
    return pruned, deleted


def _log_prune_report(report: PruneReport) -> PruneReport:
    _LOGGER.info(
        "Upstream prune (%s) for %s: kept=%d pruned_cycles=%d deferred=%d "
        "pruned_attempts=%d objects=%d",
        "dry-run" if report.dry_run else "live",
        report.model_id,
        len(report.kept_cycles),
        len(report.pruned_cycles),
        len(report.deferred_cycles),
        len(report.pruned_attempts),
        report.deleted_objects,
    )
    return report


def prune_published_cycles(
    store: ObjectStore,
    model_id: str,
    *,
    now_utc_iso: str | None = None,
    exempt_cycle: str | None = None,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    max_delete_cycles: int = DEFAULT_MAX_PRUNE_CYCLES,
    attempt_grace_hours: int = DEFAULT_ATTEMPT_GRACE_HOURS,
    max_delete_attempts: int = DEFAULT_MAX_PRUNE_ATTEMPTS,
    dry_run: bool = False,
) -> PruneReport:
    """Prune expired upstream/<model>/YYYYMMDD/HH/ partitions and abandoned attempt prefixes."""
    if min(retention_days, attempt_grace_hours, max_delete_cycles, max_delete_attempts) < 0:
        raise ValueError("Retention, grace, and prune batch limits must be non-negative")
    now = datetime.now(UTC) if now_utc_iso is None else parse_iso_utc(now_utc_iso)
    # Never delete latest.json's target or any cycle younger than 48 h.
    cutoff = min(
        now - timedelta(days=retention_days), now - timedelta(hours=MIN_CYCLE_EXEMPT_HOURS)
    )
    exempt = {p for p in (_latest_cycle_partition(store, model_id), exempt_cycle) if p is not None}
    cycles, cycle_times = _collect_cycles(store.list_prefix(f"upstream/{model_id}"), model_id)
    kept = [p for p in sorted(cycles) if p in exempt or cycle_times[p] >= cutoff]
    expired = [p for p in sorted(cycles) if p not in exempt and cycle_times[p] < cutoff]
    to_prune, deferred = expired[:max_delete_cycles], expired[max_delete_cycles:]
    deleted = sum(
        _delete_cycle_objects(
            store, published_cycle_prefix(model_id, p), cycles[p], dry_run=dry_run
        )
        for p in to_prune
    )
    pruned_attempts, attempt_objs = _sweep_abandoned_attempts(
        store,
        model_id,
        kept,
        cycles,
        now=now,
        grace=timedelta(hours=attempt_grace_hours),
        max_delete_attempts=max_delete_attempts,
        dry_run=dry_run,
    )
    return _log_prune_report(
        PruneReport(
            model_id=model_id,
            dry_run=dry_run,
            kept_cycles=tuple(kept),
            pruned_cycles=tuple(to_prune),
            deferred_cycles=tuple(deferred),
            pruned_attempts=tuple(pruned_attempts),
            deleted_objects=deleted + attempt_objs,
        )
    )


def prune_published_cycles_safe(
    store: ObjectStore,
    model_id: str,
    *,
    now_utc_iso: str | None = None,
    exempt_cycle: str | None = None,
    dry_run: bool = False,
    on_prune: Callable[[PruneReport], None] | None = None,
) -> PruneReport | None:
    """Run upstream pruning and log a warning without failing an already-published cycle."""
    try:
        report = prune_published_cycles(
            store,
            model_id,
            now_utc_iso=now_utc_iso,
            exempt_cycle=exempt_cycle,
            dry_run=dry_run,
        )
    except Exception as exc:
        _LOGGER.warning("Upstream pruning failed for %s: %s", model_id, exc)
        return None
    if on_prune is not None:
        on_prune(report)
    return report


__all__ = [
    "DEFAULT_ATTEMPT_GRACE_HOURS",
    "DEFAULT_MAX_PRUNE_ATTEMPTS",
    "DEFAULT_MAX_PRUNE_CYCLES",
    "DEFAULT_RETENTION_DAYS",
    "MIN_CYCLE_EXEMPT_HOURS",
    "PruneReport",
    "parse_latest_pointer",
    "prune_published_cycles",
    "prune_published_cycles_safe",
]

"""Upstream cycle pruning guardrails, abandoned-attempt sweeps, and S3 listing/deletion."""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import boto3
import pytest
from botocore.stub import Stubber

from av_wrf.runner import (
    LocalFileStore,
    PruneReport,
    json_bytes,
    load_bundle,
    prune_published_cycles,
    publish_cycle_receipt,
    published_cycle_prefix,
)
from av_wrf.runner.s3 import S3Config, S3Store
from tests.integration import stage_sparse_config
from tests.integration.test_publish_recovery import ROOT, _stage_attempt_with_t2


def _seed_cycle(
    store: LocalFileStore,
    model_id: str,
    partition: str,
    *,
    zarr_relpath: str = "forecast.zarr",
    extra_keys: tuple[str, ...] = (),
) -> str:
    prefix = published_cycle_prefix(model_id, partition)
    ready_doc = {
        "model_id": model_id,
        "cycle_partition": partition,
        "zarr_relpath": zarr_relpath,
    }
    store.put_if_absent(f"{prefix}/_ready.json", json_bytes(ready_doc))
    store.put_if_absent(f"{prefix}/{zarr_relpath}/zarr.json", b"{}\n")
    store.put_if_absent(f"{prefix}/{zarr_relpath}/c/0", b"chunk")
    for rel in extra_keys:
        store.put_if_absent(f"{prefix}/{rel}", b"extra")
    return prefix


def _write_latest(store: LocalFileStore, model_id: str, partition: str) -> None:
    dt = datetime.strptime(partition, "%Y%m%d/%H").replace(tzinfo=UTC)
    doc = {
        "model_id": model_id,
        "cycle_partition": partition,
        "publish_origin_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ready_key": f"{published_cycle_prefix(model_id, partition)}/_ready.json",
    }
    store.compare_and_swap(f"upstream/{model_id}/latest.json", json_bytes(doc), None)


def test_latest_and_recent_48h_exemptions_and_ready_first_order(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path)
    model = "wrf-test"
    now_iso = "2026-11-12T12:00:00Z"
    # Paused domain: latest.json points to a 20-day-old cycle, which must stay intact.
    _seed_cycle(store, model, "20261023/00")
    _write_latest(store, model, "20261023/00")
    _seed_cycle(store, model, "20261101/00")
    _seed_cycle(store, model, "20261111/00")  # < 48h old

    deleted_batches: list[tuple[str, ...]] = []
    real_delete = store.delete_objects

    def record_delete(keys: object) -> None:
        assert isinstance(keys, (list, tuple))
        batch = tuple(str(k) for k in keys)
        deleted_batches.append(batch)
        real_delete(batch)

    with patch.object(store, "delete_objects", side_effect=record_delete):
        # Even with retention_days=0, < 48h and latest.json cycles are unconditionally exempt.
        report = prune_published_cycles(store, model, now_utc_iso=now_iso, retention_days=0)

    assert report.pruned_cycles == ("20261101/00",)
    assert report.kept_cycles == ("20261023/00", "20261111/00")
    assert report.deleted_objects == 3
    # _ready.json must be deleted in its own batch strictly before payload chunks.
    assert deleted_batches[0] == (f"upstream/{model}/20261101/00/_ready.json",)
    assert all(not k.endswith("_ready.json") for k in deleted_batches[1])
    assert store.get_bytes(f"upstream/{model}/latest.json") is not None
    assert store.get_bytes(f"upstream/{model}/20261023/00/_ready.json") is not None
    assert store.get_bytes(f"upstream/{model}/20261111/00/_ready.json") is not None


def test_bounded_delete_cap_and_dry_run(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    store = LocalFileStore(tmp_path)
    model = "wrf-test"
    for day in range(1, 7):
        _seed_cycle(store, model, f"202610{day:02d}/00")
    _seed_cycle(store, model, "20261112/00")
    _write_latest(store, model, "20261112/00")

    caplog.set_level(logging.INFO)
    dry = prune_published_cycles(
        store,
        model,
        now_utc_iso="2026-11-12T12:00:00Z",
        max_delete_cycles=2,
        dry_run=True,
    )
    assert dry.dry_run is True
    assert dry.pruned_cycles == ("20261001/00", "20261002/00")
    assert len(dry.deferred_cycles) == 4
    assert dry.deleted_objects == 6
    assert "dry-run" in caplog.text
    for day in range(1, 7):
        assert store.get_bytes(f"upstream/{model}/202610{day:02d}/00/_ready.json") is not None

    live = prune_published_cycles(
        store, model, now_utc_iso="2026-11-12T12:00:00Z", max_delete_cycles=2
    )
    assert live.pruned_cycles == ("20261001/00", "20261002/00")
    assert len(live.deferred_cycles) == 4
    assert store.list_prefix(f"upstream/{model}/20261001/00") == ()
    assert store.list_prefix(f"upstream/{model}/20261002/00") == ()
    assert store.get_bytes(f"upstream/{model}/20261003/00/_ready.json") is not None


def test_abandoned_attempts_sweep_respects_referenced_and_grace_period(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path)
    model = "wrf-test"
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    active_rel = "attempts/att-ok/sha-ok/forecast.zarr"
    stale_rel = "attempts/att-fail/sha-old/forecast.zarr/zarr.json"
    fresh_rel = "attempts/att-live/sha-new/forecast.zarr/zarr.json"
    prefix = _seed_cycle(
        store,
        model,
        "20261110/00",
        zarr_relpath=active_rel,
        extra_keys=(stale_rel, fresh_rel),
    )
    # Also seed an unpromoted cycle (no _ready.json) with an abandoned attempt.
    unpromoted_key = (
        f"upstream/{model}/20261111/00/attempts/att-dead/sha-dead/forecast.zarr/zarr.json"
    )
    store.put_if_absent(unpromoted_key, b"{}\n")

    old_ts = (now - timedelta(hours=12)).timestamp()
    fresh_ts = (now - timedelta(hours=1)).timestamp()
    for rel in (f"{active_rel}/zarr.json", f"{active_rel}/c/0", stale_rel):
        os.utime(tmp_path / prefix / rel, (old_ts, old_ts))
    os.utime(tmp_path / unpromoted_key, (old_ts, old_ts))
    os.utime(tmp_path / prefix / fresh_rel, (fresh_ts, fresh_ts))

    report = prune_published_cycles(
        store, model, now_utc_iso="2026-11-12T12:00:00Z", attempt_grace_hours=6
    )
    assert report.pruned_cycles == ()
    assert report.pruned_attempts == (
        "20261110/00/attempts/att-fail/sha-old",
        "20261111/00/attempts/att-dead/sha-dead",
    )
    assert store.get_bytes(f"{prefix}/{active_rel}/zarr.json") is not None
    assert store.get_bytes(f"{prefix}/{fresh_rel}") is not None
    assert store.get_bytes(f"{prefix}/{stale_rel}") is None
    assert store.get_bytes(unpromoted_key) is None


def test_pruning_failure_logs_warning_without_failing_publish(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = tmp_path / "cfg"
    product = stage_sparse_config(ROOT / "config", cfg)
    bundle = load_bundle(cfg, product)
    hour = bundle.product.publish_origin_hour_utc
    origin = f"2026-11-12T{hour:02d}:00:00Z"
    stage, dst = LocalFileStore(tmp_path / "stage"), LocalFileStore(tmp_path / "dst")
    part = _stage_attempt_with_t2(cfg, stage, bundle, origin, "att-01", 290.0)
    reports: list[PruneReport] = []

    caplog.set_level(logging.WARNING)
    with patch.object(dst, "list_prefix", side_effect=OSError("transient R2 list failure")):
        receipt = publish_cycle_receipt(
            cfg,
            dst,
            product_id=product,
            cycle_partition=part,
            attempt_id="att-01",
            bundle=bundle,
            stage_store=stage,
            now_utc_iso=origin,
            on_prune=reports.append,
        )
    assert receipt.cycle_partition == part
    assert reports == []
    assert dst.get_bytes(f"upstream/{bundle.product.model_id}/latest.json") is not None
    assert "Upstream pruning failed" in caplog.text


def test_s3_store_list_prefix_pagination_and_delete_objects() -> None:
    client = boto3.client(
        "s3", region_name="us-east-1", aws_access_key_id="a", aws_secret_access_key="b"
    )
    store = S3Store(
        "s3://bucket/root",
        S3Config("https://storage.example", "auto", "a", "b"),
        client=client,
    )
    t1 = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 11, 2, 0, 0, tzinfo=UTC)
    with Stubber(client) as stub:
        stub.add_response(
            "list_objects_v2",
            {
                "IsTruncated": True,
                "NextContinuationToken": "tok-2",
                "Contents": [
                    {"Key": "root/upstream/m/20261101/00/_ready.json", "LastModified": t1}
                ],
            },
            {"Bucket": "bucket", "Prefix": "root/upstream/m/"},
        )
        stub.add_response(
            "list_objects_v2",
            {
                "IsTruncated": False,
                "Contents": [
                    {
                        "Key": "root/upstream/m/20261101/00/forecast.zarr/zarr.json",
                        "LastModified": t2,
                    }
                ],
            },
            {"Bucket": "bucket", "Prefix": "root/upstream/m/", "ContinuationToken": "tok-2"},
        )
        stub.add_response(
            "delete_object",
            {},
            {"Bucket": "bucket", "Key": "root/upstream/m/20261101/00/_ready.json"},
        )
        stub.add_response(
            "delete_objects",
            {"Deleted": []},
            {
                "Bucket": "bucket",
                "Delete": {
                    "Objects": [
                        {"Key": "root/upstream/m/20261101/00/a"},
                        {"Key": "root/upstream/m/20261101/00/b"},
                    ],
                    "Quiet": True,
                },
            },
        )
        objs = store.list_prefix("upstream/m")
        assert [(o.key, o.last_modified_utc) for o in objs] == [
            ("upstream/m/20261101/00/_ready.json", t1),
            ("upstream/m/20261101/00/forecast.zarr/zarr.json", t2),
        ]
        store.delete_objects(("upstream/m/20261101/00/_ready.json",))
        store.delete_objects(("upstream/m/20261101/00/a", "upstream/m/20261101/00/b"))
        stub.assert_no_pending_responses()
    store.close()

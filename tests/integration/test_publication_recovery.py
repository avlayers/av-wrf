"""Committed-cycle recovery validation without native recomputation."""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from scripts.forecast_select import cycle_published

from av_wrf.contracts import (
    DiagnosticsReceipt,
    ReadyReceipt,
    format_iso_utc,
    parse_iso_utc,
)
from av_wrf.core import published_grid_shape, resolve_cycle_window
from av_wrf.runner import (
    LoadedBundle,
    LocalFileStore,
    advance_committed_latest,
    json_bytes,
    load_bundle,
    load_run_lock,
    publish_cycle_receipt,
    published_cycle_prefix,
    recover_committed_cycle,
)
from av_wrf.runner.post import _same_diagnostics_physics
from tests.integration import stage_sparse_config
from tests.integration.test_publish_recovery import _stage_attempt_with_t2

CONFIG = Path(__file__).resolve().parents[2] / "config"


type _Published = tuple[Path, LoadedBundle, LocalFileStore, str, ReadyReceipt]


def _published_fixture(tmp_path: Path) -> _Published:
    cfg = tmp_path / "cfg"
    product_id = stage_sparse_config(CONFIG, cfg)
    bundle = load_bundle(cfg, product_id)
    store = LocalFileStore(tmp_path / "store")
    origin = f"2026-11-12T{bundle.product.publish_origin_hour_utc:02d}:00:00Z"
    part = _stage_attempt_with_t2(
        cfg, store, bundle, origin, "att-recover", 285.0, post_oci_digest="sha256:" + "c" * 64
    )
    receipt = publish_cycle_receipt(
        cfg,
        store,
        product_id=product_id,
        cycle_partition=part,
        attempt_id="att-recover",
        bundle=bundle,
        now_utc_iso="2026-11-12T00:30:00Z",
    )
    return cfg, bundle, store, part, receipt


@pytest.fixture(scope="module")
def pristine_cycle(tmp_path_factory: pytest.TempPathFactory) -> _Published:
    return _published_fixture(tmp_path_factory.mktemp("recovery"))


@pytest.fixture
def published(tmp_path: Path, pristine_cycle: _Published) -> _Published:
    # Faults corrupt receipts and delete shards, so each recovery gets a private store.
    cfg, bundle, _, part, receipt = pristine_cycle
    root = shutil.copytree(cfg.parent / "store", tmp_path / "store")
    return cfg, bundle, LocalFileStore(root), part, receipt


def _ready_key(receipt: ReadyReceipt) -> str:
    return f"{published_cycle_prefix(receipt.model_id, receipt.cycle_partition)}/_ready.json"


def _latest_key(receipt: ReadyReceipt) -> str:
    return f"upstream/{receipt.model_id}/latest.json"


def test_recover_absent_returns_none(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    product_id = stage_sparse_config(CONFIG, cfg)
    bundle = load_bundle(cfg, product_id)
    store = LocalFileStore(tmp_path / "empty")
    origin = f"2026-11-12T{bundle.product.publish_origin_hour_utc:02d}:00:00Z"
    window = resolve_cycle_window(bundle.product, bundle.output, origin)
    assert recover_committed_cycle(store, bundle, window.cycle_partition) is None


def test_recover_missing_diagnostics_is_not_absent(published: _Published) -> None:
    _, bundle, store, part, receipt = published
    diag_key = f"{published_cycle_prefix(receipt.model_id, part)}/_diagnostics.json"
    raw = store.get_bytes(diag_key)
    assert raw is not None
    store.delete_prefix(diag_key)
    before = store.get_bytes(_latest_key(receipt))
    with pytest.raises((FileNotFoundError, ValueError)):
        recover_committed_cycle(store, bundle, part, publish_origin_utc=receipt.publish_origin_utc)
    assert store.get_bytes(_latest_key(receipt)) == before


def test_recover_missing_shard_is_not_absent(published: _Published) -> None:
    _, bundle, store, part, receipt = published
    shard_key = f"{published_cycle_prefix(receipt.model_id, part)}/{receipt.zarr_relpath}"
    shard_key = f"{shard_key}/{receipt.shard_sha256s[0][0]}"
    raw = store.get_bytes(shard_key)
    assert raw is not None
    store.delete_prefix(shard_key)
    before = store.get_bytes(_latest_key(receipt))
    with pytest.raises((FileNotFoundError, ValueError)):
        recover_committed_cycle(store, bundle, part, publish_origin_utc=receipt.publish_origin_utc)
    assert store.get_bytes(_latest_key(receipt)) == before


def test_recover_corrupt_ready_is_not_absent(published: _Published) -> None:
    _, bundle, store, part, receipt = published
    key = _ready_key(receipt)
    _, token = store.get_with_token(key)
    assert token is not None
    store.compare_and_swap(key, b"{}", token)
    before = store.get_bytes(_latest_key(receipt))
    with pytest.raises((FileNotFoundError, ValueError)):
        recover_committed_cycle(store, bundle, part, publish_origin_utc=receipt.publish_origin_utc)
    assert store.get_bytes(_latest_key(receipt)) == before


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("config_sha256", "wrong"),
        ("forcing_profile_id", "wrong"),
        ("model_id", "wrong"),
        ("cycle_partition", "20261112/01"),
        ("publish_origin_utc", "2026-11-12T01:00:00Z"),
        ("grid", {"dx_m": 1}),
        ("exported_levels_k", 1),
        ("lead_hours", (999,)),
        ("valid_times_utc", ("2026-11-12T01:00:00Z",)),
        ("window_starts_utc", ("2026-11-12T01:00:00Z",)),
        ("window_ends_utc", ("2026-11-12T01:00:00Z",)),
        ("field_names", ("wrong-field",)),
        ("oci_digest", "sha256:not-a-digest"),
        ("zarr_relpath", "wrong.zarr"),
        ("diagnostics_sha256", "0" * 64),
        ("shard_sha256s", (("wrong", "0" * 64),)),
    ),
)
def test_recover_rejects_metadata_mutations(
    published: _Published, field: str, value: object
) -> None:
    _, bundle, store, part, receipt = published
    key = _ready_key(receipt)
    _, token = store.get_with_token(key)
    assert token is not None
    mutated = ReadyReceipt.from_doc({**receipt.to_doc(), field: value})
    store.compare_and_swap(key, json_bytes(mutated.to_doc()), token)
    before = store.get_bytes(_latest_key(receipt))
    with pytest.raises((FileNotFoundError, ValueError)):
        recover_committed_cycle(store, bundle, part, publish_origin_utc=receipt.publish_origin_utc)
    assert store.get_bytes(_latest_key(receipt)) == before


def test_recover_valid_fixture_returns_current(published: _Published) -> None:
    _, bundle, store, part, receipt = published
    before = store.get_bytes(_latest_key(receipt))
    result = recover_committed_cycle(
        store,
        bundle,
        part,
        publish_origin_utc=receipt.publish_origin_utc,
        now_utc_iso="2026-11-12T00:30:00Z",
    )
    assert result is not None
    recovered, latest = result
    assert recovered.attempt_id == receipt.attempt_id
    assert latest == "current"
    assert store.get_bytes(_latest_key(receipt)) == before


def test_gate_restores_a_pointer_lost_after_ready(published: _Published) -> None:
    _, bundle, store, _, receipt = published
    before = store.get_bytes(_latest_key(receipt))
    store.delete_prefix(_latest_key(receipt))
    now = "2026-11-12T00:30:00Z"
    assert advance_committed_latest(store, bundle, receipt, now_utc_iso=now) == "advanced"
    assert store.get_bytes(_latest_key(receipt)) == before
    assert advance_committed_latest(store, bundle, receipt, now_utc_iso=now) == "current"


def test_gate_repairs_a_lagging_pointer(
    published: _Published, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, bundle, store, _, receipt = published
    before = store.get_bytes(_latest_key(receipt))
    # The pointer still names the previous day's cycle.
    key = _latest_key(receipt)
    _, token = store.get_with_token(key)
    prior_origin = parse_iso_utc(receipt.publish_origin_utc) - timedelta(days=1)
    prior = prior_origin.strftime("%Y%m%d/%H")
    stale = {
        "model_id": receipt.model_id,
        "cycle_partition": prior,
        "publish_origin_utc": format_iso_utc(prior_origin),
        "ready_key": f"{published_cycle_prefix(receipt.model_id, prior)}/_ready.json",
    }
    store.compare_and_swap(key, json_bytes(stale), token)

    def at_publish_time(
        store_: LocalFileStore, bundle_: LoadedBundle, receipt_: ReadyReceipt
    ) -> str:
        now = "2026-11-12T00:30:00Z"
        return advance_committed_latest(store_, bundle_, receipt_, now_utc_iso=now)

    with patch("scripts.forecast_select.advance_committed_latest", side_effect=at_publish_time):
        assert cycle_published(
            cfg,
            bundle.product.product_id,
            receipt.publish_origin_utc,
            (tmp_path / "store").as_uri(),
        )
    assert store.get_bytes(_latest_key(receipt)) == before
    out = capsys.readouterr()
    assert out.out == ""
    assert "latest advanced" in out.err


def test_gate_pointer_fault_still_drops_the_cycle(
    published: _Published, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, bundle, _, _, receipt = published
    uri = (tmp_path / "store").as_uri()
    origin = receipt.publish_origin_utc
    product = bundle.product.product_id
    with patch("scripts.forecast_select.advance_committed_latest", side_effect=RuntimeError("cas")):
        assert cycle_published(cfg, product, origin, uri)
    assert cycle_published(cfg, product, origin, uri)
    out = capsys.readouterr()
    assert out.out == ""
    assert "latest not repaired (cas)" in out.err
    assert "latest outside_live_window" in out.err


def test_diagnostics_name_the_post_tree_of_a_replayed_solve(tmp_path: Path) -> None:
    post_tree = "d" * 64
    with patch("av_wrf.runner.post.producer_sha256", return_value=post_tree):
        _, bundle, store, part, receipt = _published_fixture(tmp_path)
    # The lock keeps the solve-time tree; the diagnostics name the tree that ran post.
    lock = load_run_lock(store, bundle.product.product_id, part, receipt.attempt_id, bundle=bundle)
    assert lock.producer_sha256 not in (None, post_tree)
    raw = store.get_bytes(f"{published_cycle_prefix(receipt.model_id, part)}/_diagnostics.json")
    assert raw is not None
    stored = DiagnosticsReceipt.from_doc(json.loads(raw))
    assert stored.post_producer_sha256 == post_tree
    legacy = dataclasses.replace(stored, post_producer_sha256=None)
    assert "post_producer_sha256" not in legacy.to_doc()
    assert _same_diagnostics_physics(json_bytes(legacy.to_doc()), raw)


def test_receipt_names_the_forcing_cycle_and_diagnostics_the_post_image(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="av_wrf.runner.post")
    _, bundle, store, part, receipt = _published_fixture(tmp_path)
    window = resolve_cycle_window(bundle.product, bundle.output, receipt.publish_origin_utc)
    nj, ni = published_grid_shape(bundle.domain)
    cell_hours = nj * ni * len(window.lead_hours)
    # WRF-05 counts reach the job log, which is readable without store credentials.
    assert f"floored=0 clamped=0 of {cell_hours} published cell-hours" in caplog.text
    assert receipt.forcing_cycle_utc == window.forcing_cycle_utc
    assert window.forcing_cycle_utc < receipt.publish_origin_utc
    # The receipt keeps the solve image; the diagnostics name the image that ran post.
    assert receipt.oci_digest == "sha256:" + "b" * 64
    raw = store.get_bytes(f"{published_cycle_prefix(receipt.model_id, part)}/_diagnostics.json")
    assert raw is not None
    stored = DiagnosticsReceipt.from_doc(json.loads(raw))
    assert (stored.post_oci_digest, stored.q2_floored_cells, stored.q2_clamped_cells) == (
        "sha256:" + "c" * 64,
        0,
        0,
    )
    with pytest.raises(ValueError, match="post_oci_digest"):
        dataclasses.replace(stored, post_oci_digest="latest")
    older = dataclasses.replace(
        stored, post_oci_digest=None, q2_floored_cells=None, q2_clamped_cells=None
    )
    assert _same_diagnostics_physics(json_bytes(older.to_doc()), raw)
    assert not _same_diagnostics_physics(
        json_bytes(dataclasses.replace(stored, q2_floored_cells=1).to_doc()), raw
    )
    assert not _same_diagnostics_physics(
        json_bytes(dataclasses.replace(stored, q2_clamped_cells=1).to_doc()), raw
    )

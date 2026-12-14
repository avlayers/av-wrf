"""Dispatch uses committed attempt_id when compute is skipped and stays strict otherwise."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from unittest.mock import patch

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.forecast_dispatch import dispatch_published  # noqa: E402
from scripts.forecast_job import ForecastJob, load_targets  # noqa: E402
from scripts.forecast_select import gate_runs, select_runs  # noqa: E402
from scripts.forecast_select import main as select_main  # noqa: E402

from av_wrf.cli.env import load_runtime_env  # noqa: E402
from av_wrf.contracts import (  # noqa: E402
    ZARR_SCHEMA_ID,
    ZARR_SCHEMA_VERSION,
    DiagnosticsReceipt,
    ReadyReceipt,
)
from av_wrf.runner import (  # noqa: E402
    LoadedBundle,
    LocalFileStore,
    json_bytes,
    load_bundle,
    published_cycle_prefix,
    sha256_hex,
)

_OPS = ROOT / "config" / "operations" / "forecasts.yaml"
_WORKFLOW = ROOT / ".github" / "workflows" / "forecast.yml"


def _trigger(cron: str) -> datetime:
    minute_s, hour_s, dom, month, dow = cron.split()
    if [dom, month, dow] != ["*", "*", "*"]:
        raise AssertionError(cron)
    return datetime(2026, 6, 2, int(hour_s), int(minute_s), tzinfo=UTC)


def _commit_receipt(
    store_root: Path, bundle: LoadedBundle, job: ForecastJob, attempt_id: str
) -> ReadyReceipt:
    store = LocalFileStore(store_root)
    prefix = published_cycle_prefix(bundle.product.model_id, job.cycle_partition)
    diag = DiagnosticsReceipt(
        model_id=bundle.product.model_id,
        cycle_partition=job.cycle_partition,
        attempt_id=attempt_id,
        stage_seconds=(("solve", 1.0),),
        max_cfl=0.25,
        initial_dps_dt_hpa_hr=(0.1,),
        mean_sensible_flux_wm2=10.0,
        mean_latent_flux_wm2=5.0,
        total_precip_mm=0.0,
    )
    diag_raw = json_bytes(diag.to_doc())
    store.compare_and_swap(f"{prefix}/_diagnostics.json", diag_raw, None)
    receipt = ReadyReceipt(
        schema_id=ZARR_SCHEMA_ID,
        schema_version=ZARR_SCHEMA_VERSION,
        model_id=bundle.product.model_id,
        cycle_partition=job.cycle_partition,
        publish_origin_utc=job.cycle_iso,
        attempt_id=attempt_id,
        zarr_relpath="forecast.zarr",
        grid={"nx": 1, "ny": 1},
        exported_levels_k=1,
        lead_hours=(0,),
        valid_times_utc=(job.cycle_iso,),
        window_starts_utc=(job.cycle_iso,),
        window_ends_utc=(job.cycle_iso,),
        field_names=("terrain_m",),
        shard_sha256s=(("terrain_m/c/0/0", "a" * 64),),
        config_sha256=bundle.config_sha256,
        forcing_profile_id=bundle.primary_source.profile_id,
        oci_digest="sha256:" + "b" * 64,
        diagnostics_sha256=sha256_hex(diag_raw),
    )
    store.compare_and_swap(f"{prefix}/_ready.json", json_bytes(receipt.to_doc()), None)
    return receipt


class TestForecastDispatchGating(unittest.TestCase):
    def setUp(self) -> None:
        self.target = load_targets(_OPS)[0]
        self.bundle = load_bundle(ROOT / "config", self.target.product_id)
        self.trigger = _trigger(self.target.schedule_cron_utc)

    def _select_default(self) -> ForecastJob:
        jobs = select_runs(
            ROOT / "config",
            _OPS,
            product_id=self.target.product_id,
            now=self.trigger,
            run_id="run-1",
        )
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].attempt, "att-01")
        return jobs[0]

    def test_skipped_compute_rerun_dispatches_committed_attempt(self) -> None:
        job = self._select_default()
        run = cast(dict[str, object], asdict(job))
        posts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            posts.append(str(request.url))
            return httpx.Response(204)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _commit_receipt(root, self.bundle, job, "att-02")
            pending, dispatch = gate_runs(ROOT / "config", root.as_uri(), [run])
            self.assertEqual(pending, [])
            self.assertEqual(len(dispatch), 1)
            self.assertEqual(dispatch[0]["attempt"], "att-02")
            first = dispatch_published(
                ROOT / "config",
                _OPS,
                product_id=str(dispatch[0]["product_id"]),
                cycle=str(dispatch[0]["cycle_iso"]),
                attempt=str(dispatch[0]["attempt"]),
                store_uri=root.as_uri(),
                token="token-value",
                client=client,
            )
            self.assertEqual(first, {"status": "dispatched", "cycle": job.cycle_iso})
            self.assertEqual(len(posts), 1)
            second = dispatch_published(
                ROOT / "config",
                _OPS,
                product_id=str(dispatch[0]["product_id"]),
                cycle=str(dispatch[0]["cycle_iso"]),
                attempt=str(dispatch[0]["attempt"]),
                store_uri=root.as_uri(),
                token="token-value",
                client=client,
            )
            self.assertEqual(second, {"status": "already_dispatched", "cycle": job.cycle_iso})
            self.assertEqual(len(posts), 1)

    def test_gate_cli_emits_pending_and_committed_dispatch(self) -> None:
        job = self._select_default()
        raw_runs = json.dumps([asdict(job)], separators=(",", ":"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _commit_receipt(root, self.bundle, job, "att-02")
            env = load_runtime_env({"AV_WRF_STORE_URI": root.as_uri()})
            stdout = io.StringIO()
            with (
                patch("scripts.forecast_select.load_runtime_env", return_value=env),
                contextlib.redirect_stdout(stdout),
            ):
                code = select_main(
                    ["gate", "--config-dir", str(ROOT / "config"), "--runs", raw_runs]
                )
            self.assertEqual(code, 0)
            payload = cast(dict[str, object], json.loads(stdout.getvalue()))
            self.assertEqual(payload["pending"], [])
            dispatch = cast(list[dict[str, object]], payload["dispatch"])
            self.assertEqual(len(dispatch), 1)
            self.assertEqual(dispatch[0]["attempt"], "att-02")

    def test_newly_computed_run_preserves_strict_attempt_validation(self) -> None:
        job = self._select_default()
        run = cast(dict[str, object], asdict(job))

        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError(f"unexpected dispatch to {request.url}")

        client = httpx.Client(transport=httpx.MockTransport(handler))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pending, dispatch = gate_runs(ROOT / "config", root.as_uri(), [run])
            self.assertEqual(pending, [run])
            self.assertEqual(dispatch, [run])
            self.assertEqual(dispatch[0]["attempt"], "att-01")
            _commit_receipt(root, self.bundle, job, "att-02")
            with self.assertRaisesRegex(ValueError, "Published attempt is 'att-02'"):
                dispatch_published(
                    ROOT / "config",
                    _OPS,
                    product_id=str(dispatch[0]["product_id"]),
                    cycle=str(dispatch[0]["cycle_iso"]),
                    attempt=str(dispatch[0]["attempt"]),
                    store_uri=root.as_uri(),
                    token="token-value",
                    client=client,
                )

    def test_forecast_workflow_passes_gated_dispatch_runs(self) -> None:
        workflow = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
        self.assertIsInstance(workflow, dict)
        assert isinstance(workflow, dict)
        jobs = workflow["jobs"]
        gate = jobs["gate"]
        self.assertEqual(gate["outputs"]["dispatch"], "${{ steps.filter.outputs.dispatch }}")
        filter_step = next(step for step in gate["steps"] if step.get("id") == "filter")
        self.assertIn("scripts.forecast_select gate --runs", filter_step["run"])
        dispatch = jobs["dispatch"]
        self.assertEqual(
            dispatch["strategy"]["matrix"]["run"],
            "${{ fromJson(needs.gate.outputs.dispatch) }}",
        )
        self.assertEqual(dispatch["env"]["ATTEMPT"], "${{ matrix.run.attempt }}")
        self.assertIn('--attempt "$ATTEMPT"', dispatch["steps"][-1]["run"])

"""Forecast jobs stay on the ARM image's Graviton types and their sized EBS volumes."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.forecast_dispatch import dispatch_published  # noqa: E402
from scripts.forecast_job import _families, load_targets, solver_label  # noqa: E402
from scripts.forecast_select import select_runs  # noqa: E402

from av_wrf.contracts import parse_iso_utc  # noqa: E402
from av_wrf.runner import load_bundle  # noqa: E402

_OPS = ROOT / "config" / "operations" / "forecasts.yaml"
_SOLVE_FAMILIES = (
    "c8g.8xlarge",
    "c9g.8xlarge",
    "m8g.8xlarge",
    "m9g.8xlarge",
    "r8g.8xlarge",
)

# Full EBS-only names. See the forecast.yml header for why bare families fail.
_RESTORE_FAMILIES = ("m8g.large", "m9g.large", "m7g.large", "t4g.large")


class TestSolverFamilies(unittest.TestCase):
    def test_restore_jobs_pin_ebs_only_types(self) -> None:
        workflow = (ROOT / ".github/workflows/forecast.yml").read_text(encoding="utf-8")
        for job in ("prepare", "publish"):
            label = workflow.split(f"\n  {job}:", 1)[1].split("runs-on=", 1)[1].split("\n", 1)[0]
            self.assertIn(f"/family={'+'.join(_RESTORE_FAMILIES)}/", label)

    def test_prepare_cap_and_solve_queue_come_from_the_run(self) -> None:
        text = (ROOT / ".github/workflows/forecast.yml").read_text(encoding="utf-8")
        solve = text.split("\n  solve:", 1)[1].split("\n  publish:", 1)[0]
        self.assertIn(
            "group: forecast-solve-${{ matrix.run.product_id }}-${{ matrix.run.cycle_partition }}",
            solve,
        )
        prepare = text.split("\n  prepare:", 1)[1].split("\n  solve:", 1)[0]
        self.assertIn("timeout-minutes: ${{ matrix.run.prepare_minutes }}", prepare)
        self.assertIn('"prepare_minutes":10', text)
        for target in load_targets(_OPS):
            self.assertGreaterEqual(target.prepare_minutes, 45)

    def test_allowlist_is_graviton4_or_newer_at_one_size(self) -> None:
        sizes = set()
        for target in load_targets(_OPS):
            size = target.vcpus // 4
            sizes.add(size)
            wanted = tuple(name.replace(".8xlarge", f".{size}xlarge") for name in _SOLVE_FAMILIES)
            self.assertEqual(target.families, wanted)
            self.assertLessEqual(target.mpi_ranks, target.vcpus)
            self.assertTrue(target.spot)
            label = solver_label("1" * 12, target)
            self.assertLess(len(label), 256)
            self.assertIn(f"/cpu={target.vcpus}/image=ubuntu24-full-arm64/", label)
            self.assertIn("spot=true", label)
        self.assertEqual(sizes, {8, 16})

    def test_ten_utc_run_is_scheduled_and_notifies(self) -> None:
        target = next(
            item for item in load_targets(_OPS) if item.schedule_cron_utc == "00 10 * * *"
        )
        self.assertTrue(target.scheduled)
        self.assertTrue(target.notify)
        workflow = (ROOT / ".github/workflows/forecast.yml").read_text(encoding="utf-8")
        # av-clock dispatches it; the workflow carries no GitHub cron.
        self.assertNotIn(target.schedule_cron_utc, workflow.split("\njobs:", 1)[0])
        minute_s, hour_s, *_rest = target.schedule_cron_utc.split()
        now = datetime(2026, 6, 2, int(hour_s), int(minute_s), tzinfo=UTC)
        jobs = select_runs(
            ROOT / "config",
            _OPS,
            mode="schedule",
            now=now,
            run_id="run-1",
            cron=target.schedule_cron_utc,
        )
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].product_id, target.product_id)
        self.assertTrue(jobs[0].notify)
        self.assertEqual(jobs[0].consumer_environment, "production")
        self.assertIn("matrix.run.notify == true", workflow)
        bundle = load_bundle(ROOT / "config", target.product_id)
        origin = parse_iso_utc(jobs[0].cycle_iso)
        self.assertEqual(origin.hour, bundle.product.publish_origin_hour_utc)

    def test_notify_false_refuses_before_a_receipt_write(self) -> None:
        text = _OPS.read_text(encoding="utf-8").replace("notify: true", "notify: false", 1)
        self.assertNotEqual(text, _OPS.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forecasts.yaml"
            path.write_text(text, encoding="utf-8")
            target = next(item for item in load_targets(path) if not item.notify)
            with self.assertRaisesRegex(ValueError, "does not send a consumer event"):
                dispatch_published(
                    ROOT / "config",
                    path,
                    product_id=target.product_id,
                    cycle="2026-06-02T12:00:00Z",
                    attempt="att-01",
                    store_uri="s3://bucket/prefix",
                    token="token-value",
                )

    def test_operations_cron_must_match_the_product(self) -> None:
        text = _OPS.read_text(encoding="utf-8").replace('"00 10 * * *"', '"30 10 * * *"', 1)
        self.assertNotEqual(text, _OPS.read_text(encoding="utf-8"))
        target = next(
            item for item in load_targets(_OPS) if item.schedule_cron_utc == "00 10 * * *"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forecasts.yaml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must equal the product schedule"):
                select_runs(
                    ROOT / "config",
                    path,
                    mode="dispatch",
                    now=datetime(2026, 6, 2, 10, 30, tzinfo=UTC),
                    run_id="run-1",
                    product_id=target.product_id,
                )

    def test_other_cpus_are_rejected(self) -> None:
        rejected = (
            ["c6g.8xlarge"],
            ["c7g.8xlarge"],
            ["m7g.8xlarge"],
            ["r7g.8xlarge"],
            ["c8gd.8xlarge"],
            ["c7i.8xlarge"],
            ["c8g.16xlarge"],
            ["c8g.metal-24xl"],
        )
        for names in rejected:
            with self.assertRaises(ValueError):
                _families({"families": names}, 32)

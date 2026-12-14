"""CLI storage choices must be explicit before opening a store."""

import json
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from av_wrf.cli import load_runtime_env, main
from av_wrf.contracts import parse_iso_utc
from av_wrf.runner import LocalFileStore, load_bundle, published_cycle_prefix
from tests.integration import stage_sparse_config
from tests.integration.test_publish_recovery import _stage_attempt_with_t2

CONFIG = Path(__file__).resolve().parents[2] / "config"


class TestCliStorage(TestCase):
    def test_publish_reports_latest_outcome_for_each_destination(self) -> None:
        product = next((CONFIG / "products").glob("*.yaml")).stem
        bundle = load_bundle(CONFIG, product)
        cycle = f"20261112/{bundle.product.publish_origin_hour_utc:02d}"
        outcomes = iter(("outside_live_window", "newer"))

        def publish(
            *_args: object, on_latest: Callable[[str], None], **_kwargs: object
        ) -> SimpleNamespace:
            on_latest(next(outcomes))
            return SimpleNamespace(
                cycle_partition=cycle, shard_sha256s=(), forcing_profile_id="source"
            )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = load_runtime_env({"AV_WRF_STAGE_STORE_URI": (root / "stage").as_uri()})
            args = ["publish", "--config-dir", str(CONFIG), "--product", product, "--cycle", cycle]
            for name in ("dst1", "dst2"):
                args.extend(("--store-uri", (root / name).as_uri()))
            with (
                patch("av_wrf.cli.main.load_runtime_env", return_value=env),
                patch("av_wrf.cli.main.publish_cycle_receipt", side_effect=publish),
                redirect_stdout(StringIO()) as stdout,
            ):
                self.assertEqual(main(args), 0)
            self.assertEqual(
                json.loads(stdout.getvalue())["latest"], ["outside_live_window", "newer"]
            )

    def test_post_records_the_image_named_by_the_environment(self) -> None:
        product = next((CONFIG / "products").glob("*.yaml")).stem
        hour = load_bundle(CONFIG, product).product.publish_origin_hour_utc
        cycle = f"20261112/{hour:02d}"
        args = ["post", "--config-dir", str(CONFIG), "--product", product, "--cycle", cycle]
        digest = "sha256:" + "c" * 64
        with TemporaryDirectory() as tmp:
            stage = (Path(tmp) / "stage").as_uri()
            for raw, expected in ((digest, digest), ("", None)):
                env = load_runtime_env({"AV_WRF_STORE_URI": stage, "AV_WRF_OCI_DIGEST": raw})
                with (
                    patch("av_wrf.cli.main.load_runtime_env", return_value=env),
                    patch(
                        "av_wrf.cli.main.post_cycle_from_inputs", return_value=("zarr", 1)
                    ) as post,
                    redirect_stdout(StringIO()),
                ):
                    self.assertEqual(main([*args, "--synthetic"]), 0)
                self.assertEqual(post.call_args.kwargs["post_oci_digest"], expected)
        with self.assertRaisesRegex(ValueError, "AV_WRF_OCI_DIGEST"):
            load_runtime_env({"AV_WRF_OCI_DIGEST": "solver:latest"})

    def test_recover_uses_destination_store_without_stage(self) -> None:
        product = next((CONFIG / "products").glob("*.yaml")).stem
        hour = load_bundle(CONFIG, product).product.publish_origin_hour_utc
        cycle = f"20261112/{hour:02d}"
        args = ["recover", "--config-dir", str(CONFIG), "--product", product, "--cycle", cycle]
        with TemporaryDirectory() as tmp:
            destination = Path(tmp) / "destination"
            env = load_runtime_env({"AV_WRF_STORE_URI": destination.as_uri()})
            receipt = SimpleNamespace(
                attempt_id="gha-1-1", publish_origin_utc=f"2026-11-12T{hour:02d}:00:00Z"
            )
            with (
                patch("av_wrf.cli.main.load_runtime_env", return_value=env),
                patch(
                    "av_wrf.cli.main.recover_committed_cycle",
                    return_value=(receipt, "advanced"),
                ),
                redirect_stdout(StringIO()) as stdout,
            ):
                self.assertEqual(main(args), 0)
            self.assertEqual(
                json.loads(stdout.getvalue()),
                {
                    "status": "recovered",
                    "cycle": cycle,
                    "attempt": "gha-1-1",
                    "latest": ["advanced"],
                },
            )

    def test_recover_probe_reports_absent_without_failing(self) -> None:
        product = next((CONFIG / "products").glob("*.yaml")).stem
        hour = load_bundle(CONFIG, product).product.publish_origin_hour_utc
        args = [
            "recover",
            "--config-dir",
            str(CONFIG),
            "--product",
            product,
            "--cycle",
            f"20261112/{hour:02d}",
            "--probe",
        ]
        with TemporaryDirectory() as tmp:
            destination = Path(tmp) / "destination"
            env = load_runtime_env({"AV_WRF_STORE_URI": destination.as_uri()})
            with (
                patch("av_wrf.cli.main.load_runtime_env", return_value=env),
                patch(
                    "av_wrf.cli.main.recover_committed_cycle",
                    return_value=None,
                ),
                redirect_stdout(StringIO()) as stdout,
            ):
                self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "absent")

    def test_recover_without_probe_rejects_absent(self) -> None:
        product = next((CONFIG / "products").glob("*.yaml")).stem
        hour = load_bundle(CONFIG, product).product.publish_origin_hour_utc
        args = [
            "recover",
            "--config-dir",
            str(CONFIG),
            "--product",
            product,
            "--cycle",
            f"20261112/{hour:02d}",
        ]
        with TemporaryDirectory() as tmp:
            destination = Path(tmp) / "destination"
            env = load_runtime_env({"AV_WRF_STORE_URI": destination.as_uri()})
            with (
                patch("av_wrf.cli.main.load_runtime_env", return_value=env),
                patch(
                    "av_wrf.cli.main.recover_committed_cycle",
                    return_value=None,
                ),
                self.assertRaisesRegex(FileNotFoundError, "Missing _ready.json"),
            ):
                main(args)

    def test_stage_and_destination_must_be_explicit(self) -> None:
        product = next((CONFIG / "products").glob("*.yaml")).stem
        hour = load_bundle(CONFIG, product).product.publish_origin_hour_utc
        cycle = f"20261112/{hour:02d}"
        args = ["--config-dir", str(CONFIG), "--product", product, "--cycle", cycle]
        with TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            envs: tuple[tuple[str, dict[str, str], str], ...] = (
                ("plan", {}, "AV_WRF_STAGE_STORE_URI"),
                ("publish", {"AV_WRF_STAGE_STORE_URI": stage.as_uri()}, "--store-uri"),
            )
            for command, variables, diagnostic in envs:
                stderr = StringIO()
                env = load_runtime_env(variables)
                with (
                    patch("av_wrf.cli.main.load_runtime_env", return_value=env),
                    redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as error,
                ):
                    main([command, *args])
                self.assertEqual(error.exception.code, 2)
                self.assertIn(diagnostic, stderr.getvalue())
            self.assertFalse(stage.exists())

            env = load_runtime_env(
                {"AV_WRF_STAGE_STORE_URI": stage.as_uri(), "AV_WRF_BUILD_MANIFEST": str(stage)}
            )
            with (
                patch("av_wrf.cli.main.load_runtime_env", return_value=env),
                redirect_stdout(StringIO()),
            ):
                plan_args = ["plan", *args, "--allow-unpinned-dev"]
                self.assertEqual(main(plan_args), 0)
                self.assertEqual(main(plan_args), 0)
            self.assertEqual(len(list(stage.rglob("run.lock.json"))), 1)

    def test_publish_prunes_old_cycle_partitions_while_preserving_latest_and_recent(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "cfg"
            product = stage_sparse_config(CONFIG, cfg)
            bundle = load_bundle(cfg, product)
            hour = bundle.product.publish_origin_hour_utc
            origin = f"2026-11-12T{hour:02d}:00:00Z"
            stage_dir, dst_dir = root / "stage", root / "dst"
            stage, dst = LocalFileStore(stage_dir), LocalFileStore(dst_dir)
            part = _stage_attempt_with_t2(cfg, stage, bundle, origin, "att-01", 290.0)
            model = bundle.product.model_id
            old_parts = (f"20261101/{hour:02d}", f"20261103/{hour:02d}")
            recent_parts = (f"20261106/{hour:02d}", f"20261110/{hour:02d}")
            for p in (*old_parts, *recent_parts):
                prefix = published_cycle_prefix(model, p)
                dst.put_if_absent(f"{prefix}/_ready.json", b"{}\n")
                dst.put_if_absent(f"{prefix}/forecast.zarr/zarr.json", b"{}\n")
            env = load_runtime_env(
                {
                    "AV_WRF_STAGE_STORE_URI": stage_dir.as_uri(),
                    "AV_WRF_STORE_URI": dst_dir.as_uri(),
                }
            )
            base_args = [
                "publish",
                "--config-dir",
                str(cfg),
                "--product",
                product,
                "--cycle",
                part,
                "--attempt",
                "att-01",
            ]
            fixed_now = f"2026-11-12T{hour:02d}:30:00Z"
            now_dt = parse_iso_utc(fixed_now)
            with (
                patch("av_wrf.cli.main.load_runtime_env", return_value=env),
                patch("av_wrf.runner.publish_prune.datetime") as prune_dt,
                patch("av_wrf.runner.publish.datetime") as pub_dt,
            ):
                prune_dt.now.return_value = now_dt
                prune_dt.strptime = datetime.strptime
                pub_dt.now.return_value = now_dt
                dry_out, dry_err = StringIO(), StringIO()
                with redirect_stdout(dry_out), redirect_stderr(dry_err):
                    self.assertEqual(main([*base_args, "--dry-run"]), 0)
                self.assertEqual(
                    json.loads(dry_out.getvalue())["prune"],
                    [
                        {
                            "model_id": model,
                            "dry_run": True,
                            "kept_cycles": 3,
                            "pruned_cycles": 2,
                            "deferred_cycles": 0,
                            "pruned_attempts": 0,
                            "deleted_objects": 4,
                        }
                    ],
                )
                self.assertIn("Upstream prune (dry-run)", dry_err.getvalue())
                self.assertIn("pruned_cycles=2", dry_err.getvalue())
                for p in (*old_parts, *recent_parts, part):
                    self.assertIsNotNone(
                        dst.get_bytes(f"{published_cycle_prefix(model, p)}/_ready.json")
                    )
                live_out, live_err = StringIO(), StringIO()
                with redirect_stdout(live_out), redirect_stderr(live_err):
                    self.assertEqual(main(base_args), 0)
                self.assertEqual(
                    json.loads(live_out.getvalue())["prune"],
                    [
                        {
                            "model_id": model,
                            "dry_run": False,
                            "kept_cycles": 3,
                            "pruned_cycles": 2,
                            "deferred_cycles": 0,
                            "pruned_attempts": 0,
                            "deleted_objects": 4,
                        }
                    ],
                )
                self.assertIn("Upstream prune (live)", live_err.getvalue())
                self.assertIn("pruned_cycles=2", live_err.getvalue())
            latest_raw = dst.get_bytes(f"upstream/{model}/latest.json")
            self.assertIsNotNone(latest_raw)
            assert latest_raw is not None
            self.assertEqual(json.loads(latest_raw)["cycle_partition"], part)
            for p in old_parts:
                self.assertEqual(dst.list_prefix(published_cycle_prefix(model, p)), ())
            for p in (*recent_parts, part):
                self.assertIsNotNone(
                    dst.get_bytes(f"{published_cycle_prefix(model, p)}/_ready.json")
                )

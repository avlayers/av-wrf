from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.forecast_image import (  # noqa: E402
    WaitConfig,
    WorkflowRun,
    candidate_image_refs,
    load_image_input_paths,
    main,
    resolve_head_sha,
    resolve_image_input_sha,
    wait_for_solver_image,
)

_IMAGES_YML = ROOT / ".github" / "workflows" / "images.yml"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path) -> None:
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test User")
    wf = repo / ".github" / "workflows" / "images.yml"
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text(_IMAGES_YML.read_text(encoding="utf-8"), encoding="utf-8")


def _commit_file(repo: Path, rel: str, content: str, message: str) -> str:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git(repo, "add", rel)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class TestForecastImage(unittest.TestCase):
    def test_load_image_input_paths_matches_yaml(self) -> None:
        doc = yaml.safe_load(_IMAGES_YML.read_text(encoding="utf-8"))
        self.assertIsInstance(doc, dict)
        assert isinstance(doc, dict)
        expected = tuple(doc[True]["push"]["paths"])
        self.assertEqual(load_image_input_paths(_IMAGES_YML), expected)

    def test_docs_only_commit_reuses_last_image_input_sha_without_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            _commit_file(repo, "docker/Dockerfile", "FROM scratch\n", "init docker")
            input_sha = _commit_file(repo, "src/av_wrf/core.py", "X = 1\n", "update physics")
            docs_sha = _commit_file(repo, "docs/notes.md", "docs only\n", "docs update")

            self.assertEqual(resolve_head_sha(repo), docs_sha)
            self.assertEqual(resolve_image_input_sha(repo), input_sha)

            refs = candidate_image_refs("AvLayers", "av-wrf-solver", input_sha, docs_sha)
            self.assertEqual(
                refs,
                (
                    f"ghcr.io/avlayers/av-wrf-solver:sha-{input_sha}",
                    f"ghcr.io/avlayers/av-wrf-solver:sha-{docs_sha}",
                ),
            )
            self.assertTrue(all(":main" not in ref for ref in refs))

            dispatched: list[bool] = []
            listed: list[bool] = []
            slept: list[float] = []

            def list_runs() -> tuple[WorkflowRun, ...]:
                listed.append(True)
                return ()

            chosen = wait_for_solver_image(
                refs,
                frozenset({input_sha, docs_sha}),
                is_published=lambda ref: ref == refs[0],
                list_runs=list_runs,
                dispatch_workflow=lambda: dispatched.append(True),
                sleep=slept.append,
            )
            self.assertEqual(chosen, refs[0])
            self.assertEqual(dispatched, [])
            self.assertEqual(listed, [])
            self.assertEqual(slept, [])

    def test_merge_commit_resolves_first_parent_main_sha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            _commit_file(repo, "docker/Dockerfile", "FROM scratch\n", "init")
            _git(repo, "checkout", "-b", "feature")
            _commit_file(repo, "config/domain.yaml", "grid: 1\n", "feature config")
            _git(repo, "checkout", "main")
            _commit_file(repo, "README.md", "readme\n", "main readme")
            _git(repo, "merge", "--no-ff", "feature", "-m", "merge feature")
            merge_sha = _git(repo, "rev-parse", "HEAD")
            _commit_file(repo, "docs/after.md", "after\n", "docs after merge")

            self.assertEqual(resolve_image_input_sha(repo), merge_sha)

    def test_pending_image_build_waits_and_ignores_stale_main_tag(self) -> None:
        sha = "a" * 40
        refs = candidate_image_refs("avlayers", "av-wrf-solver", sha, sha)
        published_tags = {"ghcr.io/avlayers/av-wrf-solver:main"}
        now = [0.0]
        polls = [0]
        dispatched: list[bool] = []

        def is_published(ref: str) -> bool:
            return ref in published_tags

        def list_runs() -> tuple[WorkflowRun, ...]:
            polls[0] += 1
            if polls[0] == 1:
                return (WorkflowRun(101, sha, "in_progress", None),)
            published_tags.add(refs[0])
            return (WorkflowRun(101, sha, "completed", "success"),)

        def sleep(dt: float) -> None:
            now[0] += dt

        chosen = wait_for_solver_image(
            refs,
            frozenset({sha}),
            is_published=is_published,
            list_runs=list_runs,
            dispatch_workflow=lambda: dispatched.append(True),
            config=WaitConfig(timeout_s=300.0, poll_interval_s=20.0, settle_interval_s=15.0),
            clock=lambda: now[0],
            sleep=sleep,
        )
        self.assertEqual(chosen, refs[0])
        self.assertEqual(dispatched, [])
        self.assertEqual(polls[0], 2)

    def test_failed_image_build_fails_immediately_without_dispatch(self) -> None:
        input_sha = "b" * 40
        docs_sha = "c" * 40
        refs = candidate_image_refs("avlayers", "av-wrf-solver", input_sha, docs_sha)
        dispatched: list[bool] = []
        slept: list[float] = []
        failed_run = WorkflowRun(
            202,
            input_sha,
            "completed",
            "failure",
            "https://github.com/avlayers/av-wrf/actions/runs/202",
        )

        with self.assertRaises(RuntimeError) as caught:
            wait_for_solver_image(
                refs,
                frozenset({input_sha, docs_sha}),
                is_published=lambda _ref: False,
                list_runs=lambda: (failed_run,),
                dispatch_workflow=lambda: dispatched.append(True),
                sleep=slept.append,
            )
        message = str(caught.exception)
        self.assertIn(refs[0], message)
        self.assertIn("failure", message)
        self.assertIn("202", message)
        self.assertEqual(dispatched, [])
        self.assertEqual(slept, [])

    def test_pending_build_that_fails_raises_after_settle(self) -> None:
        sha = "d" * 40
        refs = candidate_image_refs("avlayers", "av-wrf-solver", sha, sha)
        now = [0.0]
        polls = [0]
        dispatched: list[bool] = []
        slept: list[float] = []

        def list_runs() -> tuple[WorkflowRun, ...]:
            polls[0] += 1
            if polls[0] == 1:
                return (WorkflowRun(303, sha, "in_progress", None),)
            return (WorkflowRun(303, sha, "completed", "failure"),)

        def sleep(dt: float) -> None:
            slept.append(dt)
            now[0] += dt

        with self.assertRaises(RuntimeError) as caught:
            wait_for_solver_image(
                refs,
                frozenset({sha}),
                is_published=lambda _ref: False,
                list_runs=list_runs,
                dispatch_workflow=lambda: dispatched.append(True),
                config=WaitConfig(timeout_s=300.0, poll_interval_s=20.0, settle_interval_s=15.0),
                clock=lambda: now[0],
                sleep=sleep,
            )
        self.assertIn("failure", str(caught.exception))
        self.assertEqual(dispatched, [])
        self.assertEqual(slept, [20.0, 15.0])

    def test_missing_run_dispatches_once_ignoring_older_commit_failure(self) -> None:
        old_sha = "1" * 40
        input_sha = "2" * 40
        docs_sha = "3" * 40
        refs = candidate_image_refs("avlayers", "av-wrf-solver", input_sha, docs_sha)
        published_tags: set[str] = set()
        now = [0.0]
        dispatched: list[bool] = []

        def list_runs() -> tuple[WorkflowRun, ...]:
            if not dispatched:
                return (WorkflowRun(10, old_sha, "completed", "failure"),)
            published_tags.add(refs[1])
            return (
                WorkflowRun(11, docs_sha, "completed", "success"),
                WorkflowRun(10, old_sha, "completed", "failure"),
            )

        def sleep(dt: float) -> None:
            now[0] += dt

        chosen = wait_for_solver_image(
            refs,
            frozenset({input_sha, docs_sha}),
            is_published=lambda ref: ref in published_tags,
            list_runs=list_runs,
            dispatch_workflow=lambda: dispatched.append(True),
            config=WaitConfig(timeout_s=300.0, poll_interval_s=20.0, settle_interval_s=15.0),
            clock=lambda: now[0],
            sleep=sleep,
        )
        self.assertEqual(chosen, refs[1])
        self.assertEqual(len(dispatched), 1)

    def test_cli_resolve_and_wait(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            input_sha = _commit_file(repo, "scripts/x.py", "x = 1\n", "script")
            _commit_file(repo, "docs/x.md", "doc\n", "doc")
            expected = f"ghcr.io/avlayers/av-wrf-solver:sha-{input_sha}"

            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(
                    [
                        "resolve",
                        "--repo-dir",
                        str(repo),
                        "--owner",
                        "avlayers",
                        "--image-name",
                        "av-wrf-solver",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(out.getvalue().strip(), expected)

            out_wait = io.StringIO()
            with (
                patch(
                    "scripts.forecast_image.manifest_published",
                    side_effect=lambda r: r == expected,
                ),
                redirect_stdout(out_wait),
            ):
                rc = main(
                    [
                        "wait",
                        "--repo-dir",
                        str(repo),
                        "--owner",
                        "avlayers",
                        "--repo",
                        "avlayers/av-wrf",
                        "--image-name",
                        "av-wrf-solver",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(out_wait.getvalue().strip(), expected)

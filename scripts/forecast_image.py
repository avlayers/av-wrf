"""Resolve and wait for the solver image tag matching the latest image-input commit.

Uses only the Python standard library so the forecast mirror job can run without
installing project dependencies.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_IMAGES_WORKFLOW = Path(".github/workflows/images.yml")
_API = "https://api.github.com"
_WORKFLOW_FILE = "images.yml"


@dataclass(frozen=True)
class WorkflowRun:
    """One GitHub Actions run of images.yml."""

    run_id: int
    head_sha: str
    status: str
    conclusion: str | None
    html_url: str = ""


@dataclass(frozen=True)
class WaitConfig:
    """Polling budget for waiting on an images.yml build."""

    timeout_s: float = 95 * 60
    poll_interval_s: float = 20.0
    settle_interval_s: float = 15.0


_DEFAULT_WAIT = WaitConfig()


def load_image_input_paths(workflow_path: Path) -> tuple[str, ...]:
    """Read on.push.paths from images.yml without third-party YAML packages."""
    in_on, in_push, paths_indent = False, False, -1
    paths: list[str] = []
    for raw in workflow_path.read_text(encoding="utf-8").splitlines():
        code = raw.split("#", 1)[0].rstrip()
        stripped = code.strip()
        if not stripped:
            continue
        indent = len(code) - len(code.lstrip(" "))
        if paths_indent >= 0:
            if indent > paths_indent and stripped.startswith("- "):
                item = stripped[2:].strip().strip("\"'")
                if item:
                    paths.append(item)
                continue
            break
        if indent == 0:
            in_on, in_push = stripped == "on:", False
        elif in_on and indent == 2:
            in_push = stripped == "push:"
        elif in_push and stripped == "paths:":
            paths_indent = indent
    if not paths:
        raise ValueError(f"No on.push.paths entries found in {workflow_path}")
    return tuple(paths)


def resolve_head_sha(repo: Path, *, ref: str = "HEAD") -> str:
    """Return the 40-character commit SHA for ref."""
    sha = _run_git(repo, ["rev-parse", ref])
    return _validate_sha(sha, f"git rev-parse {ref}")


def resolve_image_input_sha(
    repo: Path,
    workflow_path: Path = _IMAGES_WORKFLOW,
    *,
    ref: str = "HEAD",
) -> str:
    """Return the newest first-parent ancestor of ref touching solver image inputs."""
    resolved_wf = workflow_path if workflow_path.is_absolute() else repo / workflow_path
    paths = load_image_input_paths(resolved_wf)
    pathspecs = [f":(glob){pattern}" for pattern in paths]
    # --first-parent matches GitHub's push-to-main semantics for merge commits.
    sha = _run_git(repo, ["log", "-n", "1", "--first-parent", "--format=%H", ref, "--", *pathspecs])
    return _validate_sha(sha, f"latest image-input commit for {ref}")


def candidate_image_refs(
    owner: str, image_name: str, input_sha: str, head_sha: str
) -> tuple[str, ...]:
    """Return ordered GHCR sha tags acceptable for this commit (never :main)."""
    clean_owner = owner.strip().lower()
    clean_image = image_name.strip()
    if not clean_owner or "/" in clean_owner or any(c.isspace() for c in clean_owner):
        raise ValueError(f"Invalid repository owner {owner!r}")
    if not clean_image or "/" in clean_image or any(c.isspace() for c in clean_image):
        raise ValueError(f"Invalid image name {image_name!r}")
    clean_input = _validate_sha(input_sha, "input_sha")
    clean_head = _validate_sha(head_sha, "head_sha")
    base = f"ghcr.io/{clean_owner}/{clean_image}"
    if clean_head == clean_input:
        return (f"{base}:sha-{clean_input}",)
    # Docs-only commits reuse sha-<input_sha>; sha-<head_sha> is accepted if images.yml
    # was manually or automatically dispatched at HEAD (identical image inputs).
    return (f"{base}:sha-{clean_input}", f"{base}:sha-{clean_head}")


def manifest_published(image_ref: str) -> bool:
    """Return whether image_ref exists in its OCI registry."""
    proc = subprocess.run(
        ["docker", "manifest", "inspect", image_ref],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


def list_image_runs(
    repo: str, token: str, *, branch: str = "main", per_page: int = 20
) -> tuple[WorkflowRun, ...]:
    """Fetch recent images.yml workflow runs on branch from the GitHub API."""
    url = (
        f"{_API}/repos/{_validate_repo(repo)}/actions/workflows/{_WORKFLOW_FILE}/runs"
        f"?branch={branch}&per_page={per_page}"
    )
    request = urllib.request.Request(url, headers=_github_headers(token), method="GET")
    payload = cast(object, json.loads(_http_request(request, "GitHub Actions runs query").decode()))
    if not isinstance(payload, dict) or not isinstance(payload.get("workflow_runs"), list):
        raise RuntimeError("GitHub Actions runs response is unreadable")
    return tuple(_parse_workflow_run(item) for item in cast(list[object], payload["workflow_runs"]))


def dispatch_images_workflow(repo: str, token: str, *, ref: str = "main") -> None:
    """Trigger images.yml via workflow_dispatch on ref."""
    url = f"{_API}/repos/{_validate_repo(repo)}/actions/workflows/{_WORKFLOW_FILE}/dispatches"
    body = json.dumps({"ref": ref}, separators=(",", ":")).encode("utf-8")
    headers = {**_github_headers(token), "Content-Type": "application/json"}
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    _http_request(request, "GitHub Actions images.yml dispatch")


def wait_for_solver_image(
    refs: tuple[str, ...],
    candidate_shas: frozenset[str],
    *,
    is_published: Callable[[str], bool],
    list_runs: Callable[[], tuple[WorkflowRun, ...]],
    dispatch_workflow: Callable[[], None],
    config: WaitConfig = _DEFAULT_WAIT,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Return the first published candidate sha tag, waiting for or failing on images.yml."""
    if not refs:
        raise ValueError("refs must be non-empty")
    found = _first_published(refs, is_published)
    if found is not None:
        return found
    saw_active = False
    dispatched = False
    deadline = clock() + config.timeout_s
    while clock() < deadline:
        found = _first_published(refs, is_published)
        if found is not None:
            return found
        relevant = tuple(run for run in list_runs() if run.head_sha in candidate_shas)
        if any(run.status != "completed" for run in relevant):
            saw_active = True
        elif saw_active or relevant:
            settle = config.settle_interval_s if (saw_active or dispatched) else 0.0
            return _settle_or_fail(
                refs,
                relevant[0] if relevant else None,
                is_published=is_published,
                sleep=sleep,
                settle_interval_s=settle,
            )
        elif not dispatched:
            dispatch_workflow()
            dispatched = True
        sleep(config.poll_interval_s)
    found = _first_published(refs, is_published)
    if found is not None:
        return found
    raise _unpublished_error(refs[0], None)


def _first_published(refs: tuple[str, ...], is_published: Callable[[str], bool]) -> str | None:
    for ref in refs:
        if is_published(ref):
            return ref
    return None


def _settle_or_fail(
    refs: tuple[str, ...],
    latest: WorkflowRun | None,
    *,
    is_published: Callable[[str], bool],
    sleep: Callable[[float], None],
    settle_interval_s: float,
) -> str:
    if settle_interval_s > 0:
        sleep(settle_interval_s)
    found = _first_published(refs, is_published)
    if found is not None:
        return found
    raise _unpublished_error(refs[0], latest)


def _unpublished_error(primary_ref: str, latest: WorkflowRun | None) -> RuntimeError:
    if latest is None:
        return RuntimeError(
            f"{primary_ref} is unpublished; images.yml on main did not push the solver image."
        )
    suffix = f" ({latest.html_url})" if latest.html_url else ""
    return RuntimeError(
        f"{primary_ref} is unpublished; images.yml run {latest.run_id} for "
        f"{latest.head_sha[:12]} completed with conclusion={latest.conclusion!r}{suffix}"
    )


def _run_git(repo: Path, args: list[str]) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"git {' '.join(args[:2])} failed: {detail}")
    return proc.stdout.strip()


def _validate_sha(value: str, label: str) -> str:
    clean = value.strip().lower()
    if not _SHA_RE.fullmatch(clean):
        raise RuntimeError(f"Expected 40-char commit SHA for {label}, got {value!r}")
    return clean


def _validate_repo(repo: str) -> str:
    parts = repo.strip().split("/")
    if len(parts) != 2 or not all(parts) or any(any(c.isspace() for c in p) for p in parts):
        raise ValueError(f"Invalid repository {repo!r}")
    return f"{parts[0]}/{parts[1]}"


def _github_headers(token: str) -> dict[str, str]:
    clean = token.strip()
    if not clean:
        raise ValueError("GH_TOKEN is required")
    return {
        "Authorization": f"Bearer {clean}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "av-wrf/0.1.0",
    }


def _http_request(request: urllib.request.Request, label: str) -> bytes:
    try:
        with urllib.request.urlopen(request, timeout=30.0) as response:
            return cast(bytes, response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{label} failed: HTTP {exc.code}") from None
    except urllib.error.URLError:
        raise RuntimeError(f"{label} failed") from None


def _parse_workflow_run(item: object) -> WorkflowRun:
    if not isinstance(item, dict):
        raise RuntimeError("Workflow run entry must be a mapping")
    run_id, head_sha, status = item.get("id"), item.get("head_sha"), item.get("status")
    conclusion, html_url = item.get("conclusion"), item.get("html_url", "")
    if (
        not isinstance(run_id, int)
        or not isinstance(head_sha, str)
        or not isinstance(status, str)
        or (conclusion is not None and not isinstance(conclusion, str))
        or not isinstance(html_url, str)
    ):
        raise RuntimeError("Workflow run entry has unexpected field types")
    return WorkflowRun(run_id, head_sha.lower(), status, conclusion, html_url)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("resolve", "wait"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--repo-dir", type=Path, default=Path("."))
        cmd.add_argument("--workflow", type=Path, default=_IMAGES_WORKFLOW)
        cmd.add_argument("--ref", default="HEAD")
        cmd.add_argument("--owner", required=True)
        cmd.add_argument("--image-name", required=True)
        if name == "wait":
            cmd.add_argument("--repo", required=True)
            cmd.add_argument("--branch", default="main")
            cmd.add_argument("--timeout-s", type=float, default=95 * 60)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Resolve or wait for the solver image sha tag and print the GHCR image ref."""
    args = _build_parser().parse_args(argv)
    try:
        input_sha = resolve_image_input_sha(args.repo_dir, args.workflow, ref=str(args.ref))
        head_sha = resolve_head_sha(args.repo_dir, ref=str(args.ref))
        refs = candidate_image_refs(str(args.owner), str(args.image_name), input_sha, head_sha)
        if args.command == "resolve":
            print(refs[0])
            return 0
        token = os.environ.get("GH_TOKEN", "")
        chosen = wait_for_solver_image(
            refs,
            frozenset({input_sha, head_sha}),
            is_published=manifest_published,
            list_runs=lambda: list_image_runs(str(args.repo), token, branch=str(args.branch)),
            dispatch_workflow=lambda: dispatch_images_workflow(
                str(args.repo), token, ref=str(args.branch)
            ),
            config=WaitConfig(timeout_s=float(args.timeout_s)),
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1
    print(chosen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

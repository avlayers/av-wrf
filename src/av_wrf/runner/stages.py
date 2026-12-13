"""Pipeline stage coordinators (`check`, `plan`, `load_run_lock`, and `prep`)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

from av_wrf.contracts import (
    ZARR_FORMAT_VERSION,
    BuildManifest,
    CycleWindow,
    ProductCheckSummary,
    RunLock,
)
from av_wrf.core import (
    MIN_PATCH_CELLS,
    MYNN_HISTORY_FILE,
    MYNN_HISTORY_TEXT,
    compile_wps_namelist_sections,
    compile_wrf_run_namelist,
    native_decomposition,
    nesting_active,
    parent_domain_shape,
    published_grid_origin_xy_m,
    published_grid_shape,
    render_fortran_namelist,
    resolve_cycle_window,
)
from av_wrf.runner.bundle import (
    LoadedBundle,
    _product_namespaces,
    load_bundle,
    require_path_segment,
    validate_bundle,
)
from av_wrf.runner.mirrors import find_forcing_recipe, forcing_subset
from av_wrf.runner.solver import parse_build_manifest
from av_wrf.runner.store import ObjectStore, json_bytes, run_lock_key, sha256_file


def check_product_config(
    config_root: Path, product_id: str, mpi_ranks: int = 4
) -> ProductCheckSummary:
    """Load, cross-reference, and validate a product, vertical stretch, and Zarr v3 store."""
    _product_namespaces(config_root)
    return _check_bundle(load_bundle(config_root, product_id), mpi_ranks)


def _mesh_shape(b: LoadedBundle) -> tuple[int, int]:
    mesh_we, mesh_sn = b.domain.e_we, b.domain.e_sn
    if nesting_active(b.domain, b.primary_source.grid_spacing_deg):
        parent_we, parent_sn = parent_domain_shape(b.domain)
        return min(mesh_we, parent_we), min(mesh_sn, parent_sn)
    return mesh_we, mesh_sn


def _check_bundle(b: LoadedBundle, mpi_ranks: int) -> ProductCheckSummary:
    if isinstance(mpi_ranks, bool) or mpi_ranks < 1:
        raise ValueError("RunLock mpi_ranks must be >= 1")
    _validate_mpi_mesh(mpi_ranks, *_mesh_shape(b))
    remaining_floor, bl_levels, leads = validate_bundle(b)
    x0_m, y0_m = published_grid_origin_xy_m(b.domain)
    return ProductCheckSummary(
        product_id=b.product.product_id,
        published_yx=published_grid_shape(b.domain),
        x0_m=x0_m,
        y0_m=y0_m,
        primary_source=b.primary_source.profile_id,
        candidate_source=b.candidate_source.profile_id,
        candidate_recipe_available=find_forcing_recipe(b.candidate_source) is not None,
        lead_count=len(leads),
        bl_levels_2km=bl_levels,
        remaining_horizon_floor_hours=remaining_floor,
        time_step_s=b.science.time_step_s,
        zarr_format=ZARR_FORMAT_VERSION,
    )


def check_all_products(config_root: Path, mpi_ranks: int = 4) -> tuple[ProductCheckSummary, ...]:
    """Discover and validate all configured product YAMLs under config_root/products."""
    return tuple(
        _check_bundle(load_bundle(config_root, p), mpi_ranks)
        for p in _product_namespaces(config_root)
    )


def plan_product_cycle(
    config_root: Path,
    store: ObjectStore,
    *,
    product_id: str,
    publish_origin_utc: str,
    attempt_id: str,
    mpi_ranks: int,
    build_manifest: BuildManifest,
    geog_bundle_sha256: str | None = None,
    bundle: LoadedBundle | None = None,
) -> tuple[str, RunLock]:
    """Persist an immutable RunLock and reuse a solved attempt with the same solver build."""
    require_path_segment(attempt_id, "attempt_id")
    namespaces = _product_namespaces(config_root)
    b = load_bundle(config_root, product_id) if bundle is None else bundle
    if b.product.product_id != product_id or namespaces.get(product_id) != b.product.model_id:
        raise ValueError("Bundle product identity differs from configured publication namespace")
    window = resolve_cycle_window(b.product, b.output, publish_origin_utc)
    validate_bundle(b, publish_origin_utc=window.publish_origin_utc)
    lock = _build_run_lock(
        b,
        window,
        attempt_id,
        mpi_ranks,
        build_manifest,
        geog_bundle_sha256 or "host-dev-unpinned",
        producer_sha256(),
    )
    key = run_lock_key(lock.product_id, lock.cycle_partition, lock.attempt_id)
    try:
        store.put_if_absent(key, json_bytes(lock.to_doc()))
    except FileExistsError:
        stored = load_run_lock(store, lock.product_id, lock.cycle_partition, attempt_id, bundle=b)
        same = stored in (lock, replace(lock, producer_sha256=None))
        if same or _same_solved_output(stored, lock):
            return key, stored
        raise FileExistsError(
            f"Immutable object already exists: {key}; solved-output identity differs"
        ) from None
    return key, lock


def producer_sha256() -> str:
    """Return the SHA-256 of the installed av_wrf Python tree."""
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


# cli/env.py owns AV_WRF_BUILD_MANIFEST. Post and publish use this container default.
_SOLVER_MANIFEST = Path("/opt/av-wrf/build-manifest.json")
_REPLAY_DIGEST = "sha256:" + "0" * 64


def _solver_build(manifest: BuildManifest) -> BuildManifest:
    return replace(manifest, oci_digest="")


def _same_solved_output(stored: RunLock, fresh: RunLock) -> bool:
    # Digest and producer hash cover the Python tree. wrfout stays valid when
    # solver commits, patches, compiler, MPI, config, geography, and cycle match.
    left = replace(
        stored, producer_sha256=None, build_manifest=_solver_build(stored.build_manifest)
    )
    right = replace(fresh, producer_sha256=None, build_manifest=_solver_build(fresh.build_manifest))
    return left == right


def _installed_solver_matches(lock: RunLock, path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return False
        installed = parse_build_manifest(raw, _REPLAY_DIGEST)
    except (OSError, ValueError):
        return False
    return _solver_build(installed) == _solver_build(lock.build_manifest)


def verify_producer_sha256(
    lock: RunLock,
    *,
    allow_solved_replay: bool = False,
    replay_manifest: Path | None = None,
) -> None:
    """Verify the producer tree, or replay wrfout under the same solver build."""
    if lock.producer_sha256 is None or lock.producer_sha256 == producer_sha256():
        return
    # Solve leaves this unset so a cache miss cannot integrate drifted namelists.
    path = replay_manifest
    if path is None and allow_solved_replay and _SOLVER_MANIFEST.is_file():
        path = _SOLVER_MANIFEST
    if path is not None and _installed_solver_matches(lock, path):
        return
    raise ValueError("Producer code SHA-256 drifted from frozen RunLock")


def _validate_mpi_mesh(mpi_ranks: int, e_we: int, e_sn: int) -> None:
    # WRF's RSL_LITE requires at least ten cells per patch.
    # https://github.com/wrf-model/WRF/blob/v4.8.0/external/RSL_LITE/module_dm.F
    max_x, max_y = e_we // MIN_PATCH_CELLS, e_sn // MIN_PATCH_CELLS
    if mpi_ranks > max_x * max_y:
        raise ValueError("RunLock mpi_ranks exceeds WRF's 10-cell minimum patch width")
    nproc_x, nproc_y = native_decomposition(mpi_ranks)
    if e_we // nproc_x < MIN_PATCH_CELLS or e_sn // nproc_y < MIN_PATCH_CELLS:
        raise ValueError("RunLock mpi_ranks creates a WRF patch narrower than 10 cells")


def _build_run_lock(
    b: LoadedBundle,
    window: CycleWindow,
    attempt_id: str,
    mpi_ranks: int,
    build_manifest: BuildManifest,
    geog_bundle_sha256: str,
    producer_sha256: str | None,
) -> RunLock:
    if isinstance(mpi_ranks, bool) or mpi_ranks < 1:
        raise ValueError("RunLock mpi_ranks must be >= 1")
    nested = nesting_active(b.domain, b.primary_source.grid_spacing_deg)
    _validate_mpi_mesh(mpi_ranks, *_mesh_shape(b))
    if build_manifest.oci_digest != "host-dev-unpinned" and (
        not re.fullmatch(r"sha256:[0-9a-f]{64}", build_manifest.oci_digest)
        or not re.fullmatch(r"[0-9a-f]{64}", geog_bundle_sha256)
    ):
        raise ValueError("Live RunLock requires a pinned OCI digest and --geog-file")
    if producer_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", producer_sha256):
        raise ValueError("RunLock producer_sha256 must be a SHA-256 hex digest")
    return RunLock(
        product_id=b.product.product_id,
        model_id=b.product.model_id,
        cycle_partition=window.cycle_partition,
        attempt_id=attempt_id,
        forcing_cycle_utc=window.forcing_cycle_utc,
        wrf_init_utc=window.wrf_init_utc,
        publish_origin_utc=window.publish_origin_utc,
        spinup_hours=b.product.spinup_hours,
        lead_hours=window.lead_hours,
        forcing_profile_id=b.primary_source.profile_id,
        domain_profile_id=b.domain.profile_id,
        science_profile_id=b.science.profile_id,
        output_profile_id=b.output.profile_id,
        config_sha256=b.config_sha256,
        geog_bundle_sha256=geog_bundle_sha256,
        build_manifest=build_manifest,
        mpi_ranks=mpi_ranks,
        producer_sha256=producer_sha256,
        max_dom=2 if nested else 1,
        active_domain_id=2 if nested else 1,
    )


def load_run_lock(
    store: ObjectStore,
    product_id: str,
    cycle_partition: str,
    attempt_id: str,
    *,
    bundle: LoadedBundle,
) -> RunLock:
    """Read a RunLock and verify its attempt key and configured cycle binding."""
    require_path_segment(product_id, "product_id")
    require_path_segment(attempt_id, "attempt_id")
    if not re.fullmatch(r"[0-9]{8}/[0-9]{2}", cycle_partition):
        raise ValueError("cycle_partition must be YYYYMMDD/HH")
    raw_bytes = store.get_bytes(run_lock_key(product_id, cycle_partition, attempt_id))
    if raw_bytes is None:
        raise FileNotFoundError(
            f"Missing run.lock.json for {product_id} {cycle_partition} ({attempt_id})"
        )
    doc = json.loads(raw_bytes)
    if not isinstance(doc, dict):
        raise ValueError("Expected JSON object in run.lock.json")
    lock = RunLock.from_doc(doc)
    if (lock.product_id, lock.cycle_partition, lock.attempt_id) != (
        product_id,
        cycle_partition,
        attempt_id,
    ):
        raise ValueError("RunLock identity disagrees with its object key")
    if lock.config_sha256 != bundle.config_sha256:
        raise ValueError("Config bundle SHA-256 drifted from frozen RunLock")
    window = resolve_cycle_window(bundle.product, bundle.output, cycle_partition)
    expected = _build_run_lock(
        bundle,
        window,
        attempt_id,
        lock.mpi_ranks,
        lock.build_manifest,
        lock.geog_bundle_sha256,
        lock.producer_sha256,
    )
    if lock != expected:
        raise ValueError("RunLock disagrees with configured product, profiles, or cycle window")
    return lock


def prep_cycle_namelists(
    config_root: Path,
    store: ObjectStore,
    *,
    product_id: str,
    cycle_partition: str,
    attempt_id: str,
    work_dir: Path,
    bundle: LoadedBundle | None = None,
) -> tuple[Path, Path]:
    """Verify RunLock and write WPS/real/WRF namelists, history sidecar and forcing subset."""
    b = load_bundle(config_root, product_id) if bundle is None else bundle
    lk = load_run_lock(store, product_id, cycle_partition, attempt_id, bundle=b)
    source = b.primary_source
    _, _, subset = forcing_subset(lk.product_id, lk, source, b.domain)
    work_dir.mkdir(parents=True, exist_ok=True)
    wps_path, wrf_path = work_dir / "namelist.wps", work_dir / "namelist.input"
    wps_path.write_text(
        render_fortran_namelist(compile_wps_namelist_sections(b.domain, b.science, lk, source)),
        encoding="utf-8",
    )
    integration = compile_wrf_run_namelist(b.domain, b.science, lk, source)
    wrf_path.write_text(render_fortran_namelist(integration), encoding="utf-8")
    if "iofields_filename" in integration["time_control"]:
        (work_dir / MYNN_HISTORY_FILE).write_text(MYNN_HISTORY_TEXT, encoding="utf-8")
    (work_dir / "namelist.input.real").write_text(
        render_fortran_namelist(
            compile_wrf_run_namelist(b.domain, b.science, lk, source, for_real=True)
        ),
        encoding="utf-8",
    )
    (work_dir / "forcing_subset.json").write_bytes(json_bytes(subset))
    return wps_path, wrf_path


__all__ = [
    "check_all_products",
    "check_product_config",
    "load_run_lock",
    "plan_product_cycle",
    "prep_cycle_namelists",
    "producer_sha256",
    "verify_producer_sha256",
]

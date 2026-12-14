"""ObjectStore protocol, key builders, streaming hashes, exclusive cycle lock, and CAS."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import threading
import unicodedata
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from urllib.parse import unquote, urlparse
from weakref import WeakValueDictionary

from av_wrf.runner.s3 import CASConflict as CASConflict
from av_wrf.runner.s3 import S3Config, S3Store, StoredObject

_INPROC_LOCKS_GUARD = threading.Lock()
_INPROC_LOCKS: WeakValueDictionary[Path, threading.Lock] = WeakValueDictionary()


def _inproc_lock_for(path: Path) -> threading.Lock:
    with _INPROC_LOCKS_GUARD:
        lk = _INPROC_LOCKS.get(path)
        if lk is None:
            lk = threading.Lock()
            _INPROC_LOCKS[path] = lk
        return lk


@contextlib.contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    with _inproc_lock_for(path), path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _copy_sha256_file(source: Path, destination: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as src, destination.open("xb") as dst:
        while chunk := src.read(1024 * 1024):
            dst.write(chunk)
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(obj: object) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def run_lock_key(product_id: str, cycle_partition: str, attempt_id: str) -> str:
    return f"runs/{product_id}/{cycle_partition}/attempts/{attempt_id}/run.lock.json"


def solver_receipt_key(product_id: str, cycle_partition: str, attempt_id: str) -> str:
    return f"runs/{product_id}/{cycle_partition}/attempts/{attempt_id}/solver_receipt.json"


def post_manifest_key(product_id: str, cycle_partition: str, attempt_id: str) -> str:
    return f"runs/{product_id}/{cycle_partition}/attempts/{attempt_id}/post_manifest.json"


def attempt_stage_prefix(product_id: str, cycle_partition: str, attempt_id: str) -> str:
    return f"runs/{product_id}/{cycle_partition}/attempts/{attempt_id}/staged"


def published_cycle_prefix(model_id: str, cycle_partition: str) -> str:
    return f"upstream/{model_id}/{cycle_partition}"


def synthetic_cycle_prefix(model_id: str, cycle_partition: str) -> str:
    return f"fixtures/synthetic/{model_id}/{cycle_partition}"


class ObjectStore(Protocol):
    """Exclusive writes return payload SHA-256. CAS uses opaque backend tokens."""

    def get_bytes(self, key: str) -> bytes | None: ...
    def get_with_token(self, key: str) -> tuple[bytes | None, str | None]: ...
    def ensure_durable(self, key: str) -> None: ...
    def put_if_absent(self, key: str, payload: bytes) -> str: ...
    def list_prefix(self, prefix: str) -> tuple[StoredObject, ...]: ...
    def delete_objects(self, keys: Sequence[str]) -> None: ...
    def delete_prefix(self, prefix: str) -> None: ...
    def compare_and_swap(self, key: str, payload: bytes, expected_token: str | None) -> str: ...
    def cycle_lock(self, prefix: str) -> AbstractContextManager[None]: ...


def put_idempotent(
    store: ObjectStore,
    key: str,
    payload: bytes,
    *,
    equiv: Callable[[bytes, bytes], bool] | None = None,
) -> str:
    """Write payload if absent; succeed on retry iff existing matches SHA-256 or equiv()."""
    try:
        return store.put_if_absent(key, payload)
    except FileExistsError:
        existing = store.get_bytes(key)
        if existing is not None and (existing == payload or (equiv and equiv(existing, payload))):
            return sha256_hex(existing)
        raise


def _ignore_missing_path(_operation: object, _path: str, exc: BaseException) -> None:
    if not isinstance(exc, FileNotFoundError):
        raise exc


def _cas_token_for_bytes(payload: bytes) -> str:
    return f"etag:{sha256_hex(payload)}"


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class LocalFileStore:
    """Atomic, synced writes and exclusive flock on a local POSIX filesystem."""

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir.resolve()
        self._locks = self._root / ".locks"
        if not self._root.is_dir():
            ancestor = next(parent for parent in self._root.parents if parent.is_dir())
            self._root.mkdir(parents=True, exist_ok=True)
            for parent in self._root.parents:
                _sync_directory(parent)
                if parent == ancestor:
                    break

    def _resolve(self, key: str) -> Path:
        clean = key.lstrip("/")
        if not clean:
            raise ValueError("Store key must be non-empty")
        target = (self._root / clean).resolve()
        if self._root not in target.parents:
            raise ValueError(f"Store key escapes root directory: {key}")
        if target.relative_to(self._root).parts[0].casefold() == self._locks.name:
            raise ValueError("Store key uses the reserved lock directory")
        return target

    def get_bytes(self, key: str) -> bytes | None:
        path = self._resolve(key)
        try:
            return path.read_bytes() if path.is_file() else None
        except FileNotFoundError:
            return None

    def get_with_token(self, key: str) -> tuple[bytes | None, str | None]:
        raw = self.get_bytes(key)
        if raw is None:
            return None, None
        return raw, _cas_token_for_bytes(raw)

    def put_if_absent(self, key: str, payload: bytes) -> str:
        path = self._resolve(key)
        try:
            if path.is_file():
                raise FileExistsError(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._write_atomic(path, payload, replace=False)
        except FileExistsError as exc:
            # A previous write may have installed the object before its directory sync failed.
            self.ensure_durable(key)
            raise FileExistsError(f"Immutable object already exists: {key}") from exc
        return sha256_hex(payload)

    def ensure_durable(self, key: str) -> None:
        """Sync the existing object and its directories, serialized with CAS replacement."""
        path = self._resolve(key)
        # CAS may replace the inode after a read; sync the current inode while holding its lock.
        with _exclusive_lock(self._lock_path("cas", path)), path.open("rb") as existing:
            os.fsync(existing.fileno())
            self._sync_object_parents(path)

    def _sync_object_parents(self, path: Path) -> None:
        # Sync every ancestor bottom-up, including newly created intermediate directories.
        for parent in path.parents:
            _sync_directory(parent)
            if parent == self._root:
                break

    def _write_atomic(self, path: Path, payload: bytes, *, replace: bool) -> None:
        tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        install = os.replace if replace else os.link
        try:
            with tmp.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            install(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        self._sync_object_parents(path)

    @contextlib.contextmanager
    def _cycle_writer(self, prefix: str) -> Iterator[Callable[[str, bytes], None]]:
        """Prepare a cycle under its held lock and install it with one directory rename."""
        target = self._resolve(prefix)
        scratch = target.with_name(f".{target.name}.promotion")
        if scratch.exists():
            shutil.rmtree(scratch)
        scratch.mkdir(parents=True)

        def write(rel_key: str, payload: bytes) -> None:
            path = scratch / rel_key
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())

        def abort_walk(exc: OSError) -> None:
            raise exc

        try:
            yield write
            # The private tree can sync each directory once before the public rename.
            for directory, _, _ in os.walk(scratch, topdown=False, onerror=abort_walk):
                _sync_directory(Path(directory))
            if (target / "_ready.json").exists():
                raise FileExistsError(f"Cycle already committed: {prefix}")
            if target.exists():
                self.delete_prefix(prefix)
            scratch.rename(target)
            self._sync_object_parents(target / "_ready.json")
        finally:
            if scratch.exists():
                shutil.rmtree(scratch)

    def list_prefix(self, prefix: str) -> tuple[StoredObject, ...]:
        target = self._resolve(prefix)
        if not target.exists():
            return ()
        paths = [target] if target.is_file() else []
        if not paths:
            for directory, dirs, files in os.walk(target):
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                paths.extend(Path(directory) / n for n in files if not n.startswith("."))
        found: list[StoredObject] = []
        for path in paths:
            with contextlib.suppress(FileNotFoundError):
                mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
                found.append(StoredObject(path.relative_to(self._root).as_posix(), mtime))
        return tuple(sorted(found, key=lambda obj: obj.key))

    def delete_objects(self, keys: Sequence[str]) -> None:
        parents: set[Path] = set()
        for key in keys:
            target = self._resolve(key)
            target.unlink(missing_ok=True)
            parents.add(target.parent)
        for cur in sorted(parents, key=lambda p: len(p.parts), reverse=True):
            while cur != self._root:
                try:
                    cur.rmdir()
                except OSError:
                    break
                cur = cur.parent
            if cur.is_dir():
                _sync_directory(cur)

    def delete_prefix(self, prefix: str) -> None:
        target = self._resolve(prefix)
        try:
            if target.is_dir():
                shutil.rmtree(target, onexc=_ignore_missing_path)
            else:
                target.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        for parent in target.parents:
            try:
                _sync_directory(parent)
                break
            except FileNotFoundError:
                if parent == self._root:
                    raise

    def _lock_path(self, kind: str, target: Path) -> Path:
        self._locks.mkdir(exist_ok=True)
        if self._locks.is_symlink():
            raise ValueError("Store lock directory must be a real directory")
        # Case and normalization aliases share one lock on macOS volumes.
        key = unicodedata.normalize("NFD", target.relative_to(self._root).as_posix()).casefold()
        key_hash = sha256_hex(os.fsencode(key))
        return self._locks / f"{kind}-{key_hash}.lock"

    def cycle_lock(self, prefix: str) -> AbstractContextManager[None]:
        """Hold a stable thread and OS lock through promotion and prefix replacement."""
        return _exclusive_lock(self._lock_path("cycle", self._resolve(prefix)))

    def compare_and_swap(self, key: str, payload: bytes, expected_token: str | None) -> str:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _exclusive_lock(self._lock_path("cas", path)):
            _, actual_tok = self.get_with_token(key)
            if expected_token != actual_tok:
                raise CASConflict(
                    f"CAS conflict on {key}: expected {expected_token}, found {actual_tok}"
                )
            self._write_atomic(path, payload, replace=True)
        return _cas_token_for_bytes(payload)


def open_store(store_uri: str, *, s3: S3Config | None = None) -> ObjectStore:
    """Open a local path or an explicitly configured S3-compatible store."""
    if not store_uri.strip():
        raise ValueError("Store path or URI is required")
    parsed = urlparse(store_uri)
    if parsed.scheme in ("", "file"):
        if parsed.scheme == "file" and (parsed.netloc not in ("", "localhost") or not parsed.path):
            raise ValueError("Use a local path or a file:// URI with a local filesystem path")
        raw_path = unquote(parsed.path) if parsed.scheme == "file" else store_uri
        return LocalFileStore(Path(raw_path))
    if parsed.scheme == "s3":
        if s3 is None:
            raise ValueError("S3 credentials and endpoint configuration are required")
        return S3Store(store_uri, s3)
    raise ValueError(f"Unsupported store scheme '{parsed.scheme}://'; use file:// or s3://")


def forcing_cycle_lock(directory: Path) -> AbstractContextManager[None]:
    """Serialize forcing installation and manifest sealing in one directory."""
    directory.mkdir(parents=True, exist_ok=True)
    return LocalFileStore(directory).cycle_lock("forcing-cycle")

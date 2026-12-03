"""Shared, dependency-light utilities: hashing, atomic IO, manifests, content-aware completion records.

Design rules:
  * every task writes into its own isolated directory; a collector merges per-task records later;
  * a task is "done" only if its completion record exists *and* the hashes of its inputs still match;
  * a backend failure is recorded with its exit code and never converted into an empty "success";
  * missing values are explicit nulls, never fabricated zeros.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import platform
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import paths

CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

# ---------------------------------------------------------------------------------------------- time


def utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------- hashing


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def seq_hash(seq: str, n: int = 12) -> str:
    """Stable short hash of a (case-normalised) sequence; the identity key for de-duplication."""
    return sha256_text(seq.strip().upper())[:n]


def json_hash(obj: Any) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")))


def path_hash(path: str | os.PathLike | None) -> str | None:
    """sha256 of a file, or of a directory's (relative path, file hash) listing; None if missing."""
    if path is None:
        return None
    p = Path(path)
    if p.is_file():
        return sha256_file(p)
    if p.is_dir():
        h = hashlib.sha256()
        for f in sorted(p.rglob("*")):
            if f.is_file():
                h.update(str(f.relative_to(p)).encode())
                h.update(sha256_file(f).encode())
        return h.hexdigest()
    return None


# ---------------------------------------------------------------------------------------------- atomic IO


def atomic_write_bytes(path: str | os.PathLike, data: bytes) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix="." + p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        um = os.umask(0)  # mkstemp creates 0600; restore normal umask-based permissions (group-readable results)
        os.umask(um)
        os.chmod(tmp, 0o666 & ~um)
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | os.PathLike, obj: Any, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(obj, indent=indent, sort_keys=True, default=str) + "\n")


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def append_jsonl(path: str | os.PathLike, record: Mapping[str, Any]) -> None:
    """Append one JSON line. Intended for a *single writer* (controller/collector); tasks write own files."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, default=str, separators=(",", ":")) + "\n"
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with open(p, "r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def load_yaml(path: str | os.PathLike) -> Any:
    import yaml  # local import keeps module import light

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------------------------- code identity


def code_fingerprint(extra_dirs: Iterable[str | os.PathLike] = ()) -> str:
    """Hash of the package source + configs: stamps every manifest so stale results are detectable."""
    h = hashlib.sha256()
    roots = [paths.ROOT / "src" / "glp1r_design", paths.CONFIGS, *map(Path, extra_dirs)]
    for r in roots:
        if not r.exists():
            continue
        for f in sorted(r.rglob("*")):
            if f.is_file() and f.suffix in {".py", ".yaml", ".yml", ".json", ".sbatch", ".sh", ".tsv", ".toml"}:
                h.update(str(f.relative_to(paths.ROOT)).encode())
                h.update(sha256_file(f).encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------- manifests


def host_info() -> dict:
    return {
        "hostname": socket.gethostname().split(".")[0],
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def write_manifest(
    task_dir: str | os.PathLike,
    *,
    task_id: str,
    command: Iterable[str] | str,
    inputs: Mapping[str, str | os.PathLike | None],
    outputs: Mapping[str, str | os.PathLike | None] | None = None,
    params: Mapping[str, Any] | None = None,
    exit_code: int | None = None,
    started: str | None = None,
    finished: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict:
    """Write <task_dir>/manifest.json: what ran, on which hashed inputs, with which code, and how it ended."""
    td = Path(task_dir)
    rec = {
        "task_id": task_id,
        "command": command if isinstance(command, str) else list(command),
        "params": dict(params or {}),
        "inputs": {k: {"path": str(v) if v is not None else None, "sha256": path_hash(v)} for k, v in inputs.items()},
        "outputs": {k: {"path": str(v) if v is not None else None, "sha256": path_hash(v)} for k, v in (outputs or {}).items()},
        "code_fingerprint": code_fingerprint(),
        "host": host_info(),
        "started_utc": started,
        "finished_utc": finished,
        "exit_code": exit_code,
        "extra": dict(extra or {}),
    }
    atomic_write_json(td / "manifest.json", rec)
    return rec


def input_signature(inputs: Mapping[str, str | os.PathLike | None], params: Mapping[str, Any] | None = None) -> str:
    sig = {k: path_hash(v) for k, v in sorted(inputs.items())}
    sig["__params__"] = json_hash(params or {})
    sig["__code__"] = code_fingerprint()
    return json_hash(sig)


def mark_done(task_dir: str | os.PathLike, signature: str, exit_code: int = 0, note: str | None = None) -> None:
    atomic_write_json(Path(task_dir) / "DONE.json", {"signature": signature, "exit_code": exit_code, "note": note,
                                                      "finished_utc": utc_now_iso()})


def mark_failed(task_dir: str | os.PathLike, signature: str, exit_code: int, reason: str) -> None:
    atomic_write_json(Path(task_dir) / "FAILED.json", {"signature": signature, "exit_code": exit_code, "reason": reason,
                                                        "finished_utc": utc_now_iso()})


def is_done(task_dir: str | os.PathLike, signature: str) -> bool:
    """True only if a successful DONE record exists AND its signature equals the current input signature."""
    f = Path(task_dir) / "DONE.json"
    if not f.exists():
        return False
    try:
        rec = read_json(f)
    except Exception:
        return False
    return rec.get("exit_code") == 0 and rec.get("signature") == signature


# ---------------------------------------------------------------------------------------------- sequences


def validate_sequence(seq: str, min_len: int = 10, max_len: int = 250) -> list[str]:
    """Return a list of problems (empty list = valid canonical linear single-chain sequence)."""
    problems: list[str] = []
    if not isinstance(seq, str) or not seq:
        return ["empty sequence"]
    if seq != seq.strip():
        problems.append("leading/trailing whitespace")
    bad = sorted(set(seq.strip()) - CANONICAL_AA)
    if bad:
        problems.append("non-canonical characters: " + "".join(bad))
    n = len(seq.strip())
    if n < min_len:
        problems.append(f"length {n} < {min_len}")
    if n > max_len:
        problems.append(f"length {n} > {max_len}")
    return problems


# ---------------------------------------------------------------------------------------------- logging


def get_logger(name: str = "glp1r", level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)sZ %(levelname)s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%S"))
        log.addHandler(h)
        log.setLevel(level)
    return log

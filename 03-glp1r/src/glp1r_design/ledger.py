"""Candidate ledger: idempotent merge of per-task records and evidence tables (`glp1r ledger ...`).

Outputs (``ledger/``; rebuilt by a single writer under a lock, each file replaced atomically, ``ledger_state.json`` last):
  candidates.parquet (+ candidates.tsv mirror)  one wide row per cand_id (docs/data_contracts.md prefixes)
  designs.parquet                               one row per design record (lineage_id, cand_id)
  lineages.parquet                              one row per lineage_id (backbone/trajectory; includes sequence-less backbones)
  predictions.parquet                           one row per prediction_id (pred_/geom_ metrics + stratum keys)
  rejections.tsv                                stage, reason code, evidence path
  task_status.tsv                               done/failed/stale/... per task (failures are NOT rejections)
  funnel.json                                   stage counts with denominators, lineage counts and Wilson/Clopper-Pearson intervals
  schema.json                                   column dictionaries (schemas.write_schema)
  ledger_state.json                             input hashes, base signature, output hashes, warnings

Rules enforced here:
* only tasks with a DONE.json (exit_code 0) whose manifest input hashes still match are merged; FAILED / incomplete / stale
  tasks are listed in task_status.tsv, never converted into candidates or "non-binders";
* duplicate sequences collapse to one cand_id and keep every lineage_id (independent-lineage counts use lineage_id);
* missing values stay explicit nulls (no fabricated zeros); undocumented columns with a known prefix are kept and reported;
* controls (run stage `controls`, flagged, or matched against the control registry/list) are flagged `id_is_control` and
  fixtures `id_is_fixture`; both are excluded from the funnel and can never be selected or exported.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import io
import json
import math
import os
import re
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd

from . import common, developability as dev, paths, schemas as S
from .schemas import Layout

LEDGER_CODE_VERSION = "1.0.0"
MAX_WARNINGS = 200
STAGE_RESTRICTIVENESS = {"controls": 0, "smoke": 1, "pilot": 2, "prod": 3, "final": 4}


class LedgerError(RuntimeError):
    """Base class for ledger failures."""


class LedgerLockError(LedgerError):
    """Another writer holds the ledger lock."""


class LedgerInconsistent(LedgerError):
    """Ledger tables do not match ledger_state.json (torn or tampered write)."""


class ControlGuardUnavailable(LedgerError):
    """Neither the control registry nor controls.json could be used: control exclusion cannot be verified."""


class RecordError(ValueError):
    """A per-task record violates the input contract."""


# --------------------------------------------------------------------------------------------- default sources

DEFAULT_SOURCES: dict[str, dict[str, Any]] = {
    "designs": {"patterns": ["runs/*/tasks/*/candidates.tsv", "runs/*/tasks/*/candidates.jsonl"]},
    "lineages": {"patterns": ["runs/*/tasks/*/lineages.tsv", "runs/*/tasks/*/lineages.jsonl"]},
    "predictions": {"patterns": ["runs/*/tasks/*/predictions.tsv", "runs/*/tasks/*/predictions.jsonl"]},
    "geometry": {"patterns": ["runs/*/tasks/*/geometry*.tsv", "runs/*/metrics/geometry*.tsv", "runs/*/tasks/*/geom_structures*.tsv",
                              "runs/*/metrics/**/geom_structures*.tsv", "ledger/evidence/**/geom_structures*.tsv"],
                 "key": ["prediction_id"], "prefixes": ["geom_", "pred_", "res_"]},
    "mechanism": {"patterns": ["runs/*/tasks/*/mechanism/*.json", "runs/*/metrics/**/mechanism/*.json", "ledger/evidence/**/mechanism/*.json"]},
    "early_filter": {"patterns": ["runs/*/tasks/*/early_filter*.tsv", "runs/*/metrics/early_filter*.tsv"],
                     "key": ["lineage_id", "cand_id"], "prefixes": ["geom_"]},
    "novelty": {"patterns": ["runs/*/novelty/**/novelty_results.tsv", "runs/*/tasks/*/novelty_results.tsv",
                             "runs/*/tasks/*/novelty/**/novelty_results.tsv", "ledger/evidence/**/novelty_results.tsv"],
                "key": ["cand_id"], "prefixes": ["nov_"]},
    "clusters": {"patterns": ["runs/*/clusters/*.tsv", "ledger/evidence/clusters*.tsv"], "key": ["cand_id"], "prefixes": ["clu_"]},
    "review": {"patterns": ["ledger/evidence/review*.tsv"], "key": ["cand_id"], "prefixes": ["rev_ann_"]},
}

TASK_PATH_RE = re.compile(r"^runs/(?P<run>[^/]+)/tasks/(?P<task>[^/]+)/")
RANKING_FILES = ("ranking.parquet", "strata.parquet", "ranking_report.json", "rank_rejections.tsv")


# --------------------------------------------------------------------------------------------- notes / helpers


@dataclass
class Notes:
    warnings: list[str] = field(default_factory=list)
    ignored_columns: dict[str, list[str]] = field(default_factory=dict)
    undocumented_columns: dict[str, list[str]] = field(default_factory=dict)
    n_warnings_total: int = 0

    def warn(self, msg: str) -> None:
        self.n_warnings_total += 1
        if len(self.warnings) < MAX_WARNINGS:
            self.warnings.append(msg)

    def ignore(self, source: str, cols: Iterable[str]) -> None:
        cols = sorted(set(cols))
        if cols:
            cur = set(self.ignored_columns.get(source, []))
            self.ignored_columns[source] = sorted(cur | set(cols))

    def undocumented(self, table: str, cols: Iterable[str]) -> None:
        cols = sorted(set(cols))
        if cols:
            cur = set(self.undocumented_columns.get(table, []))
            self.undocumented_columns[table] = sorted(cur | set(cols))

    def as_dict(self) -> dict[str, Any]:
        return {"warnings": self.warnings, "n_warnings_total": self.n_warnings_total,
                "ignored_columns": self.ignored_columns, "undocumented_columns": self.undocumented_columns}


def _is_missing(v: Any) -> bool:
    return v is None or v is pd.NA or (isinstance(v, float) and v != v)


def _json_list(values: Iterable[Any]) -> str:
    return json.dumps(list(values), sort_keys=True, separators=(",", ":"), default=S._json_default)


def _jloads(v: Any, default: Any = None) -> Any:
    if _is_missing(v) or v == "":
        return default
    if isinstance(v, (list, dict)):
        return v
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return default


def _restrictive(a: str | None, b: str | None) -> str | None:
    """More restrictive of two run stages (lower rank); a missing stage defers to the other."""
    if a is None:
        return b
    if b is None:
        return a
    return a if STAGE_RESTRICTIVENESS[a] <= STAGE_RESTRICTIVENESS[b] else b


def _read_bytes(path: Path) -> tuple[bytes, str]:
    data = path.read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def _read_table_bytes(data: bytes, suffix: str) -> pd.DataFrame:
    """TSV / JSONL bytes -> DataFrame of raw cells (strings for TSV); nested JSON cells become JSON text."""
    if suffix == ".tsv":
        if not data.strip():
            return pd.DataFrame()
        try:
            return pd.read_csv(io.BytesIO(data), sep="\t", dtype=str, keep_default_na=False, na_values=[""])
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    if suffix == ".jsonl":
        rows = [json.loads(ln) for ln in data.decode("utf-8").splitlines() if ln.strip()]
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame.from_records(rows)
        for c in df.columns:
            if df[c].map(lambda v: isinstance(v, (list, dict))).any():
                df[c] = df[c].map(lambda v: json.dumps(v, sort_keys=True, separators=(",", ":"), default=S._json_default)
                                  if isinstance(v, (list, dict)) else v)
        return df
    raise ValueError(f"unsupported table format {suffix!r}")


def _tabular_hash(*parts: Any) -> str:
    return common.json_hash(list(parts))


# --------------------------------------------------------------------------------------------- lock


class LedgerLock:
    """Single-writer lock implemented with an atomically created lock file (works on shared file systems).

    A lock held by a dead process on this host, or older than ``stale_after_s``, is treated as stale and removed with a warning.
    """

    def __init__(self, path: Path, timeout_s: float = 60.0, stale_after_s: float = 6 * 3600.0):
        self.path = Path(path)
        self.timeout_s = float(timeout_s)
        self.stale_after_s = float(stale_after_s)
        self._held = False

    def _owner(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return None

    def _is_stale(self) -> bool:
        info = self._owner()
        if info is None:
            return True  # unreadable/empty lock file left by a crash
        age = time.time() - float(info.get("epoch", 0))
        if info.get("host") == socket.gethostname():
            pid = int(info.get("pid", -1))
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                pass
        return age > self.stale_after_s

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + self.timeout_s
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664)
            except FileExistsError:
                if self._is_stale():
                    with contextlib.suppress(FileNotFoundError):
                        self.path.unlink()
                    continue
                if time.time() >= deadline:
                    raise LedgerLockError(f"ledger is locked by {self._owner()} ({self.path}); not acquired within {self.timeout_s}s")
                time.sleep(0.1)
                continue
            with os.fdopen(fd, "w") as fh:
                json.dump({"pid": os.getpid(), "host": socket.gethostname(), "epoch": time.time(), "utc": common.utc_now_iso()}, fh)
            self._held = True
            return

    def release(self) -> None:
        if self._held:
            with contextlib.suppress(FileNotFoundError):
                self.path.unlink()
            self._held = False

    def __enter__(self) -> "LedgerLock":
        self.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


# --------------------------------------------------------------------------------------------- control guard


def _extract_control_entries(obj: Any) -> list[tuple[str | None, str]]:
    found: list[tuple[str | None, str]] = []
    seq_keys = ("sequence", "sequence_canonical", "canonical_sequence", "seq", "one_letter_sequence")
    id_keys = ("control_id", "id", "name")

    def rec(o: Any) -> None:
        if isinstance(o, dict):
            seq = next((o[k] for k in seq_keys if isinstance(o.get(k), str) and o[k].strip()), None)
            if seq and re.fullmatch(r"[A-Za-z]+", seq.strip()):
                cid = next((o[k] for k in id_keys if isinstance(o.get(k), str)), None)
                found.append((cid, seq.strip().upper()))
            for v in o.values():
                rec(v)
        elif isinstance(o, list):
            for v in o:
                rec(v)

    rec(obj)
    return found


class ControlGuard:
    """Detects control molecules among candidates (exact id, exact sequence, containment either way).

    Uses ``glp1r_design.controls_registry.assert_not_control`` when importable (for the default project root) and the
    ``data/processed/controls/controls.json`` list otherwise/in addition. Fails closed when neither is available.
    """

    MIN_CONTAINMENT = 10

    def __init__(self, entries: Sequence[tuple[str | None, str]], registry_fn: Any = None, source: str = ""):
        self.ids = {e[0] for e in entries if e[0]}
        self.sequences = {e[1] for e in entries}
        self.registry_fn = registry_fn
        self.source = source

    @classmethod
    def load(cls, layout: Layout, *, use_registry: bool = True) -> "ControlGuard":
        entries: list[tuple[str | None, str]] = []
        sources = []
        if layout.controls_json.exists():
            entries = _extract_control_entries(json.loads(layout.controls_json.read_text()))
            if entries:
                sources.append(layout.rel(layout.controls_json))
        reg_fn = None
        if use_registry and layout.root == paths.ROOT:
            try:
                import importlib

                mod = importlib.import_module("glp1r_design.controls_registry")
                reg_fn = getattr(mod, "assert_not_control", None)
                if reg_fn is not None:
                    sources.append("glp1r_design.controls_registry.assert_not_control")
            except ModuleNotFoundError as e:
                if e.name != "glp1r_design.controls_registry":
                    raise
        if not entries and reg_fn is None:
            raise ControlGuardUnavailable(
                "cannot verify control exclusion: glp1r_design.controls_registry is not importable and "
                f"{layout.rel(layout.controls_json)} is missing or lists no sequences")
        return cls(entries, reg_fn, "+".join(sources))

    def match(self, cand_id: str | None = None, sequence: str | None = None) -> str | None:
        """Reason string if the candidate is (or contains/is contained in) a control, else None."""
        if cand_id and cand_id in self.ids:
            return f"id:{cand_id}"
        if cand_id and cand_id.startswith("CTRL-"):
            return f"id:{cand_id}"
        seq = (sequence or "").strip().upper()
        if seq:
            if seq in self.sequences:
                return "sequence"
            for cs in self.sequences:
                if len(cs) >= self.MIN_CONTAINMENT and cs in seq:
                    return "sequence_contains_control"
                if len(seq) >= self.MIN_CONTAINMENT and seq in cs:
                    return "sequence_within_control"
        if self.registry_fn is not None:
            for probe in (sequence,):
                if not probe:
                    continue
                try:
                    self.registry_fn(probe)
                except (FileNotFoundError, ImportError, KeyError, OSError, json.JSONDecodeError) as e:
                    raise ControlGuardUnavailable(f"control registry failed operationally: {type(e).__name__}: {e}") from e
                except Exception as e:  # the registry signals a control by raising
                    return f"registry:{type(e).__name__}"
        return None


# --------------------------------------------------------------------------------------------- task discovery


@dataclass
class TaskRecord:
    run_id: str
    task_id: str
    path: Path
    run_stage: str | None
    status: str
    exit_code: int | None = None
    reason: str | None = None
    finished_utc: str | None = None
    stale_inputs: list[dict[str, Any]] = field(default_factory=list)
    code_changed: bool = False
    n_design_records: int = 0
    n_prediction_records: int = 0
    hashes: dict[str, str] = field(default_factory=dict)   # control files read (DONE/FAILED/manifest) -> sha256

    def as_row(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "task_id": self.task_id, "run_stage": self.run_stage, "status": self.status,
                "exit_code": self.exit_code, "reason": self.reason, "finished_utc": self.finished_utc,
                "n_design_records": self.n_design_records, "n_prediction_records": self.n_prediction_records,
                "stale_inputs": _json_list(self.stale_inputs), "code_changed": self.code_changed}


def run_stage_of(layout: Layout, run_id: str, notes: Notes | None = None) -> str | None:
    """Stage of a run from its id and (if present) run_config.yaml; the more restrictive one wins on disagreement."""
    m = S.parse_run_id(run_id)
    s1 = m["stage"] if m else None
    s2 = None
    cfgp = layout.runs / run_id / "run_config.yaml"
    if cfgp.exists():
        try:
            cfg = common.load_yaml(cfgp)
            cand = cfg.get("stage") if isinstance(cfg, dict) else None
            if cand in S.VOCAB["run_stage"]:
                s2 = cand
            elif cand is not None and notes:
                notes.warn(f"{run_id}: run_config.yaml stage {cand!r} not in {S.VOCAB['run_stage']}")
        except Exception as e:  # unreadable config: be restrictive, never optimistic
            if notes:
                notes.warn(f"{run_id}: run_config.yaml unreadable ({type(e).__name__}: {e})")
    if s1 and s2 and s1 != s2 and notes:
        notes.warn(f"{run_id}: stage from run_id ({s1}) disagrees with run_config.yaml ({s2}); using the more restrictive")
    return _restrictive(s1, s2)


def _check_manifest_inputs(layout: Layout, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    stale = []
    for name, rec in sorted((manifest.get("inputs") or {}).items()):
        recorded = (rec or {}).get("sha256")
        p = (rec or {}).get("path")
        if p is None and recorded is None:
            continue
        cur = common.path_hash(layout.abs(p)) if p is not None else None
        if cur != recorded:
            stale.append({"input": name, "path": layout.rel(p) if p else None, "recorded_sha256": recorded, "current_sha256": cur})
    return stale


def discover_tasks(layout: Layout, run_ids: Sequence[str] | None = None, notes: Notes | None = None,
                   code_fp: str | None = None) -> dict[tuple[str, str], TaskRecord]:
    out: dict[tuple[str, str], TaskRecord] = {}
    if not layout.runs.is_dir():
        return out
    cur_code = code_fp
    for run_dir in sorted(p for p in layout.runs.iterdir() if p.is_dir()):
        if run_ids and run_dir.name not in run_ids:
            continue
        tasks_dir = run_dir / "tasks"
        if not tasks_dir.is_dir():
            continue
        stage = run_stage_of(layout, run_dir.name, notes)
        for td in sorted(p for p in tasks_dir.iterdir() if p.is_dir()):
            rec = TaskRecord(run_dir.name, td.name, td, stage, "incomplete")
            done_f, failed_f, man_f = td / "DONE.json", td / "FAILED.json", td / "manifest.json"
            try:
                if failed_f.exists():
                    data, sha = _read_bytes(failed_f)
                    rec.hashes[layout.rel(failed_f)] = sha
                    fj = json.loads(data)
                    rec.status, rec.exit_code = "failed", fj.get("exit_code")
                    rec.reason = str(fj.get("reason")) + (" (DONE.json also present)" if done_f.exists() else "")
                    rec.finished_utc = fj.get("finished_utc")
                elif done_f.exists():
                    data, sha = _read_bytes(done_f)
                    rec.hashes[layout.rel(done_f)] = sha
                    dj = json.loads(data)
                    rec.exit_code, rec.finished_utc = dj.get("exit_code"), dj.get("finished_utc")
                    if dj.get("exit_code") != 0:
                        rec.status, rec.reason = "failed", f"DONE.json records exit_code={dj.get('exit_code')!r}"
                    elif not man_f.exists():
                        rec.status, rec.reason = "no_manifest", "manifest.json missing: inputs cannot be verified"
                    else:
                        mdata, msha = _read_bytes(man_f)
                        rec.hashes[layout.rel(man_f)] = msha
                        man = json.loads(mdata)
                        rec.stale_inputs = _check_manifest_inputs(layout, man)
                        if cur_code is None:
                            cur_code = common.code_fingerprint()
                        rec.code_changed = bool(man.get("code_fingerprint") and man.get("code_fingerprint") != cur_code)
                        if rec.stale_inputs:
                            rec.status = "stale_inputs"
                            rec.reason = f"{len(rec.stale_inputs)} manifest input(s) changed after the task finished"
                        else:
                            rec.status = "done"
                else:
                    rec.reason = "no DONE.json or FAILED.json (running, crashed or never started)"
            except (OSError, ValueError) as e:
                rec.status, rec.reason = "incomplete", f"unreadable control file: {type(e).__name__}: {e}"
            out[(rec.run_id, rec.task_id)] = rec
    return out


# --------------------------------------------------------------------------------------------- reading task records

DESIGN_KEEP_PLAIN = {"sequence", "family", "design_index", "lineage_id", "parent_cand_id", "optimization_steps", "structure_path",
                     "structure_chain", "is_fixture", "is_control"}
GEN_LIKE_PREFIXES = ("gen_", "res_")


def _bool_col(df: pd.DataFrame, col: str, default: bool = False) -> pd.Series:
    if col not in df.columns:
        return pd.Series([default] * len(df), index=df.index, dtype=bool)
    s = S.coerce_series(df[col], "bool", col)
    return s.fillna(default).astype(bool)


def parse_designs(df: pd.DataFrame, task: TaskRecord, extra_families: Mapping[str, str], notes: Notes) -> pd.DataFrame:
    """Validate/normalise one task's design records. Raises RecordError (whole task becomes invalid_record)."""
    if df.empty:
        return pd.DataFrame()
    missing = [c for c in ("sequence", "family", "design_index") if c not in df.columns]
    if missing:
        raise RecordError(f"candidates file lacks required columns {missing}")
    d = df.copy()
    problems = []
    seq_raw = d["sequence"].map(lambda v: None if _is_missing(v) else str(v))
    if seq_raw.isna().any() or (seq_raw.fillna("").str.strip() == "").any():
        raise RecordError("empty sequence in design records")
    d["_had_ws"] = seq_raw != seq_raw.str.strip()
    d["sequence"] = seq_raw.str.strip()
    fam = d["family"].map(lambda v: None if _is_missing(v) else str(v).strip())
    d["family"] = fam
    for f in sorted(set(fam.dropna())):
        try:
            S.family_code(f, extra_families)
        except ValueError as e:
            problems.append(str(e))
    if fam.isna().any():
        problems.append("missing family")
    try:
        idx = S.coerce_series(d["design_index"], "int", "design_index")
    except ValueError as e:
        raise RecordError(str(e)) from e
    if idx.isna().any() or (idx < 0).any():
        problems.append("design_index must be a non-negative integer for every record")
    if problems:
        raise RecordError("; ".join(problems[:3]))
    d["design_index"] = idx.astype(int)
    d["lineage_id"] = [S.make_lineage_id(task.run_id, task.task_id, i) for i in d["design_index"]]
    if "lineage_id" in df.columns:
        given = df["lineage_id"].map(lambda v: None if _is_missing(v) else str(v))
        bad = given.notna() & (given != d["lineage_id"])
        if bad.any():
            raise RecordError(f"lineage_id disagrees with <run_id>/<task_id>/d<design_index> (e.g. {given[bad].iloc[0]!r})")
    d["run_id"], d["task_id"], d["run_stage"] = task.run_id, task.task_id, task.run_stage
    d["finished_utc"] = task.finished_utc
    try:    # an unparseable flag invalidates this task only (like a bad design_index); it must not abort the merge of every other task
        d["is_fixture"] = _bool_col(d, "is_fixture")
        d["is_control"] = _bool_col(d, "is_control")
        if "gen_known_ligand_input" in d.columns:
            d["gen_known_ligand_input"] = S.coerce_series(d["gen_known_ligand_input"], "bool", "gen_known_ligand_input")
    except ValueError as e:
        raise RecordError(str(e)) from e
    tid = S.parse_task_id(task.task_id)
    if "gen_seed" not in d.columns:
        d["gen_seed"] = int(tid["seed"]) if tid else pd.NA
    if "gen_recipe_id" not in d.columns:
        d["gen_recipe_id"] = tid["recipe"] if tid else None
    keep = DESIGN_KEEP_PLAIN | {"_had_ws", "run_id", "task_id", "run_stage", "finished_utc"}
    ignored = [c for c in d.columns if c not in keep and not c.startswith(GEN_LIKE_PREFIXES)]
    notes.ignore("designs", ignored)
    d = d[[c for c in d.columns if c in keep or c.startswith(GEN_LIKE_PREFIXES)]].copy()
    d["_row"] = np.arange(len(d))
    return d


# --------------------------------------------------------------------------------------------- evidence loading


def _expand_patterns(layout: Layout, patterns: Sequence[str]) -> list[Path]:
    seen: dict[str, Path] = {}
    for pat in patterns:
        for f in glob.glob(str(layout.root / pat), recursive=True):
            fp = Path(f)
            if fp.is_file():
                seen[layout.rel(fp)] = fp
    return [seen[k] for k in sorted(seen)]


def _task_of(rel_path: str) -> tuple[str, str] | None:
    m = TASK_PATH_RE.match(rel_path)
    return (m.group("run"), m.group("task")) if m else None


@dataclass
class EvidenceFile:
    source: str
    rel: str
    sha256: str
    frame: pd.DataFrame


def evidence_dir_status(layout: Layout, fp: Path, inputs: dict[str, str]) -> tuple[str | None, str | None]:
    """Status of the producer directory of an evidence file that does NOT live in a task directory (e.g. the output directory of
    ``glp1r evaluate`` / ``glp1r novelty run``): (None, None) when no control file (DONE/FAILED/manifest.json) exists in the file's directory
    (or, for ``<dir>/mechanism/*.json``, in ``<dir>``) -> hand-written evidence, ungated. Otherwise the same rules as for tasks: only a
    DONE.json with exit code 0 whose manifest input hashes still match is usable. Control files read are added to ``inputs``."""
    d = fp.parent.parent if fp.parent.name == "mechanism" else fp.parent
    done_f, failed_f, man_f = d / "DONE.json", d / "FAILED.json", d / "manifest.json"
    if not (done_f.exists() or failed_f.exists() or man_f.exists()):
        return None, None
    for cf in (done_f, failed_f, man_f):
        if cf.exists():
            inputs[layout.rel(cf)] = common.sha256_file(cf)
    try:
        if failed_f.exists():
            return "failed", f"FAILED.json in {layout.rel(d)}"
        if not done_f.exists():
            return "incomplete", f"no DONE.json in {layout.rel(d)}"
        dj = json.loads(done_f.read_text())
        if dj.get("exit_code") != 0:
            return "failed", f"DONE.json records exit_code={dj.get('exit_code')!r}"
        if not man_f.exists():
            return "no_manifest", f"manifest.json missing in {layout.rel(d)}"
        stale = _check_manifest_inputs(layout, json.loads(man_f.read_text()))
        return ("stale_inputs", f"{len(stale)} manifest input(s) changed") if stale else ("done", None)
    except (OSError, ValueError) as e:
        return "incomplete", f"unreadable control file: {type(e).__name__}: {e}"


def load_evidence_files(layout: Layout, name: str, spec: Mapping[str, Any], tasks: Mapping[tuple[str, str], TaskRecord],
                        notes: Notes, inputs: dict[str, str], allowed_statuses: Sequence[str] = ("done",)) -> list[EvidenceFile]:
    """Read every file of an evidence source; files inside task directories are gated by the task status, files in other producer
    directories by that directory's DONE/FAILED/manifest records (hand-written evidence without control files is not gated)."""
    out: list[EvidenceFile] = []
    for fp in _expand_patterns(layout, spec.get("patterns", [])):
        rel = layout.rel(fp)
        tk = _task_of(rel)
        if tk is not None:
            t = tasks.get(tk)
            if t is None or t.status not in allowed_statuses:
                notes.warn(f"{name}: skipped {rel} (task status {t.status if t else 'unknown'})")
                continue
        else:
            st, why = evidence_dir_status(layout, fp, inputs)
            if st is not None and st not in allowed_statuses:
                notes.warn(f"{name}: skipped {rel} (producer directory status {st}: {why})")
                continue
        suffix = fp.suffix.lower()
        if suffix not in (".tsv", ".jsonl"):
            continue
        data, sha = _read_bytes(fp)
        inputs[rel] = sha
        try:
            df = _read_table_bytes(data, suffix)
        except (ValueError, json.JSONDecodeError) as e:
            notes.warn(f"{name}: unreadable table {rel}: {type(e).__name__}: {e}")
            continue
        out.append(EvidenceFile(name, rel, sha, df))
    return out


def _restrict_evidence_columns(ef: EvidenceFile, spec: Mapping[str, Any], notes: Notes) -> pd.DataFrame | None:
    """Keep key columns + columns with an allowed prefix (auto-prefixing the listed bare names)."""
    df = ef.frame
    keys = list(spec.get("key", []))
    if df.empty:
        return None
    if keys and not any(k in df.columns for k in keys):
        notes.warn(f"{ef.source}: {ef.rel} has none of the key columns {keys}; skipped")
        return None
    prefixes = tuple(spec.get("prefixes", []))
    auto = {c: (prefixes[0] + c) for c in spec.get("auto_prefix", [])} if prefixes else {}
    df = df.rename(columns={c: n for c, n in auto.items() if c in df.columns and n not in df.columns})
    keep = [c for c in df.columns if c in keys or (prefixes and c.startswith(prefixes))]
    ignored = [c for c in df.columns if c not in keep]
    notes.ignore(f"{ef.source}:{ef.rel}", ignored)
    return df[keep].copy()


def _last_wins(df: pd.DataFrame, key: str, notes: Notes, label: str) -> pd.DataFrame:
    """Deduplicate on ``key`` keeping the last row (files are processed in sorted path order); warn on conflicts."""
    if df[key].is_unique:
        return df
    dup = df[df.duplicated(key, keep=False)]
    n_conf = 0
    for _, grp in dup.groupby(key, sort=False):
        vals = grp.drop(columns=[key]).astype(str)
        if len(vals.drop_duplicates()) > 1:
            n_conf += 1
    if n_conf:
        notes.warn(f"{label}: {n_conf} key(s) had conflicting duplicate rows; the last (sorted path order) was used")
    return df.drop_duplicates(key, keep="last")


def _evidence_by_cand_hash(files: list[EvidenceFile], spec: Mapping[str, Any], notes: Notes,
                           seq_to_hash: Mapping[str, str]) -> pd.DataFrame:
    """Concatenate candidate-level evidence into one frame keyed by ``seq_hash12`` (from cand_id or sequence)."""
    frames = []
    for ef in files:
        df = _restrict_evidence_columns(ef, spec, notes)
        if df is None:
            continue
        if "cand_id" in df.columns:
            def h(v: Any) -> str | None:
                try:
                    return S.cand_hash12(str(v))
                except ValueError:
                    return None
            df["seq_hash12"] = df["cand_id"].map(h)
            bad = df["seq_hash12"].isna()
            if bad.any():
                notes.warn(f"{ef.source}: {ef.rel}: {int(bad.sum())} row(s) with a non-candidate cand_id ignored")
            df = df.loc[~bad].drop(columns=["cand_id"])
        elif "sequence" in df.columns:
            df["seq_hash12"] = df["sequence"].map(lambda v: common.seq_hash(str(v)))
            df = df.drop(columns=["sequence"])
        else:
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["seq_hash12"])
    allf = pd.concat(frames, ignore_index=True)
    return _last_wins(allf, "seq_hash12", notes, "candidate evidence")


# --------------------------------------------------------------------------------------------- mechanism records, early-filter adapter


@dataclass
class MechanismRecord:
    cand_hash: str
    rel: str
    record: dict


def load_mechanism_records(layout: Layout, spec: Mapping[str, Any], tasks: Mapping[tuple[str, str], TaskRecord], notes: Notes,
                           inputs: dict[str, str], allowed_statuses: Sequence[str], principal_state: str) -> dict[str, MechanismRecord]:
    """Per-candidate mechanism-record JSON files written by ``glp1r evaluate geometry`` (``<out>/mechanism/<cand_id>.json``, schema
    ``mechanism_record/v1``: one entry per evaluated structure, each labelled with its own stratum). Gated like other evidence. When several
    records exist for a candidate the one with principal-state evaluations wins, then the last path in sorted order; they are never merged."""
    best: dict[str, tuple[tuple[int, str], MechanismRecord]] = {}
    for fp in _expand_patterns(layout, spec.get("patterns", [])):
        rel = layout.rel(fp)
        tk = _task_of(rel)
        if tk is not None:
            t = tasks.get(tk)
            if t is None or t.status not in allowed_statuses:
                notes.warn(f"mechanism: skipped {rel} (task status {t.status if t else 'unknown'})")
                continue
        else:
            st, why = evidence_dir_status(layout, fp, inputs)
            if st is not None and st not in allowed_statuses:
                notes.warn(f"mechanism: skipped {rel} (producer directory status {st}: {why})")
                continue
        data, sha = _read_bytes(fp)
        inputs[rel] = sha
        try:
            rec = json.loads(data)
        except ValueError as e:
            notes.warn(f"mechanism: unreadable record {rel}: {e}")
            continue
        if not isinstance(rec, dict):
            notes.warn(f"mechanism: {rel} is not a JSON object; ignored")
            continue
        try:
            h = S.cand_hash12(str(rec.get("cand_id") or fp.stem))
        except ValueError:
            notes.warn(f"mechanism: {rel} has no campaign cand_id; ignored")
            continue
        evals = rec.get("evaluations") if isinstance(rec.get("evaluations"), list) else []
        has_principal = any(isinstance(e, dict) and (e.get("stratum") or {}).get("receptor_state") == principal_state for e in evals)
        key = (1 if has_principal else 0, rel)
        if h not in best or key > best[h][0]:
            best[h] = (key, MechanismRecord(h, rel, rec))
    return {h: v[1] for h, v in best.items()}


def mechanism_contact_positions(rec: Mapping[str, Any], state: str, scenario: str, min_fraction: float) -> list[int] | None:
    """Designed-chain positions (1-based) that contact the receptor in >= ``min_fraction`` of the record's evaluations of the given
    receptor state and terminal scenario (ECD-anchor residues plus activation-segment TMD/ECL contacts); None if there is no such evaluation."""
    evals = [e for e in (rec.get("evaluations") or []) if isinstance(e, dict)
             and (e.get("stratum") or {}).get("receptor_state") == state and (e.get("stratum") or {}).get("terminal_scenario") == scenario]
    if not evals:
        return None
    counts: dict[int, int] = {}
    for e in evals:
        pos = {int(x) for x in ((e.get("ecd_anchor") or {}).get("designed_residues_1based") or [])}
        pos |= {int(c["design_index"]) for c in ((e.get("activation_segment") or {}).get("receptor_contacts_tmd_ecl") or [])
                if isinstance(c, dict) and c.get("design_index") is not None}
        for x in pos:
            counts[x] = counts.get(x, 0) + 1
    return sorted(p for p, c in counts.items() if c / len(evals) >= min_fraction)


def adapt_early_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Tables written by ``glp1r evaluate early-filter`` carry ``status`` (pass | fail | incomplete | error) and ``reasons`` (';'-joined)
    instead of ``geom_early_pass`` / ``geom_early_reasons``. incomplete/error are NOT evaluated (neither a pass nor a geometry failure)."""
    if df.empty or "geom_early_pass" in df.columns or "status" not in df.columns:
        return df
    d = df.copy()
    st = d["status"].map(lambda v: None if _is_missing(v) else str(v).strip().lower())
    d["geom_early_pass"] = st.map({"pass": "true", "fail": "false"})
    if "reasons" in d.columns:
        known = d["geom_early_pass"].notna()
        d["geom_early_reasons"] = [json.dumps([x for x in ("" if _is_missing(r) else str(r)).split(";") if x]) if k else None
                                   for r, k in zip(d["reasons"], known)]
    return d


# --------------------------------------------------------------------------------------------- format decisions / registry


def load_format_decisions(layout: Layout, notes: Notes, inputs: dict[str, str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    d = layout.format_decisions
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.json")):
        data, sha = _read_bytes(f)
        rel = layout.rel(f)
        inputs[rel] = sha
        try:
            rec = json.loads(data)
        except ValueError as e:
            notes.warn(f"format decision {rel} unreadable: {e}")
            continue
        fam = rec.get("family") or f.stem
        tc = rec.get("terminus_compatibility")
        if tc is not None and tc not in S.VOCAB["terminus_compatibility"]:
            notes.warn(f"format decision {rel}: terminus_compatibility {tc!r} not in vocabulary; treated as unresolved")
            tc = None
        out[str(fam)] = {
            "fmt_terminus_compatibility": tc,
            "fmt_branch_decision": rec.get("branch_decision"),
            "fmt_expected_tested_form": rec.get("expected_tested_form") if isinstance(rec.get("expected_tested_form"), str)
            else (json.dumps(rec.get("expected_tested_form"), sort_keys=True) if rec.get("expected_tested_form") is not None else None),
            "fmt_modeled_scenarios": json.dumps(rec.get("modeled_alternatives"), sort_keys=True)
            if rec.get("modeled_alternatives") is not None else None,
            "fmt_decision_path": rel,
            "fmt_decision_sha256": sha,
        }
    return out


def load_registry_models(layout: Layout, notes: Notes, inputs: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Tolerant read of data/processed/structures/registry.json -> {model_id: {state, construct}}."""
    f = layout.registry_json
    if not f.exists():
        return {}
    data, sha = _read_bytes(f)
    inputs[layout.rel(f)] = sha
    try:
        obj = json.loads(data)
    except ValueError as e:
        notes.warn(f"registry unreadable: {e}")
        return {}
    entries: list[dict[str, Any]] = []

    def rec(o: Any, key: str | None = None) -> None:
        if isinstance(o, dict):
            if "model_id" in o and isinstance(o["model_id"], str):
                entries.append(o)
            elif key and re.fullmatch(S.MODEL_ID_RE.pattern, key) and "state" in o:
                entries.append({**o, "model_id": key})
            for k, v in o.items():
                rec(v, k if isinstance(k, str) else None)
        elif isinstance(o, list):
            for v in o:
                rec(v)

    rec(obj)
    out: dict[str, dict[str, Any]] = {}
    for e in entries:
        cons = None
        for k in ("receptor_construct", "construct_id", "construct"):
            v = e.get(k)
            if isinstance(v, str):
                cons = v
                break
            if isinstance(v, dict):
                cons = next((v[x] for x in ("id", "construct_id", "name") if isinstance(v.get(x), str)), None)
                if cons:
                    break
        out[e["model_id"]] = {"state": e.get("state"), "construct": cons}
    return out


# --------------------------------------------------------------------------------------------- merge


class MergeResult(NamedTuple):
    changed: bool
    base_signature: str
    counts: dict[str, Any]
    notes: dict[str, Any]
    outputs: dict[str, dict[str, Any]]
    inputs: dict[str, str]


def _campaign_sequence_rules(layout: Layout) -> tuple[int, int]:
    try:
        cfg = S.load_campaign_yaml(layout)
        r = cfg.get("sequence_rules", {})
        return int(r.get("min_length", 10)), int(r.get("max_length", 250))
    except FileNotFoundError:
        return 10, 250


def _sources_config(layout: Layout) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """(evidence sources, `ledger:` block, whole ranking.yaml mapping)."""
    try:
        cfg = S.load_ranking_yaml(layout)
    except FileNotFoundError:
        cfg = {}
    block = (cfg.get("ledger") or {}) if isinstance(cfg, dict) else {}
    sources = {k: dict(v) for k, v in DEFAULT_SOURCES.items()}
    for k, v in (block.get("sources") or {}).items():
        sources[k] = {**sources.get(k, {}), **v}
    return sources, block, cfg


def _problem_codes(problems: Sequence[str]) -> list[tuple[str, str]]:
    out = []
    for p in problems:
        if "non-canonical" in p:
            out.append(("INVALID_ALPHABET", p))
        elif p.startswith("length"):
            out.append(("INVALID_LENGTH", p))
        elif "whitespace" in p:
            out.append(("WHITESPACE_IN_SEQUENCE", p))
        elif "empty" in p:
            out.append(("EMPTY_SEQUENCE", p))
        else:
            out.append(("INVALID_SEQUENCE", p))
    return out


def _contact_flags_from_predictions(pred: pd.DataFrame, min_fraction: float) -> dict[str, dict[str, list[int]]]:
    """Designed-chain positions in contact with the receptor in >= min_fraction of ok active-state mature predictions."""
    flags: dict[str, dict[str, list[int]]] = {}
    if pred.empty or "geom_contact_positions" not in pred.columns:
        return flags
    sel = pred[(pred["status"] == "ok") & (pred["receptor_state"] == "active") & (pred["terminal_scenario"] == "mature")
               & pred["geom_contact_positions"].notna()]
    for cid, grp in sel.groupby("cand_id", sort=True):
        lists = [_jloads(v, []) for v in grp["geom_contact_positions"]]
        lists = [[int(x) for x in l] for l in lists if isinstance(l, list)]
        if not lists:
            continue
        cnt: dict[int, int] = {}
        for l in lists:
            for x in set(l):
                cnt[x] = cnt.get(x, 0) + 1
        keep = sorted(p for p, c in cnt.items() if c / len(lists) >= min_fraction)
        flags[cid] = {"receptor_contact": keep}
    return flags


def _canonical_cand_map(designs: pd.DataFrame) -> dict[str, str]:
    """seq_hash12 -> canonical cand_id (first record in deterministic order)."""
    d = designs.drop_duplicates("seq_hash12", keep="first")
    return dict(zip(d["seq_hash12"], d["cand_id"]))


def build_candidates(designs: pd.DataFrame, seq_rules: tuple[int, int], guard: ControlGuard | None, notes: Notes,
                     extra_families: Mapping[str, str]) -> pd.DataFrame:
    if designs.empty:
        return S.empty_frame("candidates")
    d = designs.sort_values(["run_id", "task_id", "design_index", "_row"], kind="stable").reset_index(drop=True)
    d["seq_hash12"] = d["sequence"].map(common.seq_hash)
    d["cand_id"] = [S.make_cand_id(s, f, extra_families) for s, f in zip(d["sequence"], d["family"])]
    rows = []
    for h, g in d.groupby("seq_hash12", sort=True):
        first = g.iloc[0]
        seq = first["sequence"]
        problems = common.validate_sequence(seq, *seq_rules)
        if bool(g["_had_ws"].any()):
            problems = list(problems) + ["input sequence had leading/trailing whitespace (stripped at ingest)"]
        fams = sorted(set(g["family"]))
        stages_out = sorted({s for s in g["run_stage"] if isinstance(s, str)}) + ([None] if g["run_stage"].isna().any() else [])
        lineages = sorted(set(g["lineage_id"]))
        row: dict[str, Any] = {
            "cand_id": first["cand_id"], "sequence": seq,
            "id_family": first["family"], "id_family_code": S.family_code(first["family"], extra_families),
            "id_families_all": _json_list(fams),
            "id_primary_lineage_id": first["lineage_id"], "id_lineage_ids": _json_list(lineages), "id_n_lineages": len(lineages),
            "id_n_design_records": len(g),
            "id_run_ids": _json_list(sorted(set(g["run_id"]))), "id_run_stages": _json_list(stages_out),
            "id_task_ids": _json_list(sorted(set(g["task_id"]))),
            "id_parent_cand_id": first.get("parent_cand_id") if "parent_cand_id" in g.columns else None,
            "id_optimization_steps": first.get("optimization_steps") if "optimization_steps" in g.columns else None,
            "id_is_fixture": bool(g["is_fixture"].any()),
            "id_is_control": bool(g["is_control"].any() or (g["run_stage"] == "controls").any()),
            "id_control_match": None,
            "id_structure_design_path": first.get("structure_path") if "structure_path" in g.columns else None,
            "id_first_finished_utc": min([x for x in g["finished_utc"] if isinstance(x, str)], default=None),
            "seq_length": len(seq), "seq_valid": not problems, "seq_problems": _json_list(problems), "seq_hash12": h,
        }
        if guard is not None:
            m = guard.match(first["cand_id"], seq)
            if m:
                row["id_is_control"] = True
                row["id_control_match"] = m
        for c in g.columns:
            if c.startswith(GEN_LIKE_PREFIXES):
                v = first[c]
                row[c] = None if _is_missing(v) else v
        if "gen_known_ligand_input" in g.columns:
            # conservative over duplicate records: any declared True wins; False only if every record declares False; else undeclared
            vals = [x for x in g["gen_known_ligand_input"]]
            if any((not _is_missing(x)) and bool(x) for x in vals):
                row["gen_known_ligand_input"] = True
            elif all((not _is_missing(x)) and not bool(x) for x in vals):
                row["gen_known_ligand_input"] = False
            else:
                row["gen_known_ligand_input"] = None
        rows.append(row)
    cand = pd.DataFrame(rows)
    for fam_conflict in cand.index[cand["id_families_all"].map(lambda v: len(_jloads(v, [])) > 1)]:
        notes.warn(f"{cand.at[fam_conflict, 'cand_id']}: same sequence generated under several families "
                   f"{_jloads(cand.at[fam_conflict, 'id_families_all'])}; kept the first")
    return cand


def build_designs_table(designs: pd.DataFrame, canon: Mapping[str, str], extra_families: Mapping[str, str]) -> pd.DataFrame:
    if designs.empty:
        return pd.DataFrame()
    d = designs.sort_values(["run_id", "task_id", "design_index", "_row"], kind="stable").reset_index(drop=True)
    d["seq_hash12"] = d["sequence"].map(common.seq_hash)
    d["cand_id"] = d["seq_hash12"].map(canon)
    return d.drop(columns=[c for c in ("_row", "_had_ws") if c in d.columns])


def build_lineages(designs: pd.DataFrame, lineage_only: pd.DataFrame, early: pd.DataFrame, notes: Notes) -> pd.DataFrame:
    """One row per lineage: from design records plus sequence-less backbone records and early-filter evidence."""
    rows: dict[str, dict[str, Any]] = {}
    if not designs.empty:
        for lid, g in designs.groupby("lineage_id", sort=True):
            f = g.iloc[0]
            rows[lid] = {"lineage_id": lid, "run_id": f["run_id"], "task_id": f["task_id"], "run_stage": f["run_stage"],
                         "family": f["family"], "design_index": int(f["design_index"]),
                         "gen_seed": None if "gen_seed" not in g.columns or _is_missing(f["gen_seed"]) else int(f["gen_seed"]),
                         "n_sequences": int(g["seq_hash12"].nunique()), "cand_ids": _json_list(sorted(set(g["cand_id"]))),
                         "is_fixture": bool(g["is_fixture"].any()), "geom_early_pass": None, "geom_early_reasons": None}
    if not lineage_only.empty:
        for _, r in lineage_only.iterrows():
            lid = r["lineage_id"]
            if lid in rows:
                continue
            rows[lid] = {"lineage_id": lid, "run_id": r["run_id"], "task_id": r["task_id"], "run_stage": r["run_stage"],
                         "family": r["family"], "design_index": int(r["design_index"]), "gen_seed": None,
                         "n_sequences": 0, "cand_ids": "[]", "is_fixture": bool(r.get("is_fixture", False)),
                         "geom_early_pass": r.get("geom_early_pass"), "geom_early_reasons": r.get("geom_early_reasons")}
    lin = pd.DataFrame(list(rows.values()))
    if lin.empty:
        return S.empty_frame("lineages")
    if not early.empty:
        e = early.set_index("lineage_id")
        for col in ("geom_early_pass", "geom_early_reasons"):
            if col in e.columns:
                m = lin["lineage_id"].map(e[col])
                lin[col] = m.where(m.notna(), lin[col])
    return lin.sort_values("lineage_id").reset_index(drop=True)


def check_prediction_columns(df: pd.DataFrame) -> None:
    if df.empty:
        return
    need = ["predictor", "model_id", "terminal_scenario", "template_mode", "status"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise RecordError(f"predictions file lacks required columns {missing}")
    if "cand_id" not in df.columns and "sequence" not in df.columns:
        raise RecordError("predictions file needs a cand_id or sequence column")


def _parse_predictions(df: pd.DataFrame, task: TaskRecord, canon: Mapping[str, str], registry: Mapping[str, Mapping[str, Any]],
                       notes: Notes) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    check_prediction_columns(df)
    d = df.copy()
    if "cand_id" in d.columns:
        hashes = []
        for v in d["cand_id"]:
            try:
                hashes.append(S.cand_hash12(str(v)))
            except ValueError:
                hashes.append(None)
        d["seq_hash12"] = hashes
    else:
        d["seq_hash12"] = d["sequence"].map(lambda v: common.seq_hash(str(v)))
    d["cand_id"] = d["seq_hash12"].map(canon)
    unknown = d["cand_id"].isna()
    if unknown.any():
        notes.warn(f"{task.run_id}/{task.task_id}: {int(unknown.sum())} prediction row(s) refer to sequences absent from the design records; dropped")
        d = d.loc[~unknown].copy()
    d["run_id"], d["task_id"], d["run_stage"] = task.run_id, task.task_id, task.run_stage
    if "seed" in d.columns:
        d["seed"] = S.coerce_series(d["seed"], "int", "seed")
    else:
        d["seed"] = pd.array([pd.NA] * len(d), dtype="Int64")
    if "receptor_state" not in d.columns:
        d["receptor_state"] = None
    if "receptor_construct" not in d.columns:
        d["receptor_construct"] = None
    states, constructs, problems = [], [], []
    for _, r in d.iterrows():
        prob = []
        mid = r["model_id"] if not _is_missing(r["model_id"]) else None
        st = None if _is_missing(r["receptor_state"]) else str(r["receptor_state"])
        st_id = S.model_state(mid) if mid else None
        st_reg = (registry.get(mid) or {}).get("state") if mid else None
        if st is None:
            st = st_id or st_reg
        elif st_id and st != st_id:
            prob.append(f"receptor_state {st!r} conflicts with model_id {mid!r} ({st_id})")
        if st is None:
            prob.append("receptor_state missing and not derivable from model_id/registry")
        elif st not in S.VOCAB["receptor_state"]:
            prob.append(f"receptor_state {st!r} not in vocabulary")
        cons = None if _is_missing(r["receptor_construct"]) else str(r["receptor_construct"])
        if cons is None and mid:
            cons = (registry.get(mid) or {}).get("construct")
        if not S.valid_terminal_scenario(str(r["terminal_scenario"])):
            prob.append(f"terminal_scenario {r['terminal_scenario']!r} not in vocabulary")
        if r["template_mode"] not in S.VOCAB["template_mode"]:
            prob.append(f"template_mode {r['template_mode']!r} not in vocabulary")
        if r["status"] not in S.VOCAB["prediction_status"]:
            prob.append(f"status {r['status']!r} not in vocabulary")
        if _is_missing(r["predictor"]) or str(r["predictor"]) == "":
            prob.append("predictor missing")
        states.append(st)
        constructs.append(cons if cons else "unspecified")
        problems.append("; ".join(prob) if prob else None)
    d["receptor_state"], d["receptor_construct"], d["stratum_problem"] = states, constructs, problems
    d["stratum_valid"] = [p is None for p in problems]
    ids = []
    for i, (_, r) in enumerate(d.iterrows()):
        seed = "NA" if _is_missing(r["seed"]) else int(r["seed"])
        ids.append(S.make_prediction_id(r["cand_id"], str(r["predictor"]), str(r["model_id"]), str(r["terminal_scenario"]),
                                        str(r["template_mode"]), seed))
    d["_source_prediction_id"] = d["prediction_id"] if "prediction_id" in d.columns else None
    d["prediction_id"] = ids
    keep_ctx = {"prediction_id", "_source_prediction_id", "cand_id", "predictor", "predictor_version", "model_id", "receptor_state",
                "receptor_construct", "terminal_scenario", "template_mode", "seed", "status", "failure_reason", "exit_code", "run_id",
                "task_id", "run_stage", "structure_path", "structure_sha256", "designed_chain_id", "receptor_chain_id", "stratum_valid",
                "stratum_problem", "seq_hash12"}
    allowed_pref = ("pred_", "geom_", "res_")
    keep = [c for c in d.columns if c in keep_ctx or c.startswith(allowed_pref)]
    notes.ignore("predictions", [c for c in d.columns if c not in keep and c != "sequence"])
    return d[keep].copy()


def _merge_geometry(pred: pd.DataFrame, geo_files: list[EvidenceFile], spec: Mapping[str, Any], notes: Notes) -> pd.DataFrame:
    """Join per-prediction geometry evidence (keyed by prediction_id) onto the prediction rows.

    geom_ columns: evidence supersedes the record (the geometry module may be re-run after a fix). pred_/res_ columns: values recorded with
    the prediction are kept; evidence fills nulls only and a conflicting value is reported as a warning."""
    if pred.empty or not geo_files:
        return pred
    frames = []
    for ef in geo_files:
        df = _restrict_evidence_columns(ef, spec, notes)
        if df is not None and "prediction_id" in df.columns:
            frames.append(df)
    if not frames:
        return pred
    n_rows = sum(len(f) for f in frames)
    g = _last_wins(pd.concat(frames, ignore_index=True), "prediction_id", notes, "geometry evidence")
    # evidence may be keyed by the producer's prediction_id (before canonicalisation of cand_id)
    id_map = {k: v for k, v in zip(pred["_source_prediction_id"], pred["prediction_id"]) if isinstance(k, str)} \
        if "_source_prediction_id" in pred.columns else {}
    g = g.assign(prediction_id=g["prediction_id"].map(lambda v: id_map.get(v, v)))
    g = g[g["prediction_id"].isin(set(pred["prediction_id"]))]
    if n_rows - len(g):
        notes.warn(f"geometry evidence: {n_rows - len(g)} row(s) did not match any prediction_id (or were superseded duplicates)")
    g = g.drop_duplicates("prediction_id", keep="last").set_index("prediction_id")
    out = pred.set_index("prediction_id")
    new_cols = {}
    for c in g.columns:
        ev = g[c].reindex(out.index)
        if c not in out.columns:
            new_cols[c] = ev
        elif c.startswith("geom_"):
            # the geometry module is the authority for geom_ values and may be re-run after a fix: evidence supersedes the record
            new_cols[c] = ev.where(ev.notna(), out[c])
        else:
            # predictor-reported (pred_/res_) values recorded with the prediction are kept; evidence only fills nulls, conflicts are reported
            both = ev.notna() & out[c].notna()
            if both.any():
                differ = int((ev[both].astype(str) != out[c][both].astype(str)).sum())
                if differ:
                    notes.warn(f"geometry evidence: {differ} value(s) of {c} differ from the value recorded with the prediction; the recorded value was kept")
            new_cols[c] = out[c].where(out[c].notna(), ev)
    out = out.drop(columns=[c for c in new_cols if c in out.columns])
    out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
    return out.reset_index()


def _funnel_status_for_candidates(cand: pd.DataFrame, lin: pd.DataFrame) -> dict[str, pd.Series]:
    """Per-candidate stage status in {'pass','fail','ne'} for each funnel stage (index = cand_id)."""
    idx = cand["cand_id"]
    st: dict[str, pd.Series] = {}
    st["generated"] = pd.Series("pass", index=idx)
    early = lin.set_index("lineage_id")["geom_early_pass"] if not lin.empty else pd.Series(dtype="boolean")
    vals = []
    for lids in cand["id_lineage_ids"]:
        e = [early.get(l, pd.NA) for l in _jloads(lids, [])]
        e = [None if _is_missing(x) else bool(x) for x in e]
        if any(x is True for x in e):
            vals.append("pass")
        elif e and all(x is False for x in e):
            vals.append("fail")
        else:
            vals.append("ne")
    st["geometry_pass"] = pd.Series(vals, index=idx)
    st["predicted"] = pd.Series(np.where(cand["pred_n_ok"].fillna(0).astype(int) >= 1, "pass", "ne"), index=idx)

    def gate_state(c2: str, c3: str) -> list[str]:
        out = []
        for a, b in zip(cand.get(c2, pd.Series([pd.NA] * len(cand))), cand.get(c3, pd.Series([pd.NA] * len(cand)))):
            if b is True or (not _is_missing(b) and bool(b)):
                out.append("pass" if (_is_missing(a) or bool(a)) else "fail")
            elif (not _is_missing(a) and not bool(a)) or (not _is_missing(b) and not bool(b)):
                out.append("fail")
            else:
                out.append("ne")
        return out

    st["prediction_pass"] = pd.Series(gate_state("rank_gate2_pass", "rank_gate3_pass"), index=idx)

    def nov_complete() -> list[str]:
        out = []
        for o, s1, s2 in zip(cand["nov_origin_compliance"], cand["nov_seq_search_status"], cand["nov_struct_search_status"]):
            if _is_missing(o) or _is_missing(s1) or _is_missing(s2) or s1 == "incomplete" or s2 == "incomplete":
                out.append("ne")
            else:
                out.append("pass")
        return out

    st["novelty_complete"] = pd.Series(nov_complete(), index=idx)
    rev = cand["rev_eligibility_review"].where(cand["rev_eligibility_review"].notna(), cand["nov_eligibility_review"])
    st["cleared"] = pd.Series(np.where(rev == "computational_review_cleared", "pass", np.where(rev == "rejected", "fail", "ne")), index=idx)
    sel = cand["rank_selected"].fillna(False).astype(bool) if "rank_selected" in cand.columns else pd.Series(False, index=cand.index)
    st["selected"] = pd.Series(np.where(sel.values, "pass", "ne"), index=idx)
    return st


FUNNEL_STAGES = ("generated", "geometry_pass", "predicted", "prediction_pass", "novelty_complete", "cleared", "selected")


def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float] | tuple[None, None]:
    """Wilson score interval for a binomial proportion (None, None when n == 0)."""
    if n <= 0:
        return None, None
    from scipy.stats import norm

    z = float(norm.ppf(1 - (1 - conf) / 2))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def clopper_pearson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float] | tuple[None, None]:
    """Exact (Clopper-Pearson) binomial interval."""
    if n <= 0:
        return None, None
    from scipy.stats import beta

    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def _stage_rows(status_by_stage: Mapping[str, pd.Series]) -> list[dict[str, Any]]:
    """Funnel rows for one unit; population(k+1) = population(k) - fail(k)."""
    pop_index = status_by_stage[FUNNEL_STAGES[0]].index
    rows = []
    for stage in FUNNEL_STAGES:
        s = status_by_stage[stage].reindex(pop_index)
        s = s[s.index.isin(pop_index)]
        n_pop = len(s)
        n_pass, n_fail = int((s == "pass").sum()), int((s == "fail").sum())
        n_ne = int((s == "ne").sum())
        assert n_pop == n_pass + n_fail + n_ne
        n_eval = n_pass + n_fail
        ci_e = wilson_interval(n_pass, n_eval)
        ci_p = wilson_interval(n_pass, n_pop)
        cp_e = clopper_pearson_interval(n_pass, n_eval)
        rows.append({
            "stage": stage, "population": n_pop, "evaluated": n_eval, "pass": n_pass, "fail": n_fail, "not_evaluated": n_ne,
            "rate_among_evaluated": (n_pass / n_eval) if n_eval else None,
            "wilson95_among_evaluated": list(ci_e) if ci_e[0] is not None else None,
            "clopper_pearson95_among_evaluated": list(cp_e) if cp_e[0] is not None else None,
            "rate_of_population": (n_pass / n_pop) if n_pop else None,
            "wilson95_of_population": list(ci_p) if ci_p[0] is not None else None,
        })
        pop_index = s.index[s != "fail"]
    return rows


def compute_funnel(cand: pd.DataFrame, lin: pd.DataFrame, *, include_fixtures: bool = False) -> dict[str, Any]:
    """Stage counts with denominators for candidates (unique sequences) and independent lineages.

    Stage statuses: pass / fail / ne (not evaluated or unresolved). Execution failures are never `fail`. Controls are always excluded;
    fixtures are excluded unless ``include_fixtures`` (software tests). Population of stage k+1 = population(k) - fail(k).
    Lineage unit: a lineage passes a stage if any of its sequences passes, fails only if it has sequences and all of them fail.
    """
    c = cand.copy()
    excluded = {"controls": int(c["id_is_control"].fillna(False).astype(bool).sum()),
                "fixtures": int(c["id_is_fixture"].fillna(False).astype(bool).sum())}
    keep = ~c["id_is_control"].fillna(False).astype(bool)
    if not include_fixtures:
        keep &= ~c["id_is_fixture"].fillna(False).astype(bool)
    c = c[keep].reset_index(drop=True)
    lin_f = lin.copy()
    if not lin_f.empty:
        lk = ~lin_f["is_fixture"].fillna(False).astype(bool) if not include_fixtures else pd.Series(True, index=lin_f.index)
        lin_f = lin_f[lk & ~lin_f["run_stage"].eq("controls")].reset_index(drop=True)
        kept = set(c["cand_id"])
        # a lineage whose every sequence was excluded (control/fixture sequence from a non-control run) is excluded as well
        drop_l = [lid for lid, ids in zip(lin_f["lineage_id"], lin_f["cand_ids"])
                  if _jloads(ids, []) and not (set(_jloads(ids, [])) & kept)]
        lin_f = lin_f[~lin_f["lineage_id"].isin(drop_l)].reset_index(drop=True)
    result: dict[str, Any] = {"definitions": {
        "generated": "unique sequences / lineages generated (valid or not)",
        "geometry_pass": "early backbone-level geometric filter (geom_early_pass); not applied = not evaluated",
        "predicted": "at least one successful prediction; execution failures are not_evaluated, never fail",
        "prediction_pass": "principal-stratum gates 2 and 3 (rank_gate2_pass/rank_gate3_pass); requires `glp1r rank`",
        "novelty_complete": "origin compliance known and both searches complete (not incomplete)",
        "cleared": "rev_eligibility_review == computational_review_cleared (fail = rejected, ne = review_required/unresolved)",
        "selected": "selected for candidates_ranked.csv",
        "unit_note": "lineage counts treat correlated trajectories as one independent sample; intervals are Wilson (and exact) 95% "
                     "intervals for acceptance among evaluated and as a share of the population"},
        "excluded": excluded, "ranking_present": bool("rank_gate2_pass" in c.columns and c["rank_gate2_pass"].notna().any())}
    for col in ("rank_gate2_pass", "rank_gate3_pass", "rev_eligibility_review", "rank_selected"):
        if col not in c.columns:
            c[col] = pd.NA
    if c.empty:
        result.update({"candidates": [], "lineages": [], "by_family": {}, "by_run_stage": {}, "n_candidates": 0, "n_lineages": 0})
        return result
    cand_status = _funnel_status_for_candidates(c, lin_f)
    result["n_candidates"] = int(len(c))
    result["candidates"] = _stage_rows(cand_status)
    # lineage unit
    lin_status = _lineage_statuses(c, lin_f, cand_status)
    result["n_lineages"] = int(len(lin_status["generated"])) if lin_status else 0
    result["lineages"] = _stage_rows(lin_status) if lin_status else []
    by_family: dict[str, Any] = {}
    for fam, sub in c.groupby("id_family", sort=True):
        ids = set(sub["cand_id"])
        cs = {k: v[v.index.isin(ids)] for k, v in cand_status.items()}
        ls = None
        if lin_status:
            flin = set(lin_f.loc[lin_f["family"] == fam, "lineage_id"])
            ls = {k: v[v.index.isin(flin)] for k, v in lin_status.items()}
        by_family[fam] = {"candidates": _stage_rows(cs), "lineages": _stage_rows(ls) if ls and len(ls["generated"]) else []}
    result["by_family"] = by_family
    by_stage: dict[str, Any] = {}
    if lin_status and not lin_f.empty:
        for stg, sub in lin_f.groupby(lin_f["run_stage"].fillna("unknown"), sort=True):
            ls = {k: v[v.index.isin(set(sub["lineage_id"]))] for k, v in lin_status.items()}
            by_stage[str(stg)] = {"lineages": _stage_rows(ls) if len(ls["generated"]) else []}
    result["by_run_stage"] = by_stage
    return result


def _lineage_statuses(cand: pd.DataFrame, lin: pd.DataFrame, cand_status: Mapping[str, pd.Series]) -> dict[str, pd.Series] | None:
    if lin.empty:
        return None
    cmap: dict[str, list[str]] = {}
    known = set(cand["cand_id"])
    for lid, cids in zip(lin["lineage_id"], lin["cand_ids"]):
        cmap[lid] = [x for x in _jloads(cids, []) if x in known]
    out: dict[str, pd.Series] = {}
    idx = lin["lineage_id"]
    out["generated"] = pd.Series("pass", index=idx)
    early = lin.set_index("lineage_id")["geom_early_pass"]
    v = []
    for lid in idx:
        e = early.get(lid, pd.NA)
        v.append("ne" if _is_missing(e) else ("pass" if bool(e) else "fail"))
    out["geometry_pass"] = pd.Series(v, index=idx)
    for stage in FUNNEL_STAGES[2:]:
        cs = cand_status[stage]
        vals = []
        for lid in idx:
            members = [cs.get(c, "ne") for c in cmap.get(lid, [])]
            if any(m == "pass" for m in members):
                vals.append("pass")
            elif members and all(m == "fail" for m in members):
                vals.append("fail")
            else:
                vals.append("ne")
        out[stage] = pd.Series(vals, index=idx)
    return out


# --------------------------------------------------------------------------------------------- rejections


def build_rejections(cand: pd.DataFrame, lin: pd.DataFrame, rank_rej: pd.DataFrame | None, evidence_paths: Mapping[str, str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, r in cand.iterrows():
        problems = _jloads(r["seq_problems"], [])
        for code, detail in _problem_codes(problems):
            rows.append({"cand_id": r["cand_id"], "lineage_id": r["id_primary_lineage_id"], "stage": "generation_validity",
                         "reason_code": code, "detail": detail, "evidence_path": None, "source": "design record"})
        if r.get("nov_eligibility_review") == "rejected" or r.get("nov_origin_compliance") == "hard_fail":
            raw_codes = r.get("nov_eligibility_reasons")
            codes = ([c for c in re.split(r"[;,]", str(raw_codes)) if c.strip()] if not _is_missing(raw_codes) else []) or \
                (["ORIGIN_HARD_FAIL"] if r.get("nov_origin_compliance") == "hard_fail" else ["NOVELTY_REJECTED"])
            for code in codes:
                rows.append({"cand_id": r["cand_id"], "lineage_id": r["id_primary_lineage_id"], "stage": "novelty",
                             "reason_code": str(code).upper().replace(" ", "_"),
                             "detail": None if _is_missing(r.get("nov_review_rationale")) else str(r.get("nov_review_rationale")),
                             "evidence_path": evidence_paths.get("novelty"), "source": "novelty"})
    if not lin.empty:
        bad = lin[lin["geom_early_pass"].map(lambda v: (not _is_missing(v)) and (not bool(v)))]
        for _, r in bad.iterrows():
            reasons = _jloads(r["geom_early_reasons"], []) or ["FILTER_FAILED"]
            cids = _jloads(r["cand_ids"], []) or [None]
            for reason in reasons:
                for cid in cids:
                    rows.append({"cand_id": cid, "lineage_id": r["lineage_id"], "stage": "early_geometry",
                                 "reason_code": "EARLY_" + str(reason).upper().replace(" ", "_"), "detail": None,
                                 "evidence_path": evidence_paths.get("early_filter"), "source": "early filter"})
    out = pd.DataFrame(rows, columns=[c.name for c in S.REJECTION_COLUMNS])
    if rank_rej is not None and not rank_rej.empty:
        rr = rank_rej.copy()
        rr["source"] = "rank"
        for c in out.columns:
            if c not in rr.columns:
                rr[c] = None
        out = pd.concat([out, rr[out.columns]], ignore_index=True)
    if out.empty:
        return S.coerce_frame(S.empty_frame("rejections"), "rejections")
    out = out.sort_values(["stage", "cand_id", "lineage_id", "reason_code"], na_position="last", kind="stable").reset_index(drop=True)
    return S.coerce_frame(out, "rejections")


# --------------------------------------------------------------------------------------------- IO of tables


def _bool_to_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if str(out[c].dtype) == "boolean":
            out[c] = out[c].map(lambda v: None if v is pd.NA else ("true" if bool(v) else "false"))
    return out


def tsv_bytes(df: pd.DataFrame) -> bytes:
    return _bool_to_text(df).to_csv(sep="\t", index=False, na_rep="", lineterminator="\n").encode("utf-8")


def parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, engine="pyarrow", compression="zstd")
    return buf.getvalue()


def read_tsv(path: Path, table: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_values=[""])
    return S.coerce_frame(df, table) if table else df


def _sorted_frame(df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    if df.empty:
        return df.reset_index(drop=True)
    return df.sort_values(list(by), kind="stable", na_position="last").reset_index(drop=True)


# --------------------------------------------------------------------------------------------- ranking inputs


def _ranking_files(layout: Layout) -> dict[str, Path]:
    return {n: layout.ledger / n for n in RANKING_FILES}


def load_ranking_if_fresh(layout: Layout, base_signature: str, notes: Notes) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str]:
    """(ranking frame, rank rejections, status) with status in absent / fresh / stale. Stale rankings are NOT merged."""
    files = _ranking_files(layout)
    rp, rep = files["ranking.parquet"], files["ranking_report.json"]
    if not rp.exists() or not rep.exists():
        return None, None, "absent"
    try:
        report = json.loads(rep.read_text())
    except ValueError:
        notes.warn("ranking_report.json unreadable; ranking ignored")
        return None, None, "stale"
    if report.get("ledger_base_signature") != base_signature or report.get("ranking_sha256") != common.sha256_file(rp):
        return None, None, "stale"
    rank = pd.read_parquet(rp)
    rej = None
    if files["rank_rejections.tsv"].exists():
        rej = read_tsv(files["rank_rejections.tsv"])
    return rank, rej, "fresh"


# --------------------------------------------------------------------------------------------- the merge


def _gather_inputs(layout: Layout, run_ids: Sequence[str] | None, notes: Notes) -> dict[str, Any]:
    sources, block, full_cfg = _sources_config(layout)
    code_fp = common.code_fingerprint()
    tasks = discover_tasks(layout, run_ids, notes, code_fp)
    inputs: dict[str, str] = {}
    for t in tasks.values():
        inputs.update(t.hashes)
    for rid in sorted({t.run_id for t in tasks.values()}):
        cf = layout.runs / rid / "run_config.yaml"
        if cf.exists():
            inputs[layout.rel(cf)] = common.sha256_file(cf)
    for cfgf in (layout.ranking_yaml, layout.campaign_yaml, layout.controls_json, layout.registry_json):
        if cfgf.exists():
            inputs[layout.rel(cfgf)] = common.sha256_file(cfgf)
    return {"sources": sources, "block": block, "cfg": full_cfg, "tasks": tasks, "inputs": inputs, "code_fp": code_fp}


def compute_base_signature(inputs: Mapping[str, str], block: Mapping[str, Any], run_ids: Sequence[str] | None, include_stale: bool) -> str:
    return common.json_hash({"inputs": dict(sorted(inputs.items())), "ledger_code": LEDGER_CODE_VERSION, "schema": S.SCHEMA_VERSION,
                             "block": block, "runs": sorted(run_ids) if run_ids else None, "include_stale": include_stale,
                             "dev_scan": dev.SCAN_VERSION})


def merge_all(layout: Layout | None = None, *, run_ids: Sequence[str] | None = None, include_stale_tasks: bool = False,
              lock_timeout_s: float = 60.0, dry_run: bool = False, use_registry: bool = True,
              include_ranking: bool = True) -> MergeResult:
    """Rebuild every ledger table from per-task records and evidence. Idempotent: unchanged inputs -> byte-identical outputs and
    no rewrite. Takes the single-writer lock; raises LedgerLockError if it cannot."""
    lay = layout or Layout.default()
    lock = LedgerLock(lay.ledger / ".ledger.lock", timeout_s=lock_timeout_s)
    if dry_run:
        return _merge_locked(lay, run_ids, include_stale_tasks, True, use_registry, include_ranking)
    with lock:
        return _merge_locked(lay, run_ids, include_stale_tasks, False, use_registry, include_ranking)


def _parse_lineage_records(df: pd.DataFrame, t: TaskRecord, extra_families: Mapping[str, str]) -> pd.DataFrame:
    """Sequence-less backbone/trajectory records (optional ``lineages.tsv|jsonl``). Raises RecordError."""
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    if "family" not in df.columns:
        raise RecordError("lineages file lacks family")
    if "lineage_id" not in df.columns:
        if "design_index" not in df.columns:
            raise RecordError("lineages file needs lineage_id or design_index")
        try:
            idx = S.coerce_series(df["design_index"], "int", "design_index")
        except ValueError as e:
            raise RecordError(str(e)) from e
        if idx.isna().any():
            raise RecordError("design_index missing in lineages file")
        df["lineage_id"] = [S.make_lineage_id(t.run_id, t.task_id, int(i)) for i in idx]
    prefix = f"{t.run_id}/{t.task_id}/d"
    bad = [v for v in df["lineage_id"] if not (isinstance(v, str) and v.startswith(prefix) and S.LINEAGE_ID_RE.match(v))]
    if bad:
        raise RecordError(f"lineage_id {bad[0]!r} does not match <run_id>/<task_id>/d<design_index> of this task")
    df["design_index"] = df["lineage_id"].map(lambda v: int(S.LINEAGE_ID_RE.match(v).group("idx")))
    for f in sorted(set(df["family"].dropna())):
        try:
            S.family_code(f, extra_families)
        except ValueError as e:
            raise RecordError(str(e)) from e
    df["run_id"], df["task_id"], df["run_stage"] = t.run_id, t.task_id, t.run_stage
    df["is_fixture"] = _bool_col(df, "is_fixture") if "is_fixture" in df.columns else False
    df["geom_early_pass"] = S.coerce_series(df["geom_early_pass"], "bool", "geom_early_pass") if "geom_early_pass" in df.columns \
        else pd.array([pd.NA] * len(df), dtype="boolean")
    df["geom_early_reasons"] = S.coerce_series(df["geom_early_reasons"] if "geom_early_reasons" in df.columns
                                               else pd.Series([None] * len(df), index=df.index), "json", "geom_early_reasons")
    return df[["lineage_id", "run_id", "task_id", "run_stage", "family", "design_index", "is_fixture", "geom_early_pass",
               "geom_early_reasons"]]


def _read_task_records(layout: Layout, t: TaskRecord, sources: Mapping[str, Mapping[str, Any]], extra_families: Mapping[str, str],
                       notes: Notes, inputs: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Read and validate every record file of one task. Raises RecordError so that the WHOLE task is excluded consistently."""
    out: dict[str, pd.DataFrame] = {}
    for src in ("designs", "lineages", "predictions"):
        frames = []
        seen: set[str] = set()
        for pat in sources[src]["patterns"]:
            for fp in sorted(t.path.glob(Path(pat).name)):
                if not fp.is_file() or fp.suffix.lower() not in (".tsv", ".jsonl") or fp.name in seen:
                    continue
                seen.add(fp.name)
                data, sha = _read_bytes(fp)
                rel = layout.rel(fp)
                inputs[rel] = sha
                try:
                    df = _read_table_bytes(data, fp.suffix.lower())
                except (ValueError, json.JSONDecodeError) as e:
                    raise RecordError(f"{rel}: unreadable ({type(e).__name__}: {e})") from e
                try:
                    if src == "designs":
                        d = parse_designs(df, t, extra_families, notes)
                        if not d.empty:
                            d["record_path"] = rel
                    elif src == "lineages":
                        d = _parse_lineage_records(df, t, extra_families)
                    else:
                        check_prediction_columns(df)
                        d = df
                except RecordError as e:
                    raise RecordError(f"{rel}: {e}") from e
                if not d.empty:
                    frames.append(d)
        if frames:
            out[src] = pd.concat(frames, ignore_index=True)
    return out


def _merge_locked(layout: Layout, run_ids: Sequence[str] | None, include_stale: bool, dry_run: bool, use_registry: bool,
                  include_ranking: bool) -> MergeResult:
    notes = Notes()
    g = _gather_inputs(layout, run_ids, notes)
    sources, block, cfg, tasks, inputs = g["sources"], g["block"], g["cfg"], g["tasks"], g["inputs"]
    extra_families = dict(block.get("extra_families") or {})
    seq_rules = _campaign_sequence_rules(layout)
    min_contact_frac = float(block.get("dev_contact_flag_min_fraction", 0.5))
    ok_status = ("done", "stale_inputs") if include_stale else ("done",)

    # ---- control guard (the merge continues without it, flagging only by run stage / record flags; export refuses without it)
    guard: ControlGuard | None
    try:
        guard = ControlGuard.load(layout, use_registry=use_registry)
    except ControlGuardUnavailable as e:
        guard = None
        notes.warn(f"control guard unavailable during merge ({e}); controls are flagged only by run stage/record flags")

    # ---- phase A: read + validate every record file of every usable task; any invalid file excludes the whole task
    task_frames: dict[tuple[str, str], dict[str, pd.DataFrame]] = {}
    for key in sorted(tasks):
        t = tasks[key]
        if t.status not in ok_status:
            continue
        try:
            task_frames[key] = _read_task_records(layout, t, sources, extra_families, notes, inputs)
        except (RecordError, OSError) as e:
            t.status, t.reason = "invalid_record", str(e)
    designs_frames = [f["designs"] for k, f in sorted(task_frames.items()) if "designs" in f]
    lineage_frames = [f["lineages"] for k, f in sorted(task_frames.items()) if "lineages" in f]
    pred_raw = [(tasks[k], f["predictions"]) for k, f in sorted(task_frames.items()) if "predictions" in f]
    for k, f in task_frames.items():
        tasks[k].n_design_records = int(len(f["designs"])) if "designs" in f else 0
    designs = pd.concat(designs_frames, ignore_index=True) if designs_frames else pd.DataFrame()
    if not designs.empty:
        designs["_row"] = np.arange(len(designs))
        designs["seq_hash12"] = designs["sequence"].map(common.seq_hash)
    lineage_only = pd.concat(lineage_frames, ignore_index=True) if lineage_frames else pd.DataFrame()

    # ---- candidates (identity, sequence validity, controls) and the design-record table
    cand = build_candidates(designs, seq_rules, guard, notes, extra_families)
    canon = dict(zip(cand["seq_hash12"], cand["cand_id"])) if not cand.empty else {}
    designs_tbl = build_designs_table(designs, canon, extra_families)

    # ---- early-filter evidence (lineage- or candidate-keyed) and lineages
    early_files = load_evidence_files(layout, "early_filter", sources["early_filter"], tasks, notes, inputs, ok_status)
    early_rows = []
    for ef in early_files:
        ef.frame = adapt_early_filter(ef.frame)
        df = _restrict_evidence_columns(ef, sources["early_filter"], notes)
        if df is None:
            continue
        for col, dt in (("geom_early_pass", "bool"), ("geom_early_reasons", "json")):
            if col in df.columns:
                df[col] = S.coerce_series(df[col], dt, col)
        if "lineage_id" in df.columns:
            early_rows.append(df.drop(columns=[c for c in ("cand_id",) if c in df.columns]))
        elif "cand_id" in df.columns and not designs_tbl.empty:
            df["seq_hash12"] = df["cand_id"].map(lambda v: S.cand_hash12(str(v)) if S.CAND_ID_RE.match(str(v)) else None)
            j = designs_tbl[["lineage_id", "seq_hash12"]].drop_duplicates().merge(df.drop(columns=["cand_id"]), on="seq_hash12", how="inner")
            early_rows.append(j.drop(columns=["seq_hash12"]))
    early = pd.concat(early_rows, ignore_index=True) if early_rows else pd.DataFrame()
    if not early.empty:
        early = _last_wins(early, "lineage_id", notes, "early-filter evidence")
    lineages = build_lineages(designs_tbl, lineage_only, early, notes)
    lineages = S.coerce_frame(lineages, "lineages") if not lineages.empty else S.empty_frame("lineages")

    # ---- predictions (+ geometry evidence)
    registry = load_registry_models(layout, notes, inputs)
    pred_frames = []
    for t, df in pred_raw:
        p = _parse_predictions(df, t, canon, registry, notes)
        t.n_prediction_records = int(len(p))
        if not p.empty:
            pred_frames.append(p)
    pred = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    geo_files = load_evidence_files(layout, "geometry", sources["geometry"], tasks, notes, inputs, ok_status)
    pred = _merge_geometry(pred, geo_files, sources["geometry"], notes)
    if not pred.empty:
        dup = pred["prediction_id"].duplicated(keep=False)
        if dup.any():
            notes.warn(f"{int(dup.sum())} prediction rows share a prediction_id; the last was kept")
            pred = pred.drop_duplicates("prediction_id", keep="last")
        pred = S.coerce_frame(pred.drop(columns=[c for c in ("_source_prediction_id", "seq_hash12") if c in pred.columns]), "predictions")
        notes.undocumented("predictions", [c for c in pred.columns if not S.is_documented("predictions", c)])
    else:
        pred = S.empty_frame("predictions")
    pred = _sorted_frame(pred, ["prediction_id"])

    # ---- candidate-level joins: prediction summary, dev_, fmt_, nov_, clu_, rev_ann_
    cand = _add_prediction_summary(cand, pred)
    flags = _contact_flags_from_predictions(pred, min_contact_frac)
    pr_cfg = (cfg.get("principal") or {}) if isinstance(cfg, dict) else {}
    p_state, p_scen = str(pr_cfg.get("receptor_state", "active")), str(pr_cfg.get("terminal_scenario", "mature"))
    mech = load_mechanism_records(layout, sources.get("mechanism", DEFAULT_SOURCES["mechanism"]), tasks, notes, inputs, ok_status, p_state)
    mech_path: dict[str, str] = {}
    for h, m in mech.items():
        cid_m = canon.get(h)
        if cid_m is None:
            continue
        mech_path[cid_m] = m.rel
        pos = mechanism_contact_positions(m.record, p_state, p_scen, min_contact_frac)
        if pos:
            have = set(flags.get(cid_m, {}).get("receptor_contact", []))
            flags.setdefault(cid_m, {})["receptor_contact"] = sorted(have | set(pos))
    if not cand.empty:
        cand["geom_mechanism_record_path"] = cand["cand_id"].map(mech_path)
    cand = _add_dev_columns(cand, flags, cfg, notes)
    cand = _add_fmt_columns(cand, load_format_decisions(layout, notes, inputs))
    ev_paths: dict[str, str] = {}
    for name in ("novelty", "clusters", "review"):
        files = load_evidence_files(layout, name, sources[name], tasks, notes, inputs, ok_status)
        if files:
            ev_paths[name] = files[-1].rel
        ev = _evidence_by_cand_hash(files, sources[name], notes, {})
        if not cand.empty and len(ev.columns) > 1:
            n_unmatched = int((~ev["seq_hash12"].isin(set(cand["seq_hash12"]))).sum())
            if n_unmatched:
                notes.warn(f"{name}: {n_unmatched} evidence row(s) refer to sequences not in the ledger")
            cand = cand.merge(ev, on="seq_hash12", how="left")
    if early_files:
        ev_paths["early_filter"] = early_files[-1].rel
    cand = _finalise_candidates(cand, notes, lineages)

    # ---- ranking (merged only if it was computed from exactly these inputs)
    base_sig = compute_base_signature(inputs, block, run_ids, include_stale)
    rank_df = rank_rej = None
    rank_status = "not_requested"
    if include_ranking:
        rank_df, rank_rej, rank_status = load_ranking_if_fresh(layout, base_sig, notes)
        if rank_df is not None and not cand.empty:
            drop = [c for c in rank_df.columns if c != "cand_id" and c in cand.columns]
            cand = cand.drop(columns=drop).merge(rank_df, on="cand_id", how="left")
    if not cand.empty:
        cand = S.coerce_frame(cand, "candidates")
    rejections = build_rejections(cand, lineages, rank_rej, ev_paths) if not cand.empty or not lineages.empty else \
        S.coerce_frame(S.empty_frame("rejections"), "rejections")
    funnel = compute_funnel(cand, lineages) if not cand.empty or not lineages.empty else {"n_candidates": 0, "n_lineages": 0}

    task_rows = pd.DataFrame([t.as_row() for _, t in sorted(tasks.items())]) if tasks else pd.DataFrame(
        columns=[c.name for c in S.TASK_STATUS_COLUMNS])
    task_status = S.coerce_frame(task_rows, "task_status")
    designs_out = pd.DataFrame()
    if not designs_tbl.empty:
        designs_out = S.coerce_frame(designs_tbl, "designs")
        designs_out = designs_out.drop(columns=[c for c in ("seq_hash12",) if c in designs_out.columns])
    cand = _sorted_frame(cand, ["cand_id"])

    outputs_bytes: dict[str, bytes] = {
        "candidates.parquet": parquet_bytes(cand),
        "candidates.tsv": tsv_bytes(cand),
        "designs.parquet": parquet_bytes(designs_out if not designs_out.empty else S.empty_frame("designs")),
        "lineages.parquet": parquet_bytes(lineages),
        "predictions.parquet": parquet_bytes(pred),
        "rejections.tsv": tsv_bytes(rejections),
        "task_status.tsv": tsv_bytes(task_status),
        "funnel.json": (json.dumps(funnel, indent=2, sort_keys=True, default=S._json_default) + "\n").encode(),
        "schema.json": (json.dumps(S.schema_dict(), indent=2, sort_keys=True) + "\n").encode(),
    }
    counts = {"n_candidates": int(len(cand)), "n_design_records": int(len(designs_out)), "n_lineages": int(len(lineages)),
              "n_predictions": int(len(pred)),
              "tasks": {s: int(sum(1 for t in tasks.values() if t.status == s)) for s in S.VOCAB["task_status"]},
              "ranking_status": rank_status}
    outputs_meta = {n: {"sha256": common.sha256_bytes(b), "bytes": len(b)} for n, b in outputs_bytes.items()}
    outputs_meta["candidates.parquet"]["rows"] = counts["n_candidates"]
    outputs_meta["predictions.parquet"]["rows"] = counts["n_predictions"]
    state = {"ledger_code_version": LEDGER_CODE_VERSION, "schema_version": S.SCHEMA_VERSION, "base_signature": base_sig,
             "run_ids_filter": sorted(run_ids) if run_ids else None, "include_stale_tasks": include_stale,
             "inputs": dict(sorted(inputs.items())), "outputs": outputs_meta, "counts": counts, "ranking_status": rank_status,
             **notes.as_dict()}
    state_text = json.dumps(state, indent=2, sort_keys=True, default=S._json_default) + "\n"

    existing_state = layout.ledger / "ledger_state.json"
    unchanged = False
    if existing_state.exists():
        try:
            old = json.loads(existing_state.read_text())
            unchanged = old == json.loads(state_text) and all(
                (layout.ledger / n).exists() and common.sha256_file(layout.ledger / n) == m["sha256"] for n, m in outputs_meta.items())
        except ValueError:
            unchanged = False
    if dry_run or unchanged:
        return MergeResult(not unchanged and not dry_run, base_sig, counts, notes.as_dict(), outputs_meta, dict(inputs))
    layout.ledger.mkdir(parents=True, exist_ok=True)
    for name, data in outputs_bytes.items():
        p = layout.ledger / name
        if p.exists() and common.sha256_file(p) == outputs_meta[name]["sha256"]:
            continue
        common.atomic_write_bytes(p, data)
    common.atomic_write_text(existing_state, state_text)   # commit marker last
    return MergeResult(True, base_sig, counts, notes.as_dict(), outputs_meta, dict(inputs))


def _add_prediction_summary(cand: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    if cand.empty:
        return cand
    cols = ["pred_n_predictions", "pred_n_ok", "pred_n_failed", "pred_predictors", "pred_states_available", "pred_has_independent",
            "res_gpu_hours_predictions"]
    add = pd.DataFrame(index=cand["cand_id"], columns=cols, dtype=object)
    add["pred_n_predictions"], add["pred_n_ok"], add["pred_n_failed"] = 0, 0, 0
    add["pred_predictors"], add["pred_states_available"], add["pred_has_independent"] = "[]", "[]", False
    add["res_gpu_hours_predictions"] = np.nan
    if pred is not None and not pred.empty:
        is_ok = pred["status"] == "ok"
        ok = pred[is_ok]
        n_all = pred.groupby("cand_id").size()
        n_ok = ok.groupby("cand_id").size()
        n_failed = (pred["status"] == "failed").groupby(pred["cand_id"]).sum()
        add.loc[n_all.index.intersection(add.index), "pred_n_predictions"] = n_all
        add.loc[n_ok.index.intersection(add.index), "pred_n_ok"] = n_ok
        add.loc[n_failed.index.intersection(add.index), "pred_n_failed"] = n_failed
        for col, src in (("pred_predictors", "predictor"), ("pred_states_available", "receptor_state")):
            vals = ok.groupby("cand_id")[src].agg(lambda x: _json_list(sorted(set(x.dropna()))))
            add.loc[vals.index.intersection(add.index), col] = vals
        indep = ok[ok["template_mode"].isin(S.VOCAB["independent_template_modes"])]["cand_id"].unique()
        add.loc[add.index.intersection(indep), "pred_has_independent"] = True
        if "res_gpu_hours" in pred.columns:
            hours = pred.groupby("cand_id")["res_gpu_hours"].sum(min_count=1)
            add.loc[hours.index.intersection(add.index), "res_gpu_hours_predictions"] = hours
    add = add.reset_index(drop=True)
    for c in ("pred_n_predictions", "pred_n_ok", "pred_n_failed"):
        add[c] = add[c].astype(int)
    add["pred_has_independent"] = add["pred_has_independent"].astype(bool)
    add["res_gpu_hours_predictions"] = add["res_gpu_hours_predictions"].astype(float)
    add.index = cand.index
    return pd.concat([cand.drop(columns=[c for c in add.columns if c in cand.columns]), add], axis=1)


def _add_dev_columns(cand: pd.DataFrame, flags: Mapping[str, Mapping[str, list[int]]], cfg: Mapping[str, Any], notes: Notes) -> pd.DataFrame:
    if cand.empty:
        return cand
    try:
        params = dev.load_params(cfg)
    except (ValueError, TypeError) as e:
        notes.warn(f"developability parameters invalid ({e}); defaults used")
        params = dev.DevParams()
    rows = []
    for cid, seq in zip(cand["cand_id"], cand["sequence"]):
        try:
            rows.append(dev.dev_columns(dev.scan_sequence(seq, params, flags.get(cid))))
        except ValueError as e:
            rows.append(dev.failed_scan_columns(str(e)))
    return pd.concat([cand.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _add_fmt_columns(cand: pd.DataFrame, fmt: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    if cand.empty:
        return cand
    cols = [c.name for c in S.FMT_COLUMNS]
    rows = []
    for fam in cand["id_family"]:
        rec = fmt.get(fam)
        rows.append({c: (rec.get(c) if rec else None) for c in cols})
    return pd.concat([cand.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _finalise_candidates(cand: pd.DataFrame, notes: Notes, lineages: pd.DataFrame) -> pd.DataFrame:
    """Add every documented column that is still absent (explicit nulls); record undocumented extension columns."""
    if cand.empty:
        return S.empty_frame("candidates")
    c = cand.copy()
    if not lineages.empty:
        li = lineages.set_index("lineage_id")
        c["geom_early_pass"] = c["id_primary_lineage_id"].map(li["geom_early_pass"])
        c["geom_early_reasons"] = c["id_primary_lineage_id"].map(li["geom_early_reasons"])
    missing = {col.name: [None] * len(c) for col in S.literal_columns("candidates") if col.name not in c.columns}
    if missing:
        c = pd.concat([c, pd.DataFrame(missing, index=c.index)], axis=1)
    undoc = [x for x in c.columns if not S.is_documented("candidates", x) and x != "seq_hash12"]
    ok = [x for x in undoc if S.has_known_prefix(x)]
    bad = [x for x in undoc if not S.has_known_prefix(x)]
    notes.undocumented("candidates", ok)
    if bad:
        notes.ignore("candidates", bad)
        c = c.drop(columns=bad)
    return c


# --------------------------------------------------------------------------------------------- reading the ledger


class LedgerTables(NamedTuple):
    candidates: pd.DataFrame
    designs: pd.DataFrame
    lineages: pd.DataFrame
    predictions: pd.DataFrame
    rejections: pd.DataFrame
    task_status: pd.DataFrame
    state: dict[str, Any]


def load_ledger(layout: Layout | None = None, *, verify: bool = True) -> LedgerTables:
    """Read the merged ledger. With ``verify`` the table hashes must equal ledger_state.json (detects torn/tampered writes)."""
    lay = layout or Layout.default()
    sp = lay.ledger / "ledger_state.json"
    if not sp.exists():
        raise LedgerError(f"{lay.rel(sp)} missing: run `glp1r ledger merge` first")
    state = json.loads(sp.read_text())
    if verify:
        for name, meta in state["outputs"].items():
            p = lay.ledger / name
            if not p.exists() or common.sha256_file(p) != meta["sha256"]:
                raise LedgerInconsistent(f"{lay.rel(p)} does not match ledger_state.json (concurrent merge or edited file); re-run `glp1r ledger merge`")
    rd = lambda n: pd.read_parquet(lay.ledger / n)  # noqa: E731
    return LedgerTables(rd("candidates.parquet"), rd("designs.parquet"), rd("lineages.parquet"), rd("predictions.parquet"),
                        read_tsv(lay.ledger / "rejections.tsv", "rejections"), read_tsv(lay.ledger / "task_status.tsv", "task_status"), state)


def ledger_status(layout: Layout | None = None, run_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """Compare the current inputs with those recorded in ledger_state.json (stale-input detection; writes nothing)."""
    lay = layout or Layout.default()
    sp = lay.ledger / "ledger_state.json"
    if not sp.exists():
        return {"state": "absent", "message": "no ledger yet"}
    state = json.loads(sp.read_text())
    rid = run_ids if run_ids is not None else state.get("run_ids_filter")
    res = _merge_locked(lay, rid, bool(state.get("include_stale_tasks")), True, True, True)
    old, new = state["inputs"], res.inputs
    changed = sorted(k for k in set(old) & set(new) if old[k] != new[k])
    added, removed = sorted(set(new) - set(old)), sorted(set(old) - set(new))
    fresh = res.base_signature == state["base_signature"]
    out_ok = all((lay.ledger / n).exists() and common.sha256_file(lay.ledger / n) == m["sha256"] for n, m in state["outputs"].items())
    return {"state": "fresh" if (fresh and out_ok) else "stale", "changed_inputs": changed, "new_inputs": added, "removed_inputs": removed,
            "outputs_match_state": out_ok, "recorded_base_signature": state["base_signature"],
            "current_base_signature": res.base_signature, "ranking_status": state.get("ranking_status")}


def candidate_input_table(cand: pd.DataFrame, *, only_missing_novelty: bool = False, include_fixtures: bool = False) -> pd.DataFrame:
    """Candidate table for downstream screens (`glp1r novelty run --candidates`, evaluation manifests): one row per cand_id with the
    ancestry fields under the names those modules read (family, lineage_id, parent_cand_id, optimization_steps, gen_*).
    Controls are never included; fixtures only on request (software tests)."""
    c = cand.copy()
    c = c[~c["id_is_control"].fillna(False).astype(bool)]
    if not include_fixtures:
        c = c[~c["id_is_fixture"].fillna(False).astype(bool)]
    c = c[c["seq_valid"].fillna(False).astype(bool)]
    if only_missing_novelty:
        c = c[c["nov_eligibility_review"].isna()]
    out = pd.DataFrame({"cand_id": c["cand_id"], "sequence": c["sequence"], "family": c["id_family"], "lineage_id": c["id_primary_lineage_id"],
                        "parent_cand_id": c["id_parent_cand_id"], "optimization_steps": c["id_optimization_steps"]})
    for col in c.columns:
        if col.startswith("gen_"):
            out[col] = c[col]
    if "gen_recipe_id" in out.columns:
        out["gen_recipe"] = out["gen_recipe_id"]
    return out.sort_values("cand_id").reset_index(drop=True)


# --------------------------------------------------------------------------------------------- CLI


def _layout_from_args(args: argparse.Namespace) -> Layout:
    return Layout(Path(args.root)) if getattr(args, "root", None) else Layout.default()


def _print_counts(res: MergeResult) -> None:
    c = res.counts
    print(f"candidates={c['n_candidates']} design_records={c['n_design_records']} lineages={c['n_lineages']} "
          f"predictions={c['n_predictions']} tasks={c['tasks']} ranking={c['ranking_status']}")
    if res.notes.get("n_warnings_total"):
        print(f"warnings: {res.notes['n_warnings_total']} (first {len(res.notes['warnings'])} recorded in ledger_state.json)")


def _cmd_merge(args: argparse.Namespace) -> int:
    lay = _layout_from_args(args)
    try:
        res = merge_all(lay, run_ids=args.run_id or None, include_stale_tasks=args.include_stale_tasks, lock_timeout_s=args.lock_timeout,
                        dry_run=args.dry_run)
    except LedgerLockError as e:
        print(f"glp1r ledger merge: {e}")
        return 4
    print(("dry run: " if args.dry_run else ("rewrote ledger: " if res.changed else "ledger unchanged: ")) + f"base_signature={res.base_signature[:12]}")
    _print_counts(res)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    lay = _layout_from_args(args)
    st = ledger_status(lay)
    print(json.dumps(st, indent=2, sort_keys=True))
    return 0 if st["state"] == "fresh" else 3


def _cmd_funnel(args: argparse.Namespace) -> int:
    lay = _layout_from_args(args)
    f = lay.ledger / "funnel.json"
    if not f.exists():
        print("glp1r ledger funnel: ledger/funnel.json missing (run `glp1r ledger merge`)")
        return 2
    fun = json.loads(f.read_text())
    if args.json:
        print(json.dumps(fun, indent=2, sort_keys=True))
        return 0
    print(f"candidates (unique sequences): {fun.get('n_candidates')}   independent lineages: {fun.get('n_lineages')}   excluded: {fun.get('excluded')}")
    for unit in ("candidates", "lineages"):
        print(f"-- {unit}")
        for r in fun.get(unit, []):
            ci = r["wilson95_among_evaluated"]
            print(f"  {r['stage']:<17} pop={r['population']:>7} eval={r['evaluated']:>7} pass={r['pass']:>7} fail={r['fail']:>7} "
                  f"ne={r['not_evaluated']:>7}  rate(eval)={'-' if r['rate_among_evaluated'] is None else format(r['rate_among_evaluated'], '.3f')}"
                  f"  wilson95={'-' if ci is None else '[%.3f, %.3f]' % tuple(ci)}")
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    lay = _layout_from_args(args)
    p = S.write_schema(args.out, lay)
    print(f"wrote {lay.rel(p)}")
    return 0


def _cmd_export_candidates(args: argparse.Namespace) -> int:
    lay = _layout_from_args(args)
    try:
        t = load_ledger(lay, verify=True)
    except LedgerError as e:
        print(f"glp1r ledger export-candidates: {e}")
        return 2
    tab = candidate_input_table(t.candidates, only_missing_novelty=args.only_missing_novelty, include_fixtures=args.include_fixtures)
    if tab.empty:
        print("glp1r ledger export-candidates: no candidates to export (empty selection); nothing written")
        return 2
    out = Path(args.out)
    common.atomic_write_bytes(out, tsv_bytes(tab))
    print(f"wrote {len(tab)} candidate(s) to {out}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    lay = _layout_from_args(args)
    try:
        t = load_ledger(lay, verify=True)
    except LedgerError as e:
        print(f"glp1r ledger validate: {e}")
        return 2
    problems = []
    for name, df, table in (("candidates", t.candidates, "candidates"), ("predictions", t.predictions, "predictions"),
                            ("lineages", t.lineages, "lineages")):
        idx = S.column_index(table)
        for col, spec in idx.items():
            if spec.required and col in df.columns and len(df) and df[col].isna().any():
                problems.append(f"{name}.{col}: {int(df[col].isna().sum())} missing value(s) in a required column")
        if name == "candidates" and len(df):
            if not df["cand_id"].is_unique:
                problems.append("candidates.cand_id not unique")
            if not df["sequence"].is_unique:
                problems.append("candidates.sequence not unique (duplicates must collapse to one cand_id)")
        bad = [c for c in df.columns if S.EXPERIMENTAL_NAME_RE.search(c)]
        if bad:
            problems.append(f"{name}: columns that look like experimental measurements: {bad}")
    for p in problems:
        print("PROBLEM:", p)
    print("ledger valid" if not problems else f"{len(problems)} problem(s)")
    return 0 if not problems else 2


def register(subparsers) -> None:
    p = subparsers.add_parser("ledger", help="merge per-task records and evidence into the candidate ledger")
    sub = p.add_subparsers(dest="ledger_cmd", metavar="<action>")

    def add_root(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--root", default=None, help="project root (default: GLP1R_ROOT / the installed project)")

    pm = sub.add_parser("merge", help="idempotent single-writer merge into ledger/*.parquet|tsv|json")
    add_root(pm)
    pm.add_argument("--run-id", action="append", help="restrict to this run id (repeatable)")
    pm.add_argument("--include-stale-tasks", action="store_true",
                    help="also merge tasks whose manifest inputs changed (they stay flagged in task_status.tsv); default excludes them")
    pm.add_argument("--lock-timeout", type=float, default=60.0)
    pm.add_argument("--dry-run", action="store_true", help="compute and report; write nothing")
    pm.set_defaults(func=_cmd_merge)
    ps = sub.add_parser("status", help="fresh/stale check of the ledger against current inputs (exit 3 if stale)")
    add_root(ps)
    ps.set_defaults(func=_cmd_status)
    pf = sub.add_parser("funnel", help="print funnel counts with denominators and intervals")
    add_root(pf)
    pf.add_argument("--json", action="store_true")
    pf.set_defaults(func=_cmd_funnel)
    pc = sub.add_parser("schema", help="write ledger/schema.json (column dictionaries)")
    add_root(pc)
    pc.add_argument("--out", default=None)
    pc.set_defaults(func=_cmd_schema)
    pe = sub.add_parser("export-candidates", help="write a candidate table (cand_id, sequence, family, lineage_id, parent_cand_id, "
                                                   "optimization_steps, gen_*) for `glp1r novelty run --candidates` / evaluation inputs")
    add_root(pe)
    pe.add_argument("--out", required=True)
    pe.add_argument("--only-missing-novelty", action="store_true", help="only candidates without a novelty result in the ledger")
    pe.add_argument("--include-fixtures", action="store_true", help="software-test fixtures (never for real runs)")
    pe.set_defaults(func=_cmd_export_candidates)
    pv = sub.add_parser("validate", help="check the merged ledger against the schema")
    add_root(pv)
    pv.set_defaults(func=_cmd_validate)
    p.set_defaults(func=lambda a, _p=p: (_p.print_help(), 1)[1])

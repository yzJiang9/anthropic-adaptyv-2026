"""Slurm layer for the GLP1R campaign: validated resource profiles, sbatch command lines, submission with an append-only
job ledger, squeue/sacct synchronisation, failure classification and retry policy, resource accounting, and the helpers that
the task wrappers (slurm/gpu_task.sbatch, slurm/cpu_task.sbatch) call.

Design rules:
  * account / partitions / QOS limits come from configs/slurm.yaml (verified facts) -- nothing is guessed in code;
  * the campaign configuration sets no GPU-count, GPU-hour or candidate limit: nothing here is a GPU budget. The only ceilings are scheduler
    rules (QOS walls, per-user QOS caps, the cluster's submission rate limit) that a request must satisfy to be accepted;
  * the job ledger ledger/jobs.jsonl is append-only with a single writer (file lock); ledger/jobs.tsv and
    reports/resource_accounting.tsv are derived snapshots, rebuilt idempotently by `sync()`;
  * a failed job is a failure, never a biological non-binder; unknown state is never converted into success, and a missing
    measurement is an explicit null (an unreadable accounting source never becomes a zero budget);
  * duplicate-submission protection (TNF autopilot post-mortem: stale squeue snapshot + substring job-name match => 20 of 24 tasks
    submitted twice): a single-task job is named EXACTLY its task id; submit() takes a fresh `squeue -u $USER` immediately before every
    decision and compares names for equality; the task -> job id / time record is the ledger itself; a task is re-submitted only if no
    job of that name exists, the ledger has no open job/intent for it and its last submission is older than
    controller.resubmit_cooldown_s; an unreadable queue stops submission (fail closed); the job script holds a per-task lock.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as _dt
import fnmatch
import glob as _glob
import json
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import paths
from .common import (
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    get_logger,
    json_hash,
    load_yaml,
    path_hash,
    read_json,
    read_jsonl,
    utc_now_iso,
)

log = get_logger("glp1r.slurm")

CONFIG_NAME = "slurm.yaml"
TASK_SPEC_FILE = "task_spec.json"
RESOURCE_FILE = "resource.json"
OVERRIDES_FILE = "resource_overrides.json"
RESULT_SUMMARY_FILE = "result_summary.json"
RUN_SCRIPT_FILE = "run_task.sh"
GPU_SAMPLES_FILE = ".gpu_samples.csv"
TASK_LOCK_FILE = ".task.lock"

# failure classes (task file section 2) + non-failure outcomes recorded by the same classifier
FAILURE_CLASSES = ("execution_error", "timeout", "oom", "preempted", "bad_gpu", "node_fail", "cancelled", "input_error")
OTHER_OUTCOMES = ("success", "duplicate_skipped", "lost")

TERMINAL_STATES = frozenset({"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED",
                             "BOOT_FAIL", "DEADLINE", "REVOKED", "REQUEUED"})
# terminal-looking rows that may be an intermediate attempt of a job that Slurm requeued: only final if the queue says so
MAYBE_REQUEUED_STATES = frozenset({"NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "REQUEUED"})
ACTIVE_STATES = frozenset({"PENDING", "RUNNING", "SUSPENDED", "COMPLETING", "CONFIGURING", "RESIZING", "REQUEUE_HOLD",
                           "REQUEUE_FED", "SIGNALING", "STAGE_OUT", "STOPPED", "SPECIAL_EXIT"})

DROP_ENV_PREFIXES = ("SLURM_", "SBATCH_", "SALLOC_", "SRUN_", "SQUEUE_", "SACCT_", "SINFO_", "SCONTROL_", "SSTAT_")
KEEP_ENV = frozenset({"SLURM_CONF"})
DROP_ENV_NAMES = frozenset({"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONSTARTUP",
                            "LD_PRELOAD"})

SACCT_FIELDS = ("JobID", "JobName", "Partition", "Account", "QOS", "State", "ExitCode", "ElapsedRaw", "Timelimit", "AllocCPUS",
                "ReqMem", "MaxRSS", "ReqTRES", "AllocTRES", "NodeList", "Start", "End", "Submit", "Restarts", "Reason", "Comment")
SQUEUE_FORMAT = "%i|%T|%P|%r|%N|%j|%S|%V|%k"


class SlurmError(RuntimeError):
    """Base class for errors raised by this module."""


class ConfigError(SlurmError):
    """configs/slurm.yaml is missing or inconsistent (never guessed around)."""


class ResourceError(SlurmError):
    """A resource request is invalid for the verified cluster rules."""


class SubmitError(SlurmError):
    """sbatch failed or was refused; the reason is recorded in the job ledger."""

    def __init__(self, msg: str, *, reason: str = "error", returncode: int | None = None):
        super().__init__(msg)
        self.reason = reason
        self.returncode = returncode


class SubmitThrottled(SubmitError):
    """The planned submission would exceed the (safety margin of the) cluster's hourly job-submission rate limit."""

    def __init__(self, msg: str, retry_after_s: float):
        super().__init__(msg, reason="throttled")
        self.retry_after_s = retry_after_s


class LockHeld(SlurmError):
    """Another live process holds the lock."""


# ======================================================================================================== config

_CFG_CACHE: dict[str, tuple[float, dict]] = {}


def config_path() -> Path:
    return paths.CONFIGS / CONFIG_NAME


def load_config(path: str | os.PathLike | None = None, *, refresh: bool = False) -> dict:
    """Load configs/slurm.yaml (cached by mtime). Raises ConfigError instead of guessing any cluster fact."""
    p = Path(path) if path else config_path()
    if not p.exists():
        raise ConfigError(f"missing Slurm configuration: {p}")
    key = str(p)
    mtime = p.stat().st_mtime
    if not refresh and key in _CFG_CACHE and _CFG_CACHE[key][0] == mtime:
        return _CFG_CACHE[key][1]
    cfg = load_yaml(p)
    if not isinstance(cfg, dict):
        raise ConfigError(f"{p} is not a mapping")
    problems = check_config(cfg)
    if problems:
        raise ConfigError(f"{p}: " + "; ".join(problems))
    _CFG_CACHE[key] = (mtime, cfg)
    return cfg


def check_config(cfg: Mapping[str, Any]) -> list[str]:
    """Static consistency checks of the configuration file itself."""
    probs: list[str] = []
    for k in ("account", "partitions", "job_classes", "retry_policy", "controller", "stages", "sbatch", "scheduler", "gpu_types"):
        if k not in cfg:
            probs.append(f"missing top-level key {k!r}")
    if probs:
        return probs
    parts = cfg["partitions"]
    for pname, p in parts.items():
        for k in ("kind", "qos", "max_wall", "node_types"):
            if k not in p:
                probs.append(f"partition {pname}: missing {k}")
        if p.get("kind") not in ("gpu", "cpu"):
            probs.append(f"partition {pname}: kind must be gpu|cpu")
        if not isinstance(p.get("max_wall"), str):
            probs.append(f"partition {pname}: max_wall must be a quoted string (YAML would read 6:00:00 as a number)")
    for cname, c in cfg["job_classes"].items():
        if c.get("kind") not in ("gpu", "cpu"):
            probs.append(f"job class {cname}: kind must be gpu|cpu")
        if not c.get("options"):
            probs.append(f"job class {cname}: no options")
        d = c.get("defaults", {})
        if not isinstance(d.get("time"), str) or not isinstance(d.get("mem"), str):
            probs.append(f"job class {cname}: defaults.time / defaults.mem must be quoted strings")
        names = set()
        for o in c.get("options", []):
            if o.get("name") in names:
                probs.append(f"job class {cname}: duplicate option name {o.get('name')}")
            names.add(o.get("name"))
            for pn in o.get("partitions", []):
                if pn not in parts:
                    probs.append(f"job class {cname} option {o.get('name')}: unknown partition {pn}")
                elif parts[pn]["kind"] != c["kind"]:
                    probs.append(f"job class {cname} option {o.get('name')}: {c['kind']} job in {parts[pn]['kind']} partition {pn}")
            if c["kind"] == "gpu":
                if o.get("gpu_type") not in cfg["gpu_types"]:
                    probs.append(f"job class {cname} option {o.get('name')}: unknown gpu_type {o.get('gpu_type')}")
                if int(o.get("gpus", 0)) < 1:
                    probs.append(f"job class {cname} option {o.get('name')}: gpu option needs gpus >= 1")
    for klass in FAILURE_CLASSES:
        if klass not in cfg["retry_policy"]:
            probs.append(f"retry_policy lacks failure class {klass}")
    if cfg["sbatch"].get("job_name_prefix", None) != "":
        probs.append("sbatch.job_name_prefix must be the empty string: a single-task job is named exactly its task id "
                     "(duplicate-submission guard compares names for equality; TNF autopilot post-mortem)")
    cd = cfg["controller"].get("resubmit_cooldown_s")
    if not isinstance(cd, (int, float)) or isinstance(cd, bool) or cd < 0:
        probs.append("controller.resubmit_cooldown_s must be a number >= 0 (seconds between two submissions of the same task)")
    return probs


# ======================================================================================================== parsing helpers

_TIME_FORMS = (
    re.compile(r"^(?P<m>\d+)$"),                                                       # minutes
    re.compile(r"^(?P<h>\d+):(?P<mi>\d+):(?P<s>\d+)$"),                                # HH:MM:SS
    re.compile(r"^(?P<d>\d+)-(?P<h>\d+)(?::(?P<mi>\d+)(?::(?P<s>\d+))?)?$"),           # D-HH[:MM[:SS]]
)


def parse_time(value: str | int | float) -> int:
    """Slurm time limit -> seconds. Accepts minutes, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS. Rejects the ambiguous MM:SS."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"bad time value {value!r}")
    s = str(value).strip()
    for rx in _TIME_FORMS:
        m = rx.match(s)
        if not m:
            continue
        g = {k: int(v) for k, v in m.groupdict().items() if v is not None}
        if "m" in g:
            return g["m"] * 60
        return g.get("d", 0) * 86400 + g.get("h", 0) * 3600 + g.get("mi", 0) * 60 + g.get("s", 0)
    raise ValueError(f"unparsable Slurm time {value!r}")


def parse_elapsed(value: str) -> int | None:
    """sacct/squeue elapsed or Timelimit text -> seconds (None for UNLIMITED / Partition_Limit / blank)."""
    s = (value or "").strip()
    if not s or s.upper() in ("UNLIMITED", "PARTITION_LIMIT", "INVALID", "NONE", "UNKNOWN"):
        return None
    try:
        s = s.split(".")[0]
        return parse_time(s) if (":" in s or "-" in s) else int(s) * 60
    except ValueError:
        return None


def format_time(seconds: int | float) -> str:
    """Seconds -> Slurm time (rounded UP to whole minutes, as Slurm does): D-HH:MM:SS or HH:MM:SS."""
    minutes = int(math.ceil(float(seconds) / 60.0))
    d, rem = divmod(minutes, 1440)
    h, m = divmod(rem, 60)
    return f"{d}-{h:02d}:{m:02d}:00" if d else f"{h:02d}:{m:02d}:00"


_MEM_RE = re.compile(r"^\s*(?P<n>\d+(?:\.\d+)?)\s*(?P<u>[KMGT]?)(?:i?B)?[cn]?\s*$", re.IGNORECASE)


def parse_mem_mb(value: str | int | float) -> int:
    """Slurm memory text (64G, 512M, 1T, 65536K, bare number = MB) -> MiB-style megabytes (Slurm convention, 1G = 1024M)."""
    if isinstance(value, bool):
        raise ValueError(f"bad memory value {value!r}")
    if isinstance(value, (int, float)):
        return int(math.ceil(value))
    m = _MEM_RE.match(str(value))
    if not m:
        raise ValueError(f"unparsable memory {value!r}")
    n = float(m.group("n"))
    mult = {"": 1.0, "K": 1.0 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024}[m.group("u").upper()]
    return int(math.ceil(n * mult))


def format_mem(mb: int) -> str:
    return f"{mb // 1024}G" if mb % 1024 == 0 else f"{int(mb)}M"


def parse_tres(text: str | None) -> dict[str, str]:
    """'cpu=4,gres/gpu:a100=1,gres/gpu=1,mem=24G,node=1' -> dict (keys kept verbatim). Blank -> {}."""
    out: dict[str, str] = {}
    for part in (text or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def parse_gpu_alloc(tres: Mapping[str, str]) -> tuple[str | None, int | None]:
    """(gpu_type, count) from a parsed TRES mapping. Type is None when Slurm reports only the untyped total (e.g. l40s);
    count is None when the TRES string has no GPU entry at all (a CPU job, or accounting missing)."""
    typed = {k.split(":", 1)[1]: int(float(v)) for k, v in tres.items() if k.startswith("gres/gpu:") and v not in ("", None)}
    total = tres.get("gres/gpu")
    n: int | None = int(float(total)) if total not in (None, "") else (sum(typed.values()) if typed else None)
    if not typed:
        return None, n
    return "+".join(sorted(typed)), n


def gpu_hours(elapsed_s: float | None, n_gpu: int | float | None) -> float | None:
    """GPU-hours = elapsed x allocated GPUs. None (unknown) if either factor is unknown; a CPU job has n_gpu 0 -> 0.0."""
    if elapsed_s is None or n_gpu is None:
        return None
    return round(float(elapsed_s) * float(n_gpu) / 3600.0, 6)


def epoch_to_iso(epoch: float | int | None) -> str | None:
    if epoch is None:
        return None
    return _dt.datetime.fromtimestamp(float(epoch), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_to_epoch(text: str | None) -> float | None:
    if not text:
        return None
    try:
        return _dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc).timestamp()
    except ValueError:
        return None


def _epoch(text: str | None) -> int | None:
    """sacct/squeue time field printed with SLURM_TIME_FORMAT=%s -> epoch seconds (None for Unknown/None/blank)."""
    s = (text or "").strip()
    if not s or s in ("Unknown", "None", "N/A", "(null)"):
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _int_or_none(text: str | None) -> int | None:
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return None


def parse_maxrss_mb(text: str | None) -> float | None:
    s = (text or "").strip()
    if not s:
        return None
    m = re.match(r"^(\d+(?:\.\d+)?)([KMGT]?)$", s, re.IGNORECASE)
    if not m:
        return None
    return round(float(m.group(1)) * {"": 1 / (1024 * 1024), "K": 1 / 1024, "M": 1.0, "G": 1024.0, "T": 1048576.0}[m.group(2).upper()], 3)


def sanitize_name(text: str, max_len: int = 100) -> str:
    s = re.sub(r"[^A-Za-z0-9_.:-]", "_", text)
    if len(s) > max_len:
        s = s[: max_len - 9] + "_" + json_hash(text)[:8]
    return s


# ======================================================================================================== locks


class FileLock:
    """Cross-node lease lock built on O_CREAT|O_EXCL (atomic on GPFS; flock semantics across nodes are not guaranteed).

    The lock file holds {owner, host, pid, utc, ttl_s, token}. A lock is stale when its holder is a dead PID on this host, or
    when its mtime is older than ttl_s (holder died on another node / stopped heartbeating). Stealing renames the stale file
    first (rename is atomic, so exactly one stealer wins). Locks are released only by their token."""

    def __init__(self, path: str | os.PathLike, *, ttl_s: float = 900.0, owner: str = "glp1r", poll_s: float = 0.25, wait_s: float = 0.0):
        self.path = Path(path)
        self.ttl_s = float(ttl_s)
        self.owner = owner
        self.poll_s = poll_s
        self.wait_s = float(wait_s)
        self._token: str | None = None
        self._host = socket.gethostname().split(".")[0]

    # -- internals
    def _payload(self) -> dict:
        self._token = uuid.uuid4().hex
        return {"owner": self.owner, "host": self._host, "pid": os.getpid(), "utc": utc_now_iso(), "ttl_s": self.ttl_s,
                "token": self._token}

    def _holder(self) -> tuple[dict | None, float | None]:
        try:
            st = self.path.stat()
            txt = self.path.read_text()
        except FileNotFoundError:
            return None, None
        except OSError:
            return {}, None
        try:
            return json.loads(txt), time.time() - st.st_mtime
        except ValueError:
            return {}, time.time() - st.st_mtime

    def _is_stale(self) -> bool:
        data, age = self._holder()
        if data is None:                       # vanished between the failed create and now: retry the create
            return True
        ttl = float(data.get("ttl_s", self.ttl_s)) if data else self.ttl_s
        if data and data.get("host") == self._host and isinstance(data.get("pid"), int):
            try:
                os.kill(int(data["pid"]), 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                pass
        return age is not None and age > ttl

    def _steal(self) -> None:
        tomb = self.path.with_name(self.path.name + f".stale.{uuid.uuid4().hex[:8]}")
        try:
            os.rename(self.path, tomb)
        except FileNotFoundError:
            return
        try:
            os.unlink(tomb)
        except OSError:
            pass

    # -- API
    def try_acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(4):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664)
            except FileExistsError:
                if self._is_stale():
                    self._steal()
                    continue
                return False
            with os.fdopen(fd, "w") as fh:
                json.dump(self._payload(), fh)
                fh.flush()
                os.fsync(fh.fileno())
            return True
        return False

    def acquire(self, timeout_s: float = 0.0) -> bool:
        deadline = time.time() + max(0.0, timeout_s)
        while True:
            if self.try_acquire():
                return True
            if time.time() >= deadline:
                return False
            time.sleep(self.poll_s)

    def heartbeat(self) -> None:
        try:
            os.utime(self.path, None)
        except OSError:
            pass

    def release(self) -> None:
        if self._token is None:
            return
        data, _ = self._holder()
        if data and data.get("token") == self._token:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass
        self._token = None

    def holder(self) -> dict | None:
        data, _ = self._holder()
        return data

    def __enter__(self) -> "FileLock":
        if not self.acquire(timeout_s=self.wait_s):
            raise LockHeld(f"{self.path} is held by {self.holder()}")
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


def ledger_lock(cfg: Mapping | None = None, wait_s: float = 30.0) -> FileLock:
    cfg = cfg or load_config()
    return FileLock(paths.LEDGER / "jobs.lock", ttl_s=cfg["controller"]["ledger_lock_ttl_s"], owner="jobs-ledger", wait_s=wait_s)


# ======================================================================================================== resources


@dataclasses.dataclass(frozen=True)
class Resources:
    job_class: str
    option: str
    option_index: int
    kind: str
    account: str
    partitions: tuple[str, ...]
    gpu_type: str | None
    gpus: int
    healthy_gpus_needed: int
    cpus: int
    mem_mb: int
    time_s: int
    requeue: bool
    constraint: str | None = None
    exclude_nodes: tuple[str, ...] = ()

    def gres(self) -> str | None:
        return f"gpu:{self.gpu_type}:{self.gpus}" if self.kind == "gpu" else None

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["partitions"] = list(self.partitions)
        d["exclude_nodes"] = list(self.exclude_nodes)
        d["gres"] = self.gres()
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "Resources":
        return Resources(job_class=d["job_class"], option=d["option"], option_index=int(d.get("option_index", 0)), kind=d["kind"],
                         account=d["account"], partitions=tuple(d["partitions"]), gpu_type=d.get("gpu_type"), gpus=int(d["gpus"]),
                         healthy_gpus_needed=int(d.get("healthy_gpus_needed", 1 if d["kind"] == "gpu" else 0)), cpus=int(d["cpus"]),
                         mem_mb=int(d["mem_mb"]), time_s=int(d["time_s"]), requeue=bool(d["requeue"]),
                         constraint=d.get("constraint"), exclude_nodes=tuple(d.get("exclude_nodes") or ()))


def _constraint_ok(constraint: str | None, node_type: Mapping[str, Any]) -> bool:
    """Is `--constraint` satisfiable by this node type? Supports 'feat' and 'a|b' (OR). Only A100 memory variants (a100-40g /
    a100-80g) and GPU-type names are checkable from the facts in configs/slurm.yaml; any other feature name cannot be verified
    here and is passed through to the scheduler (which validates it). Syntax other than A|B is rejected."""
    if not constraint:
        return True
    alts = [x.strip() for x in constraint.split("|")]
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", a) for a in alts):
        return False
    feats = set(node_type.get("features", []))
    for a in alts:
        if a.startswith("a100-"):
            if a in feats:
                return True
        elif a == node_type.get("gpu_type"):
            return True
        elif a not in {t for t in feats} and a.split("-")[0] != "a100":
            return True          # unverifiable feature: leave to the scheduler
    return False


def gpu_mem_gib(gpu_type: str | None, constraint: str | None, cfg: Mapping) -> float | None:
    """Nominal GPU memory (GiB) of a typed request; for the two A100 variants the constraint decides, else the smaller one."""
    if not gpu_type:
        return None
    t = cfg["gpu_types"].get(gpu_type, {})
    if "mem_gib" in t:
        return t["mem_gib"]
    by = t.get("mem_gib_by_feature") or {}
    if constraint:
        vals = [by[a.strip()] for a in constraint.split("|") if a.strip() in by]
        if vals:
            return min(vals)
    return min(by.values()) if by else None


def validate_resources(res: Resources, cfg: Mapping | None = None) -> list[str]:
    """All reasons a request would be refused by the verified cluster rules (empty list = valid)."""
    cfg = cfg or load_config()
    probs: list[str] = []
    if res.account != cfg["account"]:
        probs.append(f"account {res.account!r} != configured {cfg['account']!r}")
    if res.cpus < 1 or res.mem_mb < 1 or res.time_s < 60:
        probs.append("cpus, memory and time must be positive (time >= 1 minute)")
    cls = cfg["job_classes"].get(res.job_class)
    if cls is None:
        probs.append(f"unknown job class {res.job_class!r}")
    else:
        mn = cls.get("min", {})
        if "cpus" in mn and res.cpus < int(mn["cpus"]):
            probs.append(f"cpus {res.cpus} below the class minimum {mn['cpus']}")
        if "mem" in mn and res.mem_mb < parse_mem_mb(mn["mem"]):
            probs.append(f"memory {format_mem(res.mem_mb)} below the class minimum {mn['mem']} (under-request guard)")
    if res.kind == "gpu":
        if not res.gpu_type or res.gpus < 1:
            probs.append("GPU job needs gpu_type and gpus >= 1")
        elif res.gpu_type not in cfg["gpu_types"]:
            probs.append(f"unknown GPU type {res.gpu_type!r}")
        if res.healthy_gpus_needed > res.gpus:
            probs.append("healthy_gpus_needed exceeds requested gpus")
    elif res.gpus != 0 or res.gpu_type:
        probs.append("CPU job must not request GPUs")
    preempt = {cfg["partitions"][p]["preemptible"] for p in res.partitions if p in cfg["partitions"]}
    if len(preempt) > 1:
        probs.append("request mixes preemptible and non-preemptible partitions (requeue semantics differ)")
    if True in preempt and not res.requeue:
        probs.append("preemptible partition (scavenge) requires --requeue, otherwise preempted jobs are lost")
    if not res.partitions:
        probs.append("no partition")
    for pname in res.partitions:
        part = cfg["partitions"].get(pname)
        if part is None:
            probs.append(f"unknown partition {pname!r} (never guessed; add it to configs/slurm.yaml after verification)")
            continue
        if part["kind"] != res.kind:
            probs.append(f"{res.kind} job cannot use {part['kind']} partition {pname}")
            continue
        wall = parse_time(part["max_wall"])
        if res.time_s > wall:
            probs.append(f"time {format_time(res.time_s)} exceeds partition {pname} wall {part['max_wall']} (QOS {part['qos']})")
        if "min_wall_exclusive" in part and res.time_s <= parse_time(part["min_wall_exclusive"]):
            probs.append(f"partition {pname} requires a time limit > {part['min_wall_exclusive']}")
        caps = part.get("user_caps") or {}
        if "gpus" in caps and res.gpus > caps["gpus"]:
            probs.append(f"{res.gpus} GPUs exceed the per-user QOS cap {caps['gpus']} of {pname}")
        if "cpus" in caps and res.cpus > caps["cpus"]:
            probs.append(f"{res.cpus} CPUs exceed the per-user QOS cap {caps['cpus']} of {pname}")
        if "mem_mb" in caps and res.mem_mb > caps["mem_mb"]:
            probs.append(f"memory exceeds the per-user QOS cap of {pname}")
        jcaps = part.get("per_job_caps") or {}
        if "cpus" in jcaps and res.cpus > jcaps["cpus"]:
            probs.append(f"{res.cpus} CPUs exceed the per-job QOS cap {jcaps['cpus']} of {pname}")
        if "mem_mb" in jcaps and res.mem_mb > jcaps["mem_mb"]:
            probs.append(f"memory {format_mem(res.mem_mb)} exceeds the per-job QOS cap {format_mem(jcaps['mem_mb'])} of {pname}")
        if part.get("min_gpus_per_job") and res.gpus < part["min_gpus_per_job"]:
            probs.append(f"{pname} QOS requires >= {part['min_gpus_per_job']} GPU per job (QOSMinGRES)")
        # node feasibility: some node type must hold gpus+cpus+mem together, with the right GPU type / features, not all excluded
        feas = False
        for nt in part["node_types"]:
            if res.kind == "gpu" and nt.get("gpu_type") != res.gpu_type:
                continue
            if nt.get("gpus", 0) < res.gpus or nt["cpus"] < res.cpus or nt["mem_mb"] < res.mem_mb:
                continue
            if not _constraint_ok(res.constraint, nt):
                continue
            names = nt.get("nodes")
            if names and res.exclude_nodes and set(names) <= set(res.exclude_nodes):
                continue
            feas = True
            break
        if not feas:
            probs.append(f"no node type in {pname} can hold {res.gpus}x{res.gpu_type or 'cpu'} + {res.cpus} cpus + "
                         f"{format_mem(res.mem_mb)} (constraint={res.constraint}, excluded={list(res.exclude_nodes)})")
    return probs


def resolve_resources(job_class: str, *, option: int | str | None = None, overrides: Mapping[str, Any] | None = None,
                      cfg: Mapping | None = None, validate: bool = True) -> Resources:
    """Merge class defaults < option settings < explicit overrides into a validated request.

    overrides keys: cpus, mem ('64G') or mem_mb, time ('04:00:00') or time_s, gpus, requeue, constraint, exclude_nodes (added)."""
    cfg = cfg or load_config()
    cls = cfg["job_classes"].get(job_class)
    if cls is None:
        raise ResourceError(f"unknown job class {job_class!r}; known: {sorted(cfg['job_classes'])}")
    options = cls["options"]
    if option is None:
        idx = 0
    elif isinstance(option, int):
        idx = option
    else:
        names = [o["name"] for o in options]
        if option not in names:
            raise ResourceError(f"job class {job_class} has no option {option!r}; options: {names}")
        idx = names.index(option)
    if not 0 <= idx < len(options):
        raise ResourceError(f"job class {job_class}: option index {idx} out of range 0..{len(options) - 1}")
    opt = options[idx]
    ov = dict(overrides or {})
    d = cls["defaults"]
    for key in ("time", "mem"):
        if ov.get(key) is not None and not isinstance(ov[key], str):
            raise ResourceError(f"{key} must be a quoted string such as '04:00:00' / '64G' (YAML reads 4:00:00 as a number); got {ov[key]!r}")

    def pick(key: str, default: Any) -> Any:
        return ov[key] if ov.get(key) is not None else opt.get(key, default)

    cpus = int(pick("cpus", d["cpus"]))
    try:
        if ov.get("mem_mb") is not None:
            mem_mb = int(ov["mem_mb"])
        else:
            mem_mb = parse_mem_mb(ov["mem"] if ov.get("mem") is not None else opt.get("mem", d["mem"]))
        if ov.get("time_s") is not None:
            time_s = int(ov["time_s"])
        else:
            time_s = parse_time(ov["time"] if ov.get("time") is not None else opt.get("time", d["time"]))
    except ValueError as e:
        raise ResourceError(str(e)) from e
    gpus = int(pick("gpus", opt.get("gpus", 0))) if cls["kind"] == "gpu" else 0
    requeue = bool(pick("requeue", cls.get("requeue", False)))
    exclude = tuple(dict.fromkeys(list(opt.get("exclude_nodes", [])) + list(ov.get("exclude_nodes") or [])))
    res = Resources(job_class=job_class, option=opt["name"], option_index=idx, kind=cls["kind"], account=cfg["account"],
                    partitions=tuple(opt["partitions"]), gpu_type=opt.get("gpu_type") if cls["kind"] == "gpu" else None, gpus=gpus,
                    healthy_gpus_needed=int(opt.get("healthy_gpus_needed", 1)) if cls["kind"] == "gpu" else 0, cpus=cpus,
                    mem_mb=mem_mb, time_s=time_s, requeue=requeue, constraint=pick("constraint", None) or None,
                    exclude_nodes=exclude)
    if validate:
        probs = validate_resources(res, cfg)
        if probs:
            raise ResourceError(f"invalid request for class {job_class} option {opt['name']}: " + "; ".join(probs))
    return res


def option_gpu_mem(res: Resources, cfg: Mapping | None = None) -> float | None:
    return gpu_mem_gib(res.gpu_type, res.constraint, cfg or load_config())


def choose_option(job_class: str, *, overrides: Mapping[str, Any] | None = None, start_index: int = 0, skip_options: Iterable[str] = (),
                  min_gpu_mem_gib: float | None = None, estimator: Callable[[Resources], float | None] | None = None,
                  cfg: Mapping | None = None) -> Resources:
    """First feasible option in preference order (>= start_index, not skipped, enough GPU memory). With placement
    `earliest_start` and an estimator (seconds-until-start per option) a later option wins only if it starts at least
    `slack_s` sooner. Raises ResourceError listing why every option was rejected."""
    cfg = cfg or load_config()
    cls = cfg["job_classes"].get(job_class)
    if cls is None:
        raise ResourceError(f"unknown job class {job_class!r}")
    skip = set(skip_options)
    feasible: list[Resources] = []
    reasons: list[str] = []
    for i, opt in enumerate(cls["options"]):
        if i < start_index or opt["name"] in skip:
            continue
        try:
            r = resolve_resources(job_class, option=i, overrides=overrides, cfg=cfg)
        except ResourceError as e:
            reasons.append(f"{opt['name']}: {e}")
            continue
        gm = option_gpu_mem(r, cfg)
        if min_gpu_mem_gib is not None and r.kind == "gpu" and (gm is None or gm < min_gpu_mem_gib):
            reasons.append(f"{opt['name']}: GPU memory {gm} GiB < required {min_gpu_mem_gib}")
            continue
        feasible.append(r)
    if not feasible:
        raise ResourceError(f"no feasible option for class {job_class}: " + " | ".join(reasons))
    if cls.get("placement") == "earliest_start" and estimator is not None and len(feasible) > 1:
        slack = float(cls.get("slack_s", 600))
        est = []
        for r in feasible:
            try:
                est.append(estimator(r))
            except Exception:           # estimator failure must not stop submission: fall back to preference order
                est.append(None)
        best = feasible[0]
        best_t = est[0]
        for r, t in zip(feasible[1:], est[1:]):
            if t is not None and (best_t is None or t + slack < best_t):
                best, best_t = r, t
        return best
    return feasible[0]


# ======================================================================================================== sbatch command line


def build_job_name(text: str, cfg: Mapping | None = None) -> str:
    cfg = cfg or load_config()
    return sanitize_name(cfg["sbatch"]["job_name_prefix"] + text)


def task_job_name(task_id: str, cfg: Mapping | None = None) -> str:
    """Slurm job name of a single-task job == the task id, EXACTLY (so 'is this task in the queue?' is an equality test).
    Refuses ids that Slurm tooling or sanitising would alter: a silently different name would defeat the duplicate guard."""
    name = build_job_name(task_id, cfg)
    if name != task_id:
        raise SlurmError(f"task id {task_id!r} cannot be used verbatim as a Slurm job name (would become {name!r}; check sbatch.job_name_prefix is empty)")
    return name


def _queue_hit(qv: QueueView, task_id: str, table: JobTable) -> str | None:
    """Why a FRESH queue view says this task is already in the queue (None = no evidence), by exact name or by ledger job id."""
    named = qv.rows_named(task_id)
    if named:
        r = named[0]
        return f"queue has job {r['job_key']} ({r['state']}) named exactly {task_id!r}"
    ids = qv.job_ids()
    for e in table.entries_for_task(task_id):
        if e.job_id in ids:
            return f"ledger job {e.job_key} of this task is still listed in the queue"
    return None


def sbatch_args(res: Resources, *, job_name: str, script: str | os.PathLike, comment: str | None = None, array: str | None = None,
                dependency: str | None = None, test_only: bool = False, cfg: Mapping | None = None) -> list[str]:
    """The full `sbatch` command line for a validated request. Never reads the environment; never guesses a partition."""
    cfg = cfg or load_config()
    probs = validate_resources(res, cfg)
    if probs:
        raise ResourceError("; ".join(probs))
    sb = cfg["sbatch"]
    pattern = sb["log_pattern_array" if array else "log_pattern_single"]
    args = ["sbatch", "--parsable"]
    if test_only:
        args.append("--test-only")
    args += ["-A", res.account, "-p", ",".join(res.partitions), "-J", job_name, "-N", "1", "-n", "1", "-c", str(res.cpus),
             f"--mem={format_mem(res.mem_mb)}", "-t", format_time(res.time_s)]
    if res.kind == "gpu":
        args.append(f"--gres={res.gres()}")
    if res.constraint:
        args += ["-C", res.constraint]
    if res.exclude_nodes:
        args += ["-x", ",".join(res.exclude_nodes)]
    args.append("--requeue" if res.requeue else "--no-requeue")
    args += [f"--signal={sb['signal']}", f"--open-mode={sb['open_mode']}", "-D", str(paths.ROOT), "-o", str(paths.ROOT / pattern)]
    if comment:
        args.append(f"--comment={comment}")
    if array:
        args.append(f"--array={array}")
    if dependency:
        args.append(f"--dependency={dependency}")
    args += ["--export=ALL", str(script)]
    return args


# ======================================================================================================== running Slurm commands


@dataclasses.dataclass
class CmdResult:
    rc: int | None
    stdout: str = ""
    stderr: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.rc == 0 and self.error is None


def clean_env(extra: Mapping[str, str] | None = None, *, query: bool = False) -> dict[str, str]:
    """Environment for Slurm subprocesses. Drops inherited SLURM_*/SBATCH_*/SQUEUE_*/SACCT_* settings (this user's shell sets
    SACCT_FORMAT / SQUEUE_FORMAT / SLURM_HINT, which silently change output formats and job options) and variables that would
    leak the controller's Python environment into task jobs. Query commands print epoch seconds (timezone-proof)."""
    env = {k: v for k, v in os.environ.items()
           if (k in KEEP_ENV or not k.startswith(DROP_ENV_PREFIXES)) and k not in DROP_ENV_NAMES}
    if query:
        env["SLURM_TIME_FORMAT"] = "%s"
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    return env


def run_slurm(cmd: Sequence[str], *, timeout: float | None = None, env_extra: Mapping[str, str] | None = None, query: bool = False,
              cfg: Mapping | None = None) -> CmdResult:
    if timeout is None:
        try:
            timeout = float((cfg or load_config())["controller"]["query_timeout_s"])
        except Exception:
            timeout = 90.0
    try:
        cp = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout, cwd=str(paths.ROOT),
                            env=clean_env(env_extra, query=query))
        return CmdResult(cp.returncode, cp.stdout, cp.stderr)
    except FileNotFoundError as e:
        return CmdResult(None, error=f"command not found: {cmd[0]} ({e})")
    except subprocess.TimeoutExpired:
        return CmdResult(None, error=f"timeout after {timeout}s: {' '.join(cmd[:3])}")
    except OSError as e:
        return CmdResult(None, error=f"{type(e).__name__}: {e}")


# ======================================================================================================== job ledger


def jobs_jsonl() -> Path:
    return paths.LEDGER / "jobs.jsonl"


def jobs_tsv() -> Path:
    return paths.LEDGER / "jobs.tsv"


def jobs_state_json() -> Path:
    return paths.LEDGER / "jobs_state.json"


def accounting_tsv() -> Path:
    return paths.REPORTS / "resource_accounting.tsv"


def batch_file(submit_key: str) -> Path:
    return paths.RUNS / "_batches" / f"{submit_key}.tsv"


def append_event(event: Mapping[str, Any]) -> None:
    """Append one event under the ledger lock (single writer). Callers that already hold the lock use append_jsonl directly."""
    rec = {"utc": utc_now_iso(), **event}
    with ledger_lock():
        append_jsonl(jobs_jsonl(), rec)


def read_events() -> list[dict]:
    p = jobs_jsonl()
    if not p.exists():
        return []
    out = []
    with open(p, "r", encoding="utf-8") as fh:
        for i, ln in enumerate(fh, 1):
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except ValueError:
                log.warning("jobs.jsonl line %d unreadable (ignored; the file is append-only and is never rewritten)", i)
    return out


@dataclasses.dataclass
class JobEntry:
    """One schedulable unit: a single job, or one element of an array. `task` is None for plain (non-task) jobs."""
    job_key: str
    job_id: str
    array_index: int | None
    submit: dict
    task: dict | None
    attempts: list[dict] = dataclasses.field(default_factory=list)
    done: bool = False

    @property
    def task_id(self) -> str | None:
        return self.task["id"] if self.task else None

    @property
    def last_attempt(self) -> dict | None:
        return self.attempts[-1] if self.attempts else None


@dataclasses.dataclass
class JobTable:
    entries: dict[str, JobEntry] = dataclasses.field(default_factory=dict)
    intents: dict[str, dict] = dataclasses.field(default_factory=dict)       # submit_key -> {..., "resolved": bool}
    submits: list[dict] = dataclasses.field(default_factory=list)            # submit events in order (for rate accounting)
    retries_authorised: dict[str, float] = dataclasses.field(default_factory=dict)  # task_id -> epoch of the latest `retry` event
    _by_task: dict[str, list[JobEntry]] | None = dataclasses.field(default=None, repr=False)
    _intent_tasks: set[str] | None = dataclasses.field(default=None, repr=False)

    def open_entries(self) -> list[JobEntry]:
        return [e for e in self.entries.values() if not e.done]

    def _index(self) -> dict[str, list[JobEntry]]:
        if self._by_task is None:
            idx: dict[str, list[JobEntry]] = {}
            for e in self.entries.values():
                if e.task_id:
                    idx.setdefault(e.task_id, []).append(e)
            for v in idx.values():
                v.sort(key=lambda e: (e.submit.get("utc", ""), e.array_index or 0, e.job_key))
            self._by_task = idx
        return self._by_task

    def entries_for_task(self, task_id: str, run_id: str | None = None) -> list[JobEntry]:
        """Ledger jobs of a task. task ids are unique inside a run only (a changed recipe starts a new run whose slot 0 may reuse a
        seed), so `run_id` restricts the answer to one run; submit() deliberately does NOT pass it (same id => same Slurm job name)."""
        es = self._index().get(task_id, [])
        if run_id is None:
            return es
        return [e for e in es if (e.task or {}).get("run_id") in (None, run_id)]

    def attempts_for_task(self, task_id: str, run_id: str | None = None) -> list[dict]:
        """Ended attempts of a task across all its jobs, oldest first."""
        out = [a for e in self.entries_for_task(task_id, run_id) for a in e.attempts if a.get("classification")]
        return sorted(out, key=lambda a: (a.get("end_epoch") or 0, a.get("attempt_key") or ""))

    def last_submit_epoch(self, task_id: str, run_id: str | None = None) -> float | None:
        """Time of the latest recorded sbatch that carried this task (None = never submitted)."""
        ts = [iso_to_epoch(e.submit.get("utc")) for e in self.entries_for_task(task_id, run_id)]
        ts = [t for t in ts if t is not None]
        return max(ts) if ts else None

    def unresolved_intents(self) -> list[dict]:
        return [i for i in self.intents.values() if not i.get("resolved")]

    def task_has_open_intent(self, task_id: str) -> bool:
        if self._intent_tasks is None:
            self._intent_tasks = {t.get("id") for i in self.intents.values() if not i.get("resolved") for t in i.get("tasks", [])}
        return task_id in self._intent_tasks


def build_table(events: Iterable[Mapping[str, Any]]) -> JobTable:
    tab = JobTable()
    for ev in events:
        kind = ev.get("event")
        if kind == "intent":
            tab.intents[ev["submit_key"]] = {**ev, "resolved": False}
        elif kind == "submit":
            sk = ev.get("submit_key")
            if sk in tab.intents:
                tab.intents[sk]["resolved"] = True
            tab.submits.append(dict(ev))
            tasks = ev.get("tasks") or []
            if ev.get("array"):
                for t in tasks:
                    key = f"{ev['job_id']}_{t['i']}"
                    tab.entries[key] = JobEntry(key, str(ev["job_id"]), int(t["i"]), dict(ev), dict(t))
            else:
                t = tasks[0] if tasks else None
                tab.entries[str(ev["job_id"])] = JobEntry(str(ev["job_id"]), str(ev["job_id"]), None, dict(ev), dict(t) if t else None)
        elif kind in ("submit_failed", "intent_void"):
            sk = ev.get("submit_key")
            if sk in tab.intents:
                tab.intents[sk]["resolved"] = True
        elif kind == "attempt_end":
            e = tab.entries.get(ev.get("job_key", ""))
            if e is None:
                continue
            if not any(a.get("attempt_key") == ev.get("attempt_key") for a in e.attempts):
                e.attempts.append(dict(ev))
            if ev.get("job_done"):
                e.done = True
        elif kind == "retry":
            t = iso_to_epoch(ev.get("utc"))
            if ev.get("task_id") and t:
                tab.retries_authorised[ev["task_id"]] = t
    return tab


def load_table() -> JobTable:
    return build_table(read_events())


def submits_in_window(table: JobTable, now: float, window_s: float = 3600.0) -> list[float]:
    """Epoch times of this ledger's sbatch submissions (arrays count once) in the trailing window."""
    out = []
    for ev in table.submits:
        t = iso_to_epoch(ev.get("utc"))
        if t is not None and now - window_s <= t <= now + 5 and not ev.get("adopted"):
            out.append(t)
    return sorted(out)


def check_submit_budget(table: JobTable, now: float, cfg: Mapping, planned: int = 1) -> float:
    """Seconds to wait before `planned` more sbatch calls fit under the configured safety margin of the cluster's hourly rate
    limit (0.0 = go). Counts only this ledger's submissions: other projects of the same user share the real limit, so the
    margin is deliberately below the cluster value, and a rejection by the cluster itself is handled as `throttled` too."""
    limit = int(cfg["scheduler"]["jobs_per_user_per_hour_safety"])
    recent = submits_in_window(table, now)
    if len(recent) + planned <= limit:
        return 0.0
    need_drop = len(recent) + planned - limit
    return max(1.0, recent[min(need_drop, len(recent)) - 1] + 3600.0 - now)


# ======================================================================================================== submission


@dataclasses.dataclass
class SubmitResult:
    job_id: str | None
    submit_key: str
    job_name: str
    args: list[str]
    task_ids: list[str]
    skipped: dict[str, str]                 # task_id -> reason it was left out
    array: str | None = None
    dry_run: bool = False
    test_only_start: str | None = None
    queue: "QueueView | None" = None        # the queue view the decision was made on, updated with the job that was just submitted


def _task_ref(t: Mapping[str, Any]) -> dict:
    if "task_id" not in t or "task_dir" not in t:
        raise SlurmError("each task needs task_id and task_dir")
    td = Path(t["task_dir"])
    try:
        rel = str(td.resolve().relative_to(paths.ROOT.resolve()))
    except ValueError:
        rel = str(td)
    return {"id": t["task_id"], "dir": rel, **{k: t[k] for k in ("run_id", "recipe_id", "stage", "family", "backend", "attempt", "role") if k in t}}


def wrapper_script(res: Resources) -> Path:
    return paths.SLURM / ("gpu_task.sbatch" if res.kind == "gpu" else "cpu_task.sbatch")


def submit(res: Resources, *, tasks: Sequence[Mapping[str, Any]] = (), script: str | os.PathLike | None = None, job_name: str | None = None,
           env: Mapping[str, str] | None = None, as_array: bool | None = None, array_concurrency: int | None = None,
           dependency: str | None = None, retry_of: str | None = None, dry_run: bool = False, test_only: bool = False,
           enforce_budget: bool = True, now: float | None = None, extra_event: Mapping[str, Any] | None = None,
           guard_queue: bool = True, cooldown_s: float | None = None, cfg: Mapping | None = None) -> SubmitResult:
    """Submit one job (or one array of tasks) and record it in ledger/jobs.jsonl.

    tasks: dicts with task_id, task_dir (+ optional run_id, recipe_id, stage, family, backend, attempt, role). One task = one job
    with TASK_DIR; several tasks (or as_array=True) = one array whose elements read their directory from a batch file.
    Duplicate protection (TNF autopilot post-mortem: 20 of 24 tasks were submitted twice). A task is left out of the submission
    ("skipped", with the reason) when ANY of these holds, checked in this order:
      1. the ledger has an open (unfinished) job or an unresolved submit intent for it (checked under the ledger lock, together with
         writing our own intent, so concurrent callers cannot both claim a task);
      2. a FRESH `squeue -u $USER` (taken here, immediately before the decision, never a cached snapshot) shows a job whose name is
         EXACTLY the task id (single-task jobs are named exactly task_id; no prefix, no substring matching), or shows a job id that
         the ledger attributes to the task (array elements, jobs the ledger already considers finished but the queue still lists);
      3. the task was submitted less than `cooldown_s` ago (default controller.resubmit_cooldown_s): a queue/accounting hiccup or a
         fast-failing job can never turn into a resubmission storm.
    If the queue cannot be read the call raises SubmitError(reason='queue_unknown') and submits nothing (fail closed).
    `guard_queue=False` exists for unit tests of the ledger layer only. sbatch is invoked with --parsable; the intent is written
    before the call and the submit record after it, so a crash in between is repaired by sync() (adopt-or-void). The returned
    SubmitResult.queue is the queue view updated with the job just submitted."""
    cfg = cfg or load_config()
    now = time.time() if now is None else now
    paths.LOGS.mkdir(parents=True, exist_ok=True)
    if script is None:
        script = wrapper_script(res)
    stamp = _dt.datetime.fromtimestamp(now, _dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    submit_key = f"{stamp}-{uuid.uuid4().hex[:8]}"
    comment = f"{cfg['sbatch']['comment_prefix']}{submit_key}"
    skipped: dict[str, str] = {}
    live: list[Mapping[str, Any]] = []
    refs: list[dict] = []
    job_env: dict[str, str] = {}
    args: list[str] = []
    arr_spec: str | None = None
    array = False

    cool = float(cfg["controller"]["resubmit_cooldown_s"] if cooldown_s is None else cooldown_s)

    def plan(table: JobTable, qv: QueueView | None = None) -> None:
        """Fills the closure state from a table (+ the fresh queue view); called under the ledger lock for real submissions."""
        nonlocal live, refs, job_name, array, arr_spec, args, job_env
        skipped.clear()
        live = []
        for t in tasks:
            tid = t["task_id"]
            open_jobs = [e for e in table.entries_for_task(tid) if not e.done]
            queue_hit = _queue_hit(qv, tid, table) if qv is not None else None
            last = table.last_submit_epoch(tid)
            if open_jobs:
                skipped[tid] = f"open job {open_jobs[-1].job_key}"
            elif table.task_has_open_intent(tid):
                skipped[tid] = "unresolved earlier submit intent"
            elif queue_hit:
                skipped[tid] = queue_hit
            elif last is not None and cool > 0 and now - last < cool:
                skipped[tid] = f"cool-down: last submission {now - last:.0f} s ago < {cool:.0f} s"
            else:
                live.append(t)
        array = bool(as_array) if as_array is not None else len(live) > 1
        if len(live) > 1 and not array:
            raise SlurmError("several tasks need as_array=True")
        if array and len(live) > cfg["scheduler"]["max_array_size"] - 1:
            raise SlurmError(f"array of {len(live)} exceeds MaxArraySize {cfg['scheduler']['max_array_size']}")
        if job_name is None:
            if live and not array:
                job_name = task_job_name(live[0]["task_id"], cfg)
            elif live:
                job_name = build_job_name(f"{live[0].get('recipe_id', 'batch')}_b{submit_key[-8:]}", cfg)
            else:
                job_name = build_job_name(f"{res.job_class}_{submit_key[-8:]}", cfg)
        refs = [_task_ref(t) for t in live]
        arr_spec = None
        if array:
            arr_spec = f"0-{len(live) - 1}" + (f"%{int(array_concurrency)}" if array_concurrency else "")
            for i, r in enumerate(refs):
                r["i"] = i
        args = sbatch_args(res, job_name=job_name, script=script, comment=comment, array=arr_spec, dependency=dependency,
                           test_only=test_only, cfg=cfg)
        job_env = {"GLP1R_JOB_CLASS": res.job_class, "GLP1R_OPTION": res.option, "GLP1R_SUBMIT_KEY": submit_key,
                   "GLP1R_HEALTHY_GPUS_NEEDED": str(res.healthy_gpus_needed), "GLP1R_REQUEUE_ON_TERM": "1" if res.requeue else "0"}
        if array:
            job_env["TASK_DIRS_FILE"] = str(batch_file(submit_key))
        elif refs:
            d0 = Path(refs[0]["dir"])
            job_env["TASK_DIR"] = str(d0 if d0.is_absolute() else paths.ROOT / d0)
        job_env.update({k: str(v) for k, v in (env or {}).items()})

    def abs_dir(r: Mapping[str, Any]) -> str:
        d = Path(r["dir"])
        return str(d if d.is_absolute() else paths.ROOT / d)

    if dry_run or test_only:
        plan(load_table())
        if tasks and not live:
            return SubmitResult(None, "", job_name or "", [], [], skipped, dry_run=True)
        if dry_run:
            return SubmitResult(None, submit_key, job_name or "", args, [t["task_id"] for t in live], dict(skipped), arr_spec, dry_run=True)
        cp = run_slurm(args, query=False, env_extra=job_env, cfg=cfg)
        m = re.search(r"to start at (\S+)", cp.stderr + cp.stdout)
        if not cp.ok:
            raise SubmitError(f"sbatch --test-only failed: {(cp.error or cp.stderr).strip()[:400]}", reason=classify_submit_error(cp.stderr),
                              returncode=cp.rc)
        return SubmitResult(None, submit_key, job_name or "", args, [t["task_id"] for t in live], dict(skipped), arr_spec, dry_run=True,
                            test_only_start=m.group(1) if m else None)
    qv: QueueView | None = None
    if tasks and guard_queue:
        qv = refresh_queue(cfg)                          # immediately before the decision; an unreadable queue is never an empty queue
        if not qv.ok:
            raise SubmitError(f"queue refresh failed, nothing submitted (fail closed): {qv.error}", reason="queue_unknown")
    with ledger_lock(cfg):
        table = load_table()
        plan(table, qv)
        if tasks and not live:
            return SubmitResult(None, "", job_name or "", [], [], dict(skipped), queue=qv)
        if enforce_budget:
            wait = check_submit_budget(table, now, cfg)
            if wait > 0:
                raise SubmitThrottled(f"submission budget ({cfg['scheduler']['jobs_per_user_per_hour_safety']}/h) exhausted", wait)
        if array:
            bf = batch_file(submit_key)
            bf.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(bf, "".join(f"{r['i']}\t{abs_dir(r)}\n" for r in refs))
        intent = {"utc": utc_now_iso(), "event": "intent", "submit_key": submit_key, "job_name": job_name, "job_class": res.job_class,
                  "option": res.option, "tasks": refs, "array": arr_spec, "retry_of": retry_of, "resources": res.to_dict()}
        append_jsonl(jobs_jsonl(), intent)
    cp = run_slurm(args, query=False, env_extra=job_env, timeout=120, cfg=cfg)
    if not cp.ok:
        reason = classify_submit_error(cp.stderr + (cp.error or ""))
        append_event({"event": "submit_failed", "submit_key": submit_key, "returncode": cp.rc, "reason": reason,
                      "stderr": (cp.error or cp.stderr).strip()[:800]})
        msg = f"sbatch failed ({reason}): {(cp.error or cp.stderr).strip()[:400]}"
        if reason == "throttled":
            raise SubmitThrottled(msg, float(cfg["controller"]["submit_failure_backoff_s"]))
        raise SubmitError(msg, reason=reason, returncode=cp.rc)
    out_lines = cp.stdout.strip().splitlines()
    m = re.match(r"^(\d+)(?:;(\S+))?\s*$", out_lines[-1] if out_lines else "")
    if not m:
        # a job may exist although we cannot read its id: leave the intent unresolved so sync() adopts it by name/comment
        raise SubmitError(f"sbatch returned unparsable output {cp.stdout!r}; intent {submit_key} left for adoption", reason="unparsable")
    job_id = m.group(1)
    ev = {"event": "submit", "submit_key": submit_key, "job_id": job_id, "job_name": job_name, "job_class": res.job_class,
          "option": res.option, "resources": res.to_dict(), "partitions": list(res.partitions), "array": arr_spec, "tasks": refs,
          "script": str(script), "sbatch_args": args, "env_keys": sorted(job_env), "retry_of": retry_of, "adopted": False,
          **(dict(extra_event) if extra_event else {})}
    append_event(ev)
    if qv is not None:
        qv.add_submitted(job_id, job_name or "", comment)                    # update the view right after the sbatch
    return SubmitResult(job_id, submit_key, job_name or "", args, [t["task_id"] for t in live], dict(skipped), arr_spec, queue=qv)


def classify_submit_error(text: str) -> str:
    t = (text or "").lower()
    if "rate limit" in t or "throttle" in t:
        return "throttled"
    if "qos" in t or "violates accounting" in t:
        return "qos_limit"
    if "invalid account" in t or "invalid partition" in t or "invalid qos" in t:
        return "invalid_request"
    if "node configuration is not available" in t or "invalid generic resource" in t or "gres" in t:
        return "infeasible_request"
    return "error"


START_CACHE_TTL_S = 300.0
_START_CACHE: dict[tuple, tuple[float, float | None]] = {}      # resource signature -> (monotonic time of the probe, seconds until start at that time)


def estimate_start(res: Resources, *, cfg: Mapping | None = None, ttl_s: float | None = None) -> float | None:
    """Seconds until the scheduler expects to start this request (from `sbatch --test-only`; nothing is submitted).
    Used only for placement='earliest_start'. None if unparsable / refused.
    Every probe is an sbatch call that the cluster's submit throttle (ycrc_throttle job-submit plugin, jobs_per_user_per_hour=200) counts like a real
    submission, so results are cached per resource signature for `ttl_s` (default START_CACHE_TTL_S; 0 disables) and the cached estimate is aged."""
    ttl = START_CACHE_TTL_S if ttl_s is None else float(ttl_s)
    key = (res.option, tuple(res.partitions), res.gpu_type, res.gpus, res.cpus, res.mem_mb, res.time_s, res.constraint, tuple(res.exclude_nodes))
    hit = _START_CACHE.get(key)
    mono = time.monotonic()
    if hit is not None and ttl > 0 and mono - hit[0] < ttl:
        return None if hit[1] is None else max(0.0, hit[1] - (mono - hit[0]))
    cfg = cfg or load_config()
    name = "g1r_probe"
    args = sbatch_args(res, job_name=name, script=wrapper_script(res), test_only=True, cfg=cfg)
    cp = run_slurm(args, query=False, cfg=cfg)
    m = re.search(r"to start at (\S+)", cp.stderr + cp.stdout)
    est: float | None = None
    if m:
        try:
            # printed in the scheduler's local time (no zone): compare against the same clock
            t = _dt.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").timestamp()
            est = max(0.0, t - time.time())
        except ValueError:
            est = None
    _START_CACHE[key] = (mono, est)
    return est


# ======================================================================================================== squeue / sacct parsing


def _chunks(seq: Sequence[str], n: int) -> Iterable[list[str]]:
    for i in range(0, len(seq), n):
        yield list(seq[i:i + n])


_JOBID_RE = re.compile(r"^(?P<job>\d+)(?:_(?P<idx>\d+|\[[^\]]*\]))?(?:\.(?P<step>[^\s]+))?$")


def parse_jobid(text: str) -> dict | None:
    m = _JOBID_RE.match((text or "").strip())
    if not m:
        return None
    idx = m.group("idx")
    collapsed = bool(idx and idx.startswith("["))
    return {"job": m.group("job"), "index": None if (idx is None or collapsed) else int(idx), "collapsed": collapsed,
            "step": m.group("step"), "key": m.group("job") if idx is None else f"{m.group('job')}_{idx}"}


def parse_squeue(text: str) -> list[dict]:
    rows = []
    for ln in text.splitlines():
        f = ln.rstrip("\n").split("|")
        if len(f) < 9:
            continue
        jid = parse_jobid(f[0])
        if jid is None or jid["step"]:
            continue
        rows.append({"job_key": jid["key"], "job_id": jid["job"], "array_index": jid["index"], "collapsed": jid["collapsed"],
                     "state": f[1].strip().upper(), "partition": f[2].strip(), "reason": f[3].strip(), "node": f[4].strip() or None,
                     "name": f[5], "start": _epoch(f[6]), "submit": _epoch(f[7]), "comment": None if f[8] in ("(null)", "") else f[8]})
    return rows


@dataclasses.dataclass
class QueueView:
    """A FRESH view of this user's active jobs (squeue, every state that is still in the queue incl. held / requeue-held).

    TNF autopilot post-mortem: 20 of 24 tasks were submitted twice because the decision used a stale snapshot and a substring match on
    the job name. Rules enforced here: names are compared for EXACT equality only; the view is taken immediately before each
    submission (submit() calls refresh_queue itself) and updated by add_submitted() after each sbatch; an unreadable queue is a
    failure (`ok` False), never an empty queue."""
    ok: bool
    rows: list[dict]
    fetched_epoch: float
    error: str | None = None

    def rows_named(self, name: str) -> list[dict]:
        return [r for r in self.rows if r["name"] == name]                 # exact equality, never `in`

    def has_name(self, name: str) -> bool:
        return bool(self.rows_named(name))

    def names(self) -> set[str]:
        return {r["name"] for r in self.rows}

    def job_ids(self) -> set[str]:
        return {r["job_id"] for r in self.rows}

    def add_submitted(self, job_id: str, name: str, comment: str | None = None, state: str = "PENDING") -> None:
        self.rows.append({"job_key": str(job_id), "job_id": str(job_id), "array_index": None, "collapsed": False, "state": state, "partition": "",
                          "reason": "", "node": None, "name": name, "start": None, "submit": int(time.time()), "comment": comment})


def refresh_queue(cfg: Mapping | None = None, *, user: str | None = None) -> QueueView:
    """Run `squeue -u <user>` NOW. Arrays are expanded (-r) so that pending elements are visible too."""
    cfg = cfg or load_config()
    t = time.time()
    cp = run_slurm(["squeue", "-h", "-r", "-u", user or _current_user(), "-o", SQUEUE_FORMAT], query=True, cfg=cfg)
    if not cp.ok:
        return QueueView(False, [], t, (cp.error or cp.stderr or f"squeue rc={cp.rc}").strip()[:300])
    return QueueView(True, parse_squeue(cp.stdout), t)


def parse_state(text: str) -> tuple[str, int | None]:
    """'CANCELLED by 1234' -> ('CANCELLED', 1234); 'FAILED' -> ('FAILED', None)."""
    t = (text or "").strip().upper()
    m = re.match(r"^([A-Z_]+)(?:\s+BY\s+(\d+))?", t)
    if not m:
        return t, None
    return m.group(1), int(m.group(2)) if m.group(2) else None


def parse_sacct(text: str) -> list[dict]:
    """Parse `sacct -P -n -D --format=SACCT_FIELDS` (SLURM_TIME_FORMAT=%s) into attempt rows with their steps' MaxRSS attached.
    Returns one dict per MAIN row (a requeued job yields several, distinguished by start)."""
    mains: list[dict] = []
    steps: dict[str, list[dict]] = {}
    for ln in text.splitlines():
        f = ln.rstrip("\n").split("|")
        if len(f) < len(SACCT_FIELDS):
            continue
        d = dict(zip(SACCT_FIELDS, f))
        jid = parse_jobid(d["JobID"])
        if jid is None:
            continue
        if jid["step"]:
            steps.setdefault(jid["key"], []).append(d)
            continue
        state, by = parse_state(d["State"])
        ec = d["ExitCode"].split(":")
        alloc = parse_tres(d["AllocTRES"])
        gtype, gn = parse_gpu_alloc(alloc)
        cpus = _int_or_none(d["AllocCPUS"])
        mains.append({
            "job_key": jid["key"], "job_id": jid["job"], "array_index": jid["index"], "collapsed": jid["collapsed"],
            "name": d["JobName"], "partition": d["Partition"], "account": d["Account"], "qos": d["QOS"], "state": state,
            "cancelled_by": by, "exit_code": _int_or_none(ec[0]) if ec else None, "signal": _int_or_none(ec[1]) if len(ec) > 1 else None,
            "elapsed_s": _int_or_none(d["ElapsedRaw"]), "timelimit_s": parse_elapsed(d["Timelimit"]), "alloc_cpus": cpus,
            "req_mem": d["ReqMem"], "req_tres": parse_tres(d["ReqTRES"]), "alloc_tres": alloc, "alloc_gpu_type": gtype,
            "alloc_n_gpu": gn, "node": d["NodeList"].strip() or None, "start": _epoch(d["Start"]), "end": _epoch(d["End"]),
            "submit": _epoch(d["Submit"]), "restarts": _int_or_none(d["Restarts"]), "reason": d["Reason"].strip() or None,
            "comment": d["Comment"].strip() or None, "max_rss_mb": None,
        })
    for m in mains:
        rss = [parse_maxrss_mb(s["MaxRSS"]) for s in steps.get(m["job_key"], [])]
        rss = [x for x in rss if x is not None]
        m["max_rss_mb"] = max(rss) if rss else None
        mem = m["alloc_tres"].get("mem")
        m["alloc_mem_mb"] = parse_mem_mb(mem) if mem else None
        if m["start"] is None and m["state"] in TERMINAL_STATES:
            m["alloc_n_gpu"] = 0                                         # never started (cancelled while pending): no resources consumed
        elif not any(k.startswith("gres/gpu") for k in m["alloc_tres"]):
            m["alloc_n_gpu"] = 0 if m["alloc_tres"] else None            # a started CPU job has a TRES string without GPUs
    return mains


# ======================================================================================================== classification / retry


@dataclasses.dataclass
class Classification:
    klass: str
    detail: str = ""
    oom_kind: str | None = None


def classify_attempt(*, state: str, exit_code: int | None, signal: int | None = None, partition_preemptible: bool = False,
                     cancelled_by: int | None = None, hint: Mapping[str, Any] | None = None, my_uid: int | None = None,
                     cfg: Mapping | None = None) -> Classification:
    """Map a terminal Slurm record (+ the wrapper's own FAILED.json hint) to a failure class.

    Order: Slurm-level kills (timeout, oom, node failure, preemption) are authoritative; then wrapper exit codes; then the
    wrapper's hint; everything else with a non-zero exit is an execution_error. Heuristics are labelled in `detail`."""
    cfg = cfg or load_config()
    codes = cfg["sbatch"]["exit_codes"]
    my_uid = os.getuid() if my_uid is None else my_uid
    hint = hint or {}
    hint_class = hint.get("fail_class")
    oom_kind = hint.get("oom_kind")
    st = (state or "").upper()
    if st == "COMPLETED":
        if exit_code in (0, None):
            return Classification("success", "state COMPLETED, exit 0")
        st = "FAILED"
    if st in ("TIMEOUT", "DEADLINE"):
        return Classification("timeout", f"Slurm state {st}")
    if st == "OUT_OF_MEMORY":
        return Classification("oom", "Slurm state OUT_OF_MEMORY (host memory, cgroup kill)", oom_kind="host")
    if st in ("NODE_FAIL", "BOOT_FAIL"):
        return Classification("node_fail", f"Slurm state {st}")
    if st == "PREEMPTED":
        return Classification("preempted", "Slurm state PREEMPTED")
    if st == "REQUEUED":
        return Classification("preempted", "attempt ended by requeue")
    if st == "REVOKED":
        return Classification("node_fail", "Slurm state REVOKED")
    if st == "CANCELLED":
        if hint_class == "timeout":
            return Classification("timeout", "cancelled after the wrapper's graceful time-limit stop")
        if cancelled_by == 0:
            return Classification("node_fail", "cancelled by uid 0 (administrator / scheduler action; heuristic)")
        if partition_preemptible and hint_class == "preempted":
            return Classification("preempted", "SIGTERM on a preemptible partition (wrapper hint)")
        return Classification("cancelled", f"cancelled by uid {cancelled_by if cancelled_by is not None else 'unknown'}")
    if st == "FAILED":
        if exit_code == codes["bad_gpu"] or hint_class == "bad_gpu":
            return Classification("bad_gpu", f"exit {exit_code}: no healthy CUDA device after the GPU guard")
        if exit_code == codes["time_limit_stop"] or hint_class == "timeout":
            return Classification("timeout", f"exit {exit_code}: wrapper stopped the task on the time-limit warning")
        if exit_code == codes["task_locked"] or hint_class == "duplicate_skipped":
            return Classification("duplicate_skipped", "another live job owns the task directory; nothing was run")
        if exit_code == codes["input_error"] or hint_class == "input_error":
            return Classification("input_error", f"exit {exit_code}: bad or changed inputs")
        if hint_class in FAILURE_CLASSES:
            return Classification(hint_class, "wrapper/task hint", oom_kind=oom_kind if hint_class == "oom" else None)
        if exit_code == 137 or signal == 9:
            return Classification("oom", "exit 137 / SIGKILL without a Slurm OOM state (heuristic)", oom_kind=oom_kind or "host")
        if exit_code == codes["sigterm"] or signal == 15:
            return Classification("preempted" if partition_preemptible else "cancelled", "SIGTERM")
        return Classification("execution_error", f"exit {exit_code}:{signal}")
    return Classification("execution_error", f"unrecognised terminal state {st!r}")


@dataclasses.dataclass
class RetryDecision:
    action: str                    # retry | diagnose | none
    klass: str
    reason: str
    overrides: dict = dataclasses.field(default_factory=dict)       # resource overrides for the next attempt
    not_before: float | None = None                                 # epoch: do not resubmit earlier


def decide_retry(attempts: Sequence[Mapping[str, Any]], res: Resources, overrides: Mapping[str, Any] | None, *, cfg: Mapping | None = None,
                 authorised_after: float | None = None) -> RetryDecision:
    """Retry policy for the task's latest failed attempt (pure function of its history).

    attempts: ended attempts of THIS TASK in order (dicts with classification, oom_kind, node, end_epoch). Attempts that ended
    before `authorised_after` (a `glp1r campaign retry` event) are forgotten. input_error / execution_error are never retried
    blindly; bad_gpu / preempted / node_fail / lost retry the same task; timeout extends the wall; oom adds host memory (or
    escalates to a larger GPU for a CUDA out-of-memory)."""
    cfg = cfg or load_config()
    ov = dict(overrides or {})
    hist = [a for a in attempts if a.get("classification") not in ("success", "duplicate_skipped", None)
            and (authorised_after is None or (a.get("end_epoch") or 0) > authorised_after)]
    if not hist:
        return RetryDecision("none", "success", "no failed attempt in scope")
    last = hist[-1]
    klass = last["classification"]
    pol = cfg["retry_policy"].get(klass)
    if pol is None:
        return RetryDecision("diagnose", klass, f"no retry policy for class {klass}")
    n_same = sum(1 for a in hist if a["classification"] == klass)
    action = pol["action"]
    if action == "none":
        return RetryDecision("none", klass, f"policy {klass}: no automatic retry")
    if action == "diagnose":
        return RetryDecision("diagnose", klass, f"{klass}: marked for diagnosis, never retried blindly ({last.get('detail', '')})")
    if n_same >= int(pol["max_attempts"]):
        return RetryDecision("diagnose", klass, f"{klass}: {n_same} attempts reached the policy maximum {pol['max_attempts']}")
    end = last.get("end_epoch") or time.time()
    not_before = end + float(pol.get("backoff_s", 0))
    new: dict[str, Any] = {}
    if pol.get("exclude_node") and last.get("node"):
        node = str(last["node"]).split(",")[0]
        ex = list(dict.fromkeys(list(ov.get("exclude_nodes", [])) + [node]))
        new["exclude_nodes"] = ex
    if action == "retry_same":
        return RetryDecision("retry", klass, f"{klass}: retry the same task (attempt {n_same + 1}/{pol['max_attempts']})", new, not_before)
    if action == "retry_longer_wall":
        cap = min(parse_time(cfg["partitions"][p]["max_wall"]) for p in res.partitions)
        cur = int(ov.get("time_s") or res.time_s)
        if cur >= cap:
            return RetryDecision("diagnose", klass, f"timeout at the maximum wall {format_time(cap)} of {','.join(res.partitions)}: "
                                 "split the task (smaller designs_per_task) or change the route")
        new["time_s"] = min(cap, int(math.ceil(cur * float(pol["wall_factor"]) / 60.0) * 60))
        return RetryDecision("retry", klass, f"timeout: wall {format_time(cur)} -> {format_time(new['time_s'])}", new, not_before)
    if action == "retry_more_memory":
        if last.get("oom_kind") == "gpu":
            sub = pol.get("gpu_oom_action", "diagnose")
            if sub == "retry_escalate_gpu":
                cur_mem = option_gpu_mem(res, cfg) or 0
                new["min_gpu_mem_gib"] = max(cur_mem + 1, float(ov.get("min_gpu_mem_gib", 0)))
                new["escalate_from_option"] = res.option_index
                return RetryDecision("retry", klass, f"CUDA out of memory on {res.gpu_type} ({cur_mem} GiB): escalate to a larger GPU option", new,
                                     not_before)
            return RetryDecision("diagnose", klass, "CUDA out of memory: needs a larger GPU or a smaller task")
        cur = int(ov.get("mem_mb") or res.mem_mb)
        new["mem_mb"] = int(math.ceil(cur * float(pol["mem_factor"]) / 1024.0) * 1024)
        probe = dataclasses.replace(res, mem_mb=new["mem_mb"])
        bad = [p for p in validate_resources(probe, cfg) if "memory" in p or "no node type" in p]
        if bad:
            return RetryDecision("diagnose", klass, f"host out of memory at {format_mem(cur)}; more memory is not available ({bad[0]})")
        return RetryDecision("retry", klass, f"oom: memory {format_mem(cur)} -> {format_mem(new['mem_mb'])}", new, not_before)
    return RetryDecision("diagnose", klass, f"unknown retry action {action!r}")


# ======================================================================================================== sync


@dataclasses.dataclass
class SyncResult:
    ok: bool
    errors: list[str]
    n_open_before: int
    n_open_after: int
    new_attempts: int
    snapshot: dict[str, dict]
    table: JobTable


def _read_task_hints(task_dir: Path) -> tuple[dict, dict]:
    """(FAILED.json hint, metrics) from a task directory; both best effort and never fabricated."""
    hint: dict = {}
    metrics: dict = {"n_candidates_completed": None, "gpu_peak_mem_mib": None, "gpu_mean_util_pct": None, "result_summary": None}
    try:
        f = task_dir / "FAILED.json"
        if f.exists():
            rec = read_json(f)
            hint = {k: rec.get(k) for k in ("fail_class", "oom_kind", "reason", "exit_code") if rec.get(k) is not None}
    except Exception:
        pass
    try:
        rs = task_dir / RESULT_SUMMARY_FILE
        if rs.exists():
            data = read_json(rs)
            metrics["result_summary"] = data if isinstance(data, dict) else None
            if isinstance(data, dict) and isinstance(data.get("n_candidates_completed"), int):
                metrics["n_candidates_completed"] = data["n_candidates_completed"]
    except Exception:
        pass
    try:
        rf = task_dir / RESOURCE_FILE
        if rf.exists():
            att = (read_json(rf).get("attempts") or [])
            if att:
                last = att[-1]
                metrics["gpu_peak_mem_mib"] = last.get("gpu_peak_mem_mib")
                metrics["gpu_mean_util_pct"] = last.get("gpu_mean_util_pct")
    except Exception:
        pass
    return hint, metrics


def _entry_task_dir(e: JobEntry) -> Path | None:
    if not e.task or not e.task.get("dir"):
        return None
    p = Path(e.task["dir"])
    return p if p.is_absolute() else paths.ROOT / p


def sync(*, now: float | None = None, cfg: Mapping | None = None, write_tables: bool = True) -> SyncResult:
    """Query squeue + sacct for every unfinished ledger job, append `attempt_end` events for newly ended attempts, resolve
    unresolved submit intents (adopt or void), and rewrite ledger/jobs.tsv, ledger/jobs_state.json and
    reports/resource_accounting.tsv. Query failures are reported and leave the affected jobs OPEN (unknown is never done).

    The scheduler queries run WITHOUT the ledger lock (they can take tens of seconds); the new events are appended under a
    short lock after re-reading the ledger, so a concurrent submit() is never blocked for long and no event is written twice."""
    cfg = cfg or load_config()
    now = time.time() if now is None else now
    errors: list[str] = []
    chunk = int(cfg["controller"]["sacct_chunk"])
    table = load_table()
    n_open_before = len(table.open_entries())
    open_entries = table.open_entries()
    ids = sorted({e.job_id for e in open_entries}, key=int)
    queue_ok = True
    in_queue: dict[str, dict] = {}
    collapsed_jobs: set[str] = set()
    for part in _chunks(ids, chunk):
        cp = run_slurm(["squeue", "-h", "-r", "-j", ",".join(part), "-o", SQUEUE_FORMAT], query=True, cfg=cfg)
        if cp.ok or (cp.rc == 1 and "Invalid job id" in cp.stderr):      # "none of these ids is in the queue" is an answer, not a failure
            for r in parse_squeue(cp.stdout):
                if r["collapsed"]:
                    collapsed_jobs.add(r["job_id"])
                else:
                    in_queue[r["job_key"]] = r
        else:
            queue_ok = False
            errors.append(f"squeue: {(cp.error or cp.stderr).strip()[:200]}")
    acct: dict[str, list[dict]] = {}
    acct_ok = True
    for part in _chunks(ids, chunk):
        cp = run_slurm(["sacct", "-P", "-n", "-D", "-j", ",".join(part), "--format=" + ",".join(SACCT_FIELDS)], query=True, cfg=cfg)
        if cp.ok:
            for r in parse_sacct(cp.stdout):
                acct.setdefault(r["job_key"], []).append(r)
        else:
            acct_ok = False
            errors.append(f"sacct: {(cp.error or cp.stderr).strip()[:200]}")
    snapshot: dict[str, dict] = {}
    events: list[dict] = []
    preempt = {p for p, v in cfg["partitions"].items() if v.get("preemptible")}
    lost_after = float(cfg["controller"]["lost_after_s"])
    for e in open_entries:
        q = in_queue.get(e.job_key)
        pending_collapsed = e.array_index is not None and q is None and e.job_id in collapsed_jobs
        active = q is not None or pending_collapsed
        rows = sorted((r for r in acct.get(e.job_key, []) if not r["collapsed"]), key=lambda r: (r["start"] is None, r["start"] or 0, r["end"] or 0))
        known = {a.get("attempt_key") for a in e.attempts}
        job_closed = False
        for idx, r in enumerate(rows):
            if r["state"] not in TERMINAL_STATES:
                continue
            is_last = idx == len(rows) - 1
            akey = f"{e.job_key}@{r['start']}-{r['end']}" if r["start"] is not None else f"{e.job_key}@never_started"
            job_done = bool(is_last and not active and (queue_ok or r["state"] not in MAYBE_REQUEUED_STATES))
            if akey in known:
                if job_done and not job_closed:
                    events.append({"event": "attempt_end", "job_key": e.job_key, "job_id": e.job_id, "attempt_key": akey, "job_done": True})
                    job_closed = True
                continue
            tdir = _entry_task_dir(e)
            hint, metrics = _read_task_hints(tdir) if tdir else ({}, {})
            cls = classify_attempt(state=r["state"], exit_code=r["exit_code"], signal=r["signal"], partition_preemptible=r["partition"] in preempt,
                                   cancelled_by=r["cancelled_by"], hint=hint, cfg=cfg)
            ev = {"event": "attempt_end", "job_key": e.job_key, "job_id": e.job_id, "array_index": e.array_index, "task_id": e.task_id,
                  "attempt_key": akey, "job_done": job_done, "state": r["state"], "exit_code": r["exit_code"], "signal": r["signal"],
                  "classification": cls.klass, "detail": cls.detail, "oom_kind": cls.oom_kind or hint.get("oom_kind"),
                  "start_epoch": r["start"], "end_epoch": r["end"], "start": epoch_to_iso(r["start"]), "end": epoch_to_iso(r["end"]),
                  "elapsed_s": r["elapsed_s"], "timelimit_s": r["timelimit_s"], "alloc_gpu_type": r["alloc_gpu_type"],
                  "alloc_n_gpu": r["alloc_n_gpu"], "alloc_cpus": r["alloc_cpus"], "alloc_mem_mb": r["alloc_mem_mb"],
                  "gpu_hours": gpu_hours(r["elapsed_s"], r["alloc_n_gpu"]),
                  "cpu_hours": None if (r["elapsed_s"] is None or r["alloc_cpus"] is None) else round(r["elapsed_s"] * r["alloc_cpus"] / 3600.0, 6),
                  "max_rss_mb": r["max_rss_mb"], "node": r["node"], "partition": r["partition"], "qos": r["qos"], "restarts": r["restarts"],
                  "n_candidates_completed": metrics.get("n_candidates_completed"), "gpu_peak_mem_mib": metrics.get("gpu_peak_mem_mib"),
                  "gpu_mean_util_pct": metrics.get("gpu_mean_util_pct")}
            events.append(ev)
            job_closed = job_closed or job_done
        # lost: neither the queue nor accounting knows the job for a long time (and both queries worked)
        sub_t = iso_to_epoch(e.submit.get("utc")) or now
        if not job_closed and not active and not rows and queue_ok and acct_ok and not e.done and now - sub_t > lost_after:
            events.append({"event": "attempt_end", "job_key": e.job_key, "job_id": e.job_id, "array_index": e.array_index, "task_id": e.task_id,
                           "attempt_key": f"{e.job_key}@lost", "job_done": True, "state": "LOST", "exit_code": None, "signal": None,
                           "classification": "lost", "detail": "absent from squeue and sacct beyond controller.lost_after_s",
                           "end_epoch": now, "end": epoch_to_iso(now), "elapsed_s": None, "gpu_hours": None, "cpu_hours": None,
                           "max_rss_mb": None, "node": None, "partition": None})
            job_closed = True
        if job_closed:
            continue
        last = rows[-1] if rows else None
        if q is not None:
            running = q["state"] in ("RUNNING", "COMPLETING", "SUSPENDED")
            snapshot[e.job_key] = {"state": q["state"], "reason": q["reason"], "node": q["node"], "partition": q["partition"],
                                   "start": q["start"] if running else None, "source": "squeue"}
        elif pending_collapsed:
            snapshot[e.job_key] = {"state": "PENDING", "reason": "array element not yet expanded", "node": None, "partition": None,
                                   "start": None, "source": "squeue"}
        elif last is not None:
            snapshot[e.job_key] = {"state": last["state"], "reason": last["reason"], "node": last["node"], "partition": last["partition"],
                                   "start": last["start"], "source": "sacct"}
        else:
            snapshot[e.job_key] = {"state": "UNKNOWN", "reason": "no squeue/sacct record yet", "node": None, "partition": None, "start": None,
                                   "source": None}
    # unresolved submit intents: adopt a job that exists, or void after the grace period
    for it in table.unresolved_intents():
        age = now - (iso_to_epoch(it.get("utc")) or now)
        if age < float(cfg["controller"]["intent_adopt_after_s"]):
            continue
        found = _find_job_for_intent(it, cfg)
        if found == "error":
            errors.append(f"intent {it['submit_key']}: queue lookup failed; kept")
            continue
        if found:
            events.append({"event": "submit", "submit_key": it["submit_key"], "job_id": found, "job_name": it["job_name"],
                           "job_class": it.get("job_class"), "option": it.get("option"), "resources": it.get("resources"),
                           "partitions": (it.get("resources") or {}).get("partitions"), "array": it.get("array"), "tasks": it.get("tasks"),
                           "script": None, "sbatch_args": None, "env_keys": None, "retry_of": it.get("retry_of"), "adopted": True})
        elif age >= float(cfg["controller"]["intent_void_after_s"]):
            events.append({"event": "intent_void", "submit_key": it["submit_key"], "reason": "no job found for the intent"})
    new_attempts = 0
    if events:
        with ledger_lock(cfg, wait_s=60):
            fresh = load_table()
            for ev in events:
                kind = ev["event"]
                if kind == "attempt_end":
                    en = fresh.entries.get(ev["job_key"])
                    have = {a.get("attempt_key") for a in en.attempts} if en else set()
                    if en is None or (en.done and "classification" not in ev) or (ev["attempt_key"] in have and "classification" in ev):
                        continue
                    if "classification" in ev:
                        new_attempts += 1
                elif kind in ("submit", "intent_void"):
                    it = fresh.intents.get(ev["submit_key"])
                    if it is None or it.get("resolved"):
                        continue
                append_jsonl(jobs_jsonl(), {"utc": utc_now_iso(), **ev})
        table = load_table()
    snap_out = {k: {**v, "observed_utc": epoch_to_iso(now)} for k, v in snapshot.items() if k in table.entries and not table.entries[k].done}
    refresh_ok = queue_ok and acct_ok and not errors
    if write_tables:
        # Counts are committed only after a SUCCESSFUL refresh (TNF lesson): a failed squeue/sacct leaves the last good snapshot and tables
        # untouched (their `last_ok_utc` says how old they are) instead of overwriting them with UNKNOWN states.
        prev: dict = {}
        try:
            if jobs_state_json().exists():
                prev = read_json(jobs_state_json())
        except Exception:
            prev = {}
        if refresh_ok:
            atomic_write_json(jobs_state_json(), {"observed_utc": epoch_to_iso(now), "last_ok_utc": epoch_to_iso(now), "queue_ok": True, "acct_ok": True,
                                                  "jobs": snap_out})
            write_jobs_tsv(table, snap_out)
            write_accounting(table, snap_out, now=now, cfg=cfg)
        else:
            atomic_write_json(jobs_state_json(), {**prev, "observed_utc": epoch_to_iso(now), "queue_ok": queue_ok, "acct_ok": acct_ok,
                                                  "last_ok_utc": prev.get("last_ok_utc"), "jobs": prev.get("jobs", {})})
    return SyncResult(ok=refresh_ok, errors=errors, n_open_before=n_open_before, n_open_after=len(table.open_entries()),
                      new_attempts=new_attempts, snapshot=snap_out, table=table)


def _current_user() -> str:
    import getpass

    return os.environ.get("USER") or getpass.getuser()


def _find_job_for_intent(it: Mapping[str, Any], cfg: Mapping) -> str | None:
    """Search the user's queue and recent accounting for a job whose comment is glp1r:<submit_key> or whose name equals the
    intent's job name and was submitted after the intent. Returns the job id, None (not found) or 'error' (lookup failed)."""
    comment = f"{cfg['sbatch']['comment_prefix']}{it['submit_key']}"
    t_int = int(iso_to_epoch(it.get("utc")) or 0) - 5
    user = _current_user()
    cp = run_slurm(["squeue", "-h", "-r", "-u", user, "-o", SQUEUE_FORMAT], query=True, cfg=cfg)
    if not cp.ok:
        return "error"
    for r in parse_squeue(cp.stdout):
        if r["comment"] == comment or (r["name"] == it["job_name"] and (r["submit"] or 0) >= t_int):
            return r["job_id"]
    start = _dt.datetime.fromtimestamp(max(0, t_int), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    cp = run_slurm(["sacct", "-P", "-n", "-X", "-u", user, "-S", start, "--format=" + ",".join(SACCT_FIELDS)], query=True, cfg=cfg)
    if not cp.ok:
        return "error"
    for r in parse_sacct(cp.stdout):
        if r["comment"] == comment or (r["name"] == it["job_name"] and (r["submit"] or 0) >= t_int):
            return r["job_id"]
    return None


JOBS_TSV_COLUMNS = ["job_key", "job_id", "array_index", "task_id", "run_id", "recipe_id", "stage", "family", "backend", "job_class", "option",
                    "partitions_requested", "gres_requested", "cpus_requested", "mem_mb_requested", "time_s_requested", "job_name",
                    "submit_utc", "retry_of", "adopted", "state", "reason", "node", "partition_actual", "start_utc", "end_utc", "elapsed_s",
                    "exit_code", "classification", "n_attempts", "done"]


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(round(v, 6))
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v)
    return str(v)


def write_jobs_tsv(table: JobTable, snapshot: Mapping[str, Mapping]) -> Path:
    rows = []
    for e in sorted(table.entries.values(), key=lambda x: (x.submit.get("utc", ""), x.job_id, x.array_index or 0)):
        res = e.submit.get("resources") or {}
        last = e.last_attempt
        snap = snapshot.get(e.job_key)
        t = e.task or {}
        row = {"job_key": e.job_key, "job_id": e.job_id, "array_index": e.array_index, "task_id": t.get("id"), "run_id": t.get("run_id"),
               "recipe_id": t.get("recipe_id"), "stage": t.get("stage"), "family": t.get("family"), "backend": t.get("backend"),
               "job_class": e.submit.get("job_class"), "option": e.submit.get("option"), "partitions_requested": res.get("partitions"),
               "gres_requested": res.get("gres"), "cpus_requested": res.get("cpus"), "mem_mb_requested": res.get("mem_mb"),
               "time_s_requested": res.get("time_s"), "job_name": e.submit.get("job_name"), "submit_utc": e.submit.get("utc"),
               "retry_of": e.submit.get("retry_of"), "adopted": e.submit.get("adopted"),
               "state": (last["state"] if (e.done and last) else (snap or {}).get("state") or (last or {}).get("state")),
               "reason": (snap or {}).get("reason"), "node": (last or {}).get("node") or (snap or {}).get("node"),
               "partition_actual": (last or {}).get("partition") or (snap or {}).get("partition"),
               "start_utc": (last or {}).get("start") or epoch_to_iso((snap or {}).get("start")), "end_utc": (last or {}).get("end"),
               "elapsed_s": (last or {}).get("elapsed_s"), "exit_code": (last or {}).get("exit_code"),
               "classification": (last or {}).get("classification"), "n_attempts": len(e.attempts), "done": e.done}
        rows.append(row)
    return _write_tsv(jobs_tsv(), JOBS_TSV_COLUMNS, rows)


def _write_tsv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> Path:
    import io

    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(columns)
    for r in rows:
        w.writerow([_fmt(r.get(c)) for c in columns])
    atomic_write_text(path, buf.getvalue())
    return path


ACCOUNTING_COLUMNS = ["job_key", "job_id", "array_index", "task_id", "run_id", "recipe_id", "stage", "family", "backend", "job_class", "option",
                      "partition_requested", "partition_actual", "node", "gpu_type_requested", "n_gpu_requested", "gpu_mem_gib_nominal",
                      "gpu_type_allocated", "n_gpu_allocated", "cpus_requested", "mem_mb_requested", "time_s_requested", "start_utc", "end_utc",
                      "elapsed_s", "gpu_hours", "cpu_hours", "max_rss_mb", "gpu_peak_mem_mib", "gpu_mean_util_pct", "state", "exit_code",
                      "classification", "oom_kind", "n_candidates_completed", "final_attempt", "provisional"]


def accounting_rows(table: JobTable, snapshot: Mapping[str, Mapping], *, now: float | None = None, cfg: Mapping | None = None) -> list[dict]:
    """One row per ended attempt (every requeue / retry attempt counts: wasted time on bad GPUs is real consumption) plus one
    provisional row per currently running attempt. Unknown measurements are empty, never zero."""
    cfg = cfg or load_config()
    now = time.time() if now is None else now
    rows: list[dict] = []
    for e in table.entries.values():
        res = e.submit.get("resources") or {}
        t = e.task or {}
        gm = None
        if res.get("gpu_type"):
            try:
                gm = gpu_mem_gib(res["gpu_type"], res.get("constraint"), cfg)
            except Exception:
                gm = None
        base = {"job_key": e.job_key, "job_id": e.job_id, "array_index": e.array_index, "task_id": t.get("id"), "run_id": t.get("run_id"),
                "recipe_id": t.get("recipe_id"), "stage": t.get("stage"), "family": t.get("family"), "backend": t.get("backend"),
                "job_class": e.submit.get("job_class"), "option": e.submit.get("option"), "partition_requested": res.get("partitions"),
                "gpu_type_requested": res.get("gpu_type"), "n_gpu_requested": res.get("gpus"), "gpu_mem_gib_nominal": gm,
                "cpus_requested": res.get("cpus"), "mem_mb_requested": res.get("mem_mb"), "time_s_requested": res.get("time_s")}
        for i, a in enumerate(e.attempts):
            rows.append({**base, "partition_actual": a.get("partition"), "node": a.get("node"), "gpu_type_allocated": a.get("alloc_gpu_type"),
                         "n_gpu_allocated": a.get("alloc_n_gpu"), "start_utc": a.get("start"), "end_utc": a.get("end"),
                         "elapsed_s": a.get("elapsed_s"), "gpu_hours": a.get("gpu_hours"), "cpu_hours": a.get("cpu_hours"),
                         "max_rss_mb": a.get("max_rss_mb"), "gpu_peak_mem_mib": a.get("gpu_peak_mem_mib"),
                         "gpu_mean_util_pct": a.get("gpu_mean_util_pct"), "state": a.get("state"), "exit_code": a.get("exit_code"),
                         "classification": a.get("classification"), "oom_kind": a.get("oom_kind"),
                         "n_candidates_completed": a.get("n_candidates_completed"),
                         "final_attempt": bool(e.done and i == len(e.attempts) - 1), "provisional": False})
        snap = snapshot.get(e.job_key)
        if not e.done and snap and snap.get("state") in ("RUNNING", "COMPLETING") and snap.get("start"):
            el = max(0, int(now - snap["start"]))
            ng = res.get("gpus") if res.get("kind") == "gpu" else 0
            rows.append({**base, "partition_actual": snap.get("partition"), "node": snap.get("node"), "gpu_type_allocated": res.get("gpu_type"),
                         "n_gpu_allocated": ng, "start_utc": epoch_to_iso(snap["start"]), "end_utc": None, "elapsed_s": el,
                         "gpu_hours": gpu_hours(el, ng), "cpu_hours": round(el * (res.get("cpus") or 0) / 3600.0, 6) if res.get("cpus") else None,
                         "state": snap.get("state"), "final_attempt": False, "provisional": True})
    rows.sort(key=lambda r: (r.get("start_utc") or "", r["job_key"]))
    return rows


def write_accounting(table: JobTable, snapshot: Mapping[str, Mapping], *, now: float | None = None, cfg: Mapping | None = None) -> Path:
    return _write_tsv(accounting_tsv(), ACCOUNTING_COLUMNS, accounting_rows(table, snapshot, now=now, cfg=cfg))


def accounting_totals(rows: Iterable[Mapping[str, Any]]) -> dict:
    """Sums over accounting rows. A total is None only if no row carried the quantity (unknown), never a fabricated zero."""
    tot = {"n_attempts": 0, "gpu_hours": None, "by_gpu_type": {}, "failed_by_class": {}, "gpu_hours_provisional": None}
    for r in rows:
        tot["n_attempts"] += 1
        gh = r.get("gpu_hours")
        if gh not in (None, ""):
            gh = float(gh)
            key = "gpu_hours_provisional" if str(r.get("provisional")).lower() == "true" else "gpu_hours"
            tot[key] = (tot[key] or 0.0) + gh
            gt = r.get("gpu_type_allocated") or "unknown_type"
            if key == "gpu_hours" and (gh > 0 or gt != "unknown_type"):          # a CPU job (0 GPUs) is not a GPU of unknown type
                tot["by_gpu_type"][gt] = round(tot["by_gpu_type"].get(gt, 0.0) + gh, 6)
        c = r.get("classification")
        if c and c not in ("success", ""):
            tot["failed_by_class"][c] = tot["failed_by_class"].get(c, 0) + 1
    return tot


# ======================================================================================================== task wrapper helpers
# Called by slurm/{gpu,cpu}_task.sbatch through `python -m glp1r_design.slurm task-prepare|task-finish`.


def task_dir_from_args(task_dir: str | None, dirs_file: str | None, index: str | None) -> Path:
    if task_dir:
        return Path(task_dir)
    if dirs_file and index is not None:
        with open(dirs_file, "r", encoding="utf-8") as fh:
            for ln in fh:
                a = ln.rstrip("\n").split("\t", 1)
                if len(a) == 2 and a[0] == str(index):
                    return Path(a[1])
    raise SlurmError(f"cannot resolve task directory (TASK_DIR={task_dir!r}, TASK_DIRS_FILE={dirs_file!r}, index={index!r})")


def load_task_spec(task_dir: Path) -> dict:
    f = task_dir / TASK_SPEC_FILE
    if not f.exists():
        raise SlurmError(f"{f} missing")
    spec = read_json(f)
    if spec.get("schema") != 1:
        raise SlurmError(f"{f}: unsupported schema {spec.get('schema')!r}")
    return spec


def current_input_hashes(spec: Mapping[str, Any]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name, rel in (spec.get("inputs") or {}).items():
        p = Path(rel)
        out[name] = path_hash(p if p.is_absolute() else paths.ROOT / p)
    return out


def summarise_gpu_samples(csv_path: Path) -> dict | None:
    """Per-GPU peak memory / mean utilisation from the 1 s nvidia-smi samples (timestamp,index,memory.used,utilization.gpu)."""
    if not csv_path.exists():
        return None
    peak: dict[str, float] = {}
    util_sum: dict[str, float] = {}
    n: dict[str, int] = {}
    try:
        with open(csv_path, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                f = [x.strip() for x in ln.split(",")]
                if len(f) < 4 or not re.match(r"^\d+$", f[1]):
                    continue
                try:
                    mem = float(re.sub(r"[^0-9.]", "", f[2]))
                    ut = float(re.sub(r"[^0-9.]", "", f[3]) or 0)
                except ValueError:
                    continue
                g = f[1]
                peak[g] = max(peak.get(g, 0.0), mem)
                util_sum[g] = util_sum.get(g, 0.0) + ut
                n[g] = n.get(g, 0) + 1
    except OSError:
        return None
    if not n:
        return None
    return {"samples": sum(n.values()), "per_gpu": {g: {"peak_mem_mib": peak[g], "mean_util_pct": round(util_sum[g] / n[g], 2), "samples": n[g]} for g in sorted(n)},
            "gpu_peak_mem_mib": max(peak.values()), "gpu_mean_util_pct": round(sum(util_sum.values()) / sum(n.values()), 2)}


def _append_resource(task_dir: Path, record: Mapping[str, Any]) -> None:
    f = task_dir / RESOURCE_FILE
    try:
        cur = read_json(f) if f.exists() else {}
    except Exception:
        cur = {}
    atts = list(cur.get("attempts") or [])
    atts.append(dict(record))
    atomic_write_json(f, {"schema": 1, "attempts": atts})


def _tail_text(path: Path | None, nbytes: int = 400_000) -> str:
    if path is None or not path.exists():
        return ""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - nbytes))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


_OOM_GPU_RE = re.compile(r"CUDA out of memory|torch\.(?:cuda\.)?OutOfMemoryError|OutOfMemoryError: CUDA|CUDA error: out of memory|CUBLAS_STATUS_ALLOC_FAILED", re.I)
_OOM_HOST_RE = re.compile(r"oom[-_ ]kill|Out of memory: Killed|std::bad_alloc|MemoryError|Cannot allocate memory|Killed\s*$", re.I | re.M)


def detect_oom(log_text: str) -> str | None:
    """'gpu' (CUDA out of memory), 'host' (kernel/cgroup OOM kill, bad_alloc) or None, from the task's own log (heuristic)."""
    if _OOM_GPU_RE.search(log_text):
        return "gpu"
    if _OOM_HOST_RE.search(log_text):
        return "host"
    return None


def move_aside_empty_files(task_dir: Path, suffixes: Sequence[str], tag: str) -> list[str]:
    """Zero-byte structure/array files can only be debris from a killed attempt (they crash later steps: BoltzGen 'There are no
    blocks in the file'). They are renamed, not deleted, so the evidence stays."""
    moved: list[str] = []
    for p in task_dir.rglob("*"):
        try:
            if p.is_file() and p.suffix in suffixes and p.stat().st_size == 0 and ".empty-" not in p.name:
                q = p.with_name(p.name + f".empty-{tag}")
                p.rename(q)
                moved.append(str(p.relative_to(task_dir)))
        except OSError:
            continue
    return moved


def task_prepare(task_dir: Path, *, job_key: str, job_id: str, kind: str, node: str | None = None, task_cmd_given: bool = False) -> tuple[int, str, dict]:
    """Pre-run bookkeeping. Returns (exit_code, shell_exports, info). Exit codes: 0 ok, 64 input_error (task FAILED.json written)."""
    info: dict[str, Any] = {"task_dir": str(task_dir)}
    try:
        spec = load_task_spec(task_dir)
    except Exception as e:
        # no readable spec: if a command was given explicitly (manual run) proceed without one, else this is an input error
        if task_cmd_given and task_dir.exists():
            info["spec"] = None
            return 0, "", info
        if task_dir.exists():
            _write_failed(task_dir, signature=None, exit_code=64, fail_class="input_error", reason=f"task spec unreadable: {e}", job_key=job_key,
                          job_id=job_id, node=node, started=None, ended=time.time())
        return 64, "", {"error": str(e)}
    # content-aware: the inputs must be exactly what the task was defined on
    cur = current_input_hashes(spec)
    changed = sorted(k for k, v in (spec.get("input_hashes") or {}).items() if cur.get(k) != v)
    if changed:
        _write_failed(task_dir, signature=spec.get("signature"), exit_code=64, fail_class="input_error",
                      reason=f"inputs changed since the task was created: {', '.join(changed)} (stale task; the recipe run is superseded)",
                      job_key=job_key, job_id=job_id, node=node, started=None, ended=time.time())
        return 64, "", {"error": "stale inputs", "changed": changed}
    # a late duplicate job must never archive a valid DONE.json and silently re-run a finished task (explicit re-runs archive it first)
    done_f = task_dir / "DONE.json"
    if done_f.exists() and os.environ.get("GLP1R_FORCE_RERUN") != "1":
        try:
            rec = read_json(done_f)
            if rec.get("exit_code") == 0 and rec.get("signature") == spec.get("signature") and spec.get("signature"):
                return 70, "", {"already_done": True, "spec_signature": spec.get("signature")}
        except Exception:
            pass
    # archive the previous attempt's terminal records; a re-run must not inherit them
    hist = task_dir / "attempts"
    for name in ("DONE.json", "FAILED.json"):
        f = task_dir / name
        if f.exists():
            hist.mkdir(exist_ok=True)
            n = len(list(hist.glob(f"*_{name}"))) + 1
            f.rename(hist / f"{n:03d}_{name}")
    # leftovers of a killed attempt: summarise GPU samples (peak memory before the kill is the OOM evidence), move empty files aside
    orphan = summarise_gpu_samples(task_dir / GPU_SAMPLES_FILE)
    if orphan is not None:
        _append_resource(task_dir, {"orphan_of_killed_attempt": True, "summarised_by": job_key, **orphan})
    try:
        (task_dir / GPU_SAMPLES_FILE).unlink()
    except OSError:
        pass
    moved = move_aside_empty_files(task_dir, spec.get("empty_check_suffixes") or [".cif", ".npz", ".pdb"], re.sub(r"\W", "", job_key))
    info.update({"empty_files_moved_aside": moved, "spec_signature": spec.get("signature")})
    env = {"TASK_ID": spec.get("task_id"), "RUN_ID": spec.get("run_id"), "RECIPE_ID": spec.get("recipe_id"), "TASK_SEED": spec.get("seed"),
           "TASK_DESIGNS": spec.get("designs_per_task"), "TASK_SIGNATURE": spec.get("signature"), "TASK_FAMILY": spec.get("family"),
           "TASK_BACKEND": spec.get("backend"), "TASK_STAGE": spec.get("stage")}
    env.update({k: v for k, v in (spec.get("env") or {}).items()})
    lines = [f"export {k}={shlex.quote(str(v))}" for k, v in env.items() if v is not None and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)]
    return 0, "\n".join(lines) + ("\n" if lines else ""), info


def _merge_task_record(task_dir: Path, name: str) -> dict | None:
    f = task_dir / name
    if f.exists():
        try:
            rec = read_json(f)
            return rec if isinstance(rec, dict) else {"raw": rec}
        except Exception:
            return {"unreadable": True}
    return None


def _write_failed(task_dir: Path, *, signature: str | None, exit_code: int, fail_class: str, reason: str, job_key: str, job_id: str, node: str | None,
                  started: float | None, ended: float | None, extra: Mapping[str, Any] | None = None) -> None:
    prior = _merge_task_record(task_dir, "FAILED.json")
    rec = {"signature": signature, "exit_code": exit_code, "reason": reason, "fail_class": fail_class, "finished_utc": utc_now_iso(),
           "job_key": job_key, "job_id": job_id, "node": node, "started_utc": epoch_to_iso(started), "writer": "slurm.task_finish"}
    if extra:
        rec.update(extra)
    if prior:
        rec["task_failed_record"] = prior
    atomic_write_json(task_dir / "FAILED.json", rec)


def _update_manifest(task_dir: Path, *, exit_code: int, started: float | None, ended: float | None, slurm: Mapping[str, Any]) -> None:
    f = task_dir / "manifest.json"
    try:
        m = read_json(f) if f.exists() else {}
    except Exception:
        m = {}
    m.setdefault("task_id", None)
    m["exit_code"] = exit_code
    m["started_utc"] = epoch_to_iso(started) or m.get("started_utc")
    m["finished_utc"] = epoch_to_iso(ended)
    extra = dict(m.get("extra") or {})
    atts = list(extra.get("slurm_attempts") or [])
    atts.append(dict(slurm))
    extra["slurm_attempts"] = atts
    m["extra"] = extra
    atomic_write_json(f, m)


def task_finish(task_dir: Path, *, exit_code: int, started: float, ended: float, job_key: str, job_id: str, kind: str, node: str | None,
                partition: str | None, stop_reason: str | None = None, log_path: Path | None = None, gpu_info: str | None = None,
                healthy_gpus: str | None = None, attempt: int | None = None, cfg: Mapping | None = None) -> tuple[int, dict]:
    """Post-run bookkeeping: classify, verify outputs, write DONE.json / FAILED.json / manifest / resource record.
    Returns (final_exit_code, info). A command that exits 0 but leaves a declared output missing or a zero-byte structure
    file is a FAILURE (66), never an empty success."""
    cfg = cfg or load_config()
    codes = cfg["sbatch"]["exit_codes"]
    try:
        spec = load_task_spec(task_dir)
    except Exception:
        spec = {}
    sig = spec.get("signature")
    samples = summarise_gpu_samples(task_dir / GPU_SAMPLES_FILE)
    keep = os.environ.get("GLP1R_KEEP_GPU_SAMPLES") == "1"
    if not keep:
        try:
            (task_dir / GPU_SAMPLES_FILE).unlink()
        except OSError:
            pass
    elapsed = max(0.0, ended - started)
    rec = {"job_key": job_key, "job_id": job_id, "node": node, "partition": partition, "kind": kind, "started_utc": epoch_to_iso(started),
           "ended_utc": epoch_to_iso(ended), "elapsed_s": round(elapsed, 1), "exit_code": exit_code, "stop_reason": stop_reason,
           "gpu_info": gpu_info, "healthy_gpus": healthy_gpus, "attempt": attempt}
    if samples:
        rec.update(samples)
    final = exit_code
    fail_class: str | None = None
    reason: str | None = None
    oom_kind: str | None = None
    problems: list[str] = []
    if exit_code == 0 and stop_reason is None:
        # a command that exits 0 must also have produced valid outputs: declared outputs exist and are non-empty,
        # no zero-byte structure/array file is left behind
        for pat in spec.get("expected_outputs") or []:
            hits = [Path(h) for h in _glob.glob(str(task_dir / pat), recursive=True)]
            if not hits:
                problems.append(f"expected output {pat!r} not found")
            elif all(h.is_file() and h.stat().st_size == 0 for h in hits):
                problems.append(f"expected output {pat!r} is empty")
        suffixes = spec.get("empty_check_suffixes") or [".cif", ".npz", ".pdb"]
        empties = [p for p in task_dir.rglob("*") if p.is_file() and p.suffix in suffixes and p.stat().st_size == 0]
        if empties:
            problems.append(f"{len(empties)} zero-byte structure/array file(s), e.g. {empties[0].relative_to(task_dir)}")
        if problems:
            final = codes["empty_output"]
            fail_class = "execution_error"
            reason = "command exited 0 but its outputs are not valid: " + "; ".join(problems)
    elif stop_reason == "time_limit":
        final, fail_class = codes["time_limit_stop"], "timeout"
        reason = "stopped on the Slurm time-limit warning (USR1); the task directory is resumable"
    elif stop_reason == "sigterm":
        final = codes["sigterm"]
        fail_class = "preempted" if os.environ.get("GLP1R_REQUEUE_ON_TERM") == "1" else "cancelled"
        reason = "SIGTERM received (preemption or scancel)"
    elif stop_reason == "bad_gpu":
        final, fail_class = codes["bad_gpu"], "bad_gpu"
        reason = "no healthy CUDA device after the GPU guard"
    elif stop_reason == "task_locked":
        final, fail_class = codes["task_locked"], "duplicate_skipped"
        reason = "another live job owns this task directory"
    elif stop_reason == "input_error":
        final, fail_class = codes["input_error"], "input_error"
        reason = "wrapper could not start the task (bad task directory or command)"
    else:
        oom_kind = detect_oom(_tail_text(log_path)) or detect_oom(_tail_text(task_dir / "task.log"))
        if oom_kind is None and exit_code == 137:
            oom_kind = "host"
        fail_class = "oom" if oom_kind else "execution_error"
        reason = f"task command exited with code {exit_code}" + (f" ({oom_kind} out-of-memory pattern)" if oom_kind else "")
    rec.update({"final_exit_code": final, "fail_class": fail_class, "oom_kind": oom_kind})
    summary = None
    rs = task_dir / RESULT_SUMMARY_FILE
    if rs.exists():
        try:
            summary = read_json(rs)
        except Exception:
            summary = {"unreadable": True}
    if fail_class == "duplicate_skipped":
        # nothing of this task was touched by this job: leave the owning job's records alone
        return final, {"fail_class": fail_class, "reason": reason, "problems": problems}
    _append_resource(task_dir, rec)
    if fail_class is None:
        prior = _merge_task_record(task_dir, "DONE.json")
        done = {"signature": sig, "exit_code": 0, "note": None, "finished_utc": utc_now_iso(), "job_key": job_key, "job_id": job_id, "node": node,
                "partition": partition, "started_utc": epoch_to_iso(started), "elapsed_s": round(elapsed, 1), "writer": "slurm.task_finish",
                "result_summary": summary, "gpu_peak_mem_mib": (samples or {}).get("gpu_peak_mem_mib")}
        if prior:
            done["task_done_record"] = prior
        atomic_write_json(task_dir / "DONE.json", done)
        try:
            (task_dir / "FAILED.json").unlink()
        except OSError:
            pass
    else:
        _write_failed(task_dir, signature=sig, exit_code=final, fail_class=fail_class, reason=reason or "", job_key=job_key, job_id=job_id,
                      node=node, started=started, ended=ended,
                      extra={"oom_kind": oom_kind, "stop_reason": stop_reason, "elapsed_s": round(elapsed, 1), "result_summary": summary})
        try:
            (task_dir / "DONE.json").unlink()
        except OSError:
            pass
    if (task_dir / TASK_SPEC_FILE).exists():
        _update_manifest(task_dir, exit_code=final, started=started, ended=ended,
                         slurm={k: rec.get(k) for k in ("job_key", "job_id", "node", "partition", "started_utc", "ended_utc", "elapsed_s",
                                                         "exit_code", "final_exit_code", "fail_class", "gpu_peak_mem_mib")})
    return final, {"fail_class": fail_class, "reason": reason, "problems": problems}


# ======================================================================================================== live facts / verification


def _parse_kv_line(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in re.split(r"\s+(?=[A-Za-z][A-Za-z0-9_/]*=)", line.strip()):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def live_facts(partitions: Iterable[str], *, cfg: Mapping | None = None) -> dict:
    """Query the scheduler for the facts recorded in configs/slurm.yaml (read-only)."""
    cfg = cfg or load_config()
    live: dict[str, Any] = {"partitions": {}, "qos": {}, "errors": []}
    cp = run_slurm(["sacctmgr", "-n", "-P", "show", "qos", "format=Name,MaxWall,MaxTRESPerUser,MaxJobsPerUser,MaxSubmitJobsPerUser,MaxTRES,MinTRES,Flags"],
                   query=True, cfg=cfg)
    if cp.ok:
        for ln in cp.stdout.splitlines():
            f = ln.split("|")
            if len(f) >= 8:
                live["qos"][f[0]] = {"max_wall": f[1], "max_tres_pu": parse_tres(f[2]), "max_jobs_pu": f[3], "max_submit_pu": f[4],
                                     "max_tres": parse_tres(f[5]), "min_tres": parse_tres(f[6]), "flags": f[7]}
    else:
        live["errors"].append(f"sacctmgr qos: {(cp.error or cp.stderr).strip()[:200]}")
    for p in partitions:
        info: dict[str, Any] = {}
        cp = run_slurm(["scontrol", "show", "partition", p, "-o"], query=True, cfg=cfg)
        if cp.ok and cp.stdout.strip():
            kv = _parse_kv_line(cp.stdout)
            info.update({"qos": kv.get("QoS"), "max_time": kv.get("MaxTime"), "priority_tier": kv.get("PriorityTier"),
                         "preempt_mode": kv.get("PreemptMode"), "allow_accounts": kv.get("AllowAccounts")})
        else:
            live["errors"].append(f"scontrol partition {p}: {(cp.error or cp.stderr).strip()[:200]}")
        cp = run_slurm(["sinfo", "-N", "-h", "-p", p, "-o", "%N|%G|%c|%m|%f"], query=True, cfg=cfg)
        groups: dict[tuple, list[str]] = {}
        if cp.ok:
            for ln in cp.stdout.splitlines():
                f = ln.split("|")
                if len(f) < 5:
                    continue
                m = re.match(r"gpu:([a-z0-9_]+):(\d+)", f[1])
                gt, gn = (m.group(1), int(m.group(2))) if m else (None, 0)
                feats = tuple(sorted(x for x in f[4].split(",") if x.startswith("a100-")))
                groups.setdefault((gt, gn, int(f[2]), int(f[3].rstrip("+")), feats), []).append(f[0])
        else:
            live["errors"].append(f"sinfo {p}: {(cp.error or cp.stderr).strip()[:200]}")
        info["node_groups"] = {k: v for k, v in groups.items()}
        live["partitions"][p] = info
    return live


def compare_facts(cfg: Mapping, live: Mapping) -> list[str]:
    """Differences between configs/slurm.yaml facts and the live scheduler (empty list = in agreement)."""
    diffs: list[str] = list(f"live query problem: {e}" for e in live.get("errors", []))
    for pname, part in cfg["partitions"].items():
        lp = live["partitions"].get(pname)
        if not lp:
            diffs.append(f"{pname}: no live data")
            continue
        if lp.get("qos") and lp["qos"] != part["qos"]:
            diffs.append(f"{pname}: QOS {part['qos']} (config) != {lp['qos']} (live)")
        lq = live["qos"].get(part["qos"])
        if lq is None:
            diffs.append(f"{pname}: QOS {part['qos']} unknown to sacctmgr")
        else:
            walls = [parse_elapsed(w) for w in (lq["max_wall"], lp.get("max_time") or "") if parse_elapsed(w)]
            live_wall = min(walls) if walls else None
            cfg_wall = parse_time(part["max_wall"])
            if live_wall is not None and live_wall != cfg_wall:
                diffs.append(f"{pname}: max wall {part['max_wall']} (config) != {format_time(live_wall)} (live)")
            if live_wall is None and lq["max_wall"].strip() == "" and (lp.get("max_time") or "").upper() in ("UNLIMITED", ""):
                diffs.append(f"{pname}: live has no wall limit but config says {part['max_wall']}")
            caps = part.get("user_caps") or {}
            lg = lq["max_tres_pu"].get("gres/gpu")
            if "gpus" in caps and (lg is None or int(lg) != caps["gpus"]):
                diffs.append(f"{pname}: per-user GPU cap {caps['gpus']} (config) != {lg} (live)")
            if "gpus" not in caps and lg is not None:
                diffs.append(f"{pname}: live per-user GPU cap {lg} not in config")
            mg = lq["min_tres"].get("gres/gpu")
            if (part.get("min_gpus_per_job") or None) != (int(mg) if mg else None):
                diffs.append(f"{pname}: MinTRES gpu {part.get('min_gpus_per_job')} (config) != {mg} (live)")
        # node types
        want: dict[tuple, int] = {}
        for nt in part["node_types"]:
            key = (nt.get("gpu_type"), int(nt.get("gpus", 0)), int(nt["cpus"]), int(nt["mem_mb"]), tuple(sorted(f for f in nt.get("features", []) if f.startswith("a100-"))))
            want[key] = want.get(key, 0) + (len(nt["nodes"]) if nt.get("nodes") else int(nt["n_nodes"]))
        have = {k: len(v) for k, v in lp["node_groups"].items()}
        for k in sorted(set(want) | set(have), key=str):
            if want.get(k) != have.get(k):
                diffs.append(f"{pname}: node type {k} count {want.get(k)} (config) != {have.get(k)} (live)")
    return diffs


# ======================================================================================================== CLI (python -m glp1r_design.slurm ...)


def _cmd_sync(args: argparse.Namespace) -> int:
    r = sync()
    print(json.dumps({"ok": r.ok, "errors": r.errors, "open_before": r.n_open_before, "open_after": r.n_open_after, "new_attempts": r.new_attempts}))
    return 0 if r.ok else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    cfg = load_config(refresh=True)
    live = live_facts(cfg["partitions"].keys(), cfg=cfg)
    diffs = compare_facts(cfg, live)
    if diffs:
        print("DISCREPANCIES between configs/slurm.yaml and the live scheduler:")
        for d in diffs:
            print("  -", d)
        return 1
    print(f"configs/slurm.yaml agrees with the live scheduler for {len(cfg['partitions'])} partitions")
    return 0


def _cmd_task_prepare(args: argparse.Namespace) -> int:
    try:
        td = task_dir_from_args(args.task_dir, args.dirs_file, args.index)
    except SlurmError as e:
        print(f"TASK_PREPARE_ERROR {e}", file=sys.stderr)
        return 64
    rc, exports, info = task_prepare(td, job_key=args.job_key, job_id=args.job_id, kind=args.kind, node=args.node, task_cmd_given=args.cmd_given)
    print(f"export TASK_DIR={shlex.quote(str(td))}")
    sys.stdout.write(exports)
    print(f"TASK_PREPARE_INFO {json.dumps(info, default=str)}", file=sys.stderr)
    return rc


def _cmd_task_finish(args: argparse.Namespace) -> int:
    td = task_dir_from_args(args.task_dir, args.dirs_file, args.index)
    final, info = task_finish(td, exit_code=args.exit_code, started=args.started, ended=args.ended, job_key=args.job_key, job_id=args.job_id,
                              kind=args.kind, node=args.node, partition=args.partition, stop_reason=args.stop_reason or None,
                              log_path=Path(args.log) if args.log else None, gpu_info=args.gpu_info, healthy_gpus=args.healthy_gpus, attempt=args.attempt)
    print(f"TASK_FINISH final_exit={final} fail_class={info['fail_class']} reason={info['reason']}", file=sys.stderr)
    print(final)
    return 0


def _cmd_task_dir(args: argparse.Namespace) -> int:
    print(task_dir_from_args(args.task_dir, args.dirs_file, args.index))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m glp1r_design.slurm", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync").set_defaults(fn=_cmd_sync)
    sub.add_parser("verify-config").set_defaults(fn=_cmd_verify)
    for name, fn in (("task-prepare", _cmd_task_prepare), ("task-finish", _cmd_task_finish), ("task-dir", _cmd_task_dir)):
        p = sub.add_parser(name)
        p.add_argument("--task-dir")
        p.add_argument("--dirs-file")
        p.add_argument("--index")
        if name != "task-dir":
            p.add_argument("--job-key", default="local")
            p.add_argument("--job-id", default="local")
            p.add_argument("--kind", default="cpu")
            p.add_argument("--node")
        if name == "task-prepare":
            p.add_argument("--cmd-given", action="store_true")
        if name == "task-finish":
            p.add_argument("--exit-code", type=int, required=True)
            p.add_argument("--started", type=float, required=True)
            p.add_argument("--ended", type=float, required=True)
            p.add_argument("--partition")
            p.add_argument("--stop-reason")
            p.add_argument("--log")
            p.add_argument("--gpu-info")
            p.add_argument("--healthy-gpus")
            p.add_argument("--attempt", type=int)
        p.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

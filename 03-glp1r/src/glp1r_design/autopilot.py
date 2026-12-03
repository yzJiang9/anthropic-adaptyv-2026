"""`glp1r autopilot` -- unattended orchestration of the campaign loop (generation -> stage-2 extension -> prediction cascade -> clustering -> novelty -> ranking tables).

It connects the finished slices; it adds NO science. Every rule lives in ``configs/autopilot.yaml`` (tagged [convention]/[policy]/[mirror]) and is logged once in the decision
ledger (author ``autopilot``). Everything it writes is a computational screening record, never experimental evidence; promotion means "worth more compute".

NEVER (enforced by construction and by tests): export / touch ``submission/``; label anything "ready"; change ranking or geometry configs; delete results (pruning only through
``predict prune`` / ``generate compact``); call raw ``sbatch`` for campaign tasks (``predict.submit_plan`` -> ``slurm.submit``: fresh squeue, exact job-name equality, ledger
intent, cool-down); use RFD3/RF3; seed anything from known ligands.

One ``cycle`` = ordered, individually fault-isolated steps (a failing step is logged, the later steps continue):
  a sync/guards  b generation collect/re-evaluate/compact  c stage-2 extension  d prediction cascade (finalize, promote, plan, submit)  e cluster + ledger merge + rank
  f novelty on the shortlist  g status report + ``ledger/autopilot_cycles.jsonl``.
Unreadable queue/accounting aborts the cycle (fail closed, nothing committed); unreadable quota/frozen generation block only NEW generation; past the deadline only the status runs.

Stage-2 provenance note: ``generate.make_stage2_recipe`` extends EVERY accepted tip of a run, picking tip ``k`` by position in a list that grows while the parent run finishes.
To extend only K representatives per tip cluster (staged chains from one tip are not independent lineages) the autopilot freezes a *selection view*
``runs/_autopilot_views/<view_id>/`` (verbatim copies of the parent ``task.json``/``DONE.json``, ``early_filter.tsv`` reduced to the selected lineages, symlinks to the
campaign-generated backbones, ``selection.json`` naming the real parent run) and points the stage-2 recipe at it. The backbones stay the campaign-generated originals
(``generate`` resolves the symlinks and its provenance guards run unchanged).
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

from . import campaign, common, paths, slurm
from .common import atomic_write_json, atomic_write_text, utc_now_iso

EXIT_OK, EXIT_ERROR, EXIT_LOCKED, EXIT_ABORTED = 0, 1, 3, 4
AUTHOR = "autopilot"
FAM_CODE = {"A_ext_peptide_25_39": "pep1", "A_ext_peptide_40_50": "pep2"}


class AutopilotError(RuntimeError):
    pass


class CycleAbort(AutopilotError):
    """The cycle cannot continue safely (queue/accounting unreadable): nothing is committed."""


# ===================================================================================================================== config / state
def config_path() -> Path:
    return paths.CONFIGS / "autopilot.yaml"


def load_config(path: Path | None = None) -> dict:
    f = Path(path) if path else config_path()
    if not f.exists():
        raise AutopilotError(f"{f} missing")
    cfg = common.load_yaml(f) or {}
    for k in ("cycle", "guards", "stage2", "predict", "promotion", "cluster", "rank", "novelty", "status"):
        if not isinstance(cfg.get(k), dict):
            raise AutopilotError(f"configs/autopilot.yaml: section {k!r} missing")
    return cfg


def _p(rel: str) -> Path:
    return Path(rel) if os.path.isabs(rel) else paths.ROOT / rel


def new_state() -> dict:
    return {"schema": 1, "cycles": 0, "stage2": {}, "plans": {}, "plan_attempts": {}, "promoted": {}, "gen": {"checked": {}, "compacted": []}, "cluster": {}, "rank": {},
            "novelty": {"runs": [], "done_ids": []}, "decisions_logged": {}, "last_cycle_utc": None,
            "finalists": {}}      # admitted finalists {cand_id: {admitted_utc, via, plan_id}}: persistent work set of the finalist profile (completeness is always recomputed from disk)


def load_state(cfg: Mapping) -> dict:
    f = _p(cfg["status"]["state_json"])
    st = new_state()
    if f.exists():
        try:
            st.update(json.loads(f.read_text()))
        except (OSError, ValueError) as e:
            raise AutopilotError(f"{f} unreadable ({e}): refusing to start from an empty state (it would repeat decisions); fix or move it") from e
    return st


def save_state(cfg: Mapping, st: Mapping) -> None:
    atomic_write_json(_p(cfg["status"]["state_json"]), st)


# ===================================================================================================================== small helpers
def hkey(x: str) -> str:
    return hashlib.sha256(x.encode()).hexdigest()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fmt_rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return "n/a (0 of 0)" if not n else f"{k}/{n} = {k / n:.3f} (Wilson95 {lo:.3f}-{hi:.3f})"


def read_tsv(path: Path) -> list[dict]:
    import csv

    with open(path, newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh, delimiter="\t")]


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def _num(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def _bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    return True if s == "true" else False if s == "false" else None


def interleave(groups: Mapping[str, Sequence[Any]]) -> list[Any]:
    out: list[Any] = []
    keys = sorted(groups)
    i = 0
    while any(i < len(groups[k]) for k in keys):
        out += [groups[k][i] for k in keys if i < len(groups[k])]
        i += 1
    return out


# ===================================================================================================================== a: guards
def parse_getquota(text: str, fileset: str) -> dict:
    """Parse the `getquota` row of ``fileset`` (usage/quota in GiB, file count/limit with thousands separators). Raises AutopilotError if absent or unparseable."""
    for ln in text.splitlines():
        if ln.strip().startswith(fileset + " ") or ln.strip() == fileset:
            f = re.split(r"\s+", ln.strip())
            try:
                used, quota = float(f[2].replace(",", "")), float(f[3].replace(",", ""))
                files, flimit = int(f[4].replace(",", "")), int(f[5].replace(",", ""))
            except (IndexError, ValueError) as e:
                raise AutopilotError(f"getquota row of {fileset} unparseable: {ln!r}") from e
            return {"fileset": fileset, "used_gib": used, "quota_gib": quota, "bytes_fraction": used / quota, "files": files, "file_limit": flimit, "files_fraction": files / flimit}
    raise AutopilotError(f"getquota has no row for {fileset}")


GETQUOTA_FALLBACK = "/apps/bin/getquota"             # not on the PATH of Slurm batch jobs (the autopilot job's quota was `unreadable` until this fallback existed)


def _run_getquota() -> str:
    exe = shutil.which("getquota") or GETQUOTA_FALLBACK
    cp = subprocess.run([exe], capture_output=True, text=True, timeout=90)
    if cp.returncode != 0:
        raise AutopilotError(f"getquota rc={cp.returncode}: {cp.stderr.strip()[:200]}")
    return cp.stdout


def read_quota(cfg: Mapping) -> dict:
    try:
        q = parse_getquota(_run_getquota(), cfg["guards"]["quota_fileset"])
        q["ok"] = True
        return q
    except (AutopilotError, OSError, subprocess.SubprocessError) as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}


def evaluate_guards(cfg: Mapping, quota: Mapping, dl: Mapping) -> dict:
    """gen_open: NEW generation allowed (not frozen, not past the deadline, quota readable and below the limits). eval_open: evaluation/novelty/rank allowed (until the deadline)."""
    g, reasons = cfg["guards"], []
    if dl.get("past_deadline"):
        reasons.append("past_deadline")
    if dl.get("frozen"):
        reasons.append("generation_frozen")
    if not quota.get("ok"):
        if g.get("quota_required", True):
            reasons.append("quota_unreadable")
    else:
        if quota["bytes_fraction"] >= float(g["max_bytes_fraction"]):
            reasons.append(f"quota_bytes>={g['max_bytes_fraction']}")
        if quota["files_fraction"] >= float(g["max_files_fraction"]):
            reasons.append(f"quota_files>={g['max_files_fraction']}")
    return {"gen_open": not reasons, "gen_block_reasons": reasons, "eval_open": not dl.get("past_deadline")}


@dataclasses.dataclass
class Ctx:
    cfg: dict
    dry: bool
    now: float
    max_submit: int
    state: dict
    report: dict = dataclasses.field(default_factory=dict)
    anomalies: list = dataclasses.field(default_factory=list)
    qv: Any = None
    dl: dict = dataclasses.field(default_factory=dict)
    quota: dict = dataclasses.field(default_factory=dict)
    guards: dict = dataclasses.field(default_factory=lambda: {"gen_open": False, "eval_open": False, "gen_block_reasons": ["not_evaluated"]})
    submits_used: int = 0
    lock: Any = None
    decisions: list = dataclasses.field(default_factory=list)
    cache: dict = dataclasses.field(default_factory=dict)              # per-cycle memo (accepted candidates, ...): never persisted
    hourly_left: int | None = None                                      # sbatch calls left under the rolling-hour safety limit of the shared job ledger (configs/slurm.yaml scheduler.jobs_per_user_per_hour_safety); None = unknown

    def budget(self) -> int:
        """sbatch calls this cycle may still make: the cycle cap AND the rolling-hour safety limit of the job ledger (controller + coordinator + autopilot): a task created for a call that
        slurm.submit would refuse (SubmitThrottled) is only an orphan that holds a task slot."""
        left = self.max_submit - self.submits_used
        if self.hourly_left is not None:
            left = min(left, self.hourly_left - self.submits_used)
        return max(0, left)


def step_sync(ctx: Ctx) -> dict:
    scfg = slurm.load_config()
    errors: list[str] = []
    if ctx.dry:
        qv = slurm.refresh_queue(scfg)                   # read-only: a dry run never writes the job ledger
        ok = bool(qv.ok)
        errors += [] if qv.ok else [f"queue: {qv.error}"]
    else:
        sr = slurm.sync(now=ctx.now, cfg=scfg)
        qv = slurm.refresh_queue(scfg)
        ok = bool(sr.ok) and bool(qv.ok)
        errors += list(sr.errors) + ([] if qv.ok else [f"queue: {qv.error}"])
    if not ok and ctx.cfg["guards"].get("require_queue_readable", True):
        raise CycleAbort("queue/accounting unreadable: " + "; ".join(errors)[:300])
    ctx.qv = qv
    try:                                                                  # rolling-hour budget of the shared ledger; unknown => only the per-cycle cap applies
        ctx.hourly_left = max(0, int(scfg["scheduler"]["jobs_per_user_per_hour_safety"]) - len(slurm.submits_in_window(slurm.load_table(), ctx.now)))
    except Exception:                                                     # noqa: BLE001
        ctx.hourly_left = None
    camp = campaign.load_campaign_config()
    ctx.dl = campaign.deadline_info(ctx.now, camp, campaign.evaluate_decisions(campaign.read_decisions()))
    ctx.quota = read_quota(ctx.cfg)
    ctx.guards = evaluate_guards(ctx.cfg, ctx.quota, ctx.dl)
    return {"queue_ok": ok, "queue_jobs": len(qv.rows), "deadline": {k: ctx.dl.get(k) for k in ("freeze_utc", "hours_to_freeze", "hours_to_deadline", "frozen", "past_deadline")},
            "quota": ctx.quota, "guards": ctx.guards}


# ===================================================================================================================== b: generation bookkeeping
def generation_runs(stages: Sequence[str] = ("pilot", "prod")) -> list[Any]:
    return [r for r in campaign.list_runs() if r.stage in stages and str(r.config.get("role", "generation")) == "generation"]


def _gen_cfg(cfg: Mapping) -> dict:
    return {"process_stages": ["pilot", "prod"], "compact_stages": ["prod"], **(cfg.get("generation") or {})}


def _task_state(td: Path) -> str:
    if (td / "FAILED.json").exists():
        return "failed"
    d = td / "DONE.json"
    if d.exists():
        try:
            return "done" if read_json(d).get("exit_code") == 0 else "failed"
        except (OSError, ValueError):
            return "incomplete"
    return "incomplete"


def step_generation(ctx: Ctx) -> dict:
    from . import generate

    out: dict[str, Any] = {"runs": {}}
    changed: list[str] = []
    gc = _gen_cfg(ctx.cfg)
    stage_of = {}
    for run in generation_runs(tuple(gc["process_stages"])):
        stage_of[run.run_id] = run.stage
        tdir = run.dir / "tasks"
        done = sorted(d.name for d in tdir.iterdir() if d.is_dir() and _task_state(d) == "done") if tdir.is_dir() else []
        prev = ctx.state["gen"]["checked"].get(run.run_id)
        chg = (prev != len(done)) and not (prev is None and not done)
        out["runs"][run.run_id] = {"recipe": run.recipe_id, "n_done": len(done), "changed": chg}
        if chg:
            changed.append(run.run_id)
    out["runs_to_process"] = changed
    if ctx.dry or not changed:
        return out
    for rid in changed:
        info: dict[str, Any] = {}
        try:
            info["reevaluate_errors"] = generate.reevaluate_errors(rid)
        except Exception as e:                                         # one run's failure must not stop the others
            info["reevaluate_errors_error"] = f"{type(e).__name__}: {e}"[:300]
        out["runs"][rid].update(info)
        if "reevaluate_errors_error" not in info:
            ctx.state["gen"]["checked"][rid] = out["runs"][rid]["n_done"]
    out["collect"] = generate.collect(None)                  # ALL smoke/pilot/prod runs: the funnel tables are rebuilt whole (a subset would overwrite them with partial rows)
    compacted: list[str] = []
    for rid in [r for r in changed if stage_of.get(r) in gc["compact_stages"]]:
        run_dir = paths.RUNS / rid / "tasks"
        for td in sorted(d for d in run_dir.iterdir() if d.is_dir() and _task_state(d) == "done"):
            key = f"{rid}/{td.name}"
            if key in ctx.state["gen"]["compacted"]:
                continue
            try:
                generate.compact_task(td)
                ctx.state["gen"]["compacted"].append(key)
                compacted.append(key)
            except Exception as e:                                      # incl. GenerateError for design-only tasks: reported, never retried blindly this cycle
                ctx.state["gen"]["compacted"].append(key)
                out["runs"][rid].setdefault("compact_skipped", {})[td.name] = f"{type(e).__name__}: {e}"[:120]
    out["n_compacted"] = len(compacted)
    return out


# ===================================================================================================================== c: stage-2 extension
def stage1_parent_runs(cfg: Mapping) -> list[Any]:
    s2 = cfg["stage2"]
    rx = re.compile(s2["parent_recipe_regex"])
    return [r for r in campaign.list_runs() if r.stage == s2["parent_stage"] and rx.search(r.recipe_id)]


def run_finished(run: Any, s2: Mapping, now: float) -> tuple[bool, str]:
    exp = (run.config.get("recipe") or {}).get("n_tasks_target")
    if not exp:
        return False, "n_tasks_target unknown (unbounded recipe)"
    tdir = run.dir / "tasks"
    tds = [d for d in tdir.iterdir() if d.is_dir()] if tdir.is_dir() else []
    states = {d.name: _task_state(d) for d in tds}
    n_done = sum(1 for v in states.values() if v == "done")
    if len(tds) < int(exp):
        return False, f"{len(tds)}/{exp} tasks created"
    if any(v == "incomplete" for v in states.values()):
        return False, f"{sum(1 for v in states.values() if v == 'incomplete')} task(s) still running/queued"
    if n_done == len(tds):
        return True, "all tasks done"
    failed_times = [(d / "FAILED.json").stat().st_mtime for d in tds if states[d.name] == "failed" and (d / "FAILED.json").exists()]
    if n_done / int(exp) >= float(s2["min_done_fraction_when_failed"]) and failed_times and now - max(failed_times) >= float(s2["quiet_hours"]) * 3600:
        return True, f"{n_done}/{exp} done, remaining failed and quiet >= {s2['quiet_hours']} h"
    return False, f"{n_done}/{exp} done, failures not yet quiet"


def extended_parents(cfg: Mapping, state: Mapping) -> set[str]:
    """Parent runs that already have a stage-2 recipe (any author) or an autopilot selection."""
    out = set(state["stage2"])
    for f in sorted((paths.CONFIGS / "recipes").glob("*.yaml")):
        if f.name.startswith("_"):
            continue
        try:
            raw = common.load_yaml(f) or {}
            pr = ((raw.get("params") or {}).get("stage2") or {}).get("parent_run")
        except Exception:                                               # an unreadable recipe is the controller's problem, not a reason to extend twice
            continue
        if pr and not str(pr).startswith("_autopilot_views/"):     # our own views are governed by state["stage2"] (a crash between view and recipe creation must be completed, not skipped)
            out.add(str(pr))
    return out


def _tip_features(tip: Mapping, model_id: str) -> dict:
    from . import cluster

    pf = cluster.pose_features(str(tip["cif"]), model_id, receptor_chain="B", designed_chain="A")
    return {"seq": pf.seq if pf.ok else None, "ca": [list(map(float, r)) for r in pf.ca] if pf.ok and pf.ca is not None else None, "reason": pf.reason}


def tip_features(tips: Sequence[Mapping], cfg: Mapping, *, persist: bool) -> dict[str, dict]:
    cache_f = _p(cfg["stage2"]["feature_cache"])
    cache: dict = {}
    if cache_f.exists():
        try:
            cache = read_json(cache_f)
        except (OSError, ValueError):
            cache = {}
    n_new = 0
    for t in tips:
        key = t["lineage_id"]
        if key not in cache:
            try:
                cache[key] = _tip_features(t, t["task_json"]["receptor"]["model_id"])
            except Exception as e:
                cache[key] = {"seq": None, "ca": None, "reason": f"{type(e).__name__}: {e}"[:160]}
            n_new += 1
            if persist and n_new % 100 == 0:
                atomic_write_json(cache_f, cache)
    if persist and n_new:
        atomic_write_json(cache_f, cache)
    return {t["lineage_id"]: cache[t["lineage_id"]] for t in tips}


def cluster_tips(feats: Mapping[str, Mapping], tc: Mapping) -> dict[int, list[str]]:
    """Leader clustering in sha256(lineage_id) order; two tips are the same cluster iff their receptor-aligned pose RMSD <= max_pose_rmsd_A AND sequence identity >= min_seq_identity.
    A tip without a usable pose forms its own cluster (it cannot be shown redundant)."""
    import numpy as np
    from . import cluster as C

    order = sorted(feats, key=hkey)
    ca = {k: (np.array(v["ca"], dtype=float) if v.get("ca") else None) for k, v in feats.items()}
    ident: dict[tuple[str, str], float] = {}

    def dist(a: str, b: str) -> float:
        if ca[a] is None or ca[b] is None:
            return math.inf
        d = C.pose_distance(ca[a], ca[b], min_overlap=float(tc["min_pose_overlap"]))
        if d > float(tc["max_pose_rmsd_A"]):
            return math.inf
        sa, sb = feats[a].get("seq") or "", feats[b].get("seq") or ""
        return d if C.seq_identity(sa, sb) >= float(tc["min_seq_identity"]) else math.inf

    res = C.leader_cluster(order, dist, float(tc["max_pose_rmsd_A"]), order=order)
    groups: dict[int, list[str]] = {}
    for k in order:
        groups.setdefault(int(res["cluster_of"][k]), []).append(k)
    return groups


def select_representatives(groups: Mapping[int, Sequence[str]], K: int, max_tips: int) -> list[str]:
    """At most K per cluster (members already in sha256 order); round-robin over clusters so a cap keeps every cluster represented before any gets a second member."""
    chosen: list[str] = []
    for r in range(K):
        for ci in sorted(groups):
            if r < len(groups[ci]):
                chosen.append(groups[ci][r])
                if len(chosen) >= max_tips:
                    return chosen
    return chosen


def allocate_families(items: Sequence[str], weights: Mapping[str, float]) -> dict[str, str]:
    """Smooth weighted round-robin (deterministic): item i goes to the family with the largest deficit."""
    fams = sorted(f for f, w in weights.items() if w > 0)
    tot = float(sum(weights[f] for f in fams))
    got = {f: 0 for f in fams}
    out: dict[str, str] = {}
    for i, it in enumerate(items):
        f = max(fams, key=lambda x: ((i + 1) * weights[x] / tot - got[x], -fams.index(x)))
        out[it] = f
        got[f] += 1
    return out


# Task states of `campaign.derive_task_state` (done | stale | running | queued | submitting | pending_submit | retry_wait | settling | needs_diagnosis | stopped).
# Only RUNNABLE tasks (plus slots the controller has not created yet) are backlog: they will run without anybody doing anything. `stopped` / `needs_diagnosis` /
# `stale` tasks never run again by themselves (an operator must retry, retire or re-run them); counting them as outstanding froze every new stage-2 recipe
# (independent review 2026-10-13, P1-1: 41 `stopped` tasks kept outstanding at 41 > cap 32). They stay visible (status report + anomaly), never deleted or faked as done.
RUNNABLE_TASK_STATES = ("pending_submit", "queued", "submitting", "running", "retry_wait", "settling")
NOT_RUNNABLE_TASK_STATES = ("stopped", "needs_diagnosis", "stale")


def classify_task_counts(counts: Mapping[str, Any] | None, target: int | None) -> dict:
    """Split the task-state counts of one recipe (campaign_state.json `recipe_counts`) into the runnable backlog and the rest.
    runnable = tasks in a runnable state + slots not created yet (target - tasks that exist); `not_runnable` (stopped / needs_diagnosis / stale) and `done` are NOT backlog.
    A state name this code does not know is counted as runnable (it cannot be shown to be terminal: the conservative side of a cap)."""
    c = {str(k): int(v) for k, v in (counts or {}).items() if v}
    by_state = {s: c[s] for s in RUNNABLE_TASK_STATES if c.get(s)}
    unknown = {s: n for s, n in c.items() if s not in RUNNABLE_TASK_STATES and s not in NOT_RUNNABLE_TASK_STATES and s != "done"}
    not_created = max(0, int(target) - sum(c.values())) if target is not None else 0
    return {"runnable": sum(by_state.values()) + sum(unknown.values()) + not_created, "by_state": {**by_state, **unknown}, "not_created": not_created,
            "not_runnable": {s: c[s] for s in NOT_RUNNABLE_TASK_STATES if c.get(s)}, "done": c.get("done", 0)}


def stage2_backlog() -> dict:
    """Runnable stage-2 backlog of all active prod stage-2 recipes (params.variant == staged_stage2), with the state mix that explains it.
    `outstanding` is what the cap `stage2.max_outstanding_stage2_tasks` is compared with. Recipes retired by a logged decision are not backlog (the controller never runs them)."""
    try:
        counts = read_json(paths.LEDGER / "campaign_state.json").get("recipe_counts") or {}
    except (OSError, ValueError):
        counts = {}
    try:
        gs = campaign.evaluate_decisions(campaign.read_decisions())
    except Exception:                                                    # noqa: BLE001 - an unreadable decision ledger retires nothing (the cap stays conservative)
        gs = None
    recipes, _e, _w = campaign.load_recipes()
    out: dict[str, Any] = {"outstanding": 0, "by_state": {}, "not_created": 0, "not_runnable": {}, "retired_recipes": [], "per_recipe": {}}
    for rid, r in sorted(recipes.items()):
        if (r.params or {}).get("variant") != "staged_stage2" or r.stage != "prod" or not (r.scheduling or {}).get("active", True):
            continue
        target = r.n_tasks_target
        if target is None:
            continue
        if gs is not None and gs.is_retired(rid, r.family):
            out["retired_recipes"].append(rid)
            continue
        cl = classify_task_counts(counts.get(rid), int(target))
        out["per_recipe"][rid] = {"target": int(target), **cl}
        out["outstanding"] += cl["runnable"]
        out["not_created"] += cl["not_created"]
        for k, n in cl["by_state"].items():
            out["by_state"][k] = out["by_state"].get(k, 0) + n
        for k, n in cl["not_runnable"].items():
            out["not_runnable"][k] = out["not_runnable"].get(k, 0) + n
    return out


def stage2_outstanding() -> int:
    """Runnable stage-2 backlog (see `stage2_backlog`): pending/queued/submitting/running/retry_wait/settling tasks + slots not created yet; never stopped / needs_diagnosis / stale / done."""
    return int(stage2_backlog()["outstanding"])


def make_view(parent_run: str, tips: Sequence[Mapping], view_id: str, meta: Mapping) -> Path:
    from . import generate

    base = paths.RUNS / "_autopilot_views" / view_id
    if base.exists():
        try:
            same = sorted(read_json(base / "selection.json")["lineage_ids"]) == sorted(t["lineage_id"] for t in tips)
        except (OSError, ValueError, KeyError):
            same = False
        if same:                                                     # recovery after a crash before the state was saved: the frozen view is reused unchanged
            return base
        raise AutopilotError(f"view {view_id} already exists with a different selection (views are immutable)")
    by_task: dict[str, list[Mapping]] = {}
    for t in tips:
        by_task.setdefault(t["task_id"], []).append(t)
    tmp = base.with_name(base.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    for tid, ts in sorted(by_task.items()):
        src = paths.RUNS / parent_run / "tasks" / tid
        dst = tmp / "tasks" / tid
        dst.mkdir(parents=True)
        shutil.copy2(src / generate.TASK_JSON, dst / generate.TASK_JSON)
        rows = [r for r in generate.read_tsv(src / generate.EARLY_TSV) if r["lineage_id"] in {t["lineage_id"] for t in ts}]
        cols = list(rows[0].keys())
        generate.write_tsv(dst / generate.EARLY_TSV, cols, rows)
        done = read_json(src / "DONE.json")
        done["autopilot_view_of"] = str(src)
        atomic_write_json(dst / "DONE.json", done)
        for sub in (generate.BG_OUT, generate.REJECT_DIR):
            if (src / sub).exists():
                (dst / sub).symlink_to((src / sub).resolve())
        for extra in (getattr(generate, "REJECT_ARCHIVE", None), getattr(generate, "REJECT_INDEX", None)):
            if extra and (src / extra).exists():
                if str(extra).endswith(".tsv"):
                    shutil.copy2(src / extra, dst / extra)
                else:
                    (dst / extra).symlink_to((src / extra).resolve())
    sel = {"schema": "glp1r.autopilot.view/v1", "view_id": view_id, "parent_run": parent_run, "created_utc": utc_now_iso(), "lineage_ids": sorted(t["lineage_id"] for t in tips),
           "backbone_sha256": {t["lineage_id"]: common.sha256_file(t["cif"]) for t in tips}, **dict(meta),
           "note": "frozen selection view of campaign-generated stage-1 tips; backbones are symlinks to the originals; never edit"}
    atomic_write_json(tmp / "selection.json", sel)
    os.replace(tmp, base)
    return base


def _make_stage2_recipe(view_id: str, recipe_id: str, family: str, parent_recipe: str, designs: int, seed_base: int, out_dir: Path) -> dict:
    from . import generate

    if not hasattr(generate, "STAGE2_EXTENSIONS"):          # DEFECT of generate.make_stage2_recipe (NameError); values mirror configs/recipes/prod_tip_stage2_*, see configs/autopilot.yaml
        generate.STAGE2_EXTENSIONS = {f: list(v) for f, v in load_config()["stage2"]["extension_len"].items()}
    return generate.make_stage2_recipe(f"_autopilot_views/{view_id}", recipe_id, family, stage="prod", designs_per_task=designs, seed_base=seed_base, parent_recipe=parent_recipe,
                                       out_dir=out_dir)


def create_stage2_recipe(cfg: Mapping, view_id: str, recipe_id: str, family: str, parent_recipe: str, seed_base: int, meta: Mapping) -> Path:
    """Write configs/recipes/<recipe_id>.yaml via generate.make_stage2_recipe (staged), apply the production resources of the existing prod stage-2 recipes, validate, then publish atomically."""
    import yaml

    s2 = cfg["stage2"]
    stg = paths.TMP / "autopilot"
    stg.mkdir(parents=True, exist_ok=True)
    info = _make_stage2_recipe(view_id, recipe_id, family, parent_recipe, int(s2["designs_per_task"]), seed_base, stg)
    f = stg / f"{recipe_id}.yaml"
    raw = yaml.safe_load(f.read_text())
    raw["resources"] = dict(s2["resources"])
    raw["scheduling"] = {**raw.get("scheduling", {}), "max_in_flight": int(s2["max_in_flight"]), "active": True, "submit_mode": "single"}
    raw["params"]["diffusion_batch_size"] = int(s2["diffusion_batch_size"])
    raw["params"]["stage2"]["extension_ss_choices"] = list(s2["extension_ss_choices"])
    raw["x_autopilot"] = dict(meta)
    raw["description"] = (f"PRODUCTION stage 2 ({FAM_CODE.get(family, family)}), created by the autopilot: extends {info['n_tasks']} representative tips selected from "
                          f"{meta.get('parent_run')} (selection view {view_id}); K per tip cluster; staged chains of one tip are not independent lineages")
    rec, errs, _w = campaign.validate_recipe(raw, source=str(f))
    if rec is None:
        raise AutopilotError(f"stage-2 recipe {recipe_id} invalid: {errs}")
    dest = paths.CONFIGS / "recipes" / f"{recipe_id}.yaml"
    if dest.exists():
        try:
            same = (yaml.safe_load(dest.read_text()).get("x_autopilot") or {}).get("view_id") == view_id
        except Exception:                                            # noqa: BLE001
            same = False
        if same:
            (stg / f"{recipe_id}.yaml").unlink(missing_ok=True)
            return dest                                              # recovery after a crash before the state was saved
        raise AutopilotError(f"{dest} already exists and is not the recipe of view {view_id}")
    head = "# Created by `glp1r autopilot` (stage-2 extension of representative tips of campaign-generated stage-1 backbones; see reports/autopilot_protocol.md).\n"
    atomic_write_text(dest, head + yaml.safe_dump(raw, sort_keys=False, width=160))
    f.unlink()
    return dest


def step_stage2(ctx: Ctx) -> dict:
    cfg, s2, st = ctx.cfg, ctx.cfg["stage2"], ctx.state
    out: dict[str, Any] = {"enabled": bool(s2.get("enabled")), "gen_open": ctx.guards["gen_open"], "parents": {}}
    if not s2.get("enabled"):
        return out
    if not ctx.guards["gen_open"]:
        out["skipped"] = "generation blocked: " + ",".join(ctx.guards["gen_block_reasons"])
        return out
    from . import generate

    done_parents = extended_parents(cfg, st)
    backlog = stage2_backlog()
    outstanding = int(backlog["outstanding"])                           # RUNNABLE backlog only (P1-1): stopped / needs_diagnosis / stale / done tasks do not block new recipes
    out["outstanding_stage2_tasks"] = outstanding
    out["stage2_backlog"] = {k: backlog[k] for k in ("by_state", "not_created", "not_runnable", "retired_recipes")}
    if backlog["not_runnable"]:
        ctx.anomalies.append("stage-2 tasks that will not run by themselves (not counted as outstanding; an operator must `glp1r campaign retry` or retire them): "
                             + ", ".join(f"{k}={v}" for k, v in sorted(backlog["not_runnable"].items())))
    for run in stage1_parent_runs(cfg):
        pr = run.run_id
        if pr in done_parents and not (pr in st["stage2"] and st["stage2"][pr].get("pending")):
            continue
        entry = st["stage2"].get(pr)
        if entry is None:
            fin, why = run_finished(run, s2, ctx.now)
            if not fin:
                out["parents"][pr] = {"status": "waiting", "reason": why}
                continue
            tips = generate.accepted_tips(pr)
            if len(tips) < int(s2["min_accepted_tips"]):
                out["parents"][pr] = {"status": "too_few_tips", "n_accepted_tips": len(tips)}
                if not ctx.dry:
                    st["stage2"][pr] = {"status": "skipped_too_few_tips", "n_accepted_tips": len(tips), "utc": utc_now_iso(), "pending": []}
                continue
            feats = tip_features(tips, cfg, persist=not ctx.dry)
            groups = cluster_tips(feats, s2["tip_cluster"])
            chosen = select_representatives(groups, int(s2["K_per_tip_cluster"]), int(s2["max_tips_per_parent_run"]))
            alloc = allocate_families(chosen, s2["allocation"])
            by_id = {t["lineage_id"]: t for t in tips}
            plan = {"n_accepted_tips": len(tips), "n_tip_clusters": len(groups), "n_unfeaturised": sum(1 for v in feats.values() if not v.get("ca")), "n_selected": len(chosen),
                    "by_family": {f: sum(1 for v in alloc.values() if v == f) for f in sorted(set(alloc.values()))}}
            out["parents"][pr] = {"status": "would_select" if ctx.dry else "selected", **plan}
            if ctx.dry:
                continue
            tag = re.sub(r"[^A-Za-z0-9]", "", pr)
            pend = []
            for fam in sorted(set(alloc.values())):
                members = [by_id[k] for k in chosen if alloc[k] == fam]
                vid = f"{tag}_{FAM_CODE.get(fam, fam)}"
                make_view(pr, members, vid, {"family": fam, "K_per_tip_cluster": int(s2["K_per_tip_cluster"]), "n_accepted_tips": len(tips), "n_tip_clusters": len(groups),
                                             "tip_cluster": dict(s2["tip_cluster"]), "parent_recipe": run.recipe_id, "order": "sha256(lineage_id)"})
                pend.append({"family": fam, "view_id": vid, "n_tips": len(members), "recipe_id": f"{s2['recipe_prefix']}_{FAM_CODE.get(fam, fam)}_{tag}", "created": False})
            entry = st["stage2"][pr] = {"status": "selected", "utc": utc_now_iso(), "plan": plan, "pending": pend, "parent_recipe": run.recipe_id}
        # create recipes for pending views when the outstanding-task cap allows
        for pe in entry.get("pending") or []:
            if pe["created"]:
                continue
            if outstanding + pe["n_tips"] > int(s2["max_outstanding_stage2_tasks"]) and outstanding > 0:
                out["parents"].setdefault(pr, {})["deferred"] = (f"runnable stage-2 backlog {outstanding} + {pe['n_tips']} > cap {s2['max_outstanding_stage2_tasks']} "
                                                                 f"({', '.join(f'{k}={v}' for k, v in sorted(backlog['by_state'].items())) or 'no task in a runnable state'})")
                continue
            if ctx.dry:
                out["parents"].setdefault(pr, {}).setdefault("would_create", []).append(pe["recipe_id"])
                continue
            n_prior = sum(1 for v in st["stage2"].values() for q in (v.get("pending") or []) if q.get("created"))
            seed_base = int(s2["seed_base_start"]) + 1000 * n_prior
            dest = create_stage2_recipe(cfg, pe["view_id"], pe["recipe_id"], pe["family"], entry["parent_recipe"], seed_base,
                                        {"parent_run": pr, "view_id": pe["view_id"], "n_tips": pe["n_tips"], "created_by": AUTHOR, "created_utc": utc_now_iso()})
            pe["created"], pe["recipe_file"], pe["seed_base"] = True, str(dest.relative_to(paths.ROOT)), seed_base
            outstanding += pe["n_tips"]
            out["parents"].setdefault(pr, {}).setdefault("created", []).append(pe["recipe_id"])
            ctx.decisions.append({"stage": "prod", "decision": "note", "recipe_id": pe["recipe_id"], "family": pe["family"],
                                  "rationale": (f"autopilot stage-2 extension of {pe['n_tips']} representative tips of finished stage-1 run {pr} "
                                                f"({entry['plan']['n_accepted_tips']} accepted tips, {entry['plan']['n_tip_clusters']} tip clusters, K={s2['K_per_tip_cluster']} per cluster, "
                                                f"selection by sha256(lineage_id)); staged chains from one tip are not independent lineages."),
                                  "counts": entry["plan"], "evidence": [str(dest.relative_to(paths.ROOT)), f"runs/_autopilot_views/{pe['view_id']}/selection.json"]})
        if all(q["created"] for q in entry.get("pending") or []):
            entry["pending"] = []
            entry["status"] = "extended"
    return out


# ===================================================================================================================== d: prediction cascade
def _run_dirs() -> list[Path]:
    return sorted(d for d in paths.RUNS.glob("*") if d.is_dir() and (d / "tasks").is_dir())


def load_prediction_rows() -> list[dict]:
    """Prediction rows joined (prediction_id) with their geometry rows; failed rows keep empty metrics (never zeros)."""
    rows: list[dict] = []
    for pf in sorted(paths.RUNS.glob("*/tasks/pred_*/predictions.tsv")):
        td = pf.parent
        try:
            pr = read_tsv(pf)
        except (OSError, ValueError):
            continue
        gf = td.parent.parent / "metrics" / f"geom_{td.name}" / "geom_structures.tsv"
        geo = {}
        if gf.exists():
            try:
                geo = {g["prediction_id"]: g for g in read_tsv(gf)}
            except (OSError, ValueError):
                geo = {}
        for r in pr:
            g = geo.get(r.get("prediction_id"), {})
            row = dict(r)
            for k, v in g.items():
                if k.startswith("geom_"):
                    row.setdefault(k, v)
            row["_task"] = td.name
            row["_geom_measured"] = bool(g)
            rows.append(row)
    return rows


def in_principal(row: Mapping, ps: Mapping) -> bool:
    return all(str(row.get(k, "")) == str(v) for k, v in ps.items())


def mirror_check(cfg: Mapping) -> list[str]:
    """The promotion thresholds must equal the adopted geometry conventions; any difference blocks promotion (never a silent tightening or relaxation)."""
    geo = (common.load_yaml(paths.CONFIGS / "geometry.yaml") or {}).get("criteria") or {}
    pr, bad = cfg["promotion"], []
    for ak, gk in (("require_contact_class", "require_contact_class"), ("min_tip_contact_fraction", "min_tip_contact_fraction"), ("min_tip_containment", "min_tip_containment"),
                   ("max_exterior_atoms", "max_exterior_atoms"), ("max_severe_overlaps", "max_severe_overlaps")):
        if geo.get(gk) != pr.get(ak):
            bad.append(f"{ak}: autopilot {pr.get(ak)!r} != geometry.yaml criteria.{gk} {geo.get(gk)!r}")
    return bad


def row_criteria(row: Mapping, pr: Mapping) -> dict[str, bool | None]:
    """Per-row geometry criteria exactly as predeclared (None = missing => cannot pass)."""
    def ge(x, t):
        v = _num(x)
        return None if v is None else v >= float(t)

    def le(x, t):
        v = _num(x)
        return None if v is None else v <= float(t)

    cc = row.get("geom_contact_class")
    return {"contact_class_dual": None if cc in (None, "") else str(cc) == str(pr["require_contact_class"]),
            "tip_contact_fraction": ge(row.get("geom_tip_contact_fraction"), pr["min_tip_contact_fraction"]),
            "tip_containment": ge(row.get("geom_tip_containment"), pr["min_tip_containment"]),
            "no_exterior_atoms": le(row.get("geom_mem_atoms_exterior_n"), pr["max_exterior_atoms"]),
            "no_severe_overlaps": le(row.get("geom_n_severe_overlaps"), pr["max_severe_overlaps"])}


def dev_hard_liabilities(seq: str, severities: Sequence[str]) -> list[dict] | None:
    """Non-exempt liabilities of a hard severity; None = scan failed (never promotes)."""
    from . import developability as D

    try:
        res = D.scan_sequence(seq, D.load_params(common.load_yaml(paths.CONFIGS / "ranking.yaml")))
    except Exception:                                                   # noqa: BLE001 - an unscannable sequence is missing evidence
        return None
    return [{"kind": x.kind, "pos": x.start, "severity": x.severity} for x in res.liabilities if x.severity in set(severities) and not x.exempt]


def triage_decision(rows: Sequence[Mapping], seq: str | None, cfg: Mapping) -> dict:
    """The predeclared promotion rule triage -> screen on the candidate's principal-stratum rows. Nulls never promote."""
    pr = cfg["promotion"]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("_geom_measured")]
    if len(ok) < int(pr["min_ok_rows"]):
        return {"promote": False, "n_ok_rows": len(ok), "reasons": {"enough_ok_rows": False}}
    crit_rows = [row_criteria(r, pr) for r in ok]
    crits: dict[str, bool | None] = {}
    for k in crit_rows[0]:
        vals = [c[k] for c in crit_rows]
        crits[k] = None if any(v is None for v in vals) else all(vals)         # every ok row must meet it; a missing value is not a pass
    rm = sorted(v for v in (_num(r.get("geom_align_rmsd_A")) for r in ok) if v is not None)
    aligned = all(_bool(r.get("geom_align_ok")) is True for r in ok)
    med = None if not rm or len(rm) < len(ok) else (rm[len(rm) // 2] if len(rm) % 2 else 0.5 * (rm[len(rm) // 2 - 1] + rm[len(rm) // 2]))
    crits["tmd_alignment_qc"] = None if (med is None or not aligned) else bool(med <= float(pr["align_rmsd_median_max_A"]))
    hard = dev_hard_liabilities(seq, pr["dev_hard_severities"]) if seq else None
    crits["no_hard_liability"] = None if hard is None else (len(hard) == 0)
    return {"promote": all(v is True for v in crits.values()), "n_ok_rows": len(ok), "reasons": crits, "align_rmsd_median_A": med, "hard_liabilities": hard}


def profile_seeds(profile: str) -> list[int]:
    return list(common.load_yaml(paths.CONFIGS / "predict.yaml")["profiles"][profile]["boltz2"]["seeds"])


def principal_rows_by_cand(rows: Sequence[Mapping], cfg: Mapping, seeds: Sequence[int] | None = None) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        if in_principal(r, cfg["predict"]["principal_stratum"]) and (seeds is None or str(r.get("seed")) in {str(s) for s in seeds}):
            out.setdefault(r["cand_id"], []).append(r)
    return out


def read_accepted_candidates(cfg: Mapping) -> tuple[list[Any], list[dict]]:
    from . import predict

    pats = sorted(glob.glob(str(paths.ROOT / cfg["predict"]["candidate_run_glob"])))
    if not pats:
        return [], []
    return predict.read_candidates(pats, require_early_pass=True)


def count_outstanding_pred_tasks(profile: str, live: Collection[str] | None = None, resubmits: Mapping[str, int] | None = None, max_resubmits: int | None = None) -> int:
    """Unfinished prediction tasks of the autopilot's `profile` plans: they occupy a task slot of `predict.<profile>.max_outstanding_tasks`.
    With `live` (names in the queue + tasks with an open ledger job) two refinements; without it the count is the old one (no DONE.json, no FAILED.json):
    * a task with a stale FAILED.json that Slurm re-queued after a preemption is live: it is outstanding (otherwise the cap could be exceeded by the number of such tasks);
    * a task that is NOT live and used up its orphan re-submissions (`resubmits` >= `max_resubmits`) is stuck: reported (anomaly, coverage `failed_terminal`) but it no longer holds a slot
      (a few lost tasks must not stop the whole evaluation silently)."""
    n = 0
    for jf in paths.RUNS.glob("*/tasks/pred_*/job.json"):
        td = jf.parent
        if (td / "DONE.json").exists():
            continue
        failed = (td / "FAILED.json").exists()
        is_live = live is not None and td.name in live
        if failed and not is_live:
            continue
        try:
            pid = read_json(jf).get("plan_id", "")
        except (OSError, ValueError):
            continue
        if not str(pid).startswith(f"ap{profile[:3]}"):
            continue
        if live is not None and not is_live and resubmits is not None and max_resubmits is not None and int(resubmits.get(td.name, 0)) >= int(max_resubmits):
            continue
        n += 1
    return n


def live_task_names(ctx: Ctx) -> set[str] | None:
    """Tasks that have a job: exact names in this cycle's queue snapshot + tasks with an open ledger job (None: the queue snapshot is unavailable, nobody counts as stuck / re-queued)."""
    if ctx.qv is None or not ctx.qv.ok:
        return None
    return set(ctx.qv.names()) | {t for t in open_task_ids() if t}


def outstanding(ctx: Ctx, profile: str) -> int:
    return count_outstanding_pred_tasks(profile, live=live_task_names(ctx), resubmits=ctx.state.get("orphan_resubmits") or {}, max_resubmits=int(ctx.cfg["predict"]["orphan_resubmits_max"]))


def plan_name(profile: str, cand_ids: Sequence[str]) -> str:
    return f"ap{profile[:3]}{hkey(profile + '|' + ','.join(sorted(cand_ids)))[:8]}"


def _build_plan(cands: Sequence[Any], profile: str, name: str) -> dict:
    from . import predict

    stages = {c.stage for c in cands if c.stage}
    return predict.build_plan(list(cands), [], profile=profile, stage=(stages.pop() if len(stages) == 1 else "prod"), name=name)


class _SbatchBreaker(Exception):
    """Raised inside `predict.submit_plan` (which only handles slurm.SubmitError) to abandon its submit loop once the scheduler has answered a rate limit."""


BREAKER: dict[str, Any] = {"tripped": None}          # per cycle (reset by `cycle`): set by the first sbatch call (placement probe or submission) that the scheduler answered with a rate limit


def _guarded_run_slurm(orig: Callable) -> Callable:
    """`slurm.run_slurm` with a circuit breaker for `sbatch`. The cluster's job-submit throttle (200/h, shared by all of this user's projects) counts every sbatch call, rejected ones and
    `--test-only` probes too (memory: cluster-submit-throttle-counts-sbatch-calls): after the first `rate limit` answer no further sbatch call is made in this cycle (never loop-retry)."""
    def guarded(cmd: Sequence[str], *a: Any, **k: Any):
        is_sbatch = bool(cmd) and Path(str(cmd[0])).name == "sbatch"
        if is_sbatch and BREAKER["tripped"]:
            raise _SbatchBreaker(BREAKER["tripped"])
        cp = orig(cmd, *a, **k)
        if is_sbatch and not cp.ok and slurm.classify_submit_error((cp.stderr or "") + (cp.error or "")) == "throttled":
            BREAKER["tripped"] = f"the scheduler's submit rate limit answered an sbatch call at {utc_now_iso()}: no further sbatch call (submission or placement probe) in this cycle"
        return cp

    return guarded


def _submit_plan(plan: dict, only: Sequence[str], dry: bool) -> dict:
    """predict.submit_plan -> slurm.submit with (a) no placement probe in a dry run (`sbatch --test-only` counts against the hourly limit) and (b) the circuit breaker above.
    A report with `breaker` set means the scheduler's rate limit stopped the submission (tasks created before it stay on disk and are submitted by later cycles)."""
    from . import predict

    if dry:
        return predict.submit_plan(plan, dry_run=True, only=list(only), placement="lab_first")
    if BREAKER["tripped"]:
        return {"plan_id": plan["plan_id"], "dry_run": False, "tasks": [], "runs": {}, "breaker": BREAKER["tripped"]}
    submitted: list[str] = []                                            # tasks that got a job before the breaker abandoned the loop (the report of an abandoned call is lost)
    orig, orig_submit = slurm.run_slurm, slurm.submit

    def guarded_submit(*a: Any, **k: Any):
        if BREAKER["tripped"]:                                           # refused BEFORE slurm.submit writes its intent (an abandoned call must not leave an unresolved intent that blocks the task for 10 minutes)
            raise _SbatchBreaker(BREAKER["tripped"])
        r = orig_submit(*a, **k)
        if getattr(r, "job_id", None):
            submitted.extend(str(t["task_id"]) for t in (k.get("tasks") or []))
        return r

    slurm.run_slurm, slurm.submit = _guarded_run_slurm(orig), guarded_submit
    try:
        rep = predict.submit_plan(plan, dry_run=False, only=list(only))
    except _SbatchBreaker as e:
        rep = {"plan_id": plan["plan_id"], "dry_run": False, "runs": {}, "tasks": [{"state": "submitted", "task_id": t} for t in submitted], "breaker": str(e)}
    finally:
        slurm.run_slurm, slurm.submit = orig, orig_submit
    if BREAKER["tripped"]:
        rep["breaker"] = BREAKER["tripped"]
    return rep


def plan_and_submit(ctx: Ctx, profile: str, cands: Sequence[Any]) -> dict:
    """Plan `profile` for at most max_new_candidates_per_cycle candidates that still need work and submit within the outstanding-task cap and the cycle's sbatch budget.
    Work already done or queued (predict.known_predictions) is skipped by build_plan; windows of the deterministic candidate order are scanned until one yields work, so the
    same leading candidates are never re-selected. A plan id is the hash of the candidate set that actually needs work (same id => same jobs)."""
    pc = ctx.cfg["predict"][profile]
    att = ctx.state["plan_attempts"].setdefault(profile, {})
    todo = [c for c in cands if att.get(c.cand_id, 0) < int(ctx.cfg["predict"]["max_plan_attempts"])]
    out: dict[str, Any] = {"eligible": len(cands), "within_attempt_limit": len(todo)}
    room_tasks = int(pc["max_outstanding_tasks"]) - outstanding(ctx, profile)
    room = min(room_tasks, ctx.budget())
    out["task_room"] = room
    if not todo or room <= 0:
        return out
    by_fam: dict[str, list] = {}
    for c in sorted(todo, key=lambda c: hkey(c.cand_id)):
        by_fam.setdefault(c.family or "?", []).append(c)
    ordered = interleave(by_fam)
    cap = int(pc["max_new_candidates_per_cycle"])
    plan, jobs = None, []
    for w in range(0, min(len(ordered), 200 * cap), cap):
        window = ordered[w:w + cap]
        plan = _build_plan(window, profile, "tmp")
        jobs = plan["jobs"]
        if jobs:
            break
    if not jobs or plan is None:
        out["planned_candidates"] = 0
        return out
    eff = sorted(c["cand_id"] for j in jobs for c in j["candidates"])
    plan["plan_id"] = plan_name(profile, eff)
    keys = [j["job_key"] for j in jobs][:room]
    out.update({"planned_candidates": len(eff), "plan_id": plan["plan_id"], "n_jobs": len(jobs), "n_planned_rows": plan["n_planned_prediction_rows"],
                "candidates_in_submitted_jobs": sum(len(j["candidates"]) for j in jobs if j["job_key"] in keys)})
    out["submitting_job_keys"] = keys
    if not ctx.dry and BREAKER["tripped"]:                              # an earlier sbatch call of this cycle was answered with a rate limit: nothing is created, nothing is charged
        out["submit_blocked"] = BREAKER["tripped"]
        return out
    rep = _submit_plan(plan, keys, ctx.dry)
    states = [t.get("state") for t in rep.get("tasks", [])]
    out["submit_states"] = {s: states.count(s) for s in set(states)}
    ctx.submits_used += states.count("submitted")
    if rep.get("breaker"):
        out["submit_blocked"] = rep["breaker"]
    if not ctx.dry:
        if not rep.get("breaker"):                                      # a candidate is charged a plan attempt only for a submission that was not abandoned by the rate-limit breaker
            covered = {c["cand_id"] for j in jobs if j["job_key"] in keys for c in j["candidates"]}
            for cid in covered:
                att[cid] = att.get(cid, 0) + 1
        ctx.state["plans"][plan["plan_id"]] = {"profile": profile, "utc": utc_now_iso(), "n_candidates": len(eff), "n_jobs": len(jobs), "job_keys_submitted": keys,
                                               "plan_file": _save_plan_file(plan)}
    return out


def _save_plan_file(plan: Mapping) -> str:
    f = paths.TMP / "predict" / f"plan_{plan['plan_id']}.json"
    atomic_write_json(f, plan)
    return str(f.relative_to(paths.ROOT))


def open_task_ids() -> set[str]:
    """Task ids with an open (not finished) job in the job ledger."""
    try:
        return {e.task.get("id") for e in slurm.load_table().entries.values() if not e.done and e.task}
    except Exception:                                                    # noqa: BLE001
        return set()


def resubmit_orphans(ctx: Ctx) -> dict:
    """Prediction tasks of autopilot plans that exist, are unfinished, and have neither a queue job (exact name) nor an open ledger job (preempted/cancelled without
    DONE/FAILED): re-run `submit_plan` for them (duplicate-protected by slurm.submit; at most `orphan_resubmits_max` times per task, and only after `orphan_min_age_s`)."""
    out: dict[str, Any] = {"orphans": []}
    if ctx.qv is None or not ctx.qv.ok:
        return out
    pc = ctx.cfg["predict"]
    names, open_ids = ctx.qv.names(), open_task_ids()
    counts = ctx.state.setdefault("orphan_resubmits", {})
    by_plan: dict[str, list[tuple[str, str]]] = {}
    for jf in sorted(paths.RUNS.glob("*/tasks/pred_*/job.json")):          # ONE pass over the task directories (O(tasks); the per-plan scan was O(plans x tasks))
        td = jf.parent
        if (td / "DONE.json").exists() or (td / "FAILED.json").exists() or td.name in names or td.name in open_ids:
            continue
        try:
            job = read_json(jf)
            pid = str(job.get("plan_id") or "")
            if not AP_PLAN_ID.match(pid) or ctx.now - jf.stat().st_mtime < float(pc["orphan_min_age_s"]) or counts.get(td.name, 0) >= int(pc["orphan_resubmits_max"]):
                continue
            by_plan.setdefault(pid, []).append((job["job_key"], td.name))
        except (OSError, ValueError, KeyError):
            continue
    for pid, keys in sorted(by_plan.items()):
        if not keys or ctx.budget() <= 0:
            continue
        if not ctx.dry and BREAKER["tripped"]:
            out["submit_blocked"] = BREAKER["tripped"]
            break
        out["orphans"] += [t for _k, t in keys]
        try:
            plan = _load_plan(ctx.state["plans"].get(pid), pid, keys[0][1])
            rep = _submit_plan(plan, [k for k, _t in keys[: ctx.budget()]], ctx.dry)
            if rep.get("breaker"):
                out["submit_blocked"] = rep["breaker"]
            n = 0
            for te in rep.get("tasks", []):
                if te.get("state") == "submitted":
                    n += 1
                    if not ctx.dry and te.get("task_id"):
                        counts[te["task_id"]] = counts.get(te["task_id"], 0) + 1
            ctx.submits_used += n
        except Exception as e:                                       # noqa: BLE001
            out.setdefault("errors", []).append(f"{pid}: {type(e).__name__}: {e}"[:200])
    return out


AP_PLAN_ID = re.compile(r"^ap(?:tri|scr|fin)[0-9a-f]{8}$")           # plan ids created by plan_name(): the autopilot never touches other people's prediction tasks
AP_FINALIST_PLAN_ID = re.compile(r"^apfin[0-9a-f]{8}$")


def _load_plan(entry: Mapping | None, plan_id: str, task_name: str) -> dict:
    """The plan of an unfinished task: the plan file recorded in the state, else the run's own plan.json (predict.submit_plan writes it when the run is created), so that a plan whose
    state entry was lost (crash between the submission and the state save) is still recovered."""
    if entry and entry.get("plan_file") and (paths.ROOT / entry["plan_file"]).exists():
        return read_json(paths.ROOT / entry["plan_file"])
    for jf in paths.RUNS.glob(f"*/tasks/{task_name}/job.json"):
        run_plan = jf.parent.parent.parent / "plan.json"
        if run_plan.exists():
            return read_json(run_plan)
    raise AutopilotError(f"plan {plan_id}: neither state['plans'][id]['plan_file'] nor runs/*/plan.json found")


def finalize_predictions(ctx: Ctx) -> dict:
    from . import predict

    todo = predict.pending_finalization()
    out = {"pending_finalization": len(todo), "finalized": [], "pruned": []}
    if ctx.dry:
        return out
    for d in todo[: int(ctx.cfg["predict"]["finalize_max_tasks_per_cycle"])]:
        rc = predict.finalize_task(d, geometry=True, all_samples=False, mechanism=True)
        if rc:
            out.setdefault("errors", []).append(f"finalize {d.name} rc={rc}")
            continue
        out["finalized"].append(d.name)
        try:
            predict.prune_task(d)
            out["pruned"].append(d.name)
        except Exception as e:                                           # noqa: BLE001
            out.setdefault("errors", []).append(f"prune {d.name}: {type(e).__name__}: {e}"[:200])
    return out


def discrimination_report(decisions: Mapping[str, Mapping], seqs: Mapping[str, Any], fams: Mapping[str, str]) -> dict:
    """Triage pass fractions per criterion (denominators = candidates with a decidable row) -- how discriminating is the gate? (Boltz-2 + forced template placed 132/132 as `dual`.)"""
    out: dict[str, Any] = {"n_triaged": len(decisions), "by_family": {}}
    for scope, ids in [("all", list(decisions))] + [(f, [c for c in decisions if fams.get(c) == f]) for f in sorted(set(fams.get(c) for c in decisions if fams.get(c)))]:
        crit: dict[str, list[int]] = {}
        for cid in ids:
            for k, v in decisions[cid].get("reasons", {}).items():
                crit.setdefault(k, [0, 0, 0])
                crit[k][2] += 1
                if v is True:
                    crit[k][0] += 1
                elif v is None:
                    crit[k][1] += 1
        keys = list(crit)
        loo = {k: sum(1 for c in ids if all(v is True for kk, v in decisions[c].get("reasons", {}).items() if kk != k)) for k in keys}
        out["by_family"][scope] = {"n": len(ids), "all_pass": sum(1 for c in ids if decisions[c].get("promote")), "criteria": {k: {"pass": v[0], "missing": v[1], "n": v[2]} for k, v in crit.items()},
                                   "all_pass_if_criterion_were_dropped": loo}
    return out


def step_predict(ctx: Ctx) -> dict:
    cfg, st = ctx.cfg, ctx.state
    out: dict[str, Any] = {"eval_open": ctx.guards["eval_open"]}
    if not ctx.guards["eval_open"]:
        return out
    out["finalize"] = finalize_predictions(ctx)
    out["orphans"] = resubmit_orphans(ctx)
    cands, rejections = read_accepted_candidates(cfg)
    ctx.cache["cands"] = cands                                            # reused by the status step (finalist coverage) within this cycle
    out["accepted_candidates"] = len(cands)
    out["cheap_check_rejections"] = len(rejections)
    seqs = {c.cand_id: c.sequence for c in cands}
    fams = {c.cand_id: c.family for c in cands}
    rows = load_prediction_rows()
    tri_seeds, scr_seeds = profile_seeds("triage"), profile_seeds("screen")
    tri_rows = principal_rows_by_cand(rows, cfg, tri_seeds)
    bad = mirror_check(cfg)
    out["promotion_blocked_by_mirror_mismatch"] = bad
    if bad:
        ctx.anomalies.append("promotion blocked: " + "; ".join(bad))
    # ---- triage -> screen promotion (monotone: a recorded promotion is never withdrawn)
    decisions: dict[str, dict] = {}
    newly: list[str] = []
    for cid, rr in sorted(tri_rows.items()):                              # the rule is applied to the TRIAGE rows (profile triage, seed ids of configs/predict.yaml)
        if cid not in seqs:
            continue
        d = triage_decision(rr, seqs.get(cid), cfg)
        decisions[cid] = d
        if d["promote"] and not bad and cid not in st["promoted"]:
            newly.append(cid)
            if not ctx.dry:
                st["promoted"][cid] = {"utc": utc_now_iso(), "from": "triage", "to": "screen", "criteria": d["reasons"], "align_rmsd_median_A": d["align_rmsd_median_A"]}
    out["triage"] = {"n_with_principal_rows": len(decisions), "n_pass_all": sum(1 for d in decisions.values() if d["promote"]), "newly_promoted": len(newly),
                     "n_promoted_total": len(st["promoted"]) + (len(newly) if ctx.dry else 0), "discrimination": discrimination_report(decisions, seqs, fams)}
    if newly and not ctx.dry:
        ctx.decisions.append({"stage": "prod", "decision": "note", "rationale": f"autopilot promoted {len(newly)} candidate(s) from triage to screen depth under the predeclared rule (configs/autopilot.yaml promotion.*): "
                              "dual contact class, tip contact fraction >= 0.66, tip containment >= 0.94, no exterior atoms, no severe overlaps, TMD-core alignment RMSD median <= 3 A, no hard developability liability. "
                              "A convention-based compute gate, not evidence of binding or activation.", "counts": {"newly_promoted": len(newly), "total_promoted": len(st["promoted"])},
                              "evidence": ["configs/autopilot.yaml", "configs/geometry.yaml"]})
    # ---- plan triage for accepted candidates without any principal triage row
    have_tri = {cid for cid, rr in tri_rows.items() if any(r.get("status") == "ok" for r in rr)}
    out["triage_plan"] = plan_and_submit(ctx, "triage", [c for c in cands if c.cand_id not in have_tri])
    # ---- screen depth for promoted candidates
    scr_have = {cid for cid, rr in principal_rows_by_cand(rows, cfg, scr_seeds).items() if sum(1 for r in rr if r.get("status") == "ok") >= len(scr_seeds)}
    prom = [c for c in cands if c.cand_id in st["promoted"] and c.cand_id not in scr_have]
    out["screen_plan"] = plan_and_submit(ctx, "screen", prom)
    # ---- finalist depth: complete the required combinations of the admitted finalists, then admit rank-eligible ones (rank table of the previous cycle)
    try:
        out["finalist_plan"] = plan_finalists(ctx, cands, rows)
    except (Exception, SystemExit) as e:                                 # noqa: BLE001 - a finalist-planning failure (even a SystemExit raised by predict.build_plan on a bad config) must not hide the triage/screen results of this cycle nor kill the process
        out["finalist_plan"] = {"error": f"{type(e).__name__}: {e}"[:300]}
        ctx.anomalies.append(f"finalist planning failed: {out['finalist_plan']['error']}")
    return out


def load_rank_table() -> Any:
    import pandas as pd

    f = _p(load_config()["rank"]["out_dir"]) / "ranking.parquet"
    return pd.read_parquet(f) if f.exists() else None


def _isna(v: Any) -> bool:
    import pandas as pd

    return v is None or bool(pd.isna(v))


def _truthy(v: Any) -> bool:
    return (not _isna(v)) and bool(v)


def _fnum(v: Any) -> float | None:
    return None if _isna(v) else float(v)


def pareto_layer(v: Any) -> int | None:
    """`rank_pareto_front` is the 1-BASED non-dominated layer computed by rank.nds_fronts (1 = non-dominated, 2 = dominated only by layer 1, ...), NA when the candidate has no layer.
    Returns the layer as an int, or None for NA / NaN / non-numeric / non-integral / non-positive values (a rank must be positive). It is NEVER a boolean: treating every layer as
    'on the front' made 257 instead of 90 candidates finalist-eligible (independent review 2026-10-13, P1-3)."""
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x) or x < 1 or x != int(x):
        return None
    return int(x)


def on_pareto_front(v: Any, max_layer: int = 1) -> bool:
    """True iff the candidate's Pareto layer is 1 (or <= `max_layer`, an explicit opt-in config key; the default admits ONLY the non-dominated layer)."""
    k = pareto_layer(v)
    return k is not None and k <= int(max_layer)


def _max_layer(section: Mapping, key: str) -> int:
    v = int(section.get(key, 1))
    if v < 1:
        raise AutopilotError(f"configs/autopilot.yaml: {key} must be >= 1 (Pareto layers are 1-based), got {v}")
    return v


def finalist_eligible(rk: Any, cfg: Mapping) -> list[str]:
    """First Pareto layer (`rank_pareto_front == 1`; more layers only through the explicit key predict.finalist.pareto_max_layer) OR top-N by rank_position, AND replicate
    pass rate >= config (the ranker's own principal-stratum joint pass rate); nulls never qualify."""
    fc = cfg["predict"]["finalist"]
    max_layer = _max_layer(fc, "pareto_max_layer")
    ids = []
    for _, r in rk.iterrows():
        pos, rate, nrep = _fnum(r.get("rank_position")), _fnum(r.get("rank_principal_joint_pass_rate")), _fnum(r.get("rank_n_principal_replicates"))
        front = on_pareto_front(r.get("rank_pareto_front"), max_layer)
        topn = pos is not None and 1 <= pos <= float(fc["top_n"])             # ranks are positive: 0 / negative positions never qualify
        if not (front or topn) or rate is None or nrep is None:                  # nulls never qualify
            continue
        if rate >= float(fc["min_replicate_pass_rate"]) and nrep >= float(fc["min_replicates"]):
            ids.append(r["cand_id"])
    return ids


# ===================================================================================================================== d2: finalist completeness (explicit required combinations)
# A finalist is evaluated on EVERY combination of configs/predict.yaml `profiles.finalist`: predictor x receptor model x terminal scenario x seed (Boltz-2: the profile's seeds; AF2-multimer:
# one row per model and scenario, its parameter sets live inside the row). The former rule "any ok deep row => finalist done" treated a STARTED plan as a finished one while the plan's
# later jobs had never been submitted (independent review 2026-10-13, P1-2: plan apfin5df81eae planned 8 jobs and submitted 1; 31 of 34 started finalists were missing combinations
# and were never planned again). Completeness is now always recomputed from disk (ok rows, unfinished tasks, failed rows) against the explicit list below, so a crash, a restart,
# a preemption or a partial result can neither lose planned work nor duplicate finished work; `state['finalists']` only records which candidates were admitted.
ENV_FAIL_CLASSES = frozenset({"preempted", "node_fail", "bad_gpu", "cancelled"})   # infrastructure events (slurm.FAILURE_CLASSES): retried, bounded by predict.max_environment_retries, never charged to predict.max_plan_attempts
COMBO_STATUSES = ("done", "running", "planned", "failed", "failed_terminal", "missing")
FINALIST_STATUSES = ("finalist_complete", "in_flight", "gaps_open", "blocked_failed", "not_started")
_STATUS_ORDER = {"blocked_failed": 0, "gaps_open": 1, "in_flight": 2, "not_started": 3, "finalist_complete": 4}


@dataclasses.dataclass(frozen=True)
class Combo:
    """One required prediction row of a finalist candidate: (predictor, receptor model, terminal scenario, seed); the template mode is always receptor_template_only."""
    alias: str            # predictor name inside configs/predict.yaml profiles (boltz2 | af2)
    predictor: str        # predictor name in prediction rows and ids (boltz2 | af2_multimer_v3)
    model_id: str
    scenario: str
    seed: int

    def key(self, cand_id: str) -> tuple:
        return (cand_id, self.predictor, self.model_id, self.scenario, int(self.seed))

    @property
    def row(self) -> tuple:
        return (self.predictor, self.model_id, self.scenario, int(self.seed))


def finalist_required(pcfg: Mapping | None = None, af2_supported: Callable[[str], bool] | None = None) -> dict:
    """The EXPLICIT required-combination list of a finished finalist, derived from configs/predict.yaml `profiles.finalist` (predictors x receptor_models x scenarios x seeds;
    Boltz-2: the profile's seeds; AF2-multimer: the profile's first seed = one row per model and scenario, the five parameter sets are inside that row).
    AF2 needs a contiguous receptor label range (predict.build_plan skips other constructs): such models are listed under `not_applicable`, never as required.
    `screen` = the (predictor, model, scenario, seed) rows the triage and screen profiles already produce for every promoted candidate: they do not count as 'started deep checks'."""
    from . import predict

    cfg = pcfg if pcfg is not None else predict.load_config()
    prof = cfg["profiles"]["finalist"]
    pname = {"boltz2": predict.PREDICTOR_BOLTZ2, "af2": predict.PREDICTOR_AF2}

    def _af2_ok(model_id: str) -> bool:
        try:
            return predict.receptor_setup(model_id).label_range is not None
        except (Exception, SystemExit):                                 # noqa: BLE001 - unknown construct: stay strict (required); predict.build_plan reports the real problem
            return True

    check = af2_supported or _af2_ok
    combos: list[Combo] = []
    na: list[dict] = []
    for alias in prof["predictors"]:
        seeds = [int(s) for s in (prof["boltz2"]["seeds"] if alias == "boltz2" else list(prof["af2"]["seeds"])[:1])]
        for m in prof["receptor_models"]:
            if alias == "af2" and not check(m):
                na.append({"predictor": pname[alias], "model_id": m, "reason": "no contiguous receptor label range (AF2 route unsupported)"})
                continue
            combos += [Combo(alias, pname[alias], m, sc, sd) for sc in prof["scenarios"] for sd in seeds]
    screen: set[tuple] = set()
    for pn in ("triage", "screen"):
        p = cfg["profiles"].get(pn) or {}
        if "boltz2" in (p.get("predictors") or []):
            screen |= {(pname["boltz2"], m, sc, int(sd)) for m in p["receptor_models"] for sc in p["scenarios"] for sd in p["boltz2"]["seeds"]}
    classes = [(a, m) for a in prof["predictors"] for m in prof["receptor_models"] if any(c.alias == a and c.model_id == m for c in combos)]
    return {"combos": combos, "not_applicable": na, "screen": screen, "scenarios": list(prof["scenarios"]), "classes": classes, "class_order": {k: i for i, k in enumerate(classes)},
            "pred_names": pname, "chunk_size": int(prof.get("chunk_size", 6))}


def class_label(req: Mapping, cls: tuple) -> str:
    return f"{req['pred_names'][cls[0]]}|{cls[1]}"


def describe_required(req: Mapping) -> str:
    parts = []
    for alias in dict.fromkeys(a for a, _ in req["classes"]):
        cb = [c for c in req["combos"] if c.alias == alias]
        parts.append(f"{req['pred_names'][alias]}: {len({c.model_id for c in cb})} receptor models x {len({c.scenario for c in cb})} scenarios x {len({c.seed for c in cb})} seed(s) = {len(cb)} rows")
    return "; ".join(parts) + f"; {len(req['combos'])} prediction rows per finalist" + (f" (not applicable: {', '.join(n['predictor'] + '|' + n['model_id'] for n in req['not_applicable'])})" if req["not_applicable"] else "")


@dataclasses.dataclass
class PredScan:
    """What exists on disk for the prediction tasks, per required-row key (cand_id, predictor, model_id, scenario, seed)."""
    ok: dict = dataclasses.field(default_factory=dict)          # key -> task id holding an `ok` row
    inflight: dict = dataclasses.field(default_factory=dict)    # key -> task id: unfinished task (no predictions.tsv / FAILED.json yet), or a finished task that is queued/running again
    failed: dict = dataclasses.field(default_factory=dict)      # key -> {"real": n, "env": n, "reason": str, "tasks": [ids]}: finished tasks whose row failed (never a pass, never a non-binder)
    orphans: list = dataclasses.field(default_factory=list)     # unfinished tasks with neither a queue job (exact name) nor an open ledger job
    ap_finalist: set = dataclasses.field(default_factory=set)   # candidates that appear in a task of an autopilot finalist plan (plan id apfin<8 hex>): their evaluation was started by the autopilot
    stuck: list = dataclasses.field(default_factory=list)       # unfinished AUTOPILOT tasks with no queue/ledger job whose orphan re-submissions are used up: their rows are `failed` (terminal), not in flight
    foreign_orphans: list = dataclasses.field(default_factory=list)   # (task, job.json mtime) of unfinished tasks of OTHER plans with no queue/ledger job: claimed rows, never touched by the autopilot
    n_tasks: int = 0


def _job_keys(job: Mapping) -> list[tuple]:
    from . import predict

    seeds = job["seeds"] if job.get("predictor") == "boltz2" else list(job["settings"]["seeds"])[:1]        # same rule as predict.known_predictions / collect_task
    return [(c["cand_id"], job["predictor_name"], job["receptor_model_id"], sc, int(sd)) for sc, c in predict.job_pairs(job) for sd in seeds]


def _task_failure_counts(td: Path) -> tuple[int, int, str]:
    """(real, environmental, reason): failed attempts of a finished prediction task from the wrapper's own records (resource.json attempts, FAILED.json). A task whose rows failed
    although none of its attempts did counts as one real failure (never a free retry)."""
    real = env = 0
    reason = ""
    try:
        for a in read_json(td / "resource.json").get("attempts") or []:
            fc = a.get("fail_class")
            if fc is None or fc == "duplicate_skipped":
                continue
            real, env = (real, env + 1) if fc in ENV_FAIL_CLASSES else (real + 1, env)
    except (OSError, ValueError, AttributeError):
        pass
    try:
        rec = read_json(td / "FAILED.json")
        reason = str(rec.get("reason") or rec.get("fail_class") or "")[:200]
        if real == 0 and env == 0:
            real, env = (0, 1) if rec.get("fail_class") in ENV_FAIL_CLASSES else (1, 0)
    except (OSError, ValueError, AttributeError):
        pass
    if real == 0 and env == 0:
        real = 1
    return real, env, reason


def _ledger_failure_counts(attempts: Iterable[Mapping]) -> tuple[int, int]:
    """(real, environmental) ended attempts of a task as the JOB LEDGER recorded them (slurm.sync classification: it also knows attempts that died without the wrapper writing anything:
    cancelled while pending, host OOM kill of the whole job, node failure, a job that vanished)."""
    real = env = 0
    for a in attempts:
        c = a.get("classification")
        if c in (None, "success", "duplicate_skipped"):
            continue
        if c in ENV_FAIL_CLASSES or c == "lost":
            env += 1
        else:
            real += 1
    return real, env


def scan_prediction_tasks(names: Iterable[str] | None = None, open_ids: Iterable[str] | None = None, *, resubmits: Mapping[str, int] | None = None,
                          max_resubmits: int | None = None) -> PredScan:
    """Single pass over runs/*/tasks/pred_*: which required-row keys are done (ok row), in flight, or failed. `names` = job names in the queue (exact equality; None = queue unknown, no
    orphan is reported), `open_ids` = tasks with an open ledger job. A task that is queued/running again keeps its keys in flight although a stale predictions.tsv/FAILED.json of its
    previous attempt is on disk (a preempted job requeued by Slurm); a key with an ok row anywhere is done. Failed rows count per finished task (see `_task_failure_counts`).
    A finished task's failed attempts are the larger of what its own resource.json recorded and what the job ledger classified (attempts that died without a wrapper record count too).
    `resubmits` / `max_resubmits` (state['orphan_resubmits'], predict.orphan_resubmits_max): an unfinished autopilot task without queue/ledger job whose re-submissions are used up is STUCK:
    its rows are reported `failed` and terminal (reason names the task), they no longer claim to be in flight."""
    sc = PredScan()
    ledger_table = None
    if open_ids is not None:
        live = set(open_ids)
    else:
        try:
            ledger_table = slurm.load_table()
            live = {e.task.get("id") for e in ledger_table.entries.values() if not e.done and e.task}
        except Exception:                                                # noqa: BLE001 - an unreadable ledger knows no open job (the queue names still count)
            ledger_table, live = None, set()
    live |= set(names or ())
    fails: dict[str, tuple] = {}
    for jf in sorted(paths.RUNS.glob("*/tasks/pred_*/job.json")):
        td = jf.parent
        try:
            job = read_json(jf)
            keys = _job_keys(job)
        except Exception:                                               # noqa: BLE001 - an unreadable job record claims nothing (same rule as predict.known_predictions)
            continue
        sc.n_tasks += 1
        if AP_FINALIST_PLAN_ID.match(str(job.get("plan_id") or "")):
            sc.ap_finalist.update(k[0] for k in keys)
        pt, fj = td / "predictions.tsv", td / "FAILED.json"
        table, rowstat = None, {}
        if pt.exists():
            try:
                table = read_tsv(pt)
            except Exception:                                           # noqa: BLE001
                table = None
            for r in table or []:
                try:
                    rowstat[(r["cand_id"], r["predictor"], r["model_id"], r["terminal_scenario"], int(r["seed"]))] = (r.get("status"), r.get("failure_reason") or "")
                except (KeyError, ValueError, TypeError):
                    continue
        for k, (s, _why) in rowstat.items():
            if s == "ok":
                sc.ok.setdefault(k, td.name)
        unfinished = not pt.exists() and not fj.exists()
        running = td.name in live
        stuck = False
        if unfinished and names is not None and not running:
            sc.orphans.append(td.name)
            plan_id = str(job.get("plan_id") or "")
            if not AP_PLAN_ID.match(plan_id):
                sc.foreign_orphans.append((td.name, jf.stat().st_mtime))
            elif resubmits is not None and max_resubmits is not None and int(resubmits.get(td.name, 0)) >= int(max_resubmits):
                stuck = True
                sc.stuck.append(td.name)
        for k in keys:
            if rowstat.get(k, (None, ""))[0] == "ok":
                continue
            if stuck:
                f = sc.failed.setdefault(k, {"real": 0, "env": 0, "reason": "", "tasks": []})
                f["stuck"] = True
                f["reason"] = f"{td.name}: unfinished, no queue job and no open ledger job, {int(resubmits.get(td.name, 0))} re-submission(s) used up (operator cancel or lost submission)"[:200]
                f["tasks"].append(td.name)
            elif unfinished or running:
                sc.inflight.setdefault(k, td.name)
            elif pt.exists() and table is None:
                continue                                                # finished but unreadable table: unknown, claims nothing
            else:
                if td.name not in fails:
                    real, env, why = _task_failure_counts(td)
                    if ledger_table is not None:                         # attempts that left no record in the task directory (the stale FAILED.json / table of an earlier attempt stay): the ledger has them
                        lr, le = _ledger_failure_counts(ledger_table.attempts_for_task(td.name))
                        real, env = max(real, lr), max(env, le)
                    fails[td.name] = (real, env, why)
                real, env, why = fails[td.name]
                f = sc.failed.setdefault(k, {"real": 0, "env": 0, "reason": "", "tasks": []})
                f["real"] += real
                f["env"] += env
                f["reason"] = (rowstat.get(k, ("", ""))[1] or why)[:200]
                f["tasks"].append(td.name)
    return sc


@dataclasses.dataclass
class CandCoverage:
    cand_id: str
    status: str                 # one of FINALIST_STATUSES
    admitted: bool              # in the persistent finalist work set (registered, or a partial start of an autopilot finalist plan adopted from disk): its open rows are `planned`, else `missing`
    deep_started: bool          # any finalist-only combination done / running / failed
    counts: dict                # COMBO_STATUSES -> number of required rows
    by_class: dict              # (alias, model_id) -> COMBO_STATUSES counts
    by_scenario: dict           # (alias, model_id, scenario) -> COMBO_STATUSES counts
    todo: list                  # Combo list to (re-)submit: planned / missing / failed (retryable); never done, running or failed_terminal
    reasons: dict               # class label -> last failure reason
    tasks: dict                 # (alias, model_id, scenario) -> sorted ids of the tasks that hold the in-flight rows


def cand_coverage(cand_id: str, req: Mapping, scan: PredScan, *, admitted: bool, max_real: int, max_env: int) -> CandCoverage:
    """Per-combination status of one candidate: done (ok row) | running (queued/running/unfinished task) | failed (finished, row failed, attempts left) | failed_terminal (attempts exhausted:
    `max_real` real or `max_env` environmental failures) | planned (admitted candidate, not yet submitted: carried over) | missing (candidate not admitted yet).
    finalist_complete only when EVERY required row is done."""
    raw: list[tuple[Combo, str]] = []
    deep = False
    for cb in req["combos"]:
        k = cb.key(cand_id)
        if k in scan.ok:
            s = "done"
        elif k in scan.inflight:
            s = "running"
        elif k in scan.failed:
            f = scan.failed[k]
            s = "failed_terminal" if (f.get("stuck") or f["real"] >= max_real or f["env"] >= max_env) else "failed"
        else:
            s = "open"
        if s != "open" and cb.row not in req["screen"]:
            deep = True
        raw.append((cb, s))
    open_label = "planned" if admitted else "missing"
    counts = dict.fromkeys(COMBO_STATUSES, 0)
    by_class: dict[tuple, dict] = {}
    by_scen: dict[tuple, dict] = {}
    todo: list[Combo] = []
    reasons: dict[str, str] = {}
    tasks: dict[tuple, set] = {}
    for cb, s in raw:
        s = open_label if s == "open" else s
        counts[s] += 1
        by_class.setdefault((cb.alias, cb.model_id), dict.fromkeys(COMBO_STATUSES, 0))[s] += 1
        by_scen.setdefault((cb.alias, cb.model_id, cb.scenario), dict.fromkeys(COMBO_STATUSES, 0))[s] += 1
        if s in ("planned", "missing", "failed"):
            todo.append(cb)
        k = cb.key(cand_id)
        if s in ("failed", "failed_terminal"):
            reasons[f"{cb.predictor}|{cb.model_id}"] = scan.failed[k]["reason"]
        if s == "running":
            tasks.setdefault((cb.alias, cb.model_id, cb.scenario), set()).add(scan.inflight[k])
    if counts["done"] == len(raw):
        status = "finalist_complete"
    elif counts["failed_terminal"]:
        status = "blocked_failed"
    elif counts["planned"] + counts["missing"] + counts["failed"]:
        status = "gaps_open" if (admitted or deep) else "not_started"
    else:
        status = "in_flight"
    return CandCoverage(cand_id, status, admitted, deep, counts, by_class, by_scen, todo, reasons, {k: sorted(v) for k, v in tasks.items()})


def deep_evidence(scan: PredScan, req: Mapping) -> set[str]:
    """Candidates with finalist-only evidence on disk (a required combination that the triage/screen profiles do not produce is done, in flight or failed)."""
    only = {c.row for c in req["combos"]} - req["screen"]
    out: set[str] = set()
    for table in (scan.ok, scan.inflight, scan.failed):
        for (cid, pr, m, sc, sd) in table:
            if (pr, m, sc, sd) in only:
                out.add(cid)
    return out


def rank_priority(rk: Any) -> dict[str, tuple[float, float]]:
    """cand_id -> (tier, rank_position): tier 0 = the ranker's own picks (selected / reserve / provisional) are completed first, then rank order; unknown candidates sort last."""
    out: dict[str, tuple[float, float]] = {}
    if rk is None:
        return out
    for _, r in rk.iterrows():
        pos = _fnum(r.get("rank_position"))
        out[r["cand_id"]] = (0 if any(_truthy(r.get(c)) for c in ("rank_selected", "rank_reserve", "rank_selected_provisional", "rank_selected_exploratory", "rank_reserve_exploratory", "rank_pair_enlarges_set")) else 1, math.inf if pos is None else pos)
    return out


def finalist_overview(cfg: Mapping, state: Mapping, cands: Sequence[Any], rk: Any, scan: PredScan, req: Mapping) -> dict:
    """The finalist work set and its coverage.
    active = candidates admitted earlier (state['finalists']) + candidates whose finalist-only rows appear in a task of an autopilot finalist plan (legacy partial starts, adopted from disk):
    their gaps are filled first and they stay in the set whatever the ranking does later (a started evaluation is never dropped, a lost state file does not lose it);
    new = rank-eligible, promoted candidates that have not been started (admitted only when room remains after all gap-filling)."""
    pc = cfg["predict"]
    lim = {"max_real": int(pc["max_plan_attempts"]), "max_env": int(pc.get("max_environment_retries", 6))}
    by_id = {c.cand_id: c for c in cands}
    registry, promoted = state.get("finalists") or {}, state["promoted"]
    deep = deep_evidence(scan, req)
    legacy = sorted(c for c in deep if c in by_id and c in scan.ap_finalist and c not in registry)           # evaluation started by an autopilot finalist plan: adopted from disk (survives a lost state file)
    legacy_set = set(legacy)
    prio = rank_priority(rk)
    rows: dict[str, CandCoverage] = {c: cand_coverage(c, req, scan, admitted=True, **lim) for c in sorted(by_id) if c in registry or c in legacy_set}
    active = sorted(rows, key=lambda c: (prio.get(c, (2, math.inf)), len(rows[c].todo), c))
    eligible = set(finalist_eligible(rk, cfg)) if rk is not None else set()
    new = sorted((c for c in eligible if c in by_id and c in promoted and c not in rows), key=lambda c: (prio.get(c, (2, math.inf)), c))
    for c in new:
        rows[c] = cand_coverage(c, req, scan, admitted=False, **lim)
    return {"rows": rows, "active": active, "new": new, "legacy": legacy, "eligible": eligible, "prio": prio,
            "registered_unknown": sorted(c for c in registry if c not in by_id), "started_outside_autopilot": sorted(c for c in deep if c in by_id and c not in scan.ap_finalist and c not in registry)}


def _blocks(pairs: set, scenario_order: Sequence[str]) -> list[tuple[tuple[str, ...], tuple[int, ...]]]:
    """Cover a set of missing (scenario, seed) pairs of one (predictor, model) with the fewest EXACT products scenarios x seeds (a job runs every listed seed for every listed scenario,
    so a product that contained a finished pair would re-run it): group the seeds that miss the same scenario set."""
    by_seed: dict[int, set] = {}
    for sc, sd in pairs:
        by_seed.setdefault(int(sd), set()).add(sc)
    by_scen: dict[frozenset, list[int]] = {}
    for sd, scs in sorted(by_seed.items()):
        by_scen.setdefault(frozenset(scs), []).append(sd)
    return [(tuple(s for s in scenario_order if s in scs), tuple(sds)) for scs, sds in by_scen.items()]


def build_finalist_jobs(order: Sequence[str], todo: Mapping[str, Sequence[Combo]], cands_by_id: Mapping[str, Any], req: Mapping, *, stage: str) -> dict:
    """Jobs for exactly the missing combinations (never a done / in-flight / terminally failed one), built by predict.build_plan per (predictor, model, seed set) group in candidate
    priority order, chunked as the profile says. A job runs its seeds for every scenario in a candidate's own `need` list, so candidates with different missing scenarios share a job
    when they miss the same seeds (fewer, fuller GPU tasks) without ever re-running a finished row. job_key = predictor|model|<hash of the job content>: the same work gets the same key."""
    from . import predict

    groups: dict[tuple, dict[str, tuple]] = {}
    for cid in order:
        by_class: dict[tuple, set] = {}
        for cb in todo.get(cid, ()):
            by_class.setdefault((cb.alias, cb.model_id), set()).add((cb.scenario, cb.seed))
        for cls, pairs in sorted(by_class.items(), key=lambda kv: req["class_order"][kv[0]]):
            for scs, sds in _blocks(pairs, req["scenarios"]):          # blocks of one candidate have disjoint seed sets: at most one block per (class, seed set)
                groups.setdefault((cls[0], cls[1], sds), {})[cid] = scs
    rank = {cid: i for i, cid in enumerate(order)}
    jobs: list[dict] = []
    setups: dict[str, Any] = {}
    skipped: list[dict] = []
    for (alias, m, sds), members in groups.items():
        union = [sc for sc in req["scenarios"] if any(sc in scs for scs in members.values())]
        part = predict.build_plan([cands_by_id[c] for c in members], [], profile="finalist", stage=stage, predictors=[alias], models=[m], scenarios=union,
                                  seeds=list(sds) if alias == "boltz2" else None, skip_done=False, name="tmp")
        setups.update(part["receptor_setups"])
        skipped += part["skipped_combinations"]
        for j in part["jobs"]:
            j = dict(j)
            j["need"] = {c["cand_id"]: [sc for sc in union if sc in members[c["cand_id"]]] for c in j["candidates"]}          # each candidate runs ONLY its own missing scenarios
            j["scenarios"] = [sc for sc in union if any(sc in v for v in j["need"].values())]
            j["job_key"] = f"{alias}|{m}|{common.json_hash({'c': [c['cand_id'] for c in j['candidates']], 'n': j['need'], 's': j['scenarios'], 'd': j['seeds']})[:8]}"
            jobs.append(j)
    jobs.sort(key=lambda j: (min(rank[c["cand_id"]] for c in j["candidates"]), req["class_order"][(j["predictor"], j["receptor_model_id"])], j["job_key"]))
    return {"jobs": jobs, "receptor_setups": setups, "skipped_combinations": skipped}


def _overlaps_known(jobs: Sequence[Mapping]) -> dict[str, list[str]]:
    """Defence in depth: a job that would re-run a prediction predict.known_predictions already holds (an ok row, or an unfinished task) is never submitted."""
    from . import predict, schemas as S

    known: dict[str, set] = {}
    bad: dict[str, list[str]] = {}
    for j in jobs:
        pn = j["predictor_name"]
        if pn not in known:
            known[pn] = predict.known_predictions(pn)
        seeds = j["seeds"] if j["predictor"] == "boltz2" else list(j["settings"]["seeds"])[:1]
        hit = [pid for sc, c in predict.job_pairs(j) for sd in seeds for pid in [S.make_prediction_id(c["cand_id"], pn, j["receptor_model_id"], sc, predict.TEMPLATE_RTO, sd)] if pid in known[pn]]
        if hit:
            bad[j["job_key"]] = hit[:3]
    return bad


def _stage_of(cids: Iterable[str], cands_by_id: Mapping[str, Any]) -> str:
    stages = {cands_by_id[c].stage for c in cids if cands_by_id[c].stage}
    return stages.pop() if len(stages) == 1 else "prod"


def plan_finalists(ctx: Ctx, cands: Sequence[Any], rows: Sequence[Mapping]) -> dict:
    """Finalist depth. 1) fill the gaps of every admitted finalist (all required combinations that are not done, running or terminally failed: planned-but-unsubmitted jobs of earlier
    cycles, failed rows within their attempt budget, combinations of a changed profile) in rank order; 2) only when room remains, admit new rank-eligible promoted candidates.
    Submission goes through predict.submit_plan within the task room (predict.finalist.max_outstanding_tasks) and the sbatch budget; the jobs are recomputed every cycle from the disk state,
    so nothing planned is ever lost and nothing done / queued / running is ever submitted again. Normal batched submission consumes no attempt: only failed rows do (cand_coverage)."""
    cfg, st = ctx.cfg, ctx.state
    fc = cfg["predict"]["finalist"]
    out: dict[str, Any] = {}
    rk = None
    try:
        rk = load_rank_table()
    except Exception as e:                                               # noqa: BLE001
        out["rank_table_error"] = f"rank table unreadable: {type(e).__name__}: {e}"[:200]
    if rk is None:
        out["new_candidates"] = "skipped: " + ("rank table unreadable" if "rank_table_error" in out else "no rank table yet")
    req = ctx.cache.get("req") or ctx.cache.setdefault("req", finalist_required())
    scan = scan_prediction_tasks(ctx.qv.names() if ctx.qv is not None and ctx.qv.ok else None, None, resubmits=st.get("orphan_resubmits") or {},
                                 max_resubmits=int(cfg["predict"]["orphan_resubmits_max"]))
    ov = finalist_overview(cfg, st, cands, rk, scan, req)
    by_id = {c.cand_id: c for c in cands}
    registry = st.setdefault("finalists", {})
    gap_ids = [c for c in ov["active"] if ov["rows"][c].todo]
    room = min(int(fc["max_outstanding_tasks"]) - outstanding(ctx, "finalist"), ctx.budget())
    out.update({"required_per_candidate": len(req["combos"]), "active_candidates": len(ov["active"]), "legacy_partial_starts_adopted": len(ov["legacy"]),
                "candidates_with_gaps": len(gap_ids), "eligible_not_admitted": len(ov["new"]), "blocked_failed": sum(1 for c in ov["active"] if ov["rows"][c].status == "blocked_failed"),
                "eligible": len(ov["new"]), "task_room": room})
    if scan.orphans:
        out["orphan_tasks"] = len(scan.orphans)
    if scan.stuck:
        out["stuck_orphan_tasks"] = len(scan.stuck)
    if not ctx.dry:
        for cid in ov["legacy"]:                                         # adopt legacy partial starts: they stay in the work set even if the ranking drops them later
            registry.setdefault(cid, {"admitted_utc": utc_now_iso(), "via": "legacy_disk_evidence"})
    if not gap_ids and not ov["new"]:
        return out
    gap = build_finalist_jobs(gap_ids, {c: ov["rows"][c].todo for c in gap_ids}, by_id, req, stage=_stage_of(gap_ids, by_id)) if gap_ids else {"jobs": [], "receptor_setups": {}, "skipped_combinations": []}
    out["gap_fill_jobs_pending"] = len(gap["jobs"])                      # planned work of admitted finalists that is waiting for room (carried over, recomputed every cycle)
    if room <= 0:
        return out
    new = {"jobs": [], "receptor_setups": {}, "skipped_combinations": []}
    new_ids: list[str] = []
    if rk is not None and len(gap["jobs"]) < room:                       # strict priority: new finalists only when every gap-fill job fits into the room
        new_ids = [c for c in ov["new"] if ov["rows"][c].todo][: int(fc["max_new_candidates_per_cycle"])]       # a candidate that needs no work (complete, or everything in flight elsewhere) must not use up the admission window
        new = build_finalist_jobs(new_ids, {c: ov["rows"][c].todo for c in new_ids}, by_id, req, stage=_stage_of(new_ids, by_id))
    elif ov["new"]:
        out["new_candidates"] = f"deferred: {len(gap['jobs'])} gap-fill job(s) fill the room of {room}"
    jobs = gap["jobs"] + new["jobs"]
    bad = _overlaps_known(jobs)                                          # defence in depth over ALL planned jobs: an overlapping job is dropped and the next job takes its slot (it must not eat the room every cycle)
    if bad:
        ctx.anomalies.append(f"finalist: {len(bad)} job(s) would re-run predictions that are already known (done or unfinished) and were NOT submitted: {sorted(bad)[:3]}")
        out["skipped_known_overlap"] = bad
    sel = [j for j in jobs if j["job_key"] not in bad][:room]
    if not sel:
        out["planned_jobs"] = 0
        return out
    if not ctx.dry and BREAKER["tripped"]:                               # an earlier sbatch call of this cycle was answered with a rate limit: nothing is written, created or admitted
        out["submit_blocked"] = BREAKER["tripped"]
        return out
    sel = sorted(sel, key=lambda j: j["job_key"])                       # stable task slots: a plan id names exactly this job set
    pids = sorted({c["cand_id"] for j in sel for c in j["candidates"]})
    plan = {"schema": "predict_plan/v1", "profile": "finalist", "stage": _stage_of(pids, by_id), "predictors": [a for a in dict.fromkeys(a for a, _ in req["classes"]) if any(j["predictor"] == a for j in sel)],
            "receptor_models": sorted({j["receptor_model_id"] for j in sel}), "scenarios": list(req["scenarios"]), "template_mode": "receptor_template_only", "n_candidates": len(pids), "n_jobs": len(sel),
            "n_planned_prediction_rows": sum(len(v) * len(j["seeds"]) for j in sel for v in j["need"].values()), "skipped_combinations": gap["skipped_combinations"] + new["skipped_combinations"],
            "cheap_check_rejections": [], "jobs": sel, "receptor_setups": {**gap["receptor_setups"], **new["receptor_setups"]}, "created_utc": utc_now_iso()}
    plan["plan_id"] = plan_name("finalist", [j["job_key"] for j in sel])
    sel_keys = {j["job_key"] for j in sel}
    carried = [j for j in jobs if j["job_key"] not in sel_keys]
    plan["carried_over"] = [{"job_key": j["job_key"], "predictor": j["predictor_name"], "receptor_model_id": j["receptor_model_id"], "scenarios": j["scenarios"], "seeds": j["seeds"],
                             "cand_ids": [c["cand_id"] for c in j["candidates"]], "n_rows": sum(len(v) * len(j["seeds"]) for v in j["need"].values())} for j in carried]       # audit record only: recomputed next cycle, never executed from here
    new_keys = {j["job_key"] for j in new["jobs"]}
    out.update({"plan_id": plan["plan_id"], "planned_candidates": len(pids), "n_jobs": len(sel), "n_planned_rows": plan["n_planned_prediction_rows"], "submitting_job_keys": [j["job_key"] for j in sel],
                "gap_fill_jobs_submitting": sum(1 for j in sel if j["job_key"] not in new_keys), "new_candidate_jobs_submitting": sum(1 for j in sel if j["job_key"] in new_keys),
                "jobs_carried_over_to_later_cycles": len(jobs) - len(sel)})
    plan_file = None if ctx.dry else _save_plan_file(plan)             # the plan file exists BEFORE anything is submitted (crash safety; the run also keeps its own plan.json)
    try:
        rep = _submit_plan(plan, [j["job_key"] for j in sel], ctx.dry)
    except Exception as e:                                               # noqa: BLE001 - tasks may exist already: they are in flight on disk and recovered next cycle
        out["submit_error"] = f"{type(e).__name__}: {e}"[:300]
        ctx.anomalies.append(f"finalist submit_plan raised {out['submit_error']}")
        rep = {"tasks": []}
    states = [t.get("state") for t in rep.get("tasks", [])]
    out["submit_states"] = {s: states.count(s) for s in set(states)}
    ctx.submits_used += states.count("submitted")
    if rep.get("breaker"):
        out["submit_blocked"] = rep["breaker"]
    if not ctx.dry:
        st["plans"][plan["plan_id"]] = {"profile": "finalist", "utc": utc_now_iso(), "n_candidates": len(pids), "n_jobs": len(sel), "job_keys_submitted": [j["job_key"] for j in sel],
                                        "job_keys_carried_over": [j["job_key"] for j in carried], "plan_file": plan_file}
        if rep.get("breaker"):                                           # abandoned by the rate-limit breaker: tasks created so far are adopted from disk by the next cycle (legacy path), nothing is admitted blindly
            st["plans"][plan["plan_id"]]["breaker"] = rep["breaker"]
        else:
            admitted = sorted({c["cand_id"] for j in sel if j["job_key"] in new_keys for c in j["candidates"]})
            for cid in admitted:
                registry.setdefault(cid, {"admitted_utc": utc_now_iso(), "via": "eligible_promoted", "plan_id": plan["plan_id"]})
            out["admitted_now"] = len(admitted)
    return out


def summarise_overview(ov: Mapping, req: Mapping) -> dict:
    """Counts for the status report: the work set = admitted (active) finalists + rank-eligible promoted candidates that are not admitted yet; 'started deep checks' = any finalist-only
    required row done / in flight / failed (whoever submitted it); 'complete' = every required row has an ok row."""
    rows = ov["rows"]
    by_status = {s: 0 for s in FINALIST_STATUSES}
    tot = dict.fromkeys(COMBO_STATUSES, 0)
    for cid in ov["active"]:
        for k, v in rows[cid].counts.items():
            tot[k] += v
    for cid in list(ov["active"]) + list(ov["new"]):
        by_status[rows[cid].status] += 1
    n_active = len(ov["active"])
    return {"required_per_candidate": len(req["combos"]), "definition": describe_required(req), "not_applicable": req["not_applicable"],
            "active": n_active, "legacy_partial_starts_adopted": len(ov["legacy"]), "eligible_not_admitted": len(ov["new"]),
            "eligible_not_admitted_with_rows_from_other_plans": sum(1 for c in ov["new"] if rows[c].deep_started),
            "rank_eligible_total": len(ov["eligible"]),
            "by_status": by_status, "started_deep_checks": sum(1 for c in rows if rows[c].deep_started), "complete": by_status["finalist_complete"],
            "combinations_over_active": {**tot, "required": n_active * len(req["combos"])},
            "registered_not_in_candidates": ov["registered_unknown"], "started_outside_autopilot": len(ov["started_outside_autopilot"])}


def coverage_tables(ov: Mapping, req: Mapping, cands_by_id: Mapping[str, Any], rk: Any, state: Mapping) -> tuple[str, str]:
    """(finalist_coverage.tsv, finalist_coverage_detail.tsv): one row per finalist-eligible / in-progress candidate (counts done/running/planned/failed/missing per required (predictor,
    receptor model) class and a finalist_status), and one row per candidate x predictor x receptor model x terminal scenario."""
    rows, prio = ov["rows"], ov["prio"]
    info: dict[str, tuple] = {}
    if rk is not None:
        sub = rk[rk["cand_id"].isin(set(rows))]
        for _, r in sub.iterrows():
            info[r["cand_id"]] = (_fnum(r.get("rank_position")), pareto_layer(r.get("rank_pareto_front")))
    cls = req["classes"]
    head = (["cand_id", "family", "finalist_status", "deep_checks", "admitted", "promoted", "eligible_now", "rank_tier", "rank_position", "rank_pareto_front", "n_required", "n_done", "n_running",
             "n_planned", "n_failed", "n_failed_terminal", "n_missing"] + [f"{class_label(req, c)}[d/r/p/f/m]" for c in cls] + ["gaps", "last_failure"])

    def fmt(v: Any) -> str:
        return "" if v is None else (str(int(v)) if isinstance(v, float) and v == int(v) else str(v))

    order = sorted(rows, key=lambda c: (_STATUS_ORDER[rows[c].status], prio.get(c, (2, math.inf)), c))
    lines = ["\t".join(head)]
    detail = ["\t".join(["cand_id", "predictor", "model_id", "scenario", "n_required", "done", "running", "planned", "failed", "failed_terminal", "missing", "inflight_tasks"])]
    for cid in order:
        r = rows[cid]
        pos, layer = info.get(cid, (None, None))
        cells, gaps = [], []
        for c in cls:
            b = r.by_class[c]
            cells.append(f"{b['done']}/{b['running']}/{b['planned']}/{b['failed'] + b['failed_terminal']}/{b['missing']}")
            rest = {k: v for k, v in b.items() if k != "done" and v}
            if rest:
                gaps.append(class_label(req, c) + ":" + ",".join(f"{k}={v}" for k, v in rest.items()))
        started = "complete" if r.status == "finalist_complete" else ("started" if r.deep_started else "not_started")
        tier = {0: "ranker_pick", 1: "ranked"}.get(prio[cid][0], "") if cid in prio else ""
        lines.append("\t".join([cid, fmt(getattr(cands_by_id.get(cid), "family", "")), r.status, started, str(bool(r.admitted)).lower(), str(cid in state["promoted"]).lower(),
                                str(cid in ov["eligible"]).lower(), tier, fmt(pos), fmt(layer), str(len(req["combos"])), str(r.counts["done"]),
                                str(r.counts["running"]), str(r.counts["planned"]), str(r.counts["failed"] + r.counts["failed_terminal"]), str(r.counts["failed_terminal"]),
                                str(r.counts["missing"])] + cells + ["; ".join(gaps), "; ".join(f"{k}: {v}" for k, v in sorted(r.reasons.items()))[:300].replace("\t", " ").replace("\n", " ")]))
        for (alias, m, sc), b in sorted(r.by_scenario.items(), key=lambda kv: (req["class_order"][(kv[0][0], kv[0][1])], req["scenarios"].index(kv[0][2]))):
            detail.append("\t".join([cid, req["pred_names"][alias], m, sc, str(sum(b.values())), str(b["done"]), str(b["running"]), str(b["planned"]), str(b["failed"]), str(b["failed_terminal"]),
                                     str(b["missing"]), ",".join(r.tasks.get((alias, m, sc), []))]))
    return "\n".join(lines) + "\n", "\n".join(detail) + "\n"


def finalist_coverage_report(ctx: Ctx | None = None, *, cfg: Mapping | None = None, state: Mapping | None = None, cands: Sequence[Any] | None = None, names: Iterable[str] | None = None) -> dict:
    """Read-only: coverage of the finalist work set from the current disk state (used by the status step after the cycle's submissions, and by `glp1r autopilot coverage`)."""
    cfg = cfg or ctx.cfg
    state = state if state is not None else ctx.state
    if cands is None:
        cands = (ctx.cache.get("cands") if ctx is not None else None)
        if cands is None:
            cands = read_accepted_candidates(cfg)[0]
    try:
        rk = load_rank_table()
    except Exception:                                                    # noqa: BLE001
        rk = None
    req = (ctx.cache.get("req") or ctx.cache.setdefault("req", finalist_required())) if ctx is not None else finalist_required()
    if names is None and ctx is not None and ctx.qv is not None and ctx.qv.ok:
        names = ctx.qv.names()
    scan = scan_prediction_tasks(names, None, resubmits=state.get("orphan_resubmits") or {}, max_resubmits=int(cfg["predict"]["orphan_resubmits_max"]))
    ov = finalist_overview(cfg, state, cands, rk, scan, req)
    main, detail = coverage_tables(ov, req, {c.cand_id: c for c in cands}, rk, state)
    return {"summary": summarise_overview(ov, req), "tsv": main, "detail_tsv": detail, "overview": ov, "req": req, "scan": scan}


# ===================================================================================================================== e: cluster / merge / rank
def _cluster_cmd(tag: str, cfg: Mapping) -> list[str]:
    ps = cfg["predict"]["principal_stratum"]
    return [sys.executable, "-m", "glp1r_design.predict", "cluster", "--candidates", str(paths.ROOT / cfg["predict"]["candidate_run_glob"]),
            "--predictions", str(paths.ROOT / "runs/*/tasks/pred_*/predictions.tsv"), "--model-id", ps["model_id"], "--scenario", ps["terminal_scenario"],
            "--predictor", ps["predictor"], "--tag", tag]


def _run_cluster(cmd: list[str], timeout: float) -> tuple[int, str]:
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(paths.ROOT), env={**os.environ, "PYTHONNOUSERSITE": "1"})
    return cp.returncode, (cp.stdout + cp.stderr)[-600:]


def _merge_ledger() -> Any:
    from . import ledger

    return ledger.merge_all(include_ranking=False)


def _rank_to(dirpath: Path) -> dict:
    from . import rank
    from .schemas import Layout

    class _ApLayout(Layout):
        ledger = property(lambda s, d=dirpath: d)

    res = rank.run_ranking(mode_requested="mechanism_hypothesis", force_hypothesis=True, merge_first=False, merge_after=False, write=False)
    rank.write_ranking(_ApLayout(paths.ROOT), res)
    return res.report["counts"] | {"mode": res.report["mode"], "mode_label": res.report.get("mode_label")}


def _archive_stale_cluster_files(keep_tag: str, cfg: Mapping) -> list[str]:
    """Cluster ids (pose/backbone) are numbered per clustering run: only the CURRENT evidence file may stay in ledger/evidence, otherwise the ledger
    (last sorted path wins per candidate) mixes id spaces from different runs and corrupts the diversity caps. Older files are moved, never deleted."""
    ev = paths.LEDGER / "evidence"
    arch = paths.LEDGER / "evidence_archive" / "clusters"
    prefix = f"clusters_{cfg['cluster']['tag_prefix']}_"
    moved: list[str] = []
    if not ev.exists():
        return moved
    for f in sorted(ev.glob(prefix + "*")):
        if f.name.startswith(f"clusters_{keep_tag}."):
            continue
        arch.mkdir(parents=True, exist_ok=True)
        os.replace(f, arch / f.name)
        moved.append(f.name)
    return moved


def _recluster_deferral(ccfg: Mapping, last: Mapping, n_now: int, now: float) -> str | None:
    """Clustering is roughly quadratic in the number of evaluated candidates (about 30 min at 12,000), so the autopilot may re-cluster only when the evaluated set has grown by
    `recluster_min_new_fraction` since the last clustering or the last clustering is older than `recluster_max_age_s`; otherwise it merges and ranks with the last cluster evidence.
    Both keys must be present to defer (absent = the old behaviour: re-cluster whenever the evaluated set changes). Returns the reason string when this cycle must NOT re-cluster."""
    frac, max_age = ccfg.get("recluster_min_new_fraction"), ccfg.get("recluster_max_age_s")
    if frac is None or max_age is None or not last.get("tag") or not last.get("n"):
        return None
    t = slurm.iso_to_epoch(last.get("utc"))
    if t is None:
        return None                                                      # unreadable timestamp: never defer on a guess
    age = now - t
    grown = (n_now - int(last["n"])) / float(last["n"])
    if age >= float(max_age) or grown >= float(frac):
        return None
    return f"{n_now - int(last['n']):+d} evaluated candidates ({grown:+.1%}) and {age / 3600.0:.1f} h since the last clustering; thresholds +{float(frac):.0%} / {float(max_age) / 3600.0:.1f} h"


def step_cluster_rank(ctx: Ctx) -> dict:
    cfg, st = ctx.cfg, ctx.state
    out: dict[str, Any] = {}
    if not ctx.guards["eval_open"]:
        return out
    accepted = {c.cand_id for c in read_accepted_candidates(cfg)[0]}
    evaluated = sorted({r["cand_id"] for r in load_prediction_rows() if r["cand_id"] in accepted and r.get("status") == "ok" and in_principal(r, cfg["predict"]["principal_stratum"])})
    sig = hkey(",".join(evaluated))[:12]
    out["n_evaluated_principal"] = len(evaluated)
    if not evaluated:
        out["skipped"] = "no evaluated production candidates yet"
        return out
    defer = None if ctx.dry else _recluster_deferral(cfg["cluster"], st["cluster"], len(evaluated), ctx.now)
    if st["cluster"].get("sig") != sig and defer:
        out["cluster"] = {"deferred": defer, "tag": st["cluster"].get("tag")}
        ctx.anomalies.append(f"clustering deferred ({defer}): candidates added since the last clustering have no cluster labels in the autopilot views; the final selection re-clusters first")
    elif st["cluster"].get("sig") != sig:
        if len(evaluated) > int(cfg["cluster"]["max_inprocess_candidates"]):
            out["cluster"] = {"skipped": f"{len(evaluated)} candidates > max_inprocess_candidates; run `glp1r predict cluster` as a CPU job"}
            ctx.anomalies.append(out["cluster"]["skipped"])
        elif ctx.dry:
            out["cluster"] = {"would_run": True}
        else:
            tag = f"{cfg['cluster']['tag_prefix']}_{cfg['predict']['principal_stratum']['model_id']}_{sig}"
            rc, tail = _run_cluster(_cluster_cmd(tag, cfg), float(cfg["cluster"]["timeout_s"]))
            out["cluster"] = {"tag": tag, "rc": rc, "tail": tail if rc else ""}
            if rc == 0:
                st["cluster"] = {"sig": sig, "tag": tag, "utc": utc_now_iso(), "n": len(evaluated)}
                out["cluster"]["archived_stale"] = _archive_stale_cluster_files(tag, cfg)
            else:
                ctx.anomalies.append(f"predict cluster rc={rc}")
    else:
        out["cluster"] = {"unchanged": True, "tag": st["cluster"].get("tag")}
        if st["cluster"].get("tag") and not ctx.dry:
            moved = _archive_stale_cluster_files(st["cluster"]["tag"], cfg)    # idempotent clean-up of files left by earlier cycles
            if moved:
                out["cluster"]["archived_stale"] = moved
    if ctx.dry:
        out["merge"] = {"would_run": True}
        return out
    mres = _merge_ledger()
    out["merge"] = {"counts": getattr(mres, "counts", None)}
    ledger_sig = common.sha256_file(paths.LEDGER / "ledger_state.json") if (paths.LEDGER / "ledger_state.json").exists() else None
    if ledger_sig and st["rank"].get("ledger_sig") != ledger_sig:
        out["rank"] = _rank_to(_p(cfg["rank"]["out_dir"]))
        st["rank"] = {"ledger_sig": ledger_sig, "utc": utc_now_iso(), "counts": out["rank"]}
    else:
        out["rank"] = {"unchanged": True}
    return out


# ===================================================================================================================== f: novelty
def shortlist_ids(cfg: Mapping, state: Mapping) -> list[str]:
    rk = load_rank_table()
    if rk is None:
        return []
    n = int(cfg["novelty"]["shortlist_top_n"])
    max_layer = _max_layer(cfg["novelty"], "shortlist_pareto_max_layer")
    ids = []
    flags_cols = [c for c in ("rank_selected", "rank_reserve", "rank_selected_provisional", "rank_selected_exploratory", "rank_reserve_exploratory", "rank_pair_enlarges_set") if c in rk.columns]          # boolean flags
    for _, r in rk.iterrows():
        pos = _fnum(r.get("rank_position"))
        if any(_truthy(r.get(c)) for c in flags_cols) or on_pareto_front(r.get("rank_pareto_front"), max_layer) or (pos is not None and 1 <= pos <= n):   # the front is a numeric layer, not a flag
            ids.append(r["cand_id"])
    if cfg["novelty"].get("require_screen_promotion", True):
        ids = [i for i in ids if i in state["promoted"]]
    return sorted(ids)


def _structure_manifest(ids: Sequence[str], cfg: Mapping) -> list[dict]:
    """One principal-stratum structure per candidate: the first ok row (sorted by prediction_id)."""
    best: dict[str, dict] = {}
    for r in load_prediction_rows():
        if r["cand_id"] in ids and r.get("status") == "ok" and in_principal(r, cfg["predict"]["principal_stratum"]) and r.get("structure_path"):
            if r["cand_id"] not in best or r["prediction_id"] < best[r["cand_id"]]["prediction_id"]:
                best[r["cand_id"]] = r
    return [{"cand_id": c, "path": str(paths.ROOT / r["structure_path"]) if not os.path.isabs(r["structure_path"]) else r["structure_path"], "chain": r.get("designed_chain_id", ""),
             "label": "boltz2_mature_6X18"} for c, r in sorted(best.items()) if Path(r["structure_path"] if os.path.isabs(r["structure_path"]) else paths.ROOT / r["structure_path"]).exists()]


def _novelty_dir(cfg: Mapping, now: float) -> Path:
    date = time.strftime("%Y%m%d", time.gmtime(now))
    base = cfg["novelty"]["run_dir_prefix"].format(date=date)
    n = 1
    while _p(f"{base}{n:03d}").exists():
        n += 1
    return _p(f"{base}{n:03d}")


def _run_novelty(cands_tsv: Path, manifest: Path, out: Path, shards: int) -> tuple[int, str]:
    cmd = [sys.executable, "-m", "glp1r_design.cli", "novelty", "run", "--candidates", str(cands_tsv), "--structures", str(manifest), "--out", str(out), "--submit", "--shards", str(shards)]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=str(paths.ROOT), env={**os.environ, "PYTHONNOUSERSITE": "1"})
    return cp.returncode, (cp.stdout + cp.stderr)[-800:]


def step_novelty(ctx: Ctx) -> dict:
    cfg, st, nv = ctx.cfg, ctx.state, ctx.cfg["novelty"]
    out: dict[str, Any] = {"enabled": bool(nv.get("enabled"))}
    if not nv.get("enabled") or not ctx.guards["eval_open"]:
        return out
    sl = shortlist_ids(cfg, st)
    new = [i for i in sl if i not in set(st["novelty"]["done_ids"])]
    out.update({"shortlist": len(sl), "new_since_last_run": len(new), "M": int(nv["min_new_shortlist"])})
    runs = st["novelty"]["runs"]
    if runs:
        last = runs[-1]
        age_h = (ctx.now - last["epoch"]) / 3600.0
        done = (_p(last["out"]) / "novelty_results.tsv").exists()
        if not done and age_h < float(nv["min_hours_between_runs"]) * 4:
            out["waiting_for_previous_run"] = last["out"]
            return out
        if age_h < float(nv["min_hours_between_runs"]):
            out["too_soon_hours"] = round(age_h, 2)
            return out
    if len(new) < int(nv["min_new_shortlist"]):
        return out
    mani = _structure_manifest(new, cfg)
    have = {m["cand_id"] for m in mani}
    new = [i for i in new if i in have]
    out["with_structures"] = len(new)
    if len(new) < int(nv["min_new_shortlist"]):
        return out
    if ctx.dry:
        out["would_run"] = len(new)
        return out
    from . import ledger

    tab = ledger.candidate_input_table(ledger.load_ledger(verify=True).candidates)
    tab = tab[tab["cand_id"].isin(new)]
    odir = _novelty_dir(cfg, ctx.now)
    odir.mkdir(parents=True)
    import csv

    cands_tsv, man_tsv = odir / "candidates.tsv", odir / "structures_manifest.tsv"
    atomic_write_text(cands_tsv, tab.to_csv(sep="\t", index=False))
    with open(man_tsv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cand_id", "path", "chain", "label"], delimiter="\t")
        w.writeheader()
        w.writerows([m for m in mani if m["cand_id"] in new])
    rc, tail = _run_novelty(cands_tsv, man_tsv, odir / "novelty", int(nv["shards"]))
    out["run"] = {"out": str(odir / "novelty"), "rc": rc, "n": len(new), "tail": tail if rc else ""}
    if rc == 0:
        runs.append({"out": str((odir / "novelty").relative_to(paths.ROOT)), "epoch": ctx.now, "utc": utc_now_iso(), "cand_ids": new})
        st["novelty"]["done_ids"] = sorted(set(st["novelty"]["done_ids"]) | set(new))
        ctx.decisions.append({"stage": "prod", "decision": "note", "rationale": f"autopilot submitted novelty screening for {len(new)} new shortlist candidates (CPU Slurm jobs; DIAMOND stage batched).",
                              "counts": {"n_candidates": len(new)}, "evidence": [str((odir / "novelty").relative_to(paths.ROOT))]})
    else:
        ctx.anomalies.append(f"novelty run rc={rc}")
    return out


# ===================================================================================================================== g: status
def funnel(cfg: Mapping, state: Mapping) -> dict:
    """Per recipe (and family) from the raw per-task tables of production generation tasks: lineages -> early filter pass -> sequences; plus depth reached (triaged/promoted/...)."""
    per: dict[str, dict] = {}
    cand_recipe: dict[str, str] = {}
    for td in sorted(paths.RUNS.glob("*_prod_*/tasks/*")):
        if _task_state(td) != "done" or not (td / "task.json").exists() or not (td / "early_filter.tsv").exists():
            continue
        try:
            tj = read_json(td / "task.json")
            ef = read_tsv(td / "early_filter.tsv")
        except (OSError, ValueError):
            continue
        rid = tj.get("recipe_id") or td.name
        e = per.setdefault(rid, {"family": tj.get("family"), "variant": tj.get("variant"), "tasks_done": 0, "lineages": 0, "early_pass": 0, "sequences": set(), "parents": set(), "early_pass_by_task": []})
        e["tasks_done"] += 1
        e["lineages"] += len(ef)
        npass = sum(1 for r in ef if _bool(r.get("geom_early_pass")) is True)
        e["early_pass"] += npass
        e["early_pass_by_task"].append(npass / len(ef) if ef else None)
        par = ((tj.get("stage2") or {}).get("parent") or {}).get("parent_lineage_id")
        if par:
            e["parents"].add(par)
        if (td / "candidates.tsv").exists():
            try:
                for r in read_tsv(td / "candidates.tsv"):
                    if _bool(r.get("is_control")) is not True and r.get("cand_id"):
                        e["sequences"].add(r["cand_id"])
                        cand_recipe[r["cand_id"]] = rid
            except (OSError, ValueError):
                pass
    rows = load_prediction_rows()
    prin = principal_rows_by_cand(rows, cfg)
    tri = {c for c, rr in prin.items() if any(r.get("status") == "ok" for r in rr)}
    prom = set(state["promoted"])
    for rid, e in per.items():
        seqs = e["sequences"]
        e["n_sequences"] = len(seqs)
        e["triaged"] = len(seqs & tri)
        e["promoted"] = len(seqs & prom)
        e["independent_root_lineages"] = len(e["parents"]) if e["parents"] else e["lineages"]
        e["sequences"], e["parents"] = None, len(e["parents"])
    return per


def gpu_hours_by_stage() -> dict:
    f = slurm.accounting_tsv()
    out: dict[str, float] = {}
    if not f.exists():
        return {"unknown": None}
    try:
        for r in read_tsv(f):
            v = _num(r.get("gpu_hours"))
            if v is None:
                continue
            k = f"{r.get('stage') or '?'}:{'evaluation' if str(r.get('recipe_id', '')).startswith('pred_') else (r.get('backend') or '?')}"
            out[k] = out.get(k, 0.0) + v
    except (OSError, ValueError):
        return {"unreadable": None}
    return {k: round(v, 2) for k, v in sorted(out.items())}


def render_status(ctx: Ctx, rep: Mapping) -> str:
    cfg, st = ctx.cfg, ctx.state
    dl, q, g = ctx.dl, ctx.quota, ctx.guards
    L = ["# Autopilot status", "", f"Generated {utc_now_iso()} by `glp1r autopilot cycle` (computational screening state; nothing here is experimental evidence; promotion = 'worth more compute').", ""]
    L += ["## Clock and guards",
          f"* Deadline {dl.get('deadline_utc')} ({dl.get('hours_to_deadline')} h left); generation freeze {dl.get('freeze_utc')} ({dl.get('hours_to_freeze')} h left); frozen={dl.get('frozen')}; past_deadline={dl.get('past_deadline')}",
          f"* New generation allowed: **{g['gen_open']}** ({', '.join(g['gen_block_reasons']) or 'no blocking reason'}); evaluation/novelty/rank allowed: {g['eval_open']}",
          (f"* Quota {q.get('fileset')}: {q['used_gib']:.0f}/{q['quota_gib']:.0f} GiB = {100 * q['bytes_fraction']:.2f}% (stop NEW generation at {100 * cfg['guards']['max_bytes_fraction']:.1f}%); files {q['files']:,}/{q['file_limit']:,} = "
           f"{100 * q['files_fraction']:.1f}% (stop at {100 * cfg['guards']['max_files_fraction']:.0f}%)") if q.get("ok") else f"* Quota UNREADABLE: {q.get('error')} (new generation blocked)",
          f"* Queue: {len(ctx.qv.rows) if ctx.qv is not None else 'n/a'} job(s) of this user in squeue; outstanding prediction tasks triage/screen/finalist = "
          + "/".join(str(outstanding(ctx, p)) for p in ("triage", "screen", "finalist"))
          + f"; runnable outstanding stage-2 tasks = {rep.get('steps', {}).get('stage2', {}).get('outstanding_stage2_tasks', 'n/a')} (cap for new autopilot recipes {cfg['stage2']['max_outstanding_stage2_tasks']}; "
          + "stopped / needs_diagnosis / stale tasks are not counted: " + (", ".join(f"{k}={v}" for k, v in sorted((rep.get('steps', {}).get('stage2', {}).get('stage2_backlog') or {}).get('not_runnable', {}).items())) or "none") + ")", ""]
    L += ["## Funnel (production generation tasks; denominators are independent root lineages where stated)",
          "| recipe | family | variant | tasks done | lineages | early-filter pass | sequences | independent root lineages | triaged | promoted to screen |", "|---|---|---|---|---|---|---|---|---|---|"]
    fn = rep.get("funnel", {})
    for rid, e in sorted(fn.items()):
        L.append(f"| {rid} | {e['family']} | {e['variant']} | {e['tasks_done']} | {e['lineages']} | {fmt_rate(e['early_pass'], e['lineages'])} | {e['n_sequences']} | {e['independent_root_lineages']} | {e['triaged']} | {e['promoted']} |")
    if not fn:
        L.append("| (no finished production generation task yet) | | | | | | | | | |")
    L += ["", "Stage-2 lineages are extensions of fixed tips: their independent root lineages are the distinct parent tips, never the number of staged chains.", ""]
    s2 = {k: v for k, v in st["stage2"].items()}
    L += ["## Stage 2 (autopilot selection views)"] + ([f"* parent {k}: status {v.get('status')}, plan {json.dumps(v.get('plan'))}" for k, v in sorted(s2.items())] or ["* none yet"]) + [""]
    pr = rep.get("steps", {}).get("predict", {})
    tri = pr.get("triage", {})
    L += ["## Prediction cascade and promotion gate",
          f"* accepted candidates {pr.get('accepted_candidates')}; triaged (principal stratum rows) {tri.get('n_with_principal_rows')}; passing every predeclared criterion {tri.get('n_pass_all')}; promoted in total {tri.get('n_promoted_total')}",
          "* promotion rule (predeclared): " + ", ".join(f"{k}={v}" for k, v in cfg["promotion"].items() if k not in ("geometry_criteria_source", "discrimination_report")),
          "* the gate is NOT tightened silently: per-criterion triage pass fractions (how discriminating is it?):"]
    disc = (tri.get("discrimination") or {}).get("by_family", {})
    for scope, d in sorted(disc.items()):
        L.append(f"  * {scope}: n={d['n']}, all criteria pass {fmt_rate(d['all_pass'], d['n'])}; " + "; ".join(f"{k} {c['pass']}/{c['n']} (missing {c['missing']})" for k, c in d["criteria"].items())
                 + "; descriptive only (NOT applied) -- candidates that would pass all others if this criterion were dropped: " + ", ".join(f"{k}={v}" for k, v in d.get("all_pass_if_criterion_were_dropped", {}).items()))
    if not disc:
        L.append("  * (no triage result yet)")
    fcov = rep.get("finalist_coverage")
    fp = pr.get("finalist_plan", {})
    if fcov:
        bs, ca = fcov["by_status"], fcov["combinations_over_active"]
        L += ["", "## Finalist coverage (explicit required combinations; computational screening state only)",
              f"* required per finalist (configs/predict.yaml profiles.finalist): {fcov['definition']}",
              f"* work set: {fcov['active']} admitted finalists (adopted from disk this cycle: {fcov['legacy_partial_starts_adopted']}) + {fcov['eligible_not_admitted']} rank-eligible promoted candidates not admitted yet "
              f"({fcov['eligible_not_admitted_with_rows_from_other_plans']} of them already have finalist rows from other plans); {fcov['rank_eligible_total']} candidates are rank-eligible in total",
              f"* started deep checks (any finalist-only required row done / in flight / failed): {fcov['started_deep_checks']}; complete (every required combination has an ok row): {bs['finalist_complete']}",
              f"* status of the work set: complete {bs['finalist_complete']}, in flight only {bs['in_flight']}, gaps open (planned / failed-retry, to be submitted) {bs['gaps_open']}, blocked (attempts exhausted) {bs['blocked_failed']}, not started {bs['not_started']}",
              f"* combinations over the admitted finalists: done {ca['done']}, running {ca['running']}, planned (carried over) {ca['planned']}, failed {ca['failed']} (+ {ca['failed_terminal']} exhausted), missing {ca['missing']} of {ca['required']}",
              (f"* this cycle: {fp.get('gap_fill_jobs_submitting', 0)} gap-fill job(s) + {fp.get('new_candidate_jobs_submitting', 0)} new-candidate job(s) submitted (task room {fp.get('task_room')}); "
               f"{fp.get('jobs_carried_over_to_later_cycles', 0)} job(s) carried over to later cycles") if fp else "* this cycle: finalist planning did not run",
              "* files: `reports/finalist_coverage.tsv` (one row per candidate; cells d/r/p/f/m = done/running/planned/failed/missing rows per predictor|model class) and `reports/finalist_coverage_detail.tsv` (per scenario)"]
    L += ["", "## GPU-hours by stage (all attempts, from ledger/accounting.tsv)", ", ".join(f"{k}: {v}" for k, v in rep.get("gpu_hours", {}).items()) or "unknown", ""]
    L += ["## This cycle"] + [f"* {name}: {s.get('status')} ({s.get('seconds')} s)" + (f" -- {s.get('error')}" if s.get("error") else "") for name, s in rep.get("steps", {}).items()]
    L += ["", f"* sbatch calls this cycle: {ctx.submits_used}/{ctx.max_submit}"]
    if ctx.anomalies:
        L += ["", "## Anomalies"] + [f"* {a}" for a in ctx.anomalies]
    L += ["", "## Next cycle will", f"* in ~{cfg['cycle']['interval_s']} s: re-sync, extend finished stage-1 runs (if generation open), plan/submit triage (cap {cfg['predict']['triage']['max_new_candidates_per_cycle']} candidates, "
          f"{cfg['predict']['triage']['max_outstanding_tasks']} outstanding tasks), promote by the rule above, fill the gaps of the admitted finalists (required combinations not done / queued / running), then admit up to "
          f"{cfg['predict']['finalist']['max_new_candidates_per_cycle']} new rank-eligible finalists if task slots remain, rank (mechanism_hypothesis) into `{cfg['rank']['out_dir']}/`, run novelty when >= {cfg['novelty']['min_new_shortlist']} new shortlist candidates exist.",
          "* never exports, never edits submission/; stop with `touch ledger/autopilot.stop`.", ""]
    return "\n".join(L)


def anomaly_checks(ctx: Ctx, fn: Mapping) -> None:
    sc = ctx.cfg["status"]
    for rid, e in fn.items():
        rates = [x for x in e["early_pass_by_task"] if x is not None]
        if len(rates) >= 4:
            med = sorted(rates[:-1])[len(rates[:-1]) // 2]
            if med > 0 and rates[-1] < float(sc["acceptance_drift_ratio"]) * med:
                ctx.anomalies.append(f"acceptance drift: last done task of {rid} early-pass {rates[-1]:.3f} < {sc['acceptance_drift_ratio']} x median {med:.3f}")
    try:
        rows = read_tsv(slurm.jobs_tsv())[-20:]
        bad = [r for r in rows if r.get("state") in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL")]
        if len(rows) >= 10 and len(bad) / len(rows) > float(sc["failure_burst_threshold"]):
            ctx.anomalies.append(f"failure burst: {len(bad)}/{len(rows)} of the last jobs failed")
    except (OSError, ValueError):
        pass


def coverage_paths(cfg: Mapping) -> tuple[Path, Path]:
    sc = cfg["status"]
    return _p(sc.get("finalist_coverage_tsv", "reports/finalist_coverage.tsv")), _p(sc.get("finalist_coverage_detail_tsv", "reports/finalist_coverage_detail.tsv"))


def step_status(ctx: Ctx) -> dict:
    fn = funnel(ctx.cfg, ctx.state)
    anomaly_checks(ctx, fn)
    ctx.report["funnel"] = fn
    ctx.report["gpu_hours"] = gpu_hours_by_stage()
    cov_files = None
    try:                                                                  # a failing coverage report must never stop the status report
        cov = finalist_coverage_report(ctx)
        ctx.report["finalist_coverage"] = cov["summary"]
        if cov["summary"]["by_status"]["blocked_failed"]:
            ctx.anomalies.append(f"{cov['summary']['by_status']['blocked_failed']} finalist candidate(s) have required combinations whose attempts are exhausted (see the coverage table); an operator must diagnose")
        stuck = sorted(cov["scan"].stuck)
        if stuck:
            ctx.anomalies.append(f"{len(stuck)} prediction task(s) are unfinished with neither a queue job nor an open ledger job and have used their resubmissions (their rows are reported failed and "
                                 f"they no longer hold a task slot; an operator must re-submit or diagnose them): {stuck[:4]}")
        old = [t for t, mt in cov["scan"].foreign_orphans if ctx.now - mt > float(ctx.cfg["predict"]["orphan_min_age_s"])]
        if old:
            ctx.anomalies.append(f"{len(old)} unfinished prediction task(s) of plans the autopilot did not create have neither a queue job nor an open ledger job: their rows stay `running` in the coverage "
                                 f"matrix and the autopilot never touches them (their owner must submit or remove them): {sorted(old)[:3]}")
        if not ctx.dry:
            main_f, detail_f = coverage_paths(ctx.cfg)
            atomic_write_text(main_f, cov["tsv"])
            atomic_write_text(detail_f, cov["detail_tsv"])
            cov_files = [str(main_f.relative_to(paths.ROOT)) if main_f.is_relative_to(paths.ROOT) else str(main_f), str(detail_f.relative_to(paths.ROOT)) if detail_f.is_relative_to(paths.ROOT) else str(detail_f)]
    except (Exception, SystemExit) as e:                                 # noqa: BLE001
        ctx.anomalies.append(f"finalist coverage failed: {type(e).__name__}: {e}"[:300])
    if ctx.dry:
        return {"funnel_recipes": len(fn), "written": False}
    atomic_write_text(_p(ctx.cfg["status"]["report"]), render_status(ctx, ctx.report))
    return {"funnel_recipes": len(fn), "written": ctx.cfg["status"]["report"], "finalist_coverage_files": cov_files}


# ===================================================================================================================== cycle / loop
def log_decisions(ctx: Ctx) -> None:
    if ctx.dry:
        return
    if "activation" not in ctx.state["decisions_logged"]:
        pr = ctx.cfg["promotion"]
        campaign.record_decision(stage="prod", decision="note", author=AUTHOR, evidence=["configs/autopilot.yaml", "reports/autopilot_protocol.md", "configs/geometry.yaml"],
                                 rationale=("Autopilot activated with predeclared rules (configs/autopilot.yaml, all [convention]). Promotion triage->screen only if, on the principal stratum "
                                            f"(Boltz-2, 6X18_active, mature, receptor_template_only): contact class {pr['require_contact_class']}, tip contact fraction >= {pr['min_tip_contact_fraction']}, "
                                            f"tip containment >= {pr['min_tip_containment']}, exterior atoms <= {pr['max_exterior_atoms']}, severe overlaps <= {pr['max_severe_overlaps']}, TMD-core alignment RMSD "
                                            f"median <= {pr['align_rmsd_median_max_A']} A, no non-exempt developability liability of severity {pr['dev_hard_severities']}; nulls never promote. "
                                            f"Screen->finalist only for rank Pareto-front or top-{ctx.cfg['predict']['finalist']['top_n']} (mechanism_hypothesis) with replicate pass rate >= "
                                            f"{ctx.cfg['predict']['finalist']['min_replicate_pass_rate']}. Stage 2: K={ctx.cfg['stage2']['K_per_tip_cluster']} representatives per tip cluster, PEP1:PEP2 = "
                                            f"{ctx.cfg['stage2']['allocation']}. Boltz-2 with a forced template placed 132/132 early sequences as dual: triage pass fractions are reported, the gate is not tightened silently. "
                                            "The autopilot never exports, never edits submission/, never changes ranking/geometry configs. FLAG FOR COORDINATOR REVIEW (not a decision): in reports/control_benchmark.md the "
                                            "native full agonists GLP-1(7-36)NH2 and GLP-1(7-37) have 'no severe overlap' in 0/5 Boltz-2 forced-template predictions and the 16 pilot candidates with real predictions "
                                            "also fail it (16/16), so the rule as written is expected to promote nothing until the coordinator reviews that criterion; triage rows keep accumulating and promotion is "
                                            "re-evaluated every cycle, so a later change (geometry.yaml and autopilot.yaml mirror values together) acts retroactively."),
                                 counts={"K_per_tip_cluster": ctx.cfg["stage2"]["K_per_tip_cluster"]})
        ctx.state["decisions_logged"]["activation"] = utc_now_iso()
    for d in ctx.decisions:
        campaign.record_decision(stage=d["stage"], decision=d["decision"], rationale=d["rationale"], evidence=d.get("evidence", []), counts=d.get("counts"), author=AUTHOR,
                                 family=d.get("family"), recipe_id=d.get("recipe_id"))


STEPS: list[tuple[str, Callable[[Ctx], dict]]] = [("generation", step_generation), ("stage2", step_stage2), ("predict", step_predict), ("cluster_rank", step_cluster_rank), ("novelty", step_novelty)]


def stop_requested(cfg: Mapping) -> bool:
    return _p(cfg["cycle"]["stop_file"]).exists()


def cycle(*, dry_run: bool = False, max_submit: int | None = None, now: float | None = None, cfg: dict | None = None, candidate_glob: str | None = None) -> dict:
    cfg = cfg or load_config()
    if candidate_glob:                                                  # in-memory override (e.g. the first small real cycle on pilot candidates); never written to the config
        cfg = json.loads(json.dumps(cfg))
        cfg["predict"]["candidate_run_glob"] = candidate_glob
    now = time.time() if now is None else now
    ms = int(cfg["cycle"]["max_submit_per_cycle"]) if max_submit is None else int(max_submit)
    lock_path = _p(cfg["cycle"]["lock_file"])
    if dry_run:                                                          # a dry run writes nothing: it must neither take the live loop's lease (a live cycle starting meanwhile would return LOCKED and sleep a full interval) nor wait for it
        lock_path = lock_path.with_name(lock_path.name + ".dry")
    BREAKER["tripped"] = None
    lock = slurm.FileLock(lock_path, ttl_s=float(cfg["cycle"]["lock_ttl_s"]), owner="autopilot")
    if not lock.try_acquire():
        return {"locked": True, "holder": lock.holder(), "utc": utc_now_iso()}
    import threading

    beat_stop = threading.Event()

    def _beat() -> None:                                               # the lease stays fresh during long steps; if the process dies it goes stale after lock_ttl_s
        while not beat_stop.wait(45.0):
            lock.heartbeat()

    threading.Thread(target=_beat, daemon=True).start()
    try:
        st = load_state(cfg)
        ctx = Ctx(cfg=cfg, dry=dry_run, now=now, max_submit=ms, state=st, lock=lock)
        ctx.report = {"utc": utc_now_iso(), "dry_run": dry_run, "max_submit": ms, "steps": {}}
        t0 = time.time()
        try:
            ctx.report["steps"]["sync"] = {"status": "ok", "seconds": 0, **step_sync(ctx)}
        except CycleAbort as e:
            ctx.report.update({"aborted": str(e)})
            ctx.report["steps"]["sync"] = {"status": "failed", "error": str(e)[:300]}
            rec = {"utc": ctx.report["utc"], "aborted": str(e)[:300], "dry_run": dry_run}
            if not dry_run:
                common.append_jsonl(_p(cfg["status"]["cycles_jsonl"]), rec)
            return ctx.report
        except Exception as e:                                          # noqa: BLE001 - any failure to establish the facts also aborts (fail closed)
            ctx.report.update({"aborted": f"{type(e).__name__}: {e}"[:300]})
            return ctx.report
        past = bool(ctx.dl.get("past_deadline"))
        for name, fn in STEPS:
            if past:
                ctx.report["steps"][name] = {"status": "skipped", "reason": "past_deadline"}
                continue
            lock.heartbeat()
            t1 = time.time()
            try:
                res = fn(ctx)
                ctx.report["steps"][name] = {"status": "ok", "seconds": round(time.time() - t1, 1), **res}
                if time.time() - t1 > float(cfg["cycle"]["step_budget_s"]):
                    ctx.anomalies.append(f"step {name} took {time.time() - t1:.0f} s (> cycle.step_budget_s {cfg['cycle']['step_budget_s']})")
            except (Exception, SystemExit) as e:                        # noqa: BLE001 - fault isolation: later steps continue (a SystemExit raised by library code on a bad config must not kill the loop)
                msg = f"{type(e).__name__}: {e}"[:400]
                ctx.report["steps"][name] = {"status": "failed", "seconds": round(time.time() - t1, 1), "error": msg}
                ctx.anomalies.append(f"step {name} failed: {msg}")
        try:
            ctx.report["steps"]["status"] = {"status": "ok", **step_status(ctx)}
        except (Exception, SystemExit) as e:                            # noqa: BLE001
            ctx.report["steps"]["status"] = {"status": "failed", "error": f"{type(e).__name__}: {e}"[:300]}
        ctx.report["anomalies"] = ctx.anomalies
        ctx.report["sbatch_calls"] = ctx.submits_used
        if not dry_run:
            try:
                log_decisions(ctx)
            except Exception as e:                                      # noqa: BLE001
                ctx.anomalies.append(f"decision logging failed: {type(e).__name__}: {e}"[:200])
            st["cycles"] += 1
            st["last_cycle_utc"] = utc_now_iso()
            save_state(cfg, st)
            compact = {"utc": ctx.report["utc"], "seconds": round(time.time() - t0, 1), "sbatch_calls": ctx.submits_used,
                       "steps": {k: v.get("status") for k, v in ctx.report["steps"].items()}, "anomalies": ctx.anomalies,
                       "guards": ctx.guards, "n_promoted": len(st["promoted"]), "stage2_parents": len(st["stage2"])}
            common.append_jsonl(_p(cfg["status"]["cycles_jsonl"]), compact)
        return ctx.report
    finally:
        beat_stop.set()
        lock.release()


class _Stop(Exception):
    pass


def loop(interval_s: float | None = None, max_cycles: int | None = None) -> int:
    cfg = load_config()
    interval = float(interval_s or cfg["cycle"]["interval_s"])
    stopping = {"flag": False}

    def _h(signum, _frame):
        stopping["flag"] = True

    signal.signal(signal.SIGUSR1, _h)
    signal.signal(signal.SIGTERM, _h)
    n = 0
    while not stopping["flag"] and not stop_requested(cfg):
        try:
            rep = cycle(cfg=load_config())
            print(f"[autopilot {utc_now_iso()}] cycle: " + json.dumps({k: v.get("status") for k, v in rep.get("steps", {}).items()}) + (f" ABORTED {rep['aborted']}" if rep.get("aborted") else "")
                  + (" LOCKED" if rep.get("locked") else ""), flush=True)
        except (Exception, SystemExit) as e:                            # noqa: BLE001 - the loop itself never dies on a cycle error
            print(f"[autopilot {utc_now_iso()}] cycle crashed: {type(e).__name__}: {e}", flush=True)
        n += 1
        if max_cycles and n >= max_cycles:
            break
        t_end = time.time() + interval
        while time.time() < t_end and not stopping["flag"] and not stop_requested(cfg):
            time.sleep(min(5.0, max(0.0, t_end - time.time())))
    print(f"[autopilot {utc_now_iso()}] loop ends (stop file={stop_requested(cfg)}, signal={stopping['flag']})", flush=True)
    return EXIT_OK


# ===================================================================================================================== explain / status CLI
def explain(cand_id: str, cfg: dict | None = None) -> dict:
    """Where a candidate is in the funnel and why; for a generated candidate also its finalist completeness (required combinations done / running / planned / failed)."""
    cfg = cfg or load_config()
    out = _explain_funnel(cand_id, cfg)
    if out["position"] == "unknown":
        return out
    st = load_state(cfg)
    try:                                                                  # finalist completeness of this candidate (read-only; costs one scan of the prediction tasks)
        req = finalist_required()
        pc = cfg["predict"]
        scan = scan_prediction_tasks(None)
        cc = cand_coverage(cand_id, req, scan, admitted=cand_id in (st.get("finalists") or {}) or (cand_id in scan.ap_finalist and cand_id in deep_evidence(scan, req)),
                           max_real=int(pc["max_plan_attempts"]), max_env=int(pc.get("max_environment_retries", 6)))
        out["finalist"] = {"status": cc.status, "admitted": cc.admitted, "deep_checks_started": cc.deep_started, "required_rows": len(req["combos"]), "counts": cc.counts,
                           "classes_with_gaps": {class_label(req, k): {s_: n for s_, n in v.items() if n and s_ != "done"} for k, v in cc.by_class.items() if any(n for s_, n in v.items() if s_ != "done")},
                           "last_failure": cc.reasons}
    except Exception as e:                                               # noqa: BLE001
        out["notes"].append(f"finalist coverage unavailable: {type(e).__name__}: {e}"[:200])
    return out


def _explain_funnel(cand_id: str, cfg: dict) -> dict:
    st = load_state(cfg)
    out: dict[str, Any] = {"cand_id": cand_id, "position": "unknown", "notes": []}
    found = None
    for f in sorted(paths.RUNS.glob("*/tasks/*/candidates.tsv")):
        for r in read_tsv(f):
            if r.get("cand_id") == cand_id:
                found = (f, r)
                break
        if found:
            break
    if not found:
        out["notes"].append("cand_id not found in any generation candidates.tsv")
        return out
    f, r = found
    td = f.parent
    out["generation"] = {"task": td.name, "run": td.parent.parent.name, "family": r.get("family"), "lineage_id": r.get("lineage_id"), "sequence": r.get("sequence"),
                         "gen_early_filter_status": r.get("gen_early_filter_status"), "gen_early_filter_reasons": r.get("gen_early_filter_reasons")}
    out["position"] = "generated"
    if _bool(r.get("gen_early_filter_status") == "pass") is False and r.get("gen_early_filter_status") not in (None, "", "pass"):
        out["position"] = "rejected_at_early_filter"
        return out
    rows = [x for x in load_prediction_rows() if x["cand_id"] == cand_id]
    prin = [x for x in rows if in_principal(x, cfg["predict"]["principal_stratum"])]
    tri = [x for x in prin if str(x.get("seed")) in {str(v) for v in profile_seeds("triage")}]
    out["predictions"] = {"rows": len(rows), "principal_stratum_rows": len(prin), "failed_rows": sum(1 for x in rows if x.get("status") != "ok")}
    if not rows:
        plans = [k for k, v in st["plans"].items() if cand_id in json.dumps(v)]
        out["position"] = "awaiting_triage"
        out["notes"].append(f"attempts so far: {st['plan_attempts'].get('triage', {}).get(cand_id, 0)} (limit {cfg['predict']['max_plan_attempts']}); plans: {plans}")
        return out
    if not tri:
        out["position"] = "predicted_without_triage_rows"
        out["notes"].append("has predictions of other profiles/strata but no triage-profile row in the principal stratum: the promotion rule is applied to triage rows only")
        return out
    out["position"] = "triaged"
    dec = triage_decision(tri, r.get("sequence"), cfg)
    out["promotion_rule"] = {"would_pass_now": dec["promote"], "criteria": dec["reasons"], "align_rmsd_median_A": dec.get("align_rmsd_median_A"), "hard_liabilities": dec.get("hard_liabilities"),
                             "thresholds": {k: cfg["promotion"][k] for k in ("require_contact_class", "min_tip_contact_fraction", "min_tip_containment", "max_exterior_atoms", "max_severe_overlaps", "align_rmsd_median_max_A")}}
    if cand_id in st["promoted"]:
        out["position"] = "promoted_to_screen"
        out["promoted"] = st["promoted"][cand_id]
    else:
        out["notes"].append("not promoted: " + ", ".join(k for k, v in dec["reasons"].items() if v is not True) if not dec["promote"] else "passes the rule; promotion is recorded at the next cycle")
    rk = None
    try:
        rk = load_rank_table()
    except Exception:                                                   # noqa: BLE001
        pass
    if rk is not None and cand_id in set(rk["cand_id"]):
        rr = rk[rk["cand_id"] == cand_id].iloc[0]
        out["rank"] = {k: (None if rr[k] != rr[k] else rr[k]) for k in rk.columns if k.startswith("rank_") and k in ("rank_status", "rank_position", "rank_pareto_front", "rank_selected", "rank_reserve", "rank_principal_joint_pass_rate", "rank_n_principal_replicates", "rank_gate_fail_reasons")}
        out["rank"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in out["rank"].items()}
    if cand_id in set(st["novelty"]["done_ids"]):
        out["novelty"] = "submitted in an autopilot novelty batch; see the batch directory"
    return out


def cmd_cycle(a: argparse.Namespace) -> int:
    rep = cycle(dry_run=a.dry_run, max_submit=a.max_submit, candidate_glob=a.candidate_glob)
    print(json.dumps(rep, indent=1, default=str)[:20000])
    if rep.get("locked"):
        return EXIT_LOCKED
    return EXIT_ABORTED if rep.get("aborted") else EXIT_OK


def cmd_loop(a: argparse.Namespace) -> int:
    return loop(a.interval_s, a.max_cycles)


def cmd_status(a: argparse.Namespace) -> int:
    cfg = load_config()
    f = _p(cfg["status"]["report"])
    cj = _p(cfg["status"]["cycles_jsonl"])
    last = common.read_jsonl(cj)[-1:] if cj.exists() else []
    st = load_state(cfg)
    print(json.dumps({"cycles": st["cycles"], "last_cycle": last[0] if last else None, "promoted": len(st["promoted"]), "stage2_parents": {k: v.get("status") for k, v in st["stage2"].items()},
                      "stop_file_present": stop_requested(cfg), "lock": slurm.FileLock(_p(cfg["cycle"]["lock_file"])).holder(), "report": str(f) if f.exists() else None}, indent=1, default=str))
    return EXIT_OK


def cmd_explain(a: argparse.Namespace) -> int:
    print(json.dumps(explain(a.cand_id), indent=1, default=str))
    return EXIT_OK


def cmd_coverage(a: argparse.Namespace) -> int:
    """Read-only printout of the finalist coverage matrix (what the cycle writes to reports/finalist_coverage.tsv): the required combinations, the work set by status, and the
    candidates that are not complete (or one candidate with --candidate). Writes nothing."""
    cfg, names = load_config(), None
    st = load_state(cfg)
    try:
        qv = slurm.refresh_queue(slurm.load_config())
        names = qv.names() if qv.ok else None
    except Exception:                                                    # noqa: BLE001 - the queue is only used to flag orphans / re-queued tasks
        names = None
    rep = finalist_coverage_report(cfg=cfg, state=st, names=names)
    print(json.dumps(rep["summary"], indent=1, default=str))
    lines = rep["tsv"].splitlines()
    head, body = lines[0], lines[1:]
    if a.candidate:
        body = [ln for ln in body if ln.split("\t")[0] == a.candidate]
        detail = [ln for ln in rep["detail_tsv"].splitlines()[1:] if ln.split("\t")[0] == a.candidate]
        print(head)
        print("\n".join(body) or f"{a.candidate}: not in the finalist work set (not admitted, not started, not rank-eligible and promoted)")
        if detail:
            print(rep["detail_tsv"].splitlines()[0])
            print("\n".join(detail))
        return EXIT_OK
    shown = [ln for ln in body if a.all or ln.split("\t")[2] != "finalist_complete"][: a.limit]
    print(f"\n{len(shown)} of {len(body)} row(s) shown (not complete first; --all / --limit N / --candidate ID; full table: the cycle's reports/finalist_coverage.tsv)")
    print(head)
    print("\n".join(shown))
    return EXIT_OK


def register(subparsers: Any) -> None:
    p = subparsers.add_parser("autopilot", help="unattended campaign loop: stage-2 extension, prediction cascade, promotion, clustering, ranking tables, novelty batches (never exports)")
    sub = p.add_subparsers(dest="autopilot_cmd", metavar="<subcommand>")
    c = sub.add_parser("cycle", help="one cycle (idempotent; --dry-run writes/submits nothing)")
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("--max-submit", type=int, default=None, help="max sbatch calls (prediction tasks) this cycle (default configs/autopilot.yaml cycle.max_submit_per_cycle)")
    c.add_argument("--candidate-glob", default=None, help="override predict.candidate_run_glob for this cycle only (never persisted)")
    c.set_defaults(afunc=cmd_cycle)
    l = sub.add_parser("loop", help="cycle every --interval-s seconds until ledger/autopilot.stop appears or SIGUSR1/SIGTERM")
    l.add_argument("--interval-s", type=float, default=None)
    l.add_argument("--max-cycles", type=int, default=None)
    l.set_defaults(afunc=cmd_loop)
    s = sub.add_parser("status", help="state summary + last cycle")
    s.set_defaults(afunc=cmd_status)
    e = sub.add_parser("explain", help="why a candidate is where it is in the funnel")
    e.add_argument("cand_id")
    e.set_defaults(afunc=cmd_explain)
    v = sub.add_parser("coverage", help="finalist coverage matrix (required predictor x receptor model x scenario x seed combinations per candidate; read-only)")
    v.add_argument("--candidate", default=None, help="show one candidate with its per-scenario detail")
    v.add_argument("--limit", type=int, default=25, help="rows to print (default 25; incomplete candidates first)")
    v.add_argument("--all", action="store_true", help="include finalist-complete candidates")
    v.set_defaults(afunc=cmd_coverage)
    p.set_defaults(func=lambda args: (p.print_help() or EXIT_ERROR) if not getattr(args, "autopilot_cmd", None) else args.afunc(args))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m glp1r_design.autopilot")
    sub = ap.add_subparsers(dest="command")
    register(sub)
    args = list(argv) if argv is not None else sys.argv[1:]
    if args and args[0] != "autopilot":
        args = ["autopilot", *args]                                    # `python -m glp1r_design.autopilot loop` == `glp1r autopilot loop`
    a = ap.parse_args(args)
    return int(a.func(a) or 0) if getattr(a, "command", None) else (ap.print_help() or EXIT_ERROR)


if __name__ == "__main__":
    raise SystemExit(main())

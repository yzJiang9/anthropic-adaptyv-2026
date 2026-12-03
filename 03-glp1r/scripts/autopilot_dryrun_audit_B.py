#!/usr/bin/env python
"""Verifier B: `glp1r autopilot cycle --dry-run` on the REAL state under an audit hook, and an independent check of its would-submit list.

mode `run`   executes the real code path of `glp1r autopilot cycle --dry-run` (autopilot.main(["cycle", "--dry-run"]) -> cmd_cycle -> cycle(dry_run=True)) in this process with
             * a Python audit hook (PEP 578) that LOGS every write-mode open / rename / remove / mkdir / subprocess and RAISES for (a) sbatch / scancel / scontrol(update) / salloc / srun, and
               (b) any write under the protected project trees (ledger, reports, runs, submission, configs, src, docs, data, slurm, envs, logs ...) => a dry run that tries to write fails loudly
               here instead of touching the live state;
             * predict.submit_plan / slurm.submit wrapped by recorders that insist on dry_run=True and store every plan (jobs, candidates, need, seeds) that the cycle WOULD submit;
             * a PRIVATE lock file (the production lock ledger/autopilot.lock belongs to the live autopilot; `cycle` would take it for the length of the dry run and make the live cycle skip);
             * optional --whatif: in-memory config override (more free finalist task slots) so that the whole gap-fill backlog is planned, not only the first slots; never persisted.
mode `check` independently verifies the recorded would-submit jobs against the live state (own code, no autopilot import): no task-name collision with squeue / the job ledger / existing task
             directories, no required row that is already done (ok rows of any task table or ledger/predictions.parquet), none that is in flight (unfinished task, queue, open ledger job), none twice.

Usage (compute node):  PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/autopilot_dryrun_audit_B.py run --out tmp/verifyB/dry_real [--whatif]
       (login node, cheap): PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/autopilot_dryrun_audit_B.py check --out tmp/verifyB/dry_real
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import glob
import inspect
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R")).resolve()
os.environ.setdefault("PYTHONNOUSERSITE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
PROTECTED = [ROOT / d for d in ("ledger", "reports", "runs", "submission", "configs", "src", "docs", "data", "slurm", "envs", "logs", "references", "prompts", "tests", "scripts")] + [ROOT / "tmp" / "predict", ROOT / "tmp" / "autopilot"]
BLOCK_EXE = {"sbatch", "scancel", "salloc", "srun", "scrontab", "sacctmgr", "sbcast", "sstat_write"}
WRITE_EVENTS = {"os.remove", "os.rmdir", "os.rename", "os.symlink", "os.link", "os.chmod", "os.truncate", "os.mkdir", "shutil.rmtree", "shutil.copyfile", "shutil.copytree", "shutil.move",
                "os.utime", "os.chown", "os.mkfifo", "os.mknod"}


def _under(path: str, bases: list[Path]) -> bool:
    try:
        p = Path(os.path.abspath(path))
    except Exception:       # noqa: BLE001
        return False
    return any(p == b or b in p.parents for b in bases)


class Audit:
    def __init__(self, out: Path, allow: list[Path]):
        out.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(out / "audit.jsonl", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND, 0o644)
        self.allow = [a.resolve() for a in allow]
        self.counts: collections.Counter = collections.Counter()
        self.blocked: list[dict] = []
        self.subproc: list[list[str]] = []
        self.active = False

    def log(self, rec: dict) -> None:
        os.write(self.fd, (json.dumps(rec, default=str) + "\n").encode())

    def hook(self, event: str, args: tuple) -> None:
        if not self.active:
            return
        try:
            if event == "open":
                path, mode, flags = args[0], args[1], args[2]
                if not isinstance(path, (str, bytes, os.PathLike)):
                    return
                path = os.fsdecode(path)
                w = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC)))
                if w:
                    self.counts["open_write"] += 1
                    rec = {"ev": "open_write", "path": path, "mode": mode if isinstance(mode, str) else None}
                    self.log(rec)
                    if _under(path, PROTECTED) and not _under(path, self.allow):
                        self.blocked.append(rec)
                        raise PermissionError(f"AUDIT BLOCK: write to {path}")
            elif event in WRITE_EVENTS:
                paths = [os.fsdecode(a) for a in args if isinstance(a, (str, bytes, os.PathLike))]
                if event == "os.mkdir" and paths and os.path.isdir(paths[0]):
                    self.counts["mkdir_existing_noop"] += 1
                    return
                self.counts[event] += 1
                rec = {"ev": event, "paths": paths[:3]}
                self.log(rec)
                if any(_under(p, PROTECTED) and not _under(p, self.allow) for p in paths):
                    self.blocked.append(rec)
                    raise PermissionError(f"AUDIT BLOCK: {event} {paths[:2]}")
            elif event in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork"):
                argv = [str(x) for x in (args[1] if event == "subprocess.Popen" and len(args) > 1 and isinstance(args[1], (list, tuple)) else args[:1])]
                exe = os.path.basename(str(args[0])) if args else ""
                self.counts["subprocess"] += 1
                self.subproc.append(argv[:8])
                self.log({"ev": event, "argv": argv[:10]})
                names = {os.path.basename(a) for a in argv[:1]} | {exe}
                bad = names & BLOCK_EXE or (("scontrol" in names) and not (len(argv) > 1 and argv[1] in ("show", "ping")))
                if bad:
                    rec = {"ev": event, "argv": argv[:10]}
                    self.blocked.append(rec)
                    raise PermissionError(f"AUDIT BLOCK: {argv[:4]}")
            elif event == "socket.connect":
                self.counts["socket_connect"] += 1
                self.log({"ev": event, "addr": str(args[1])[:80]})
        except PermissionError:
            raise
        except Exception:        # noqa: BLE001 - the audit itself must never break the run
            return


def run_mode(a: argparse.Namespace) -> int:
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    audit = Audit(out, allow=[out])
    sys.addaudithook(audit.hook)
    sys.path.insert(0, str(ROOT / "src"))
    from glp1r_design import autopilot, predict, slurm   # noqa: PLC0415

    cfg_real = autopilot.load_config()
    lock = out / "dryrun.lock"
    over: dict = {"whatif": bool(a.whatif)}

    def patched_load_config(path=None):
        c = copy.deepcopy(cfg_real)
        c["cycle"]["lock_file"] = str(lock)                                  # private lease: never the live autopilot's ledger/autopilot.lock
        if a.whatif:
            c["predict"]["finalist"]["max_outstanding_tasks"] = int(a.whatif_room)
            c["predict"]["finalist"]["max_new_candidates_per_cycle"] = int(a.whatif_new)
            c["cycle"]["max_submit_per_cycle"] = 1000
        return c

    autopilot.load_config = patched_load_config
    calls: list[dict] = []
    orig_sp, orig_submit = predict.submit_plan, slurm.submit

    def rec_submit_plan(plan, *, dry_run=False, **kw):
        caller = next((f.function for f in inspect.stack()[1:6] if f.function in ("plan_and_submit", "resubmit_orphans", "plan_finalists")), "?")
        if not dry_run:
            raise RuntimeError("predict.submit_plan called with dry_run=False during the dry-run audit")
        only = list(kw.get("only") or ())
        jobs = [j for j in plan["jobs"] if (not only or any(o in j["job_key"] for o in only))]
        rep = orig_sp(plan, dry_run=True, **kw)
        calls.append({"caller": caller, "plan_id": plan["plan_id"], "profile": plan.get("profile"), "stage": plan.get("stage"), "n_jobs_in_plan": len(plan["jobs"]), "only": only,
                      "carried_over": plan.get("carried_over"),
                      "jobs": [{"job_key": j["job_key"], "predictor": j["predictor"], "predictor_name": j["predictor_name"], "receptor_model_id": j["receptor_model_id"], "scenarios": j["scenarios"],
                                "seeds": j["seeds"], "settings_seeds": (j.get("settings") or {}).get("seeds"), "need": j.get("need"), "cands": [c["cand_id"] for c in j["candidates"]]} for j in jobs],
                      "report_tasks": rep.get("tasks")})
        return rep

    def guard_submit(*args, **kw):
        if not kw.get("dry_run") and not kw.get("test_only"):
            raise RuntimeError("slurm.submit called without dry_run during the dry-run audit")
        return orig_submit(*args, **kw)

    predict.submit_plan = rec_submit_plan
    slurm.submit = guard_submit
    if a.whatif and a.only_predict:
        autopilot.STEPS = [("predict", autopilot.step_predict)]
    reports: list[dict] = []
    orig_cycle = autopilot.cycle

    def rec_cycle(**kw):
        r = orig_cycle(**kw)
        reports.append(r)
        return r

    autopilot.cycle = rec_cycle
    t0 = time.time()
    audit.active = True
    rc = None
    err = None
    try:
        rc = autopilot.main(["cycle", "--dry-run"])
    except BaseException as e:   # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    finally:
        audit.active = False
    res = {"utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "seconds": round(time.time() - t0, 1), "rc": rc, "error": err, "overrides": over,
           "audit": {"counts": dict(audit.counts), "blocked": audit.blocked, "subprocess_argv": audit.subproc[:50]}, "n_submit_plan_calls": len(calls)}
    with open(out / "report.json", "w") as fh:
        json.dump(reports[0] if reports else None, fh, indent=1, default=str)
    with open(out / "planned.json", "w") as fh:
        json.dump(calls, fh, indent=1, default=str)
    with open(out / "run_summary.json", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str)[:4000])
    return 0 if (err is None and not audit.blocked) else 3


# ---------------------------------------------------------------------------------------------------------------------------------------------------------- check mode
def _jr(p):
    with open(p) as fh:
        return json.load(fh)


def check_mode(a: argparse.Namespace) -> int:
    import pandas as pd

    out = Path(a.out).resolve()
    planned = _jr(out / "planned.json")
    squeue = subprocess.run(["squeue", "-h", "-r", "-u", os.environ.get("USER", ""), "-o", "%i|%j|%T"], capture_output=True, text=True, timeout=120).stdout.splitlines()
    q_names = {ln.split("|")[1]: ln.split("|")[2] for ln in squeue if ln.count("|") >= 2}
    ledger_names, open_tasks = set(), set()
    ends = set()
    sub: dict[str, list[str]] = collections.defaultdict(list)
    with open(ROOT / "ledger/jobs.jsonl") as fh:
        for ln in fh:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if e.get("job_name"):
                ledger_names.add(e["job_name"])
            if e.get("event") == "submit":
                for t in e.get("tasks") or []:
                    tid = t if isinstance(t, str) else t.get("id")
                    sub[str(e["job_id"])].append(tid)
            if e.get("event") == "attempt_end" and e.get("job_done"):
                ends.add(str(e["job_id"]))
    for jid, tids in sub.items():
        if jid not in ends:
            open_tasks.update(tids)
    task_dirs = {Path(p).name for p in glob.glob(str(ROOT / "runs/*/tasks/*"))}
    ok_rows: dict[tuple, str] = {}
    infl_rows: dict[tuple, str] = {}
    for jf in glob.glob(str(ROOT / "runs/*/tasks/pred_*/job.json")):
        td = Path(jf).parent
        try:
            job = _jr(jf)
        except ValueError:
            continue
        pn = job["predictor_name"]
        seeds = job["seeds"] if job["predictor"] == "boltz2" else list(job["settings"]["seeds"])[:1]
        need = job.get("need")
        keys = [(c["cand_id"], pn, job["receptor_model_id"], sc, int(sd)) for c in job["candidates"] for sc in (job["scenarios"] if need is None else need.get(c["cand_id"], [])) for sd in seeds]
        pt, fj = td / "predictions.tsv", td / "FAILED.json"
        stat = {}
        if pt.exists():
            with open(pt, newline="") as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    stat[(r["cand_id"], r["predictor"], r["model_id"], r["terminal_scenario"], int(r["seed"]))] = r["status"]
        for k, s in stat.items():
            if s == "ok":
                ok_rows.setdefault(k, td.name)
        live = td.name in q_names or td.name in open_tasks
        for k in keys:
            if stat.get(k) == "ok":
                continue
            if (not pt.exists() and not fj.exists()) or live:
                infl_rows.setdefault(k, td.name)
    pq = pd.read_parquet(ROOT / "ledger/predictions.parquet", columns=["cand_id", "predictor", "model_id", "terminal_scenario", "seed", "status"])
    pq = pq[pq["status"] == "ok"]
    pq_ok = set(zip(pq["cand_id"], pq["predictor"], pq["model_id"], pq["terminal_scenario"], pq["seed"].astype(int)))
    summary = {"calls": [], "totals": {}}
    seen_rows: collections.Counter = collections.Counter()
    seen_names: collections.Counter = collections.Counter()
    bad_done, bad_infl, bad_pq, bad_name = [], [], [], []
    tot = collections.Counter()
    for c in planned:
        if c["caller"] == "resubmit_orphans":
            # re-submission of EXISTING tasks: must be unfinished, not in the queue, not open in the ledger
            for t in c["report_tasks"] or []:
                tid = t.get("task_id")
                tot["orphan_tasks"] += 1
                if tid in q_names or tid in open_tasks:
                    bad_name.append({"task": tid, "why": "orphan re-submission of a task that is queued/open in the ledger"})
            continue
        pred_counter: collections.Counter = collections.Counter()
        per_call = {"caller": c["caller"], "plan_id": c["plan_id"], "profile": c["profile"], "n_jobs": len(c["jobs"]), "n_jobs_in_plan": c["n_jobs_in_plan"], "rows": 0, "cands": set()}
        for j in c["jobs"]:
            rid = f"pred_{'b2' if j['predictor'] == 'boltz2' else 'af2'}_{c['plan_id']}"
            # task id = <recipe>_s<1000+k>_<k>, k = index of the job among the plan's jobs of that predictor that are submitted (submit_plan enumerates the filtered list)
            k = pred_counter[j["predictor"]]
            pred_counter[j["predictor"]] += 1
            name = f"{rid}_s{1000 + k}_{k}"
            seen_names[name] += 1
            if name in q_names or name in ledger_names or name in task_dirs:
                bad_name.append({"name": name, "in_queue": name in q_names, "in_ledger": name in ledger_names, "dir_exists": name in task_dirs, "plan": c["plan_id"]})
            seeds = j["seeds"] if j["predictor"] == "boltz2" else list(j["settings_seeds"] or [])[:1]
            need = j["need"]
            for cid in j["cands"]:
                scs = j["scenarios"] if need is None else need.get(cid, [])
                for sc in scs:
                    for sd in seeds:
                        key = (cid, j["predictor_name"], j["receptor_model_id"], sc, int(sd))
                        per_call["rows"] += 1
                        per_call["cands"].add(cid)
                        seen_rows[key] += 1
                        if key in ok_rows:
                            bad_done.append({"key": key, "task": ok_rows[key], "plan": c["plan_id"]})
                        if key in pq_ok:
                            bad_pq.append({"key": key, "plan": c["plan_id"]})
                        if key in infl_rows:
                            bad_infl.append({"key": key, "task": infl_rows[key], "plan": c["plan_id"]})
        per_call["cands"] = len(per_call["cands"])
        summary["calls"].append(per_call)
        tot["rows"] += per_call["rows"]
        tot["jobs"] += per_call["n_jobs"]
        tot[f"jobs_{c['caller']}_{c['profile']}"] += per_call["n_jobs"]
        tot[f"rows_{c['caller']}_{c['profile']}"] += per_call["rows"]
    twice = {k: v for k, v in seen_rows.items() if v > 1}
    summary["totals"] = dict(tot)
    summary["would_submit_rows_total"] = sum(seen_rows.values())
    summary["distinct_rows"] = len(seen_rows)
    summary["rows_planned_twice"] = len(twice)
    summary["rows_already_done_in_task_tables"] = len(bad_done)
    summary["rows_already_ok_in_ledger_parquet"] = len(bad_pq)
    summary["rows_already_in_flight"] = len(bad_infl)
    summary["task_name_collisions"] = len(bad_name)
    summary["duplicate_task_names_inside_list"] = {k: v for k, v in seen_names.items() if v > 1}
    summary["examples"] = {"done": bad_done[:3], "inflight": bad_infl[:3], "names": bad_name[:3], "twice": [list(k) for k in list(twice)[:3]]}
    summary["live_state"] = {"squeue_jobs": len(q_names), "ledger_job_names": len(ledger_names), "task_dirs": len(task_dirs), "done_rows_in_task_tables": len(ok_rows), "ok_rows_in_parquet": len(pq_ok),
                             "in_flight_rows": len(infl_rows)}
    with open(out / "check.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != "calls"}, indent=1, default=str)[:5000])
    return 0 if not (bad_done or bad_pq or bad_infl or bad_name or twice) else 4


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--whatif", action="store_true", help="in-memory config override: many free finalist slots, so that the whole backlog is planned (never persisted)")
    r.add_argument("--whatif-room", type=int, default=200)
    r.add_argument("--whatif-new", type=int, default=40)
    r.add_argument("--only-predict", action="store_true", help="what-if only: run the predict step only")
    c = sub.add_parser("check")
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    return run_mode(a) if a.mode == "run" else check_mode(a)


if __name__ == "__main__":
    sys.exit(main())

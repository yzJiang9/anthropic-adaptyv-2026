#!/usr/bin/env python
"""Independent (verifier B) recomputation of the three autopilot review fixes on the REAL state. READ-ONLY.

Deliberately does NOT import glp1r_design.autopilot for its own numbers: everything below is plain json / yaml / pandas / csv over the files on disk
(ledger/campaign_state.json, ledger/jobs.jsonl, runs/*/tasks/*, ledger/rank_autopilot/ranking.parquet, ledger/predictions.parquet, runs/*/tasks/pred_*/{job,predictions.tsv,FAILED}.json,
configs/*.yaml) and a fresh `squeue -u $USER`.  With --compare the implementation's own functions are called afterwards and put next to the independent numbers.

Parts:  backlog   stage-2 backlog by task state, now and reconstructed from the job ledger just before the 83 re-arming `retry` events (2026-10-13T20:35:00Z)
        eligible  finalist-eligible candidates (rank_pareto_front == 1 or 1 <= rank_position <= top_n; replicate rules), old rule vs new rule
        coverage  finalist coverage matrix (96 required rows per candidate) from disk; compared with reports/finalist_coverage.tsv and (with --compare) with the implementation

Writes nothing except the JSON given with --out.   PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/autopilot_verify_independent_B.py --part all --compare --out tmp/verifyB/independent.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R"))
CUTOFF = "2026-10-13T20:35:00Z"                      # just before the 83 `retry` events of 20:35:28Z (operator re-arm of the cancelled tasks)
RUNNABLE = ("pending_submit", "queued", "submitting", "running", "retry_wait", "settling")


def utc(s: str) -> float:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()


def jread(p: Path):
    with open(p) as fh:
        return json.load(fh)


def squeue_rows() -> list[dict]:
    user = os.environ.get("USER") or subprocess.run(["id", "-un"], capture_output=True, text=True).stdout.strip()
    cp = subprocess.run(["squeue", "-h", "-r", "-u", user, "-o", "%i|%j|%T|%P"], capture_output=True, text=True, timeout=120)
    if cp.returncode != 0:
        raise SystemExit(f"squeue failed: {cp.stderr[:200]}")
    rows = []
    for ln in cp.stdout.splitlines():
        f = ln.split("|")
        if len(f) >= 4:
            rows.append({"job_id": f[0], "name": f[1], "state": f[2], "partition": f[3]})
    return rows


def ledger_events() -> list[dict]:
    out = []
    with open(ROOT / "ledger" / "jobs.jsonl") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    pass
    return out


def recipes_stage2() -> dict[str, dict]:
    out = {}
    for f in sorted(glob.glob(str(ROOT / "configs/recipes/*.yaml"))):
        if os.path.basename(f).startswith("_"):
            continue
        d = yaml.safe_load(open(f))
        if d.get("stage") == "prod" and (d.get("params") or {}).get("variant") == "staged_stage2" and (d.get("scheduling") or {}).get("active", True):
            out[d["recipe_id"]] = d
    return out


def run_of_recipe() -> dict[str, list[Path]]:
    m: dict[str, list[Path]] = collections.defaultdict(list)
    for f in sorted(glob.glob(str(ROOT / "runs/*/run_config.yaml"))):
        d = yaml.safe_load(open(f))
        m[d.get("recipe_id")].append(Path(f).parent)
    return m


# ---------------------------------------------------------------------------------------------------------------------------------------------------------- A: stage-2 backlog
def task_ledger(ev: list[dict], until: float | None = None) -> dict[str, dict]:
    """Per task id: submits (job ids), intents, attempt_ends (classification, end epoch), retries (utc epoch), restricted to events with utc <= until."""
    jid2tasks: dict[str, list[str]] = {}
    per: dict[str, dict] = collections.defaultdict(lambda: {"submits": [], "intents": [], "ends": [], "retries": []})
    for e in ev:
        t = utc(e["utc"]) if e.get("utc") else None
        if until is not None and t is not None and t > until:
            continue
        kind = e.get("event")
        if kind == "submit":
            for tid in [x if isinstance(x, str) else x.get("id") for x in e.get("tasks") or []]:
                per[tid]["submits"].append({"job_id": e["job_id"], "t": t, "key": e.get("submit_key")})
                jid2tasks.setdefault(str(e["job_id"]), []).append(tid)
        elif kind == "intent":
            for tid in [x if isinstance(x, str) else x.get("id") for x in e.get("tasks") or []]:
                per[tid]["intents"].append({"key": e.get("submit_key"), "t": t})
        elif kind == "attempt_end":
            tid = e.get("task_id")
            if tid:
                per[tid]["ends"].append({"job_id": str(e.get("job_id")), "cls": e.get("classification"), "end": e.get("end_epoch"), "done": bool(e.get("job_done")), "t": t})
        elif kind == "retry":
            per[e["task_id"]]["retries"].append(t)
    return per


def classify_at(tid: str, led: dict, *, done_epoch: float | None, now_queue: dict[str, str] | None, at: float | None) -> tuple[str, str]:
    """Independent state of one task: done | queued | running | submitting | pending_submit | stopped(cancelled/never retried) | ended_failed_<class>.
    `done_epoch`: mtime of a valid DONE.json (None = not done).  `now_queue`: name -> squeue state (None for the historical reconstruction: an open ledger job counts as queued/running)."""
    if done_epoch is not None and (at is None or done_epoch <= at):
        return "done", "DONE.json exit 0"
    L = led.get(tid)
    if now_queue is not None and tid in now_queue:
        return ("running" if now_queue[tid] in ("RUNNING", "COMPLETING") else "queued"), f"squeue {now_queue[tid]}"
    if not L:
        return "pending_submit", "no ledger event"
    ended_jobs = {x["job_id"] for x in L["ends"] if x["done"]}
    open_jobs = [s for s in L["submits"] if str(s["job_id"]) not in ended_jobs]
    if open_jobs and now_queue is None:
        return "queued_or_running", f"ledger open job {open_jobs[-1]['job_id']}"
    if open_jobs and now_queue is not None:
        return "open_ledger_job_not_in_queue", f"ledger open job {open_jobs[-1]['job_id']} (sync lag)"
    sub_keys = {s["key"] for s in L["submits"]}
    if any(i["key"] not in sub_keys for i in L["intents"]):
        return "submitting", "intent without submit"
    if not L["ends"]:
        return "pending_submit", "no attempt yet"
    last = max(L["ends"], key=lambda x: x["end"] or 0)
    auth = [r for r in L["retries"] if r is not None and r + 1.0 >= (last["end"] or 0)]
    if auth:
        return "pending_submit", f"retry authorised after {last['cls']}"
    if last["cls"] == "success":
        return "success_without_done", "success attempt but DONE.json missing/invalid"
    if last["cls"] == "cancelled":
        return "stopped", "last attempt cancelled, no retry authorisation"
    return f"ended_failed_{last['cls']}", "last attempt failed; no retry authorisation (policy decides retry/diagnose/stop)"


def backlog_part(ev: list[dict]) -> dict:
    s2 = recipes_stage2()
    runs = run_of_recipe()
    q = {r["name"]: r["state"] for r in squeue_rows()}
    now = time.time()
    t0 = utc(CUTOFF)
    out: dict = {"recipes": {}, "cutoff": CUTOFF, "squeue_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    led_now = task_ledger(ev)
    led_t0 = task_ledger(ev, until=t0)
    tot_now = collections.Counter()
    tot_t0 = collections.Counter()
    old_now = old_t0 = 0
    nc_now = nc_t0 = 0
    for rid, r in sorted(s2.items()):
        target = int(r["n_tasks_target"])
        tdirs = [d for run in runs.get(rid, []) for d in sorted((run / "tasks").glob(f"{rid}_s*"))] if runs.get(rid) else []
        row_now = collections.Counter()
        row_t0 = collections.Counter()
        existed_t0 = 0
        for d in tdirs:
            tid = d.name
            done_ep = None
            df = d / "DONE.json"
            if df.exists():
                try:
                    dj = jread(df)
                    if dj.get("exit_code") == 0:
                        done_ep = df.stat().st_mtime
                except ValueError:
                    pass
            created = None
            for cand in (d / "task_spec.json", d / "manifest.json", d / "task.json"):
                if cand.exists():
                    created = cand.stat().st_mtime if created is None else min(created, cand.stat().st_mtime)
            st_now, _ = classify_at(tid, led_now, done_epoch=done_ep, now_queue=q, at=None)
            row_now[st_now] += 1
            if created is not None and created <= t0:
                existed_t0 += 1
                st0, _ = classify_at(tid, led_t0, done_epoch=done_ep, now_queue=None, at=t0)
                row_t0[st0] += 1
        n_exist = len(tdirs)
        nc_n = max(0, target - n_exist)
        nc_0 = max(0, target - existed_t0) if runs.get(rid) and min((d.stat().st_mtime for d in tdirs), default=now) <= t0 else 0
        non_run_now = {k: v for k, v in row_now.items() if k == "done" or k == "stopped" or k.startswith("ended_failed") or k == "success_without_done"}
        runnable_now = sum(v for k, v in row_now.items() if k not in non_run_now) + nc_n
        runnable_t0 = sum(v for k, v in row_t0.items() if k not in ("done", "stopped") and not k.startswith("ended_failed")) + nc_0
        out["recipes"][rid] = {"target": target, "n_task_dirs": n_exist, "now": dict(row_now), "now_not_created": nc_n, "now_runnable": runnable_now, "now_old_formula_target_minus_done": target - row_now.get("done", 0),
                               "t0_existing": existed_t0, "t0": dict(row_t0), "t0_not_created": nc_0, "t0_runnable": runnable_t0, "t0_old_formula": target - row_t0.get("done", 0) if existed_t0 else None,
                               "controller_view": None}
        tot_now.update(row_now)
        tot_t0.update(row_t0)
        old_now += target - row_now.get("done", 0)
        old_t0 += (target - row_t0.get("done", 0)) if existed_t0 else 0
        nc_now += nc_n
        nc_t0 += nc_0
    out["now_total_states"] = dict(tot_now)
    out["now_runnable_total"] = sum(v["now_runnable"] for v in out["recipes"].values())
    out["now_old_formula_total"] = old_now
    out["t0_total_states"] = dict(tot_t0)
    out["t0_runnable_total"] = sum(v["t0_runnable"] for v in out["recipes"].values())
    out["t0_old_formula_total"] = old_t0
    try:
        cs = jread(ROOT / "ledger" / "campaign_state.json")
        cnt = cs.get("recipe_counts") or {}
        for rid in out["recipes"]:
            out["recipes"][rid]["controller_view"] = cnt.get(rid)
        out["controller_last_tick_utc"] = cs.get("last_tick_utc")
    except (OSError, ValueError):
        pass
    # re-arm audit: the 41 stage-2 retry events of 20:35:28Z and the states of exactly those tasks at the cutoff
    ret = [e for e in ev if e.get("event") == "retry" and e["utc"].startswith("2026-10-13T20:35") and "stage2" in e["task_id"]]
    out["rearm_events_stage2"] = len(ret)
    out["rearm_tasks_state_at_cutoff"] = dict(collections.Counter(
        classify_at(e["task_id"], led_t0, done_epoch=None, now_queue=None, at=t0)[0] for e in ret))
    out["rearm_event_all_recipes_total"] = sum(1 for e in ev if e.get("event") == "retry" and e["utc"].startswith("2026-10-13T20:35"))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------------- B: finalist-eligible
def eligible_part() -> dict:
    cfg = yaml.safe_load(open(ROOT / "configs/autopilot.yaml"))
    fc = cfg["predict"]["finalist"]
    rk = pd.read_parquet(ROOT / "ledger/rank_autopilot/ranking.parquet")
    st = jread(ROOT / "ledger/autopilot_state.json")
    promoted = set(st["promoted"])
    layer = pd.to_numeric(rk["rank_pareto_front"], errors="coerce")
    pos = pd.to_numeric(rk["rank_position"], errors="coerce")
    rate = pd.to_numeric(rk["rank_principal_joint_pass_rate"], errors="coerce")
    nrep = pd.to_numeric(rk["rank_n_principal_replicates"], errors="coerce")
    top_n = float(fc["top_n"])
    front1 = (layer == 1)
    topn = (pos >= 1) & (pos <= top_n)
    rep_ok = (rate >= float(fc["min_replicate_pass_rate"])) & (nrep >= float(fc["min_replicates"]))
    new_rule = (front1 | topn) & rep_ok
    old_front = layer.notna() & (layer != 0)                      # old rule: bool(layer) -> every layer >= 1 counts as 'front'
    old_rule = (old_front | topn) & rep_ok
    ids_new = sorted(rk.loc[new_rule, "cand_id"])
    ids_old = sorted(rk.loc[old_rule, "cand_id"])
    spurious = rk.loc[old_rule & ~new_rule]
    layer_hist = collections.Counter(int(x) for x in layer[old_rule & ~new_rule].dropna())
    res = {
        "rank_table_rows": int(len(rk)), "rank_table_mtime_utc": dt.datetime.fromtimestamp((ROOT / "ledger/rank_autopilot/ranking.parquet").stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "layers_present": sorted(int(x) for x in layer.dropna().unique()), "layer_na": int(layer.isna().sum()),
        "params": {"top_n": top_n, "min_rate": fc["min_replicate_pass_rate"], "min_replicates": fc["min_replicates"], "pareto_max_layer_cfg": fc.get("pareto_max_layer")},
        "eligible_new_rule": len(ids_new), "eligible_old_rule": len(ids_old), "spurious": len(spurious), "spurious_by_layer": dict(sorted(layer_hist.items())),
        "eligible_new_by_reason": {"layer1_only": int((front1 & ~topn & rep_ok).sum()), "topn_only": int((~front1 & topn & rep_ok).sum()), "both": int((front1 & topn & rep_ok).sum())},
        "eligible_new_and_promoted": len(set(ids_new) & promoted), "promoted_total": len(promoted),
        "layer1_rows": int(front1.sum()), "layer1_with_replicate_rule": int((front1 & rep_ok).sum()), "layer1_failing_replicate_rule": int((front1 & ~rep_ok).sum()),
        "nonpositive_or_noninteger_layers": int((layer.notna() & ((layer < 1) | (layer != layer.round()))).sum()),
        "rate_exactly_two_thirds_with_ge3_replicates_in_front_or_topn": int((((front1 | topn)) & (nrep >= float(fc["min_replicates"])) & (rate > 0.66) & (rate < 0.67)).sum()),
        "ids_new": ids_new,
    }
    # shortlist (novelty) under the same numeric rule
    nv = cfg["novelty"]
    flag_cols = [c for c in ("rank_selected", "rank_reserve", "rank_selected_provisional") if c in rk.columns]
    flags = pd.Series(False, index=rk.index)
    for c in flag_cols:
        flags |= rk[c].fillna(False).astype(bool)
    sl_all = flags | front1 | ((pos >= 1) & (pos <= float(nv["shortlist_top_n"])))
    sl_old = flags | (layer.notna() & (layer != 0)) | ((pos >= 1) & (pos <= float(nv["shortlist_top_n"])))
    res["shortlist_new_all_ranked"] = int(sl_all.sum())
    res["shortlist_old_all_ranked"] = int(sl_old.sum())
    res["shortlist_new_promoted"] = int(rk.loc[sl_all, "cand_id"].isin(promoted).sum())
    res["shortlist_old_promoted"] = int(rk.loc[sl_old, "cand_id"].isin(promoted).sum())
    res["_shortlist_new_promoted_ids"] = sorted(rk.loc[sl_all & rk["cand_id"].isin(promoted), "cand_id"])
    return res


# ---------------------------------------------------------------------------------------------------------------------------------------------------------- C: coverage matrix
def required_combos() -> dict:
    pc = yaml.safe_load(open(ROOT / "configs/predict.yaml"))
    prof = pc["profiles"]["finalist"]
    combos = []
    for pred in prof["predictors"]:
        if pred == "boltz2":
            name, seeds = "boltz2", [int(s) for s in prof["boltz2"]["seeds"]]
        else:
            name, seeds = "af2_multimer_v3", [int(prof["af2"]["seeds"][0])]
        for m in prof["receptor_models"]:
            for sc in prof["scenarios"]:
                for sd in seeds:
                    combos.append((name, m, sc, sd))
    screen = set()
    for pn in ("triage", "screen"):
        p = pc["profiles"][pn]
        for m in p["receptor_models"]:
            for sc in p["scenarios"]:
                for sd in p["boltz2"]["seeds"]:
                    screen.add(("boltz2", m, sc, int(sd)))
    return {"combos": combos, "screen": screen, "models": prof["receptor_models"], "scenarios": prof["scenarios"]}


def disk_scan(names_state: dict[str, str], open_ledger_tasks: set[str], at: float | None = None) -> dict:
    """Independent per-row evidence from runs/*/tasks/pred_*.  ok: predictions.tsv ok rows.  inflight: tasks without predictions.tsv/FAILED.json, or in squeue / open in ledger.
    failed: finished tasks whose rows are not ok (row status failed / FAILED.json)."""
    ok: dict[tuple, str] = {}
    inflight: dict[tuple, str] = {}
    failed: dict[tuple, list[str]] = collections.defaultdict(list)
    apfin_cands: set[str] = set()
    n_tasks = 0
    live = set(names_state) | open_ledger_tasks
    for jf in sorted(glob.glob(str(ROOT / "runs/*/tasks/pred_*/job.json"))):
        td = Path(jf).parent
        if at is not None and Path(jf).stat().st_mtime > at:          # time travel: the task did not exist yet at `at`
            continue
        try:
            job = jread(Path(jf))
        except ValueError:
            continue
        n_tasks += 1
        pname = job["predictor_name"]
        seeds = job["seeds"] if job["predictor"] == "boltz2" else list(job["settings"]["seeds"])[:1]
        need = job.get("need")
        keys = []
        for c in job["candidates"]:
            scs = job["scenarios"] if need is None else need.get(c["cand_id"], [])
            for sc in scs:
                for sd in seeds:
                    keys.append((c["cand_id"], pname, job["receptor_model_id"], sc, int(sd)))
        if re.match(r"^apfin[0-9a-f]{8}$", str(job.get("plan_id") or "")):
            apfin_cands.update(k[0] for k in keys)
        pt, fj = td / "predictions.tsv", td / "FAILED.json"
        if at is not None:                                          # only result files that existed at `at` count (file mtimes); open ledger jobs are passed in as of `at`
            if pt.exists() and pt.stat().st_mtime > at:
                pt = td / "predictions.tsv.__not_yet__"
            if fj.exists() and fj.stat().st_mtime > at:
                fj = td / "FAILED.json.__not_yet__"
        rowstat = {}
        if pt.exists():
            with open(pt, newline="") as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    rowstat[(r["cand_id"], r["predictor"], r["model_id"], r["terminal_scenario"], int(r["seed"]))] = r["status"]
        for k, s in rowstat.items():
            if s == "ok":
                ok.setdefault(k, td.name)
        unfinished = (not pt.exists()) and (not fj.exists())
        is_live = td.name in live
        for k in keys:
            if rowstat.get(k) == "ok":
                continue
            if unfinished or is_live:
                inflight.setdefault(k, td.name)
            else:
                failed[k].append(td.name)
    return {"ok": ok, "inflight": inflight, "failed": failed, "apfin_cands": apfin_cands, "n_tasks": n_tasks}


def open_ledger_task_names(ev: list[dict], until: float | None = None) -> set[str]:
    led = task_ledger(ev, until=until)
    out = set()
    for tid, L in led.items():
        ended = {x["job_id"] for x in L["ends"] if x["done"]}
        if any(str(s["job_id"]) not in ended for s in L["submits"]):
            out.add(tid)
    return out


def coverage_part(cands: list[str] | None, ev: list[dict], names_state: dict[str, str] | None = None, at: float | None = None) -> dict:
    req = required_combos()
    combos = req["combos"]
    screen = req["screen"]
    names_state = names_state if names_state is not None else ({r["name"]: r["state"] for r in squeue_rows()} if at is None else {})
    scan = disk_scan(names_state, open_ledger_task_names(ev, until=at), at=at)
    max_real = int(yaml.safe_load(open(ROOT / "configs/autopilot.yaml"))["predict"]["max_plan_attempts"])
    only = {c for c in combos if c not in screen}
    deep = set()
    for tbl in (scan["ok"], scan["inflight"], scan["failed"]):
        for (cid, pr, m, sc, sd) in tbl:
            if (pr, m, sc, sd) in only:
                deep.add(cid)
    admitted = {c for c in deep if c in scan["apfin_cands"]}
    pq = pd.read_parquet(ROOT / "ledger/predictions.parquet", columns=["cand_id", "predictor", "model_id", "terminal_scenario", "seed", "status", "template_mode"])
    pq = pq[(pq["status"] == "ok") & (pq["template_mode"] == "receptor_template_only")]
    pq_ok = set(zip(pq["cand_id"], pq["predictor"], pq["model_id"], pq["terminal_scenario"], pq["seed"].astype(int)))
    if cands is None:
        cands = sorted(deep | {k[0] for k in scan["ok"] if (k[1], k[2], k[3], k[4]) in {c for c in combos}} if False else deep)
    rows = {}
    for cid in cands:
        counts = collections.Counter()
        cells: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        in_parquet_not_tasks = 0
        for (pr, m, sc, sd) in combos:
            k = (cid, pr, m, sc, sd)
            if k in scan["ok"]:
                s = "done"
            elif k in scan["inflight"]:
                s = "running"
            elif k in scan["failed"]:
                s = "failed"
            else:
                s = "planned" if cid in admitted else "missing"
            if k in pq_ok and k not in scan["ok"]:
                in_parquet_not_tasks += 1
            if k in scan["ok"] and k not in pq_ok:
                pass
            counts[s] += 1
            cells[f"{pr}|{m}"][s] += 1
        deep_started = any(((pr, m, sc, sd) in only) and ((cid, pr, m, sc, sd) in scan["ok"] or (cid, pr, m, sc, sd) in scan["inflight"] or (cid, pr, m, sc, sd) in scan["failed"]) for (pr, m, sc, sd) in combos)
        if counts["done"] == len(combos):
            status = "finalist_complete"
        elif counts["planned"] + counts["missing"] + counts["failed"]:
            status = "gaps_open" if (cid in admitted or deep_started) else "not_started"
        else:
            status = "in_flight"
        rows[cid] = {"counts": dict(counts), "cells": {k: "/".join(str(v[s]) for s in ("done", "running", "planned", "failed", "missing")) for k, v in cells.items()}, "status": status,
                     "deep_started": deep_started, "admitted": cid in admitted, "ok_in_parquet_not_in_tasks": in_parquet_not_tasks}
    parquet_extra = {}
    done_task_keys = set(scan["ok"])
    # rows that the ledger parquet holds as ok but no task table has (would be re-planned): restricted to required rows of the evaluated candidates
    comboset = set(combos)
    n_pq_not_tasks = sum(1 for k in pq_ok if k[0] in set(cands) and (k[1], k[2], k[3], k[4]) in comboset and k not in done_task_keys)
    parquet_extra["required_rows_ok_in_parquet_but_not_in_task_tables"] = n_pq_not_tasks
    parquet_extra["required_rows_ok_in_task_tables_but_not_in_parquet"] = sum(1 for k in done_task_keys if k[0] in set(cands) and (k[1], k[2], k[3], k[4]) in comboset and k not in pq_ok)
    return {"n_required": len(combos), "required_by_class": dict(collections.Counter(f"{p}|{m}" for p, m, _s, _d in combos)), "n_candidates": len(rows), "rows": rows, "n_prediction_tasks": scan["n_tasks"],
            "n_deep_candidates": len(deep), "n_admitted_legacy": len(admitted), "parquet_vs_tasks": parquet_extra,
            "status_counts": dict(collections.Counter(r["status"] for r in rows.values())), "_scan": scan}


def read_snapshot(path: Path) -> dict[str, dict]:
    out = {}
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        for r in rd:
            cells = {k.split("[")[0]: v for k, v in r.items() if k and k.endswith("[d/r/p/f/m]")}
            out[r["cand_id"]] = {"status": r["finalist_status"], "cells": cells, "n_done": int(r["n_done"]), "n_running": int(r["n_running"]), "n_planned": int(r["n_planned"]), "n_failed": int(r["n_failed"]),
                                 "n_missing": int(r["n_missing"]), "admitted": r["admitted"], "rank_position": r["rank_position"], "rank_layer": r["rank_pareto_front"]}
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------------- compare with the implementation
def compare_impl(ind_elig: dict | None, ind_cov: dict | None, names_state: dict[str, str]) -> dict:
    os.environ["PYTHONNOUSERSITE"] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    from glp1r_design import autopilot as AP   # noqa: PLC0415  (only for the comparison)

    out: dict = {}
    cfg = AP.load_config()
    st = AP.load_state(cfg)
    t0 = time.time()
    bl = AP.stage2_backlog()
    out["stage2_backlog_impl"] = {"outstanding": bl["outstanding"], "by_state": bl["by_state"], "not_created": bl["not_created"], "not_runnable": bl["not_runnable"],
                                  "per_recipe": {k: {"runnable": v["runnable"], "not_created": v["not_created"], "done": v["done"], "by_state": v["by_state"], "not_runnable": v["not_runnable"]} for k, v in bl["per_recipe"].items()}}
    rk = AP.load_rank_table()
    elig = AP.finalist_eligible(rk, cfg)
    out["finalist_eligible_impl"] = {"n": len(elig), "ids": sorted(elig)}
    if ind_elig is not None:
        a, b = set(ind_elig["ids_new"]), set(elig)
        out["finalist_eligible_diff"] = {"only_independent": sorted(a - b), "only_impl": sorted(b - a)}
        sl = set(AP.shortlist_ids(cfg, st))
        out["shortlist_impl_n"] = len(sl)
        out["shortlist_diff"] = {"only_independent": sorted(set(ind_elig["_shortlist_new_promoted_ids"]) - sl), "only_impl": sorted(sl - set(ind_elig["_shortlist_new_promoted_ids"]))}
    if ind_cov is not None:
        rep = AP.finalist_coverage_report(cfg=cfg, state=st, names=set(names_state))
        ov, req = rep["overview"], rep["req"]
        out["coverage_impl_summary"] = rep["summary"]
        diffs = []
        for cid, r in ind_cov["rows"].items():
            c = ov["rows"].get(cid)
            if c is None:
                diffs.append({"cand_id": cid, "issue": "not in the implementation's work set"})
                continue
            impl_cells = {AP.class_label(req, k): "/".join(str(v[s]) for s in ("done", "running", "planned")) + "/" + str(v["failed"] + v["failed_terminal"]) + "/" + str(v["missing"]) for k, v in c.by_class.items()}
            if impl_cells != r["cells"] or c.status != r["status"]:
                diffs.append({"cand_id": cid, "independent": {"status": r["status"], "cells": r["cells"]}, "impl": {"status": c.status, "cells": impl_cells}})
        out["coverage_diff_vs_impl"] = {"compared": len(ind_cov["rows"]), "n_diff": len(diffs), "diffs": diffs[:20]}
        out["impl_work_set_not_in_independent_list"] = sorted(set(ov["rows"]) - set(ind_cov["rows"]))[:50]
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "backlog", "eligible", "coverage"])
    ap.add_argument("--compare", action="store_true", help="also call the implementation (autopilot.py) and diff against the independent numbers")
    ap.add_argument("--out", default=str(ROOT / "tmp/verifyB/independent.json"))
    ap.add_argument("--snapshot", default=str(ROOT / "reports/finalist_coverage.tsv"))
    ap.add_argument("--all-candidates", action="store_true", help="coverage for every candidate with finalist-only evidence on disk (default) -- else only the snapshot's candidates")
    ap.add_argument("--timetravel", action="store_true", help="coverage as it was when reports/finalist_coverage.tsv was written (file mtimes, ledger as of then), cell by cell against that file")
    a = ap.parse_args()
    ev = ledger_events()
    res: dict = {"utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    names_state = {r["name"]: r["state"] for r in squeue_rows()}
    res["squeue_jobs"] = len(names_state)
    ind_elig = ind_cov = None
    if a.part in ("all", "backlog"):
        res["backlog"] = backlog_part(ev)
    if a.part in ("all", "eligible"):
        ind_elig = res["eligible"] = eligible_part()
    if a.part in ("all", "coverage"):
        snap = read_snapshot(Path(a.snapshot)) if Path(a.snapshot).exists() else {}
        cov = coverage_part(None if a.all_candidates else None, ev, names_state)
        # also candidates of the snapshot that have no deep evidence now (cannot happen unless rows vanished) -> make sure they are evaluated
        missing_from_scan = [c for c in snap if c not in cov["rows"]]
        if missing_from_scan:
            cov2 = coverage_part(sorted(set(cov["rows"]) | set(missing_from_scan)), ev, names_state)
            cov = cov2
        ind_cov = cov
        res["coverage"] = {k: v for k, v in cov.items() if k != "_scan"}
        # compare with the snapshot (monotone expectations: done only grows, nothing completed is lost)
        cmp_rows = {}
        regress = []
        for cid, s in snap.items():
            r = cov["rows"].get(cid)
            if not r:
                continue
            d_now = r["counts"].get("done", 0)
            cmp_rows[cid] = {"snapshot_done": s["n_done"], "now_done": d_now, "snapshot_status": s["status"], "now_status": r["status"]}
            if d_now < s["n_done"]:
                regress.append(cid)
        res["coverage_vs_snapshot"] = {"snapshot_candidates": len(snap), "snapshot_file_mtime_utc": dt.datetime.fromtimestamp(Path(a.snapshot).stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if snap else None,
                                       "done_regressed": regress, "not_in_independent": [c for c in snap if c not in cov["rows"]], "rows": cmp_rows}
    if a.timetravel:
        snap = read_snapshot(Path(a.snapshot))
        T = Path(a.snapshot).stat().st_mtime
        trials = []
        for off in (0, 30, 60, 90, 120, 180, 240, 300, 420, 600):
            cov = coverage_part(sorted(snap), ev, at=T - off)
            diffs = []
            for cid, sv in snap.items():
                r = cov["rows"].get(cid)
                if r is None or r["cells"] != sv["cells"] or r["status"] != sv["status"]:
                    diffs.append({"cand_id": cid, "snapshot": {"status": sv["status"], "cells": sv["cells"]}, "reconstructed": None if r is None else {"status": r["status"], "cells": r["cells"]}})
            trials.append({"offset_s": off, "at_utc": dt.datetime.fromtimestamp(T - off, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "n_candidates": len(snap), "n_cell_or_status_diffs": len(diffs), "diffs": diffs[:12]})
        best = min(trials, key=lambda x: x["n_cell_or_status_diffs"])
        res["timetravel"] = {"snapshot": a.snapshot, "snapshot_mtime_utc": dt.datetime.fromtimestamp(T, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "best": best, "all_offsets": [{k: v for k, v in t.items() if k != "diffs"} for t in trials]}
    if a.compare:
        res["compare"] = compare_impl(ind_elig, ind_cov, names_state)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps({k: (v if k in ("utc", "squeue_jobs") else "...") for k, v in res.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

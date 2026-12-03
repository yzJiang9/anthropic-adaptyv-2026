#!/usr/bin/env python
"""Read-only validation of the three P1 fixes of the independent review (reports/codex_progress_review_2026-10-13.md) on the REAL campaign state.

Writes NOTHING (no ledger, state, report or config file; the only exception is the opt-in --write-coverage-files) and submits NOTHING: it reads ledger/, runs/, configs/ and calls the autopilot's new functions; the finalist planner
runs with a dry context and a stand-in for `predict.submit_plan` that only returns `dry_run` (no sbatch --test-only either).

  PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/autopilot_validate_p1.py [--cut 2026-10-13T20:35:00Z] [--json out.json]

P1-1  stage-2 backlog: state mix of the active prod stage-2 recipes reconstructed from the job ledger just BEFORE the 83 re-arming `retry` events (cut) and now, with the
      old formula (target - done) and the new one (runnable only).
P1-2  finalist coverage: required combinations per candidate, status of every started finalist, the review's examples, and what the next cycle would submit.
P1-3  Pareto layers: finalist-eligible and novelty-shortlist counts with the old (any layer) and the new (layer 1) rule on the current ranking table.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import sys
import time

import pandas as pd

from glp1r_design import autopilot as A
from glp1r_design import campaign, paths, slurm


def p11(cut: str) -> dict:
    cfg = slurm.load_config()
    now = time.time()
    snap = campaign._load_snapshot()
    events = slurm.read_events()
    recipes, _e, _w = campaign.load_recipes()
    runs = campaign.list_runs()
    out: dict = {"cut_utc": cut}
    for label, ev in (("before_rearm", [e for e in events if e["utc"] < cut]), ("now", events)):
        table = slurm.build_table(ev)
        mix: collections.Counter = collections.Counter()
        per: dict = {}
        old_formula = 0
        new_formula = 0
        for rid, r in sorted(recipes.items()):
            if (r.params or {}).get("variant") != "staged_stage2" or r.stage != "prod" or not (r.scheduling or {}).get("active", True) or r.n_tasks_target is None:
                continue
            rh = campaign.recipe_task_hash(r)
            cur = [x for x in runs if x.recipe_id == rid and x.recipe_hash == rh]
            tasks = campaign.list_tasks(cur[-1]) if cur else {}
            states = collections.Counter(campaign.derive_task_state(t, r, table, snap, now, cfg).state for t in tasks.values())
            cl = A.classify_task_counts(states, int(r.n_tasks_target))
            per[rid] = {"target": int(r.n_tasks_target), "states": dict(states), "runnable": cl["runnable"]}
            mix.update(states)
            old_formula += max(0, int(r.n_tasks_target) - states.get("done", 0))
            new_formula += cl["runnable"]
        out[label] = {"state_mix": dict(mix), "old_outstanding_target_minus_done": old_formula, "new_outstanding_runnable_only": new_formula, "cap": int(A.load_config()["stage2"]["max_outstanding_stage2_tasks"]), "per_recipe": per}
    b = A.stage2_backlog()
    out["committed_campaign_state_json"] = {"outstanding": b["outstanding"], "by_state": b["by_state"], "not_created": b["not_created"], "not_runnable": b["not_runnable"]}
    cfg2 = A.load_config()                                           # the stage-2 step as the next real cycle would run it (dry: writes nothing, creates nothing)
    ctx = A.Ctx(cfg=cfg2, dry=True, now=time.time(), max_submit=0, state=A.load_state(cfg2))
    A.step_sync(ctx)
    s2 = A.step_stage2(ctx)
    out["stage2_step_dry_run"] = {"gen_open": s2.get("gen_open"), "skipped": s2.get("skipped"), "outstanding_stage2_tasks": s2.get("outstanding_stage2_tasks"), "backlog": s2.get("stage2_backlog"),
                                  "cap": cfg2["stage2"]["max_outstanding_stage2_tasks"], "parents": s2.get("parents"),
                                  "pending_recipes": [{"recipe_id": pe["recipe_id"], "n_tips": pe["n_tips"], "created": pe["created"]} for v in ctx.state["stage2"].values() for pe in (v.get("pending") or [])]}
    return out


def p13(cfg: dict) -> dict:
    rk = A.load_rank_table()
    out: dict = {"ranking_rows": int(len(rk)), "rank_table_mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime((A._p(cfg["rank"]["out_dir"]) / "ranking.parquet").stat().st_mtime))}
    out["layer_histogram"] = {("NA" if pd.isna(k) else int(k)): int(v) for k, v in rk["rank_pareto_front"].value_counts(dropna=False).sort_index().items()}
    fc = cfg["predict"]["finalist"]
    legacy = set()
    for _, r in rk.iterrows():                                     # the rule as it was: _truthy(layer) -> every layer counts as 'on the front'
        pos, rate, nrep = A._fnum(r.get("rank_position")), A._fnum(r.get("rank_principal_joint_pass_rate")), A._fnum(r.get("rank_n_principal_replicates"))
        if ((A._truthy(r.get("rank_pareto_front"))) or (pos is not None and pos <= float(fc["top_n"]))) and rate is not None and nrep is not None \
                and rate >= float(fc["min_replicate_pass_rate"]) and nrep >= float(fc["min_replicates"]):
            legacy.add(r["cand_id"])
    new = set(A.finalist_eligible(rk, cfg))
    out["finalist_eligible"] = {"old_rule_any_layer": len(legacy), "new_rule_layer_1_or_top_n": len(new), "spurious_removed": len(legacy - new), "missing_added": len(new - legacy),
                                "top_n": fc["top_n"], "layers_of_removed": dict(collections.Counter(int(rk.set_index("cand_id").loc[c, "rank_pareto_front"]) for c in legacy - new))}
    st = A.load_state(cfg)
    c2 = copy.deepcopy(cfg)
    flags = [c for c in ("rank_selected", "rank_reserve", "rank_selected_provisional") if c in rk.columns]
    old_sl = [r["cand_id"] for _, r in rk.iterrows() if any(A._truthy(r.get(c)) for c in flags + ["rank_pareto_front"]) or ((A._fnum(r.get("rank_position")) or 1e9) <= int(cfg["novelty"]["shortlist_top_n"]))]
    new_sl = A.shortlist_ids(c2, {"promoted": {c: 1 for c in rk["cand_id"]}})
    out["novelty_shortlist_all_ranked"] = {"old_rule": len(old_sl), "new_rule": len(new_sl)}
    out["novelty_shortlist_promoted_only"] = {"old_rule": len([c for c in old_sl if c in st["promoted"]]), "new_rule": len(A.shortlist_ids(cfg, st))}
    return out


def p12(cfg: dict) -> dict:
    ctx = A.Ctx(cfg=cfg, dry=True, now=time.time(), max_submit=int(cfg["cycle"]["max_submit_per_cycle"]), state=A.load_state(cfg))
    scfg = slurm.load_config()
    ctx.qv = slurm.refresh_queue(scfg)                              # read-only squeue
    cands, _rej = A.read_accepted_candidates(cfg)
    ctx.cache["cands"] = cands
    rep = A.finalist_coverage_report(ctx)
    ov, req, scan = rep["overview"], rep["req"], rep["scan"]
    out: dict = {"required_definition": rep["summary"]["definition"], "summary": rep["summary"]}
    rows = ov["rows"]
    incomplete = [c for c in ov["active"] if rows[c].status != "finalist_complete"]
    out["active_not_complete"] = len(incomplete)
    out["active_missing_by_class"] = {}
    for c in incomplete:
        for (a, m), b in rows[c].by_class.items():
            n = b["planned"] + b["missing"] + b["failed"]
            if n:
                k = A.class_label(req, (a, m))
                out["active_missing_by_class"][k] = out["active_missing_by_class"].get(k, 0) + n
    # the review's examples
    st = ctx.state
    ex = {}
    for pid in ("apfin5df81eae", "apfinc03b0df1"):
        pl = st["plans"].get(pid)
        if not pl:
            continue
        plan = json.load(open(paths.ROOT / pl["plan_file"]))
        cids = sorted({c["cand_id"] for j in plan["jobs"] for c in j["candidates"]})
        ex[pid] = {"planned_jobs": len(plan["jobs"]), "submitted_jobs": len(pl["job_keys_submitted"]), "candidates": cids,
                   "now": {c: {"status": rows[c].status, "done": rows[c].counts["done"], "running": rows[c].counts["running"], "planned": rows[c].counts["planned"], "failed": rows[c].counts["failed"]} for c in cids if c in rows}}
    out["review_examples"] = ex
    c0 = "G1R-PEP1-998733bd1c63"
    if c0 in rows:
        r = rows[c0]
        out["G1R-PEP1-998733bd1c63"] = {"status": r.status, "counts": r.counts, "classes_with_gaps": {A.class_label(req, k): {s: n for s, n in v.items() if n and s != "done"} for k, v in r.by_class.items() if any(n for s, n in v.items() if s != "done")}}
    # old rule: candidates excluded from finalist planning by `deep` although they have required rows missing
    ps = cfg["predict"]["principal_stratum"]
    deep_old = {r["cand_id"] for r in A.load_prediction_rows() if r.get("status") == "ok" and (r.get("model_id") != ps["model_id"] or r.get("predictor") == "af2_multimer_v3" or str(r.get("terminal_scenario", "")).startswith("tag_"))}
    inc_old = [c for c in deep_old if c in rows and rows[c].status != "finalist_complete"]
    out["old_deep_rule"] = {"candidates_with_deep_ok_row": len(deep_old & {c.cand_id for c in cands}), "of_which_incomplete_under_the_new_definition": len(inc_old),
                            "done_rows_distribution_of_those": dict(sorted(collections.Counter(rows[c].counts["done"] for c in inc_old).items()))}
    # what the next cycle would submit (dry run: a stand-in for predict.submit_plan returns `dry_run`; nothing is created, nothing is sent to Slurm, not even sbatch --test-only)
    captured: list = []
    A._submit_plan = lambda plan, only, dry: captured.append((plan, list(only))) or {"tasks": [{"state": "dry_run"} for _ in only]}

    def describe(plan) -> list:
        return [{"job_key": j["job_key"], "predictor": j["predictor_name"], "model": j["receptor_model_id"], "scenarios": j["scenarios"], "seeds": j["seeds"], "candidates": len(j["candidates"]),
                 "rows": sum(len(v) * len(j["seeds"]) for v in j["need"].values())} for j in plan["jobs"]]

    fp = A.plan_finalists(ctx, cands, [])
    out["next_cycle_dry_run_now"] = {**fp, "jobs": describe(captured[-1][0]) if captured else []}
    # what-if: the same planner with 16 free task slots (the real cap is `predict.finalist.max_outstanding_tasks`, all slots are in use at the moment of this validation)
    cfg2 = copy.deepcopy(cfg)
    cfg2["predict"]["finalist"]["max_outstanding_tasks"] = A.count_outstanding_pred_tasks("finalist") + 16
    ctx2 = A.Ctx(cfg=cfg2, dry=True, now=time.time(), max_submit=24, state=A.load_state(cfg2), qv=ctx.qv)
    ctx2.cache["cands"] = cands
    captured.clear()
    fp2 = A.plan_finalists(ctx2, cands, [])
    out["next_cycle_dry_run_with_16_free_task_slots"] = {**fp2, "jobs": describe(captured[-1][0]) if captured else []}
    if captured:
        keys = [k for j in captured[-1][0]["jobs"] for k in A._job_keys(j)]
        out["next_cycle_dry_run_with_16_free_task_slots"]["rows_submitted"] = len(keys)
        out["next_cycle_dry_run_with_16_free_task_slots"]["rows_submitted_twice_within_the_plan"] = len(keys) - len(set(keys))
        scan = rep["scan"]
        out["next_cycle_dry_run_with_16_free_task_slots"]["rows_already_done_or_in_flight"] = sum(1 for k in set(keys) if k in scan.ok or k in scan.inflight)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cut", default="2026-10-13T20:35:00Z", help="job-ledger cut for the 'before the re-arm' state of P1-1 (UTC ISO)")
    ap.add_argument("--json", default=None, help="also write the result to this (new) JSON file")
    ap.add_argument("--skip", nargs="*", default=[], choices=["p11", "p12", "p13"])
    ap.add_argument("--write-coverage-files", action="store_true", help="ALSO write reports/finalist_coverage.tsv and reports/finalist_coverage_detail.tsv from the current disk state "
                    "(exactly what the autopilot's status step writes every cycle; default off: this script is read-only)")
    a = ap.parse_args()
    cfg = A.load_config()
    res: dict = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "root": str(paths.ROOT)}
    for name, fn in (("p11", lambda: p11(a.cut)), ("p12", lambda: p12(cfg)), ("p13", lambda: p13(cfg))):
        if name not in a.skip:
            res[name] = fn()
    if a.write_coverage_files:
        ctx = A.Ctx(cfg=cfg, dry=False, now=time.time(), max_submit=0, state=A.load_state(cfg))
        ctx.qv = slurm.refresh_queue(slurm.load_config())
        rep = A.finalist_coverage_report(ctx)
        main_f, detail_f = A.coverage_paths(cfg)
        A.atomic_write_text(main_f, rep["tsv"])
        A.atomic_write_text(detail_f, rep["detail_tsv"])
        res["coverage_files_written"] = [str(main_f), str(detail_f)]
    txt = json.dumps(res, indent=1, default=str)
    print(txt)
    if a.json:
        open(a.json, "x").write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

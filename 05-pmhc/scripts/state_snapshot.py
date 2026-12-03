#!/usr/bin/env python3
"""Write the FACTUAL part of RUN_STATE.json from Slurm and the files on disk (review 2026-11-01, D-025).

    state_snapshot.py [--note 'text'] [--run-tests] [--dry-run]

Why: the hand-written fields of RUN_STATE.json (phase, gates, counts, next_actions) lag behind the work and contradicted BLOCKERS/DECISIONS (e.g. 'binder-prescreen not installed').
This script replaces the section `live` completely on every call (no stale keys survive) with
  running_jobs / queue    squeue of this user for pmhc jobs (job id, name, state, elapsed),
  runs                    for every runs/<id>: done (DONE.json) | failed (FAILED*.json without DONE.json) | quarantined | no_marker, plus the marker file names,
  tables                  rows and status counts of every analysis/pos_neg_*.tsv (summary digests excluded), totals per family,
  evidence                binders per evidence matrix file, nopep_drop_robust / WT predicted_drop counts where the columns exist,
  novelty                 class-status counts of analysis/novelty_class_status.tsv, prescreen target-arm verdicts, state of the reference DB build (job + directory),
  tests                   result of a pytest run when --run-tests is given,
  stale_check             top-level narrative keys whose text mentions things that the files contradict (reported, never silently fixed).
A job id is not a result: a run counts as done only with DONE.json.  Narrative keys (phase, phase_status, gates, next_actions, counts) are NOT authoritative any more; read `live` first.
"""
import argparse, json, os, subprocess, sys, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import state as S   # atomic load/save of RUN_STATE.json


def sh(cmd):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout
    except Exception as e: return f"ERR {e}"


def queue():
    out = sh("squeue -u $USER -h -o '%i|%j|%T|%M|%P|%R'")
    jobs = []
    for ln in out.strip().splitlines():
        i, n, st, el, part, rs = (ln.split("|") + [""] * 6)[:6]
        if n.startswith("pmhc") or "pmhc" in n: jobs.append(dict(job_id=i, name=n, state=st, elapsed=el, partition=part, nodelist_or_reason=rs))
    return jobs


def runs(q):
    """state per run directory.  A job id is not a result: 'done' needs DONE.json in the run directory or in EVERY marker-carrying sub-directory (seed*/agg*/...).
    'failed_marker_only' = a FAILED*.json without DONE.json (can be stale: e.g. R003, D-009) -> read the run's own notes before trusting it."""
    names = [j["name"] for j in q]
    res, counts = {}, {}
    for d in sorted((ROOT / "runs").iterdir()):
        if not d.is_dir(): continue
        top = sorted(p.name for p in d.glob("*.json") if p.name.startswith(("DONE", "FAILED", "QUARANTINED")))
        subs = {}
        for sd in sorted(x for x in d.iterdir() if x.is_dir()):
            mk = sorted(p.name for p in sd.glob("*.json") if p.name.startswith(("DONE", "FAILED")))
            if mk: subs[sd.name] = mk
        has_done = lambda mk: "DONE.json" in mk
        if "QUARANTINED.json" in top: st = "quarantined"
        elif has_done(top) or (subs and all(has_done(m) for m in subs.values())): st = "done"
        elif any(d.name in n for n in names): st = "running_or_queued"
        elif any(m.startswith("FAILED") for m in top) or any(m.startswith("FAILED") for mk in subs.values() for m in mk): st = "failed_marker_only"
        else: st = "no_marker"
        res[d.name] = dict(state=st, markers=top, sub_markers=subs); counts[st] = counts.get(st, 0) + 1
    return res, counts


def tables():
    import pandas as pd
    fam, tot = {}, {}
    for p in sorted((ROOT / "analysis").glob("pos_neg_*.tsv")):
        if p.name.endswith(".summary.tsv"): continue
        try: d = pd.read_csv(p, sep="\t", usecols=["binder", "state", "status"])
        except Exception as e: fam[p.name] = dict(error=str(e)[:80]); continue
        key = p.name.replace("pos_neg_", "").split("_s")[0].split("_shard")[0].replace(".tsv", "")
        fam[p.name] = dict(rows=len(d), status=d.status.value_counts().to_dict(), binders=int(d.binder.nunique()))
        t = tot.setdefault(key, dict(rows=0, ok=0, not_ok=0)); t["rows"] += len(d); t["ok"] += int(d.status.isin(["ok", "ok_partial"]).sum()); t["not_ok"] += int((~d.status.isin(["ok", "ok_partial"])).sum())
    return fam, tot


def evidence():
    import pandas as pd
    out = {}
    for p in sorted((ROOT / "analysis").glob("evidence_matrix*.tsv")):
        if p.name.endswith(".completeness.tsv"): continue
        d = pd.read_csv(p, sep="\t"); e = dict(binders=len(d))
        for c in ("wt_category", "nopep_category", "nopep_category_common", "nopep_drop_robust", "pos_tier"):
            if c in d: e[c] = {str(k): int(v) for k, v in d[c].value_counts(dropna=False).items()}
        out[p.name] = e
    return out


def novelty():
    import pandas as pd
    out = {}
    p = ROOT / "analysis/novelty_class_status.tsv"
    if p.exists(): out["class_status"] = {str(k): int(v) for k, v in pd.read_csv(p, sep="\t").class_status.value_counts().items()}
    r = ROOT / "runs/PS1_target_arm/report.csv"
    if r.exists(): out["prescreen_target_arm_verdict"] = {str(k): int(v) for k, v in pd.read_csv(r).verdict.value_counts().items()}
    db = Path("/vast/palmer/scratch/gerstein/yj329/pmhc/prescreen-dbs")
    out["prescreen_reference_dbs"] = dict(dir_exists=db.exists(), entries=sorted(x.name for x in db.iterdir())[:20] if db.exists() else [], note="complete only when the PS2 build job has a DONE marker in runs/PS2_build_dbs")
    out["prescreen_venv_exists"] = (ROOT / "envs/prescreen_venv/bin/python").exists()
    return out


def stale_check(d):
    msgs = []
    txt = json.dumps({k: d.get(k) for k in ("blockers_open", "next_actions", "phase", "phase_status", "gates")}, ensure_ascii=False)
    if (ROOT / "envs/prescreen_venv/bin/python").exists() and ("B-09" in txt and "needs the user" in txt or "binder-prescreen install" in txt):
        msgs.append("narrative still lists the binder-prescreen install as open, but envs/prescreen_venv exists (D-023)")
    if "wave 1 running" in str(d.get("phase", "")) and (ROOT / "analysis/evidence_matrix_D1_none.tsv").exists(): msgs.append("phase text says 'wave 1 running' but D1/E1/W2 artefacts exist")
    if d.get("counts", {}).get("tests_passed") not in (None,) and "live" in d and d["live"].get("tests", {}).get("passed") not in (None, d["counts"]["tests_passed"]): msgs.append("counts.tests_passed differs from the last measured test count")
    return msgs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--note", default="state_snapshot: live section regenerated from Slurm and files"); ap.add_argument("--run-tests", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    d = S.load()
    q = queue(); rr, rc = runs(q); fam, tot = tables()
    live = dict(generated_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), authority="derived from Slurm + files; if it disagrees with the narrative fields, this section wins",
                queue=q, run_counts=rc, runs=rr, pos_neg_totals=tot, pos_neg_tables=fam, evidence=evidence(), novelty=novelty())
    if a.run_tests:
        o = sh(f"cd {ROOT} && {sys.executable} -I -m pytest tests -q -p no:cacheprovider 2>&1 | tail -3")
        live["tests"] = dict(tail=o.strip().splitlines()[-1] if o.strip() else "", raw_tail=o.strip()[-300:])
        import re
        m = re.search(r"(\d+) passed", o); f = re.search(r"(\d+) failed", o)
        live["tests"].update(passed=int(m.group(1)) if m else None, failed=int(f.group(1)) if f else 0)
    live["stale_check"] = stale_check(d)
    if a.dry_run:
        print(json.dumps(live, indent=1, ensure_ascii=False)); return
    d["live"] = live
    d.setdefault("history", []).append(dict(utc=live["generated_utc"], note=a.note, keys=["live"]))
    S.save(d)
    print(f"RUN_STATE.json live section written: {len(live['queue'])} pmhc jobs in queue; runs {rc}; pos_neg totals {tot}")
    for m in live["stale_check"]: print("STALE:", m)


if __name__ == "__main__":
    main()

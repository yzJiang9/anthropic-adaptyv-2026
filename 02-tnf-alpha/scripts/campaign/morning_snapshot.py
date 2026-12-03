#!/usr/bin/env python
"""Write reports/snapshot_latest.md: one readable page with the current gate table of the research set, the lists selected under each rule version, the G3 calibration verdict
and the evidence still missing. Everything is read from tables/files (no number is typed here). It is a SNAPSHOT of a moving campaign, not the final report.
usage: morning_snapshot.py [--pool tables/research_set_v2.tsv] [--out reports/snapshot_latest.md]
"""
import argparse
import datetime
import glob
import os
import subprocess
import sys

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"


def run_select(rules, g8, pool):
    out, log = f"{PROJ}/work/_snap_{rules}_{g8}.tsv", f"{PROJ}/work/_snap_{rules}_{g8}_log.tsv"
    r = subprocess.run([PY, f"{PROJ}/scripts/campaign/final_select.py", "--rules", rules, "--g8", g8, "--pool", pool, "--out", out, "--log", log], capture_output=True, text=True)
    if r.returncode != 0:
        return None, None, r.stderr[-400:]
    return pd.read_csv(out, sep="\t"), pd.read_csv(log, sep="\t", index_col=0), r.stdout.strip().splitlines()[-2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", default=f"{PROJ}/tables/research_set_v2.tsv"); ap.add_argument("--out", default=f"{PROJ}/reports/snapshot_latest.md"); a = ap.parse_args()
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    pool = pd.read_csv(a.pool, sep="\t", index_col=0)
    L = [f"# Campaign snapshot ({datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%MZ})", "",
         "> Preliminary computational results. The tables reflect the state of the campaign at the time shown.", ""]
    # ---- G3 calibration verdict
    L += ["## G3 calibration", ""]
    cs = f"{PROJ}/tables/g3_seed_calibration_summary.tsv"
    if os.path.exists(cs):
        r = subprocess.run([PY, f"{PROJ}/scripts/campaign/g3_seed_calibration.py"], capture_output=True, text=True)
        verdict = [l for l in r.stdout.splitlines() if l.startswith("ADOPTION TEST")]
        L += [f"- {verdict[0] if verdict else 'unavailable'}", "", "```", pd.read_csv(cs, sep="\t").to_string(index=False), "```", ""]
    else:
        L += ["- Calibration results are pending.", ""]
    adopted = os.path.exists(f"{PROJ}/reports/selection_rules_v3.md")
    # ---- gate table (v2, strict G8)
    sel2, log2, msg2 = run_select("v2", "strict", a.pool)
    L += ["## Research set by gate (v2, strict G8)", "", f"`{msg2}`", ""]
    if log2 is not None:
        cols = [c for c in log2.columns if c.startswith("G") and c[1:2].isdigit()] + ["novelty_level_blog", "novelty_struct_level", "novelty_seq_max_pident", "score_ph", "score_mouse", "score_human", "total"]
        t = log2[cols].copy()
        t.columns = [c.replace("_af2_human", "").replace("_boltz_human_seeds", "").replace("_pose_human", "").replace("_af2_seed_replicate", "").replace("_structure_quality", "").replace("_developability", "").replace("_novelty", "").replace("_sequence", "") for c in cols]
        t = t.round(2)
        L += ["```", t.to_string(), "```", ""]
    # ---- lists
    L += ["## Selection by rule version", ""]
    combos = [("v1", "strict"), ("v2", "strict"), ("v1", "seqonly"), ("v2", "seqonly")] + ([("v3", "strict"), ("v3", "seqonly")] if adopted else [])
    for rules, g8 in combos:
        s, lg, msg = run_select(rules, g8, a.pool)
        ids = [] if s is None else s.design_id.tolist()
        L += [f"- **{rules} / G8 {g8}**: {len(ids)} designs — {', '.join(ids) if ids else 'none'}"]
    L += ["", "The strict and sequence-only settings are reported separately. Version 3 is listed if adopted.", ""]
    # ---- missing evidence
    L += ["## Outstanding evidence", ""]
    m = u.loc[u.index.intersection(pool.index), "missing_evidence"].fillna("").str.split(";").explode()
    L += [f"- {k}: {v} designs" for k, v in m[m != ""].value_counts().items()] or ["- None"]
    L += ["", "## Compute usage", ""]
    q = subprocess.run("squeue -u $USER -h -o '%T|%j|%b' | grep -v sqtl", shell=True, capture_output=True, text=True).stdout.splitlines()
    n_run = sum(1 for l in q if l.startswith("RUNNING") and "gpu" in l); n_pend = sum(1 for l in q if l.startswith("PENDING") and "gpu" in l)
    L += [f"- GPU jobs: {n_run} running, {n_pend} pending.", ""]
    open(a.out, "w").write("\n".join(L) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()

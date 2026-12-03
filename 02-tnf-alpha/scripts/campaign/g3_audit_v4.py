#!/usr/bin/env python
"""G3 audit for selection rules v4 (deliverable R2.1): what the Boltz-2 multi-seed gate actually does, under four
configurations, for every design in the pool.  Writes tables/g3_audit_v4.tsv.  Reads only; changes no rule.

Background (independent review 2026-10-09 section 6): reports/selection_rules_v3.md says "exclude the defective seed 3
(qc_strict)", but tables/g3_verdict.json has mode='none', so scripts/campaign/final_select.py --rules v3 falls back to
the v1 criterion over ALL seeds present.  The rule LABEL therefore did not identify an executed configuration.
v4 PINS configuration (a); it never reads g3_verdict.json.  (b)-(d) are reported side by side and are NOT adopted;
they must never be used to rescue a design.

Configurations
  (a) executed  -- what scripts/campaign/final_select.py has been running (v1 criterion as CODED, and v4-G3):
                   n_runs >= 2 over all Boltz-2 human seeds present; min(ipSAE) >= 0.30 and median(ipSAE) >= 0.50.
  (b) v1_text_seeds1to3 -- the same criterion restricted to seeds 1-3.  NOTE (verified, see --check-wording):
                   reports/selection_rules_v1.md does NOT contain a "seeds 1-3" restriction; its G3 row reads
                   "at least 2 runs (seeds), all runs ipSAE >= 0.30 and median >= 0.50".  "seeds 1-3" is the
                   HISTORICAL AVAILABILITY reading (only seeds 1-3 existed when v1 was fixed, 2026-10-08 ~05:15Z)
                   and the name of the calibration criterion strict_1to3 in scripts/campaign/g3_seed_calibration.py.
                   reports/redesign_20261010/input_snapshot.json and reports/selection_rules_v4.md section 0.1 both
                   attribute the "seeds 1-3" wording to selection_rules_v1.md; that attribution is inaccurate.
  (c) v3_text_qc_strict -- reports/selection_rules_v3.md as written: drop the QC-defective seed(s) [3], then require
                   >= 4 remaining seeds, all ipSAE >= 0.30, median >= 0.50.  (--defective overrides the seed list.)
  (d) majority_1to6 -- the non-adopted candidate of reports/g3_seed_calibration_plan.md: >= 5 seeds, median >= 0.50,
                   >= 60 % of seeds with ipSAE >= 0.30.

Tri-state semantics are the project's: 'pass' / 'fail' / 'pending' (not enough seeds = pending, never a pass).
usage: g3_audit_v4.py [--pool tables/research_set_v2.tsv|all|<file of design ids>] [--out tables/g3_audit_v4.tsv]
                      [--defective 3] [--finalists <file of design ids>] [--check-wording] [--quiet]
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

PROJ = os.environ.get("TNF_PROJ", "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_identity as ri  # noqa: E402

SEEDS = list(range(1, 7))
CONFIGS = ["executed", "v1_text_seeds1to3", "v3_text_qc_strict", "majority_1to6"]
# the configuration v4 pins; the only one used by final_select_v4.py
V4_CONFIG = "executed"


def _tri(ok, known):
    return "pass" if (known and ok) else ("fail" if known else "pending")


def strict(vals, need_n):
    """v1/v4 criterion on the given per-seed ipSAE values: >= need_n seeds, all >= 0.30, median >= 0.50"""
    v = np.asarray([x for x in vals if x == x], float)
    if len(v) < need_n:
        return "pending", f"only {len(v)} seed(s), need {need_n}"
    ok_min, ok_med = v.min() >= 0.30, float(np.median(v)) >= 0.50
    why = [] if (ok_min and ok_med) else ([f"min {v.min():.3f} < 0.30"] if not ok_min else []) + ([f"median {np.median(v):.3f} < 0.50"] if not ok_med else [])
    return _tri(ok_min and ok_med, True), "; ".join(why)


def majority(vals, need_n=5):
    v = np.asarray([x for x in vals if x == x], float)
    if len(v) < need_n:
        return "pending", f"only {len(v)} seed(s), need {need_n}"
    ok_med, frac = float(np.median(v)) >= 0.50, float((v >= 0.30).mean())
    why = [] if (ok_med and frac >= 0.60) else ([f"median {np.median(v):.3f} < 0.50"] if not ok_med else []) + ([f"frac>=0.30 {frac:.2f} < 0.60"] if frac < 0.60 else [])
    return _tri(ok_med and frac >= 0.60, True), "; ".join(why)


def read_pool(pool, index):
    """pool = 'all' | a tsv with a design_id index/column | a text file of design ids"""
    if pool == "all":
        return list(index)
    p = pool if os.path.isabs(pool) else os.path.join(PROJ, pool)
    if p.endswith(".tsv"):
        d = pd.read_csv(p, sep="\t", low_memory=False)
        col = "design_id" if "design_id" in d.columns else d.columns[0]
        ids = [str(x) for x in d[col]]
    else:
        ids = [l.strip() for l in open(p) if l.strip() and not l.startswith("#")]
    return [d for d in dict.fromkeys(ids) if d in set(index)]


def audit(u, ids, defective=(3,)):
    """per-design G3 under the four configurations; u = unified_candidates-like frame indexed by design_id"""
    rows = []
    for d in ids:
        r = u.loc[d]
        per = {k: (float(r[f"boltz_h_ipsae_s{k}"]) if f"boltz_h_ipsae_s{k}" in u.columns and r[f"boltz_h_ipsae_s{k}"] == r[f"boltz_h_ipsae_s{k}"] else np.nan) for k in SEEDS}
        present = [k for k in SEEDS if per[k] == per[k]]
        allv = [per[k] for k in present]
        s13 = [per[k] for k in (1, 2, 3) if per[k] == per[k]]
        keep = [k for k in present if k not in set(defective)]
        row = dict(design_id=d,
                   boltz_h_n_runs=(float(r["boltz_h_n_runs"]) if "boltz_h_n_runs" in u.columns and r["boltz_h_n_runs"] == r["boltz_h_n_runs"] else np.nan),
                   seeds_present=",".join(str(k) for k in present), n_seeds_present=len(present),
                   seeds_below_0p30=",".join(str(k) for k in present if per[k] < 0.30),
                   ipsae_min_allseeds=(min(allv) if allv else np.nan), ipsae_median_allseeds=(float(np.median(allv)) if allv else np.nan),
                   ipsae_min_table=(float(r["boltz_h_ipsae_min"]) if "boltz_h_ipsae_min" in u.columns else np.nan),
                   ipsae_median_table=(float(r["boltz_h_ipsae_median"]) if "boltz_h_ipsae_median" in u.columns else np.nan))
        for k in SEEDS:
            row[f"ipsae_s{k}"] = per[k]
        # (a) executed / v4-pinned: EXACTLY the columns final_select.py reads (table min/median over all runs, n_runs >= 2).
        # F16: a NaN aggregate is 'pending', never 'fail' -- even when the per-seed columns look complete.
        nruns = row["boltz_h_n_runs"]
        mn, md = row["ipsae_min_table"], row["ipsae_median_table"]
        known_a = (nruns == nruns) and nruns >= 2 and (mn == mn) and (md == md)
        ok_a = known_a and (mn >= 0.30) and (md >= 0.50)
        why_a = "" if ok_a else (("n_runs < 2 or missing" if not ((nruns == nruns) and nruns >= 2)
                                  else "boltz_h_ipsae_min/median missing (NaN)") if not known_a else "; ".join(
            ([f"min {row['ipsae_min_table']:.3f} < 0.30"] if not row["ipsae_min_table"] >= 0.30 else []) +
            ([f"median {row['ipsae_median_table']:.3f} < 0.50"] if not row["ipsae_median_table"] >= 0.50 else [])))
        row["G3_executed"], row["G3_executed_reason"] = _tri(ok_a, known_a), why_a
        row["G3_v1_text_seeds1to3"], row["G3_v1_text_seeds1to3_reason"] = strict(s13, 2)
        row["G3_v3_text_qc_strict"], row["G3_v3_text_qc_strict_reason"] = strict([per[k] for k in keep], 4)
        row["G3_majority_1to6"], row["G3_majority_1to6_reason"] = majority(allv, 5)
        row["g3_seeds_used_executed"] = row["seeds_present"]
        row["g3_seeds_used_v3_text"] = ",".join(str(k) for k in keep)
        st = {c: row[f"G3_{c}"] for c in CONFIGS}
        row["n_distinct_verdicts"] = len(set(st.values()))
        row["configs_disagree"] = row["n_distinct_verdicts"] > 1
        row["verdict_pattern"] = "|".join(f"{c}={st[c]}" for c in CONFIGS)
        rows.append(row)
    return pd.DataFrame(rows).set_index("design_id")


def check_v1_wording():
    """verify the claim 'selection_rules_v1.md restricts G3 to seeds 1-3' against the actual document text"""
    p = f"{PROJ}/reports/selection_rules_v1.md"
    txt = open(p).read()
    g3line = [l for l in txt.splitlines() if l.strip().startswith("| G3")]
    # Historical rule tables also use localized captions. Only the G3 row
    # supplies an unlabelled numeric range; ignore ranges in other gates.
    has_seed_restriction = (re.search(r"\bseeds?\s+1[-–]3\b", txt, re.I) is not None
                            or any(re.search(r"(?<![\w.])1[-–]3(?![\d.])", line) for line in g3line))
    return dict(path=ri.rel(p), sha256=ri.sha256_file(p), g3_row=(g3line[0].strip() if g3line else ""),
                contains_seed_1to3_restriction=bool(has_seed_restriction))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=f"{PROJ}/tables/research_set_v2.tsv")
    # F06: the default must NOT be the published tables/ path -- a bare run used to overwrite the published
    # tables/g3_audit_v4.tsv with a file that has no build_id column.  Writing there now needs an explicit --out.
    ap.add_argument("--out", default=f"{PROJ}/work/publish/_scratch_g3_audit/g3_audit_v4.tsv",
                    help="default: a scratch path under work/publish/. Pass an explicit tables/... path only if you "
                         "really mean to replace the published file (normally publish_lists.py does that atomically).")
    ap.add_argument("--defective", default="3", help="comma list of seeds treated as QC-defective by the v3 TEXT configuration (c)")
    ap.add_argument("--finalists", default="", help="optional file of design ids (the currently published list) to report separately")
    ap.add_argument("--check-wording", action="store_true")
    ap.add_argument("--build-id", default="")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0, low_memory=False)
    ids = read_pool(a.pool, u.index)
    defective = tuple(int(x) for x in a.defective.split(",") if x.strip())
    t = audit(u, ids, defective)
    t["pool"] = os.path.basename(a.pool)
    t["v4_pinned_config"] = V4_CONFIG
    t["v3_text_defective_seeds"] = ",".join(map(str, defective))
    if a.build_id:
        t["build_id"] = a.build_id
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + ".tmp"
    t.to_csv(tmp, sep="\t"); os.replace(tmp, a.out)
    if a.quiet:
        return
    print(f"pool {len(t)} designs ({a.pool}) -> {a.out}")
    for c in CONFIGS:
        v = t[f"G3_{c}"].value_counts().to_dict()
        print(f"  {c:22s} pass {v.get('pass', 0):4d}  fail {v.get('fail', 0):4d}  pending {v.get('pending', 0):4d}")
    print(f"  designs where the four configurations disagree: {int(t.configs_disagree.sum())}")
    print("  verdict patterns:", json.dumps(t.verdict_pattern.value_counts().to_dict(), indent=1))
    for c in CONFIGS:
        if c == V4_CONFIG:
            continue
        diff = t.index[(t[f"G3_{c}"] == "pass") != (t[f"G3_{V4_CONFIG}"] == "pass")]
        print(f"  {c} vs {V4_CONFIG}: {len(diff)} designs change pass/not-pass" + (f" -> {list(diff)[:12]}{' ...' if len(diff) > 12 else ''}" if len(diff) else ""))
    if a.finalists and os.path.exists(a.finalists):
        fin = read_pool(a.finalists, t.index)
        print(f"  finalists checked ({len(fin)}):")
        for d in fin:
            print(f"    {d}: " + t.at[d, "verdict_pattern"] + f"  seeds {t.at[d, 'seeds_present']}")
    if a.check_wording:
        print("  v1 wording check:", json.dumps(check_v1_wording(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

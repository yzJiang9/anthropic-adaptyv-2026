#!/usr/bin/env python
"""Calibrate the Boltz-2 multi-seed gate G3 on the public experimental set (cal2: 12 experimental human binders, 16 non-binders), as declared in reports/g3_seed_calibration_plan.md.
Inputs : tables/cal2_predictions.tsv (seed 1) + tables/cal2zseed<k>_predictions.tsv (k = 2..6, human only)   labels: tables/cal2_designs.tsv
Outputs: tables/g3_seed_calibration.tsv (one row per calibration sequence: ipSAE per seed, summary, pass flags), tables/g3_seed_calibration_summary.tsv (pass rates), printed text.
Criteria (fixed in the plan, before the new seeds existed):
  strict_1to3   : seeds 1-3 available; all ipSAE >= 0.30 and median >= 0.50                         (v1 G3 on 3 seeds)
  majority_1to3 : seeds 1-3; median >= 0.50 and >= 60% of seeds with ipSAE >= 0.30                   (same rule, 3 seeds)
  strict_1to6   : seeds 1-6; all >= 0.30 and median >= 0.50
  majority_1to6 : seeds 1-6; median >= 0.50 and >= 60% of seeds >= 0.30                              (candidate v3 G3)
Adoption rule (plan, incl. the supplementary seed-QC clause): (1) if the seed-level QC flags a defective seed -> mode qc_strict; (2) else majority if strict_1to3 rejects >= 3 of the 12 binders AND majority_1to6 passes <= 2 of the 16 non-binders;\n(3) else none (v1 G3). Written to tables/g3_verdict.json and tables/boltz_seed_qc.tsv.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def load():
    lab = pd.read_csv(f"{PROJ}/tables/cal2_designs.tsv", sep="\t").set_index("design_id")
    rows = []
    d1 = pd.read_csv(f"{PROJ}/tables/cal2_predictions.tsv", sep="\t"); d1 = d1[d1.species == "human"]
    rows.append(pd.DataFrame({"design_id": d1.design_id, "seed": 1, "ipsae": d1.ipsae_binder_to_target, "iptm": d1.iptm}))
    for f in sorted(glob.glob(f"{PROJ}/tables/cal2zseed*_predictions.tsv")):
        k = int(re.search(r"cal2zseed(\d+)", f).group(1))
        d = pd.read_csv(f, sep="\t"); d = d[d.species == "human"]
        rows.append(pd.DataFrame({"design_id": d.design_id, "seed": k, "ipsae": d.ipsae_binder_to_target, "iptm": d.iptm}))
    r = pd.concat(rows, ignore_index=True).drop_duplicates(["design_id", "seed"], keep="last")
    return lab, r


def crit(v, need_n, strict):
    v = np.asarray([x for x in v if x == x], float)
    if len(v) < need_n: return np.nan
    med = np.median(v)
    return float((v.min() >= 0.30 and med >= 0.50) if strict else (med >= 0.50 and (v >= 0.30).mean() >= 0.60))


def seed_qc(out):
    """seed-level QC pre-registered in reports/g3_seed_calibration_plan.md (supplementary clause, revised 06:45Z): reference sequences = sequences that dock (ipSAE >= 0.30) in >= 60 % of the OTHER available seeds
    (>= 3 other seeds); N'(s) = fraction of reference sequences with ipSAE < 0.05 in seed s (calibration sequences + research-set-v2 designs pooled). A seed is defective if it has >= 15 reference sequences,
    N'(s) >= 0.20 and N'(s) - median(N' of the other seeds) >= 0.15."""
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    rs = pd.read_csv(f"{PROJ}/tables/research_set_v2.tsv", sep="\t", index_col=0).index
    u = u.loc[u.index.intersection(rs)]
    M = pd.DataFrame(index=list(out.index) + list(u.index), columns=[f"s{k}" for k in range(1, 7)], dtype=float)
    for k in range(1, 7):
        if f"ipsae_s{k}" in out.columns: M.loc[out.index, f"s{k}"] = out[f"ipsae_s{k}"]
        if f"boltz_h_ipsae_s{k}" in u.columns: M.loc[u.index, f"s{k}"] = u[f"boltz_h_ipsae_s{k}"]
    rows = []
    for k in range(1, 7):
        others = M[[c for c in M.columns if c != f"s{k}"]]
        n_oth = others.notna().sum(axis=1)
        dock_frac = (others >= 0.30).sum(axis=1) / n_oth.where(n_oth > 0)
        ref = (n_oth >= 3) & (dock_frac >= 0.60) & M[f"s{k}"].notna()
        ndock = int((M.loc[ref, f"s{k}"] < 0.05).sum()); n = int(ref.sum())
        n_cal = int(ref[out.index].sum()); n_rs = int(ref[u.index].sum())
        rows.append(dict(seed=k, n_ref=n, n_ref_cal=n_cal, n_ref_rs=n_rs, nondock=ndock, nondock_cal=int((M.loc[ref & M.index.isin(out.index), f"s{k}"] < 0.05).sum()),
                         nondock_rs=int((M.loc[ref & M.index.isin(u.index), f"s{k}"] < 0.05).sum()), rate=(ndock / n if n else np.nan)))
    q = pd.DataFrame(rows)
    ok = q.n_ref >= 15
    q["evaluable"] = ok; q["defective"] = False
    for i, r_ in q.iterrows():
        if not ok[i]: continue
        oth = q[(q.seed != r_.seed) & ok].rate
        med = oth.median() if len(oth) else np.nan
        q.at[i, "defective"] = bool(r_.rate >= 0.20 and (r_.rate - med) >= 0.15)
    q.to_csv(f"{PROJ}/tables/boltz_seed_qc.tsv", sep="\t", index=False)
    return q


def main():
    lab, r = load()
    wide = r.pivot_table(index="design_id", columns="seed", values="ipsae", aggfunc="mean")
    wide.columns = [f"ipsae_s{c}" for c in wide.columns]
    out = lab[["label", "final_kd_nM", "mouse_call"]].join(wide)
    s13 = [c for c in ("ipsae_s1", "ipsae_s2", "ipsae_s3") if c in out.columns]; s16 = [c for c in out.columns if c.startswith("ipsae_s")]
    out["n_seeds"] = out[s16].notna().sum(axis=1)
    out["n_seeds_docked_ge0p30"] = (out[s16] >= 0.30).sum(axis=1)
    out["strict_1to3"] = [crit(out.loc[d, s13].values, 3, True) for d in out.index]
    out["majority_1to3"] = [crit(out.loc[d, s13].values, 3, False) for d in out.index]
    out["strict_1to6"] = [crit(out.loc[d, s16].values, 6, True) for d in out.index]
    out["majority_1to6"] = [crit(out.loc[d, s16].values, 5, False) for d in out.index]
    out.to_csv(f"{PROJ}/tables/g3_seed_calibration.tsv", sep="\t")
    summ = []
    for c in ("strict_1to3", "majority_1to3", "strict_1to6", "majority_1to6"):
        for lb in ("binder", "non_binder"):
            x = out[out.label == lb][c]
            summ.append(dict(criterion=c, label=lb, n_evaluable=int(x.notna().sum()), n_pass=int((x == 1).sum()), n_total=int((out.label == lb).sum())))
    s = pd.DataFrame(summ); s.to_csv(f"{PROJ}/tables/g3_seed_calibration_summary.tsv", sep="\t", index=False)
    pd.set_option("display.width", 220)
    print(out.round(2).to_string())
    print(s.to_string(index=False))
    b13 = s[(s.criterion == "strict_1to3") & (s.label == "binder")].iloc[0]
    nb16 = s[(s.criterion == "majority_1to6") & (s.label == "non_binder")].iloc[0]
    q = seed_qc(out)
    print(q.round(3).to_string(index=False))
    defective = [int(x) for x in q[q.defective].seed]
    # G3-QC on the calibration sequences (seeds that passed the seed QC; >= 4 seeds, all ipSAE >= 0.30, median >= 0.50)
    keep = [c for c in s16 if int(c.replace("ipsae_s", "")) not in defective]
    out["qc_strict"] = [crit(out.loc[d, keep].values, 4, True) for d in out.index]
    out.to_csv(f"{PROJ}/tables/g3_seed_calibration.tsv", sep="\t")
    extra = pd.DataFrame([dict(criterion="qc_strict(seeds excl. " + ",".join(map(str, defective)) + ")", label=lb, n_evaluable=int(out[out.label == lb].qc_strict.notna().sum()),
                               n_pass=int((out[out.label == lb].qc_strict == 1).sum()), n_total=int((out.label == lb).sum())) for lb in ("binder", "non_binder")])
    s = pd.concat([s, extra], ignore_index=True); s.to_csv(f"{PROJ}/tables/g3_seed_calibration_summary.tsv", sep="\t", index=False)
    print(extra.to_string(index=False))
    complete = bool(b13.n_evaluable == 12 and nb16.n_evaluable == 16 and q.n_ref.min() >= 15)       # all calibration seeds 1-6 present for (nearly) all sequences
    verdict = dict(utc=pd.Timestamp.now(tz='UTC').strftime("%Y-%m-%dT%H:%M:%SZ"), defective_seeds=defective, complete=complete,
                   strict_1to3_binders_rejected=int(b13.n_evaluable - b13.n_pass), majority_1to6_nonbinders_passed=int(nb16.n_pass))
    if not complete:
        verdict["mode"] = "pending"; msg = (f"ADOPTION TEST not yet evaluable (binders evaluable under strict_1to3: {int(b13.n_evaluable)}/12; non-binders under majority_1to6: {int(nb16.n_evaluable)}/16; "
                                            f"min reference sequences per seed {int(q.n_ref.min())}); defective seeds so far: {defective}")
    elif defective:
        verdict["mode"] = "qc_strict"; msg = f"SEED QC: defective seeds {defective} -> v3 = G3 on the remaining seeds (v1 strictness); majority adoption test not needed"
    elif verdict["strict_1to3_binders_rejected"] >= 3 and verdict["majority_1to6_nonbinders_passed"] <= 2:
        verdict["mode"] = "majority"; msg = f"ADOPTION TEST: strict_1to3 rejects {verdict['strict_1to3_binders_rejected']}/12 binders (>=3) and majority_1to6 passes {verdict['majority_1to6_nonbinders_passed']}/16 non-binders (<=2) -> v3 = G3-majority"
    else:
        verdict["mode"] = "none"; msg = f"ADOPTION TEST: strict_1to3 rejects {verdict['strict_1to3_binders_rejected']}/12 binders, majority_1to6 passes {verdict['majority_1to6_nonbinders_passed']}/16 non-binders -> KEEP v1 G3"
    verdict["message"] = msg
    json.dump(verdict, open(f"{PROJ}/tables/g3_verdict.json", "w"), indent=1)
    print("ADOPTION TEST: " + msg if not msg.startswith(("SEED", "ADOPTION")) else msg)


if __name__ == "__main__":
    main()

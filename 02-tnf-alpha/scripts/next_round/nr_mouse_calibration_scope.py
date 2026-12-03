#!/usr/bin/env python
"""NR_mouse step 4: what mouse references exist, and what separation the two MAIN-PIPELINE mouse protocols achieve on them.

References (fixed before any factor was run; scripts/mouse_diag/make_set.py, tables/mouse_diag_set.tsv):
  POS    3  public sequences with a MEASURED mouse TNF KD (Twist SPR, design-Fc captured)  -> mouse binders
  NEG9   9  public human binders with mouse_call == non_binder                             -> mouse non-binders
  DECOY  2  public non-binders in both species, chosen by the highest baseline Boltz-2 HUMAN ipSAE
Provenance: HF dataset Anthropic/claude-protein-binder-design rev 9e1b81696da46835e9e9cde9a3da976e0abc92ab
(reports/calibration_data_audit.md). All 3 POS belong to ONE sequence cluster / ONE Genie3 backbone
(c30_2ac2cad99ba4 / bb_791f6c7b21): the number of INDEPENDENT positive families is 1.

Scores are read from the frozen tables/mouse_diag_runs.tsv (no new inference). Protocols scored here are only the ones the
campaign actually used for the focus designs:
  af2   A0_cal2_orig  = fused_template, models 1+2, seed 0   (= scripts/validate/af2_multimer_check.py defaults)
  af2   A0_s1         = the same protocol at seed 1 (AF2 seed replicate)
  boltz B0_cal2_orig  = forced prepared-trimer template, msa empty, seed 1
  boltz B0_pool3      = the same, seeds 1-3 pooled (what the focus designs have)
Endpoint definitions are the project's own (scripts/mouse_diag/mdiag_lib.py): design-level mean ipSAE >= 0.50 AND
design-level mean interface-PAE median <= 8.0 A.

usage: nr_mouse_calibration_scope.py [--out tables/nr_mouse_calibration_scope.tsv] [--boot 10000]
"""
import argparse, os
import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
IPSAE_MIN, IPAE_MAX = 0.50, 8.0
PROTOCOLS = [("af2", "A0_cal2_orig"), ("af2", "A0_s1"), ("boltz2", "B0_cal2_orig"), ("boltz2", "B0_pool3")]


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = sum(float((p > neg).sum()) + 0.5 * float((p == neg).sum()) for p in pos)
    return s / (len(pos) * len(neg))


def boot_ci(pos, neg, n=10000, seed=12345):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    vals = [auc(rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)) for _ in range(n)]
    vals = np.array([v for v in vals if v == v])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{PROJ}/tables/nr_mouse_calibration_scope.tsv")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    runs = pd.read_csv(f"{PROJ}/tables/mouse_diag_runs.tsv", sep="\t")
    sset = pd.read_csv(f"{PROJ}/tables/mouse_diag_set.tsv", sep="\t")
    role = dict(zip(sset.design_id, sset.role))
    clus = dict(zip(sset.design_id, sset.cluster_id))
    rows = []
    for pred, proto in PROTOCOLS:
        d = runs[(runs.predictor == pred) & (runs.protocol == proto) & (runs.species == "mouse")].copy()
        if d.empty:
            rows.append(dict(predictor=pred, protocol=proto, note="protocol absent from tables/mouse_diag_runs.tsv")); continue
        d["ipsae"] = pd.to_numeric(d.ipsae_binder_to_target, errors="coerce")
        d["ipae"] = pd.to_numeric(d.interface_pae_median, errors="coerce").fillna(np.inf)
        g = d.groupby("design_id").agg(n_rep=("ipsae", "size"), ipsae_mean=("ipsae", "mean"), ipsae_min=("ipsae", "min"),
                                       ipsae_max=("ipsae", "max"), ipae_mean=("ipae", "mean")).reset_index()
        g["role"] = g.design_id.map(role); g["cluster_id"] = g.design_id.map(clus)
        g["pass_mean"] = (g.ipsae_mean >= IPSAE_MIN) & (g.ipae_mean <= IPAE_MAX)
        pos = g[g.role == "POS"]; neg9 = g[g.role == "NEG9"]; dec = g[g.role == "DECOY"]
        negall = g[g.role.isin(["NEG9", "DECOY"])]
        A1 = auc(pos.ipsae_mean, neg9.ipsae_mean); lo1, hi1 = boot_ci(pos.ipsae_mean, neg9.ipsae_mean, a.boot)
        A2 = auc(pos.ipsae_mean, negall.ipsae_mean); lo2, hi2 = boot_ci(pos.ipsae_mean, negall.ipsae_mean, a.boot)
        rows.append(dict(
            predictor=pred, protocol=proto, source_table="tables/mouse_diag_runs.tsv",
            n_pos=len(pos), n_neg9=len(neg9), n_decoy=len(dec),
            n_independent_pos_clusters=pos.cluster_id.nunique(), n_independent_neg_clusters=negall.cluster_id.nunique(),
            replicates_per_design=int(g.n_rep.median()),
            auc_pos_vs_neg9=round(A1, 4), auc_pos_vs_neg9_ci95_lo=round(lo1, 4), auc_pos_vs_neg9_ci95_hi=round(hi1, 4),
            auc_pos_vs_all_nonbinders=round(A2, 4), auc_all_ci95_lo=round(lo2, 4), auc_all_ci95_hi=round(hi2, 4),
            tp_at_threshold=int(pos.pass_mean.sum()), n_pos_total=len(pos),
            fp_neg9_at_threshold=int(neg9.pass_mean.sum()), n_neg9_total=len(neg9),
            fp_decoy_at_threshold=int(dec.pass_mean.sum()), n_decoy_total=len(dec),
            pos_ipsae_mean=round(float(pos.ipsae_mean.mean()), 4), neg9_ipsae_mean=round(float(neg9.ipsae_mean.mean()), 4),
            decoy_ipsae_mean=round(float(dec.ipsae_mean.mean()), 4),
            pos_ipsae_values=";".join(f"{v:.3f}" for v in pos.ipsae_mean), neg9_ipsae_values=";".join(f"{v:.3f}" for v in neg9.ipsae_mean),
            threshold="mean ipSAE >= 0.50 AND mean interface-PAE median <= 8.0 A",
            verdict="uncalibrated" if (pos.cluster_id.nunique() <= 1 or lo1 <= 0.5) else "see CI",
        ))
    out = pd.DataFrame(rows)
    tmp = a.out + f".tmp{os.getpid()}"
    out.to_csv(tmp, sep="\t", index=False); os.replace(tmp, a.out)
    pd.set_option("display.width", 250)
    print(out[["predictor", "protocol", "n_pos", "n_neg9", "n_decoy", "n_independent_pos_clusters", "auc_pos_vs_neg9",
               "auc_pos_vs_neg9_ci95_lo", "auc_pos_vs_neg9_ci95_hi", "tp_at_threshold", "fp_neg9_at_threshold",
               "fp_decoy_at_threshold", "verdict"]].to_string(index=False))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

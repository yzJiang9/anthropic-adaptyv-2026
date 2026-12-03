#!/usr/bin/env python3
"""Ablation / mechanism report (rule of DECISIONS D-020, interpretation tightened in D-025 after the independent review of 2026-11-01).
    ablation_report.py --e1a analysis/pos_neg_E1a_s2?.tsv --e1b analysis/pos_neg_E1b_s2?.tsv --d1 analysis/pos_neg_D1_shard?_s??.tsv --pose analysis/pose_summary_D1.tsv --out analysis/ablation_report_v2.tsv

Everything is a Boltz-2 prediction (one predictor family); medians over models; NaN is never 0; model counts are reported per cell.
Metrics (G12D state unless stated): pep = binder->PEPTIDE pair-ipTM, hla = binder->HLA pair-ipTM, iface = max over the target chains present in the state,
plddt = mean binder pLDDT of the model (0-100), hla_area = buried SASA binder/HLA.

THE REPORT KEEPS THREE QUESTIONS APART (one old flag, `d6_supported`, mixed them and is gone):
  1. P6_perturbation_response  -- does the predicted binder->peptide confidence respond to a change at peptide position 6?  (E1b, same binder, G12D vs P6A / P6K)
       'P6A_only' / 'P6K_only' / 'both' / 'none' by d_pep <= -0.15.  P6K (charge reversal + bulk) is a much stronger chemical perturbation than D->G or D->A and acts
       indirectly (sterics, conformation); a P6K-only response says nothing about an Asp6 contact and is auxiliary.  It does NOT say the binder discriminates G12D from WT.
  2. D_vs_G_discrimination     -- is binding to G12D predicted to be weaker for WT (Gly6) than for G12D (Asp6)?  Needs the WT state explicitly (D1: 20 models per state and
       template, seeds independent of the selection).  Signal = matrix rule (WT-G12D iface <= -0.20 and same sign in every seed) in template `none` and/or `hla_b2m_common`.
       Checks that have NOT been run for any binder (independent seed set beyond D1, other target conformations, local relaxation) are listed in D_vs_G_checks_not_run;
       with them open the best possible label here is a candidate signal, never 'supported'.
  3. direct_D6_contact_evidence -- does the binder touch the Asp6 side chain in its G12D poses?  (pose_summary: side-chain contact frequency over the 20 models)
       'yes' >= 0.5, 'partial' 0.2-0.5, 'none' < 0.2.
Epitope knock-out (E1a) -- pre-registered rule: (d_koPEP_pep - d_koCTL_pep) <= -0.15 (`koPEP_vs_koCTL_peptide_drop`).  The review showed that this rule alone cannot attribute a
loss to the peptide epitope: six alanines can unfold the binder or remove its HLA contacts as well.  `epitope_ablation_reading` therefore also requires
  selectivity  (d_koPEP_pep - d_koPEP_hla) <= -0.15  (binder->peptide confidence falls clearly more than binder->HLA in the same models),
  fold intact  (d_koPEP_plddt > -5),  and
  HLA contact retained (koPEP hla_area / parent hla_area >= 0.5).
Readings: not_supported | global_loss_confounded (rule met, not selective) | selective_but_fold_or_area_loss | peptide_selective_candidate.  A candidate still needs a surface-matched control
and single-point / small-combination scans (analysis/ablation_controls_audit.tsv says which controls were mismatched).
"""
import argparse, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for k in ("--e1a", "--e1b", "--d1", "--pose"): ap.add_argument(k, nargs="+", required=True)
ap.add_argument("--audit", help="analysis/ablation_controls_audit.tsv (optional; adds control-quality flags)")
ap.add_argument("--out", required=True); a = ap.parse_args()
OK = ["ok", "ok_partial"]
TH_PEP, TH_SEL, TH_PLDDT, TH_AREA = -0.15, -0.15, -5.0, 0.5
EXPECTED = dict(E1a=("G12D", "WT", "NOPEP"), E1b=("G12D", "P6A", "P6K"))


def load(ps, name):
    assert not any(str(p).endswith(".summary.tsv") for p in ps), "refusing *.summary.tsv (best-sample digests)"
    raw = pd.concat([pd.read_csv(p, sep="\t") for p in ps], ignore_index=True)
    n_bad = int((~raw.status.isin(OK)).sum())                                   # counted before the filter
    d = raw[raw.status.isin(OK)].copy()
    dup = d.groupby(["binder", "state", "template_mode", "seed", "sample"]).size()
    assert not (dup > 1).any(), f"{name}: duplicated (binder,state,template,seed,sample) keys"
    pc = [c for c in d.columns if c.startswith("pair_iptm_b2t_")]
    d["iface"] = d[pc].max(axis=1, skipna=True)
    d["pep"] = d["pair_iptm_b2t_PEPTIDE"]; d["hla"] = d["pair_iptm_b2t_HLA"]; d["plddt"] = d["binder_plddt_mean"]; d["hla_area"] = d["dSASA_binder_HLA"]
    print(f"{name}: {len(raw)} rows, {n_bad} not ok (excluded), models per state: {d.groupby('state').size().to_dict()}", file=sys.stderr)
    return d


def med(x, c): return x[c].median() if len(x) and x[c].notna().any() else np.nan


def seed_sign(g, sa, sb, col):
    """(median(sb)-median(sa) per seed) -> all strictly negative?"""
    ds = []
    for sd in sorted(g.seed.unique()):
        x, y = g[(g.state == sa) & (g.seed == sd)][col].median(), g[(g.state == sb) & (g.seed == sd)][col].median()
        if not (np.isnan(x) or np.isnan(y)): ds.append(y - x)
    return bool(ds) and all(v < 0 for v in ds)


def dg_signal(g):
    """Matrix rule for WT vs G12D on `iface`; returns (delta, category)."""
    n1, n2 = (g.state == "G12D").sum(), (g.state == "WT").sum()
    if n1 < 4 or n2 < 4: return np.nan, "unknown"
    dlt = med(g[g.state == "WT"], "iface") - med(g[g.state == "G12D"], "iface")
    if np.isnan(dlt): return np.nan, "unknown"
    if dlt <= -0.20 and seed_sign(g, "G12D", "WT", "iface"): return dlt, "predicted_drop"
    return dlt, ("no_discrimination" if dlt >= -0.05 else "partial")


e1a, e1b, d1all = load(a.e1a, "E1a"), load(a.e1b, "E1b"), load(a.d1, "D1")
e1a, e1b = e1a[e1a.template_mode == "none"], e1b[e1b.template_mode == "none"]
pose = pd.concat([pd.read_csv(p, sep="\t") for p in a.pose]).drop_duplicates("binder").set_index("binder")
audit = pd.read_csv(a.audit, sep="\t").set_index(["parent", "variant"]) if a.audit else None
rows = []
for b in sorted(pose.index):
    row = dict(binder=b)
    # ---- baselines: D1 G12D, template none (seeds 11-15; E1 seeds 21-23 are independent of them)
    d1 = d1all[(d1all.binder == b) & (d1all.template_mode == "none")]
    base = d1[d1.state == "G12D"]
    row.update(n_base=len(base), base_pep=med(base, "pep"), base_hla=med(base, "hla"), base_iface=med(base, "iface"), base_plddt=med(base, "plddt"), base_hla_area=med(base, "hla_area"))

    # ---- 1. P6 perturbation response (E1b)
    g = e1b[(e1b.binder == b) & (e1b.state == "G12D")]
    row.update(e1b_G12D_n=len(g), e1b_G12D_pep=med(g, "pep"), e1b_G12D_iface=med(g, "iface"))
    for st in ("P6A", "P6K"):
        x = e1b[(e1b.binder == b) & (e1b.state == st)]
        row[f"{st}_n"] = len(x); row[f"d_{st}_pep"] = med(x, "pep") - row["e1b_G12D_pep"]; row[f"d_{st}_iface"] = med(x, "iface") - row["e1b_G12D_iface"]
    ra, rk = row["d_P6A_pep"] <= TH_PEP, row["d_P6K_pep"] <= TH_PEP          # NaN compares False -> 'none' (n columns show when that is missing data)
    row["P6_perturbation_response"] = {(True, True): "both", (True, False): "P6A_only", (False, True): "P6K_only", (False, False): "none"}[(bool(ra), bool(rk))]

    # ---- 2. D vs G discrimination (WT explicit, two template modes)
    row["d_WT_iface_none"], row["D_vs_G_cat_none"] = dg_signal(d1)
    row["d_WT_pep_none"] = med(d1[d1.state == "WT"], "pep") - med(base, "pep")
    d1c = d1all[(d1all.binder == b) & (d1all.template_mode == "hla_b2m_common")]
    row["d_WT_iface_common_template"], row["D_vs_G_cat_common_template"] = dg_signal(d1c)
    row["wt_ge_g12d_in_some_seed_none"] = any(
        (d1[(d1.state == "WT") & (d1.seed == sd)].iface.median() >= d1[(d1.state == "G12D") & (d1.seed == sd)].iface.median()) for sd in sorted(d1.seed.unique()))
    sig = [row["D_vs_G_cat_none"] == "predicted_drop", row["D_vs_G_cat_common_template"] == "predicted_drop"]
    row["D_vs_G_discrimination"] = "no_signal" if not any(sig) else ("candidate_signal_one_template" if sum(sig) == 1 else "candidate_signal_both_templates")
    row["D_vs_G_checks_not_run"] = "independent_seed_set;other_target_conformations;local_relaxation"

    # ---- 3. direct D6 contact evidence
    fq = pose.loc[b, "pos6_sidechain_contact_freq"]
    row["pos6_sidechain_contact_freq"] = fq; row["pos6_sidechain_dist_median"] = pose.loc[b, "pos6_sidechain_dist_median"] if "pos6_sidechain_dist_median" in pose else np.nan
    row["direct_D6_contact_evidence"] = "yes" if fq >= 0.5 else ("partial" if fq >= 0.2 else "none")

    # ---- E1a epitope knock-out, with the confounder metrics
    for var in ("koPEP", "koCTL"):
        for st in ("G12D", "WT", "NOPEP"):
            x = e1a[(e1a.binder == f"{b}_{var}") & (e1a.state == st)]
            row[f"{var}_{st}_n"] = len(x); row[f"{var}_{st}_iface"] = med(x, "iface")
            if st == "G12D":
                row[f"{var}_G12D_pep"] = med(x, "pep"); row[f"{var}_G12D_hla"] = med(x, "hla"); row[f"{var}_G12D_plddt"] = med(x, "plddt"); row[f"{var}_G12D_hla_area"] = med(x, "hla_area")
        row[f"d_{var}_pep"] = row[f"{var}_G12D_pep"] - row["base_pep"]; row[f"d_{var}_hla"] = row[f"{var}_G12D_hla"] - row["base_hla"]
        row[f"d_{var}_iface"] = row[f"{var}_G12D_iface"] - row["base_iface"]; row[f"d_{var}_plddt"] = row[f"{var}_G12D_plddt"] - row["base_plddt"]
        row[f"{var}_hla_area_ratio"] = row[f"{var}_G12D_hla_area"] / row["base_hla_area"] if row["base_hla_area"] else np.nan
    row["epitope_diff_pep"] = row["d_koPEP_pep"] - row["d_koCTL_pep"]
    rule = None if np.isnan(row["epitope_diff_pep"]) else bool(row["epitope_diff_pep"] <= TH_PEP)
    row["koPEP_vs_koCTL_peptide_drop"] = rule                               # the pre-registered D-020 rule, unchanged
    row["koPEP_pep_minus_hla"] = row["d_koPEP_pep"] - row["d_koPEP_hla"]
    sel = None if np.isnan(row["koPEP_pep_minus_hla"]) else bool(row["koPEP_pep_minus_hla"] <= TH_SEL)
    fold_ok = None if np.isnan(row["d_koPEP_plddt"]) else bool(row["d_koPEP_plddt"] > TH_PLDDT)
    area_ok = None if np.isnan(row["koPEP_hla_area_ratio"]) else bool(row["koPEP_hla_area_ratio"] >= TH_AREA)
    row["koPEP_peptide_selective"], row["koPEP_fold_intact"], row["koPEP_hla_area_retained"] = sel, fold_ok, area_ok
    if rule is None or sel is None: reading = "unknown"
    elif not rule: reading = "not_supported"
    elif not sel: reading = "global_loss_confounded"
    elif not (fold_ok and area_ok): reading = "selective_but_fold_or_area_loss"
    else: reading = "peptide_selective_candidate"
    row["epitope_ablation_reading"] = reading
    if audit is not None:
        for var in ("koPEP", "koCTL"):
            if (b, var) in audit.index:
                r_ = audit.loc[(b, var)]
                row[f"{var}_mean_rSASA_parent"] = r_["mean_rSASA_parent"]; row[f"{var}_hla_contact_mean"] = r_["hla_contact_freq_mean"]
        if (b, "koCTL") in audit.index:
            row["koCTL_control_flags"] = audit.loc[(b, "koCTL")]["flags"]; row["koPEP_control_flags"] = audit.loc[(b, "koPEP")]["flags"] if (b, "koPEP") in audit.index else ""
    rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(a.out, sep="\t", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50)
print(out[["binder", "direct_D6_contact_evidence", "pos6_sidechain_contact_freq", "P6_perturbation_response", "d_P6A_pep", "d_P6K_pep", "D_vs_G_discrimination", "d_WT_iface_none",
           "d_WT_iface_common_template", "epitope_ablation_reading", "koPEP_pep_minus_hla", "d_koPEP_plddt", "koPEP_hla_area_ratio", "koPEP_G12D_n", "P6A_n"]].round(2).to_string(index=False))
print("\nP6_perturbation_response :", out.P6_perturbation_response.value_counts().to_dict())
print("D_vs_G_discrimination    :", out.D_vs_G_discrimination.value_counts().to_dict(), "(checks not run: independent seeds / conformations / relaxation)")
print("direct_D6_contact_evidence:", out.direct_D6_contact_evidence.value_counts().to_dict())
print("koPEP vs koCTL peptide drop (pre-registered D-020 rule):", int(out.koPEP_vs_koCTL_peptide_drop.fillna(False).astype(bool).sum()), "/", len(out))
print("epitope_ablation_reading :", out.epitope_ablation_reading.value_counts().to_dict())
print("binders with direct D6 contact 'yes'/'partial':", list(out[out.direct_D6_contact_evidence != "none"].binder), "| their P6 response:",
      dict(zip(out[out.direct_D6_contact_evidence != "none"].binder, out[out.direct_D6_contact_evidence != "none"].P6_perturbation_response)))

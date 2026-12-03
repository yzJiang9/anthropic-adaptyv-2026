#!/usr/bin/env python3
"""Evidence matrix: one row per binder, descriptive three-state comparison from Boltz-2 re-predictions (NO single score).

    evidence_matrix.py --posneg analysis/pos_neg_*.tsv --prov runs/*/binders_provenance.tsv [--screen analysis/screen_W1_all.tsv] --out analysis/evidence_matrix.tsv [--template none]

Per binder, per state (G12D, WT, NOPEP) and over (seed, sample) of the chosen template mode:
  iface_iptm    = max over target chains (HLA, B2M, PEPTIDE) of the binder->chain pair-ipTM of that model  (the global ipTM also contains the pMHC-internal
                  interfaces and is therefore NOT used for comparisons); reported as median / max / n_models
  pep_pair_iptm = binder->peptide pair-ipTM (undefined for NOPEP -> NaN, never 0);  ipSAE binder->HLA / ->peptide;  contact share of the peptide; pos-6 side-chain distance
Descriptive comparison (internal conventions, printed in the output header):
  wt_category    'predicted_drop'   WT median iface_iptm <= G12D median - 0.20 and the same sign in every seed
                 'no_discrimination' WT median >= G12D median - 0.05
                 'partial'          otherwise;   'unknown' if fewer than 4 models in either state
  nopep_category same rule applied to NOPEP
  counterexample columns: wt_exceeds_g12d_any_seed (a seed in which WT median >= G12D median), nopep_exceeds_g12d_any_seed, wt_max_iface_iptm
  pos_tier       'strong' G12D median iface_iptm >= 0.85 and median pep_pair_iptm >= 0.60;  'moderate' median iface_iptm >= 0.70;  'weak' otherwise
The tiers are model-confidence bins of ONE predictor family (Boltz-2); they are not binding, affinity or specificity evidence.

Review 2026-11-01 (D-025) additions -- nothing above changed, columns only added:
  * the chain set of `iface_iptm` differs between states (G12D/WT: HLA, B2M, PEPTIDE; NOPEP: HLA, B2M), so a G12D-vs-NOPEP difference of two maxima over
    different sets is not like-for-like.  `common_iface_iptm` = max over the chains present in EVERY state (binder->HLA, binder->B2M); `*_common_*` columns,
    `nopep_category_common` / `wt_category_common` and `nopep_drop_robust` (True only when the drop holds on the shared chains too) report it side by side.
    Interface area on HLA (dSASA, contact pairs) is reported per state as well: a confidence drop together with a LARGER buried HLA area means the model moved
    the binder elsewhere on HLA, it does not show that the binder stops binding (`nopep_hla_area_ratio`).
  * the number of rows excluded for a non-ok status is counted BEFORE the filter (n_bad), and `<out>.completeness.tsv` gives rows / ok / excluded per
    template mode, state, seed and sample.  `states_balanced` is False when G12D/WT/NOPEP have different model counts for a binder.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--posneg", nargs="+", required=True); ap.add_argument("--prov", nargs="*", default=[]); ap.add_argument("--screen")
ap.add_argument("--out", required=True); ap.add_argument("--template", default="none")
a = ap.parse_args()
if any(str(p).endswith(".summary.tsv") for p in a.posneg):
    sys.exit("refusing: a *.summary.tsv (best-sample digest) was passed as a model table; it would duplicate the best samples")
d_all = pd.concat([pd.read_csv(p, sep="\t") for p in a.posneg], ignore_index=True)
OK = ["ok", "ok_partial"]
n_rows_in = len(d_all)
n_bad = int((~d_all.status.isin(OK)).sum())                      # counted BEFORE the filter (it was 0 by construction after it)
bad_by_status = d_all[~d_all.status.isin(OK)].status.value_counts().to_dict()
d_all["_ok"] = d_all.status.isin(OK)
d = d_all[d_all._ok].copy()
dup = d.groupby(["binder", "state", "template_mode", "seed", "sample"]).size()
if (dup > 1).any():
    sys.exit(f"refusing: {(dup > 1).sum()} (binder,state,template,seed,sample) keys occur more than once -- overlapping input tables")
pair_cols = [c for c in d.columns if c.startswith("pair_iptm_b2t_")]
d["iface_iptm"] = d[pair_cols].max(axis=1, skipna=True)
common_cols = [c for c in ("pair_iptm_b2t_HLA", "pair_iptm_b2t_B2M") if c in d]                     # chains present in every state
d["common_iface_iptm"] = d[common_cols].max(axis=1, skipna=True)
d["has_pep_pair"] = d["pair_iptm_b2t_PEPTIDE"].notna() if "pair_iptm_b2t_PEPTIDE" in d else False
t = d[d.template_mode == a.template]
rows = []
for b, g in t.groupby("binder"):
    row = dict(binder=b, template_mode=a.template)
    st = {}
    for s in ("G12D", "WT", "NOPEP"):
        x = g[g.state == s]; st[s] = x
        row[f"{s}_n"] = len(x)
        row[f"{s}_iface_iptm_med"] = x.iface_iptm.median() if len(x) else np.nan
        row[f"{s}_iface_iptm_max"] = x.iface_iptm.max() if len(x) else np.nan
        for k, nm in (("pair_iptm_b2t_PEPTIDE", "pep_pair_iptm"), ("pair_iptm_b2t_HLA", "hla_pair_iptm"), ("ipsae_binder_to_PEPTIDE", "ipsae_pep"), ("ipsae_binder_to_HLA", "ipsae_hla"),
                      ("contact_share_PEPTIDE", "pep_share"), ("pos6_min_dist_sidechain", "pos6_sc_dist")):
            row[f"{s}_{nm}_med"] = x[k].median() if (k in x and len(x) and x[k].notna().any()) else np.nan     # NaN stays NaN
    # seed-wise medians for the sign test; the same rule is applied to two metrics: max over ALL chains of the state ("iface", as before)
    # and max over the chains shared by every state ("common": HLA, B2M)
    seeds = sorted(g.seed.unique())
    def seedmed(s, col): return {sd: g[(g.state == s) & (g.seed == sd)][col].median() for sd in seeds}
    def categ(sx, sg, name, pref):
        n1, n2 = row["G12D_n"], row[f"{name}_n"]
        a_, b_ = row[f"G12D_{pref}_med"], row[f"{name}_{pref}_med"]
        if n1 < 4 or n2 < 4 or np.isnan(a_) or np.isnan(b_): return "unknown"
        dlt = b_ - a_
        if dlt <= -0.20 and all((sx[s] - sg[s]) < 0 for s in seeds if not (np.isnan(sx[s]) or np.isnan(sg[s]))): return "predicted_drop"
        if dlt >= -0.05: return "no_discrimination"
        return "partial"
    for s_ in ("G12D", "WT", "NOPEP"):
        x = st[s_]
        row[f"{s_}_common_iface_iptm_med"] = x.common_iface_iptm.median() if len(x) else np.nan
        for k, nm in (("dSASA_binder_HLA", "dSASA_HLA"), ("contact_pairs_HLA", "contact_pairs_HLA")):
            row[f"{s_}_{nm}_med"] = x[k].median() if (k in x and len(x) and x[k].notna().any()) else np.nan
    sG, sW, sN = seedmed("G12D", "iface_iptm"), seedmed("WT", "iface_iptm"), seedmed("NOPEP", "iface_iptm")
    cG, cW, cN = seedmed("G12D", "common_iface_iptm"), seedmed("WT", "common_iface_iptm"), seedmed("NOPEP", "common_iface_iptm")
    row["wt_delta_iface_iptm"] = row["WT_iface_iptm_med"] - row["G12D_iface_iptm_med"]
    row["nopep_delta_iface_iptm"] = row["NOPEP_iface_iptm_med"] - row["G12D_iface_iptm_med"]
    row["wt_category"] = categ(sW, sG, "WT", "iface_iptm"); row["nopep_category"] = categ(sN, sG, "NOPEP", "iface_iptm")
    row["wt_delta_common_iface_iptm"] = row["WT_common_iface_iptm_med"] - row["G12D_common_iface_iptm_med"]
    row["nopep_delta_common_iface_iptm"] = row["NOPEP_common_iface_iptm_med"] - row["G12D_common_iface_iptm_med"]
    row["wt_category_common"] = categ(cW, cG, "WT", "common_iface_iptm"); row["nopep_category_common"] = categ(cN, cG, "NOPEP", "common_iface_iptm")
    row["nopep_drop_robust"] = (None if "unknown" in (row["nopep_category"], row["nopep_category_common"])
                                else bool(row["nopep_category"] == "predicted_drop" and row["nopep_category_common"] == "predicted_drop"))
    # buried HLA area without the peptide relative to G12D: > 1 with a confidence drop = the model re-seats the binder (pose change), not "no binding"
    g_a, n_a = row["G12D_dSASA_HLA_med"], row["NOPEP_dSASA_HLA_med"]
    row["nopep_hla_area_ratio"] = (n_a / g_a) if (not np.isnan(g_a) and not np.isnan(n_a) and g_a > 0) else np.nan
    row["nopep_pose_shift_suspect"] = bool(row["nopep_category"] == "predicted_drop" and row["nopep_hla_area_ratio"] >= 1.25) if not np.isnan(row["nopep_hla_area_ratio"]) else None
    row["wt_exceeds_g12d_any_seed"] = any((sW[s] >= sG[s]) for s in seeds if not (np.isnan(sW[s]) or np.isnan(sG[s])))
    row["nopep_exceeds_g12d_any_seed"] = any((sN[s] >= sG[s]) for s in seeds if not (np.isnan(sN[s]) or np.isnan(sG[s])))
    row["states_balanced"] = bool(row["G12D_n"] == row["WT_n"] == row["NOPEP_n"])
    row["n_rows_excluded_binder"] = int(((d_all.binder == b) & ~d_all._ok & (d_all.template_mode == a.template)).sum())
    gm, pp = row["G12D_iface_iptm_med"], row["G12D_pep_pair_iptm_med"]
    row["pos_tier"] = "unknown" if (row["G12D_n"] < 4 or np.isnan(gm)) else ("strong" if gm >= 0.85 and (not np.isnan(pp)) and pp >= 0.60 else ("moderate" if gm >= 0.70 else "weak"))
    rows.append(row)
m = pd.DataFrame(rows)
# provenance + hygiene
if a.prov:
    pv = pd.concat([pd.read_csv(p, sep="\t") for p in a.prov], ignore_index=True).rename(columns={"name": "binder"}).drop_duplicates("binder")
    keep = [c for c in ("binder", "candidate_id", "target_state", "route", "seed", "sequence", "role") if c in pv.columns]
    m = m.merge(pv[keep].rename(columns={"seed": "gen_seed", "target_state": "design_target_state"}), on="binder", how="left")
if a.screen:
    sc = pd.read_csv(a.screen, sep="\t")[["candidate_id", "length", "mean_kyte_doolittle", "net_charge_ph7", "contact_share_PEPTIDE", "binder_contacts_pos6_sidechain", "boltzgen_pass_filters", "design_to_target_iptm"]]
    m = m.merge(sc.rename(columns={"contact_share_PEPTIDE": "boltzgen_refold_pep_share", "binder_contacts_pos6_sidechain": "boltzgen_refold_pos6_sc"}), on="candidate_id", how="left")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
m.to_csv(a.out, sep="\t", index=False)
comp = (d_all.groupby(["template_mode", "state", "seed", "sample"]).agg(n_rows=("_ok", "size"), n_ok=("_ok", "sum"), n_binders=("binder", "nunique")).reset_index())
comp["n_excluded"] = comp.n_rows - comp.n_ok
comp.to_csv(str(Path(a.out).with_suffix("")) + ".completeness.tsv", sep="\t", index=False)
print(f"input rows {n_rows_in}; non-ok rows excluded before analysis: {n_bad} {bad_by_status if n_bad else ''}")
print(f"{len(m)} binders from {d.binder.nunique()} with template mode '{a.template}' ({len(t)} ok models); completeness table -> {Path(a.out).with_suffix('').name}.completeness.tsv")
if not m.states_balanced.all(): print("WARNING: states_balanced is False for", int((~m.states_balanced).sum()), "binders (different model counts per state)")
print("positive-support tier:", m.pos_tier.value_counts().to_dict())
print("WT category          :", m.wt_category.value_counts().to_dict())
print("no-peptide category  :", m.nopep_category.value_counts().to_dict())
print("cross-tab (WT x no-peptide):\n", pd.crosstab(m.wt_category, m.nopep_category).to_string())
print("no-peptide category on the shared chains (HLA/B2M only):", m.nopep_category_common.value_counts().to_dict(), "| nopep_drop_robust:", m.nopep_drop_robust.value_counts(dropna=False).to_dict(),
      "| pose-shift suspects (drop with >= 1.25x buried HLA area):", int(m.nopep_pose_shift_suspect.fillna(False).sum()))
print("counterexamples: WT >= G12D in some seed:", int(m.wt_exceeds_g12d_any_seed.sum()), "| no-peptide >= G12D in some seed:", int(m.nopep_exceeds_g12d_any_seed.sum()))

#!/usr/bin/env python3
"""Reading of the matched-control alanine scan (E3) with the rule fixed in scripts/make_ablation_scan.py's docstring BEFORE running:
    a residue is a candidate peptide-contact residue only if its single Ala change lowers binder->peptide pair-ipTM by >= 0.15 MORE than binder->HLA pair-ipTM
    (d_pep - d_HLA <= -0.15), its MATCHED control does not, and the binder pLDDT stays within 5 points of the parent; medians over >= 12 models.
    scan_report.py --posneg analysis/pos_neg_E3_E3_W2_scan_shard?_s??.tsv --prov runs/E3_W2_scan/binders_provenance.tsv --out analysis/scan_report_E3.tsv [--state G12D]
Differences are variant minus parent, same state, same seeds/samples.  Pair-ipTM = binder->chain value of the Boltz-2 model.  Pair/combination variants are listed, not scored by the rule.
*.summary.tsv inputs are refused.  Predicted confidence only; a lower value after a mutation is not a measured loss of binding."""
import argparse, sys
import numpy as np, pandas as pd

RULE = dict(delta=-0.15, plddt_window=5.0, min_models=12)


def table(posneg_frames, prov, state):
    d = pd.concat(posneg_frames, ignore_index=True); d = d[(d.state == state) & d.status.isin(["ok", "ok_partial"]) & (d.template_mode == "none")]
    g = d.groupby("binder").agg(n=("sample", "size"), pep=("pair_iptm_b2t_PEPTIDE", "median"), hla=("pair_iptm_b2t_HLA", "median"), plddt=("binder_plddt_mean", "median")).reset_index()
    p = prov.copy(); parents = sorted(set(p.parent)); par = g[g.binder.isin(parents)].set_index("binder")
    out = p.merge(g, left_on="name", right_on="binder", how="left"); rows = []
    for _, r in out.iterrows():
        pa = par.loc[r.parent] if r.parent in par.index else None
        if pa is None or pd.isna(r.n): rows.append(dict(r, d_pep=np.nan, d_hla=np.nan, d_pep_minus_hla=np.nan, d_plddt=np.nan)); continue
        rows.append(dict(r, d_pep=r.pep - pa.pep, d_hla=r.hla - pa.hla, d_pep_minus_hla=(r.pep - pa.pep) - (r.hla - pa.hla), d_plddt=r.plddt - pa.plddt))
    t = pd.DataFrame(rows); t["state"] = state
    meet = lambda x: (x.n >= RULE["min_models"]) & (x.d_pep_minus_hla <= RULE["delta"]) & (x.d_plddt.abs() <= RULE["plddt_window"])
    t["single_hit"] = False; t["control_hit"] = pd.Series([None] * len(t), dtype=object, index=t.index); t["rule_candidate"] = False
    for i, r in t[t.variant == "scan_single"].iterrows():
        c = t[(t.variant == "matched_control") & (t.matched_to == r["name"])]
        t.at[i, "single_hit"] = bool(meet(t.loc[[i]]).iloc[0])
        if len(c): t.at[i, "control_hit"] = bool(meet(c).iloc[0])
        t.at[i, "rule_candidate"] = bool(t.at[i, "single_hit"] and (len(c) > 0) and not bool(meet(c).iloc[0]))
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--posneg", nargs="+", required=True); ap.add_argument("--prov", required=True); ap.add_argument("--out", required=True); ap.add_argument("--state", default="G12D"); a = ap.parse_args()
    if any(str(p).endswith(".summary.tsv") for p in a.posneg): sys.exit("refusing: a *.summary.tsv (best-sample digest) was passed as a model table")
    t = table([pd.read_csv(p, sep="\t") for p in a.posneg], pd.read_csv(a.prov, sep="\t"), a.state); t.to_csv(a.out, sep="\t", index=False)
    pd.set_option("display.width", 220); cols = ["name", "variant", "positions", "residues", "n", "pep", "hla", "d_pep", "d_hla", "d_pep_minus_hla", "d_plddt", "single_hit", "control_hit", "rule_candidate"]
    print(t[cols].round(2).to_string(index=False))

#!/usr/bin/env python
"""Variant-vs-parent table for the hypothesis-test panels (H73 panel, panel2, B1 subset): AF2 worst-model ipSAE, Boltz-2 human median, single-structure PROPKA P (UNCALIBRATED),
G2 status, and the per-class summary (median change of P and of AF2 relative to the parent). Reads tables only; writes tables/panel_results.tsv and tables/panel_class_summary.tsv.
usage: panel_report.py
"""
import os

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
T = f"{PROJ}/tables"


def main():
    u = pd.read_csv(f"{T}/unified_candidates.tsv", sep="\t", index_col=0)
    af2min = u[["af2_h_ipsae_m1", "af2_h_ipsae_m2"]].min(axis=1)
    frames = []
    for tag, f, cls in (("h73panel1", "h73panel1_variants.tsv", "edit_types"), ("panel2", "panel2_variants.tsv", "edit_types"), ("b1sub", "b1sub_variants.tsv", "strategy")):
        if not os.path.exists(f"{T}/{f}"): continue
        v = pd.read_csv(f"{T}/{f}", sep="\t")
        v = v.assign(panel=tag, cls=v[cls].astype(str))
        frames.append(v[["design_id", "parent_id", "panel", "cls"] + (["mutations"] if "mutations" in v.columns else [])])
    x = pd.concat(frames, ignore_index=True).set_index("design_id")
    j = u[["af2_h_ipsae_m1", "af2_h_ipsae_m2", "af2_h_ipae_mean", "boltz_h_ipsae_median", "boltz_m_ipsae_median", "ph_P_propka_UNCALIBRATED", "n_binder_his"]]
    x = x.join(j)
    x["af2_min"] = af2min.reindex(x.index)
    x["g2"] = (x.af2_min >= 0.65) & (x.af2_h_ipae_mean <= 7)
    for c, n in (("af2_min", "parent_af2_min"), ("boltz_h_ipsae_median", "parent_boltz_h"), ("ph_P_propka_UNCALIBRATED", "parent_P")):
        x[n] = x.parent_id.map(af2min if c == "af2_min" else u[c])
    x["d_af2"] = x.af2_min - x.parent_af2_min; x["d_boltz"] = x.boltz_h_ipsae_median - x.parent_boltz_h; x["d_P"] = x.ph_P_propka_UNCALIBRATED - x.parent_P
    x.to_csv(f"{T}/panel_results.tsv", sep="\t")
    s = x.groupby(["panel", "cls"]).agg(n=("af2_min", "size"), n_af2=("af2_min", "count"), n_g2=("g2", "sum"), n_P=("d_P", "count"), d_af2_median=("d_af2", "median"), d_boltz_median=("d_boltz", "median"), d_P_median=("d_P", "median"),
                                      d_P_pos_frac=("d_P", lambda v: float((v.dropna() > 0).mean()) if v.notna().any() else np.nan)).round(2)
    s.to_csv(f"{T}/panel_class_summary.tsv", sep="\t")
    print(s.to_string())
    g = x[x.g2 & x.d_P.notna()]
    print(f"\nG2-passing variants with P: {len(g)}; with P higher than the parent by >= 0.5: {int((g.d_P >= 0.5).sum())}; lower by >= 0.5: {int((g.d_P <= -0.5).sum())}")


if __name__ == "__main__":
    main()

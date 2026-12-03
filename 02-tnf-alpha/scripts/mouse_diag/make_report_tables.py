#!/usr/bin/env python
"""Track 'mouse': render the markdown tables of reports/mouse_protocol_diagnosis.md from tables/mouse_diag_summary.tsv (no number is typed by hand).
usage: make_report_tables.py [--out work/mouse_diag/report_tables.md]
"""
import argparse
import os

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def f(x, nd=2, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def i(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else str(int(x))


def row(r, with_pose=True):
    pos = f"{f(r.mouse_ipsae_pos)} ({f(r.d_mouse_ipsae_pos, 2, True)})"
    neg = f"{f(r.mouse_ipsae_neg9)} ({f(r.d_mouse_ipsae_neg9, 2, True)})"
    hum = f"{f(r.human_ipsae_binders)} ({f(r.d_human_ipsae_binders, 2, True)})"
    cells = [f"`{r.protocol}`", f"{i(r.R)}/3 ({i(r.R_all)}/{i(r.R_any)})", f"{i(r.FP)}/9 ({i(r.FP_all)}/{i(r.FP_any)})", f"{i(r.FP_decoy)}/2", f(r.J, 2, True), f"{f(r.AUC)} (p={f(r.AUC_p_perm, 3)})", pos, neg, hum,
             f"{i(r.human_pass_binders)}/12", f(r.spearman_mouse_vs_human)]
    if with_pose:
        cells.append(f(getattr(r, "pose_same_fraction", np.nan)))
    cells.append(str(r.classification).split(" (")[0])
    return "| " + " | ".join(cells) + " |"


def table(df, with_pose=True):
    head = ["protocol", "R (POS) (all/any replicate)", "FP (NEG9) (all/any)", "FP decoys", "J=R/3-FP/9", "AUC (perm. p)", "mouse ipSAE POS (d)", "mouse ipSAE NEG9 (d)", "human ipSAE, 12 binders (d)", "human PASS", "rho mouse~human"]
    if with_pose:
        head.append("same pose")
    head.append("classification")
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    out += [row(r, with_pose) for r in df.itertuples()]
    return "\n".join(out)


def set_table():
    S = pd.read_csv(f"{PROJ}/tables/mouse_diag_set.tsv", sep="\t")
    base = pd.read_csv(f"{PROJ}/tables/mouse_diag_designlevel.tsv", sep="\t")
    out = ["| design_id | role | human KD, Adaptyv (nM) | human KD, Twist (nM) | mouse KD, Twist (nM) | family of the positives | label informativeness | Boltz-2 baseline mouse ipSAE | Boltz-2 baseline human ipSAE |", "|---|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        def bl(sp):
            v = base[(base.protocol == "B0_cal2_orig") & (base.species == sp) & (base.design_id == r.design_id)].ipsae_mean
            return f(float(v.iloc[0])) if len(v) else "n/a"
        tw = "not a hit" if (isinstance(r.twist_call, str) and r.twist_call == "non_binder" and r.role == "NEG9") else f(r.twist_best_human_kd_nM, 0)
        mk = f(r.mouse_kd_nM, 0) if r.role == "POS" else ("no binding" if r.role == "NEG9" else "no binding (non-binder of both)")
        hk = f(r.final_kd_nM, 1) if r.role != "DECOY" else "non-binder"
        out.append(f"| `{r.design_id}` | {r.role} | {hk} | {tw} | {mk} | {'yes' if r.family_of_positives else 'no'} | {r.mouse_label_informativeness if isinstance(r.mouse_label_informativeness, str) else ''} | {bl('mouse')} | {bl('human')} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{PROJ}/work/mouse_diag/report_tables.txt")
    a = ap.parse_args()
    s = pd.read_csv(f"{PROJ}/tables/mouse_diag_summary.tsv", sep="\t")
    order_b = ["B0_cal2_orig", "B0_s1", "B0_s1_a100", "B0_s2", "B0_s3", "B0_pool3", "B1_msa", "B1_msa_s2", "B1_msa_s3", "B1_msa_pool3", "B1b_msa_uniref", "B1b_msa_uniref_s2", "B1b_msa_uniref_s3", "B1b_msa_uniref_pool3",
               "B2_tpl", "B3_notpl", "B4a_rec10", "B4b_steps500", "B5_ds5", "B6a_forcefalse", "B6b_thr5", "B6c_thr10"]
    order_a = ["A0_cal2_orig", "A0_s1", "A0_s0_a100", "A1_chtpl", "A2_tpl", "A3_rec12", "A4_msa", "A5_models345", "A5_pool5"]
    parts = []
    for name, order in (("Boltz-2 (single sequence trimer, forced template, seed 1 unless stated)", order_b), ("AF2-multimer v3 (fused_template, models 1,2, seed 0 unless stated)", order_a)):
        d = s[s.protocol.isin(order) & (s.n_mouse_covered == 14) & (s.n_human_covered == 14)].copy()
        d["o"] = d.protocol.map({p: i for i, p in enumerate(order)})
        d = d.sort_values("o")
        if len(d):
            parts.append(f"### {name}\n\n" + table(d, with_pose="pose_same_fraction" in d.columns) + "\n")
    inc = s[s.classification.astype(str).str.startswith("INCOMPLETE")]
    if len(inc):
        parts.append("Incomplete (not analysed): " + ", ".join(f"`{p}` ({m}/14 mouse, {h}/14 human)" for p, m, h in zip(inc.protocol, inc.n_mouse_covered, inc.n_human_covered)) + "\n")
    txt = "### Diagnostic set\n\n" + set_table() + "\n\n" + "\n".join(parts)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()

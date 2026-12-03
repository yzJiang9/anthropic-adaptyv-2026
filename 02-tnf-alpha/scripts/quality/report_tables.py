#!/usr/bin/env python
"""report_tables.py - prints the numbers / markdown tables used for the written summary of the quality track, straight from the saved tables (nothing typed by hand).
usage: report_tables.py [section ...]   sections: quality controls relax multiconf pairs repro adiag his all"""
import json
import os
import sys

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
T = f"{PROJ}/tables"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)


def md(df, floatfmt=None):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                vals.append("" if pd.isna(v) else (f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:.0f}"))
            else:
                vals.append(str(v))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


def sec_quality():
    q = pd.read_csv(f"{T}/structure_quality.tsv", sep="\t")
    ph = q[q.ph_input]
    print("## 133 pH inputs")
    print(f"n={len(ph)}; <2.0 A: {(ph.min_cross_chain_heavy_dist_A < 2.0).sum()}; <1.5 A: {(ph.min_cross_chain_heavy_dist_A < 1.5).sum()}; <1.0 A: {(ph.min_cross_chain_heavy_dist_A < 1.0).sum()}; "
          f"excl tail <2.0: {(ph.min_dist_excl_tail_A < 2.0).sum()}; shortest {ph.min_cross_chain_heavy_dist_A.min()} ({ph.loc[ph.min_cross_chain_heavy_dist_A.idxmin(), 'design_id']}, {ph.loc[ph.min_cross_chain_heavy_dist_A.idxmin(), 'min_pair']})")
    print(f"clash pairs >=1: {(ph.n_clash_pairs >= 1).sum()}, >=3: {(ph.n_clash_pairs >= 3).sum()}, median {ph.n_clash_pairs.median()}, max {ph.n_clash_pairs.max()}; worst overlap median {ph.worst_overlap_A.median()}, max {ph.worst_overlap_A.max()}, "
          f"> 0.75 A: {(ph.worst_overlap_A > 0.75).sum()}")
    print(f"breaks {int((ph.n_peptide_breaks > 0).sum())}, missing {int((ph.n_missing_heavy_atoms > 0).sum())}, gate pass {int(ph.gate_pass.sum())}, severity {ph.severity.value_counts().to_dict()}")
    print(ph.groupby("source").agg(n=("design_id", "size"), lt2A=("min_cross_chain_heavy_dist_A", lambda x: int((x < 2.0).sum()))).to_string())
    r = q[(q.research_set) & (~q.source.str.endswith("_relaxed")) & (q.canonical == True) & (~q.source.str.startswith("af2ct"))]  # noqa: E712
    g = r.groupby(["source", "species"]).agg(n=("design_id", "size"), lt2A=("min_cross_chain_heavy_dist_A", lambda x: int((x < 2.0).sum())), lt1p5A=("min_cross_chain_heavy_dist_A", lambda x: int((x < 1.5).sum())),
                                             clash_ge1=("n_clash_pairs", lambda x: int((x > 0).sum())), clash_median=("n_clash_pairs", "median"), min_dist_median=("min_cross_chain_heavy_dist_A", "median"),
                                             min_dist_min=("min_cross_chain_heavy_dist_A", "min"), breaks_median=("n_peptide_breaks", "median"), breaks_max=("n_peptide_breaks", "max"),
                                             gate_pass=("gate_pass", "sum")).reset_index()
    print("## research set by source")
    print(md(g))


def sec_controls():
    c = pd.read_csv(f"{T}/structure_quality_controls.tsv", sep="\t")
    print(f"experimental controls n={len(c)}; min dist {c.min_cross_chain_heavy_dist_A.min()} A; <2.0 A: {(c.min_cross_chain_heavy_dist_A < 2.0).sum()}; clash pairs==0: {(c.n_clash_pairs == 0).sum()}; "
          f"max pairs {c.n_clash_pairs.max()}; worst overlap max {c.worst_overlap_A.max()}; median pairs/1000 interface pairs {c.clash_pairs_per_1000_interface_pairs.median()}")


def sec_relax():
    r = pd.read_csv(f"{T}/structure_quality_relax.tsv", sep="\t")
    print(f"relaxed n={len(r)}; pose_kept {(r.pose_status == 'pose_kept').sum()}; unstable {(r.pose_status != 'pose_kept').sum()}; breaks not repaired (total) {int(r.n_breaks_not_repaired.sum())}")
    g = r.groupby(["source", "species"]).agg(n=("design_id", "size"), kept=("pose_status", lambda x: int((x == "pose_kept").sum())), rmsd_med=("binder_ca_rmsd_A", "median"), rmsd_max=("binder_ca_rmsd_A", "max"),
                                             shift_max=("max_binder_ca_shift_A", "max"), retained_med=("contacts_retained_frac", "median"), retained_min=("contacts_retained_frac", "min"),
                                             gained_med=("contacts_gained_frac", "median"), mind_in_med=("in_min_cross_dist_A", "median"), mind_out_med=("out_min_cross_dist_A", "median"),
                                             mind_out_min=("out_min_cross_dist_A", "min"), clash_in_med=("in_n_clash_pairs", "median"), clash_out_max=("out_n_clash_pairs", "max"),
                                             bb_rms_med=("rms_backbone_displacement_A", "median"), bb_max=("max_backbone_displacement_A", "max"), sec_med=("seconds_total", "median")).reset_index()
    print(md(g))
    print("out_severity:", r.out_severity.value_counts().to_dict(), " in_severity:", r.in_severity.value_counts().to_dict())
    bad = r[r.pose_status != "pose_kept"]
    if len(bad):
        print(md(bad[["design_id", "source", "species", "pose_status", "binder_ca_rmsd_A", "contacts_retained_frac"]]))


def sec_multiconf():
    s = pd.read_csv(f"{T}/ph_multiconf_summary.tsv", sep="\t")
    print("states:", s.state.value_counts().to_dict())
    cols = ["design_id", "state", "n_conformers", "n_relaxed", "P_on_median", "P_on_min", "P_on_max", "P_off_median", "frac_pos_on", "frac_neg_on", "frac_pos_off", "frac_neg_off", "modal_top_on", "modal_top_on_frac"]
    print(md(s[[c for c in cols if c in s.columns]]))


def sec_pairs():
    p = pd.read_csv(f"{T}/ph_multiconf_original_vs_relaxed.tsv", sep="\t")
    print(f"pairs n={len(p)}; class changed {int(p.sign_changed.sum())}; P sign (strict >0) changed {int(((p.P_on_original > 0) != (p.P_on_relaxed > 0)).sum())}; "
          f"median delta {p.delta.median():+.3f}; |delta| median {p.delta.abs().median():.3f}, max {p.delta.abs().max():.3f}")
    print(p.groupby("source").agg(n=("design_id", "size"), changed=("sign_changed", "sum"), delta_med=("delta", "median"), delta_absmax=("delta", lambda x: x.abs().max())).to_string())
    print(md(p[p.sign_changed][["design_id", "source", "P_on_original", "P_on_relaxed", "class_original", "class_relaxed", "top_original", "top_relaxed"]]))


def sec_pair_sites():
    """which site keys carry the change of P between a prediction and its relaxed version (termini on): largest |delta| of the summed 6 A-shell contribution per site key"""
    sites = pd.read_csv(f"{T}/ph_multiconf_sites.tsv", sep="\t")
    sites = sites[(sites.termini == "on") & (sites.in_shell == True)]  # noqa: E712
    agg = sites.groupby(["design_id", "conformer", "key"]).ddg_in_P.sum().reset_index()
    rows = []
    for d, g in agg.groupby("design_id"):
        for conf in sorted(set(g.conformer)):
            if conf.endswith("+rlx"):
                o = g[g.conformer == conf[:-4]].set_index("key").ddg_in_P
                r = g[g.conformer == conf].set_index("key").ddg_in_P
                keys = sorted(set(o.index) | set(r.index))
                dl = pd.Series({k: r.get(k, 0.0) - o.get(k, 0.0) for k in keys})
                top = dl.abs().sort_values(ascending=False).head(2).index.tolist()
                rows.append(dict(design_id=d, prediction=conf[:-4], P_orig=round(float(o.sum()), 3), P_relaxed=round(float(r.sum()), 3),
                                 top_changed_sites="; ".join(f"{k}: {o.get(k, 0.0):+.2f} -> {r.get(k, 0.0):+.2f}" for k in top)))
    df = pd.DataFrame(rows)
    df.to_csv(f"{T}/ph_multiconf_original_vs_relaxed_sites.tsv", sep="\t", index=False)
    print(md(df))
    # how often is a site key among the top-2 changed
    cnt = {}
    for t in df.top_changed_sites:
        for part in t.split("; "):
            k = part.split(":")[0] + ":" + part.split(":")[1].split(" ")[0] if False else part.split(": ")[0]
            cnt[k] = cnt.get(k, 0) + 1
    print("most frequent top-changed site keys:", sorted(cnt.items(), key=lambda kv: -kv[1])[:10])


def sec_repro():
    r = pd.read_csv(f"{T}/ph_multiconf_review_repro.tsv", sep="\t")
    print(md(r[["design_id", "site", "pka_free_review", "pka_bound_review", "ddg_review", "pka_free_mine", "pka_bound_mine", "ddg_mine"]]))


def sec_review_sites():
    """the review's example sites in every conformer: in-shell instance with the largest |ddg| (termini on)"""
    sites = pd.read_csv(f"{T}/ph_multiconf_sites.tsv", sep="\t")
    sites = sites[(sites.termini == "on")]
    want = {"tnf_ec794794fed2": ["target:D143", "target:E146", "binder:E64"], "tnf_06dac7339ec3": ["target:E146", "target:D143"], "tnf_e3cdaa27275d": ["target:E146", "binder:H35", "target:D143"]}
    conf = pd.read_csv(f"{T}/ph_multiconf.tsv", sep="\t")
    rows = []
    for d, keys in want.items():
        for k in keys:
            for c in conf[conf.design_id == d].itertuples():
                x = sites[(sites.design_id == d) & (sites.conformer == c.conformer) & (sites.key == k)]
                if not len(x):
                    rows.append(dict(design_id=d, site=k, conformer=c.conformer, relaxed=c.relaxed, in_shell=False))
                    continue
                shell = x[x.in_shell]
                y = shell.loc[shell.ddg_in_P.abs().idxmax()] if len(shell) else x.iloc[0]
                rows.append(dict(design_id=d, site=k, conformer=c.conformer, relaxed=c.relaxed, in_shell=bool(len(shell)), label=y.label, pka_free=y.pka_free, pka_bound=y.pka_bound,
                                 delta=y.delta_pka, min_dist_A=y.min_dist_A, ddg_site_sum_over_protomers=round(float(shell.ddg_in_P.sum()), 3) if len(shell) else 0.0))
    df = pd.DataFrame(rows)
    df.to_csv(f"{T}/ph_multiconf_review_sites_by_conformer.tsv", sep="\t", index=False)
    print(md(df))


def sec_adiag():
    f = f"{T}/ph_multiconf_A_relaxed_diag_wide.tsv"
    if os.path.exists(f):
        print(md(pd.read_csv(f, sep="\t")))


def sec_his():
    f = f"{T}/ph_multiconf_his_geometry.tsv"
    if os.path.exists(f):
        h = pd.read_csv(f, sep="\t")
        print(md(h) if len(h) else "no His rows")


if __name__ == "__main__":
    secs = sys.argv[1:] or ["all"]
    order = ["quality", "controls", "relax", "multiconf", "pairs", "pair_sites", "repro", "review_sites", "adiag", "his"]
    for s in (order if "all" in secs else secs):
        print(f"\n##### {s}")
        try:
            globals()[f"sec_{s}"]()
        except Exception as e:
            print("ERR", s, repr(e))

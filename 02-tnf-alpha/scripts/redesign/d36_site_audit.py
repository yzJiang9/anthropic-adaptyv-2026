#!/usr/bin/env python
"""D1 step 1a + 1c: complete per-site decomposition of the PROPKA linkage proxy P for d36-family designs,
grouped by conformer SOURCE so that duplicated AF2 re-runs cannot dominate, plus the reverse-contribution audit.

Inputs (read-only, produced by earlier rounds):
  tables/ph_multiconf_sites_v2x.tsv   per design/conformer/termini site rows (COMPLETE list, not thresholded)
  tables/ph_multiconf_v2x.tsv         per conformer P_on/P_off, source, tool, structure, structure_sha256
  tables/designs_registry.tsv         sequences
Outputs (owned by D1):
  tables/d36_site_audit.tsv                 one row per design x source_group x termini x site key
  tables/d36_reverse_contribution_audit.tsv one row per design x conformer x negative site (+ net sums)
  work/redesign/d36/site_audit_summary.json

Quality gate: R1a's scripts/quality/coordinate_quality.py / tables/coordinate_quality_v3.tsv are used when present;
otherwise every row is marked quality_gate='pending' and the legacy structure_quality columns carried in
ph_multiconf_v2x.tsv (quality_severity, n_clash_pairs, min_cross_dist_A) are reported instead.

usage: d36_site_audit.py [--ids FILE] [--extra-top N]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rd_common as rc

PROJ = rc.PROJ
# target carboxylates called out in design_strategy_v4 section 6
WATCH_TARGET_ACIDS = ("E146", "D143", "E127", "E23")


def source_group(source):
    """Collapse technical AF2 re-runs (dropout OFF -> seed is inert) onto ONE source group.

    af2_m1 and af2_s1_m1 are the same predictor+model with a different seed => rule v2 (a) puts them in one cluster.
    """
    s = str(source)
    if s.startswith("af2"):
        if "m1" in s:
            return "af2_model1"
        if "m2" in s:
            return "af2_model2"
        return "af2_other:" + s
    if s.startswith("boltz_seed"):
        return "boltz_" + s.replace("boltz_", "")
    return s


def load_quality():
    """R1a interface I1. -> dict structure_sha256 -> (Q_main, q_fail_reasons, pose_ok) or None if not delivered yet."""
    p = f"{PROJ}/tables/coordinate_quality_v3.tsv"
    if not os.path.exists(p):
        return None
    q = pd.read_csv(p, sep="\t", dtype=str)
    out = {}
    for _, r in q.iterrows():
        out[str(r.structure_sha256)] = (str(r.get("Q_main")), str(r.get("q_fail_reasons")), str(r.get("pose_ok")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--extra-top", type=int, default=6, help="how many extra highest-P and lowest-P d36 designs to audit")
    a = ap.parse_args()

    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str)
    par = dict(zip(reg.design_id, reg.parent_id))

    def root(d):
        seen = set()
        while isinstance(par.get(d), str) and par.get(d) not in ("", "nan") and par[d] not in seen:
            seen.add(d)
            d = par[d]
        return d

    reg["root"] = [root(d) for d in reg.design_id]
    fam = set(reg.loc[reg.root == "tnf_d36de8bb58d8", "design_id"])

    conf = pd.read_csv(f"{PROJ}/tables/ph_multiconf_v2x.tsv", sep="\t")
    sites = pd.read_csv(f"{PROJ}/tables/ph_multiconf_sites_v2x.tsv", sep="\t")
    summ = pd.read_csv(f"{PROJ}/tables/ph_multiconf_summary_v2x.tsv", sep="\t")

    core = ["tnf_db5e518eb906", "tnf_53fc93d7102e", "tnf_6f7731a6dde0", "tnf_bf56a638a2d7"]
    fs = summ[summ.design_id.isin(fam)].sort_values("P_off_median", ascending=False)
    extra = list(fs.head(a.extra_top).design_id) + list(fs.tail(a.extra_top).design_id)
    ids = []
    for d in core + extra:
        if d not in ids:
            ids.append(d)
    if a.ids:
        ids = [l.strip() for l in open(a.ids) if l.strip()]
    with open(f"{PROJ}/work/redesign/d36/audit_ids.txt", "w") as fh:
        fh.write("\n".join(ids) + "\n")

    qual = load_quality()
    gate = "coordinate_quality_v3" if qual is not None else "pending"

    def qmain(sha):
        if qual is None:
            return "pending", "quality_gate_pending"
        v = qual.get(str(sha))
        return (v[0], v[1]) if v else ("not_in_I1", "")

    cmeta = conf.set_index(["design_id", "conformer"])
    rows_a, rows_c = [], []
    missing = []
    for d in ids:
        cd = conf[conf.design_id == d]
        sd = sites[sites.design_id == d]
        if len(cd) == 0:
            missing.append(d)
            continue
        cd = cd.assign(source_group=[source_group(s) for s in cd.source])
        # ---- 1a: per site key, aggregated BY SOURCE GROUP (mean over the technical replicates inside a group)
        sd = sd.merge(cd[["conformer", "source", "source_group", "relaxed", "tool", "structure",
                          "structure_sha256", "quality_severity", "n_clash_pairs", "min_cross_dist_A"]],
                      on="conformer", how="left")
        for (termini, grp, key), g in sd.groupby(["termini", "source_group", "key"]):
            prep = ["relaxed" if bool(x) else "original" for x in g.relaxed]
            rows_a.append(dict(
                design_id=d, termini=termini, source_group=grp, key=key,
                side=g.side.iloc[0], resname=g.resname.iloc[0], resnum=int(g.resnum.iloc[0]),
                n_structures=len(g), n_conformer_names=g.conformer.nunique(),
                conformers=";".join(sorted(g.conformer)),
                preps=";".join(sorted(set(prep))),
                ddg_site_mean=round(float(g.ddg_site.mean()), 4),
                ddg_site_min=round(float(g.ddg_site.min()), 4),
                ddg_site_max=round(float(g.ddg_site.max()), 4),
                ddg_in_P_mean=round(float(g.ddg_in_P.mean()), 4),
                frac_in_shell=round(float(g.in_shell.astype(bool).mean()), 3),
                pka_free_mean=round(float(g.pka_free.mean()), 3),
                pka_bound_mean=round(float(g.pka_bound.mean()), 3),
                delta_pka_mean=round(float(g.delta_pka.mean()), 3),
                min_dist_A_mean=round(float(g.min_dist_A.mean()), 3),
                quality_gate=gate,
                Q_main=";".join(sorted({qmain(x)[0] for x in g.structure_sha256})),
                q_fail_reasons=";".join(sorted({qmain(x)[1] for x in g.structure_sha256 if qmain(x)[1]})),
                n_structures_Q_main_true=int(sum(1 for x in g.structure_sha256 if qmain(x)[0] == "True")),
                legacy_quality_severity=";".join(sorted({str(x) for x in g.quality_severity})),
                legacy_n_clash_pairs=";".join(sorted({str(x) for x in g.n_clash_pairs})),
            ))
        # ---- 1c: reverse (negative) contributions, per conformer
        for (conf_name, termini), g in sd.groupby(["conformer", "termini"]):
            neg = g[(g.ddg_in_P < -1e-9)]
            pos = g[(g.ddg_in_P > 1e-9)]
            net_neg = float(neg.ddg_in_P.sum())
            net_pos = float(pos.ddg_in_P.sum())
            cm = cmeta.loc[(d, conf_name)] if (d, conf_name) in cmeta.index else None
            base = dict(design_id=d, conformer=conf_name,
                        source_group=source_group(g.source.iloc[0]), termini=termini,
                        P=float(cm["P_on"] if termini == "on" else cm["P_off"]) if cm is not None else np.nan,
                        net_negative_sum=round(net_neg, 4), net_positive_sum=round(net_pos, 4),
                        n_negative_sites=len(neg), quality_gate=gate,
                        Q_main=qmain(g.structure_sha256.iloc[0])[0],
                        q_fail_reasons=qmain(g.structure_sha256.iloc[0])[1])
            if len(neg) == 0:
                rows_c.append(dict(base, key="", side="", resname="", resnum="", ddg_site=0.0,
                                   delta_pka="", min_dist_A="", watch_class="none", note="no negative in-shell site"))
            for _, r in neg.sort_values("ddg_in_P").iterrows():
                k = str(r.key)
                tag = k.split(":")[-1]
                if r.side == "target" and tag in WATCH_TARGET_ACIDS:
                    wc = "target_conserved_acid"
                elif r.side == "target" and tag.startswith("H73"):
                    wc = "target_H73"
                elif r.side == "target" and tag == "Nterm":
                    wc = "target_Nterm"
                elif r.side == "binder" and r.resname in ("ASP", "GLU"):
                    wc = "binder_acid"
                elif r.side == "binder" and tag == "Nterm":
                    wc = "binder_Nterm"
                elif r.side == "binder" and r.resname == "HIS":
                    wc = "binder_His"
                else:
                    wc = f"other_{r.side}"
                rows_c.append(dict(base, key=k, side=r.side, resname=r.resname, resnum=int(r.resnum),
                                   ddg_site=round(float(r.ddg_in_P), 4),
                                   delta_pka=round(float(r.delta_pka), 3), min_dist_A=round(float(r.min_dist_A), 3),
                                   watch_class=wc, note=""))

    cols_a = ["design_id", "termini", "source_group", "key", "side", "resname", "resnum", "n_structures",
              "n_conformer_names", "conformers", "preps", "ddg_site_mean", "ddg_site_min", "ddg_site_max",
              "ddg_in_P_mean", "frac_in_shell", "pka_free_mean", "pka_bound_mean", "delta_pka_mean",
              "min_dist_A_mean", "quality_gate", "Q_main", "q_fail_reasons", "n_structures_Q_main_true",
              "legacy_quality_severity", "legacy_n_clash_pairs"]
    cols_c = ["design_id", "conformer", "source_group", "termini", "P", "key", "side", "resname", "resnum",
              "ddg_site", "delta_pka", "min_dist_A", "watch_class", "net_negative_sum", "net_positive_sum",
              "n_negative_sites", "quality_gate", "Q_main", "q_fail_reasons", "note"]
    rc.write_tsv(f"{PROJ}/tables/d36_site_audit.tsv", rows_a, cols_a)
    rc.write_tsv(f"{PROJ}/tables/d36_reverse_contribution_audit.tsv", rows_c, cols_c)

    # ---------------- summary: stability of each negative site across INDEPENDENT source groups
    ra = pd.DataFrame(rows_a)
    rcdf = pd.DataFrame(rows_c)
    summary = dict(utc=rc.utc_now(), quality_gate=gate, designs=ids, missing_from_ph_tables=missing,
                   n_source_groups={d: int(ra[ra.design_id == d].source_group.nunique()) for d in ids if d in set(ra.design_id)})
    per_design = {}
    for d in sorted(set(ra.design_id)):
        g = ra[(ra.design_id == d) & (ra.termini == "off")]
        ngrp = g.source_group.nunique()
        tops = (g.groupby("key").ddg_in_P_mean.mean().sort_values(ascending=False))
        # fraction of independent source groups in which a key is negative / positive
        frac_neg, frac_pos = {}, {}
        for k, gk in g.groupby("key"):
            v = gk.groupby("source_group").ddg_in_P_mean.mean()
            frac_neg[k] = round(float((v < -1e-9).mean()), 3)
            frac_pos[k] = round(float((v > 1e-9).mean()), 3)
        per_design[d] = dict(
            n_source_groups=int(ngrp),
            top_positive=[(k, round(float(v), 4), frac_pos.get(k, 0.0)) for k, v in tops.head(5).items()],
            top_negative=[(k, round(float(v), 4), frac_neg.get(k, 0.0)) for k, v in tops.tail(5).items()],
            persistent_negative_sites=sorted([k for k, f in frac_neg.items() if f >= 0.75 and tops.get(k, 0) < 0]),
        )
    summary["per_design"] = per_design
    with open(f"{PROJ}/work/redesign/d36/site_audit_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"d36_site_audit.tsv rows={len(rows_a)}  reverse_contribution rows={len(rows_c)}  quality_gate={gate}")
    print("designs audited:", len(set(ra.design_id)), "missing from pH tables:", missing)
    for d, v in per_design.items():
        print(f"  {d} groups={v['n_source_groups']} top+={v['top_positive'][:3]} persistent_neg={v['persistent_negative_sites']}")


if __name__ == "__main__":
    main()

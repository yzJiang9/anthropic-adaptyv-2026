#!/usr/bin/env python
"""D1 step 1e: candidate second ionizable-site positions on the d36 backbone, with the PRE-REGISTERED geometric filter of
design_strategy_v4.md section 4 item 4 applied, per independent conformer source.

Filter (all must hold in >= 2 independent source groups of the parent's complex):
  F1 side chain within 4.5 A of the target                       (bound-state contact)
  F2 buried on binding: side-chain SASA loss >= 20 A^2
  F3 a target cation atom (ARG NE/NH1/NH2, LYS NZ) within 7.0 A of the side chain
  F4 NO target carboxylate atom (ASP OD, GLU OE) within 7.0 A of the side chain
  F5 not a helix-core position: rSASA of the residue in the FREE binder >= 0.25
  F6 not a key neutral contact: side-chain buried area < 80 A^2 AND < 20 target heavy-atom contacts at 4.5 A
Every candidate is reported with the per-filter values, so a deviation can be justified explicitly instead of silently.

Reads tables/d36_interface_contacts.tsv (D1, step 1d). Writes work/redesign/d36/second_site_candidates.tsv.
usage: d36_second_sites.py [--designs tnf_db5e518eb906 tnf_53fc93d7102e]
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rd_common as rc

PROJ = rc.PROJ
THR = dict(dist_sc=4.5, buried_min=20.0, cat=7.0, aci=7.0, rsasa_free=0.25, buried_key=80.0, ncont_key=20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="+", default=["tnf_db5e518eb906", "tnf_53fc93d7102e"])
    ap.add_argument("--out", default=f"{PROJ}/work/redesign/d36/second_site_candidates.tsv")
    a = ap.parse_args()
    c = pd.read_csv(f"{PROJ}/tables/d36_interface_contacts.tsv", sep="\t")
    c = c[(c.side == "binder") & (c.prep == "original")]
    # one row per (design, position, independent source group); af2_s1_m1 is a technical duplicate of af2_m1 -> dropped
    c = c[c.source != "af2_s1_m1"]
    rows = []
    for did in a.designs:
        g = c[c.design_id == did]
        for (pos, rn), gp in g.groupby(["resnum", "resname"]):
            rec = dict(design_id=did, position=int(pos), resname=rn, aa1=rc.THREE2ONE.get(rn, "X"),
                       n_sources=int(gp.source.nunique()), sources=";".join(sorted(gp.source.unique())))
            for col, key in [("min_dist_target_sidechain_A", "dist_sc"), ("buried_sc_on_binding", "buried"),
                             ("nearest_target_cation_A", "cat"), ("nearest_target_carboxylate_A", "aci"),
                             ("rsasa_binder_alone", "rsasa_free"), ("n_target_contacts_sc_4p5A", "ncont")]:
                rec[f"{key}_min"] = round(float(gp[col].min()), 3)
                rec[f"{key}_max"] = round(float(gp[col].max()), 3)
                rec[f"{key}_mean"] = round(float(gp[col].mean()), 3)
            n = rec["n_sources"]
            f = {}
            f["F1_contact"] = int((gp.min_dist_target_sidechain_A <= THR["dist_sc"]).sum())
            f["F2_buried"] = int((gp.buried_sc_on_binding >= THR["buried_min"]).sum())
            f["F3_near_cation"] = int((gp.nearest_target_cation_A <= THR["cat"]).sum())
            f["F4_no_carboxylate"] = int((gp.nearest_target_carboxylate_A > THR["aci"]).sum())
            f["F5_not_core"] = int((gp.rsasa_binder_alone >= THR["rsasa_free"]).sum())
            f["F6_not_key_contact"] = int(((gp.buried_sc_on_binding < THR["buried_key"]) &
                                           (gp.n_target_contacts_sc_4p5A < THR["ncont_key"])).sum())
            rec.update({k: f"{v}/{n}" for k, v in f.items()})
            need = 2 if n >= 2 else 1
            rec["n_filters_passed"] = sum(1 for v in f.values() if v >= need)
            rec["passes_all"] = bool(rec["n_filters_passed"] == 6)
            rec["failed_filters"] = ";".join(k for k, v in f.items() if v < need)
            rows.append(rec)
    df = pd.DataFrame(rows).sort_values(["design_id", "n_filters_passed", "buried_mean"], ascending=[True, False, False])
    rc.write_tsv(a.out, df.to_dict("records"), list(df.columns))
    pd.set_option("display.width", 250)
    for did in a.designs:
        s = df[(df.design_id == did) & (df.n_filters_passed >= 5)]
        print(f"===== {did}: positions passing >=5/6 filters")
        print(s[["position", "aa1", "n_sources", "dist_sc_mean", "buried_mean", "cat_mean", "aci_mean",
                 "rsasa_free_mean", "ncont_mean", "n_filters_passed", "passes_all", "failed_filters"]].to_string(index=False))
    print("->", a.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""tables/shortlist_criteria_matrix.tsv : one row per research-set design, one column per shortlist criterion (pass / fail / pending) with the reasons, built ONLY from the
tables of this track (shortlist_novelty / shortlist_monomer / shortlist_developability / shortlist_diversity_clusters).  It restates the rules, it does not add new ones:
  novelty    N_track  : max sequence identity (all scope, significant hits) <= 30 % AND structural similarity below moderate        (track definition)
             N_G8_v1  : identity <= 30 % AND structural level not high                                                                (reports/selection_rules_v1.md G8)
             N_seq    : identity <= 30 % only (sequence axis alone; pipeline scope)
  monomer    M_esm / M_boltz : monomer-vs-AF2-complex CA RMSD <= 3 A and median pLDDT >= 70 (thresholds of the track definition)
  develop.   D_G7_v1 / D_G7_v2 : the checks of scripts/campaign/final_select.py (v1: no His-tag mimic, no Cys, no N-glycosylation sequon, low-complexity run <= 12, KD window <= 1.6;
             v2: sequon advisory only, low-complexity run <= 22).  Same column definitions as scripts/campaign/developability.py.
usage: criteria_matrix.py [--out tables/shortlist_criteria_matrix.tsv]
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import PROJ, research_ids


def tri(ok, known=True):
    return "pending" if not known else ("pass" if ok else "fail")


def main():
    ap = argparse.ArgumentParser()
    T = f"{PROJ}/tables"
    ap.add_argument("--out", default=f"{T}/shortlist_criteria_matrix.tsv")
    ap.add_argument("--ids", default=f"{PROJ}/work/research_set_v1.txt")
    ap.add_argument("--novelty", default=f"{T}/shortlist_novelty.tsv")
    ap.add_argument("--monomer", default=f"{T}/shortlist_monomer.tsv")
    ap.add_argument("--developability", default=f"{T}/shortlist_developability.tsv")
    ap.add_argument("--diversity", default=f"{T}/shortlist_diversity_clusters.tsv")
    a = ap.parse_args()
    ids = research_ids(a.ids)
    nov = pd.read_csv(a.novelty, sep="\t").set_index("design_id")
    mon = pd.read_csv(a.monomer, sep="\t").set_index("design_id")
    dev = pd.read_csv(a.developability, sep="\t").set_index("design_id")
    div = pd.read_csv(a.diversity, sep="\t").set_index("design_id")
    rows = []
    for d in ids:
        r = dict(design_id=d)
        n = nov.loc[d]
        sid = float(n["seq_maxid_all_pident"]) / 100
        r["N_track"] = tri(sid <= 0.30 and n["structural_level"] == "low")
        r["N_G8_v1"] = tri(sid <= 0.30 and n["structural_level"] != "high")
        r["N_seq"] = tri(sid <= 0.30)
        r["novelty_level"] = int(n["novelty_level"])
        why = []
        if sid > 0.30:
            why.append(f"seq {n['seq_maxid_all_pident']}% {n['seq_maxid_all_db']}:{n['seq_maxid_all_acc']} (qcov {n['seq_maxid_all_qcov']})")
        if n["structural_level"] != "low":
            why.append(f"structure {n['structural_level']} (qTM {n['struct_best_qtm']} {n['struct_best_acc']})")
        r["novelty_reasons"] = "; ".join(why)
        m = mon.loc[d] if d in mon.index else None
        for tag, pre in (("M_esm", "esm"), ("M_boltz", "boltz")):
            if m is None or f"{pre}_monomer_plddt_median" not in mon.columns or pd.isna(m.get(f"{pre}_monomer_plddt_median")):
                r[tag] = "pending"
                continue
            rm = float(m[f"rmsd_{pre}_vs_af2_best_A"])
            pl = float(m[f"{pre}_monomer_plddt_median"])
            r[tag] = tri(rm <= 3.0 and pl >= 70.0)
            r[tag + "_detail"] = f"RMSD {rm:.2f} A, median pLDDT {pl:.1f}"
        x = dev.loc[d]
        bad1, bad2 = [], []
        for k in ("his_tag_mimic", "has_cys"):
            if str(x[k]).lower() == "true":
                bad1.append(k)
                bad2.append(k)
        if str(x["nglyc_sequon"]).lower() == "true":
            bad1.append("nglyc_sequon")
        if x["longest_low_complexity_run"] > 12:
            bad1.append(f"low_complexity_run={x['longest_low_complexity_run']}>12")
        if x["longest_low_complexity_run"] > 22:
            bad2.append(f"low_complexity_run={x['longest_low_complexity_run']}>22")
        if x["max_kd_window19"] > 1.6:
            bad1.append("kd_window")
            bad2.append("kd_window")
        r["D_G7_v1"], r["D_G7_v2"] = tri(not bad1), tri(not bad2)
        r["developability_reasons_v1"] = ";".join(bad1)
        r["developability_reasons_v2"] = ";".join(bad2)
        c = div.loc[d]
        r["root_id"], r["seq_cl70_single"], r["seq_cl50_single"], r["pose_cl4A"], r["pose_cl6A"] = c["root_id"], c["seq_cl70_single"], c["seq_cl50_single"], c["pose_cl4A"], c["pose_cl6A"]
        rows.append(r)
    df = pd.DataFrame(rows)
    tmp = a.out + f".tmp{os.getpid()}"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, a.out)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df[["design_id", "N_track", "N_G8_v1", "N_seq", "novelty_level", "M_esm", "M_boltz", "D_G7_v1", "D_G7_v2"]].to_string(index=False))
    for c in ("N_track", "N_G8_v1", "N_seq", "M_esm", "M_boltz", "D_G7_v1", "D_G7_v2"):
        print(c, df[c].value_counts().to_dict())
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

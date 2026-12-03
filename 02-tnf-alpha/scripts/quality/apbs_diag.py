#!/usr/bin/env python
"""apbs_diag.py - labelled DIAGNOSTIC: the existing fast APBS pH-linkage score A (scripts/ph/apbs_linkage.py --methods A --dime 129 --no-pdb2pqr-check, pdie 4, the protocol of the
stored pH scores) on the restrained-relaxed structure and, as a same-protocol control, on the original structure, for at most 8 research designs.
Design selection (frozen in work/quality/ph_mechanism_rule_v1.txt before any relaxed P/A was seen): the 5 designs of the independent review's priority table + the 3 other research
designs with the highest af2_h_ipsae_min.  Structure: the AF2 human model that was the pH input of the design (work/ph/score_af2s1/list.tsv) and its relaxed version.
A is an UNCALIBRATED proxy (review section 3: AUC 0.57 against pH-insensitive controls); this table only asks whether the sign of A / P changes after the geometry is repaired.

usage:  apbs_diag.py make-list [--out work/quality/apbs_diag_list.tsv]
        sbatch -J q_apbs_diag --array=0-N%4 jobs/ph_apbs.sbatch LIST work/quality/apbs_diag 1 --methods A --dime 129 --no-pdb2pqr-check        (existing job script, CPU)
        apbs_diag.py collect [--root work/quality/apbs_diag] [--out tables/ph_multiconf_A_relaxed_diag.tsv]
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import structure_index as si

PROJ = si.PROJ
REVIEW5 = ["tnf_e3cdaa27275d", "tnf_ec794794fed2", "tnf_06dac7339ec3", "tnf_7f48ca018831", "tnf_8cd6d473d515"]


def select_designs():
    u = pd.read_csv(f"{PROJ}/tables/research_set_v1.tsv", sep="\t", index_col=0)
    rest = u.drop(index=[d for d in REVIEW5 if d in u.index]).sort_values("af2_h_ipsae_min", ascending=False)
    return REVIEW5 + list(rest.index[:3])


def make_list(out):
    ph = {r["design_id"]: r for r in si.ph_inputs()}
    rows = []
    for d in select_designs():
        r = ph[d]
        rel = f"{PROJ}/structures_relaxed/{d}/{r['source']}_human_relaxed.cif"
        orig = r["path"]
        if os.path.exists(rel):
            # the control must be the exact input of the relaxation (for 5 designs the canonical AF2 file differs numerically from the file used for the stored pH score)
            orig = os.path.join(PROJ, json.load(open(rel[:-4] + ".json"))["input_structure"])
        rows.append((f"{d}__{r['source']}__orig", orig, "Z", "A,B,C"))
        if os.path.exists(rel):
            rows.append((f"{d}__{r['source']}__relaxed", rel, "Z", "A,B,C"))
    with open(out, "w") as fh:
        for r in rows:
            fh.write("\t".join(r) + "\n")
    print(f"{len(rows)} complexes for {len(select_designs())} designs -> {out}")
    print("designs:", select_designs())


def collect(root, out):
    rows = []
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        rec = os.path.join(root, d, "record.tsv")
        if not os.path.exists(rec):
            continue
        r = pd.read_csv(rec, sep="\t").iloc[0]
        design, source, state = d.split("__")
        s = json.load(open(os.path.join(root, d, "summary.json")))
        rows.append(dict(design_id=design, source=source, state=state, ddg_A_kcal=r.ddg_A_kcal, ddg_A_PB=r.ddg_A_PB, ddg_A_link=r.ddg_A_link, ddg_P_propka_kcal=r.ddg_P_propka_kcal,
                         top_target_A=r.top_target_A, top_binder_A=r.top_binder_A, cif=os.path.relpath(s["cif"], PROJ), cif_sha256=s["cif_sha256"], label="DIAGNOSTIC_UNCALIBRATED"))
    df = pd.DataFrame(rows)
    if len(df):
        wide = df.pivot(index=["design_id", "source"], columns="state", values=["ddg_A_kcal", "ddg_P_propka_kcal"])
        wide.columns = [f"{a}_{b}" for a, b in wide.columns]
        wide = wide.reset_index()
        if {"ddg_A_kcal_orig", "ddg_A_kcal_relaxed"} <= set(wide.columns):
            wide["A_sign_changed"] = (wide.ddg_A_kcal_orig > 0) != (wide.ddg_A_kcal_relaxed > 0)
            wide["P_sign_changed"] = (wide.ddg_P_propka_kcal_orig > 0) != (wide.ddg_P_propka_kcal_relaxed > 0)
        wide.to_csv(out.replace(".tsv", "_wide.tsv"), sep="\t", index=False)
        print(wide.to_string())
    df.to_csv(out, sep="\t", index=False)
    print(f"{len(df)} records -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-list")
    m.add_argument("--out", default=f"{PROJ}/work/quality/apbs_diag_list.tsv")
    c = sub.add_parser("collect")
    c.add_argument("--root", default=f"{PROJ}/work/quality/apbs_diag")
    c.add_argument("--out", default=f"{PROJ}/tables/ph_multiconf_A_relaxed_diag.tsv")
    a = ap.parse_args()
    make_list(a.out) if a.cmd == "make-list" else collect(a.root, a.out)

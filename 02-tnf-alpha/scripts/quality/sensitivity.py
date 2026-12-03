#!/usr/bin/env python
"""sensitivity.py - how much do the relaxation details matter?  For the 8 designs of the APBS-diagnostic selection (work/quality/relax_sens_list.tsv; AF2 human model of the pH input) the
structure was relaxed with three backbone-restraint stiffnesses: k_bb = 1 (weak: a free pose test), 10 (the default used everywhere) and 50 kcal/mol/A^2 (stiff).  This script reads the
relaxation records, runs PROPKA (termini on / off, cached by sha256) on each variant and writes tables/ph_multiconf_relax_sensitivity.tsv: binder displacement, contact retention,
clash count, P (on / off), top positive / negative site.  It does not change any verdict; it only quantifies the protocol sensitivity of P.
usage: sensitivity.py [--roots k1=work/quality/relax_sens_k1 k10=structures_relaxed k50=work/quality/relax_sens_k50]"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/scripts/ph")
import ph_multiconf as pm
import structure_quality as sq

PROJ = pm.PROJ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=[f"k1={PROJ}/work/quality/relax_sens_k1", f"k10={PROJ}/structures_relaxed", f"k50={PROJ}/work/quality/relax_sens_k50"])
    ap.add_argument("--list", default=f"{PROJ}/work/quality/relax_sens_list.tsv")
    ap.add_argument("--out", default=f"{PROJ}/tables/ph_multiconf_relax_sensitivity.tsv")
    ap.add_argument("--nproc", type=int, default=4)
    a = ap.parse_args()
    rows = []
    for ln in open(a.list):
        d, src, sp, path = ln.rstrip("\n").split("\t")[:4]
        orig = dict(design_id=d, source=src, variant="original", k_bb=None, path=path, binder_ca_rmsd_A=0.0, contacts_retained_frac=1.0, pose_status="")
        variants = [orig]
        for kv in a.roots:
            tag, root = kv.split("=", 1)
            js = f"{root}/{d}/{src}_{sp}_relaxed.json"
            if not os.path.exists(js):
                continue
            j = json.load(open(js))
            if j.get("input_sha256") != sq.sha256(path):
                continue
            variants.append(dict(design_id=d, source=src, variant=tag, k_bb=j["minimize"]["k_bb_kcal_A2"], path=os.path.join(PROJ, j["relaxed_structure"]), binder_ca_rmsd_A=j["binder_ca_rmsd_A"],
                                 contacts_retained_frac=j["contacts_retained_frac"], pose_status=j["pose_status"], n_clash_pairs=j["out_n_clash_pairs"], min_cross_dist_A=j["out_min_cross_chain_heavy_dist_A"],
                                 max_backbone_displacement_A=j["minimize"]["max_backbone_displacement_A"]))
        for v in variants:
            sha = sq.sha256(v["path"])
            need = [x for x in ("on", "off") if not os.path.exists(pm.cache_path(sha, x))]
            if need:
                os.makedirs(pm.CACHE, exist_ok=True)
                wd = os.path.join(pm.WORK, "sens", d, v["variant"])
                out = pm.propka_conformer(v["path"], wd, tuple(need), a.nproc)
                for x in need:
                    json.dump(dict(pk=out["pk"][x], shell=out["shell"], resmap=out["resmap"], warnings=out["warnings"], path=v["path"], sha256=sha, variant=x, utc=pm.utc()), open(pm.cache_path(sha, x), "w"))
            res = {}
            for x in ("on", "off"):
                dd = pm.load_cache(sha, x)
                res[x] = pm.summarize_rows(pm.p_table(dd))
            if v["variant"] == "original":
                q = sq.analyze_structure(v["path"])
                v.update(n_clash_pairs=q["n_clash_pairs"], min_cross_dist_A=q["min_cross_chain_heavy_dist_A"])
            rows.append(dict(design_id=d, source=src, variant=v["variant"], k_bb_kcal_A2=v["k_bb"], pose_status=v["pose_status"], binder_ca_rmsd_A=v["binder_ca_rmsd_A"],
                             contacts_retained_frac=v["contacts_retained_frac"], n_clash_pairs=v.get("n_clash_pairs"), min_cross_dist_A=v.get("min_cross_dist_A"),
                             P_on=round(res["on"]["P"], 3), P_off=round(res["off"]["P"], 3), top_pos_on=res["on"]["top_pos_key"], top_pos_ddg_on=round(res["on"]["top_pos_ddg"], 3),
                             top_neg_on=res["on"]["top_neg_key"], top_neg_ddg_on=round(res["on"]["top_neg_ddg"], 3), structure=os.path.relpath(v["path"], PROJ)))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, sep="\t", index=False)
    print(df.drop(columns=["structure"]).to_string())
    if len(df):
        w = df.pivot(index="design_id", columns="variant", values="P_on")
        print("\nP_on by variant:\n", w.to_string())
        rel = [c for c in w.columns if c != "original"]
        if rel:
            print("max |P_on(k) - P_on(k10)| over k1/k50:", {c: float((w[c] - w["k10"]).abs().max()) for c in rel if c != "k10" and "k10" in w})


if __name__ == "__main__":
    main()

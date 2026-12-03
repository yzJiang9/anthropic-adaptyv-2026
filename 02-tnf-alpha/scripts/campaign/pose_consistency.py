#!/usr/bin/env python
"""Cross-model pose consistency (review item 8): binder CA RMSD between AF2 model 1 / AF2 model 2 / Boltz-2 (seed 1) complexes of the SAME sequence and species,
after superposing the TNF target and minimising over the three cyclic relabellings of the trimer (C3 symmetry; scripts/pilot/trimer_metrics.c3_pose_rmsd).
Both AF2 and Boltz files use chains A,B,C (TNF, mature numbering) and Z (binder). The AF2 mode/seed used is fused_template, seed 0.
usage: pose_consistency.py [--ids work/research_set_v1.txt] [--out tables/pose_consistency.tsv]
"""
import argparse, glob, os, sys
import pandas as pd, gemmi
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/pilot")
from trimer_metrics import c3_pose_rmsd


def rd(path):
    st = gemmi.read_structure(path); st.setup_entities(); return st[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ids", default=f"{PROJ}/work/research_set_v1.txt"); ap.add_argument("--out", default=f"{PROJ}/tables/pose_consistency.tsv"); a = ap.parse_args()
    ids = open(a.ids).read().split()
    per = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_af2_*.tsv")) if "agg" not in f and "cal" not in f and "neg1" not in f], ignore_index=True)
    per = per[(per["mode"] == "fused_template") & (per.seed == 0) & per.design_id.isin(ids)].drop_duplicates("prediction", keep="last")
    rows = []
    for d in ids:
        for sp in ("human", "mouse"):
            af = {k: per[(per.design_id == d) & (per.species == sp) & (per.model == f"model_{k}_multimer_v3")] for k in (1, 2)}
            paths = {k: (v.iloc[0].cif if str(v.iloc[0].cif).startswith("/") else f"{PROJ}/{v.iloc[0].cif}") for k, v in af.items() if len(v)}
            bz = [g for g in glob.glob(f"{PROJ}/validation/*/boltz_results_*{d}__{sp}__trimer/predictions/*/*_model_0.cif") if "zseed" not in g]
            rec = dict(design_id=d, species=sp, n_af2_models=len(paths), n_boltz_seed1=len(bz))
            try:
                if 1 in paths and 2 in paths: rec["rmsd_af2_m1_vs_m2_A"] = round(c3_pose_rmsd(rd(paths[1]), rd(paths[2]), ("A", "B", "C"))["best_rmsd"], 2)
                if bz:
                    b = rd(sorted(bz)[0])
                    for k in (1, 2):
                        if k in paths: rec[f"rmsd_af2_m{k}_vs_boltz_A"] = round(c3_pose_rmsd(rd(paths[k]), b, ("A", "B", "C"))["best_rmsd"], 2)
            except Exception as e:
                rec["error"] = str(e)[:80]
            rows.append(rec)
    df = pd.DataFrame(rows); tmp = a.out + ".tmp"; df.to_csv(tmp, sep="\t", index=False); os.replace(tmp, a.out)
    pd.set_option("display.width", 200); print(df.round(2).to_string(index=False))

if __name__ == "__main__":
    main()

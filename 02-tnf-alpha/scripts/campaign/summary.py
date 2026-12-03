#!/usr/bin/env python
"""Print the current evidence table: designs with Boltz-2 results for both species and pH scores (read from tables, never typed by hand).
usage: summary.py [--min-both 0.3] [--top 25]
"""
import argparse, glob
import pandas as pd
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--min-both", type=float, default=0.30); ap.add_argument("--top", type=int, default=25); a = ap.parse_args()
    p = pd.concat([pd.read_csv(f, sep="\t") for f in glob.glob(f"{PROJ}/tables/*_predictions.tsv") if "cal1" not in f and "seed" not in f], ignore_index=True, sort=False).drop_duplicates("prediction")
    w = p.pivot_table(index="design_id", columns="species", values=["ipsae_binder_to_target", "interface_pae_median"], aggfunc="max")
    w.columns = [{"ipsae_binder_to_target": "ipsae", "interface_pae_median": "ipae"}[c[0]] + "_" + c[1][0] for c in w.columns]
    for c in ("ipsae_h", "ipsae_m", "ipae_h", "ipae_m"):
        if c not in w: w[c] = float("nan")
    ph = pd.concat([pd.read_csv(f, sep="\t") for f in glob.glob(f"{PROJ}/tables/ph_score_*.tsv")], ignore_index=True).drop_duplicates("id").set_index("id") if glob.glob(f"{PROJ}/tables/ph_score_*.tsv") else pd.DataFrame()
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t").set_index("design_id")
    w["phA"] = ph["ddg_A_kcal"].reindex(w.index) if len(ph) else float("nan"); w["phP"] = ph["ddg_P_propka_kcal"].reindex(w.index) if len(ph) else float("nan")
    w["nHis"] = ph["n_binder_his"].reindex(w.index) if len(ph) else float("nan")
    w["gen"] = reg.generator.reindex(w.index).str.slice(0, 8); w["parent"] = reg.parent_id.reindex(w.index).str.slice(4, 10)
    w["bottleneck"] = w[["ipsae_h", "ipsae_m"]].min(axis=1, skipna=False)
    n = len(w); both = w[w.bottleneck.notna()]
    print(f"{n} designs with predictions; both species measured: {len(both)}; both >= {a.min_both}: {(both.bottleneck >= a.min_both).sum()}; human >= {a.min_both}: {(w.ipsae_h >= a.min_both).sum()}; mouse >= {a.min_both}: {(w.ipsae_m >= a.min_both).sum()}")
    pd.set_option("display.width", 220)
    print(both.sort_values("bottleneck", ascending=False).head(a.top).round(2).to_string())

if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Input table for scripts/novelty/run_novelty.sh: design_id, sequence, complex_cif, binder_chain.
complex_cif = the best AF2 human complex (higher ipSAE of model 1/2, fused_template, seed 0) of each design (binder chain Z), as for novelty/research_set_v1_in.
usage: make_novelty_input.py --ids FILE_WITH_IDS --out designs.tsv
"""
import argparse, glob, os
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    ids = open(a.ids).read().split()
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    per = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_af2_*.tsv")) if "agg" not in f and "cal" not in f and "neg1" not in f], ignore_index=True)
    per = per[(per["mode"] == "fused_template") & (per.seed == 0) & (per.species == "human") & per.design_id.isin(ids)].drop_duplicates("prediction", keep="last")
    best = per.sort_values("ipsae_binder_to_target", ascending=False).drop_duplicates("design_id").set_index("design_id")
    rows = []
    for d in ids:
        c = best.cif.get(d, "")
        c = c if (not c or str(c).startswith("/")) else f"{PROJ}/{c}"
        rows.append(dict(design_id=d, sequence=reg.at[d, "sequence"], complex_cif=c, binder_chain="Z"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, sep="\t", index=False)
    print(f"{len(rows)} rows -> {a.out}; without structure: {sum(1 for r in rows if not r['complex_cif'])}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Structure-novelty TRIAGE input: a stratified random sample of BoltzGen designs (refold complex, binder chain A) per generation spec, plus calibration designs
whose strict novelty level is already known from the full (exhaustive) screen (binder chain Z in the AF2 complex).
usage: make_triage_input.py --per-spec 15 --out novelty/triage1/in.tsv [--seed 7]
Writes the input table for scripts/shortlist/run_novelty_shortlist.sh (design_id, sequence, complex_cif, binder_chain) and <out>.meta.tsv (spec, group, known level).
"""
import argparse, glob, os, re
import numpy as np, pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--per-spec", type=int, default=15); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-cal", type=int, default=12); a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    d = pd.read_csv(f"{PROJ}/tables/wave2_designs.tsv", sep="\t", low_memory=False)
    d["spec"] = d.spec_name.str.replace(r"_r\d+$", "", regex=True)
    d = d[d.complex_cif.map(lambda p: isinstance(p, str) and os.path.exists(p))]
    d = d[d.pass_filters.astype(str).str.lower().isin(["true", "1"])]
    rows, meta = [], []
    for spec, g in d.groupby("spec"):
        take = g.sample(min(a.per_spec, len(g)), random_state=int(rng.integers(1e9)))
        for _, r in take.iterrows():
            rows.append(dict(design_id=r.design_id, sequence=r.sequence, complex_cif=r.complex_cif, binder_chain="A"))
            meta.append(dict(design_id=r.design_id, group=spec, known_level=""))
    # calibration: designs with a known level in the full screen (AF2 complex, chain Z)
    lg = pd.read_csv(f"{PROJ}/tables/final_selection_log.tsv", sep="\t", index_col=0)
    lv = lg.novelty_level_blog.dropna()
    cal = list(lv[lv >= 3].index) + list(lv[lv < 3].sample(min(a.n_cal, int((lv < 3).sum())), random_state=1).index)
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    per = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_af2_*.tsv")) if "agg" not in f and "cal" not in f and "neg1" not in f], ignore_index=True)
    per = per[(per["mode"] == "fused_template") & (per.seed == 0) & (per.species == "human") & per.design_id.isin(cal)].drop_duplicates("prediction", keep="last")
    best = per.sort_values("ipsae_binder_to_target", ascending=False).drop_duplicates("design_id").set_index("design_id")
    for x in cal:
        c = best.cif.get(x, "")
        if not c: continue
        c = c if str(c).startswith("/") else f"{PROJ}/{c}"
        rows.append(dict(design_id=x, sequence=reg.at[x, "sequence"], complex_cif=c, binder_chain="Z")); meta.append(dict(design_id=x, group="calibration", known_level=int(lv[x])))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).drop_duplicates("design_id").to_csv(a.out, sep="\t", index=False)
    pd.DataFrame(meta).drop_duplicates("design_id").to_csv(a.out.replace(".tsv", ".meta.tsv"), sep="\t", index=False)
    m = pd.DataFrame(meta); print(len(rows), "rows;", m.group.value_counts().to_dict())


if __name__ == "__main__":
    main()

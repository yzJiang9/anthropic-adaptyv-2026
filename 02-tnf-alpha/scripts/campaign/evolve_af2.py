#!/usr/bin/env python
"""AF2-first oracle loop, step 1: choose PARENTS from AF2-multimer (+ Boltz-2) evidence and write the MPNN complexes table.

usage: evolve_af2.py --round A1 [--min-af2 0.40] [--max-ipae 9] [--top 24] [--max-per-root 4]
Reason (reports/design_framework.md, STATUS.md): on the 8 public TNF sequences AF2-multimer (fused_template) separated binders from non-binders better than
Boltz-2 (AF2 ipSAE max: binders 0.73-0.82, non-binders 0.00/0.01/0.45/0.79; Boltz-2: binders 0.00/0.55/0.72/0.86, non-binders 0.00/0.02/0.51/0.55), and it is not the model
family used for generation. n = 8, so this is a tie-breaker in the choice of oracle, NOT a calibrated threshold.
A parent is supported in species s if AF2 ipSAE_max(s) >= --min-af2 and mean interface PAE(s) <= --max-ipae. Parent score = mean AF2 ipSAE_max over the species measured (half if only one species was measured). The backbone for ProteinMPNN is the AF2 model (higher ipSAE of the two) of the supported species.
Writes work/evo<round>/complexes.tsv and tables/evo<round>_parents.tsv.
"""
import argparse, glob, os, sys
import pandas as pd
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/campaign")
import af2_summary as s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round", required=True); ap.add_argument("--min-af2", type=float, default=0.40); ap.add_argument("--max-ipae", type=float, default=9.0)
    ap.add_argument("--top", type=int, default=24); ap.add_argument("--max-per-root", type=int, default=4); ap.add_argument("--backbone", choices=["both", "weaker"], default="both"); ap.add_argument("--ids", nargs="*", help="restrict the parent pool to these design ids (file path with one id per line also accepted)")
    a = ap.parse_args()
    t = s.load()
    # independent review 2026-10-08 (section 6): parents must not be chosen on the BEST of two AF2 models. The columns af2_h_max / af2_m_max / boltz_* used below are replaced by
    # the WORST AF2 model (min) and the MEDIAN over Boltz-2 runs/seeds from tables/unified_candidates.tsv (scripts/campaign/evidence_table.py).
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    t = t.loc[t.index.isin(u.index)].copy()
    for lab in ("h", "m"):
        t[f"af2_{lab}_max"] = u[f"af2_{lab}_ipsae_min"].reindex(t.index); t[f"af2_{lab}_ipae"] = u[f"af2_{lab}_ipae_mean"].reindex(t.index)
        t[f"boltz_{lab}"] = u[f"boltz_{lab}_ipsae_median"].reindex(t.index)
    if a.ids:
        ids = open(a.ids[0]).read().split() if len(a.ids) == 1 and os.path.exists(a.ids[0]) else a.ids
        t = t.loc[t.index.isin(ids)]
    per = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_af2_*.tsv")) if "agg" not in f and "cal" not in f and "neg1" not in f], ignore_index=True)
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t").set_index("design_id")
    rows = []
    for did, r in t.iterrows():
        sup = {sp: (r[f"af2_{sp[0]}_max"] >= a.min_af2) and (r[f"af2_{sp[0]}_ipae"] <= a.max_ipae) for sp in ("human", "mouse")}
        if not any(sup.values()): continue
        hv = r.af2_h_max if r.af2_h_max == r.af2_h_max else None; mv = r.af2_m_max if r.af2_m_max == r.af2_m_max else None
        # parent score = mean AF2 ipSAE over the species measured (a parent that is strong on one species is still a useful starting point for the loop;
        # the cross-species bottleneck is applied to the OFFSPRING and in the final selection); a single measured species counts half
        score = (hv + mv) / 2 if (hv is not None and mv is not None) else 0.5 * (hv if hv is not None else mv)
        rows.append(dict(design_id=did, support="+".join(k for k, v in sup.items() if v), score=score, af2_h=r.af2_h_max, af2_m=r.af2_m_max, af2_h_ipae=r.af2_h_ipae, af2_m_ipae=r.af2_m_ipae, boltz_h=r.boltz_h, boltz_m=r.boltz_m))
    par = pd.DataFrame(rows)
    if not len(par): print("no AF2-supported parents yet"); return
    def root(d):
        seen = set()
        while d in reg.index and isinstance(reg.loc[d, "parent_id"], str) and reg.loc[d, "parent_id"] and d not in seen:
            seen.add(d); d = reg.loc[d, "parent_id"]
        return d
    par["root_id"] = par.design_id.map(root); par["sequence"] = par.design_id.map(reg.sequence)
    par = par.sort_values("score", ascending=False).groupby("root_id", sort=False).head(a.max_per_root).head(a.top)
    cx = []
    for r in par.itertuples():
        labs = r.support.split("+")
        if a.backbone == "weaker" and len(labs) == 2: labs = ["human" if r.af2_h <= r.af2_m else "mouse"]
        for lab in labs:
            g = per[(per.design_id == r.design_id) & (per.species == lab)].sort_values("ipsae_binder_to_target", ascending=False)
            if len(g):
                cif = f"{PROJ}/{g.iloc[0].cif}" if not str(g.iloc[0].cif).startswith("/") else g.iloc[0].cif
                cx.append(dict(tag=f"{r.design_id}_{lab[0]}", complex_cif=cif, binder_chain="Z", target_chains="A,B,C", parent_id=r.design_id, target_species=lab))
    os.makedirs(f"{PROJ}/work/evo{a.round}", exist_ok=True)
    pd.DataFrame(cx).to_csv(f"{PROJ}/work/evo{a.round}/complexes.tsv", sep="\t", index=False)
    par.to_csv(f"{PROJ}/tables/evo{a.round}_parents.tsv", sep="\t", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(par)} AF2-supported parents ({par.support.value_counts().to_dict()}), {len(cx)} complexes -> work/evo{a.round}/complexes.tsv")
    print(par[["design_id", "support", "score", "af2_h", "af2_m", "af2_h_ipae", "af2_m_ipae", "boltz_h", "boltz_m", "root_id"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

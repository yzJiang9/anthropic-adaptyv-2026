#!/usr/bin/env python
"""Oracle-guided cross-species optimisation, step 1: choose PARENTS and write the MPNN complexes table.

usage: evolve_round.py --round 1 [--min-ipsae 0.30] [--max-ipae 10] [--top 24] [--tags w2v1 val1 ...]
Parents = designs whose Boltz-2 trimer prediction in AT LEAST ONE species has ipSAE >= --min-ipsae and median interface PAE <= --max-ipae
(thresholds are project choices, NOT calibrated: the public-binder check in tables/cal1_predictions.tsv shows ipSAE alone does not separate binders from
non-binders). For every parent the supported species' Boltz-2 complex is the backbone for ProteinMPNN redesign (binder chain Z, target chains A,B,C).
Writes work/evo<round>/complexes.tsv and tables/evo<round>_parents.tsv (with human/mouse support side by side).
"""
import argparse, glob, os, re
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def cif_for(pred):
    g = glob.glob(f"{PROJ}/validation/*/boltz_results_{pred}/predictions/{pred}/{pred}_model_0.cif")
    return g[0] if g else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--min-ipsae", type=float, default=0.30); ap.add_argument("--max-ipae", type=float, default=10.0); ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--tags", nargs="*", default=None); ap.add_argument("--backbone", choices=["both", "weaker"], default="both", help="weaker: one complex per parent, from the species with the lower ipSAE (if both supported)"); ap.add_argument("--max-per-root", type=int, default=4, help="max parents from one lineage (root = first ancestor without parent_id in the registry) to keep diversity")
    a = ap.parse_args()
    files = [f"{PROJ}/tables/{t}_predictions.tsv" for t in a.tags] if a.tags else sorted(glob.glob(f"{PROJ}/tables/*_predictions.tsv"))
    p = pd.concat([pd.read_csv(f, sep="\t") for f in files if "cal1" not in f and "seed" not in f], ignore_index=True, sort=False)
    p = p[p.ipsae_binder_to_target.notna() & p.interface_pae_median.notna()].drop_duplicates("prediction")
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t").set_index("design_id")
    rows = []
    for did, g in p.groupby("design_id"):
        h = g[g.species == "human"].sort_values("ipsae_binder_to_target", ascending=False).head(1)
        m = g[g.species == "mouse"].sort_values("ipsae_binder_to_target", ascending=False).head(1)
        rec = dict(design_id=did, sequence=reg.loc[did, "sequence"] if did in reg.index else None)
        for lab, x in (("human", h), ("mouse", m)):
            if len(x):
                x = x.iloc[0]; rec[f"ipsae_{lab}"] = x.ipsae_binder_to_target; rec[f"ipae_{lab}"] = x.interface_pae_median; rec[f"pred_{lab}"] = x.prediction
        rows.append(rec)
    d = pd.DataFrame(rows)
    for lab in ("human", "mouse"):
        d[f"ok_{lab}"] = (d.get(f"ipsae_{lab}", pd.Series(dtype=float)) >= a.min_ipsae) & (d.get(f"ipae_{lab}", pd.Series(dtype=float)) <= a.max_ipae)
    d["support_species"] = d.apply(lambda r: "+".join(s for s in ("human", "mouse") if r[f"ok_{s}"]), axis=1)
    par = d[d.support_species != ""].copy()
    both = par.ipsae_human.notna() & par.ipsae_mouse.notna()
    # rank: cross-species bottleneck min(human, mouse) when both were measured; a one-species result counts 0.7x its value (the other species is unknown)
    par["best_ipsae"] = [min(h, m) if b else 0.7 * max(h if h == h else 0, m if m == m else 0) for h, m, b in zip(par.ipsae_human, par.ipsae_mouse, both)]
    def root(did):
        seen = set()
        while did in reg.index and isinstance(reg.loc[did, "parent_id"], str) and reg.loc[did, "parent_id"] and did not in seen:
            seen.add(did); did = reg.loc[did, "parent_id"]
        return did
    par["root_id"] = par.design_id.map(root)
    par = par.sort_values("best_ipsae", ascending=False)
    par = par.groupby("root_id", sort=False).head(a.max_per_root).head(a.top)
    os.makedirs(f"{PROJ}/work/evo{a.round}", exist_ok=True)
    cx = []
    for r in par.itertuples():
        labs = r.support_species.split("+")
        if a.backbone == "weaker" and len(labs) == 2:
            labs = ["human" if r.ipsae_human <= r.ipsae_mouse else "mouse"]
        for lab in labs:
            cif = cif_for(getattr(r, f"pred_{lab}"))
            if cif:
                cx.append(dict(tag=f"{r.design_id}_{lab[0]}", complex_cif=cif, binder_chain="Z", target_chains="A,B,C", parent_id=r.design_id, target_species=lab))
    pd.DataFrame(cx).to_csv(f"{PROJ}/work/evo{a.round}/complexes.tsv", sep="\t", index=False)
    par.to_csv(f"{PROJ}/tables/evo{a.round}_parents.tsv", sep="\t", index=False)
    print(f"{len(d)} designs with predictions; {len(par)} parents (species support: {par.support_species.value_counts().to_dict()}); {len(cx)} complexes -> work/evo{a.round}/complexes.tsv")
    print(par[["design_id", "support_species", "ipsae_human", "ipae_human", "ipsae_mouse", "ipae_mouse"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

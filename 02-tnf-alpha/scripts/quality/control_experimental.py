#!/usr/bin/env python
"""control_experimental.py - negative control of the quality gate: the same clash rule (structure_quality.py) on EXPERIMENTAL protein-protein complexes (the 17 RCSB structures
of references/ph_controls, binder / target chains from controls_manifest.tsv), so that the gate is not read as "everything fails by construction".  Polymer standard residues only
(waters, ligands, ions ignored), first alt-loc.  Writes tables/structure_quality_controls.tsv.  Experimental structures are not hydrogen-complete and have numbering gaps; only the
binder-target columns are meaningful here (peptide-break columns are not: real gaps are counted as breaks)."""
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import structure_quality as sq

PROJ = sq.PROJ


def main(out=f"{PROJ}/tables/structure_quality_controls.tsv"):
    man = pd.read_csv(f"{PROJ}/references/ph_controls/controls_manifest.tsv", sep="\t")
    rows = []
    for r in man.itertuples():
        path = f"{PROJ}/references/ph_controls/raw/{r.pdb_id}.cif"
        if not os.path.exists(path):
            continue
        b, t = tuple(r.binder_chains.split(",")), tuple(r.target_chains.split(","))
        q = sq.analyze_structure(path, b, t, tail_max=0)
        A = sq.load_atoms(path)
        isb, ist = np.isin(A["chain"], b), np.isin(A["chain"], t)
        n_if = int(sum(len(x) for x in cKDTree(A["xyz"][isb]).query_ball_tree(cKDTree(A["xyz"][ist]), 4.5)))
        rows.append(dict(control_id=r.control_id, pdb_id=r.pdb_id, cls=r._2 if hasattr(r, "_2") else "", binder_chains=r.binder_chains, target_chains=r.target_chains,
                         n_binder_atoms=int(isb.sum()), n_target_atoms=int(ist.sum()), n_interface_atom_pairs_le_4p5A=n_if,
                         min_cross_chain_heavy_dist_A=q["min_cross_chain_heavy_dist_A"], min_pair=q["min_pair"], n_cross_lt2A=q["n_cross_lt2A"], n_cross_lt1p5A=q["n_cross_lt1p5A"],
                         n_clash_pairs=q["n_clash_pairs"], worst_overlap_A=q["worst_overlap_A"], worst_pair=q["worst_pair"],
                         clash_pairs_per_1000_interface_pairs=round(1000.0 * q["n_clash_pairs"] / max(1, n_if), 2), n_missing_heavy_atoms=q["n_missing_heavy_atoms"],
                         structure=os.path.relpath(path, PROJ), structure_sha256=q["structure_sha256"]))
    df = pd.DataFrame(rows)
    df.to_csv(out, sep="\t", index=False)
    print(df[["control_id", "n_interface_atom_pairs_le_4p5A", "min_cross_chain_heavy_dist_A", "n_cross_lt2A", "n_clash_pairs", "worst_overlap_A", "clash_pairs_per_1000_interface_pairs"]].to_string())
    print(f"{len(df)} experimental complexes -> {out}; with n_clash_pairs == 0: {(df.n_clash_pairs == 0).sum()}; with min dist < 2.0 A: {(df.min_cross_chain_heavy_dist_A < 2.0).sum()}")


if __name__ == "__main__":
    main()

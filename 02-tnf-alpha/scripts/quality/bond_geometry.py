#!/usr/bin/env python
"""bond_geometry.py - covalent backbone geometry before / after the restrained relaxation: RMS deviation of the peptide bond C(i)-N(i+1) from 1.329 A and of N-CA / CA-C / C=O from
1.458 / 1.525 / 1.231 A (Engh & Huber-type ideal values), over all chains and over residue pairs whose C-N distance is <= 1.8 A (breaks are excluded so that Boltz-2 breaks do not dominate).
One row per relaxation record -> tables/structure_quality_bond_geometry.tsv."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import gemmi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import structure_index as si

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
IDEAL = {("N", "CA"): 1.458, ("CA", "C"): 1.525, ("C", "O"): 1.231}


def stats(path):
    m = gemmi.read_structure(path)[0]
    dev, cn = [], []
    for ch in m:
        rs = [r for r in ch if r.find_atom("CA", "*") is not None]
        for i, r in enumerate(rs):
            at = {a.name: a for a in r}
            for (a, b), d0 in IDEAL.items():
                if a in at and b in at:
                    dev.append(at[a].pos.dist(at[b].pos) - d0)
            if i + 1 < len(rs):
                n2 = rs[i + 1].find_atom("N", "*")
                if "C" in at and n2 is not None:
                    d = at["C"].pos.dist(n2.pos)
                    if d <= 1.8:
                        cn.append(d - 1.329)
    return float(np.sqrt(np.mean(np.square(dev)))), float(np.sqrt(np.mean(np.square(cn)))), float(np.max(np.abs(cn)))


def main():
    rows = []
    ids_set = set(si.research_ids())
    for js in sorted(glob.glob(f"{PROJ}/structures_relaxed/*/*_relaxed.json")):
        j = json.load(open(js))
        if j.get("status") != "ok" or j["design_id"] not in ids_set:
            continue
        a, b = stats(os.path.join(PROJ, j["input_structure"])), stats(os.path.join(PROJ, j["relaxed_structure"]))
        rows.append(dict(design_id=j["design_id"], source=j["source"], species=j["species"], in_NCA_CAC_CO_rmsd_A=round(a[0], 4), in_CN_rmsd_A=round(a[1], 4), in_CN_maxdev_A=round(a[2], 4),
                         out_NCA_CAC_CO_rmsd_A=round(b[0], 4), out_CN_rmsd_A=round(b[1], 4), out_CN_maxdev_A=round(b[2], 4)))
    df = pd.DataFrame(rows)
    df.to_csv(f"{PROJ}/tables/structure_quality_bond_geometry.tsv", sep="\t", index=False)
    print(df.groupby(["source", "species"]).agg(n=("design_id", "size"), in_CN_rmsd=("in_CN_rmsd_A", "median"), out_CN_rmsd=("out_CN_rmsd_A", "median"),
                                                in_CN_max=("in_CN_maxdev_A", "max"), out_CN_max=("out_CN_maxdev_A", "max"),
                                                in_bb=("in_NCA_CAC_CO_rmsd_A", "median"), out_bb=("out_NCA_CAC_CO_rmsd_A", "median")).to_string())


if __name__ == "__main__":
    main()

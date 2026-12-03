#!/usr/bin/env python
"""lost_contacts.py - for every relaxed structure: which input binder-TNF residue pairs (min heavy-atom distance <= 4.5 A) are no longer in contact after the relaxation, and were they
clash-like in the input (min distance < 3.0 A)?  Explains the contacts_retained_frac values (descriptive; the pose rule itself is unchanged).  -> tables/structure_quality_relax_lost_contacts.tsv"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import structure_quality as sq
import structure_index as si

PROJ = sq.PROJ


def pair_dist(path, binder="Z", targets=("A", "B", "C")):
    A = sq.load_atoms(path)
    bi, ti = np.where(A["chain"] == binder)[0], np.where(np.isin(A["chain"], targets))[0]
    tb, tt = cKDTree(A["xyz"][bi]), cKDTree(A["xyz"][ti])
    out = {}
    for k, nb in enumerate(tb.query_ball_tree(tt, 8.0)):
        for j in nb:
            key = (int(A["resnum"][bi[k]]), A["chain"][ti[j]], int(A["resnum"][ti[j]]))
            d = float(np.linalg.norm(A["xyz"][bi[k]] - A["xyz"][ti[j]]))
            if d < out.get(key, 99.0):
                out[key] = d
    return out


def main():
    rows = []
    ids_set = set(si.research_ids())
    for js in sorted(glob.glob(f"{PROJ}/structures_relaxed/*/*_relaxed.json")):
        j = json.load(open(js))
        if j.get("status") != "ok" or j["design_id"] not in ids_set:
            continue
        din = pair_dist(os.path.join(PROJ, j["input_structure"]))
        dout = pair_dist(os.path.join(PROJ, j["relaxed_structure"]))
        c_in = {k for k, d in din.items() if d <= 4.5}
        lost = [k for k in c_in if dout.get(k, 99.0) > 4.5]
        lost_clash = [k for k in lost if din[k] < 3.0]
        rows.append(dict(design_id=j["design_id"], source=j["source"], species=j["species"], pose_status=j["pose_status"], n_contacts_input=len(c_in), n_lost=len(lost),
                         n_lost_clashlike_input_lt3A=len(lost_clash), lost_median_input_dist_A=round(float(np.median([din[k] for k in lost])), 2) if lost else float("nan"),
                         lost_median_relaxed_dist_A=round(float(np.median([dout.get(k, 8.0) for k in lost])), 2) if lost else float("nan"),
                         n_input_pairs_lt3A=int(sum(1 for d in din.values() if d < 3.0)), contacts_retained_frac=j["contacts_retained_frac"]))
    df = pd.DataFrame(rows)
    df.to_csv(f"{PROJ}/tables/structure_quality_relax_lost_contacts.tsv", sep="\t", index=False)
    print(df.groupby(["source", "species"]).agg(n=("design_id", "size"), lost_med=("n_lost", "median"), lost_max=("n_lost", "max"), clashlike_lost_frac=("n_lost_clashlike_input_lt3A", lambda x: float(x.sum())),
                                                lost_total=("n_lost", "sum")).to_string())
    print("overall: lost pairs", int(df.n_lost.sum()), " of which clash-like (<3 A in the input):", int(df.n_lost_clashlike_input_lt3A.sum()))
    print(df[df.pose_status != "pose_kept"].to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""relax_replicate_noise.py - reproducibility of the relaxation + PROPKA chain.  The AF2 'seed-1 replicate' is byte-identical to the seed-0 prediction for most designs, and both files were
relaxed independently (hydrogen placement and the GPU minimiser are not bit-reproducible).  For every pair af2_m{k} / af2_s1_m{k} with identical input sha256 this script compares the two
relaxed structures (heavy-atom RMSD, binder CA RMSD after the TNF fit is already in the records) and the PROPKA result (P with termini on / off, top sites).  -> tables/ph_multiconf_relax_replicate_noise.tsv"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/scripts/ph")
import ph_multiconf as pm
import structure_quality as sq

PROJ = pm.PROJ


def P_of(path, nproc=4):
    sha = sq.sha256(path)
    need = [v for v in ("on", "off") if not os.path.exists(pm.cache_path(sha, v))]
    if need:
        wd = os.path.join(pm.WORK, "noise", sha[:12])
        out = pm.propka_conformer(path, wd, tuple(need), nproc)
        for v in need:
            json.dump(dict(pk=out["pk"][v], shell=out["shell"], resmap=out["resmap"], warnings=out["warnings"], path=path, sha256=sha, variant=v, utc=pm.utc()), open(pm.cache_path(sha, v), "w"))
    return {v: pm.summarize_rows(pm.p_table(pm.load_cache(sha, v))) for v in ("on", "off")}


def main():
    rows = []
    base = f"{PROJ}/structures_relaxed"
    ids_set = set(pm.si.research_ids())
    for d in sorted(os.listdir(base)):
        if d not in ids_set:
            continue
        for k in (1, 2):
            a, b = f"{base}/{d}/af2_m{k}_human_relaxed.json", f"{base}/{d}/af2_s1_m{k}_human_relaxed.json"
            if not (os.path.exists(a) and os.path.exists(b)):
                continue
            ja, jb = json.load(open(a)), json.load(open(b))
            if ja["input_sha256"] != jb["input_sha256"]:
                continue                                           # the replicate differs from seed 0: not a pure relaxation replicate
            pa, pb = os.path.join(PROJ, ja["relaxed_structure"]), os.path.join(PROJ, jb["relaxed_structure"])
            A, B = sq.load_atoms(pa), sq.load_atoms(pb)
            rmsd = float(np.sqrt(((A["xyz"] - B["xyz"]) ** 2).sum(1).mean())) if A["xyz"].shape == B["xyz"].shape else float("nan")
            ra, rb = P_of(pa), P_of(pb)
            rows.append(dict(design_id=d, model=k, heavy_atom_rmsd_between_relaxations_A=round(rmsd, 3), P_on_a=round(ra["on"]["P"], 3), P_on_b=round(rb["on"]["P"], 3),
                             dP_on=round(rb["on"]["P"] - ra["on"]["P"], 3), P_off_a=round(ra["off"]["P"], 3), P_off_b=round(rb["off"]["P"], 3), dP_off=round(rb["off"]["P"] - ra["off"]["P"], 3),
                             top_on_a=ra["on"]["top_pos_key"], top_on_b=rb["on"]["top_pos_key"], class_changes=bool(pm.cls(ra["on"]["P"]) != pm.cls(rb["on"]["P"]))))
    df = pd.DataFrame(rows)
    df.to_csv(f"{PROJ}/tables/ph_multiconf_relax_replicate_noise.tsv", sep="\t", index=False)
    print(df.to_string())
    print(f"n={len(df)} pairs; |dP_on| median {df.dP_on.abs().median():.3f}, 95th pct {df.dP_on.abs().quantile(.95):.3f}, max {df.dP_on.abs().max():.3f}; heavy-atom RMSD median {df.heavy_atom_rmsd_between_relaxations_A.median():.3f} A;"
          f" class changes {int(df.class_changes.sum())}; top site differs {int((df.top_on_a != df.top_on_b).sum())}")


if __name__ == "__main__":
    main()

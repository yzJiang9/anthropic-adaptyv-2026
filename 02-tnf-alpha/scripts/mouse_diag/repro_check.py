#!/usr/bin/env python
"""Track 'mouse': does the factor pipeline reproduce the campaign baseline?  Compares B0_s1 (this track, seed 1) with the campaign cal2 run (job 12193268/12193269, seed 1)
for the 28 predictions (14 designs x 2 species) and, as the noise floor, the seed-to-seed spread of B0_s1 / B0_s2 / B0_s3.
Writes tables/mouse_diag_repro_b0.tsv (per prediction) and prints a summary.   usage: repro_check.py
"""
import os
import sys

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def main():
    r = pd.read_csv(f"{PROJ}/tables/mouse_diag_runs.tsv", sep="\t")
    keep = ["design_id", "species", "ipsae_binder_to_target", "interface_pae_median", "iptm"]
    protos = [p for p in ("B0_cal2_orig", "B0_s1", "B0_s2", "B0_s3") if p in set(r.protocol)]
    wide = None
    for p in protos:
        d = r[r.protocol == p][keep].rename(columns={c: f"{c}__{p}" for c in keep[2:]})
        wide = d if wide is None else wide.merge(d, on=["design_id", "species"], how="outer")
    S = pd.read_csv(f"{PROJ}/tables/mouse_diag_set.tsv", sep="\t")[["design_id", "role"]]
    wide = wide.merge(S, on="design_id")
    tmp = f"{PROJ}/tables/mouse_diag_repro_b0.tsv.tmp{os.getpid()}"
    wide.to_csv(tmp, sep="\t", index=False, float_format="%.4f")
    os.replace(tmp, f"{PROJ}/tables/mouse_diag_repro_b0.tsv")
    if "B0_s1" in protos:
        d = (wide["ipsae_binder_to_target__B0_s1"] - wide["ipsae_binder_to_target__B0_cal2_orig"]).abs()
        print(f"B0_s1 vs campaign cal2 (same seed 1): n={d.notna().sum()}, max |d ipSAE| = {d.max():.4f}, median = {d.median():.4f}, identical to 1e-4: {(d < 1e-4).sum()}")
    sd = [p for p in ("B0_s1", "B0_s2", "B0_s3") if p in protos]
    if len(sd) >= 2:
        cols = [f"ipsae_binder_to_target__{p}" for p in sd]
        for sp in ("mouse", "human"):
            w = wide[wide.species == sp]
            rng = (w[cols].max(axis=1) - w[cols].min(axis=1))
            print(f"seed spread of ipSAE ({','.join(sd)}), {sp}: median range {rng.median():.3f}, max range {rng.max():.3f}; designs with a PASS/FAIL flip across seeds: "
                  f"{int(((w[cols] >= 0.5).any(axis=1) & ~(w[cols] >= 0.5).all(axis=1)).sum())} of {len(w)}")


if __name__ == "__main__":
    sys.exit(main())

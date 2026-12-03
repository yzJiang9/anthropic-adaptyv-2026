#!/usr/bin/env python
"""Parse a Boltz-2 validation directory (validation/<tag>) into tables/<tag>_predictions.tsv (+ species pose table).

usage: refresh_predictions.py --tag w2v1 [--tag mpnn1 ...]
The design table handed to parse_boltz.py is the union of every known design source (wave tiers tables, pilot tiers, MPNN variants, calibration):
designs with a spec sidecar get hotspot/pose metrics, others only the generic interface metrics. Safe to re-run while jobs are still writing
(incomplete predictions are skipped by parse_boltz).
"""
import argparse, glob, os, subprocess, sys
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"


def design_table():
    frames = []
    for f in sorted(glob.glob(f"{PROJ}/tables/wave*_tiers.tsv")) + [f"{PROJ}/tables/pilot1_tiers.tsv"]:
        if os.path.exists(f): frames.append(pd.read_csv(f, sep="\t"))
    for f in sorted(glob.glob(f"{PROJ}/tables/mpnn*_variants.tsv")) + sorted(glob.glob(f"{PROJ}/tables/evo*_variants.tsv")) + sorted(glob.glob(f"{PROJ}/tables/panel*_variants.tsv")) + sorted(glob.glob(f"{PROJ}/tables/h73panel*_variants.tsv")) + [f"{PROJ}/tables/cal1_designs.tsv", f"{PROJ}/tables/cal2_designs.tsv"]:
        if os.path.exists(f): frames.append(pd.read_csv(f, sep="\t"))
    d = pd.concat(frames, ignore_index=True, sort=False).drop_duplicates("design_id")
    out = f"{PROJ}/tables/all_designs_for_parse.tsv"
    d.to_csv(out, sep="\t", index=False)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", action="append", required=True); a = ap.parse_args()
    dt = design_table()
    for tag in a.tag:
        subprocess.check_call([PY, f"{PROJ}/scripts/pilot/parse_boltz.py", "--val", f"{PROJ}/validation/{tag}", "--designs", dt,
                               "--specs", f"{PROJ}/configs/specs/wave2,{PROJ}/configs/specs/wave3,{PROJ}/configs/specs/pilot", "--out", f"{PROJ}/tables/{tag}_predictions.tsv"])
        subprocess.check_call([PY, f"{PROJ}/scripts/pilot/compare_species.py", "--val", f"{PROJ}/validation/{tag}", "--out", f"{PROJ}/tables/{tag}_species_pose.tsv"])


if __name__ == "__main__":
    main()

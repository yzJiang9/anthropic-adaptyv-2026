#!/usr/bin/env python
"""Collect every finished BoltzGen run of a wave (designs_raw/<wave>_<spec>_r<rep>) into ONE table with sequence-hash design ids.

usage: collect_wave.py --wave wave2 [--out tables/wave2_designs.tsv] [--only TAGSUBSTR]
Per run: scripts/pilot/collect_boltzgen.py (refolded-complex geometry, chain-map verification, flags, registry) -> tables/<wave>/<tag>_designs.tsv
(skipped when the per-run table is newer than the run's all_designs_metrics.csv). Added columns: run_tag, design_species (species of the TARGET the
design was generated against), spec_name. Runs without final_ranked_designs/all_designs_metrics.csv (unfinished/failed) are listed and skipped.
"""
import argparse, json, os, re, subprocess, sys
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--wave", required=True); ap.add_argument("--out"); ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = a.out or f"{PROJ}/tables/{a.wave}_designs.tsv"
    os.makedirs(f"{PROJ}/tables/{a.wave}", exist_ok=True)
    frames, skipped = [], []
    for run in sorted(d for d in os.listdir(f"{PROJ}/designs_raw") if d.startswith(a.wave + "_") and a.only in d):
        m = re.match(rf"{a.wave}_(.+)_r(\d+)$", run)
        if not m: continue
        spec, rep = m.groups()
        metrics = f"{PROJ}/designs_raw/{run}/final_ranked_designs/all_designs_metrics.csv"
        refold = f"{PROJ}/designs_raw/{run}/intermediate_designs_inverse_folded/refold_cif"
        sidecar = f"{PROJ}/configs/specs/{a.wave}/{spec}.json"
        if not (os.path.exists(metrics) and os.path.isdir(refold) and os.path.exists(sidecar)):
            skipped.append(run); continue
        side = json.load(open(sidecar))
        tab = f"{PROJ}/tables/{a.wave}/{run}_designs.tsv"
        if not (os.path.exists(tab) and os.path.getmtime(tab) > os.path.getmtime(metrics)):
            subprocess.check_call([PY, f"{PROJ}/scripts/pilot/collect_boltzgen.py", "--run", f"{PROJ}/designs_raw/{run}", "--specs", f"{PROJ}/configs/specs/{a.wave}",
                                   "--target", side["target"], "--out", tab, "--register"], stdout=subprocess.DEVNULL)
        d = pd.read_csv(tab, sep="\t")
        d["run_tag"] = run; d["design_species"] = side.get("species", "human"); d["spec_name"] = spec
        frames.append(d)
    if frames:
        df = pd.concat(frames, ignore_index=True)
        dup = df.duplicated("sequence", keep="first")
        df = df[~dup]                                            # identical sequences from different runs: keep the first (registry id is the sequence hash anyway)
        df.to_csv(out, sep="\t", index=False)
        print(f"{out}: {len(df)} designs from {len(frames)} runs ({int(dup.sum())} duplicate sequences dropped); skipped runs: {skipped}")
    else:
        print("no finished runs; skipped:", skipped)


if __name__ == "__main__":
    main()

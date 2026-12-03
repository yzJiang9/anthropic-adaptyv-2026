#!/usr/bin/env python
"""Launch the full evidence set for designs that newly pass the AF2 human gate G2 (or that you want to examine in depth).

For the designs in --ids (one design_id per line) this
  1. appends them to research set v2 (tables/research_set_v2.tsv, work/research_set_v2.txt) with group label --label (skips ids already in the set),
  2. submits Boltz-2 human+mouse trimer predictions for seeds 2-6 (tags zseed<k><name>; seed 1 already exists for every design that reached G2),
  3. submits the AF2 seed-1 replicate (a null check, see reports/STATUS.md, but gate G5 needs a value) as job af2_<name>_s1,
  4. submits the novelty screen (CPU driver; novelty/research_set_v2<name>/),
and prints what is still manual: structure quality + restrained relaxation + multi-conformer pH state (scripts/quality/), which read work/research_set_v2.txt through structure_index.research_ids.
usage: launch_evidence_round.py --ids work/new_ids.txt --name rs4 --label X_round4 [--dry-run]
"""
import argparse
import datetime
import os
import subprocess
import sys

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"


def sh(cmd, dry):
    print("+", cmd if len(cmd) < 220 else cmd[:220] + " ...")
    if dry: return ""
    return subprocess.check_output(cmd, shell=True, text=True, cwd=PROJ, executable="/bin/bash").strip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ids", required=True); ap.add_argument("--name", required=True); ap.add_argument("--label", required=True); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-novelty", action="store_true", help="do not submit the (original-protocol) novelty job; the corrected shortlist screen is run separately")
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    rs = pd.read_csv(f"{PROJ}/tables/research_set_v2.tsv", sep="\t", index_col=0)
    new = [d for d in ids if d not in rs.index]
    missing = [d for d in new if d not in reg.index]
    if missing: sys.exit(f"not in registry: {missing}")
    print(f"{len(ids)} ids, {len(new)} not yet in research set v2")
    if not new: return
    des = pd.DataFrame({"design_id": new, "sequence": [reg.at[d, "sequence"] for d in new], "epitope_id": [reg.at[d, "epitope_id"] for d in new]})
    f = f"{PROJ}/work/{a.name}_designs.tsv"; des.to_csv(f, sep="\t", index=False)
    open(f"{PROJ}/work/{a.name}_ids.txt", "w").write("\n".join(new) + "\n")
    if not a.dry_run:
        add = u.loc[u.index.intersection(new)].assign(group=a.label)
        pd.concat([rs, add]).to_csv(f"{PROJ}/tables/research_set_v2.tsv", sep="\t")
        with open(f"{PROJ}/work/research_set_v2.txt", "a") as fh: fh.write("\n".join(new) + "\n")
    chunk = max(6, min(12, len(new)))
    for s in range(2, 7):
        sh(f"{PY} -W ignore scripts/campaign/launch_boltz.py --designs {f} --tag zseed{s}{a.name} --seed {s} --chunk {chunk} --time 01:30:00 {'' if a.dry_run else '--submit'}", a.dry_run)
    j = sh(f"sbatch --parsable -J af2_{a.name}_s1 -t 01:30:00 --export=ALL,DESIGNS={f},TAG=af2_{a.name}_s1,SEED=1 jobs/af2mm_check.sbatch", a.dry_run)
    jn = ""
    if not a.no_novelty:
        ni = f"{PROJ}/novelty/research_set_v2{a.name}_in"; os.makedirs(ni, exist_ok=True)
        sh(f"{PY} scripts/campaign/make_novelty_input.py --ids work/{a.name}_ids.txt --out novelty/research_set_v2{a.name}_in/designs.tsv", a.dry_run)
        jn = sh(f"sbatch --parsable -J novelty_{a.name} -p day -c 2 --mem=8G -t 03:00:00 -o logs/%x_%j.out -e logs/%x_%j.err --wrap \"cd {PROJ} && scripts/novelty/run_novelty.sh novelty/research_set_v2{a.name}_in/designs.tsv novelty/research_set_v2{a.name} --esm --drop-self\"", a.dry_run)
    if not a.dry_run:
        with open(f"{PROJ}/logs/campaign_jobs.tsv", "a") as fh:
            now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            fh.write(f"{j}\taf2_{a.name}_s1\tAF2-multimer replicate seed 1 (null check) for {len(new)} designs ({a.label})\t{now}\n")
            if jn: fh.write(f"{jn}\tnovelty_{a.name}\tnovelty screen for {len(new)} designs ({a.label})\t{now}\n")
    print(f"submitted: AF2 replicate job {j}, novelty job {jn or '(none; --no-novelty)'}. STILL MANUAL: structure quality / relaxation / multiconf for work/{a.name}_ids.txt (scripts/quality/), then evidence_table.py.")


if __name__ == "__main__":
    main()

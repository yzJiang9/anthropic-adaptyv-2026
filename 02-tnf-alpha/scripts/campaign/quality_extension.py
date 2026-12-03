#!/usr/bin/env python
"""Extend the quality track's analyses to every design of research set v2 that is not in research set v1 (the track's own scope), without touching the track's tables:
  1. restrained relaxation (CPU, scripts/quality/relax_cpu.sbatch) of the human structures that ph_multiconf will use (make_relax_list.needed_for_multiconf),
  2. tables/structure_quality_relax_v2x.tsv (collect_relax), tables/structure_quality_v2x.tsv (structure_quality.py table),
  3. multi-conformer pH check with the forked ph_multiconf_v2x.py (PROPKA stage on CPU, then summarize -> tables/ph_*_v2x.tsv incl. ph_mechanism_v2x.tsv).
Idempotent and restart-safe (relaxation skips finished structures by input sha256; PROPKA results are cached by sha256 + variant). Slurm arrays are submitted with --wait.
usage: quality_extension.py [--dry-run] [--max-parallel 6]
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"


def sh(cmd, env=None, check=True):
    print("+", cmd[:240], flush=True)
    r = subprocess.run(cmd, shell=True, cwd=PROJ, executable="/bin/bash", env={**os.environ, **(env or {})}, text=True)
    if check and r.returncode != 0: raise SystemExit(f"failed ({r.returncode}): {cmd[:200]}")
    return r.returncode


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--max-parallel", type=int, default=6); a = ap.parse_args()
    v1 = [l.strip() for l in open(f"{PROJ}/work/research_set_v1.txt") if l.strip()]
    v2 = [l.strip() for l in open(f"{PROJ}/work/research_set_v2.txt") if l.strip()]
    new = [d for d in v2 if d not in set(v1)]
    ids_file = f"{PROJ}/work/v2x_ids.txt"; open(ids_file, "w").write("\n".join(new) + "\n")
    env = {"TNF_RESEARCH_IDS": ids_file}
    print(f"{len(new)} designs outside research set v1")
    for d in new: os.makedirs(f"{PROJ}/work/quality/relax_tmp/{d}", exist_ok=True); os.makedirs(f"{PROJ}/structures_relaxed/{d}", exist_ok=True)
    sys.path.insert(0, f"{PROJ}/scripts/quality"); os.environ["TNF_RESEARCH_IDS"] = ids_file
    import make_relax_list as m
    rows = m.needed_for_multiconf(ids=new)
    lst = f"{PROJ}/work/quality/relax_list_v2x_all.tsv"
    pd.DataFrame(rows).to_csv(lst, sep="\t", index=False, header=False)
    todo = []                                                              # keep only structures without a finished relaxation of the same input
    import json
    for (d, s, sp, p) in rows:
        js = f"{PROJ}/structures_relaxed/{d}/{s}_{sp}_relaxed.json"
        done = False
        if os.path.exists(js):
            try:
                j = json.load(open(js)); done = j.get("input_sha256") == m.sha256(p) and m.rr.record_ok(j)
            except Exception: pass
        if not done: todo.append((d, s, sp, p))
    print(f"{len(rows)} structures needed, {len(todo)} still to relax")
    if a.dry_run: return
    if todo:
        lst2 = f"{PROJ}/work/quality/relax_list_v2x_todo.tsv"; pd.DataFrame(todo).to_csv(lst2, sep="\t", index=False, header=False)
        sh(f"sbatch --wait -J q_relax_ext --array=0-{len(todo) - 1}%{a.max_parallel} scripts/quality/relax_cpu.sbatch {lst2} 1")
    sh(f"{PY} -c \"import sys; sys.path.insert(0, 'scripts/quality'); import collect_relax as c; c.main(out='{PROJ}/tables/structure_quality_relax_v2x.tsv')\"", env=env)
    sh(f"{PY} scripts/quality/structure_quality.py table --out tables/structure_quality_v2x.tsv --no-ph-inputs", env=env)
    sh(f"{PY} scripts/quality/ph_multiconf_v2x.py collect --out work/quality/multiconf_conformers_v2x.tsv", env=env)
    n_designs = len(new)
    sh(f"sbatch --wait -J q_multiconf_ext --array=0-{max(0, (n_designs + 1) // 2 - 1)} scripts/quality/multiconf.sbatch work/quality/multiconf_conformers_v2x.tsv 2")
    sh(f"{PY} scripts/quality/ph_multiconf_v2x.py summarize --list work/quality/multiconf_conformers_v2x.tsv", env=env)
    sh(f"{PY} scripts/campaign/evidence_table.py")
    print("quality extension done")


if __name__ == "__main__":
    main()

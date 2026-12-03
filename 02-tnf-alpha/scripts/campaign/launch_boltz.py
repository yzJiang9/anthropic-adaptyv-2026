#!/usr/bin/env python
"""Write Boltz-2 human+mouse full-trimer YAMLs for a list of designs and submit them as chunked GPU jobs (jobs/boltz_validate.sbatch).

usage: launch_boltz.py --designs TSV --tag w2v1 [--chunk 24] [--time 03:30:00] [--species human mouse] [--submit] [--seed 1]
TSV needs design_id, sequence; optional 'rank' (run order). All chunks write into validation/<tag>/ (prediction names are unique); inputs in boltz_inputs/<tag>/cNN/.
Without --submit only the YAMLs are written (dry run). Job ids are appended to logs/campaign_jobs.tsv.
"""
import argparse, os, subprocess, sys, datetime
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--chunk", type=int, default=24)
    ap.add_argument("--time", default="03:30:00"); ap.add_argument("--species", nargs="+", default=["human", "mouse"]); ap.add_argument("--submit", action="store_true")
    ap.add_argument("--seed", default="1"); ap.add_argument("--mem", default="16G"); ap.add_argument("--mode", default="trimer")
    a = ap.parse_args()
    d = pd.read_csv(a.designs, sep="\t")
    if "rank" not in d.columns:
        d["rank"] = range(1, len(d) + 1)
    d = d.sort_values("rank").reset_index(drop=True)
    base = f"{PROJ}/boltz_inputs/{a.tag}"
    start = 1 + max([int(x[1:]) for x in os.listdir(base) if x.startswith("c") and x[1:].isdigit()] + [-1]) if os.path.isdir(base) else 0   # never reuse a chunk dir (pending jobs read it at run time)
    for k in range(0, len(d), a.chunk):
        ci = start + k // a.chunk
        cd = f"{base}/c{ci:02d}"
        os.makedirs(cd, exist_ok=True)
        part = d.iloc[k:k + a.chunk][["design_id", "sequence", "rank"]]
        part.to_csv(f"{cd}/designs.tsv", sep="\t", index=False)
        subprocess.check_call([PY, f"{PROJ}/scripts/pilot/make_boltz_inputs.py", f"{cd}/designs.tsv", cd, "--mode", a.mode, "--species", *a.species], stdout=subprocess.DEVNULL)
        if a.submit:
            jid = subprocess.check_output(["sbatch", "--parsable", "-J", f"bz_{a.tag}_c{ci:02d}", "-t", a.time, f"--mem={a.mem}",
                                           f"--export=ALL,TAG={a.tag},INDIR={cd},SEED={a.seed}", f"{PROJ}/jobs/boltz_validate.sbatch"], text=True).strip()
            with open(f"{PROJ}/logs/campaign_jobs.tsv", "a") as fh:
                fh.write(f"{jid}\t{a.tag}_c{ci:02d}\tBoltz-2 {'+'.join(a.species)} trimer validation, {len(part)} designs\t{datetime.datetime.utcnow():%Y-%m-%dT%H:%M:%SZ}\n")
            print("submitted", jid, cd, len(part))
        else:
            print("dry-run", cd, len(part))


if __name__ == "__main__":
    main()

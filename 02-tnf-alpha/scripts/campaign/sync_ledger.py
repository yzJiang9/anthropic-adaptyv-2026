#!/usr/bin/env python
"""Record every FINISHED job listed in logs/campaign_jobs.tsv in tables/compute_usage.csv (scripts/ledger.py add refreshes existing rows)."""
import csv, subprocess, sys
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"
seen = {}
for line in open(f"{PROJ}/logs/campaign_jobs.tsv"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 2 and f[0].isdigit():
        seen[f[0]] = f[1] + ((" - " + f[2]) if len(f) > 2 and f[2] and not f[2].startswith("configs/") else "")
done = {r["slurm_job_id"] for r in csv.DictReader(open(f"{PROJ}/tables/compute_usage.csv"))}
n = 0
for jid, purpose in seen.items():
    st = subprocess.run(["sacct", "-j", jid, "-X", "-n", "-P", "--format=State"], capture_output=True, text=True).stdout.strip().split("\n")[0]
    if st in ("", "PENDING", "RUNNING", "REQUEUED") or st.startswith("PENDING") or st.startswith("RUNNING"):
        continue
    out = subprocess.run([PY, f"{PROJ}/scripts/ledger.py", "add", jid, purpose], capture_output=True, text=True)
    n += 1
print(f"recorded/refreshed {n} finished jobs")
subprocess.run([PY, f"{PROJ}/scripts/ledger.py", "show"], stdout=sys.stdout)

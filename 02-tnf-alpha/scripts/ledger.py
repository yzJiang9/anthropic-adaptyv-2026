#!/usr/bin/env python
"""Compute-usage ledger for the TNF-alpha campaign.

GPU-hours are charged as (number of allocated GPUs) x (elapsed wall-clock hours of the Slurm job),
read from sacct - NOT from GPU utilisation. Every GPU job must be recorded here, including failed ones.

usage:
  ledger.py add  <slurm_job_id> <purpose> [--note TEXT]   # query sacct and append/refresh one row
  ledger.py show                                          # print table and cumulative GPU-hours
  ledger.py check [--limit 2.0]                           # exit 1 if cumulative GPU-hours >= limit
"""
import argparse, csv, os, re, subprocess, sys
from datetime import datetime, timezone

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
LEDGER = os.path.join(PROJ, "tables", "compute_usage.csv")
FIELDS = ["slurm_job_id", "purpose", "account", "partition", "gpu_type", "n_gpus", "elapsed_hms",
          "elapsed_hours", "gpu_hours", "state", "exit_code", "max_rss", "cpus", "mem_alloc",
          "recorded_utc", "note"]


def hms_to_hours(s: str) -> float:
    # sacct Elapsed formats: [D-]HH:MM:SS or MM:SS.fff
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = s.split(":")
    parts = [float(p) for p in parts]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    h, m, sec = parts
    return days * 24 + h + m / 60 + sec / 3600


def sacct_row(job_id: str) -> dict:
    fmt = "JobID,Account,Partition,AllocTRES%80,Elapsed,State,ExitCode,MaxRSS,NCPUS,ReqMem"
    out = subprocess.run(["sacct", "-j", job_id, "-X", "-P", "-n", f"--format={fmt}"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    if not out:
        raise SystemExit(f"sacct returned nothing for job {job_id}")
    f = out[0].split("|")
    jid, acct, part, tres, elapsed, state, exitc, maxrss, ncpus, reqmem = f
    m = re.search(r"gres/gpu(?::([A-Za-z0-9_]+))?=(\d+)", tres)
    # prefer the typed entry (gres/gpu:a100=1) for the type; total from gres/gpu=N
    gpu_type = ""
    for mm in re.finditer(r"gres/gpu:([A-Za-z0-9_]+)=(\d+)", tres):
        gpu_type = mm.group(1)
    tot = re.search(r"gres/gpu=(\d+)", tres)
    n_gpus = int(tot.group(1)) if tot else (int(m.group(2)) if m else 0)
    eh = hms_to_hours(elapsed)
    return dict(slurm_job_id=jid, account=acct, partition=part, gpu_type=gpu_type, n_gpus=n_gpus,
                elapsed_hms=elapsed, elapsed_hours=f"{eh:.4f}", gpu_hours=f"{n_gpus * eh:.4f}",
                state=state, exit_code=exitc, max_rss=maxrss, cpus=ncpus, mem_alloc=reqmem)


def read():
    if not os.path.exists(LEDGER):
        return []
    with open(LEDGER, newline="") as fh:
        return list(csv.DictReader(fh))


def write(rows):
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def total(rows):
    return sum(float(r["gpu_hours"] or 0) for r in rows)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add"); a.add_argument("job_id"); a.add_argument("purpose"); a.add_argument("--note", default="")
    sub.add_parser("show")
    c = sub.add_parser("check"); c.add_argument("--limit", type=float, default=2.0)
    args = ap.parse_args()
    rows = read()
    if args.cmd == "add":
        row = sacct_row(args.job_id)
        row.update(purpose=args.purpose, note=args.note,
                   recorded_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        rows = [r for r in rows if r["slurm_job_id"] != row["slurm_job_id"]] + [row]
        write(rows)
        print(f"recorded job {row['slurm_job_id']}: {row['gpu_hours']} GPU-h ({row['state']}); cumulative {total(rows):.4f} GPU-h")
    elif args.cmd == "show":
        for r in rows:
            print(f"{r['slurm_job_id']:>10} {r['state']:<14} {r['gpu_type']:<8} gpus={r['n_gpus']} elapsed={r['elapsed_hms']:>10} gpu_h={r['gpu_hours']:>8}  {r['purpose']}")
        print(f"CUMULATIVE GPU-HOURS: {total(rows):.4f}")
    elif args.cmd == "check":
        t = total(rows)
        print(f"cumulative {t:.4f} GPU-h, limit {args.limit}")
        sys.exit(1 if t >= args.limit else 0)


if __name__ == "__main__":
    main()

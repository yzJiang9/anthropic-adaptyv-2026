#!/usr/bin/env python3
"""Track 'mouse': pick the next unclaimed task of work/mouse_diag/queue/tasks.tsv for a worker job (stdlib only).

Claim protocol (race-free, restart-safe): a task <tag> is claimed by os.mkdir(queue/claim/<tag>) (atomic) and an 'owner' file holding the Slurm job id.
  * queue/done/<tag> or queue/failed/<tag> exists  -> skipped
  * claim exists, owner == this job                -> resumed (a requeued worker keeps its job id)
  * claim exists, owner job is gone or has no owner -> taken over under the mutex queue/claim/<tag>/takeover (all outputs of a task are restart-safe)
  * otherwise                                       -> skipped (another live worker owns it)
Prints the task line (TAB separated, header columns of tasks.tsv) or nothing when no task is left.
usage: queue_pick.py --queue work/mouse_diag/queue --job $SLURM_JOB_ID
"""
import argparse
import os
import subprocess
import sys


def gpu_type():
    """'a100' | 'rtx3090' | 'other' | 'none' from nvidia-smi on the node that runs the worker"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
        n = (r.stdout or "").upper()
    except Exception:
        return "none"
    return "a100" if "A100" in n else ("rtx3090" if "3090" in n else ("other" if n.strip() else "none"))


def job_alive(job):
    """True unless Slurm positively says the job id is unknown/finished (unclear answers count as alive: the safe side)."""
    r = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True)
    if r.returncode == 0:
        return r.stdout.strip() != ""
    return "Invalid job id" not in (r.stderr or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--job", required=True)
    a = ap.parse_args()
    q = a.queue
    lines = [l.rstrip("\n") for l in open(os.path.join(q, "tasks.tsv")) if l.strip() and not l.startswith("#")]
    header, rows = lines[0].split("\t"), [l.split("\t") for l in lines[1:]]
    ti = header.index("tag")
    gi = header.index("gpu") if "gpu" in header else None
    mine = gpu_type()
    for r in rows:
        tag = r[ti]
        if gi is not None and len(r) > gi and r[gi] not in ("any", "-", "") and r[gi] != mine:
            continue                                        # task is pinned to another GPU type (architecture controls)
        if os.path.exists(f"{q}/done/{tag}") or os.path.exists(f"{q}/failed/{tag}"):
            continue
        cdir = f"{q}/claim/{tag}"
        try:
            os.mkdir(cdir)
            open(f"{cdir}/owner", "w").write(str(a.job))
            print("\t".join(r))
            return 0
        except FileExistsError:
            pass
        owner = ""
        try:
            owner = open(f"{cdir}/owner").read().strip()
        except FileNotFoundError:
            pass
        if owner == str(a.job):
            print("\t".join(r))
            return 0
        if owner and job_alive(owner):
            continue
        try:                                               # stale claim: take it over (mutex = atomic mkdir)
            os.mkdir(f"{cdir}/takeover")
        except FileExistsError:
            continue
        try:
            open(f"{cdir}/owner", "w").write(str(a.job))
            print("\t".join(r))
            return 0
        finally:
            try:
                os.rmdir(f"{cdir}/takeover")
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

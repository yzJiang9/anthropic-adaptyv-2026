#!/usr/bin/env python
"""Launcher for BindCraft2 production: N independent SLOTS (= at most N GPUs held at any moment), each slot a chain of <=4 h jobs linked with
--dependency=afterany, so a slot never holds more than one GPU and a chain survives job time-outs / requeues.  Every job resumes the campaign
folder of its plan item (BC2 resumes by default; claimed trajectories and recipe hashes live in .campaign_state.json).

Plan item = "<epitope>:<crop>:<variant>[:<rep>]" ; configs are created on demand by make_config.py (configs/bc2/<epitope>_<crop>_<variant>_<rep>.json).
A slot gets a comma-separated list of items; the jobs of the slot cycle through the list in order (job k -> item k mod len), so one slot can alternate
between two campaign folders (e.g. default and His variant).

Examples
  launch.py --slots "E1_upper:frag14:default,E1_upper:frag14:his" --slots "E2_lower:frag14:default,E2_lower:frag14:his" --slots "E3_center:frag14:default,E3_center:frag14:his" \
            --jobs-per-slot 5 --hours 4 --dry-run
Options: --gres gpu:1 (any GPU type; or gpu:rtx3090:1 / gpu:a100:1)  --mem 16G --cpus 3  --set "workers_per_gpu=1"  (passed to every job as bindcraft --set)
Each submitted job is appended to logs/campaign_jobs.tsv (job_id<TAB>tag<TAB>purpose<TAB>utc) under an flock.  A JSON record of the chains is written to
logs/bc2_launch_<utc>.json.  Cancel a chain with: scancel <job ids from that record>.
"""
import argparse, fcntl, json, os, subprocess, sys, time

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
TNF_PY = os.path.join(PROJ, "environment", "venv_analysis", "bin", "python")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log_job(job_id, tag, purpose):
    path = os.path.join(PROJ, "logs", "campaign_jobs.tsv")
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(f"{job_id}\t{tag}\t{purpose}\t{utc()}\n")
        fcntl.flock(fh, fcntl.LOCK_UN)


def ensure_config(epitope, crop, variant, rep, designs, max_traj, extra_cfg):
    cfg = os.path.join(PROJ, "configs", "bc2", f"{epitope}_{crop}_{variant}_{rep}.json")
    if not os.path.exists(cfg):
        cmd = [TNF_PY, os.path.join(PROJ, "scripts", "bc2", "make_config.py"), "--out", os.path.join(PROJ, "configs", "bc2"), "--epitopes", epitope, "--crops", crop,
               "--variants", variant, "--reps", rep, "--designs", str(designs), "--max-traj", str(max_traj)]
        for kv in extra_cfg:
            cmd += ["--set", kv]
        subprocess.run(cmd, check=True)
    return os.path.relpath(cfg, PROJ)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", action="append", required=True, help="comma-separated plan items for one slot (repeat for more slots)")
    ap.add_argument("--jobs-per-slot", type=int, default=5)
    ap.add_argument("--hours", type=float, default=4.0, help="Slurm time limit of every job (<= 4)")
    ap.add_argument("--gres", default="gpu:rtx3090:1", help="default rtx3090: one A100 slot (r813u29n03 GPU0) is faulty and jobs landing there only requeue; frag14 fits a 24 GB card")
    ap.add_argument("--mem", default="18G")
    ap.add_argument("--cpus", type=int, default=3)
    ap.add_argument("--set", action="append", default=[], help="bindcraft --set override for every job, e.g. workers_per_gpu=1")
    ap.add_argument("--workers", default="", help="BINDCRAFT_WORKERS_PER_GPU for every job (default: BC2 automatic)")
    ap.add_argument("--procs", type=int, default=1, help="concurrent bindcraft processes on the one GPU of every job (bc2_run.sbatch PROCS; 2 on a 24 GB 3090 for the frag14 crop)")
    ap.add_argument("--designs", type=int, default=100)
    ap.add_argument("--max-traj", type=int, default=600)
    ap.add_argument("--cfg-set", action="append", default=[], help="extra top-level setting for NEW configs (make_config --set)")
    ap.add_argument("--after", default="", help="job id (or colon list) every slot's first job depends on (afterany)")
    ap.add_argument("--tag-note", default="production")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    assert a.hours <= 4.0, "jobs must be <= 4 h"
    assert len(a.slots) <= 3, "task share: at most 3 GPUs held at any moment"
    hh, mm = int(a.hours), int(round((a.hours - int(a.hours)) * 60))
    record = dict(utc=utc(), gres=a.gres, mem=a.mem, cpus=a.cpus, hours=a.hours, slots=[])
    for si, slot in enumerate(a.slots):
        items = [i.strip() for i in slot.split(",") if i.strip()]
        prev = a.after
        chain = []
        for k in range(a.jobs_per_slot):
            it = items[k % len(items)].split(":")
            epitope, crop, variant = it[:3]
            rep = it[3] if len(it) > 3 else "r1"
            cfg = ensure_config(epitope, crop, variant, rep, a.designs, a.max_traj, a.cfg_set)
            name = f"bc2_{epitope}_{crop}_{variant}_{rep}"
            export = f"ALL,CONFIG={cfg}"
            if a.set:
                export += ",SET=" + ";".join(a.set)          # ';'-separated: bc2_run.sbatch turns ';' into spaces (no quoting problems in --export)
            if a.workers:
                export += f",WORKERS={a.workers}"
            if a.procs > 1:
                export += f",PROCS={a.procs}"
            cmd = ["sbatch", "--parsable", "-J", name, "-t", f"{hh:02d}:{mm:02d}:00", f"--gres={a.gres}", f"--mem={a.mem}", "-c", str(a.cpus), f"--export={export}"]
            if prev:
                cmd += [f"--dependency=afterany:{prev}"]
            cmd += [os.path.join(PROJ, "jobs", "bc2_run.sbatch")]
            if a.dry_run:
                print(f"slot{si} job{k}: " + " ".join(cmd))
                jid = f"DRY{si}{k}"
            else:
                jid = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=PROJ).stdout.strip().split(";")[0]
                log_job(jid, f"{name}_slot{si}_job{k}", f"BC2 {a.tag_note}: {cfg} ({a.gres}, -t {hh:02d}:{mm:02d}:00, chain slot {si} job {k}, afterany:{prev or '-'})")
                print(f"slot{si} job{k}: {jid} {name} (after {prev or '-'})")
            chain.append(dict(job_id=jid, name=name, config=cfg, after=prev))
            prev = jid
        record["slots"].append(chain)
    if not a.dry_run:
        out = os.path.join(PROJ, "logs", f"bc2_launch_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
        json.dump(record, open(out, "w"), indent=1)
        print("wrote", out)


if __name__ == "__main__":
    main()

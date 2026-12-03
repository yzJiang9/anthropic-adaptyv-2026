#!/usr/bin/env python
"""x1fuse: submit (or re-submit) the jobs of an existing `glp1r predict plan` with a pinned placement AND node exclusions.

`glp1r predict submit` has no node-exclusion option, and the scavenge partition keeps handing out node r106u37n01 (GPU guard exit 75: 278 events in logs/bad_gpu_events.tsv); the
generation recipes exclude it through `resources.exclude_nodes`. This wrapper changes nothing in predict.py / slurm.py: it calls predict.submit_plan unchanged and only adds
`exclude_nodes` to the overrides of slurm.resolve_resources inside this process. Placement is pinned (no sbatch --test-only probes: the cluster throttle counts every sbatch call).

    python scripts/x1fuse_submit.py --plan tmp/predict/plan_x1fuseTri1.json --option scav_a5000 --exclude r106u37n01 r103u13n01 [--only 0003 0004] [--dry-run]

A task directory that already has a FAILED.json (bad_gpu: the job never ran) is re-submitted as the SAME task; the wrapper script archives the stale FAILED.json at start.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R")).resolve()
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--option", required=True)
    ap.add_argument("--job-class", default="gpu_standard")
    ap.add_argument("--exclude", nargs="*", default=["r106u37n01", "r103u13n01"])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--dry-run", action="store_true")
    ns = ap.parse_args(argv)
    from glp1r_design import predict, slurm

    orig = slurm.resolve_resources

    def patched(job_class, *a, overrides=None, **kw):
        ov = dict(overrides or {})
        ov["exclude_nodes"] = list(dict.fromkeys(list(ov.get("exclude_nodes") or []) + list(ns.exclude)))
        return orig(job_class, *a, overrides=ov, **kw)

    slurm.resolve_resources = patched
    plan = json.loads(Path(ns.plan).read_text())
    rep = predict.submit_plan(plan, dry_run=ns.dry_run, only=tuple(ns.only), job_class=ns.job_class, option=ns.option)
    for t in rep["tasks"]:
        print(t.get("task_id"), t.get("state"), t.get("job_id"), t.get("skipped") or "", t.get("error") or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

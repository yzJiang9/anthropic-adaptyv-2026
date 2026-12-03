#!/usr/bin/env python3
"""Per-stage outcome of every BindCraft2 trajectory, parsed from the campaign stdout logs (CPU only).

  $TFR1_PY -I workflow/bindcraft2/scripts/parse_bc2_logs.py <run_id>      # writes runs/bindcraft2/<run_id>/stage_log.tsv

BindCraft2 prints the confidence values at every design-stage check to stdout only (the `!_Trajectories.csv` table has just the stage at which a trajectory was terminated), so this
script reads logs/bc2_*.out. A log can hold several tasks (the gpu_devel runner calls the array script once per task): the line `task=<task> run=<run> ...` starts a task section.
Values are copied verbatim from the log lines (`i_pTM.<target>=..`, `pLDDT.<target>=..`); nothing is derived. Lines of a trajectory that do not match the known patterns are kept
as event `other` with the raw text, so unknown downstream messages (ProteinMPNN, validation, acceptance) are not lost.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/TfR1")
HEADER = ["task", "log", "trajectory", "design", "event", "outcome", "metrics", "due_to"]
RE_TASK = re.compile(r"^task=(\S+) run=(\S+) host=(\S+) job=(\S+) date=(\S+)")
RE_TRAJ = re.compile(r"^=== trajectory (\d+) \| (\S+) \| accepted")
RE_STAGE = re.compile(r"^\s+(passed|rejected at) (\w+) design stage\s+(.*?)(?:\s+due to \[(.*)\])?\s*$")
RE_CAND = re.compile(r"^\s+(\d+)/(\d+)\s+(\w+)\s+(.*?)\s*$")        # ProteinMPNN candidate validation line: "  3/10  rejected  Binder_RMSD.hTfR1=..."
RE_TREJ = re.compile(r"^\s+trajectory rejected\s+(.*?)(?:\s+due to \[(.*)\])?\s*$")


def main(run_id: str) -> None:
    rows = []
    for log in sorted((ROOT / "logs").glob("bc2_*.out")):
        task, traj, design = None, None, None
        for line in log.read_text(errors="replace").splitlines():
            m = RE_TASK.match(line)
            if m:
                task, run = m.group(1), m.group(2)
                if run != run_id:
                    task = None
                traj = design = None
                continue
            if task is None:
                continue
            m = RE_TRAJ.match(line)
            if m:
                traj, design = int(m.group(1)), m.group(2)
                continue
            if traj is None:
                continue
            m = RE_STAGE.match(line)
            if m:
                rows.append([task, log.name, traj, design, m.group(2), "passed" if m.group(1) == "passed" else "rejected", re.sub(r"\s{2,}", "; ", m.group(3).strip()), m.group(4) or ""])
                continue
            m = RE_CAND.match(line)
            if m:
                rows.append([task, log.name, traj, design, f"candidate {m.group(1)}/{m.group(2)}", m.group(3), re.sub(r"\s{2,}", "; ", m.group(4).strip()), ""])
                continue
            m = RE_TREJ.match(line)
            if m:
                rows.append([task, log.name, traj, design, "final", "rejected", re.sub(r"\s{2,}", "; ", m.group(1).strip()), m.group(2) or ""])
                continue
            s = line.strip()
            if s and not s.startswith(("forced targeting", "campaign stopped", "campaign done", "bindcraft exit", "===")):
                rows.append([task, log.name, traj, design, "other", "", s[:300], ""])
    out = ROOT / "runs" / "bindcraft2" / run_id / "stage_log.tsv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main(sys.argv[1])

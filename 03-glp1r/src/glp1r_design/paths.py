"""Central project layout. Every module imports paths from here; nothing hard-codes locations elsewhere."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R")).resolve()

CONFIGS = ROOT / "configs"
DOCS = ROOT / "docs"
REFERENCES = ROOT / "references"
STRUCT_REF = REFERENCES / "structures"          # untouched original structure files (+ .meta.json provenance)
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RUNS = ROOT / "runs"                            # runs/<run_id>/...
LEDGER = ROOT / "ledger"                        # merged central tables (rebuilt idempotently by the collector)
REPORTS = ROOT / "reports"
SUBMISSION = ROOT / "submission"
SLURM = ROOT / "slurm"
SCRIPTS = ROOT / "scripts"
LOGS = ROOT / "logs"                            # slurm stdout/stderr: logs/<job-name>_<jobid>.out
TMP = ROOT / "tmp"
ENVS = ROOT / "envs"
ANALYSIS_PY = ENVS / "analysis" / "bin" / "python"

# Read-only reuse of the earlier validated toolchain (never write into these trees).
EGFR_RO = Path("/gpfs/gibbs/pi/gerstein/yj329/EGFR")
TNF_RO = Path("/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha")


def run_dir(run_id: str) -> Path:
    return RUNS / run_id


def ensure_dirs() -> None:
    for p in (CONFIGS, DOCS, REFERENCES, STRUCT_REF, RAW, PROCESSED, RUNS, LEDGER, REPORTS, SUBMISSION,
              SLURM, SCRIPTS, LOGS, TMP, ENVS):
        p.mkdir(parents=True, exist_ok=True)

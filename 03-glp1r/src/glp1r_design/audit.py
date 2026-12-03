"""`glp1r audit env` -- read-only inventory of the execution environment (Slurm, GPUs, tools, storage, network).

Nothing here submits jobs, writes outside reports/, or runs GPU inference. Output: reports/environment_audit.json + .md.
`glp1r audit rules` delegates to glp1r_design.rules when that module exists (live rule snapshot vs archived requirements).
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
from pathlib import Path

from . import paths
from .common import atomic_write_json, atomic_write_text, utc_now_iso

SLURM_QUERIES = {
    "partitions": ["sinfo", "-o", "%P|%a|%l|%D|%c|%m|%G", "-h"],
    "assoc": ["sacctmgr", "-n", "-P", "show", "assoc", "user=" + os.environ.get("USER", ""),
              "format=cluster,account,user,partition,qos,defaultqos,maxjobs,maxsubmit,grptres,maxtres"],
    "qos": ["sacctmgr", "-n", "-P", "show", "qos",
            "format=name,maxwall,maxjobspu,maxsubmitpu,maxtrespu,grptres,flags,preemptmode"],
    "my_queue": ["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i|%P|%j|%T|%M|%l|%R"],
}
LAB_PARTITION_DETAIL = "pi_gerstein_gpu"


def _run(cmd: list[str], timeout: int = 60) -> dict:
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"cmd": " ".join(cmd), "rc": cp.returncode, "stdout": cp.stdout.strip(), "stderr": cp.stderr.strip()[:2000]}
    except Exception as e:  # tool missing / timeout: record, do not crash the audit
        return {"cmd": " ".join(cmd), "rc": None, "stdout": "", "stderr": f"{type(e).__name__}: {e}"}


def audit_env(out_dir: Path = paths.REPORTS) -> dict:
    rec: dict = {"generated_utc": utc_now_iso(), "host": os.uname().nodename.split(".")[0], "user": os.environ.get("USER")}
    rec["slurm"] = {k: _run(v) for k, v in SLURM_QUERIES.items()}
    rec["slurm"]["lab_partition_detail"] = _run(["scontrol", "show", "partition", LAB_PARTITION_DETAIL])
    rec["slurm"]["lab_nodes"] = _run(["sinfo", "-p", LAB_PARTITION_DETAIL, "-N", "-h", "-o", "%N|%t|%G|%c|%m"])
    rec["slurm"]["this_job"] = _run(["scontrol", "show", "job", os.environ.get("SLURM_JOB_ID", "0")])
    rec["quota"] = _run(["getquota"], timeout=120)
    rec["df"] = _run(["df", "-h", str(paths.ROOT), "/vast/palmer/scratch/gerstein/yj329"])
    rec["gpu_visible_here"] = _run(["nvidia-smi", "-L"])
    # tool presence (read-only reuse of the earlier validated toolchain)
    tools = {
        "boltzgen": os.environ.get("BOLTZGEN_BIN"), "boltz2": os.environ.get("BOLTZ2_BIN"),
        "bindcraft2": os.environ.get("BC2_BIN"), "mmseqs": os.environ.get("MMSEQS"),
        "foldseek": os.environ.get("FOLDSEEK"), "usalign": os.environ.get("USALIGN"),
        "af2_params": os.environ.get("BINDCRAFT_AF2_PARAMS"), "novelty_db": os.environ.get("NOVELTY_DB"),
        "boltzgen_weights": os.environ.get("BOLTZGEN_MODELS"), "boltz2_weights": os.environ.get("BOLTZ2_CACHE"),
    }
    rec["tools"] = {k: {"path": v, "exists": bool(v) and Path(v).exists()} for k, v in tools.items()}
    rec["tools"]["_note"] = "paths come from envs/gpu_env.sh; source it before running `glp1r audit env` to fill them in"
    rec["python"] = _run([str(paths.ANALYSIS_PY), "--version"])
    rec["internet_from_this_host"] = {
        u: _run(["curl", "-s", "-o", "/dev/null", "-m", "15", "-w", "%{http_code}", u])["stdout"]
        for u in ("https://files.rcsb.org/header/6X18.cif", "https://rest.uniprot.org/uniprotkb/P43220.fasta",
                  "https://proteinbase.com/", "https://huggingface.co/boltzgen/boltzgen-1")
    }
    atomic_write_json(out_dir / "environment_audit.json", rec)
    atomic_write_text(out_dir / "environment_audit.md", _to_markdown(rec))
    return rec


def _to_markdown(rec: dict) -> str:
    L = [f"# Environment audit (generated {rec['generated_utc']} on {rec['host']})", "",
         "Read-only inventory produced by `glp1r audit env`. Not a statement of allocated quota: the user imposed no GPU limit;",
         "scheduler/QOS rules below are operational facts that shape job requests, not a budget.", ""]
    L += ["## Slurm association / QOS (my user)", "```", rec["slurm"]["assoc"]["stdout"], "```", ""]
    L += ["## Partitions (name|avail|timelimit|nodes|cpus|mem|gres)", "```", rec["slurm"]["partitions"]["stdout"][:6000], "```", ""]
    L += ["## QOS limits (name|maxwall|maxjobspu|maxsubmitpu|maxtrespu|grptres|flags|preempt)", "```",
          rec["slurm"]["qos"]["stdout"][:4000], "```", ""]
    L += [f"## Lab partition `{LAB_PARTITION_DETAIL}`", "```", rec["slurm"]["lab_nodes"]["stdout"], "```", "",
          "## Storage", "```", rec["df"]["stdout"], "", rec["quota"]["stdout"][:3000], "```", ""]
    L += ["## GPU visibility on this host", "```", rec["gpu_visible_here"]["stdout"] or rec["gpu_visible_here"]["stderr"],
          "```", "(expected: none; this is an interactive CPU job. GPU work runs only through sbatch.)", ""]
    L += ["## Tools (read-only reuse)", ""]
    for k, v in rec["tools"].items():
        if k.startswith("_"):
            continue
        L.append(f"* {k}: {'OK' if v['exists'] else 'MISSING/unset'} `{v['path']}`")
    L += ["", "## Internet from this host (HTTP status)", ""]
    L += [f"* {u}: {c}" for u, c in rec["internet_from_this_host"].items()]
    return "\n".join(L) + "\n"


def _cmd_env(args: argparse.Namespace) -> int:
    rec = audit_env(Path(args.out_dir))
    print(f"wrote {args.out_dir}/environment_audit.{{json,md}}  (generated {rec['generated_utc']})")
    return 0


def _cmd_rules(args: argparse.Namespace) -> int:
    try:
        rules = importlib.import_module("glp1r_design.rules")
    except ModuleNotFoundError as e:
        if e.name != "glp1r_design.rules":
            raise
        print("glp1r audit rules: glp1r_design.rules not implemented yet")
        return 2
    return int(rules.cli_audit_rules(args) or 0)


def register(subparsers) -> None:
    p = subparsers.add_parser("audit", help="environment audit and live-rules audit")
    sub = p.add_subparsers(dest="audit_target", metavar="<target>")
    pe = sub.add_parser("env", help="read-only environment inventory -> reports/environment_audit.{json,md}")
    pe.add_argument("--out-dir", default=str(paths.REPORTS))
    pe.set_defaults(func=_cmd_env)
    pr = sub.add_parser("rules", help="compare live challenge rules with the archived requirements")
    pr.set_defaults(func=_cmd_rules)
    p.set_defaults(func=lambda a, _p=p: (_p.print_help(), 1)[1])

"""Receptor-template dependence of the predicted poses (`template_dependence/v1`): do the Boltz-2 poses of the 15 draft designs, and of the frozen controls,
depend on the FORCED active-state receptor-only template that every production prediction uses? Preregistered in reports/template_dependence.md (written
BEFORE any prediction of this experiment existed; this module implements exactly that document, the registered block is `EXPERIMENT` below and hashes to
`EXPERIMENT_HASH`).

    python -m glp1r_design.template_dependence plan      [--json] [--no-verify]   enumerate + verify the 18 registered GPU tasks (no side effect)
    python -m glp1r_design.template_dependence preflight [--all]                  dry-run of boltz2_predict.py per arm (writes only under tmp/tdep_preflight)
    python -m glp1r_design.template_dependence run       [--dry-run] [--only KEY..]  create runs/tasks (idempotent) + submit ONE pinned array per receptor model
    python -m glp1r_design.template_dependence finalize  [--dry-run] [--now]      submit ONE CPU collect job after the arrays ended (dependency afterany)
    python -m glp1r_design.template_dependence status    [--json]
    python -m glp1r_design.template_dependence collect                            gather + shared geometry code path + gates + receptor-arrangement metrics
    python -m glp1r_design.template_dependence analyze   [--out-dir DIR]          preregistered rules -> reports/template_dependence_*.{md,tsv}
    python -m glp1r_design.template_dependence yardstick                          arrangement spread of the prepared reference models (no prediction needed)

Design rules:
  * a SEPARATE experiment on top of `controls.py` and `controls_terminal_ext.py`: `controls.EXPERIMENT`, its hash and the frozen runs are never touched, the
    module never calls `controls.plan_jobs()` / `controls.receptor_setup()` (they rewrite a frozen template file); receptor setups go through the read-only
    `controls._receptor_setup_deposited`. Binder tables, argument builder, task creation, whole-chain gate and geometry code path are the frozen ones.
  * the `forced` arm is argument-identical to the production setting (`controls.boltz2_args`); `soft` and `none` change only the template flags.
  * cluster rules: <= 4 sbatch calls in total (counted from the intents of ledger/jobs.jsonl of recipes `tdep_*`), one array per receptor model, pinned option
    (no placement probes, no --test-only), no retry loop: a rejected / throttled call ends the attempt. Nothing of the controller or autopilot is touched.
  * stage `controls` (`schemas.NEVER_EXPORTABLE_STAGES`): nothing here can enter a ranking, a ledger merge or an export; the designs are analysis subjects.
  * every statement is about a COMPUTATIONAL pose; no affinity, no agonism and no activation of the receptor by a design is measured or inferred.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import campaign, controls as C, controls_collect as CC, controls_terminal_ext as X, evaluate as EV, paths, rules, slurm
from .common import atomic_write_json, atomic_write_text, get_logger, json_hash, read_json, seq_hash, sha256_file, sha256_text, utc_now_iso

log = get_logger("glp1r.template_dependence")

VERSION = "template_dependence/v1"
STAGE = C.STAGE                                        # "controls": never exportable
RECIPE = "tdep_boltz2"
COLLECT_RECIPE = "tdep_collect"
PREREG = "reports/template_dependence.md"
SBATCH_HARD_CAP = 4                                    # preregistration 3.2 (planned 3)
PERMITTED_ARMS = ("forced", "soft", "none")
FROZEN_EXPERIMENT_HASH = X.FROZEN_EXPERIMENT_HASH
FROZEN_RESULTS = X.FROZEN_RESULTS

# ------------------------------------------------------------------------------------------------------------------------ the registered block
# A literal, NOT recomputed from today's data: its hash must never move with the configuration. The 15 designs are embedded so that a later re-selection of
# reports/draft_submission_15.csv does not change this experiment (the CSV hash at registration is recorded for the record only).
_EXPERIMENT_JSON = r"""{
 "arms": {
  "forced": {
   "flags": [
    "--use-template",
    "--template-force",
    "--template-threshold",
    "2.0"
   ],
   "meaning": "production setting: receptor-only template forced (flat-bottom potential, upper bound 2 A)",
   "template_mode": "receptor_template_only"
  },
  "none": {
   "flags": [
    "--no-template"
   ],
   "meaning": "no template at all",
   "template_mode": "none"
  },
  "soft": {
   "flags": [
    "--use-template",
    "--no-template-force"
   ],
   "meaning": "receptor-only template given but not enforced",
   "template_mode": "receptor_template_only"
  }
 },
 "boltz2": {
  "cpus": 4,
  "diffusion_samples": 5,
  "mem": "24G",
  "recycling_steps": 3,
  "sampling_steps": 200,
  "scenario": "mature",
  "seeds": [
   201,
   202,
   203,
   204,
   205
  ],
  "threshold_A": 2.0,
  "time": "04:00:00"
 },
 "chunking": {
  "amide": 10,
  "free": 10
 },
 "controls": {
  "amide": [
   "CTRL-GLP1-7-36NH2",
   "CTRL-EXENDIN4",
   "CTRL-GLP1-9-36NH2",
   "CTRL-EXENDIN9-39",
   "CTRL-EXENDIN-P5"
  ],
  "free": [
   "CTRL-GLP1-7-37"
  ]
 },
 "decoys": {
  "models": [
   "both"
  ],
  "per_source": 2,
  "rng_seed": 20261013,
  "sources": [
   "CTRL-GLP1-7-36NH2",
   "CTRL-EXENDIN4"
  ]
 },
 "designs": [
  [
   "G1R-PEP2-87d79a76ed57",
   "IGVIDLASKFDELGDREFARRLPELLEERRRRREERERRERE"
  ],
  [
   "G1R-PEP2-3eb9ce184f67",
   "AGGLLDSVALSSALLEKKAVELFVLKRLAGVTDKTLSLEELKEIVKKL"
  ],
  [
   "G1R-PEP2-85182699022c",
   "GGEAELTFFSERSDLLERRNVRSFFSSDPNSLGARRARRRRAERERRA"
  ],
  [
   "G1R-PEP1-e37f4d9c2c5a",
   "IGLLDLSSLVGKLLDKKAIKKILDAIRSGEYKPRR"
  ],
  [
   "G1R-PEP1-defab2c10f24",
   "DAATALMEMVDEFEEIAERRGIREWLRRR"
  ],
  [
   "G1R-PEP1-e0197e2c2e6d",
   "GSAALLSLASSSYELGNKKGIKALLKKLKEGKKLS"
  ],
  [
   "G1R-PEP2-dc927d610710",
   "DVDDLQAADDLVAALERRRIRIYFRASAGDPEAIEEAKALGLEPLPGS"
  ],
  [
   "G1R-PEP2-211afce17faa",
   "GASAELEYLDLRADIGEAKAIEQFLNKRNPDPDVKFKVVKPEI"
  ],
  [
   "G1R-PEP2-03def04efd64",
   "GVSALMLLASLYSSEHPEAREAGLRRLAAFLREQAARRRAARAAAEAAAA"
  ],
  [
   "G1R-PEP1-10b6b19214aa",
   "SADTDLVAMMADVSDKRAARRFVRARREGLLGAPR"
  ],
  [
   "G1R-PEP1-998733bd1c63",
   "LELDFLSLLGSYLSGVYGGRRAVELAREAGRRRWAAA"
  ],
  [
   "G1R-PEP1-46262e4404af",
   "GAGSLSQLTSLLSSLGDRRGIRKFVERRRRGEV"
  ],
  [
   "G1R-PEP2-eeea5f273ac3",
   "SLLDFVNERDEVLERKAVEALVKRLREGVSPEARRRAAEEAA"
  ],
  [
   "G1R-PEP1-c6907dc10dc7",
   "DAADALLSLSGEFQDLKERKWLSSL"
  ],
  [
   "G1R-CMP-9018fe7eda3e",
   "SGSAELEFLNERSDLMDELAARAAVARRRVRAGDEEAKERLKEIEEKMEKIA"
  ]
 ],
 "draft_csv_sha256_16_at_registration": "7f1a1f99c2d0a82c",
 "models": {
  "6X18_active": {
   "array_concurrency": 5,
   "option": "lab_rtx3090",
   "role": "primary_active"
  },
  "7KI0_active": {
   "array_concurrency": 4,
   "option": "gpu_a5000",
   "role": "secondary_active"
  }
 },
 "positives": [
  "CTRL-GLP1-7-36NH2",
  "CTRL-GLP1-7-37",
  "CTRL-EXENDIN4"
 ],
 "rules": {
  "active_like_limit": "per model and metric max(max over the other experimental active reference models, p95 over forced-arm full-agonist structures)",
  "criteria_values_from_geometry_yaml": {
   "max_exterior_atoms": 0,
   "max_severe_overlaps": 2,
   "min_tip_contact_fraction": 0.66,
   "min_tip_containment": 0.94,
   "require_contact_class": "dual"
  },
  "decoy_max_share": 0.25,
  "domain_min_share": 0.5,
  "frame_valid_max_core_rmsd_A": 3.0,
  "g5_min_pose_matched_share": 0.9,
  "labels": [
   "NO_REFERENCE_POSE",
   "UNINFORMATIVE",
   "RETAINED_WHERE_CONTROLS_LOSE",
   "NON_DISCRIMINATING_ARM",
   "TEMPLATE_INDEPENDENT_POSE",
   "TEMPLATE_REDUCED",
   "TEMPLATE_DEPENDENT"
  ],
  "min_sequences": 3,
  "min_structures": 10,
  "pose_matched": [
   "T_DUAL",
   "T_FORWARD",
   "T_NO_EXTERIOR",
   "T_TIP_CONTACT_FRACTION",
   "T_TIP_CONTAINMENT"
  ],
  "ref_min_share": 0.5,
  "retention_margin": 0.2
 },
 "slurm": {
  "arrays": true,
  "max_sbatch_calls_total": 4,
  "placement": "pinned option per receptor model, no placement probes, no --test-only",
  "planned_sbatch_calls": 3,
  "retry_loops": false
 },
 "version": "template_dependence/v1"
}"""
EXPERIMENT: dict[str, Any] = json.loads(_EXPERIMENT_JSON)
EXPERIMENT_HASH = "e21c5c4f95f61baa6bc92969748af622495d471ab6381eac63a7298ea44442f6"

MODELS: list[str] = list(EXPERIMENT["models"])
ARMS: dict[str, dict] = EXPERIMENT["arms"]
SEEDS: list[int] = list(EXPERIMENT["boltz2"]["seeds"])
B2_SEC = {"lab_rtx3090": 74.36, "gpu_a5000": 93.36}   # seconds per binder-seed (5 samples), medians of reports/prediction_throughput.tsv (prereg 3.3); not part of the block hash
GEOMETRY_GUARD = X.GEOMETRY_GUARD


def experiment_hash() -> str:
    return json_hash(EXPERIMENT)


# ------------------------------------------------------------------------------------------------------------------------ binders and plan


def design_binders() -> list[dict]:
    out = []
    for cid, seq in EXPERIMENT["designs"]:
        out.append({"binder_id": cid, "kind": "candidate", "control_id": None, "functional_class": None, "label_inherited": False, "tier_group": "draft15",
                    "chemistry_group": "free", "sequence": seq})
    return out


def control_binder_table() -> dict[str, dict]:
    b2, _ = C.control_binders("boltz2")
    return {b["binder_id"]: b for b in b2}


def check_experiment_consistency() -> list[str]:
    """The registered block must agree with the frozen experiment it builds on and with itself. [] = consistent."""
    bad: list[str] = []
    E, X_ = C.EXPERIMENT, EXPERIMENT
    if experiment_hash() != EXPERIMENT_HASH:
        bad.append(f"EXPERIMENT hash {experiment_hash()[:12]} != registered {EXPERIMENT_HASH[:12]}")
    if C.experiment_hash() != FROZEN_EXPERIMENT_HASH:
        bad.append(f"frozen controls.EXPERIMENT hash {C.experiment_hash()[:12]} != {FROZEN_EXPERIMENT_HASH[:12]}")
    if X_["version"] != VERSION:
        bad.append("version")
    for k in ("diffusion_samples", "recycling_steps", "sampling_steps"):
        if X_["boltz2"][k] != E["boltz2"][k]:
            bad.append(f"boltz2.{k} differs from the frozen jobs")
    if X_["boltz2"]["threshold_A"] != E["boltz2"]["template"]["threshold_A"] or not E["boltz2"]["template"]["force"]:
        bad.append("forced-template threshold differs from the frozen/production setting")
    if set(SEEDS) & set(E["boltz2"]["seeds"]):
        bad.append("seeds overlap the frozen control seeds")
    for k in ("rng_seed", "per_source", "sources"):
        if X_["decoys"][k] != E["decoys"][k]:
            bad.append(f"decoys.{k} differs from the frozen decoys")
    for m in MODELS:
        if m not in E["receptor_models"]:
            bad.append(f"{m} is not a receptor model of the frozen benchmark")
    if set(ARMS) != set(PERMITTED_ARMS):
        bad.append("arms")
    tab = control_binder_table()
    for cid in X_["controls"]["free"] + X_["controls"]["amide"]:
        if cid not in tab:
            bad.append(f"control {cid} is not a runnable Boltz-2 control")
        elif tab[cid]["chemistry_group"] != ("amide" if cid in X_["controls"]["amide"] else "free"):
            bad.append(f"control {cid}: chemistry group differs from the frozen benchmark")
    for cid in X_["positives"]:
        if tab.get(cid, {}).get("functional_class") != "full_agonist":
            bad.append(f"positive {cid} is not a full agonist in controls.json")
    for cid, seq in X_["designs"]:
        if cid.split("-")[-1] != seq_hash(seq):
            bad.append(f"design {cid}: id does not match the sequence hash")
        if set(seq) - set("ACDEFGHIKLMNPQRSTVWY"):
            bad.append(f"design {cid}: non-canonical residues")
    return bad


def _setup(model: str) -> C.ReceptorSetup:
    if model in C.REPAIRS:
        raise ValueError(f"{model} needs the contiguous-template repair, which is not part of this experiment")
    return C._receptor_setup_deposited(model)


def _chunks(seq: Sequence[Any], n: int) -> list[list[Any]]:
    return [list(seq[i:i + n]) for i in range(0, len(seq), n)]


def arm_args(job: Mapping[str, Any], setup: C.ReceptorSetup) -> list[str]:
    """`controls.boltz2_args` (the frozen/production argument builder) with the template flags of the arm; for `forced` the list is identical to production
    apart from the seeds."""
    args = C.boltz2_args(job, setup)
    i = args.index("--use-template")
    frozen_block = ["--use-template", "--template-force", "--template-threshold", str(EXPERIMENT["boltz2"]["threshold_A"])]
    if args[i:i + 4] != frozen_block:
        raise ValueError(f"controls.boltz2_args layout changed: {args[i:i + 4]}")
    return args[:i] + list(ARMS[job["arm"]]["flags"]) + args[i + 4:]


def binders_tsv_text(job: Mapping[str, Any]) -> str:
    return "name\tsequence\n" + "".join(f"{b['binder_id']}\t{b['sequence']}\n" for b in job["binders"])


def plan(setups: Mapping[str, C.ReceptorSetup] | None = None) -> dict:
    """The registered job list (pure function of EXPERIMENT, controls.json, registry.json; no side effect): 18 GPU tasks."""
    tab = control_binder_table()
    decoys = C.decoy_binders()
    designs = design_binders()
    cfg = EXPERIMENT["controls"]
    free_all = designs + [tab[c] for c in cfg["free"]] + decoys
    amide_all = [tab[c] for c in cfg["amide"]]
    chunk_n = EXPERIMENT["chunking"]
    groups = [("free", c, ch) for c, ch in enumerate(_chunks(free_all, chunk_n["free"]))] + [("amide", c, ch) for c, ch in enumerate(_chunks(amide_all, chunk_n["amide"]))]
    setups = dict(setups) if setups is not None else {m: _setup(m) for m in MODELS}
    jobs: list[dict] = []
    slot = 0
    for model in MODELS:
        for arm in PERMITTED_ARMS:
            for group, k, binders in groups:
                job = {"job_key": f"td1|boltz2|{model}|{arm}|{group}|c{k}", "predictor": "boltz2", "receptor_model_id": model, "terminal_scenario": "mature",
                       "arm": arm, "chemistry_group": group, "chunk": k, "seeds": list(SEEDS), "tsv_composed": False,
                       "binders": [X._enrich(b, "mature") for b in binders], "option": EXPERIMENT["models"][model]["option"]}
                n = len(job["binders"])
                args = arm_args(job, setups[model])
                text = binders_tsv_text(job)
                job.update({"slot": slot, "task_id": f"{RECIPE}_s{SEEDS[0]}_{slot}", "n_binders": n, "n_structures": n * len(SEEDS) * EXPERIMENT["boltz2"]["diffusion_samples"],
                            "est_wall_s": round(n * len(SEEDS) * B2_SEC[job["option"]], 1), "binders_tsv": text, "binders_tsv_sha256": sha256_text(text),
                            "command_args": args, "command_args_sha256": sha256_text("\x00".join(args))})
                jobs.append(job)
                slot += 1
    return {"experiment": EXPERIMENT, "experiment_hash": experiment_hash(), "frozen_experiment_hash": C.experiment_hash(), "jobs": jobs,
            "receptor_setups": {m: dataclasses.asdict(s) for m, s in setups.items()}, "summary": plan_summary(jobs)}


def plan_summary(jobs: Sequence[Mapping[str, Any]]) -> dict:
    by_opt: dict[str, float] = {}
    for j in jobs:
        by_opt[j["option"]] = by_opt.get(j["option"], 0.0) + j["est_wall_s"]
    tot = sum(by_opt.values())
    return {"n_jobs": len(jobs), "n_structures": sum(j["n_structures"] for j in jobs), "n_binder_seeds": sum(j["n_binders"] * len(j["seeds"]) for j in jobs),
            "gpu_hours_by_option": {k: round(v / 3600, 2) for k, v in sorted(by_opt.items())}, "total_gpu_hours": round(tot / 3600, 2),
            "total_gpu_hours_x1p5": round(1.5 * tot / 3600, 2), "longest_task_min": round(max(j["est_wall_s"] for j in jobs) / 60, 1) if jobs else None}


def verify_plan(pl: Mapping[str, Any]) -> list[str]:
    """Problems (empty = the plan reproduces the registered design). Checks the structure that the preregistration fixes."""
    bad = list(check_experiment_consistency())
    jobs = pl["jobs"]
    if len(jobs) != 18:
        bad.append(f"{len(jobs)} jobs, expected 18")
    keys = [j["job_key"] for j in jobs]
    if len(set(keys)) != len(keys):
        bad.append("duplicate job keys")
    if [j["slot"] for j in jobs] != list(range(len(jobs))):
        bad.append("slots are not 0..n-1 in plan order")
    design_ids = {cid for cid, _ in EXPERIMENT["designs"]}
    for model in MODELS:
        for arm in PERMITTED_ARMS:
            js = [j for j in jobs if j["receptor_model_id"] == model and j["arm"] == arm]
            ids = [b["binder_id"] for j in js for b in j["binders"]]
            if len(ids) != 25 or len(set(ids)) != 25:
                bad.append(f"{model}/{arm}: {len(ids)} binders ({len(set(ids))} distinct), expected 25")
            if not design_ids <= set(ids):
                bad.append(f"{model}/{arm}: a design is missing")
            if not set(EXPERIMENT["positives"]) <= set(ids):
                bad.append(f"{model}/{arm}: a full agonist is missing")
            if sum(1 for i in ids if i.startswith("DECOY-")) != 4:
                bad.append(f"{model}/{arm}: decoys")
    for j in jobs:
        k = j["job_key"]
        a = j["command_args"]
        if a[a.index("--terminal-scenario") + 1] != "mature":
            bad.append(f"{k}: scenario")
        if a[a.index("--binder-cterm") + 1] != ("amide" if j["chemistry_group"] == "amide" else "free"):
            bad.append(f"{k}: --binder-cterm")
        if a[a.index("--seed") + 1:a.index("--seed") + 1 + len(SEEDS)] != [str(s) for s in SEEDS]:
            bad.append(f"{k}: seeds")
        if a[a.index("--model-id") + 1] != j["receptor_model_id"]:
            bad.append(f"{k}: --model-id")
        flags = ARMS[j["arm"]]["flags"]
        if "--no-template" in flags and ("--use-template" in a or "--template-force" in a):
            bad.append(f"{k}: the none arm must not carry a template flag")
        if j["arm"] == "soft" and ("--template-force" in a or "--no-template" in a):
            bad.append(f"{k}: soft arm flags")
        if j["arm"] == "forced" and a[a.index("--use-template"):a.index("--use-template") + 4] != ["--use-template", "--template-force", "--template-threshold", "2.0"]:
            bad.append(f"{k}: forced arm differs from the production flags")
        if j["chemistry_group"] == "amide" and any(b["binder_id"] in design_ids or b["binder_id"].startswith("DECOY-") for b in j["binders"]):
            bad.append(f"{k}: designs/decoys belong to the free group")
        if j["chemistry_group"] == "free" and any(b["binder_id"] in EXPERIMENT["controls"]["amide"] for b in j["binders"]):
            bad.append(f"{k}: an amidated control in the free group")
        tsv = [ln.split("\t") for ln in j["binders_tsv"].splitlines()[1:]]
        for (name, seq), b in zip(tsv, j["binders"]):
            if name != b["binder_id"] or seq != b["modelled_sequence"] or b["modelled_sequence"] != b["sequence"]:
                bad.append(f"{k}/{name}: binders.tsv")
            if (b["design_first_residue"], b["design_last_residue"]) != (1, len(b["sequence"])):
                bad.append(f"{k}/{name}: design span")
    return bad


# ------------------------------------------------------------------------------------------------------------------------ preflight (no GPU, no sbatch)


def preflight_job(job: Mapping[str, Any], out_root: Path, *, timeout_s: int = 180) -> dict:
    """`boltz2_predict.py ... --dry-run` through subprocess with an EXPLICIT argument list into a private directory; read the written Boltz-2 inputs and
    compare chain B with the binder sequence (+ NH2 token for the amide group) and the template block with the arm."""
    import os

    import yaml

    d = out_root / job["task_id"]
    d.mkdir(parents=True, exist_ok=True)
    tsv = d / "binders.tsv"
    atomic_write_text(tsv, job["binders_tsv"])
    args = list(job["command_args"])
    args[args.index("--binder-tsv") + 1] = str(tsv)
    args[args.index("--out-dir") + 1] = str(d / "boltz2")
    argv = [str(paths.ROOT / "envs/analysis/bin/python"), str(paths.ROOT / "scripts" / "boltz2_predict.py")] + args + ["--dry-run"]
    assert argv.count("--dry-run") == 1 and argv[-1] == "--dry-run" and isinstance(argv, list)
    env = dict(os.environ, PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cp = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, env=env, cwd=str(d))
    res: dict[str, Any] = {"task_id": job["task_id"], "job_key": job["job_key"], "arm": job["arm"], "rc": cp.returncode, "dry_run_printed": "DRY_RUN" in cp.stdout, "problems": []}
    if cp.returncode != 0 or "DRY_RUN" not in cp.stdout:
        res["problems"].append(f"dry run failed rc={cp.returncode}: {(cp.stderr or cp.stdout)[-300:]}")
        return res
    if any((d / "boltz2" / f"seed_{sd}" / "boltz").exists() and any((d / "boltz2" / f"seed_{sd}" / "boltz").iterdir()) for sd in job["seeds"]):
        res["problems"].append("a prediction directory has content: the dry run was not a dry run")
    cap = job["chemistry_group"] == "amide"
    for b in job["binders"]:
        yf = d / "boltz2" / f"seed_{job['seeds'][0]}" / "inputs" / f"{b['binder_id']}.yaml"
        if not yf.is_file():
            res["problems"].append(f"missing Boltz-2 input {yf.name}")
            continue
        doc = yaml.safe_load(yf.read_text())
        chains = {list(s.values())[0]["id"]: list(s.values())[0] for s in doc["sequences"]}
        want = b["modelled_sequence"] + ("X" if cap else "")
        if chains["B"]["sequence"] != want:
            res["problems"].append(f"{b['binder_id']}: chain B of the Boltz-2 input is not the binder sequence")
        if len(chains["A"]["sequence"]) != 409:
            res["problems"].append(f"{b['binder_id']}: receptor query has {len(chains['A']['sequence'])} residues, expected 409")
        tpl = doc.get("templates")
        if job["arm"] == "none":
            if tpl:
                res["problems"].append(f"{b['binder_id']}: the none arm has a templates block")
        elif not tpl or tpl[0].get("chain_id") != "A":
            res["problems"].append(f"{b['binder_id']}: no receptor-only template")
        elif job["arm"] == "forced" and not (tpl[0].get("force") is True and float(tpl[0].get("threshold", -1)) == float(EXPERIMENT["boltz2"]["threshold_A"])):
            res["problems"].append(f"{b['binder_id']}: forced arm without the forced template (threshold {EXPERIMENT['boltz2']['threshold_A']} A)")
        elif job["arm"] == "soft" and tpl[0].get("force") is not False:
            res["problems"].append(f"{b['binder_id']}: soft arm with a forced template")
    res["n_inputs_checked"] = len(job["binders"])
    return res


def preflight(pl: Mapping[str, Any], *, all_jobs: bool = False) -> dict:
    out_root = paths.ROOT / "tmp" / "tdep_preflight"
    jobs = pl["jobs"] if all_jobs else [next(j for j in pl["jobs"] if j["receptor_model_id"] == MODELS[0] and j["arm"] == a and j["chemistry_group"] == g and j["chunk"] == 0)
                                         for a in PERMITTED_ARMS for g in ("free", "amide")]
    res = {"utc": utc_now_iso(), "dry_runs": [preflight_job(j, out_root) for j in jobs]}
    res["ok"] = all(not r["problems"] for r in res["dry_runs"])
    return res


# ------------------------------------------------------------------------------------------------------------------------ runs / tasks / submission


def _recipe_for(jobs: Sequence[Mapping[str, Any]]) -> campaign.Recipe:
    e = EXPERIMENT["boltz2"]
    first_opt = EXPERIMENT["models"][MODELS[0]]["option"]
    raw = {"recipe_id": RECIPE, "stage": STAGE, "role": "evaluation", "backend": "boltz2",
           "resources": {"job_class": "gpu_standard", "option": first_opt, "time": e["time"], "mem": e["mem"], "cpus": e["cpus"]},
           "command": "echo base recipe of the template-dependence experiment; per-task commands are derived\n", "expected_outputs": [],
           "params": {"experiment_version": VERSION, "experiment_hash": experiment_hash(), "job_keys": sorted(j["job_key"] for j in jobs)},
           "scheduling": {"max_in_flight": 12, "active": False},
           "description": f"template_dependence ({PREREG}); tasks are created and submitted by `python -m glp1r_design.template_dependence run`, never by the controller "
                          "(active: false, no file in configs/recipes)"}
    r, errs, _ = campaign.validate_recipe(raw, source="<template_dependence>")
    if r is None:
        raise ValueError("; ".join(errs))
    return r


def _task_recipe(base: campaign.Recipe, job: Mapping[str, Any], setup: C.ReceptorSetup) -> campaign.Recipe:
    cmd = C._shell_command("boltz2_predict.py", job["command_args"])
    params = {"job_key": job["job_key"], "experiment_hash": experiment_hash(), "receptor_model_id": job["receptor_model_id"], "terminal_scenario": "mature", "arm": job["arm"],
              "chemistry_group": job["chemistry_group"], "seeds": job["seeds"], "binders_tsv_sha256": job["binders_tsv_sha256"],
              "binders": {b["binder_id"]: json_hash(b["modelled_sequence"])[:16] for b in job["binders"]}, "receptor_setup": dataclasses.asdict(setup)}
    return dataclasses.replace(base, command=cmd, expected_outputs=["boltz2/summary.json"], params=params, inputs={"receptor_cif": setup.cif})


def runs() -> dict[str, campaign.RunInfo]:
    return {r.recipe_id: r for r in campaign.list_runs() if r.stage == STAGE and r.recipe_id in (RECIPE, COLLECT_RECIPE)}


def sbatch_calls_so_far() -> int:
    """sbatch calls of the experiment recorded in ledger/jobs.jsonl: one `intent` event is written before EVERY real sbatch call (a failed call counts too)."""
    n = 0
    for ev in slurm.read_events():
        if ev.get("event") == "intent" and any(str(t.get("recipe_id", "")).startswith("tdep_") for t in ev.get("tasks", [])):
            n += 1
    return n


def _write_task_files(tdir: Path, job: Mapping[str, Any], setup: C.ReceptorSetup) -> None:
    atomic_write_text(tdir / "binders.tsv", job["binders_tsv"])
    meta = {k: v for k, v in job.items() if k not in ("binders_tsv", "command_args")}
    atomic_write_json(tdir / "job.json", {**meta, "receptor_setup": dataclasses.asdict(setup), "experiment_hash": experiment_hash(), "experiment_version": VERSION})


def run(*, dry_run: bool = False, only: Sequence[str] = (), now: float | None = None, array_concurrency: Mapping[str, int] | None = None) -> dict:
    """Create the runs/tasks (idempotent) and submit the tasks that are not done / not queued: ONE array per receptor model (pinned placement, no probes).
    A second call after a successful submission submits nothing (the duplicate guard of slurm.submit skips open tasks). A rejected or throttled sbatch ends
    the whole call (no retry loop)."""
    now = time.time() if now is None else now
    cfg = slurm.load_config()
    pl = plan()
    problems = verify_plan(pl)
    report: dict[str, Any] = {"utc": utc_now_iso(), "dry_run": dry_run, "problems": problems, "tasks": [], "runs": {}, "arrays": [], "summary": pl["summary"]}
    if problems:
        report["state"] = "refused: the plan does not reproduce the registered design"
        return report
    prior = sbatch_calls_so_far()
    report["sbatch_calls_before"] = prior
    if not dry_run:
        try:
            report["sync_ok"] = bool(slurm.sync(now=now, cfg=cfg).ok)
        except Exception as ex:                    # noqa: BLE001  (the submit guard fails closed on an unreadable queue anyway)
            report["sync_ok"] = False
            report["sync_error"] = f"{type(ex).__name__}: {ex}"[:300]
    conc = {m: int(EXPERIMENT["models"][m]["array_concurrency"]) for m in MODELS}
    conc.update(array_concurrency or {})
    all_jobs = pl["jobs"]
    base = _recipe_for(all_jobs)
    rhash = campaign.recipe_task_hash(base)
    run_info = C._find_run(base.recipe_id, rhash)
    if run_info is None and not dry_run:
        run_info = campaign.create_run(base, rhash, now)
        ctl = run_info.dir / "controls"
        ctl.mkdir(exist_ok=True)
        atomic_write_json(ctl / "plan.json", {**{k: v for k, v in pl.items() if k != "jobs"}, "jobs": [{k: v for k, v in j.items() if k != "command_args"} for j in all_jobs],
                                              "run_id": run_info.run_id, "created_utc": utc_now_iso(), "preregistration": PREREG, "experiment_version": VERSION})
    report["runs"]["boltz2"] = run_info.run_id if run_info else "(would be created)"
    existing = campaign.list_tasks(run_info) if run_info else {}
    by_key = {t.spec.get("params", {}).get("job_key"): t for t in existing.values()}
    stop = False
    for model in MODELS:
        if stop:
            break
        jobs = [j for j in all_jobs if j["receptor_model_id"] == model and (not only or any(o in j["job_key"] for o in only))]
        to_submit: list[dict] = []
        for job in jobs:
            setup = C.ReceptorSetup(**pl["receptor_setups"][model])
            t = by_key.get(job["job_key"])
            entry: dict[str, Any] = {"job_key": job["job_key"], "n_binders": job["n_binders"], "task_id": job["task_id"], "arm": job["arm"], "model": model}
            if t is None and not dry_run:
                t = campaign.create_task(_task_recipe(base, job, setup), run_info, job["slot"], now=now, seed=job["seeds"][0])
                _write_task_files(t.dir, job, setup)
            if t is None:
                entry["state"] = "would_create"
                report["tasks"].append(entry)
                to_submit.append({"task_id": job["task_id"], "task_dir": str(paths.RUNS / "(would be created)" / job["task_id"]), "run_id": report["runs"]["boltz2"],
                                  "recipe_id": base.recipe_id, "stage": STAGE, "family": None, "backend": "boltz2", "role": "evaluation", "attempt": 1})
                continue
            entry.update({"task_id": t.task_id, "task_dir": str(t.dir)})
            if t.task_id != job["task_id"]:
                entry["state"] = "task_id_mismatch"
                report["tasks"].append(entry)
                report["state"] = "refused: an existing task has a different id than the registered slot"
                stop = True
                continue
            if (t.dir / "binders.tsv").is_file() and sha256_file(t.dir / "binders.tsv") != job["binders_tsv_sha256"]:
                entry["state"] = "binders_tsv_changed"
                report["tasks"].append(entry)
                report["state"] = "refused: binders.tsv of an existing task differs from the registered table"
                stop = True
                continue
            if campaign.done_valid(t.dir, t.spec["signature"]):
                entry["state"] = "done"
            else:
                entry["state"] = "to_submit"
                to_submit.append({"task_id": t.task_id, "task_dir": str(t.dir), "run_id": run_info.run_id, "recipe_id": base.recipe_id, "stage": STAGE, "family": None,
                                  "backend": "boltz2", "role": "evaluation", "attempt": 1})
            report["tasks"].append(entry)
        if stop or not to_submit:
            continue
        if prior + len(report["arrays"]) + 1 > SBATCH_HARD_CAP:
            report["state"] = f"refused: the hard cap of {SBATCH_HARD_CAP} sbatch calls would be exceeded"
            break
        e = EXPERIMENT["boltz2"]
        res = slurm.resolve_resources("gpu_standard", option=EXPERIMENT["models"][model]["option"], overrides={"time": e["time"], "mem": e["mem"], "cpus": e["cpus"]}, cfg=cfg)
        multi = len(to_submit) > 1
        try:
            sr = slurm.submit(res, tasks=to_submit, as_array=multi, array_concurrency=conc[model] if multi else None, dry_run=dry_run, now=now, cfg=cfg)
        except slurm.SubmitError as ex:
            report["arrays"].append({"model": model, "state": "submit_error", "error": str(ex)[:400]})
            report["state"] = "submit_error: no retry (a rejected call counts against the budget)"
            stop = True
            continue
        report["arrays"].append({"model": model, "state": "dry_run" if dry_run else ("submitted" if sr.job_id else "skipped"), "job_id": sr.job_id, "array": sr.array,
                                 "n_tasks": len(sr.task_ids), "skipped": sr.skipped, "job_name": sr.job_name, "option": res.option, "partitions": list(res.partitions),
                                 "time": slurm.format_time(res.time_s), "mem_mb": res.mem_mb, "cpus": res.cpus, "sbatch_args": sr.args if dry_run else None})
        for t_ in report["tasks"]:
            if t_["task_id"] in sr.skipped:
                t_["state"] = "skipped: " + sr.skipped[t_["task_id"]]
            elif t_["task_id"] in sr.task_ids and t_["state"] in ("to_submit", "would_create"):
                t_["state"] = "dry_run" if dry_run else "submitted"
                t_["job_id"] = sr.job_id
    report["sbatch_calls_after"] = sbatch_calls_so_far()
    report.setdefault("state", "ok")
    return report


COLLECT_COMMAND = ("export PYTHONNOUSERSITE=1\nPY={py}\n\"$PY\" -m glp1r_design.template_dependence collect && echo '{{\"ok\": true}}' > collect_ok.json\n")


def finalize(*, dry_run: bool = False, wait_for_jobs: bool = True, now: float | None = None) -> dict:
    """Submit ONE CPU task (`collect`) after the array jobs ended (dependency afterany: a failed GPU task still lets the collect run and show the failure)."""
    now = time.time() if now is None else now
    cfg = slurm.load_config()
    rs = runs()
    out: dict[str, Any] = {"dry_run": dry_run, "runs": {k: v.run_id for k, v in rs.items()}}
    if RECIPE not in rs and wait_for_jobs:
        out["state"] = "refused: the experiment run does not exist yet (run `run` first)"
        return out
    task_ids, undone = [], []
    if RECIPE in rs:
        for t in campaign.list_tasks(rs[RECIPE]).values():
            task_ids.append(t.task_id)
            if not campaign.done_valid(t.dir, t.spec["signature"]):
                undone.append(t.task_id)
    open_ids, idle = X._open_job_ids(task_ids)
    never_submitted = [t for t in undone if t in idle]
    out.update({"n_tasks": len(task_ids), "n_open_jobs": len(open_ids), "open_job_ids": open_ids, "undone_without_open_job": never_submitted})
    if wait_for_jobs and never_submitted and not open_ids:
        out["state"] = "refused: tasks are neither done nor queued (submit/repair them first, or pass --now to collect what exists)"
        return out
    dep = ("afterany:" + ":".join(open_ids)) if (open_ids and wait_for_jobs) else None
    out["dependency"] = dep
    raw = {"recipe_id": COLLECT_RECIPE, "stage": STAGE, "role": "analysis", "backend": "analysis",
           "resources": {"job_class": "cpu_standard", "time": "06:00:00", "mem": "32G", "cpus": 8},
           "command": COLLECT_COMMAND.format(py=C._q(str(paths.ROOT / "envs/analysis/bin/python"))), "expected_outputs": ["collect_ok.json"],
           "params": {"experiment_hash": experiment_hash()}, "scheduling": {"max_in_flight": 1, "active": False},
           "description": "collect of template_dependence (CPU; geometry + gates + receptor arrangement, no statistics); never run by the controller"}
    r, errs, _ = campaign.validate_recipe(raw, source="<template_dependence-collect>")
    if r is None:
        raise ValueError("; ".join(errs))
    if dry_run:
        out["state"] = "dry_run"
        return out
    if sbatch_calls_so_far() + 1 > SBATCH_HARD_CAP:
        out["state"] = f"refused: the hard cap of {SBATCH_HARD_CAP} sbatch calls would be exceeded"
        return out
    rhash = campaign.recipe_task_hash(r)
    run_info = C._find_run(r.recipe_id, rhash) or campaign.create_run(r, rhash, now)
    k = len(campaign.list_tasks(run_info))
    t = campaign.create_task(r, run_info, k, now=now, seed=k)
    res = slurm.resolve_resources("cpu_standard", overrides={"time": "06:00:00", "mem": "32G", "cpus": 8}, cfg=cfg)
    try:
        sr = slurm.submit(res, tasks=[{"task_id": t.task_id, "task_dir": str(t.dir), "run_id": run_info.run_id, "recipe_id": r.recipe_id, "stage": STAGE, "family": None,
                                       "backend": "analysis", "role": "analysis", "attempt": 1}], dependency=dep, now=now, cfg=cfg)
    except slurm.SubmitError as ex:
        out.update({"state": "submit_error: no retry", "error": str(ex)[:400], "task_id": t.task_id})
        return out
    out.update({"state": "submitted" if sr.job_id else "skipped", "task_id": t.task_id, "run_id": run_info.run_id, "job_id": sr.job_id, "skipped": sr.skipped})
    return out


def status() -> list[dict]:
    table = slurm.load_table()
    rows = []
    rs = runs()
    if RECIPE not in rs:
        return rows
    for t in campaign.list_tasks(rs[RECIPE]).values():
        st = "done" if campaign.done_valid(t.dir, t.spec["signature"]) else ("failed" if (t.dir / "FAILED.json").exists() else "not_done")
        es = table.entries_for_task(t.task_id)
        last = es[-1] if es else None
        rows.append({"run_id": rs[RECIPE].run_id, "task_id": t.task_id, "job_key": t.spec.get("params", {}).get("job_key"), "state": st,
                     "slurm_job": last.job_key if last else None, "slurm_open": (not last.done) if last else None})
    return rows


# ------------------------------------------------------------------------------------------------------------------------ receptor arrangement metrics


def _kabsch(P, Q):
    from .structures import kabsch

    return kabsch(P, Q)


def _rmsd_under(R, t, P, Q) -> float:
    import numpy as np

    return float(np.sqrt(np.mean(np.sum((np.asarray(P) @ R.T + t - np.asarray(Q)) ** 2, axis=1))))


def _angle_deg(R) -> float:
    import numpy as np

    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


ARRANGEMENT_COLS = ["rec_core_rmsd_A", "rec_all_rmsd_A", "rec_tm_rmsd_A", "rec_ecd_internal_rmsd_A", "rec_ecd_shift_A", "rec_ecd_rot_deg", "rec_n_all", "rec_n_core",
                    "rec_n_tm", "rec_n_ecd"]


def arrangement_metrics(qpos: Mapping[int, Any], ref, *, min_core: int = 20) -> dict:
    """Receptor displacement of a query receptor (UniProt position -> C-alpha xyz in the query's own frame) relative to the reference model `ref`
    (geometry.ReferenceModel), all over positions resolved in both. Missing quantities are None (never 0).
      rec_core_rmsd_A         RMSD over the TMD-core positions after their own superposition (= geom_align_rmsd_A)
      rec_all_rmsd_A          RMSD over ALL matched positions after the optimal superposition on all of them
      rec_tm_rmsd_A           RMSD over the TM1-TM7 positions under the CORE transform (shape change of the whole bundle)
      rec_ecd_internal_rmsd_A RMSD of the ECD alone after superposing the ECD alone (ECD fold integrity)
      rec_ecd_shift_A         distance between the centroids of the ECD C-alpha under the core transform and in the reference (ECD position relative to the TMD)
      rec_ecd_rot_deg         rotation angle of the Kabsch rotation that superposes the core-transformed ECD onto the reference ECD (ECD orientation relative to the TMD)"""
    import numpy as np

    out: dict[str, Any] = {c: None for c in ARRANGEMENT_COLS}
    shared = sorted(p for p in qpos if p in ref.ca_by_pos)
    out["rec_n_all"] = len(shared)
    if len(shared) < 3:
        return out
    Pa = np.array([qpos[p] for p in shared], float)
    Qa = np.array([ref.ca_by_pos[p] for p in shared], float)
    out["rec_all_rmsd_A"] = _kabsch(Pa, Qa)[2]
    core = [p for p in ref.tmd_core_positions if p in qpos and p in ref.ca_by_pos]
    out["rec_n_core"] = len(core)
    if len(core) < max(3, min_core):
        return out
    Rc, tc, rc = _kabsch(np.array([qpos[p] for p in core], float), np.array([ref.ca_by_pos[p] for p in core], float))
    out["rec_core_rmsd_A"] = rc
    tm = [p for p in shared if (ref.domain_of(p) or "").startswith("TM")]
    out["rec_n_tm"] = len(tm)
    if len(tm) >= 3:
        out["rec_tm_rmsd_A"] = _rmsd_under(Rc, tc, [qpos[p] for p in tm], [ref.ca_by_pos[p] for p in tm])
    ecd = [p for p in shared if ref.domain_of(p) == "ECD"]
    out["rec_n_ecd"] = len(ecd)
    if len(ecd) >= 3:
        Pe = np.array([qpos[p] for p in ecd], float) @ Rc.T + tc
        Qe = np.array([ref.ca_by_pos[p] for p in ecd], float)
        Re, _te, re_ = _kabsch(Pe, Qe)
        out["rec_ecd_internal_rmsd_A"] = re_
        out["rec_ecd_shift_A"] = float(np.linalg.norm(Pe.mean(0) - Qe.mean(0)))
        out["rec_ecd_rot_deg"] = _angle_deg(Re)
    return {k: (None if v is None else (float(v) if isinstance(v, (float, int)) and k not in ("rec_n_all", "rec_n_core", "rec_n_tm", "rec_n_ecd") else v)) for k, v in out.items()}


def structure_arrangement(args: tuple[str, str, int, int]) -> dict:
    """(structure path, reference model id, design first, design last) -> arrangement metrics of the receptor chain (module-level so a Pool can map it)."""
    from . import geometry as G

    path, model, a, b = args
    try:
        ref = G.get_reference(model)
        cx = G.load_complex(path, "auto", "rest", reference=ref, receptor_numbering="auto", design_first_residue=a, design_last_residue=b)
        ca = cx.receptor.ca_xyz()
        qpos = {int(cx.receptor_uniprot[i]): ca[i] for i in range(cx.receptor.n_res) if cx.receptor_uniprot[i] > 0 and bool((ca[i] == ca[i]).all())}
        return arrangement_metrics(qpos, ref, min_core=int(G.load_params()["alignment.min_core_residues"]))
    except Exception as ex:      # noqa: BLE001 -- a structure that cannot be measured is a null row, listed by the caller
        return {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}


def reference_qpos(model_id: str) -> dict[int, Any]:
    from . import geometry as G

    return dict(G.get_reference(model_id).ca_by_pos)


YARDSTICK_METRICS = ("rec_tm_rmsd_A", "rec_ecd_shift_A", "rec_ecd_rot_deg", "rec_ecd_internal_rmsd_A")
ACTIVE_MODELS = ("6X18_active", "7KI0_active", "7S1M_active", "7RGP_active")
CONTEXT_MODELS = ("6LN2_inactive", "5NX2_unknown")


def reference_yardstick(model: str, others: Sequence[str] | None = None) -> dict[str, dict]:
    """The arrangement metrics of every other prepared reference model against `model` (reference structures only; no prediction): {other: metrics}."""
    from . import geometry as G

    ref = G.get_reference(model)
    out = {}
    for o in (others if others is not None else [m for m in ACTIVE_MODELS + CONTEXT_MODELS if m != model]):
        try:
            out[o] = arrangement_metrics(reference_qpos(o), ref)
        except Exception as ex:      # noqa: BLE001
            out[o] = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
    return out


# ------------------------------------------------------------------------------------------------------------------------ collect


def strata_geometry(rows: Sequence[Mapping[str, Any]], out_root: Path) -> dict[str, Path]:
    """One evaluate.run_geometry call per (receptor model, arm) stratum: states, models and template modes are never mixed (the arm is part of the stratum)."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["receptor_model_id"], r["arm"]), []).append(dict(r))
    outs: dict[str, Path] = {}
    cols = ["cand_id", "prediction_id", "structure_path", "receptor_model_id", "receptor_state", "receptor_chain", "designed_chain", "receptor_numbering",
            "receptor_construct", "terminal_scenario", "template_mode", "seed", "design_first_residue", "design_last_residue"]
    for (model, arm), rs in sorted(groups.items()):
        name = f"boltz2__{model}__{arm}"
        d = out_root / "geometry" / name
        d.mkdir(parents=True, exist_ok=True)
        man = d / "manifest.tsv"
        mrows = [{"cand_id": r["binder_id"], "prediction_id": r["prediction_id"], "structure_path": r["structure_path"], "receptor_model_id": model, "receptor_state": r["receptor_state"],
                  "receptor_chain": r["receptor_chain"], "designed_chain": r["designed_chain"], "receptor_numbering": "auto", "receptor_construct": model,
                  "terminal_scenario": "mature", "template_mode": ARMS[arm]["template_mode"], "seed": r["replicate"], "design_first_residue": r["design_first_residue"],
                  "design_last_residue": r["design_last_residue"]} for r in rs]
        CC.write_tsv(man, mrows, cols)
        rc = EV.run_geometry(man, d, state=rs[0]["receptor_state"], reference_model=model, write_mechanism=False)
        if rc != 0:
            log.error("geometry stratum %s returned %s", name, rc)
        outs[name] = d
    return outs


def gather(run_info: campaign.RunInfo) -> tuple[list[dict], list[dict]]:
    """Rows and failures of all tasks (frozen-path gather of the extension: whole-chain gate G1 on every structure), relabelled with the arm."""
    rows, fails = X.gather_ext(run_info, "boltz2")
    for r in rows:
        key = str(r["job_key"]).split("|")
        arm = key[3]
        r["arm"] = arm
        r["chunk"] = key[5]
        r["template_mode"] = ARMS[arm]["template_mode"]
        r["extension_version"] = VERSION
        r["prediction_id"] = f"{r['binder_id']}__boltz2__{r['receptor_model_id']}__mature__{arm}__s{r['seed']}__m{r['rank']}"
    return rows, fails


def condition_qc(plan_jobs: Sequence[Mapping[str, Any]], table, fails: Sequence[Mapping[str, Any]]):
    """One row per (receptor model, arm): planned vs obtained structures, positives, completeness (G4), receptor core drift (descriptive)."""
    import numpy as np
    import pandas as pd

    samples = EXPERIMENT["boltz2"]["diffusion_samples"]
    pos = set(EXPERIMENT["positives"])
    cond: dict[tuple, dict] = {}
    for j in plan_jobs:
        c = cond.setdefault((j["receptor_model_id"], j["arm"]), {"planned": 0, "planned_pos": 0})
        per = len(j["seeds"]) * samples
        c["planned"] += len(j["binders"]) * per
        c["planned_pos"] += sum(1 for b in j["binders"] if b["binder_id"] in pos) * per
    rows = []
    for (model, arm), c in sorted(cond.items()):
        sub = table[(table.receptor_model_id == model) & (table.arm == arm)] if len(table) else table
        ok = sub[sub["gate_pass"]] if len(sub) else sub
        p = ok[ok.binder_id.isin(pos)] if len(ok) else ok
        comp = (len(p) / c["planned_pos"]) if c["planned_pos"] else None
        med = float(np.nanmedian(ok["geom_align_rmsd_A"].astype(float))) if len(ok) else None
        rows.append({"receptor_model_id": model, "arm": arm, "n_planned_structures": c["planned"], "n_planned_positive_structures": c["planned_pos"], "n_structures": int(len(sub)),
                     "n_gate_pass": int(len(ok)), "n_positive_gate_pass": int(len(p)), "positive_completeness": (round(comp, 4) if comp is not None else None),
                     "incomplete": bool(comp is not None and comp < X.MIN_POSITIVE_COMPLETENESS), "median_core_drift_A": med})
    return pd.DataFrame(rows)


def collect(*, workers: int = 8) -> dict:
    """Gather, shared geometry code path, gates, receptor-arrangement metrics. Writes ONLY under runs/<run>/controls/. No statistic."""
    import pandas as pd

    rs = runs()
    if RECIPE not in rs:
        raise SystemExit("no experiment run found: run `python -m glp1r_design.template_dependence run` first")
    run_info = rs[RECIPE]
    out = CC.controls_dir(run_info)
    plan_jobs = read_json(run_info.dir / "controls" / "plan.json")["jobs"]
    rows, fails = gather(run_info)
    cols = X.EXT_ID_COLS + ["arm", "chunk", "receptor_chain", "designed_chain", "design_first_residue", "design_last_residue"] + CC.PRED_COLS
    CC.write_tsv(out / "predictions_index.tsv", rows, cols)
    geom_dirs = strata_geometry(rows, out) if rows else {}
    merged, _g = CC.merge_structures(rows, geom_dirs)
    g2: list[dict] = []
    arr_fail: list[dict] = []
    if len(merged):
        merged, g2 = X.apply_gates(merged)
        jobs_args = [(str(r.structure_path), str(r.receptor_model_id), int(r.design_first_residue), int(r.design_last_residue)) for r in merged.itertuples()]
        if workers > 1 and len(jobs_args) > 8:
            from multiprocessing import Pool

            with Pool(workers) as pool:
                arr = pool.map(structure_arrangement, jobs_args, chunksize=16)
        else:
            arr = [structure_arrangement(a) for a in jobs_args]
        adf = pd.DataFrame([{c: a.get(c) for c in ARRANGEMENT_COLS} for a in arr])
        for i, a in enumerate(arr):
            if "error" in a:
                arr_fail.append({"run_id": run_info.run_id, "prediction_id": merged.iloc[i]["prediction_id"], "reason": "arrangement_failed", "detail": a["error"]})
        merged = pd.concat([merged.reset_index(drop=True), adf], axis=1)
        merged.to_csv(out / "results_structures.tsv", sep="\t", index=False)
    gf = CC.geometry_failures(geom_dirs)
    qc = condition_qc(plan_jobs, merged if len(merged) else pd.DataFrame(), fails)
    qc.to_csv(out / "conditions_qc.tsv", sep="\t", index=False)
    guard = X.geometry_guard()
    n_nogeom = int(merged["geom_reference_model_id"].isna().sum()) if len(merged) and "geom_reference_model_id" in merged else 0
    all_fail = fails + g2 + arr_fail + [{"stage": "geometry", **x} for x in gf]
    CC.write_tsv(out / "failures.tsv", all_fail, sorted({k for r in all_fail for k in r} | {"reason"}))
    summary = {"utc": utc_now_iso(), "experiment_version": VERSION, "experiment_hash": experiment_hash(), "frozen_experiment_hash": C.experiment_hash(), "run_id": run_info.run_id,
               "n_structures": len(rows), "n_gate_pass": int(merged["gate_pass"].sum()) if len(merged) else 0, "n_failures_gather": len(fails), "n_failures_mask_gate": len(g2),
               "n_failures_geometry": len(gf), "n_failures_arrangement": len(arr_fail), "n_without_geometry": n_nogeom, "geometry_strata": sorted(geom_dirs), "geometry_guard": guard,
               "n_conditions_incomplete": int(qc["incomplete"].sum()) if len(qc) else 0, "module_sha256": sha256_file(Path(__file__)), "preregistration": PREREG,
               "note": "no statistic is computed here; gate columns and conditions_qc.tsv are inputs of the analysis stage"}
    atomic_write_json(out / "collect_summary.json", summary)
    return summary


# ------------------------------------------------------------------------------------------------------------------------ analysis (preregistered rules, sections 5-7)

RULES = EXPERIMENT["rules"]


def _truth(s):
    import pandas as pd

    return s.map(lambda v: True if str(v).strip().lower() == "true" else (False if str(v).strip().lower() == "false" else None)).astype("object")


def geometry_criteria() -> dict[str, Any]:
    import yaml

    return dict(yaml.safe_load((paths.CONFIGS / "geometry.yaml").read_text())["criteria"])


def alignment_max_core_rmsd() -> float:
    import yaml

    return float(yaml.safe_load((paths.CONFIGS / "geometry.yaml").read_text())["alignment"]["max_core_rmsd_A"])


def class_of(row_kind: str, functional_class: Any) -> str:
    if row_kind == "candidate":
        return "design"
    if row_kind == "decoy":
        return "decoy"
    fc = "" if functional_class is None or (isinstance(functional_class, float) and math.isnan(functional_class)) else str(functional_class)
    return fc or "other"


def add_flags(df, crit: Mapping[str, Any] | None = None, align_max: float | None = None, *, tip_fraction: float | None = None, containment: float | None = None):
    """Per-structure flags from RAW columns (never the stored geom_crit_* producer flags). Pose-matched = the five non-overlap criteria; frame-valid = the
    TMD core follows the reference frame; retained = both. Not evaluable (missing raw value) -> False for the criterion and recorded in `evaluable`."""
    import numpy as np
    import pandas as pd

    crit = dict(crit or geometry_criteria())
    am = alignment_max_core_rmsd() if align_max is None else align_max
    tf = float(crit["min_tip_contact_fraction"] if tip_fraction is None else tip_fraction)
    tc = float(crit["min_tip_containment"] if containment is None else containment)
    d = df.copy()
    num = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)  # noqa: E731
    d["t_dual"] = d["geom_contact_class"].astype(str).eq(str(crit["require_contact_class"])) & d["geom_contact_class"].notna()
    rev = _truth(d["geom_reverse_orientation"]) if "geom_reverse_orientation" in d else pd.Series([None] * len(d), index=d.index)
    d["t_forward"] = rev.map(lambda v: v is False).astype(bool)
    ex = num("geom_mem_atoms_exterior_n")
    d["t_no_exterior"] = (ex <= float(crit["max_exterior_atoms"])).fillna(False)
    d["t_tip_contact"] = (num("geom_tip_contact_fraction") >= tf).fillna(False)
    d["t_tip_contain"] = (num("geom_tip_containment") >= tc).fillna(False)
    d["t_no_overlap"] = (num("geom_n_severe_overlaps") <= float(crit["max_severe_overlaps"])).fillna(False)
    d["pose_matched"] = d[["t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain"]].all(axis=1)
    # a raw value that could not be measured is never a pass; it is counted so that a measurement failure is not mistaken for a lost pose
    d["evaluable"] = (d["geom_contact_class"].notna() & rev.map(lambda v: v is not None).astype(bool) & ex.notna() & num("geom_tip_contact_fraction").notna()
                      & num("geom_tip_containment").notna()).astype(bool)
    ok = _truth(d["geom_align_ok"]) if "geom_align_ok" in d else pd.Series([None] * len(d), index=d.index)
    d["frame_valid"] = ok.map(lambda v: v is True).astype(bool) & (num("geom_align_rmsd_A") <= am).fillna(False)
    d["retained"] = d["pose_matched"] & d["frame_valid"]
    d["cls"] = [class_of(k, f) for k, f in zip(d["kind"], d["functional_class"])]
    return d


def wilson(k: int, n: int) -> tuple[float, float] | None:
    return rules.wilson_interval(int(k), int(n))


def _share(sub, col: str = "retained") -> tuple[int, int, float | None]:
    n = len(sub)
    k = int(sub[col].sum()) if n else 0
    return k, n, (k / n if n else None)


def arm_status(d, model: str, arm: str, params: Mapping[str, Any]) -> dict:
    """Rules A1-A3 of the preregistration for one (receptor model, arm) condition. `d` has the flags of add_flags and only gate-passing rows."""
    pos = set(EXPERIMENT["positives"])
    sub = d[(d.receptor_model_id == model) & (d.arm == arm)]
    P = sub[sub.binder_id.isin(pos)]
    D = sub[sub.cls == "decoy"]
    col = "retained"
    kP, nP, sP = _share(P, col)
    kD, nD, sD = _share(D, col)
    seqs = int(P[P[col]].binder_id.nunique()) if nP else 0
    informative = bool(nP and sP >= params["domain_min_share"] and kP >= params["min_structures"] and seqs >= params["min_sequences"])
    discriminating = bool(nD and sD < params["decoy_max_share"])
    pm_k, _, pm_s = _share(P, "pose_matched")
    status = ("INFORMATIVE" if discriminating else "NON_DISCRIMINATING") if informative else "UNINFORMATIVE"
    if nP == 0:
        status = "NO_DATA"
    out = {"receptor_model_id": model, "arm": arm, "n_not_evaluable_structures": int((~sub["evaluable"]).sum()) if len(sub) else 0, "n_positive_structures": nP, "n_positive_retained": kP, "share_positive_retained": sP, "positive_sequences_with_retained": seqs,
           "share_positive_pose_matched": pm_s, "share_positive_frame_valid": _share(P, "frame_valid")[2], "n_decoy_structures": nD, "n_decoy_retained": kD,
           "share_decoy_retained": sD, "informative": informative, "discriminating": discriminating, "status": status}
    if arm == "forced":
        out["g5_reference_reproduced"] = bool(nP and pm_s is not None and pm_s >= RULES["g5_min_pose_matched_share"])
    return out


def candidate_label(r_f: float | None, r_a: float | None, status: str, params: Mapping[str, Any]) -> str:
    """Preregistered section 6 labels for a (candidate, model, test arm)."""
    if r_f is None or r_a is None:
        return "NO_DATA"
    if r_f < params["ref_min_share"]:
        return "NO_REFERENCE_POSE"
    if status in ("UNINFORMATIVE", "NO_DATA"):
        return "RETAINED_WHERE_CONTROLS_LOSE" if r_a >= params["domain_min_share"] else "UNINFORMATIVE"
    if status == "NON_DISCRIMINATING":
        return "NON_DISCRIMINATING_ARM"
    if r_a >= params["domain_min_share"]:
        return "TEMPLATE_INDEPENDENT_POSE" if r_a >= r_f - params["retention_margin"] - 1e-12 else "TEMPLATE_REDUCED"
    return "TEMPLATE_DEPENDENT"


def default_params() -> dict:
    return {"domain_min_share": RULES["domain_min_share"], "min_structures": RULES["min_structures"], "min_sequences": RULES["min_sequences"], "decoy_max_share": RULES["decoy_max_share"],
            "retention_margin": RULES["retention_margin"], "ref_min_share": RULES["ref_min_share"], "tip_fraction": None, "containment": None, "basis": "all"}


CAND_COLS = ["cand_id", "receptor_model_id", "arm", "n_structures", "n_retained", "share_retained", "share_used_for_label", "wilson_lo", "wilson_hi", "seed_share_min",
             "seed_share_max", "share_pose_matched", "share_frame_valid", "share_pose_given_frame_valid", "share_receptor_active_like", "share_retained_with_receptor_state",
             "reference_share_forced", "arm_status", "label", "median_iptm", "median_ipsae_min", "median_tip_depth_res1to3_A"]


def candidate_table(d, params: Mapping[str, Any]):
    """Rows per (design, receptor model, arm in forced/soft/none) with shares, intervals and the preregistered label (test arms only)."""
    import numpy as np
    import pandas as pd

    status = {(m, a): arm_status(d, m, a, params) for m in sorted(d.receptor_model_id.unique()) for a in PERMITTED_ARMS if len(d[(d.receptor_model_id == m) & (d.arm == a)])}
    base_col = "retained"
    rows = []
    for (model, cid), g in d[d.cls == "design"].groupby(["receptor_model_id", "binder_id"]):
        shares = {}
        for arm in PERMITTED_ARMS:
            ga = g[g.arm == arm]
            if params.get("basis") == "frame_valid":
                ga_use = ga[ga.frame_valid]
                k, n, s = _share(ga_use, "pose_matched")
            else:
                k, n, s = _share(ga, base_col)
            shares[arm] = (k, n, s, ga)
        for arm in PERMITTED_ARMS:
            k, n, s, ga = shares[arm]
            w = wilson(k, n) if n else None
            seed_sh = ga.groupby("seed")[base_col].mean() if len(ga) else pd.Series(dtype=float)
            r_f = shares["forced"][2]
            st = status.get((model, arm), {"status": "NO_DATA"})
            lab = "REFERENCE" if arm == "forced" else candidate_label(r_f, s, st["status"], params)
            rows.append({"cand_id": cid, "receptor_model_id": model, "arm": arm, "n_structures": len(ga), "n_retained": int(ga[base_col].sum()) if len(ga) else 0,
                         "share_retained": (ga[base_col].mean() if len(ga) else None), "share_used_for_label": s, "wilson_lo": (w[0] if w else None), "wilson_hi": (w[1] if w else None),
                         "seed_share_min": float(seed_sh.min()) if len(seed_sh) else None, "seed_share_max": float(seed_sh.max()) if len(seed_sh) else None,
                         "share_pose_matched": (ga.pose_matched.mean() if len(ga) else None), "share_frame_valid": (ga.frame_valid.mean() if len(ga) else None),
                         "share_pose_given_frame_valid": (ga[ga.frame_valid].pose_matched.mean() if len(ga[ga.frame_valid]) else None),
                         "share_receptor_active_like": (ga["active_like"].mean() if "active_like" in ga and len(ga) else None),
                         "share_retained_with_receptor_state": ((ga.retained & ga.active_like).mean() if "active_like" in ga and len(ga) else None),
                         "reference_share_forced": r_f, "arm_status": st["status"], "label": lab,
                         "median_iptm": float(np.nanmedian(pd.to_numeric(ga.pred_iptm, errors="coerce"))) if len(ga) else None,
                         "median_ipsae_min": float(np.nanmedian(pd.to_numeric(ga.pred_ipsae_min, errors="coerce"))) if len(ga) else None,
                         "median_tip_depth_res1to3_A": float(np.nanmedian(pd.to_numeric(ga.geom_tip_depth_res1to3_A, errors="coerce"))) if len(ga) else None})
    return pd.DataFrame(rows, columns=CAND_COLS), status


def add_active_like(d, yard: Mapping[str, Mapping[str, float]]):
    """`active_like` = frame-valid AND TM-bundle RMSD, ECD shift, ECD rotation each <= the per-model yardstick (prereg 5)."""
    import pandas as pd

    d = d.copy()
    ok = d["frame_valid"].copy()
    for m in ("rec_tm_rmsd_A", "rec_ecd_shift_A", "rec_ecd_rot_deg"):
        lim = d["receptor_model_id"].map(lambda x: yard.get(x, {}).get(m, float("nan")))
        ok &= (pd.to_numeric(d[m], errors="coerce") <= lim).fillna(False)
    d["active_like"] = ok
    return d


def yardstick_limits(d, ref_yard: Mapping[str, Mapping[str, Mapping[str, float]]]) -> dict[str, dict[str, float]]:
    """Per model and metric: max( max over the other experimental ACTIVE models, p95 over the forced-arm full-agonist structures of this experiment )."""
    import numpy as np
    import pandas as pd

    out: dict[str, dict[str, float]] = {}
    pos = set(EXPERIMENT["positives"])
    for model in sorted(d.receptor_model_id.unique()):
        out[model] = {}
        F = d[(d.receptor_model_id == model) & (d.arm == "forced") & d.binder_id.isin(pos)]
        for m in ("rec_tm_rmsd_A", "rec_ecd_shift_A", "rec_ecd_rot_deg"):
            active = [v.get(m) for o, v in ref_yard.get(model, {}).items() if o in ACTIVE_MODELS and v.get(m) is not None]
            p95 = float(np.nanpercentile(pd.to_numeric(F[m], errors="coerce"), 95)) if len(F) and F[m].notna().any() else float("nan")
            cands = [x for x in active + [p95] if x == x]
            out[model][m] = max(cands) if cands else float("nan")
    return out


def iptm_discrimination(d) -> list[dict]:
    """Seed-level AUC of ipTM (rank-0 structure per seed by 0.8 ipTM + 0.2 pTM) between the literature controls and the decoys, per model and arm."""
    import numpy as np
    import pandas as pd

    rows = []
    for (model, arm), g in d.groupby(["receptor_model_id", "arm"]):
        g = g.copy()
        g["conf"] = 0.8 * pd.to_numeric(g.pred_iptm, errors="coerce") + 0.2 * pd.to_numeric(g.pred_ptm, errors="coerce")
        g["iptm"] = pd.to_numeric(g.pred_iptm, errors="coerce")
        top = g.loc[g.groupby(["binder_id", "seed"])["conf"].idxmax().dropna()] if len(g) and g["conf"].notna().any() else g.iloc[0:0]
        real = top[top.cls.isin(["full_agonist", "partial_agonist", "antagonist", "biased_agonist"])]
        dec = top[top.cls == "decoy"]
        x, y = real.iptm.dropna().to_numpy(), dec.iptm.dropna().to_numpy()
        auc = None
        if len(x) and len(y):
            auc = float(np.mean([(a > b) + 0.5 * (a == b) for a in x for b in y]))
        med_real = real.groupby("binder_id").iptm.median()
        med_dec = dec.groupby("binder_id").iptm.median()
        rows.append({"receptor_model_id": model, "arm": arm, "n_real_values": len(x), "n_decoy_values": len(y), "auc_ipTM_real_vs_decoy": auc,
                     "lowest_real_median_ipTM": (float(med_real.min()) if len(med_real) else None), "highest_decoy_median_ipTM": (float(med_dec.max()) if len(med_dec) else None),
                     "separated": (bool(med_real.min() > med_dec.max()) if len(med_real) and len(med_dec) else None)})
    return rows


def class_table(d) -> list[dict]:
    import numpy as np
    import pandas as pd

    rows = []
    for (model, arm, cls), g in d.groupby(["receptor_model_id", "arm", "cls"]):
        n = len(g)
        med = lambda c: (float(np.nanmedian(pd.to_numeric(g[c], errors="coerce"))) if c in g and pd.to_numeric(g[c], errors="coerce").notna().any() else None)  # noqa: E731
        rows.append({"receptor_model_id": model, "arm": arm, "class": cls, "n_structures": n, "n_sequences": int(g.binder_id.nunique()), "share_retained": g.retained.mean(),
                     "share_pose_matched": g.pose_matched.mean(), "share_frame_valid": g.frame_valid.mean(), "share_dual": g.t_dual.mean(),
                     "share_receptor_active_like": (g.active_like.mean() if "active_like" in g else None), "median_tip_contact_fraction": med("geom_tip_contact_fraction"),
                     "median_tip_containment": med("geom_tip_containment"), "median_tip_depth_res1to3_A": med("geom_tip_depth_res1to3_A"), "median_severe_overlaps": med("geom_n_severe_overlaps"),
                     "median_ipTM": med("pred_iptm"), "median_ipSAE_min": med("pred_ipsae_min"), "median_rec_core_rmsd_A": med("rec_core_rmsd_A"), "median_rec_all_rmsd_A": med("rec_all_rmsd_A"),
                     "median_rec_tm_rmsd_A": med("rec_tm_rmsd_A"), "median_rec_ecd_internal_rmsd_A": med("rec_ecd_internal_rmsd_A"), "median_rec_ecd_shift_A": med("rec_ecd_shift_A"),
                     "median_rec_ecd_rot_deg": med("rec_ecd_rot_deg")})
    return rows


SENSITIVITY = [("margin_0.10", {"retention_margin": 0.10}), ("margin_0.30", {"retention_margin": 0.30}), ("domain_0.40", {"domain_min_share": 0.40}), ("domain_0.60", {"domain_min_share": 0.60}),
               ("decoy_0.10", {"decoy_max_share": 0.10}), ("decoy_0.50", {"decoy_max_share": 0.50}), ("tipfrac_0.43", {"tip_fraction": 0.43}), ("tipfrac_0.89", {"tip_fraction": 0.89}),
               ("contain_0.88", {"containment": 0.88}), ("contain_1.00", {"containment": 1.0}), ("frame_valid_only", {"basis": "frame_valid"})]


def label_counts(cand) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    t = cand[cand.arm != "forced"]
    for (model, arm), g in t.groupby(["receptor_model_id", "arm"]):
        out[f"{model}|{arm}"] = g.label.value_counts().to_dict()
    return out


def sensitivity_table(raw, base_cand, yard) -> list[dict]:
    rows = []
    for name, upd in SENSITIVITY:
        p = {**default_params(), **upd}
        d = add_flags(raw, tip_fraction=p["tip_fraction"], containment=p["containment"])
        d = add_active_like(d, yard) if yard else d
        cand, _ = candidate_table(d, p)
        m = base_cand.merge(cand, on=["cand_id", "receptor_model_id", "arm"], suffixes=("", "_s"))
        m = m[m.arm != "forced"]
        for (model, arm), g in m.groupby(["receptor_model_id", "arm"]):
            rows.append({"setting": name, "receptor_model_id": model, "arm": arm, "n_labels_changed": int((g.label != g.label_s).sum()), "n": len(g),
                         "label_counts": json.dumps(g.label_s.value_counts().to_dict(), sort_keys=True)})
    return rows


def frozen_reference() -> list[dict]:
    """Pose-matched share of the frozen forced-template `mature` structures (seeds 101-105) of the same controls, for the reproducibility check (G5)."""
    import pandas as pd

    f = paths.ROOT / FROZEN_RESULTS
    if not f.exists():
        return []
    d = pd.read_csv(f, sep="\t", low_memory=False, dtype=str, keep_default_na=False)
    d = d[(d.predictor == "boltz2") & (d.terminal_scenario == "mature") & d.receptor_model_id.isin(MODELS) & d.binder_id.isin(EXPERIMENT["controls"]["free"] + EXPERIMENT["controls"]["amide"])]
    d = add_flags(d.assign(kind=d["kind"]))
    return [{"receptor_model_id": m, "binder_id": b, "n": len(g), "share_pose_matched_frozen": float(g.pose_matched.mean()), "share_retained_frozen": float(g.retained.mean())}
            for (m, b), g in d.groupby(["receptor_model_id", "binder_id"])]


def load_results(table: str | Path | None = None):
    import pandas as pd

    if table is None:
        rs = runs()
        if RECIPE not in rs:
            raise SystemExit("no experiment run found")
        table = rs[RECIPE].dir / "controls" / "results_structures.tsv"
    d = pd.read_csv(table, sep="\t", low_memory=False)
    if "gate_pass" in d:
        d = d[_truth(d["gate_pass"]).map(lambda v: v is True)]
    return d.reset_index(drop=True)


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(_fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def analyze(*, table: str | Path | None = None, out_dir: str | Path | None = None, yard: Mapping | None = None, frozen: Sequence[Mapping] | None = None) -> dict:
    """Apply the preregistered rules (sections 5-7) to the collected table and write the result tables and the report."""
    import pandas as pd

    raw = load_results(table)
    out = Path(out_dir) if out_dir else paths.REPORTS
    out.mkdir(parents=True, exist_ok=True)
    ref_yard = dict(yard) if yard is not None else {m: reference_yardstick(m) for m in sorted(raw.receptor_model_id.unique())}
    params = default_params()
    d0 = add_flags(raw)
    limits = yardstick_limits(d0, ref_yard)
    d = add_active_like(d0, limits)
    cand, status = candidate_table(d, params)
    arms = pd.DataFrame(list(status.values()))
    classes = pd.DataFrame(class_table(d))
    disc = pd.DataFrame(iptm_discrimination(d))
    froz = list(frozen) if frozen is not None else frozen_reference()
    sens = pd.DataFrame(sensitivity_table(raw, cand, limits))
    g5 = {m: bool(status.get((m, "forced"), {}).get("g5_reference_reproduced")) for m in sorted(raw.receptor_model_id.unique())}
    if not all(g5.values()):
        cand["label"] = cand["label"].where(cand["arm"] == "forced", "REFERENCE_NOT_REPRODUCED")
    labels = label_counts(cand)
    cross = _cross_model(cand)
    tables = {"template_dependence_arms.tsv": arms, "template_dependence_candidates.tsv": cand, "template_dependence_controls.tsv": classes,
              "template_dependence_per_structure.tsv": d[[c for c in d.columns if c != "structure_path"] + (["structure_path"] if "structure_path" in d else [])]}
    for name, t in tables.items():
        tmp = out / f".{name}.tmp"
        t.to_csv(tmp, sep="\t", index=False)
        tmp.replace(out / name)
    md = render_report(d, arms, cand, classes, disc, sens, froz, limits, ref_yard, labels, cross, g5, params)
    atomic_write_text(out / "template_dependence_results.md", md)
    summary = {"utc": utc_now_iso(), "n_structures": len(d), "g5": g5, "arm_status": {f"{k[0]}|{k[1]}": v["status"] for k, v in status.items()}, "label_counts": labels,
               "out_dir": str(out), "module_sha256": sha256_file(Path(__file__))}
    atomic_write_json(out / "template_dependence_analysis.json", summary)
    return summary


def _cross_model(cand) -> dict:
    out = {}
    t = cand[cand.arm != "forced"]
    models = sorted(t.receptor_model_id.unique())
    if len(models) < 2:
        return out
    for arm in ("soft", "none"):
        a = t[(t.arm == arm) & (t.receptor_model_id == models[0])].set_index("cand_id").label
        b = t[(t.arm == arm) & (t.receptor_model_id == models[1])].set_index("cand_id").label
        j = pd_concat_labels(a, b)
        out[arm] = {"n": len(j), "consistent": int((j.iloc[:, 0] == j.iloc[:, 1]).sum()) if len(j) else 0}
    return out


def pd_concat_labels(a, b):
    import pandas as pd

    return pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")


def render_report(d, arms, cand, classes, disc, sens, froz, limits, ref_yard, labels, cross, g5, params) -> str:
    o: list[str] = []
    A = o.append
    A("# Receptor-template dependence of the predicted poses: results (`template_dependence/v1`)\n")
    A(f"Generated {utc_now_iso()} by `python -m glp1r_design.template_dependence analyze` from the collected table of the experiment run; rules, thresholds and definitions are those of "
      f"`{PREREG}` (written before any prediction existed). Everything below is a COMPUTATIONAL pose statistic of predicted structures (Boltz-2, empty MSA); it is not evidence of "
      "binding strength, of agonism or of receptor activation by any design, and the labels are not selection decisions.\n")
    A("## 0. Gates and reference check\n")
    A(md_table(["receptor model", "G5 forced arm reproduces the frozen full-agonist pose (>= 90% pose-matched)"], [[m, v] for m, v in g5.items()]))
    if not all(g5.values()):
        A("**G5 failed for at least one receptor model: the reference arm does not reproduce the frozen controls; every candidate label of that experiment is withheld (`REFERENCE_NOT_REPRODUCED`).**\n")
    A(f"Structures analysed (gate-passing rows): {len(d)}. Retained = pose-matched AND frame-valid (preregistration 5). Structures with a raw criterion that could not be measured "
      f"(counted as not retained, listed per condition in the table below): {int((~d['evaluable']).sum())}.\n")
    A("## 1. Arms calibrated by the controls (rules A1-A3)\n")
    cols = ["receptor_model_id", "arm", "n_not_evaluable_structures", "n_positive_structures", "share_positive_retained", "positive_sequences_with_retained", "share_positive_pose_matched", "share_positive_frame_valid",
            "n_decoy_structures", "share_decoy_retained", "informative", "discriminating", "status"]
    A(md_table(cols, [[r.get(c) for c in cols] for r in arms.to_dict("records")]))
    A("INFORMATIVE: retained share of the three full agonists >= 0.50 with >= 10 retained structures from >= 3 sequences; DISCRIMINATING: retained share of the 4 decoys < 0.25. "
      "UNINFORMATIVE means the known full agonists do not keep the pose in that template mode: candidates that do not either are UNINFORMATIVE, not negative.\n")
    A("## 2. Candidate labels (test arms; reference = forced arm at seeds 201-205)\n")
    for k, v in sorted(labels.items()):
        A(f"* {k}: " + ", ".join(f"{n} x {lab}" for lab, n in sorted(v.items())))
    A("")
    A(md_table(["cand_id", "model", "arm", "n", "share retained", "Wilson 95%", "frame-valid", "pose given frame", "ipTM median", "label"],
               [[r["cand_id"], r["receptor_model_id"], r["arm"], r["n_structures"], r["share_retained"], f"{_fmt(r['wilson_lo'], 2)}-{_fmt(r['wilson_hi'], 2)}", r["share_frame_valid"],
                 r["share_pose_given_frame_valid"], r["median_iptm"], r["label"]] for r in cand.sort_values(["receptor_model_id", "cand_id", "arm"]).to_dict("records")]))
    if cross:
        A("Cross-model agreement of the labels (6X18 vs 7KI0; never pooled): " + "; ".join(f"{a}: {v['consistent']}/{v['n']} equal" for a, v in cross.items()) + ".\n")
    A("## 3. Controls by class and arm\n")
    ccols = ["receptor_model_id", "arm", "class", "n_structures", "n_sequences", "share_retained", "share_pose_matched", "share_frame_valid", "share_receptor_active_like",
             "median_tip_contact_fraction", "median_tip_depth_res1to3_A", "median_ipTM"]
    A(md_table(ccols, [[r.get(c) for c in ccols] for r in classes.to_dict("records")]))
    A("## 4. Reproducibility of the forced reference (frozen seeds 101-105 vs new seeds 201-205), pose-matched share per control\n")
    new = d[(d.arm == "forced") & (d.cls != "design")].groupby(["receptor_model_id", "binder_id"]).pose_matched.mean().to_dict()
    A(md_table(["receptor model", "control", "frozen n", "frozen share", "new share (forced, 201-205)"],
               [[f["receptor_model_id"], f["binder_id"], f["n"], f["share_pose_matched_frozen"], new.get((f["receptor_model_id"], f["binder_id"]))] for f in froz]))
    A("## 5. ipTM as a binder-versus-decoy discriminator per arm (seed-level, rank-0 structure per seed)\n")
    dcols = ["receptor_model_id", "arm", "n_real_values", "n_decoy_values", "auc_ipTM_real_vs_decoy", "lowest_real_median_ipTM", "highest_decoy_median_ipTM", "separated"]
    A(md_table(dcols, [[r.get(c) for c in dcols] for r in disc.to_dict("records")]))
    A("## 6. Receptor displacement and domain arrangement (C-alpha, relative to the reference model of the stratum)\n")
    rcols = ["receptor_model_id", "arm", "class", "median_rec_core_rmsd_A", "median_rec_all_rmsd_A", "median_rec_tm_rmsd_A", "median_rec_ecd_internal_rmsd_A", "median_rec_ecd_shift_A", "median_rec_ecd_rot_deg"]
    A(md_table(rcols, [[r.get(c) for c in rcols] for r in classes.to_dict("records")]))
    A("Yardstick (experimental active conformers and context models against the stratum reference; limits = max(active spread, forced full-agonist p95)):\n")
    yrows = []
    for model, others in sorted(ref_yard.items()):
        for o_, v in others.items():
            yrows.append([model, o_, v.get("rec_tm_rmsd_A"), v.get("rec_ecd_internal_rmsd_A"), v.get("rec_ecd_shift_A"), v.get("rec_ecd_rot_deg")])
    A(md_table(["stratum model", "other reference", "TM RMSD", "ECD internal RMSD", "ECD shift", "ECD rotation"], yrows))
    A(md_table(["model", "limit TM RMSD", "limit ECD shift", "limit ECD rotation"], [[m, v.get("rec_tm_rmsd_A"), v.get("rec_ecd_shift_A"), v.get("rec_ecd_rot_deg")] for m, v in sorted(limits.items())]))
    A("## 7. Sensitivity (reported, never used for a label)\n")
    A(md_table(["setting", "model", "arm", "labels changed", "n", "label counts under the setting"], [[r["setting"], r["receptor_model_id"], r["arm"], r["n_labels_changed"], r["n"], r["label_counts"]] for r in sens.to_dict("records")]))
    A("## 8. Limits and proposed decisions (not logged)\n")
    A("* n = 3 full-agonist sequences (2 effectively independent), 25 structures each, 15 designs: structure-level intervals are optimistic and no inference with useful power is possible; native complexes of the controls are in the Boltz-2 training data; decoys are not measured non-binders.")
    A("* `soft` and `none` change the receptor, not only the constraint; a mode in which the known full agonists lose the pose is UNINFORMATIVE for every design.")
    A("* The two receptor models ran on different GPU types (6X18: RTX 3090, 7KI0: A5000).")
    A("* Proposed (coordinator decides): annotate the review sheets with `template_dependence_candidates.tsv` (no gate, no veto); mention a TEMPLATE_DEPENDENT label as a documented weakness of the pose hypothesis; if every non-reference arm is UNINFORMATIVE, record that the pose hypotheses are conditional on the forced active-state template and that Boltz-2 alone cannot relax that; nothing about selection, ranking, export or the exploratory-format switch follows from this experiment.\n")
    return "\n".join(o)


# ------------------------------------------------------------------------------------------------------------------------ CLI


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=1, default=str))


def _cmd_plan(a: argparse.Namespace) -> int:
    pl = plan()
    problems = [] if a.no_verify else verify_plan(pl)
    if a.json:
        _print({**{k: v for k, v in pl.items() if k not in ("jobs",)}, "problems": problems,
                "jobs": [{k: v for k, v in j.items() if k not in ("binders", "binders_tsv", "command_args")} for j in pl["jobs"]]})
        return 1 if problems else 0
    print(f"{VERSION} {pl['experiment_hash'][:12]} builds on controls_benchmark/v1 {pl['frozen_experiment_hash'][:12]}: {len(pl['jobs'])} GPU tasks")
    print(f"{'slot':>4} {'task_id':<24} {'job_key':<46} {'bind':>4} {'struct':>6} {'min':>5} {'option':<12} tsv12         args12")
    for j in pl["jobs"]:
        print(f"{j['slot']:>4} {j['task_id']:<24} {j['job_key']:<46} {j['n_binders']:>4} {j['n_structures']:>6} {j['est_wall_s'] / 60:>5.0f} {j['option']:<12} "
              f"{j['binders_tsv_sha256'][:12]} {j['command_args_sha256'][:12]}")
    print(json.dumps(pl["summary"]))
    print("VERIFIED against the registered design" if not problems and not a.no_verify else ("NOT verified" if a.no_verify else "PROBLEMS:\n  " + "\n  ".join(problems)))
    return 1 if problems else 0


def _cmd_preflight(a: argparse.Namespace) -> int:
    res = preflight(plan(), all_jobs=a.all)
    _print(res)
    return 0 if res["ok"] else 1


def _cmd_run(a: argparse.Namespace) -> int:
    rep = run(dry_run=a.dry_run, only=a.only or ())
    _print(rep)
    return 1 if (any(x.get("state") == "submit_error" for x in rep["arrays"]) or rep["state"] not in ("ok",)) else 0


def _cmd_finalize(a: argparse.Namespace) -> int:
    rep = finalize(dry_run=a.dry_run, wait_for_jobs=not a.now)
    _print(rep)
    return 0 if str(rep.get("state", "")).startswith(("submitted", "dry_run")) else 1


def _cmd_status(a: argparse.Namespace) -> int:
    rows = status()
    if a.json:
        _print(rows)
    else:
        for r in rows:
            print("\t".join(str(r[k]) for k in ("run_id", "task_id", "state", "slurm_job", "slurm_open", "job_key")))
    return 0


def _cmd_collect(a: argparse.Namespace) -> int:
    _print(collect(workers=a.workers))
    return 0


def _cmd_analyze(a: argparse.Namespace) -> int:
    _print(analyze(table=a.table, out_dir=a.out_dir))
    return 0


def _cmd_yardstick(a: argparse.Namespace) -> int:
    _print({m: reference_yardstick(m) for m in MODELS})
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m glp1r_design.template_dependence", description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("plan")
    q.add_argument("--json", action="store_true")
    q.add_argument("--no-verify", action="store_true")
    q.set_defaults(func=_cmd_plan)
    q = sp.add_parser("preflight")
    q.add_argument("--all", action="store_true", help="dry-run all 18 jobs (default: one free and one amide job per arm of the primary model)")
    q.set_defaults(func=_cmd_preflight)
    q = sp.add_parser("run")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--only", nargs="*", help="substring(s) of job keys (repairs)")
    q.set_defaults(func=_cmd_run)
    q = sp.add_parser("finalize")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--now", action="store_true", help="do not wait for open jobs")
    q.set_defaults(func=_cmd_finalize)
    q = sp.add_parser("status")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=_cmd_status)
    q = sp.add_parser("collect")
    q.add_argument("--workers", type=int, default=8)
    q.set_defaults(func=_cmd_collect)
    q = sp.add_parser("analyze")
    q.add_argument("--table", default=None, help="results_structures.tsv (default: the experiment run)")
    q.add_argument("--out-dir", default=None, help="output directory (default: reports/)")
    q.set_defaults(func=_cmd_analyze)
    q = sp.add_parser("yardstick")
    q.set_defaults(func=_cmd_yardstick)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())

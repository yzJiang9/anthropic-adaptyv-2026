"""Receptor-template dependence of the predicted poses, EXTENSION to the core nine (`template_dependence_core9/v1`): do the Boltz-2 poses of the designs of the
core nine that `template_dependence/v1` did not cover depend on the FORCED active-state receptor-only template that every production prediction uses? Preregistered in
reports/template_dependence_core9.md (written BEFORE any prediction of this extension existed; this module implements exactly that document, the registered block is
`EXPERIMENT` below and hashes to `EXPERIMENT_HASH`).

    python -m glp1r_design.template_dependence_core9 plan      [--json] [--no-verify]   enumerate + verify the 8 registered GPU tasks (no side effect)
    python -m glp1r_design.template_dependence_core9 preflight [--all]                  dry-run of boltz2_predict.py per arm (writes only under tmp/tdep9_preflight)
    python -m glp1r_design.template_dependence_core9 run       [--dry-run] [--only KEY..]  create runs/tasks (idempotent) + submit ONE pinned array per receptor model
    python -m glp1r_design.template_dependence_core9 finalize  [--dry-run] [--now]      submit ONE CPU collect job after the arrays ended (dependency afterany)
    python -m glp1r_design.template_dependence_core9 status    [--json]
    python -m glp1r_design.template_dependence_core9 collect                            gather + shared geometry code path + gates + receptor-arrangement metrics
    python -m glp1r_design.template_dependence_core9 analyze   [--out-dir DIR]          preregistered rules -> reports/template_dependence_core9_*.{md,tsv}
    python -m glp1r_design.template_dependence_core9 regression                         G7 only: the code path reproduces the published v1 labels (no new prediction needed)

Design rules:
  * an EXTENSION on top of the frozen `template_dependence/v1` (`glp1r_design.template_dependence`, imported and only READ: its pure functions are reused
    unmodified, its block, run and results are never touched). Arms: `forced` (argument-identical to production) and `soft`; the `none` arm is dropped (UNINFORMATIVE in v1).
    The v1 controls and decoys (seeds 201-205, same Boltz-2 and flags, scenario mature) are the calibration and are NOT re-run; the one core-nine design that v1 covered
    (G1R-PEP2-211afce17faa) is taken from the v1 table, not re-run.
  * cluster rules: <= 3 sbatch calls in total (counted from the intents of ledger/jobs.jsonl of recipes `tdep9_*`), one array per receptor model, pinned option (no placement
    probes, no --test-only), no retry loop: a rejected / throttled call ends the attempt. Nothing of the controller or autopilot is touched.
  * stage `controls` (`schemas.NEVER_EXPORTABLE_STAGES`): nothing here can enter a ranking, a ledger merge or an export; the designs are analysis subjects.
  * every statement is about a COMPUTATIONAL pose; no affinity, no agonism and no activation of the receptor by a design is measured or inferred.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import campaign, controls as C, controls_collect as CC, controls_terminal_ext as X, paths, schemas, slurm
from . import template_dependence as T
from .common import atomic_write_json, atomic_write_text, get_logger, json_hash, read_json, seq_hash, sha256_file, sha256_text, utc_now_iso

log = get_logger("glp1r.template_dependence_core9")

VERSION = "template_dependence_core9/v1"
STAGE = C.STAGE                                        # "controls": never exportable
RECIPE = "tdep9_boltz2"
COLLECT_RECIPE = "tdep9_collect"
RECIPE_PREFIX = "tdep9_"
PREREG = "reports/template_dependence_core9.md"
SBATCH_HARD_CAP = 3                                    # preregistration 3.2 (planned 3, no repair call in the budget of the build stage)
PERMITTED_ARMS = ("forced", "soft")
FROZEN_EXPERIMENT_HASH = X.FROZEN_EXPERIMENT_HASH
OUT_PREFIX = "template_dependence_core9"

# ------------------------------------------------------------------------------------------------------------------------ the registered block
# A literal, NOT recomputed from today's data: its hash must never move with the configuration. The eight added designs and the reused one are embedded so that a later
# re-selection of reports/core9_selection_20261018.tsv does not change this extension.
_EXPERIMENT_JSON = r"""{
 "analysis": {
  "labels": [
   "NO_REFERENCE_POSE",
   "UNINFORMATIVE",
   "RETAINED_WHERE_CONTROLS_LOSE",
   "NON_DISCRIMINATING_ARM",
   "TEMPLATE_INDEPENDENT_POSE",
   "TEMPLATE_REDUCED",
   "TEMPLATE_DEPENDENT"
  ],
  "reference_arm": "forced",
  "tables": [
   "candidates",
   "arms",
   "controls",
   "per_structure",
   "T1_criteria",
   "T2_iptm",
   "T3_receptor",
   "T4_partial_agonist",
   "T5_other_predictor",
   "T6_glance"
  ],
  "test_arms": [
   "soft"
  ]
 },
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
 "calibration": {
  "arms": [
   "forced",
   "soft"
  ],
  "classes": [
   "full_agonist",
   "partial_agonist",
   "antagonist",
   "biased_agonist",
   "decoy"
  ],
  "positives": [
   "CTRL-GLP1-7-36NH2",
   "CTRL-GLP1-7-37",
   "CTRL-EXENDIN4"
  ],
  "rerun": false,
  "source": "template_dependence/v1 run 20261016_controls_001"
 },
 "chunking": {
  "free": 4
 },
 "core_nine": [
  "G1R-PEP1-896d319ed2f6",
  "G1R-PEP2-415832c65d1b",
  "G1R-PEP2-2d19702d17e7",
  "G1R-PEP2-b06bee0cb1f8",
  "G1R-PEP2-211afce17faa",
  "G1R-PEP2-1964f8cf9b80",
  "G1R-PEP2-e1981f461e46",
  "G1R-PEP1-5d9e7cc88930",
  "G1R-PEP2-ad9bea8876aa"
 ],
 "core_nine_source": {
  "file": "reports/core9_selection_20261018.tsv",
  "sha256_16": "e29a75094d12cc78"
 },
 "designs": [
  [
   "G1R-PEP1-896d319ed2f6",
   "ADLDLASLLVDLGERRGVAAFVARRRAGPTE"
  ],
  [
   "G1R-PEP2-415832c65d1b",
   "LGILDFTNERVDVLEREAARRMVELLRERGRRRWLEEQRRAAA"
  ],
  [
   "G1R-PEP2-2d19702d17e7",
   "GLLDFVNLRSDELEKLNVRIAVYRKIPERKEKLEELEKKREKLL"
  ],
  [
   "G1R-PEP2-b06bee0cb1f8",
   "LGVIDLATLSGELLEKKAIKDFYEALRKTGSREEAIAEIKARRS"
  ],
  [
   "G1R-PEP2-1964f8cf9b80",
   "SADTDLVAMMADVSDRREARRFVDALRACAGIEPRIPAPVPSVC"
  ],
  [
   "G1R-PEP2-e1981f461e46",
   "SAAEAELSFADEKADLLEKKGIRSLVKCLREGKKVSECKLK"
  ],
  [
   "G1R-PEP1-5d9e7cc88930",
   "GVGAELSLSSDFEDIKNREGIRRWLKERL"
  ],
  [
   "G1R-PEP2-ad9bea8876aa",
   "GGAELELAAGLGALYASENVKKYEKELKKNPTGEVRAKLILARTVALGAR"
  ]
 ],
 "dropped_arms": {
  "none": "UNINFORMATIVE in template_dependence/v1 in both receptor models (0/75 full-agonist structures retained, receptor TM1-7 bundle 3.1-4.5 A from the reference in every structure): every design label would be UNINFORMATIVE or NO_REFERENCE_POSE by rule A1 whatever the design does; not run"
 },
 "gates": {
  "cell_min_share": 0.8,
  "identity_elements": [
   "boltz2_version",
   "boltz2_ckpt_sha256",
   "template_sha256",
   "template_source_sha256",
   "boltz_predict_flags_without_paths_and_seed"
  ],
  "withheld_labels": [
   "CALIBRATION_NOT_TRANSFERABLE",
   "V1_REGRESSION_FAILED",
   "REFERENCE_NOT_REPRODUCED"
  ]
 },
 "models": {
  "6X18_active": {
   "array_concurrency": 4,
   "option": "lab_rtx3090",
   "role": "primary_active"
  },
  "7KI0_active": {
   "array_concurrency": 4,
   "option": "gpu_a5000",
   "role": "secondary_active"
  }
 },
 "parent": {
  "arms_tsv": "reports/template_dependence_arms.tsv",
  "candidates_tsv": "reports/template_dependence_candidates.tsv",
  "candidates_tsv_sha256_16": "cc877e91dc7f1d92",
  "experiment_hash": "e21c5c4f95f61baa6bc92969748af622495d471ab6381eac63a7298ea44442f6",
  "geometry_yaml_sha256_16": "77816003163deb46",
  "module_sha256_16": "bf78d247872c56e4",
  "results_structures": "runs/20261016_controls_001/controls/results_structures.tsv",
  "results_structures_sha256_16": "8a250b60d4bfc9b1",
  "run_dir": "runs/20261016_controls_001",
  "version": "template_dependence/v1"
 },
 "reused_designs": [
  [
   "G1R-PEP2-211afce17faa",
   "GASAELEYLDLRADIGEAKAIEQFLNKRNPDPDVKFKVVKPEI"
  ]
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
  "max_sbatch_calls_total": 3,
  "placement": "pinned option per receptor model, no placement probes, no --test-only",
  "planned_sbatch_calls": 3,
  "repair_calls_in_budget": 0,
  "retry_loops": false
 },
 "timing_basis_v1_actual": {
  "6X18_active": {
   "forced": {
    "overhead_s": 142.6,
    "slope_s_per_binder_seed": 66.45
   },
   "soft": {
    "overhead_s": 152.8,
    "slope_s_per_binder_seed": 59.85
   }
  },
  "7KI0_active": {
   "forced": {
    "overhead_s": 149.6,
    "slope_s_per_binder_seed": 76.27
   },
   "soft": {
    "overhead_s": 148.9,
    "slope_s_per_binder_seed": 71.33
   }
  },
  "conservative_s_per_binder_seed": {
   "gpu_a5000": 93.36,
   "lab_rtx3090": 74.36
  },
  "v1_binder_seeds": 750,
  "v1_tasks": 18,
  "v1_total_gpu_hours": 14.79
 },
 "version": "template_dependence_core9/v1"
}"""
EXPERIMENT: dict[str, Any] = json.loads(_EXPERIMENT_JSON)
EXPERIMENT_HASH = "822ee60dce34ff42648ee95ef532398cbba812640fd36b17e71fe1443741e9c7"

MODELS: list[str] = list(EXPERIMENT["models"])
ARMS: dict[str, dict] = EXPERIMENT["arms"]
SEEDS: list[int] = list(EXPERIMENT["boltz2"]["seeds"])
PARENT: dict[str, Any] = EXPERIMENT["parent"]
CORE_NINE: list[str] = list(EXPERIMENT["core_nine"])
RULES = EXPERIMENT["rules"]
TIMING = EXPERIMENT["timing_basis_v1_actual"]


def experiment_hash() -> str:
    return json_hash(EXPERIMENT)


# ------------------------------------------------------------------------------------------------------------------------ binders and plan


def design_binders() -> list[dict]:
    out = []
    for cid, seq in EXPERIMENT["designs"]:
        out.append({"binder_id": cid, "kind": "candidate", "control_id": None, "functional_class": None, "label_inherited": False, "tier_group": "core9",
                    "chemistry_group": "free", "sequence": seq})
    return out


def _core9_tsv_rows() -> list[dict]:
    f = paths.ROOT / EXPERIMENT["core_nine_source"]["file"]
    if not f.is_file():
        return []
    with open(f, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def check_experiment_consistency() -> list[str]:
    """The registered block must agree with itself, with the frozen v1 experiment it builds on, and with the frozen benchmark. [] = consistent."""
    bad: list[str] = []
    X_ = EXPERIMENT
    if experiment_hash() != EXPERIMENT_HASH:
        bad.append(f"EXPERIMENT hash {experiment_hash()[:12]} != registered {EXPERIMENT_HASH[:12]}")
    if X_["version"] != VERSION:
        bad.append("version")
    if C.experiment_hash() != FROZEN_EXPERIMENT_HASH:
        bad.append(f"frozen controls.EXPERIMENT hash {C.experiment_hash()[:12]} != {FROZEN_EXPERIMENT_HASH[:12]}")
    if T.experiment_hash() != T.EXPERIMENT_HASH or T.EXPERIMENT_HASH != PARENT["experiment_hash"]:
        bad.append("the frozen template_dependence/v1 block does not hash to the parent hash registered here")
    if sha256_file(Path(T.__file__))[:16] != PARENT["module_sha256_16"]:
        bad.append("the v1 module changed after registration (its pure functions are reused unmodified)")
    if X_["rules"] != T.EXPERIMENT["rules"]:
        bad.append("rules differ from the v1 rules (the extension uses the v1 labels and thresholds unchanged)")
    if X_["calibration"]["positives"] != T.EXPERIMENT["positives"]:
        bad.append("positives differ from v1")
    if X_["boltz2"] != T.EXPERIMENT["boltz2"]:
        bad.append("boltz2 block (seeds, samples, recycling, sampling, threshold, scenario, resources) differs from v1")
    if SEEDS != list(T.SEEDS):
        bad.append("seeds differ from v1 (the v1 controls calibrate the same seeds)")
    for a in PERMITTED_ARMS:
        if X_["arms"][a] != T.EXPERIMENT["arms"][a]:
            bad.append(f"arm {a} differs from v1")
    if set(X_["arms"]) != set(PERMITTED_ARMS) or "none" in X_["arms"]:
        bad.append("arms must be exactly forced and soft (the none arm is dropped)")
    for m, v in X_["models"].items():
        w = T.EXPERIMENT["models"].get(m)
        if not w or v["option"] != w["option"] or v["role"] != w["role"]:
            bad.append(f"model {m}: option/role differ from v1")
    for cid, seq in X_["designs"] + X_["reused_designs"]:
        if cid.split("-")[-1] != seq_hash(seq):
            bad.append(f"design {cid}: id does not match the sequence hash")
        if set(seq) - set("ACDEFGHIKLMNPQRSTVWY"):
            bad.append(f"design {cid}: non-canonical residues")
    v1 = dict(T.EXPERIMENT["designs"])
    for cid, seq in X_["designs"]:
        if cid in v1:
            bad.append(f"{cid} is covered by v1 and must not be re-run")
    for cid, seq in X_["reused_designs"]:
        if v1.get(cid) != seq:
            bad.append(f"reused design {cid} is not in v1 with the same sequence")
    ids = [c for c, _ in X_["designs"]] + [c for c, _ in X_["reused_designs"]]
    if sorted(ids) != sorted(CORE_NINE) or len(set(CORE_NINE)) != 9:
        bad.append("designs + reused designs are not the core nine")
    if len(X_["designs"]) != 8 or len(X_["reused_designs"]) != 1:
        bad.append("expected 8 added designs and 1 reused design")
    tsv = {r["cand_id"]: r["sequence"] for r in _core9_tsv_rows()}
    if tsv:
        for cid, seq in X_["designs"] + X_["reused_designs"]:
            if tsv.get(cid) != seq:
                bad.append(f"{cid}: sequence differs from {X_['core_nine_source']['file']}")
    if X_["slurm"]["max_sbatch_calls_total"] != SBATCH_HARD_CAP:
        bad.append("sbatch cap")
    return bad


def _setup(model: str) -> C.ReceptorSetup:
    return T._setup(model)


def est_wall_s(model: str, arm: str, n_binder_seeds: int) -> float:
    t = TIMING[model][arm]
    return t["overhead_s"] + t["slope_s_per_binder_seed"] * n_binder_seeds


def plan(setups: Mapping[str, C.ReceptorSetup] | None = None) -> dict:
    """The registered job list (pure function of EXPERIMENT, registry.json; no side effect): 8 GPU tasks."""
    designs = design_binders()
    chunk_n = int(EXPERIMENT["chunking"]["free"])
    chunks = T._chunks(designs, chunk_n)
    setups = dict(setups) if setups is not None else {m: _setup(m) for m in MODELS}
    jobs: list[dict] = []
    slot = 0
    for model in MODELS:
        for arm in PERMITTED_ARMS:
            for k, binders in enumerate(chunks):
                job = {"job_key": f"td9|boltz2|{model}|{arm}|free|c{k}", "predictor": "boltz2", "receptor_model_id": model, "terminal_scenario": "mature",
                       "arm": arm, "chemistry_group": "free", "chunk": k, "seeds": list(SEEDS), "tsv_composed": False,
                       "binders": [X._enrich(b, "mature") for b in binders], "option": EXPERIMENT["models"][model]["option"]}
                n = len(job["binders"])
                args = T.arm_args(job, setups[model])
                text = T.binders_tsv_text(job)
                job.update({"slot": slot, "task_id": f"{RECIPE}_s{SEEDS[0]}_{slot}", "n_binders": n, "n_structures": n * len(SEEDS) * EXPERIMENT["boltz2"]["diffusion_samples"],
                            "est_wall_s": round(est_wall_s(model, arm, n * len(SEEDS)), 1), "binders_tsv": text, "binders_tsv_sha256": sha256_text(text),
                            "command_args": args, "command_args_sha256": sha256_text("\x00".join(args))})
                jobs.append(job)
                slot += 1
    return {"experiment": EXPERIMENT, "experiment_hash": experiment_hash(), "frozen_experiment_hash": C.experiment_hash(), "jobs": jobs,
            "receptor_setups": {m: dataclasses.asdict(s) for m, s in setups.items()}, "summary": plan_summary(jobs)}


def plan_summary(jobs: Sequence[Mapping[str, Any]]) -> dict:
    by_opt: dict[str, float] = {}
    cons: dict[str, float] = {}
    c_s = TIMING["conservative_s_per_binder_seed"]
    for j in jobs:
        by_opt[j["option"]] = by_opt.get(j["option"], 0.0) + j["est_wall_s"]
        cons[j["option"]] = cons.get(j["option"], 0.0) + c_s[j["option"]] * j["n_binders"] * len(j["seeds"])
    tot = sum(by_opt.values())
    return {"n_jobs": len(jobs), "n_structures": sum(j["n_structures"] for j in jobs), "n_binder_seeds": sum(j["n_binders"] * len(j["seeds"]) for j in jobs),
            "gpu_hours_by_option": {k: round(v / 3600, 2) for k, v in sorted(by_opt.items())}, "total_gpu_hours": round(tot / 3600, 2),
            "total_gpu_hours_conservative": round(sum(cons.values()) / 3600, 2), "total_gpu_hours_x1p5": round(1.5 * sum(cons.values()) / 3600, 2),
            "longest_task_min": round(max(j["est_wall_s"] for j in jobs) / 60, 1) if jobs else None}


def verify_plan(pl: Mapping[str, Any]) -> list[str]:
    """Problems (empty = the plan reproduces the registered design). Checks the structure that the preregistration fixes."""
    bad = list(check_experiment_consistency())
    jobs = pl["jobs"]
    if len(jobs) != 8:
        bad.append(f"{len(jobs)} jobs, expected 8")
    keys = [j["job_key"] for j in jobs]
    if len(set(keys)) != len(keys):
        bad.append("duplicate job keys")
    if [j["slot"] for j in jobs] != list(range(len(jobs))):
        bad.append("slots are not 0..n-1 in plan order")
    design_ids = {cid for cid, _ in EXPERIMENT["designs"]}
    seqs = dict(EXPERIMENT["designs"])
    for model in MODELS:
        for arm in PERMITTED_ARMS:
            js = [j for j in jobs if j["receptor_model_id"] == model and j["arm"] == arm]
            ids = [b["binder_id"] for j in js for b in j["binders"]]
            if len(ids) != 8 or set(ids) != design_ids:
                bad.append(f"{model}/{arm}: binders {sorted(ids)} are not the eight added designs")
    for j in jobs:
        k = j["job_key"]
        a = j["command_args"]
        if j["arm"] not in PERMITTED_ARMS:
            bad.append(f"{k}: arm {j['arm']} is not permitted (the none arm is not run)")
        if j["chemistry_group"] != "free":
            bad.append(f"{k}: chemistry group")
        if any(b["binder_id"].startswith(("CTRL-", "DECOY-")) for b in j["binders"]):
            bad.append(f"{k}: a control or decoy is in the job (calibration is reused, not re-run)")
        if a[a.index("--terminal-scenario") + 1] != "mature":
            bad.append(f"{k}: scenario")
        if a[a.index("--binder-cterm") + 1] != "free":
            bad.append(f"{k}: --binder-cterm")
        if a[a.index("--seed") + 1:a.index("--seed") + 1 + len(SEEDS)] != [str(s) for s in SEEDS]:
            bad.append(f"{k}: seeds")
        if a[a.index("--model-id") + 1] != j["receptor_model_id"]:
            bad.append(f"{k}: --model-id")
        if "--no-template" in a:
            bad.append(f"{k}: the none arm flag is present")
        if j["arm"] == "soft" and ("--template-force" in a or "--no-template-force" not in a or "--use-template" not in a):
            bad.append(f"{k}: soft arm flags")
        if j["arm"] == "forced" and a[a.index("--use-template"):a.index("--use-template") + 4] != ["--use-template", "--template-force", "--template-threshold", "2.0"]:
            bad.append(f"{k}: forced arm differs from the production flags")
        tsv = [ln.split("\t") for ln in j["binders_tsv"].splitlines()[1:]]
        for (name, seq), b in zip(tsv, j["binders"]):
            if name != b["binder_id"] or seq != b["modelled_sequence"] or b["modelled_sequence"] != b["sequence"] or seqs.get(name) != seq:
                bad.append(f"{k}/{name}: binders.tsv")
            if (b["design_first_residue"], b["design_last_residue"]) != (1, len(b["sequence"])):
                bad.append(f"{k}/{name}: design span")
    return bad


# ------------------------------------------------------------------------------------------------------------------------ preflight (no GPU, no sbatch)


def preflight(pl: Mapping[str, Any], *, all_jobs: bool = False) -> dict:
    out_root = paths.ROOT / "tmp" / "tdep9_preflight"
    jobs = pl["jobs"] if all_jobs else [next(j for j in pl["jobs"] if j["receptor_model_id"] == MODELS[0] and j["arm"] == a and j["chunk"] == 0) for a in PERMITTED_ARMS]
    res = {"utc": utc_now_iso(), "dry_runs": [T.preflight_job(j, out_root) for j in jobs]}
    res["ok"] = all(not r["problems"] for r in res["dry_runs"])
    return res


# ------------------------------------------------------------------------------------------------------------------------ runs / tasks / submission


def _recipe_for(jobs: Sequence[Mapping[str, Any]]) -> campaign.Recipe:
    e = EXPERIMENT["boltz2"]
    first_opt = EXPERIMENT["models"][MODELS[0]]["option"]
    raw = {"recipe_id": RECIPE, "stage": STAGE, "role": "evaluation", "backend": "boltz2",
           "resources": {"job_class": "gpu_standard", "option": first_opt, "time": e["time"], "mem": e["mem"], "cpus": e["cpus"]},
           "command": "echo base recipe of the core-nine template-dependence extension; per-task commands are derived\n", "expected_outputs": [],
           "params": {"experiment_version": VERSION, "experiment_hash": experiment_hash(), "job_keys": sorted(j["job_key"] for j in jobs)},
           "scheduling": {"max_in_flight": 8, "active": False},
           "description": f"template_dependence_core9 ({PREREG}); tasks are created and submitted by `python -m glp1r_design.template_dependence_core9 run`, never by the controller "
                          "(active: false, no file in configs/recipes)"}
    r, errs, _ = campaign.validate_recipe(raw, source="<template_dependence_core9>")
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
    """sbatch calls of the extension recorded in ledger/jobs.jsonl: one `intent` event is written before EVERY real sbatch call (a failed call counts too)."""
    n = 0
    for ev in slurm.read_events():
        if ev.get("event") == "intent" and any(str(t.get("recipe_id", "")).startswith(RECIPE_PREFIX) for t in ev.get("tasks", [])):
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


COLLECT_COMMAND = ("export PYTHONNOUSERSITE=1\nPY={py}\n\"$PY\" -m glp1r_design.template_dependence_core9 collect && echo '{{\"ok\": true}}' > collect_ok.json\n")


def finalize(*, dry_run: bool = False, wait_for_jobs: bool = True, now: float | None = None) -> dict:
    """Submit ONE CPU task (`collect`) after the array jobs ended (dependency afterany: a failed GPU task still lets the collect run and show the failure)."""
    now = time.time() if now is None else now
    cfg = slurm.load_config()
    rs = runs()
    out: dict[str, Any] = {"dry_run": dry_run, "runs": {k: v.run_id for k, v in rs.items()}}
    if RECIPE not in rs and wait_for_jobs:
        out["state"] = "refused: the extension run does not exist yet (run `run` first)"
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
           "description": "collect of template_dependence_core9 (CPU; geometry + gates + receptor arrangement, no statistics); never run by the controller"}
    r, errs, _ = campaign.validate_recipe(raw, source="<template_dependence_core9-collect>")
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


# ------------------------------------------------------------------------------------------------------------------------ run identity with v1 (gate G6)


def _norm_cmd(cmd: Sequence[str]) -> list[str]:
    """The `boltz predict` command without the input directory (token after `predict`), `--out_dir <path>` and `--seed <n>`: what must not differ between batches."""
    out: list[str] = []
    skip = False
    for k, tok in enumerate(cmd):
        if skip:
            skip = False
            continue
        if tok in ("--out_dir", "--seed"):
            skip = True
            continue
        if k == 2 and len(cmd) > 1 and cmd[1] == "predict":
            continue
        out.append(str(tok))
    return out


def seed_identity(manifest: Mapping[str, Any]) -> dict:
    ex = manifest.get("extra") or {}
    tp = ex.get("template") or {}
    return {"boltz2_version": ex.get("boltz2_version"), "boltz2_ckpt_sha256": (manifest.get("params") or {}).get("boltz2_ckpt_sha256"),
            "template_sha256": tp.get("template_sha256"), "template_source_sha256": tp.get("source_sha256"), "boltz_predict_flags": _norm_cmd(manifest.get("command") or [])}


def run_identity(run_dir: Path) -> dict[str, list[str]]:
    """{'<model>|<arm>': sorted unique identity records (JSON strings)} over the seed manifests of all tasks of one run."""
    out: dict[str, set[str]] = {}
    for jf in sorted(Path(run_dir).glob("tasks/*/job.json")):
        job = read_json(jf)
        key = f"{job['receptor_model_id']}|{job['arm']}"
        for mf in sorted((jf.parent / "boltz2").glob("seed_*/manifest.json")):
            out.setdefault(key, set()).add(json.dumps(seed_identity(read_json(mf)), sort_keys=True))
    return {k: sorted(v) for k, v in out.items()}


def identity_check(new: Mapping[str, Sequence[str]], old: Mapping[str, Sequence[str]]) -> dict:
    """Gate G6: for every (model, arm) of the extension, the identity records of the new tasks must be among those of v1 (same Boltz-2 version, checkpoint, template, flags)."""
    rows, ok = [], bool(new)
    for key in sorted(new):
        ref = set(old.get(key, []))
        got = set(new[key])
        good = bool(ref) and got <= ref and all(json.loads(g)["boltz2_version"] and json.loads(g)["template_sha256"] for g in got)
        ok = ok and good
        rows.append({"condition": key, "n_new_variants": len(got), "n_v1_variants": len(ref), "ok": good})
    return {"ok": ok, "conditions": rows, "checked": True}


def v1_run_dir() -> Path:
    return paths.ROOT / PARENT["run_dir"]


# ------------------------------------------------------------------------------------------------------------------------ collect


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
    """One row per (receptor model, arm): planned vs obtained structures, designs with an incomplete cell (< 80% of 25 after the gates, gate G4), receptor core drift."""
    import numpy as np
    import pandas as pd

    per = len(SEEDS) * EXPERIMENT["boltz2"]["diffusion_samples"]
    need = EXPERIMENT["gates"]["cell_min_share"] * per
    cond: dict[tuple, dict] = {}
    for j in plan_jobs:
        c = cond.setdefault((j["receptor_model_id"], j["arm"]), {"planned": 0, "designs": set()})
        c["planned"] += len(j["binders"]) * per
        c["designs"] |= {b["binder_id"] for b in j["binders"]}
    rows = []
    for (model, arm), c in sorted(cond.items()):
        sub = table[(table.receptor_model_id == model) & (table.arm == arm)] if len(table) else table
        ok = sub[sub["gate_pass"]] if len(sub) else sub
        cnt = ok.groupby("binder_id").size().to_dict() if len(ok) else {}
        short = sorted(d for d in c["designs"] if cnt.get(d, 0) < need)
        med = float(np.nanmedian(ok["geom_align_rmsd_A"].astype(float))) if len(ok) else None
        rows.append({"receptor_model_id": model, "arm": arm, "n_planned_structures": c["planned"], "n_structures": int(len(sub)), "n_gate_pass": int(len(ok)),
                     "n_designs": len(c["designs"]), "n_designs_incomplete": len(short), "designs_incomplete": ";".join(short), "incomplete": bool(short), "median_core_drift_A": med})
    return pd.DataFrame(rows)


def collect(*, workers: int = 8) -> dict:
    """Gather, shared geometry code path, gates, receptor-arrangement metrics. Writes ONLY under runs/<run>/controls/. No statistic."""
    import pandas as pd

    rs = runs()
    if RECIPE not in rs:
        raise SystemExit("no extension run found: run `python -m glp1r_design.template_dependence_core9 run` first")
    run_info = rs[RECIPE]
    out = CC.controls_dir(run_info)
    plan_jobs = read_json(run_info.dir / "controls" / "plan.json")["jobs"]
    rows, fails = gather(run_info)
    cols = X.EXT_ID_COLS + ["arm", "chunk", "receptor_chain", "designed_chain", "design_first_residue", "design_last_residue"] + CC.PRED_COLS
    CC.write_tsv(out / "predictions_index.tsv", rows, cols)
    geom_dirs = T.strata_geometry(rows, out) if rows else {}
    merged, _g = CC.merge_structures(rows, geom_dirs)
    g2: list[dict] = []
    arr_fail: list[dict] = []
    if len(merged):
        merged, g2 = X.apply_gates(merged)
        jobs_args = [(str(r.structure_path), str(r.receptor_model_id), int(r.design_first_residue), int(r.design_last_residue)) for r in merged.itertuples()]
        if workers > 1 and len(jobs_args) > 8:
            from multiprocessing import Pool

            with Pool(workers) as pool:
                arr = pool.map(T.structure_arrangement, jobs_args, chunksize=16)
        else:
            arr = [T.structure_arrangement(a) for a in jobs_args]
        adf = pd.DataFrame([{c: a.get(c) for c in T.ARRANGEMENT_COLS} for a in arr])
        for i, a in enumerate(arr):
            if "error" in a:
                arr_fail.append({"run_id": run_info.run_id, "prediction_id": merged.iloc[i]["prediction_id"], "reason": "arrangement_failed", "detail": a["error"]})
        merged = pd.concat([merged.reset_index(drop=True), adf], axis=1)
        merged.to_csv(out / "results_structures.tsv", sep="\t", index=False)
    gf = CC.geometry_failures(geom_dirs)
    qc = condition_qc(plan_jobs, merged if len(merged) else pd.DataFrame(), fails)
    qc.to_csv(out / "conditions_qc.tsv", sep="\t", index=False)
    ident = run_identity(run_info.dir)
    ident_chk = identity_check(ident, run_identity(v1_run_dir()))
    atomic_write_json(out / "identity_with_v1.json", {"new": ident, "check": ident_chk})
    guard = X.geometry_guard()
    n_nogeom = int(merged["geom_reference_model_id"].isna().sum()) if len(merged) and "geom_reference_model_id" in merged else 0
    all_fail = fails + g2 + arr_fail + [{"stage": "geometry", **x} for x in gf]
    CC.write_tsv(out / "failures.tsv", all_fail, sorted({k for r in all_fail for k in r} | {"reason"}))
    summary = {"utc": utc_now_iso(), "experiment_version": VERSION, "experiment_hash": experiment_hash(), "frozen_experiment_hash": C.experiment_hash(), "run_id": run_info.run_id,
               "n_structures": len(rows), "n_gate_pass": int(merged["gate_pass"].sum()) if len(merged) else 0, "n_failures_gather": len(fails), "n_failures_mask_gate": len(g2),
               "n_failures_geometry": len(gf), "n_failures_arrangement": len(arr_fail), "n_without_geometry": n_nogeom, "geometry_strata": sorted(geom_dirs), "geometry_guard": guard,
               "n_conditions_incomplete": int(qc["incomplete"].sum()) if len(qc) else 0, "identity_with_v1_ok": ident_chk["ok"], "module_sha256": sha256_file(Path(__file__)),
               "preregistration": PREREG, "note": "no statistic is computed here; gate columns, conditions_qc.tsv and identity_with_v1.json are inputs of the analysis stage"}
    atomic_write_json(out / "collect_summary.json", summary)
    return summary


# ------------------------------------------------------------------------------------------------------------------------ analysis (preregistered rules, sections 5-7)


def thresholds_problems() -> list[str]:
    """The thresholds that geometry.yaml holds NOW must be the numbers registered in the block (and in v1); otherwise the analysis refuses to run."""
    bad = []
    crit = T.geometry_criteria()
    for k, v in RULES["criteria_values_from_geometry_yaml"].items():
        if crit.get(k) != v:
            bad.append(f"configs/geometry.yaml criteria.{k} = {crit.get(k)!r}, registered {v!r}")
    if T.alignment_max_core_rmsd() != RULES["frame_valid_max_core_rmsd_A"]:
        bad.append(f"configs/geometry.yaml alignment.max_core_rmsd_A = {T.alignment_max_core_rmsd()}, registered {RULES['frame_valid_max_core_rmsd_A']}")
    return bad


def _read_tsv(path: Path):
    import pandas as pd

    return pd.read_csv(path, sep="\t", low_memory=False) if Path(path).is_file() else None


def v1_regression(cand1, status1, published, arms_published) -> dict:
    """Gate G7 (second part): the v1 labels, shares and arm statuses recomputed by this code path equal the published v1 tables."""
    import numpy as np

    problems: list[str] = []
    if published is None or arms_published is None:
        return {"checked": False, "ok": False, "problems": ["published v1 candidate/arm tables are missing"], "n_compared": 0}
    key = ["cand_id", "receptor_model_id", "arm"]
    a = cand1.set_index(key)
    b = published.set_index(key)
    if set(a.index) != set(b.index):
        problems.append(f"row sets differ: {len(set(a.index) ^ set(b.index))} rows only on one side")
    n = 0
    for idx in sorted(set(a.index) & set(b.index)):
        n += 1
        if str(a.loc[idx, "label"]) != str(b.loc[idx, "label"]):
            problems.append(f"{idx}: label {a.loc[idx, 'label']} != published {b.loc[idx, 'label']}")
        if int(a.loc[idx, "n_retained"]) != int(b.loc[idx, "n_retained"]) or int(a.loc[idx, "n_structures"]) != int(b.loc[idx, "n_structures"]):
            problems.append(f"{idx}: counts differ")
        sa, sb = a.loc[idx, "share_retained"], b.loc[idx, "share_retained"]
        if not (np.isclose(float(sa), float(sb), atol=1e-9)):
            problems.append(f"{idx}: share_retained {sa} != published {sb}")
    for r in arms_published.to_dict("records"):
        k = (r["receptor_model_id"], r["arm"])
        if k not in status1:
            problems.append(f"arm {k}: not recomputed")
        elif status1[k]["status"] != r["status"] or int(status1[k]["n_positive_retained"]) != int(r["n_positive_retained"]) or int(status1[k]["n_decoy_retained"]) != int(r["n_decoy_retained"]):
            problems.append(f"arm {k}: status/counts differ from the published v1 arm table")
    return {"checked": True, "ok": not problems, "problems": problems[:20], "n_problems": len(problems), "n_compared": n}


def _write_tsv(df, path: Path) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    df.to_csv(tmp, sep="\t", index=False)
    tmp.replace(path)


def t1_criteria(d):
    import numpy as np
    import pandas as pd

    rows = []
    flags = ("t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain", "t_no_overlap", "pose_matched", "frame_valid", "retained")
    meds = (("geom_tip_contact_fraction", "median_tip_contact_fraction"), ("geom_tip_containment", "median_tip_containment"), ("geom_tip_depth_res1to3_A", "median_tip_depth_res1to3_A"),
            ("geom_n_severe_overlaps", "median_severe_overlaps"))
    for (b, m, a), g in d[d.binder_id.isin(CORE_NINE)].groupby(["binder_id", "receptor_model_id", "arm"]):
        row: dict[str, Any] = {"cand_id": b, "receptor_model_id": m, "arm": a, "n_structures": len(g)}
        for c in flags:
            row["share_" + c[2:] if c.startswith("t_") else "share_" + c] = float(g[c].mean())
        for src, name in meds:
            v = pd.to_numeric(g[src], errors="coerce")
            row[name] = float(np.nanmedian(v)) if v.notna().any() else None
        rows.append(row)
    return pd.DataFrame(rows)


def t2_iptm(d):
    import numpy as np
    import pandas as pd

    d = d.copy()
    d["iptm"] = pd.to_numeric(d.pred_iptm, errors="coerce")
    d["ipsae"] = pd.to_numeric(d.pred_ipsae_min, errors="coerce")
    d["conf"] = 0.8 * d["iptm"] + 0.2 * pd.to_numeric(d.pred_ptm, errors="coerce")
    dec = d[d.cls == "decoy"].groupby(["receptor_model_id", "arm", "binder_id"]).iptm.median().groupby(["receptor_model_id", "arm"]).max().to_dict()
    rows = []
    for (b, m, a), g in d[d.binder_id.isin(CORE_NINE)].groupby(["binder_id", "receptor_model_id", "arm"]):
        top = g.loc[g.groupby("seed")["conf"].idxmax().dropna()] if g["conf"].notna().any() else g.iloc[0:0]
        q = lambda s, p: float(np.nanpercentile(s, p)) if s.notna().any() else None  # noqa: E731
        rows.append({"cand_id": b, "receptor_model_id": m, "arm": a, "n_structures": len(g), "median_ipTM": q(g.iptm, 50), "ipTM_q25": q(g.iptm, 25), "ipTM_q75": q(g.iptm, 75),
                     "median_ipSAE_min": q(g.ipsae, 50), "ipSAE_q25": q(g.ipsae, 25), "ipSAE_q75": q(g.ipsae, 75),
                     "median_rank0_ipTM_per_seed": float(top.iptm.median()) if len(top) else None, "highest_decoy_median_ipTM": dec.get((m, a)),
                     "median_ipTM_above_highest_decoy": (bool(q(g.iptm, 50) > dec[(m, a)]) if (m, a) in dec and g.iptm.notna().any() else None)})
    out = pd.DataFrame(rows)
    if len(out):
        piv = out.pivot_table(index=["cand_id", "receptor_model_id"], columns="arm", values="median_ipTM")
        if {"soft", "forced"} <= set(piv.columns):
            out = out.merge((piv["soft"] - piv["forced"]).rename("soft_minus_forced_median_ipTM").reset_index(), on=["cand_id", "receptor_model_id"], how="left")
    return out


def t3_receptor(d):
    import numpy as np
    import pandas as pd

    cols = ("rec_tm_rmsd_A", "rec_ecd_shift_A", "rec_ecd_rot_deg")
    fa = d[d.cls == "full_agonist"]
    far = {(m, a): {c: float(np.nanmedian(pd.to_numeric(g[c], errors="coerce"))) for c in cols} | {"share": float(g.active_like.mean())} for (m, a), g in fa.groupby(["receptor_model_id", "arm"])}
    rows = []
    for (b, m, a), g in d[d.binder_id.isin(CORE_NINE)].groupby(["binder_id", "receptor_model_id", "arm"]):
        row = {"cand_id": b, "receptor_model_id": m, "arm": a, "n_structures": len(g)}
        for c in cols:
            v = pd.to_numeric(g[c], errors="coerce")
            row["median_" + c] = float(np.nanmedian(v)) if v.notna().any() else None
            row["full_agonists_median_" + c] = far.get((m, a), {}).get(c)
        row["share_receptor_active_like"] = float(g.active_like.mean())
        row["full_agonists_share_receptor_active_like"] = far.get((m, a), {}).get("share")
        rows.append(row)
    return pd.DataFrame(rows)


def t4_partial_agonist(d, cand):
    """Soft-arm retained share of each design beside the weak/partial-agonist control and the full agonists of the same model (juxtaposition only)."""
    import pandas as pd

    def share(model, arm, cls=None, binder=None):
        g = d[(d.receptor_model_id == model) & (d.arm == arm)]
        g = g[g.cls == cls] if cls else g[g.binder_id == binder]
        return float(g.retained.mean()) if len(g) else None

    rows = []
    for r in cand[cand.arm == "soft"].to_dict("records"):
        m = r["receptor_model_id"]
        rows.append({"cand_id": r["cand_id"], "receptor_model_id": m, "design_forced": r["reference_share_forced"], "design_soft": r["share_retained"],
                     "partial_agonist_forced": share(m, "forced", binder="CTRL-GLP1-9-36NH2"), "partial_agonist_soft": share(m, "soft", binder="CTRL-GLP1-9-36NH2"),
                     "full_agonists_forced": share(m, "forced", cls="full_agonist"), "full_agonists_soft": share(m, "soft", cls="full_agonist"),
                     "decoys_forced": share(m, "forced", cls="decoy"), "decoys_soft": share(m, "soft", cls="decoy")})
    return pd.DataFrame(rows)


def t5_other_predictor(cand):
    import pandas as pd

    tsv = _read_tsv(paths.ROOT / EXPERIMENT["core_nine_source"]["file"])
    soft = cand[cand.arm == "soft"].pivot_table(index="cand_id", columns="receptor_model_id", values="label", aggfunc="first")
    soft.columns = [f"soft_label_{c}" for c in soft.columns]
    out = soft.reset_index()
    if tsv is not None:
        keep = [c for c in ("cand_id", "af2_class", "af2_k", "b2_class_rederived", "af2_6X18_mature_tip_fraction", "af2_6X18_mature_iptm", "b2_iptm_6X18_mature", "total_support") if c in tsv.columns]
        out = out.merge(tsv[keep], on="cand_id", how="left")
    return out


def cross_model9(cand) -> dict[str, str]:
    out = {}
    soft = cand[cand.arm == "soft"]
    for cid, g in soft.groupby("cand_id"):
        labs = g.set_index("receptor_model_id").label.to_dict()
        out[cid] = "consistent" if len(set(labs.values())) == 1 and len(labs) == len(MODELS) else ("model_dependent" if len(labs) == len(MODELS) else "incomplete")
    return out


def t6_glance(cand, cross: Mapping[str, str]):
    import pandas as pd

    rows = []
    for cid in CORE_NINE:
        row: dict[str, Any] = {"cand_id": cid, "position": CORE_NINE.index(cid) + 1, "origin": "v1_reused" if cid in {c for c, _ in EXPERIMENT["reused_designs"]} else "core9_new"}
        for m in MODELS:
            f = cand[(cand.cand_id == cid) & (cand.receptor_model_id == m) & (cand.arm == "forced")]
            s = cand[(cand.cand_id == cid) & (cand.receptor_model_id == m) & (cand.arm == "soft")]
            row[f"{m}_forced"] = float(f.share_retained.iloc[0]) if len(f) else None
            row[f"{m}_soft"] = float(s.share_retained.iloc[0]) if len(s) else None
            row[f"{m}_label"] = str(s.label.iloc[0]) if len(s) else "NO_DATA"
        row["cross_model"] = cross.get(cid, "incomplete")
        rows.append(row)
    return pd.DataFrame(rows)


CAND_OUT_COLS = T.CAND_COLS + ["origin", "v1_label_if_reused", "v1_none_label_if_reused"]


def evaluate(v1_raw, new_raw, *, ref_yard, v1_published, v1_arms_published, identity, v1_hash_ok: bool = True, params: Mapping[str, Any] | None = None) -> dict:
    """Pure function of its inputs (tables in, tables out); `analyze` wraps the file reading and writing. See the preregistration sections 5-7."""
    import pandas as pd

    params = dict(params or T.default_params())
    reused = {c for c, _ in EXPERIMENT["reused_designs"]}
    # --- v1 side, exactly as v1 analysed it: regression of the published labels (G7) and the v1 `none` result for the reused design
    d1_0 = T.add_flags(v1_raw)
    lim1 = T.yardstick_limits(d1_0, ref_yard)
    d1 = T.add_active_like(d1_0, lim1)
    cand1, status1 = T.candidate_table(d1, params)
    reg = v1_regression(cand1, status1, v1_published, v1_arms_published)
    reg["v1_results_sha256_matches_registered"] = bool(v1_hash_ok)
    reg["ok"] = bool(reg["ok"] and v1_hash_ok)
    # --- the extension table: reused v1 calibration rows (forced + soft arms; controls, decoys, the reused design) + the new designs
    keep = v1_raw[v1_raw["arm"].isin(PERMITTED_ARMS) & ((v1_raw["kind"] != "candidate") | v1_raw["binder_id"].isin(reused))].copy()
    keep["origin"] = "v1_reused"
    new = new_raw[new_raw["arm"].isin(PERMITTED_ARMS)].copy()
    new["origin"] = "core9_new"
    comb_raw = pd.concat([keep, new], ignore_index=True)
    d0 = T.add_flags(comb_raw)
    lim = T.yardstick_limits(d0, ref_yard)
    lim_equal = all(abs(lim.get(m, {}).get(k, float("nan")) - v) < 1e-9 for m, vs in lim1.items() for k, v in vs.items() if v == v)
    reg["yardstick_limits_equal_v1"] = bool(lim_equal)
    reg["ok"] = bool(reg["ok"] and lim_equal)
    d = T.add_active_like(d0, lim)
    cand_all, status = T.candidate_table(d, params)
    cand = cand_all[cand_all.arm.isin(PERMITTED_ARMS)].copy()
    # gate G4 for design cells: a cell with fewer than 80% of its 25 planned structures has no label
    need = EXPERIMENT["gates"]["cell_min_share"] * len(SEEDS) * EXPERIMENT["boltz2"]["diffusion_samples"]
    cnt = cand.set_index(["cand_id", "receptor_model_id", "arm"]).n_structures.to_dict()
    for i, r in cand.iterrows():
        if r["arm"] == "soft" and (cnt.get((r["cand_id"], r["receptor_model_id"], "soft"), 0) < need or cnt.get((r["cand_id"], r["receptor_model_id"], "forced"), 0) < need):
            cand.at[i, "label"] = "NO_DATA"
    cand["origin"] = cand["cand_id"].map(lambda c: "v1_reused" if c in reused else "core9_new")
    pub1 = cand1.set_index(["cand_id", "receptor_model_id", "arm"]).label.to_dict()
    cand["v1_label_if_reused"] = [pub1.get((r.cand_id, r.receptor_model_id, r.arm)) if r.origin == "v1_reused" else None for r in cand.itertuples()]
    cand["v1_none_label_if_reused"] = [pub1.get((r.cand_id, r.receptor_model_id, "none")) if r.origin == "v1_reused" else None for r in cand.itertuples()]
    cand = cand[CAND_OUT_COLS]
    g5 = {m: bool(status.get((m, "forced"), {}).get("g5_reference_reproduced")) for m in sorted(d.receptor_model_id.unique())}
    withheld = None
    if not reg["ok"]:
        withheld = "V1_REGRESSION_FAILED"
    elif not identity.get("ok"):
        withheld = "CALIBRATION_NOT_TRANSFERABLE"
    elif not all(g5.values()):
        withheld = "REFERENCE_NOT_REPRODUCED"
    cand_registered = cand.copy()
    if withheld:
        cand["label"] = cand["label"].where(cand["arm"] == "forced", withheld)
    arms = pd.DataFrame([{**v, "source": "recomputed from the reused v1 controls"} for v in status.values()] +
                        [{**v, "source": "v1 result quoted, arm not re-run"} for k, v in sorted(status1.items()) if k[1] == "none"])
    dd = d.copy()
    dd.loc[dd.cls == "design", "cls"] = "core9_design"
    classes = pd.DataFrame(T.class_table(dd))
    disc = pd.DataFrame(T.iptm_discrimination(d))
    sens = pd.DataFrame(T.sensitivity_table(comb_raw, cand_registered, lim))
    cross = cross_model9(cand)
    labels = T.label_counts(cand)
    tables = {"T1_criteria": t1_criteria(d), "T2_iptm": t2_iptm(d), "T3_receptor": t3_receptor(d), "T4_partial_agonist": t4_partial_agonist(d, cand), "T5_other_predictor": t5_other_predictor(cand),
              "T6_glance": t6_glance(cand, cross)}
    return {"d": d, "comb_raw": comb_raw, "cand": cand, "cand_registered": cand_registered, "status": status, "status_v1": status1, "arms": arms, "classes": classes, "disc": disc, "sens": sens,
            "limits": lim, "gates": {"G5": g5, "G6": identity, "G7": reg}, "withheld": withheld, "cross": cross, "labels": labels, "tables": tables, "params": params}


def _js(o: Any) -> Any:
    import numpy as np

    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def analyze(*, table: str | Path | None = None, out_dir: str | Path | None = None, v1_table: str | Path | None = None, yard: Mapping | None = None,
            published=None, arms_published=None, identity: Mapping | None = None) -> dict:
    """Apply the preregistered rules (sections 5-7) to the reused v1 calibration table and the collected table of the extension; write the result tables and the report."""
    import pandas as pd

    probs = thresholds_problems()
    if probs:
        raise SystemExit("refused (no label is written): " + "; ".join(probs))
    v1_file = Path(v1_table) if v1_table else paths.ROOT / PARENT["results_structures"]
    v1_hash_ok = sha256_file(v1_file)[:16] == PARENT["results_structures_sha256_16"]
    v1_raw = T.load_results(v1_file)
    new_dir = None
    if table is None:
        rs = runs()
        if RECIPE not in rs:
            raise SystemExit("no extension run found")
        new_dir = rs[RECIPE].dir
        table = new_dir / "controls" / "results_structures.tsv"
    new_raw = T.load_results(table)
    if not len(new_raw):
        raise SystemExit("no gate-passing structure in the extension table")
    ref_yard = dict(yard) if yard is not None else {m: T.reference_yardstick(m) for m in sorted(v1_raw.receptor_model_id.unique())}
    pub = published if published is not None else _read_tsv(paths.ROOT / PARENT["candidates_tsv"])
    arms_pub = arms_published if arms_published is not None else _read_tsv(paths.ROOT / PARENT["arms_tsv"])
    if identity is None:
        identity = identity_check(run_identity(new_dir), run_identity(v1_run_dir())) if new_dir is not None else {"ok": False, "checked": False}
    out = Path(out_dir) if out_dir else paths.REPORTS
    out.mkdir(parents=True, exist_ok=True)
    ev = evaluate(v1_raw, new_raw, ref_yard=ref_yard, v1_published=pub, v1_arms_published=arms_pub, identity=identity, v1_hash_ok=v1_hash_ok)
    d, cand = ev["d"], ev["cand"]
    per = d[d.binder_id.isin(CORE_NINE)]
    per = per[[c for c in per.columns if c != "structure_path"] + (["structure_path"] if "structure_path" in per else [])]
    files = {"candidates": cand, "arms": ev["arms"], "controls": ev["classes"], "per_structure": per}
    for k, v in ev["tables"].items():
        files[k] = v
    for name, df in files.items():
        _write_tsv(df, out / f"{OUT_PREFIX}_{name}.tsv")
    atomic_write_text(out / f"{OUT_PREFIX}_results.md", render_report(ev, v1_hash_ok))
    got = set(cand.cand_id)
    summary = {"utc": utc_now_iso(), "experiment_version": VERSION, "experiment_hash": experiment_hash(), "n_structures_new": int(len(new_raw)), "n_structures_v1_reused": int((d.origin == "v1_reused").sum()),
               "gates": json.loads(json.dumps(ev["gates"], default=_js)), "withheld": ev["withheld"], "label_counts": ev["labels"], "cross_model": ev["cross"],
               "designs_without_rows": sorted(set(CORE_NINE) - got), "arm_status": {f"{k[0]}|{k[1]}": v["status"] for k, v in ev["status"].items()},
               "v1_results_sha256_16": sha256_file(v1_file)[:16], "v1_results_sha256_matches_registered": v1_hash_ok, "module_sha256": sha256_file(Path(__file__)),
               "v1_module_sha256": sha256_file(Path(T.__file__)), "out_dir": str(out)}
    atomic_write_json(out / f"{OUT_PREFIX}_analysis.json", json.loads(json.dumps(summary, default=_js)))
    return summary


def regression() -> dict:
    """Gate G7 on the real v1 files, without any new prediction: the extension's code path reproduces the published v1 labels, arm statuses and yardstick limits."""
    v1_file = paths.ROOT / PARENT["results_structures"]
    v1_raw = T.load_results(v1_file)
    ref_yard = {m: T.reference_yardstick(m) for m in sorted(v1_raw.receptor_model_id.unique())}
    params = T.default_params()
    d0 = T.add_flags(v1_raw)
    d = T.add_active_like(d0, T.yardstick_limits(d0, ref_yard))
    cand1, status1 = T.candidate_table(d, params)
    reg = v1_regression(cand1, status1, _read_tsv(paths.ROOT / PARENT["candidates_tsv"]), _read_tsv(paths.ROOT / PARENT["arms_tsv"]))
    reg["v1_results_sha256_matches_registered"] = sha256_file(v1_file)[:16] == PARENT["results_structures_sha256_16"]
    reg["published_candidates_sha256_matches_registered"] = sha256_file(paths.ROOT / PARENT["candidates_tsv"])[:16] == PARENT["candidates_tsv_sha256_16"]
    reg["thresholds_problems"] = thresholds_problems()
    reg["ok"] = bool(reg["ok"] and reg["v1_results_sha256_matches_registered"] and not reg["thresholds_problems"])
    return reg


def render_report(ev: Mapping[str, Any], v1_hash_ok: bool) -> str:
    md_table = T.md_table
    fmt = T._fmt
    d, cand, gates = ev["d"], ev["cand"], ev["gates"]
    o: list[str] = []
    A = o.append
    A("# Receptor-template dependence of the predicted poses, extension to the core nine: results (`template_dependence_core9/v1`)\n")
    A(f"Generated {utc_now_iso()} by `python -m glp1r_design.template_dependence_core9 analyze`; rules, thresholds and definitions are those of `{PREREG}` (written before any prediction of "
      "this extension existed) and, unchanged, of `reports/template_dependence.md` (v1). Everything below is a COMPUTATIONAL pose statistic of predicted structures (Boltz-2, empty MSA); it is not "
      "evidence of binding strength, of potency or efficacy, or of receptor activation by any design, and the labels are annotations, not selection decisions. The calibration (known agonists, "
      "partial agonist, antagonist, biased agonist, shuffled decoys; seeds 201-205) is REUSED from v1 and was not re-run; the `none` arm was not run because it was uninformative in v1.\n")
    if ev["withheld"]:
        A(f"**All labels of the soft arm are withheld: `{ev['withheld']}`.** A gate of section 4 failed; this is a setup problem to be diagnosed, not a result about any design.\n")
    A("## 0. Gates\n")
    g7 = gates["G7"]
    A(md_table(["gate", "result", "detail"], [
        ["G5 forced arm reproduces the full-agonist pose (>= 90% pose-matched; recomputed from the reused v1 controls)", all(gates["G5"].values()), ", ".join(f"{m}: {v}" for m, v in gates["G5"].items())],
        ["G6 run identity with v1 (Boltz-2 version, checkpoint, template, flags)", bool(gates["G6"].get("ok")), f"checked: {gates['G6'].get('checked')}; " + "; ".join(f"{r['condition']}: {r['ok']}" for r in gates["G6"].get("conditions", []))],
        ["G7 v1 results table has the registered sha256", v1_hash_ok, PARENT["results_structures_sha256_16"]],
        ["G7 v1 labels, counts, arm statuses reproduced by this code path", bool(g7.get("checked") and not g7.get("problems")), f"{g7.get('n_compared')} rows compared; problems: {g7.get('n_problems', 0)}"],
        ["G7 yardstick limits equal v1", bool(g7.get("yardstick_limits_equal_v1")), ""]]))
    A(f"Structures analysed: {int((d.origin == 'core9_new').sum())} new (gate-passing) + {int((d.origin == 'v1_reused').sum())} reused from v1 (forced and soft arms only). Retained = pose-matched AND frame-valid (preregistration 5).\n")
    A("## 1. The nine at a glance (labels of the soft arm; shares of retained structures, 25 per cell)\n")
    t6 = ev["tables"]["T6_glance"]
    cols = ["position", "cand_id", "origin"] + [f"{m}_{k}" for m in MODELS for k in ("forced", "soft", "label")] + ["cross_model"]
    A(md_table(["#", "design", "origin"] + [f"{m.split('_')[0]} {k}" for m in MODELS for k in ("forced", "soft", "soft label")] + ["cross-model"], [[r[c] for c in cols] for r in t6.to_dict("records")]))
    for m in MODELS:
        v = ev["labels"].get(f"{m}|soft", {})
        A(f"* {m}: " + (", ".join(f"{n} x {lab}" for lab, n in sorted(v.items())) if v else "no label"))
    n_cons = sum(1 for v in ev["cross"].values() if v == "consistent")
    A(f"* Cross-model (never pooled): {n_cons} of {len(ev['cross'])} designs have equal soft labels in the two receptor models.\n")
    A("`TEMPLATE_INDEPENDENT_POSE` means independence from the flat-bottom enforcement only: in the soft arm the receptor-only template is still an input and the receptor stays in the active "
      "conformer. It is not independence from the active-state receptor, not evidence of binding strength and not evidence of activation. `NO_REFERENCE_POSE` means that the production pose is not "
      "reproduced at the new seeds even with the forced template.\n")
    A("## 2. Arms calibrated by the reused controls (rules A1-A3; the `none` result is quoted from v1)\n")
    ac = ["receptor_model_id", "arm", "n_positive_structures", "share_positive_retained", "positive_sequences_with_retained", "n_decoy_structures", "share_decoy_retained", "status", "source"]
    A(md_table(ac, [[r.get(c) for c in ac] for r in ev["arms"].to_dict("records")]))
    A("## 3. Design labels (reference = forced arm at seeds 201-205 of the same model)\n")
    A(md_table(["design", "origin", "model", "arm", "n", "share retained", "Wilson 95%", "frame-valid", "pose given frame", "ipTM median", "label"],
               [[r["cand_id"], r["origin"], r["receptor_model_id"], r["arm"], r["n_structures"], r["share_retained"], f"{fmt(r['wilson_lo'], 2)}-{fmt(r['wilson_hi'], 2)}", r["share_frame_valid"],
                 r["share_pose_given_frame_valid"], r["median_iptm"], r["label"]] for r in cand.sort_values(["receptor_model_id", "cand_id", "arm"]).to_dict("records")]))
    A("For G1R-PEP2-211afce17faa the rows are the v1 structures (not re-run); its v1 `none` result is "
      + ", ".join(f"{r.receptor_model_id}: {r.v1_none_label_if_reused}" for r in cand[(cand.origin == 'v1_reused') & (cand.arm == 'soft')].itertuples()) + ".\n")
    A("## 4. Soft-arm retained share beside the weak/partial-agonist control and the full agonists (juxtaposition; n = 1 partial sequence; no rule, no claim about efficacy)\n")
    t4 = ev["tables"]["T4_partial_agonist"]
    c4 = ["cand_id", "receptor_model_id", "design_forced", "design_soft", "partial_agonist_forced", "partial_agonist_soft", "full_agonists_forced", "full_agonists_soft", "decoys_forced", "decoys_soft"]
    A(md_table(c4, [[r[c] for c in c4] for r in t4.to_dict("records")]))
    A("## 5. Which pose criterion a design loses (T1; shares of structures passing each criterion separately; they overlap)\n")
    t1 = ev["tables"]["T1_criteria"]
    c1 = ["cand_id", "receptor_model_id", "arm", "share_dual", "share_forward", "share_no_exterior", "share_tip_contact", "share_tip_contain", "share_frame_valid", "share_retained",
          "median_tip_contact_fraction", "median_tip_depth_res1to3_A"]
    A(md_table(c1, [[r[c] for c in c1] for r in t1.to_dict("records")]))
    A("## 6. ipTM and ipSAE_min (T2; descriptive; the highest single-decoy median ipTM of the reused decoys is given for the same arm and model)\n")
    t2 = ev["tables"]["T2_iptm"]
    c2 = ["cand_id", "receptor_model_id", "arm", "median_ipTM", "median_ipSAE_min", "median_rank0_ipTM_per_seed", "highest_decoy_median_ipTM", "median_ipTM_above_highest_decoy"]
    A(md_table(c2, [[r.get(c) for c in c2] for r in t2.to_dict("records")]))
    A("## 7. Receptor side (T3; medians under the core transform; the reused full agonists of the same arm beside them)\n")
    t3 = ev["tables"]["T3_receptor"]
    c3 = ["cand_id", "receptor_model_id", "arm", "median_rec_tm_rmsd_A", "full_agonists_median_rec_tm_rmsd_A", "median_rec_ecd_shift_A", "full_agonists_median_rec_ecd_shift_A", "median_rec_ecd_rot_deg",
          "full_agonists_median_rec_ecd_rot_deg", "share_receptor_active_like", "full_agonists_share_receptor_active_like"]
    A(md_table(c3, [[r[c] for c in c3] for r in t3.to_dict("records")]))
    A("## 8. Facts of the other predictor and of the terminal scenarios, from `reports/core9_selection_20261018.tsv` (T5; plain juxtaposition, no association statistic)\n")
    t5 = ev["tables"]["T5_other_predictor"]
    A(md_table(list(t5.columns), [[r[c] for c in t5.columns] for r in t5.to_dict("records")]))
    A("## 9. Reused controls and the nine by class and arm\n")
    ccols = ["receptor_model_id", "arm", "class", "n_structures", "n_sequences", "share_retained", "share_pose_matched", "share_frame_valid", "share_receptor_active_like", "median_tip_contact_fraction",
             "median_tip_depth_res1to3_A", "median_ipTM"]
    A(md_table(ccols, [[r.get(c) for c in ccols] for r in ev["classes"].to_dict("records")]))
    dcols = ["receptor_model_id", "arm", "n_real_values", "n_decoy_values", "auc_ipTM_real_vs_decoy", "lowest_real_median_ipTM", "highest_decoy_median_ipTM", "separated"]
    A("ipTM as a binder-versus-decoy discriminator of the reused controls (seed-level, rank-0 structure per seed):\n")
    A(md_table(dcols, [[r.get(c) for c in dcols] for r in ev["disc"].to_dict("records")]))
    A("## 10. Sensitivity (reported, never used for a label)\n")
    s = ev["sens"]
    A(md_table(["setting", "model", "arm", "labels changed", "n", "label counts under the setting"], [[r["setting"], r["receptor_model_id"], r["arm"], r["n_labels_changed"], r["n"], r["label_counts"]] for r in s.to_dict("records")]))
    A("## 11. Limits and proposed decisions (not logged)\n")
    A("* n = 3 full-agonist sequences (2 effectively independent), 1 weak/partial, 1 antagonist, 1 biased, 4 decoys as calibration; 25 structures per cell from 5 seeds x 5 samples are not independent; "
      "Wilson intervals are optimistic; native complexes of the controls are in the Boltz-2 training data; decoys are not measured non-binders; Boltz-2 shares the model family of the generator.")
    A("* The calibration was predicted in a different batch (v1); the identity gate G6 covers software, template and flags but not GPU nondeterminism. The two receptor models ran on different GPU types (6X18: RTX 3090, 7KI0: RTX A5000).")
    A("* The soft arm is a weak perturbation of the receptor; no arm grades the dependence between soft and none, and the question without any receptor template cannot be answered with Boltz-2 (v1, none arm: UNINFORMATIVE).")
    A("* Labels near the tip-contact convention (0.66) depend on where the convention sits (section 10); a TEMPLATE_REDUCED / TEMPLATE_DEPENDENT label is a statement about that crossing, not about a collapse of the pose.")
    A("* Proposed (subject to researcher review): annotate the review sheets of the nine with the soft label and the forced and soft shares (no gate, no veto); mention TEMPLATE_REDUCED, TEMPLATE_DEPENDENT and NO_REFERENCE_POSE "
      "designs as a documented weakness of the pose hypothesis; nothing about selection, ranking, export or the exploratory-format switch follows from this extension.\n")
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
    print(f"{VERSION} {pl['experiment_hash'][:12]} extends {PARENT['version']} {PARENT['experiment_hash'][:12]} (frozen benchmark {pl['frozen_experiment_hash'][:12]}): {len(pl['jobs'])} GPU tasks")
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


def _cmd_regression(a: argparse.Namespace) -> int:
    rep = regression()
    _print(rep)
    return 0 if rep["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m glp1r_design.template_dependence_core9", description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("plan")
    q.add_argument("--json", action="store_true")
    q.add_argument("--no-verify", action="store_true")
    q.set_defaults(func=_cmd_plan)
    q = sp.add_parser("preflight")
    q.add_argument("--all", action="store_true", help="dry-run all 8 jobs (default: the first chunk of each arm of the primary model)")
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
    q.add_argument("--table", default=None, help="results_structures.tsv of the extension run (default: the extension run)")
    q.add_argument("--out-dir", default=None, help="output directory (default: reports/)")
    q.set_defaults(func=_cmd_analyze)
    q = sp.add_parser("regression")
    q.set_defaults(func=_cmd_regression)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())

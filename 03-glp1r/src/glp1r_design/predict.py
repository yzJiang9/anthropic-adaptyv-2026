"""`glp1r predict ...`: the evaluation cascade (Boltz-2 receptor-template-only, AF2-multimer v3 for finalists, reuse of BoltzGen's refold).

  glp1r predict plan      --candidates <tsv|glob..> [--profile screen|finalist] [--stage S] [--out plan.json]   cheap checks + job list (no side effects but the plan file)
  glp1r predict submit    --plan plan.json [--dry-run] [--placement earliest|lab_first]                          create run/task dirs, submit through slurm.submit
  glp1r predict run-task  --task-dir DIR            the task command (GPU): backend scripts, then collect
  glp1r predict collect   --task-dir DIR            parse backend outputs into predictions.tsv / prediction_samples.tsv (+ resources when the wrapper finished)
  glp1r predict geometry  --task-dir DIR [--all-samples] [--no-mechanism]   `evaluate` geometry of every prediction (same code as controls/candidates)
  glp1r predict finalize  --task-dir DIR | --run-id ID   collect + geometry (CPU; idempotent)
  glp1r predict prune --task-dir DIR | --run-id ID [--dry-run] [--keep-samples]   free ~85% of the disk space of finished, measured tasks
  glp1r predict sweep [--max-tasks N]               finalize every finished prediction task that has no geometry yet (idempotent)
  glp1r predict import-boltzgen --task-dir GEN_TASK_DIR    BoltzGen's own refold as predictor `boltzgen_refold` (separate label, low independence)
  glp1r predict ipsae-check --task-dir DIR          cross-check the ipSAE implementations on the real PAE matrices of a task
  glp1r predict throughput [--out reports/prediction_throughput.tsv]   seconds / GPU-hours per prediction by GPU model
  glp1r predict cluster ...                         (delegates to glp1r_design.cluster)

Design rules:
  * one prediction row = (cand_id, predictor, model_id, terminal_scenario, template_mode, seed); `prediction_id` follows the contract exactly. Strata are never
    merged: scenarios, receptor models/constructs, template modes and predictors always stay in their own rows/columns;
  * template_mode is `receptor_template_only` (receptor-chain template only, no binder coordinates) for every Boltz-2 / AF2 row produced here; a
    design-initial-guess / assisted route is NOT implemented in the cascade, and `import-boltzgen` SKIPS BoltzGen refolds of stage-2 chains (stage-1 tip templated =
    assisted, `gen_refold_template_mode`) instead of labelling them independent;
  * a failed or unparseable prediction is a row with status `failed` + reason and EMPTY metrics (never 0);
  * metrics are recorded as returned by the predictor; derived quantities (ipSAE, interface PAE, RMSDs) state their definition in `DEFINITIONS`;
  * nothing here can write into submission/.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import paths, schemas as S
from .common import atomic_write_json, atomic_write_text, get_logger, json_hash, read_json, sha256_file, utc_now_iso

log = get_logger("glp1r.predict")

PREDICTOR_BOLTZ2 = "boltz2"
PREDICTOR_AF2 = "af2_multimer_v3"
PREDICTOR_BG = "boltzgen_refold"
TEMPLATE_RTO = "receptor_template_only"
RECEPTOR_ID, BINDER_ID = "A", "B"          # chain ids written by Boltz-2 / AF2 for receptor and binder (scripts/boltz2_predict.py defaults)
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")
CFG_PATH = paths.CONFIGS / "predict.yaml"

DEFAULTS: dict[str, Any] = {
    "profiles": {
        "triage": {"predictors": ["boltz2"], "receptor_models": ["6X18_active"], "scenarios": ["mature"], "chunk_size": 24,
                   "boltz2": {"seeds": [10], "diffusion_samples": 5, "recycling_steps": 3, "sampling_steps": 200, "template_force": True, "template_threshold_A": 2.0}},
        "screen": {"predictors": ["boltz2"], "receptor_models": ["6X18_active"], "scenarios": ["mature", "met_extended"], "chunk_size": 12,
                   "boltz2": {"seeds": [11, 12, 13], "diffusion_samples": 5, "recycling_steps": 3, "sampling_steps": 200, "template_force": True, "template_threshold_A": 2.0}},
        "finalist": {"predictors": ["boltz2", "af2"], "receptor_models": ["6X18_active", "7KI0_active", "7S1M_active", "7RGP_active"],
                     "scenarios": ["mature", "met_extended", "tag_adaptyv_cterm", "tag_adaptyv_cterm_met"], "chunk_size": 6,
                     "boltz2": {"seeds": [11, 12, 13, 14, 15], "diffusion_samples": 5, "recycling_steps": 3, "sampling_steps": 200, "template_force": True, "template_threshold_A": 2.0},
                     "af2": {"models": [f"model_{i}_multimer_v3" for i in range(1, 6)], "recycles": 3, "seeds": [0], "dropout": False}},
    },
    "sequence_checks": {"min_length": 10, "max_length": 250, "require_early_filter_pass": True},
    "ipsae": {"cutoffs_A": [15.0, 10.0], "primary_cutoff_A": 15.0},
    "resources": {"boltz2_seconds_per_binder_call": 65, "boltz2_seconds_per_call_startup": 35, "af2_seconds_per_prediction": 12, "af2_seconds_startup": 120,
                  "time_factor": 1.6, "min_time_s": 1800, "max_time_s": 43200, "mem": "24G", "cpus": 4, "placement_options": ["lab_rtx3090", "gpu_a5000", "scav_rtx3090"]},
}


def load_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if CFG_PATH.exists():
        from .common import load_yaml
        user = load_yaml(CFG_PATH) or {}
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                for k2, v2 in v.items():
                    if isinstance(v2, dict) and isinstance(cfg[k].get(k2), dict):
                        cfg[k][k2].update(v2)
                    else:
                        cfg[k][k2] = v2
            else:
                cfg[k] = v
    return cfg


# ----------------------------------------------------------------------------------------------------------------------------- definitions
DEFINITIONS = {
    "prediction row": "one row per (cand_id, predictor, model_id, terminal_scenario, template_mode, seed); structure = the predictor's rank-0 sample of that seed "
                      "(Boltz-2: max confidence_score = 0.8 ipTM + 0.2 pTM among diffusion samples; AF2: max 0.8 ipTM + 0.2 pTM among the requested models). "
                      "All samples are in prediction_samples.tsv. Selecting rank 0 by the predictor's own confidence is a selection step (reported as pred_sample_selection).",
    "pred_iptm / pred_ptm": "as returned by the predictor for the modelled complex (Boltz-2: iptm; AF2: iptm over interface_asym_id receptor vs binder); not recomputed",
    "pred_ipsae": "ipSAE (Dunbrack 2025, d0res form) from the predicted aligned error: for each source token i with n0_i target tokens below the PAE cutoff, "
                  "d0_i = max(1.24*(max(n0_i,19)-15)^(1/3) - 1.8, 1.0), score_i = mean_j 1/(1+(pae_ij/d0_i)^2), ipSAE = max_i score_i. pae[i,j] = expected error of token j "
                  "aligned on token i. Source = DESIGNED-sequence tokens (scenario additions such as Met / tags excluded), target = receptor tokens. pred_ipsae = min over the two "
                  "directions (BoltzGen design_ipsae_min convention) at pred_ipsae_cutoff_A; the directional values are pred_ipsae_design_to_target / _target_to_design; the 10 A "
                  "sensitivity is pred_ipsae_pae10 (min over directions); pred_ipsae_max is the larger of the two directions (the 'max' row of Dunbrack's reference script). Not computable (no pair below the cutoff) -> empty, never 0.",
    "pred_interface_pae_mean_A": "mean PAE (A) over designed-span x receptor token pairs, both directions averaged (rows=aligned token); directional means are stored too",
    "pred_designed_plddt_mean": "mean per-token pLDDT over the designed-sequence tokens only (0-100; scenario additions excluded)",
    "pred_receptor_plddt_mean": "mean per-token pLDDT over the receptor tokens (0-100)",
    "pred_rmsd_design_vs_refold_A": "RMSD (A) of designed-chain backbone atoms N, CA, C between the design-step structure and this prediction after superposing the RECEPTOR TMD core "
                                    "(geometry.align_to_reference on the same core positions for both structures); residue i of the design vs residue i of the designed span",
    "pred_rmsd_tip_design_vs_refold_A": "same, first geometry segments.tip_length residues (N-terminal tip)",
    "pred_seed_pose_rmsd_mean_A": "mean pairwise receptor-aligned designed-chain CA RMSD of this row's structure to the rank-0 structures of the other seeds of the same stratum "
                                  "(empty with a single seed)",
    "res_gpu_hours": "GPU-hours attributed to the row: wall time of its seed call / binders in the call / scenario concurrency (processes sharing one GPU), 1 GPU",
    "pred_receptor_ca_rmsd_to_template_A": "CA RMSD of the predicted receptor to the supplied template after optimal superposition (Boltz-2 forced-template check); empty for AF2/no template",
}


# ----------------------------------------------------------------------------------------------------------------------------- ipSAE
def ipsae_reference(pae: np.ndarray, src_idx: Sequence[int], tgt_idx: Sequence[int], cutoff: float) -> float | None:
    """Plain-loop ipSAE (Dunbrack 2025, d0res form) written from the published definition, independent of backends.ipsae_from_pae (vectorised BoltzGen port).
    Used to cross-check the vectorised code; returns None when no (src, tgt) pair is below the cutoff."""
    best = None
    for i in src_idx:
        js = [j for j in tgt_idx if pae[i][j] < cutoff]
        n0 = len(js)
        if n0 == 0:
            continue
        d0 = max(1.24 * (max(n0, 19) - 15) ** (1.0 / 3.0) - 1.8, 1.0)
        s = sum(1.0 / (1.0 + (pae[i][j] / d0) ** 2) for j in js) / n0
        best = s if best is None else max(best, s)
    return best


def ipsae_values(pae: np.ndarray, design: np.ndarray, receptor: np.ndarray, cutoffs: Sequence[float]) -> dict[str, float | None]:
    """ipSAE in both directions for every cutoff; masks are boolean arrays over tokens. Keys: d2t_<c>, t2d_<c>, min_<c>, max_<c> (c = cutoff as int/float text)."""
    from .backends import ipsae_from_pae

    out: dict[str, float | None] = {}
    for c in cutoffs:
        tag = f"{c:g}"
        a = ipsae_from_pae(pae, design, receptor, c)
        b = ipsae_from_pae(pae, receptor, design, c)
        out[f"d2t_{tag}"], out[f"t2d_{tag}"] = a, b
        out[f"min_{tag}"] = None if (a is None or b is None) else min(a, b)
        out[f"max_{tag}"] = None if (a is None and b is None) else max(x for x in (a, b) if x is not None)
    return out


# Standalone snippet run with the BoltzGen venv python (BoltzGen's own compute_ipsae_score on exactly the PAE matrices of our predictions).
BOLTZGEN_IPSAE_SNIPPET = r'''
import json, sys, numpy as np, torch
from boltzgen.model.layers.confidence_utils import compute_ipsae_score
z = np.load(sys.argv[1], allow_pickle=False)
out = {}
for key in sorted(k[:-5] for k in z.files if k.endswith("__pae")):
    pae = torch.tensor(z[key + "__pae"], dtype=torch.float32)[None]
    des = torch.tensor(z[key + "__design"].astype(np.float32))[None]
    tgt = torch.tensor(z[key + "__target"].astype(np.float32))[None]
    n = pae.shape[-1]
    ones = torch.ones(1, n)
    rec = {}
    for c in [float(x) for x in z["cutoffs"]]:
        a = compute_ipsae_score(des, tgt, pae, ones, ones, cutoff=c)
        b = compute_ipsae_score(tgt, des, pae, ones, ones, cutoff=c)
        rec[f"{c:g}"] = {"design_to_target": float(a[0]), "target_to_design": float(b[0]), "design_ipsae_min": float(torch.min(a, b)[0])}
    out[key] = rec
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("boltzgen compute_ipsae_score evaluated on", len(out), "matrices")
'''


# ----------------------------------------------------------------------------------------------------------------------------- candidates + cheap checks
@dataclasses.dataclass
class Cand:
    cand_id: str
    sequence: str
    family: str | None = None
    lineage_id: str | None = None
    structure_path: str | None = None       # design-step structure (for design-vs-prediction RMSD)
    source: str | None = None
    stage: str | None = None


def _read_tsv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh, delimiter="," if path.suffix == ".csv" else "\t")]


def _stage_of_run(run_id: str | None) -> str | None:
    m = S.parse_run_id(run_id or "")
    return m["stage"] if m else None


def read_candidates(patterns: Sequence[str], *, require_early_pass: bool = True) -> tuple[list[Cand], list[dict]]:
    """Candidates from tables with a `sequence` column (generation `candidates.tsv`, or any table with cand_id+sequence).
    Returns (kept candidates, rejection records {cand_id, sequence, stage, reason, detail}). Duplicate sequences share one cand_id and are predicted once."""
    files: list[Path] = []
    for p in patterns:
        hits = sorted(glob.glob(p)) or ([p] if Path(p).exists() else [])
        for h in hits:
            hp = Path(h)
            if hp.is_dir():
                files += sorted(hp.glob("runs/*/tasks/*/candidates.tsv")) + sorted(hp.glob("candidates.tsv"))
            else:
                files.append(hp)
    if not files:
        raise FileNotFoundError(f"no candidate tables found for {list(patterns)}")
    cfg = load_config()["sequence_checks"]
    keep: dict[str, Cand] = {}
    rej: list[dict] = []
    for f in files:
        rows = _read_tsv(f)
        ef_pass: dict[str, bool] | None = None
        efp = f.parent / "early_filter.tsv"
        if require_early_pass and efp.exists():
            ef_pass = {r["lineage_id"]: str(r.get("geom_early_pass", "")).lower() == "true" for r in _read_tsv(efp)}
        for r in rows:
            seq = (r.get("sequence") or "").strip().upper()
            cid = r.get("cand_id") or (S.make_cand_id(seq, r.get("family") or "X_unknown") if seq else "")
            reasons = []
            bad = sorted(set(seq) - CANONICAL)
            if not seq:
                reasons.append(("empty_sequence", ""))
            elif bad:
                reasons.append(("non_canonical_residues", "".join(bad)))
            elif not (cfg["min_length"] <= len(seq) <= cfg["max_length"]):
                reasons.append(("length_out_of_range", f"{len(seq)} not in [{cfg['min_length']}, {cfg['max_length']}]"))
            if str(r.get("is_control", "")).lower() == "true" or str(r.get("is_fixture", "")).lower() == "true":
                reasons.append(("control_or_fixture_not_a_candidate", ""))
            if ef_pass is not None and r.get("lineage_id") in ef_pass and not ef_pass[r["lineage_id"]]:
                reasons.append(("early_filter_failed", r.get("lineage_id", "")))
            run_id = (r.get("lineage_id") or "").split("/")[0] or None
            if reasons:
                for code, det in reasons:
                    rej.append({"cand_id": cid, "sequence": seq, "stage": "cheap_checks", "reason": code, "detail": det, "source": str(f)})
                continue
            if cid in keep:
                continue
            keep[cid] = Cand(cid, seq, r.get("family") or None, r.get("lineage_id") or None, r.get("structure_path") or None, str(f), _stage_of_run(run_id))
    return list(keep.values()), rej


# ----------------------------------------------------------------------------------------------------------------------------- receptor setup (shared with the controls benchmark)
def receptor_setup(model_id: str):
    from . import controls

    return controls.receptor_setup(model_id)


def construct_label(model_id: str) -> str:
    """Receptor construct label = hash of the deposited construct sequence (registry), so conformers of one construct (6X18/7KI0/7S1M) share a stratum
    key while different constructs (7RGP, 6LN2, 5NX2) never do."""
    reg = read_json(paths.PROCESSED / "structures" / "registry.json")
    h = reg["models"][model_id]["receptor"]["construct_sequence_sha256"]
    return f"cs_{h[:10]}"


def receptor_state(model_id: str) -> str:
    st = S.model_state(model_id)
    if st is None:
        raise ValueError(f"model_id {model_id!r} does not follow the <PDB>_<state> contract")
    return st


# ----------------------------------------------------------------------------------------------------------------------------- plan
def _profile(name: str, cfg: Mapping) -> dict:
    if name not in cfg["profiles"]:
        raise SystemExit(f"unknown profile {name!r}; known: {sorted(cfg['profiles'])}")
    return json.loads(json.dumps(cfg["profiles"][name]))


def scenario_sequence(design: str, scenario: str) -> dict:
    from . import rules

    return rules.compose_scenario_sequence(design, scenario)


def known_predictions(predictor: str) -> set[str]:
    """prediction_ids that must not be planned again: `ok` rows of existing predictions.tsv files, plus the whole work list of prediction tasks that have been created
    but have neither a predictions.tsv nor a FAILED.json yet (queued or running: re-planning them would duplicate GPU work). Failed rows are NOT counted (they are retried)."""
    done: set[str] = set()
    for f in glob.glob(str(paths.RUNS / "*/tasks/*/predictions.tsv")):
        try:
            for r in _read_tsv(Path(f)):
                if r.get("predictor") == predictor and r.get("status") == "ok" and r.get("prediction_id"):
                    done.add(r["prediction_id"])
        except Exception:      # noqa: BLE001 - an unreadable table is simply not counted as done
            continue
    for jf in glob.glob(str(paths.RUNS / "*/tasks/*/job.json")):
        td = Path(jf).parent
        if (td / "predictions.tsv").exists() or (td / "FAILED.json").exists():
            continue
        try:
            job = read_json(Path(jf))
            if job.get("predictor_name") != predictor:
                continue
            seeds = job["seeds"] if job["predictor"] == "boltz2" else job["settings"]["seeds"][:1]
            for sc, c in job_pairs(job):
                for sd in seeds:
                    done.add(S.make_prediction_id(c["cand_id"], predictor, job["receptor_model_id"], sc, TEMPLATE_RTO, sd))
        except Exception:      # noqa: BLE001
            continue
    return done


def build_plan(candidates: Sequence[Cand], rejections: Sequence[Mapping], *, profile: str, stage: str, predictors: Sequence[str] | None = None,
               models: Sequence[str] | None = None, scenarios: Sequence[str] | None = None, seeds: Sequence[int] | None = None, samples: int | None = None,
               chunk_size: int | None = None, skip_done: bool = True, name: str | None = None, cfg: Mapping | None = None, concurrency: int | None = None) -> dict:
    cfg = cfg or load_config()
    prof = _profile(profile, cfg)
    predictors = list(predictors or prof["predictors"])
    models = list(models or prof["receptor_models"])
    scenarios = list(scenarios or prof["scenarios"])
    if seeds:
        prof["boltz2"]["seeds"] = list(seeds)
    if samples:
        prof["boltz2"]["diffusion_samples"] = int(samples)
    chunk = int(chunk_size or prof["chunk_size"])
    for sc in scenarios:
        if not S.valid_terminal_scenario(sc):
            raise SystemExit(f"terminal scenario {sc!r} not in the vocabulary")
        scenario_sequence("ACDEFGHIKL", sc)            # raises for scenarios unknown to rules.SCENARIOS
    setups = {m: receptor_setup(m) for m in models}
    for m in models:
        receptor_state(m)
    jobs: list[dict] = []
    skipped: list[dict] = []
    for pred in predictors:
        pname = PREDICTOR_BOLTZ2 if pred == "boltz2" else PREDICTOR_AF2
        seeds_p = prof["boltz2"]["seeds"] if pred == "boltz2" else prof["af2"]["seeds"]
        known = known_predictions(pname) if skip_done else set()
        for m in models:
            if pred == "af2" and setups[m].label_range is None:
                skipped.append({"predictor": pname, "model_id": m, "reason": "no contiguous receptor label range (construct has a fusion/insertion): AF2 route unsupported"})
                continue
            todo = []
            for c in candidates:
                need = [(sc, sd) for sc in scenarios for sd in seeds_p
                        if S.make_prediction_id(c.cand_id, pname, m, sc, TEMPLATE_RTO, sd) not in known]
                if need:
                    todo.append((c, sorted({sc for sc, _ in need}, key=scenarios.index)))
            for i in range(0, len(todo), chunk):
                part = todo[i:i + chunk]
                scs = [sc for sc in scenarios if any(sc in s for _, s in part)]
                jobs.append({"job_key": f"{pred}|{m}|{i // chunk:04d}", "predictor": pred, "predictor_name": pname, "receptor_model_id": m, "scenarios": scs,
                             "seeds": [int(s) for s in seeds_p], "settings": prof["boltz2"] if pred == "boltz2" else prof["af2"],
                             "candidates": [dataclasses.asdict(c) for c, _ in part], "need": {c.cand_id: s_ for c, s_ in part},
                             "concurrency": int(concurrency or prof.get("concurrency") or 1)})
    n_pred = sum(len(v) * len(j["seeds"]) for j in jobs for v in j["need"].values())
    plan = {"schema": "predict_plan/v1", "profile": profile, "stage": stage, "predictors": predictors, "receptor_models": models, "scenarios": scenarios,
            "template_mode": TEMPLATE_RTO, "n_candidates": len(candidates), "n_jobs": len(jobs), "n_planned_prediction_rows": n_pred,
            "skipped_combinations": skipped, "cheap_check_rejections": list(rejections), "jobs": jobs,
            "receptor_setups": {m: dataclasses.asdict(s) for m, s in setups.items()}, "created_utc": utc_now_iso()}
    plan["plan_id"] = name or json_hash({k: plan[k] for k in ("profile", "stage", "predictors", "receptor_models", "scenarios")} | {
        "jobs": [(j["job_key"], [c["cand_id"] for c in j["candidates"]], j["seeds"], j["settings"]) for j in jobs]})[:8]
    return plan


# ----------------------------------------------------------------------------------------------------------------------------- submit
def _estimate_seconds(job: Mapping, cfg: Mapping) -> float:
    """Wall-time estimate from the measured linear model seconds(call) = startup + n_binders x per_binder (RTX 3090, 5 samples; configs/predict.yaml resources)."""
    r = cfg["resources"]
    n, ns, nsd = len(job["candidates"]), len(job["scenarios"]), len(job["seeds"])
    ns = ns / max(1, min(int(job.get("concurrency") or 1), ns)) * (1.0 if int(job.get("concurrency") or 1) <= 1 else r.get("concurrency_slowdown", 2.0))   # measured slowdown per process when sharing a GPU
    if job["predictor"] == "boltz2":
        per = r["boltz2_seconds_per_binder_call"] * (job["settings"]["diffusion_samples"] / 5.0 * 0.5 + 0.5)
        return ns * nsd * (r["boltz2_seconds_per_call_startup"] + n * per)
    return ns * (r["af2_seconds_startup"] + n * len(job["settings"]["models"]) * len(job["seeds"]) * r["af2_seconds_per_prediction"])


def task_command(job_dir_rel: str = ".") -> str:
    py = str(paths.ANALYSIS_PY)
    return f"export PYTHONNOUSERSITE=1\n{py} -m glp1r_design.predict run-task --task-dir {job_dir_rel}\n"


def choose_placement(cfg: Mapping, slurm_cfg: Mapping, overrides: Mapping, policy: str):
    from . import slurm

    opts = list(cfg["resources"]["placement_options"])
    cands = [slurm.resolve_resources("gpu_standard", option=o, overrides=overrides, cfg=slurm_cfg) for o in opts]
    if policy == "lab_first":
        return cands[0], {"policy": policy, "chosen": cands[0].option}
    first = cands[0]
    est = {first.option: slurm.estimate_start(first, cfg=slurm_cfg)}      # each probe is an sbatch --test-only that counts against the cluster's hourly submit limit: probe the others only when needed
    if est[first.option] is not None and est[first.option] <= 600:
        return first, {"policy": policy, "estimates_s": est, "chosen": first.option}
    est.update({c.option: slurm.estimate_start(c, cfg=slurm_cfg) for c in cands[1:]})
    ok = [c for c in cands if est[c.option] is not None]
    best = min(ok, key=lambda c: est[c.option]) if ok else first
    return best, {"policy": policy, "estimates_s": est, "chosen": best.option}


def submit_plan(plan: Mapping, *, dry_run: bool = False, placement: str = "earliest", only: Sequence[str] = (), now: float | None = None,
                job_class: str = "gpu_standard", option: str | None = None) -> dict:
    """Create run/tasks and submit. `job_class`/`option` pin a placement (e.g. gpu_smoke / devel_rtx3090 for short validation runs on gpu_devel); otherwise the
    gpu_standard options of configs/predict.yaml are tried by earliest estimated start."""
    from . import campaign, slurm

    now = time.time() if now is None else now
    cfg = load_config()
    scfg = slurm.load_config()
    report: dict[str, Any] = {"plan_id": plan["plan_id"], "dry_run": dry_run, "tasks": [], "runs": {}}
    if not dry_run:
        try:
            slurm.sync(now=now, cfg=scfg)
        except Exception as ex:      # noqa: BLE001 - the submit guard fails closed on an unreadable queue
            report["sync_error"] = f"{type(ex).__name__}: {ex}"[:300]
    for pred in plan["predictors"]:
        jobs = [j for j in plan["jobs"] if j["predictor"] == pred and (not only or any(o in j["job_key"] for o in only))]
        if not jobs:
            continue
        rid = f"pred_{'b2' if pred == 'boltz2' else 'af2'}_{plan['plan_id']}"
        raw = {"recipe_id": rid, "stage": plan["stage"], "role": "evaluation", "backend": pred,
               "resources": {"job_class": "gpu_standard", "option": cfg["resources"]["placement_options"][0], "time": "04:00:00", "mem": cfg["resources"]["mem"], "cpus": cfg["resources"]["cpus"]},
               "command": "echo base recipe of an evaluation-cascade plan; per-task commands are derived\n", "expected_outputs": [],
               "params": {"plan_id": plan["plan_id"], "predictor": pred, "profile": plan["profile"], "job_keys": sorted(j["job_key"] for j in plan["jobs"] if j["predictor"] == pred)},
               "scheduling": {"max_in_flight": 12, "active": False},
               "description": "evaluation cascade (glp1r predict); tasks are created and submitted by `glp1r predict submit`, never by the controller (active: false, no file in configs/recipes)"}
        base, errs, _ = campaign.validate_recipe(raw, source="<predict>")
        if base is None:
            raise ValueError("; ".join(errs))
        rhash = campaign.recipe_task_hash(base)
        run_info = next((r for r in campaign.list_runs() if r.stage == plan["stage"] and r.recipe_id == rid and r.recipe_hash == rhash), None)
        if run_info is None and not dry_run:
            run_info = campaign.create_run(base, rhash, now)
            atomic_write_json(run_info.dir / "plan.json", dict(plan))
        report["runs"][pred] = run_info.run_id if run_info else "(would be created)"
        existing = campaign.list_tasks(run_info) if run_info else {}
        by_key = {t.spec.get("params", {}).get("job_key"): t for t in existing.values()}
        for k, job in enumerate(jobs):
            est = _estimate_seconds(job, cfg)
            r = cfg["resources"]
            t_s = int(min(max(est * r["time_factor"], r["min_time_s"]), r["max_time_s"]))
            conc = max(1, int(job.get("concurrency") or 1))
            ov = {"time": slurm.format_time(t_s), "mem": (r["mem"] if conc == 1 else f"{max(24, 12 * conc + 8)}G"), "cpus": max(r["cpus"], 2 * conc)}
            setup_d = plan["receptor_setups"][job["receptor_model_id"]]
            params = {"job_key": job["job_key"], "plan_id": plan["plan_id"], "predictor": pred, "receptor_model_id": job["receptor_model_id"], "scenarios": job["scenarios"],
                      "seeds": job["seeds"], "cands": json_hash([c["cand_id"] for c in job["candidates"]])[:16], "settings": job["settings"]}
            tr = dataclasses.replace(base, command=task_command(), expected_outputs=["predictions.tsv"], params=params,
                                     inputs={"receptor_cif": setup_d["cif"]}, resources={**base.resources, "time": ov["time"]})
            t = by_key.get(job["job_key"])
            entry: dict[str, Any] = {"predictor": pred, "job_key": job["job_key"], "n_cands": len(job["candidates"]), "est_seconds": round(est), "time_request": ov["time"]}
            if t is None and not dry_run:
                t = campaign.create_task(tr, run_info, k, now=now, seed=1000 + k)
                atomic_write_json(t.dir / "job.json", {**job, "receptor_setup": setup_d, "stage": plan["stage"], "plan_id": plan["plan_id"], "run_id": run_info.run_id})
            if t is None:
                entry["state"] = "would_create"
                report["tasks"].append(entry)
                continue
            entry.update({"task_id": t.task_id, "task_dir": str(t.dir)})
            if campaign.done_valid(t.dir, t.spec["signature"]):
                entry["state"] = "done"
                report["tasks"].append(entry)
                continue
            if option:
                res, why = slurm.resolve_resources(job_class, option=option, overrides=ov, cfg=scfg), {"policy": "pinned", "job_class": job_class, "chosen": option}
            else:
                res, why = choose_placement(cfg, scfg, ov, placement)
            entry["placement"] = why
            try:
                sr = slurm.submit(res, tasks=[{"task_id": t.task_id, "task_dir": str(t.dir), "run_id": run_info.run_id, "recipe_id": base.recipe_id, "stage": plan["stage"],
                                               "family": None, "backend": pred, "role": "evaluation", "attempt": 1}], dry_run=dry_run, now=now, cfg=scfg)
                entry.update({"state": "dry_run" if dry_run else ("submitted" if sr.job_id else "skipped"), "job_id": sr.job_id, "skipped": sr.skipped})
            except slurm.SubmitError as ex:
                entry.update({"state": "submit_error", "error": str(ex)[:400]})
            report["tasks"].append(entry)
    return report


# ----------------------------------------------------------------------------------------------------------------------------- run (GPU task command)
def job_pairs(job: Mapping) -> list[tuple[str, dict]]:
    """(scenario, candidate) pairs the task must produce: `need` (planned work after resumability) when present, else every candidate in every scenario."""
    need = job.get("need")
    return [(sc, c) for sc in job["scenarios"] for c in job["candidates"] if need is None or sc in need.get(c["cand_id"], [])]


def _binder_tsv(path: Path, job: Mapping, scenario: str, *, compose: bool) -> None:
    rows = []
    for sc_, c in job_pairs(job):
        if sc_ != scenario:
            continue
        seq = scenario_sequence(c["sequence"], scenario)["sequence"] if compose else c["sequence"]
        rows.append((c["cand_id"], seq))
    atomic_write_text(path, "name\tsequence\n" + "".join(f"{n}\t{s}\n" for n, s in rows))


def boltz2_cmd(job: Mapping, scenario: str, tdir: Path) -> list[str]:
    st, s = job["receptor_setup"], job["settings"]
    py = str(paths.ANALYSIS_PY)
    # mature / met_extended: the script adds the Met itself; tag_* scenarios arrive already composed (the script leaves them untouched)
    cmd = [py, str(paths.SCRIPTS / "boltz2_predict.py"), "--receptor-cif", str(paths.ROOT / st["cif"]), "--receptor-chain", st["label_chain"]]
    cmd += ["--receptor-seq", st["explicit_seq"]] if st.get("explicit_seq") else ["--receptor-seq-from-cif", "--receptor-label-range", str(st["label_range"])]
    cmd += ["--receptor-id", RECEPTOR_ID, "--binder-id", BINDER_ID, "--binder-tsv", str(tdir / "inputs" / f"binders_{scenario}.tsv"), "--out-dir", str(tdir / "boltz2" / scenario),
            "--seed", *[str(x) for x in job["seeds"]], "--diffusion-samples", str(s["diffusion_samples"]), "--recycling-steps", str(s["recycling_steps"]),
            "--sampling-steps", str(s["sampling_steps"]), "--use-template", "--template-force" if s["template_force"] else "--no-template-force",
            "--template-threshold", str(s["template_threshold_A"]), "--terminal-scenario", scenario, "--binder-cterm", "free", "--binder-nterm", "free",
            "--model-id", job["receptor_model_id"]]
    return cmd


def af2_cmd(job: Mapping, scenario: str, tdir: Path) -> list[str]:
    st, s = job["receptor_setup"], job["settings"]
    if st.get("label_range") is None:
        raise ValueError(f"{st['model_id']}: AF2 route needs a contiguous label range")
    cmd = [str(paths.ANALYSIS_PY), str(paths.SCRIPTS / "af2_predict.py"), "run", "--receptor-cif", str(paths.ROOT / st["cif"]), "--receptor-chain", st["label_chain"],
           "--receptor-label-range", str(st["label_range"]), "--binder-tsv", str(tdir / "inputs" / f"binders_{scenario}.tsv"), "--out-dir", str(tdir / "af2" / scenario),
           "--models", *s["models"], "--recycles", str(s["recycles"]), "--seed", *[str(x) for x in s["seeds"]], "--model-id", job["receptor_model_id"],
           "--terminal-scenario", scenario]
    if s.get("dropout"):
        cmd.append("--dropout")
    return cmd


def run_task(task_dir: str | Path) -> int:
    """Run every scenario of the job (the backend scripts are resumable per seed/model). `job['concurrency']` > 1 runs that many scenario processes at the same time
    on the one GPU (Boltz-2 uses ~60-70% of an RTX 3090 on average and 5-8 GB of its 24 GB; the speed-up is measured, not assumed: reports/prediction_cascade.md)."""
    tdir = Path(task_dir).resolve()
    job = read_json(tdir / "job.json")
    (tdir / "inputs").mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    t0 = time.time()
    cmds: list[tuple[str, list[str]]] = []
    for sc in job["scenarios"]:
        if not any(s_ == sc for s_, _ in job_pairs(job)):
            continue
        if job["predictor"] == "boltz2":
            _binder_tsv(tdir / "inputs" / f"binders_{sc}.tsv", job, sc, compose=sc.startswith("tag_"))
            cmds.append((sc, boltz2_cmd(job, sc, tdir)))
        else:
            _binder_tsv(tdir / "inputs" / f"binders_{sc}.tsv", job, sc, compose=True)     # AF2 script has no scenario logic: sequences are composed here
            cmds.append((sc, af2_cmd(job, sc, tdir)))
    conc = max(1, int(job.get("concurrency") or 1))
    rc_all = 0
    running: list[tuple[str, subprocess.Popen]] = []
    todo = list(cmds)

    def reap(block: bool) -> None:
        nonlocal rc_all
        while running:
            for item in list(running):
                rc = item[1].poll()
                if rc is not None:
                    running.remove(item)
                    print(f"[predict] scenario {item[0]}: backend exit code {rc}", flush=True)
                    rc_all = rc_all or rc
            if not block or len(running) < conc:
                return
            time.sleep(2)

    while todo or running:
        while todo and len(running) < conc:
            sc, cmd = todo.pop(0)
            print(f"[predict] scenario {sc}: {' '.join(cmd[:3])} ... ({sum(1 for s_, _ in job_pairs(job) if s_ == sc)} sequences, concurrency {conc})", flush=True)
            running.append((sc, subprocess.Popen(cmd, cwd=str(tdir), env=env)))
        reap(block=True)
        if not todo and running:
            time.sleep(2)
            reap(block=False)
    wall = time.time() - t0
    atomic_write_json(tdir / "run_task_summary.json", {"backend_exit_code": rc_all, "wall_seconds": round(wall, 1), "concurrency": conc, "finished_utc": utc_now_iso()})
    n_ok = collect_task(tdir)
    print(f"[predict] collected {n_ok} ok prediction rows; backend exit {rc_all}", flush=True)
    return rc_all if rc_all else (0 if n_ok > 0 else 66)


# ----------------------------------------------------------------------------------------------------------------------------- collect
PRED_COLUMNS = [
    "prediction_id", "cand_id", "sequence", "modelled_sequence", "predictor", "predictor_version", "model_id", "receptor_state", "receptor_construct", "terminal_scenario",
    "template_mode", "seed", "status", "failure_reason", "exit_code", "run_id", "task_id", "lineage_id", "family", "structure_path", "structure_sha256", "designed_chain_id",
    "receptor_chain_id", "design_first_residue", "design_last_residue", "pred_sample_selection", "pred_n_samples", "pred_iptm", "pred_ptm", "pred_ipsae",
    "pred_ipsae_cutoff_A", "pred_ipsae_design_to_target", "pred_ipsae_target_to_design", "pred_ipsae_max", "pred_ipsae_pae10", "pred_interface_pae_mean_A", "pred_interface_pae_design_to_target_A",
    "pred_interface_pae_target_to_design_A", "pred_designed_plddt_mean", "pred_receptor_plddt_mean", "pred_complex_plddt", "pred_confidence_score", "pred_iptm_samples_min",
    "pred_iptm_samples_max", "pred_receptor_ca_rmsd_to_template_A", "pred_rmsd_design_vs_refold_A", "pred_rmsd_tip_design_vs_refold_A", "pred_seed_pose_rmsd_mean_A",
    "pred_confidence_path", "res_gpu_hours", "res_wall_seconds_per_binder", "res_gpu_model", "res_gpu_peak_mib",
]
SAMPLE_COLUMNS = ["prediction_id", "cand_id", "predictor", "model_id", "terminal_scenario", "seed", "sample", "is_row_structure", "structure_path", "pred_iptm", "pred_ptm",
                  "pred_confidence_score", "pred_ipsae", "pred_ipsae_pae10", "pred_interface_pae_mean_A", "pred_designed_plddt_mean", "pred_receptor_plddt_mean", "pred_complex_plddt",
                  "pred_receptor_ca_rmsd_to_template_A", "pred_confidence_path", "status", "failure_reason"]


def _num(v: Any) -> float | None:
    try:
        if v is None:
            return None
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _rel(p: str | Path | None) -> str | None:
    if not p:
        return None
    try:
        return str(Path(p).resolve().relative_to(paths.ROOT))
    except ValueError:
        return str(p)


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(round(v, 6))
    return str(v).replace("\t", " ").replace("\n", " ")


def write_table(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    atomic_write_text(path, "\t".join(columns) + "\n" + "".join("\t".join(_fmt(r.get(c)) for c in columns) + "\n" for r in rows))


def _masks_from_layout(layout: Sequence[Mapping], design_span: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(receptor mask, binder-chain mask, designed-span mask) over the token axis; the span is 1-based inclusive within the BINDER chain."""
    n_tok = [int(r["n_tokens"]) for r in layout]
    b = np.cumsum([0] + n_tok)
    total = int(b[-1])
    rec, bind, span = (np.zeros(total, bool) for _ in range(3))
    for i, r in enumerate(layout):
        if r["role"] == "receptor":
            rec[b[i]:b[i + 1]] = True
        elif r["role"] == "binder":
            bind[b[i]:b[i + 1]] = True
            lo, hi = design_span
            span[b[i] + lo - 1:b[i] + hi] = True
    return rec, bind, span


def pae_metrics(pae: np.ndarray, plddt01: np.ndarray | None, rec: np.ndarray, span: np.ndarray, cutoffs: Sequence[float], primary: float) -> dict[str, Any]:
    """Derived metrics from one PAE matrix and the per-token pLDDT (0-1) given receptor and designed-span masks."""
    iv = ipsae_values(pae, span, rec, cutoffs)
    p = f"{primary:g}"
    out: dict[str, Any] = {"pred_ipsae": iv.get(f"min_{p}"), "pred_ipsae_cutoff_A": primary, "pred_ipsae_design_to_target": iv.get(f"d2t_{p}"),
                           "pred_ipsae_target_to_design": iv.get(f"t2d_{p}"), "pred_ipsae_max": iv.get(f"max_{p}"), "ipsae_all": iv}
    alt = [c for c in cutoffs if abs(c - 10.0) < 1e-9]
    out["pred_ipsae_pae10"] = iv.get("min_10") if alt else None
    if span.any() and rec.any():
        d2t = float(pae[np.ix_(span, rec)].mean())
        t2d = float(pae[np.ix_(rec, span)].mean())
        out.update({"pred_interface_pae_design_to_target_A": d2t, "pred_interface_pae_target_to_design_A": t2d, "pred_interface_pae_mean_A": 0.5 * (d2t + t2d)})
    if plddt01 is not None and plddt01.shape[0] == pae.shape[0]:
        out["pred_designed_plddt_mean"] = float(plddt01[span].mean() * 100.0) if span.any() else None
        out["pred_receptor_plddt_mean"] = float(plddt01[rec].mean() * 100.0) if rec.any() else None
    return out


def chain_ids_by_length(path: str | Path, n_receptor: int, n_binder: int) -> tuple[str, str] | None:
    """(receptor chain name, binder chain name) of a predicted structure identified by residue counts (used for AF2, whose CIF chain names are not guaranteed to
    match the npz labels); None when the assignment is not unique (never guessed)."""
    import gemmi

    try:
        st = gemmi.read_structure(str(path))
    except (RuntimeError, ValueError, OSError):
        return None
    counts = {c.name: len(c) for c in st[0]}
    rec = [k for k, v in counts.items() if v == n_receptor]
    bnd = [k for k, v in counts.items() if v == n_binder]
    return (rec[0], bnd[0]) if (len(rec) == 1 and len(bnd) == 1 and rec[0] != bnd[0]) else None


def _fail_row(base: Mapping, reason: str, code: int | None = None) -> dict:
    row = {c: None for c in PRED_COLUMNS}
    row.update(base)
    row.update({"status": "failed", "failure_reason": reason[:500], "exit_code": code})
    return row


def _read_failed(d: Path) -> tuple[str | None, int | None]:
    f = d / "FAILED.json"
    if f.exists():
        try:
            j = read_json(f)
            return str(j.get("reason"))[:400], j.get("exit_code")
        except Exception:    # noqa: BLE001
            return "FAILED.json unreadable", None
    return None, None


def collect_task(task_dir: str | Path, *, with_poses: bool = True) -> int:
    """Parse the backend outputs of one prediction task. Idempotent. Returns the number of `ok` prediction rows."""
    tdir = Path(task_dir).resolve()
    if (tdir / "PRUNED.json").exists():
        raise RuntimeError(f"{tdir.name} was pruned (PRUNED.json): the per-sample files are gone, re-parsing would mark them as failed; the tables on disk are final")
    job = read_json(tdir / "job.json")
    cfg = load_config()
    cuts = [float(c) for c in cfg["ipsae"]["cutoffs_A"]]
    primary = float(cfg["ipsae"]["primary_cutoff_A"])
    model_id = job["receptor_model_id"]
    run_id, task_id = job.get("run_id") or tdir.parent.parent.name, tdir.name
    state, construct = receptor_state(model_id), construct_label(model_id)
    rows: list[dict] = []
    samples: list[dict] = []
    res_info = _task_resource(tdir)
    for sc, c in job_pairs(job):
        comp = scenario_sequence(c["sequence"], sc)
        span = tuple(comp["design_span_1based"])
        common_base = {"cand_id": c["cand_id"], "sequence": c["sequence"], "modelled_sequence": comp["sequence"], "predictor": job["predictor_name"], "model_id": model_id,
                       "receptor_state": state, "receptor_construct": construct, "terminal_scenario": sc, "template_mode": TEMPLATE_RTO, "run_id": run_id,
                       "task_id": task_id, "lineage_id": c.get("lineage_id"), "family": c.get("family"), "designed_chain_id": BINDER_ID, "receptor_chain_id": RECEPTOR_ID,
                       "design_first_residue": span[0], "design_last_residue": span[1]}
        if job["predictor"] == "boltz2":
            for sd in job["seeds"]:
                base = {**common_base, "seed": sd, "prediction_id": S.make_prediction_id(c["cand_id"], job["predictor_name"], model_id, sc, TEMPLATE_RTO, sd)}
                r, sm = _collect_boltz2(tdir, job, sc, c, sd, base, comp, span, cuts, primary, res_info)
                rows.append(r)
                samples += sm
        else:
            sd = job["settings"]["seeds"][0]
            base = {**common_base, "seed": sd, "prediction_id": S.make_prediction_id(c["cand_id"], job["predictor_name"], model_id, sc, TEMPLATE_RTO, sd)}
            r, sm = _collect_af2(tdir, job, sc, c, sd, base, comp, span, cuts, primary, res_info)
            rows.append(r)
            samples += sm
    pose_error = None
    if with_poses:
        try:
            _add_pose_metrics(rows, job)
        except Exception as e:      # noqa: BLE001 - pose metrics are additional evidence; their failure must not discard the predictor outputs (columns stay empty)
            pose_error = f"{type(e).__name__}: {str(e)[:300]}"
            log.warning("pose metrics failed for %s: %s", tdir.name, pose_error)
    rows.sort(key=lambda r: r["prediction_id"])
    write_table(tdir / "predictions.tsv", PRED_COLUMNS, rows)
    write_table(tdir / "prediction_samples.tsv", SAMPLE_COLUMNS, samples)
    n_ok = sum(1 for r in rows if r["status"] == "ok")
    atomic_write_json(tdir / "predict_result.json", {
        "schema": "predict_result/v1", "task_id": task_id, "predictor": job["predictor_name"], "model_id": model_id, "scenarios": job["scenarios"], "seeds": job["seeds"],
        "n_rows": len(rows), "n_ok": n_ok, "n_failed": len(rows) - n_ok, "definitions": DEFINITIONS, "ipsae_cutoffs_A": cuts, "ipsae_primary_cutoff_A": primary,
        "template_mode": TEMPLATE_RTO, "resources": res_info, "pose_metrics_error": pose_error, "finished_utc": utc_now_iso(),
        "note": "computational predictions; confidence scores are not affinities and not evidence of activation; failed rows are execution failures, not non-binders"})
    return n_ok


def _task_resource(tdir: Path) -> dict:
    f = tdir / "resource.json"
    if not f.exists():
        return {}
    try:
        att = read_json(f).get("attempts") or []
        last = att[-1] if att else {}
        return {"gpu_info": last.get("gpu_info"), "elapsed_s": last.get("elapsed_s"), "job_id": last.get("job_id"), "partition": last.get("partition"), "node": last.get("node"),
                "gpu_peak_mem_mib": last.get("gpu_peak_mem_mib"), "n_attempts": len(att)}
    except Exception:     # noqa: BLE001
        return {}


def _gpu_model_from(info: str | None) -> str | None:
    if not info:
        return None
    m = re.search(r"\d+, ([^,]+),", info)
    return m.group(1).strip() if m else info.split(",")[0]


def _collect_boltz2(tdir: Path, job: Mapping, sc: str, c: Mapping, sd: int, base: Mapping, comp: Mapping, span: tuple[int, int], cuts: Sequence[float], primary: float,
                    res_info: Mapping) -> tuple[dict, list[dict]]:
    sdir = tdir / "boltz2" / sc / f"seed_{sd}"
    rf = sdir / "results" / f"{c['cand_id']}.json"
    if not rf.exists():
        why, code = _read_failed(sdir)
        return _fail_row(base, why or "no result record (backend did not run or was interrupted)", code), []
    try:
        rec = read_json(rf)
    except Exception as e:      # noqa: BLE001
        return _fail_row(base, f"unreadable result record: {type(e).__name__}", None), []
    if rec.get("status") != "ok":
        return _fail_row(base, f"{rec.get('status')}: {rec.get('reason') or rec.get('missing') or ''}", None), []
    if rec.get("binder_sequence_modelled") != comp["sequence"]:
        return _fail_row(base, "modelled_sequence_mismatch: the backend modelled a chain different from the composed scenario sequence", None), []
    srows: list[dict] = []
    best = None
    for m in rec["models"]:
        s = {c_: None for c_ in SAMPLE_COLUMNS}
        s.update({"prediction_id": base["prediction_id"], "cand_id": c["cand_id"], "predictor": base["predictor"], "model_id": base["model_id"], "terminal_scenario": sc, "seed": sd,
                  "sample": m["rank"], "structure_path": _rel(m["files"].get("structure")), "pred_iptm": _num(m.get("iptm")), "pred_ptm": _num(m.get("ptm")),
                  "pred_confidence_score": _num(m.get("confidence_score")), "pred_complex_plddt": (_num(m.get("complex_plddt")) or 0) * 100 if _num(m.get("complex_plddt")) is not None else None,
                  "pred_confidence_path": _rel(m["files"].get("confidence_json"))})
        t = m.get("receptor_ca_rmsd_to_template")
        s["pred_receptor_ca_rmsd_to_template_A"] = _num(t.get("rmsd_A")) if isinstance(t, dict) else None
        if not m.get("layout_ok", True) or not m["files"].get("pae_npz"):
            s.update({"status": "failed", "failure_reason": "layout mismatch or PAE file missing: interface metrics not computed (never guessed)"})
        else:
            try:
                pae = np.load(m["files"]["pae_npz"])["pae"].astype(float)
                pl = np.load(m["files"]["plddt_npz"])["plddt"].astype(float).reshape(-1) if m["files"].get("plddt_npz") else None
                rm, _, sp = _masks_from_layout(rec["layout"], span)
                dm = pae_metrics(pae, pl, rm, sp, cuts, primary)
                s.update({k: v for k, v in dm.items() if k in SAMPLE_COLUMNS})
                s["_dm"] = dm
                s["status"] = "ok"
            except Exception as e:     # noqa: BLE001
                s.update({"status": "failed", "failure_reason": f"{type(e).__name__}: {str(e)[:200]}"})
        srows.append(s)
    ok = [s for s in srows if s["status"] == "ok" and s.get("structure_path")]
    if not ok:
        return _fail_row(base, "no sample produced a structure with parseable confidence/PAE", None), srows
    ok.sort(key=lambda s: s["sample"])
    best = ok[0]                      # Boltz-2 orders its models by confidence_score: sample 0 = rank 0
    dm = best.pop("_dm")
    for s in srows:
        s.pop("_dm", None)
    best["is_row_structure"] = True
    row = {c_: None for c_ in PRED_COLUMNS}
    row.update(base)
    iptms = [s["pred_iptm"] for s in ok if s["pred_iptm"] is not None]
    wall = _num((rec.get("resources") or {}).get("wall_seconds_per_binder_mean"))
    gpu_wall = None if wall is None else wall / max(1, int(job.get("concurrency") or 1))      # scenario processes sharing the GPU each report the shared wall time
    row.update({"status": "ok", "predictor_version": rec.get("predictor_version"), "structure_path": best["structure_path"],
                "structure_sha256": sha256_file(paths.ROOT / best["structure_path"]) if (paths.ROOT / best["structure_path"]).exists() else None,
                "pred_sample_selection": f"boltz2 rank 0 (max 0.8*ipTM+0.2*pTM) of {len(rec['models'])} diffusion samples", "pred_n_samples": len(rec["models"]),
                "pred_iptm": best["pred_iptm"], "pred_ptm": best["pred_ptm"], "pred_complex_plddt": best["pred_complex_plddt"], "pred_confidence_score": best["pred_confidence_score"],
                "pred_iptm_samples_min": min(iptms) if iptms else None, "pred_iptm_samples_max": max(iptms) if iptms else None,
                "pred_receptor_ca_rmsd_to_template_A": best["pred_receptor_ca_rmsd_to_template_A"], "pred_confidence_path": best["pred_confidence_path"],
                "res_wall_seconds_per_binder": wall, "res_gpu_peak_mib": _num((rec.get("resources") or {}).get("gpu_peak_used_mib")),
                "res_gpu_model": (rec.get("resources") or {}).get("gpu_name"), "res_gpu_hours": (gpu_wall / 3600.0) if gpu_wall is not None else None})
    for k in ("pred_ipsae", "pred_ipsae_cutoff_A", "pred_ipsae_design_to_target", "pred_ipsae_target_to_design", "pred_ipsae_max", "pred_ipsae_pae10", "pred_interface_pae_mean_A",
              "pred_interface_pae_design_to_target_A", "pred_interface_pae_target_to_design_A", "pred_designed_plddt_mean", "pred_receptor_plddt_mean"):
        row[k] = dm.get(k)
    return row, srows


def _collect_af2(tdir: Path, job: Mapping, sc: str, c: Mapping, sd: int, base: Mapping, comp: Mapping, span: tuple[int, int], cuts: Sequence[float], primary: float,
                 res_info: Mapping) -> tuple[dict, list[dict]]:
    adir = tdir / "af2" / sc
    srows: list[dict] = []
    models = job["settings"]["models"]
    for mname in models:
        rf = adir / "results" / f"{c['cand_id']}__{mname}__s{sd}.json"
        s = {c_: None for c_ in SAMPLE_COLUMNS}
        s.update({"prediction_id": base["prediction_id"], "cand_id": c["cand_id"], "predictor": base["predictor"], "model_id": base["model_id"], "terminal_scenario": sc, "seed": sd,
                  "sample": mname})
        if not rf.exists():
            s.update({"status": "failed", "failure_reason": "no result record for this AF2 model"})
            srows.append(s)
            continue
        try:
            rec = read_json(rf)
            if rec.get("status") != "ok":
                raise ValueError(f"status {rec.get('status')} missing {rec.get('missing')}")
            z = np.load(rec["npz"], allow_pickle=False)
            chain = np.asarray(z["chain_id"]).astype(str)
            pae, pl = np.asarray(z["pae"], float), np.asarray(z["plddt"], float).reshape(-1)
            n_b = int((chain == "B").sum())
            if n_b != len(comp["sequence"]):
                raise ValueError(f"binder chain has {n_b} residues, expected {len(comp['sequence'])} (scenario {sc})")
            if "binder_sequence" in z.files and str(np.asarray(z["binder_sequence"]).item() if np.asarray(z["binder_sequence"]).shape == () else z["binder_sequence"]) != comp["sequence"]:
                raise ValueError("modelled_sequence_mismatch")
            layout = [{"role": "receptor", "n_tokens": int((chain == "A").sum())}, {"role": "binder", "n_tokens": n_b}]
            if not (chain[: layout[0]["n_tokens"]] == "A").all():
                raise ValueError("receptor residues are not first in the AF2 token order")
            rm, _, sp = _masks_from_layout(layout, span)
            dm = pae_metrics(pae, pl, rm, sp, cuts, primary)
            cif = rf.parent.parent / "raw" / (rf.stem + ".cif")
            conf = float(rec["iptm"]) * 0.8 + float(rec["ptm"]) * 0.2
            s.update({"status": "ok", "structure_path": _rel(cif) if cif.exists() else None, "pred_iptm": _num(rec["iptm"]), "pred_ptm": _num(rec["ptm"]), "pred_confidence_score": conf,
                      "pred_complex_plddt": float(pl.mean() * 100.0), "pred_receptor_ca_rmsd_to_template_A": _num(rec.get("receptor_ca_rmsd_to_template")),
                      "pred_confidence_path": _rel(rf), "_dm": dm, "_rec": rec})
            for k, v in dm.items():
                if k in SAMPLE_COLUMNS:
                    s[k] = v
            if s["structure_path"] is None:
                s.update({"status": "failed", "failure_reason": "structure file missing"})
        except Exception as e:       # noqa: BLE001
            s.update({"status": "failed", "failure_reason": f"{type(e).__name__}: {str(e)[:200]}"})
        srows.append(s)
    ok = [s for s in srows if s["status"] == "ok"]
    if not ok:
        reasons = "; ".join(sorted({str(s["failure_reason"]) for s in srows}))[:300]
        return _fail_row(base, reasons or "no AF2 result", None), srows
    best = max(ok, key=lambda s: s["pred_confidence_score"])
    dm, rec = best.pop("_dm"), best.pop("_rec")
    ids = chain_ids_by_length(paths.ROOT / best["structure_path"], int(rec["n_residues"]) - len(comp["sequence"]), len(comp["sequence"])) if rec.get("n_residues") else None
    if ids is None:
        return _fail_row(base, "chain assignment of the AF2 structure is ambiguous (residue counts do not identify receptor and binder chains uniquely)", None), srows
    for s in srows:
        s.pop("_dm", None)
        s.pop("_rec", None)
    best["is_row_structure"] = True
    iptms = [s["pred_iptm"] for s in ok]
    row = {c_: None for c_ in PRED_COLUMNS}
    row.update(base)
    secs = _num(rec.get("seconds_steady")) or _num(rec.get("seconds"))
    row.update({"status": "ok", "predictor_version": "BindCraft2 1.0.1 AF2 code + AF2 multimer v3 parameters", "structure_path": best["structure_path"],
                "receptor_chain_id": ids[0], "designed_chain_id": ids[1],
                "structure_sha256": sha256_file(paths.ROOT / best["structure_path"]) if best["structure_path"] and (paths.ROOT / best["structure_path"]).exists() else None,
                "pred_sample_selection": f"af2 max 0.8*ipTM+0.2*pTM of {len(ok)} models ({best['sample']}); dropout {'on' if job['settings'].get('dropout') else 'off'} (seed has no effect without dropout)",
                "pred_n_samples": len(ok), "pred_iptm": best["pred_iptm"], "pred_ptm": best["pred_ptm"], "pred_complex_plddt": best["pred_complex_plddt"],
                "pred_confidence_score": best["pred_confidence_score"], "pred_iptm_samples_min": min(iptms), "pred_iptm_samples_max": max(iptms),
                "pred_receptor_ca_rmsd_to_template_A": best["pred_receptor_ca_rmsd_to_template_A"], "pred_confidence_path": best["pred_confidence_path"],
                "res_wall_seconds_per_binder": secs, "res_gpu_hours": (secs * len(ok) / 3600.0) if secs is not None else None})
    for k in ("pred_ipsae", "pred_ipsae_cutoff_A", "pred_ipsae_design_to_target", "pred_ipsae_target_to_design", "pred_ipsae_max", "pred_ipsae_pae10", "pred_interface_pae_mean_A",
              "pred_interface_pae_design_to_target_A", "pred_interface_pae_target_to_design_A", "pred_designed_plddt_mean", "pred_receptor_plddt_mean"):
        row[k] = dm.get(k)
    return row, srows


def _add_pose_metrics(rows: list[dict], job: Mapping) -> None:
    """Receptor-aligned designed-chain RMSD design-vs-prediction and seed-to-seed pose RMSD (geometry code path; failures leave the columns empty)."""
    from . import cluster as CL

    model_id = job["receptor_model_id"]
    design_cache: dict[str, Any] = {}
    cands = {c["cand_id"]: c for c in job["candidates"]}
    pose_cache: dict[str, Any] = {}
    numbering = "boltz2_index" if job["predictor"] == "boltz2" else "auto"
    for r in rows:
        if r["status"] != "ok":
            continue
        p = CL.pose_features(paths.ROOT / r["structure_path"], model_id, r["receptor_chain_id"], r["designed_chain_id"], numbering=numbering,
                             design_range=(int(r["design_first_residue"]), int(r["design_last_residue"])))
        pose_cache[r["prediction_id"]] = p
        c = cands[r["cand_id"]]
        if c.get("structure_path"):
            if c["cand_id"] not in design_cache:
                design_cache[c["cand_id"]] = CL.pose_features(paths.ROOT / c["structure_path"], model_id, "auto", "rest", numbering="auto", design_range=None, backbone_only=True)
            d = design_cache[c["cand_id"]]
            if p.ok and d.ok and p.n_res == d.n_res:
                full, tip = CL.design_vs_prediction_rmsd(d, p)
                r["pred_rmsd_design_vs_refold_A"], r["pred_rmsd_tip_design_vs_refold_A"] = full, tip
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["status"] == "ok":
            groups.setdefault((r["cand_id"], r["terminal_scenario"]), []).append(r)
    for g in groups.values():
        for r in g:
            pr = pose_cache.get(r["prediction_id"])
            if pr is None or not pr.ok or len(g) < 2:
                continue
            vals = []
            for o in g:
                po = pose_cache.get(o["prediction_id"])
                if o is r or po is None or not po.ok:
                    continue
                v = CL.ca_rmsd(pr.ca, po.ca)
                if v is not None:
                    vals.append(v)
            r["pred_seed_pose_rmsd_mean_A"] = float(np.mean(vals)) if vals else None


# ----------------------------------------------------------------------------------------------------------------------------- geometry
def geometry_task(task_dir: str | Path, *, all_samples: bool = False, mechanism: bool = True, force: bool = False) -> int:
    """`evaluate` geometry for every ok prediction of a task (rank-0 structure per seed; optionally every sample into a separate table)."""
    from . import evaluate

    tdir = Path(task_dir).resolve()
    job = read_json(tdir / "job.json")
    run_dir = tdir.parent.parent
    pred = _read_tsv(tdir / "predictions.tsv")
    model_id = job["receptor_model_id"]
    numbering = "boltz2_index" if job["predictor"] == "boltz2" else "auto"
    mf = run_dir / "metrics" / f"geom_{tdir.name}"
    mf.mkdir(parents=True, exist_ok=True)

    def manifest_row(r: Mapping, pid: str, path: str) -> dict:
        return {"structure_path": str(paths.ROOT / path), "cand_id": r["cand_id"], "prediction_id": pid, "receptor_model_id": model_id, "receptor_chain": r["receptor_chain_id"],
                "designed_chain": r["designed_chain_id"], "receptor_numbering": numbering, "receptor_construct": r["receptor_construct"], "terminal_scenario": r["terminal_scenario"],
                "template_mode": r["template_mode"], "seed": r["seed"], "design_first_residue": r["design_first_residue"], "design_last_residue": r["design_last_residue"]}

    rows = [manifest_row(r, r["prediction_id"], r["structure_path"]) for r in pred if r["status"] == "ok" and r["structure_path"]]
    cols = ["structure_path", "cand_id", "prediction_id", "receptor_model_id", "receptor_chain", "designed_chain", "receptor_numbering", "receptor_construct", "terminal_scenario",
            "template_mode", "seed", "design_first_residue", "design_last_residue"]
    write_table(mf / "manifest.tsv", cols, rows)
    if not rows:
        log.warning("no ok predictions in %s: nothing to measure", tdir)
        return 0
    rc = evaluate.run_geometry(mf / "manifest.tsv", mf, state=receptor_state(model_id), reference_model=model_id, force=force, write_mechanism=mechanism)
    if all_samples:
        samp = _read_tsv(tdir / "prediction_samples.tsv")
        by_pred = {r["prediction_id"]: r for r in pred}
        srows = [manifest_row(by_pred[s["prediction_id"]], f"{s['prediction_id']}__m{s['sample']}", s["structure_path"]) for s in samp
                 if s["status"] == "ok" and s["structure_path"] and s["prediction_id"] in by_pred]
        sm = tdir / "samples_geometry"      # inside the task dir but not at its top level: the ledger's geometry patterns must not see __m<k> ids
        sm.mkdir(parents=True, exist_ok=True)
        write_table(sm / "manifest.tsv", cols, srows)
        rc = rc or evaluate.run_geometry(sm / "manifest.tsv", sm, state=receptor_state(model_id), reference_model=model_id, force=force, write_mechanism=False)
    return rc


def finalize_task(task_dir: str | Path, *, geometry: bool = True, all_samples: bool = False, mechanism: bool = True) -> int:
    if (Path(task_dir) / "PRUNED.json").exists():
        raise RuntimeError(f"{Path(task_dir).name} was pruned: nothing to finalize")
    n = collect_task(task_dir)
    rc = geometry_task(task_dir, all_samples=all_samples, mechanism=mechanism) if geometry else 0
    return rc if n else 66


# ----------------------------------------------------------------------------------------------------------------------------- ipSAE check
REFERENCE_IPSAE = paths.TMP / "predict" / "ipsae_reference" / "ipsae.py"       # Dunbrack lab script, fetched + hashed (see ipsae.py.meta.json); external cross-check only


def run_reference_ipsae(cif: Path, pae_npz: Path, plddt_npz: Path | None, conf_json: Path | None, cutoff: float, workdir: Path, python: str | None = None) -> dict | None:
    """Run the published reference script (Boltz mode) on copies of one Boltz-2 sample; returns {'d2t': ipSAE(src=binder B), 't2d': ipSAE(src=receptor A)} or None.
    The script names files by pattern (pae_<x>_model_0.npz, plddt_..., confidence_..., <x>_model_0.cif) so the files are copied to that layout."""
    if not REFERENCE_IPSAE.exists():
        return None
    import shutil

    workdir.mkdir(parents=True, exist_ok=True)
    stem = "ref_sample"
    shutil.copy(cif, workdir / f"{stem}_model_0.cif")
    shutil.copy(pae_npz, workdir / f"pae_{stem}_model_0.npz")
    if plddt_npz and Path(plddt_npz).exists():
        shutil.copy(plddt_npz, workdir / f"plddt_{stem}_model_0.npz")
    if conf_json and Path(conf_json).exists():
        shutil.copy(conf_json, workdir / f"confidence_{stem}_model_0.json")
    cmd = [python or sys.executable, str(REFERENCE_IPSAE), str(workdir / f"pae_{stem}_model_0.npz"), str(workdir / f"{stem}_model_0.cif"), f"{cutoff:g}", f"{cutoff:g}"]
    pr = subprocess.run(cmd, capture_output=True, text=True, cwd=str(workdir))
    out = workdir / f"{stem}_model_0_{cutoff:g}_{cutoff:g}.txt"
    if pr.returncode != 0 or not out.exists():
        return None
    res: dict[str, float] = {}
    for line in out.read_text().splitlines():
        t = line.split()
        if len(t) > 6 and t[4] == "asym" and {t[0], t[1]} == {"A", "B"}:
            res["d2t" if t[0] == "B" else "t2d"] = float(t[5])       # asym row 'B A': residues of chain B (binder) aligned, chain A scored
    return res if {"d2t", "t2d"} <= set(res) else None


def ipsae_check(task_dir: str | Path, *, out: Path | None = None, boltzgen_python: str | None = None, max_matrices: int = 40, max_reference: int = 6) -> dict:
    """Cross-check, on the real PAE matrices of a task, (a) backends.ipsae_from_pae (vectorised port of BoltzGen), (b) the plain-loop implementation of the published
    d0res definition, (c) BoltzGen's own compute_ipsae_score (BoltzGen venv python) and (d) Dunbrack's reference script (mature scenario samples only: the script scores
    the whole binder chain). Writes <task>/ipsae_check.json."""
    tdir = Path(task_dir).resolve()
    job = read_json(tdir / "job.json")
    cfg = load_config()
    cuts = [float(c) for c in cfg["ipsae"]["cutoffs_A"]]
    samples: list[dict] = []
    for sc, c in job_pairs(job):
        for sd in job["seeds"]:
            rf = tdir / "boltz2" / sc / f"seed_{sd}" / "results" / f"{c['cand_id']}.json"
            if not rf.exists():
                continue
            rec = read_json(rf)
            if rec.get("status") != "ok":
                continue
            span = tuple(scenario_sequence(c["sequence"], sc)["design_span_1based"])
            for m in rec["models"]:
                if m["files"].get("pae_npz") and m.get("layout_ok", True):
                    samples.append({"key": f"{c['cand_id']}__{sc}__s{sd}__m{m['rank']}", "scenario": sc, "pae": Path(m["files"]["pae_npz"]), "layout": rec["layout"], "span": span,
                                    "cif": m["files"].get("structure"), "plddt": m["files"].get("plddt_npz"), "conf": m["files"].get("confidence_json")})
    step = max(1, len(samples) // max_matrices)
    samples = samples[::step][:max_matrices]
    arrs: dict[str, np.ndarray] = {"cutoffs": np.array(cuts)}
    from .backends import ipsae_from_pae

    ours: dict[str, dict] = {}
    for smp in samples:
        pae = np.load(smp["pae"])["pae"].astype(float)
        rm, _, sp = _masks_from_layout(smp["layout"], smp["span"])
        rec_i, des_i = np.where(rm)[0].tolist(), np.where(sp)[0].tolist()
        e: dict[str, Any] = {}
        for c in cuts:
            e[f"{c:g}"] = {"vectorised_d2t": ipsae_from_pae(pae, sp, rm, c), "reference_d2t": ipsae_reference(pae, des_i, rec_i, c),
                           "vectorised_t2d": ipsae_from_pae(pae, rm, sp, c), "reference_t2d": ipsae_reference(pae, rec_i, des_i, c)}
        ours[smp["key"]] = e
        arrs[smp["key"] + "__pae"], arrs[smp["key"] + "__design"], arrs[smp["key"] + "__target"] = pae.astype(np.float32), sp, rm
    npz = tdir / "ipsae_check_inputs.npz"
    np.savez_compressed(npz, **arrs)
    bg_out = tdir / "ipsae_check_boltzgen.json"
    bg: dict = {}
    bg_status = "not_run"
    py = boltzgen_python or os.environ.get("BOLTZGEN_PY")
    if py and Path(py).exists() and samples:
        pr = subprocess.run([py, "-c", BOLTZGEN_IPSAE_SNIPPET, str(npz), str(bg_out)], capture_output=True, text=True, env=dict(os.environ, PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1"))
        bg_status = "ok" if pr.returncode == 0 else f"failed rc={pr.returncode}: {pr.stderr[-300:]}"
        if pr.returncode == 0:
            bg = read_json(bg_out)
    ext: dict[str, dict] = {}
    ext_status = "not_run (reference script missing)" if not REFERENCE_IPSAE.exists() else "ok"
    n_ref = 0
    for smp in samples:
        if n_ref >= max_reference or smp["scenario"] != "mature" or not smp["cif"]:
            continue
        for c in cuts:
            r = run_reference_ipsae(Path(smp["cif"]), smp["pae"], Path(smp["plddt"]) if smp["plddt"] else None, Path(smp["conf"]) if smp["conf"] else None, c,
                                    tdir / "ipsae_reference_runs" / smp["key"] / f"{c:g}")
            if r is not None:
                ext.setdefault(smp["key"], {})[f"{c:g}"] = r
        n_ref += 1
    if REFERENCE_IPSAE.exists() and not ext:
        ext_status = "reference script produced no parseable output"
    diffs = {"vectorised_vs_plain_loop": 0.0, "vectorised_vs_boltzgen": None, "vectorised_vs_dunbrack_reference_script": None}

    def upd(name: str, a: float | None, b: float | None):
        if a is None or b is None:
            if (a is None) != (b is None) and name == "vectorised_vs_plain_loop":
                diffs[name] = float("inf")
            return
        diffs[name] = max(diffs[name] or 0.0, abs(a - b))

    for key, e in ours.items():
        for c, v in e.items():
            for d in ("d2t", "t2d"):
                upd("vectorised_vs_plain_loop", v[f"vectorised_{d}"], v[f"reference_{d}"])
                if bg:
                    upd("vectorised_vs_boltzgen", v[f"vectorised_{d}"], bg.get(key, {}).get(c, {}).get("design_to_target" if d == "d2t" else "target_to_design"))
                if key in ext and c in ext[key]:
                    upd("vectorised_vs_dunbrack_reference_script", v[f"vectorised_{d}"], ext[key][c].get(d))
    res = {"schema": "ipsae_check/v1", "task": tdir.name, "n_matrices": len(ours), "n_reference_script_samples": len(ext), "cutoffs_A": cuts, "max_abs_difference": diffs,
           "boltzgen_status": bg_status, "reference_script_status": ext_status,
           "boltzgen_function": "boltzgen.model.layers.confidence_utils.compute_ipsae_score (BoltzGen 0.3.2)",
           "reference_script": {"path": str(REFERENCE_IPSAE), "meta": str(REFERENCE_IPSAE.with_name("ipsae.py.meta.json"))},
           "per_matrix": ours, "boltzgen_per_matrix": bg, "reference_script_per_matrix": ext,
           "note": "all implementations are evaluated on identical Boltz-2 PAE matrices of this task (designed-span tokens vs receptor tokens; the reference script scores the whole binder chain, "
                   "so only mature-scenario samples are compared with it)"}
    atomic_write_json(out or (tdir / "ipsae_check.json"), res)
    return res


# ----------------------------------------------------------------------------------------------------------------------------- BoltzGen refold import
def refold_template_mode(c: Mapping[str, Any]) -> tuple[str, str | None]:
    """(kind, problem) of BoltzGen's own refold of one generated candidate, from the generation record ``gen_refold_template_mode``:
    ``independent`` = ``receptor_only`` (the refold sees no binder coordinates; row label receptor_template_only);
    ``assisted`` = a stage-2 chain refolded around its FIXED stage-1 tip (``receptor_and_stage1_tip (assisted)``): binder coordinates are templated, so it is
    NOT independent evidence and is never imported as a prediction row (the cascade has no assisted label; the generation record keeps the BoltzGen numbers);
    ``unknown`` = missing/unrecognised value: independence cannot be shown, the caller records a failed row."""
    v = str(c.get("gen_refold_template_mode") or "").strip().lower()
    if v == "receptor_only":
        return "independent", None
    if v and any(w in v for w in ("assist", "tip", "parent", "initial_guess", "initial guess")):
        return "assisted", None
    return "unknown", f"gen_refold_template_mode {v!r} is missing or unrecognised: cannot establish that no binder coordinates were templated"


def import_boltzgen(gen_task_dir: str | Path, out_dir: str | Path | None = None, *, geometry: bool = False) -> int:
    """Rows for BoltzGen's own refold of each completed candidate (predictor `boltzgen_refold`; same model family as the generator: low independence).
    Writes a SIBLING task directory runs/<run>/tasks/bgrefold_<gen task id>/ (predictions.tsv + manifest.json + DONE.json): the generation task directory itself is
    never written."""
    g = Path(gen_task_dir).resolve()
    cand = _read_tsv(g / "candidates.tsv")
    met = {r["cand_id"]: r for r in _read_tsv(g / "boltzgen_metrics.tsv")}
    spec = read_json(g / "task_spec.json") if (g / "task_spec.json").exists() else {}
    model_id = (cand[0].get("gen_model_id") if cand else None) or "6X18_active"
    rows = []
    skipped_assisted: list[str] = []
    for c in cand:
        m = met.get(c["cand_id"])
        kind, tproblem = refold_template_mode(c)
        if kind == "assisted":
            skipped_assisted.append(c["cand_id"])         # tip-templated refold = assisted evidence: never a row next to receptor-template-only predictions
            continue
        tmode = TEMPLATE_RTO
        base = {"cand_id": c["cand_id"], "sequence": c["sequence"], "modelled_sequence": c["sequence"], "predictor": PREDICTOR_BG, "predictor_version": f"BoltzGen {c.get('gen_backend_version')}",
                "model_id": model_id, "receptor_state": receptor_state(model_id), "receptor_construct": construct_label(model_id), "terminal_scenario": "mature",
                "template_mode": tmode, "seed": c.get("gen_seed"), "run_id": g.parent.parent.name, "task_id": g.name, "lineage_id": c.get("lineage_id"), "family": c.get("family"),
                "prediction_id": S.make_prediction_id(c["cand_id"], PREDICTOR_BG, model_id, "mature", tmode, c.get("gen_seed") or "NA")}
        stem = Path(c.get("gen_structure_inverse_folded") or "").stem
        refold = g / "boltzgen" / "intermediate_designs_inverse_folded" / "refold_cif" / f"{stem}.cif"
        if tproblem:
            rows.append(_fail_row(base, tproblem))
            continue
        if m is None or not refold.exists():
            rows.append(_fail_row(base, "boltzgen metrics or refold structure missing"))
            continue
        row = {c_: None for c_ in PRED_COLUMNS}
        row.update(base)
        row.update({"status": "ok", "structure_path": _rel(refold), "structure_sha256": sha256_file(refold), "designed_chain_id": c.get("structure_chain") or "A",
                    "receptor_chain_id": "B", "design_first_residue": 1, "design_last_residue": len(c["sequence"]),
                    "pred_sample_selection": "boltzgen folding step output (best of its samples by BoltzGen ranking); design/target chain ids as written by BoltzGen",
                    "pred_iptm": _num(m.get("design_to_target_iptm")), "pred_ptm": _num(m.get("design_ptm")), "pred_ipsae": _num(m.get("design_ipsae_min")),
                    "pred_ipsae_cutoff_A": 15.0, "pred_ipsae_design_to_target": _num(m.get("design_to_target_ipsae")), "pred_ipsae_target_to_design": _num(m.get("target_to_design_ipsae")),
                    "pred_complex_plddt": (_num(m.get("complex_plddt")) or 0) * 100 if _num(m.get("complex_plddt")) is not None else None,
                    "pred_confidence_path": _rel(g / "boltzgen_metrics.tsv")})
        rows.append(row)
    if skipped_assisted:
        log.warning("import-boltzgen %s: %d refold(s) of stage-2 chains NOT imported (stage-1 tip templated = assisted evidence): %s", g.name, len(skipped_assisted), skipped_assisted[:5])
    if not rows and skipped_assisted:
        return 0                                        # nothing independent to record: no empty 'successful' sibling task is written
    out = Path(out_dir or (g.parent / f"bgrefold_{g.name}"))
    rows = sorted(rows, key=lambda r: r["prediction_id"])
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "predictions.tsv", PRED_COLUMNS, rows)
    from .common import mark_done, write_manifest

    inputs = {"candidates": g / "candidates.tsv", "boltzgen_metrics": g / "boltzgen_metrics.tsv"}
    write_manifest(out, task_id=out.name, command=["glp1r", "predict", "import-boltzgen", "--task-dir", str(g)], inputs=inputs, outputs={"predictions": out / "predictions.tsv"},
                   params={"predictor": PREDICTOR_BG, "source_task": g.name}, exit_code=0, started=utc_now_iso(), finished=utc_now_iso(),
                   extra={"n_rows": len(rows), "n_ok": sum(1 for r in rows if r["status"] == "ok"), "note": "reuse of BoltzGen's own refold: same model family as the generator (low independence); refolds of stage-2 chains (stage-1 tip templated = assisted) are NOT imported (skipped_assisted)", "skipped_assisted": skipped_assisted})
    mark_done(out, json_hash({k: str(v) for k, v in inputs.items()}), 0, note=f"{len(rows)} rows")
    if geometry:
        from . import evaluate

        mf = g.parent.parent / "metrics" / f"geom_{out.name}"
        mf.mkdir(parents=True, exist_ok=True)
        cols = ["structure_path", "cand_id", "prediction_id", "receptor_model_id", "receptor_chain", "designed_chain", "receptor_numbering", "receptor_construct", "terminal_scenario",
                "template_mode", "seed"]
        man = [{"structure_path": str(paths.ROOT / r["structure_path"]), "cand_id": r["cand_id"], "prediction_id": r["prediction_id"], "receptor_model_id": r["model_id"],
                "receptor_chain": r["receptor_chain_id"], "designed_chain": r["designed_chain_id"], "receptor_numbering": "auto", "receptor_construct": r["receptor_construct"],
                "terminal_scenario": "mature", "template_mode": r["template_mode"], "seed": r["seed"]} for r in rows if r["status"] == "ok"]
        write_table(mf / "manifest.tsv", cols, man)
        if man:
            evaluate.run_geometry(mf / "manifest.tsv", mf, state=receptor_state(man[0]["receptor_model_id"]), reference_model=man[0]["receptor_model_id"], write_mechanism=False)
    return sum(1 for r in rows if r["status"] == "ok")


# ----------------------------------------------------------------------------------------------------------------------------- prune (storage)
def prune_task(task_dir: str | Path, *, keep_samples: bool = False, dry_run: bool = False, require_geometry: bool = True, allow_failed_rows: bool = False) -> dict:
    """Free disk space of a FINISHED, collected and measured prediction task: one Boltz-2 sample costs ~1.9 MB and ~5 files (CIF 0.4 MB, PAE 0.77 MB, PDE 0.77 MB, pLDDT, confidence), i.e.
    ~10 MB and ~26 files per prediction row; the group quota is nearly full in bytes AND in file count. Kept: the row structure (rank 0 of each seed) with its PAE, pLDDT and confidence
    files, `results/*.json`, all tables. Deleted: the other samples' files, every PDE matrix, Boltz-2 `processed/` features and lightning logs, AF2 models other than the selected one. The
    per-sample METRICS stay in prediction_samples.tsv; per-sample structures are gone (run `finalize --all-samples` BEFORE pruning if their geometry is wanted, or use `--keep-samples`).
    Writes PRUNED.json; `collect` refuses to re-parse a pruned task (it would mark the deleted samples as failed)."""
    tdir = Path(task_dir).resolve()
    if (tdir / "PRUNED.json").exists():
        return read_json(tdir / "PRUNED.json")
    if not (tdir / "predictions.tsv").exists() or not (tdir / "DONE.json").exists():
        raise RuntimeError(f"{tdir.name}: not a finished, collected prediction task (needs DONE.json and predictions.tsv)")
    if require_geometry and not (tdir.parent.parent / "metrics" / f"geom_{tdir.name}" / "DONE.json").exists():
        raise RuntimeError(f"{tdir.name}: geometry has not been computed yet (run `predict finalize`/`sweep` first, or pass --no-require-geometry)")
    prows = _read_tsv(tdir / "predictions.tsv")
    not_ok = [r for r in prows if r.get("status") != "ok"]
    if not_ok and not allow_failed_rows:
        # raw outputs of a failed row are the only evidence to tell a backend failure from a parser/collect problem (and collect() cannot re-parse a pruned task)
        raise RuntimeError(f"{tdir.name}: {len(not_ok)} of {len(prows)} prediction row(s) are not ok (e.g. {not_ok[0].get('prediction_id')}: {not_ok[0].get('failure_reason')!r}); "
                           "their raw outputs would be deleted and cannot be re-collected: repair/recollect first, or pass --allow-failed-rows")
    keep: set[Path] = set()
    for r in prows:
        if r["status"] == "ok" and r.get("structure_path"):
            base = (paths.ROOT / r["structure_path"]).resolve()
            keep.add(base)
            name = base.name
            m = re.fullmatch(r"(?P<id>.+)_model_(?P<k>\d+)\.cif", name)
            if m:                                                       # Boltz-2 layout: pae_/plddt_/confidence_ files of the same model
                for pre, ext in (("pae_", "npz"), ("plddt_", "npz"), ("confidence_", "json")):
                    keep.add(base.with_name(f"{pre}{m['id']}_model_{m['k']}.{ext}"))
            else:                                                       # AF2 layout: raw/<tag>.cif + raw/<tag>.npz
                keep.add(base.with_suffix(".npz"))
    if keep_samples:
        keep_all_models = True
    else:
        keep_all_models = False
    victims: list[Path] = []
    for pat in ("boltz2/**/predictions/*/*", "af2/*/raw/*"):
        for f in tdir.glob(pat):
            if not f.is_file() or f.resolve() in keep:
                continue
            if f.name.startswith("pde_") or not keep_all_models:
                victims.append(f)
    for pat in ("boltz2/**/processed", "boltz2/**/lightning_logs"):
        for d in tdir.glob(pat):
            if d.is_dir():
                victims += [x for x in d.rglob("*") if x.is_file()]
    freed = sum(f.stat().st_size for f in victims)
    rec = {"schema": "pruned/v1", "task": tdir.name, "dry_run": dry_run, "keep_samples": keep_samples, "n_files_deleted": len(victims), "bytes_freed": freed,
           "n_files_kept_structures": len(keep), "utc": utc_now_iso(),
           "note": "per-sample structures/PAE of non-selected samples were deleted; per-sample metrics remain in prediction_samples.tsv; collect() refuses to re-parse this task"}
    if dry_run:
        return rec
    for f in victims:
        f.unlink()
    for d in sorted((x for x in tdir.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
        try:
            d.rmdir()                                                   # only removes directories that became empty
        except OSError:
            pass
    import gzip
    import shutil

    for lg in tdir.glob("boltz2/**/boltz.log"):
        with open(lg, "rb") as fi, gzip.open(str(lg) + ".gz", "wb") as fo:
            shutil.copyfileobj(fi, fo)
        lg.unlink()
    atomic_write_json(tdir / "PRUNED.json", rec)
    return rec


# ----------------------------------------------------------------------------------------------------------------------------- throughput
def throughput(out: Path | None = None) -> list[dict]:
    """Per (predictor, GPU model, scenario-count agnostic) seconds per prediction from the backend manifests of every prediction task."""
    rows = []
    for f in sorted(glob.glob(str(paths.RUNS / "*/tasks/*/boltz2/seed_*/manifest.json")) + glob.glob(str(paths.RUNS / "*/tasks/*/boltz2/*/seed_*/manifest.json"))):
        try:
            m = read_json(Path(f))
        except Exception:     # noqa: BLE001
            continue
        ex = m.get("extra") or {}
        if m.get("exit_code") != 0 or "wall_seconds" not in ex:
            continue
        p = m.get("params") or {}
        gpu = (ex.get("gpu") or {})
        sd_dir = Path(f).parent
        has_sc = not sd_dir.parent.name == "boltz2"
        task_dir_ = sd_dir.parents[2 if has_sc else 1]
        try:
            conc = max(1, int(read_json(task_dir_ / "job.json").get("concurrency") or 1)) if (task_dir_ / "job.json").exists() else 1
        except Exception:     # noqa: BLE001
            conc = 1
        rows.append({"concurrency": conc, "predictor": "boltz2", "task": sd_dir.parents[2 if has_sc else 1].name, "scenario": p.get("terminal_scenario") or (sd_dir.parent.name if has_sc else None),
                     "seed": p.get("seed"), "gpu": gpu.get("gpu_name"),
                     "n_binders": ex.get("n_binders"), "diffusion_samples": p.get("diffusion_samples"), "wall_seconds": ex.get("wall_seconds"),
                     "seconds_per_binder": ex["wall_seconds"] / max(1, ex.get("n_binders") or 1), "gpu_hours_per_binder": ex["wall_seconds"] / max(1, ex.get("n_binders") or 1) / conc / 3600.0,
                     "gpu_peak_mib": gpu.get("gpu_peak_used_mib")})
    for f in sorted(glob.glob(str(paths.RUNS / "*/tasks/*/af2/predict_summary.json")) + glob.glob(str(paths.RUNS / "*/tasks/*/af2/*/predict_summary.json"))):
        try:
            j = read_json(Path(f))
        except Exception:     # noqa: BLE001
            continue
        for r in j.get("results", []):
            if r.get("status", "ok") != "ok":
                continue
            steady, first = _num(r.get("seconds_steady")), _num(r.get("seconds_first_call_incl_compile")) or _num(r.get("seconds"))
            s = steady if steady is not None else first
            af_dir = Path(f).parent
            tdir_af = af_dir.parent if af_dir.name == "af2" else af_dir.parent.parent
            res = _task_resource(tdir_af)
            rows.append({"predictor": "af2", "task": tdir_af.name, "scenario": None if af_dir.name == "af2" else af_dir.name, "seed": r.get("seed"),
                         "gpu": _gpu_model_from(res.get("gpu_info")) or j.get("device"), "n_binders": 1, "diffusion_samples": 1, "wall_seconds": s,
                         "seconds_per_binder": s, "gpu_hours_per_binder": (s / 3600.0) if s else None, "gpu_peak_mib": (_num(r.get("peak_bytes_in_use")) or 0) / 2**20 or None,
                         "first_call_seconds": first, "timing_kind": "steady_state" if steady is not None else "first_call_incl_compile_or_mixed"})
    cols = ["predictor", "task", "scenario", "seed", "concurrency", "gpu", "n_binders", "diffusion_samples", "wall_seconds", "seconds_per_binder", "gpu_hours_per_binder", "gpu_peak_mib", "first_call_seconds", "timing_kind"]
    if out:
        write_table(out, cols, rows)
    return rows


# ----------------------------------------------------------------------------------------------------------------------------- CLI
def _cmd_plan(a: argparse.Namespace) -> int:
    cands, rej = read_candidates(a.candidates, require_early_pass=not a.no_require_early_pass)
    stages = {c.stage for c in cands if c.stage}
    stage = a.stage or (stages.pop() if len(stages) == 1 else None)
    if not stage:
        raise SystemExit(f"cannot infer the run stage from the candidates ({sorted(stages)}); pass --stage")
    plan = build_plan(cands, rej, profile=a.profile, stage=stage, predictors=a.predictors, models=a.models, scenarios=a.scenarios, seeds=a.seeds, samples=a.samples,
                      chunk_size=a.chunk_size, skip_done=not a.no_skip_done, name=a.name, concurrency=a.concurrency)
    out = Path(a.out or paths.TMP / "predict" / f"plan_{plan['plan_id']}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, plan)
    print(json.dumps({k: plan[k] for k in ("plan_id", "profile", "stage", "n_candidates", "n_jobs", "n_planned_prediction_rows")} | {"plan_file": str(out),
                                                                                                                                      "n_cheap_check_rejections": len(rej)}, indent=1))
    return 0


def _cmd_submit(a: argparse.Namespace) -> int:
    rep = submit_plan(read_json(a.plan), dry_run=a.dry_run, placement=a.placement, only=a.only or (), job_class=a.job_class, option=a.option)
    print(json.dumps(rep, indent=1, default=str))
    return 1 if any(t.get("state") == "submit_error" for t in rep["tasks"]) else 0


def _cmd_run_task(a: argparse.Namespace) -> int:
    return run_task(a.task_dir)


def _cmd_collect(a: argparse.Namespace) -> int:
    n = collect_task(a.task_dir)
    print(f"{n} ok prediction rows")
    return 0 if n else 66


def _cmd_geometry(a: argparse.Namespace) -> int:
    return geometry_task(a.task_dir, all_samples=a.all_samples, mechanism=not a.no_mechanism, force=a.force)


def _cmd_finalize(a: argparse.Namespace) -> int:
    dirs = [Path(a.task_dir)] if a.task_dir else sorted((paths.RUNS / a.run_id / "tasks").glob("*"))
    rc = 0
    for d in dirs:
        if not (d / "job.json").exists() or not (d / "run_task_summary.json").exists():
            print(f"skip {d.name}: not a finished prediction task")
            continue
        rc = finalize_task(d, geometry=not a.no_geometry, all_samples=a.all_samples, mechanism=not a.no_mechanism) or rc
    return rc


def pending_finalization() -> list[Path]:
    """Finished prediction tasks (wrapper DONE.json with exit 0 + run_task_summary.json) whose geometry directory has no DONE.json yet."""
    out = []
    for jf in sorted(glob.glob(str(paths.RUNS / "*/tasks/*/job.json"))):
        td = Path(jf).parent
        if not (td / "DONE.json").exists() or not (td / "run_task_summary.json").exists() or (td / "FAILED.json").exists():
            continue
        if not (td.parent.parent / "metrics" / f"geom_{td.name}" / "DONE.json").exists():
            out.append(td)
    return out


def _cmd_sweep(a: argparse.Namespace) -> int:
    todo = pending_finalization()
    print(f"{len(todo)} finished prediction task(s) without geometry")
    rc = 0
    for d in todo[: a.max_tasks]:
        rc = finalize_task(d, geometry=True, all_samples=False, mechanism=not a.no_mechanism) or rc
        print("finalized", d.name)
        if a.prune and rc == 0:
            try:
                r = prune_task(d, keep_samples=a.keep_samples)
            except RuntimeError as e:
                print(f"not pruned {d.name}: {e}")
                continue
            print(f"pruned {d.name}: {r['n_files_deleted']} files, {r['bytes_freed'] / 2**20:.1f} MiB")
    return rc


def _cmd_prune(a: argparse.Namespace) -> int:
    dirs = [Path(a.task_dir)] if a.task_dir else [d for d in sorted((paths.RUNS / a.run_id / "tasks").glob("pred_*")) if (d / "job.json").exists()]
    tot = 0
    for d in dirs:
        try:
            r = prune_task(d, keep_samples=a.keep_samples, dry_run=a.dry_run, require_geometry=not a.no_require_geometry, allow_failed_rows=a.allow_failed_rows)
        except RuntimeError as e:
            print(f"skip {d.name}: {e}")
            continue
        tot += r["bytes_freed"]
        print(f"{d.name}: {r['n_files_deleted']} files, {r['bytes_freed'] / 2**20:.1f} MiB {'(dry run) ' if a.dry_run else ''}freed")
    print(f"total {tot / 2**20:.1f} MiB")
    return 0


def _cmd_import_bg(a: argparse.Namespace) -> int:
    print(f"{import_boltzgen(a.task_dir, a.out_dir, geometry=a.geometry)} ok rows")
    return 0


def _cmd_ipsae(a: argparse.Namespace) -> int:
    res = ipsae_check(a.task_dir, boltzgen_python=a.boltzgen_python)
    print(json.dumps({k: res[k] for k in ("n_matrices", "n_reference_script_samples", "max_abs_difference", "boltzgen_status", "reference_script_status")}, indent=1))
    return 0


def _cmd_throughput(a: argparse.Namespace) -> int:
    rows = throughput(Path(a.out) if a.out else None)
    print(f"{len(rows)} timing records")
    return 0


def _cmd_cluster(a: argparse.Namespace) -> int:
    from . import cluster

    return cluster.run(a)


def register(subparsers) -> None:
    p = subparsers.add_parser("predict", help="evaluation cascade: Boltz-2 / AF2 predictions, ipSAE, geometry merge, clustering")
    sub = p.add_subparsers(dest="predict_cmd", metavar="<subcommand>")
    q = sub.add_parser("plan", help="cheap checks + job list for a candidate table")
    q.add_argument("--candidates", nargs="+", required=True, help="candidates.tsv files, globs, or a run directory")
    q.add_argument("--profile", default="screen", choices=["triage", "screen", "finalist"])
    q.add_argument("--stage", default=None)
    q.add_argument("--predictors", nargs="+", choices=["boltz2", "af2"])
    q.add_argument("--models", nargs="+")
    q.add_argument("--scenarios", nargs="+")
    q.add_argument("--seeds", nargs="+", type=int)
    q.add_argument("--samples", type=int)
    q.add_argument("--chunk-size", type=int)
    q.add_argument("--concurrency", type=int, help="scenario processes sharing one GPU inside a task (default 1)")
    q.add_argument("--name")
    q.add_argument("--out")
    q.add_argument("--no-skip-done", action="store_true")
    q.add_argument("--no-require-early-pass", action="store_true")
    q.set_defaults(func=_cmd_plan)
    q = sub.add_parser("submit", help="create run/tasks for a plan and submit them")
    q.add_argument("--plan", required=True)
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--placement", default="earliest", choices=["earliest", "lab_first"])
    q.add_argument("--only", nargs="*")
    q.add_argument("--job-class", default="gpu_standard", help="with --option: the job class whose option is pinned (gpu_smoke has devel_rtx3090 on gpu_devel)")
    q.add_argument("--option", default=None, help="pin one placement option instead of choosing the earliest start")
    q.set_defaults(func=_cmd_submit)
    q = sub.add_parser("run-task", help="task command (GPU)")
    q.add_argument("--task-dir", default=".")
    q.set_defaults(func=_cmd_run_task)
    q = sub.add_parser("collect", help="parse backend outputs into predictions.tsv")
    q.add_argument("--task-dir", required=True)
    q.set_defaults(func=_cmd_collect)
    q = sub.add_parser("geometry", help="geometry of every prediction (evaluate code path)")
    q.add_argument("--task-dir", required=True)
    q.add_argument("--all-samples", action="store_true")
    q.add_argument("--no-mechanism", action="store_true")
    q.add_argument("--force", action="store_true")
    q.set_defaults(func=_cmd_geometry)
    q = sub.add_parser("finalize", help="collect + geometry for one task or a whole run (CPU)")
    q.add_argument("--task-dir")
    q.add_argument("--run-id")
    q.add_argument("--no-geometry", action="store_true")
    q.add_argument("--all-samples", action="store_true")
    q.add_argument("--no-mechanism", action="store_true")
    q.set_defaults(func=_cmd_finalize)
    q = sub.add_parser("sweep", help="finalize every finished prediction task that has no geometry yet (idempotent; for a periodic CPU job)")
    q.add_argument("--max-tasks", type=int, default=50)
    q.add_argument("--no-mechanism", action="store_true")
    q.add_argument("--prune", action="store_true", help="after a successful finalize also prune the task (non-selected samples, PDE, feature caches)")
    q.add_argument("--keep-samples", action="store_true", help="with --prune: keep every sample's structure/PAE")
    q.set_defaults(func=_cmd_sweep)
    q = sub.add_parser("prune", help="delete non-selected samples, PDE matrices and Boltz-2 feature caches of finished tasks (~10 MB and ~26 files per prediction row otherwise)")
    q.add_argument("--task-dir")
    q.add_argument("--run-id")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--keep-samples", action="store_true", help="keep every sample's structure/PAE (finalists); PDE matrices and feature caches are still removed")
    q.add_argument("--no-require-geometry", action="store_true")
    q.add_argument("--allow-failed-rows", action="store_true", help="also prune tasks that contain failed prediction rows (their raw outputs are then unrecoverable)")
    q.set_defaults(func=_cmd_prune)
    q = sub.add_parser("import-boltzgen", help="BoltzGen refold as predictor boltzgen_refold")
    q.add_argument("--task-dir", required=True)
    q.add_argument("--out-dir")
    q.add_argument("--geometry", action="store_true", help="also run evaluate geometry on the refold structures (CPU)")
    q.set_defaults(func=_cmd_import_bg)
    q = sub.add_parser("ipsae-check", help="cross-check ipSAE implementations on a task's real PAE matrices")
    q.add_argument("--task-dir", required=True)
    q.add_argument("--boltzgen-python")
    q.set_defaults(func=_cmd_ipsae)
    q = sub.add_parser("throughput", help="timing table from backend manifests")
    q.add_argument("--out")
    q.set_defaults(func=_cmd_throughput)
    q = sub.add_parser("cluster", help="four clusterings + pose groups -> ledger/evidence/clusters_<tag>.tsv (see glp1r_design.cluster)")
    from . import cluster as _cluster

    _cluster.add_arguments(q)
    q.set_defaults(func=_cmd_cluster)
    p.set_defaults(func=lambda a: (p.print_help() or 1))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="glp1r_design.predict")
    sp = ap.add_subparsers(dest="command")
    register(sp)
    args = ap.parse_args(["predict", *(argv if argv is not None else sys.argv[1:])])
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

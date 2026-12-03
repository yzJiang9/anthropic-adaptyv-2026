"""`glp1r controls ...`: the evaluated control benchmark.

  glp1r controls plan    [--json]                    enumerate the jobs of the preregistered experiment (no side effects)
  glp1r controls run     [--dry-run] [--only KEY..]  create run/task directories (campaign.create_run/create_task) and submit through slurm.submit
  glp1r controls status                              task / job state of the benchmark runs
  glp1r controls collect [--run-id ID]               parse predictions, run the SAME geometry code path as candidates, write results.tsv/json
  glp1r controls report                              render reports/control_benchmark.md (+ machine-readable results next to the run)

Design rules:
  * the experiment (receptor models, controls, seeds, scenarios, chemistry routes) is DEFINED HERE, frozen into
    `runs/<run_id>/controls/plan.json` with a hash and described in reports/control_benchmark_preregistration.md BEFORE any result exists;
  * controls whose chemistry the backend cannot carry faithfully are never run under their own label: they are listed as
    `missing_comparisons`; controls run with an unverified chemistry route are `label_inherited = false` and excluded from the
    primary class-separation analysis;
  * predictions use the receptor template only (template_mode `receptor_template_only`, no ligand coordinates); constructed
    fixtures and experimental native complexes are measured by geometry only and are kept in separate tables;
  * a failed prediction is a failure record (FAILED.json / failures table), never a result; nothing here can write into submission/.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import campaign, controls_registry as CR, paths, slurm
from .common import (atomic_write_json, atomic_write_text, get_logger, is_done, json_hash, mark_done, mark_failed, read_json, sha256_file, utc_now_iso)

log = get_logger("glp1r.controls")

STAGE = "controls"
EXPERIMENT_VERSION = "controls_benchmark/v1"
PRIMARY_MODEL = "6X18_active"

# ---------------------------------------------------------------------------------------------------------------- experiment definition
# Every value below is a PREREGISTERED convention of the benchmark (written 2026-10-13 before any prediction existed); none is an evidence-backed constant.
EXPERIMENT: dict[str, Any] = {
    "version": EXPERIMENT_VERSION,
    "receptor_models": {                           # model_id -> role. States are never pooled; roles are descriptive.
        "6X18_active": "primary_active",
        "7KI0_active": "secondary_active",
        "7S1M_active": "secondary_active",
        "7RGP_active": "secondary_active_other_construct",
        "6LN2_inactive": "inactive_comparator",
        "5NX2_unknown": "unknown_state_comparator",
    },
    "boltz2": {
        "seeds": [101, 102, 103, 104, 105], "diffusion_samples": 5, "recycling_steps": 3, "sampling_steps": 200,
        "template": {"mode": "receptor_template_only", "force": True, "threshold_A": 2.0},
        "scenarios": {"mature": [], "met_extended": ["6X18_active"]},    # scenario -> models restricted to ([] = every receptor model); met_extended is a sensitivity on the primary model only
        "partition_option": "lab_rtx3090", "time": "03:00:00", "mem": "24G", "cpus": 4,
    },
    "af2": {
        "models": [f"model_{i}_multimer_v3" for i in range(1, 6)], "recycles": 3, "seed": [0], "dropout": False,
        "receptor_models": ["6X18_active", "7KI0_active", "7S1M_active", "7RGP_active", "5NX2_unknown"],   # 6LN2: fusion insertion => no contiguous label range
        "time": "02:00:00", "mem": "24G", "cpus": 4,
    },
    "decoys": {                                    # constructed sequence-shuffle decoys (analysis fixtures, NOT experimentally measured non-binders)
        "rng_seed": 20261013, "per_source": 2, "sources": ["CTRL-GLP1-7-36NH2", "CTRL-EXENDIN4"], "models": ["6X18_active"],
    },
    "extended_no_inheritance": ["CTRL-EXENDIN-P5"],  # runnable on Boltz-2 but the C-terminal amide is only inferred => label not inherited
    "terminal_design_range": {"mature": "residues 1..L of the control sequence (NH2 cap token excluded)", "met_extended": "residues 2..L+1 (the leading Met is a tag residue)"},
}


def experiment_hash() -> str:
    return json_hash(EXPERIMENT)


# ---------------------------------------------------------------------------------------------------------------- receptor setups


@dataclasses.dataclass(frozen=True)
class ReceptorSetup:
    model_id: str
    state: str
    cif: str                 # project-relative path of the ORIGINAL deposited mmCIF (receptor_only.cif has no usable SEQRES for the backend scripts, see report)
    label_chain: str
    label_range: str | None  # contiguous SEQRES range covering UniProt 24-432 (None => explicit sequence)
    explicit_seq: str | None
    seqres_slice_matches_residue_map: bool
    uniprot_first: int
    uniprot_last: int
    note: str = ""


def _residue_map(model_id: str):
    import pandas as pd

    return pd.read_csv(paths.PROCESSED / "structures" / model_id / "residue_map.tsv", sep="\t", dtype=str).fillna("")


# Repairs of the preregistered experiment that do not change its design (recorded as amendments in the preregistration). model_id -> description.
REPAIRS: dict[str, dict[str, str]] = {
    "6LN2_inactive": {"id": "v2", "template": "contiguous_template",
                      "reason": "first run gave receptor drift 10-17 A from the reference frame: Boltz-2 aligns the query to the template with ONE ungapped local block "
                                "(boltz/data/parse/schema.py get_local_alignments, gap penalties -1000), so the rubredoxin insertion of the deposited 6LN2 chain split the receptor and only "
                                "UniProt 24-260 followed the template. The repair gives the backend a template whose SEQRES is the contiguous construct sequence (insertion removed)."},
}
TEMPLATE_DIR = paths.RUNS / "20261013_controls_templates"
SUPERSEDED_MARKER = "SUPERSEDED.json"


def build_contiguous_template(model_id: str, out_dir: Path = TEMPLATE_DIR) -> tuple[Path, Path]:
    """Receptor chain of the deposited file restricted to the residues aligned to UniProt 24-432 (insertions/tags removed), written as a contiguous mmCIF
    (label_seq_id 1..N, SEQRES = the construct sequence in UniProt order, coordinates untouched). A residue map documents the renumbering (nothing is renumbered
    silently). Deterministic; an existing identical file is reused."""
    import gemmi

    from . import backends

    reg = read_json(paths.PROCESSED / "structures" / "registry.json")["models"][model_id]
    pdb, lab = reg["pdb_id"], reg["receptor"]["label_asym_id"]
    rm = _residue_map(model_id)
    rm = rm[rm.uniprot_pos != ""].copy()
    rm["u"] = rm.uniprot_pos.astype(int)
    rm = rm[(rm.u >= 24) & (rm.u <= 432)].sort_values("u")
    keep = rm.label_seq_id.astype(int).tolist()
    idx = {l: i for i, l in enumerate(keep, 1)}
    out_dir.mkdir(parents=True, exist_ok=True)
    cif_out, map_out = out_dir / f"{model_id}_contiguous.cif", out_dir / f"{model_id}_contiguous.map.tsv"
    st = gemmi.read_structure(str(paths.ROOT / "references" / "structures" / f"{pdb}.cif"))
    st.setup_entities()
    ent = next(e for e in st.entities if lab in list(e.subchains))
    src = next(c for c in st[0] if any(r.subchain == lab for r in c))
    new = gemmi.Structure()
    new.name, new.cell, new.spacegroup_hm = st.name, st.cell, st.spacegroup_hm
    mod, ch = gemmi.Model("1"), gemmi.Chain(src.name)
    for r in src:
        if r.subchain == lab and r.label_seq in idx:
            r2 = gemmi.Residue()
            r2.name, r2.seqid, r2.label_seq, r2.subchain = r.name, gemmi.SeqId(idx[r.label_seq], " "), idx[r.label_seq], lab
            r2.entity_type, r2.het_flag = gemmi.EntityType.Polymer, "A"
            for a in r:
                r2.add_atom(a)
            ch.add_residue(r2)
    mod.add_chain(ch)
    new.add_model(mod)
    e2 = gemmi.Entity("1")
    e2.entity_type, e2.polymer_type, e2.subchains = gemmi.EntityType.Polymer, gemmi.PolymerType.PeptideL, [lab]
    e2.full_sequence = [ent.full_sequence[l - 1] for l in keep]
    new.entities.append(e2)
    new.setup_entities()
    atomic_write_text(cif_out, new.make_mmcif_document().as_string())
    pc, orig = backends.read_polymer_chain(cif_out, lab), backends.read_polymer_chain(paths.ROOT / "references" / "structures" / f"{pdb}.cif", lab)
    if pc.seqres != "".join(rm.model_aa) or [bool(x) for x in pc.resolved] != [bool(orig.resolved[l - 1]) for l in keep]:
        raise ValueError(f"{model_id}: contiguous template does not reproduce the construct sequence / resolved set")
    lines = ["new_label_seq_id\tuniprot_pos\tmodel_aa\toriginal_label_seq_id\toriginal_auth_seq_id\thas_coords"]
    for i, (_, r) in enumerate(rm.iterrows(), 1):
        lines.append(f"{i}\t{r.uniprot_pos}\t{r.model_aa}\t{r.label_seq_id}\t{r.auth_seq_id}\t{r.has_coords}")
    atomic_write_text(map_out, "\n".join(lines) + "\n")
    return cif_out, map_out


def receptor_setup(model_id: str) -> ReceptorSetup:
    if model_id in REPAIRS:
        cif, _ = build_contiguous_template(model_id)
        reg = read_json(paths.PROCESSED / "structures" / "registry.json")["models"][model_id]
        rm = _residue_map(model_id)
        rm = rm[(rm.uniprot_pos != "")]
        rm = rm[(rm.uniprot_pos.astype(int) >= 24) & (rm.uniprot_pos.astype(int) <= 432)]
        n = len(rm)
        return ReceptorSetup(model_id, reg["state"], str(cif.relative_to(paths.ROOT)), reg["receptor"]["label_asym_id"], f"1-{n}", None, True, int(rm.uniprot_pos.astype(int).min()),
                             int(rm.uniprot_pos.astype(int).max()), note=f"repair {REPAIRS[model_id]['id']}: contiguous template ({REPAIRS[model_id]['template']}); map: {cif.with_suffix('').name}.map.tsv")
    return _receptor_setup_deposited(model_id)


def _receptor_setup_deposited(model_id: str) -> ReceptorSetup:
    """Derive how a prepared model is given to the backend scripts, from registry.json + residue_map.tsv + the original mmCIF; verify consistency."""
    from . import backends

    reg = read_json(paths.PROCESSED / "structures" / "registry.json")
    m = reg["models"][model_id]
    pdb = m["pdb_id"]
    chain = m["receptor"]["label_asym_id"]
    cif = f"references/structures/{pdb}.cif"
    rm = _residue_map(model_id)
    rm = rm[rm.uniprot_pos != ""].copy()
    rm["u"] = rm.uniprot_pos.astype(int)
    rm = rm[(rm.u >= 24) & (rm.u <= 432)].sort_values("u")
    lab = rm.label_seq_id.astype(int).tolist()
    contiguous = all(b - a == 1 for a, b in zip(lab, lab[1:]))
    pc = backends.read_polymer_chain(paths.ROOT / cif, chain)
    seq_map = "".join(rm.model_aa.tolist())
    if contiguous:
        rng = f"{lab[0]}-{lab[-1]}"
        sl = pc.seqres[lab[0] - 1:lab[-1]]
        ok = sl == seq_map
        if not ok:
            raise ValueError(f"{model_id}: SEQRES slice {rng} of {cif} differs from the residue map model_aa (numbering/chain error)")
        return ReceptorSetup(model_id, m["state"], cif, chain, rng, None, ok, int(rm.u.min()), int(rm.u.max()))
    # fusion/insertion inside the construct (6LN2): explicit construct sequence, template given as the deposited chain
    runs = sum(1 for a, b in zip(lab, lab[1:]) if b - a != 1) + 1
    ok = all(pc.seqres[l - 1] == a for l, a in zip(lab, rm.model_aa.tolist()))
    if not ok:
        raise ValueError(f"{model_id}: residue-map residues disagree with SEQRES of {cif}")
    return ReceptorSetup(model_id, m["state"], cif, chain, None, seq_map, ok, int(rm.u.min()), int(rm.u.max()),
                         note=f"construct has {runs} UniProt-aligned runs (insertion/fusion in the deposited chain): explicit receptor sequence; the "
                              "`receptor_ca_rmsd_to_template` field written by boltz2_predict.py uses label_offset 0 and is NOT valid for this model")


# ---------------------------------------------------------------------------------------------------------------- binders


def _shuffled(seq: str, rng: random.Random) -> str:
    for _ in range(100):
        s = list(seq)
        rng.shuffle(s)
        t = "".join(s)
        if t != seq:
            return t
    raise RuntimeError("could not shuffle")


def decoy_binders() -> list[dict]:
    d = EXPERIMENT["decoys"]
    rng = random.Random(d["rng_seed"])
    out = []
    for src in d["sources"]:
        c = CR.get_control(src)
        for i in range(d["per_source"]):
            tag = f"DECOY-SHUF-{src.replace('CTRL-', '').replace('-', '')}-{'AB'[i]}"
            out.append({"binder_id": tag, "kind": "decoy", "control_id": None, "source_control_id": src, "sequence": _shuffled(c["sequence_canonical"], rng),
                        "functional_class": None, "label_inherited": False, "chemistry_group": "free", "tier": "constructed_decoy",
                        "note": "composition-matched random shuffle (constructed analysis decoy; not an experimentally measured non-binder; never exported)"})
    return out


def control_binders(backend: str) -> tuple[list[dict], list[dict]]:
    """(runnable binders, missing comparisons) of one backend ('boltz2' | 'af2_multimer_colabdesign')."""
    exact = {c["control_id"] for c in CR.controls_for_backend(backend, scope="exact")}
    out, missing = [], []
    ext = set(EXPERIMENT["extended_no_inheritance"])
    for c in CR.load_controls():
        cid = c["control_id"]
        rep = c["representability"][backend]
        base = {"binder_id": cid, "kind": "control", "control_id": cid, "sequence": c["sequence_canonical"], "functional_class": c["functional_class"],
                "functional_class_confidence": c["functional_class_confidence"], "tier": c["tier"], "role": c["role"],
                "label_inherited": cid in exact, "backend_status": rep["status"], "c_terminus": c["c_terminus"]["form"],
                "c_terminus_verification": c["c_terminus"]["verification"]}
        if backend == "boltz2":
            if cid in exact:
                out.append({**base, "chemistry_group": "amide" if c["c_terminus"]["form"] == "amide" else "free", "tier_group": "primary"})
            elif cid in ext:
                out.append({**base, "chemistry_group": "amide" if c["c_terminus"]["form"] == "amide" else "free", "tier_group": "extended_no_inheritance"})
            else:
                missing.append({"control_id": cid, "reason": rep.get("can_inherit_reason") or rep["status"], "backend_status": rep["status"],
                                "approximation_if_run": rep.get("approximation_if_run")})
        else:  # AF2: canonical sequences only; the carboxylate controls are exact, the others are run as labelled approximations (amide dropped)
            if cid in exact:
                out.append({**base, "chemistry_group": "plain", "tier_group": "primary"})
            elif not c["noncanonical_residues"] and not c["modifications"] and c["tier"] != "reference_only":
                out.append({**base, "chemistry_group": "plain", "tier_group": "approximate_no_inheritance",
                            "approximation": "C-terminal amide dropped (no terminal-cap channel in the AF2 route); label NOT inherited"})
            else:
                missing.append({"control_id": cid, "reason": rep.get("can_inherit_reason") or rep["status"], "backend_status": rep["status"],
                                "approximation_if_run": rep.get("approximation_if_run")})
    return out, missing


# ---------------------------------------------------------------------------------------------------------------- jobs (the plan)


def _job_key(predictor: str, model: str, scenario: str, group: str) -> str:
    return f"{predictor}|{model}|{scenario}|{group}"


def plan_jobs() -> dict:
    """The whole preregistered job list (pure function of EXPERIMENT, controls.json, registry.json)."""
    b2, miss_b2 = control_binders("boltz2")
    af, miss_af = control_binders("af2_multimer_colabdesign")
    decoys = decoy_binders()
    jobs: list[dict] = []
    setups = {m: receptor_setup(m) for m in EXPERIMENT["receptor_models"]}
    scen = EXPERIMENT["boltz2"]["scenarios"]
    for model in EXPERIMENT["receptor_models"]:
        for scenario, only in scen.items():
            if only and model not in only:
                continue
            for group in ("amide", "free"):
                binders = [b for b in b2 if b["chemistry_group"] == group]
                if group == "free" and scenario == "mature":
                    binders += [d for d in decoys if model in EXPERIMENT["decoys"]["models"]]
                if not binders:
                    continue
                jobs.append({"job_key": _job_key("boltz2", model, scenario, group), "predictor": "boltz2", "receptor_model_id": model,
                             "terminal_scenario": scenario, "chemistry_group": group, "binders": binders, "seeds": EXPERIMENT["boltz2"]["seeds"]})
    # repairs: the superseded first-run jobs stay in the list (their slot numbers and task directories are kept for the record), the repaired jobs are appended
    for j in list(jobs):
        if j["predictor"] == "boltz2" and j["receptor_model_id"] in REPAIRS:
            j["superseded"] = f"repair {REPAIRS[j['receptor_model_id']]['id']}: " + REPAIRS[j["receptor_model_id"]]["reason"]
            jobs.append({**{k: v for k, v in j.items() if k != "superseded"}, "job_key": j["job_key"] + "|" + REPAIRS[j["receptor_model_id"]]["id"],
                         "repair": REPAIRS[j["receptor_model_id"]]["id"]})
    for model in EXPERIMENT["af2"]["receptor_models"]:
        binders = list(af) + [d for d in decoys if model in EXPERIMENT["decoys"]["models"]]
        jobs.append({"job_key": _job_key("af2", model, "mature", "plain"), "predictor": "af2", "receptor_model_id": model, "terminal_scenario": "mature",
                     "chemistry_group": "plain", "binders": binders, "seeds": EXPERIMENT["af2"]["seed"]})
    return {"experiment": EXPERIMENT, "experiment_hash": experiment_hash(), "receptor_setups": {k: dataclasses.asdict(v) for k, v in setups.items()},
            "receptor_setups_first_run": {m: dataclasses.asdict(_receptor_setup_deposited(m)) for m in REPAIRS},
            "jobs": jobs, "missing_comparisons": {"boltz2": miss_b2, "af2": miss_af}, "decoys": decoys}


# ---------------------------------------------------------------------------------------------------------------- task commands


def _q(x: Any) -> str:
    import shlex

    return shlex.quote(str(x))


def boltz2_args(job: Mapping[str, Any], setup: ReceptorSetup) -> list[str]:
    """Arguments of scripts/boltz2_predict.py for one job (relative paths are resolved against the project root by the shell command)."""
    e = EXPERIMENT["boltz2"]
    amide = job["chemistry_group"] == "amide"
    args = ["--receptor-cif", f"{paths.ROOT}/{setup.cif}", "--receptor-chain", setup.label_chain]
    args += ["--receptor-seq", setup.explicit_seq] if setup.explicit_seq else ["--receptor-seq-from-cif", "--receptor-label-range", str(setup.label_range)]
    args += ["--receptor-id", "A", "--binder-id", "B", "--binder-tsv", "binders.tsv", "--out-dir", "boltz2", "--seed"] + [str(x) for x in job["seeds"]]
    args += ["--diffusion-samples", str(e["diffusion_samples"]), "--recycling-steps", str(e["recycling_steps"]), "--sampling-steps", str(e["sampling_steps"])]
    args += ["--use-template", "--template-force" if e["template"]["force"] else "--no-template-force", "--template-threshold", str(e["template"]["threshold_A"])]
    args += ["--terminal-scenario", job["terminal_scenario"], "--binder-cterm", "amide" if amide else "free", "--binder-nterm", "free", "--cap-mode", "polymer",
             "--model-id", job["receptor_model_id"]]
    return args


def af2_args(job: Mapping[str, Any], setup: ReceptorSetup) -> list[str]:
    e = EXPERIMENT["af2"]
    if setup.label_range is None:
        raise ValueError(f"{setup.model_id}: the AF2 route needs a contiguous label range")
    args = ["run", "--receptor-cif", f"{paths.ROOT}/{setup.cif}", "--receptor-chain", setup.label_chain, "--receptor-label-range", setup.label_range,
            "--binder-tsv", "binders.tsv", "--out-dir", "af2", "--models"] + list(e["models"]) + ["--recycles", str(e["recycles"]), "--seed"] + [str(x) for x in job["seeds"]]
    args += ["--model-id", job["receptor_model_id"], "--terminal-scenario", job["terminal_scenario"]] + (["--dropout"] if e["dropout"] else [])
    return args


def _shell_command(script: str, args: Sequence[str]) -> str:
    """One shell command line per argument line; the command is a SINGLE statement (no trailing statements can be appended by accident)."""
    head = f"export PYTHONNOUSERSITE=1\n{_q(str(paths.ROOT / 'envs/analysis/bin/python'))} {_q(str(paths.ROOT / 'scripts' / script))}"
    return head + " \\\n  " + " \\\n  ".join(_q(a) for a in args) + "\n"


def boltz2_command(job: Mapping[str, Any], setup: ReceptorSetup) -> str:
    return _shell_command("boltz2_predict.py", boltz2_args(job, setup))


def af2_command(job: Mapping[str, Any], setup: ReceptorSetup) -> str:
    return _shell_command("af2_predict.py", af2_args(job, setup))


def _binders_tsv(job: Mapping[str, Any]) -> str:
    return "name\tsequence\n" + "".join(f"{b['binder_id']}\t{b['sequence']}\n" for b in job["binders"])


def _recipe_for(predictor: str, jobs: Sequence[Mapping[str, Any]]) -> campaign.Recipe:
    """One base recipe per predictor (= one run); per-task recipes are derived from it with the job's own command/params."""
    e = EXPERIMENT["boltz2" if predictor == "boltz2" else "af2"]
    raw = {"recipe_id": f"ctrl_{predictor}", "stage": STAGE, "role": "evaluation", "backend": predictor,
           "resources": {"job_class": "gpu_standard", "option": "lab_rtx3090", "time": e["time"], "mem": e["mem"], "cpus": e["cpus"]},
           "command": f"echo base recipe of the {predictor} control benchmark; per-task commands are derived\n", "expected_outputs": [],
           "params": {"experiment_hash": experiment_hash(), "predictor": predictor, "job_keys": sorted(j["job_key"] for j in jobs if not j.get("repair"))},
           "scheduling": {"max_in_flight": 12, "active": False},
           "description": "evaluated control benchmark (reports/control_benchmark_preregistration.md); tasks are created and submitted by `glp1r controls run`, never by the controller (active: false, no file in configs/recipes)"}
    r, errs, _ = campaign.validate_recipe(raw, source="<controls>")
    if r is None:
        raise ValueError("; ".join(errs))
    return r


def _task_recipe(base: campaign.Recipe, job: Mapping[str, Any], setup: ReceptorSetup) -> campaign.Recipe:
    cmd = boltz2_command(job, setup) if job["predictor"] == "boltz2" else af2_command(job, setup)
    outs = ["boltz2/summary.json"] if job["predictor"] == "boltz2" else ["af2/predict_summary.json"]
    params = {"job_key": job["job_key"], "experiment_hash": experiment_hash(), "receptor_model_id": job["receptor_model_id"], "terminal_scenario": job["terminal_scenario"],
              "chemistry_group": job["chemistry_group"], "seeds": job["seeds"], "binders": {b["binder_id"]: json_hash(b["sequence"])[:16] for b in job["binders"]},
              "receptor_setup": dataclasses.asdict(setup)}
    return dataclasses.replace(base, command=cmd, expected_outputs=outs, params=params, inputs={"receptor_cif": setup.cif})


# ---------------------------------------------------------------------------------------------------------------- run


def _find_run(recipe_id: str, rhash: str) -> campaign.RunInfo | None:
    for r in campaign.list_runs():
        if r.stage == STAGE and r.recipe_id == recipe_id and r.recipe_hash == rhash:
            return r
    return None


PLACEMENT_OPTIONS = ("lab_rtx3090", "gpu_a5000", "scav_rtx3090")     # preference order of the benchmark; all are RTX 3090 / A5000 class cards (24 GB)


def choose_placement(resources: Mapping[str, Any], cfg: Mapping, policy: str = "earliest") -> tuple[slurm.Resources, dict]:
    """policy 'lab_first': always the lab RTX 3090 option. 'earliest' (default): the lab option if the scheduler expects it to start within 10 min, else
    the option with the earliest `sbatch --test-only` start estimate (scavenge is preemptible and resumable per seed; the choice and the estimates are
    recorded in the report). The GPU model of every prediction is recorded by the wrapper (resource.json) because results are not bitwise identical across
    GPU models (reports/backends.md)."""
    ov = {"time": resources["time"], "mem": resources["mem"], "cpus": resources["cpus"]}
    cands = [slurm.resolve_resources("gpu_standard", option=o, overrides=ov, cfg=cfg) for o in PLACEMENT_OPTIONS]
    if policy == "lab_first":
        return cands[0], {"policy": policy}
    first = cands[0]
    est = {first.option: slurm.estimate_start(first, cfg=cfg)}            # each probe is an sbatch --test-only that counts against the cluster's hourly submit limit: probe the others only when needed
    if est[first.option] is not None and est[first.option] <= 600:
        return first, {"policy": policy, "estimates_s": est, "chosen": first.option}
    est.update({c.option: slurm.estimate_start(c, cfg=cfg) for c in cands[1:]})
    ok = [c for c in cands if est[c.option] is not None]
    best = min(ok, key=lambda c: est[c.option]) if ok else first
    return best, {"policy": policy, "estimates_s": est, "chosen": best.option}


def run(*, dry_run: bool = False, only: Sequence[str] = (), predictors: Sequence[str] = ("boltz2", "af2"), now: float | None = None,
        placement: str = "earliest") -> dict:
    """Create the benchmark runs/tasks (idempotent) and submit the tasks that are not done / not queued. Returns a report dict."""
    now = time.time() if now is None else now
    cfg = slurm.load_config()
    plan = plan_jobs()
    report: dict[str, Any] = {"utc": utc_now_iso(), "dry_run": dry_run, "tasks": [], "runs": {}}
    if not dry_run:
        try:                                       # close ledger entries of cancelled/finished jobs first, so a re-submission is judged on current facts
            sr = slurm.sync(now=now, cfg=cfg)
            report["sync_ok"] = bool(sr.ok)
        except Exception as ex:                    # noqa: BLE001  (the submit guard below fails closed on an unreadable queue anyway)
            report["sync_ok"] = False
            report["sync_error"] = f"{type(ex).__name__}: {ex}"[:300]
    for pred in predictors:
        jobs = [j for j in plan["jobs"] if j["predictor"] == pred and (not only or any(o in j["job_key"] for o in only))]
        all_jobs = [j for j in plan["jobs"] if j["predictor"] == pred]
        base = _recipe_for(pred, all_jobs)
        rhash = campaign.recipe_task_hash(base)
        run_info = _find_run(base.recipe_id, rhash)
        if run_info is None and not dry_run:
            run_info = campaign.create_run(base, rhash, now)
            ctl = run_info.dir / "controls"
            ctl.mkdir(exist_ok=True)
            atomic_write_json(ctl / "plan.json", {**plan, "jobs": all_jobs, "predictor": pred, "run_id": run_info.run_id, "created_utc": utc_now_iso(),
                                                  "preregistration": "reports/control_benchmark_preregistration.md"})
        if run_info is not None and not dry_run:      # repairs add jobs to the plan of an existing run: keep the first plan, refresh the current one
            pj = run_info.dir / "controls" / "plan.json"
            if pj.exists() and not (run_info.dir / "controls" / "plan_first.json").exists():
                atomic_write_text(run_info.dir / "controls" / "plan_first.json", pj.read_text())
            atomic_write_json(pj, {**plan, "jobs": all_jobs, "predictor": pred, "run_id": run_info.run_id, "refreshed_utc": utc_now_iso(),
                                   "preregistration": "reports/control_benchmark_preregistration.md"})
        rid = run_info.run_id if run_info else "(would be created)"
        report["runs"][pred] = rid
        existing = campaign.list_tasks(run_info) if run_info else {}
        by_key = {t.spec.get("params", {}).get("job_key"): t for t in existing.values()}
        # stable slot numbers: index in the full job list, so ids never depend on --only
        slot = {j["job_key"]: i for i, j in enumerate(all_jobs)}
        for job in jobs:
            if job.get("superseded"):
                t0 = by_key.get(job["job_key"])
                if t0 is not None and not dry_run and not (t0.dir / SUPERSEDED_MARKER).exists():
                    atomic_write_json(t0.dir / SUPERSEDED_MARKER, {"superseded_utc": utc_now_iso(), "reason": job["superseded"], "replaced_by": job["job_key"] + "|" + REPAIRS[job["receptor_model_id"]]["id"]})
                report["tasks"].append({"predictor": pred, "job_key": job["job_key"], "state": "superseded"})
                continue
            setup = ReceptorSetup(**plan["receptor_setups"][job["receptor_model_id"]])
            tr = _task_recipe(base, job, setup)
            t = by_key.get(job["job_key"])
            entry: dict[str, Any] = {"predictor": pred, "job_key": job["job_key"], "n_binders": len(job["binders"])}
            if t is None and not dry_run:
                t = campaign.create_task(tr, run_info, slot[job["job_key"]], now=now, seed=job["seeds"][0])
                tdir = t.dir
                atomic_write_text(tdir / "binders.tsv", _binders_tsv(job))
                atomic_write_json(tdir / "job.json", {**job, "receptor_setup": dataclasses.asdict(setup)})
            if t is None:
                entry.update({"task_id": f"ctrl_{pred}_s{job['seeds'][0]}_{slot[job['job_key']]}", "state": "would_create"})
                report["tasks"].append(entry)
                continue
            entry.update({"task_id": t.task_id, "task_dir": str(t.dir)})
            if campaign.done_valid(t.dir, t.spec["signature"]):
                entry["state"] = "done"
                report["tasks"].append(entry)
                continue
            res, why = choose_placement(EXPERIMENT["boltz2" if pred == "boltz2" else "af2"], cfg, placement)
            entry["placement"] = why
            try:
                sr = slurm.submit(res, tasks=[{"task_id": t.task_id, "task_dir": str(t.dir), "run_id": run_info.run_id, "recipe_id": base.recipe_id, "stage": STAGE,
                                               "family": None, "backend": pred, "role": "evaluation", "attempt": 1}], dry_run=dry_run, now=now, cfg=cfg)
                entry.update({"state": "dry_run" if dry_run else ("submitted" if sr.job_id else "skipped"), "job_id": sr.job_id, "skipped": sr.skipped})
            except slurm.SubmitError as ex:
                entry.update({"state": "submit_error", "error": str(ex)[:400]})
            report["tasks"].append(entry)
    return report


# ---------------------------------------------------------------------------------------------------------------- finalize (collect + report as a CPU job)


FINALIZE_COMMAND = ("export PYTHONNOUSERSITE=1\nPY={py}\n\"$PY\" -m glp1r_design.cli controls collect && \"$PY\" -m glp1r_design.cli controls report && "
                    "echo '{{\"ok\": true}}' > finalize_ok.json\n")


def finalize(*, dry_run: bool = False, wait_for_jobs: bool = True, now: float | None = None) -> dict:
    """Submit ONE CPU task that runs `controls collect` + `controls report`, after all open benchmark jobs finished (dependency afterany, so a failed GPU task
    still lets the report run and show the failure). Resumable: a new task id per call; results are rebuilt idempotently from the task directories."""
    now = time.time() if now is None else now
    cfg = slurm.load_config()
    table = slurm.load_table()
    runs = _runs()
    open_ids: list[str] = []
    task_ids = set()
    for run_info in runs.values():
        task_ids |= {t.task_id for t in campaign.list_tasks(run_info).values()}
    for tid in sorted(task_ids):
        for e in table.entries_for_task(tid):
            if not e.done:
                open_ids.append(str(e.job_id))
    dep = ("afterany:" + ":".join(sorted(set(open_ids)))) if (open_ids and wait_for_jobs) else None
    raw = {"recipe_id": "ctrl_finalize", "stage": STAGE, "role": "analysis", "backend": "analysis",
           "resources": {"job_class": "cpu_standard", "time": "02:00:00", "mem": "16G", "cpus": 4},
           "command": FINALIZE_COMMAND.format(py=_q(str(paths.ROOT / "envs/analysis/bin/python"))), "expected_outputs": ["finalize_ok.json"],
           "params": {"experiment_hash": experiment_hash()}, "scheduling": {"max_in_flight": 1, "active": False},
           "description": "collect + report of the control benchmark (CPU); never run by the controller"}
    r, errs, _ = campaign.validate_recipe(raw, source="<controls-finalize>")
    if r is None:
        raise ValueError("; ".join(errs))
    rhash = campaign.recipe_task_hash(r)
    run_info = _find_run(r.recipe_id, rhash)
    out: dict[str, Any] = {"dependency": dep, "n_open_jobs": len(set(open_ids)), "dry_run": dry_run}
    if dry_run:
        return out
    if run_info is None:
        run_info = campaign.create_run(r, rhash, now)
    k = len(campaign.list_tasks(run_info))
    t = campaign.create_task(r, run_info, k, now=now, seed=k)
    res = slurm.resolve_resources("cpu_standard", overrides={"time": "02:00:00", "mem": "16G", "cpus": 4}, cfg=cfg)
    sr = slurm.submit(res, tasks=[{"task_id": t.task_id, "task_dir": str(t.dir), "run_id": run_info.run_id, "recipe_id": r.recipe_id, "stage": STAGE, "family": None,
                                   "backend": "analysis", "role": "analysis", "attempt": 1}], dependency=dep, now=now, cfg=cfg)
    out.update({"task_id": t.task_id, "job_id": sr.job_id, "skipped": sr.skipped})
    return out


# ---------------------------------------------------------------------------------------------------------------- status


def _runs() -> dict[str, campaign.RunInfo]:
    return {r.recipe_id: r for r in campaign.list_runs() if r.stage == STAGE and r.recipe_id in ("ctrl_boltz2", "ctrl_af2")}


def status() -> list[dict]:
    rows = []
    for rid, run_info in sorted(_runs().items()):
        for t in campaign.list_tasks(run_info).values():
            st = "done" if campaign.done_valid(t.dir, t.spec["signature"]) else ("failed" if (t.dir / "FAILED.json").exists() else "not_done")
            rows.append({"run_id": run_info.run_id, "task_id": t.task_id, "job_key": t.spec.get("params", {}).get("job_key"), "state": st})
    return rows


# ---------------------------------------------------------------------------------------------------------------- CLI


def _cmd_plan(a: argparse.Namespace) -> int:
    p = plan_jobs()
    if a.json:
        print(json.dumps(p, indent=1, default=str))
        return 0
    print(f"experiment {p['experiment_hash'][:12]}: {len(p['jobs'])} jobs")
    for j in p["jobs"]:
        print(f"  {j['job_key']:<48} binders={len(j['binders']):>2} seeds={len(j['seeds'])}")
    for k, v in p["missing_comparisons"].items():
        print(f"  missing comparisons ({k}): {', '.join(m['control_id'] for m in v)}")
    return 0


def _cmd_run(a: argparse.Namespace) -> int:
    rep = run(dry_run=a.dry_run, only=a.only or (), placement=a.placement)
    print(json.dumps(rep, indent=1, default=str))
    return 1 if any(t.get("state") == "submit_error" for t in rep["tasks"]) else 0


def _cmd_finalize(a: argparse.Namespace) -> int:
    print(json.dumps(finalize(dry_run=a.dry_run, wait_for_jobs=not a.now), indent=1, default=str))
    return 0


def _cmd_status(a: argparse.Namespace) -> int:
    for r in status():
        print("\t".join(str(r[k]) for k in ("run_id", "task_id", "state", "job_key")))
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("controls", help="evaluated control benchmark (plan | run | status | collect | report)")
    sp = p.add_subparsers(dest="controls_cmd", metavar="<sub>")
    q = sp.add_parser("plan", help="enumerate the preregistered jobs")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=_cmd_plan)
    q = sp.add_parser("run", help="create task dirs and submit (idempotent)")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--only", nargs="*", help="substring(s) of job keys")
    q.add_argument("--placement", choices=("earliest", "lab_first"), default="earliest")
    q.set_defaults(func=_cmd_run)
    q = sp.add_parser("finalize", help="submit a CPU job that runs collect + report after the benchmark jobs ended")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--now", action="store_true", help="do not wait for open benchmark jobs")
    q.set_defaults(func=_cmd_finalize)
    q = sp.add_parser("status", help="state of the benchmark tasks")
    q.set_defaults(func=_cmd_status)
    import importlib  # noqa: PLC0415

    try:                                           # collect/report live in controls_collect.py (kept separate so the plan/run layer stays small)
        importlib.import_module("glp1r_design.controls_collect").register_sub(sp)
    except ModuleNotFoundError as e:
        if e.name != "glp1r_design.controls_collect":
            raise
    p.set_defaults(func=lambda a: (p.print_help() or 1))

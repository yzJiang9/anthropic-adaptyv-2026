#!/usr/bin/env python
"""Boltz-2 complex prediction of receptor + binder WITHOUT binder coordinates (independent-of-design-pose evaluation route).

Run with the project analysis python (needs gemmi, numpy, PyYAML and the installed ``glp1r_design``); the heavy model runs in the
Boltz-2 venv through its ``boltz predict`` CLI (path from configs/backends.yaml), so this script itself needs no GPU libraries::

    envs/analysis/bin/python scripts/boltz2_predict.py \
        --receptor-cif data/processed/structures/<model_id>/receptor_only.cif --receptor-chain F --receptor-seq-from-cif \
        --receptor-label-range 33-441 --binder-seq <SEQ> --binder-name <cand_id> --out-dir runs/<run>/tasks/<task>/boltz2 \
        --seed 1 2 3 --diffusion-samples 5 --recycling-steps 3 --use-template [--model-id 6X18_active]

Design of the route (verified on this cluster, reports/backends.md section 5):

* receptor: ``msa: empty`` (offline, single sequence); binder: ``msa: empty``; no binder template, no pocket/contact constraint, no
  affinity head (these would be pose-assisted or meaningless for protein-protein);
* the receptor template is a RECEPTOR-ONLY copy of ``--receptor-cif`` (this script rewrites the file and keeps only the receptor
  polymer chain, so binder / ligand / G-protein coordinates can never reach the predictor), with ``template_id`` written explicitly
  (the label_asym_id of the chain inside that file) -- Boltz-2 otherwise matches chains by sequence and can permute chains;
* ``--template-force`` (default on, threshold 2 A) activates Boltz-2's template-reference potential that keeps the predicted receptor within
  the threshold of the template; ``--no-template`` removes the template entirely (template_mode 'none');
* ``--seed S1 S2 ...`` runs one ``boltz predict`` per seed in its own directory ``<out-dir>/seed_<S>/`` with its own manifest/DONE/FAILED record;
  ``--binder-tsv`` evaluates many binders (columns name, sequence) in ONE ``boltz predict`` call per seed (the model is loaded once);
* output per binder and seed: ``results/<name>.json`` with ipTM/pTM/pLDDT/PDE, per-chain pLDDT, interface PAE (both directions), ipSAE
  (BoltzGen-compatible, cutoff 15 A), contact-restricted PAE, receptor CA RMSD to the template, timing and peak GPU memory; fields that could not be
  produced are null and listed under ``missing``; a failed prediction is a recorded failure, never a zero.
Terminal chemistry is explicit: ``--terminal-scenario`` (mature | met_extended | tag_<name>), ``--binder-cterm amide`` / ``--binder-nterm acetyl``
(CCD NH2 / ACE; ``--cap-mode polymer|ligand``).  Whether Boltz-2 honours such a cap is measured, not assumed (reports/backends.md 5.4).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from glp1r_design import backends, common  # noqa: E402

EXIT_USAGE = 2
EXIT_PREDICTION_FAILED = 3


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class GpuSampler(threading.Thread):
    """Polls nvidia-smi once per second for memory.used of the visible GPU; keeps the peak (MiB)."""

    def __init__(self, interval: float = 1.0) -> None:
        super().__init__(daemon=True)
        # No `-i <CUDA_VISIBLE_DEVICES token>`: CUDA ordinals are NOT nvidia-smi indices when a faulty GPU is among the allocated ones
        # (job 13243369: CUDA ordinal 0 was nvidia-smi index 1, and `-i 0` returned nothing). Inside the job's cgroup nvidia-smi lists only
        # the allocated GPUs; the maximum over the parseable lines is the peak of the busiest one (an unused extra GPU sits near 0 MiB).
        self.cmd = ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"]
        self.interval = interval
        self.peak = None
        self.gpu_name = None
        self.total = None
        self.samples = 0
        self._stop_evt = threading.Event()

    def run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                lines = subprocess.run(self.cmd, capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
                best = None
                for ln in lines:
                    parts = [x.strip() for x in ln.split(",")]
                    if len(parts) == 3 and parts[1].replace(".", "", 1).isdigit() and parts[2].replace(".", "", 1).isdigit():
                        if best is None or float(parts[1]) > best[1]:
                            best = (parts[0], float(parts[1]), float(parts[2]))
                if best is not None:
                    self.gpu_name, self.total = best[0], best[2]
                    self.peak = max(self.peak or 0.0, best[1])
                    self.samples += 1
            except Exception:  # noqa: BLE001 -- monitoring must never break the run
                pass
            self._stop_evt.wait(self.interval)

    def stop(self) -> dict:
        self._stop_evt.set()
        self.join(timeout=5)
        return {"gpu_name": self.gpu_name, "gpu_total_mib": self.total, "gpu_peak_used_mib": self.peak, "gpu_samples": self.samples,
                "note": "max over the GPUs nvidia-smi lists inside the job of memory.used of the whole GPU (includes the CUDA context); null when nvidia-smi gave nothing parseable"}


def receptor_only_template(src_cif: Path, label_chain: str, dest: Path) -> dict:
    """Write a CIF holding ONLY the receptor polymer chain (label_asym_id) of src_cif; returns provenance incl. hashes."""
    import gemmi

    st = gemmi.read_structure(str(src_cif))
    st.setup_entities()
    keep_auth = None
    for ch in st[0]:
        if any(r.subchain == label_chain for r in ch):
            keep_auth = ch.name
    if keep_auth is None:
        raise SystemExit(f"label_asym_id {label_chain!r} not found in {src_cif}")
    new = gemmi.Structure()
    new.name = st.name
    new.spacegroup_hm = st.spacegroup_hm
    new.cell = st.cell
    model = gemmi.Model("1")
    ch_new = gemmi.Chain(keep_auth)
    for ch in st[0]:
        if ch.name != keep_auth:
            continue
        for r in ch:
            if r.subchain == label_chain:
                ch_new.add_residue(r)
    model.add_chain(ch_new)
    new.add_model(model)
    for e in st.entities:
        if label_chain in list(e.subchains):
            new.entities.append(e)
    new.setup_entities()
    dest.parent.mkdir(parents=True, exist_ok=True)
    doc = new.make_mmcif_document()
    common.atomic_write_text(dest, doc.as_string())
    chk = backends.read_polymer_chain(dest, label_chain)
    src = backends.read_polymer_chain(src_cif, label_chain)
    if chk.seqres != src.seqres or [bool(x) for x in chk.resolved] != [bool(x) for x in src.resolved]:
        raise SystemExit("receptor-only template rewrite changed the sequence or the set of resolved residues; refusing to continue")
    return {"source_cif": str(src_cif), "source_sha256": common.sha256_file(src_cif), "template_cif": str(dest), "template_sha256": common.sha256_file(dest),
            "label_asym_id": label_chain, "auth_asym_id": src.auth_asym_id, "n_seqres": len(src), "n_resolved": int(sum(src.resolved))}


def parse_range(s: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)-(\d+)", s.strip())
    if not m or int(m.group(1)) < 1 or int(m.group(2)) < int(m.group(1)):
        raise SystemExit(f"--receptor-label-range must look like 33-441 (1-based, inclusive); got {s!r}")
    return int(m.group(1)), int(m.group(2))


def read_binders(a: argparse.Namespace) -> list[tuple[str, str]]:
    if a.binder_tsv:
        rows = []
        with open(a.binder_tsv, newline="") as fh:
            rd = csv.DictReader(fh, delimiter="\t")
            if not rd.fieldnames or "name" not in rd.fieldnames or "sequence" not in rd.fieldnames:
                raise SystemExit("--binder-tsv needs tab-separated columns 'name' and 'sequence'")
            for r in rd:
                rows.append((backends.safe_record_name(r["name"]), r["sequence"].strip().upper()))
        if len({n for n, _ in rows}) != len(rows):
            raise SystemExit("duplicate names in --binder-tsv")
        return rows
    if not a.binder_seq or not a.binder_name:
        raise SystemExit("give --binder-seq and --binder-name (or --binder-tsv)")
    return [(backends.safe_record_name(a.binder_name), a.binder_seq.strip().upper())]


def apply_scenario(seq: str, scenario: str) -> str:
    if scenario == "mature" or scenario.startswith("tag_"):
        return seq
    if scenario == "met_extended":
        return "M" + seq
    raise SystemExit(f"unknown --terminal-scenario {scenario!r} (mature | met_extended | tag_<name>)")


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    return run(a)


def build_parser() -> argparse.ArgumentParser:
    # allow_abbrev=False: argparse prefix matching once turned a documented '--no-template' into '--no-template-force' (GPU test g2,
    # job 13240289, t3 == t4); abbreviations of options are therefore refused.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--receptor-cif", required=True)
    ap.add_argument("--receptor-chain", required=True, help="label_asym_id of the receptor chain inside --receptor-cif (not the author chain)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--receptor-seq-from-cif", action="store_true", help="use the SEQRES of the chain (optionally cut with --receptor-label-range)")
    g.add_argument("--receptor-seq", help="explicit receptor sequence (the template is aligned to it by Boltz-2)")
    ap.add_argument("--receptor-label-range", default=None, help="START-END label_seq_id range of the SEQRES used as query (e.g. 33-441 for UniProt 24-432 of 6X18)")
    ap.add_argument("--receptor-id", default="A")
    ap.add_argument("--binder-seq")
    ap.add_argument("--binder-name")
    ap.add_argument("--binder-tsv")
    ap.add_argument("--binder-id", default="B")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, nargs="+", default=[1])
    ap.add_argument("--diffusion-samples", type=int, default=1)
    ap.add_argument("--recycling-steps", type=int, default=3)
    ap.add_argument("--sampling-steps", type=int, default=200)
    ap.add_argument("--max-parallel-samples", type=int, default=None)
    ap.add_argument("--use-template", dest="use_template", action="store_true", default=True, help="receptor-only template (default)")
    ap.add_argument("--no-template", dest="use_template", action="store_false", help="no template at all (template_mode 'none')")
    ap.add_argument("--template-force", dest="template_force", action="store_true", default=True, help="force the template with --template-threshold (default)")
    ap.add_argument("--no-template-force", dest="template_force", action="store_false", help="template given but not forced (soft)")
    ap.add_argument("--template-threshold", type=float, default=2.0)
    ap.add_argument("--terminal-scenario", default="mature")
    ap.add_argument("--binder-cterm", choices=["free", "amide"], default="free")
    ap.add_argument("--binder-nterm", choices=["free", "acetyl"], default="free")
    ap.add_argument("--cap-mode", choices=["polymer", "ligand"], default="polymer")
    ap.add_argument("--use-potentials", action="store_true", help="Boltz-2 steering potentials (physical guidance + FK steering); recorded")
    ap.add_argument("--kernels", action="store_true", help="enable cuEquivariance kernels (the shared Boltz-2 venv has none: default is --no_kernels)")
    ap.add_argument("--accelerator", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--model-id", default=None, help="receptor model id (data contract) used to compose prediction_id; null if omitted")
    ap.add_argument("--dry-run", action="store_true", help="write inputs and print the command, run nothing")
    ap.add_argument("--force", action="store_true", help="re-run even if a valid DONE.json exists")
    return ap


def run(a: argparse.Namespace) -> int:
    cfg = backends.load_backends()
    b2 = cfg["backends"]["boltz2"]
    out_root = Path(a.out_dir).resolve()
    cif = Path(a.receptor_cif).resolve()
    if not cif.exists():
        print(f"receptor CIF not found: {cif}", file=sys.stderr)
        return EXIT_USAGE
    chain = backends.read_polymer_chain(cif, a.receptor_chain)

    # ---- receptor query sequence
    label_offset = 0
    if a.receptor_seq_from_cif:
        if a.receptor_label_range:
            s0, s1 = parse_range(a.receptor_label_range)
            if s1 > len(chain):
                raise SystemExit(f"range end {s1} exceeds SEQRES length {len(chain)}")
            rec_seq = chain.seqres[s0 - 1:s1]
            label_offset = s0 - 1
        else:
            rec_seq = chain.seqres
        if "X" in rec_seq:
            raise SystemExit("receptor SEQRES contains non-canonical residues ('X'); choose --receptor-label-range around them or pass --receptor-seq")
    else:
        rec_seq = a.receptor_seq.strip().upper()
    binders = [(n, apply_scenario(s, a.terminal_scenario)) for n, s in read_binders(a)]
    template_mode = "receptor_template_only" if a.use_template else "none"

    # ---- receptor-only template
    out_root.mkdir(parents=True, exist_ok=True)
    tpl_prov = None
    tpl_path = out_root / "inputs" / "receptor_template.cif"
    if a.use_template:
        tpl_prov = receptor_only_template(cif, a.receptor_chain, tpl_path)

    exit_code = 0
    all_summ = []
    for seed in a.seed:
        sdir = out_root / f"seed_{seed}"
        in_dir = sdir / "inputs"
        in_dir.mkdir(parents=True, exist_ok=True)
        layouts = {}
        for name, seq in binders:
            template = backends.TemplateSpec(str(tpl_path), a.receptor_id, a.receptor_chain, a.template_force, a.template_threshold) if a.use_template else None
            doc, layout = backends.boltz2_input(receptor_sequence=rec_seq, binder_sequence=seq, receptor_id=a.receptor_id, binder_id=a.binder_id, template=template,
                                                binder_cterm=a.binder_cterm, binder_nterm=a.binder_nterm, cap_mode=a.cap_mode)
            backends.write_boltz2_input(doc, in_dir / f"{name}.yaml")
            layouts[name] = layout
        boltz_out = sdir / "boltz"
        cmd = backends.boltz2_command(in_dir, boltz_out, seed=seed, diffusion_samples=a.diffusion_samples, recycling_steps=a.recycling_steps,
                                      sampling_steps=a.sampling_steps, max_parallel_samples=a.max_parallel_samples, accelerator=a.accelerator,
                                      use_potentials=a.use_potentials, no_kernels=not a.kernels, cfg=cfg)
        params = {"seed": seed, "diffusion_samples": a.diffusion_samples, "recycling_steps": a.recycling_steps, "sampling_steps": a.sampling_steps,
                  "use_template": a.use_template, "template_force": a.template_force if a.use_template else None, "template_threshold": a.template_threshold if a.use_template else None,
                  "terminal_scenario": a.terminal_scenario, "binder_cterm": a.binder_cterm, "binder_nterm": a.binder_nterm, "cap_mode": a.cap_mode,
                  "use_potentials": a.use_potentials, "kernels": a.kernels, "receptor_label_range": a.receptor_label_range, "receptor_sequence_sha256": common.sha256_text(rec_seq),
                  "binders": {n: common.sha256_text(s) for n, s in binders}, "model_id": a.model_id}
        params["boltz2_ckpt_sha256"] = b2["checkpoints"]["boltz2_conf"]["sha256"]   # pinned hash from the config (hashing the 2.3 GB file on every call is wasteful)
        inputs = {"receptor_cif": cif}
        sig = common.input_signature(inputs, params)
        if a.dry_run:
            print("DRY_RUN", " ".join(cmd))
            continue
        if not a.force and common.is_done(sdir, sig):
            print(f"[boltz2_predict] seed {seed}: DONE record with matching signature found; skipping (use --force)")
            continue
        for stale in ("DONE.json", "FAILED.json"):
            (sdir / stale).unlink(missing_ok=True)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1", WANDB_MODE="disabled")
        env.pop("HF_TOKEN", None)
        t0 = time.time()
        started = utc()
        sampler = GpuSampler()
        sampler.start()
        with open(sdir / "boltz.log", "w") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(sdir))
        wall = time.time() - t0
        gpu = sampler.stop()
        finished = utc()
        rc = proc.returncode
        common.write_manifest(sdir, task_id=f"boltz2_predict_seed{seed}", command=cmd, inputs=inputs, params=params, exit_code=rc, started=started, finished=finished,
                              extra={"template": tpl_prov, "gpu": gpu, "wall_seconds": wall, "n_binders": len(binders), "boltz2_version": b2["version"]})
        n_ok = 0
        results_dir = sdir / "results"
        results_dir.mkdir(exist_ok=True)
        for name, seq in binders:
            pred_dir = boltz_out / f"boltz_results_{in_dir.name}" / "predictions" / name
            rec = {"status": "failed", "reason": f"boltz predict exit code {rc}"}
            if rc == 0:
                rec = backends.parse_boltz2_prediction(pred_dir, name, layouts[name])
                if rec["status"] == "ok":
                    for m in rec["models"]:
                        m["receptor_ca_rmsd_to_template"] = None          # explicit null: no template given (not applicable) or no structure file
                        if a.use_template and m["files"].get("structure"):
                            m["receptor_ca_rmsd_to_template"] = backends.template_rmsd(m["files"]["structure"], a.receptor_id, chain, label_offset=label_offset)
            pid = f"{name}__boltz2__{a.model_id}__{a.terminal_scenario}__{template_mode}__s{seed}" if a.model_id else None
            rec.update({
                "prediction_id": pid, "cand_id_or_name": name, "predictor": "boltz2", "predictor_version": b2["version"], "seed": seed,
                "receptor_model_id": a.model_id, "terminal_scenario": a.terminal_scenario, "template_mode": template_mode,
                "chemistry": {"cterm": a.binder_cterm, "nterm": a.binder_nterm, "cap_mode": a.cap_mode if (a.binder_cterm != "free" or a.binder_nterm != "free") else None},
                "binder_sequence_modelled": seq, "binder_length": len(seq), "receptor_sequence_length": len(rec_seq), "receptor_label_range": a.receptor_label_range,
                "template": ({"mode": "receptor_chain_only", "force": a.template_force, "threshold_A": a.template_threshold if a.template_force else None, **(tpl_prov or {})} if a.use_template else None),
                "settings": {k: params[k] for k in ("diffusion_samples", "recycling_steps", "sampling_steps", "use_potentials", "kernels")},
                "resources": {"wall_seconds_whole_call": round(wall, 1), "wall_seconds_per_binder_mean": round(wall / max(len(binders), 1), 1), "n_binders_in_call": len(binders), **gpu},
                "provenance": {"started_utc": started, "finished_utc": finished, "host": common.host_info(), "command": cmd},
                "interpretation": "computational prediction without binder coordinates; confidence scores are not affinities and not evidence of activation",
            })
            common.atomic_write_json(results_dir / f"{name}.json", rec)
            n_ok += int(rec.get("status") == "ok")
        if rc == 0 and n_ok == len(binders):
            common.mark_done(sdir, sig, 0, note=f"{n_ok} binders")
        else:
            reason = f"boltz exit {rc}; {n_ok}/{len(binders)} binders parsed; log tail: " + (sdir / "boltz.log").read_text()[-600:].replace("\n", " | ")
            common.mark_failed(sdir, sig, rc if rc != 0 else EXIT_PREDICTION_FAILED, reason)
            exit_code = rc if rc != 0 else EXIT_PREDICTION_FAILED
        all_summ.append({"seed": seed, "exit_code": rc, "n_ok": n_ok, "n_binders": len(binders), "wall_seconds": round(wall, 1), **gpu})
        print(f"[boltz2_predict] seed {seed}: rc={rc} ok={n_ok}/{len(binders)} wall={wall:.0f}s peak_gpu_mib={gpu['gpu_peak_used_mib']}")
    if not a.dry_run:
        common.atomic_write_json(out_root / "summary.json", {"seeds": all_summ, "finished_utc": utc()})
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

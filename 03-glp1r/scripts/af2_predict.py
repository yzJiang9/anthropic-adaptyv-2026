#!/usr/bin/env python
"""AF2-multimer (v3 parameters) re-prediction of receptor + binder, with the receptor as TEMPLATE for the target chain only
(no binder template, no initial guess, no MSA): the independent-predictor route for finalists.

Three stages, because JAX lives in the BindCraft2 venv (no gemmi) and gemmi/pandas in the analysis venv (no JAX):

    prepare  (analysis python, CPU)  receptor CIF + label chain -> <out>/receptor_template.npz   (atom37 arrays, resolved flags, provenance)
    predict  (BindCraft2 python, GPU) template npz + binder sequences -> <out>/raw/<name>__<model>__s<seed>.npz (+ .cif)
    metrics  (analysis python, CPU)  raw npz -> <out>/results/<name>__<model>__s<seed>.json (explicit nulls, ipSAE, interface PAE)

`run` chains the three with the right interpreters::

    envs/analysis/bin/python scripts/af2_predict.py run --receptor-cif .../receptor_only.cif --receptor-chain F --receptor-label-range 33-441 \
        --binder-seq <SEQ> --binder-name <cand_id> --out-dir runs/<run>/tasks/<task>/af2 --models model_1_multimer_v3 model_2_multimer_v3 \
        --recycles 3 --seed 0 [--no-template] [--model-id 6X18_active]

Honest scope (reports/backends.md section 6):
* the BindCraft2 copy of the AlphaFold2 code is used with the cluster-shared AF2 parameters (offline, CC BY 4.0 weights, Apache-2.0 code);
  no PyRosetta, no relaxation;
* MSA = the single query sequence for every chain; the receptor template is the supplied receptor coordinates (pair features between chains are
  masked by the template featurisation, ``mask_template_interchain=True``) -- the binder pose is predicted from sequence only;
* dropout is OFF by default, so predictions are deterministic and ``--seed`` changes nothing unless ``--dropout`` is given (documented, not hidden);
* ipTM is binder vs receptor ('interface_asym_id' groups), pae is the DIRECTIONAL expected PAE (A), plddt is 0-1;
* peak GPU memory comes from JAX ``memory_stats`` (XLA_PYTHON_CLIENT_PREALLOCATE=false, so it reflects the model, not a pre-allocated pool).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANON = "ACDEFGHIKLMNPQRSTVWY"
ATOM37 = ['N', 'CA', 'C', 'CB', 'O', 'CG', 'CG1', 'CG2', 'OG', 'OG1', 'SG', 'CD', 'CD1', 'CD2', 'ND1', 'ND2', 'OD1', 'OD2', 'SD', 'CE', 'CE1', 'CE2', 'CE3',
          'NE', 'NE1', 'NE2', 'OE1', 'OE2', 'CH2', 'NH1', 'NH2', 'OH', 'CZ', 'CZ2', 'CZ3', 'NZ', 'OXT']   # AlphaFold atom37 order (= bindcraft.protein.ATOM_NAMES)
DEFAULT_MODELS = ("model_1_multimer_v3", "model_2_multimer_v3")


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def read_binders(a) -> list[tuple[str, str]]:
    if a.binder_tsv:
        with open(a.binder_tsv, newline="") as fh:
            rows = [(r["name"].strip(), r["sequence"].strip().upper()) for r in csv.DictReader(fh, delimiter="\t")]
    elif a.binder_seq and a.binder_name:
        rows = [(a.binder_name.strip(), a.binder_seq.strip().upper())]
    else:
        raise SystemExit("give --binder-seq and --binder-name, or --binder-tsv (columns name, sequence)")
    for n, s in rows:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}", n):
            raise SystemExit(f"bad binder name {n!r}")
        bad = sorted(set(s) - set(CANON))
        if not s or bad:
            raise SystemExit(f"binder {n}: empty or non-canonical characters {bad}")
    if len({n for n, _ in rows}) != len(rows):
        raise SystemExit("duplicate binder names")
    return rows


# ------------------------------------------------------------------------------------------------------------- stage: prepare
def stage_prepare(a) -> int:
    import numpy as np
    import gemmi

    sys.path.insert(0, str(ROOT / "src"))
    from glp1r_design import backends  # noqa: PLC0415

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ch = backends.read_polymer_chain(a.receptor_cif, a.receptor_chain, with_atoms=True)
    s0, s1 = 1, len(ch)
    if a.receptor_label_range:
        m = re.fullmatch(r"(\d+)-(\d+)", a.receptor_label_range)
        if not m:
            raise SystemExit("--receptor-label-range must look like 33-441")
        s0, s1 = int(m.group(1)), int(m.group(2))
        if not (1 <= s0 <= s1 <= len(ch)):
            raise SystemExit(f"range {s0}-{s1} outside SEQRES length {len(ch)}")
    ids = list(range(s0, s1 + 1))
    seq = ch.seqres[s0 - 1:s1]
    if "X" in seq:
        raise SystemExit("receptor range contains non-canonical residues ('X'); AF2 route supports the 20 canonical residues only")
    # atom37 arrays; MSE-like modified residues were mapped to 'X' above and are refused (documented)
    atoms = np.zeros((len(ids), 37, 3), dtype=np.float32)
    mask = np.zeros((len(ids), 37), dtype=bool)
    for k, lid in enumerate(ids):
        for name, xyz in ch.atoms.get(lid, {}).items():
            if name in ATOM37:
                j = ATOM37.index(name)
                atoms[k, j] = xyz
                mask[k, j] = True
    # a residue is usable as template only if N, CA, C are present
    bb = mask[:, 0] & mask[:, 1] & mask[:, 2]
    atoms[~bb] = 0.0
    mask[~bb] = False
    prov = {"source_cif": str(Path(a.receptor_cif).resolve()), "source_sha256": sha256_file(a.receptor_cif), "label_asym_id": a.receptor_chain, "auth_asym_id": ch.auth_asym_id,
            "label_range": [s0, s1], "n_residues": len(ids), "n_template_residues": int(bb.sum()), "n_unresolved_in_range": int((~bb).sum()), "prepared_utc": utc()}
    np.savez_compressed(out / "receptor_template.npz", sequence=np.array(seq), label_seq_id=np.array(ids, dtype=np.int32), atoms37=atoms, mask37=mask, has_backbone=bb,
                        provenance=np.array(json.dumps(prov)))
    write_json(out / "receptor_template.provenance.json", prov)
    print(f"[af2_predict] prepare: chain {a.receptor_chain} label {s0}-{s1}: {len(ids)} residues, {int(bb.sum())} with backbone coordinates")
    return 0


# ------------------------------------------------------------------------------------------------------------- stage: predict
def kabsch_rmsd(p, q):
    import numpy as np

    pc, qc = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p - pc).T @ (q - qc))
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    diff = (p - pc) @ r + qc - q
    return float(np.sqrt((diff ** 2).sum(1).mean()))


def stage_predict(a) -> int:
    # JAX memory/robustness settings BEFORE importing jax (documented in reports/backends.md section 6)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_gpu_enable_command_buffer" not in flags:      # CUDA-graph launch failures ('CUDA_ERROR_UNKNOWN') seen on A100 and RTX3090 nodes in an earlier project
        os.environ["XLA_FLAGS"] = (flags + " --xla_gpu_enable_command_buffer=").strip()
    os.environ.setdefault("BINDCRAFT_AF2_PARAMS", "/gpfs/gibbs/data/alphafold-2.3/params")
    import numpy as np
    import jax
    import jax.numpy as jnp
    from bindcraft import af2
    from bindcraft.protein import Protein, ResidueFlags, AMINO_ACIDS, write_structure

    out = Path(a.out_dir)
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tz = np.load(out / "receptor_template.npz", allow_pickle=False)
    rec_seq = str(tz["sequence"])
    label_ids = tz["label_seq_id"].astype(np.int32)
    atoms37, mask37, has_bb = tz["atoms37"].astype(np.float32), tz["mask37"], tz["has_backbone"]
    prov = json.loads(str(tz["provenance"]))
    binders = read_binders(a)
    backend = jax.default_backend()
    dev = jax.devices()[0]
    print(f"AF2_START utc={utc()} backend={backend} device={dev} models={a.models} recycles={a.recycles} seeds={a.seed} binders={len(binders)} template={not a.no_template}", flush=True)
    if backend != "gpu" and not a.allow_cpu:
        print("JAX backend is not gpu (use --allow-cpu for plumbing tests only)", file=sys.stderr)
        return 4

    # centre the template (float16 storage in BindCraft2 Protein arrays: keep coordinates small); shift is added back on output
    shift = np.zeros(3, dtype=np.float32)
    if has_bb.any():
        shift = atoms37[has_bb, 1].mean(0).astype(np.float32)
        atoms37 = np.where(mask37[..., None], atoms37 - shift, 0.0).astype(np.float32)
    SEQ, TPL = int(ResidueFlags.SEQUENCE), int(ResidueFlags.TEMPLATE)

    def onehot(seq: str):
        return jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(x) for x in seq]), 20, dtype=jnp.float16)

    class DirPAEModel(af2.AlphaFoldDesignModel):
        """BindCraft2's predictor plus the DIRECTIONAL expected-PAE matrix (BindCraft2's own 'pae' is symmetrised, which would erase the direction
        needed for ipSAE). Same call sequence as the base class (bindcraft/af2.py)."""

        def _compiled_complex_prediction(self, model, padded_length):
            model_family = self.model_families[model]
            subbatch_size = af2.resolve_subbatch_size(padded_length, self.subbatch_size)
            cache_key = ("dirpae", model_family, padded_length, subbatch_size, self.num_recycle, bool(self.dropout))
            fn = self.prediction_compile_cache.get(cache_key)
            if fn is None:
                runner = self._alphafold_runner(model_family, subbatch_size)

                def predict_complex_arrays(model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout,
                                           softmax_weight, one_hot_weight, temperature, logit_scale):
                    seq_feat, seq_profile = af2.prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, self.amino_acid_bias)
                    inputs = af2.alphafold_input_features(seq_feat, seq_profile, atoms, atom_mask, residue_index, asym_id, seq_mask, flags, dropout, self.cyclic_offset_mode,
                                                          entity_id, self.target_flexibility, self.bigbang_initialization)
                    outputs = af2.recycled_alphafold_outputs(runner, model_parameters, key, inputs, self.num_recycle)
                    pos = outputs["structure_module"]["final_atom_positions"].astype(jnp.float16)
                    msk = outputs["structure_module"]["final_atom_mask"].astype(bool)
                    metrics = af2.alphafold_prediction_metrics(outputs, seq_mask, interface_asym_id)
                    head = outputs["predicted_aligned_error"]
                    probs = jax.nn.softmax(head["logits"], axis=-1)
                    w = head["breaks"][1] - head["breaks"][0]
                    centers = jnp.append(head["breaks"] + w / 2, head["breaks"][-1] + 1.5 * w)
                    metrics["pae_directional"] = (probs * centers).sum(-1)
                    return pos, msk, metrics

                fn = jax.jit(predict_complex_arrays)
                self.prediction_compile_cache.set(cache_key, fn)
            return fn

    results = []
    n_fail = 0
    for seed in a.seed:
        model = DirPAEModel(presets=tuple(a.models), data_dir=os.environ["BINDCRAFT_AF2_PARAMS"], key=jax.random.PRNGKey(seed), num_recycle=a.recycles,
                            dropout=bool(a.dropout), subbatch_size="auto", length_bucket_size=a.length_bucket, max_cache_size=8)
        for name, bseq in binders:
            for mname in a.models:
                tag = f"{name}__{mname}__s{seed}"
                npz = raw_dir / f"{tag}.npz"
                if npz.exists() and not a.force:
                    print(f"[af2_predict] skip existing {tag}", flush=True)
                    continue
                flags = np.where(has_bb, SEQ | (0 if a.no_template else TPL), SEQ).astype(np.uint8)
                receptor = Protein(sequence=onehot(rec_seq), atoms=jnp.asarray(atoms37, dtype=jnp.float16), atom_mask=jnp.asarray(mask37 if not a.no_template else np.zeros_like(mask37)),
                                   flags=jnp.asarray(flags), residue_index=jnp.asarray(label_ids, dtype=jnp.int32))
                binder = Protein(sequence=onehot(bseq), atoms=jnp.zeros((len(bseq), 37, 3), jnp.float16), atom_mask=jnp.zeros((len(bseq), 37), bool),
                                 flags=jnp.full((len(bseq),), SEQ, dtype=jnp.uint8), residue_index=jnp.arange(1, len(bseq) + 1, dtype=jnp.int32))
                states = {"complex": {"target": receptor, "binder": binder}}
                rec_ = {"tag": tag, "binder_name": name, "model": mname, "seed": seed, "binder_length": len(bseq), "receptor_length": len(rec_seq)}
                try:
                    t0 = time.time()
                    pred = model.predict(states, model=mname)["complex"]
                    for v in pred.metrics.values():
                        if hasattr(v, "block_until_ready"):
                            v.block_until_ready()
                    first_s = time.time() - t0
                    repeat_s = None
                    if a.time_repeat and a.time_repeat > 1:
                        ts = []
                        for _ in range(a.time_repeat - 1):
                            t1 = time.time()
                            p2 = model.predict(states, model=mname)["complex"]
                            for v in p2.metrics.values():
                                if hasattr(v, "block_until_ready"):
                                    v.block_until_ready()
                            ts.append(time.time() - t1)
                        repeat_s = float(np.mean(ts))
                    cplx = pred.protein_complex
                    names = ["target", "binder"]                       # output order: receptor first
                    m = pred.metrics
                    # metrics arrays follow sorted(chain names) = binder, target -> reorder to receptor-first
                    nb, nr = len(bseq), len(rec_seq)
                    def reorder(x, two_d=False):
                        x = np.asarray(x)
                        if two_d:
                            idx = np.r_[np.arange(nb, nb + nr), np.arange(nb)]
                            return x[np.ix_(idx, idx)]
                        return np.r_[x[nb:nb + nr], x[:nb]]
                    plddt = reorder(np.asarray(m["plddt"], dtype=np.float32))
                    pae = reorder(np.asarray(m["pae_directional"], dtype=np.float32), two_d=True)
                    frame_shift = np.zeros(3, dtype=np.float32) if a.no_template else shift      # without a template the output frame is arbitrary (no alignment target)
                    coords = np.concatenate([np.asarray(cplx[n].atoms, dtype=np.float32) for n in names]) + frame_shift
                    amask = np.concatenate([np.asarray(cplx[n].atom_mask) for n in names])
                    chain_id = np.array(["A"] * nr + ["B"] * nb)
                    resnum = np.concatenate([label_ids, np.arange(1, nb + 1)]).astype(np.int32)
                    seq_all = "".join(AMINO_ACIDS[i] for i in np.concatenate([np.asarray(cplx[n].sequence).argmax(-1) for n in names]))
                    mem = {}
                    try:
                        ms = jax.devices()[0].memory_stats() or {}
                        mem = {"peak_bytes_in_use": int(ms.get("peak_bytes_in_use", 0)), "bytes_limit": int(ms.get("bytes_limit", 0))}
                    except Exception:  # noqa: BLE001
                        pass
                    rmsd_t = None
                    tmpl_ok = (not a.no_template) and bool(has_bb.any())
                    if tmpl_ok:
                        rec_ca = coords[:nr, 1]
                        sel = has_bb & amask[:nr, 1]
                        if sel.sum() >= 3:
                            rmsd_t = kabsch_rmsd(rec_ca[sel], (atoms37[:, 1] + frame_shift)[sel])
                    cif_path = raw_dir / f"{tag}.cif"
                    try:
                        shifted = {k: v.replace(atoms=jnp.asarray(np.asarray(v.atoms, dtype=np.float32) + frame_shift, dtype=jnp.float32)) for k, v in cplx.items()}
                        order_plddt = np.concatenate([plddt[nr:], plddt[:nr]])        # write_structure expects sorted chain-name order: binder, target
                        write_structure(shifted, str(cif_path), plddt=jnp.asarray(order_plddt))
                    except Exception as e:  # noqa: BLE001
                        rec_["cif_error"] = f"{type(e).__name__}: {e}"
                    tmp = raw_dir / f".{tag}.{os.getpid()}.tmp.npz"
                    np.savez_compressed(tmp, coords=coords, atom_mask=amask, plddt=plddt, pae=pae.astype(np.float16), ptm=float(m["ptm"]), iptm=float(m["iptm"]), chain_id=chain_id,
                                        resnum=resnum, sequence_all=seq_all, binder_name=name, binder_sequence=bseq, model=mname, recycles=a.recycles, seed=seed,
                                        dropout=bool(a.dropout), template_mode="none" if a.no_template else "receptor_template_only", seconds=first_s,
                                        seconds_steady=(repeat_s if repeat_s is not None else np.nan), receptor_ca_rmsd_to_template=(rmsd_t if rmsd_t is not None else np.nan),
                                        n_residues=len(chain_id), padded_residues=int(-(-len(chain_id) // a.length_bucket) * a.length_bucket), shift=frame_shift, **mem)
                    os.replace(tmp, npz)
                    rec_.update({"status": "ok", "seconds_first_call_incl_compile": round(first_s, 1), "seconds_steady": None if repeat_s is None else round(repeat_s, 1),
                                 "iptm": float(m["iptm"]), "ptm": float(m["ptm"]), **mem, "npz": str(npz)})
                    print(f"[af2_predict] {tag}: residues={len(chain_id)} first_call={first_s:.1f}s steady={repeat_s} iptm={float(m['iptm']):.3f} ptm={float(m['ptm']):.3f} peak_bytes={mem.get('peak_bytes_in_use')}", flush=True)
                except Exception as e:  # noqa: BLE001 -- a failed prediction is recorded as a failure
                    n_fail += 1
                    rec_.update({"status": "failed", "error": f"{type(e).__name__}: {str(e)[:500]}"})
                    print(f"[af2_predict] FAILED {tag}: {rec_['error']}", flush=True)
                results.append(rec_)
    write_json(out / "predict_summary.json", {"finished_utc": utc(), "device": str(dev), "backend": backend, "jax": jax.__version__, "template_provenance": prov, "results": results})
    return 5 if n_fail else 0


# ------------------------------------------------------------------------------------------------------------- stage: metrics
def stage_metrics(a) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from glp1r_design import backends, common  # noqa: PLC0415

    out = Path(a.out_dir)
    res_dir = out / "results"
    res_dir.mkdir(exist_ok=True)
    n = 0
    for f in sorted(glob.glob(str(out / "raw" / "*.npz"))):
        if Path(f).name.startswith("."):
            continue
        rec = backends.parse_af2_raw(f)
        rec.update({"predictor_version": "BindCraft2 1.0.1 AF2 code + AF2 multimer v3 parameters", "raw_npz_sha256": common.sha256_file(f),
                    "interpretation": "computational prediction; template = receptor chain only; no MSA; not affinity, not evidence of activation"})
        if a.model_id:
            tag = Path(f).stem
            name = tag.split("__")[0]
            rec["prediction_id"] = f"{name}__af2_multimer_v3__{a.model_id}__{a.terminal_scenario}__{rec.get('template_mode', 'receptor_template_only')}__s{rec.get('seed')}"
        common.atomic_write_json(res_dir / f"{Path(f).stem}.json", rec)
        n += 1
    print(f"[af2_predict] metrics: wrote {n} result files to {res_dir}")
    return 0 if n else 6


# ------------------------------------------------------------------------------------------------------------- orchestrator
def stage_run(a, argv_tail: list[str]) -> int:
    py_an = os.environ.get("GLP1R_PY") or str(ROOT / "envs" / "analysis" / "bin" / "python")
    bc2 = os.environ.get("BC2_VENV") or "/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/BindCraft2/.venv"
    py_bc2 = str(Path(bc2) / "bin" / "python")
    me = str(Path(__file__).resolve())
    common_args = [x for x in argv_tail]
    rc = subprocess.run([py_an, me, "prepare", *common_args]).returncode
    if rc != 0:
        return rc
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1")
    rc_pred = subprocess.run([py_bc2, me, "predict", *common_args], env=env).returncode
    rc_m = subprocess.run([py_an, me, "metrics", *common_args]).returncode
    return rc_pred or rc_m


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("stage", choices=["run", "prepare", "predict", "metrics"])
    ap.add_argument("--receptor-cif")
    ap.add_argument("--receptor-chain", help="label_asym_id of the receptor chain in the CIF")
    ap.add_argument("--receptor-label-range", default=None)
    ap.add_argument("--binder-seq")
    ap.add_argument("--binder-name")
    ap.add_argument("--binder-tsv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--no-template", action="store_true")
    ap.add_argument("--dropout", action="store_true", help="enable AF2 dropout (stochastic predictions; without it --seed has no effect)")
    ap.add_argument("--length-bucket", type=int, default=32)
    ap.add_argument("--time-repeat", type=int, default=1, help="repeat each prediction N times (>=2) to separate compile time from steady-state time")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--terminal-scenario", default="mature")
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = build_parser().parse_args(argv)
    if a.stage in ("run", "prepare") and not (a.receptor_cif and a.receptor_chain):
        print("--receptor-cif and --receptor-chain are required", file=sys.stderr)
        return 2
    if a.stage == "prepare":
        return stage_prepare(a)
    if a.stage == "predict":
        return stage_predict(a)
    if a.stage == "metrics":
        return stage_metrics(a)
    tail = [x for i, x in enumerate(argv) if not (i == 0 and x == "run")]
    return stage_run(a, tail)


if __name__ == "__main__":
    sys.exit(main())

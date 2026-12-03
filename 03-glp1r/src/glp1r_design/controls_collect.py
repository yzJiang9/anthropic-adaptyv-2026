"""Collection half of the control benchmark (`glp1r controls collect`): gather the predictions of the benchmark tasks, check chain/sequence
mapping, run the SAME geometry code path as candidates (`evaluate.run_geometry`, `evaluate.run_fixtures`), measure the deposited native complexes,
and merge everything into one wide table plus a failures table.

Only files under `runs/<run_id>/controls/` are written. A failed or missing prediction is a row of `failures.tsv`, never a measurement. Nothing here
can write into submission/ or any generation-input path."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import campaign, controls as C, controls_registry as CR, evaluate as EV, geometry as G, paths
from .common import atomic_write_json, atomic_write_text, get_logger, read_json, utc_now_iso

log = get_logger("glp1r.controls.collect")

ID_COLS = ["prediction_id", "predictor", "receptor_model_id", "receptor_state", "terminal_scenario", "template_mode", "binder_id", "kind", "control_id",
           "functional_class", "label_inherited", "tier_group", "chemistry_group", "replicate", "seed", "sample", "rank", "run_id", "task_id",
           "structure_path", "binder_sequence", "binder_length"]
PRED_COLS = ["pred_iptm", "pred_protein_iptm", "pred_ptm", "pred_complex_plddt", "pred_complex_iplddt", "pred_confidence_score", "pred_ipsae_min",
             "pred_ipsae_b2r", "pred_ipsae_r2b", "pred_ipae_b2r_mean", "pred_ipae_b2r_min", "pred_ipae_r2b_mean", "pred_ipae_r2b_min",
             "pred_contact_pae_mean", "pred_plddt_binder", "pred_plddt_receptor", "pred_receptor_rmsd_template_A", "pred_receptor_rmsd_valid"]
_AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
        "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _get(d: Mapping | None, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, Mapping):
            return None
        d = d.get(k)
    return d


def controls_dir(run: campaign.RunInfo) -> Path:
    d = run.dir / "controls"
    d.mkdir(parents=True, exist_ok=True)
    return d


def benchmark_runs() -> dict[str, campaign.RunInfo]:
    return C._runs()


# ---------------------------------------------------------------------------------------------------------------- chain / sequence check


def chain_sequence_check(path: str | Path, receptor_chain: str, binder_chain: str, binder_expected: str, receptor_len: int, *, first_residue: int) -> str | None:
    """Mechanical mapping gate. Returns an error string (the row becomes a failure) or None. The designed chain must read exactly as the expected control
    sequence on residues first..first+L-1 and the receptor chain must have the expected length (chain-id / cap / Met-offset errors are caught here)."""
    import gemmi

    st = gemmi.read_structure(str(path))
    st.setup_entities()
    ch = {c.name: c for c in st[0]}
    if receptor_chain not in ch or binder_chain not in ch:
        return f"chains {sorted(ch)} do not contain receptor {receptor_chain!r} / binder {binder_chain!r}"
    names = [r.name for r in ch[binder_chain]]
    seq = "".join(_AA3.get(n, "X") for n in names)
    L = len(binder_expected)
    got = seq[first_residue - 1:first_residue - 1 + L]
    if got != binder_expected:
        return f"designed chain {binder_chain} residues {first_residue}-{first_residue + L - 1} read {got!r}, expected {binder_expected!r}"
    if len(ch[receptor_chain]) != receptor_len:
        return f"receptor chain {receptor_chain} has {len(ch[receptor_chain])} residues, expected {receptor_len}"
    return None


# ---------------------------------------------------------------------------------------------------------------- gather


def _read_job(tdir: Path) -> dict | None:
    f = tdir / "job.json"
    return read_json(f) if f.exists() else None


def gather(run: campaign.RunInfo, predictor: str) -> tuple[list[dict], list[dict]]:
    """(rows, failures) of all tasks of one benchmark run. Rows exist only for parsed, existing, non-empty structures that pass the chain gate."""
    rows: list[dict] = []
    fails: list[dict] = []
    plan = read_json(run.dir / "controls" / "plan.json")
    for t in campaign.list_tasks(run).values():
        if (t.dir / C.SUPERSEDED_MARKER).exists():           # repaired elsewhere (reason in the marker); kept on disk for the record, never analysed
            continue
        job = _read_job(t.dir)
        if job is None:
            fails.append({"run_id": run.run_id, "task_id": t.task_id, "reason": "job.json missing", "detail": ""})
            continue
        setup = C.ReceptorSetup(**(job.get("receptor_setup") or plan["receptor_setups"][job["receptor_model_id"]]))
        rec_len = len(setup.explicit_seq) if setup.explicit_seq else int(setup.label_range.split("-")[1]) - int(setup.label_range.split("-")[0]) + 1
        state = setup.state
        scen = job["terminal_scenario"]
        done = campaign.done_valid(t.dir, t.spec["signature"])
        if not done:
            ff = t.dir / "FAILED.json"
            fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"],
                          "reason": "task_failed" if ff.exists() else "task_not_done",
                          "detail": (json.dumps({k: read_json(ff).get(k) for k in ("exit_code", "fail_class", "reason")}) if ff.exists() else "no DONE.json")[:400]})
            # partial results of a failed task are still parsed below only if their own per-seed DONE exists (resumable design)
        for b in job["binders"]:
            if predictor == "boltz2":
                items = []
                for sd in job["seeds"]:
                    rf = t.dir / "boltz2" / f"seed_{sd}" / "results" / f"{b['binder_id']}.json"
                    sdone = (t.dir / "boltz2" / f"seed_{sd}" / "DONE.json").exists()
                    if not (rf.exists() and sdone):
                        if done:
                            fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "seed": sd,
                                          "reason": "result_missing", "detail": str(rf)})
                        continue
                    rj = read_json(rf)
                    if rj.get("status") != "ok":
                        fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "seed": sd,
                                      "reason": "prediction_failed", "detail": str(rj.get("reason") or rj.get("status"))[:300]})
                        continue
                    nexp = C.EXPERIMENT["boltz2"]["diffusion_samples"]
                    if len(rj["models"]) != nexp:      # e.g. a preemption left a zero-byte sample that Boltz-2 later skipped as 'existing'; the samples that exist are used, the gap is recorded
                        fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "seed": sd, "reason": "incomplete_samples",
                                      "detail": f"{len(rj['models'])} of {nexp} diffusion samples present (rows kept; see mechanical_errors.md entry 10)"})
                    for m in rj["models"]:
                        items.append((sd, m, rj))
                for sd, m, rj in items:
                    r = _boltz_row(run, t, job, setup, state, scen, b, sd, m, rj, rec_len, fails)
                    if r:
                        rows.append(r)
            else:
                for rf in sorted((t.dir / "af2" / "results").glob(f"{b['binder_id']}__model_*__s*.json")) if (t.dir / "af2" / "results").is_dir() else []:
                    rj = read_json(rf)
                    if rj.get("status") != "ok":
                        fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "model": rj.get("model"),
                                      "reason": "prediction_failed", "detail": str(rj.get("reason") or rj.get("status"))[:300]})
                        continue
                    r = _af2_row(run, t, job, setup, state, scen, b, rj, rec_len, fails)
                    if r:
                        rows.append(r)
                if done and not list((t.dir / "af2" / "results").glob(f"{b['binder_id']}__model_*__s*.json")):
                    fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "reason": "result_missing", "detail": "no AF2 result json"})
    return rows, fails


def _idcols(run, t, job, setup, state, scen, b, predictor: str) -> dict:
    return {"predictor": predictor, "receptor_model_id": job["receptor_model_id"], "receptor_state": state, "terminal_scenario": scen,
            "template_mode": "receptor_template_only", "binder_id": b["binder_id"], "kind": b["kind"], "control_id": b.get("control_id"),
            "functional_class": b.get("functional_class"), "label_inherited": bool(b.get("label_inherited")), "tier_group": b.get("tier_group", b.get("tier")),
            "chemistry_group": job["chemistry_group"], "run_id": run.run_id, "task_id": t.task_id, "binder_sequence": b["sequence"], "binder_length": len(b["sequence"])}


def _boltz_row(run, t, job, setup, state, scen, b, sd, m, rj, rec_len, fails) -> dict | None:
    sp = (m.get("files") or {}).get("structure")
    base = {"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "seed": sd}
    if not sp or not Path(sp).is_file() or Path(sp).stat().st_size == 0:
        fails.append({**base, "reason": "structure_missing_or_empty", "detail": str(sp)})
        return None
    first = 2 if scen == "met_extended" else 1
    expected = b["sequence"]
    full_expected = ("M" + expected) if scen == "met_extended" else expected
    err = chain_sequence_check(sp, "A", "B", full_expected, rec_len, first_residue=1)
    if err:
        fails.append({**base, "reason": "chain_mapping_error", "detail": err})
        return None
    rank = int(m.get("rank", 0))
    pid = f"{b['binder_id']}__boltz2__{job['receptor_model_id']}__{scen}__receptor_template_only__s{sd}__m{rank}"
    rm = m.get("receptor_ca_rmsd_to_template") or {}
    valid_rmsd = setup.explicit_seq is None
    row = {**_idcols(run, t, job, setup, state, scen, b, "boltz2"), "prediction_id": pid, "replicate": f"s{sd}", "seed": sd, "sample": rank, "rank": rank,
           "structure_path": sp, "design_first_residue": first, "design_last_residue": first + len(expected) - 1, "receptor_chain": "A", "designed_chain": "B",
           "pred_iptm": _num(m.get("iptm")), "pred_protein_iptm": _num(m.get("protein_iptm")), "pred_ptm": _num(m.get("ptm")),
           "pred_complex_plddt": _num(m.get("complex_plddt")), "pred_complex_iplddt": _num(m.get("complex_iplddt")), "pred_confidence_score": _num(m.get("confidence_score")),
           "pred_ipsae_min": _num(_get(m, "interface", "ipsae_min")), "pred_ipsae_b2r": _num(_get(m, "interface", "ipsae_binder_to_receptor")),
           "pred_ipsae_r2b": _num(_get(m, "interface", "ipsae_receptor_to_binder")),
           "pred_ipae_b2r_mean": _num(_get(m, "interface", "binder_to_receptor", "mean")), "pred_ipae_b2r_min": _num(_get(m, "interface", "binder_to_receptor", "min")),
           "pred_ipae_r2b_mean": _num(_get(m, "interface", "receptor_to_binder", "mean")), "pred_ipae_r2b_min": _num(_get(m, "interface", "receptor_to_binder", "min")),
           "pred_contact_pae_mean": _mean([_num(_get(m, "interface", "contact_pae", "mean_src_to_tgt")), _num(_get(m, "interface", "contact_pae", "mean_tgt_to_src"))]),
           "pred_plddt_binder": _num(_get(m, "per_chain_plddt_mean", "B")), "pred_plddt_receptor": _num(_get(m, "per_chain_plddt_mean", "A")),
           "pred_receptor_rmsd_template_A": _num(rm.get("rmsd_A")) if valid_rmsd else None, "pred_receptor_rmsd_valid": valid_rmsd}
    return row


def _mean(xs: Sequence[float | None]) -> float | None:
    v = [x for x in xs if x is not None]
    return float(sum(v) / len(v)) if v else None


def _af2_row(run, t, job, setup, state, scen, b, rj, rec_len, fails) -> dict | None:
    tag = f"{b['binder_id']}__{rj['model']}__s{rj.get('seed', 0)}"
    sp = Path(t.dir / "af2" / "raw" / f"{tag}.cif")
    base = {"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "model": rj.get("model")}
    if not sp.is_file() or sp.stat().st_size == 0:
        fails.append({**base, "reason": "structure_missing_or_empty", "detail": str(sp)})
        return None
    err = chain_sequence_check(sp, "A", "B", b["sequence"], rec_len, first_residue=1)
    if err:
        fails.append({**base, "reason": "chain_mapping_error", "detail": err})
        return None
    mdl = rj["model"]
    pid = f"{b['binder_id']}__af2_multimer_v3__{job['receptor_model_id']}__{scen}__receptor_template_only__{mdl}__s{rj.get('seed', 0)}"
    return {**_idcols(run, t, job, setup, state, scen, b, "af2"), "prediction_id": pid, "replicate": mdl, "seed": rj.get("seed", 0), "sample": 0, "rank": 0,
            "structure_path": str(sp), "design_first_residue": 1, "design_last_residue": len(b["sequence"]), "receptor_chain": "A", "designed_chain": "B",
            "pred_iptm": _num(rj.get("iptm")), "pred_ptm": _num(rj.get("ptm")), "pred_ipsae_min": _num(rj.get("ipsae_min")), "pred_ipsae_b2r": _num(rj.get("ipsae_binder_to_receptor")),
            "pred_ipsae_r2b": _num(rj.get("ipsae_receptor_to_binder")), "pred_ipae_b2r_mean": _num(_get(rj, "interface_pae_binder_to_receptor", "mean")),
            "pred_ipae_b2r_min": _num(_get(rj, "interface_pae_binder_to_receptor", "min")), "pred_ipae_r2b_mean": _num(_get(rj, "interface_pae_receptor_to_binder", "mean")),
            "pred_ipae_r2b_min": _num(_get(rj, "interface_pae_receptor_to_binder", "min")), "pred_plddt_binder": _num(rj.get("plddt_mean_binder")),
            "pred_plddt_receptor": _num(rj.get("plddt_mean_receptor")), "pred_receptor_rmsd_template_A": _num(rj.get("receptor_ca_rmsd_to_template")),
            "pred_receptor_rmsd_valid": True}


# ---------------------------------------------------------------------------------------------------------------- geometry of predictions


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], cols: Sequence[str]) -> None:
    EV.write_tsv(path, list(cols), rows)


def read_tsv(path: Path):
    import pandas as pd

    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def run_prediction_geometry(rows: Sequence[Mapping[str, Any]], out_root: Path, *, sensitivity_subset: Sequence[str] = ()) -> dict[str, Path]:
    """One evaluate.run_geometry call per (predictor, receptor model, scenario) stratum; states are never mixed (evaluate refuses a mismatch)."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["predictor"], r["receptor_model_id"], r["terminal_scenario"]), []).append(dict(r))
    outs: dict[str, Path] = {}
    for (pred, model, scen), rs in sorted(groups.items()):
        name = f"{pred}__{model}__{scen}"
        d = out_root / "geometry" / name
        d.mkdir(parents=True, exist_ok=True)
        man = d / "manifest.tsv"
        cols = ["cand_id", "prediction_id", "structure_path", "receptor_model_id", "receptor_state", "receptor_chain", "designed_chain", "receptor_numbering",
                "receptor_construct", "terminal_scenario", "template_mode", "seed", "design_first_residue", "design_last_residue"]
        mrows = [{"cand_id": r["binder_id"], "prediction_id": r["prediction_id"], "structure_path": r["structure_path"], "receptor_model_id": model,
                  "receptor_state": r["receptor_state"], "receptor_chain": r["receptor_chain"], "designed_chain": r["designed_chain"], "receptor_numbering": "auto",
                  "receptor_construct": model, "terminal_scenario": scen, "template_mode": "receptor_template_only", "seed": r["replicate"],
                  "design_first_residue": r["design_first_residue"], "design_last_residue": r["design_last_residue"]} for r in rs]
        write_tsv(man, mrows, cols)
        rc = EV.run_geometry(man, d, state=rs[0]["receptor_state"], reference_model=model, write_mechanism=False)
        if rc != 0:
            log.error("geometry stratum %s returned %s", name, rc)
        outs[name] = d
    return outs


def run_sensitivity_primary(rows: Sequence[Mapping[str, Any]], out_root: Path) -> Path | None:
    """Sensitivity grid (cutoff, tip length, region radius, containment dilation, overlap, min residues) on the top-ranked sample of each seed of the
    primary stratum (Boltz-2, 6X18_active, mature) - the structures a pipeline would actually carry forward."""
    sel = [r for r in rows if r["predictor"] == "boltz2" and r["receptor_model_id"] == C.PRIMARY_MODEL and r["terminal_scenario"] == "mature" and int(r["rank"]) == 0
           and r["kind"] == "control"]
    if not sel:
        return None
    d = out_root / "geometry" / "sens__boltz2__6X18_active__mature_rank0"
    d.mkdir(parents=True, exist_ok=True)
    man = d / "manifest.tsv"
    cols = ["cand_id", "prediction_id", "structure_path", "receptor_model_id", "receptor_chain", "designed_chain", "receptor_numbering", "receptor_construct",
            "terminal_scenario", "template_mode", "seed", "design_first_residue", "design_last_residue"]
    write_tsv(man, [{"cand_id": r["binder_id"], "prediction_id": r["prediction_id"], "structure_path": r["structure_path"], "receptor_model_id": C.PRIMARY_MODEL,
                     "receptor_chain": "A", "designed_chain": "B", "receptor_numbering": "auto", "receptor_construct": C.PRIMARY_MODEL, "terminal_scenario": "mature",
                     "template_mode": "receptor_template_only", "seed": r["replicate"], "design_first_residue": r["design_first_residue"],
                     "design_last_residue": r["design_last_residue"]} for r in sel], cols)
    EV.run_geometry(man, d, state="active", reference_model=C.PRIMARY_MODEL, sensitivity=True, write_mechanism=False)
    return d


# ---------------------------------------------------------------------------------------------------------------- experimental native complexes


def _best_receptor_chain(st, peptide_chain: str) -> str | None:
    """Receptor chain = the GLP1R-like polymer chain with the most heavy-atom pairs (< 5 A) to the peptide chain (no assumption about letters)."""
    import gemmi

    up = G.uniprot_sequence()
    best, best_n = None, 0
    ns = gemmi.NeighborSearch(st[0], st.cell, 5).populate()
    pep = next((c for c in st[0] if c.name == peptide_chain), None)
    if pep is None:
        return None
    counts: dict[str, int] = {}
    for r in pep:
        for a in r:
            for mk in ns.find_atoms(a.pos, "\0", radius=4.5):
                cra = mk.to_cra(st[0])
                if cra.chain.name != peptide_chain:
                    counts[cra.chain.name] = counts.get(cra.chain.name, 0) + 1
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        ch = next(c for c in st[0] if c.name == name)
        seq = "".join(_AA3.get(r.name, "X") for r in ch.get_polymer())
        if len(seq) > 60 and G.seq_identity(seq, up) >= 0.9 and n > best_n:
            best, best_n = name, n
    return best


def native_manifest() -> tuple[list[dict], list[dict]]:
    """One row per deposited receptor complex of a control (controls.json structural_references) with explicit chains. Returns (rows, skipped)."""
    import gemmi

    doc = CR.load_document()
    src = doc["sources"]
    rows, skipped = [], []
    for c in doc["controls"]:
        for ref in c.get("structural_references", []):
            pdb = ref["pdb_id"]
            f = paths.PROCESSED / "controls" / src[ref["source_key"]]["snapshot"]
            f = f if f.exists() else paths.ROOT / "data/processed/controls" / src[ref["source_key"]]["snapshot"]
            if not f.exists():
                skipped.append({"control_id": c["control_id"], "pdb_id": pdb, "reason": f"snapshot missing: {f}"})
                continue
            st = gemmi.read_structure(str(f), merge_chain_parts=True)
            st.setup_entities()
            pc = ref["peptide"]["auth_asym_id"]
            rc = _best_receptor_chain(st, pc)
            if rc is None:
                skipped.append({"control_id": c["control_id"], "pdb_id": pdb, "reason": f"no GLP1R chain contacts peptide chain {pc}"})
                continue
            rows.append({"cand_id": f"{c['control_id']}__{pdb}", "prediction_id": f"{c['control_id']}__experimental__{pdb}", "structure_path": str(f), "receptor_chain": rc,
                         "designed_chain": pc, "receptor_numbering": "auto", "receptor_model_id": C.PRIMARY_MODEL, "receptor_state": "active",
                         "receptor_construct": pdb, "terminal_scenario": "experimental", "template_mode": "experimental_native", "seed": "",
                         "control_id": c["control_id"], "pdb_id": pdb, "ref_role": ref["role"], "functional_class": c["functional_class"],
                         "tier": c["tier"], "peptide_observed_runs": json.dumps(ref["peptide"]["observed_auth_runs"]), "chemistry_note": (ref.get("note") or "")[:160]})
    return rows, skipped


def run_native_geometry(out_root: Path, *, sensitivity: bool = True) -> tuple[Path, list[dict]]:
    rows, skipped = native_manifest()
    d = out_root / "geometry" / "experimental_natives"
    d.mkdir(parents=True, exist_ok=True)
    cols = ["cand_id", "prediction_id", "structure_path", "receptor_model_id", "receptor_state", "receptor_chain", "designed_chain", "receptor_numbering",
            "receptor_construct", "terminal_scenario", "template_mode", "seed", "control_id", "pdb_id", "ref_role", "functional_class", "tier", "peptide_observed_runs",
            "chemistry_note"]
    write_tsv(d / "manifest.tsv", rows, cols)
    EV.run_geometry(d / "manifest.tsv", d, state="active", reference_model=C.PRIMARY_MODEL, sensitivity=sensitivity, write_mechanism=False)
    return d, skipped


# ---------------------------------------------------------------------------------------------------------------- merge


def merge_structures(rows: Sequence[Mapping[str, Any]], geom_dirs: Mapping[str, Path]):
    """Wide per-structure table: id + predictor metrics (from the backend JSONs) + geometry columns (from evaluate), joined on prediction_id.
    A structure without a geometry row is kept with null geometry and listed in failures by the caller."""
    import pandas as pd

    base = pd.DataFrame(list(rows))
    geoms = []
    for name, d in geom_dirs.items():
        f = d / "geom_structures.tsv"
        if f.exists():
            g = pd.read_csv(f, sep="\t", low_memory=False)
            g["geometry_stratum"] = name
            geoms.append(g)
    if not geoms:
        return base, pd.DataFrame()
    g = pd.concat(geoms, ignore_index=True)
    drop = [c for c in g.columns if c in base.columns and c not in ("prediction_id",)]
    g = g.drop(columns=drop)
    merged = base.merge(g, on="prediction_id", how="left")
    return merged, g


def geometry_failures(geom_dirs: Mapping[str, Path]) -> list[dict]:
    out = []
    for name, d in geom_dirs.items():
        f = d / "failures.tsv"
        if f.exists():
            for r in csv.DictReader(open(f, newline=""), delimiter="\t"):
                out.append({"stage": "geometry", "stratum": name, **r})
    return out


# ---------------------------------------------------------------------------------------------------------------- collect


def collect(*, force_geometry: bool = False) -> dict:
    runs = benchmark_runs()
    if not runs:
        raise SystemExit("no benchmark runs found: run `glp1r controls run` first")
    primary = runs.get("ctrl_boltz2") or next(iter(runs.values()))
    out = controls_dir(primary)
    all_rows: list[dict] = []
    all_fails: list[dict] = []
    for rid, run in sorted(runs.items()):
        predictor = "boltz2" if rid == "ctrl_boltz2" else "af2"
        rows, fails = gather(run, predictor)
        all_rows += rows
        all_fails += fails
    write_tsv(out / "predictions_index.tsv", all_rows, ID_COLS + ["receptor_chain", "designed_chain", "design_first_residue", "design_last_residue"] + PRED_COLS)
    geom_dirs = run_prediction_geometry(all_rows, out) if all_rows else {}
    sens = run_sensitivity_primary(all_rows, out) if all_rows else None
    fix_dir = out / "fixtures"
    EV.run_fixtures(fix_dir)
    nat_dir, nat_skipped = run_native_geometry(out)
    merged, _g = merge_structures(all_rows, geom_dirs)
    if len(merged):
        merged.to_csv(out / "results_structures.tsv", sep="\t", index=False)
    gf = geometry_failures({**geom_dirs, "experimental_natives": nat_dir})
    n_nogeom = int(merged["geom_reference_model_id"].isna().sum()) if len(merged) and "geom_reference_model_id" in merged else 0
    summary = {"utc": utc_now_iso(), "n_structures": len(all_rows), "n_failures_gather": len(all_fails), "n_failures_geometry": len(gf), "n_without_geometry": n_nogeom,
               "geometry_strata": sorted(geom_dirs), "sensitivity_dir": str(sens) if sens else None, "fixtures_dir": str(fix_dir), "natives_dir": str(nat_dir),
               "natives_skipped": nat_skipped}
    atomic_write_json(out / "collect_summary.json", summary)
    write_tsv(out / "failures.tsv", all_fails + gf, sorted({k for r in all_fails + gf for k in r} | {"reason"}))
    return summary


def _cmd_collect(a: argparse.Namespace) -> int:
    print(json.dumps(collect(), indent=1, default=str))
    return 0


def _cmd_report(a: argparse.Namespace) -> int:
    from . import controls_analysis as CA  # noqa: PLC0415

    return CA.report_main(a)


def register_sub(sp) -> None:
    q = sp.add_parser("collect", help="parse predictions, run the shared geometry code path, merge")
    q.set_defaults(func=_cmd_collect)
    q = sp.add_parser("report", help="analysis + reports/control_benchmark.md + configs/thresholds_proposal.yaml")
    q.add_argument("--no-thresholds", action="store_true")
    q.set_defaults(func=_cmd_report)

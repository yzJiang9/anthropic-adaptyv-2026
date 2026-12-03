"""`glp1r evaluate ...`: geometry / mechanism measurements and the early geometric filter (module geometry.py holds the science).

  glp1r evaluate geometry     --structures <manifest.tsv|dir> --state active --out <dir> [--reference-model ID] [--sensitivity]
  glp1r evaluate early-filter --structures <manifest.tsv|dir> --out <dir> [--reference-model ID] [--sensitivity]
  glp1r evaluate fixtures     --out <dir> [--fixtures-json PATH] [--ids FIX-...] [--no-decoys]

Manifest columns (TSV/CSV; header required; unknown columns are ignored): structure_path (aliases: structure, path, file) is required; optional:
cand_id, prediction_id, receptor_model_id (reference model; default per state), receptor_chain (name | 'auto' = best match to UniProt),
designed_chain (name | 'rest' = the only other polymer chain), designed_sequence (chain selection by sequence when designed_chain is empty),
receptor_numbering (auto | reference_label | reference_auth | boltz2_index | uniprot | sequence), receptor_construct, terminal_scenario, template_mode, seed,
design_first_residue / design_last_residue (1-based design range; residues outside = tags/extensions), atom_mode (auto | all_atom | backbone_only).

Outputs of one invocation live in ONE task directory (`--out`): manifest.json + DONE.json (content-aware; re-running with unchanged inputs/code/parameters is a no-op),
a per-structure TSV, columns json, failures.tsv (unparseable/missing/mislabelled rows: recorded, never zero-filled), per-candidate mechanism-record JSON
files and per-(candidate, stratum) replicate aggregates. Receptor states are never pooled: rows whose reference model has another state are failures."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import geometry as G
from .common import (atomic_write_json, atomic_write_text, get_logger, input_signature, is_done, mark_done, mark_failed, sha256_file, utc_now_iso,
                     write_manifest)

log = get_logger("glp1r.evaluate")

DEFAULT_REFERENCE_BY_STATE = {"active": "6X18_active", "inactive": "6LN2_inactive", "unknown": "5NX2_unknown"}
ID_COLUMNS = ["cand_id", "prediction_id", "structure_path", "structure_sha256", "receptor_model_id", "receptor_state", "receptor_construct",
              "terminal_scenario", "template_mode", "seed", "receptor_chain", "designed_chain", "design_first_residue", "design_last_residue"]
_PATH_KEYS = ("structure_path", "structure", "path", "file")
_STRUCT_SUFFIXES = {".cif", ".mmcif", ".pdb", ".ent"}


# ----------------------------------------------------------------------------------------------------------------------- manifest


def read_manifest(src: str | Path, *, receptor_chain: str | None = None, designed_chain: str | None = None) -> list[dict]:
    """Rows of a manifest table, or one row per structure file of a directory (then --receptor-chain/--designed-chain apply to all)."""
    p = Path(src)
    rows: list[dict] = []
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in _STRUCT_SUFFIXES)
        for f in files:
            rows.append({"structure_path": str(f), "cand_id": f.stem, "prediction_id": f.stem})
    else:
        if not p.exists():
            raise FileNotFoundError(p)
        delim = "," if p.suffix.lower() == ".csv" else "\t"
        with open(p, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh, delimiter=delim)
            if rd.fieldnames is None or not any(k in rd.fieldnames for k in _PATH_KEYS):
                raise ValueError(f"{p}: header must contain one of {_PATH_KEYS}")
            for r in rd:
                row = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k}
                pk = next(k for k in _PATH_KEYS if k in row)
                sp = Path(row[pk])
                if not sp.is_absolute() and not sp.exists():      # relative paths: as given (cwd) if present, else relative to the manifest
                    sp = p.parent / sp
                row["structure_path"] = str(sp)
                rows.append(row)
    for r in rows:
        if receptor_chain and not r.get("receptor_chain"):
            r["receptor_chain"] = receptor_chain
        if designed_chain and not r.get("designed_chain"):
            r["designed_chain"] = designed_chain
        r.setdefault("cand_id", Path(r["structure_path"]).stem)
        r.setdefault("prediction_id", r["cand_id"])
    return rows


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _chain_spec(row: Mapping[str, Any], kind: str):
    v = row.get(f"{kind}_chain")
    if v:
        return v
    if kind == "designed" and row.get("designed_sequence"):
        return {"sequence": row["designed_sequence"], "min_identity": 0.9}
    return "auto" if kind == "receptor" else "rest"


def measure_row(row: Mapping[str, Any], P: G.Params, *, state: str, default_ref: str) -> tuple[G.GeometryResult, dict]:
    """Measure one manifest row. Raises GeometryError / ValueError for rows that cannot be measured (the caller records them)."""
    ref_id = row.get("receptor_model_id") or default_ref
    ref = G.get_reference(ref_id)
    if ref.state != state:
        raise G.GeometryError(f"state_mismatch: reference model {ref_id} is '{ref.state}' but --state is '{state}' (states are never pooled)")
    if row.get("receptor_state") and row["receptor_state"] != ref.state:
        raise G.GeometryError(f"state_mismatch: row labelled '{row['receptor_state']}' but its reference model {ref_id} is '{ref.state}'")
    mode = row.get("atom_mode") or "auto"
    bb = None if mode == "auto" else (mode == "backbone_only")
    cx = G.load_complex(row["structure_path"], _chain_spec(row, "receptor"), _chain_spec(row, "designed"), reference=ref,
                        receptor_numbering=row.get("receptor_numbering") or "auto", backbone_only=bb, params=P,
                        design_first_residue=_int_or_none(row.get("design_first_residue")), design_last_residue=_int_or_none(row.get("design_last_residue")))
    res = G.measure_structure(cx, ref, P)
    res.stratum = {"receptor_state": ref.state, "receptor_construct": row.get("receptor_construct") or f"unspecified@{ref_id}",
                   "terminal_scenario": row.get("terminal_scenario") or "unspecified", "template_mode": row.get("template_mode") or "unspecified",
                   "seed": row.get("seed") or None}
    meta = {**{k: row.get(k) for k in ID_COLUMNS}, "receptor_model_id": ref_id, "receptor_state": ref.state, **{k: res.stratum[k] for k in
            ("receptor_construct", "terminal_scenario", "template_mode", "seed")}}
    return res, meta


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(round(v, 6))
    return str(v)


def write_tsv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    lines = ["\t".join(columns)]
    for r in rows:
        lines.append("\t".join(_fmt(r.get(c)).replace("\t", " ").replace("\n", " ") for c in columns))
    atomic_write_text(path, "\n".join(lines) + "\n")


def columns_json(P: G.Params, extra_sens: Sequence[str] = ()) -> dict:
    return {"schema": "geometry_columns/v1", "id_columns": ID_COLUMNS,
            "columns": {k: dict(v) for k, v in G.COLUMN_DEFS.items()},
            "sensitivity_columns": {"template": "geom_sens__<param>=<value>__<metric>", "emitted": list(extra_sens)},
            "units": "distances Angstrom, angles degrees; None/empty = not computable (never 0)",
            "conventions_note": "contact cutoff, tip length, overlap thresholds, region radius and every criterion are screening conventions "
                                "(configs/geometry.yaml); none is validated activation evidence; thresholds are fixed from reports/control_benchmark.md, never retrofitted",
            "params_digest": P.digest(), "params": P.to_dict()}


# ----------------------------------------------------------------------------------------------------------------------- geometry command


def run_geometry(manifest_src: str | Path, out_dir: str | Path, *, state: str, reference_model: str | None = None, receptor_chain: str | None = None,
                 designed_chain: str | None = None, params: G.Params | None = None, sensitivity: bool = False, force: bool = False,
                 write_mechanism: bool = True) -> int:
    P = params or G.load_params()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    default_ref = reference_model or DEFAULT_REFERENCE_BY_STATE[state]
    rows = read_manifest(manifest_src, receptor_chain=receptor_chain, designed_chain=designed_chain)
    inputs = {"manifest": manifest_src if Path(manifest_src).is_file() else None}
    for i, r in enumerate(rows):
        inputs[f"structure_{i:06d}"] = r["structure_path"] if Path(r["structure_path"]).is_file() else None
    sig_params = {"params": P.to_dict(), "state": state, "default_ref": default_ref, "sensitivity": sensitivity, "n_rows": len(rows),
                  "row_labels": [{k: r.get(k) for k in ("cand_id", "prediction_id", "receptor_chain", "designed_chain", "receptor_model_id", "terminal_scenario",
                                                        "template_mode", "receptor_construct", "seed", "design_first_residue", "design_last_residue",
                                                        "receptor_numbering", "atom_mode", "designed_sequence")} for r in rows]}
    sig = input_signature(inputs, sig_params)
    if not force and is_done(out, sig):
        log.info("evaluate geometry: %s already done for these inputs (signature match); nothing to do", out)
        return 0
    started = utc_now_iso()
    done_rows: list[dict] = []
    fails: list[dict] = []
    results: list[tuple[dict, G.GeometryResult]] = []
    sens_cols: list[str] = []
    for r in rows:
        sp = Path(r["structure_path"])
        base = {"cand_id": r.get("cand_id"), "prediction_id": r.get("prediction_id"), "structure_path": str(sp)}
        if not sp.is_file():
            fails.append({**base, "reason": "missing_structure_file", "detail": str(sp)})
            continue
        try:
            res, meta = measure_row(r, P, state=state, default_ref=default_ref)
            meta["structure_sha256"] = sha256_file(sp)
            row_out = {**meta, **res.record}
            if sensitivity:
                ref = G.get_reference(meta["receptor_model_id"])
                cx = G.load_complex(sp, _chain_spec(r, "receptor"), _chain_spec(r, "designed"), reference=ref, receptor_numbering=r.get("receptor_numbering") or "auto",
                                    backbone_only=(None if (r.get("atom_mode") or "auto") == "auto" else r.get("atom_mode") == "backbone_only"), params=P,
                                    design_first_residue=_int_or_none(r.get("design_first_residue")), design_last_residue=_int_or_none(r.get("design_last_residue")))
                for setting, vals in G.sensitivity_grid(cx, ref, P).items():
                    for k, v in vals.items():
                        col = f"geom_sens__{setting}__{k.replace('geom_', '')}"
                        row_out[col] = v
                        if col not in sens_cols:
                            sens_cols.append(col)
            done_rows.append(row_out)
            results.append((meta, res))
        except (G.GeometryError, ValueError, KeyError, OSError) as e:
            fails.append({**base, "reason": type(e).__name__, "detail": str(e)[:500]})
        except Exception as e:  # unexpected: recorded with its type so it can be repaired; never converted to a measurement
            fails.append({**base, "reason": "unexpected_" + type(e).__name__, "detail": str(e)[:500]})
    cols = ID_COLUMNS + G.COLUMN_ORDER + sens_cols
    write_tsv(out / "geom_structures.tsv", cols, done_rows)
    atomic_write_json(out / "geometry_columns.json", columns_json(P, sens_cols))
    write_tsv(out / "failures.tsv", ["cand_id", "prediction_id", "structure_path", "reason", "detail"], fails)
    # per-candidate mechanism records + per-(candidate, stratum) aggregates; strata are never merged
    by_cand: dict[str, list[tuple[dict, G.GeometryResult]]] = {}
    for meta, res in results:
        by_cand.setdefault(str(meta["cand_id"]), []).append((meta, res))
    aggs: list[dict] = []
    if write_mechanism:
        (out / "mechanism").mkdir(exist_ok=True)
    for cid, ent in by_cand.items():
        if write_mechanism:
            atomic_write_json(out / "mechanism" / f"{cid}.json", G.mechanism_record(cid, ent))
        groups: dict[tuple, list[G.GeometryResult]] = {}
        for meta, res in ent:
            groups.setdefault(G._stratum_tuple(res, G.STRATUM_KEYS), []).append(res)
        for g in groups.values():
            a = G.aggregate_replicates(g)
            a["cand_id"] = cid
            a["labels_complete"] = not any(str(v).startswith("unspecified") for v in a["stratum"].values())
            aggs.append(a)
    atomic_write_json(out / "aggregates.json", {"schema": "geometry_aggregates/v1", "aggregates": aggs,
                                                "note": "each aggregate is within one stratum; strata are never pooled"})
    summary = {"n_manifest_rows": len(rows), "n_measured": len(done_rows), "n_failed": len(fails), "state": state, "default_reference_model": default_ref,
               "params_digest": P.digest()}
    atomic_write_json(out / "summary.json", summary)
    write_manifest(out, task_id=f"evaluate_geometry:{out.name}", command=sys.argv, inputs={"manifest": inputs["manifest"]},
                   outputs={"geom_structures": out / "geom_structures.tsv", "failures": out / "failures.tsv", "aggregates": out / "aggregates.json"},
                   params={"state": state, "default_ref": default_ref, "sensitivity": sensitivity, "params_digest": P.digest()}, exit_code=0, started=started,
                   finished=utc_now_iso(), extra=summary)
    mark_done(out, sig, 0, note=f"{len(done_rows)} measured, {len(fails)} failed")
    log.info("evaluate geometry: %d measured, %d failures -> %s", len(done_rows), len(fails), out)
    return 0


# ----------------------------------------------------------------------------------------------------------------------- early filter command

_EF_COLS = ["cand_id", "prediction_id", "structure_path", "status", "reasons"] + [f"fail_{x}" for x in G.EARLY_REASONS] + [
    "geom_contact_class", "geom_tip_depth_res1_A", "geom_tip_depth_res1to3_A", "geom_tip_contact_fraction", "geom_tip_containment",
    "geom_n_ecd_residues_contacted", "geom_n_tmd_residues_contacted", "geom_orientation_angle_deg", "geom_reverse_orientation",
    "geom_mem_atoms_exterior_n", "geom_mem_atoms_cytoplasmic_n", "geom_n_severe_overlaps", "geom_n_chain_breaks", "geom_align_rmsd_A", "geom_atom_mode", "error"]


def _ef_row(base: Mapping[str, Any], r: G.EarlyFilterResult) -> dict:
    row = {**base, "status": r.status, "reasons": ";".join(r.reasons), "error": r.error}
    for x in G.EARLY_REASONS:
        row[f"fail_{x}"] = r.criteria.get(x)
    row.update(r.values)
    return row


def run_early_filter(manifest_src: str | Path, out_dir: str | Path, *, reference_model: str = "6X18_active", receptor_chain: str | None = None,
                     designed_chain: str | None = None, params: G.Params | None = None, sensitivity: bool = False, force: bool = False,
                     backbone_only: str = "true") -> int:
    P = params or G.load_params()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(manifest_src, receptor_chain=receptor_chain, designed_chain=designed_chain)
    inputs = {"manifest": manifest_src if Path(manifest_src).is_file() else None}
    for i, r in enumerate(rows):
        inputs[f"structure_{i:06d}"] = r["structure_path"] if Path(r["structure_path"]).is_file() else None
    sig = input_signature(inputs, {"params": P.to_dict(), "reference": reference_model, "sensitivity": sensitivity, "backbone_only": backbone_only,
                                   "row_labels": [{k: r.get(k) for k in ("cand_id", "receptor_chain", "designed_chain", "receptor_numbering")} for r in rows]})
    if not force and is_done(out, sig):
        log.info("evaluate early-filter: %s already done (signature match)", out)
        return 0
    started = utc_now_iso()
    bb: Any = None if backbone_only == "auto" else (backbone_only == "true")
    grid = P["early_filter.sensitivity"]
    settings: list[tuple[str, dict]] = [("default", {})]
    if sensitivity:
        for k, vals in grid.items():
            settings += [(f"early_filter.{k}={v}", {f"early_filter.{k}": v}) for v in vals]
    per_setting: dict[str, list[G.EarlyFilterResult]] = {name: [] for name, _ in settings}
    out_rows, fails = [], []
    for r in rows:
        base = {"cand_id": r.get("cand_id"), "prediction_id": r.get("prediction_id"), "structure_path": r["structure_path"]}
        if not Path(r["structure_path"]).is_file():
            fails.append({**base, "reason": "missing_structure_file", "detail": r["structure_path"]})
            continue
        ref_id = r.get("receptor_model_id") or reference_model
        cx = None
        try:
            ref = G.get_reference(ref_id)
            cx = G.load_complex(r["structure_path"], _chain_spec(r, "receptor"), _chain_spec(r, "designed"), reference=ref,
                                receptor_numbering=r.get("receptor_numbering") or "auto", backbone_only=bb, params=P,
                                design_first_residue=_int_or_none(r.get("design_first_residue")), design_last_residue=_int_or_none(r.get("design_last_residue")))
        except (G.GeometryError, ValueError, KeyError, OSError) as e:
            res = G.EarlyFilterResult("error", [f"unreadable:{type(e).__name__}"], {x: None for x in G.EARLY_REASONS}, {}, {}, error=str(e)[:300])
            for name, _ in settings:
                per_setting[name].append(res)
            fails.append({**base, "reason": type(e).__name__, "detail": str(e)[:500]})
            out_rows.append(_ef_row(base, res))
            continue
        for name, ov in settings:
            res = G.early_filter(cx, P, reference_model_id=ref_id, overrides=ov)
            per_setting[name].append(res)
            if name == "default":
                out_rows.append(_ef_row(base, res))
    write_tsv(out / "early_filter.tsv", _EF_COLS, out_rows)
    write_tsv(out / "failures.tsv", ["cand_id", "prediction_id", "structure_path", "reason", "detail"], fails)
    summ = {name: G.summarize_early_filter(rs) for name, rs in per_setting.items()}
    th = next((rs[0].thresholds for rs in per_setting.values() if rs and rs[0].thresholds), {})
    atomic_write_json(out / "early_filter_summary.json", {"schema": "early_filter_summary/v1", "reference_model": reference_model, "thresholds_default": th,
                                                         "summary_by_setting": summ,
                                                         "note": "screening conventions relative to the native pose, pending the control benchmark; acceptance rates "
                                                                 "diagnose systematic geometry failures and are not evidence of binding or activation"})
    write_manifest(out, task_id=f"evaluate_early_filter:{out.name}", command=sys.argv, inputs={"manifest": inputs["manifest"]},
                   outputs={"early_filter": out / "early_filter.tsv", "summary": out / "early_filter_summary.json"},
                   params={"reference": reference_model, "sensitivity": sensitivity, "params_digest": P.digest()}, exit_code=0, started=started,
                   finished=utc_now_iso(), extra=summ["default"])
    mark_done(out, sig, 0, note=json.dumps(summ["default"]["status"]))
    log.info("evaluate early-filter: %s -> %s", summ["default"]["status"], out)
    return 0


# ----------------------------------------------------------------------------------------------------------------------- fixtures command


def run_fixtures(out_dir: str | Path, *, fixtures_json: str | Path | None = None, ids: Sequence[str] | None = None, decoys: bool = True,
                 params: G.Params | None = None, force: bool = False) -> int:
    """Build the constructed analysis fixtures of fixtures.json (coordinates are built here, never stored) and measure each with the same
    measurement path as designs. Output: fixtures_geometry.tsv (+ validity columns) and fixture_validity.json."""
    P = params or G.load_params()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs, origin = G.load_fixture_records(fixtures_json)
    fj = Path(fixtures_json) if fixtures_json else (G.paths.PROCESSED / "controls" / "fixtures.json")
    sig = input_signature({"fixtures": fj if fj.exists() else None}, {"params": P.to_dict(), "ids": list(ids or []), "decoys": decoys})
    if not force and is_done(out, sig):
        log.info("evaluate fixtures: %s already done", out)
        return 0
    started = utc_now_iso()
    rows, validity, fails = [], {}, []
    for fx in recs:
        if ids and fx["fixture_id"] not in ids:
            continue
        if fx["family"] == "random_rigid_decoys" and not decoys:
            continue
        try:
            builds = G.build_random_decoys(fx, P) if fx["family"] == "random_rigid_decoys" else [G.build_fixture(fx, P, records=recs)]
        except (G.GeometryError, KeyError) as e:
            fails.append({"fixture_id": fx.get("fixture_id"), "reason": type(e).__name__, "detail": str(e)[:300]})
            continue
        for b in builds:
            ref = G.get_reference(b.record.get("source_model_id", "6X18_active"))
            res = G.measure_structure(b.complex, ref, P, chemistry=(b.complex.atom_mode == "all_atom"), backbone=(b.complex.atom_mode == "all_atom"))
            v = b.validity
            rows.append({"fixture_id": b.fixture_id, "family": b.family, "source_model_id": ref.model_id, "fixture_valid": b.valid,
                         "label": G.FIXTURE_LABEL, "fixture_min_ligand_receptor_distance_A": v["min_ligand_receptor_distance_A"],
                         "fixture_n_severe_overlap_pairs": v["n_severe_overlap_pairs"], "fixture_rmsd_to_native_A": v["rmsd_to_native_shared_atoms_A"],
                         **res.record})
            validity[b.fixture_id] = {**v, "family": b.family, "parameters": b.record.get("parameters")}
    cols = ["fixture_id", "family", "source_model_id", "fixture_valid", "label", "fixture_min_ligand_receptor_distance_A", "fixture_n_severe_overlap_pairs",
            "fixture_rmsd_to_native_A"] + G.COLUMN_ORDER
    write_tsv(out / "fixtures_geometry.tsv", cols, rows)
    atomic_write_json(out / "fixture_validity.json", {"label": G.FIXTURE_LABEL, "fixtures_origin": origin, "validity": validity, "failures": fails})
    atomic_write_json(out / "geometry_columns.json", columns_json(P))
    write_manifest(out, task_id=f"evaluate_fixtures:{out.name}", command=sys.argv, inputs={"fixtures": fj if fj.exists() else None},
                   outputs={"fixtures_geometry": out / "fixtures_geometry.tsv"}, params={"params_digest": P.digest(), "ids": list(ids or []), "decoys": decoys},
                   exit_code=0, started=started, finished=utc_now_iso(), extra={"n_fixtures": len(rows), "n_failed": len(fails), "origin": origin})
    mark_done(out, sig, 0, note=f"{len(rows)} fixtures measured")
    log.info("evaluate fixtures: %d measured (%d failed to build) -> %s", len(rows), len(fails), out)
    return 0


# ----------------------------------------------------------------------------------------------------------------------- CLI


def _cmd_geometry(a: argparse.Namespace) -> int:
    P = G.load_params(a.config) if a.config else G.load_params()
    if a.cutoff is not None:
        P = P.override(**{"contacts.cutoff_A": a.cutoff})
    if a.tip_length is not None:
        P = P.override(**{"segments.tip_length": a.tip_length})
    return run_geometry(a.structures, a.out, state=a.state, reference_model=a.reference_model, receptor_chain=a.receptor_chain, designed_chain=a.designed_chain,
                        params=P, sensitivity=a.sensitivity, force=a.force, write_mechanism=not a.no_mechanism)


def _cmd_early(a: argparse.Namespace) -> int:
    P = G.load_params(a.config) if a.config else G.load_params()
    return run_early_filter(a.structures, a.out, reference_model=a.reference_model, receptor_chain=a.receptor_chain, designed_chain=a.designed_chain, params=P,
                            sensitivity=a.sensitivity, force=a.force, backbone_only=a.backbone_only)


def _cmd_fixtures(a: argparse.Namespace) -> int:
    P = G.load_params(a.config) if a.config else G.load_params()
    return run_fixtures(a.out, fixtures_json=a.fixtures_json, ids=a.ids, decoys=not a.no_decoys, params=P, force=a.force)


def register(subparsers) -> None:
    p = subparsers.add_parser("evaluate", help="geometry / mechanism measurements, early geometric filter, constructed fixtures",
                              description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="evaluate_cmd", metavar="<what>")
    p.set_defaults(func=lambda a: (p.print_help(), 1)[1])

    def common(sp: argparse.ArgumentParser, structures: bool = True) -> None:
        if structures:
            sp.add_argument("--structures", required=True, help="manifest TSV/CSV, or a directory of mmCIF/PDB files")
            sp.add_argument("--receptor-chain", default=None, help="receptor chain name for rows without one (default: auto = best UniProt match)")
            sp.add_argument("--designed-chain", default=None, help="designed chain name for rows without one (default: the only other polymer chain)")
        sp.add_argument("--out", required=True, help="task output directory (manifest.json + DONE.json are written here)")
        sp.add_argument("--config", default=None, help="alternative geometry.yaml")
        sp.add_argument("--force", action="store_true", help="re-run even if DONE.json matches the inputs")

    g = sub.add_parser("geometry", help="per-structure geom_ columns, mechanism records, replicate aggregates")
    common(g)
    g.add_argument("--state", required=True, choices=sorted(DEFAULT_REFERENCE_BY_STATE), help="receptor state of the reference model(s); other states are failures, never pooled")
    g.add_argument("--reference-model", default=None, help="reference model_id for rows without receptor_model_id (default per state)")
    g.add_argument("--cutoff", type=float, default=None, help="contact cutoff override (A)")
    g.add_argument("--tip-length", type=int, default=None, help="tip length override (residues)")
    g.add_argument("--sensitivity", action="store_true", help="add geom_sens__* columns over the preregistered sensitivity grids")
    g.add_argument("--no-mechanism", action="store_true", help="skip the per-candidate mechanism-record JSON files (use for large screens; run again on the shortlist)")
    g.set_defaults(func=_cmd_geometry)

    e = sub.add_parser("early-filter", help="backbone-level geometric filter with named reasons and acceptance accounting")
    common(e)
    e.add_argument("--reference-model", default="6X18_active")
    e.add_argument("--backbone-only", choices=["true", "false", "auto"], default="true", help="treat designed chains as backbone-only (default for design-step outputs)")
    e.add_argument("--sensitivity", action="store_true", help="also report acceptance under the early_filter.sensitivity grid")
    e.set_defaults(func=_cmd_early)

    f = sub.add_parser("fixtures", help="build and measure the constructed analysis fixtures (not biological controls)")
    common(f, structures=False)
    f.add_argument("--fixtures-json", default=None)
    f.add_argument("--ids", nargs="*", default=None, help="restrict to these fixture ids")
    f.add_argument("--no-decoys", action="store_true", help="skip the 100 random rigid decoys")
    f.set_defaults(func=_cmd_fixtures)


if __name__ == "__main__":  # pragma: no cover
    from .cli import main

    raise SystemExit(main(["evaluate", *sys.argv[1:]]))

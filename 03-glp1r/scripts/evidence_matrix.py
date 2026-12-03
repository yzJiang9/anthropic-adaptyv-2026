#!/usr/bin/env python
"""evidence_matrix.py -- read-only evidence matrix of the GLP1R campaign (role B, 2026-10-14).

One row per  candidate x predictor x receptor model x terminal scenario x template mode  for every candidate that has started finalist-depth
evaluation (reports/finalist_coverage.tsv: finalist_status != not_started) plus the current top-N of ledger/rank_autopilot/ranking.parquet
(rank_position <= N, default 100).  The row separates "prediction finished" (ok rows) from "analysis finished" (rows with a geometry result)
and reports, per stratum, the medians of the confidence metrics and the pass fractions of the geometry criteria exactly as `rank.py` evaluates
them (`rank.terminal_replicate_arrays` on the thresholds of configs/geometry.yaml `criteria`; per-predictor criteria when the installed rank.py /
configs provide them, else the shared ones, labelled in column `criteria_set`).

This module only READS the project (ledger tables, ranking, coverage tables, runs/*/tasks/pred_*/predictions.tsv, runs/*/metrics/geom_*/ tables,
configs) and writes exactly two files (the matrix TSV and the markdown report) by atomic rename.  It makes no network call, never touches Slurm and
never calls ledger merge / rank / export.  Everything it prints is a computational screening measurement or a count, never experimental evidence.

    python scripts/evidence_matrix.py                       # writes reports/evidence_matrix.tsv and reports/evidence_matrix.md
    python scripts/evidence_matrix.py --root <sandbox> --out <dir>/m.tsv --md <dir>/m.md --top-n 100 --history-file notes.md
    python -c "import sys; sys.path.insert(0, 'scripts'); import evidence_matrix as E; res = E.build(E.Paths('/path/to/root'))"

Deterministic: the TSV depends only on the input files (sorted keys, fixed float format, no timestamps); the markdown additionally lists the input
fingerprints (sha256) so a run can be audited and reproduced.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import glob
import hashlib
import inspect
import json
import os
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True                      # a read-only tool must not write __pycache__ into the installed tree

import numpy as np
import pandas as pd

TOOL_VERSION = "1.0.0"
SCRIPT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOP_N = 100
PRED_BOLTZ2, PRED_AF2 = "boltz2", "af2_multimer_v3"
TEMPLATE_RTO = "receptor_template_only"
CANON_SCENARIOS = ("mature", "met_extended", "tag_adaptyv_cterm", "tag_adaptyv_cterm_met")
PRED_ORDER = (PRED_BOLTZ2, PRED_AF2)
OVERLAP_ID = "T_NO_SEVERE_OVERLAP"

GEOM_COLS = ["geom_contact_class", "geom_reverse_orientation", "geom_mem_atoms_exterior_n", "geom_n_severe_overlaps", "geom_tip_contact_fraction",
             "geom_tip_containment", "geom_n_design_residues", "geom_n_tag_residues"]
PRED_COLS = ["pred_iptm", "pred_ptm", "pred_ipsae", "pred_n_samples"]
ROW_COLS = ["prediction_id", "cand_id", "predictor", "model_id", "terminal_scenario", "template_mode", "seed", "run_id", "task_id"] + PRED_COLS
NUMERIC_GEOM = ["geom_mem_atoms_exterior_n", "geom_n_severe_overlaps", "geom_tip_contact_fraction", "geom_tip_containment", "geom_n_design_residues", "geom_n_tag_residues"]
NUMERIC_PRED = ["pred_iptm", "pred_ptm", "pred_ipsae", "pred_n_samples"]


# ------------------------------------------------------------------------------------------------------------------------------ paths / small helpers
@dataclasses.dataclass(frozen=True)
class Paths:
    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).resolve())

    runs = property(lambda s: s.root / "runs")
    ledger_predictions = property(lambda s: s.root / "ledger" / "predictions.parquet")
    ledger_candidates = property(lambda s: s.root / "ledger" / "candidates.parquet")
    ranking = property(lambda s: s.root / "ledger" / "rank_autopilot" / "ranking.parquet")
    coverage = property(lambda s: s.root / "reports" / "finalist_coverage.tsv")
    coverage_detail = property(lambda s: s.root / "reports" / "finalist_coverage_detail.tsv")
    predict_yaml = property(lambda s: s.root / "configs" / "predict.yaml")
    geometry_yaml = property(lambda s: s.root / "configs" / "geometry.yaml")
    ranking_yaml = property(lambda s: s.root / "configs" / "ranking.yaml")
    out_tsv = property(lambda s: s.root / "reports" / "evidence_matrix.tsv")
    out_md = property(lambda s: s.root / "reports" / "evidence_matrix.md")


def sha256_file(p: Path, chunk: int = 1 << 20) -> str | None:
    try:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(chunk), b""):
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None


def _isna(v: Any) -> bool:
    try:
        return v is None or bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("float64")


def _to_bool(s: pd.Series) -> pd.Series:
    def one(v: Any) -> Any:
        if _isna(v):
            return pd.NA
        t = str(v).strip().lower()
        return True if t in ("true", "1", "yes") else False if t in ("false", "0", "no") else pd.NA
    return pd.Series([one(v) for v in s], index=s.index, dtype="boolean")


def _read_tsv_cols(path: Path, cols: Sequence[str]) -> pd.DataFrame:
    """Read selected columns (those present) of a TSV as strings; an unreadable file gives an empty frame (reported by the caller)."""
    try:
        head = pd.read_csv(path, sep="\t", nrows=0).columns
        use = [c for c in cols if c in head]
        return pd.read_csv(path, sep="\t", usecols=use, dtype=str, keep_default_na=False)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=list(cols))


def second_predictor_basis(pcrit: Any, rank_report: Mapping[str, Any] | None) -> str:
    """Which criteria produced the ranking's second-predictor (AF2) label: see COLUMNS['terminal_second_predictor_criteria'].
    The hash of the predictor-criteria file recorded in the ranking report is compared with the installed file; no file installed = the shared criteria."""
    if pcrit is None:
        return "shared"
    if not isinstance(rank_report, Mapping) or not rank_report:
        return "unknown"
    rec = ((rank_report.get("terminal_robustness") or {}).get("predictor_criteria") or {}).get("sha256")
    return "predictor_specific" if (rec and rec == getattr(pcrit, "sha256", None)) else "shared_limit_not_valid_for_af2"


def _json(path: Path) -> dict:
    try:
        with open(path) as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def plan_kind(task_id: str) -> str:
    m = re.match(r"^pred_(?:b2|af2)_(.+)_s\d+_\d+$", str(task_id))
    plan = m.group(1) if m else str(task_id)
    if re.match(r"^ap(?:tri|scr|fin)[0-9a-f]{8}$", plan):
        return {"tri": "autopilot_triage", "scr": "autopilot_screen", "fin": "autopilot_finalist"}[plan[2:5]]
    if plan.startswith("af2breadth"):
        return "coordinator_af2_breadth"
    if plan.startswith("x1fuse"):
        return "x1fuse_workflow"
    return "other_plan"


# ------------------------------------------------------------------------------------------------------------------------------ required list
def finalist_required(pc: Mapping[str, Any]) -> dict:
    """Required (predictor, model, scenario, seed) rows of a finished finalist, derived from configs/predict.yaml `profiles.finalist` exactly like
    autopilot.finalist_required (Boltz-2: the profile's seeds; AF2: its first seed = one row per model and scenario). `screen` = rows the triage
    and screen profiles already give every promoted candidate (they do not count as deep checks)."""
    prof = pc["profiles"]["finalist"]
    pname = {"boltz2": PRED_BOLTZ2, "af2": PRED_AF2}
    req: dict[tuple, None] = OrderedDict()
    for alias in prof["predictors"]:
        seeds = [int(s) for s in (prof["boltz2"]["seeds"] if alias == "boltz2" else list(prof["af2"]["seeds"])[:1])]
        for m in prof["receptor_models"]:
            for sc in prof["scenarios"]:
                for sd in seeds:
                    req[(pname[alias], m, sc, sd)] = None
    screen: set[tuple] = set()
    for pn in ("triage", "screen"):
        p = pc["profiles"].get(pn) or {}
        if "boltz2" in (p.get("predictors") or []):
            screen |= {(PRED_BOLTZ2, m, sc, int(sd)) for m in p["receptor_models"] for sc in p["scenarios"] for sd in p["boltz2"]["seeds"]}
    return {"combos": list(req), "screen": screen, "models": list(prof["receptor_models"]), "scenarios": list(prof["scenarios"]),
            "per_group": Counter((c[0], c[1], c[2]) for c in req)}


# ------------------------------------------------------------------------------------------------------------------------------ criteria (rank.py)
def load_rank(root: Path):
    src = str(root / "src")
    if (root / "src" / "glp1r_design").is_dir() and src not in sys.path:
        sys.path.insert(0, src)
    from glp1r_design import rank as R                 # noqa: E402 - imported lazily so that `import evidence_matrix` is cheap
    from glp1r_design import schemas as S
    return R, S


@dataclasses.dataclass
class CriteriaSet:
    active: list                    # shared replicate criteria (rank.resolve_terminal_criteria on configs/geometry.yaml `criteria`), thresholds filled in
    blocking: list                  # reason codes when the shared criteria cannot be evaluated at all
    pcrit: Any                      # rank.PredictorCriteria (configs/predictor_criteria.yaml) or None = shared criteria for every predictor
    takes_pcrit: bool               # the installed rank.terminal_replicate_arrays accepts `predictor_criteria`


def build_criteria(R, S, P: Paths) -> tuple[dict, dict, CriteriaSet, dict]:
    """(cfg, colmap, CriteriaSet, info). The criteria are exactly those of rank.terminal_robustness: the shared criteria of configs/geometry.yaml, and, for a
    predictor that has an entry in `configs/predictor_criteria.yaml` (AF2 calibration, read through rank.load_predictor_criteria), the severe-overlap limit of the
    matched control condition (predictor, receptor model, terminal scenario): calibrated = that limit, domain_only = overlap informational (excluded from the
    joint), outside_domain / no_matched_controls = the replicate is not evaluable. Without the file (or an older rank.py) every predictor uses the shared criteria."""
    lay = S.Layout(P.root)
    cfg = R.load_config(lay)
    tcfg = R.terminal_cfg(cfg)
    colmap = R.terminal_colmap(cfg)
    geo, geo_sha, why = R.load_geometry_criteria(lay, tcfg.get("geometry_config"))
    active, dropped, blocking = R.resolve_terminal_criteria(tcfg, geo)
    loader = getattr(R, "load_predictor_criteria", None)
    pcrit = loader(lay, tcfg.get("predictor_criteria")) if (loader is not None and tcfg.get("predictor_criteria")) else None      # ConfigError stays loud, like in rank
    takes = "predictor_criteria" in inspect.signature(R.terminal_replicate_arrays).parameters
    gate2_limit = None
    for c in ((cfg.get("gates") or {}).get("gate2") or {}).get("criteria") or []:
        if c.get("id") == "G2_SEVERE_OVERLAP":
            gate2_limit = c.get("value")
    info = {"geometry_criteria": geo, "geometry_criteria_sha256": geo_sha, "geometry_criteria_unavailable": why, "gate2_overlap_limit": gate2_limit,
            "tcfg": {k: tcfg[k] for k in ("required_for_robust", "min_evaluable_replicates", "min_pass_fraction")},
            "predictor_criteria_path": tcfg.get("predictor_criteria"), "predictor_criteria_loaded": pcrit is not None, "rank_takes_predictor_criteria": takes,
            "predictor_criteria_sha256": getattr(pcrit, "sha256", None), "predictor_criteria_summary": (pcrit.summary() if pcrit is not None else None)}
    return cfg, colmap, CriteriaSet(active, blocking, pcrit, takes), info


# ------------------------------------------------------------------------------------------------------------------------------ disk scan
def scan_disk(P: Paths) -> dict:
    """Task states, ok/failed prediction rows and geometry tables found under runs/ (read-only)."""
    tasks: dict[tuple, dict] = {}
    pred_frames, geom_frames = [], []
    for jf in sorted(glob.glob(str(P.runs / "*" / "tasks" / "pred_*" / "job.json"))):
        td = Path(jf).parent
        run = td.parent.parent.name
        g = td.parent.parent / "metrics" / f"geom_{td.name}"
        gdone = _json(g / "DONE.json") if (g / "DONE.json").exists() else None
        tdone = _json(td / "DONE.json") if (td / "DONE.json").exists() else None
        # same acceptance as ledger.discover_tasks / evidence_dir_status: DONE.json with exit code 0, no FAILED.json, manifest.json present (inputs verifiable);
        # a DONE.json without manifest.json (hand-made test fixtures) is NOT a finished task and its rows are ignored (counted in `ignored_no_manifest`)
        st = {"done": bool(tdone is not None and tdone.get("exit_code") == 0 and (td / "manifest.json").exists()), "summary": (td / "run_task_summary.json").exists(),
              "failed": (td / "FAILED.json").exists(), "ignored_no_manifest": bool(tdone is not None and tdone.get("exit_code") == 0 and not (td / "manifest.json").exists()),
              "pruned": (td / "PRUNED.json").exists(), "has_predictions": (td / "predictions.tsv").exists(), "geom_dir": g.is_dir(),
              "geom_done": bool(gdone is not None and gdone.get("exit_code") == 0 and not (g / "FAILED.json").exists() and (g / "manifest.json").exists()),
              "kind": plan_kind(td.name)}
        st["geom_stale"] = False
        if st["geom_done"] and (g / "manifest.json").exists() and (g / "manifest.tsv").exists():          # the ledger ignores a geometry table whose recorded manifest hash no longer matches
            rec = (((_json(g / "manifest.json").get("inputs") or {}).get("manifest")) or {}).get("sha256")
            st["geom_stale"] = bool(rec) and rec != sha256_file(g / "manifest.tsv")
        tasks[(run, td.name)] = st
        if st["has_predictions"]:
            d = _read_tsv_cols(td / "predictions.tsv", ROW_COLS[:7] + ["status", "failure_reason", "sequence"] + PRED_COLS)
            if len(d):
                d["run_id"], d["task_id"] = run, td.name
                d["_task_finished"] = bool(st["done"] and not st["failed"])
                pred_frames.append(d)
        if st["geom_done"] and (g / "geom_structures.tsv").exists():
            d = _read_tsv_cols(g / "geom_structures.tsv", ["prediction_id"] + GEOM_COLS)
            if len(d):
                d["_geom_run"], d["_geom_task"] = run, td.name
                geom_frames.append(d)
    pred = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame(columns=ROW_COLS + ["status", "failure_reason", "_task_finished"])
    geom = pd.concat(geom_frames, ignore_index=True) if geom_frames else pd.DataFrame(columns=["prediction_id"] + GEOM_COLS)
    seq_len: dict[str, int] = {}
    if len(pred) and "sequence" in pred.columns:
        for cid, sq in zip(pred["cand_id"], pred["sequence"]):
            if isinstance(sq, str) and sq:
                seq_len[cid] = len(sq)
    return {"tasks": tasks, "pred": pred.drop(columns=["sequence"], errors="ignore"), "geom": geom, "seq_len": seq_len}


def _type_geom(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for c in NUMERIC_GEOM:
        if c in d.columns:
            d[c] = _num(d[c])
    if "geom_reverse_orientation" in d.columns:
        d["geom_reverse_orientation"] = _to_bool(d["geom_reverse_orientation"])
    if "geom_contact_class" in d.columns:
        d["geom_contact_class"] = d["geom_contact_class"].replace("", np.nan)
    return d


# ------------------------------------------------------------------------------------------------------------------------------ union rows
def ledger_dropped_tasks(P: Paths) -> set:
    """(run_id, task_id) of tasks whose prediction rows the ledger merge DROPPED by design ("refer to sequences absent from the design records"), from the warnings
    in ledger/ledger_state.json. Their rows can have a geometry table on disk without ever reaching the ledger: that is not a geometry or merge-lag gap."""
    f = P.root / "ledger" / "ledger_state.json"
    out: set = set()
    try:
        warns = _json(f).get("warnings") or []
    except Exception:                                           # noqa: BLE001
        return out
    pat = re.compile(r"^(?P<run>[^/\s]+)/(?P<task>[^:\s]+): \d+ prediction row\(s\) refer to sequences absent from the design records; dropped")
    for w in warns:
        m = pat.match(str(w))
        if m:
            out.add((m["run"], m["task"]))
    return out


def build_rows(P: Paths, disk: dict | None) -> tuple[pd.DataFrame, dict]:
    """Union of the merged ledger (ok rows) and the on-disk task tables (ok rows of finished tasks), one row per prediction_id (the ledger copy wins,
    as does the last on-disk copy otherwise; a prediction_id can exist in several tasks). Geometry comes from the ledger row if it has one, else from
    the geometry tables on disk (`geom_disk_only`)."""
    cols = ROW_COLS + GEOM_COLS
    L = pd.read_parquet(P.ledger_predictions, columns=[c for c in cols + ["status"] if c != "x"]) if P.ledger_predictions.exists() else pd.DataFrame(columns=cols + ["status"])
    L = L[L["status"] == "ok"].drop(columns=["status"]).copy()
    L["seed"] = _num(L["seed"])
    L = _type_geom(L)
    for c in NUMERIC_PRED:
        L[c] = _num(L[c])
    L["in_ledger"] = True
    L["geom_in_ledger"] = L["geom_contact_class"].notna()
    info = {"ledger_rows_ok": int(len(L))}
    if disk is None:
        L["geom_disk_only"] = False
        L["ledger_dropped"] = False
        return L.reset_index(drop=True), {**info, "disk": False}
    dp = disk["pred"]
    okd = dp[(dp["status"] == "ok") & dp["_task_finished"]].drop(columns=["status", "failure_reason", "_task_finished"]).copy() if len(dp) else dp
    okd = okd.drop_duplicates("prediction_id", keep="last") if len(okd) else okd
    for c in ("seed",) + tuple(NUMERIC_PRED):
        if c in okd.columns:
            okd[c] = _num(okd[c])
    extra = okd[~okd["prediction_id"].isin(L["prediction_id"])].copy() if len(okd) else okd
    info["disk_ok_rows_not_in_ledger"] = int(len(extra))
    for c in GEOM_COLS:
        extra[c] = np.nan if c in NUMERIC_GEOM else None
    extra["in_ledger"], extra["geom_in_ledger"] = False, False
    U = pd.concat([L, extra[L.columns.intersection(extra.columns).tolist()]], ignore_index=True) if len(extra) else L.copy()
    U = _type_geom(U)
    U["in_ledger"] = U["in_ledger"].fillna(False).astype(bool)
    U["geom_in_ledger"] = U["geom_in_ledger"].fillna(False).astype(bool)
    dg = disk["geom"]
    U["geom_disk_only"] = False
    if len(dg):
        dg = _type_geom(dg.drop_duplicates("prediction_id", keep="last").set_index("prediction_id"))
        need = U["geom_contact_class"].isna() & U["prediction_id"].isin(dg.index)
        if need.any():
            sub = dg.loc[U.loc[need, "prediction_id"].to_numpy()]
            for c in GEOM_COLS:
                if c in sub.columns:
                    U.loc[need, c] = sub[c].to_numpy() if c != "geom_reverse_orientation" else sub[c].astype("boolean").to_numpy()
            U.loc[need & U["geom_contact_class"].notna(), "geom_disk_only"] = True
        U = _type_geom(U)
    info["disk"] = True
    dropped = ledger_dropped_tasks(P)
    U["ledger_dropped"] = [(not il) and ((r, t) in dropped) for il, r, t in zip(U["in_ledger"], U["run_id"], U["task_id"])]
    return U.reset_index(drop=True), info


# ------------------------------------------------------------------------------------------------------------------------------ criteria arrays
def add_criteria_columns(U: pd.DataFrame, R, cfg: dict, colmap: dict, cs: CriteriaSet, seq_len: Mapping[str, int], gate2_limit: float | None, shared_overlap_limit: float | None) -> dict:
    """Row-level indicator columns `_e_<ID>` (evaluable) and `_p_<ID>` (passes) for every criterion, the joint `J` (rank's crit_TERM: Kleene all over the
    criteria + added-residue mask check + predictor-specific calibration status), the DIAGNOSTIC joint without the overlap criterion `JX`, and the gate-2 overlap
    test `G2`. Also `_pc_status` / `_overlap_limit` (the severe-overlap limit applied to the row: shared, calibrated per predictor, or blank = not calibrated)."""
    ids = [c["id"] for c in cs.active]
    for k in ids + ["J", "JX", "G2"]:
        U[f"_e_{k}"] = False
        U[f"_p_{k}"] = False
    U["_pc_status"] = ""
    U["_overlap_limit"] = np.nan if shared_overlap_limit is None else float(shared_overlap_limit)
    if cs.pcrit is not None:
        trip = U[["predictor", "model_id", "terminal_scenario"]].drop_duplicates()
        for p, m, sc in zip(trip["predictor"], trip["model_id"], trip["terminal_scenario"]):
            if cs.pcrit.has(p):
                ent = cs.pcrit.entry(p, m, sc)
                sel = (U["predictor"] == p) & (U["model_id"] == m) & (U["terminal_scenario"] == sc)
                U.loc[sel, "_pc_status"] = ent["status"]
                U.loc[sel, "_overlap_limit"] = float(ent["max_severe_overlaps"]) if ent.get("max_severe_overlaps") is not None else np.nan
    if cs.blocking or not cs.active:
        return {"criteria_ids": ids}
    sub = U
    arrs = R.terminal_replicate_arrays(sub, seq_len, cfg, cs.active, cs.pcrit) if cs.takes_pcrit else R.terminal_replicate_arrays(sub, seq_len, cfg, cs.active)
    mask = arrs["crit_TMASK"]
    for c in cs.active:
        a = arrs[f"crit_{c['id']}"]
        U[f"_e_{c['id']}"] = a != -1
        U[f"_p_{c['id']}"] = a == 1
    j = arrs["crit_TERM"]
    U["_e_J"], U["_p_J"] = j != -1, j == 1
    rest = [c for c in cs.active if c["id"] != OVERLAP_ID]
    if rest and len(rest) != len(cs.active):
        jx = R.kleene_all([arrs[f"crit_{c['id']}"] for c in rest], [bool(c.get("required", True)) for c in rest])
        jx = np.where(mask == 1, jx, -1)
        if "crit_TERM_CAL" in arrs:                                       # conditions that are not evaluable for lack of calibration are not evaluable for the diagnostic either
            jx = np.where(arrs["crit_TERM_CAL"] == -1, -1, jx)
        U["_e_JX"], U["_p_JX"] = jx != -1, jx == 1
    if gate2_limit is not None:
        n = U["geom_n_severe_overlaps"]
        U["_e_G2"] = n.notna()
        U["_p_G2"] = n.notna() & (n <= float(gate2_limit))
    return {"criteria_ids": ids}


# ------------------------------------------------------------------------------------------------------------------------------ causes of missing geometry
def classify_gap(row: Mapping[str, Any], tasks: Mapping[tuple, dict]) -> str:
    st = tasks.get((row["run_id"], row["task_id"]))
    if st is None:
        return "task_dir_missing"
    if st["pruned"] and not st["geom_done"]:
        return "pruned_without_geometry"
    if not st["done"] or st["failed"]:
        return "ok_row_in_unfinished_or_failed_task"
    if st["geom_done"]:
        return "geometry_done_but_row_not_measured"
    if st["geom_dir"]:
        return "geometry_dir_incomplete"
    return "geometry_not_run_task_finished:" + st["kind"]


# ------------------------------------------------------------------------------------------------------------------------------ build
COLUMNS: "OrderedDict[str, str]" = OrderedDict([
    ("cand_id", "Candidate id (sequence identity; G1R-<family>-<hash12>)."),
    ("predictor", "Prediction backend. `boltz2` = principal predictor (forced receptor template); `af2_multimer_v3` = independent-family stratum (receptor template only, no MSA). Strata are never pooled."),
    ("receptor_model", "Receptor model id (e.g. 6X18_active). One row per model: receptor models are separate strata here."),
    ("terminal_scenario", "Terminal-processing scenario (mature, met_extended, tag_adaptyv_cterm, tag_adaptyv_cterm_met). Never pooled."),
    ("template_mode", "Template mode (all current rows: receptor_template_only)."),
    ("required_in_finalist", "true when this (predictor, model, scenario) is part of the finalist required list (configs/predict.yaml profiles.finalist), else false (extra evidence)."),
    ("n_required_rows", "Rows the finalist list requires in this stratum (Boltz-2: 5 seeds; AF2: 1 row, whose five parameter sets are inside the row); blank when not required."),
    ("n_ok_rows", "Prediction rows with status ok (union of the merged ledger and the on-disk task tables of finished tasks, one per prediction_id). PREDICTION finished."),
    ("n_ok_rows_in_ledger", "Of n_ok_rows, rows already present in ledger/predictions.parquet (the rest is ledger merge lag)."),
    ("n_rows_with_geometry", "Of n_ok_rows, rows with a geometry result (a measured geom_* record in the ledger or in a finished geometry table on disk). ANALYSIS finished. A missing result is never read as a failure."),
    ("n_rows_geometry_in_ledger", "Of n_rows_with_geometry, rows whose geometry is already in the ledger (the rest exists on disk only: ledger merge lag)."),
    ("n_ok_rows_without_geometry", "n_ok_rows - n_rows_with_geometry: finished predictions that have not been analysed yet (causes: column geometry_gap_causes)."),
    ("n_seeds", "Distinct seeds among the ok rows (Boltz-2: seeds 10-15; AF2: 1)."),
    ("seeds_ok", "Seeds with an ok row, ';'-separated."),
    ("n_required_ok", "Required rows (finalist list, seed-specific) of this stratum that have an ok row."),
    ("n_required_ok_with_geometry", "Required rows with an ok row AND a geometry result."),
    ("n_required_not_ok", "Required rows of this stratum WITHOUT an ok row (queued/running, planned, failed or never planned; see cov_* for which)."),
    ("n_samples_median", "Median number of model samples inside one row (Boltz-2: 5 diffusion samples, rank 0 kept; AF2: 5 parameter sets, best kept)."),
    ("median_iptm", "Median pred_iptm over the ok rows. Descriptive only: predictor-returned over the whole modelled complex (tags included), not a validated activation predictor, not comparable across predictors."),
    ("median_ptm", "Median pred_ptm over the ok rows (same caveat)."),
    ("median_ipsae", "Median pred_ipsae (designed tokens only, min of both directions, cutoff 15 A) over the ok rows with a value."),
    ("n_ipsae", "Number of ok rows with a pred_ipsae value (AF2 rows may lack it)."),
    ("criteria_set", "Criteria set applied to this stratum: `shared` = configs/geometry.yaml `criteria` (the severe-overlap limit calibrated on Boltz-2 positive controls); `per_predictor:<status>` = configs/predictor_criteria.yaml entry of (predictor, receptor model, scenario): calibrated (overlap limit from matched controls of that predictor), domain_only (overlap informational, excluded from the joint), outside_domain / no_matched_controls (replicates NOT evaluable: neither pass nor failure)."),
    ("overlap_limit", "Severe-overlap limit applied to this stratum (number); blank = no calibrated limit (informational or not evaluable, see criteria_set)."),
    ("n_eval_joint", "Rows with a geometry result that are evaluable for the joint criterion (rank crit_TERM: all required criteria non-null, the added-residue mask verified, and the stratum calibrated for this predictor; 0 for outside_domain / no_matched_controls strata)."),
    ("n_pass_joint", "Rows passing ALL criteria together (the replicate-level criteria of rank.terminal_robustness: T_DUAL, T_FORWARD, T_NO_EXTERIOR, T_NO_SEVERE_OVERLAP, T_TIP_CONTACT_FRACTION, T_TIP_CONTAINMENT)."),
    ("frac_pass_joint", "n_pass_joint / n_eval_joint; blank when n_eval_joint = 0 (never 0 by default). A descriptive screening fraction, not a binding or activation rate."),
    ("frac_pass_T_DUAL", "Fraction of evaluable geometry rows with contact class = require_contact_class (dual)."),
    ("frac_pass_T_FORWARD", "Fraction with forward (not reversed) orientation."),
    ("frac_pass_T_NO_EXTERIOR", "Fraction with at most max_exterior_atoms atoms classified membrane-facing exterior."),
    ("frac_pass_T_NO_SEVERE_OVERLAP", "Fraction with at most `overlap_limit` severe heavy-atom overlaps (shared limit = Boltz-2 controls; AF2 strata use the limit of the matched AF2 control condition when calibrated; blank when informational / not evaluable)."),
    ("frac_pass_T_TIP_CONTACT_FRACTION", "Fraction with tip contact fraction >= min_tip_contact_fraction."),
    ("frac_pass_T_TIP_CONTAINMENT", "Fraction with tip containment >= min_tip_containment."),
    ("frac_pass_joint_without_overlap", "DIAGNOSTIC (not a criterion, never a gate): joint pass fraction when T_NO_SEVERE_OVERLAP is left out; blank for strata that are not evaluable for lack of calibration."),
    ("median_severe_overlaps", "Median geom_n_severe_overlaps over rows with a geometry result."),
    ("frac_severe_overlap_le_gate2", "Fraction of rows with severe overlaps <= the ranking gate-2 limit (configs/ranking.yaml G2_SEVERE_OVERLAP; control-derived on Boltz-2)."),
    ("geometry_state", "complete = every ok row has a geometry result; partial = some; none = ok rows but no geometry result; no_ok_rows = the stratum has no ok row."),
    ("geometry_gap_causes", "Causes of ok rows without geometry, `cause:count` ';'-separated (geometry_not_run_task_finished:<plan kind> = finished task whose geometry/finalise step has not run; pruned_without_geometry; geometry_dir_incomplete; ...)."),
    ("n_failed_rows_disk", "Rows with status != ok in the on-disk prediction tables of this stratum (execution failures; never non-binders). Tasks that failed before writing a table are only visible in the cov_* columns."),
    ("cov_done", "Autopilot coverage detail (reports/finalist_coverage_detail.tsv): required rows done; blank when the candidate is not in the coverage table or the stratum is not required."),
    ("cov_running", "Coverage detail: required rows queued/running."),
    ("cov_planned", "Coverage detail: required rows planned, not yet submitted."),
    ("cov_failed", "Coverage detail: required rows whose finished task failed with attempts left."),
    ("cov_failed_terminal", "Coverage detail: required rows whose retry budget is exhausted (needs an operator; infrastructure faults are not molecular failures)."),
    ("cov_missing", "Coverage detail: required rows of a candidate not admitted to finalist evaluation yet."),
    ("required_cell_state", "Stratum state against the finalist list: complete (all required rows ok with geometry), ok_geometry_pending (all ok, some without geometry), partial, absent (no required row ok); blank when not required."),
    ("family", "Candidate family (ledger id_family)."),
    ("seq_length", "Designed sequence length (aa)."),
    ("root_lineage", "Root generation lineage: gen_root_lineage_id (stage-1 tip of a staged chain) when present, else id_primary_lineage_id. Staged chains of one tip share it; count independent roots with this column, not sequences."),
    ("cluster_lineage", "The ranker's lineage cluster label (rank_cluster_lineage) used for the diversity cap."),
    ("pose_group", "Pose-group cluster id (clu_pose_group) of the principal stratum."),
    ("rank_position", "Position in the autopilot ranking (mechanism_hypothesis; an exploration order, not a submission list); blank = not ranked (not gated in)."),
    ("pareto_layer", "1-based non-dominated layer of the ranker (1 = first front; layers are numbered per ranker group)."),
    ("rank_status", "Ranker status (gated_in, insufficient_evidence, rejected_gate2, failed_gate3)."),
    ("novelty_status", "Internal novelty assessment under policy glp1r_faq8_2026_10_13: computational_review_cleared / review_required / rejected / not_screened (not an organiser decision)."),
    ("terminal_robustness", "Ranking column rev_terminal_robustness (principal predictor, scenarios never pooled): robust / partial / fragile / not_evaluated. Computed at the last merge+rank, so it does not include geometry completed afterwards."),
    ("terminal_second_predictor", "Ranking column rev_terminal_second_predictor (AF2 as a separate stratum, policy report_only): fragile / partial / robust / not_evaluated / not_present, copied as the ranking wrote it. It is a valid statement about AF2 only where `terminal_second_predictor_criteria` = predictor_specific; where that column says shared_limit_not_valid_for_af2 the label was computed with the Boltz-2-derived severe-overlap limit, which is not calibrated for AF2 (reports/af2_calibration.md): do not cite it as evidence about a candidate."),
    ("terminal_second_predictor_criteria", "Criteria basis of the ranking's AF2 label (same value for every row of a candidate): predictor_specific = the ranking was computed with the installed configs/predictor_criteria.yaml (same sha256); shared_limit_not_valid_for_af2 = the predictor-criteria file is installed but the ranking was computed without it (e.g. by an autopilot that has not been restarted with the new rank.py); shared = no predictor-criteria file is installed; unknown = the ranking report is missing or unreadable."),
    ("finalist_status", "Autopilot coverage status: finalist_complete / in_flight / gaps_open / blocked_failed / not_started; blank when the candidate is not in the coverage table."),
    ("scope_reason", "Why the candidate is in this matrix: finalist_started, top_N or both."),
    ("n_required_total", "Rows in the finalist required list (96 = Boltz-2 4 models x 4 scenarios x 5 seeds + AF2 4 x 4 x 1)."),
    ("cand_n_required_ok", "Candidate level: required rows (of n_required_total) with an ok row, over all strata."),
    ("cand_n_required_ok_with_geometry", "Candidate level: required rows with an ok row AND a geometry result, over all strata."),
    ("evidence_depth", "complete = all required rows ok AND with geometry (union of ledger and disk); partial = at least one ok row beyond the triage/screen set (Boltz-2, 6X18_active, mature/met_extended, seeds 10-13) but not complete; minimal = only triage/screen rows; none = no ok row."),
    ("evidence_depth_ledger", "Same rule on the merged ledger only (what the ranker sees); differs from evidence_depth by ledger merge lag."),
])


def _frac(p: pd.Series, e: pd.Series) -> pd.Series:
    return (p / e.where(e > 0)).astype("float64")


def _join_causes(series: pd.Series) -> str:
    c = Counter(x for x in series if x)
    return ";".join(f"{k}:{v}" for k, v in sorted(c.items()))


def depth_table(U: pd.DataFrame, req: dict, ledger_only: bool) -> pd.DataFrame:
    """Per candidate: n ok rows, n required ok, n required ok with geometry, evidence depth (see COLUMNS['evidence_depth'])."""
    d = U[U["in_ledger"]] if ledger_only else U
    hasg = d["geom_in_ledger"] if ledger_only else d["geom_contact_class"].notna()
    key = list(zip(d["predictor"], d["model_id"], d["terminal_scenario"], d["seed"].fillna(-1).astype(int)))
    reqset = set(req["combos"])
    isreq = pd.Series([k in reqset for k in key], index=d.index) & (d["template_mode"] == TEMPLATE_RTO)
    isscreen = pd.Series([k in req["screen"] or (k[0] == PRED_BOLTZ2 and k[1] == "6X18_active" and k[2] == "mature" and k[3] == 10) for k in key], index=d.index)
    t = pd.DataFrame({"cand_id": d["cand_id"], "ok": 1, "req_ok": isreq.astype(int), "req_ok_g": (isreq & hasg).astype(int), "deep": (~isscreen).astype(int)})
    g = t.groupby("cand_id", sort=True).sum()
    n_req = len(req["combos"])
    g["depth"] = np.where(g["req_ok_g"] >= n_req, "complete", np.where(g["deep"] > 0, "partial", np.where(g["ok"] > 0, "minimal", "none")))
    return g


def build(P: Paths, top_n: int = DEFAULT_TOP_N, use_disk: bool = True) -> dict:
    import yaml

    R, S = load_rank(P.root)
    with open(P.predict_yaml) as fh:
        pc = yaml.safe_load(fh)
    req = finalist_required(pc)
    cand = pd.read_parquet(P.ledger_candidates, columns=["cand_id", "id_family", "seq_length", "gen_root_lineage_id", "id_primary_lineage_id", "clu_pose_group",
                                                         "nov_eligibility_review", "nov_policy_id"])
    rk = pd.read_parquet(P.ranking, columns=["cand_id", "rank_position", "rank_pareto_front", "rank_status", "rank_cluster_lineage", "rev_terminal_robustness",
                                             "rev_terminal_second_predictor", "rev_novelty_resolved"])
    rank_report = _json(P.ranking.parent / "ranking_report.json") if (P.ranking.parent / "ranking_report.json").exists() else None
    cov = pd.read_csv(P.coverage, sep="\t", dtype=str, keep_default_na=False) if P.coverage.exists() else pd.DataFrame(columns=["cand_id", "finalist_status"])
    covd = pd.read_csv(P.coverage_detail, sep="\t", dtype=str, keep_default_na=False) if P.coverage_detail.exists() else pd.DataFrame()
    # ----- scope
    started = cov.loc[cov["finalist_status"].ne("not_started") & cov["finalist_status"].ne(""), "cand_id"] if len(cov) else pd.Series(dtype=str)
    ranked = rk[rk["rank_position"].notna()].sort_values(["rank_position", "cand_id"])
    top = ranked.head(top_n)["cand_id"]
    scope = sorted(set(started) | set(top))
    s_set, t_set = set(started), set(top)
    why = {c: ("both" if (c in s_set and c in t_set) else "finalist_started" if c in s_set else f"top_{top_n}") for c in scope}
    # ----- rows
    disk = scan_disk(P) if use_disk else None
    U, rinfo = build_rows(P, disk)
    seq_len = dict(disk["seq_len"]) if disk else {}                        # fallback for candidates newer than the last ledger merge (designed sequence length from the task tables)
    seq_len.update({r.cand_id: int(r.seq_length) for r in cand.itertuples() if not _isna(r.seq_length)})
    cfg, colmap, crit, cinfo = build_criteria(R, S, P)
    shared_lim = (cinfo["geometry_criteria"] or {}).get("max_severe_overlaps")
    add_criteria_columns(U, R, cfg, colmap, crit, seq_len, cinfo["gate2_overlap_limit"], shared_lim)
    # ----- causes
    tasks = disk["tasks"] if disk else {}
    U["_gap"] = ""
    nog = U["geom_contact_class"].isna()
    if nog.any():
        U.loc[nog, "_gap"] = [classify_gap(r, tasks) for r in U.loc[nog, ["run_id", "task_id"]].to_dict("records")] if tasks else "no_disk_scan"
    # ----- candidate depth (all candidates)
    dep = depth_table(U, req, ledger_only=False)
    depl = depth_table(U, req, ledger_only=True)
    # ----- failed rows on disk
    failed_disk = pd.DataFrame()
    if disk is not None and len(disk["pred"]):
        dp = disk["pred"]
        fl = dp[(dp["status"] != "ok") & dp["_task_finished"]]
        if len(fl):
            failed_disk = fl.groupby(["cand_id", "predictor", "model_id", "terminal_scenario", "template_mode"]).size().rename("n_failed_rows_disk")
    # ----- stratum table
    keys = ["cand_id", "predictor", "model_id", "terminal_scenario", "template_mode"]
    S0 = U[U["cand_id"].isin(scope)].copy()
    reqset = set(req["combos"])
    S0["_req"] = pd.Series([(p, m, s, int(sd) if not _isna(sd) else -1) in reqset for p, m, s, sd in zip(S0["predictor"], S0["model_id"], S0["terminal_scenario"], S0["seed"])],
                           index=S0.index, dtype=bool) & (S0["template_mode"] == TEMPLATE_RTO)
    S0["_ok"] = 1
    S0["_hg"] = S0["geom_contact_class"].notna().astype(int)
    S0["_lg"] = S0["geom_in_ledger"].astype(int)
    S0["_il"] = S0["in_ledger"].astype(int)
    S0["_reqok"] = S0["_req"].astype(int)
    S0["_reqokg"] = (S0["_req"] & S0["geom_contact_class"].notna()).astype(int)
    ind = [c for c in S0.columns if c.startswith(("_e_", "_p_"))]
    agg = S0.groupby(keys, sort=True)[["_ok", "_hg", "_lg", "_il", "_reqok", "_reqokg"] + ind].sum()
    med = S0.groupby(keys, sort=True).agg(median_iptm=("pred_iptm", "median"), median_ptm=("pred_ptm", "median"), median_ipsae=("pred_ipsae", "median"),
                                          n_ipsae=("pred_ipsae", "count"), n_samples_median=("pred_n_samples", "median"), n_seeds=("seed", "nunique"))
    seeds = S0.groupby(keys, sort=True)["seed"].apply(lambda s: ";".join(str(int(x)) for x in sorted(s.dropna().unique())))
    ovl = S0[S0["geom_contact_class"].notna()].groupby(keys, sort=True)["geom_n_severe_overlaps"].median().rename("median_severe_overlaps")
    gaps = S0[S0["_gap"] != ""].groupby(keys, sort=True)["_gap"].apply(_join_causes).rename("geometry_gap_causes")
    T = agg.join(med).join(seeds.rename("seeds_ok")).join(ovl).join(gaps)
    if len(failed_disk):
        T = T.join(failed_disk)
    # required groups with no row at all
    full = pd.MultiIndex.from_tuples([(c, p, m, s, TEMPLATE_RTO) for c in scope for (p, m, s) in sorted(req["per_group"], key=lambda k: (PRED_ORDER.index(k[0]), req["models"].index(k[1]), CANON_SCENARIOS.index(k[2]) if k[2] in CANON_SCENARIOS else 99))], names=keys)
    T = T.reindex(T.index.union(full))
    T = T.reset_index()
    T["n_ok_rows"] = T["_ok"].fillna(0).astype(int)
    T["n_ok_rows_in_ledger"] = T["_il"].fillna(0).astype(int)
    T["n_rows_with_geometry"] = T["_hg"].fillna(0).astype(int)
    T["n_rows_geometry_in_ledger"] = T["_lg"].fillna(0).astype(int)
    T["n_ok_rows_without_geometry"] = T["n_ok_rows"] - T["n_rows_with_geometry"]
    T["n_seeds"] = T["n_seeds"].fillna(0).astype(int)
    T["seeds_ok"] = T["seeds_ok"].fillna("")
    pg = T.apply(lambda r: req["per_group"].get((r["predictor"], r["model_id"], r["terminal_scenario"])) if r["template_mode"] == TEMPLATE_RTO else None, axis=1)
    T["required_in_finalist"] = pg.notna().map({True: "true", False: "false"})
    T["n_required_rows"] = pd.to_numeric(pg, errors="coerce")
    T["stratum_n_required_ok"] = T["_reqok"].fillna(0).astype(int)
    T["stratum_n_required_ok_g"] = T["_reqokg"].fillna(0).astype(int)
    def _crit_label(p: str, m: str, sc: str) -> tuple[str, float]:
        if crit.pcrit is not None and crit.pcrit.has(p):
            ent = crit.pcrit.entry(p, m, sc)
            lim = ent.get("max_severe_overlaps")
            return "per_predictor:" + ent["status"], (float(lim) if lim is not None else np.nan)
        return "shared", (float(shared_lim) if shared_lim is not None else np.nan)

    lab = [_crit_label(p, m, sc) for p, m, sc in zip(T["predictor"], T["model_id"], T["terminal_scenario"])]
    T["criteria_set"] = [x[0] for x in lab]
    T["overlap_limit"] = [x[1] for x in lab]
    T["n_eval_joint"] = T["_e_J"].fillna(0).astype(int)
    T["n_pass_joint"] = T["_p_J"].fillna(0).astype(int)
    T["frac_pass_joint"] = _frac(T["n_pass_joint"], T["n_eval_joint"])
    for cid in ("T_DUAL", "T_FORWARD", "T_NO_EXTERIOR", "T_NO_SEVERE_OVERLAP", "T_TIP_CONTACT_FRACTION", "T_TIP_CONTAINMENT"):
        if f"_e_{cid}" in T.columns:
            T[f"frac_pass_{cid}"] = _frac(T[f"_p_{cid}"].fillna(0), T[f"_e_{cid}"].fillna(0))
        else:
            T[f"frac_pass_{cid}"] = np.nan
    T["frac_pass_joint_without_overlap"] = _frac(T["_p_JX"].fillna(0), T["_e_JX"].fillna(0)) if "_e_JX" in T.columns else np.nan
    T["frac_severe_overlap_le_gate2"] = _frac(T["_p_G2"].fillna(0), T["_e_G2"].fillna(0)) if "_e_G2" in T.columns else np.nan
    T["geometry_state"] = np.where(T["n_ok_rows"] == 0, "no_ok_rows", np.where(T["n_rows_with_geometry"] == T["n_ok_rows"], "complete", np.where(T["n_rows_with_geometry"] > 0, "partial", "none")))
    T["geometry_gap_causes"] = T["geometry_gap_causes"].fillna("")
    if "n_failed_rows_disk" not in T.columns:
        T["n_failed_rows_disk"] = 0
    T["n_failed_rows_disk"] = T["n_failed_rows_disk"].fillna(0).astype(int)
    # coverage detail
    if len(covd):
        cd = covd.rename(columns={"model_id": "model_id", "scenario": "terminal_scenario"})
        cd = cd.rename(columns={"done": "cov_done", "running": "cov_running", "planned": "cov_planned", "failed": "cov_failed", "failed_terminal": "cov_failed_terminal", "missing": "cov_missing"})
        cd = cd[["cand_id", "predictor", "model_id", "terminal_scenario", "cov_done", "cov_running", "cov_planned", "cov_failed", "cov_failed_terminal", "cov_missing"]]
        for c in cd.columns[4:]:
            cd[c] = pd.to_numeric(cd[c], errors="coerce")
        T = T.merge(cd, on=["cand_id", "predictor", "model_id", "terminal_scenario"], how="left")
        T.loc[T["required_in_finalist"] != "true", [c for c in T.columns if c.startswith("cov_")]] = np.nan
    else:
        for c in ("cov_done", "cov_running", "cov_planned", "cov_failed", "cov_failed_terminal", "cov_missing"):
            T[c] = np.nan
    state = np.where(T["required_in_finalist"] != "true", "", np.where((T["n_required_rows"] > 0) & (T["stratum_n_required_ok_g"] >= T["n_required_rows"]), "complete",
                     np.where((T["n_required_rows"] > 0) & (T["stratum_n_required_ok"] >= T["n_required_rows"]), "ok_geometry_pending", np.where(T["stratum_n_required_ok"] > 0, "partial", "absent"))))
    T["required_cell_state"] = state
    T["n_required_ok"], T["n_required_ok_with_geometry"] = T["stratum_n_required_ok"], T["stratum_n_required_ok_g"]
    T["n_required_not_ok"] = (T["n_required_rows"] - T["stratum_n_required_ok"]).where(T["required_in_finalist"] == "true")
    # candidate-level columns
    c2 = cand.set_index("cand_id")
    r2 = rk.set_index("cand_id")
    cv = cov.set_index("cand_id") if len(cov) else pd.DataFrame(index=pd.Index([], name="cand_id"))
    T["family"] = T["cand_id"].map(c2["id_family"])
    T["seq_length"] = T["cand_id"].map(c2["seq_length"])
    root = c2["gen_root_lineage_id"].where(c2["gen_root_lineage_id"].notna() & c2["gen_root_lineage_id"].astype(str).str.strip().ne(""), c2["id_primary_lineage_id"])
    T["root_lineage"] = T["cand_id"].map(root)
    T["cluster_lineage"] = T["cand_id"].map(r2["rank_cluster_lineage"])
    T["pose_group"] = T["cand_id"].map(c2["clu_pose_group"])
    T["rank_position"] = T["cand_id"].map(r2["rank_position"])
    T["pareto_layer"] = T["cand_id"].map(r2["rank_pareto_front"])
    T["rank_status"] = T["cand_id"].map(r2["rank_status"])
    nov = T["cand_id"].map(c2["nov_eligibility_review"])
    T["novelty_status"] = nov.where(nov.notna(), "not_screened")
    T["terminal_robustness"] = T["cand_id"].map(r2["rev_terminal_robustness"])
    T["terminal_second_predictor"] = T["cand_id"].map(r2["rev_terminal_second_predictor"])
    T["terminal_second_predictor_criteria"] = second_predictor_basis(crit.pcrit, rank_report)
    T["finalist_status"] = T["cand_id"].map(cv["finalist_status"]) if "finalist_status" in cv.columns else ""
    T["scope_reason"] = T["cand_id"].map(why)
    n_req = len(req["combos"])
    T["n_required_total"] = n_req
    T["cand_n_required_ok"] = T["cand_id"].map(dep["req_ok"]).fillna(0).astype(int)
    T["cand_n_required_ok_with_geometry"] = T["cand_id"].map(dep["req_ok_g"]).fillna(0).astype(int)
    T["evidence_depth"] = T["cand_id"].map(dep["depth"]).fillna("none")
    T["evidence_depth_ledger"] = T["cand_id"].map(depl["depth"]).fillna("none")
    T = T.rename(columns={"model_id": "receptor_model"})
    missing = [c for c in COLUMNS if c not in T.columns]
    assert not missing, f"internal error: columns without a value: {missing}"
    final = T[list(COLUMNS)].copy()
    # ----- order rows
    rp = pd.to_numeric(final["rank_position"], errors="coerce")
    ordkey = pd.DataFrame({"rp": rp.fillna(1e12), "cand": final["cand_id"],
                           "p": final["predictor"].map(lambda x: PRED_ORDER.index(x) if x in PRED_ORDER else 99),
                           "m": final["receptor_model"].map(lambda x: req["models"].index(x) if x in req["models"] else 99), "m2": final["receptor_model"],
                           "s": final["terminal_scenario"].map(lambda x: CANON_SCENARIOS.index(x) if x in CANON_SCENARIOS else 99), "s2": final["terminal_scenario"],
                           "t": final["template_mode"]})
    final = final.loc[ordkey.sort_values(["rp", "cand", "p", "m", "m2", "s", "s2", "t"], kind="mergesort").index].reset_index(drop=True)
    meta = {"scope": scope, "scope_reason": why, "n_started": int(len(set(started))), "n_top": int(len(set(top))), "top_n": top_n, "req": req, "crit": crit, "cinfo": cinfo,
            "rows": rinfo, "dep": dep, "depl": depl, "U": U, "disk": disk, "cov": cov, "covd": covd, "cand": cand, "rk": rk, "P": P}
    return {"matrix": final, "meta": meta}


# ------------------------------------------------------------------------------------------------------------------------------ writers
def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == "float64":
            pass
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    out.to_csv(tmp, sep="\t", index=False, na_rep="", float_format="%.6g", lineterminator="\n")
    os.replace(tmp, path)


def fmt_int(x: Any) -> str:
    return f"{int(x):,}"


def pct(a: float, b: float) -> str:
    return f"{100.0 * a / b:.1f}%" if b else "n/a"


def md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def build_markdown(res: dict, tsv_path: Path, history: str = "") -> str:
    M, m = res["matrix"], res["meta"]
    P: Paths = m["P"]
    U, dep, depl, req, crit, cinfo = m["U"], m["dep"], m["depl"], m["req"], m["crit"], m["cinfo"]
    disk = m["disk"]
    L: list[str] = []
    A = L.append
    A("# Evidence matrix: prediction finished vs analysis finished")
    A("")
    A(f"Generated by `scripts/evidence_matrix.py` v{TOOL_VERSION} (read-only; deterministic; no network). Table: `{tsv_path.name}` ({fmt_int(len(M))} rows, {len(M.columns)} columns).")
    A("")
    A("**Status of every number.** Counts of prediction rows and geometry measurements, and descriptive pass fractions of screening conventions. The campaign mode is "
      "`mechanism_hypothesis`: no metric here is a validated de novo activation predictor, no value is experimental evidence, and a pass fraction is not a binding or activation rate. "
      "A missing geometry result means \"not analysed yet\", never \"failed\".")
    A("")
    A("## 1. Scope and rules")
    A("")
    A(f"* **Scope** = candidates that have started finalist-depth evaluation (`reports/finalist_coverage.tsv`, finalist_status != not_started: {m['n_started']}) plus the current top {m['top_n']} of "
      f"`ledger/rank_autopilot/ranking.parquet` (rank_position <= {m['top_n']}: {m['n_top']}); union = {len(m['scope'])} candidates. The rank order is an exploration order, not a submission list.")
    A("* **Row** = candidate x predictor x receptor model x terminal scenario x template mode. Strata are never pooled (predictor, receptor model, scenario, template mode). All required strata of a "
      "scoped candidate are listed even when they have no row yet (n_ok_rows = 0).")
    A("* **Rows counted** = prediction rows with status ok, as the union of the merged ledger (`ledger/predictions.parquet`) and the prediction tables of finished tasks on disk "
      "(`runs/*/tasks/pred_*/predictions.tsv`; the task has DONE.json with exit code 0 and manifest.json and no FAILED.json, the ledger's own acceptance rule); one row per prediction_id (the ledger copy wins). "
      "Geometry comes from the ledger row or, if the ledger has none, from a finished geometry table (`runs/*/metrics/geom_*/geom_structures.tsv`: DONE.json exit 0, manifest.json present, no FAILED.json). `n_ok_rows_in_ledger` / `n_rows_geometry_in_ledger` expose ledger merge lag. "
      "The tool does not re-hash the task inputs that the ledger checks; it does compare the recorded and current hash of each geometry `manifest.tsv` (cross-checks, section 2), and geometry that stays on disk without reaching the ledger after a merge shows up as a persistent lag.")
    A(f"* **Finalist required list** (`configs/predict.yaml profiles.finalist`): {len(req['combos'])} rows = Boltz-2 {len(req['models'])} receptor models x {len(req['scenarios'])} scenarios x "
      f"{len([c for c in req['combos'] if c[0] == PRED_BOLTZ2]) // (len(req['models']) * len(req['scenarios']))} seeds + AF2 {len(req['models'])} x {len(req['scenarios'])} x 1 (its five parameter sets are inside one row). "
      "Triage seed 10 is extra evidence, not a required row.")
    A("* **Evidence depth** (candidate level; rule applied identically to every candidate): **complete** = all required rows have an ok row AND a geometry result; **partial** = not complete, "
      "but at least one ok row exists beyond the triage/screen set (Boltz-2, 6X18_active, mature/met_extended, seeds 10-13), i.e. deep checks have started; **minimal** = only triage/screen rows; "
      "**none** = no ok row. `evidence_depth_ledger` applies the same rule to the merged ledger only (what the ranker sees).")
    A("* **Geometry criteria** = the replicate-level criteria of `rank.terminal_robustness` (rank.terminal_replicate_arrays of the installed rank.py), thresholds read from `configs/geometry.yaml criteria`, "
      "joint = Kleene-all over the criteria plus the added-residue mask check (Met/tail residues excluded from designed-chain metrics):")
    A("")
    thr = cinfo["geometry_criteria"] or {}
    ths = ", ".join(f"{c['id']}{' ' + {'equals': '=', 'at_most': '<=', 'at_least': '>=', 'is_false': 'is false'}.get(c['test'], c['test'])}{(' ' + str(c['value'])) if 'value' in c else ''}" for c in crit.active)
    A(md_table(["criteria", "thresholds (shared)", "blocking"], [["T_DUAL, T_FORWARD, T_NO_EXTERIOR, T_NO_SEVERE_OVERLAP, T_TIP_CONTACT_FRACTION, T_TIP_CONTAINMENT", ths or "(none)", ", ".join(crit.blocking) or "-"]]))
    A("")
    A(f"* Shared thresholds in `configs/geometry.yaml criteria` (sha256 of the block {str(cinfo['geometry_criteria_sha256'])[:12]}): `max_severe_overlaps` {thr.get('max_severe_overlaps')} "
      f"(from the 75 Boltz-2 positive-control structures, p90; the ranking gate-2 limit is {cinfo['gate2_overlap_limit']}), `min_tip_contact_fraction` {thr.get('min_tip_contact_fraction')}, "
      f"`min_tip_containment` {thr.get('min_tip_containment')}, `max_exterior_atoms` {thr.get('max_exterior_atoms')}, `require_contact_class` {thr.get('require_contact_class')}.")
    psum = cinfo.get("predictor_criteria_summary")
    if psum:
        A(f"* **Per-predictor criteria are in use** (`{cinfo['predictor_criteria_path']}`, sha256 {str(cinfo['predictor_criteria_sha256'])[:12]}; rank.terminal_replicate_arrays takes `predictor_criteria`: {cinfo['rank_takes_predictor_criteria']}). "
          "Strata of a predictor with an entry use the severe-overlap limit of the matched control condition (predictor, receptor model, terminal scenario); strata without a matched, calibrated control condition are not calibrated "
          "(overlap informational) or not evaluable (neither pass nor failure). Boltz-2 strata keep the shared criteria. Status per condition (a condition without its own entry takes the predictor default):")
        A("")
        rows = []
        for pr, blk in psum["predictors"].items():
            for mdl in req["models"]:
                for scn in req["scenarios"]:
                    e = blk["conditions"].get(f"{mdl}|{scn}")
                    rows.append([pr, mdl, scn, (e["status"] if e else blk["default_status"] + " (default)"), (e["max_severe_overlaps"] if e and e["max_severe_overlaps"] is not None else "-")])
        A(md_table(["predictor", "receptor model", "scenario", "status", "overlap limit"], rows))
    else:
        A("* **No per-predictor criteria are installed or loaded**: every predictor, AF2 included, is evaluated with the SAME shared criteria (`criteria_set` = `shared`); the overlap limit was calibrated on Boltz-2 controls only, "
          "so the AF2 `frac_pass_T_NO_SEVERE_OVERLAP` and `frac_pass_joint` are not calibrated pass rates (`frac_pass_joint_without_overlap` is a descriptive diagnostic).")
    A("* **Not used**: no value of the matrix feeds a gate, a rank or an export; `ranking`, `export`, `ledger` and `submission/` are not read or written except the read-only inputs listed in section 6.")
    A("")
    # ---------------------------------------------------------------- counts
    A("## 2. Counts")
    A("")
    ok_all = U
    n_ok, n_hg = len(ok_all), int(ok_all["geom_contact_class"].notna().sum())
    A(f"**All ok prediction rows (whole project, union of ledger and disk): {fmt_int(n_ok)}; with a geometry result: {fmt_int(n_hg)} ({pct(n_hg, n_ok)}); without: {fmt_int(n_ok - n_hg)}.** "
      f"Rows in the ledger: {fmt_int(int(ok_all['in_ledger'].sum()))}. Ok rows on disk that are not in the ledger: {fmt_int(int((~ok_all['in_ledger']).sum()))}, of which "
      f"{fmt_int(int(ok_all['ledger_dropped'].sum()))} were dropped by the ledger merge by design (sequence absent from the design records, e.g. exploratory x2model smoke predictions; "
      f"{fmt_int(int((ok_all['ledger_dropped'] & ok_all['geom_contact_class'].notna()).sum()))} of them have a geometry table on disk) and "
      f"{fmt_int(int((~ok_all['in_ledger'] & ~ok_all['ledger_dropped']).sum()))} finished after the last merge (ledger merge lag; geometry on disk for "
      f"{fmt_int(int((~ok_all['in_ledger'] & ~ok_all['ledger_dropped'] & ok_all['geom_contact_class'].notna()).sum()))}). Rows in the ledger whose geometry is on disk only: "
      f"{fmt_int(int((ok_all['in_ledger'] & ok_all['geom_disk_only']).sum()))}.")
    A("")
    rows = []
    for pr, d in ok_all.groupby("predictor", sort=True):
        rows.append([pr, fmt_int(len(d)), fmt_int(int(d['geom_contact_class'].notna().sum())), fmt_int(int(d['geom_contact_class'].isna().sum())), fmt_int(int((~d['in_ledger']).sum())),
                     fmt_int(int(d['ledger_dropped'].sum())), fmt_int(int((d['in_ledger'] & d['geom_disk_only']).sum()))])
    A(md_table(["predictor", "ok rows", "with geometry", "without geometry", "not in ledger", "of which dropped by the ledger by design", "in ledger, geometry on disk only"], rows))
    A("")
    A("### Candidates by evidence depth")
    A("")
    sc = set(m["scope"])
    rows = []
    for name, d1, d2 in (("scope (this matrix)", dep.loc[dep.index.isin(sc)], depl.loc[depl.index.isin(sc)]), ("whole ledger (every candidate with an ok row)", dep, depl)):
        c1, c2 = Counter(d1["depth"]), Counter(d2["depth"])
        rows.append([name, len(d1)] + [f"{c1.get(k, 0)} / {c2.get(k, 0)}" for k in ("complete", "partial", "minimal", "none")])
    A(md_table(["population", "candidates", "complete (all / ledger only)", "partial", "minimal", "none"], rows))
    po = dep[(dep["depth"] == "partial") & ~dep.index.isin(sc)]
    if len(po):
        kinds = U.assign(_kind=U["task_id"].map(plan_kind))
        key = list(zip(kinds["predictor"], kinds["model_id"], kinds["terminal_scenario"], kinds["seed"].fillna(-1).astype(int)))
        deep = pd.Series([k not in req["screen"] for k in key], index=kinds.index)
        fin = set(kinds.loc[deep & (kinds["_kind"] == "autopilot_finalist"), "cand_id"])
        A("")
        A(f"Of the {len(po)} `partial` candidates OUTSIDE the scope, {int(po.index.isin(fin).sum())} have deep rows from an autopilot finalist plan; the other {int((~po.index.isin(fin)).sum())} have only exploratory rows beyond the "
          "triage/screen set (e.g. other receptor models predicted for smoke/pilot experiments), which the depth rule counts as started deep checks.")
    A("")
    n_req_tot = len(req["combos"])
    A(f"Candidates with ALL {n_req_tot} required rows ok (prediction finished): {int((dep['req_ok'] >= n_req_tot).sum())} (ledger only: {int((depl['req_ok'] >= n_req_tot).sum())}); "
      f"of these with a geometry result for all {n_req_tot} rows (evidence_depth = complete): {int((dep['depth'] == 'complete').sum())} (ledger only: {int((depl['depth'] == 'complete').sum())}).")
    A("")
    top_idx = [c for c in M.loc[M["scope_reason"].isin(["both", f"top_{m['top_n']}"]), "cand_id"].unique()]
    ranked_top20 = M.loc[pd.to_numeric(M["rank_position"], errors="coerce") <= 20, ["cand_id", "rank_position", "evidence_depth"]].drop_duplicates()
    A(f"Provisional top 20 by rank position: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(ranked_top20["evidence_depth"]).items())) + " (depth of the ranked exploration order, not a selection).")
    A("")
    cand_rows = M.drop_duplicates("cand_id")
    A("Scope candidates by finalist_status (autopilot) x evidence depth:")
    A("")
    ct = pd.crosstab(cand_rows["finalist_status"].replace("", "(not in coverage table)"), cand_rows["evidence_depth"])
    A(md_table(["finalist_status"] + list(ct.columns), [[i] + list(ct.loc[i]) for i in ct.index]))
    A("")
    A("### Ok rows without a geometry result: where they are (whole project)")
    A("")
    g0 = ok_all[ok_all["geom_contact_class"].isna()]
    if len(g0):
        t = g0.groupby(["predictor", "model_id", "terminal_scenario"]).size().unstack("terminal_scenario", fill_value=0)
        t = t.reindex(columns=[c for c in CANON_SCENARIOS if c in t.columns] + [c for c in t.columns if c not in CANON_SCENARIOS])
        A(md_table(["predictor", "receptor model"] + list(t.columns), [list(i) + [int(x) for x in t.loc[i]] for i in t.index]))
        A("")
        A("By cause (the autopilot finalises `predict.finalize_max_tasks_per_cycle` finished tasks per cycle, oldest first; the other causes need an operator):")
        A("")
        cz = g0.groupby("_gap").size().sort_values(ascending=False)
        A(md_table(["cause", "ok rows"], [[k, int(v)] for k, v in cz.items()]))
        A("")
        pk = g0.assign(task=g0["task_id"]).groupby(["_gap", "task"]).size().groupby(level=0).agg(["count", "sum"])
        A(md_table(["cause", "tasks", "rows"], [[i, int(r['count']), int(r['sum'])] for i, r in pk.iterrows()]))
        A("")
        A("By task and plan (tasks with the most rows of scope candidates first; at most 60 tasks listed):")
        A("")
        g0 = g0.assign(_in_scope=g0["cand_id"].isin(sc))
        bt = g0.groupby(["run_id", "task_id"]).agg(rows=("prediction_id", "size"), scope_rows=("_in_scope", "sum"), predictor=("predictor", lambda x: ";".join(sorted(set(x)))),
                                                    models=("model_id", lambda x: ";".join(sorted(set(x)))), cause=("_gap", "first")).reset_index().sort_values(
            ["scope_rows", "rows", "task_id"], ascending=[False, False, True])
        bt["plan"] = bt["task_id"].map(lambda t: (re.match(r"^pred_(?:b2|af2)_(.+)_s\d+_\d+$", str(t)) or [None, str(t)])[1])
        A(md_table(["run", "task", "plan", "predictor", "receptor models", "rows without geometry", "of which scope candidates", "cause"],
                   [[r.run_id, r.task_id, r.plan, r.predictor, r.models, int(r.rows), int(r.scope_rows), r.cause] for r in bt.head(60).itertuples()]))
        if len(bt) > 60:
            A("")
            A(f"(+{len(bt) - 60} more tasks)")
    else:
        A("None: every ok prediction row has a geometry result.")
    A("")
    A("### Scope matrix: rows by required-stratum state")
    A("")
    req_rows = M[M["required_in_finalist"] == "true"]
    ct = req_rows.groupby(["predictor", "required_cell_state"]).size().unstack(fill_value=0)
    A(md_table(["predictor"] + list(ct.columns), [[i] + [int(x) for x in ct.loc[i]] for i in ct.index]))
    A("")
    cov_cols = ["cov_running", "cov_planned", "cov_failed", "cov_failed_terminal", "cov_missing"]
    cs_ = {c: int(pd.to_numeric(req_rows[c], errors="coerce").fillna(0).sum()) for c in cov_cols}
    A("Autopilot coverage detail summed over the scope (required prediction rows): " + ", ".join(f"{k[4:]} {v}" for k, v in cs_.items()) + ". Failed-terminal rows with `no healthy CUDA device after the GPU guard` are infrastructure failures, not molecular failures.")
    A("")
    A("### Pass fractions by predictor (scope rows with geometry; descriptive)")
    A("")
    rows = []
    for pr in PRED_ORDER:
        d = M[(M["predictor"] == pr) & (M["n_eval_joint"] > 0)]
        if not len(d):
            continue
        w = d["n_eval_joint"]
        rows.append([pr, fmt_int(int(w.sum())), f"{(d['frac_pass_joint'] * w).sum() / w.sum():.3f}", f"{(d['frac_pass_joint_without_overlap'].fillna(0) * w).sum() / w.sum():.3f}",
                     f"{(d['frac_pass_T_NO_SEVERE_OVERLAP'].fillna(0) * w).sum() / w.sum():.3f}", f"{d['median_severe_overlaps'].median():.1f}"])
    A(md_table(["predictor", "rows with geometry", "joint pass fraction (row-weighted)", "joint without overlap (diagnostic)", "overlap criterion pass fraction", "median of stratum medians: severe overlaps"], rows))
    A("")
    A("Row-weighted means over strata; strata are not pooled in the table, this line is only a quick comparison. The AF2 overlap values reflect an uncalibrated cross-predictor limit (see section 1).")
    A("")
    A("### Provisional top 20 of the autopilot ranking: evidence depth (exploration order, not a selection)")
    A("")
    t20 = M[pd.to_numeric(M["rank_position"], errors="coerce") <= 20].drop_duplicates("cand_id").sort_values("rank_position")
    rows = [[int(r.rank_position), r.cand_id, r.evidence_depth, f"{int(r.cand_n_required_ok)}/{int(r.n_required_total)}", f"{int(r.cand_n_required_ok_with_geometry)}/{int(r.n_required_total)}",
             r.novelty_status, r.terminal_robustness, r.terminal_second_predictor] for r in t20.itertuples()]
    A(md_table(["rank", "candidate", "depth", "required ok", "required ok + geometry", "novelty (internal)", "terminal robustness (Boltz-2)", "AF2 second predictor"], rows))
    A("")
    A("### Cross-checks computed by the tool")
    A("")
    if disk is not None:
        n_stale = sum(1 for v in disk["tasks"].values() if v.get("geom_stale"))
        A(f"* Finished geometry tables whose `manifest.tsv` no longer matches the hash recorded at completion (the ledger would ignore them as stale): {n_stale} of {sum(1 for v in disk['tasks'].values() if v['geom_done'])}.")
    ge = U[U["geom_contact_class"].notna()]
    bad = int(sum((~ge[f"_e_{c}"]).sum() for c in ("T_DUAL", "T_FORWARD", "T_TIP_CONTACT_FRACTION", "T_TIP_CONTAINMENT") if f"_e_{c}" in ge.columns))
    A(f"* Rows with a geometry result that are not evaluable for a required criterion (or fail the added-residue mask check): joint not evaluable {int((~ge['_e_J']).sum())} of {fmt_int(len(ge))}; per-criterion not evaluable (required criteria, summed): {bad}.")
    if len(m["cov"]):
        cv = m["cov"]
        nreq = pd.to_numeric(cv["n_required"], errors="coerce")
        A(f"* Coverage table n_required equals the tool's required list ({len(req['combos'])}) for {int((nreq == len(req['combos'])).sum())} of {len(cv)} candidates (others: AF2 not applicable to a construct, listed there).")
        cvm = cv.set_index("cand_id")
        both = cand_rows[cand_rows["cand_id"].isin(cvm.index)].set_index("cand_id")
        nd = pd.to_numeric(cvm.loc[both.index, "n_done"], errors="coerce")
        diff = (both["cand_n_required_ok"] - nd)
        A(f"* Coverage table `n_done` vs this tool's required rows with an ok row: equal for {int((diff == 0).sum())} of {len(both)} scope candidates in the table; the tool is ahead for {int((diff > 0).sum())} "
          "(rows finished since the coverage table was written) and behind for "
          f"{int((diff < 0).sum())}. The coverage table is written once per autopilot cycle.")
    A("")
    # ---------------------------------------------------------------- gaps
    A("## 3. Known gaps")
    A("")
    fin_cap = None
    try:
        import yaml
        fin_cap = ((yaml.safe_load(open(P.root / "configs" / "autopilot.yaml")) or {}).get("predict") or {}).get("finalize_max_tasks_per_cycle")
    except Exception:                                           # noqa: BLE001
        pass
    A(f"* Geometry for a prediction exists only after the finalise/geometry step of its task. The autopilot runs that step for at most `predict.finalize_max_tasks_per_cycle` = {fin_cap} finished tasks per cycle "
      "(oldest first, followed by pruning); tasks that finish faster than that accumulate (section 2, causes). Tasks of other owners (e.g. `x1fuse*` smoke plans) are listed but are not touched by this tool.")
    if disk is not None:
        tt = disk["tasks"]
        n_unpr = sum(1 for v in tt.values() if v["geom_done"] and not v["pruned"] and v["done"])
        A(f"* Finished prediction tasks with a finished geometry table that are NOT pruned: {n_unpr} of {len(tt)}. The autopilot prunes only tasks it finalises itself, so tasks whose geometry was completed by hand stay unpruned "
          "(disk and file count: `predict prune` is the project function; not run by this tool).")
    A("* `terminal_robustness` and `terminal_second_predictor` come from the last merge + rank of the autopilot and do not include geometry measured after that merge; they are refreshed by the next cycle.")
    basis = M["terminal_second_predictor_criteria"].iloc[0] if len(M) else "unknown"
    cc = M.drop_duplicates("cand_id")
    n_inv = int(cc["terminal_second_predictor"].isin(["fragile", "partial", "robust"]).sum()) if basis == "shared_limit_not_valid_for_af2" else 0
    A(f"* `terminal_second_predictor_criteria` = `{basis}`" + (f": {n_inv} of {len(cc)} candidates carry an AF2 label (fragile / partial / robust) that was computed with the Boltz-2-derived overlap limit and is NOT a valid statement about AF2 "
                                                              "(re-run the ranking with the installed rank.py, i.e. restart the autopilot, and regenerate this matrix)." if basis == "shared_limit_not_valid_for_af2" else "."))
    A("* The AF2 `terminal_second_predictor` label of the ranking table is from the last merge + rank of the running autopilot, which still uses the shared criteria (its severe-overlap limit was calibrated on Boltz-2, not on unrelaxed AF2 geometry) until it is restarted with the installed rank.py; treat `fragile` of that column as 'not calibrated', not as 'AF2 does not support the pose'. "
      "The matrix columns `criteria_set`, `n_eval_joint` and `frac_pass_*` of AF2 strata follow the installed per-predictor criteria (section 1).")
    A("* `median_iptm` / `median_ptm` include any added Met/tail residues (predictor-returned over the whole modelled complex); ipSAE and the geometry use designed tokens only. Cross-predictor absolute values are not comparable.")
    A("* Failed rows: tasks that failed before writing a table (e.g. no healthy CUDA device) leave no row; their required rows appear only in the `cov_*` columns. A failed row is an execution failure, never a non-binder.")
    A("* Rows of prediction tasks are not re-read from the raw structure files here; geometry values are those written by `glp1r predict geometry` / `evaluate geometry`.")
    A("")
    # ---------------------------------------------------------------- dictionary
    A("## 4. Column dictionary")
    A("")
    A(md_table(["column", "definition"], [[f"`{k}`", v] for k, v in COLUMNS.items()]))
    A("")
    A("Blank cells are missing values (never zero). Fractions are blank when their denominator is 0. Floats are written with 6 significant digits.")
    A("")
    A("## 5. Reproduce")
    A("")
    A("```\nPYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/evidence_matrix.py [--root DIR] [--out reports/evidence_matrix.tsv] [--md reports/evidence_matrix.md] [--top-n 100] [--history-file FILE]\n```")
    A("")
    A("## 6. Inputs (read-only) and fingerprints")
    A("")
    ins = [P.ledger_predictions, P.ledger_candidates, P.ranking, P.coverage, P.coverage_detail, P.predict_yaml, P.geometry_yaml, P.ranking_yaml, P.root / "src" / "glp1r_design" / "rank.py"]
    ins.append(P.root / "configs" / "predictor_criteria.yaml")
    rows = []
    for p in ins:
        mt = pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ") if p.exists() else ""
        rows.append([f"`{p.relative_to(P.root).as_posix()}`", fmt_int(p.stat().st_size) if p.exists() else "absent", mt, (sha256_file(p) or "")[:16]])
    A(md_table(["file", "bytes", "modified (UTC)", "sha256 (first 16)"], rows))
    A("")
    if disk is not None:
        t = disk["tasks"]
        ign = sorted(f"{r}/{k}" for (r, k), v in t.items() if v.get("ignored_no_manifest"))
        if ign:
            A(f"Ignored task directories (DONE.json but no manifest.json, so the ledger would not merge them either; typically test fixtures): {len(ign)}: " + ", ".join(f"`{x}`" for x in ign[:6]) + (" ..." if len(ign) > 6 else "") + ".")
            A("")
        A(f"On-disk scan: {len(t)} prediction task directories ({sum(1 for v in t.values() if v['geom_done'])} with a finished geometry table, {sum(1 for v in t.values() if v['pruned'])} pruned); "
          f"{fmt_int(len(disk['pred']))} prediction table rows and {fmt_int(len(disk['geom']))} geometry rows read.")
    if history.strip():
        A("")
        A("## 7. History notes")
        A("")
        A(history.strip())
    A("")
    return "\n".join(L)


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(SCRIPT_ROOT), help="project root (default: the project this script lives in)")
    ap.add_argument("--out", default=None, help="matrix TSV (default <root>/reports/evidence_matrix.tsv)")
    ap.add_argument("--md", default=None, help="markdown report (default <root>/reports/evidence_matrix.md)")
    ap.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    ap.add_argument("--no-disk", action="store_true", help="ledger only: skip the scan of runs/ (faster; then no gap causes and no ledger-lag information)")
    ap.add_argument("--history-file", default=None, help="text appended verbatim as section 7 of the markdown")
    a = ap.parse_args(argv)
    P = Paths(Path(a.root))
    res = build(P, top_n=a.top_n, use_disk=not a.no_disk)
    out = Path(a.out) if a.out else P.out_tsv
    md = Path(a.md) if a.md else P.out_md
    hist = Path(a.history_file).read_text() if a.history_file else ""
    write_tsv(res["matrix"], out)
    write_text(md, build_markdown(res, out, hist))
    M = res["matrix"]
    cr = res["meta"]["dep"]
    print(f"wrote {out} ({len(M)} rows, {M['cand_id'].nunique()} candidates) and {md}")
    print("evidence depth, scope:", dict(Counter(M.drop_duplicates('cand_id')['evidence_depth'])))
    print("evidence depth, whole ledger:", dict(Counter(cr['depth'])))
    return 0


if __name__ == "__main__":
    sys.exit(main())

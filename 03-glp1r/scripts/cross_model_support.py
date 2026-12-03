"""Cross-model support of binding-pose predictions and the revised selection of the draft designs (role A, 2026-10-16).

Definitions are preregistered in reports/cross_model_support.md (section 'Preregistration', frozen copy reports/cross_model_support_prereg_frozen.md, hash in tmp/cms/prereg_lock.txt).
The candidate-level subcommands refuse to run when the preregistration text in the report differs from the lock. Everything is a statement about PREDICTED poses of designs on an
active-state receptor model with a forced receptor-only template. Nothing here estimates affinity, potency or efficacy.

Subcommands (all idempotent; outputs are overwritten atomically, the previous version is copied to tmp/ev_backup/):
  controls    control distributions (AF2 and Boltz-2 control tables) -> reports/cross_model_support_controls.tsv + report block
  candidates  classes of all pool candidates -> reports/cross_model_support_candidates.tsv, ..._af2_conditions.tsv
  select      revised selection (needs `candidates` output) -> reports/revised_draft_selection.tsv, reports/revised_draft_submission_15.csv, tmp/cms/pairs_current.json
  all         controls, candidates, select

Pure functions (used by tests/test_cross_model_support.py): load_thresholds, criterion_flags, af2_condition_support, af2_class, boltz2_scenario_summary, classify_boltz2,
lexicographic_selection, conflict_clique_cover, greedy_total_support.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(os.environ.get("GLP1R_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair_identity_reference import pair_identity  # noqa: E402

AF2_CONDITIONS: tuple[tuple[str, str], ...] = (("6X18_active", "mature"), ("6X18_active", "met_extended"), ("7KI0_active", "mature"), ("7KI0_active", "met_extended"))
B2_SCENARIOS: tuple[str, ...] = ("mature", "met_extended", "tag_adaptyv_cterm", "tag_adaptyv_cterm_met")
ADDED_RESIDUES = {"mature": 0, "met_extended": 1, "tag_adaptyv_cterm": 64, "tag_adaptyv_cterm_met": 65}
PRINCIPAL_MODELS = ("6X18_active", "7KI0_active", "7S1M_active")
PRINCIPAL_CONSTRUCT = "cs_822527ea18"
CRIT = ("dual", "forward", "no_exterior", "tip_fraction", "containment", "overlap")
POSE5 = CRIT[:5]
AF2_PRED, B2_PRED = "af2_multimer_v3", "boltz2"
B2_WEIGHT = {"robust": 2, "partial": 1, "fragile": 0}
MIN_EVAL, MIN_PASS_FRACTION = 3, 0.5                    # ranking.yaml terminal_robustness (the rule of the ranker)
CAP_SELECTED, CAP_RESERVE = 15, 10
PREREG_BEGIN, PREREG_END = "<!-- PREREG-BEGIN -->", "<!-- PREREG-END -->"
REPORT = ROOT / "reports" / "cross_model_support.md"
LOCK = ROOT / "tmp" / "cms" / "prereg_lock.txt"
IDENT_MAX = 0.40
TOL = 1e-9


# ------------------------------------------------------------------------------------------------------------------------------ helpers

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        bk = ROOT / "tmp" / "ev_backup" / "cross_model_support"
        bk.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, bk / f"{path.name}.{time.strftime('%Y%m%dT%H%M%S')}")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    atomic_write_text(path, df.to_csv(sep="\t", index=False))


def _tobool(v: Any) -> Any:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return pd.NA
    s = str(v).strip().lower()
    return True if s == "true" else False if s == "false" else pd.NA


def prereg_check(report: Path = REPORT, lock: Path = LOCK) -> str:
    """Return the verified sha256 of the preregistration block or raise: candidate-level work must not run against an edited preregistration."""
    text = report.read_text()
    a, b = text.index(PREREG_BEGIN), text.index(PREREG_END) + len(PREREG_END)
    h = hashlib.sha256(text[a:b].encode()).hexdigest()
    locked = next(ln.split()[1] for ln in lock.read_text().splitlines() if ln.startswith("sha256 "))
    if h != locked:
        raise SystemExit(f"preregistration block differs from the lock ({h[:12]} != {locked[:12]}); refusing to compute candidate-level values")
    return h


# ------------------------------------------------------------------------------------------------------------------------------ thresholds

def load_thresholds(geometry_yaml: Path | None = None, predictor_yaml: Path | None = None) -> dict[str, Any]:
    """Thresholds READ from the configs (never copied): dual class, exterior atoms, tip fraction, containment, Boltz-2 overlap limit and the four AF2 limits.
    The four AF2 conditions must be `calibrated` with an integer limit (abort otherwise)."""
    gy = geometry_yaml or ROOT / "configs" / "geometry.yaml"
    py = predictor_yaml or ROOT / "configs" / "predictor_criteria.yaml"
    crit = yaml.safe_load(gy.read_text())["criteria"]
    pc = yaml.safe_load(py.read_text())["predictors"][AF2_PRED]["conditions"]
    limits: dict[tuple[str, str], int] = {}
    for model, scen in AF2_CONDITIONS:
        ent = pc.get(f"{model}|{scen}")
        if not ent or ent.get("status") != "calibrated" or ent.get("max_severe_overlaps") is None:
            raise SystemExit(f"AF2 condition {model}|{scen} is not calibrated in {py}: {ent and ent.get('status')}")
        limits[(model, scen)] = int(ent["max_severe_overlaps"])
    return {"contact_class": str(crit["require_contact_class"]), "max_exterior": float(crit["max_exterior_atoms"]), "tip_fraction": float(crit["min_tip_contact_fraction"]),
            "containment": float(crit["min_tip_containment"]), "b2_overlap": float(crit["max_severe_overlaps"]), "af2_limits": limits,
            "sha256": {"geometry.yaml": sha256_file(gy), "predictor_criteria.yaml": sha256_file(py)}}


# ------------------------------------------------------------------------------------------------------------------------------ criteria

def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def criterion_flags(df: pd.DataFrame, thr: Mapping[str, Any], overlap_limit: float | pd.Series) -> pd.DataFrame:
    """Six boolean criteria (pandas nullable boolean, <NA> where the value is missing) from the raw geometry columns:
    dual contact class, forward orientation, no exterior atoms, tip contact fraction >= value, tip containment >= value, severe overlaps <= limit."""
    out = pd.DataFrame(index=df.index)
    cc = df["geom_contact_class"] if "geom_contact_class" in df.columns else pd.Series(pd.NA, index=df.index)
    out["dual"] = pd.array([pd.NA if (v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v))) else str(v) == thr["contact_class"] for v in cc], dtype="boolean")
    rv = [(_tobool(v)) for v in (df["geom_reverse_orientation"] if "geom_reverse_orientation" in df.columns else [pd.NA] * len(df))]
    out["forward"] = pd.array([pd.NA if v is pd.NA else (not v) for v in rv], dtype="boolean")

    def cmp(col: str, op: str, val: Any) -> pd.arrays.BooleanArray:
        x = _num(df, col)
        lim = np.asarray(val, dtype="float64") if not np.isscalar(val) else val
        r = (x <= lim) if op == "le" else (x >= lim - TOL)
        return pd.array(np.where(x.isna(), pd.NA, r), dtype="boolean")

    out["no_exterior"] = cmp("geom_mem_atoms_exterior_n", "le", thr["max_exterior"])
    out["tip_fraction"] = cmp("geom_tip_contact_fraction", "ge", thr["tip_fraction"])
    out["containment"] = cmp("geom_tip_containment", "ge", thr["containment"])
    out["overlap"] = cmp("geom_n_severe_overlaps", "le", overlap_limit if np.isscalar(overlap_limit) else overlap_limit.to_numpy(dtype="float64"))
    return out


def all_true(flags: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    """Joint truth; a missing criterion counts as NOT satisfied (conservative, as preregistered in P3)."""
    return flags[list(cols)].fillna(False).astype(bool).all(axis=1)


def _istrue(v: Any) -> bool:
    return (v is True) or (isinstance(v, (bool, np.bool_)) and bool(v))


def af2_class(k: int) -> str:
    return "supported" if k >= 3 else "partial" if k >= 1 else "divergent"


def af2_condition_support(rows: pd.DataFrame, thr: Mapping[str, Any]) -> pd.DataFrame:
    """Per AF2 row of an applicable condition: the six criteria, `pose5`, `supported` (all six) and `n_missing`. Rows of other conditions are dropped.
    The overlap limit is the control-matched limit of the row's own (receptor model, scenario)."""
    d = rows[[(m, s) in AF2_CONDITIONS for m, s in zip(rows["model_id"], rows["terminal_scenario"])]].copy()
    lim = pd.Series([thr["af2_limits"][(m, s)] for m, s in zip(d["model_id"], d["terminal_scenario"])], index=d.index, dtype="float64")
    fl = criterion_flags(d, thr, lim)
    d = pd.concat([d, fl.add_prefix("c_")], axis=1)
    d["limit"] = lim
    d["pose5"] = all_true(fl, POSE5)
    d["supported"] = all_true(fl, CRIT)
    d["n_missing"] = fl.isna().sum(axis=1)
    return d


def condition_key(model: str, scen: str) -> str:
    return f"{model.split('_')[0]}_{scen}"


def af2_support_by_candidate(rows: pd.DataFrame, thr: Mapping[str, Any]) -> pd.DataFrame:
    """One row per candidate: k (supported conditions), class, pose-only count (all criteria except overlap, sensitivity P8-1), per-condition flags.
    A candidate lacking any of the four rows is `incomplete` (k and class missing)."""
    d = af2_condition_support(rows, thr)
    out = []
    for cid, g in d.groupby("cand_id", sort=False):
        have = {(m, s): r for (m, s), r in zip(zip(g["model_id"], g["terminal_scenario"]), g.to_dict("records"))}
        rec: dict[str, Any] = {"cand_id": cid, "af2_n_conditions": len(have), "af2_duplicate_rows": int(len(g) - len(have))}
        for key in AF2_CONDITIONS:
            r = have.get(key)
            ck = condition_key(*key)
            rec[f"af2_{ck}_supported"] = None if r is None else bool(r["supported"])
            rec[f"af2_{ck}_pose5"] = None if r is None else bool(r["pose5"])
            rec[f"af2_{ck}_failed"] = None if r is None else (",".join(c for c in CRIT if not _istrue(r[f"c_{c}"])) if not r["supported"] else "")
        if len(have) == len(AF2_CONDITIONS):
            k = int(sum(bool(have[key]["supported"]) for key in AF2_CONDITIONS))
            k5 = int(sum(bool(have[key]["pose5"]) for key in AF2_CONDITIONS))
            rec.update({"af2_k": k, "af2_class": af2_class(k), "af2_k_pose_only": k5, "af2_class_pose_only": af2_class(k5),
                        "af2_n_missing_values": int(sum(have[key]["n_missing"] for key in AF2_CONDITIONS))})
        else:
            rec.update({"af2_k": None, "af2_class": "incomplete", "af2_k_pose_only": None, "af2_class_pose_only": "incomplete", "af2_n_missing_values": None})
        out.append(rec)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------------------------------------ Boltz-2 consistency

def scenario_state(n_eval: int, n_pass: int, min_eval: int = MIN_EVAL, frac: float = MIN_PASS_FRACTION) -> str:
    if n_eval <= 0:
        return "not_evaluated"
    if n_eval < min_eval:
        return "insufficient"
    return "holds" if n_pass / n_eval >= frac - 1e-9 else "fails"


def classify_boltz2(states: Mapping[str, str], required: Sequence[str] = ("mature", "met_extended")) -> str:
    """The ranker's candidate class (rank.classify_scenarios) re-implemented: robust | partial | fragile | not_evaluated."""
    H = [s for s, v in states.items() if v == "holds"]
    F = [s for s, v in states.items() if v == "fails"]
    I = [s for s, v in states.items() if v == "insufficient"]  # noqa: E741
    if not (H or F or I):
        return "not_evaluated"
    if F:
        return "fragile" if len(H) <= 1 else "partial"
    if [s for s in required if s not in H] or I:
        return "not_evaluated"
    return "robust"


def boltz2_replicate_pass(rows: pd.DataFrame, seq_len: Mapping[str, int] | None, thr: Mapping[str, Any], mask: bool = True) -> pd.Series:
    """Per Boltz-2 row: 1 pass, 0 fail, -1 not evaluable (a required criterion missing, or the added-residue mask cannot be verified)."""
    fl = criterion_flags(rows, thr, thr["b2_overlap"])
    req = ["dual", "forward", "overlap", "tip_fraction", "containment"]            # no_exterior is optional in the ranker (null if no membrane frame)
    anyfalse = (fl.astype("float64") == 0).any(axis=1).to_numpy()
    reqna = fl[req].isna().any(axis=1).to_numpy()
    joint = np.where(anyfalse, 0, np.where(reqna, -1, 1))
    if mask:
        exp = np.array([ADDED_RESIDUES.get(str(s), np.nan) for s in rows["terminal_scenario"]], dtype="float64")
        nt, nd = _num(rows, "geom_n_tag_residues").to_numpy(), _num(rows, "geom_n_design_residues").to_numpy()
        length = rows["cand_id"].map(seq_len).to_numpy(dtype="float64") if seq_len is not None else np.full(len(rows), np.nan)
        legacy = exp == 0
        ok = ~np.isnan(exp) & np.where(~np.isnan(nt), nt == exp, legacy) & np.where(~np.isnan(nd), nd == length, legacy)
        joint = np.where(ok, joint, -1)
    return pd.Series(joint, index=rows.index, dtype="int8")


def boltz2_scenario_summary(rows: pd.DataFrame, seq_len: Mapping[str, int] | None, thr: Mapping[str, Any], mask: bool = True) -> pd.DataFrame:
    """Per candidate: n_pass/n_eval for each of the four scenarios, states, B (scenarios that hold), re-derived class."""
    d = rows.copy()
    d["_p"] = boltz2_replicate_pass(d, seq_len, thr, mask)
    out = []
    for cid, g in d.groupby("cand_id", sort=False):
        rec: dict[str, Any] = {"cand_id": cid}
        states: dict[str, str] = {}
        for s in B2_SCENARIOS:
            gs = g[g["terminal_scenario"] == s]
            n_eval, n_pass = int((gs["_p"] != -1).sum()), int((gs["_p"] == 1).sum())
            states[s] = scenario_state(n_eval, n_pass)
            rec[f"b2_{s}_n_pass"], rec[f"b2_{s}_n_eval"], rec[f"b2_{s}_state"] = n_pass, n_eval, states[s]
            rec[f"b2_{s}"] = f"{n_pass}/{n_eval}"
        rec["b2_B"] = int(sum(v == "holds" for v in states.values()))
        rec["b2_class_rederived"] = classify_boltz2(states)
        out.append(rec)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------------------------------------ selection

def conflict_clique_cover(conflict: np.ndarray) -> list[list[int]]:
    """Greedy cover of the edges of the conflict graph by cliques (each clique gives one constraint sum x <= 1): a much tighter LP than edge constraints."""
    n = len(conflict)
    uncovered = np.triu(conflict, 1).copy()
    cliques: list[list[int]] = []
    deg = conflict.sum(axis=1)
    while uncovered.any():
        i, j = np.argwhere(uncovered)[0]
        Q = [int(i), int(j)]
        cand = [v for v in np.argsort(-deg) if v not in Q and conflict[v, i] and conflict[v, j]]
        for v in cand:
            if all(conflict[v, q] for q in Q):
                Q.append(int(v))
        for a, b in itertools.combinations(Q, 2):
            uncovered[min(a, b), max(a, b)] = False
        cliques.append(sorted(Q))
    return cliques


def lexicographic_selection(compat: np.ndarray, weights: Sequence[Sequence[float]], cap: int, time_limit_s: float = 300.0) -> tuple[list[int], dict[str, Any]]:
    """Exact lexicographic maximisation over feasible sets: pairwise compatible (compat[i, j] True) and size <= cap.
    Objective stages: `weights` is a list of integer weight vectors, maximised one after the other (earlier stages fixed at their optimum). Stage 0 is normally all ones
    (the number of designs). Returns (indices, info) with the optimum of every stage and whether the final optimum is unique."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    n = len(compat)
    if n == 0:
        return [], {"stage_optima": [0] * len(weights), "unique": True}
    conflict = ~compat.astype(bool)
    np.fill_diagonal(conflict, False)
    cover = conflict_clique_cover(conflict)
    rows, cols = [], []
    for r, Q in enumerate(cover):
        rows += [r] * len(Q)
        cols += Q
    base: list[Any] = []
    if cover:
        base.append(LinearConstraint(csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(cover), n)), -np.inf, 1.0))
    base.append(LinearConstraint(np.ones((1, n)), 0.0, float(cap)))
    fixed: list[Any] = []
    optima: list[int] = []
    x = np.zeros(n)
    for w in weights:
        w = np.asarray(w, dtype="float64")
        res = milp(c=-w, constraints=base + fixed, integrality=np.ones(n), bounds=Bounds(0, 1), options={"time_limit": time_limit_s, "presolve": True})
        if res.status != 0 or res.x is None:
            raise RuntimeError(f"MILP stage failed: status {res.status} {res.message}")
        x = np.round(res.x)
        val = int(round(float(w @ x)))
        optima.append(val)
        fixed.append(LinearConstraint(w[None, :], float(val), np.inf))
    sel = [int(i) for i in np.flatnonzero(x > 0.5)]
    # uniqueness: is there a different feasible set with the same optimum of every stage?
    nog = LinearConstraint(x[None, :], 0.0, float(len(sel) - 1)) if sel else None
    unique = True
    if nog is not None:
        res = milp(c=np.zeros(n), constraints=base + fixed + [nog], integrality=np.ones(n), bounds=Bounds(0, 1), options={"time_limit": time_limit_s})
        unique = res.status == 2          # infeasible: no other set reaches the same optimum
    return sel, {"stage_optima": optima, "unique": bool(unique), "n_conflict_cliques": len(cover)}


def greedy_total_support(order: Sequence[int], compat: np.ndarray, cap: int) -> list[int]:
    """Greedy-by-rank incumbent (for the comparison only)."""
    out: list[int] = []
    for i in order:
        if len(out) >= cap:
            break
        if all(compat[i, j] for j in out):
            out.append(int(i))
    return out


# ------------------------------------------------------------------------------------------------------------------------------ controls

CLASS_OF = {"full_agonist": "full_agonist", "partial_agonist": "partial_agonist", "antagonist": "antagonist", "biased_agonist": "other_agonist", "agonist_unspecified_efficacy": "other_agonist"}


def load_control_tables() -> pd.DataFrame:
    paths = [ROOT / "runs/20261013_controls_001/controls/results_structures.tsv", ROOT / "runs/20261015_controls_001/controls/results_structures.tsv"]
    d = pd.concat([pd.read_csv(p, sep="\t", low_memory=False) for p in paths], ignore_index=True)
    d = d.copy()
    d["ctrl_class"] = ["decoy" if k == "decoy" else CLASS_OF.get(fc, "other") for k, fc in zip(d["kind"], d["functional_class"])]
    d["conf_score"] = 0.8 * pd.to_numeric(d["pred_iptm"], errors="coerce") + 0.2 * pd.to_numeric(d["pred_ptm"], errors="coerce")
    key = ["predictor", "receptor_model_id", "terminal_scenario", "binder_id", "seed"]
    idx = d.groupby(key, dropna=False)["conf_score"].idxmax()
    d["selected"] = False
    d.loc[idx.dropna().astype(int).to_numpy(), "selected"] = True
    d = d.rename(columns={"receptor_model_id": "model_id"})
    d = d[d["predictor"].isin(["af2", "boltz2"])]
    return d


def auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def control_af2_tables(ctl: pd.DataFrame, thr: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    a = ctl[(ctl["predictor"] == "af2") & ctl["model_id"].isin(["6X18_active", "7KI0_active"]) & ctl["terminal_scenario"].isin(["mature", "met_extended"])].copy()
    a = a.drop(columns=["cand_id"], errors="ignore").rename(columns={"binder_id": "cand_id"})
    d = af2_condition_support(a, thr)
    d["condition"] = [condition_key(m, s) for m, s in zip(d["model_id"], d["terminal_scenario"])]
    rows = []
    for (cls, cond), g in d.groupby(["ctrl_class", "condition"]):
        r = {"class": cls, "condition": cond, "n_structures": len(g), "n_sequences": g["cand_id"].nunique(), "limit": int(g["limit"].iloc[0]),
             "pose5": int(g["pose5"].sum()), "supported_all6": int(g["supported"].sum()), "supported_selected_model": f"{int(g[g.selected]['supported'].sum())}/{int(g['selected'].sum())}"}
        for c in CRIT:
            r[f"pass_{c}"] = int((g[f"c_{c}"].fillna(False).astype(bool)).sum())
        r["overlap_median"] = float(g["geom_n_severe_overlaps"].astype(float).median())
        rows.append(r)
    per_cond = pd.DataFrame(rows)
    # per control sequence, saved-model rule (what candidates carry): k out of the conditions available
    sel = d[d["selected"]]
    seq_rows = []
    for (cls, cid), g in sel.groupby(["ctrl_class", "cand_id"]):
        g = g.drop_duplicates("condition")
        k = int(g["supported"].sum())
        seq_rows.append({"class": cls, "control": cid, "n_conditions_available": len(g), "k_supported": k, "k_pose5": int(g["pose5"].sum()),
                         "class_if_4_conditions": af2_class(k) if len(g) == 4 else "n/a (decoy: 6X18 only)",
                         "conditions_supported": ",".join(sorted(g[g.supported]["condition"]))})
    per_seq = pd.DataFrame(seq_rows)
    # expected distribution of k if the saved model were any of the five AF2 models of each condition (independent draws), per full-agonist sequence
    dist_rows = []
    for (cls, cid), g in d.groupby(["ctrl_class", "cand_id"]):
        conds = sorted(g["condition"].unique())
        if len(conds) != 4:
            continue
        outcomes = [g[g.condition == c]["supported"].astype(int).to_numpy() for c in conds]
        pk = np.zeros(5)
        for combo in itertools.product(*outcomes):
            pk[sum(combo)] += 1
        pk /= pk.sum()
        dist_rows.append({"class": cls, "control": cid, **{f"P(k={i})": float(pk[i]) for i in range(5)}, "P(k>=3)": float(pk[3:].sum()), "P(k=0)": float(pk[0])})
    dist = pd.DataFrame(dist_rows)
    return {"per_condition": per_cond, "per_sequence": per_seq, "expected_k": dist, "structures": d}


def control_b2_tables(ctl: pd.DataFrame, thr: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    b = ctl[(ctl["predictor"] == "boltz2") & ctl["model_id"].isin(PRINCIPAL_MODELS) & ctl["terminal_scenario"].isin(B2_SCENARIOS)].copy()
    b = b.drop(columns=["cand_id"], errors="ignore").rename(columns={"binder_id": "cand_id"})
    out = {}
    for label, sub in (("selected", b[b["selected"]]), ("all_structures", b)):
        s = sub.copy()
        s["_p"] = boltz2_replicate_pass(s.assign(), None, thr, mask=False)
        rows = []
        for cid, g in s.groupby("cand_id", sort=False):
            states, rec = {}, {"control": cid, "class": g["ctrl_class"].iloc[0], "models": ",".join(sorted(m.split("_")[0] for m in g["model_id"].unique()))}
            for sc in B2_SCENARIOS:
                gs = g[g["terminal_scenario"] == sc]
                ne, npass = int((gs["_p"] != -1).sum()), int((gs["_p"] == 1).sum())
                states[sc] = scenario_state(ne, npass)
                rec[sc] = f"{npass}/{ne}"
            rec["B"] = int(sum(v == "holds" for v in states.values()))
            rec["class"] = rec["class"]
            rec["b2_class"] = classify_boltz2(states)
            rows.append(rec)
        out[label] = pd.DataFrame(rows)
    return out


def control_descriptors(ctl: pd.DataFrame, thr: Mapping[str, Any]) -> pd.DataFrame:
    """Reference ranges of the secondary descriptors per class and AF2 condition (saved-model structures: one per control sequence) and Boltz-2 6X18 mature."""
    rows = []
    sel = ctl[ctl["selected"]]
    for pred, models, scens in (("af2", ["6X18_active", "7KI0_active"], ["mature", "met_extended"]), ("boltz2", ["6X18_active"], ["mature"])):
        sub = sel[(sel["predictor"] == pred) & sel["model_id"].isin(models) & sel["terminal_scenario"].isin(scens)]
        for (cls, m, s), g in sub.groupby(["ctrl_class", "model_id", "terminal_scenario"]):
            per_seq = g.groupby("binder_id").agg(ipsae=("pred_ipsae_min", "median"), iptm=("pred_iptm", "median"), depth=("geom_tip_depth_res1to3_A", "median"))
            rows.append({"predictor": pred, "class": cls, "condition": condition_key(m, s), "n_sequences": len(per_seq),
                         "ipSAE_min median [min-max]": f"{per_seq.ipsae.median():.3f} [{per_seq.ipsae.min():.3f}-{per_seq.ipsae.max():.3f}]",
                         "ipTM median [min-max]": f"{per_seq.iptm.median():.3f} [{per_seq.iptm.min():.3f}-{per_seq.iptm.max():.3f}]",
                         "depth res1-3 (A) median [min-max]": f"{per_seq.depth.median():.2f} [{per_seq.depth.min():.2f}-{per_seq.depth.max():.2f}]"})
    return pd.DataFrame(rows)


def control_auc(ctl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pred in ("boltz2", "af2"):
        g = ctl[(ctl["predictor"] == pred) & (ctl["model_id"] == "6X18_active") & (ctl["terminal_scenario"] == "mature")]
        for label, gg in (("all structures", g), ("saved structure per seed/model", g[g["selected"]])):
            pos, neg = gg[gg["kind"] == "control"], gg[gg["kind"] == "decoy"]
            for metric in ("pred_iptm", "pred_ipsae_min"):
                rows.append({"predictor": pred, "structures": label, "metric": metric, "n_binder_structures": len(pos), "n_decoy_structures": len(neg),
                             "AUC binders vs decoys": round(auc(pos[metric], neg[metric]), 3)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------------------ pool

def load_pool(ledger_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(pool, predictions, candidates). Pool = gated_in, prod stage, depth complete, novelty cleared (draft_final_selection.py eligibility, no robustness filter)."""
    r = pd.read_parquet(ledger_dir / "ranking.parquet")
    c = pd.read_parquet(ledger_dir / "candidates.parquet")
    p = pd.read_parquet(ledger_dir / "predictions.parquet")
    d = r.merge(c[["cand_id", "sequence", "id_family", "gen_recipe_id", "gen_root_lineage_id", "id_run_stages", "nov_eligibility_review", "dev_n_high", "seq_length"]], on="cand_id", how="left")
    pool = d[(d.rank_status == "gated_in") & d.id_run_stages.astype(str).str.contains("prod") & (d.rank_evidence_depth == "complete") &
             (d.nov_eligibility_review == "computational_review_cleared")].sort_values("rank_position").reset_index(drop=True)
    return pool, p, c


def novelty_cleared_prod(cands: pd.DataFrame) -> pd.DataFrame:
    """Production candidates with an internal novelty assessment `computational_review_cleared`: the set on which the MMseqs2 pair list is computed (a superset of the pool)."""
    nov = cands[cands.nov_eligibility_review == "computational_review_cleared"]
    return nov[nov.id_run_stages.astype(str).str.contains("prod")]


def _relative_label(path: Path) -> str:
    """Path relative to the project root when possible (for report text), else as given."""
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def guard_frozen_outputs(ledger_dir: Path, default_dir: Path, root_overridden: bool, allow: bool) -> str | None:
    """The default outputs in reports/ are the deliverables of the frozen-snapshot analysis (cited by other reports). Computing on ANOTHER ledger state overwrites them (the previous
    version is only copied to tmp/ev_backup) while the hand-written summary and notes of the report keep describing the snapshot. Return a refusal message unless the run is
    redirected to a separate root (GLP1R_ROOT set: a sandbox with its own reports/ and tmp/cms/) or explicitly allowed; None means the run may proceed."""
    if Path(ledger_dir).resolve() == Path(default_dir).resolve() or root_overridden or allow:
        return None
    return (f"refusing to overwrite the frozen-snapshot outputs in reports/ with the ledger state {ledger_dir}: set GLP1R_ROOT to a sandbox root (own reports/, tmp/cms/ with the lock and the "
            f"snapshot's draft_submission_15.csv; symlinks to configs/ and runs/) or pass --allow-overwrite-frozen-outputs")


def fmt(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return ""
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return str(v)


def md_table(df: pd.DataFrame, cols: Sequence[str] | None = None, headers: Sequence[str] | None = None) -> str:
    cols = list(cols or df.columns)
    hdr = list(headers or cols)
    lines = ["| " + " | ".join(hdr) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def replace_block(text: str, name: str, body: str) -> str:
    a, b = f"<!-- AUTO-BEGIN {name} -->", f"<!-- AUTO-END {name} -->"
    block = f"{a}\n{body.rstrip()}\n{b}"
    if a in text and b in text:
        i, j = text.index(a), text.index(b) + len(b)
        return text[:i] + block + text[j:]
    return text.rstrip() + "\n\n" + block + "\n"


def write_block(name: str, body: str) -> None:
    text = REPORT.read_text()
    atomic_write_text(REPORT, replace_block(text, name, body))


# ------------------------------------------------------------------------------------------------------------------------------ subcommands

def cmd_controls(a: argparse.Namespace) -> int:
    thr = load_thresholds()
    ctl = load_control_tables()
    t = control_af2_tables(ctl, thr)
    b2 = control_b2_tables(ctl, thr)
    desc = control_descriptors(ctl, thr)
    aucs = control_auc(ctl)
    out = ROOT / "reports"
    write_tsv(t["per_condition"], out / "cross_model_support_controls_af2_by_condition.tsv")
    write_tsv(pd.concat([t["per_sequence"].set_index("control"), t["expected_k"].drop(columns="class").set_index("control")], axis=1).reset_index(), out / "cross_model_support_controls_af2_by_sequence.tsv")
    write_tsv(b2["selected"], out / "cross_model_support_controls_boltz2_by_sequence.tsv")
    write_tsv(desc, out / "cross_model_support_controls_descriptors.tsv")
    pc = t["per_condition"].copy()
    pc["pose5 (n)"] = pc["pose5"].astype(str) + "/" + pc["n_structures"].astype(str)
    pc["all six (n)"] = pc["supported_all6"].astype(str) + "/" + pc["n_structures"].astype(str)
    order = {"full_agonist": 0, "partial_agonist": 1, "antagonist": 2, "other_agonist": 3, "decoy": 4}
    pc = pc.sort_values(by=["class", "condition"], key=lambda s: s.map(order) if s.name == "class" else s)
    for c in CRIT:
        pc[f"{c}"] = pc[f"pass_{c}"].astype(str) + "/" + pc["n_structures"].astype(str)
    ps = t["per_sequence"].merge(t["expected_k"][["control", "P(k>=3)", "P(k=0)"]], on="control", how="left")
    ps = ps.sort_values(by=["class", "control"], key=lambda s: s.map(order) if s.name == "class" else s)
    ek = t["expected_k"]
    fa = ek[ek["class"] == "full_agonist"]
    lines = [f"## 1. Control distributions (computed before any candidate value)", "",
             f"Thresholds read at run time: dual contact class, no exterior atoms (<= {fmt(thr['max_exterior'], 0)}), tip contact fraction >= {thr['tip_fraction']}, tip containment >= {thr['containment']}, AF2 severe-overlap limits "
             + ", ".join(f"{condition_key(*k)} {v}" for k, v in thr["af2_limits"].items()) + f", Boltz-2 shared overlap limit {fmt(thr['b2_overlap'], 0)} (sha256 geometry.yaml `{thr['sha256']['geometry.yaml'][:12]}`, predictor_criteria.yaml `{thr['sha256']['predictor_criteria.yaml'][:12]}`). "
             "Control tables: `runs/20261013_controls_001/controls/results_structures.tsv` (frozen `mature`, Boltz-2 6X18 `met_extended`) and `runs/20261015_controls_001/controls/results_structures.tsv` (extension). "
             "Unit of AF2 = one predicted structure (5 AF2 models per control and condition); the structure a candidate would carry is the best of the five by 0.8 ipTM + 0.2 pTM (`saved model`). n and what was counted are in every table. Native complexes are in the training data and the template is forced: optimistic reference.", "",
             "### 1.1 AF2: the six criteria per control class and applicable condition (all five AF2 models of every control)", "",
             md_table(pc, ["class", "condition", "n_structures", "n_sequences", "limit", "dual", "forward", "no_exterior", "tip_fraction", "containment", "overlap", "pose5 (n)", "all six (n)", "supported_selected_model"],
                      ["class", "condition", "n struct.", "n seq.", "overlap limit", "dual", "forward", "no exterior", "tip fraction", "containment", "overlap", "five pose criteria", "all six", "all six, saved model"]), "",
             "### 1.2 AF2 support count k per control sequence (saved model per condition, as for candidates) and its expectation if the saved model were any of the five", "",
             "k = number of the four conditions in which the saved model satisfies all six criteria. For decoys only the two 6X18 conditions exist (no 7KI0 decoy run), so k <= 2 and no class is assigned. `P(k>=3)` and `P(k=0)` = probability when each condition's model is drawn uniformly from its five AF2 models (625 combinations per sequence), a bound of what a model-choice-agnostic full agonist would show.", "",
             md_table(ps, ["class", "control", "n_conditions_available", "k_supported", "k_pose5", "class_if_4_conditions", "conditions_supported", "P(k>=3)", "P(k=0)"],
                      ["class", "control sequence", "conditions", "k (all six)", "k (five pose criteria)", "class", "conditions supported", "P(k>=3)", "P(k=0)"]), ""]
    if len(fa):
        lines += [f"Full agonists (n = {len(fa)} sequences, 2 effectively independent): saved-model k = " + ", ".join(f"{int(x)}" for x in ps[ps['class'] == 'full_agonist']['k_supported']) +
                  f"; mean P(k>=3) over the model-choice enumeration = {fa['P(k>=3)'].mean():.2f} (range {fa['P(k>=3)'].min():.2f}-{fa['P(k>=3)'].max():.2f}), mean P(k=0) = {fa['P(k=0)'].mean():.3f}. ", ""]
    lines += ["### 1.3 Boltz-2 consistency count B on the principal construct (controls; 6X18, 7KI0, 7S1M x 5 seeds, saved sample per seed)", "",
              "n_pass/n_eval per scenario with the same six criteria (shared Boltz-2 overlap limit 2); decoys exist for 6X18 only (5 replicates per scenario). The added-residue mask gate was passed by every control structure (`reports/controls_terminal_ext.md` section 1) and is not repeated.", "",
              md_table(b2["selected"].sort_values(by=["class", "control"], key=lambda s: s.map(order) if s.name == "class" else s),
                       ["class", "control", "models", *B2_SCENARIOS, "B", "b2_class"], ["class", "control", "receptors", "mature", "met_extended", "tag", "tag+Met", "B (scenarios holding)", "Boltz-2 class"]), "",
              "### 1.4 Secondary descriptors, reference ranges (saved structure per control sequence; median [min-max] over sequences)", "",
              md_table(desc.sort_values(by=["predictor", "class", "condition"], key=lambda s: s.map(order) if s.name == "class" else s),
                       ["predictor", "class", "condition", "n_sequences", "ipSAE_min median [min-max]", "ipTM median [min-max]", "depth res1-3 (A) median [min-max]"]), "",
              "The design-versus-refold RMSD has no control reference: controls have no design-step coordinates.", "",
              "### 1.5 Discrimination of binders from shuffled decoys (6X18 `mature`)", "",
              "Binders = the nine literature controls (agonists, partial agonist, antagonist), decoys = four composition-matched shuffles; AUC by pairwise comparison of structures. This reproduces the statement of the control reports on the same tables; it separates binders from shuffles, not full from partial agonists.", "",
              md_table(aucs), ""]
    write_block("controls", "\n".join(lines))
    print(ps.to_string(index=False))
    print(b2["selected"].to_string(index=False))
    print(aucs.to_string(index=False))
    return 0


def read_candidates_inputs(ledger_dir: Path):
    pool, p, c = load_pool(ledger_dir)
    return pool, p, c


def cmd_candidates(a: argparse.Namespace) -> int:
    h = prereg_check()
    ledger_dir = Path(a.ledger_dir)
    thr = load_thresholds()
    pool, p, cands = read_candidates_inputs(ledger_dir)
    ids = set(pool.cand_id)
    ok = p[(p.status == "ok") & p.cand_id.isin(ids) & (p.template_mode == "receptor_template_only") & p.stratum_valid.fillna(False).astype(bool)]
    af2 = ok[ok.predictor == AF2_PRED]
    b2 = ok[(ok.predictor == B2_PRED) & (ok.receptor_construct == PRINCIPAL_CONSTRUCT)]
    assert set(b2.model_id.unique()) <= set(PRINCIPAL_MODELS), b2.model_id.unique()
    seq_len = dict(zip(pool.cand_id, pool.sequence.str.len()))
    sup = af2_support_by_candidate(af2, thr)
    detail = af2_condition_support(af2, thr)
    bs = boltz2_scenario_summary(b2, seq_len, thr)
    # descriptors
    desc = []
    for cid, g in detail.groupby("cand_id"):
        rec = {"cand_id": cid}
        for m, s in AF2_CONDITIONS:
            r = g[(g.model_id == m) & (g.terminal_scenario == s)]
            ck = condition_key(m, s)
            for col, nm in (("pred_ipsae", "ipsae"), ("pred_iptm", "iptm"), ("pred_rmsd_design_vs_refold_A", "refold_rmsd"), ("geom_tip_depth_res1to3_A", "depth"),
                            ("geom_tip_contact_fraction", "tip_fraction"), ("geom_tip_containment", "containment"), ("geom_n_severe_overlaps", "overlaps")):
                rec[f"af2_{ck}_{nm}"] = float(r[col].iloc[0]) if len(r) and pd.notna(r[col].iloc[0]) else None
        for nm in ("ipsae", "refold_rmsd", "depth", "iptm"):
            vals = [rec[f"af2_{condition_key(m, s)}_{nm}"] for m, s in AF2_CONDITIONS if rec.get(f"af2_{condition_key(m, s)}_{nm}") is not None]
            rec[f"af2_median_{nm}"] = float(np.median(vals)) if vals else None
        desc.append(rec)
    desc = pd.DataFrame(desc)
    prim = ok[(ok.predictor == B2_PRED) & (ok.model_id == "6X18_active") & (ok.terminal_scenario == "mature")].groupby("cand_id").agg(
        b2_iptm_6X18_mature=("pred_iptm", "median"), b2_ipsae_6X18_mature=("pred_ipsae", "median"), b2_depth_6X18_mature=("geom_tip_depth_res1to3_A", "median"))
    out = pool[["rank_position", "cand_id", "sequence", "id_family", "gen_recipe_id", "rev_terminal_robustness", "rev_terminal_second_predictor", "rev_terminal_scenarios_json"]].copy()
    out["length"] = out.sequence.str.len()
    out = out.merge(sup, on="cand_id", how="left").merge(bs, on="cand_id", how="left").merge(desc, on="cand_id", how="left").merge(prim, on="cand_id", how="left")
    out["af2_class"] = out["af2_class"].fillna("incomplete")
    out["af2_class_pose_only"] = out["af2_class_pose_only"].fillna("incomplete")
    out["b2_class_stored"] = out["rev_terminal_robustness"]
    # cross-check of the re-derived Boltz-2 scenario counts against the ledger's stored JSON
    mism = []
    for _, r in out.iterrows():
        js = json.loads(r["rev_terminal_scenarios_json"]).get("scenarios", {})
        for s in B2_SCENARIOS:
            stv = js.get(s)
            if stv and (stv.get("n_pass"), stv.get("n_eval")) != (r[f"b2_{s}_n_pass"], r[f"b2_{s}_n_eval"]):
                mism.append((r["cand_id"], s, f"stored {stv.get('n_pass')}/{stv.get('n_eval')}", f"re-derived {r[f'b2_{s}']}"))
    cls_mism = out[out.b2_class_rederived != out.b2_class_stored][["cand_id", "b2_class_stored", "b2_class_rederived"]]
    out["b2_weight"] = out["b2_class_stored"].map(B2_WEIGHT)
    out["b2_weight_rederived"] = out["b2_class_rederived"].map(B2_WEIGHT)
    out["total_support"] = np.where(out["af2_k"].notna(), out["b2_weight_rederived"] + out["af2_k"], np.nan)
    out["total_support_b2count"] = np.where(out["af2_k"].notna(), out["b2_B"] + out["af2_k"], np.nan)
    out["total_support_pose_only"] = np.where(out["af2_k_pose_only"].notna(), out["b2_weight_rederived"] + out["af2_k_pose_only"], np.nan)
    out = out.drop(columns=["rev_terminal_scenarios_json"])
    out["prereg_sha256"] = h
    out["ledger_dir"] = str(ledger_dir)
    write_tsv(out, ROOT / "reports" / "cross_model_support_candidates.tsv")
    write_tsv(detail[["cand_id", "model_id", "terminal_scenario", "limit", *[f"c_{c}" for c in CRIT], "pose5", "supported", "n_missing", "pred_iptm", "pred_ipsae", "pred_designed_plddt_mean",
                      "pred_rmsd_design_vs_refold_A", "geom_tip_contact_fraction", "geom_tip_containment", "geom_tip_depth_res1to3_A", "geom_n_severe_overlaps", "geom_contact_class",
                      "geom_reverse_orientation", "geom_mem_atoms_exterior_n", "pred_sample_selection"]], ROOT / "reports" / "cross_model_support_af2_conditions.tsv")
    print(f"pool {len(pool)}; AF2 complete {int(out.af2_k.notna().sum())}; mismatching Boltz-2 scenario counts {len(mism)}; class mismatches {len(cls_mism)}")
    json.dump({"scenario_count_mismatches": mism, "class_mismatches": cls_mism.to_dict("records"), "n_pool": int(len(pool)), "prereg_sha256": h, "thresholds": {k: (v if k != "af2_limits" else {condition_key(*kk): vv for kk, vv in v.items()}) for k, v in thr.items()}},
              open(ROOT / "tmp" / "cms" / "candidates_crosscheck.json", "w"), indent=1, default=str)
    return 0


PAIR_MEASURES = ("reference", "conservative")
PAIR_MEASURE = "reference"            # set by --pair-measure; `reference` = scripts/pair_identity_reference.py as registered (P7)


def cooptimal_max_identity(a: str, b: str, minimise: bool = False) -> float:
    """Highest (minimise=True: lowest) identity of any CO-OPTIMAL global alignment of a and b, matches / max(len), with the scoring of scripts/pair_identity_reference.py
    (match 1, mismatch 0, linear gap 0.5). The reference function returns one co-optimal alignment, which depends on the argument order (pair (a, b) and (b, a) can differ:
    docs/evidence_upgrade_verify.md Q3; found again on 2026-10-18), so this is the order-independent upper (lower) bound of the global part of the union identity.
    Exact integer DP over value = 1000 * (2 * score) + matches (maximise; or - matches to minimise), vectorised along rows (running maximum for the gap moves)."""
    n, m = len(a), len(b)
    SC = 1000
    A = np.frombuffer(a.encode(), dtype=np.uint8)
    B = np.frombuffer(b.encode(), dtype=np.uint8)
    hit = (A[:, None] == B[None, :]).astype(np.int64)
    step = 2 * SC + (-1 if minimise else 1)                      # a match: score2 +2, matches +-1
    jj = np.arange(m + 1, dtype=np.int64)
    prev = -SC * jj                                               # row 0: j gaps (score2 = -1 each)
    for i in range(1, n + 1):
        cand = np.maximum(prev[:-1] + hit[i - 1] * step, prev[1:] - SC)       # diagonal (match / mismatch) and vertical gap
        t = np.concatenate(([-SC * i], cand + SC * jj[1:]))                   # horizontal gaps via a running maximum: t[j] = value[j] + SC * j
        prev = np.maximum.accumulate(t) - SC * jj
    final = int(prev[m])
    if minimise:                                                  # value = SC * score2 - matches, matches in [0, SC)
        score2 = -((-final) // SC)
        matches = score2 * SC - final
    else:                                                         # value = SC * score2 + matches
        score2 = final // SC
        matches = final - score2 * SC
    return matches / max(n, m)


def pair_value(a: str, b: str, measure: str | None = None) -> float:
    """Union identity of a pair under the chosen evaluation. reference: pair_identity_reference.pair_identity (argument-order dependent); conservative: max(highest co-optimal
    global identity, ungapped best-offset identity), independent of the argument order and of alignment ties."""
    measure = measure or PAIR_MEASURE
    if measure == "reference":
        return pair_identity(a, b)
    if measure != "conservative":
        raise ValueError(f"pair measure {measure!r} not in {PAIR_MEASURES}")
    from pair_identity_reference import ungapped_identity

    return max(cooptimal_max_identity(a, b), ungapped_identity(a, b))


def pair_matrix(seqs: Sequence[str], measure: str | None = None) -> np.ndarray:
    n = len(seqs)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = pair_value(seqs[i], seqs[j], measure)
    return M


LOCAL_MODES = ("registered", "exhaustive", "union")


def local_pairs_for(ledger_dir: Path, ids_to_seq: Mapping[str, str], mode: str = "registered", threads: int | None = None) -> list[list[Any]]:
    """MMseqs2 local pairs with the SAME function as scripts/check_requirements.py::mmseqs_local_pairs (identity >= 0.40, coverage >= 0.5 on either side).
    mode `registered` (default, the call registered in P7: easy-search -s 8 with the prefilter), `exhaustive` (every pair aligned; added by the 2026-10-18 verifier) or `union`
    (both lists merged; the exhaustive list is a superset of the registered one, which the caller can check with the returned list's length). `threads` None = tool default."""
    import check_requirements as CR

    if mode not in LOCAL_MODES:
        raise ValueError(f"local mode {mode!r} not in {LOCAL_MODES}")
    merged: dict[frozenset, list[Any]] = {}
    for exh in ([False] if mode == "registered" else [True] if mode == "exhaustive" else [False, True]):
        res = CR.mmseqs_local_pairs(dict(ids_to_seq), IDENT_MAX, exhaustive=exh, threads=threads)
        if res is None:
            raise SystemExit("mmseqs unavailable: the strict local view cannot be computed (fail closed)")
        for q, t, pid, al, cv in res:
            merged.setdefault(frozenset((q, t)), [q, t, float(pid), int(al), float(cv)])
    return list(merged.values())


def pair_incompatible_by_identity(u: float, strict: bool = False) -> bool:
    """Union-identity part of the pair rule. Registered rule (P7): incompatible iff u > 0.40 (exactly 0.40 passes, tolerance 1e-9). STRICT reading (user-directed convention of
    2026-10-18, 'below 40 percent'): incompatible iff u >= 0.40 (exactly 0.40 does NOT pass, tolerance 1e-9)."""
    return bool(u >= IDENT_MAX - TOL) if strict else bool(u > IDENT_MAX + TOL)


def compat_matrix(ids: Sequence[str], M: np.ndarray, local: set[frozenset], strict: bool = False) -> np.ndarray:
    """Pair i-j is compatible iff the union identity passes (registered: <= 0.40; strict: < 0.40, see pair_incompatible_by_identity) AND the pair is not in the MMseqs2 local list
    (rule P7); diagonal False."""
    n = len(ids)
    compat = (M < IDENT_MAX - TOL) if strict else (M <= IDENT_MAX + TOL)
    for i in range(n):
        for j in range(i + 1, n):
            if frozenset((ids[i], ids[j])) in local:
                compat[i, j] = compat[j, i] = False
    np.fill_diagonal(compat, False)
    return compat


def selection_for(df: pd.DataFrame, M: np.ndarray, local: set[frozenset], ws: np.ndarray, cap: int, label: str, strict: bool = False) -> tuple[list[int], dict[str, Any]]:
    """df: eligible candidates sorted by rank (rows). Returns indices into df."""
    n = len(df)
    compat = compat_matrix(df.cand_id.tolist(), M, local, strict)
    t = (n - np.arange(n)).astype(float)
    sel, info = lexicographic_selection(compat, [np.ones(n), np.round(np.asarray(ws, dtype=float)), t, t ** 2], cap)
    info["label"] = label
    return sel, info


def clique_number(compat: np.ndarray) -> int:
    import networkx as nx

    n = len(compat)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from((i, j) for i in range(n) for j in range(i + 1, n) if compat[i, j])
    cl, _ = nx.max_weight_clique(G, weight=None)
    return len(cl)


def networkx_lexicographic_check(compat: np.ndarray, s: Sequence[float], cap: int) -> dict[str, Any]:
    """Independent exact check of the first three lexicographic stages by a maximum-weight clique search (NetworkX) with weights A + B s_i + t_i; valid when the
    clique number does not exceed the cap (otherwise the cap binds and the two formulations differ)."""
    import networkx as nx

    n = len(compat)
    if n == 0:
        return {"applicable": True, "size": 0, "sum_s": 0, "sum_t": 0, "set": []}
    G = nx.Graph()
    tt = n - np.arange(n)
    A, B = 10 ** 6, 1000
    for i in range(n):
        G.add_node(i, w=int(A + B * round(float(s[i])) + int(tt[i])))
    G.add_edges_from((i, j) for i in range(n) for j in range(i + 1, n) if compat[i, j])
    cl, _w = nx.max_weight_clique(G, weight="w")
    if len(cl) > cap:
        return {"applicable": False, "clique_number": len(cl)}
    return {"applicable": True, "size": len(cl), "sum_s": int(sum(round(float(s[i])) for i in cl)), "sum_t": int(sum(tt[i] for i in cl)), "set": sorted(int(i) for i in cl)}


def cmd_select(a: argparse.Namespace) -> int:
    h = prereg_check()
    ledger_dir = Path(a.ledger_dir)
    cand = pd.read_csv(ROOT / "reports" / "cross_model_support_candidates.tsv", sep="\t")
    if (cand["prereg_sha256"] != h).any():
        raise SystemExit("candidate table was computed under a different preregistration hash")
    pool, _p, cands = load_pool(ledger_dir)
    # pair lists for the current pool: all novelty-cleared candidates (superset, as the earlier bad_pairs.json), same MMseqs2 call
    nov = novelty_cleared_prod(cands)
    strict = getattr(a, "pair_boundary", "registered") == "strict"            # user-directed convention of 2026-10-18; default = registered rule P7
    local_mode = getattr(a, "local_mode", "registered")
    t0 = time.time()
    all_local = local_pairs_for(ledger_dir, dict(zip(nov.cand_id, nov.sequence)), local_mode, getattr(a, "threads", None))
    atomic_write_text(ROOT / "tmp" / "cms" / "pairs_current.json", json.dumps([[q, t] for q, t, *_ in all_local]))
    atomic_write_text(ROOT / "tmp" / "cms" / "pairs_current_detail.json", json.dumps(all_local))
    print(f"MMseqs2 local pairs among {len(nov)} novelty-cleared candidates: {len(all_local)} incompatible pairs ({time.time() - t0:.0f}s)")
    local = {frozenset((q, t)) for q, t, *_ in all_local}
    el = cand[cand.af2_class.isin(["supported", "partial"]) & cand.b2_class_rederived.isin(list(B2_WEIGHT))].sort_values("rank_position").reset_index(drop=True)
    seqs = el.sequence.tolist()
    M = pair_matrix(seqs)
    print(f"eligible after AF2 class filter: {len(el)} of pool {len(cand)}")
    results: dict[str, Any] = {}
    variants = {"primary": (el, el.total_support.to_numpy(), CAP_SELECTED)}
    sel, info = selection_for(el, M, local, el.total_support.to_numpy(), CAP_SELECTED, "primary", strict)
    compat0 = compat_matrix(el.cand_id.tolist(), M, local, strict)
    info["clique_number_networkx"] = clique_number(compat0) if len(el) else 0
    info["networkx_check"] = networkx_lexicographic_check(compat0, el.total_support.to_numpy(), CAP_SELECTED)
    nxc = info["networkx_check"]
    info["networkx_agrees"] = bool(nxc.get("applicable") and [nxc["size"], nxc["sum_s"], nxc["sum_t"]] == info["stage_optima"][:3])
    results["primary"] = {"selected": [el.cand_id[i] for i in sel], "info": info}
    # reserve
    rest = [i for i in range(len(el)) if i not in sel and all(compat0[i, j] for j in sel)]
    res_df = el.iloc[rest].reset_index(drop=True)
    res_idx: list[int] = []
    if len(rest):
        Mr = M[np.ix_(rest, rest)]
        sr, ir = selection_for(res_df, Mr, local, res_df.total_support.to_numpy(), CAP_RESERVE, "reserve", strict)
        res_idx = [rest[i] for i in sr]
        results["primary"]["reserve_info"] = ir
    results["primary"]["reserve"] = [el.cand_id[i] for i in res_idx]

    def order_key(i: int) -> tuple[float, float]:
        return (-float(el.total_support[i]), float(el.rank_position[i]))

    sel_sorted = sorted(sel, key=order_key)
    res_sorted = sorted(res_idx, key=order_key)
    rows = []
    for lst, idxs in (("selected", sel_sorted), ("reserve", res_sorted)):
        for pos, i in enumerate(idxs, 1):
            others = [j for j in (sel_sorted + (res_sorted if lst == "reserve" else [])) if j != i]
            rows.append({"list": lst, "position": pos, "cand_id": el.cand_id[i], "rank_position": int(el.rank_position[i]), "length": int(el.length[i]), "family": el.id_family[i],
                         "af2_class": el.af2_class[i], "af2_k": int(el.af2_k[i]), "boltz2_class": el.b2_class_rederived[i], "boltz2_B": int(el.b2_B[i]), "total_support": int(el.total_support[i]),
                         "b2_iptm_6X18_mature": round(float(el.b2_iptm_6X18_mature[i]), 3), "af2_median_ipsae": round(float(el.af2_median_ipsae[i]), 3) if pd.notna(el.af2_median_ipsae[i]) else "",
                         "max_union_identity_to_others": round(float(max(M[i, j] for j in others)), 3) if others else 0.0, "sequence": el.sequence[i]})
    out = pd.DataFrame(rows)
    old_ids = set(pd.read_csv(ROOT / "tmp" / "cms" / "snapshot" / "draft_submission_15.csv")["name"])
    out.insert(3, "in_old_draft", out["cand_id"].isin(old_ids))
    write_tsv(out, ROOT / "reports" / "revised_draft_selection.tsv")
    sub = out[out["list"] == "selected"]
    atomic_write_text(ROOT / "reports" / "revised_draft_submission_15.csv", "name,sequence,molecule_class\n" + "".join(f"{r.cand_id},{r.sequence},protein\n" for r in sub.itertuples()))
    # sensitivities (reported, never used for the primary result)
    sens: dict[str, Any] = {}
    def run_variant(name: str, sub_df: pd.DataFrame, wcol: str) -> None:
        sub_df = sub_df.sort_values("rank_position").reset_index(drop=True)
        if len(sub_df) == 0:
            sens[name] = {"n_eligible": 0, "size": 0, "selected": []}
            return
        Mv = pair_matrix(sub_df.sequence.tolist())
        sv, iv = selection_for(sub_df, Mv, local, sub_df[wcol].to_numpy(), CAP_SELECTED, name, strict)
        sens[name] = {"n_eligible": int(len(sub_df)), "size": len(sv), "selected": [sub_df.cand_id[i] for i in sv], "total_support": int(sub_df[wcol].iloc[sv].sum()), "unique": iv["unique"]}

    run_variant("P8-1 pose-only AF2 (criterion 6 dropped)", cand[cand.af2_class_pose_only.isin(["supported", "partial"])], "total_support_pose_only")
    run_variant("P8-2 Boltz-2 weight = B", cand[cand.af2_class.isin(["supported", "partial"])], "total_support_b2count")
    run_variant("P8-3a supported only", cand[cand.af2_class == "supported"], "total_support")
    run_variant("P8-3b supported and Boltz-2 not fragile", cand[(cand.af2_class == "supported") & (cand.b2_class_rederived != "fragile")], "total_support")
    run_variant("no AF2 filter (all depth-complete, for reference)", cand[cand.af2_class != "incomplete"], "total_support")
    # Option E (NOT preregistered, labelled as such in the report): completion of the primary list to 15 from the whole pool. Lexicographic: size <= 15, number of candidates
    # that are non-divergent under the primary rule, pose-only total support, rank tie-break. No threshold is changed; it only relaxes the exclusion of `divergent`.
    allc = cand[cand.af2_class != "incomplete"].sort_values("rank_position").reset_index(drop=True)
    Ma = pair_matrix(allc.sequence.tolist())
    ca = compat_matrix(allc.cand_id.tolist(), Ma, local, strict)
    na = len(allc)
    ta = (na - np.arange(na)).astype(float)
    nondiv = allc.af2_class.isin(["supported", "partial"]).to_numpy().astype(float)
    sE, iE = lexicographic_selection(ca, [np.ones(na), nondiv, np.round(allc.total_support_pose_only.to_numpy(dtype=float)), ta, ta ** 2], CAP_SELECTED)
    sens["E completion to 15 (not preregistered)"] = {"n_eligible": na, "size": len(sE), "selected": [allc.cand_id[i] for i in sE], "n_non_divergent": int(nondiv[sE].sum()),
                                                       "total_support": int(allc.total_support_pose_only.iloc[sE].sum()), "unique": iE["unique"], "stage_optima": iE["stage_optima"]}
    # old draft comparison
    old = pd.read_csv(ROOT / "tmp" / "cms" / "snapshot" / "draft_submission_15.csv")
    # Option F (NOT preregistered): keep the primary list and extend it with the largest compatible set of further candidates whose five POSE criteria hold in at least one AF2
    # condition (pose-only class supported/partial), up to 15 in total; lexicographic: size, pose-only total support, rank tie-break.
    prim_ids = [el.cand_id[i] for i in sel_sorted]
    ext_pool = allc[~allc.cand_id.isin(prim_ids) & allc.af2_class_pose_only.isin(["supported", "partial"])].reset_index(drop=True)
    idx_all = {cid: i for i, cid in enumerate(allc.cand_id)}
    keep = [i for i in range(len(ext_pool)) if all(ca[idx_all[ext_pool.cand_id[i]], idx_all[q]] for q in prim_ids)]
    ext_pool = ext_pool.iloc[keep].reset_index(drop=True)
    if len(ext_pool):
        Me = pair_matrix(ext_pool.sequence.tolist())
        ce = compat_matrix(ext_pool.cand_id.tolist(), Me, local, strict)
        ne = len(ext_pool)
        te = (ne - np.arange(ne)).astype(float)
        sF, iF = lexicographic_selection(ce, [np.ones(ne), np.round(ext_pool.total_support_pose_only.to_numpy(dtype=float)), te, te ** 2], CAP_SELECTED - len(prim_ids))
        ext_ids = [ext_pool.cand_id[i] for i in sF]
    else:
        ext_ids, iF = [], {"unique": True}
    sens["F primary list plus compatible pose-only extension (not preregistered)"] = {"n_eligible": int(len(ext_pool)), "size": len(prim_ids) + len(ext_ids), "selected": prim_ids + ext_ids,
                                                                                    "n_extension": len(ext_ids), "unique": iF["unique"]}
    results["sensitivities"] = sens
    srows = []
    for name, v in sens.items():
        sub_ = cand.set_index("cand_id")
        for pos, cid in enumerate(v["selected"], 1):
            r = sub_.loc[cid]
            srows.append({"variant": name, "n_eligible": v["n_eligible"], "size": v["size"], "position_unordered": pos, "cand_id": cid, "rank_position": int(r.rank_position), "af2_class": r.af2_class,
                          "af2_k": r.af2_k, "af2_k_pose_only": r.af2_k_pose_only, "boltz2_class": r.b2_class_rederived, "boltz2_B": r.b2_B, "in_old_draft": cid in old_ids, "in_primary": cid in set(sub["cand_id"]), "sequence": r.sequence})
    write_tsv(pd.DataFrame(srows), ROOT / "reports" / "revised_draft_selection_sensitivities.tsv")
    results["old_draft"] = old["name"].tolist()
    results["prereg_sha256"] = h
    results["n_pool"] = int(len(cand))
    results["n_eligible"] = int(len(el))
    results["n_novelty_cleared"] = int(len(nov))                    # verifier fix: the report text must not hard-code the size of the pair-list set or the ledger state
    results["n_local_pairs"] = int(len(all_local))
    results["ledger_dir"] = str(ledger_dir)
    results["pair_boundary"] = "strict" if strict else "registered"
    results["local_mode"] = local_mode
    results["pair_measure"] = PAIR_MEASURE
    atomic_write_text(ROOT / "tmp" / "cms" / "selection_results.json", json.dumps(results, indent=1, default=str))
    print(json.dumps({k: v for k, v in results.items() if k not in ("old_draft",)}, indent=1, default=str)[:6000])
    print(out.drop(columns=["sequence"]).to_string(index=False))
    return 0


# ------------------------------------------------------------------------------------------------------------------------------ report blocks

AF2_COND_LABEL = {"6X18_mature": "6X18 mature", "6X18_met_extended": "6X18 Met-ext.", "7KI0_mature": "7KI0 mature", "7KI0_met_extended": "7KI0 Met-ext."}


def control_reference_ranges(ctl: pd.DataFrame) -> dict[str, dict[str, tuple[float, float]]]:
    """min-max over the four AF2 conditions of the per-control-sequence saved-structure values (ipSAE(min), depth of residues 1-3) per class."""
    sel = ctl[ctl["selected"] & (ctl["predictor"] == "af2") & ctl["model_id"].isin(["6X18_active", "7KI0_active"]) & ctl["terminal_scenario"].isin(["mature", "met_extended"])]
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for cls, g in sel.groupby("ctrl_class"):
        out[cls] = {"ipsae": (float(g["pred_ipsae_min"].min()), float(g["pred_ipsae_min"].max())), "depth": (float(g["geom_tip_depth_res1to3_A"].min()), float(g["geom_tip_depth_res1to3_A"].max()))}
    return out


def describe_pose_failures(g: pd.DataFrame) -> str:
    bad = g[~g["pose5"].astype(bool)]
    if bad.empty:
        return ""
    parts = []
    tf = bad["geom_tip_contact_fraction"].astype(float)
    cc = sorted(set(str(x) for x in bad["geom_contact_class"]))
    ext = bad["geom_mem_atoms_exterior_n"].astype(float)
    parts.append(f"tip contact fraction {tf.min():.2f}-{tf.max():.2f} (threshold 0.66)" if len(bad) > 1 else f"tip contact fraction {tf.iloc[0]:.2f} (threshold 0.66)")
    if any(c != "dual" for c in cc):
        parts.append("contact class " + "/".join(cc))
    if bad["geom_reverse_orientation"].map(_tobool).eq(True).any():
        parts.append("reversed orientation")
    if (ext > 0).any():
        parts.append(f"{int(ext.max())} exterior atoms at most")
    return "; ".join(parts)


def dossier_block(c: pd.DataFrame, d: pd.DataFrame, draft_ids: list[str], sel_ids: list[str], refs: Mapping[str, Any], conflicts: Mapping[str, str]) -> str:
    lines = ["## 3. Dossiers of the 15 draft designs", "",
             "Each dossier: AF2 table (saved model per condition; `limit` = control-matched severe-overlap limit of that condition), Boltz-2 scenario pass counts on the principal construct, and four sentences generated from the numbers of the table by `scripts/cross_model_support.py report` (AF2 cross-check, Boltz-2 consistency, descriptors, decision). "
             "AF2 control references (saved structure per control sequence, min-max over the four conditions): ipSAE(min) full agonists "
             f"{refs['full_agonist']['ipsae'][0]:.2f}-{refs['full_agonist']['ipsae'][1]:.2f}, GLP-1(9-36)NH2 {refs['partial_agonist']['ipsae'][0]:.2f}-{refs['partial_agonist']['ipsae'][1]:.2f}, exendin(9-39) {refs['antagonist']['ipsae'][0]:.2f}-{refs['antagonist']['ipsae'][1]:.2f}, "
             f"decoys {refs['decoy']['ipsae'][0]:.3f}-{refs['decoy']['ipsae'][1]:.3f} (6X18 only); depth of residues 1-3 (A) full agonists {refs['full_agonist']['depth'][0]:.1f}-{refs['full_agonist']['depth'][1]:.1f}, GLP-1(9-36)NH2 "
             f"{refs['partial_agonist']['depth'][0]:.1f}-{refs['partial_agonist']['depth'][1]:.1f}, exendin(9-39) {refs['antagonist']['depth'][0]:.1f} to {refs['antagonist']['depth'][1]:.1f}. These are descriptive ranges of 1-3 control sequences, not thresholds.", "",
             md_table(c[c.cand_id.isin(draft_ids)].set_index("cand_id").loc[draft_ids].reset_index().assign(revised=lambda x: np.where(x.cand_id.isin(sel_ids), "stays", "leaves"), total_support=lambda x: x.total_support.astype(int).astype(str)),
                      ["cand_id", "rank_position", "length", "af2_k", "af2_class", "af2_k_pose_only", "b2_mature", "b2_met_extended", "b2_tag_adaptyv_cterm", "b2_tag_adaptyv_cterm_met", "b2_class_rederived", "total_support", "revised"],
                      ["candidate", "rank", "len", "AF2 k (all six)", "AF2 class", "AF2 k (pose only)", "B2 mature", "B2 Met", "B2 tag", "B2 tag+Met", "B2 class", "total support", "revised list"]), ""]
    for cid in draft_ids:
        r = c[c.cand_id == cid].iloc[0]
        g = d[d.cand_id == cid].copy()
        g["cond"] = [condition_key(m, s) for m, s in zip(g.model_id, g.terminal_scenario)]
        g["order"] = g.cond.map({k: i for i, k in enumerate(AF2_COND_LABEL)})
        g = g.sort_values("order")
        tab = g.assign(cond=g.cond.map(AF2_COND_LABEL), ok=np.where(g.supported.astype(bool), "yes", "no"), limit=g.limit.astype(int).astype(str), geom_n_severe_overlaps=g.geom_n_severe_overlaps.astype(int).astype(str),
                       geom_mem_atoms_exterior_n=g.geom_mem_atoms_exterior_n.astype(int).astype(str))
        tab["ctc"] = tab.geom_contact_class.astype(str) + np.where(tab.geom_reverse_orientation.map(_tobool).eq(True), " reversed", "")
        n_ov = int((g.geom_n_severe_overlaps.astype(float) <= g.limit.astype(float)).sum())
        k5 = int(g.pose5.astype(bool).sum())
        k = int(r.af2_k)
        pf = describe_pose_failures(g)
        s1 = (f"AF2 cross-check: class {r.af2_class} (support count {k} of 4); the five pose criteria hold in {k5} of 4 applicable conditions and the severe-overlap count is within the control-matched limit in {n_ov} of 4 "
              f"(counts {', '.join(str(int(x)) for x in g.geom_n_severe_overlaps)} against limits {', '.join(str(int(x)) for x in g.limit)})")
        if k5 < 4:
            s1 += f"; the pose criteria fail in {4 - k5} condition(s): {pf}."
        elif k < 4:
            s1 += "; the shortfall is a collision count only and the pose criteria hold in every condition."
        else:
            s1 += "."
        s2 = (f"Boltz-2 (principal construct, same criteria) passes {r.b2_mature} mature, {r.b2_met_extended} Met-extended, {r.b2_tag_adaptyv_cterm} tag and {r.b2_tag_adaptyv_cterm_met} tag+Met replicates, "
              f"so {int(r.b2_B)} of 4 scenarios hold (class {r.b2_class_rederived}); ipTM at 6X18 mature is {r.b2_iptm_6X18_mature:.3f} for Boltz-2 and {r.af2_6X18_mature_iptm:.3f} for AF2.")

        def where(v: float, rng: tuple[float, float]) -> str:
            return "below" if v < rng[0] - 1e-9 else "above" if v > rng[1] + 1e-9 else "within"
        ip = r.af2_median_ipsae
        fa = refs["full_agonist"]
        # verifier fix: a null ipSAE (no residue pair under the PAE cut-off; stored empty, never 0) is dropped from the median, so say how many conditions the median rests on
        n_ip = int(g["pred_ipsae"].notna().sum())
        ip_note = "" if n_ip == len(g) else f"; {len(g) - n_ip} of {len(g)} conditions have no ipSAE value (no residue pair under the PAE cut-off) and are ignored by the median"
        s3 = ("Descriptors (no class uses them): AF2 ipSAE(min) median " + (f"{ip:.3f} over {n_ip} of {len(g)} conditions ({where(ip, fa['ipsae'])} the full-agonist control range{ip_note})" if pd.notna(ip) else "not available in any condition") +
              f", residues 1-3 depth {r.af2_median_depth:.1f} A ({where(r.af2_median_depth, fa['depth'])} the full-agonist range; Boltz-2 at 6X18 mature {r.b2_depth_6X18_mature:.1f} A), "
              f"design-versus-refold RMSD {r.af2_median_refold_rmsd:.1f} A (no control reference).")
        if r.cand_id in sel_ids:
            s4 = (f"Revised list: stays (total support {int(r.total_support)})" + (f"; AF2 partial, kept because only {len(sel_ids)} non-divergent designs are mutually compatible." if int(r.af2_k) < 3 else "."))
        elif r.af2_class == "divergent":
            why = ("the five pose criteria hold in all four conditions and only the collision count exceeds the matched limit, so it would be supported under the pose-only sensitivity" if int(r.af2_k_pose_only) == 4 else
                   f"the pose criteria hold in only {int(r.af2_k_pose_only)} of 4 conditions")
            s4 = f"Revised list: leaves, AF2 class divergent under the preregistered rule ({why})."
        else:
            s4 = f"Revised list: leaves although not divergent, because it is outside the maximum compatible set (conflicts with selected members: {conflicts.get(cid, 'n/a')})."
        lines += [f"### {cid}", "",
                  md_table(tab, ["cond", "limit", "ok", "pred_iptm", "pred_ipsae", "pred_rmsd_design_vs_refold_A", "geom_tip_contact_fraction", "geom_tip_containment", "geom_tip_depth_res1to3_A", "geom_n_severe_overlaps", "ctc", "geom_mem_atoms_exterior_n"],
                           ["AF2 condition", "overlap limit", "all six", "ipTM", "ipSAE(min)", "refold RMSD (A)", "tip contact", "containment", "depth 1-3 (A)", "overlaps", "contact class", "exterior atoms"]), "",
                  " ".join([s1, s2, s3, s4]), ""]
    return "\n".join(lines)


def cmd_report(a: argparse.Namespace) -> int:
    h = prereg_check()
    c = pd.read_csv(ROOT / "reports" / "cross_model_support_candidates.tsv", sep="\t")
    d = pd.read_csv(ROOT / "reports" / "cross_model_support_af2_conditions.tsv", sep="\t")
    sel = pd.read_csv(ROOT / "reports" / "revised_draft_selection.tsv", sep="\t")
    sens = pd.read_csv(ROOT / "reports" / "revised_draft_selection_sensitivities.tsv", sep="\t")
    res = json.load(open(ROOT / "tmp" / "cms" / "selection_results.json"))
    if c["prereg_sha256"].iloc[0] != h:
        raise SystemExit("candidate table was computed under a different preregistration hash")
    draft_ids = pd.read_csv(ROOT / "tmp" / "cms" / "snapshot" / "draft_submission_15.csv")["name"].tolist()
    ctl = load_control_tables()
    refs = control_reference_ranges(ctl)
    local = {frozenset(x[:2]) for x in json.load(open(ROOT / "tmp" / "cms" / "pairs_current_detail.json"))}
    sel_ids = sel[sel["list"] == "selected"]["cand_id"].tolist()
    el = c[c.af2_class.isin(["supported", "partial"])].sort_values("rank_position").reset_index(drop=True)
    seq = dict(zip(c.cand_id, c.sequence))
    # verifier fix: ledger state and pair-list size come from the data of this run (no hard-coded snapshot path or count)
    ledger_used = Path(str(c["ledger_dir"].iloc[0]))
    ledger_label = _relative_label(ledger_used)
    n_nov_txt = str(res["n_novelty_cleared"]) if "n_novelty_cleared" in res else str(len(novelty_cleared_prod(pd.read_parquet(ledger_used / "candidates.parquet"))))

    strict = res.get("pair_boundary", "registered") == "strict"

    def conflicts_with(cid: str) -> str:
        out = []
        for q in sel_ids:
            u = pair_value(seq[cid], seq[q])
            loc = frozenset((cid, q)) in local
            ui = pair_incompatible_by_identity(u, strict)
            if ui or loc:
                out.append(f"{q[4:]} ({'union %.2f' % u if ui else ''}{' + ' if (ui and loc) else ''}{'MMseqs2 local' if loc else ''})")
        return "; ".join(out) if out else "none"

    conflicts = {cid: conflicts_with(cid) for cid in draft_ids if cid not in sel_ids}
    # ---- section 2: classes over the pool
    n = len(c)
    ct = pd.crosstab(c.af2_class, c.b2_class_rederived).reindex(index=["supported", "partial", "divergent"], columns=["robust", "partial", "fragile"]).fillna(0).astype(int)
    ct_po = pd.crosstab(c.af2_class_pose_only, c.b2_class_rederived).reindex(index=["supported", "partial", "divergent"], columns=["robust", "partial", "fragile"]).fillna(0).astype(int)
    kdist = c.af2_k.value_counts().reindex(range(5)).fillna(0).astype(int)
    kdist_po = c.af2_k_pose_only.value_counts().reindex(range(5)).fillna(0).astype(int)
    overlap_only = int(((c.af2_k == 0) & (c.af2_k_pose_only == 4)).sum())
    fail_counts: dict[str, int] = {}
    for key in AF2_COND_LABEL:
        for s in c[f"af2_{key}_failed"].fillna(""):
            for tok in [x for x in s.split(",") if x]:
                fail_counts[tok] = fail_counts.get(tok, 0) + 1
    chk = json.load(open(ROOT / "tmp" / "cms" / "candidates_crosscheck.json"))
    lines2 = ["## 2. Classes of the depth-complete, novelty-cleared pool", "",
              f"Pool = {n} candidates (ledger tables of `{ledger_label}`, ranking `ledger/rank_autopilot`, gated in, production stage, evidence depth complete, novelty cleared); all {int(c.af2_k.notna().sum())} have the four applicable AF2 rows and no value of the six criteria is missing "
              f"(missing values: {int(c.af2_n_missing_values.sum())}; duplicate rows: {int(c.af2_duplicate_rows.sum())}). Preregistration hash `{h[:12]}`. Candidate table: `reports/cross_model_support_candidates.tsv`; per-condition AF2 rows: `reports/cross_model_support_af2_conditions.tsv`.", "",
              f"**Cross-check of the Boltz-2 part.** The scenario pass counts and the candidate class re-derived here from `ledger/predictions.parquet` reproduce the ledger's stored `rev_terminal_scenarios_json` for all {n} candidates x 4 scenarios "
              f"({len(chk['scenario_count_mismatches'])} mismatching counts, {len(chk['class_mismatches'])} mismatching classes).", "",
              "### 2.1 AF2 class (primary: all six criteria) by Boltz-2 class", "", md_table(ct.reset_index().rename(columns={"af2_class": "AF2 class \\ Boltz-2 class"})), "",
              f"AF2 support count k: " + ", ".join(f"k={i}: {int(v)}" for i, v in kdist.items()) + f". Classes: supported {int((c.af2_class == 'supported').sum())}, partial {int((c.af2_class == 'partial').sum())}, divergent {int((c.af2_class == 'divergent').sum())}. "
              f"Sensitivity P8-4 (cut at 2 of 4 for `supported`; class counts only): supported {int((c.af2_k >= 2).sum())}, partial {int((c.af2_k == 1).sum())}, divergent {int((c.af2_k == 0).sum())}; the set of divergent candidates is unchanged.", "",
              "### 2.2 Why candidates are divergent: the collision criterion", "",
              f"Criteria that fail in the 4 x {n} = {4 * n} candidate-condition pairs (a pair can fail several): " + ", ".join(f"{k} {v}" for k, v in sorted(fail_counts.items(), key=lambda kv: -kv[1])) + ". "
              f"Of the {int((c.af2_class == 'divergent').sum())} divergent candidates, **{overlap_only} satisfy the five pose criteria in all four conditions and fail only the severe-overlap limit** (pose-only class supported); "
              f"{int(((c.af2_k == 0) & (c.af2_k_pose_only < 4)).sum())} fail the pose criteria in at least one condition as well. This matches the calibration finding that AF2 candidate structures carry more collisions than the matched control structures "
              "(candidate median 15 severe overlaps at 6X18 mature against 3 for pose-matched full agonists; `reports/af2_calibration.md`), and the controls of section 1 show that the same rule also calls oxyntomodulin (five pose criteria hold in 4 of 4 conditions) and exendin-P5 (3 of 4) divergent although their pose criteria hold wherever the collision count is the only failing criterion.", "",
              "Pose-only sensitivity (P8-1; criterion 6 dropped): AF2 support count k: " + ", ".join(f"k={i}: {int(v)}" for i, v in kdist_po.items()) + ".", "",
              md_table(ct_po.reset_index().rename(columns={"af2_class_pose_only": "pose-only AF2 class \\ Boltz-2 class"})), ""]
    write_block("pool", "\n".join(lines2))
    write_block("dossiers", dossier_block(c, d, draft_ids, sel_ids, refs, conflicts))
    # ---- section 4: revised selection
    prim = res["primary"]
    info = prim["info"]
    old_in = [x for x in draft_ids if x in sel_ids]
    old_out = [x for x in draft_ids if x not in sel_ids]
    new_in = [x for x in sel_ids if x not in draft_ids]
    rowc = c.set_index("cand_id")

    def reason(cid: str) -> str:
        r = rowc.loc[cid]
        if r.af2_class == "divergent":
            return ("divergent (k=0), pose criteria hold in all 4 AF2 conditions, collision count above the matched limit" if int(r.af2_k_pose_only) == 4 else
                    f"divergent (k=0), AF2 pose criteria hold in only {int(r.af2_k_pose_only)} of 4 conditions")
        return f"not divergent (k={int(r.af2_k)}) but outside the maximum compatible set; conflicts: {conflicts.get(cid, conflicts_with(cid))}"

    lines4 = ["## 4. Revised selection", "",
              f"**Result under the preregistered rule: the largest set of mutually compatible, non-divergent designs has {len(sel_ids)} members, not 15** (shortfall {CAP_SELECTED - len(sel_ids)}). "
              f"Of the {n} pool candidates {len(el)} are non-divergent (AF2 class supported or partial); the exact maximum clique of the strict compatibility graph on these {len(el)} has size {info['clique_number_networkx']} "
              f"(MILP and NetworkX agree: {info.get('networkx_agrees')}; optimum of every lexicographic stage unique: {info['unique']}). Stage optima: size {info['stage_optima'][0]}, total support {info['stage_optima'][1]}, rank tie-break {info['stage_optima'][2]}. "
              f"No compatible non-divergent reserve exists: the reserve list is empty because every other non-divergent candidate conflicts with at least one selected design (single-swap options below).", "",
              f"Pair rule (P7{', STRICT boundary: user-directed convention of 2026-10-18' if strict else ''}; union identity evaluated with the {PAIR_MEASURE} measure): union identity {'>= 0.40' if strict else '> 0.40'} or an MMseqs2 local alignment with identity >= 0.40 and coverage >= 0.5 on either side makes a pair incompatible; the MMseqs2 list was recomputed on the {n_nov_txt} novelty-cleared candidates of `{ledger_label}` with the call of `check_requirements.py::mmseqs_local_pairs` "
              f"(`tmp/cms/pairs_current.json`, {len(local)} incompatible pairs; the earlier list `tmp/mm_pool/bad_pairs.json` is kept). No teammate sequences were available.", "",
              "Ordering rule of the lists: descending total support (Boltz-2 class weight 2/1/0 + AF2 support count), then ascending campaign rank position.", "",
              "### 4.1 Revised list (`reports/revised_draft_selection.tsv`, `reports/revised_draft_submission_15.csv`)", "",
              md_table(sel, ["list", "position", "cand_id", "in_old_draft", "rank_position", "length", "af2_class", "af2_k", "boltz2_class", "boltz2_B", "total_support", "b2_iptm_6X18_mature", "af2_median_ipsae", "max_union_identity_to_others"],
                       ["list", "#", "candidate", "in old draft", "rank", "len", "AF2 class", "AF2 k", "Boltz-2 class", "B (of 4)", "total support", "Boltz-2 ipTM 6X18 mature", "AF2 ipSAE(min) median", "max union identity to others"]), "",
              "### 4.2 Comparison with the old draft", "",
              f"Stay ({len(old_in)} of 15): " + ", ".join(x[4:] for x in old_in) + f". Enter ({len(new_in)}): " + ", ".join(f"{x[4:]} (rank {int(rowc.loc[x].rank_position)}, AF2 {rowc.loc[x].af2_class}, Boltz-2 {rowc.loc[x].b2_class_rederived})" for x in new_in) + ".", "",
              "| leaves | rank | reason |", "|---|---|---|"]
    lines4 += [f"| {x[4:]} | {int(rowc.loc[x].rank_position)} | {reason(x)} |" for x in old_out]
    lines4 += ["", f"Check: old draft members that are divergent: {sum(rowc.loc[x].af2_class == 'divergent' for x in draft_ids)} of 15; the revised list contains {sum(rowc.loc[x].af2_class == 'divergent' for x in sel_ids)} divergent designs.", ""]
    # single swap options
    comp_sel = compat_matrix(el.cand_id.tolist(), pair_matrix(el.sequence.tolist()), local, strict)
    idx = {cid: i for i, cid in enumerate(el.cand_id)}
    swap_rows = []
    for cid in el.cand_id:
        if cid in sel_ids:
            continue
        bad = [q for q in sel_ids if not comp_sel[idx[cid], idx[q]]]
        if len(bad) <= 1:
            r = rowc.loc[cid]
            swap_rows.append({"candidate": cid, "rank": int(r.rank_position), "AF2 class": r.af2_class, "AF2 k": int(r.af2_k), "Boltz-2 class": r.b2_class_rederived, "total support": int(r.total_support),
                              "conflicts with": ", ".join(q[4:] for q in bad) or "none (would extend the list)"})
    lines4 += ["### 4.3 Single-swap reserve options", "", "Non-divergent candidates that conflict with at most one member of the revised list (they can replace that member, or extend the list if they conflict with none):", "",
               md_table(pd.DataFrame(swap_rows)) if swap_rows else "None: every other non-divergent candidate conflicts with at least two selected designs.", ""]
    # sensitivities
    srows = []
    for name, v in res["sensitivities"].items():
        srows.append({"variant": name, "eligible": v["n_eligible"], "largest set": v["size"], "of which in primary list": len(set(v["selected"]) & set(sel_ids)), "of which in old draft": len(set(v["selected"]) & set(draft_ids)),
                      "non-divergent members": (v.get("n_non_divergent") if "n_non_divergent" in v else int(sum(rowc.loc[x].af2_class != "divergent" for x in v["selected"])))})
    lines4 += ["### 4.4 Sensitivity analyses declared in P8 (and two completion options that were NOT preregistered)", "",
               "Each row repeats the exact lexicographic optimisation with the stated change. Options E and F were added after the primary result showed the shortfall; they are completion options for the coordinator, labelled as such, and change no definition.", "",
               md_table(pd.DataFrame(srows)), "",
               "Member lists: `reports/revised_draft_selection_sensitivities.tsv`.", ""]
    write_block("selection", "\n".join(lines4))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["controls", "candidates", "select", "report", "all"])
    ap.add_argument("--ledger-dir", default=str(ROOT / "tmp" / "cms" / "snapshot"), help="directory with ranking.parquet, candidates.parquet, predictions.parquet (default: the frozen snapshot)")
    ap.add_argument("--allow-overwrite-frozen-outputs", action="store_true",
                    help="allow a non-default --ledger-dir to overwrite the frozen-snapshot outputs in reports/ (default: refuse unless GLP1R_ROOT points to a sandbox root)")
    ap.add_argument("--pair-boundary", choices=["registered", "strict"], default="registered",
                    help="union-identity boundary of the pair rule: registered (P7: exactly 0.40 is compatible, default) or strict (user-directed convention of 2026-10-18: exactly 0.40 is NOT compatible)")
    ap.add_argument("--local-mode", choices=list(LOCAL_MODES), default="registered",
                    help="MMseqs2 local view: registered (easy-search -s 8, default), exhaustive (every pair aligned) or union of both")
    ap.add_argument("--threads", type=int, default=None, help="MMseqs2 threads (default: tool default)")
    ap.add_argument("--pair-measure", choices=list(PAIR_MEASURES), default="reference",
                    help="evaluation of the union identity: reference (default; scripts/pair_identity_reference.py, argument-order dependent) or conservative (highest identity of any co-optimal global alignment, order-independent)")
    a = ap.parse_args()
    global PAIR_MEASURE
    PAIR_MEASURE = a.pair_measure
    refusal = guard_frozen_outputs(Path(a.ledger_dir), ROOT / "tmp" / "cms" / "snapshot", "GLP1R_ROOT" in os.environ, a.allow_overwrite_frozen_outputs)
    if refusal and a.command != "report":          # `report` only re-renders the tables that are already in reports/
        raise SystemExit(refusal)
    steps = {"controls": [cmd_controls], "candidates": [cmd_candidates], "select": [cmd_select], "report": [cmd_report], "all": [cmd_controls, cmd_candidates, cmd_select, cmd_report]}[a.command]
    for f in steps:
        rc = f(a)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Sequential gates, Pareto comparison and diversity-aware selection (`glp1r rank`).

What this module does:
  1. eligibility / valid sequence / format / provenance (known-binder derivatives, controls, fixtures fail)       -> rev_eligibility_review
  2. serious geometry/assay incompatibilities in the PRINCIPAL stratum (ECD-only and reversed poses never qualify)  -> rank_gate2_pass
  3. support for binding and a specific activation hypothesis                                                     -> rank_gate3_pass
       * calibrated mode needs control-benchmark thresholds from configs/ranking.yaml; with null thresholds a calibrated gate
         is refused (UncalibratedGateError) and `auto` mode falls back to labelled `mechanism_hypothesis` mode (logical criteria)
  4. Pareto non-dominated sorting over five exposed axes (activation plausibility, binding support, assay robustness,
     expression prospects, novelty); a convenience scalar (equal weights) only orders candidates inside a front, with a
     weight-sensitivity analysis (Kendall tau, top-k overlap, selection frequency)
  5. diversity-aware selection (at most N per backbone/pose/sequence cluster; no guaranteed family slots) + a separate reserve

Evidence handling rules enforced here:
  * replicate predictions are aggregated only WITHIN a stratum (receptor state, construct, terminal scenario, template mode,
    predictor); `aggregate_strata` raises PoolingError if asked to group by fewer keys; strata are never pooled;
  * the principal hypothesis is evaluated on active-state geometry; inactive/unknown-state and other-format strata are reported
    as separate sensitivity fields and can never reject a candidate;
  * template/initial-guess assisted evidence (`assisted_only` tier) and independent evidence are different tiers: never pooled,
    never compared in one Pareto front;
  * correlated confidence metrics are folded into ONE axis (binding_support);
  * missing evidence is `insufficient_evidence`, never a pass and never a rejection.

Evidence depth (docs/evidence_depth_selection_spec.md): exploratory ranking (it allocates compute; `rank_selected_exploratory`) and the FINAL pool (`rank_selected`,
`rank_reserve`, `rank_selected_provisional`: what export and readiness use) are different things. A candidate enters the final pool only if its `rank_evidence_depth`
(src/glp1r_design/evidence_depth.py: the autopilot's finalist definition applied to the ledger, geometry evaluated for every required row) reaches
`selection.require_evidence_depth` (production: complete). The same order and the same diversity caps apply to the pool's own members; a short pool is reported with
its exact shortfall and the bar is never lowered.

Pairwise sequence identity (docs/pairwise_identity_spec.md): the competition checks the similarity between a participant's own submitted sequences; the
organisers' threshold and measure are NOT public. `selection.pairwise_identity` (configs/ranking.yaml; default 0.40, a project convention over a conservative
measure) caps the identity between any two members of every selected list; the final pool and the reserve are built so that EVERY pair of ranked + reserve
satisfies it, and a maximum-weight-clique search never returns fewer designs than the greedy walk.

Terminal format (docs/format_gate_spec.md): every family's tested molecular form (initiator Met, tags, termini) is unresolved, which blocks clearing
(`FORMAT_UNRESOLVED`). Two separate pieces deal with it. (A) Evidence, always computed and informational (`rev_terminal_*`): whether the descriptive
geometry criteria of configs/geometry.yaml hold in EACH modelled terminal scenario of the candidate's principal stratum keys (scenarios are separate
strata, never pooled; added Met/tail residues are verified out of the designed-chain metrics). (B) A default-OFF switch that only the project owner can turn
on (`export.accept_exploratory_format` with the owner's statement and UTC date; a plain `true` is refused): it relaxes ONLY the blocking
`FORMAT_UNRESOLVED` of exploratory-unresolved families for candidates whose terminal robustness is `robust`, leaves every other gate, novelty and
provenance rule untouched, keeps the family status `unresolved` and keeps the flag `FORMAT_UNRESOLVED_ACCEPTED_BY_USER` visible in every output.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import common, evidence_depth as ED, ledger as L, pair_identity as PI, pair_local as PL, pair_select as PS, paths, rules as RULES, schemas as S
from .schemas import Layout

RANK_CODE_VERSION = "1.0.0"
MAX_VERIFY_ROUNDS = 8                  # local-alignment verification of the selected lists (pairwise identity): rounds until no new conflict appears
AXES = ("activation_plausibility", "binding_support", "assay_robustness", "expression_prospects", "novelty")
TESTS = ("is_true", "is_false", "equals", "not_equal", "equals_zero", "greater_than_zero", "at_most", "at_least")
NORMS = ("natural01", "percent", "ratio_prefix", "percentile", "exp_decay")
DERIVED = ("principal_joint_pass_rate", "construct_insensitive_fraction")
TIER_ORDER = {"independent": 0, "assisted_only": 1, "none": 2}

# calibrated threshold name -> (role, operator, level)
CALIBRATED_SPECS: dict[str, tuple[str, str, str]] = {
    "tip_contact_fraction_min": ("tip_contact_fraction", ">=", "replicate"),
    "tip_containment_min": ("tip_containment", ">=", "replicate"),
    "region_fill_min": ("region_fill", ">=", "replicate"),
    "severe_overlap_count_max": ("severe_overlap_count", "<=", "replicate"),
    "iptm_min": ("iptm", ">=", "stratum"),
    "ipsae_min": ("ipsae", ">=", "stratum"),
    "interface_pae_max_A": ("interface_pae", "<=", "stratum"),
}


class ConfigError(ValueError):
    """configs/ranking.yaml is inconsistent."""


class UncalibratedGateError(RuntimeError):
    """A calibrated gate was requested but required thresholds are null or lack calibration evidence."""


class PoolingError(ValueError):
    """Aggregation was asked to pool across receptor states/constructs/terminal scenarios/template modes."""


class UnitError(ValueError):
    """A column expected in [0, 1] holds values outside that range (e.g. percentages)."""


class TestModeError(RuntimeError):
    """Test mode misuse (fixtures may only be ranked/exported outside the real project tree)."""


# --------------------------------------------------------------------------------------------- configuration


def validate_config(cfg: Mapping[str, Any]) -> None:
    problems: list[str] = []
    if cfg.get("mode") not in ("auto", "calibrated", "mechanism_hypothesis"):
        problems.append("mode must be auto | calibrated | mechanism_hypothesis")
    cols = cfg.get("columns") or {}
    for gname in ("gate2", "gate3"):
        g = (cfg.get("gates") or {}).get(gname)
        if not g or not g.get("criteria"):
            problems.append(f"gates.{gname}.criteria missing")
            continue
        ids = [c.get("id") for c in g["criteria"]]
        if len(set(ids)) != len(ids):
            problems.append(f"gates.{gname}: duplicate criterion ids")
        for c in g["criteria"]:
            if c.get("test") not in TESTS:
                problems.append(f"{c.get('id')}: test {c.get('test')!r} not in {TESTS}")
            if c.get("role") not in cols:
                problems.append(f"{c.get('id')}: role {c.get('role')!r} has no entry in `columns`")
            if c.get("test") in ("equals", "not_equal", "at_most", "at_least") and "value" not in c:
                problems.append(f"{c.get('id')}: test {c.get('test')} needs `value`")
        if int(g.get("min_passing_replicates", 1)) < 1:
            problems.append(f"gates.{gname}.min_passing_replicates must be >= 1")
    axes = cfg.get("axes") or {}
    if set(axes) != set(AXES):
        problems.append(f"axes must be exactly {AXES}")
    for a, spec in axes.items():
        names = []
        for comp in spec.get("components", []):
            names.append(comp.get("name"))
            if comp.get("norm") not in NORMS:
                problems.append(f"axes.{a}.{comp.get('name')}: norm must be one of {NORMS}")
            if comp.get("direction") not in ("higher", "lower"):
                problems.append(f"axes.{a}.{comp.get('name')}: direction must be higher|lower")
            if comp.get("source") not in ("strata", "derived", "candidate"):
                problems.append(f"axes.{a}.{comp.get('name')}: source must be strata|derived|candidate")
            if comp.get("source") == "derived" and comp.get("derived") not in DERIVED:
                problems.append(f"axes.{a}.{comp.get('name')}: derived must be one of {DERIVED}")
            if comp.get("source") in ("strata", "candidate") and not (comp.get("role") in cols or comp.get("column")):
                problems.append(f"axes.{a}.{comp.get('name')}: needs a role listed in `columns` or an explicit `column`")
            if comp.get("norm") == "exp_decay" and not (float(comp.get("scale", 0)) > 0):
                problems.append(f"axes.{a}.{comp.get('name')}: exp_decay needs scale > 0")
            if float(comp.get("weight", 1.0)) <= 0:
                problems.append(f"axes.{a}.{comp.get('name')}: weight must be > 0")
        if len(set(names)) != len(names):
            problems.append(f"axes.{a}: duplicate component names")
        if not any(c.get("enabled", True) for c in spec.get("components", [])):
            problems.append(f"axes.{a}: no enabled component")
    for role_, spec_ in (cfg.get("derived_columns") or {}).items():
        if role_ not in cols:
            problems.append(f"derived_columns.{role_}: role has no entry in `columns` (the derived column needs a name)")
        fc = (spec_ or {}).get("from_counts")
        if not (isinstance(fc, list) and fc and all(isinstance(x, str) for x in fc)):
            problems.append(f"derived_columns.{role_}.from_counts must be a non-empty list of column names")
    sc = cfg.get("sensitivity") or {}
    for k_, lo_ in (("n_draws", 0), ("max_pool", 2), ("seed", 0)):
        if k_ in sc and (not isinstance(sc[k_], int) or isinstance(sc[k_], bool) or sc[k_] < lo_):
            problems.append(f"sensitivity.{k_} must be an integer >= {lo_}")
    aw = cfg.get("axis_weights") or {}
    if set(aw) != set(AXES) or any(float(v) <= 0 for v in aw.values()):
        problems.append("axis_weights must list the five axes with positive weights")
    cal = cfg.get("calibrated") or {}
    for t in cal.get("required_thresholds", []):
        if t not in CALIBRATED_SPECS:
            problems.append(f"calibrated.required_thresholds: unknown threshold {t}")
    for t in (cal.get("thresholds") or {}):
        if t not in CALIBRATED_SPECS:
            problems.append(f"calibrated.thresholds: unknown threshold {t}")
    problems += validate_terminal_cfg(cfg)
    problems += validate_selection_cfg(cfg)
    try:
        parse_format_acceptance(cfg)
    except ConfigError as e:
        problems.append(str(e))
    if problems:
        raise ConfigError("; ".join(problems))


def validate_selection_cfg(cfg: Mapping[str, Any]) -> list[str]:
    """Problems of the evidence-depth gate keys of ``selection`` (docs/evidence_depth_selection_spec.md). The gate level is REQUIRED: a missing key must never
    silently mean "no gate" (the final pool would then be filled with candidates that lack the full finalist evidence)."""
    sel = cfg.get("selection")
    if not isinstance(sel, Mapping):
        return ["selection block missing"]
    problems: list[str] = []
    lvl = sel.get("require_evidence_depth")
    if lvl not in ED.REQUIRE_LEVELS:
        problems.append(f"selection.require_evidence_depth must be one of {list(ED.REQUIRE_LEVELS)} (production: complete; `any` = no depth gate, explicit opt-out), got {lvl!r}")
    ed = sel.get("evidence_depth")
    if ed is not None:
        if not isinstance(ed, Mapping) or set(ed) - set(ED.EVIDENCE_DEPTH_KEYS):
            problems.append(f"selection.evidence_depth may only contain {list(ED.EVIDENCE_DEPTH_KEYS)}")
        else:
            for k in ("profile", "predict_config"):
                if k in ed and not (isinstance(ed[k], str) and ed[k].strip()):
                    problems.append(f"selection.evidence_depth.{k} must be a non-empty string")
            try:
                ED.parse_not_applicable(ed.get("not_applicable"))
            except ED.DepthConfigError as e:
                problems.append(str(e))
    problems += PI.validate_config(sel)             # maximum pairwise sequence identity among the selected lists (docs/pairwise_identity_spec.md); REQUIRED key
    return problems


def load_depth_spec(layout: Layout, cfg: Mapping[str, Any]) -> "ED.DepthSpec | None":
    """The required-row list of the evidence-depth definition, read from THIS root's predict configuration. None only when the gate is ``any`` and the root has no
    predict configuration at all (legacy/fixture roots: the depth columns stay null); every other failure, and any gate level above ``any``, is a ConfigError."""
    require = str(cfg["selection"]["require_evidence_depth"])
    try:
        return ED.build_spec(cfg["selection"], layout)
    except ED.DepthConfigMissing as e:
        if require == "any":
            return None
        raise ConfigError(f"selection.require_evidence_depth is {require!r}, but {e}") from e
    except ED.DepthConfigError as e:
        raise ConfigError(f"evidence-depth configuration: {e}") from e


def duplicate_config_keys(path: Path) -> list[str]:
    """Keys that appear twice in the same mapping of a YAML file (PyYAML keeps the LAST one silently): at the top level and inside the `export` /
    `terminal_robustness` blocks and the exploratory-format acceptance block, so that a repeated block can never switch the acceptance without showing it."""
    import yaml
    out: list[str] = []

    def scan(node: Any, where: str, descend: Mapping[str, Any]) -> None:
        if not isinstance(node, yaml.MappingNode):
            return
        seen: set[Any] = set()
        for k, v in node.value:
            key = getattr(k, "value", None)
            if key in seen:
                out.append(f"{where}{key}")
            seen.add(key)
            if key in descend:
                scan(v, f"{where}{key}.", descend[key])

    try:
        root = yaml.compose(Path(path).read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        return []                       # a syntax error is reported by the normal loader
    scan(root, "", {"export": {"accept_exploratory_format": {}}, "terminal_robustness": {},
                       "selection": {"evidence_depth": {}, "pairwise_identity": {"optimise": {}, "local_view": {}}}})
    return out


def load_config(layout: Layout) -> dict[str, Any]:
    cfg = S.load_ranking_yaml(layout)
    dup = duplicate_config_keys(layout.ranking_yaml)
    if dup:
        raise ConfigError(f"configs/ranking.yaml repeats key(s) {dup} in the same mapping (YAML silently keeps the last one): remove the duplicate(s)")
    validate_config(cfg)
    return cfg


@dataclass
class ModeInfo:
    mode: str                       # calibrated | mechanism_hypothesis
    requested: str
    reasons: list[str] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return ("calibrated gates (thresholds from the control benchmark; screening conventions with sensitivity ranges)"
                if self.mode == "calibrated" else
                "mechanism_hypothesis mode: transparent geometry/chemistry criteria WITHOUT calibrated cutoffs")


def resolve_mode(cfg: Mapping[str, Any], requested: str | None = None, *, force_hypothesis: bool = False,
                 layout: Layout | None = None) -> ModeInfo:
    """Decide calibrated vs mechanism_hypothesis. A calibrated gate is refused while required thresholds are null/undocumented."""
    req = "mechanism_hypothesis" if force_hypothesis else (requested or cfg.get("mode", "auto"))
    if req not in ("auto", "calibrated", "mechanism_hypothesis"):
        raise ConfigError(f"unknown mode {req!r}")
    if req == "mechanism_hypothesis":
        return ModeInfo("mechanism_hypothesis", req, ["requested explicitly"])
    cal = cfg.get("calibrated") or {}
    th = {k: v for k, v in (cal.get("thresholds") or {}).items() if v is not None}
    required = list(cal.get("required_thresholds") or [])
    ev = cal.get("calibration_evidence") or {}
    reasons: list[str] = []
    missing = [t for t in required if t not in th]
    if missing:
        reasons.append(f"required thresholds are null: {missing}")
    undocumented = []
    for t in th:
        rec = ev.get(t) or {}
        rep = rec.get("report")
        ok = bool(rep)
        if ok and layout is not None:
            rp = layout.abs(rep)
            ok = rp.exists() and (not rec.get("sha256") or common.sha256_file(rp) == rec["sha256"])
        if not ok:
            undocumented.append(t)
    if undocumented:
        reasons.append(f"thresholds without verifiable calibration evidence (report path/sha256): {undocumented}")
    if not required:
        reasons.append("no required thresholds declared")
    if reasons:
        if req == "calibrated":
            raise UncalibratedGateError("calibrated gate refused: " + "; ".join(reasons) +
                                        ". Fill configs/ranking.yaml calibrated.thresholds from reports/control_benchmark.md "
                                        "(with calibration_evidence) or run --mechanism-hypothesis-mode.")
        return ModeInfo("mechanism_hypothesis", req, reasons)
    return ModeInfo("calibrated", req, [], {k: float(v) for k, v in th.items()}, {k: ev[k] for k in th})


# --------------------------------------------------------------------------------------------- criteria


def _num(df: pd.DataFrame, col: str | None) -> pd.Series:
    if not col or col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def criterion_array(df: pd.DataFrame, crit: Mapping[str, Any], colmap: Mapping[str, str]) -> np.ndarray:
    """int8 array: 1 criterion holds, 0 violated, -1 not evaluable (column or value missing). Logical tests only."""
    col = colmap.get(crit["role"])
    out = np.full(len(df), -1, dtype=np.int8)
    if not col or col not in df.columns:
        return out
    s, t = df[col], crit["test"]
    if t in ("is_true", "is_false"):
        b = S.coerce_series(s, "bool", col)
        m = b.notna().to_numpy()
        v = b.fillna(False).to_numpy(dtype=bool)
        out[m] = (v[m] if t == "is_true" else ~v[m]).astype(np.int8)
    elif t in ("equals", "not_equal"):
        m = s.notna().to_numpy()
        eq = (s.astype("object").astype(str) == str(crit["value"])).to_numpy()
        out[m] = (eq[m] if t == "equals" else ~eq[m]).astype(np.int8)
    else:
        num = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64")
        m = ~np.isnan(num)
        if t == "equals_zero":
            out[m] = (num[m] == 0).astype(np.int8)
        elif t == "at_most":                       # numeric <= crit["value"] (control-derived count limits)
            out[m] = (num[m] <= float(crit["value"])).astype(np.int8)
        elif t == "at_least":                      # numeric >= crit["value"] (null = not evaluable)
            out[m] = (num[m] >= float(crit["value"])).astype(np.int8)
        else:
            out[m] = (num[m] > 0).astype(np.int8)
    return out


def threshold_array(df: pd.DataFrame, name: str, value: float, colmap: Mapping[str, str]) -> np.ndarray:
    role, op, _ = CALIBRATED_SPECS[name]
    num = _num(df, colmap.get(role)).to_numpy()
    out = np.full(len(df), -1, dtype=np.int8)
    m = ~np.isnan(num)
    out[m] = ((num[m] >= value) if op == ">=" else (num[m] <= value)).astype(np.int8)
    return out


def kleene_all(arrays: Sequence[np.ndarray], required: Sequence[bool]) -> np.ndarray:
    """Joint truth of several criteria: 0 if any evaluable one is violated; -1 if a REQUIRED one is not evaluable; else 1.
    Non-required criteria that are not evaluable are ignored."""
    n = len(arrays[0]) if arrays else 0
    if not arrays:
        return np.full(0, -1, dtype=np.int8)
    A = np.vstack(arrays)                                   # (k, n)
    req = np.array(required, dtype=bool)[:, None]
    any_false = (A == 0).any(axis=0)
    req_na = ((A == -1) & req).any(axis=0)
    all_na = (A == -1).all(axis=0)
    res = np.where(any_false, 0, np.where(req_na | all_na, -1, 1)).astype(np.int8)
    return res


def kleene_and(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where((a == 0) | (b == 0), 0, np.where((a == -1) | (b == -1), -1, 1)).astype(np.int8)


# --------------------------------------------------------------------------------------------- strata


def apply_derived_columns(rows: pd.DataFrame, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Replicate-level boolean flags derived from count columns (``derived_columns`` in the config): True if any listed count is > 0, False
    only if every listed count is present and 0, null otherwise (a missing count is never read as 0). A non-null producer value is kept."""
    out = rows.copy()
    for role, spec in (cfg.get("derived_columns") or {}).items():
        target = cfg["columns"].get(role)
        counts = [c for c in spec["from_counts"] if c in out.columns]
        if not target or not counts:
            continue
        num = pd.concat([pd.to_numeric(out[c], errors="coerce") for c in counts], axis=1)
        any_pos = (num.fillna(0) > 0).any(axis=1)
        all_present = num.notna().all(axis=1) & (len(counts) == len(spec["from_counts"]))
        derived = pd.Series(pd.array([pd.NA] * len(out), dtype="boolean"), index=out.index)
        derived[any_pos] = True
        derived[all_present & ~any_pos] = False
        if target in out.columns:
            existing = S.coerce_series(out[target], "bool", target)
            derived = existing.where(existing.notna(), derived)
        out[target] = derived.astype("boolean")
    return out


def replicate_table(pred: pd.DataFrame, cfg: Mapping[str, Any], mode: ModeInfo) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ok, stratum-valid predictions with replicate-level criterion results (int8: 1/0/-1)."""
    colmap = cfg["columns"]
    if pred.empty:
        return pred.copy(), {"n_ok_valid": 0, "n_invalid_stratum": 0, "n_failed": 0}
    ok = pred["status"].eq("ok")
    valid = pred["stratum_valid"].fillna(False).astype(bool)
    info = {"n_ok_valid": int((ok & valid).sum()), "n_invalid_stratum": int((~valid).sum()), "n_failed": int((pred["status"] == "failed").sum())}
    rows = apply_derived_columns(pred[ok & valid].copy().reset_index(drop=True), cfg)
    g2, g3 = cfg["gates"]["gate2"]["criteria"], cfg["gates"]["gate3"]["criteria"]
    arrays: dict[str, np.ndarray] = {}
    for c in g2 + g3:
        arrays[c["id"]] = criterion_array(rows, c, colmap)
    th_arrays: dict[str, np.ndarray] = {}
    if mode.mode == "calibrated":
        for name, val in mode.thresholds.items():
            if CALIBRATED_SPECS[name][2] == "replicate":
                th_arrays[name] = threshold_array(rows, name, val, colmap)
    res2 = kleene_all([arrays[c["id"]] for c in g2], [bool(c.get("required", True)) for c in g2])
    g3_arrays = [arrays[c["id"]] for c in g3] + list(th_arrays.values())
    g3_req = [bool(c.get("required", True)) for c in g3] + [True] * len(th_arrays)
    res3 = kleene_all(g3_arrays, g3_req)
    joint = kleene_and(res2, res3)
    new = {f"crit_{k}": v for k, v in arrays.items()}
    new.update({f"crit_THR_{k}": v for k, v in th_arrays.items()})
    new.update({"crit_G2": res2, "crit_G3": res3, "crit_JOINT": joint})
    rows = pd.concat([rows, pd.DataFrame(new, index=rows.index)], axis=1)
    return rows, info


def metric_columns(rows: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(numeric metric columns, boolean flag columns) among pred_/geom_/res_ columns of a replicate table."""
    nums, bools = [], []
    for c in rows.columns:
        if not c.startswith(("pred_", "geom_")):
            continue
        dt = str(rows[c].dtype)
        if dt == "boolean":
            bools.append(c)
        elif dt in ("float64", "Int64", "Float64", "int64"):
            nums.append(c)
    return nums, bools


def aggregate_strata(rows: pd.DataFrame, *, keys: Sequence[str] = ("cand_id",) + S.STRATUM_KEYS_WITH_PREDICTOR,
                     metric_cols: Sequence[str] = (), bool_cols: Sequence[str] = (), crit_cols: Sequence[str] = (),
                     class_col: str | None = None) -> pd.DataFrame:
    """Replicate aggregates within one stratum. Raises PoolingError if the grouping keys do not include every stratum key,
    i.e. if asked to pool across receptor states, constructs, terminal scenarios or template modes."""
    missing = [k for k in ("cand_id",) + S.STRATUM_KEYS if k not in keys]
    if missing:
        raise PoolingError(f"refusing to aggregate without grouping by {missing}: receptor states, constructs, terminal scenarios and "
                           "template modes are never pooled")
    if rows.empty:
        return pd.DataFrame(columns=list(keys) + ["n_predictions", "n_seeds", "n_models"])
    for k in keys:
        if rows[k].isna().any():
            raise PoolingError(f"stratum key {k!r} has null values; rows with incomplete strata must be filtered out, not pooled")
    r = rows.copy()
    gb = r.groupby(list(keys), sort=True, dropna=False)
    out = gb.size().rename("n_predictions").to_frame()
    out["n_seeds"] = gb["seed"].nunique() if "seed" in r.columns else 0
    out["n_models"] = gb["model_id"].nunique() if "model_id" in r.columns else 0
    parts = [out]
    for m in metric_cols:
        agg = gb[m].agg(["median", "min", "max"])
        agg.columns = [f"{m}__{a}" for a in agg.columns]
        parts.append(agg)
    for b in bool_cols:
        bb = S.coerce_series(r[b], "bool", b)
        r[f"__t_{b}"] = (bb == True).fillna(False).astype(int)   # noqa: E712
        r[f"__e_{b}"] = bb.notna().astype(int)
    for c in crit_cols:
        arr = r[c].to_numpy()
        r[f"__p_{c}"] = (arr == 1).astype(int)
        r[f"__e_{c}"] = (arr != -1).astype(int)
    gb = r.groupby(list(keys), sort=True, dropna=False)
    for b in bool_cols:
        parts.append(gb[f"__t_{b}"].sum().rename(f"{b}__n_true").to_frame())
        parts.append(gb[f"__e_{b}"].sum().rename(f"{b}__n_eval").to_frame())
    for c in crit_cols:
        name = c[len("crit_"):] if c.startswith("crit_") else c
        npass = gb[f"__p_{c}"].sum().rename(f"crit_{name}__n_pass")
        neval = gb[f"__e_{c}"].sum().rename(f"crit_{name}__n_eval")
        rate = (npass / neval.where(neval > 0)).rename(f"crit_{name}__pass_rate")
        parts += [npass.to_frame(), neval.to_frame(), rate.to_frame()]
    if class_col and class_col in r.columns:
        cc = gb[class_col].apply(lambda s: json.dumps(s.dropna().astype(str).value_counts().sort_index().to_dict(), sort_keys=True))
        parts.append(cc.rename("contact_class_counts").to_frame())
    return pd.concat(parts, axis=1).reset_index()


def choose_principal(strata: pd.DataFrame, principal: Mapping[str, Any], modes: Sequence[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One principal stratum per candidate within a tier (list of template modes). Predictor/construct fall back to the best-covered
    value when not configured. Several template modes of the same tier are never pooled: the first listed mode available wins."""
    info: dict[str, Any] = {"modes": list(modes)}
    if strata.empty:
        return strata.iloc[0:0].copy(), info
    m = ((strata["receptor_state"] == principal["receptor_state"]) & (strata["terminal_scenario"] == principal["terminal_scenario"])
         & strata["template_mode"].isin(modes) & (strata["n_predictions"] >= 1))
    sub = strata[m]
    if sub.empty:
        return sub.copy(), info
    pred_name = principal.get("predictor")
    if pred_name is None:
        cov = sub.groupby("predictor")["cand_id"].nunique().sort_index()
        reps = sub.groupby("predictor")["n_predictions"].sum()
        # most candidates covered, then most replicate predictions, then name (deterministic, never favours a score)
        pred_name = sorted(cov.index, key=lambda p: (-cov[p], -reps[p], p))[0]
        info["predictor_auto"] = True
        info["predictor_coverage"] = {k: int(v) for k, v in cov.items()}
        info["predictor_replicates"] = {k: int(v) for k, v in reps.items()}
    info["predictor"] = pred_name
    sub = sub[sub["predictor"] == pred_name]
    cons = principal.get("receptor_construct")
    if cons is None and not sub.empty:
        cov = sub.groupby("receptor_construct")["cand_id"].nunique().sort_index()
        reps_c = sub.groupby("receptor_construct")["n_predictions"].sum()
        cons = sorted(cov.index, key=lambda c: (-cov[c], -reps_c[c], c))[0]
        info["construct_auto"] = True
        info["construct_coverage"] = {k: int(v) for k, v in cov.items()}
    info["receptor_construct"] = cons
    sub = sub[sub["receptor_construct"] == cons].copy()
    pri = {mode: i for i, mode in enumerate(modes)}
    sub["_prio"] = sub["template_mode"].map(pri)
    sub = sub.sort_values(["cand_id", "_prio", "n_predictions"], ascending=[True, True, False], kind="stable")
    sub = sub.drop_duplicates("cand_id", keep="first").drop(columns="_prio")
    info["n_candidates"] = int(len(sub))
    return sub.reset_index(drop=True), info


def stratum_key(row: Mapping[str, Any]) -> str:
    return "|".join(str(row[k]) for k in ("receptor_state", "receptor_construct", "terminal_scenario", "template_mode", "predictor"))


# --------------------------------------------------------------------------------------------- eligibility (gate 1)


def _s(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col] if col in df.columns else pd.Series([None] * len(df), index=df.index, dtype="object")


def _isna(v: Any) -> bool:
    return v is None or v is pd.NA or (isinstance(v, float) and v != v)


def _truthy(v: Any) -> bool:
    """True only for a definite True (NA/None/NaN are never truthy)."""
    return (not _isna(v)) and bool(v)


# --------------------------------------------------------------------------------------------- terminal-scenario robustness (evidence)
# docs/format_gate_spec.md section 1. For every candidate: do the descriptive geometry criteria of configs/geometry.yaml hold in EACH modelled terminal
# scenario (mature, met_extended, tag_*) of the principal stratum keys? Every scenario is its own stratum (never pooled); the class is a statement about
# predicted poses, not evidence of the tested molecular form or of activity. It changes no gate, axis, order or selection.

FLAG_UNRESOLVED = "FORMAT_UNRESOLVED"
FLAG_ACCEPTED = "FORMAT_UNRESOLVED_ACCEPTED_BY_USER"
EXPLORATORY_BRANCH = "exploratory_format_unresolved"
CANONICAL_SCENARIOS = ("mature", "met_extended", "tag_adaptyv_cterm", "tag_adaptyv_cterm_met")
TERM_CLASS_ORDER = {"fragile": 0, "partial": 1, "robust": 2}
TERM_MAX_REASONS = 24
TERMINAL_KEYS = ("required_for_robust", "min_evaluable_replicates", "min_pass_fraction", "sensitivity_fractions", "geometry_config",
                 "second_predictor", "criteria", "predictor_criteria")
# predictor-specific criteria of a SECOND predictor (reports/af2_calibration.md): a data file next to the geometry config, read by rank/export only.
# Built-in default path: an absent file means "no predictor-specific criteria" (every predictor uses the shared geometry criteria, exactly as before).
PREDICTOR_CRITERIA_DEFAULT_PATH = "configs/predictor_criteria.yaml"
PREDICTOR_CRITERIA_SCHEMA = "predictor-criteria/v1"
PC_STATUSES = ("calibrated", "domain_only", "outside_domain", "no_matched_controls")
PC_NOT_EVALUABLE = ("outside_domain", "no_matched_controls")           # the replicate is neither a pass nor a failure
PC_ENTRY_KEYS = ("status", "max_severe_overlaps", "provenance", "n_positive", "n_pose_matched", "n_pose_matched_sequences", "percentile", "p90", "reason")
PC_OVERLAP_KEY = "max_severe_overlaps"                                  # the only shared threshold that is predictor specific (derived from predictor-specific controls)
# column roles added for the terminal evidence; `columns` in configs/ranking.yaml overrides them, these are the built-in defaults
TERMINAL_COLUMN_DEFAULTS = {"membrane_exterior_atoms": "geom_mem_atoms_exterior_n", "design_residue_count": "geom_n_design_residues",
                            "tag_residue_count": "geom_n_tag_residues", "tag_receptor_contacts": "geom_tag_receptor_contacts_n"}
TERMINAL_CRITERIA_DEFAULTS: tuple[dict[str, Any], ...] = (
    {"id": "T_DUAL", "role": "contact_class", "test": "equals", "geometry_key": "require_contact_class", "required": True},
    {"id": "T_FORWARD", "role": "reverse_orientation", "test": "is_false", "required": True},
    {"id": "T_NO_EXTERIOR", "role": "membrane_exterior_atoms", "test": "at_most", "geometry_key": "max_exterior_atoms", "required": False},
    {"id": "T_NO_SEVERE_OVERLAP", "role": "severe_overlap_count", "test": "at_most", "geometry_key": "max_severe_overlaps", "required": True},
    {"id": "T_TIP_CONTACT_FRACTION", "role": "tip_contact_fraction", "test": "at_least", "geometry_key": "min_tip_contact_fraction", "required": True},
    {"id": "T_TIP_CONTAINMENT", "role": "tip_containment", "test": "at_least", "geometry_key": "min_tip_containment", "required": True},
)
# flags written by the geometry producer (cross-checked only: a mismatch is counted, the re-derivation from the raw measurements decides)
PRODUCER_FLAG_COLUMNS = ("geom_crit_dual", "geom_crit_forward", "geom_crit_no_exterior", "geom_crit_no_severe_overlap", "geom_crit_tip_occupancy")


def terminal_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Effective ``terminal_robustness`` parameters: built-in defaults (identical to configs/ranking.yaml) overridden key by key."""
    out: dict[str, Any] = {"required_for_robust": ["mature", "met_extended"], "min_evaluable_replicates": 3, "min_pass_fraction": 0.5,
                           "sensitivity_fractions": [0.34, 0.5, 0.67, 1.0], "geometry_config": "configs/geometry.yaml",
                           "second_predictor": {"predictors": ["af2_multimer_v3"]}, "criteria": [dict(c) for c in TERMINAL_CRITERIA_DEFAULTS],
                           "predictor_criteria": PREDICTOR_CRITERIA_DEFAULT_PATH}
    user = cfg.get("terminal_robustness") if isinstance(cfg, Mapping) else None
    if isinstance(user, Mapping):
        for k, v in user.items():
            out[k] = copy.deepcopy(v)
        sp = out.get("second_predictor")
        if isinstance(sp, Mapping) and "predictors" not in sp:
            out["second_predictor"] = {**sp, "predictors": ["af2_multimer_v3"]}
    return out


def terminal_colmap(cfg: Mapping[str, Any]) -> dict[str, str]:
    return {**TERMINAL_COLUMN_DEFAULTS, **dict((cfg.get("columns") or {}) if isinstance(cfg, Mapping) else {})}


def scenario_sort_key(s: str) -> tuple[int, str]:
    return (CANONICAL_SCENARIOS.index(s) if s in CANONICAL_SCENARIOS else len(CANONICAL_SCENARIOS), s)


def validate_terminal_cfg(cfg: Mapping[str, Any]) -> list[str]:
    """Problems with the optional ``terminal_robustness`` block (absent block = built-in defaults)."""
    probs: list[str] = []
    raw = cfg.get("terminal_robustness") if isinstance(cfg, Mapping) else None
    if isinstance(cfg, Mapping) and "terminal_robustness" in cfg and not isinstance(raw, Mapping):
        return ["terminal_robustness must be a mapping"]
    unknown = sorted(set(raw or {}) - set(TERMINAL_KEYS))
    if unknown:
        probs.append(f"terminal_robustness: unknown key(s) {unknown}; allowed {list(TERMINAL_KEYS)}")
    t = terminal_cfg(cfg)
    colmap = terminal_colmap(cfg)
    req = t["required_for_robust"]
    if not (isinstance(req, list) and req and all(isinstance(x, str) and S.valid_terminal_scenario(x) for x in req)) or len(set(req)) != len(req):
        probs.append("terminal_robustness.required_for_robust must be a list of unique valid terminal scenario names")
    elif not {"mature", "met_extended"} <= set(req):
        probs.append("terminal_robustness.required_for_robust must contain mature and met_extended (the minimum scenario coverage cannot be dropped)")
    mer = t["min_evaluable_replicates"]
    if not (isinstance(mer, int) and not isinstance(mer, bool) and mer >= 1):
        probs.append("terminal_robustness.min_evaluable_replicates must be an integer >= 1")
    mpf = t["min_pass_fraction"]
    if not (isinstance(mpf, (int, float)) and not isinstance(mpf, bool) and 0 < float(mpf) <= 1):
        probs.append("terminal_robustness.min_pass_fraction must be a number with 0 < value <= 1")
    sf = t["sensitivity_fractions"]
    if not (isinstance(sf, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0 < float(x) <= 1 for x in sf)):
        probs.append("terminal_robustness.sensitivity_fractions must be a list of numbers with 0 < value <= 1")
    gc = t["geometry_config"]
    if not (isinstance(gc, str) and gc.strip() and not Path(gc).is_absolute() and ".." not in Path(gc).parts):
        probs.append("terminal_robustness.geometry_config must be a relative path inside the project")
    sp = t["second_predictor"]
    if not (isinstance(sp, Mapping) and not (set(sp) - {"predictors"}) and isinstance(sp.get("predictors"), list)
            and all(isinstance(x, str) and x for x in sp["predictors"])):
        probs.append("terminal_robustness.second_predictor must be {predictors: [<predictor name>, ...]} (empty list = none)")
    pcp = t["predictor_criteria"]
    if not (pcp is None or (isinstance(pcp, str) and pcp.strip() and not Path(pcp).is_absolute() and ".." not in Path(pcp).parts)):
        probs.append("terminal_robustness.predictor_criteria must be null (no predictor-specific criteria) or a relative path inside the project")
    crits = t["criteria"]
    if not (isinstance(crits, list) and crits and all(isinstance(c, Mapping) for c in crits)):
        probs.append("terminal_robustness.criteria must be a non-empty list of mappings")
        return probs
    ids = [c.get("id") for c in crits]
    if len(set(ids)) != len(ids):
        probs.append("terminal_robustness.criteria: duplicate ids")
    for c in crits:
        cid = c.get("id")
        if not (isinstance(cid, str) and re.fullmatch(r"T_[A-Z0-9_]+", cid)):
            probs.append(f"terminal_robustness.criteria: id {cid!r} must match T_[A-Z0-9_]+ (crit_<id> columns in strata.parquet)")
        if c.get("test") not in TESTS:
            probs.append(f"terminal_robustness.criteria {cid}: test {c.get('test')!r} not in {TESTS}")
        if c.get("role") not in colmap:
            probs.append(f"terminal_robustness.criteria {cid}: role {c.get('role')!r} has no entry in `columns`")
        if c.get("test") in ("equals", "not_equal", "at_most", "at_least") and not (isinstance(c.get("geometry_key"), str) and c["geometry_key"]):
            probs.append(f"terminal_robustness.criteria {cid}: test {c.get('test')} needs `geometry_key` (the threshold is read from the geometry config)")
        if "required" in c and not isinstance(c["required"], bool):
            probs.append(f"terminal_robustness.criteria {cid}: required must be true/false")
    return probs


def load_geometry_criteria(layout: Layout, rel_path: str | None = None) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """(``criteria`` block of the geometry config, sha256 of its canonical JSON, reason code when unavailable). Never raises."""
    try:
        doc = common.load_yaml(layout.abs(rel_path) if rel_path else layout.geometry_yaml)
        crit = doc.get("criteria") if isinstance(doc, dict) else None
        if isinstance(crit, dict):
            return dict(crit), common.json_hash(crit), None
    except Exception:       # missing/unreadable/invalid geometry config: the evidence degrades to not_evaluated, ranking is unaffected
        pass
    return None, None, "TERM_GEOMETRY_CONFIG_UNAVAILABLE"


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) and v == v


@dataclass(frozen=True)
class PredictorCriteria:
    """Predictor-specific criteria of the second-predictor strata of the terminal-robustness evidence (reports/af2_calibration.md).

    ``predictors``: name -> {"conditions": {(receptor model id, terminal scenario): entry}, "default": entry, "derivation": {...}}. An entry is looked up by
    (predictor, receptor model, terminal scenario); a condition without an own entry takes the predictor's ``default`` entry. Nothing is ever derived from
    another condition (strata are never pooled). Entry status: ``calibrated`` (the overlap limit was derived from matched controls), ``domain_only`` (the
    pose criteria apply, the overlap criterion is informational: not calibrated), ``outside_domain`` (the predictor does not reproduce the control poses in
    this condition) and ``no_matched_controls``: the last two make the replicate NOT EVALUABLE (neither pass nor failure)."""

    path: str
    sha256: str
    predictors: Mapping[str, Mapping[str, Any]]

    def entry(self, predictor: str, model_id: str, scenario: str) -> Mapping[str, Any] | None:
        p = self.predictors.get(str(predictor))
        if p is None:
            return None
        return p["conditions"].get((str(model_id), str(scenario)), p["default"])

    def has(self, predictor: str) -> bool:
        return str(predictor) in self.predictors

    def summary(self) -> dict[str, Any]:
        """Report block (ranking_report.json terminal_robustness.predictor_criteria): file, hash and the status per condition."""
        return {"path": self.path, "sha256": self.sha256, "schema": PREDICTOR_CRITERIA_SCHEMA,
                "predictors": {p: {"default_status": v["default"]["status"],
                                   "conditions": {f"{m}|{s}": {"status": e["status"], "max_severe_overlaps": e.get("max_severe_overlaps")}
                                                  for (m, s), e in sorted(v["conditions"].items())}} for p, v in sorted(self.predictors.items())}}


PC_DOMAIN_MIN_FRACTION = 0.5            # the applicability-domain convention written in the header of configs/predictor_criteria.yaml (reports/af2_calibration.md S3): < 50% pose-matched = outside_domain


def _is_count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _load_yaml_strict(raw: bytes) -> Any:
    """``yaml.safe_load`` that REJECTS a duplicated mapping key at any level. PyYAML keeps the last of two equal keys silently, so a duplicated condition (e.g. a
    merge or copy-paste accident) would silently replace a calibrated limit by another number; `common.load_yaml` has that property and is not used for this file."""
    import yaml

    class _Strict(yaml.SafeLoader):
        pass

    def _construct(loader: Any, node: Any, deep: bool = False) -> Any:
        seen: set[Any] = set()
        for knode, _vnode in node.value:
            if knode.tag == "tag:yaml.org,2002:merge":                       # `<<: *anchor` is a merge, not a key
                continue
            key = loader.construct_object(knode, deep=deep)
            try:
                dup = key in seen
            except TypeError:                                                  # unhashable key: construct_mapping raises its own clear error below
                dup = False
            if dup:
                raise yaml.constructor.ConstructorError(None, None, f"duplicate mapping key {key!r}", knode.start_mark)
            try:
                seen.add(key)
            except TypeError:
                pass
        return yaml.SafeLoader.construct_mapping(loader, node, deep)

    _Strict.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct)
    return yaml.load(raw, Loader=_Strict)       # noqa: S506 (SafeLoader subclass)


def _pc_entry(where: str, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{where}: must be a mapping")
    unknown = sorted(set(raw) - set(PC_ENTRY_KEYS))
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}; allowed {list(PC_ENTRY_KEYS)}")
    st = raw.get("status")
    if st not in PC_STATUSES:
        raise ConfigError(f"{where}.status must be one of {list(PC_STATUSES)} (got {st!r})")
    prov = raw.get("provenance")
    if not (isinstance(prov, str) and prov.strip()):
        raise ConfigError(f"{where}.provenance is required (e.g. 'derived from AF2 positive controls, n=.., p90' or 'not calibrated: informational')")
    lim = raw.get(PC_OVERLAP_KEY)
    if st == "calibrated":
        if not (isinstance(lim, int) and not isinstance(lim, bool) and lim >= 0):
            raise ConfigError(f"{where}.{PC_OVERLAP_KEY} must be an integer >= 0 for status calibrated")
    elif lim is not None:
        raise ConfigError(f"{where}: status {st} must not carry a number ({PC_OVERLAP_KEY}={lim!r}): a criterion that the controls cannot support is reported as not calibrated, never as a value")
    # self-consistency of the evidence the entry records about itself (checked only where the fields are present: hand-written fixtures may omit them). A number that
    # contradicts its own recorded p90 / counts, or a status that contradicts the recorded pose-matched fraction, is a ConfigError (it can only be a hand edit or a corrupt file).
    n_pos, n_pm, n_seq, p90 = (raw.get(k) for k in ("n_positive", "n_pose_matched", "n_pose_matched_sequences", "p90"))
    for k, v in (("n_positive", n_pos), ("n_pose_matched", n_pm), ("n_pose_matched_sequences", n_seq)):
        if v is not None and not _is_count(v):
            raise ConfigError(f"{where}.{k} must be an integer >= 0 (got {v!r})")
    if n_pos is not None and n_pm is not None and n_pm > n_pos:
        raise ConfigError(f"{where}: n_pose_matched {n_pm} exceeds n_positive {n_pos}")
    if n_pm is not None and n_seq is not None and n_seq > n_pm:
        raise ConfigError(f"{where}: n_pose_matched_sequences {n_seq} exceeds n_pose_matched {n_pm}")
    if p90 is not None and not (_is_number(p90) and float(p90) >= 0):
        raise ConfigError(f"{where}.p90 must be a number >= 0 (got {p90!r})")
    if st == "calibrated" and p90 is not None and lim != int(math.floor(float(p90) + 1e-9)):
        raise ConfigError(f"{where}: {PC_OVERLAP_KEY} {lim} is not floor(p90) = {int(math.floor(float(p90) + 1e-9))} of the p90 {p90} the entry records")
    if n_pos and n_pm is not None:
        frac = n_pm / n_pos
        if st == "calibrated" and frac < PC_DOMAIN_MIN_FRACTION:
            raise ConfigError(f"{where}: status calibrated but only {n_pm}/{n_pos} positives are recorded as pose-matched (< {PC_DOMAIN_MIN_FRACTION:.0%}: outside the applicability domain)")
        if st == "outside_domain" and frac >= PC_DOMAIN_MIN_FRACTION:
            raise ConfigError(f"{where}: status outside_domain but {n_pm}/{n_pos} positives are recorded as pose-matched (>= {PC_DOMAIN_MIN_FRACTION:.0%}: inside the applicability domain)")
    return {k: raw[k] for k in PC_ENTRY_KEYS if k in raw}


def load_predictor_criteria(layout: Layout, rel_path: str | None = None) -> PredictorCriteria | None:
    """The predictor-specific criteria file (``terminal_robustness.predictor_criteria``). A null/absent path or an absent file means NO predictor-specific criteria
    (None: every predictor uses the shared geometry criteria, exactly as before). A file that exists but cannot be used is a ConfigError (exit 2): it must
    never silently fall back to the shared limit that was derived from another predictor."""
    if not rel_path:
        return None
    p = layout.abs(rel_path)
    if not p.exists():
        return None
    try:
        raw_bytes = p.read_bytes()                           # ONE read: the sha256 below is the digest of exactly the bytes that were parsed (no window for a swap between parse and hash)
        doc = _load_yaml_strict(raw_bytes)                   # duplicated keys are an error, not "last one wins"
    except Exception as e:                                   # unreadable/invalid YAML (or a duplicated key)
        raise ConfigError(f"{rel_path}: cannot be read ({type(e).__name__}: {str(e)[:200]})") from e
    if not isinstance(doc, Mapping) or doc.get("schema") != PREDICTOR_CRITERIA_SCHEMA:
        raise ConfigError(f"{rel_path}: schema must be {PREDICTOR_CRITERIA_SCHEMA!r}")
    preds = doc.get("predictors")
    if not (isinstance(preds, Mapping) and preds):
        raise ConfigError(f"{rel_path}: `predictors` must be a non-empty mapping")
    out: dict[str, Mapping[str, Any]] = {}
    for name, blk in preds.items():
        w = f"{rel_path}: predictors.{name}"
        if not (isinstance(name, str) and name and isinstance(blk, Mapping)):
            raise ConfigError(f"{w} must be a mapping with `conditions` and `default`")
        if set(blk) - {"derivation", "conditions", "default"} or "default" not in blk:
            raise ConfigError(f"{w}: keys must be derivation, conditions, default (default is required)")
        conds: dict[tuple[str, str], dict[str, Any]] = {}
        cr = blk.get("conditions") or {}
        if not isinstance(cr, Mapping):
            raise ConfigError(f"{w}.conditions must be a mapping '<receptor model id>|<terminal scenario>' -> entry")
        for key, ent in cr.items():
            parts = str(key).split("|")
            if len(parts) != 2 or not re.fullmatch(r"\S+", parts[0]) or not S.valid_terminal_scenario(parts[1]):
                raise ConfigError(f"{w}.conditions: key {key!r} must be '<receptor model id>|<terminal scenario>'")
            if (parts[0], parts[1]) in conds:
                raise ConfigError(f"{w}.conditions: duplicate condition {key!r}")
            conds[(parts[0], parts[1])] = _pc_entry(f"{w}.conditions[{key}]", ent)
        dflt = _pc_entry(f"{w}.default", blk["default"])
        if dflt["status"] not in PC_NOT_EVALUABLE:                 # the default stands for every condition WITHOUT matched controls: it can never carry a number or a pass/fail basis
            raise ConfigError(f"{w}.default.status must be one of {list(PC_NOT_EVALUABLE)} (got {dflt['status']!r}): a default would carry one condition's calibration over to every unlisted condition")
        out[name] = {"conditions": conds, "default": dflt, "derivation": dict(blk.get("derivation") or {})}
    return PredictorCriteria(str(rel_path), common.sha256_bytes(raw_bytes), out)


def resolve_terminal_criteria(tcfg: Mapping[str, Any], geometry_criteria: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """(active criteria with their ``value``, ids of optional criteria dropped because not configured, blocking reason codes).
    A threshold that is null/absent in the geometry config is 'not configured': a required criterion then blocks the whole evidence (a number is
    never invented), an optional one is dropped."""
    if geometry_criteria is None:
        return [], [], ["TERM_GEOMETRY_CONFIG_UNAVAILABLE"]
    active: list[dict[str, Any]] = []
    dropped: list[str] = []
    blocking: list[str] = []
    for c in tcfg["criteria"]:
        gk, req = c.get("geometry_key"), bool(c.get("required", True))
        if gk is None:                                      # logical test without a threshold (is_true / is_false)
            active.append(dict(c))
            continue
        val = geometry_criteria.get(gk)
        usable = (val is not None) and (isinstance(val, str) if c["test"] in ("equals", "not_equal") else _is_number(val))
        if not usable:
            if req:
                blocking.append(f"TERM_CRITERIA_NOT_CONFIGURED:{c['id']}")
            else:
                dropped.append(c["id"])
            continue
        active.append({**c, "value": val})
    if not active and not blocking:                          # every criterion optional and unconfigured: nothing could be evaluated (never an empty conjunction)
        blocking.append("TERM_NO_ACTIVE_CRITERION")
    return active, sorted(dropped), sorted(blocking)


def expected_added_residues(scenario: str) -> int | None:
    """Residues a terminal scenario adds to the designed chain (rules.SCENARIOS); None for a scenario this software cannot verify."""
    sc = RULES.SCENARIOS.get(scenario)
    return None if sc is None else len(sc["n_add"]) + len(sc["c_add"])


def terminal_mask(rows: pd.DataFrame, seq_len: Mapping[str, int], colmap: Mapping[str, str]) -> np.ndarray:
    """int8 per replicate: 1 = the designed-chain metrics are verified to exclude the residues added by the scenario, 0 = not verifiable.
    Verified iff the geometry module's tag-residue count equals the scenario's added residues AND its design-residue count equals the
    candidate's sequence length. Missing counts verify only legacy replicates of a scenario that adds nothing (mature); a scenario this
    software does not know (unknown tag_<name>) is never verified."""
    n = len(rows)
    exp = np.array([np.nan if (e := expected_added_residues(str(s))) is None else float(e) for s in rows["terminal_scenario"]], dtype="float64")
    nt = _num(rows, colmap.get("tag_residue_count")).to_numpy()
    nd = _num(rows, colmap.get("design_residue_count")).to_numpy()
    length = rows["cand_id"].map(seq_len).to_numpy(dtype="float64") if n else np.zeros(0)
    legacy = exp == 0
    tag_ok = np.where(~np.isnan(nt), nt == exp, legacy)
    des_ok = np.where(~np.isnan(nd), nd == length, legacy)
    return (~np.isnan(exp) & tag_ok & des_ok).astype(np.int8)


def _producer_agreement(rows: pd.DataFrame, term: np.ndarray) -> np.ndarray:
    """int8: 1 producer flags agree with the re-derived joint result, 0 disagree, -1 not comparable (flags absent/null or re-derivation not evaluable)."""
    n = len(rows)
    cols = [c for c in PRODUCER_FLAG_COLUMNS if c in rows.columns]
    if not cols or n == 0:
        return np.full(n, -1, dtype=np.int8)
    parts = []
    for c in cols:
        try:
            parts.append(S.coerce_series(rows[c], "bool", c))
        except ValueError:
            parts.append(pd.Series(pd.array([pd.NA] * n, dtype="boolean"), index=rows.index))
    B = pd.concat(parts, axis=1)
    present = B.notna().any(axis=1).to_numpy()
    all_true = B.fillna(True).astype(bool).all(axis=1).to_numpy()
    prod = np.where(present, all_true.astype(np.int8), -1).astype(np.int8)
    comparable = (prod != -1) & (term != -1)
    return np.where(comparable, (prod == term).astype(np.int8), -1).astype(np.int8)


def _predictor_conditions(rows: pd.DataFrame, pc: PredictorCriteria) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per replicate: (``applies`` = the predictor has predictor-specific criteria, ``status`` = condition status (object array, '' when not applicable),
    ``limit`` = calibrated overlap limit (nan when none)). Lookup by (predictor, receptor model id, terminal scenario): never pooled."""
    n = len(rows)
    applies, status, limit = np.zeros(n, dtype=bool), np.full(n, "", dtype=object), np.full(n, np.nan)
    if not n or not {"predictor", "model_id", "terminal_scenario"} <= set(rows.columns):
        return applies, status, limit
    pred, model, scen = (rows[c].astype(str).to_numpy() for c in ("predictor", "model_id", "terminal_scenario"))
    for p, m, s in {tuple(x) for x in zip(pred, model, scen) if pc.has(x[0])}:
        ent = pc.entry(p, m, s)
        sel = (pred == p) & (model == m) & (scen == s)
        applies[sel], status[sel] = True, ent["status"]
        if ent.get(PC_OVERLAP_KEY) is not None:
            limit[sel] = float(ent[PC_OVERLAP_KEY])
    return applies, status, limit


def terminal_replicate_arrays(rows: pd.DataFrame, seq_len: Mapping[str, int], cfg: Mapping[str, Any], active: Sequence[Mapping[str, Any]],
                              predictor_criteria: PredictorCriteria | None = None) -> dict[str, np.ndarray]:
    """Replicate-level terminal criteria (int8 1/0/-1) re-derived from the raw measured columns under the CURRENT geometry thresholds:
    ``crit_<ID>`` per criterion, ``crit_TERM`` (joint, -1 where the added-residue mask cannot be verified), ``crit_TMASK`` (1 verified / 0 not) and
    ``crit_TERM_PRODFLAG`` (agreement with the producer's own flags; informational).

    ``predictor_criteria`` (optional; None = exactly the shared criteria for every replicate): replicates of a predictor that has predictor-specific criteria
    take their severe-overlap limit from the matched control condition (predictor, receptor model, terminal scenario) instead of the shared geometry limit,
    which was derived from another predictor's controls. A condition whose limit is not calibrated has an informational (-1) overlap criterion that the joint
    ignores (``domain_only``) or is not evaluable at all (``outside_domain`` / ``no_matched_controls``: joint -1). ``crit_TERM_CAL`` (only when some replicate
    is concerned) is 1 = calibrated, 0 = overlap criterion informational, -1 = replicate not evaluable for lack of calibration."""
    colmap = terminal_colmap(cfg)
    arrays = {c["id"]: criterion_array(rows, c, colmap) for c in active}
    joint_arrays = [arrays[c["id"]] for c in active]
    applies = np.zeros(len(rows), dtype=bool)
    status = np.full(len(rows), "", dtype=object)
    if predictor_criteria is not None:
        applies, status, limit = _predictor_conditions(rows, predictor_criteria)
        ov = next((c for c in active if c.get("geometry_key") == PC_OVERLAP_KEY), None)
        if applies.any() and ov is not None:
            num = _num(rows, colmap.get(ov["role"])).to_numpy()
            arr = arrays[ov["id"]].copy()
            cal = applies & (status == "calibrated")
            ok = cal & ~np.isnan(num)
            arr[applies] = -1
            arr[ok] = (num[ok] <= limit[ok]).astype(np.int8)
            arrays[ov["id"]] = arr
            neutral = arr.copy()
            neutral[applies & (status == "domain_only")] = 1                  # informational: ignored by the joint (kleene_all counts a pass as neutral)
            joint_arrays = [neutral if c["id"] == ov["id"] else arrays[c["id"]] for c in active]
    joint = kleene_all(joint_arrays, [bool(c.get("required", True)) for c in active])
    if applies.any():
        joint = np.where(applies & np.isin(status, PC_NOT_EVALUABLE), -1, joint).astype(np.int8)
    mask = terminal_mask(rows, seq_len, colmap)
    term = np.where(mask == 1, joint, -1).astype(np.int8)
    out = {f"crit_{k}": v for k, v in arrays.items()}
    out["crit_TERM"] = term
    out["crit_TMASK"] = mask
    prod = _producer_agreement(rows, term)
    if applies.any():
        prod = np.where(applies, -1, prod).astype(np.int8)                    # the producer's flags embed the shared (other-predictor) limit: not comparable
        cal_arr = np.ones(len(rows), dtype=np.int8)
        cal_arr[applies & (status == "domain_only")] = 0
        cal_arr[applies & np.isin(status, PC_NOT_EVALUABLE)] = -1
        out["crit_TERM_CAL"] = cal_arr
    out["crit_TERM_PRODFLAG"] = prod
    return out


def scenario_state(n_eval: int, n_pass: int, min_evaluable: int, min_pass_fraction: float) -> str:
    """holds / fails / insufficient / not_evaluated of ONE scenario stratum. insufficient: fewer evaluable replicates than ``min_evaluable`` (neither support
    nor refutation). The pass-fraction rule is inclusive (majority rule at 0.5) with a tolerance of 1e-9."""
    if n_eval <= 0:
        return "not_evaluated"
    if n_eval < min_evaluable:
        return "insufficient"
    return "holds" if n_pass / n_eval >= min_pass_fraction - 1e-9 else "fails"


def classify_scenarios(states: Mapping[str, str], required: Sequence[str]) -> tuple[str, list[str]]:
    """Candidate class from per-scenario states: robust | partial | fragile | not_evaluated, with reason codes. A candidate can never become robust by
    the absence of rows: every required scenario must HOLD and no observed scenario may be insufficient or failing. Thin evidence is never labelled fragile."""
    order = lambda xs: sorted(xs, key=scenario_sort_key)           # noqa: E731
    H = order(s for s, v in states.items() if v == "holds")
    F = order(s for s, v in states.items() if v == "fails")
    I = order(s for s, v in states.items() if v == "insufficient")   # noqa: E741
    if not (H or F or I):
        return "not_evaluated", ["TERM_NO_EVALUABLE_SCENARIO"]
    if F:
        return ("fragile" if len(H) <= 1 else "partial"), [f"TERM_SCENARIO_FAILS:{s}" for s in F]
    miss = [s for s in required if s not in H]
    if miss or I:
        return "not_evaluated", [f"TERM_REQUIRED_SCENARIO_NOT_EVALUATED:{s}" for s in miss] + [f"TERM_SCENARIO_INSUFFICIENT:{s}" for s in I]
    return "robust", []


@dataclass
class TerminalEvidence:
    """Candidate-level terminal robustness as used by the format-acceptance decision."""
    robustness: str = "not_evaluated"
    holds: tuple[str, ...] = ()
    fails: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    second: Mapping[str, str] = field(default_factory=dict)        # second predictor -> class (fragile/partial/robust/not_evaluated/not_present)

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "TerminalEvidence":
        """Evidence recorded in a ranking-table row (what the export re-reads)."""
        def lst(v: Any) -> tuple[str, ...]:
            return tuple(x for x in (L._jloads(v, []) or []) if isinstance(x, str))
        sec = L._jloads(row.get("rev_terminal_second_predictor_json"), {}) or {}
        cl = row.get("rev_terminal_robustness")
        return cls("not_evaluated" if _isna(cl) else str(cl), lst(row.get("rev_terminal_holds_in")), lst(row.get("rev_terminal_fails_in")),
                   lst(row.get("rev_terminal_reasons")), {k: str((v or {}).get("class")) for k, v in sec.items() if isinstance(v, dict)})


def _ival(v: Any) -> int:
    return 0 if _isna(v) else int(v)


def _fval(v: Any, nd: int = 6) -> float | None:
    return None if _isna(v) else round(float(v), nd)


def _jtxt(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=S._json_default)


def terminal_robustness_table(cand: pd.DataFrame, strata: pd.DataFrame, chosen_by: pd.DataFrame, tier: pd.Series, cfg: Mapping[str, Any], *,
                              geometry_criteria: Mapping[str, Any] | None,
                              predictor_criteria: PredictorCriteria | None = None) -> tuple[pd.DataFrame, dict[str, TerminalEvidence], dict[str, Any]]:
    """Candidate-level terminal-scenario robustness (one row per ``cand`` row, same index), the evidence objects by cand_id and the report block.

    Scenario strata come from the existing ``strata`` frame (receptor state x construct x scenario x template mode x predictor): only the principal keys
    of the candidate (``chosen_by``) are read, and nothing is pooled across scenarios, constructs, states, template modes or predictors.
    ``predictor_criteria``: the replicate arrays of the strata were derived with predictor-specific criteria (see ``terminal_replicate_arrays``); the second-predictor
    JSON then also records how many replicates of each scenario were excluded for lack of calibration or carry an informational overlap criterion."""
    tcfg, colmap = terminal_cfg(cfg), terminal_colmap(cfg)
    min_eval, frac = int(tcfg["min_evaluable_replicates"]), float(tcfg["min_pass_fraction"])
    required = list(tcfg["required_for_robust"])
    second_preds = list(tcfg["second_predictor"]["predictors"])
    active, dropped, blocking = resolve_terminal_criteria(tcfg, geometry_criteria)
    crit_ids = [c["id"] for c in active]
    usable = not blocking
    med = {k: f"{colmap[r]}__median" for k, r in (("tag", "tag_receptor_contacts"), ("iptm", "iptm"), ("ipsae", "ipsae"), ("plddt", "designed_plddt"))
           if colmap.get(r)}
    want = (["cand_id", "receptor_state", "receptor_construct", "template_mode", "predictor", "terminal_scenario", "n_predictions", "n_seeds", "n_models",
             "crit_TERM__n_eval", "crit_TERM__n_pass", "crit_TMASK__n_eval", "crit_TMASK__n_pass", "crit_TERM_PRODFLAG__n_eval", "crit_TERM_PRODFLAG__n_pass"]
            + [f"crit_{i}__{k}" for i in crit_ids for k in ("n_eval", "n_pass")] + list(med.values())
            + (["crit_TERM_CAL__n_eval", "crit_TERM_CAL__n_pass"] if predictor_criteria is not None else []))
    by_k: dict[tuple, dict[str, dict[str, Any]]] = {}
    cols_present = [c for c in want if c in strata.columns]
    if len(strata) and {"cand_id", "terminal_scenario"} <= set(cols_present):
        for rec in strata[cols_present].to_dict("records"):
            by_k.setdefault((rec["cand_id"], rec["receptor_state"], rec["receptor_construct"], rec["template_mode"], rec["predictor"]), {})[rec["terminal_scenario"]] = rec

    def scen_record(rec: Mapping[str, Any] | None, s: str, state: str) -> dict[str, Any]:
        rec = rec or {}
        n_eval, n_pass = _ival(rec.get("crit_TERM__n_eval")), _ival(rec.get("crit_TERM__n_pass"))
        failed = {i: _ival(rec.get(f"crit_{i}__n_eval")) - _ival(rec.get(f"crit_{i}__n_pass")) for i in crit_ids}
        return {"state": state, "n_ok": _ival(rec.get("n_predictions")), "n_eval": n_eval, "n_pass": n_pass,
                "pass_fraction": (round(n_pass / n_eval, 6) if n_eval else None), "n_models": _ival(rec.get("n_models")), "n_seeds": _ival(rec.get("n_seeds")),
                "failed_criteria": {k: v for k, v in sorted(failed.items()) if v > 0}, "n_mask_unverified": _ival(rec.get("crit_TMASK__n_eval")) - _ival(rec.get("crit_TMASK__n_pass")),
                "added_residues_expected": expected_added_residues(s), "tag_receptor_contacts_median": _fval(rec.get(med.get("tag"))),
                "pred_iptm_median": _fval(rec.get(med.get("iptm"))), "pred_ipsae_median": _fval(rec.get(med.get("ipsae"))),
                "pred_designed_plddt_median": _fval(rec.get(med.get("plddt")))}

    def class_of(by_scen: Mapping[str, Mapping[str, Any]], names: Sequence[str], f: float) -> tuple[str, list[str], dict[str, str]]:
        states = {s: (scenario_state(_ival(by_scen[s].get("crit_TERM__n_eval")), _ival(by_scen[s].get("crit_TERM__n_pass")), min_eval, f) if s in by_scen
                      else "not_evaluated") for s in names}
        cls, why = classify_scenarios(states, required)
        return cls, why, states

    n = len(cand)
    cols: dict[str, list[Any]] = {k: [] for k in ("rev_terminal_robustness", "rev_terminal_holds_in", "rev_terminal_fails_in", "rev_terminal_reasons", "rev_terminal_scenarios_json",
                                                 "rev_terminal_second_predictor", "rev_terminal_second_predictor_json")}
    pass_cols = {s: [] for s in CANONICAL_SCENARIOS}
    evidence: dict[str, TerminalEvidence] = {}
    sens_inputs: list[tuple[dict[str, dict[str, Any]], list[str]]] = []         # (scenario records, scenario names) for the pass-fraction sensitivity
    second_stats = {p: {"with_strata": 0, "classes": {}} for p in second_preds}
    modeled_col = cand["fmt_modeled_scenarios"] if "fmt_modeled_scenarios" in cand.columns else pd.Series([None] * n, index=cand.index)
    for cid, seq, modeled_raw, tr in zip(cand["cand_id"], cand["sequence"], modeled_col, tier.to_numpy() if n else []):
        modeled = [x for x in (L._jloads(modeled_raw, []) or []) if isinstance(x, str) and S.valid_terminal_scenario(x)]
        K = None
        if tr != "none" and cid in chosen_by.index:
            r0 = chosen_by.loc[cid]
            K = (r0["receptor_state"], r0["receptor_construct"], r0["template_mode"], r0["predictor"])
        reasons: list[str] = list(blocking)
        states: dict[str, str] = {}
        scen_json: dict[str, Any] = {}
        pr_keys: dict[str, Any] | None = None
        if K is None:
            cls = "not_evaluated"
            reasons.append("TERM_NO_PRINCIPAL_STRATUM")
            names = sorted(set(required) | set(modeled), key=scenario_sort_key)
            states = {s: "not_evaluated" for s in names}
            sens_inputs.append(({}, names))
        else:
            obs = by_k.get((cid,) + K, {})
            names = sorted(set(obs) | set(required) | set(modeled), key=scenario_sort_key)
            pr_keys = {"receptor_state": K[0], "receptor_construct": K[1], "template_mode": K[2], "predictor": K[3]}
            if usable:
                cls, why, states = class_of(obs, names, frac)
                reasons += why
            else:
                cls, states = "not_evaluated", {s: "not_evaluated" for s in names}
            sens_inputs.append((obs if usable else {}, names))
            for s in names:
                scen_json[s] = scen_record(obs.get(s), s, states[s])
            if usable:
                for s in names:
                    if scen_json[s]["n_mask_unverified"] > 0:
                        reasons.append(f"TERM_MASK_UNVERIFIED:{s}")
                mism = sum(_ival(r.get("crit_TERM_PRODFLAG__n_eval")) - _ival(r.get("crit_TERM_PRODFLAG__n_pass")) for r in obs.values())
                if mism > 0:
                    reasons.append(f"TERM_NOTE_PRODUCER_FLAG_MISMATCH:{mism}")
                if len({scen_json[s]["n_models"] for s in names if scen_json[s]["n_eval"] > 0}) > 1:
                    reasons.append("TERM_NOTE_UNEQUAL_MODEL_COVERAGE")
                for s in names:
                    tc = scen_json[s]["tag_receptor_contacts_median"]
                    if s.startswith("tag_") and scen_json[s]["n_eval"] > 0 and tc is not None and tc > 0:
                        reasons.append(f"TERM_NOTE_TAG_RECEPTOR_CONTACTS:{s}")
        if isinstance(seq, str) and seq.startswith("M"):
            reasons.append("TERM_NOTE_DESIGN_STARTS_WITH_MET")
        # ---- independent second predictor(s): separate strata with the same functions, never pooled and never substituting for the principal predictor
        sec: dict[str, Any] = {}
        sec_classes: dict[str, str] = {}
        for p in second_preds:
            if K is None or p == K[3]:
                sec[p], sec_classes[p] = {"class": "not_present", "scenarios": {}}, "not_present"
                continue
            obs_p = by_k.get((cid, K[0], K[1], K[2], p), {})
            if not obs_p:
                sec[p], sec_classes[p] = {"class": "not_present", "scenarios": {}}, "not_present"
                continue
            names_p = sorted(set(obs_p) | set(required), key=scenario_sort_key)
            if usable:
                cls_p, _why, st_p = class_of(obs_p, names_p, frac)
            else:
                cls_p, _why, st_p = "not_evaluated", [], {s: "not_evaluated" for s in names_p}
            sec[p] = {"class": cls_p, "scenarios": {s: {k: v for k, v in scen_record(obs_p.get(s), s, st_p[s]).items() if k in ("state", "n_ok", "n_eval", "n_pass")}
                                                    for s in names_p}}
            if predictor_criteria is not None and predictor_criteria.has(p):
                # predictor-specific criteria were applied: say how much of each scenario stratum is covered by calibrated criteria (additive keys; absent otherwise)
                notes_p: list[str] = []
                for s in names_p:
                    rec_s = obs_p.get(s) or {}
                    n_cov = _ival(rec_s.get("crit_TERM_CAL__n_eval"))
                    n_full = _ival(rec_s.get("crit_TERM_CAL__n_pass"))
                    n_ok_s = _ival(rec_s.get("n_predictions"))
                    sec[p]["scenarios"][s]["n_not_calibrated"] = max(0, n_ok_s - n_cov)
                    sec[p]["scenarios"][s]["n_overlap_informational"] = max(0, n_cov - n_full)
                    if n_ok_s - n_cov > 0:
                        notes_p.append(f"TERM_NOTE_PREDICTOR_CONDITION_NOT_CALIBRATED:{s}:{n_ok_s - n_cov}")
                    if n_cov - n_full > 0:
                        notes_p.append(f"TERM_NOTE_PREDICTOR_OVERLAP_INFORMATIONAL:{s}:{n_cov - n_full}")
                sec[p]["reasons"] = sorted(set(list(_why) + notes_p))[:TERM_MAX_REASONS]
                sec[p]["criteria_source"] = {"path": predictor_criteria.path, "sha256": predictor_criteria.sha256[:16]}
            sec_classes[p] = cls_p
            second_stats[p]["with_strata"] += 1
            second_stats[p]["classes"][cls_p] = second_stats[p]["classes"].get(cls_p, 0) + 1
        evald = [c for c in sec_classes.values() if c in TERM_CLASS_ORDER]
        sec_cls = (min(evald, key=lambda c: TERM_CLASS_ORDER[c]) if evald else
                   ("not_evaluated" if any(c == "not_evaluated" for c in sec_classes.values()) else "not_present"))
        holds = [s for s in names if states.get(s) == "holds"]
        fails = [s for s in names if states.get(s) == "fails"]
        reasons = sorted(set(reasons))[:TERM_MAX_REASONS]
        evidence[cid] = TerminalEvidence(cls, tuple(holds), tuple(fails), tuple(reasons), dict(sec_classes))
        cols["rev_terminal_robustness"].append(cls)
        cols["rev_terminal_holds_in"].append(json.dumps(holds))               # lists: default separators, like rev_eligibility_reasons / rev_blockers
        cols["rev_terminal_fails_in"].append(json.dumps(fails))
        cols["rev_terminal_reasons"].append(json.dumps(reasons))
        cols["rev_terminal_scenarios_json"].append(_jtxt({"principal_keys": pr_keys, "rule": {"min_evaluable_replicates": min_eval, "min_pass_fraction": frac,
                                                                                             "required_for_robust": required}, "scenarios": scen_json}))
        cols["rev_terminal_second_predictor"].append(sec_cls)
        cols["rev_terminal_second_predictor_json"].append(_jtxt(sec))
        for s in CANONICAL_SCENARIOS:
            st = states.get(s)
            pass_cols[s].append(True if st == "holds" else False if st == "fails" else None)
    frame = pd.DataFrame(cols, index=cand.index)
    for s in CANONICAL_SCENARIOS:
        frame[f"rev_terminal_pass_{s}"] = pd.array(pass_cols[s], dtype="boolean") if n else pd.array([], dtype="boolean")
    # ---- report block (counts, rule, geometry criteria used, pass-fraction sensitivity)
    def counts_at(f: float) -> dict[str, int]:
        c = {k: 0 for k in S.VOCAB["terminal_robustness"]}
        for obs_, names_ in sens_inputs:
            c[class_of(obs_, names_, f)[0] if (usable and obs_) else "not_evaluated"] += 1
        return c
    counts = {k: 0 for k in S.VOCAB["terminal_robustness"]}
    for ev in evidence.values():
        counts[ev.robustness] += 1
    geo_used = {c["geometry_key"]: c["value"] for c in active if c.get("geometry_key")}
    def strata_sum(col_a: str, col_b: str) -> int:
        if col_a in strata.columns and col_b in strata.columns and len(strata):
            return int((pd.to_numeric(strata[col_a], errors="coerce").fillna(0) - pd.to_numeric(strata[col_b], errors="coerce").fillna(0)).sum())
        return 0
    report = {"available": bool(usable), "reason": None if usable else "; ".join(blocking),
              "rule": {"min_evaluable_replicates": min_eval, "min_pass_fraction": frac, "required_for_robust": required, "criteria_ids": sorted(crit_ids),
                       "optional_criteria_not_configured": dropped},
              "geometry_criteria": geo_used, "geometry_criteria_sha256": common.json_hash(dict(geometry_criteria)) if geometry_criteria is not None else None,
              "counts": counts,
              "sensitivity_min_pass_fraction": {str(f): counts_at(float(f)) for f in tcfg["sensitivity_fractions"]} if usable else {},
              "producer_flag_mismatch_rows": strata_sum("crit_TERM_PRODFLAG__n_eval", "crit_TERM_PRODFLAG__n_pass"),
              "mask_unverified_rows": strata_sum("crit_TMASK__n_eval", "crit_TMASK__n_pass"),
              "second_predictors": {p: {"candidates_with_strata": st["with_strata"], "counts": dict(sorted(st["classes"].items()))} for p, st in second_stats.items()},
              "note": "descriptive geometry statement on predicted poses per terminal scenario (separate strata, never pooled); not evidence of the tested "
                      "molecular form, of binding or of activity"}
    if predictor_criteria is not None:
        report["predictor_criteria"] = predictor_criteria.summary()
    return frame, evidence, report


# --------------------------------------------------------------------------------------------- exploratory-format acceptance (user switch, default OFF)
# docs/format_gate_spec.md section 2. The ONLY place where FORMAT_UNRESOLVED is relaxed is `eligibility_table` through `format_acceptance_decision`.
# The switch is an explicit mapping block in configs/ranking.yaml (`export.accept_exploratory_format`) carrying the USER's statement and UTC date;
# a plain `true` is refused. The project owner records the decision; the family decision records and `rev_terminal_status` stay `unresolved`.

ACCEPTANCE_KEYS = ("enabled", "acceptance_statement", "accepted_utc", "required_scenarios", "second_predictor_policy")
ACCEPTANCE_STATEMENT_LIMITS = (40, 2000)
# a statement must carry readable content, not only characters: at least this many letters/digits (any script) of at least this many distinct kinds.
# Blank-looking fillers (Hangul fillers are letters by Unicode category; the Braille blank, combining and variation marks are not letters) never count.
ACCEPTANCE_MIN_VISIBLE, ACCEPTANCE_MIN_DISTINCT = 30, 8
_BLANK_LOOKING_LETTERS = frozenset("ᅟᅠㅤﾠ")
# template leftovers: <...> spans and the words TODO/TBD/PLACEHOLDER/LOREM in any case; the ordinary English words FILL and EXAMPLE only in capitals (as a
# template would write them), so that a statement saying "for example" is not refused
_PLACEHOLDER_RE = re.compile(r"<[^<>]*>|\b(?:todo|tbd|placeholder|lorem)\b", re.I)
_PLACEHOLDER_CAPS_RE = re.compile(r"\b(?:FILL|EXAMPLE)\b")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_STAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
ACCEPTANCE_FUTURE_TOLERANCE = dt.timedelta(minutes=5)


@dataclass(frozen=True)
class FormatAcceptance:
    """Parsed ``export.accept_exploratory_format`` block. ``enabled=False`` (the default object) means the switch is off: nothing is relaxed."""
    enabled: bool = False
    statement: str = ""                                   # whitespace collapsed: this exact text is hashed, reported and exported
    accepted_utc: str = ""                                # normalised YYYY-MM-DDTHH:MM:SSZ
    required_scenarios: tuple[str, ...] = ("mature", "met_extended")
    second_predictor_policy: str = "report_only"
    rule: Mapping[str, Any] = field(default_factory=dict)  # effective terminal_robustness parameters (hashed into the id)
    acceptance_id: str | None = None                      # first 12 hex of sha256 of the canonical JSON of every field above (statement included)

    def as_report(self, n_accepted: int = 0) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "acceptance_id": None, "accepted_utc": None, "required_scenarios": None, "second_predictor_policy": None,
                    "n_candidates_accepted": 0}
        return {"enabled": True, "acceptance_id": self.acceptance_id, "accepted_utc": self.accepted_utc, "required_scenarios": list(self.required_scenarios),
                "second_predictor_policy": self.second_predictor_policy, "statement": self.statement, "rule": dict(self.rule),
                "n_candidates_accepted": int(n_accepted)}


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _as_utc(value: Any) -> dt.datetime | None:
    """Aware UTC datetime from a ``now`` argument (ISO string 'Z', aware or naive-as-UTC datetime)."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.replace(tzinfo=dt.timezone.utc) if value.tzinfo is None else value.astimezone(dt.timezone.utc)
    s = str(value).strip()
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt).replace(tzinfo=dt.timezone.utc)
        except ValueError:
            continue
    raise ConfigError(f"cannot read the reference time {value!r} (expected YYYY-MM-DDTHH:MM:SSZ)")


def _normalise_accepted_utc(value: Any, where: str) -> dt.datetime:
    hint = f"quote the value, e.g. accepted_utc: '2026-10-13T12:00:00Z' (or 'YYYY-MM-DD')"
    if isinstance(value, bool) or value is None or (isinstance(value, str) and not value.strip()):
        raise ConfigError(f"{where}.accepted_utc is required when enabled: the UTC time of the user's decision; {hint}")
    if isinstance(value, dt.datetime):                      # PyYAML turns an unquoted timestamp into a datetime
        if value.tzinfo is None or value.utcoffset() != dt.timedelta(0):
            raise ConfigError(f"{where}.accepted_utc must be in UTC (a naive or non-UTC timestamp is refused); {hint}")
        return value.astimezone(dt.timezone.utc).replace(microsecond=0)
    if isinstance(value, dt.date):
        return dt.datetime(value.year, value.month, value.day, tzinfo=dt.timezone.utc)
    if isinstance(value, str):
        s = value.strip()
        try:
            if _STAMP_RE.match(s):
                return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
            if _DATE_RE.match(s):
                return dt.datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
        except ValueError:
            pass
    raise ConfigError(f"{where}.accepted_utc {value!r} is not a valid UTC date/time; {hint}")


def parse_format_acceptance(cfg: Mapping[str, Any], *, now: Any = None) -> FormatAcceptance:
    """Validate ``export.accept_exploratory_format`` and return the parsed switch (``ConfigError`` on any problem).

    * V1 a mapping (a bare true/false or text is refused); V2 only the five known keys; V3 ``enabled`` is a real boolean.
    * V4 (enabled) a statement of 40..2000 characters after whitespace collapse, no placeholder tokens, no hidden/control/bidi characters.
    * V5 (enabled) ``accepted_utc`` = YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ in UTC, not later than ``now`` + 5 min when ``now`` is given.
    * V6 ``required_scenarios``: unique valid scenario names including mature and met_extended. V7 ``second_predictor_policy`` valid.
    * V8 a disabled block still gets V1-V3, V6, V7; its statement/date are ignored (never exported, no effect).
    * V9 (enabled) ``principal.predictor`` must be set explicitly (the automatic choice could pick the generator's own predictor family)."""
    where = "export.accept_exploratory_format"
    ex = cfg.get("export") if isinstance(cfg, Mapping) else None
    if not isinstance(ex, Mapping) or "accept_exploratory_format" not in ex:
        return FormatAcceptance()
    blk = ex["accept_exploratory_format"]
    if not isinstance(blk, Mapping):
        raise ConfigError(f"{where} must be a mapping with the keys {list(ACCEPTANCE_KEYS)}; a plain true/false or text value is refused "
                          "(the acceptance needs the user's explicit statement and UTC date)")
    unknown = sorted(set(blk) - set(ACCEPTANCE_KEYS))
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}; allowed {list(ACCEPTANCE_KEYS)}")
    enabled = blk.get("enabled")
    if not isinstance(enabled, bool):
        raise ConfigError(f"{where}.enabled must be a boolean true/false (got {enabled!r}); the acceptance stays off unless it is exactly true")
    req = blk.get("required_scenarios", ["mature", "met_extended"])
    if not (isinstance(req, list) and all(isinstance(x, str) and S.valid_terminal_scenario(x) for x in req)) or len(set(req)) != len(req):
        raise ConfigError(f"{where}.required_scenarios must be a list of unique valid terminal scenario names (mature, met_extended, tag_<name>)")
    if not {"mature", "met_extended"} <= set(req):
        raise ConfigError(f"{where}.required_scenarios must include mature and met_extended (it may add tag scenarios, never drop these two)")
    policy = blk.get("second_predictor_policy", "report_only")
    if policy not in S.VOCAB["second_predictor_policy"]:
        raise ConfigError(f"{where}.second_predictor_policy must be one of {list(S.VOCAB['second_predictor_policy'])} (got {policy!r})")
    if not enabled:
        return FormatAcceptance()
    stmt_raw = blk.get("acceptance_statement")
    if not isinstance(stmt_raw, str):
        raise ConfigError(f"{where}.acceptance_statement must be text (the user's own statement of the unresolved assumptions that are accepted)")
    stmt = collapse_whitespace(stmt_raw)
    lo, hi = ACCEPTANCE_STATEMENT_LIMITS
    if len(stmt) < lo:
        raise ConfigError(f"{where}.acceptance_statement has {len(stmt)} characters after whitespace collapse; at least {lo} are required "
                          "(an empty or token statement cannot enable the acceptance)")
    if len(stmt) > hi:
        raise ConfigError(f"{where}.acceptance_statement has {len(stmt)} characters; at most {hi} are allowed")
    bad = sorted({f"U+{ord(ch):04X}" for ch in stmt if unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cs")})
    if bad:
        raise ConfigError(f"{where}.acceptance_statement contains hidden/control characters {bad}")
    shown = [ch.casefold() for ch in stmt if ch.isalnum() and ch not in _BLANK_LOOKING_LETTERS]
    if len(shown) < ACCEPTANCE_MIN_VISIBLE or len(set(shown)) < ACCEPTANCE_MIN_DISTINCT:
        raise ConfigError(f"{where}.acceptance_statement has {len(shown)} readable letters/digits ({len(set(shown))} distinct); at least {ACCEPTANCE_MIN_VISIBLE} "
                          f"({ACCEPTANCE_MIN_DISTINCT} distinct) are required: blank-looking fillers, punctuation and repeated tokens are not a statement")
    ph = _PLACEHOLDER_RE.search(stmt) or _PLACEHOLDER_CAPS_RE.search(stmt)
    if ph:
        raise ConfigError(f"{where}.acceptance_statement contains the placeholder-like token {ph.group(0)!r}; write the statement in your own words "
                          "(avoid <...> spans and the words TODO, TBD, FILL, PLACEHOLDER, EXAMPLE, LOREM)")
    when = _normalise_accepted_utc(blk.get("accepted_utc"), where)
    ref = _as_utc(now)
    if ref is not None and when > ref + ACCEPTANCE_FUTURE_TOLERANCE:
        raise ConfigError(f"{where}.accepted_utc {when.strftime('%Y-%m-%dT%H:%M:%SZ')} is in the future (now {ref.strftime('%Y-%m-%dT%H:%M:%SZ')})")
    if (cfg.get("principal") or {}).get("predictor") is None:
        raise ConfigError(f"{where}: principal.predictor must be set explicitly (not null) while the acceptance is enabled: the automatic choice could "
                          "select the predictor family of the generator")
    t = terminal_cfg(cfg)
    have = {c.get("id"): c for c in t["criteria"]}
    weakened = [d["id"] for d in TERMINAL_CRITERIA_DEFAULTS if d["required"] and (
        have.get(d["id"]) is None or any(have[d["id"]].get(k) != d.get(k) for k in ("role", "test", "geometry_key")) or have[d["id"]].get("required", True) is not True)]
    if weakened:
        raise ConfigError(f"{where}: while the acceptance is enabled the terminal-robustness criteria {weakened} must stay as shipped (same role, test and threshold key, "
                          "required: true); their thresholds live in configs/geometry.yaml and are reported with every export")
    rule = {"min_evaluable_replicates": int(t["min_evaluable_replicates"]), "min_pass_fraction": float(t["min_pass_fraction"]),
            "required_for_robust": sorted(t["required_for_robust"]), "second_predictors": sorted(t["second_predictor"]["predictors"]),
            "criteria_ids": sorted(c["id"] for c in t["criteria"])}
    utc = when.strftime("%Y-%m-%dT%H:%M:%SZ")
    acc_id = common.json_hash({"enabled": True, "acceptance_statement": stmt, "accepted_utc": utc, "required_scenarios": sorted(req),
                               "second_predictor_policy": policy, "rule": rule})[:12]
    return FormatAcceptance(True, stmt, utc, tuple(sorted(req, key=scenario_sort_key)), policy, rule, acc_id)


def format_acceptance_decision(row: Mapping[str, Any], acc: FormatAcceptance | None, ev: TerminalEvidence | None) -> tuple[bool, list[str]]:
    """May the blocking FORMAT_UNRESOLVED of this candidate be relaxed? Pure function (the export re-uses it). Switch off -> (False, []): exactly the
    unrelaxed behaviour. Switch on -> (True, []) only if ALL hold; otherwise (False, blocking codes naming every violated condition):
    the family record is `unresolved` + `exploratory_format_unresolved` (a record exists), the user's required scenarios are modelled alternatives of
    that record, the candidate-level terminal robustness is `robust`, every required scenario holds, and (policy require_if_evaluated) no listed second
    predictor is conclusively partial/fragile. `incompatible`/`retire`/`plausible`/missing records are never relaxed."""
    if acc is None or not acc.enabled:
        return False, []
    codes: list[str] = []
    fmt, branch, path = row.get("fmt_terminus_compatibility"), row.get("fmt_branch_decision"), row.get("fmt_decision_path")
    exploratory = ((not _isna(fmt)) and str(fmt) == "unresolved" and (not _isna(branch)) and str(branch) == EXPLORATORY_BRANCH
                   and (not _isna(path)) and bool(str(path).strip()))
    if not exploratory:
        codes.append("FORMAT_ACCEPTANCE_RECORD_NOT_EXPLORATORY")
    modeled = {x for x in (L._jloads(row.get("fmt_modeled_scenarios"), []) or []) if isinstance(x, str)}
    missing = sorted(set(acc.required_scenarios) - modeled, key=scenario_sort_key)
    if missing:
        codes.append("FORMAT_ACCEPTANCE_SCENARIOS_NOT_MODELLED:" + ",".join(missing))
    cls = ev.robustness if ev is not None else "not_evaluated"
    if cls != "robust":
        codes.append(f"FORMAT_ACCEPTANCE_TERMINAL_NOT_ROBUST:{cls}")
    holds = set(ev.holds) if ev is not None else set()
    for s in sorted(acc.required_scenarios, key=scenario_sort_key):
        if s not in holds:
            codes.append(f"FORMAT_ACCEPTANCE_REQUIRED_SCENARIO_NOT_HOLDING:{s}")
    if acc.second_predictor_policy == "require_if_evaluated" and ev is not None:
        for p, c in sorted(ev.second.items()):
            if c in ("partial", "fragile"):
                codes.append(f"FORMAT_ACCEPTANCE_SECOND_PREDICTOR_NOT_ROBUST:{p}:{c}")
    return (not codes), codes


def eligibility_table(cand: pd.DataFrame, cfg: Mapping[str, Any], *, test_mode: bool, allowed_stages: Sequence[str],
                      terminal_evidence: Mapping[str, TerminalEvidence] | None = None, acceptance: FormatAcceptance | None = None) -> pd.DataFrame:
    """Gate 1: eligibility, valid sequence/format, provenance. Returns one row per candidate (same index).

    ``terminal_evidence`` / ``acceptance`` (both optional; None = the unrelaxed behaviour): the ONLY relaxation of the blocking FORMAT_UNRESOLVED code is
    the user's explicit exploratory-format acceptance (``format_acceptance_decision``). Every other code (novelty, origin, ligand input, provenance,
    rejections, `plausible`/`incompatible`/retired/missing format records) is unchanged. The returned frame also carries the always-visible format flag."""
    ex = cfg["export"]
    ok_terminal = set(ex["terminal_statuses_allowed_for_cleared"])
    ok_search = set(ex["novelty_search_statuses_allowed_for_cleared"])
    rows = []
    cids = set(cand["cand_id"])
    rejected_ids: set[str] = set()
    parent_of: dict[str, str] = {}
    for _, r in cand.iterrows():
        pid = r.get("id_parent_cand_id")
        if not _isna(pid) and str(pid):
            parent_of[r["cand_id"]] = str(pid)
    for _, r in cand.iterrows():
        rej: list[str] = []
        rev: list[str] = []
        flags: list[str] = []          # NON-blocking, always-visible flags (the accepted exploratory-format flag)
        if not _truthy(r.get("seq_valid")):
            rej.append("INVALID_SEQUENCE")
        if _truthy(r.get("id_is_control")):
            rej.append("CONTROL")
        if _truthy(r.get("id_is_fixture")) and not test_mode:
            rej.append("FIXTURE")
        if _truthy(r.get("gen_known_ligand_input")):
            rej.append("KNOWN_LIGAND_INPUT")
        origin = r.get("nov_origin_compliance")
        seq_st, str_st = r.get("nov_seq_search_status"), r.get("nov_struct_search_status")
        nov_el = r.get("nov_eligibility_review")
        if origin == "hard_fail":
            rej.append("ORIGIN_HARD_FAIL")
        if nov_el == "rejected":
            rej.append("NOVELTY_REJECTED")
        pid = parent_of.get(r["cand_id"])
        if pid is not None and not S.CAND_ID_RE.match(pid):
            rev.append("PARENT_NOT_IN_LEDGER")       # an unfamiliar identifier is not proof of a known-binder origin; novelty provenance checks actual inputs
        if pid is not None and _isna(r.get("id_optimization_steps")):
            rev.append("OPTIMIZATION_STEPS_UNDISCLOSED")
        if pid is not None and S.CAND_ID_RE.match(pid) and pid not in cids:
            rev.append("PARENT_NOT_IN_LEDGER")           # ancestry cannot be verified: never cleared
        hard_match = seq_st == "complete_hard_match" or str_st == "complete_hard_match"
        if hard_match and nov_el != "computational_review_cleared":
            rej.append("NOVELTY_HARD_MATCH")
        fmt = r.get("fmt_terminus_compatibility")
        fmt = None if _isna(fmt) else str(fmt)
        if fmt == "incompatible":
            rej.append("FORMAT_INCOMPATIBLE")
        if r.get("fmt_branch_decision") == "retire":
            rej.append("BRANCH_RETIRED")
        terminal_status = fmt if fmt in S.VOCAB["terminus_compatibility"] else "unresolved"
        fmt_flag = FLAG_UNRESOLVED if terminal_status == "unresolved" else None      # visible for every row, rejected ones included
        # --- what would clear it
        if not rej:
            kli = r.get("gen_known_ligand_input")
            if _isna(kli):
                # a candidate whose generation record does not state explicitly that no known ligand entered the inputs can never be cleared
                rev.append("ORIGIN_LIGAND_FREE_INPUT_UNDECLARED")
            if _isna(nov_el):
                rev.append("NOVELTY_MISSING")
            elif nov_el == "review_required":
                rev.append("NOVELTY_REVIEW_REQUIRED")
            if _isna(origin):
                rev.append("ORIGIN_NOT_DOCUMENTED")
            elif origin == "review_required":
                rev.append("ORIGIN_REVIEW_REQUIRED")
            incomplete = any(_isna(x) or x == "incomplete" for x in (seq_st, str_st))
            if incomplete:
                rev.append("NOVELTY_INCOMPLETE")
            if nov_el == "computational_review_cleared":
                if hard_match:
                    rev.append("NOVELTY_INCONSISTENT_CLEARED_WITH_HARD_MATCH")
                if origin != "pass_documented_de_novo" and not _isna(origin):
                    rev.append("NOVELTY_INCONSISTENT_CLEARED_WITHOUT_DOCUMENTED_ORIGIN")
                for st in (seq_st, str_st):
                    if not _isna(st) and st not in ok_search and st not in ("incomplete", "complete_hard_match"):
                        rev.append("NOVELTY_STATUS_NOT_ALLOWED")
                rat = r.get("nov_review_rationale")
                if _isna(rat) or not str(rat).strip():
                    rev.append("NOVELTY_RATIONALE_MISSING")
            if terminal_status == "unresolved":
                accepted, why = format_acceptance_decision(r, acceptance, (terminal_evidence or {}).get(r["cand_id"]))
                if accepted:                                   # the user's explicit acceptance: non-blocking, always visible, family status stays unresolved
                    flags.append(FLAG_ACCEPTED)
                    fmt_flag = FLAG_ACCEPTED
                else:                                          # why == [] when the switch is off: exactly the unrelaxed behaviour
                    rev.append("FORMAT_UNRESOLVED")
                    rev += why
            elif terminal_status not in ok_terminal:
                rev.append("FORMAT_STATUS_NOT_ALLOWED")
        novelty_resolved = bool(not rej and nov_el == "computational_review_cleared" and origin == "pass_documented_de_novo"
                                and not any(c.startswith("NOVELTY") or c.startswith("ORIGIN") for c in rev))
        if rej:
            status = "rejected"
        elif rev:
            status = "review_required"
        else:
            status = "computational_review_cleared"
        if rej:
            rejected_ids.add(r["cand_id"])
        rows.append({"cand_id": r["cand_id"], "rev_eligibility_review": status, "_rej": sorted(set(rej)), "_rev": sorted(set(rev)),
                     "rev_terminal_status": terminal_status, "rev_novelty_resolved": novelty_resolved, "rev_terminal_format_flag": fmt_flag,
                     "rev_terminal_acceptance_id": acceptance.acceptance_id if fmt_flag == FLAG_ACCEPTED else None,
                     "rev_eligibility_flags": json.dumps(sorted(set(flags)))})
    out = pd.DataFrame(rows, index=cand.index)
    # provenance propagation: a child of a rejected campaign parent is rejected (optimisation does not launder ancestry)
    row_of = {c: i for i, c in zip(out.index, out["cand_id"])}
    changed, depth = True, 0
    while changed and depth < 50:
        changed, depth = False, depth + 1
        for child, pid in parent_of.items():
            i = row_of.get(child)
            if i is not None and pid in rejected_ids and out.at[i, "rev_eligibility_review"] != "rejected":
                out.at[i, "_rej"] = sorted(set(out.at[i, "_rej"]) | {"PARENT_REJECTED"})
                out.at[i, "rev_eligibility_review"] = "rejected"
                rejected_ids.add(child)
                changed = True
    stages = cand.get("id_run_stages")
    allowed = set(allowed_stages) - set(S.NEVER_EXPORTABLE_STAGES)
    elig = []
    for v in (stages if stages is not None else [None] * len(cand)):
        lst = [x for x in (L._jloads(v, []) or []) if isinstance(x, str)]
        elig.append(bool(set(lst) & allowed))
    out["rev_stage_eligible"] = elig
    out["rev_eligibility_reasons"] = [json.dumps(a + b) for a, b in zip(out["_rej"], out["_rev"])]
    out["rank_gate1_pass"] = out["rev_eligibility_review"].ne("rejected")
    # defence in depth: an accepted flag can only sit on a row whose family status is unresolved, whose terminal evidence is robust and whose
    # decision record is the exploratory-unresolved branch
    for i in out.index[out["rev_terminal_format_flag"] == FLAG_ACCEPTED]:
        cid_ = out.at[i, "cand_id"]
        ev_ = (terminal_evidence or {}).get(cid_)
        r_ = cand.loc[i]
        if not (out.at[i, "rev_terminal_status"] == "unresolved" and ev_ is not None and ev_.robustness == "robust"
                and r_.get("fmt_branch_decision") == EXPLORATORY_BRANCH and r_.get("fmt_terminus_compatibility") == "unresolved"):
            raise RuntimeError(f"internal error: candidate {cid_} carries {FLAG_ACCEPTED} without unresolved status, robust terminal evidence and an "
                               "exploratory decision record")
    return out


# --------------------------------------------------------------------------------------------- axes


def _norm_values(x: pd.Series, comp: Mapping[str, Any], label: str) -> pd.Series:
    """Normalise to [0, 1], higher = better."""
    norm, direction = comp["norm"], comp["direction"]
    if norm == "ratio_prefix":
        def ratio(t: Any) -> float:
            m = re.match(r"^\s*(\d+)\s*/\s*(\d+)", str(t)) if not _isna(t) else None
            return int(m.group(1)) / int(m.group(2)) if m and int(m.group(2)) > 0 else float("nan")
        x = x.map(ratio)
        norm = "natural01"
    v = pd.to_numeric(x, errors="coerce").astype("float64")
    nn = v.dropna()
    if norm == "percent":
        if len(nn) and (nn.min() < -1e-9 or nn.max() > 100 + 1e-9):
            raise UnitError(f"{label}: percent values must lie in [0, 100] (min {nn.min():g}, max {nn.max():g})")
        v = v / 100.0
        norm = "natural01"
        nn = v.dropna()
    if norm == "natural01":
        if len(nn) and (nn.min() < -1e-9 or nn.max() > 1 + 1e-9):
            raise UnitError(f"{label}: values outside [0, 1] (min {nn.min():g}, max {nn.max():g}); natural01 components must be fractions "
                            "(percent values must be converted by the producer, never clipped silently)")
        out = v.clip(0, 1)
    elif norm == "exp_decay":
        if len(nn) and nn.min() < 0:
            raise UnitError(f"{label}: exp_decay needs non-negative values")
        out = np.exp(-v / float(comp["scale"]))
    else:  # percentile among the pool (average ranks); constant pool -> 0.5
        out = pd.Series(np.nan, index=v.index)
        if len(nn):
            ranks = nn.rank(method="average")
            out.loc[nn.index] = (ranks - 1) / (len(nn) - 1) if len(nn) > 1 else 0.5
    return (1 - out) if direction == "lower" else out


@dataclass
class AxisBlock:
    axis: str
    components: list[str]
    matrix: np.ndarray            # (n_pool, k) normalised components, NaN where missing
    weights: np.ndarray           # (k,)
    required: np.ndarray          # (k,) bool
    skipped: list[str]

    def values(self, weights: np.ndarray | None = None) -> np.ndarray:
        w = self.weights if weights is None else weights
        M = self.matrix
        avail = ~np.isnan(M)
        req_missing = ((~avail) & self.required[None, :]).any(axis=1)
        num = np.nansum(np.where(avail, M, 0.0) * w[None, :], axis=1)
        den = (avail * w[None, :]).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = num / den
        out[(den == 0) | req_missing] = np.nan
        return out


def build_axis_blocks(pool: pd.DataFrame, principal_rows: pd.DataFrame, cfg: Mapping[str, Any], notes: list[str]) -> dict[str, AxisBlock]:
    """Component matrices for the candidates in ``pool`` (cand_id index); principal_rows: one aggregated stratum row per candidate."""
    colmap = cfg["columns"]
    pr = principal_rows.set_index("cand_id") if not principal_rows.empty else pd.DataFrame(index=pd.Index([], name="cand_id"))
    pr = pr.reindex(pool["cand_id"])
    cand = pool.set_index("cand_id")
    blocks: dict[str, AxisBlock] = {}
    for axis in AXES:
        names, cols, weights, reqs, skipped = [], [], [], [], []
        for comp in cfg["axes"][axis]["components"]:
            if not comp.get("enabled", True):
                continue
            src = comp["source"]
            label = f"axes.{axis}.{comp['name']}"
            x: pd.Series | None = None
            if src == "strata":
                col = comp.get("column") or colmap.get(comp.get("role"))
                key = f"{col}__{comp.get('agg', 'median')}"
                if key in pr.columns and pr[key].notna().any():
                    x = pr[key]
                else:
                    skipped.append(f"{comp['name']} (no data for {key})")
            elif src == "derived":
                if comp["derived"] == "principal_joint_pass_rate":
                    if "crit_JOINT__pass_rate" in pr.columns:
                        x = pr["crit_JOINT__pass_rate"]
                elif comp["derived"] == "construct_insensitive_fraction":
                    col = colmap.get("construct_sensitivity_flag")
                    t, e = f"{col}__n_true", f"{col}__n_eval"
                    if col and t in pr.columns and pr[e].fillna(0).gt(0).any():
                        x = 1 - (pr[t] / pr[e].where(pr[e] > 0))
                if x is None:
                    skipped.append(f"{comp['name']} (derived value unavailable)")
            else:
                col = comp.get("column") or colmap.get(comp.get("role"))
                if col in cand.columns and cand[col].notna().any():
                    x = cand[col]
                else:
                    skipped.append(f"{comp['name']} (column {col} absent or empty)")
            if x is None:
                if comp.get("required", False):
                    notes.append(f"{label}: REQUIRED component has no data in the pool; the axis is null for every candidate")
                    names.append(comp["name"])
                    cols.append(np.full(len(pool), np.nan))
                    weights.append(float(comp.get("weight", 1.0)))
                    reqs.append(True)
                continue
            nv = _norm_values(pd.Series(x.to_numpy(), index=range(len(x))), comp, label)
            names.append(comp["name"])
            cols.append(nv.to_numpy())
            weights.append(float(comp.get("weight", 1.0)))
            reqs.append(bool(comp.get("required", False)))
        M = np.column_stack(cols) if cols else np.full((len(pool), 0), np.nan)
        blocks[axis] = AxisBlock(axis, names, M, np.array(weights), np.array(reqs, dtype=bool), skipped)
    return blocks


# --------------------------------------------------------------------------------------------- Pareto / selection / clusters


def _dominating_counts(A: np.ndarray, B: np.ndarray, chunk: int = 256) -> np.ndarray:
    """For every row b of B: how many rows a of A dominate it (a >= b in every column and a > b in at least one; maximisation)."""
    out = np.zeros(B.shape[0], dtype=np.int64)
    for s in range(0, B.shape[0], chunk):
        blk = B[s:s + chunk]
        ge = (A[None, :, :] >= blk[:, None, :]).all(axis=2)
        gt = (A[None, :, :] > blk[:, None, :]).any(axis=2)
        out[s:s + chunk] = (ge & gt).sum(axis=1)
    return out


def nds_fronts(X: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Non-dominated sorting (maximise every column). Returns front index (1 = non-dominated). Ties never dominate each other.

    Each pair is compared at most twice (initial domination counts, then one decrement when its dominator is peeled off), so the cost is
    O(n^2 d) independent of the number of fronts. NaN rows are not allowed (they cannot be compared)."""
    X = np.asarray(X, dtype=float)
    if X.size and np.isnan(X).any():
        raise ValueError("nds_fronts: NaN in the objective matrix; only fully evaluated candidates can be compared")
    n = X.shape[0]
    front = np.zeros(n, dtype=int)
    if n == 0:
        return front
    counts = _dominating_counts(X, X, chunk)
    remaining = np.ones(n, dtype=bool)
    f = 0
    while remaining.any():
        f += 1
        cur = remaining & (counts == 0)
        if not cur.any():                       # cannot happen for a strict partial order; guard against an endless loop
            raise RuntimeError("nds_fronts: no non-dominated element among the remaining points")
        idx_cur = np.where(cur)[0]
        front[idx_cur] = f
        remaining &= ~cur
        rem = np.where(remaining)[0]
        if rem.size:
            counts[rem] -= _dominating_counts(X[idx_cur], X[rem], chunk)
    return front


def cluster_members(lab: Sequence[Any], i: int) -> list[str]:
    """Cluster values of item ``i`` in one label column: [] for a null label, several for a multi-lineage candidate."""
    v = lab[i]
    if v is None or (isinstance(v, float) and v != v):
        return []
    return [str(x) for x in v if x is not None] if isinstance(v, (list, tuple, set)) else [str(v)]


def select_walk(order: Sequence[int], labels: Mapping[str, Sequence[Any]], cap: int, max_per: int, *,
                eligible: np.ndarray | None = None, counts: dict[tuple[str, str], int] | None = None,
                exclude: set[int] | None = None, pair: "PI.PairRule | None" = None,
                pair_base: Sequence[int] = ()) -> tuple[list[int], dict[int, str], dict[int, list[tuple[int, float, str]]]]:
    """Walk ``order`` and take candidates while no cluster (any cluster column) already holds ``max_per`` selected members AND, when a pair rule is given, no
    already selected member of the list (nor any member of ``pair_base``: the list this one must stay compatible with, e.g. the ranked list for the reserve) conflicts with it
    under the strict pairwise rule (union identity above the threshold, or local-alignment identity at or above it). The cluster caps are tested first, so a candidate blocked
    by both is reported as cap-blocked.
    Returns (selected indices, {index: blocking 'column=value' text}, {index: up to 3 (blocking member index, identity, view)}). Null cluster labels never block."""
    cnt = dict(counts or {})
    chosen: list[int] = []
    blocked: dict[int, str] = {}
    pair_blocked: dict[int, list[tuple[int, float, str]]] = {}
    members = cluster_members
    mates: list[int] = [int(x) for x in pair_base]
    if pair is not None:                                    # the local-alignment search runs ahead of the walk in batches
        pair.begin_walk([i for i in order if not (exclude and i in exclude) and (eligible is None or eligible[i])])

    for i in order:
        if len(chosen) >= cap:
            break
        if exclude and i in exclude:
            continue
        if eligible is not None and not eligible[i]:
            continue
        block = None
        for col, lab in labels.items():
            for v in members(lab, i):
                if cnt.get((col, v), 0) >= max_per:
                    block = f"{col}={v}"
                    break
            if block:
                break
        if block is not None:
            blocked[i] = block
            continue
        if pair is not None:
            conf = pair.conflicts(i, mates)
            if conf:
                pair_blocked[i] = conf[:3]
                continue
        for col, lab in labels.items():
            for v in members(lab, i):
                cnt[(col, v)] = cnt.get((col, v), 0) + 1
        chosen.append(i)
        mates.append(i)
    return chosen, blocked, pair_blocked


def restate_cap_blocks(order: Sequence[int], memberships: "Callable[[int], Sequence[tuple[str, str]]]", chosen: Sequence[int], base: Mapping[tuple[str, str], int], max_per: int,
                       list_cap: int, *, eligible: np.ndarray | None = None, exclude: set[int] | None = None) -> dict[int, str]:
    """{index: 'column=value'} of the candidates that are cap-blocked by a list that was NOT built by the greedy walk (the clique optimisation): a candidate is blocked
    when a cluster it belongs to already holds ``max_per`` members of the list (plus the ``base`` counts of other lists). Like the greedy walk, a FULL list (``list_cap``
    members) reports only the candidates up to its last member; a short list reports every candidate of the order."""
    cnt = dict(base)
    for m in chosen:
        for key in memberships(m):
            cnt[key] = cnt.get(key, 0) + 1
    chosen_set = set(chosen)
    pos = {i: r for r, i in enumerate(order)}
    reach = max((pos[m] for m in chosen), default=-1) if len(chosen) >= list_cap else len(order) - 1
    out: dict[int, str] = {}
    for i in order[:reach + 1]:
        if i in chosen_set or (exclude and i in exclude) or (eligible is not None and not eligible[i]):
            continue
        full = [k for k in memberships(i) if cnt.get(k, 0) >= max_per]
        if full:
            out[i] = f"{full[0][0]}={full[0][1]}"
    return out


def select_with_caps(order: Sequence[int], labels: Mapping[str, Sequence[Any]], cap: int, max_per: int, *,
                     eligible: np.ndarray | None = None, counts: dict[tuple[str, str], int] | None = None,
                     exclude: set[int] | None = None) -> tuple[list[int], dict[int, str]]:
    """The cluster-cap walk without the pairwise-identity rule (``select_walk`` adds it)."""
    chosen, blocked, _ = select_walk(order, labels, cap, max_per, eligible=eligible, counts=counts, exclude=exclude)
    return chosen, blocked


def _encode(seqs: Sequence[str], length: int) -> np.ndarray:
    arr = np.full((len(seqs), length), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        arr[i, :len(s)] = [S_AA.get(a, -2) for a in s]
    return arr


S_AA = {a: i for i, a in enumerate("ACDEFGHIKLMNPQRSTVWY")}


def sequence_clusters(seqs: Sequence[str], cutoff: float, max_offset: int = 3) -> np.ndarray:
    """Single-linkage clusters; two sequences are linked when their ungapped best-offset identity / shorter length >= cutoff.
    A SCREENING CONVENTION for 'closely related', not a novelty measurement (the novelty module does the real searches)."""
    n = len(seqs)
    if n == 0:
        return np.zeros(0, dtype=int)
    L_ = max(len(s) for s in seqs)
    enc = _encode(seqs, L_)
    lens = np.array([len(s) for s in seqs])
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        best = np.zeros(n - i - 1)
        if n - i - 1 == 0:
            continue
        a = enc[i]
        B = enc[i + 1:]
        for off in range(-max_offset, max_offset + 1):
            if off >= 0:
                x, y = a[off:], B[:, :L_ - off]
            else:
                x, y = a[:L_ + off], B[:, -off:]
            w = min(x.shape[0], y.shape[1])
            if w <= 0:
                continue
            match = ((y[:, :w] == x[None, :w]) & (x[None, :w] >= 0)).sum(axis=1)
            best = np.maximum(best, match)
        ident = best / np.minimum(lens[i], lens[i + 1:])
        for j in np.where(ident >= cutoff)[0]:
            ra, rb = find(i), find(i + 1 + int(j))
            if ra != rb:
                parent[rb] = ra
    roots = np.array([find(i) for i in range(n)])
    _, lab = np.unique(roots, return_inverse=True)
    return lab


def root_lineages(cand: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(primary lineage id of the root ancestor, JSON-free list of ALL lineage ids of the root ancestor) per candidate.
    Children of an optimised parent share the parent's backbone cluster; a sequence generated from several lineages belongs to all of them."""
    par = {r["cand_id"]: r.get("id_parent_cand_id") for _, r in cand.iterrows()}
    lin = {r["cand_id"]: r.get("id_primary_lineage_id") for _, r in cand.iterrows()}
    alll = {r["cand_id"]: [x for x in (L._jloads(r.get("id_lineage_ids"), []) or [])] or ([r.get("id_primary_lineage_id")] if not _isna(r.get("id_primary_lineage_id")) else [])
            for _, r in cand.iterrows()}
    # staged generation (stage-2 extension of a stage-1 tip backbone) records the stage-1 root lineage in `gen_root_lineage_id`: candidates that
    # descend from the same stage-1 backbone share that label, so they cannot be counted as independent backbones by the diversity cap
    rootlin = {r["cand_id"]: r.get("gen_root_lineage_id") for _, r in cand.iterrows()} if "gen_root_lineage_id" in cand.columns else {}
    prim, multi = {}, {}
    for cid in cand["cand_id"]:
        cur, seen = cid, set()
        while cur in par and not _isna(par[cur]) and str(par[cur]) in lin and cur not in seen:
            seen.add(cur)
            cur = str(par[cur])
        prim[cid], multi[cid] = lin.get(cur), list(alll.get(cur, []))
        rl = rootlin.get(cur)
        if not _isna(rl) and str(rl).strip() and str(rl) not in multi[cid]:
            multi[cid].append(str(rl))
    return cand["cand_id"].map(prim), pd.Series([multi[c] for c in cand["cand_id"]], index=cand.index, dtype="object")


# --------------------------------------------------------------------------------------------- the ranking


@dataclass
class RankResult:
    table: pd.DataFrame
    strata: pd.DataFrame
    rejections: pd.DataFrame
    report: dict[str, Any]
    aux: dict[str, Any] = field(default_factory=dict)       # additional tables written next to the ranking (pairwise_priority: DataFrame)


def _kendall(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import kendalltau

    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(kendalltau(a, b).statistic)


def rank_candidates(cand: pd.DataFrame, pred: pd.DataFrame, cfg: Mapping[str, Any], campaign: Mapping[str, Any], *, mode: ModeInfo,
                    allowed_stages: Sequence[str] = S.ALLOWED_RUN_STAGES_DEFAULT, test_mode: bool = False, base_signature: str = "",
                    n_draws: int | None = None, geometry_criteria: Mapping[str, Any] | None = None,
                    acceptance: FormatAcceptance | None = None, predictor_criteria: PredictorCriteria | None = None,
                    depth_spec: "ED.DepthSpec | None" = None, pairwise_external: "PI.ExternalSeqs | None" = None,
                    pairwise_local: "PL.LocalStore | None" = None) -> RankResult:
    """``geometry_criteria``: the ``criteria`` block of the geometry config (thresholds of the terminal-robustness evidence; None = unavailable, the
    evidence is then not_evaluated for every candidate). ``acceptance``: the parsed user switch (None = read from ``cfg``; absent block = off).
    ``predictor_criteria``: predictor-specific criteria of the second-predictor strata (None = the shared geometry criteria for every predictor).
    ``depth_spec``: the required prediction rows of the evidence-depth definition (``load_depth_spec``); None is only allowed while
    ``selection.require_evidence_depth`` is ``any`` (the depth columns are then null). ``pairwise_external``: sequences already committed by teammates
    (``load_pairwise_external``; required when ``selection.pairwise_identity.external_sequences_file`` is set): every selected list must also be compatible with them.
    ``pairwise_local``: the pair store of the local-alignment view (``load_pairwise_local``; required for the MMseqs2 backend; the Biopython fallback creates its own)."""
    validate_config(cfg)
    require_depth = str(cfg["selection"]["require_evidence_depth"])
    if require_depth != "any" and depth_spec is None:
        raise ConfigError(f"selection.require_evidence_depth is {require_depth!r}: the required-row list of the evidence-depth definition must be supplied (load_depth_spec)")
    colmap = cfg["columns"]
    acceptance = acceptance if acceptance is not None else parse_format_acceptance(cfg)
    tcfg = terminal_cfg(cfg)
    term_active, _dropped, term_blocking = resolve_terminal_criteria(tcfg, geometry_criteria)
    cap_info = S.submission_cap(campaign)
    camp = campaign["campaign"] if "campaign" in campaign else campaign
    cap = int(cap_info["cap"])
    max_per = int(camp.get("max_candidates_per_backbone_cluster", 2))
    reserve_target = int(camp.get("reserve_target", 10))
    notes: list[str] = []
    cand = cand.copy().reset_index(drop=True)
    n = len(cand)
    if n == 0:
        rep0 = {"rank_code_version": RANK_CODE_VERSION, "mode": mode.mode, "mode_requested": mode.requested, "mode_label": mode.label,
                "mode_reasons": mode.reasons, "calibrated_thresholds": mode.thresholds, "calibration_evidence": mode.evidence,
                "test_mode": bool(test_mode), "allowed_run_stages": sorted(allowed_stages), "ledger_base_signature": base_signature,
                "cap": cap_info, "max_per_cluster": max_per, "reserve_target": reserve_target,
                "counts": {"candidates": 0, "ranked": 0, "reserve": 0, "provisional_selected": 0, "review_bundle": 0, "export_eligible": 0,
                           "gated_in": 0, "complete_axes": 0}, "notes": ["no candidates in the ledger: nothing to rank"],
                "evidence_depth": {"require": require_depth, "required_rows": depth_spec.as_report() if depth_spec is not None else None, "n_candidates": 0},
                "sensitivity": {"n_draws": 0, "note": "no candidates"},
                "terminal_robustness": {"available": False, "reason": "no candidates in the ledger", "counts": {k: 0 for k in S.VOCAB["terminal_robustness"]}},
                "format_acceptance": acceptance.as_report(0), "pairwise_identity": _pairwise_report_empty(cfg, pairwise_external)}
        empty = S.empty_frame("candidates")[["cand_id"] + [c.name for c in S.RANK_COLUMNS + S.REV_COLUMNS if not c.pattern]].copy()
        return RankResult(empty, pd.DataFrame(columns=["cand_id"] + list(S.STRATUM_KEYS_WITH_PREDICTOR)),
                          pd.DataFrame(columns=["cand_id", "lineage_id", "stage", "reason_code", "detail", "evidence_path"]), rep0,
                          {"pairwise_priority": pd.DataFrame(columns=PRIORITY_COLUMNS)})

    # ---------------- predictions -> replicate criteria -> strata
    rep, rep_info = replicate_table(pred, cfg, mode)
    if not rep.empty and not term_blocking:             # terminal-scenario criteria re-derived from the raw columns (docs/format_gate_spec.md 1.2-1.3)
        seq_len = dict(zip(cand["cand_id"], cand["sequence"].map(len)))
        rep = pd.concat([rep, pd.DataFrame(terminal_replicate_arrays(rep, seq_len, cfg, term_active, predictor_criteria), index=rep.index)], axis=1)
    metrics, bools = metric_columns(rep) if not rep.empty else ([], [])
    crit_cols = [c for c in rep.columns if c.startswith("crit_")] if not rep.empty else []
    strata = aggregate_strata(rep, metric_cols=metrics, bool_cols=bools, crit_cols=crit_cols, class_col=colmap.get("contact_class")) \
        if not rep.empty else pd.DataFrame(columns=["cand_id"] + list(S.STRATUM_KEYS_WITH_PREDICTOR))
    pr = cfg["principal"]
    tier_rows: dict[str, pd.DataFrame] = {}
    tier_info: dict[str, Any] = {}
    for tier, modes in (("independent", pr["independent_template_modes"]), ("assisted_only", pr["assisted_template_modes"])):
        tier_rows[tier], tier_info[tier] = choose_principal(strata, pr, modes)
    indep_ids = set(tier_rows["independent"]["cand_id"]) if not tier_rows["independent"].empty else set()
    assist_ids = set(tier_rows["assisted_only"]["cand_id"]) if not tier_rows["assisted_only"].empty else set()
    tier = pd.Series(["independent" if c in indep_ids else "assisted_only" if c in assist_ids else "none" for c in cand["cand_id"]])
    chosen = pd.concat([tier_rows["independent"], tier_rows["assisted_only"][~tier_rows["assisted_only"]["cand_id"].isin(indep_ids)]],
                       ignore_index=True) if len(strata) else pd.DataFrame(columns=strata.columns)
    chosen_by = chosen.set_index("cand_id") if not chosen.empty else pd.DataFrame(index=pd.Index([], name="cand_id"))
    if not strata.empty:
        prin_keys = {(r["cand_id"], stratum_key(r)) for _, r in chosen.iterrows()}
        strata["is_principal"] = [(r["cand_id"], stratum_key(r)) in prin_keys for _, r in strata.iterrows()]
    else:
        strata["is_principal"] = pd.Series(dtype=bool)

    # ---------------- terminal-scenario robustness evidence (informational) and gate 1 (eligibility; the only consumer of the evidence is the user switch)
    term_frame, term_ev, term_report = terminal_robustness_table(cand, strata, chosen_by, tier, cfg, geometry_criteria=geometry_criteria,
                                                                 predictor_criteria=predictor_criteria)
    el = eligibility_table(cand, cfg, test_mode=test_mode, allowed_stages=allowed_stages, terminal_evidence=term_ev, acceptance=acceptance)

    def pv(col: str) -> pd.Series:
        return cand["cand_id"].map(chosen_by[col]) if col in chosen_by.columns else pd.Series(np.nan, index=cand.index)

    # ---------------- gates 2 and 3 on the principal stratum
    g2cfg, g3cfg = cfg["gates"]["gate2"], cfg["gates"]["gate3"]
    m2, m3 = int(g2cfg.get("min_passing_replicates", 1)), int(g3cfg.get("min_passing_replicates", 1))
    n_pred = pv("n_predictions")
    p2, e2 = pv("crit_G2__n_pass"), pv("crit_G2__n_eval")
    pj, ej = pv("crit_JOINT__n_pass"), pv("crit_JOINT__n_eval")

    def decide(npass: pd.Series, neval: pd.Series, m: int) -> list[Any]:
        out = []
        for a, b in zip(npass, neval):
            if _isna(a) or _isna(b):
                out.append(None)
            elif a >= m:
                out.append(True)
            elif b >= m:
                out.append(False)
            else:
                out.append(None)
        return out

    gate2 = decide(p2, e2, m2)
    gate3 = decide(pj, ej, m3)
    gate3 = [None if g2_ is False else g3_ for g2_, g3_ in zip(gate2, gate3)]   # sequential: gate 3 is not evaluated after a gate-2 failure
    g2_reasons: list[list[str]] = [[] for _ in range(n)]
    g3_reasons: list[list[str]] = [[] for _ in range(n)]
    for i in range(n):
        if gate2[i] is False:
            for c in g2cfg["criteria"]:
                npass, neval = chosen_by.at[cand.at[i, "cand_id"], f"crit_{c['id']}__n_pass"], chosen_by.at[cand.at[i, "cand_id"], f"crit_{c['id']}__n_eval"]
                if neval > 0 and npass == 0:
                    g2_reasons[i].append(c["id"])
            if not g2_reasons[i]:
                g2_reasons[i].append("G2_NO_JOINT_PASS_REPLICATE")
        if gate3[i] is False:
            for c in g3cfg["criteria"]:
                npass, neval = chosen_by.at[cand.at[i, "cand_id"], f"crit_{c['id']}__n_pass"], chosen_by.at[cand.at[i, "cand_id"], f"crit_{c['id']}__n_eval"]
                if neval > 0 and npass == 0:
                    g3_reasons[i].append(c["id"])
            for tname, (_role, op, level) in ((t_, CALIBRATED_SPECS[t_]) for t_ in mode.thresholds):
                if level != "replicate":
                    continue
                npass, neval = chosen_by.at[cand.at[i, "cand_id"], f"crit_THR_{tname}__n_pass"], chosen_by.at[cand.at[i, "cand_id"], f"crit_THR_{tname}__n_eval"]
                if neval > 0 and npass == 0:
                    g3_reasons[i].append(f"BELOW_{tname.upper()}" if op == ">=" else f"ABOVE_{tname.upper()}")
            if not g3_reasons[i]:
                g3_reasons[i].append("G3_NO_JOINT_PASS_REPLICATE")
    # binding evidence presence + calibrated stratum-level thresholds (gate 3)
    iptm_col = colmap.get("iptm")
    binding_missing = [False] * n
    if g3cfg.get("require_binding_metric_present", True) or mode.mode == "calibrated":
        key = f"{iptm_col}__median"
        have = pv(key) if key in chosen_by.columns else pd.Series(np.nan, index=cand.index)
        for i in range(n):
            if gate3[i] is True and _isna(have.iloc[i]):
                gate3[i] = None
                binding_missing[i] = True
                g3_reasons[i].append("BINDING_METRIC_MISSING")
    if mode.mode == "calibrated":
        for name, val in mode.thresholds.items():
            role, op, level = CALIBRATED_SPECS[name]
            if level != "stratum":
                continue
            col = f"{colmap.get(role)}__median"
            vals = pv(col) if col in chosen_by.columns else pd.Series(np.nan, index=cand.index)
            for i in range(n):
                if gate3[i] is True:
                    v = vals.iloc[i]
                    if _isna(v):
                        gate3[i] = None
                        g3_reasons[i].append(f"{name.upper()}_METRIC_MISSING")
                    elif (v < val) if op == ">=" else (v > val):
                        gate3[i] = False
                        g3_reasons[i].append(f"BELOW_{name.upper()}" if op == ">=" else f"ABOVE_{name.upper()}")

    # ---------------- eligibility-independent evaluation requirements
    ex = cfg["export"]
    required_evals = list(ex["required_evaluations"])
    min_rep = int(ex["min_principal_replicates"])
    n_eval_geom = ej
    lim = _s(cand, "rev_ann_independent_eval_limitation")
    lim2 = _s(cand, "rev_ann_second_predictor_limitation")
    mech_col = colmap.get("mechanism_record_path")
    mech_by_cand: dict[str, Any] = {}
    if mech_col and not rep.empty and mech_col in rep.columns and not chosen.empty:
        keys = ["cand_id"] + list(S.STRATUM_KEYS_WITH_PREDICTOR)
        prin_rep = rep.merge(chosen[keys].drop_duplicates(), on=keys, how="inner")
        prin_rep = prin_rep[prin_rep[mech_col].notna()].sort_values("prediction_id", kind="stable").drop_duplicates("cand_id")
        mech_by_cand = dict(zip(prin_rep["cand_id"], prin_rep[mech_col]))
    cand_mech = _s(cand, mech_col) if mech_col in cand.columns else pd.Series([None] * n, index=cand.index)
    mech = pd.Series([mech_by_cand.get(c, m) for c, m in zip(cand["cand_id"], cand_mech)], index=cand.index)
    # principal-state/scenario predictor diversity (second predictor family)
    npreds_principal = pd.Series(0, index=cand.index)
    if not strata.empty:
        sub = strata[(strata["receptor_state"] == pr["receptor_state"]) & (strata["terminal_scenario"] == pr["terminal_scenario"])]
        cnt = sub.groupby("cand_id")["predictor"].nunique()
        npreds_principal = cand["cand_id"].map(cnt).fillna(0).astype(int)
    ev = pd.DataFrame(index=cand.index)
    ev["rev_eval_geometry_principal"] = [bool((not _isna(a)) and a >= min_rep and t == "independent") for a, t in zip(n_eval_geom, tier)]
    ev["rev_eval_independent_prediction"] = [bool(t == "independent" or (not _isna(l) and str(l).strip())) for t, l in zip(tier, lim)]
    ev["rev_eval_second_predictor"] = [bool(k >= 2 or (not _isna(l) and str(l).strip())) for k, l in zip(npreds_principal, lim2)]
    ev["rev_eval_novelty_complete"] = [not any(c in ("NOVELTY_INCOMPLETE", "NOVELTY_MISSING", "ORIGIN_NOT_DOCUMENTED", "ORIGIN_REVIEW_REQUIRED",
                                                     "ORIGIN_LIGAND_FREE_INPUT_UNDECLARED")
                                               for c in codes) for codes in el["_rev"]]
    ev["rev_eval_format_decision"] = [bool(s_ in ex["terminal_statuses_allowed_for_cleared"] or f_ == FLAG_ACCEPTED)
                                      for s_, f_ in zip(el["rev_terminal_status"], el["rev_terminal_format_flag"])] if n else []
    ev["rev_eval_developability"] = [bool(_isna(e_) and not _isna(l_)) for e_, l_ in zip(_s(cand, "dev_scan_error"), _s(cand, "dev_penalty_load"))] if n else []
    ev["rev_eval_mechanism_record"] = [bool(not _isna(m_) and str(m_)) for m_ in mech]
    # geometry evaluations on a candidate whose limitation is documented but evidence is assisted-only: replicates still required
    if n and "geometry_principal" in required_evals:
        assisted_ok = [bool((not _isna(a)) and a >= min_rep) for a in n_eval_geom]
        ev["rev_eval_geometry_principal"] = [bool(a_ and (t == "independent" or (t == "assisted_only" and not _isna(l) and str(l).strip())))
                                              for a_, t, l in zip(assisted_ok, tier, lim)]
    need = [f"rev_eval_{e}" for e in required_evals] + (["rev_eval_second_predictor"] if ex.get("second_predictor_required") else [])
    ev["rev_evaluations_complete"] = ev[need].all(axis=1) if n and need else pd.Series(True, index=cand.index)
    missing_evals = [[c[len("rev_eval_"):] for c in need if not ev.at[i, c]] for i in range(n)] if n else []

    # ---------------- axes for gated-in candidates (per tier pool)
    gated = np.array([bool(el.at[i, "rank_gate1_pass"]) and gate2[i] is True and gate3[i] is True for i in range(n)]) if n else np.zeros(0, bool)
    out = pd.DataFrame({"cand_id": cand["cand_id"]})
    axis_cols = {a: np.full(n, np.nan) for a in AXES}
    comp_cols: dict[str, np.ndarray] = {}
    pareto_front = np.zeros(n, dtype=int)
    scalar = np.full(n, np.nan)
    pool_blocks: dict[str, dict[str, AxisBlock]] = {}
    pool_idx_by_tier: dict[str, np.ndarray] = {}
    fronts_by_tier: dict[str, np.ndarray] = {}
    aw = np.array([float(cfg["axis_weights"][a]) for a in AXES])
    complete = np.zeros(n, dtype=bool)
    group = np.full(n, -1, dtype=int)            # 0: all five axes; 1: only the novelty axis is missing; -1: not rankable
    scalar_eq = np.full(n, np.nan)
    for tname in ("independent", "assisted_only"):
        idx = np.where(gated & (tier.to_numpy() == tname))[0]
        pool_idx_by_tier[tname] = idx
        if idx.size == 0:
            continue
        pool = cand.iloc[idx]
        prow = chosen[chosen["cand_id"].isin(pool["cand_id"])]
        blocks = build_axis_blocks(pool, prow, cfg, notes)
        pool_blocks[tname] = blocks
        X = np.column_stack([blocks[a].values() for a in AXES])
        for k, a in enumerate(AXES):
            axis_cols[a][idx] = X[:, k]
            for j, nm in enumerate(blocks[a].components):
                comp_cols.setdefault(f"rank_comp_{a}__{nm}", np.full(n, np.nan))[idx] = blocks[a].matrix[:, j]
        full_ok = ~np.isnan(X).any(axis=1)
        nov_k = AXES.index("novelty")
        other = [k for k in range(len(AXES)) if k != nov_k]
        part_ok = np.isnan(X[:, nov_k]) & ~np.isnan(X[:, other]).any(axis=1)
        complete[idx[full_ok]] = True
        group[idx[full_ok]] = 0
        group[idx[part_ok]] = 1
        if full_ok.any():
            pareto_front[idx[full_ok]] = nds_fronts(X[full_ok])
            scalar_eq[idx[full_ok]] = X[full_ok].mean(axis=1)
            fronts_by_tier[tname] = idx[full_ok]
        if part_ok.any():   # novelty not evaluable (e.g. searches incomplete): ordered on the four available axes, never exportable
            pareto_front[idx[part_ok]] = nds_fronts(X[part_ok][:, other])
            scalar_eq[idx[part_ok]] = X[part_ok][:, other].mean(axis=1)
        for a in AXES:
            if blocks[a].skipped:
                notes.append(f"[{tname}] axis {a}: skipped components {blocks[a].skipped}")

    # ---------------- ordering over (group, tier, front, scalar, cand_id): fully evaluated candidates first
    cid = cand["cand_id"].to_numpy()
    cand_order_all = sorted([i for i in range(n) if group[i] >= 0],
                            key=lambda i: (group[i], TIER_ORDER[tier.iloc[i]], pareto_front[i], -scalar_eq[i], cid[i]))
    cand_order = [i for i in cand_order_all if complete[i]]
    position = np.zeros(n, dtype=int)
    for r_, i in enumerate(cand_order_all, start=1):
        position[i] = r_

    # ---------------- cluster labels (evidence columns, else fallbacks)
    sel_cfg = cfg["selection"]
    roots, roots_multi = root_lineages(cand) if n else (pd.Series(dtype=object), pd.Series(dtype=object))
    labels: dict[str, list[Any]] = {}
    used_basis: list[str] = []
    missing_basis: list[str] = []
    for col in sel_cfg["cluster_columns"]:
        if col == "rank_cluster_lineage":
            labels[col] = [list(v) if len(v) else None for v in roots_multi] if n else []
            used_basis.append(col)
        elif col == "rank_cluster_sequence":
            continue
        elif col in cand.columns and cand[col].notna().any():
            labels[col] = [None if _isna(v) else str(v) for v in cand[col]]
            used_basis.append(col)
        else:
            missing_basis.append(col)
    seq_labels: list[Any] = [None] * n
    pool_all = [i for i in range(n) if complete[i]]
    if "rank_cluster_sequence" in sel_cfg["cluster_columns"]:
        if "clu_sequence_id" in labels:
            pass
        elif pool_all and len(pool_all) <= int(sel_cfg["sequence_cluster_max_pool"]):
            lab = sequence_clusters([cand.at[i, "sequence"] for i in pool_all], float(sel_cfg["sequence_identity_cutoff"]),
                                    int(sel_cfg["sequence_cluster_max_offset"]))
            for i, lb in zip(pool_all, lab):
                seq_labels[i] = f"SEQ{int(lb):05d}"
            labels["rank_cluster_sequence"] = seq_labels
            used_basis.append("rank_cluster_sequence")
        elif pool_all:
            notes.append(f"sequence-identity clustering skipped: pool of {len(pool_all)} exceeds sequence_cluster_max_pool")
            missing_basis.append("rank_cluster_sequence")

    # ---------------- selection
    # Evidence-depth gate (docs/evidence_depth_selection_spec.md): EXPLORATORY ranking (allocates compute; every gated-in candidate takes part) and the FINAL pool
    # (what export and readiness use) are different things. The final pool walks the SAME order restricted to candidates whose evidence depth reaches
    # selection.require_evidence_depth, with the same diversity caps counted over the pool's own members; depth never changes an axis, an order or a cap.
    depth_df = ED.compute_depth(pred, cand["cand_id"].tolist(), depth_spec) if depth_spec is not None else ED.unavailable_frame(cand["cand_id"].tolist())
    depth_vals = depth_df["rank_evidence_depth"].tolist()
    depth_ok = ED.depth_ok_mask(depth_vals, require_depth) if n else np.zeros(0, bool)
    export_eligible_pre = np.array([bool(complete[i] and el.at[i, "rev_eligibility_review"] == "computational_review_cleared"
                                         and bool(ev.at[i, "rev_evaluations_complete"]) and bool(el.at[i, "rev_stage_eligible"]))
                                    for i in range(n)]) if n else np.zeros(0, bool)
    export_eligible = export_eligible_pre & depth_ok
    # ---------------- pairwise identity among the selected lists (docs/pairwise_identity_spec.md): a project convention (the organisers' own rule is not public).
    # Greedy along the same order; the final pool and the reserve are built so that EVERY pair of ranked + reserve satisfies the limit (a reserve member may replace any
    # ranked member). When the constraint binds and a list stays short, a maximum-weight clique on a window of the best eligible candidates is solved (never smaller than greedy).
    pw = PI.parse_config(sel_cfg)
    if pw.external_sequences_file is not None and pairwise_external is None:
        raise ConfigError(f"selection.pairwise_identity.external_sequences_file is {pw.external_sequences_file!r}: the external sequences must be supplied (load_pairwise_external)")
    ext_seqs = tuple(pairwise_external.seqs) if (pairwise_external is not None and pw.external_sequences_file is not None) else ()
    local_store: "PL.LocalStore | None" = None
    if pw.local_enabled:
        local_store = pairwise_local
        if local_store is None and pw.local_view.backend == "biopython":
            local_store = PL.make_store(pw.local_view, None)
        if local_store is None:
            raise ConfigError(f"selection.pairwise_identity.local_view uses the {pw.local_view.backend} backend: its pair store must be supplied (load_pairwise_local); the constraint fails closed")
        if local_store.cfg != pw.local_view:
            raise ConfigError("the pair store of the local-alignment view was built for another local_view configuration than the one in selection.pairwise_identity")
    pi = PI.PairIdentity(cand["sequence"].tolist(), pw.measure, external=ext_seqs, local=local_store, union_eq=pw.equal_is_incompatible)
    opt_cfg = pw.optimise
    order_pos = {i: r_ for r_, i in enumerate(cand_order)}
    cid = cand["cand_id"].to_numpy()

    def rule(lst: str) -> "PI.PairRule | None":
        return PI.PairRule(pi, float(pw.max)) if pw.applies(lst) else None

    def memberships(i: int) -> list[tuple[str, str]]:
        return [(col, v_) for col, lab in labels.items() for v_ in cluster_members(lab, i)]

    def member_counts(chosen: Sequence[int]) -> dict[tuple[str, str], int]:
        cnt: dict[tuple[str, str], int] = {}
        for i in chosen:
            for key in memberships(i):                      # same membership rule as the selection itself (multi-lineage candidates count in each)
                cnt[key] = cnt.get(key, 0) + 1
        return cnt

    pair_log: dict[str, dict[str, Any]] = {}

    def pair_list(name: str, list_cap: int, *, eligible: np.ndarray | None = None, counts: dict[tuple[str, str], int] | None = None,
                  exclude: set[int] | None = None, pair_base: Sequence[int] = (), optimise: bool = False, tag: str | None = None) -> tuple[list[int], dict[int, str]]:
        """Greedy walk (cluster caps + pair rule), then -- when the pair rule skipped candidates and the list is short -- the clique optimisation."""
        r_ = rule(name)
        chosen, blocked_, pblocked = select_walk(cand_order, labels, list_cap, max_per, eligible=eligible, counts=counts, exclude=exclude, pair=r_, pair_base=pair_base)
        info: dict[str, Any] = {"rule_applies": r_ is not None, "n_greedy": len(chosen), "n_skipped_in_greedy_walk": len(pblocked), "optimisation": None}
        if optimise and r_ is not None and opt_cfg["enabled"] and pblocked and len(chosen) < list_cap:
            base = dict(counts or {})
            win: list[int] = []
            r_.begin_walk([i for i in cand_order if not (exclude and i in exclude) and (eligible is None or eligible[i])])
            for i in cand_order:
                if (exclude and i in exclude) or (eligible is not None and not eligible[i]):
                    continue
                if any(base.get(k_, 0) >= max_per for k_ in memberships(i)) or r_.conflicts(i, pair_base):
                    continue
                win.append(i)
                if len(win) >= int(opt_cfg["window"]):
                    break
            res_ = PS.optimise_selection(win, pi.matrix(win), r_.threshold, cap=list_cap, max_per=max_per, memberships=memberships, base_counts=base, greedy=chosen,
                                         order_pos=order_pos, time_limit_s=float(opt_cfg["time_limit_s"]), polish=bool(opt_cfg.get("polish", False)))
            info["optimisation"] = {"status": res_.status, **res_.info}
            if res_.selected != chosen:
                chosen = res_.selected
                # the cluster-cap records of the greedy walk describe a list that no longer exists: restate them for the list that was chosen
                blocked_ = restate_cap_blocks(cand_order, memberships, chosen, base, max_per, list_cap, eligible=eligible, exclude=exclude)
        pair_log[tag or name] = info
        return chosen, blocked_

    def build_lists() -> dict[str, Any]:
        pair_log.clear()
        out_: dict[str, Any] = {}
        out_["expl_sel"], out_["expl_blocked"] = pair_list("exploratory", cap, tag="exploratory")             # exploratory: every gated-in candidate, no depth gate
        if require_depth == "any" and not (pw.applies("provisional") or pw.applies("exploratory")):
            out_["prov_sel"], out_["prov_blocked"] = out_["expl_sel"], out_["expl_blocked"]
            pair_log["provisional"] = dict(pair_log["exploratory"])
        else:                                       # provisional: would be selected if every other unresolved issue were resolved
            out_["prov_sel"], out_["prov_blocked"] = pair_list("provisional", cap, eligible=None if require_depth == "any" else depth_ok, optimise=True)
        out_["sel"], out_["blocked"] = pair_list("final", cap, eligible=export_eligible, optimise=True)
        out_["res_sel"], out_["res_blocked"] = pair_list("reserve", reserve_target, eligible=export_eligible, counts=member_counts(out_["sel"]), exclude=set(out_["sel"]),
                                                          pair_base=out_["sel"], optimise=True)
        out_["expl_res"], _ = pair_list("exploratory", reserve_target, counts=member_counts(out_["expl_sel"]), exclude=set(out_["expl_sel"]), pair_base=out_["expl_sel"],
                                         tag="exploratory_reserve")
        return out_

    def group_conflicts(members: Sequence[int], lst: str) -> bool:
        """Does the strict rule flag a pair inside ``members`` or between a member and a teammate sequence (cached values; the lists are small)?"""
        r_ = rule(lst)
        if r_ is None or not len(members):
            return False
        mem = [int(m) for m in members]
        return any(r_.conflicts(m, [o for o in mem if o != m]) for m in mem)

    # The local-alignment search (MMseqs2) reports slightly MORE hits for a smaller database, so a pair that the large searches of the walk missed can be flagged when exactly the
    # selected list is searched -- which is what the export does. Every list is therefore verified in a run of exactly its members (+ teammates' sequences); a new conflict is
    # merged into the store (a flagged pair stays flagged) and the lists are rebuilt, until a round finds none. The Biopython fallback needs no verification.
    verify_log: list[dict[str, Any]] = []
    lists_: dict[str, Any] = {}
    for round_ in range(1, MAX_VERIFY_ROUNDS + 1):
        lists_ = build_lists()
        if local_store is None or not local_store.batched:
            break
        groups = (("final_and_reserve", list(lists_["sel"]) + list(lists_["res_sel"]), "reserve" if pw.applies("reserve") else "final"),
                  ("provisional", list(lists_["prov_sel"]), "provisional"),
                  ("exploratory_and_reserve", list(lists_["expl_sel"]) + list(lists_["expl_res"]), "exploratory"))
        found = 0
        for gname, members_, enforce_ in groups:
            if not pw.applies(enforce_) or (len(members_) < 2 and not pi.n_external):
                continue
            n_up = pi.verify_group(members_)
            bad = group_conflicts(members_, enforce_)
            verify_log.append({"round": round_, "group": gname, "n_members": len(members_), "pairs_new_or_higher": int(n_up), "conflict": bool(bad)})
            found += int(bad)
        if not found:
            break
    else:
        raise ConfigError(f"the local-alignment verification of the selected lists did not settle within {MAX_VERIFY_ROUNDS} rounds ({verify_log[-3:]}); nothing was written")
    expl_sel, expl_blocked = lists_["expl_sel"], lists_["expl_blocked"]
    prov_sel, prov_blocked = lists_["prov_sel"], lists_["prov_blocked"]
    sel, blocked = lists_["sel"], lists_["blocked"]
    res_sel, res_blocked = lists_["res_sel"], lists_["res_blocked"]
    expl_res = lists_["expl_res"]
    # ---------------- sensitivity analysis (of the provisional selection: the depth-gated one when the gate is on)
    sens = _sensitivity(cfg, pool_blocks, pool_idx_by_tier, fronts_by_tier, n, tier, cid, labels, cap, max_per, scalar_eq, cand_order,
                        prov_sel, n_draws, eligible=None if require_depth == "any" else depth_ok, pair_rule=rule("provisional"))
    sel_freq = sens.pop("_frequency")

    # ---------------- pairwise annotations: why a candidate is not in a list, how similar the list members are, and the pool the lists draw from
    def pair_blocks(members: Sequence[int], r_: "PI.PairRule | None", eligible: np.ndarray | None, full_size: int) -> dict[int, list[tuple[int, float, str]]]:
        """Candidates eligible for a list, not in it, within reach of its greedy walk (all of them while the list is short) that conflict with a member or with an
        external sequence: {index: up to three (member reference, identity, view), largest identity first}."""
        if r_ is None:
            return {}
        mem = [int(m) for m in members]
        mem_set = set(mem)
        stop = max((order_pos[m] for m in mem), default=-1) if len(mem) >= full_size else len(cand_order) - 1
        r_.begin_walk([i for i in cand_order[:stop + 1] if i not in mem_set and (eligible is None or eligible[i])])
        out_: dict[int, list[tuple[int, float, str]]] = {}
        for i in cand_order[:stop + 1]:
            if i in mem_set or (eligible is not None and not eligible[i]):
                continue
            conf = r_.conflicts(i, mem)
            if conf:
                out_[i] = conf[:3]
        return out_

    depth_gate_mask = None if require_depth == "any" else depth_ok
    fin_blocks = pair_blocks(list(sel) + list(res_sel), rule("final") or rule("reserve"), export_eligible, cap + reserve_target)
    prov_blocks = pair_blocks(prov_sel, rule("provisional"), depth_gate_mask, cap)
    expl_blocks = pair_blocks(list(expl_sel) + list(expl_res), rule("exploratory"), None, cap + reserve_target)
    pair_blocked_json: list[str | None] = [None] * n
    for lname_, blocks_ in (("final", fin_blocks), ("provisional", prov_blocks), ("exploratory", expl_blocks)):
        for i, conf in blocks_.items():
            if pair_blocked_json[i] is None:
                pair_blocked_json[i] = PI.json_blockers([(pi.label(ref, cid), v_, vw_) for ref, v_, vw_ in conf], lname_)
    max_pair = np.full(n, np.nan)
    for grp_ in (list(sel) + list(res_sel), list(prov_sel), list(expl_sel) + list(expl_res)):      # the list a candidate belongs to, final lists first
        for i, v_ in pi.max_to_others(grp_).items():
            if np.isnan(max_pair[i]):
                max_pair[i] = v_
    thr_ = pw.max
    list_members = {"provisional": list(prov_sel), "final": list(sel), "reserve": list(res_sel), "final_and_reserve": list(sel) + list(res_sel),
                    "exploratory": list(expl_sel), "exploratory_reserve": list(expl_res), "exploratory_and_reserve": list(expl_sel) + list(expl_res)}
    list_enforced = {"provisional": "provisional", "final": "final", "reserve": "reserve", "final_and_reserve": "reserve", "exploratory": "exploratory",
                     "exploratory_reserve": "exploratory", "exploratory_and_reserve": "exploratory"}

    def list_stats(m_: Sequence[int]) -> dict[str, Any]:
        u_, l_ = pi.pair_values(m_, "union"), pi.pair_values(m_, "local")
        return PI.summarize_pairs(np.maximum(u_, l_), len(m_), thr_, union=u_, local=l_ if pi.local is not None else None, union_eq=pw.equal_is_incompatible)

    pair_stats = {nm_: list_stats(m_) | {"enforced": pw.applies(list_enforced[nm_])} for nm_, m_ in list_members.items()}
    # the pool the final lists would draw from if only the (unresolved) terminal-format question were settled: gates passed, complete axes, evidence depth reached,
    # novelty cleared, allowed stage, every required evaluation except the format decision. With a resolved format it equals the export-eligible set.
    need_nf = [c_ for c_ in need if c_ != "rev_eval_format_decision"]
    eval_nf = ev[need_nf].all(axis=1).to_numpy(dtype=bool) if (n and need_nf) else np.ones(n, dtype=bool)
    fmt_only = np.array([(not el.at[i, "_rej"]) and all(str(c_).startswith("FORMAT") for c_ in el.at[i, "_rev"]) for i in range(n)], dtype=bool)
    stage_ok = el["rev_stage_eligible"].to_numpy(dtype=bool)
    pool_mask = complete & depth_ok & fmt_only & stage_ok & eval_nf
    pool_idx = [i for i in cand_order if pool_mask[i]]
    pool_win = pool_idx[:int(opt_cfg["window"])]
    pool_M = pi.matrix(pool_win)
    sens_rows = PS.pool_analysis(pool_M, PI.SENS_THRESHOLDS, cap, reserve_target, pw.max, exact_time_limit_s=float(opt_cfg["sensitivity_time_limit_s"]),
                                 M_union=pi.matrix(pool_win, "union_decision") if pi.local is not None else None) if pool_win else []

    # ---------------- assemble ranking table
    selected = np.zeros(n, bool)
    reserve = np.zeros(n, bool)
    prov = np.zeros(n, bool)
    expl = np.zeros(n, bool)
    expl_r = np.zeros(n, bool)
    selected[sel] = True
    reserve[res_sel] = True
    prov[prov_sel] = True
    expl[expl_sel] = True
    expl_r[expl_res] = True
    status, blockers, blocked_by, export_class = [], [], [], []
    for i in range(n):
        bl: list[str] = []
        e = el.iloc[i]
        reasons_el = json.loads(e["rev_eligibility_reasons"]) if n else []
        if e["rev_eligibility_review"] == "rejected":
            st = "rejected_gate1"
        elif gate2[i] is False:
            st = "rejected_gate2"
        elif gate2[i] is None or gate3[i] is None:
            st = "insufficient_evidence"
        elif gate3[i] is False:
            st = "failed_gate3"
        elif group[i] < 0:
            st = "insufficient_evidence"
        elif selected[i]:
            st = "selected"
        elif reserve[i]:
            st = "reserve"
        elif i in blocked or i in res_blocked or i in fin_blocks:
            st = "not_selected_diversity"
        elif export_eligible[i]:
            st = "not_selected_cap"
        else:
            st = "gated_in"
        if st in ("insufficient_evidence", "gated_in", "not_selected_cap", "not_selected_diversity", "failed_gate3", "rejected_gate2"):
            bl += reasons_el if e["rev_eligibility_review"] != "rejected" else []
        if gate2[i] is True and gate3[i] is True and not complete[i]:
            for a in AXES:
                if np.isnan(axis_cols[a][i]):
                    bl.append(f"AXIS_MISSING:{a}")
        if st == "insufficient_evidence" and (gate2[i] is None or gate3[i] is None):
            bl.append("NO_EVALUABLE_PRINCIPAL_REPLICATES" if tier.iloc[i] == "none" else "PRINCIPAL_STRATUM_NOT_EVALUABLE")
            bl += [c for c in g3_reasons[i] if c.endswith("_METRIC_MISSING")]
        if group[i] >= 0 and not (selected[i] or reserve[i]):
            if not bool(el.at[i, "rev_stage_eligible"]):
                bl.append("STAGE_NOT_ALLOWED")
            bl += [f"EVAL_MISSING:{m}" for m in missing_evals[i]]
            if not depth_ok[i]:
                bl.append(f"EVIDENCE_DEPTH_INCOMPLETE:{depth_vals[i]}")      # exploratory only: kept in the review bundle, cannot enter the final pool
            if tier.iloc[i] != "independent":
                bl.append("EVIDENCE_TIER_NOT_INDEPENDENT")
            pb_ = fin_blocks.get(i) or prov_blocks.get(i)
            if pb_:
                bl.append(f"PAIRWISE_IDENTITY:{pi.label(pb_[0][0], cid)}")      # too similar to a member of the final / provisional list (or to a teammate's sequence)
            if i in blocked:
                bl.append(f"DIVERSITY_CAP:{blocked[i]}")
            elif i in res_blocked:
                bl.append(f"DIVERSITY_CAP:{res_blocked[i]}")
            elif export_eligible[i] and i not in fin_blocks and not (selected[i] or reserve[i]):
                bl.append("SUBMISSION_CAP_REACHED")
        status.append(st)
        blockers.append(sorted(set(bl)))
        blocked_by.append(blocked.get(i) or res_blocked.get(i) or prov_blocked.get(i) or expl_blocked.get(i))
        # the review bundle holds unresolved-but-legitimate candidates; outputs of runs in a stage that is not allowed (smoke/pilot unless
        # explicitly allowed, unknown stage, controls) are never presented there either: they stay in the ledger with STAGE_NOT_ALLOWED
        export_class.append("ranked" if selected[i] else "reserve" if reserve[i] else
                            "review_bundle" if (group[i] >= 0 and st in ("gated_in", "not_selected_cap", "not_selected_diversity")
                                                and bool(el.at[i, "rev_stage_eligible"])) else None)

    out["rank_mode"] = mode.mode
    out["rank_status"] = status
    out["rank_gate1_pass"] = el["rank_gate1_pass"].to_numpy() if n else []
    out["rank_gate2_pass"] = pd.array(gate2, dtype="boolean") if n else pd.array([], dtype="boolean")
    out["rank_gate3_pass"] = pd.array(gate3, dtype="boolean") if n else pd.array([], dtype="boolean")
    out["rank_gate_fail_reasons"] = [json.dumps(sorted(set(a + b))) if (a or b) else json.dumps([]) for a, b in zip(g2_reasons, g3_reasons)]
    out["rank_evidence_tier"] = tier.to_numpy()
    pstr = []
    for c in cand["cand_id"]:
        if c in chosen_by.index:
            rr = chosen_by.loc[c]
            pstr.append("|".join(str(rr[k]) for k in ("receptor_state", "receptor_construct", "terminal_scenario", "template_mode", "predictor")))
        else:
            pstr.append(None)
    out["rank_principal_stratum"] = pstr
    out["rank_n_principal_replicates"] = pd.array([None if _isna(v) else int(v) for v in n_pred], dtype="Int64")
    out["rank_principal_joint_pass_rate"] = pv("crit_JOINT__pass_rate").to_numpy(dtype="float64")
    out["pred_n_predictors_principal"] = pd.array(npreds_principal.to_numpy(), dtype="Int64")
    for a in AXES:
        out[f"rank_axis_{a}"] = axis_cols[a]
    for k_, v_ in sorted(comp_cols.items()):
        out[k_] = v_
    out["rank_pareto_front"] = pd.array([int(f) if f > 0 else None for f in pareto_front], dtype="Int64")
    out["rank_scalar_equal_weights"] = scalar_eq
    out["rank_position"] = pd.array([int(p) if p > 0 else None for p in position], dtype="Int64")
    out["rank_selected"] = selected
    out["rank_reserve"] = reserve
    out["rank_selected_provisional"] = prov
    out["rank_selection_frequency"] = sel_freq if len(sel_freq) == n else np.full(n, np.nan)
    out["rank_diversity_blocked_by"] = blocked_by
    out["rank_cluster_lineage"] = [None if _isna(v) else str(v) for v in roots] if n else []
    out["rank_cluster_sequence"] = seq_labels
    out["rank_ledger_base_signature"] = base_signature or None
    for c in ("rev_eligibility_review", "rev_eligibility_reasons", "rev_stage_eligible", "rev_terminal_status", "rev_novelty_resolved"):
        out[c] = el[c].to_numpy() if n else []
    for c in ev.columns:
        out[c] = ev[c].to_numpy() if n else []
    out["rev_blockers"] = [json.dumps(b) for b in blockers]
    out["rev_export_class"] = export_class
    # principal-stratum summaries under the metric's own prefix
    if not chosen_by.empty:
        for c in chosen_by.columns:
            m_ = re.match(r"^((?:geom|pred)_[A-Za-z0-9_]+)__(median)$", c)    # medians only in the wide table; min/max stay in strata.parquet
            if m_:
                base, agg = m_.groups()
                pre, rest = base.split("_", 1)
                out[f"{pre}_principal_{rest}_{agg}"] = cand["cand_id"].map(chosen_by[c]).to_numpy(dtype="float64")
    if mech_col:
        out[mech_col] = [None if _isna(m) else str(m) for m in mech]
    # sensitivity (non-principal strata, never pooled)
    out["rank_sensitivity_strata"] = _sensitivity_strata_json(strata, cand["cand_id"].tolist(), cfg)
    # terminal-scenario evidence and the visible format flag: appended after every pre-existing column (informational; the flag/class change nothing else)
    for c in term_frame.columns:
        out[c] = term_frame[c].reset_index(drop=True)
    for c in ("rev_terminal_format_flag", "rev_terminal_acceptance_id", "rev_eligibility_flags"):
        out[c] = el[c].to_numpy()
    # evidence depth and the exploratory / final-pool separation (docs/evidence_depth_selection_spec.md): appended after every pre-existing column
    extra = pd.DataFrame({"rank_selected_exploratory": expl, "rank_reserve_exploratory": expl_r,
                          **{c: (depth_df[c].to_numpy() if c in ("rank_evidence_depth", "rank_depth_gaps") else depth_df[c].array) for c in ED.DEPTH_COLUMNS},
                          "rank_pool_label": np.array(ED.pool_labels(depth_vals, group >= 0, selected, reserve, prov), dtype=object),
                          # pairwise identity (docs/pairwise_identity_spec.md): appended after every pre-existing column
                          "rank_pair_blocked_by": np.array(pair_blocked_json, dtype=object), "rank_max_pair_identity_list": max_pair}, index=out.index)
    out = pd.concat([out, extra], axis=1)                   # one concat: a column-by-column insert would fragment the frame (pandas PerformanceWarning in the autopilot log)

    rej = _rank_rejections(cand, el, gate2, gate3, g2_reasons, g3_reasons)
    depth_report = _depth_report(cand, out, depth_spec, require_depth, depth_ok, export_eligible_pre, export_eligible, cap_info, reserve_target, cfg, group)
    report = {
        "rank_code_version": RANK_CODE_VERSION, "mode": mode.mode, "mode_requested": mode.requested, "mode_label": mode.label,
        "mode_reasons": mode.reasons, "calibrated_thresholds": mode.thresholds, "calibration_evidence": mode.evidence,
        "test_mode": bool(test_mode), "allowed_run_stages": sorted(allowed_stages), "ledger_base_signature": base_signature,
        "cap": cap_info, "max_per_cluster": max_per, "reserve_target": reserve_target,
        "counts": {"candidates": n, **{s_: int(sum(1 for x in status if x == s_)) for s_ in S.VOCAB["rank_status"]},
                   "ranked": int(selected.sum()), "reserve": int(reserve.sum()), "provisional_selected": int(prov.sum()),
                   "review_bundle": int(sum(1 for x in export_class if x == "review_bundle")), "export_eligible": int(export_eligible.sum()),
                   "gated_in": int(gated.sum()), "complete_axes": int(complete.sum()), "novelty_axis_missing": int((group == 1).sum()),
                   "eligibility": {k: int((el["rev_eligibility_review"] == k).sum()) for k in S.VOCAB["eligibility_review"]} if n else {}},
        "replicates": rep_info, "tiers": tier_info, "tier_counts": {t: int((tier == t).sum()) for t in TIER_ORDER},
        "cluster_basis": {"used": used_basis, "not_available": missing_basis,
                          "note": "pose/backbone clusters come from clu_* evidence; without them only lineage (backbone proxy) and "
                                  "sequence-identity clusters constrain diversity" if missing_basis else ""},
        "sensitivity": sens, "notes": notes,
        "non_principal_policy": "inactive/unknown-state, other-scenario, other-template-mode and other-construct strata are reported in "
                                "strata.parquet and rank_sensitivity_strata; they never reject a candidate",
        "terminal_robustness": term_report,
        "format_acceptance": acceptance.as_report(int((el["rev_terminal_format_flag"] == FLAG_ACCEPTED).sum())),
        "evidence_depth": depth_report,
    }
    prio_df, prio_sum = _pairwise_priority(pw, pi, cand, out, cand_order_all, gated, pool_mask, stage_ok, depth_ok, el, pool_win, pool_M,
                                           list(sel) + list(res_sel) if (len(sel) + len(res_sel)) else list(prov_sel), opt_cfg)
    enl_map = dict(zip(prio_df["cand_id"], prio_df["enlarges_max_compatible_set"])) if len(prio_df) else {}
    out["rank_pair_enlarges_set"] = pd.array([enl_map.get(c_, pd.NA) for c_ in out["cand_id"]], dtype="boolean")      # True/False/null: see pairwise_priority.tsv
    report["pairwise_identity"] = _pairwise_report(pw, pi, pairwise_external, pair_stats, pair_log, sens_rows, pool_idx, pool_win, prio_sum, fin_blocks, prov_blocks, expl_blocks,
                                                   cap, reserve_target,
                                                   {"final": int(selected.sum()), "reserve": int(reserve.sum()), "provisional": int(prov.sum()), "exploratory": len(expl_sel), "exploratory_reserve": len(expl_res)}, verify_log)
    if not pw.enabled:
        report["notes"] = list(report["notes"]) + [PI.disabled_warning()]
    elif pw.local_view is None:
        report["notes"] = list(report["notes"]) + [PI.local_disabled_warning()]
    return RankResult(out, strata.reset_index(drop=True), rej, report, {"pairwise_priority": prio_df})


DEPTH_MEANING = ("Exploratory ranking allocates compute and lists every gated-in candidate; only candidates whose evidence depth reaches selection.require_evidence_depth "
                 "(production: complete = every required finalist prediction row present and analysed by the geometry module) can enter the final pool "
                 "(rank_selected / rank_reserve / rank_selected_provisional). A missing geometry result is never read as a failure; an infrastructure-failed row is "
                 "neither a failure nor evidence. The bar is never lowered to fill slots: a short pool is reported with its exact shortfall.")


def _depth_counts(depth: pd.Series, mask: np.ndarray) -> dict[str, int]:
    sub = depth[mask]
    out = {d: int((sub == d).sum()) for d in ED.DEPTHS}
    out["unknown"] = int(sub.isna().sum())
    return out


def _depth_report(cand: pd.DataFrame, out: pd.DataFrame, spec: "ED.DepthSpec | None", require: str, depth_ok: np.ndarray, export_eligible_pre: np.ndarray,
                  export_eligible: np.ndarray, cap_info: Mapping[str, Any], reserve_target: int, cfg: Mapping[str, Any], group: np.ndarray) -> dict[str, Any]:
    """``ranking_report.json: evidence_depth``: counts by depth, the exploratory / provisional / final selections, their exact shortfalls and composition."""
    depth = out["rank_evidence_depth"].reset_index(drop=True)
    rankable = group >= 0
    flags = {k: out[c].fillna(False).astype(bool).to_numpy() for k, c in (("final_pool", "rank_selected"), ("final_reserve", "rank_reserve"),
                                                                        ("provisional", "rank_selected_provisional"), ("exploratory", "rank_selected_exploratory"),
                                                                        ("exploratory_reserve", "rank_reserve_exploratory"))}
    is_complete = (depth == "complete").to_numpy()
    cols = ["id_family", "gen_root_lineage_id", "id_primary_lineage_id", "clu_pose_group", "clu_sequence_id", "nov_eligibility_review"]
    view = pd.concat([cand.reset_index(drop=True)[[c for c in cols if c in cand.columns]],
                      out.reset_index(drop=True)[["rank_cluster_lineage", "rev_eligibility_review", "rev_terminal_robustness", "rev_terminal_second_predictor",
                                                  "rank_evidence_depth", "rev_terminal_format_flag"]]], axis=1)
    target = int(cap_info.get("target", cap_info["cap"]))
    cap = int(cap_info["cap"])
    sel_n = {k: int(v.sum()) for k, v in flags.items()}
    expl_incomplete = int((flags["exploratory"] & ~is_complete).sum()) if spec is not None else None
    expl_res_incomplete = int((flags["exploratory_reserve"] & ~is_complete).sum()) if spec is not None else None
    blocked_only = int((export_eligible_pre & ~depth_ok).sum())
    rep = {
        "require": require, "meaning": DEPTH_MEANING, "required_rows": spec.as_report() if spec is not None else None,
        "n_candidates": int(len(cand)), "n_gated_in": int(rankable.sum()), "n_gated_in_depth_ok": int((rankable & depth_ok).sum()),
        "depth_all": _depth_counts(depth, np.ones(len(depth), dtype=bool)), "depth_gated_in": _depth_counts(depth, rankable),
        "n_export_eligible_before_depth_gate": int(export_eligible_pre.sum()), "n_export_eligible": int(export_eligible.sum()),
        "n_export_eligible_blocked_by_depth_only": blocked_only,
        "selection": sel_n | {"exploratory_by_depth": _depth_counts(depth, flags["exploratory"]),
                              "exploratory_reserve_by_depth": _depth_counts(depth, flags["exploratory_reserve"]),
                              "exploratory_incomplete": expl_incomplete, "exploratory_reserve_incomplete": expl_res_incomplete},
        "shortfall": {"final_pool": ED.shortfall(sel_n["final_pool"], sel_n["final_reserve"], cap, target, reserve_target),
                      "provisional": ED.shortfall(sel_n["provisional"], 0, cap, target, reserve_target)},
        "depth_effect": bool(spec is not None and require != "any" and ((expl_incomplete or 0) > 0 or (expl_res_incomplete or 0) > 0 or blocked_only > 0)),
        "pools": {k: ED.pool_summary(view[flags[k]]) for k in ("final_pool", "final_reserve", "provisional", "exploratory", "exploratory_reserve")},
        "pool_label_vocabulary": list(ED.POOL_LABELS),
    }
    return rep


PRIORITY_COLUMNS = ["priority_rank", "cand_id", "rank_position", "rank_status", "rank_evidence_depth", "novelty_status", "missing_for_pool", "n_compatible_reference",
                    "n_reference", "n_compatible_pool", "n_pool", "conflicts_external", "enlarges_max_compatible_set", "max_compatible_set_now"]
PRIORITY_MEANING = ("Gated-in candidates that are not yet in the pool (evidence depth not reached, novelty not yet screened, ...) and whose novelty status is cleared or "
                    "not yet screened. n_compatible_reference = members of the reference list (final + reserve when present, else the provisional list) with identity <= the "
                    "threshold; n_compatible_pool = members of the pool window (evidence-depth-reaching, novelty-cleared, otherwise eligible candidates, best first) "
                    "with identity <= the threshold; enlarges_max_compatible_set = adding the candidate would raise the size of the largest mutually compatible set of the "
                    "pool window (exact; empty = not decided or empty pool). Sorted by (enlarges first, rank_position). An aid for spending finalist evaluation on candidates "
                    "that matter for the constraint; not a statement about activity.")


def _pairwise_priority(pw: "PI.PairwiseConfig", pi: "PI.PairIdentity", cand: pd.DataFrame, out: pd.DataFrame, order_all: Sequence[int], gated: np.ndarray, pool_mask: np.ndarray,
                       stage_ok: np.ndarray, depth_ok: np.ndarray, el: pd.DataFrame, pool_win: Sequence[int], pool_M: np.ndarray, ref: Sequence[int],
                       opt_cfg: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``pairwise_priority.tsv``: see PRIORITY_MEANING. Empty (header only) when the constraint is disabled."""
    limit = int(opt_cfg["priority_max_candidates"])
    summary: dict[str, Any] = {"file": "pairwise_priority.tsv", "n_rows": 0, "n_candidates_not_listed": 0, "limit": limit, "n_pool_window": len(pool_win),
                               "n_reference": len(ref), "meaning": PRIORITY_MEANING}
    if not pw.enabled or limit <= 0 or not len(cand):
        return pd.DataFrame(columns=PRIORITY_COLUMNS), summary | {"reason": "pairwise constraint disabled" if not pw.enabled else "priority_max_candidates is 0 or no candidates"}
    nov = _s(cand, "nov_eligibility_review")
    xs: list[int] = []
    n_more = 0
    for i in order_all:
        if not gated[i] or pool_mask[i] or not stage_ok[i] or el.at[i, "_rej"]:
            continue
        nv = nov.iloc[i]
        if not _isna(nv) and nv != "computational_review_cleared":
            continue                                    # screened and not cleared: it cannot enter the pool
        if len(xs) < limit:
            xs.append(i)
        else:
            n_more += 1
    summary["n_candidates_not_listed"] = n_more
    pi.begin_walk(xs)                                   # the local-alignment search runs ahead through the list in batches
    rows, rs = PS.priority_rows(pi, float(pw.max), list(pool_win), pool_M, list(ref), xs, float(opt_cfg["priority_time_limit_s"]))
    recs = []
    for i, r_ in zip(xs, rows):
        miss = (["evidence_depth"] if not depth_ok[i] else []) + (["novelty_screen"] if _isna(nov.iloc[i]) else [])
        recs.append({"cand_id": cand.at[i, "cand_id"], "rank_position": out.at[i, "rank_position"], "rank_status": out.at[i, "rank_status"],
                     "rank_evidence_depth": out.at[i, "rank_evidence_depth"] if "rank_evidence_depth" in out.columns else None,
                     "novelty_status": "not_screened" if _isna(nov.iloc[i]) else "cleared", "missing_for_pool": "+".join(miss) if miss else "other_eligibility_or_evaluation",
                     "n_compatible_reference": r_["n_compatible_reference"], "n_reference": r_["n_reference"], "n_compatible_pool": r_["n_compatible_pool"], "n_pool": r_["n_pool"],
                     "conflicts_external": r_["conflicts_external"], "enlarges_max_compatible_set": r_["enlarges_max_compatible_set"], "max_compatible_set_now": rs["omega"]})
    df = pd.DataFrame(recs, columns=[c for c in PRIORITY_COLUMNS if c != "priority_rank"])
    if len(df):
        key = df["enlarges_max_compatible_set"].map(lambda v: 0 if v is True else (1 if v is None else 2))
        df = df.assign(_k=key).sort_values(["_k", "rank_position", "cand_id"], kind="stable").drop(columns="_k").reset_index(drop=True)
    df.insert(0, "priority_rank", np.arange(1, len(df) + 1))
    for c, dtype in (("rank_position", "Int64"), ("n_compatible_reference", "Int64"), ("n_reference", "Int64"), ("n_compatible_pool", "Int64"), ("n_pool", "Int64"),
                     ("max_compatible_set_now", "Int64"), ("enlarges_max_compatible_set", "boolean"), ("conflicts_external", "boolean")):
        df[c] = df[c].astype(dtype)
    summary |= {"n_rows": int(len(df)), "omega_pool_window": rs["omega"], "decided": rs["decided"], "undecided": rs["undecided"],
                "n_enlarges": int((df["enlarges_max_compatible_set"] == True).sum()) if len(df) else 0,   # noqa: E712
                "reference": "final_and_reserve" if (len(ref) and bool(out["rank_selected"].any() or out["rank_reserve"].any())) else "provisional"}
    return df, summary


def _pairwise_report_head(pw: "PI.PairwiseConfig", ext: "PI.ExternalSeqs | None", local: "PL.LocalStore | None" = None) -> dict[str, Any]:
    warnings = [] if pw.enabled else [PI.disabled_warning()]
    if pw.enabled and pw.local_view is None:
        warnings.append(PI.local_disabled_warning())
    return {
        "version": PI.PAIRWISE_VERSION, "enabled": pw.enabled, "threshold": pw.max, "measure": pw.measure, "measure_definition": PI.MEASURE_DEFINITIONS[pw.measure],
        "applies_to": list(pw.applies_to), "tolerance": PI.TOLERANCE, "organiser_rule_known": False, "note": PI.ORGANISER_NOTE,
        "equal_is_incompatible": bool(pw.equal_is_incompatible),
        "strictest_view": (f"a pair is incompatible when ANY view flags it: the union identity {'at or above' if pw.equal_is_incompatible else 'above'} the threshold, or (local_view) a local alignment "
                           "with identity at or above the threshold and coverage at or above min_coverage on either side"),
        "views": PI.views_description(pw), "local_view": None if pw.local_view is None else pw.local_view.as_dict() | {"tool": None if local is None else local.version},
        "local_view_enabled": bool(pw.local_enabled),
        "warnings": warnings,
        "external_sequences": {"configured": pw.external_sequences_file is not None, "file": pw.external_sequences_file,
                               "n_loaded": ext.n if ext is not None else 0, "n_rows": ext.n_rows if ext is not None else 0, "file_sha256": ext.file_sha256 if ext is not None else None,
                               "note": "teammates' sequences are used only for the comparison; they are never exported or written anywhere except as counts and hashes"},
        "optimise_config": dict(pw.optimise)}


def _pairwise_report_empty(cfg: Mapping[str, Any], ext: "PI.ExternalSeqs | None") -> dict[str, Any]:
    pw = PI.parse_config(cfg["selection"])
    return _pairwise_report_head(pw, ext) | {"lists": {}, "skipped_by_constraint": {}, "optimisation": {}, "pool_if_format_resolved": {"n_pool": 0, "n_window": 0},
                                              "sensitivity": {"rows": []}, "priority": {"n_rows": 0}, "work": {"n_pairs_evaluated": 0, "n_global_alignments": 0}}


def _pairwise_report(pw: "PI.PairwiseConfig", pi: "PI.PairIdentity", ext: "PI.ExternalSeqs | None", pair_stats: Mapping[str, Any], pair_log: Mapping[str, Any],
                     sens_rows: Sequence[Mapping[str, Any]], pool_idx: Sequence[int], pool_win: Sequence[int], prio_sum: Mapping[str, Any],
                     fin_blocks: Mapping[int, Any], prov_blocks: Mapping[int, Any], expl_blocks: Mapping[int, Any], cap: int, reserve_target: int,
                     sizes: Mapping[str, int], verify_log: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """``ranking_report.json: pairwise_identity`` (docs/pairwise_identity_spec.md section 6)."""
    skipped = {nm: {"n_skipped_in_greedy_walk": int(v["n_skipped_in_greedy_walk"]), "n_greedy": int(v["n_greedy"]), "rule_applies": bool(v["rule_applies"])} for nm, v in pair_log.items()}
    skipped["blocked_after_selection"] = {"final_and_reserve": len(fin_blocks), "provisional": len(prov_blocks), "exploratory": len(expl_blocks)}
    conf_row = next((r_ for r_ in sens_rows if r_.get("is_configured_threshold")), None)
    short: list[str] = []
    short_expl: list[str] = []
    if pw.enabled:
        why = (f" because their pairwise identity to a list member{' or a teammate sequence' if pi.n_external else ''} {'reaches or exceeds' if pw.equal_is_incompatible else 'exceeds'} {pw.max:.2f} (union identity" +
               (f") or a local alignment reaches it (coverage >= {pw.local_view.min_coverage:g})" if pw.local_view is not None else ")"))
        rows_: list[tuple[str, int, int, int]] = [("final pool", sizes["final"], cap, len(fin_blocks)), ("provisional list", sizes["provisional"], cap, len(prov_blocks))]
        if pw.applies("reserve") and sizes["final"] >= cap:         # a final pool below its cap already says it (its reserve is empty then); a full pool with a short reserve is named here
            rows_.insert(1, ("reserve", sizes["reserve"], reserve_target, len(fin_blocks)))
        for name, size, want, nb in rows_:
            if size < want and nb > 0:
                short.append(f"{name}: {size} of {want}, {nb} eligible candidate(s) left out{why}")
        if pw.applies("exploratory"):                               # compute-allocation lists (never exported): reported, no portfolio blocker
            for name, key, want in (("exploratory list", "exploratory", cap), ("exploratory reserve", "exploratory_reserve", reserve_target)):
                if key in sizes and sizes[key] < want and len(expl_blocks) > 0:
                    short_expl.append(f"{name}: {sizes[key]} of {want}, {len(expl_blocks)} candidate(s) left out{why}")
    return _pairwise_report_head(pw, ext, pi.local) | {
        "shortfall": {"constraint_binding": bool(short), "text": ("; ".join(short) + ". The constraint is not relaxed to fill slots.") if short else None,
                      "exploratory_text": ("; ".join(short_expl) + ". The constraint is not relaxed to fill slots.") if short_expl else None},
        "lists": dict(pair_stats), "skipped_by_constraint": skipped,
        "optimisation": {nm: v.get("optimisation") for nm, v in pair_log.items() if v.get("optimisation") is not None},
        "optimisation_rule": ("greedy walk along the composite order; when the pair rule skipped candidates and the list is shorter than its target, a maximum-weight clique "
                              "(networkx) of the compatibility graph on the best `window` eligible candidates is solved with weights decreasing in the composite order and "
                              "cluster caps enforced by exact branching; the larger list (then the larger composite-order weight) wins, the greedy list is the fall-back "
                              "(wall-clock limit) and the result is never smaller than the greedy list. Applied to the provisional, final and reserve lists."),
        "pool_if_format_resolved": {"definition": ("gates passed, complete axes, evidence depth reached, novelty cleared, allowed stage, every required evaluation except the "
                                                   "terminal-format decision (equals the export-eligible set when the format is resolved)"),
                                    "n_pool": len(pool_idx), "n_window": len(pool_win), "window": int(pw.optimise["window"]),
                                    "max_compatible_set_at_threshold": None if conf_row is None else conf_row["max_compatible_set"],
                                    "greedy_list_size_at_threshold": None if conf_row is None else conf_row["greedy_list_size"]},
        "sensitivity": {"pool": "pool_if_format_resolved (best `window` candidates in the composite order)", "cap": cap, "reserve_target": reserve_target,
                        "note": ("greedy_list_size = size of the greedy-by-rank compatible list under the strict pair rule alone (both views; no cluster caps, no cap on the list); "
                                 "max_compatible_set = exact largest mutually compatible set (thresholds <= 0.5, null when the time limit was hit); "
                                 "*_union_only = the same with the union identity alone (the local-alignment view off); "
                                 "a descriptive table of how many designs the current pool could supply, not a recommendation of a threshold"),
                        "rows": [dict(r_) for r_ in sens_rows]},
        "priority": dict(prio_sum),
        "local_view_verification": {"rounds": (max((v["round"] for v in verify_log), default=0) if verify_log else 0), "log": [dict(v) for v in verify_log][-12:],
                                    "rule": ("each selected list is searched again in a run of exactly its members (plus teammates' sequences) -- the run the export performs; a "
                                             "conflict found there is merged into the pair store and the lists are rebuilt until a round finds none")},
        "work": {"n_pairs_evaluated": int(pi.n_pairs_evaluated), "n_global_alignments": int(pi.n_global_calls),
                 "local_view": None if pi.local is None else pi.local.as_work()}}


def load_pairwise_local(layout: Layout, cfg: Mapping[str, Any]) -> "PL.LocalStore | None":
    """A fresh pair store for the local-alignment view of ``selection.pairwise_identity.local_view`` (None when the constraint or the view is disabled). The MMseqs2 backend
    needs the binary named by ``tools.mmseqs`` of configs/novelty.yaml: an unavailable tool is a ConfigError (exit 2), the constraint fails closed."""
    pw = PI.parse_config(cfg["selection"])
    if not pw.local_enabled:
        return None
    try:
        return PL.make_store(pw.local_view, layout.root)
    except PL.LocalViewError as e:
        raise ConfigError(str(e)) from e


def load_pairwise_external(layout: Layout, cfg: Mapping[str, Any]) -> "PI.ExternalSeqs | None":
    """The teammates' sequences named by ``selection.pairwise_identity.external_sequences_file`` (None when the key is null). A missing or invalid file is a ConfigError."""
    pw = PI.parse_config(cfg["selection"])
    try:
        return PI.load_external_sequences(layout.root, pw.external_sequences_file)
    except PI.PairwiseConfigError as e:
        raise ConfigError(str(e)) from e


def _sensitivity_strata_json(strata: pd.DataFrame, cids: Sequence[str], cfg: Mapping[str, Any]) -> list[str | None]:
    colmap = cfg["columns"]
    out: dict[str, str] = {}
    if strata.empty:
        return [None] * len(cids)
    non = strata[~strata["is_principal"].astype(bool)]
    iptm = f"{colmap.get('iptm')}__median"
    for cid, g in non.groupby("cand_id", sort=True):
        items = []
        for _, r in g.sort_values(list(S.STRATUM_KEYS_WITH_PREDICTOR)).iterrows():
            it = {k: r[k] for k in S.STRATUM_KEYS_WITH_PREDICTOR}
            it["n_predictions"] = int(r["n_predictions"])
            for c in ("crit_G2__pass_rate", "crit_JOINT__pass_rate"):
                if c in r.index and not _isna(r[c]):
                    it[c.replace("crit_", "").replace("__pass_rate", "_pass_rate")] = round(float(r[c]), 6)
            if iptm in r.index and not _isna(r[iptm]):
                it["iptm_median"] = round(float(r[iptm]), 6)
            if "contact_class_counts" in r.index and not _isna(r["contact_class_counts"]):
                it["contact_class_counts"] = json.loads(r["contact_class_counts"])
            items.append(it)
        out[cid] = json.dumps(items, sort_keys=True, separators=(",", ":"))
    return [out.get(c) for c in cids]


def _rank_rejections(cand: pd.DataFrame, el: pd.DataFrame, gate2: Sequence[Any], gate3: Sequence[Any],
                     g2r: Sequence[Sequence[str]], g3r: Sequence[Sequence[str]]) -> pd.DataFrame:
    rows = []
    for i, r in cand.reset_index(drop=True).iterrows():
        e = el.iloc[i]
        for code in e["_rej"]:
            rows.append({"cand_id": r["cand_id"], "lineage_id": r.get("id_primary_lineage_id"), "stage": "gate1_eligibility",
                         "reason_code": code, "detail": None, "evidence_path": "ledger/candidates.parquet"})
        if e["rev_eligibility_review"] != "rejected":
            if gate2[i] is False:
                for code in g2r[i]:
                    rows.append({"cand_id": r["cand_id"], "lineage_id": r.get("id_primary_lineage_id"), "stage": "gate2_geometry",
                                 "reason_code": code, "detail": "violated in every evaluable principal-stratum replicate",
                                 "evidence_path": "ledger/strata.parquet"})
            elif gate3[i] is False:
                for code in g3r[i]:
                    rows.append({"cand_id": r["cand_id"], "lineage_id": r.get("id_primary_lineage_id"), "stage": "gate3_support",
                                 "reason_code": code, "detail": None, "evidence_path": "ledger/strata.parquet"})
    cols = ["cand_id", "lineage_id", "stage", "reason_code", "detail", "evidence_path"]
    return pd.DataFrame(rows, columns=cols)


def _sensitivity(cfg: Mapping[str, Any], pool_blocks: Mapping[str, Mapping[str, AxisBlock]], pool_idx: Mapping[str, np.ndarray],
                 fronts_by_tier: Mapping[str, np.ndarray], n: int, tier: pd.Series, cid: np.ndarray, labels: Mapping[str, Sequence[Any]],
                 cap: int, max_per: int, base_scalar: np.ndarray, base_order: Sequence[int], base_sel: Sequence[int],
                 n_draws_override: int | None, eligible: np.ndarray | None = None, pair_rule: "PI.PairRule | None" = None) -> dict[str, Any]:
    """Weight-sensitivity of the convenience scalar and of the provisional selected set (axis-weight Dirichlet draws and
    multiplicative jitter of within-axis component weights). Deterministic given the configured seed. ``eligible`` (evidence-depth gate): only these candidates
    are analysed and selected, so the frequency describes the depth-gated provisional selection; None = every fully evaluated candidate (gate ``any``)."""
    sc = cfg["sensitivity"]
    n_draws = int(n_draws_override if n_draws_override is not None else sc["n_draws"])
    freq = np.zeros(n)
    res: dict[str, Any] = {"n_draws": n_draws, "seed": int(sc["seed"]), "dirichlet_concentration": float(sc["dirichlet_concentration"]),
                           "within_axis_jitter_sigma": float(sc["within_axis_jitter_sigma"])}
    pool_all = [i for i in base_order if eligible is None or eligible[i]]
    max_pool = int(sc.get("max_pool", 1000))
    analysed = set(pool_all[:max_pool])
    res["max_pool"] = max_pool
    res["n_analysed"] = len(analysed)
    res["n_not_analysed"] = max(0, len(pool_all) - max_pool)
    if n_draws <= 0 or len(analysed) < 2:
        res.update({"kendall_tau_mean": None, "kendall_tau_min": None, "selection_jaccard_mean": None, "selection_jaccard_min": None,
                    "top_k_overlap": {}, "note": "fewer than two fully evaluated gated-in candidates or zero draws: no sensitivity analysis"})
        res["_frequency"] = np.full(n, np.nan)
        return res
    if pair_rule is not None:                              # one local-alignment search over the analysed candidates (bounded by max_pool) instead of one per draw
        pair_rule.pi.ensure_group(sorted(analysed), with_external=True)
    rng = np.random.default_rng(int(sc["seed"]))
    alpha = float(sc["dirichlet_concentration"])
    sigma = float(sc["within_axis_jitter_sigma"])
    taus, jacc = [], []
    topk_ov: dict[int, list[float]] = {int(k): [] for k in sc.get("top_k", [10, 20])}
    base_sel_set = set(base_sel) & analysed
    for _ in range(n_draws):
        w = rng.dirichlet(alpha * np.ones(len(AXES)))
        X_by_idx: dict[int, np.ndarray] = {}
        front = np.zeros(n, dtype=int)
        ok_idx = []
        for tname, idx_all in fronts_by_tier.items():
            idx = np.array([g for g in idx_all if int(g) in analysed], dtype=int)
            if idx.size == 0:
                continue
            blocks = pool_blocks[tname]
            full_idx = pool_idx[tname]
            pos = {int(g): j for j, g in enumerate(full_idx)}
            cols = []
            for a in AXES:
                b = blocks[a]
                jw = b.weights * np.exp(sigma * rng.standard_normal(len(b.weights)))
                cols.append(b.values(jw))
            Xf = np.column_stack(cols)
            rows = np.array([pos[int(g)] for g in idx])
            Xd = Xf[rows]
            front_d = nds_fronts(Xd)
            front[idx] = front_d
            for r_, g in enumerate(idx):
                X_by_idx[int(g)] = Xd[r_]
            ok_idx += list(idx)
        scal = np.full(n, np.nan)
        for g, xv in X_by_idx.items():
            scal[g] = float((xv * w).sum())
        order = sorted([int(g) for g in ok_idx], key=lambda g: (TIER_ORDER[tier.iloc[g]], front[g], -scal[g], cid[g]))
        sel_d = select_walk(order, labels, cap, max_per, pair=pair_rule)[0]
        for g in sel_d:
            freq[g] += 1
        jacc.append(len(set(sel_d) & base_sel_set) / max(1, len(set(sel_d) | base_sel_set)))
        both = [g for g in ok_idx if not np.isnan(base_scalar[g])]
        taus.append(_kendall(np.array([base_scalar[g] for g in both]), np.array([scal[g] for g in both])))
        for k in topk_ov:
            kk = min(k, len(order))
            base_top = set(list(pool_all)[:max_pool][:kk])
            topk_ov[k].append(len(base_top & set(order[:kk])) / kk if kk else float("nan"))
    taus_a = np.array([t for t in taus if not np.isnan(t)])
    res.update({
        "kendall_tau_mean": float(taus_a.mean()) if taus_a.size else None, "kendall_tau_min": float(taus_a.min()) if taus_a.size else None,
        "selection_jaccard_mean": float(np.mean(jacc)), "selection_jaccard_min": float(np.min(jacc)),
        "top_k_overlap": {str(k): {"mean": float(np.nanmean(v)), "min": float(np.nanmin(v))} for k, v in topk_ov.items()},
        "note": "stability of the ordering/selection under perturbed weights; not a probability that a candidate is active"})
    in_analysis = np.zeros(n, dtype=bool)
    in_analysis[list(analysed)] = True
    res["_frequency"] = np.where(in_analysis, freq / n_draws, np.nan)      # null (not 0) for candidates the analysis did not cover
    res["note"] = res["note"] + ("; the analysis covers the best %d candidates of the baseline order" % max_pool if res["n_not_analysed"] else "")
    return res


# --------------------------------------------------------------------------------------------- orchestration (files)


STALE_RANK_PREFIXES = ("rank_", "rev_eval", "rev_elig", "rev_blockers", "rev_stage", "rev_terminal", "rev_novelty", "rev_evaluations", "rev_export")


def cand_for_ranking(cand: pd.DataFrame, guard: "L.ControlGuard | None") -> pd.DataFrame:
    """Candidate table as ranked: stale rank/review columns of an earlier ranking dropped and control-guard matches flagged (``guard`` None = no guard
    available). Shared by `run_ranking` and the export's independent recomputation so both rank exactly the same input."""
    c = cand.copy()
    drop = [x for x in c.columns if x.startswith(STALE_RANK_PREFIXES) or re.match(r"^(geom|pred)_principal_", x) or x == "pred_n_predictors_principal"]
    c = c.drop(columns=drop)
    if guard is not None:
        flags = [guard.match(cid, sq) for cid, sq in zip(c["cand_id"], c["sequence"])]
        for i, m in enumerate(flags):
            if m:
                c.at[i, "id_is_control"] = True
                c.at[i, "id_control_match"] = m
    return c


def mode_from_report(report: Mapping[str, Any]) -> ModeInfo:
    """The ModeInfo a stored ranking was computed with (mode, calibrated thresholds and evidence as recorded in ranking_report.json)."""
    return ModeInfo(str(report["mode"]), str(report.get("mode_requested") or report["mode"]), list(report.get("mode_reasons") or []),
                    {k: float(v) for k, v in (report.get("calibrated_thresholds") or {}).items()}, dict(report.get("calibration_evidence") or {}))


def recompute_ranking(tables: "L.LedgerTables", cfg: Mapping[str, Any], campaign: Mapping[str, Any], report: Mapping[str, Any], *, guard: "L.ControlGuard | None",
                      layout: Layout, now: Any = None) -> RankResult:
    """Independent in-memory re-run of `rank_candidates` on the verified ledger tables and the CURRENT configuration, with the mode, allowed stages and
    test mode recorded in the stored ranking report (no sensitivity draws; nothing is written). The export compares it with the stored ranking."""
    tcfg = terminal_cfg(cfg)
    crit, _sha, _why = load_geometry_criteria(layout, tcfg["geometry_config"])
    pcrit = load_predictor_criteria(layout, tcfg["predictor_criteria"])
    return rank_candidates(cand_for_ranking(tables.candidates, guard), tables.predictions, cfg, campaign, mode=mode_from_report(report),
                           allowed_stages=list(report.get("allowed_run_stages") or S.ALLOWED_RUN_STAGES_DEFAULT), test_mode=bool(report.get("test_mode")),
                           base_signature=str(report.get("ledger_base_signature") or ""), n_draws=0, geometry_criteria=crit,
                           acceptance=parse_format_acceptance(cfg, now=now), predictor_criteria=pcrit, depth_spec=load_depth_spec(layout, cfg),
                           pairwise_external=load_pairwise_external(layout, cfg), pairwise_local=load_pairwise_local(layout, cfg))


JSON_DIFF_COLUMNS = frozenset({"rev_eligibility_flags", "rev_terminal_holds_in", "rev_terminal_fails_in"})
RANK_DIFF_COLUMNS = ("rank_status", "rank_selected", "rank_reserve", "rank_gate1_pass", "rank_gate2_pass", "rank_gate3_pass", "rank_principal_stratum",
                     "rev_eligibility_review", "rev_eligibility_flags", "rev_evaluations_complete", "rev_eval_format_decision", "rev_export_class",
                     "rev_terminal_robustness", "rev_terminal_holds_in", "rev_terminal_fails_in", "rev_terminal_pass_mature", "rev_terminal_pass_met_extended",
                     "rev_terminal_pass_tag_adaptyv_cterm", "rev_terminal_pass_tag_adaptyv_cterm_met", "rev_terminal_format_flag", "rev_terminal_acceptance_id")
# The export prints many ranking columns (reasons, blockers, scenario counts, axes, principal-stratum medians): when it recomputes the ranking it compares
# EVERY column of the recomputed table with the stored one, except the one column that depends on the number of random sensitivity draws (the recomputation
# uses none) and the scheduling aid `rank_pair_enlarges_set` (decided under wall-clock limits; no export guard or output reads it), so that no displayed evidence is
# taken from a ranking.parquet that nothing re-derived.
DIFF_EXCLUDE = frozenset({"rank_selection_frequency", "rank_pair_enlarges_set"})


def _canon(v: Any, as_json: bool = False) -> Any:
    if v is None or v is pd.NA or (isinstance(v, float) and v != v):
        return None
    if as_json and isinstance(v, str):                       # JSON text columns are compared by value, not by formatting
        try:
            return json.loads(v)
        except ValueError:
            return v
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def _same(x: Any, y: Any) -> bool:
    if isinstance(x, float) and isinstance(y, float):
        return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)
    return x == y


def diff_rankings(stored: pd.DataFrame, recomputed: pd.DataFrame, columns: Sequence[str] | None = None) -> list[str]:
    """Differences (empty list = equal) between a stored ranking table and a recomputed one, for every candidate, after dtype coercion and NA/None
    canonicalisation (floats to 1e-9 relative). ``columns`` None = every column of the recomputed table except ``DIFF_EXCLUDE``; a column missing on either
    side is itself a difference. Columns that hold JSON text (``[...]``/``{...}``) are compared by value, not by formatting."""
    a = S.coerce_frame(stored, "candidates").set_index("cand_id")
    b = S.coerce_frame(recomputed, "candidates").set_index("cand_id")
    cols = [c for c in b.columns if c not in DIFF_EXCLUDE] if columns is None else list(columns)
    out: list[str] = []
    only_a, only_b = sorted(set(a.index) - set(b.index)), sorted(set(b.index) - set(a.index))
    if only_a:
        out.append(f"candidates only in the stored ranking: {only_a[:5]}{'...' if len(only_a) > 5 else ''} ({len(only_a)})")
    if only_b:
        out.append(f"candidates only in the recomputed ranking: {only_b[:5]}{'...' if len(only_b) > 5 else ''} ({len(only_b)})")
    extra = sorted(c for c in a.columns if c not in b.columns and c not in DIFF_EXCLUDE) if columns is None else []
    if extra:
        out.append(f"columns only in the stored ranking: {extra[:8]}{'...' if len(extra) > 8 else ''} ({len(extra)})")
    common_ids = sorted(set(a.index) & set(b.index))
    for col in cols:
        if col not in a.columns or col not in b.columns:
            out.append(f"column {col} missing in the {'stored' if col not in a.columns else 'recomputed'} ranking")
            continue
        js = columns is None or col in JSON_DIFF_COLUMNS
        va = [_canon(v, js) for v in a.loc[common_ids, col].tolist()]   # lists, not Series.map: pandas would turn an all-None result into NaN
        vb = [_canon(v, js) for v in b.loc[common_ids, col].tolist()]
        bad = [cid for cid, x, y in zip(common_ids, va, vb) if not _same(x, y)]
        if bad:
            cid = bad[0]
            out.append(f"{col} differs for {len(bad)} candidate(s), e.g. {cid}: stored {a.at[cid, col]!r} vs recomputed {b.at[cid, col]!r}")
    return out


def run_ranking(layout: Layout | None = None, *, mode_requested: str | None = None, force_hypothesis: bool = False,
                allow_stages: Sequence[str] = (), test_mode: bool = False, merge_first: bool = True, merge_after: bool = True,
                n_draws: int | None = None, write: bool = True, now: Any = None) -> RankResult:
    lay = layout or Layout.default()
    if test_mode and lay.root == paths.ROOT:
        raise TestModeError("test mode (fixtures allowed) refuses to run on the real project tree; use a temporary --root")
    cfg = load_config(lay)
    acceptance = parse_format_acceptance(cfg, now=now if now is not None else common.utc_now_iso())     # raises ConfigError (exit 2) on a bad/future acceptance
    campaign = S.load_campaign_yaml(lay)
    mode = resolve_mode(cfg, mode_requested, force_hypothesis=force_hypothesis, layout=lay)
    bad = sorted(set(allow_stages) & set(S.NEVER_EXPORTABLE_STAGES))
    if bad:
        raise ValueError(f"run stage(s) {bad} can never be allowed (controls never enter exports)")
    unknown = sorted(set(allow_stages) - set(S.VOCAB["run_stage"]))
    if unknown:
        raise ValueError(f"unknown run stage(s) {unknown}")
    allowed = list(dict.fromkeys(list(cfg["selection"]["allowed_run_stages"]) + list(allow_stages)))
    if merge_first:
        L.merge_all(lay, include_ranking=False)
    tables = L.load_ledger(lay, verify=True)
    guard_status = "ok"
    guard = None
    try:
        guard = L.ControlGuard.load(lay)
    except L.ControlGuardUnavailable as e:
        guard_status = f"unavailable: {e}"
    cand = cand_for_ranking(tables.candidates, guard)
    crit, _crit_sha, _crit_reason = load_geometry_criteria(lay, terminal_cfg(cfg)["geometry_config"])
    pcrit = load_predictor_criteria(lay, terminal_cfg(cfg)["predictor_criteria"])
    dspec = load_depth_spec(lay, cfg)
    pw_ext = load_pairwise_external(lay, cfg)                                       # ConfigError (exit 2) when a configured teammate file is missing or invalid
    pw_loc = load_pairwise_local(lay, cfg)                                          # ConfigError (exit 2) when the local-alignment tool is enabled but unavailable
    res = rank_candidates(cand, tables.predictions, cfg, campaign, mode=mode, allowed_stages=allowed, test_mode=test_mode,
                          base_signature=tables.state["base_signature"], n_draws=n_draws, geometry_criteria=crit, acceptance=acceptance,
                          predictor_criteria=pcrit, depth_spec=dspec, pairwise_external=pw_ext, pairwise_local=pw_loc)
    res.report["control_guard"] = guard_status
    res.report["config_sha256"] = common.sha256_file(lay.ranking_yaml)
    res.report["campaign_sha256"] = common.sha256_file(lay.campaign_yaml)
    if write:
        write_ranking(lay, res)
        if merge_after:
            L.merge_all(lay)
    return res


def write_ranking(lay: Layout, res: RankResult) -> None:
    lay.ledger.mkdir(parents=True, exist_ok=True)
    table = S.coerce_frame(res.table, "candidates")
    rank_bytes = L.parquet_bytes(table)
    strata_bytes = L.parquet_bytes(res.strata)
    rej_bytes = L.tsv_bytes(res.rejections)
    prio = res.aux.get("pairwise_priority") if res.aux else None
    prio_bytes = L.tsv_bytes(prio) if prio is not None else None
    report = dict(res.report)
    report["ranking_sha256"] = common.sha256_bytes(rank_bytes)
    report["strata_sha256"] = common.sha256_bytes(strata_bytes)
    report["rank_rejections_sha256"] = common.sha256_bytes(rej_bytes)
    if prio_bytes is not None:
        report["pairwise_priority_sha256"] = common.sha256_bytes(prio_bytes)
    common.atomic_write_bytes(lay.ledger / "ranking.parquet", rank_bytes)
    common.atomic_write_bytes(lay.ledger / "strata.parquet", strata_bytes)
    common.atomic_write_bytes(lay.ledger / "rank_rejections.tsv", rej_bytes)
    if prio_bytes is not None:
        common.atomic_write_bytes(lay.ledger / "pairwise_priority.tsv", prio_bytes)
    common.atomic_write_text(lay.ledger / "ranking_report.json", json.dumps(report, indent=2, sort_keys=True, default=S._json_default) + "\n")


# --------------------------------------------------------------------------------------------- CLI


def _check_config(lay: Layout) -> int:
    """`glp1r rank --check-config`: validate configs/ranking.yaml (including the exploratory-format acceptance block) without merging or writing anything."""
    try:
        cfg = load_config(lay)
        acc = parse_format_acceptance(cfg, now=common.utc_now_iso())
        load_predictor_criteria(lay, terminal_cfg(cfg)["predictor_criteria"])      # an unusable predictor-criteria file would make every rank call fail: say so now
        dspec = load_depth_spec(lay, cfg)                                          # likewise the required-row list of the evidence-depth gate
        pw_ext = load_pairwise_external(lay, cfg)                                  # and a configured teammate sequence file
        pw_loc = load_pairwise_local(lay, cfg)                                     # and the local-alignment tool of the strictest pairwise view
    except Exception as e:                      # ConfigError, a missing file or a YAML syntax error in an edit: report it, never a traceback
        print(f"glp1r rank: {type(e).__name__}: {e}")
        return 2
    pwc = PI.parse_config(cfg["selection"])
    print("pairwise sequence identity: " + (f"max {pwc.max} ({pwc.measure}{'; an identity equal to the maximum is NOT compatible' if pwc.equal_is_incompatible else '; an identity equal to the maximum passes'}; "
                                            f"applies to {', '.join(pwc.applies_to)}; project convention, the organisers' own rule is not public)"
                                            if pwc.enabled else "DISABLED (max: null)") + (f"; {pw_ext.n} external sequence(s) loaded" if pw_ext is not None else ""))
    if pwc.enabled:
        print("pairwise local-alignment view: " + (f"{pwc.local_view.backend} (min coverage {pwc.local_view.min_coverage:g}, sensitivity {pwc.local_view.sensitivity:g}"
                                                   + (f"; {pw_loc.version}" if pw_loc is not None and pw_loc.version else "") + ")" if pwc.local_view is not None
                                                   else "DISABLED (local_view: null): only the union identity is enforced"))
    print(f"evidence-depth gate: {cfg['selection']['require_evidence_depth']}" + (f" ({dspec.n_required} required prediction rows per candidate, profile {dspec.profile})"
                                                                                  if dspec is not None else " (no required-row list in this root: depth columns stay null)"))
    if acc.enabled:
        # the statement is copied verbatim into the exported files, so it must pass the export's identity/directive scans: tell the owner now, not at export time
        from . import export as X             # lazy: export imports this module
        hits, dirs = X.scan_identity(acc.statement, X.identity_patterns(lay, cfg)), X.scan_directives(acc.statement)
        if hits or dirs:
            print(f"glp1r rank: the acceptance statement would be refused by the export content scans (identity/absolute-path pattern(s) {hits}; "
                  f"directive-like pattern(s) {dirs}); rewrite it as plain descriptive text")
            return 2
    print("exploratory-format acceptance: OFF" if not acc.enabled else f"exploratory-format acceptance: ON id={acc.acceptance_id} accepted_utc={acc.accepted_utc}")
    return 0


def _cmd_rank(args: argparse.Namespace) -> int:
    lay = Layout(Path(args.root)) if args.root else Layout.default()
    if getattr(args, "check_config", False):
        return _check_config(lay)
    try:
        res = run_ranking(lay, mode_requested=args.mode, force_hypothesis=args.mechanism_hypothesis_mode, allow_stages=args.allow_stage or (),
                          test_mode=args.test_mode, merge_first=not args.no_merge, merge_after=not args.no_merge, n_draws=args.n_draws)
    except UncalibratedGateError as e:
        print(f"glp1r rank: {e}")
        return 3
    except (ConfigError, TestModeError, ValueError, L.LedgerError) as e:
        print(f"glp1r rank: {type(e).__name__}: {e}")
        return 2
    c = res.report["counts"]
    print(f"rank mode: {res.report['mode']} ({res.report['mode_label']})")
    if res.report["mode_reasons"] and res.report["mode"] == "mechanism_hypothesis":
        print("  reasons: " + "; ".join(res.report["mode_reasons"]))
    print(f"candidates={c['candidates']} gated_in={c['gated_in']} export_eligible={c['export_eligible']} ranked={c['ranked']} "
          f"reserve={c['reserve']} review_bundle={c['review_bundle']} (cap {res.report['cap']['cap']}, track {res.report['cap']['track']})")
    ed = res.report.get("evidence_depth") or {}
    if ed.get("required_rows"):
        dg, sl = ed["depth_gated_in"], ed["selection"]
        print(f"evidence depth (gate {ed['require']}, {ed['required_rows']['n_required']} required rows): gated-in complete={dg['complete']} partial={dg['partial']} "
              f"minimal={dg['minimal']}; final pool={sl['final_pool']} reserve={sl['final_reserve']}; provisional (depth-gated)={sl['provisional']}; "
              f"exploratory={sl['exploratory']} (of which evidence incomplete: {sl['exploratory_incomplete']})")
    pwr = res.report.get("pairwise_identity") or {}
    if pwr.get("enabled"):
        ls = pwr.get("lists") or {}
        mx = lambda k: (ls.get(k) or {}).get("max")                                  # noqa: E731
        print(f"pairwise identity (project convention, organisers' rule not public): max {pwr['threshold']} {pwr['measure']}; largest identity provisional={mx('provisional')} "
              f"final+reserve={mx('final_and_reserve')} exploratory={mx('exploratory')}" + (f"; {pwr['shortfall']['text']}" if (pwr.get('shortfall') or {}).get('text') else ""))
    elif pwr:
        print("pairwise identity: " + (pwr.get("warnings") or ["constraint disabled"])[0])
    fa = res.report.get("format_acceptance") or {}
    if fa.get("enabled"):
        print(f"exploratory-format acceptance: ON id={fa['acceptance_id']} accepted_utc={fa['accepted_utc']} candidates relying on it: {fa['n_candidates_accepted']}")
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("rank", help="sequential gates, Pareto ranking and diversity-aware selection over the candidate ledger")
    p.add_argument("--mode", choices=["auto", "calibrated", "mechanism_hypothesis"], default=None,
                   help="default: configs/ranking.yaml `mode` (auto). calibrated refuses to run with null thresholds.")
    p.add_argument("--mechanism-hypothesis-mode", action="store_true",
                   help="force transparent geometry/chemistry criteria without calibrated cutoffs (outputs are labelled)")
    p.add_argument("--allow-stage", action="append", choices=[s for s in S.VOCAB["run_stage"] if s not in S.NEVER_EXPORTABLE_STAGES],
                   help="also allow candidates from this run stage (smoke/pilot are excluded by default); recorded in the report")
    p.add_argument("--test-mode", action="store_true", help="software-fixture mode (only outside the real project tree)")
    p.add_argument("--root", default=None, help="project root (default: the installed project)")
    p.add_argument("--no-merge", action="store_true", help="do not run `ledger merge` before/after ranking")
    p.add_argument("--n-draws", type=int, default=None, help="override sensitivity.n_draws")
    p.add_argument("--check-config", action="store_true",
                   help="validate configs/ranking.yaml (incl. export.accept_exploratory_format) and print the switch state; no merge, nothing written")
    p.set_defaults(func=_cmd_rank)

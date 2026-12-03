#!/usr/bin/env python
"""Analysis of the terminal-scenario control extension `controls_terminal_ext/v1` (preregistration: reports/controls_terminal_ext_prereg.md, sections 5-7).

Applies the PREREGISTERED rules R1-R6 (+ the secondary tables and the S7 sensitivities) by code to
  * the extension table  runs/20261015_controls_001/controls/results_structures.tsv   (collected by `controls_terminal_ext collect`; gates G1-G3 stored as columns)
  * the FROZEN comparator table runs/20261013_controls_001/controls/results_structures.tsv   (READ ONLY; never written)
and never opens a candidate table. Criteria are re-derived from the raw measured columns (thresholds read from configs/geometry.yaml `criteria` at analysis time and
recorded); the stored producer flags geom_crit_* are never used. The rule code of the AF2 plan (af2_calibration_derive.condition_stats / decide) is reused, not copied.

    envs/analysis/bin/python scripts/controls_terminal_ext_derive.py frozen-check            # test T6: the rule code reproduces the frozen numbers (no extension structure read)
    envs/analysis/bin/python scripts/controls_terminal_ext_derive.py analyze --out-dir tmp/ctrlx_analysis
    envs/analysis/bin/python scripts/controls_terminal_ext_derive.py report  --out-dir tmp/ctrlx_analysis --reports-dir reports
    envs/analysis/bin/python scripts/controls_terminal_ext_derive.py config  --out-dir tmp/ctrlx_analysis --out tmp/ctrlx_analysis/predictor_criteria.new.yaml

Everything computed here is a screening statistic of predicted control structures. Nothing is evidence of binding or activation of any design.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("PYTHONNOUSERSITE", "1")
import numpy as np
import pandas as pd
import yaml

ROOT = Path(os.environ.get("GLP1R_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import af2_calibration_derive as AD  # noqa: E402  (rules S1-S5 of reports/af2_calibration.md: condition_stats / decide / criterion_flags)
from glp1r_design.rules import wilson_interval  # noqa: E402

# ---- fixed by the preregistration (sections 5-6); none of these is chosen after seeing a result ----------------------------------------------------------
PERCENTILE = 90.0                      # R3/R4
DOMAIN_MIN_FRACTION = 0.5              # R1
MIN_STRUCTURES, MIN_SEQUENCES = 10, 3  # R2
BOLTZ2_SHARE_MIN = 0.70                # R4: keep the shared limit unless fewer than 70% of the pose-matched positives pass it
RETENTION_MARGIN = 0.20                # R5 (sensitivity 0.10 and 0.30)
RETENTION_SENS = (0.10, 0.30)
BOLTZ2_SHARE_SENS = (0.60, 0.80)       # S7: the 70% rule at 60% and 80%
DRIFT_MAX_A = 3.0                      # G3
BOOT_N, BOOT_SEED = 2000, 20261015     # S7 (numpy default_rng)
ACTIVE_MODELS = ("6X18_active", "7KI0_active", "7S1M_active", "7RGP_active")
SCENARIOS = ("mature", "met_extended", "tag_adaptyv_cterm", "tag_adaptyv_cterm_met")
EXT_SCENARIOS = SCENARIOS[1:]
CLASSES = ("positive_full_agonist", "other_agonist", "partial_agonist", "antagonist", "decoy")
CRIT_IDS = AD.CRIT_IDS
POSE_IDS = AD.POSE_IDS
FROZEN_TSV = ROOT / "runs/20261013_controls_001/controls/results_structures.tsv"
EXT_TSV = ROOT / "runs/20261015_controls_001/controls/results_structures.tsv"
EXT_QC = ROOT / "runs/20261015_controls_001/controls/conditions_qc.tsv"
GEOMETRY_YAML = ROOT / "configs/geometry.yaml"
CRITERIA_YAML = ROOT / "configs/predictor_criteria.yaml"
PREREG = "reports/controls_terminal_ext_prereg.md"
KEY = ["predictor", "receptor_model_id", "terminal_scenario"]
# frozen reference values quoted in the preregistration (section 6, "recomputed by the designer from the frozen table")
FROZEN_REFERENCE = {
    "boltz2_mature_pose_matched": {"6X18_active": 75, "7KI0_active": 75, "7S1M_active": 75, "7RGP_active": 75},
    "boltz2_mature_share_le_2": {"6X18_active": 0.933, "7KI0_active": 0.947, "7S1M_active": 0.893, "7RGP_active": 0.813},
    "boltz2_6X18_met_extended": {"pose_matched": 75, "share_le_2": 0.973},
    "af2_mature_pose_matched": {"6X18_active": 13, "7KI0_active": 12, "7S1M_active": 3, "7RGP_active": 11},
    "af2_mature_p90": {"6X18_active": 7.2, "7KI0_active": 6.0, "7S1M_active": 12.8, "7RGP_active": 8.0},
    "af2_mature_limit": {"6X18_active": 7, "7KI0_active": 6, "7S1M_active": None, "7RGP_active": 8},
}


def sha256_file(p: Path) -> str:
    return AD.sha256_file(p)


# ---------------------------------------------------------------------------------------------------------------------------------------- data

def geometry_criteria() -> dict[str, Any]:
    return dict(yaml.safe_load(GEOMETRY_YAML.read_text())["criteria"])


def classify(d: pd.DataFrame) -> pd.Series:
    return pd.Series([("decoy" if k == "decoy" else AD.CLASS_OF.get(fc, "other")) for k, fc in zip(d["kind"], d["functional_class"])], index=d.index)


def add_derived(d: pd.DataFrame, crit: Mapping[str, Any]) -> pd.DataFrame:
    """Per-structure derived columns: control_set (class), conf_score / selected_by_confidence, crit_T_* (1/0/NaN, re-derived from raw columns), pose_matched."""
    d = d.copy()
    d["control_set"] = classify(d)
    d["conf_score"] = 0.8 * d["pred_iptm"].astype(float) + 0.2 * d["pred_ptm"].astype(float)
    # the structure a candidate pipeline would carry forward: AF2 = best of the 5 models; Boltz-2 = best of the 5 samples of each seed (same rule as af2_calibration_derive)
    sel = pd.Series(False, index=d.index)
    for _, g in d.groupby(KEY + ["binder_id", "seed"], sort=False, dropna=False):
        if g["conf_score"].notna().any():
            sel.loc[g["conf_score"].idxmax()] = True
    d["selected_by_confidence"] = sel
    flags = pd.DataFrame([AD.criterion_flags(r, dict(crit)) for _, r in d.iterrows()], index=d.index)
    flags.columns = [f"crit_{c}" for c in flags.columns]
    d = pd.concat([d, flags], axis=1)
    pm = pd.Series(True, index=d.index)
    for cid in POSE_IDS:
        pm &= d[f"crit_{cid}"].fillna(-1).astype(float).eq(1)
    d["pose_matched"] = pm
    return d


def load_tables(*, frozen_only: bool = False, frozen_path: Path = FROZEN_TSV, ext_path: Path = EXT_TSV) -> pd.DataFrame:
    """Comparator rows (frozen table: active models, `mature` for both predictors + Boltz-2 6X18 `met_extended`; read-only) + extension rows (gate_pass only).
    Receptor models 5NX2_unknown / 6LN2_inactive are not part of the extension and are dropped from the comparator too (they never carry candidate evidence)."""
    f = pd.read_csv(frozen_path, sep="\t", low_memory=False)
    f = f[f["receptor_model_id"].isin(ACTIVE_MODELS) & f["predictor"].isin(["boltz2", "af2"])]
    f = f[(f["terminal_scenario"] == "mature") | ((f["predictor"] == "boltz2") & (f["receptor_model_id"] == "6X18_active") & (f["terminal_scenario"] == "met_extended"))].copy()
    f["source"] = "frozen_controls_benchmark_v1"
    if frozen_only:
        return f.reset_index(drop=True)
    e = pd.read_csv(ext_path, sep="\t", low_memory=False)
    e = e[e["gate_pass"].astype(bool)].copy()
    e["source"] = "controls_terminal_ext_v1"
    keep = [c for c in e.columns if c in f.columns or c in ("source",)]
    out = pd.concat([f, e[[c for c in e.columns if c in set(f.columns) | {"source", "job_key", "modelled_sequence", "modelled_length"}]]], ignore_index=True, sort=False)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------- statistics

def pctl(x, q: float = PERCENTILE) -> float:
    return AD.pctl(np.asarray(x, dtype=float), q)


def floor_limit(p90: float) -> int:
    return int(math.floor(p90 + 1e-9))


def boot_p90(v: np.ndarray, n: int = BOOT_N, seed: int = BOOT_SEED) -> list[float] | None:
    if len(v) == 0:
        return None
    rng = np.random.default_rng(seed)
    b = [pctl(rng.choice(v, size=len(v), replace=True)) for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def decide_boltz2(st: Mapping[str, Any], shared_limit: int, share_min: float = BOLTZ2_SHARE_MIN) -> dict[str, Any]:
    """R1, R2, R4 for ONE Boltz-2 condition (statistics of its positive controls)."""
    if st.get("n_positive", 0) == 0:
        return {"status": "no_matched_controls", "reason": "no full-agonist structure"}
    if st["pose_matched_fraction"] < DOMAIN_MIN_FRACTION:
        return {"status": "outside_domain", "reason": f"only {st['n_pose_matched']}/{st['n_positive']} full-agonist structures reproduce the intended pose (< {DOMAIN_MIN_FRACTION:.0%})"}
    if not (st["n_pose_matched"] >= MIN_STRUCTURES and st["n_pose_matched_sequences"] >= MIN_SEQUENCES):
        return {"status": "domain_only", "reason": f"in domain but only {st['n_pose_matched']} pose-matched structures from {st['n_pose_matched_sequences']} sequences"}
    sv = np.asarray(st["severe_pose_matched"]["values"], dtype=float)
    share = float((sv <= shared_limit).mean())
    if share >= share_min - 1e-12:
        return {"status": "shared_limit_retained", "limit": int(shared_limit), "share_le_shared": share, "reason": f"{share:.3f} >= {share_min:.2f} of the pose-matched positives are within the shared limit {shared_limit}"}
    p90 = st["severe_pose_matched"]["p90"]
    return {"status": "boltz2_scenario_specific", "limit": floor_limit(p90), "p90": p90, "share_le_shared": share,
            "reason": f"only {share:.3f} < {share_min:.2f} of the pose-matched positives are within the shared limit {shared_limit}: scenario-specific floor(p90)"}


def condition_stats(g: pd.DataFrame) -> dict[str, Any]:
    """AD.condition_stats plus the counts the preregistration asks for (Wilson interval, sequences with >= 1 pose-matched structure, raw p90 values kept)."""
    st = AD.condition_stats(g)
    pos = g[g["control_set"] == "positive_full_agonist"]
    n = len(pos)
    if n:
        k = int(pos["pose_matched"].sum())
        w = wilson_interval(k, n)
        st["wilson95"] = [float(w[0]), float(w[1])]
        st["n_sequences_with_pose_matched"] = int(pos[pos["pose_matched"]]["binder_id"].nunique())
        pm = pos[pos["pose_matched"]]
        if len(pm):
            st["severe_pose_matched"]["values"] = [int(v) for v in pm["geom_n_severe_overlaps"].astype(float)]
            st["severe_pose_matched"]["p90_bootstrap_95"] = boot_p90(pm["geom_n_severe_overlaps"].astype(float).to_numpy())
    return st


def sensitivity(g: pd.DataFrame, shared_limit: int) -> dict[str, Any]:
    """S7: reported, never used for a decision."""
    pos = g[g["control_set"] == "positive_full_agonist"]
    pm = pos[pos["pose_matched"]]
    out: dict[str, Any] = {}
    sv_all = pos["geom_n_severe_overlaps"].astype(float).to_numpy()
    out["p90_all_positive_structures"] = float(pctl(sv_all)) if len(sv_all) else None
    sel = pos[pos["selected_by_confidence"]]
    out["p90_confidence_selected"] = {"n": int(len(sel)), "p90": float(pctl(sel["geom_n_severe_overlaps"].astype(float))) if len(sel) else None}
    loco = {}
    for b in sorted(pm["binder_id"].unique()):
        rest = pm[pm["binder_id"] != b]["geom_n_severe_overlaps"].astype(float).to_numpy()
        loco[b] = float(pctl(rest)) if len(rest) else None
    out["p90_leave_one_control_out"] = loco
    if len(pm):
        v = pm["geom_n_severe_overlaps"].astype(float).to_numpy()
        out["share_le_shared"] = float((v <= shared_limit).mean())
        out["boltz2_rule_at_share"] = {f"{s:.2f}": bool((v <= shared_limit).mean() < s - 1e-12) for s in BOLTZ2_SHARE_SENS}
    return out


def retention_label(pm_scen: float, pm_mature: float | None, margin: float = RETENTION_MARGIN) -> str:
    """R5 (descriptive convention): retained / reduced / lost."""
    if pm_scen < DOMAIN_MIN_FRACTION:
        return "lost"
    if pm_mature is None or math.isnan(pm_mature):
        return "no_mature_comparator"
    return "retained" if pm_scen >= pm_mature - margin - 1e-12 else "reduced"


def derive_all(d: pd.DataFrame, shared_limit: int) -> dict[str, Any]:
    """Apply R1-R6 to every condition (predictor, receptor model, scenario) of the table; returns the full statistics dict."""
    res: dict[str, Any] = {"percentile": PERCENTILE, "domain_min_fraction": DOMAIN_MIN_FRACTION, "min_structures": MIN_STRUCTURES, "min_sequences": MIN_SEQUENCES,
                           "boltz2_share_min": BOLTZ2_SHARE_MIN, "retention_margin": RETENTION_MARGIN, "shared_limit": shared_limit, "conditions": {}}
    for (pred, model, scen), g in d.groupby(KEY, sort=True):
        st = condition_stats(g)
        dec = AD.decide(st) if pred == "af2" else decide_boltz2(st, shared_limit)
        res["conditions"][f"{pred}|{model}|{scen}"] = {
            "predictor": pred, "receptor_model_id": model, "terminal_scenario": scen, "n_structures": int(len(g)), "stats": st, "decision": dec,
            "sensitivity": sensitivity(g, shared_limit), "sources": sorted(g["source"].unique()) if "source" in g else []}
    # retention (R5) against the matched mature condition of the same predictor and receptor model
    for key, c in res["conditions"].items():
        pm_s = c["stats"].get("pose_matched_fraction")
        mat = res["conditions"].get(f"{c['predictor']}|{c['receptor_model_id']}|mature")
        pm_m = mat["stats"].get("pose_matched_fraction") if mat else None
        c["retention"] = None if c["terminal_scenario"] == "mature" or pm_s is None else {
            "label": retention_label(pm_s, pm_m), "pm_scenario": pm_s, "pm_mature": pm_m,
            "label_margin_0.10": retention_label(pm_s, pm_m, RETENTION_SENS[0]), "label_margin_0.30": retention_label(pm_s, pm_m, RETENTION_SENS[1])}
    # pooled over the four active models (sensitivity only, labelled)
    pooled = {}
    for pred in ("af2", "boltz2"):
        for scen in SCENARIOS:
            g = d[(d.predictor == pred) & (d.terminal_scenario == scen)]
            if len(g):
                pooled[f"{pred}|{scen}"] = AD.condition_stats(g)
    res["pooled_active_sensitivity"] = pooled
    return res


# ---------------------------------------------------------------------------------------------------------------------------------------- aggregated tables

def _iqr(v: np.ndarray) -> list[float]:
    return [float(np.percentile(v, 25)), float(np.percentile(v, 75))] if len(v) else [float("nan"), float("nan")]


def _ctrl_median(g: pd.DataFrame, col: str) -> dict[str, Any]:
    """median [IQR] over control-level medians (one median per control sequence) of a numeric column."""
    x = g.assign(_v=pd.to_numeric(g[col], errors="coerce")).groupby("binder_id")["_v"].median().dropna().to_numpy(dtype=float)
    return {"median": float(np.median(x)) if len(x) else float("nan"), "iqr": _iqr(x), "n_controls": int(len(x))}


def class_rows(d: pd.DataFrame, res: Mapping[str, Any], shared_limit: int) -> pd.DataFrame:
    """Aggregated table: one row per (predictor, receptor model, scenario, control class)."""
    rows = []
    for (pred, model, scen, cs), g in d.groupby(KEY + ["control_set"], sort=True):
        c = res["conditions"][f"{pred}|{model}|{scen}"]
        dec = c["decision"]
        lim = dec.get("limit") if dec.get("status") in ("calibrated", "shared_limit_retained", "boltz2_scenario_specific") else None
        n = len(g)
        r: dict[str, Any] = {"predictor": pred, "receptor_model_id": model, "terminal_scenario": scen, "control_class": cs,
                             "source": ",".join(sorted(g["source"].unique())), "n_structures": n, "n_control_sequences": int(g["binder_id"].nunique()),
                             "n_pose_matched": int(g["pose_matched"].sum()), "frac_pose_matched": float(g["pose_matched"].mean())}
        w = wilson_interval(int(g["pose_matched"].sum()), n)
        r["pose_matched_wilson95_lo"], r["pose_matched_wilson95_hi"] = (w if w else (float("nan"), float("nan")))
        r["n_sequences_with_pose_matched"] = int(g[g["pose_matched"]]["binder_id"].nunique())
        for cid in CRIT_IDS:
            col = g[f"crit_{cid}"]
            ev = col.notna()
            r[f"pass_{cid}"] = float((col[ev] == 1).mean()) if ev.any() else float("nan")
        sv = g["geom_n_severe_overlaps"].astype(float)
        r.update({"severe_median": float(sv.median()), "severe_p75": float(np.percentile(sv, 75)), "severe_p90": float(np.percentile(sv, 90)), "severe_max": float(sv.max()),
                  "frac_severe_le_shared_limit": float((sv <= shared_limit).mean()), "condition_limit": lim,
                  "condition_limit_kind": dec.get("status"), "frac_severe_le_condition_limit": (float((sv <= lim).mean()) if lim is not None else float("nan"))})
        r["contact_class_dist"] = json.dumps(g["geom_contact_class"].value_counts().sort_index().to_dict(), sort_keys=True)
        for name, col in (("tip_contact_fraction", "geom_tip_contact_fraction"), ("tip_containment", "geom_tip_containment"), ("iptm", "pred_iptm"),
                          ("ipsae_min", "pred_ipsae_min"), ("tag_receptor_contacts", "geom_tag_receptor_contacts_n"), ("n_tag_residues", "geom_n_tag_residues")):
            x = pd.to_numeric(g[col], errors="coerce")
            r[f"{name}_median"] = float(x.median()) if x.notna().any() else float("nan")
            cm = _ctrl_median(g, col)
            r[f"{name}_ctrl_median"], r[f"{name}_ctrl_iqr_lo"], r[f"{name}_ctrl_iqr_hi"] = cm["median"], cm["iqr"][0], cm["iqr"][1]
        rows.append(r)
    out = pd.DataFrame(rows)
    # side by side with the frozen mature values of the same predictor / model / class
    mat = out[out["terminal_scenario"] == "mature"].set_index(["predictor", "receptor_model_id", "control_class"])
    cols = ["n_structures", "frac_pose_matched"] + [f"pass_{c}" for c in CRIT_IDS] + ["severe_median", "severe_p90", "severe_max", "tip_contact_fraction_median", "tip_containment_median",
                                                                                      "iptm_median", "ipsae_min_median"]
    for c in cols:
        out[f"mature_{c}"] = [mat[c].get((p, m, k), float("nan")) if s != "mature" else float("nan") for p, m, k, s in zip(out.predictor, out.receptor_model_id, out.control_class, out.terminal_scenario)]
    return out


def leave_one_criterion_out(d: pd.DataFrame) -> pd.DataFrame:
    """Per condition and class: structures that pass the OTHER four non-overlap criteria -> share passing the criterion in question (non-vacuous check)."""
    rows = []
    for (pred, model, scen, cs), g in d.groupby(KEY + ["control_set"], sort=True):
        for cid in POSE_IDS:
            others = [c for c in POSE_IDS if c != cid]
            ok = pd.Series(True, index=g.index)
            for o in others:
                ok &= g[f"crit_{o}"].fillna(-1).astype(float).eq(1)
            sub = g[ok]
            ev = sub[f"crit_{cid}"].notna()
            rows.append({"predictor": pred, "receptor_model_id": model, "terminal_scenario": scen, "control_class": cs, "criterion_left_out": cid, "n_pass_other_four": int(len(sub)),
                         "n_also_pass": int((sub.loc[ev, f"crit_{cid}"] == 1).sum()), "share": (float((sub.loc[ev, f"crit_{cid}"] == 1).mean()) if ev.any() else float("nan"))})
    return pd.DataFrame(rows)


def per_control(d: pd.DataFrame) -> pd.DataFrame:
    """Per control sequence and condition: pose-matched share and medians (used for the amide-confound check and the control-level effect sizes)."""
    rows = []
    for (pred, model, scen, b), g in d.groupby(KEY + ["binder_id"], sort=True):
        rows.append({"predictor": pred, "receptor_model_id": model, "terminal_scenario": scen, "binder_id": b, "control_class": g["control_set"].iloc[0],
                     "chemistry_group": g["chemistry_group"].iloc[0] if "chemistry_group" in g else "", "n_structures": int(len(g)), "frac_pose_matched": float(g["pose_matched"].mean()),
                     "tip_contact_fraction_median": float(pd.to_numeric(g["geom_tip_contact_fraction"], errors="coerce").median()),
                     "tip_containment_median": float(pd.to_numeric(g["geom_tip_containment"], errors="coerce").median()),
                     "severe_median": float(g["geom_n_severe_overlaps"].astype(float).median()), "iptm_median": float(pd.to_numeric(g["pred_iptm"], errors="coerce").median()),
                     "frac_dual": float((g["geom_contact_class"] == "dual").mean()), "frac_forward": float((~g["geom_reverse_orientation"].astype(bool)).mean()),
                     "tag_receptor_contacts_median": float(pd.to_numeric(g["geom_tag_receptor_contacts_n"], errors="coerce").median())})
    return pd.DataFrame(rows)


def contrasts(res: Mapping[str, Any], pc: pd.DataFrame) -> pd.DataFrame:
    """Scenario-to-scenario contrasts of the positive class: PM fraction difference and differences of control-level medians (descriptive, no p-values)."""
    rows = []
    pos = pc[pc["control_class"] == "positive_full_agonist"]
    pairs = [(s, "mature") for s in EXT_SCENARIOS] + [("tag_adaptyv_cterm_met", "tag_adaptyv_cterm"), ("tag_adaptyv_cterm_met", "met_extended")]
    for pred in ("boltz2", "af2"):
        for model in ACTIVE_MODELS:
            for a, b in pairs:
                ka, kb = f"{pred}|{model}|{a}", f"{pred}|{model}|{b}"
                if ka not in res["conditions"] or kb not in res["conditions"]:
                    continue
                sa, sb = res["conditions"][ka]["stats"], res["conditions"][kb]["stats"]
                ga = pos[(pos.predictor == pred) & (pos.receptor_model_id == model) & (pos.terminal_scenario == a)].set_index("binder_id")
                gb = pos[(pos.predictor == pred) & (pos.receptor_model_id == model) & (pos.terminal_scenario == b)].set_index("binder_id")
                r = {"predictor": pred, "receptor_model_id": model, "scenario": a, "versus": b, "pm_scenario": sa.get("pose_matched_fraction"), "pm_versus": sb.get("pose_matched_fraction"),
                     "delta_pm": (sa.get("pose_matched_fraction") - sb.get("pose_matched_fraction")) if sa.get("n_positive") and sb.get("n_positive") else float("nan")}
                for m in ("tip_contact_fraction_median", "tip_containment_median", "severe_median", "iptm_median"):
                    both = ga.index.intersection(gb.index)
                    r[f"delta_{m}"] = float(np.median(ga.loc[both, m].to_numpy() - gb.loc[both, m].to_numpy())) if len(both) else float("nan")
                rows.append(r)
    return pd.DataFrame(rows)


def conditions_table(res: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    for key, c in sorted(res["conditions"].items()):
        st, dec, sens, ret = c["stats"], c["decision"], c["sensitivity"], c.get("retention")
        sp = st.get("severe_pose_matched") or {}
        rows.append({"predictor": c["predictor"], "receptor_model_id": c["receptor_model_id"], "terminal_scenario": c["terminal_scenario"], "n_structures": c["n_structures"],
                     "n_positive": st.get("n_positive"), "n_positive_sequences": st.get("n_positive_sequences"), "n_pose_matched": st.get("n_pose_matched"),
                     "pose_matched_fraction": st.get("pose_matched_fraction"), "wilson95_lo": (st.get("wilson95") or [None, None])[0], "wilson95_hi": (st.get("wilson95") or [None, None])[1],
                     "n_sequences_with_pose_matched": st.get("n_sequences_with_pose_matched"), "in_domain": (st.get("pose_matched_fraction", 0) >= DOMAIN_MIN_FRACTION) if st.get("n_positive") else None,
                     "status": dec["status"], "limit": dec.get("limit"), "p90_pose_matched": sp.get("p90"),
                     "p90_bootstrap95_lo": (sp.get("p90_bootstrap_95") or [None, None])[0], "p90_bootstrap95_hi": (sp.get("p90_bootstrap_95") or [None, None])[1],
                     "share_pm_le_shared_limit": sens.get("share_le_shared"), "retention_R5": (ret or {}).get("label"), "retention_margin_0.10": (ret or {}).get("label_margin_0.10"),
                     "retention_margin_0.30": (ret or {}).get("label_margin_0.30"), "reason": dec.get("reason")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------------------------- T6 on the frozen table

def frozen_check(verbose: bool = True) -> dict[str, Any]:
    """Test T6 (prereg 8.2): the rule code, applied to the FROZEN table only, reproduces the numbers the preregistration quotes. No extension structure is read."""
    crit = geometry_criteria()
    d = add_derived(load_tables(frozen_only=True), crit)
    res = derive_all(d, int(crit["max_severe_overlaps"]))
    out: dict[str, Any] = {"criteria": crit, "checks": [], "ok": True}

    def chk(name, got, want, tol=0.0006):
        ok = (got == want) if not isinstance(want, float) else (got is not None and abs(float(got) - float(want)) <= tol)
        out["checks"].append({"name": name, "got": got, "want": want, "ok": bool(ok)})
        out["ok"] = out["ok"] and bool(ok)

    for m in ACTIVE_MODELS:
        c = res["conditions"][f"boltz2|{m}|mature"]
        chk(f"boltz2 {m} mature: pose-matched positives", c["stats"]["n_pose_matched"], FROZEN_REFERENCE["boltz2_mature_pose_matched"][m])
        chk(f"boltz2 {m} mature: share within 2", round(c["sensitivity"]["share_le_shared"], 3), FROZEN_REFERENCE["boltz2_mature_share_le_2"][m])
        chk(f"boltz2 {m} mature: R4 keeps the shared limit", c["decision"]["status"], "shared_limit_retained")
        a = res["conditions"][f"af2|{m}|mature"]
        chk(f"af2 {m} mature: pose-matched", a["stats"]["n_pose_matched"], FROZEN_REFERENCE["af2_mature_pose_matched"][m])
        chk(f"af2 {m} mature: p90 pose-matched", round(a["stats"]["severe_pose_matched"]["p90"], 1), FROZEN_REFERENCE["af2_mature_p90"][m])
        chk(f"af2 {m} mature: limit", a["decision"].get("limit"), FROZEN_REFERENCE["af2_mature_limit"][m])
    c = res["conditions"]["boltz2|6X18_active|met_extended"]
    chk("boltz2 6X18 met_extended: pose-matched positives", c["stats"]["n_pose_matched"], FROZEN_REFERENCE["boltz2_6X18_met_extended"]["pose_matched"])
    chk("boltz2 6X18 met_extended: share within 2", round(c["sensitivity"]["share_le_shared"], 3), FROZEN_REFERENCE["boltz2_6X18_met_extended"]["share_le_2"])
    # the stored AF2 mature entries of configs/predictor_criteria.yaml are the same rule applied to the same table: limits must be equal
    cfg = yaml.safe_load(CRITERIA_YAML.read_text())["predictors"]["af2_multimer_v3"]["conditions"]
    for m in ACTIVE_MODELS:
        e = cfg.get(f"{m}|mature", {})
        chk(f"config entry {m}|mature agrees with the rule (status)", e.get("status"), res["conditions"][f"af2|{m}|mature"]["decision"]["status"])
        chk(f"config entry {m}|mature agrees with the rule (limit)", e.get("max_severe_overlaps"), res["conditions"][f"af2|{m}|mature"]["decision"].get("limit"))
    if verbose:
        for k in out["checks"]:
            print(("ok   " if k["ok"] else "FAIL ") + f"{k['name']}: got {k['got']!r} want {k['want']!r}")
        print("T6 frozen check:", "PASS" if out["ok"] else "FAIL")
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------- analyze

def analyze(out_dir: Path) -> dict[str, Any]:
    crit = geometry_criteria()
    shared = int(crit["max_severe_overlaps"])
    d = add_derived(load_tables(), crit)
    qc = pd.read_csv(EXT_QC, sep="\t")
    res = derive_all(d, shared)
    res["geometry_criteria_used"] = crit
    res["inputs"] = {"frozen_table": str(FROZEN_TSV.relative_to(ROOT)), "frozen_table_sha256": sha256_file(FROZEN_TSV), "extension_table": str(EXT_TSV.relative_to(ROOT)),
                     "extension_table_sha256": sha256_file(EXT_TSV), "geometry_yaml_sha256": sha256_file(GEOMETRY_YAML), "n_rows_total": int(len(d)),
                     "n_rows_by_source": {k: int(v) for k, v in d["source"].value_counts().items()}}
    res["qc"] = qc.to_dict(orient="records")
    out_dir.mkdir(parents=True, exist_ok=True)
    cls = class_rows(d, res, shared)
    pc = per_control(d)
    loco = leave_one_criterion_out(d)
    con = contrasts(res, pc)
    ctab = conditions_table(res)
    keep = ["source", "predictor", "receptor_model_id", "receptor_state", "terminal_scenario", "binder_id", "control_set", "functional_class", "label_inherited", "chemistry_group",
            "binder_length", "prediction_id", "seed", "sample", "replicate", "pred_iptm", "pred_ptm", "pred_ipsae_min", "geom_n_design_residues", "geom_n_tag_residues",
            "geom_contact_class", "geom_reverse_orientation", "geom_mem_atoms_exterior_n", "geom_tip_contact_fraction", "geom_tip_containment", "geom_n_severe_overlaps",
            "geom_tag_receptor_contacts_n", "geom_align_rmsd_A"] + [f"crit_{c}" for c in CRIT_IDS] + ["pose_matched", "selected_by_confidence", "structure_path"]
    d[[c for c in keep if c in d.columns]].to_csv(out_dir / "per_structure.tsv", sep="\t", index=False)
    cls.to_csv(out_dir / "class_table.tsv", sep="\t", index=False)
    pc.to_csv(out_dir / "per_control.tsv", sep="\t", index=False)
    loco.to_csv(out_dir / "leave_one_criterion_out.tsv", sep="\t", index=False)
    con.to_csv(out_dir / "contrasts.tsv", sep="\t", index=False)
    ctab.to_csv(out_dir / "conditions.tsv", sep="\t", index=False)
    (out_dir / "analysis.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    return res


# ---------------------------------------------------------------------------------------------------------------------------------------- criteria file

def _prov_ext(pred: str, model: str, scen: str, st: Mapping[str, Any], dec: Mapping[str, Any]) -> str:
    n, npm, nseq = st["n_positive"], st["n_pose_matched"], st["n_pose_matched_sequences"]
    where = (f"receptor model {model}, scenario {scen}; the modelled chain is the control sequence "
             + {"met_extended": "with a leading Met", "tag_adaptyv_cterm": "followed by the 64-aa Adaptyv C-terminal tail", "tag_adaptyv_cterm_met": "with a leading Met and followed by the 64-aa Adaptyv C-terminal tail"}[scen])
    fusion = "a Met-extended control" if scen == "met_extended" else "a control + tail fusion"
    tail = ("; rules R1-R3 of reports/controls_terminal_ext_prereg.md (same as S1-S4 of reports/af2_calibration.md); results reports/controls_terminal_ext.md; the amide of two of the three controls "
            f"is dropped (AF2 cannot represent it); {fusion} is not the literature compound (class carried over by convention); native complexes are in the AF2 training data")
    if dec["status"] == "calibrated":
        return (f"derived from AF2 positive controls (full agonists, pose-matched), {where}: n={npm} structures from {nseq} control sequences (of {n} full-agonist structures), "
                f"percentile {PERCENTILE:.0f} = {dec['p90']:.2f} -> limit {int(dec['limit'])} (floor){tail}")
    if dec["status"] == "outside_domain":
        return (f"not calibrated: informational. Outside the AF2 applicability domain in {model}/{scen}: only {npm}/{n} full-agonist structures reproduce the intended pose "
                f"(< {DOMAIN_MIN_FRACTION:.0%}); replicates are not evaluable (neither pass nor failure); {where}{tail}")
    return f"not calibrated: informational (overlap criterion). {dec['reason']}; {where}{tail}"


def build_extended_config(res: Mapping[str, Any], old_yaml: Path = CRITERIA_YAML) -> tuple[str, dict[str, Any]]:
    """The extended `configs/predictor_criteria.yaml`: the five EXISTING mature entries are carried over verbatim (asserted equal to the rule applied to the frozen table by
    `frozen_check`); one AF2 entry per extension condition (R1-R3 by code); Boltz-2 blocks only where the preregistered Boltz-2 rule triggers (see boltz2_triggers)."""
    old = yaml.safe_load(old_yaml.read_text())
    doc = copy.deepcopy(old)
    af = doc["predictors"]["af2_multimer_v3"]
    new_entries = {}
    for key, c in sorted(res["conditions"].items()):
        if c["predictor"] != "af2" or c["terminal_scenario"] == "mature":
            continue
        st, dec = c["stats"], c["decision"]
        e: dict[str, Any] = {"status": dec["status"]}
        if dec["status"] == "calibrated":
            e.update({"max_severe_overlaps": int(dec["limit"]), "n_positive": st["n_positive"], "n_pose_matched": st["n_pose_matched"],
                      "n_pose_matched_sequences": st["n_pose_matched_sequences"], "percentile": PERCENTILE, "p90": round(dec["p90"], 4)})
        else:
            e.update({"n_positive": st["n_positive"], "n_pose_matched": st["n_pose_matched"], "n_pose_matched_sequences": st["n_pose_matched_sequences"]})
        e["provenance"] = _prov_ext("af2", c["receptor_model_id"], c["terminal_scenario"], st, dec)
        new_entries[f"{c['receptor_model_id']}|{c['terminal_scenario']}"] = e
    conds = dict(af["conditions"])
    conds.update(new_entries)
    af["conditions"] = dict(sorted(conds.items()))
    dv = af["derivation"]
    dv["extension"] = {"report": "reports/controls_terminal_ext.md", "preregistration": PREREG, "script": "scripts/controls_terminal_ext_derive.py",
                       "extension_version": "controls_terminal_ext/v1", "extension_table": res["inputs"]["extension_table"], "extension_table_sha256": res["inputs"]["extension_table_sha256"],
                       "frozen_table": res["inputs"]["frozen_table"], "frozen_table_sha256": res["inputs"]["frozen_table_sha256"], "geometry_yaml_sha256": res["inputs"]["geometry_yaml_sha256"],
                       "rule": {"percentile": PERCENTILE, "positive_class": "full_agonist", "pose_matched": list(POSE_IDS), "domain_min_fraction": DOMAIN_MIN_FRACTION,
                                "min_structures": MIN_STRUCTURES, "min_sequences": MIN_SEQUENCES,
                                "sampling": "all 5 AF2 parameter sets of every control, for every extension condition (met_extended, tag_adaptyv_cterm, tag_adaptyv_cterm_met)"}}
    af["default"] = {"status": "no_matched_controls",
                     "provenance": ("not calibrated: informational. No AF2 control structure exists for this receptor model / terminal scenario (AF2 controls exist for the receptor models 6X18_active, "
                                    "7KI0_active, 7S1M_active and 7RGP_active in the scenarios mature, met_extended, tag_adaptyv_cterm and tag_adaptyv_cterm_met only); replicates are not evaluable; "
                                    "matched AF2 control runs are needed before this condition can carry a pass/fail")}
    return "", doc


def boltz2_triggers(res: Mapping[str, Any]) -> dict[str, Any]:
    """Conditions of the extension where the preregistered Boltz-2 rule changes something relative to the shared behaviour: R1 outside_domain (replicates not evaluable)
    or R4 scenario-specific limit. Everything else (shared_limit_retained) needs no entry: the shared geometry criteria stay in force."""
    out = {}
    for key, c in sorted(res["conditions"].items()):
        if c["predictor"] != "boltz2" or c["terminal_scenario"] == "mature":
            continue
        if c["decision"]["status"] in ("outside_domain", "boltz2_scenario_specific", "domain_only"):
            out[key] = {"status": c["decision"]["status"], "limit": c["decision"].get("limit"), "reason": c["decision"].get("reason")}
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------- report

def _f(v, nd=2):
    if v is None or (isinstance(v, (float, np.floating)) and math.isnan(v)):
        return "-"
    if isinstance(v, (float, np.floating)):
        t = f"{v:.{nd}f}"
        if "." in t:
            t = t.rstrip("0").rstrip(".")
        return "0" if t in ("-0", "") else t
    return str(v)


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _kn(k, n):
    return f"{int(k)}/{int(n)}"


def write_aggregated_tsv(out_dir: Path, reports_dir: Path) -> None:
    """The three TSV deliverables (names: see amendment A2 (iv))."""
    cls = pd.read_csv(out_dir / "class_table.tsv", sep="\t")
    cls.to_csv(reports_dir / "controls_terminal_ext_structures.tsv", sep="\t", index=False, na_rep="")
    ps = pd.read_csv(out_dir / "per_structure.tsv", sep="\t", low_memory=False)
    ps.to_csv(reports_dir / "controls_terminal_ext_per_structure.tsv", sep="\t", index=False, na_rep="")
    pd.read_csv(out_dir / "conditions.tsv", sep="\t").to_csv(reports_dir / "controls_terminal_ext_conditions.tsv", sep="\t", index=False, na_rep="")


def render_report(out_dir: Path, narrative_dir: Path | None = None) -> str:
    res = json.loads((out_dir / "analysis.json").read_text())
    cls = pd.read_csv(out_dir / "class_table.tsv", sep="\t")
    pc = pd.read_csv(out_dir / "per_control.tsv", sep="\t")
    loco = pd.read_csv(out_dir / "leave_one_criterion_out.tsv", sep="\t")
    con = pd.read_csv(out_dir / "contrasts.tsv", sep="\t")
    ctab = pd.read_csv(out_dir / "conditions.tsv", sep="\t")
    conds = res["conditions"]
    order = lambda k: (k.split("|")[0] != "boltz2", ACTIVE_MODELS.index(k.split("|")[1]), SCENARIOS.index(k.split("|")[2]))  # noqa: E731
    keys = sorted(conds, key=order)

    def frag(name: str) -> str:
        if narrative_dir and (narrative_dir / name).exists():
            return (narrative_dir / name).read_text().rstrip() + "\n"
        return f"_(fragment `{name}` not provided)_\n"

    o: list[str] = []
    o.append("# Terminal-scenario control extension: results (`controls_terminal_ext/v1`)\n")
    o.append(frag("00_header.md"))
    o.append("## 0. Bottom line\n")
    o.append(frag("01_bottom_line.md"))
    # ---- 1 integrity
    o.append("## 1. Completion, gates and integrity\n")
    o.append(frag("02_integrity.md"))
    qc = pd.DataFrame(res["qc"])
    o.append(md_table(["predictor", "receptor model", "scenario", "planned", "obtained", "gate-pass", "positives gate-pass / planned", "completeness", "median receptor drift (A)", "template followed"],
                      [[r.predictor, r.receptor_model_id, r.terminal_scenario, r.n_planned_structures, r.n_structures, r.n_gate_pass, f"{r.n_positive_gate_pass}/{r.n_planned_positive_structures}",
                        _f(r.positive_completeness) if r.positive_completeness == r.positive_completeness else "- (decoys only)", _f(r.median_align_rmsd_A, 3), r.template_followed] for r in qc.itertuples()]))
    # ---- 2 primary
    o.append("## 2. Primary outcome: pose reproduction of the full agonists and the preregistered status per condition\n")
    o.append("Unit = one predicted structure of one of the 3 full-agonist sequences (Boltz-2: 25 structures each = 75; AF2: 5 each = 15). **Pose-matched** = passes T_DUAL, T_FORWARD, T_NO_EXTERIOR, T_TIP_CONTACT_FRACTION (>= "
             f"{res['geometry_criteria_used']['min_tip_contact_fraction']}) and T_TIP_CONTAINMENT (>= {res['geometry_criteria_used']['min_tip_containment']}), re-derived from the raw columns (definition S2 of `reports/af2_calibration.md`). "
             "Wilson intervals treat structures as independent and are therefore optimistic (3 sequences, 2 effectively independent, are the real replication). `mature` rows are the FROZEN comparator (not re-run). "
             "Status by rule: outside_domain (R1: PM < 0.5); AF2 in domain -> calibrated (R2 sufficient, limit = floor(p90) of the pose-matched positives, R3); Boltz-2 in domain -> shared_limit_retained (R4: >= 70% of the pose-matched "
             "positives within the shared limit) or boltz2_scenario_specific. Retention (R5): retained / reduced / lost with margin 0.20 (in brackets: margin 0.10 / margin 0.30).\n")
    rows = []
    for k in keys:
        c = conds[k]
        st, dec = c["stats"], c["decision"]
        w = st.get("wilson95") or [float("nan"), float("nan")]
        sp = st.get("severe_pose_matched") or {}
        ret = c.get("retention")
        rows.append([c["predictor"], c["receptor_model_id"], c["terminal_scenario"], _kn(st["n_pose_matched"], st["n_positive"]), _f(st["pose_matched_fraction"]), f"{_f(w[0])}-{_f(w[1])}",
                     f"{st.get('n_sequences_with_pose_matched', 0)}/3", ("yes" if st["pose_matched_fraction"] >= DOMAIN_MIN_FRACTION else "NO"), dec["status"], (dec.get("limit") if dec.get("limit") is not None else "-"),
                     _f(sp.get("p90")), _f(c["sensitivity"].get("share_le_shared"), 3) if c["predictor"] == "boltz2" else "-",
                     "(comparator)" if ret is None else f"{ret['label']} ({ret['label_margin_0.10']} / {ret['label_margin_0.30']})"])
    o.append(md_table(["predictor", "receptor model", "scenario", "pose-matched / positives", "PM", "Wilson 95%", "sequences with >= 1 PM", "in domain (R1)", "status", "limit", "p90 overlaps (PM positives)",
                       "share PM within shared limit 2 (Boltz-2)", "retention vs mature (R5)"], rows))
    o.append("### 2.1 Which scenario conditions are calibrated, not calibrated, outside the applicability domain (preregistered rules)\n")
    o.append(frag("03_categories.md"))
    # ---- 3 contrasts
    o.append("## 3. Scenario-to-scenario contrasts of the full agonists (descriptive; differences of control-level medians, no p-values)\n")
    o.append(md_table(["predictor", "receptor model", "scenario", "versus", "PM scenario", "PM versus", "delta PM", "delta tip contact fraction", "delta tip containment", "delta severe overlaps", "delta ipTM"],
                      [[r.predictor, r.receptor_model_id, r.scenario, r.versus, _f(r.pm_scenario), _f(r.pm_versus), _f(r.delta_pm), _f(r.delta_tip_contact_fraction_median), _f(r.delta_tip_containment_median),
                        _f(r.delta_severe_median, 1), _f(r.delta_iptm_median)] for r in con.itertuples()]))
    # ---- 4 per criterion
    pos = cls[cls.control_class == "positive_full_agonist"].set_index(["predictor", "receptor_model_id", "terminal_scenario"])
    o.append("## 4. Pass share of every geometry criterion among the full-agonist structures (scenario value, frozen `mature` value in brackets)\n")
    o.append("T_NO_SEVERE_OVERLAP here uses the shared geometry limit (2) for both predictors, i.e. it is shown to make the AF2 problem visible; the AF2 limit actually applied is the matched one of section 2. "
             "The five non-overlap criteria define pose matching.\n")
    rows = []
    for k in keys:
        c = conds[k]
        p, m, s = c["predictor"], c["receptor_model_id"], c["terminal_scenario"]
        r = pos.loc[(p, m, s)]
        mat = pos.loc[(p, m, "mature")]
        cell = lambda col: f"{_f(r[col])} ({_f(mat[col])})" if s != "mature" else _f(r[col])  # noqa: E731
        rows.append([p, m, s, int(r.n_structures)] + [cell(f"pass_{cid}") for cid in CRIT_IDS] + [cell("frac_pose_matched")])
    o.append(md_table(["predictor", "receptor model", "scenario", "n", "dual", "forward", "no exterior atoms", "overlaps <= shared 2", "tip contact fraction", "tip containment", "all five non-overlap (PM)"], rows))
    o.append("### 4.1 Leave-one-criterion-out (full agonists): structures that fail ONLY the criterion in question (all other four non-overlap criteria pass)\n")
    lp = loco[loco.control_class == "positive_full_agonist"].copy()
    lp["only_fail"] = lp["n_pass_other_four"] - lp["n_also_pass"]
    piv = lp.pivot_table(index=["predictor", "receptor_model_id", "terminal_scenario"], columns="criterion_left_out", values="only_fail", aggfunc="sum")
    rows = [[i[0], i[1], i[2]] + [int(piv.loc[i, c]) for c in POSE_IDS] for i in sorted(piv.index, key=lambda i: order("|".join(i)))]
    o.append(md_table(["predictor", "receptor model", "scenario"] + [c[2:] for c in POSE_IDS], rows))
    o.append(frag("04_loco.md"))
    # ---- 5 overlaps
    o.append("## 5. Severe-overlap distribution of the pose-matched full agonists and sensitivities (S7: reported, never used for a decision)\n")
    rows = []
    for k in keys:
        c = conds[k]
        st, se = c["stats"], c["sensitivity"]
        sp = st.get("severe_pose_matched")
        if not sp:
            rows.append([c["predictor"], c["receptor_model_id"], c["terminal_scenario"], 0] + ["-"] * 6 + [_f(se.get("p90_all_positive_structures"), 1)] + ["-"] * 3)
            continue
        bs = sp.get("p90_bootstrap_95") or [None, None]
        lo = "; ".join(f"{b.replace('CTRL-', '')} {_f(v, 1)}" for b, v in sp["p90_leave_one_control_out"].items())
        sel = se["p90_confidence_selected"]
        rows.append([c["predictor"], c["receptor_model_id"], c["terminal_scenario"], st["n_pose_matched"], _f(sp["p50"], 1), _f(sp["p75"], 1), _f(sp["p90"], 1), _f(sp["max"], 0),
                     f"{_f(bs[0], 1)}-{_f(bs[1], 1)}", lo, _f(se.get("p90_all_positive_structures"), 1), f"{_f(sel['p90'], 1)} (n={sel['n']})",
                     _f(se.get("share_le_shared")) if c["predictor"] == "boltz2" else "-", json.dumps(se.get("boltz2_rule_at_share")) if c["predictor"] == "boltz2" and se.get("boltz2_rule_at_share") else "-"])
    o.append(md_table(["predictor", "receptor model", "scenario", "n PM", "median", "p75", "p90", "max", "bootstrap 95% of p90", "leave-one-control-out p90", "p90 all positives (any pose)",
                       "p90 confidence-selected", "share within 2", "R4 would trigger at 60% / 80%"], rows))
    pooled = res["pooled_active_sensitivity"]
    o.append("Pooled over the four active receptor models (labelled **pooled across strata: sensitivity only**, never used): " + "; ".join(
        f"{k.replace('|', ' ')}: {v['n_pose_matched']}/{v['n_positive']} pose-matched, p90 PM {_f((v.get('severe_pose_matched') or {}).get('p90'), 1)}" for k, v in sorted(pooled.items())) + ".\n")
    # ---- 6 descriptive medians (positives)
    o.append("## 6. Full agonists: contact class, tip metrics, overlaps, confidence (median [IQR over the 3 control-level medians]; frozen `mature` median in brackets)\n")
    rows = []
    for k in keys:
        c = conds[k]
        p, m, s = c["predictor"], c["receptor_model_id"], c["terminal_scenario"]
        r, mat = pos.loc[(p, m, s)], pos.loc[(p, m, "mature")]
        def cell(name, nd=2, _r=r, _mat=mat, _s=s):
            if _r[name + "_ctrl_median"] != _r[name + "_ctrl_median"]:
                return "n/a (not reported by the backend)"
            v = f"{_f(_r[name + '_ctrl_median'], nd)} [{_f(_r[name + '_ctrl_iqr_lo'], nd)}-{_f(_r[name + '_ctrl_iqr_hi'], nd)}]"
            return v + (f" ({_f(_mat[name + '_ctrl_median'], nd)})" if _s != "mature" else "")
        cc = json.loads(r.contact_class_dist)
        rows.append([p, m, s, " ".join(f"{a}:{b}" for a, b in cc.items()), cell("tip_contact_fraction"), cell("tip_containment"),
                     f"{_f(r.severe_median, 1)} / {_f(r.severe_p75, 1)} / {_f(r.severe_p90, 1)} / {_f(r.severe_max, 0)}", cell("iptm"), cell("ipsae_min"), f"{_f(r.tag_receptor_contacts_median, 0)} ({_f(r.n_tag_residues_median, 0)} res.)"])
    o.append(md_table(["predictor", "receptor model", "scenario", "contact class (structures)", "tip contact fraction", "tip containment", "overlaps median / p75 / p90 / max (all positives)", "ipTM", "ipSAE_min",
                       "tag-receptor contacts (added residues)"], rows))
    o.append("ipTM is the predictor's whole-complex value (it includes the added tokens in the tag scenarios); `ipSAE_min` is the backend's whole-chain value (not the span-restricted `pred_ipsae` of candidates); both descriptive only.\n")
    # ---- 7 classes
    o.append("## 7. All control classes (6X18_active; the other receptor models are in `reports/controls_terminal_ext_structures.tsv`)\n")
    rows = []
    sub = cls[cls.receptor_model_id == "6X18_active"].copy()
    sub["_o"] = [(p != "boltz2", SCENARIOS.index(s), CLASSES.index(c)) for p, s, c in zip(sub.predictor, sub.terminal_scenario, sub.control_class)]
    for r in sub.sort_values("_o").itertuples():
        rows.append([r.predictor, r.terminal_scenario, r.control_class, f"{r.n_structures} ({r.n_control_sequences})", _f(r.frac_pose_matched), (_f(r.mature_frac_pose_matched) if r.terminal_scenario != "mature" else "-"),
                     _f(r.pass_T_DUAL), _f(r.pass_T_FORWARD), _f(r.pass_T_NO_EXTERIOR), _f(r.pass_T_TIP_CONTACT_FRACTION), _f(r.pass_T_TIP_CONTAINMENT),
                     f"{_f(r.severe_median, 1)} / {_f(r.severe_p90, 1)}", (f"{_f(r.frac_severe_le_condition_limit)} (<= {int(r.condition_limit)})" if r.condition_limit == r.condition_limit and r.condition_limit is not None else "n/a"),
                     _f(r.iptm_median), _f(r.ipsae_min_median)])
    o.append(md_table(["predictor", "scenario", "class", "n structures (sequences)", "PM", "PM in mature", "dual", "forward", "no exterior", "tip fraction", "containment", "overlaps median / p90", "within condition limit",
                       "ipTM", "ipSAE_min"], rows))
    o.append("### 7.1 Pose-matched share by control class, all receptor models (scenario columns; `mature` = frozen comparator)\n")
    pv = cls.pivot_table(index=["predictor", "receptor_model_id", "control_class"], columns="terminal_scenario", values="frac_pose_matched")
    rows = []
    for i in sorted(pv.index, key=lambda i: (i[0] != "boltz2", ACTIVE_MODELS.index(i[1]), CLASSES.index(i[2]))):
        rows.append([i[0], i[1], i[2]] + [_f(pv.loc[i].get(s)) for s in SCENARIOS])
    o.append(md_table(["predictor", "receptor model", "class"] + list(SCENARIOS), rows))
    o.append(frag("05_classes.md"))
    # ---- 8 amide
    o.append("## 8. Amide confound check (positives, per control sequence: pose-matched share per structure)\n")
    o.append(frag("06_amide_intro.md"))
    pp = pc[pc.control_class == "positive_full_agonist"]
    rows = []
    for (p, m, b), g in sorted(pp.groupby(["predictor", "receptor_model_id", "binder_id"]), key=lambda t: (t[0][0] != "boltz2", ACTIVE_MODELS.index(t[0][1]), t[0][2])):
        v = {s: g[g.terminal_scenario == s] for s in SCENARIOS}
        rows.append([p, m, b.replace("CTRL-", ""), ("amide (mature, met_extended) / free (tag)" if p == "boltz2" and b != "CTRL-GLP1-7-37" else "free" if p == "boltz2" else "amide dropped" if b != "CTRL-GLP1-7-37" else "free")]
                    + [_f(v[s]["frac_pose_matched"].iloc[0]) if len(v[s]) else "-" for s in SCENARIOS])
    o.append(md_table(["predictor", "receptor model", "control", "chemistry", *SCENARIOS], rows))
    # ---- 9 derived criteria
    o.append("## 9. Derived criteria and installation\n")
    o.append(frag("07_criteria.md"))
    o.append("## 10. Effect on the current ledger (computed AFTER the criteria were fixed; no choice depends on it)\n")
    o.append(frag("08_candidate_effect.md"))
    o.append("## 11. Limitations, what was not done, proposed decisions\n")
    o.append(frag("09_limits.md"))
    o.append("## 12. Files\n")
    o.append(frag("10_files.md"))
    return "\n".join(o)



EXT_HEADER = """\
# EXTENSION (2026-10-15, reports/controls_terminal_ext.md; preregistration reports/controls_terminal_ext_prereg.md R1-R3): the entries for met_extended and the tag scenarios are derived by the
# SAME rule from AF2 control runs of those scenarios (6X18, 7KI0, 7S1M, 7RGP; 13 binders on 6X18, 9 on the others; 5 AF2 models each). The five `mature` entries were carried over unchanged.
# Regenerate with `envs/analysis/bin/python scripts/controls_terminal_ext_derive.py analyze ...` then `... config ...`. A tag scenario that AF2 does not reproduce for the known full agonists is
# `outside_domain` (replicates not evaluable). Boltz-2 has no entry: every Boltz-2 extension condition is in domain with the shared limit retained (rule R4), so the shared criteria apply unchanged.
"""

# ---------------------------------------------------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("frozen-check")
    a = sub.add_parser("analyze")
    a.add_argument("--out-dir", required=True)
    c = sub.add_parser("config")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--reports-dir", required=True)
    r.add_argument("--narrative-dir", default=None)
    r.add_argument("--md-only", action="store_true", help="rewrite only the markdown report (not the three TSV files)")
    args = ap.parse_args(argv)
    if args.cmd == "frozen-check":
        r = frozen_check()
        return 0 if r["ok"] else 1
    if args.cmd == "analyze":
        res = analyze(Path(args.out_dir))
        print(f"analysed {res['inputs']['n_rows_total']} structures; wrote {args.out_dir}")
        return 0
    if args.cmd == "config":
        res = json.loads((Path(args.out_dir) / "analysis.json").read_text())
        _, doc = build_extended_config(res)
        txt = open(ROOT / "configs/predictor_criteria.yaml").read()
        head = []
        for ln in txt.splitlines(keepends=True):                     # the leading comment block of the file; a previous EXTENSION block is cut so that re-running is idempotent
            if not ln.startswith("#") or ln.startswith("# EXTENSION"):
                break
            head.append(ln)
        header = "".join(head) + EXT_HEADER
        Path(args.out).write_text(header + yaml.safe_dump(doc, sort_keys=False, width=200, default_flow_style=False, allow_unicode=False))
        print(f"wrote {args.out}")
        return 0
    if args.cmd == "report":
        out_dir, rep = Path(args.out_dir), Path(args.reports_dir)
        if not args.md_only:
            write_aggregated_tsv(out_dir, rep)
        txt = render_report(out_dir, Path(args.narrative_dir) if args.narrative_dir else None)
        (rep / "controls_terminal_ext.md").write_text(txt)
        print(f"wrote {rep / 'controls_terminal_ext.md'} and the three TSV files")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

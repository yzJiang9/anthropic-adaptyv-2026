"""Activation-geometry discrimination on the existing controls (preregistered in reports/activation_discrimination.md, PART 1).

Question: which STORED geometry/contact fields separate full agonists from the weak/partial agonist GLP-1(9-36)NH2 and from the antagonist exendin(9-39) in
(i) predicted control structures, (ii) deposited native complexes, (iii) after a register-matched check; and where do the draft designs and the depth-complete
candidate pool fall relative to the control ranges (descriptive position labels, NO threshold, NO score, NO selection rule).

Everything here is a computational measurement on predicted or deposited structures; nothing is evidence of affinity, potency or agonism of any design.
No sbatch call, no GPU, no model inference: stored tables plus a few hundred geometry re-measurements (~33 ms each).

Usage (analysis env):  PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/activation_discrimination.py run --out-dir tmp/actdisc/out
                       ... install --out-dir tmp/actdisc/out      (atomic copy of the TSV outputs into reports/, backups to tmp/ev_backup/)
The `run` step refuses to start when the preregistration text in reports/activation_discrimination.md no longer matches the hash in tmp/actdisc/prereg_lock.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

ROOT = next((q for q in Path(__file__).resolve().parents if (q / "configs" / "geometry.yaml").exists()), Path(__file__).resolve().parents[1])
sys.path.insert(0, str(ROOT / "src"))

# --------------------------------------------------------------------------------------------------------------- fixed design (see PART 1)
# (id, column, direction: +1 higher = agonist-like, -1 lower = agonist-like)
FIELDS: list[tuple[str, str, int]] = [
    ("F1", "geom_tip_depth_res1to3_A", +1),
    ("F1b", "geom_tip_depth_res1_A", +1),
    ("F2", "geom_tip_contact_fraction", +1),
    ("F3", "geom_tip_containment", +1),
    ("F4", "geom_n_tmd_residues_contacted", +1),
    ("F5", "geom_tip_contact_fraction_measured_function", +1),
    ("F6", "geom_tip_contact_fraction_observed_contact", +1),
    ("F7", "geom_tanimoto_native_tip", +1),
    ("F8", "geom_tanimoto_native_tmd", +1),
    ("F9", "geom_is_dual", +1),
    ("F10", "geom_orientation_angle_deg", -1),
]
FIELD_COL = {f: c for f, c, _ in FIELDS}
FIELD_DIR = {f: d for f, _, d in FIELDS}
CONTEXT_COLS = ["geom_n_ecd_residues_contacted", "geom_tanimoto_native_ecd", "geom_region_fill", "pred_iptm"]

FULL_IDS = ["CTRL-GLP1-7-36NH2", "CTRL-GLP1-7-37", "CTRL-EXENDIN4"]
PARTIAL_IDS = ["CTRL-GLP1-9-36NH2"]
ANTAG_IDS = ["CTRL-EXENDIN9-39"]
OTHER_IDS = ["CTRL-OXM", "CTRL-GLUCAGON", "CTRL-EXENDIN-P5", "CTRL-LIXISENATIDE"]
CLASS_OF = {**{i: "FULL" for i in FULL_IDS}, **{i: "PARTIAL" for i in PARTIAL_IDS}, **{i: "ANTAGONIST" for i in ANTAG_IDS}, **{i: "OTHER" for i in OTHER_IDS}}

MODELS_PRINCIPAL = ["6X18_active", "7KI0_active", "7S1M_active"]
MODELS_OTHER_CONSTRUCT = ["7RGP_active"]
SCENARIOS = ["mature", "met_extended", "tag_adaptyv_cterm", "tag_adaptyv_cterm_met"]
PREDICTORS = ["boltz2", "af2"]               # controls-table names; the ledger calls AF2 'af2_multimer_v3'
LEDGER_PRED = {"boltz2": "boltz2", "af2": "af2_multimer_v3"}
PRIMARY = {"boltz2": ("6X18_active", "mature"), "af2": ("6X18_active", "mature")}

# natives (PART 1, P3.4)
NAT_FULL = ["6X18", "7DUQ", "6VCB", "7LLL"]
NAT_FULL_SENS = ["7S1M"]
NAT_PARTIAL = ["9IVG", "9IVM", "9NT8"]
NAT_ANTAG = ["3C5T"]

PREREG_START = "# PART 1. PREREGISTRATION"
PREREG_END = "<!-- END OF PREREGISTRATION -->"


# ------------------------------------------------------------------------------------------------------------------------------- pure statistics
def signed(x: Sequence[float] | np.ndarray, direction: int) -> np.ndarray:
    """Sign-flip so that 'higher' always means 'agonist-like' (direction -1 fields such as the orientation angle)."""
    return np.asarray(x, dtype=float) * (1 if direction >= 0 else -1)


def finite(x: Iterable[float]) -> np.ndarray:
    a = np.asarray(list(x), dtype=float)
    return a[np.isfinite(a)]


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float | None:
    """P(x > y) - P(x < y) over all pairs (ties count zero); None if either side is empty."""
    x, y = finite(x), finite(y)
    if len(x) == 0 or len(y) == 0:
        return None
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))


def gap(full: Sequence[float], non: Sequence[float]) -> float | None:
    """min(full) - max(non) in the already sign-adjusted space. > 0: every full unit is on the agonist-like side of every non-agonist unit."""
    f, n = finite(full), finite(non)
    if len(f) == 0 or len(n) == 0:
        return None
    return float(f.min() - n.max())


def exact_perm_p(full: Sequence[float], non: Sequence[float]) -> tuple[float | None, float | None]:
    """One-sided exact permutation p (rank-sum of the FULL units, average ranks for ties, all C(n,k) label assignments) and the minimum attainable p = 1/C(n,k).
    The replication unit is the control sequence (or the deposited complex), never the predicted sample."""
    f, n = finite(full), finite(non)
    k, m = len(f), len(n)
    if k == 0 or m == 0:
        return None, None
    allv = np.concatenate([f, n])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_vals = allv[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    obs = ranks[:k].sum()
    ge = 0
    tot = 0
    for idx in combinations(range(len(allv)), k):
        tot += 1
        if ranks[list(idx)].sum() >= obs - 1e-9:
            ge += 1
    return ge / tot, 1.0 / comb(k + m, k)


def loo_threshold(values: Sequence[float], is_full: Sequence[bool], names: Sequence[str] | None = None) -> dict[str, Any]:
    """Leave-one-unit-out transfer of a midpoint threshold (higher = agonist-like). In each fold t = midpoint(min(FULL training), max(not-FULL training)) when the training
    set is separated (min FULL > max not-FULL), otherwise the fold has no separating threshold and counts as failed. The held-out unit is called FULL if value > t.
    Units with a non-finite value are dropped first. failed_folds / misclassified are returned as unit names (positions if no names are given)."""
    v = np.asarray(values, dtype=float)
    lab = np.asarray(is_full, dtype=bool)
    nm = list(names) if names is not None else [str(i) for i in range(len(v))]
    ok = np.isfinite(v)
    v, lab = v[ok], lab[ok]
    nm = [x for x, o in zip(nm, ok) if o]
    n = len(v)
    correct = 0
    failed: list[str] = []
    wrong: list[str] = []
    for i in range(n):
        tr = np.ones(n, bool)
        tr[i] = False
        f_tr, n_tr = v[tr & lab], v[tr & ~lab]
        if len(f_tr) == 0 or len(n_tr) == 0 or f_tr.min() <= n_tr.max():
            failed.append(nm[i])
            continue
        t = (f_tr.min() + n_tr.max()) / 2
        pred_full = v[i] > t
        if pred_full == lab[i]:
            correct += 1
        else:
            wrong.append(nm[i])
    return {"correct": correct, "total": n, "failed_folds": failed, "misclassified": wrong}


def interval(x: Sequence[float]) -> tuple[float, float] | None:
    a = finite(x)
    return (float(a.min()), float(a.max())) if len(a) else None


def position_label(v: float | None, F: tuple[float, float] | None, P: tuple[float, float] | None, A: tuple[float, float] | None) -> str:
    """Descriptive position of a (sign-adjusted, higher = agonist-like) candidate value relative to the observed control ranges F (full agonists), P (partial), A (antagonist)
    (PART 1, P7): in_or_above_full (v >= F_lo; flag also_in_partial_range if v <= P_hi), in_partial_range (P_lo <= v <= P_hi, v < F_lo), between_partial_and_full (P_hi < v < F_lo),
    below_partial_range (v < P_lo; flag also_in_antagonist_range). Added AFTER the first results (documented deviation D1): flag above_full_max when v > F_hi.
    Not a threshold, not a pass/fail, not a score."""
    if v is None or not np.isfinite(v):
        return "not_evaluable"
    if F is None or P is None:
        return "no_reference"
    flags = []
    if v >= F[0]:
        lab = "in_or_above_full"
        if v > F[1]:
            flags.append("above_full_max")      # POST-HOC annotation (not in the preregistered label set): the preregistered label merges 'inside' and 'beyond' the full-agonist range
        if v <= P[1]:
            flags.append("also_in_partial_range")
    elif P[0] <= v <= P[1]:
        lab = "in_partial_range"
    elif v > P[1]:
        lab = "between_partial_and_full"
    else:
        lab = "below_partial_range"
        if A is not None and A[0] <= v <= A[1]:
            flags.append("also_in_antagonist_range")
    return lab + ("+" + "+".join(flags) if flags else "")


# ------------------------------------------------------------------------------------------------------------------------------- control tables
def load_controls(root: Path = ROOT) -> pd.DataFrame:
    a = pd.read_csv(root / "runs/20261013_controls_001/controls/results_structures.tsv", sep="\t", low_memory=False)
    b = pd.read_csv(root / "runs/20261015_controls_001/controls/results_structures.tsv", sep="\t", low_memory=False)
    a["table_source"], b["table_source"] = "frozen_benchmark", "terminal_extension"
    cols = [c for c in a.columns if c in b.columns]
    d = pd.concat([a[cols + ["table_source"]], b[cols + ["table_source"]]], ignore_index=True)
    dup = d.duplicated(["prediction_id"], keep=False)
    if dup.any():
        # the frozen benchmark documents duplicate prediction ids from benchmark tasks; keep the last (the ledger rule) but count them
        n_dup = int(dup.sum())
        d = d.drop_duplicates(["prediction_id"], keep="last")
        d.attrs["n_duplicate_prediction_rows_dropped"] = n_dup
    d = d[d.receptor_model_id.isin(MODELS_PRINCIPAL + MODELS_OTHER_CONSTRUCT) & d.terminal_scenario.isin(SCENARIOS) & d.predictor.isin(PREDICTORS)].copy()
    d["geom_is_dual"] = np.where(d.geom_contact_class.isna(), np.nan, (d.geom_contact_class == "dual").astype(float))
    d["cls"] = d.binder_id.map(CLASS_OF)
    d.loc[d.kind.eq("decoy"), "cls"] = "DECOY"
    return d


def construct_group(model: str) -> str:
    return "principal_construct" if model in MODELS_PRINCIPAL else "other_construct_7RGP"


def af2_domain(af2_criteria: dict, model: str, scenario: str) -> str:
    key = f"{model}|{scenario}"
    return af2_criteria.get(key, {}).get("status", "no_entry")


def load_af2_status(root: Path = ROOT) -> dict:
    import yaml
    y = yaml.safe_load((root / "configs/predictor_criteria.yaml").read_text())
    return y["predictors"]["af2_multimer_v3"]["conditions"]


def control_level(df: pd.DataFrame, col: str, predictor: str) -> dict[str, float]:
    """One value per control sequence in ONE stratum: Boltz-2 = median over seeds of the seed medians (seed share for the dual indicator); AF2 = median over the 5 models."""
    out: dict[str, float] = {}
    for b, g in df.groupby("binder_id"):
        v = g[["seed", col]].dropna(subset=[col])
        if v.empty:
            out[b] = float("nan")
        elif predictor == "boltz2":
            out[b] = float(v.groupby("seed")[col].median().median())
        else:
            out[b] = float(v[col].median())
    return out


def stratum_frame(d: pd.DataFrame, predictor: str, model: str, scenario: str) -> pd.DataFrame:
    s = d[(d.predictor == predictor) & (d.receptor_model_id == model) & (d.terminal_scenario == scenario)]
    # guard: a stratum is one (predictor, model, scenario); mixing is a bug
    assert s[["predictor", "receptor_model_id", "terminal_scenario"]].drop_duplicates().shape[0] <= 1
    return s


def compare_rows(strat: pd.DataFrame, predictor: str, model: str, scenario: str, domain: str, rank0_only: bool = False) -> list[dict]:
    rows: list[dict] = []
    sd = strat[strat["rank"].eq(0)] if rank0_only else strat     # sensitivity: only the top-ranked sample of each seed (what the pipeline carries forward)
    for fid, col, direction in FIELDS:
        cl = control_level(sd, col, predictor)
        full_u = signed([cl.get(i, np.nan) for i in FULL_IDS], direction)
        part_u = signed([cl.get(i, np.nan) for i in PARTIAL_IDS], direction)
        ant_u = signed([cl.get(i, np.nan) for i in ANTAG_IDS], direction)
        sv = {k: signed(sd[sd.binder_id.isin(ids)][col].to_numpy(float), direction) for k, ids in
              (("FULL", FULL_IDS), ("PARTIAL", PARTIAL_IDS), ("ANTAGONIST", ANTAG_IDS))}
        for cmp_name, non_u, non_s, non_ids in (
                ("C1_full_vs_partial", part_u, sv["PARTIAL"], PARTIAL_IDS),
                ("C2_full_vs_antagonist", ant_u, sv["ANTAGONIST"], ANTAG_IDS),
                ("C3_full_vs_partial_or_antagonist", np.concatenate([part_u, ant_u]), np.concatenate([sv["PARTIAL"], sv["ANTAGONIST"]]), PARTIAL_IDS + ANTAG_IDS)):
            fu, nu = finite(full_u), finite(non_u)
            p, pmin = exact_perm_p(fu, nu)
            ids = FULL_IDS + non_ids
            vals = [cl.get(i, np.nan) for i in ids]
            vals_s = signed(vals, direction)
            loo = loo_threshold(vals_s, [i in FULL_IDS for i in ids], names=ids)
            fs, ns = finite(sv["FULL"]), finite(non_s)
            rows.append({
                "predictor": predictor, "receptor_model": model, "scenario": scenario, "construct_group": construct_group(model),
                "af2_domain_status": domain if predictor == "af2" else "n/a", "sample_set": "rank0_only" if rank0_only else "all_structures",
                "field": fid, "column": col, "direction": "higher" if direction > 0 else "lower", "comparison": cmp_name,
                "n_full_units": len(fu), "n_non_units": len(nu),
                "full_unit_values_raw": ";".join(f"{i}={cl.get(i, float('nan')):.4g}" for i in FULL_IDS),
                "non_unit_values_raw": ";".join(f"{i}={cl.get(i, float('nan')):.4g}" for i in non_ids),
                "full_unit_min_signed": None if len(fu) == 0 else float(fu.min()), "full_unit_median_signed": None if len(fu) == 0 else float(np.median(fu)),
                "non_unit_max_signed": None if len(nu) == 0 else float(nu.max()),
                "gap_unit_signed": gap(fu, nu), "cliff_unit": cliffs_delta(fu, nu), "p_exact_unit": p, "p_min_attainable": pmin,
                "n_full_struct": len(fs), "n_non_struct": len(ns),
                "full_struct_min_signed": None if len(fs) == 0 else float(fs.min()), "full_struct_max_signed": None if len(fs) == 0 else float(fs.max()),
                "non_struct_min_signed": None if len(ns) == 0 else float(ns.min()), "non_struct_max_signed": None if len(ns) == 0 else float(ns.max()),
                "gap_struct_signed": gap(fs, ns), "cliff_struct": cliffs_delta(fs, ns),
                "loso_correct": loo["correct"], "loso_total": loo["total"],
                "loso_failed_folds": ",".join(loo["failed_folds"]), "loso_misclassified_units": ",".join(loo["misclassified"]),
            })
    return rows


def class_value_rows(strat: pd.DataFrame, predictor: str, model: str, scenario: str) -> list[dict]:
    """Per control, per field: control-level value and the structure-level min/median/max (raw units). Includes OTHER controls and decoys (descriptive)."""
    rows = []
    for fid, col, _ in FIELDS:
        cl = control_level(strat, col, predictor)
        for b, g in strat.groupby("binder_id"):
            v = finite(g[col].to_numpy(float))
            rows.append({"predictor": predictor, "receptor_model": model, "scenario": scenario, "field": fid, "binder_id": b, "class": g.cls.iloc[0],
                         "n_struct": len(v), "control_level": cl.get(b), "struct_min": None if len(v) == 0 else float(v.min()),
                         "struct_median": None if len(v) == 0 else float(np.median(v)), "struct_max": None if len(v) == 0 else float(v.max())})
    return rows


def reference_intervals(strat: pd.DataFrame, predictor: str, use: str = "structure") -> dict[str, dict[str, tuple[float, float] | None]]:
    """Per field, sign-adjusted class intervals F (3 full agonists), P (partial), A (antagonist): structure level (preregistered) or control-level (post-hoc sensitivity)."""
    out = {}
    for fid, col, direction in FIELDS:
        iv = {}
        for k, ids in (("F", FULL_IDS), ("P", PARTIAL_IDS), ("A", ANTAG_IDS)):
            if use == "structure":
                vals = signed(strat[strat.binder_id.isin(ids)][col].to_numpy(float), direction)
            else:
                cl = control_level(strat[strat.binder_id.isin(ids)], col, predictor)
                vals = signed([cl.get(i, np.nan) for i in ids], direction)
            iv[k] = interval(vals)
        out[fid] = iv
    return out


# ------------------------------------------------------------------------------------------------------------------------------- natives
def load_natives(root: Path = ROOT) -> pd.DataFrame:
    base = root / "runs/20261013_controls_001/controls/geometry/experimental_natives"
    g = pd.read_csv(base / "geom_structures.tsv", sep="\t", low_memory=False)
    m = pd.read_csv(base / "manifest.tsv", sep="\t")
    d = g.merge(m[["prediction_id", "control_id", "pdb_id", "ref_role", "functional_class", "tier", "peptide_observed_runs", "receptor_chain", "designed_chain", "structure_path"]],
                on="prediction_id", how="left", suffixes=("", "_m"))
    d["geom_is_dual"] = np.where(d.geom_contact_class.isna(), np.nan, (d.geom_contact_class == "dual").astype(float))
    def cls(r):
        if r.pdb_id in NAT_FULL:
            return "FULL"
        if r.pdb_id in NAT_FULL_SENS:
            return "FULL_SENS"
        if r.pdb_id in NAT_PARTIAL:
            return "PARTIAL"
        if r.pdb_id in NAT_ANTAG:
            return "ANTAGONIST"
        return "OTHER"
    d["cls"] = d.apply(cls, axis=1)
    return d


def native_rows(nat: pd.DataFrame) -> list[dict]:
    rows = []
    for sens, full_ids in (("core_full_natives_n4", NAT_FULL), ("plus_7S1M_n5", NAT_FULL + NAT_FULL_SENS)):
        for fid, col, direction in FIELDS:
            raw = dict(zip(nat.pdb_id, nat[col].astype(float)))
            val = {k: float(signed([x], direction)[0]) for k, x in raw.items()}
            fu = finite([val[i] for i in full_ids])
            pu = finite([val[i] for i in NAT_PARTIAL])
            au = finite([val[i] for i in NAT_ANTAG])
            for cname, non, non_ids in (("C1_full_vs_partial", pu, NAT_PARTIAL), ("C2_full_vs_antagonist", au, NAT_ANTAG),
                                        ("C3_full_vs_partial_or_antagonist", np.concatenate([pu, au]), NAT_PARTIAL + NAT_ANTAG)):
                p, pmin = exact_perm_p(fu, non)
                ids = full_ids + non_ids
                loo = loo_threshold([val[i] for i in ids], [i in full_ids for i in ids], names=ids)
                rows.append({"sensitivity": sens, "field": fid, "column": col, "direction": "higher" if direction > 0 else "lower", "comparison": cname,
                             "n_full": len(fu), "n_non": len(non), "n_non_defined_of": len(non_ids),
                             "full_values_raw": ";".join(f"{i}={raw[i]:.4g}" for i in full_ids),
                             "non_values_raw": ";".join(f"{i}={raw[i]:.4g}" for i in non_ids),
                             "gap_signed": gap(fu, non), "cliff": cliffs_delta(fu, non), "p_exact": p, "p_min_attainable": pmin,
                             "loco_correct": loo["correct"], "loco_total": loo["total"], "loco_failed_folds": ",".join(loo["failed_folds"]),
                             "loco_misclassified": ",".join(loo["misclassified"])})
    return rows


# ------------------------------------------------------------------------------------------------------------------------------- register-matched
# literature residue number of the FIRST residue of each control peptide (GLP-1 numbering for GLP-1 peptides, exendin-4 numbering for exendin peptides)
FIRST_RESNO = {"CTRL-GLP1-7-36NH2": 7, "CTRL-GLP1-7-37": 7, "CTRL-GLP1-9-36NH2": 9, "CTRL-EXENDIN4": 1, "CTRL-EXENDIN9-39": 9}
FAMILY = {"CTRL-GLP1-7-36NH2": "GLP1", "CTRL-GLP1-7-37": "GLP1", "CTRL-GLP1-9-36NH2": "GLP1", "CTRL-EXENDIN4": "EX4", "CTRL-EXENDIN9-39": "EX4"}
PAIRS = [  # (truncated T, full-length F, GLP-1 residue numbers matched (for exendin pairs: exendin-4 residue numbers))
    ("CTRL-GLP1-9-36NH2", "CTRL-GLP1-7-36NH2", (9, 10, 11), "GLP1"),
    ("CTRL-GLP1-9-36NH2", "CTRL-GLP1-7-37", (9, 10, 11), "GLP1"),
    ("CTRL-GLP1-9-36NH2", "CTRL-EXENDIN4", (9, 10, 11), "GLP1"),   # GLP-1 residue k = exendin-4 residue k - 6
    ("CTRL-EXENDIN9-39", "CTRL-EXENDIN4", (9, 10, 11), "EX4"),
]


def resno_in(control: str, glp1_or_ex4_resno: int, numbering: str) -> int:
    """Literature residue number of `control` that corresponds to the given residue number of the pair's numbering system."""
    fam = FAMILY[control]
    if numbering == "GLP1":
        return glp1_or_ex4_resno if fam == "GLP1" else glp1_or_ex4_resno - 6
    return glp1_or_ex4_resno          # exendin numbering used for both members of an exendin pair


def residue_depth_profile(structure_path: str, rec_chain: str, des_chain: str, ref_id: str, first: int | None, last: int | None):
    """Per-residue C-alpha depth (A, positive = into the bundle, OPM slab top) of the designed chain in the reference frame + the geometry module's own res1-3 value."""
    from glp1r_design import geometry as G
    P = G.load_params()
    ref = G.get_reference(ref_id)
    cx = G.load_complex(structure_path, rec_chain, des_chain, reference=ref, receptor_numbering="auto", params=P, design_first_residue=first, design_last_residue=last)
    res = G.measure_structure(cx, ref, P, membrane=False, chemistry=False, backbone=False, want_detail=False)
    ca = res.designed_ca_ref
    if ca is None:
        return None, res.record
    return np.asarray(ref.depth(ca, P), dtype=float), res.record


def register_predicted(d: pd.DataFrame) -> tuple[list[dict], dict]:
    """Boltz-2 6X18 mature, all 25 samples per control: depth of matched residues; returns pair rows and an integrity summary."""
    s = d[(d.predictor == "boltz2") & (d.receptor_model_id == "6X18_active") & (d.terminal_scenario == "mature") & d.binder_id.isin(list(FIRST_RESNO))]
    prof: dict[tuple[str, str, int], np.ndarray] = {}
    meta = {}
    maxdiff = 0.0
    n_ok = 0
    for r in s.itertuples():
        dep, rec = residue_depth_profile(r.structure_path, r.receptor_chain, r.designed_chain, "6X18_active", int(r.design_first_residue), int(r.design_last_residue))
        if dep is None:
            continue
        stored = r.geom_tip_depth_res1to3_A
        if np.isfinite(stored):
            maxdiff = max(maxdiff, abs(float(np.nanmean(dep[:3])) - float(stored)))
            n_ok += 1
        prof[(r.binder_id, r.seed, r.sample)] = dep
        meta[(r.binder_id, r.seed, r.sample)] = int(r.seed)
    return prof, {"n_structures_measured": len(prof), "n_cross_checked_against_stored_res1to3": n_ok, "max_abs_diff_vs_stored_res1to3_A": maxdiff}


def matched_depth(profile: np.ndarray, control: str, resnos: Sequence[int], numbering: str) -> float:
    first = FIRST_RESNO[control]
    idx = [resno_in(control, r, numbering) - first for r in resnos]
    if min(idx) < 0 or max(idx) >= len(profile):
        return float("nan")
    return float(np.nanmean(profile[idx]))


def register_rows_predicted(prof: dict) -> list[dict]:
    rows = []
    by_ctrl: dict[str, dict] = {}
    for (b, seed, sample), dep in prof.items():
        by_ctrl.setdefault(b, {}).setdefault(seed, []).append(dep)
    def level(control: str, resnos, numbering, tip_only=False):
        vals_seed = []
        allv = []
        for seed, deps in by_ctrl[control].items():
            if tip_only:
                v = [float(np.nanmean(x[:3])) for x in deps]
            else:
                v = [matched_depth(x, control, resnos, numbering) for x in deps]
            allv += v
            vals_seed.append(np.nanmedian(v))
        return float(np.nanmedian(vals_seed)), (float(np.nanmin(allv)), float(np.nanmax(allv)))
    for T, Fc, resnos, numbering in PAIRS:
        t_match, t_rng = level(T, resnos, numbering)
        f_match, f_rng = level(Fc, resnos, numbering)
        t_tip, t_tr = level(T, None, numbering, tip_only=True)
        f_tip, f_tr = level(Fc, None, numbering, tip_only=True)
        rows.append({"source": "predicted_Boltz2_6X18_mature_25_samples", "truncated": T, "full_length": Fc, "numbering": numbering,
                     "matched_resnos": "-".join(map(str, (resnos[0], resnos[-1]))),
                     "depth_T_matched_A": t_match, "depth_T_matched_range": f"{t_rng[0]:.2f}..{t_rng[1]:.2f}",
                     "depth_F_matched_A": f_match, "depth_F_matched_range": f"{f_rng[0]:.2f}..{f_rng[1]:.2f}",
                     "d_match_A": t_match - f_match,
                     "depth_T_tip_res1to3_A": t_tip, "depth_F_tip_res1to3_A": f_tip, "d_tip_A": t_tip - f_tip,
                     "ratio_abs_dmatch_over_abs_dtip": (abs(t_match - f_match) / abs(t_tip - f_tip)) if t_tip != f_tip else None})
    return rows


def register_natives(nat: pd.DataFrame) -> tuple[list[dict], dict]:
    prof = {}
    maxdiff, n_ok = 0.0, 0
    first_no = {}
    for r in nat.itertuples():
        if r.pdb_id not in NAT_FULL + NAT_PARTIAL + NAT_FULL_SENS:
            continue
        runs = json.loads(r.peptide_observed_runs)
        if len(runs) != 1:
            continue
        dep, rec = residue_depth_profile(r.structure_path, r.receptor_chain, r.designed_chain, "6X18_active", None, None)
        if dep is None:
            continue
        if len(dep) != runs[0][1] - runs[0][0] + 1:
            continue
        prof[r.pdb_id] = dep
        first_no[r.pdb_id] = runs[0][0]
        if np.isfinite(r.geom_tip_depth_res1to3_A):
            maxdiff = max(maxdiff, abs(float(np.nanmean(dep[:3])) - float(r.geom_tip_depth_res1to3_A)))
            n_ok += 1
    ctrl_of = dict(zip(nat.pdb_id, nat.control_id))
    def matched(pdb, resnos, numbering):
        fam = FAMILY[ctrl_of[pdb]]
        idx = [(resno_in(ctrl_of[pdb], r, numbering)) - first_no[pdb] for r in resnos]
        if min(idx) < 0 or max(idx) >= len(prof[pdb]):
            return float("nan")
        return float(np.nanmean(prof[pdb][idx]))
    rows = []
    for T_ctrl, F_ctrl, resnos, numbering in PAIRS:
        Ts = [p for p in NAT_PARTIAL if p in prof and ctrl_of[p] == T_ctrl]
        Fs = [p for p in NAT_FULL if p in prof and ctrl_of[p] == F_ctrl]
        if T_ctrl == "CTRL-EXENDIN9-39" or not Ts or not Fs:
            continue
        for t in Ts:
            for f in Fs:
                tm, fm = matched(t, resnos, numbering), matched(f, resnos, numbering)
                tt, ft = float(np.nanmean(prof[t][:3])), float(np.nanmean(prof[f][:3]))
                rows.append({"source": "deposited_complexes", "truncated": T_ctrl, "T_pdb": t, "full_length": F_ctrl, "F_pdb": f, "numbering": numbering,
                             "matched_resnos": f"{resnos[0]}-{resnos[-1]}", "depth_T_matched_A": tm, "depth_F_matched_A": fm, "d_match_A": tm - fm,
                             "depth_T_tip_res1to3_A": tt, "depth_F_tip_res1to3_A": ft, "d_tip_A": tt - ft,
                             "ratio_abs_dmatch_over_abs_dtip": (abs(tm - fm) / abs(tt - ft)) if tt != ft else None})
    return rows, {"n_complexes_profiled": len(prof), "n_cross_checked_against_stored_res1to3": n_ok, "max_abs_diff_vs_stored_res1to3_A": maxdiff}


# ------------------------------------------------------------------------------------------------------------------------------- candidates
CAND_STRATA = [(p, m, s) for p in PREDICTORS for m in MODELS_PRINCIPAL + MODELS_OTHER_CONSTRUCT for s in SCENARIOS]


def freeze_pool(root: Path, out: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rk = pd.read_parquet(root / "ledger/rank_autopilot/ranking.parquet")
    cand = pd.read_parquet(root / "ledger/candidates.parquet", columns=["cand_id", "sequence", "id_family", "nov_eligibility_review", "gen_recipe_id"])
    pred = pd.read_parquet(root / "ledger/predictions.parquet")
    pool_ids = rk.loc[rk.rank_evidence_depth.eq("complete"), "cand_id"].tolist()
    draft_ids = pd.read_csv(root / "tmp/draft_mm_rb0.tsv", sep="\t").cand_id.tolist()
    keep = sorted(set(pool_ids) | set(draft_ids))
    rcols = ["cand_id", "rank_position", "rank_status", "rank_evidence_depth", "rev_terminal_robustness", "rev_terminal_second_predictor", "rev_eligibility_review"]
    rk_s = rk[rk.cand_id.isin(keep)][[c for c in rcols if c in rk.columns]].copy()
    wanted = ["prediction_id", "cand_id", "predictor", "model_id", "terminal_scenario", "template_mode", "seed", "status", "pred_sample_selection", "geom_contact_class"]
    wanted += [FIELD_COL[f] for f in FIELD_COL if f != "F9"] + CONTEXT_COLS
    cols = [c for c in dict.fromkeys(wanted) if c in pred.columns]
    pr = pred[pred.cand_id.isin(keep) & pred.status.eq("ok") & pred.template_mode.eq("receptor_template_only")][cols].copy()
    pr["geom_is_dual"] = np.where(pr.geom_contact_class.isna(), np.nan, (pr.geom_contact_class == "dual").astype(float))
    meta = {
        "ranking_sha256": hashlib.sha256((root / "ledger/rank_autopilot/ranking.parquet").read_bytes()).hexdigest(),
        "ranking_mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime((root / "ledger/rank_autopilot/ranking.parquet").stat().st_mtime)),
        "predictions_sha256": hashlib.sha256((root / "ledger/predictions.parquet").read_bytes()).hexdigest(),
        "predictions_mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime((root / "ledger/predictions.parquet").stat().st_mtime)),
        "n_pool_depth_complete": len(pool_ids), "n_draft": len(draft_ids), "n_draft_in_pool": len(set(draft_ids) & set(pool_ids)), "n_prediction_rows_used": len(pr),
        "draft_ids": draft_ids, "pool_ids": pool_ids}
    rk_s = rk_s.merge(cand, on="cand_id", how="left")
    rk_s["in_draft15"] = rk_s.cand_id.isin(draft_ids)
    rk_s["in_depth_complete_pool"] = rk_s.cand_id.isin(pool_ids)
    rk_s["draft_position"] = rk_s.cand_id.map({c: i + 1 for i, c in enumerate(draft_ids)})
    rk_s.to_parquet(out / "snapshot_candidates.parquet", index=False)
    pr.to_parquet(out / "snapshot_predictions.parquet", index=False)
    meta["snapshot_candidates_sha256"] = hashlib.sha256((out / "snapshot_candidates.parquet").read_bytes()).hexdigest()
    meta["snapshot_predictions_sha256"] = hashlib.sha256((out / "snapshot_predictions.parquet").read_bytes()).hexdigest()
    return rk_s, pr, meta


def candidate_rows(rk: pd.DataFrame, pr: pd.DataFrame, ctrl: pd.DataFrame, nat: pd.DataFrame, af2_status: dict) -> list[dict]:
    rows: list[dict] = []
    # control reference intervals per stratum
    ref_struct, ref_ctrl = {}, {}
    for (p, m, s) in CAND_STRATA:
        st = stratum_frame(ctrl, p, m, s)
        ref_struct[(p, m, s)] = reference_intervals(st, p, "structure")
        ref_ctrl[(p, m, s)] = reference_intervals(st, p, "control")
    # native intervals (6X18 frame, primary strata only)
    nat_iv = {}
    for fid, col, direction in FIELDS:
        nat_iv[fid] = {"F": interval(signed(nat[nat.pdb_id.isin(NAT_FULL)][col].to_numpy(float), direction)),
                       "P": interval(signed(nat[nat.pdb_id.isin(NAT_PARTIAL)][col].to_numpy(float), direction)), "A": None}
    for (p, m, s) in CAND_STRATA:
        lp = LEDGER_PRED[p]
        sub = pr[(pr.predictor == lp) & (pr.model_id == m) & (pr.terminal_scenario == s)]
        dom = af2_status.get(f"{m}|{s}", {}).get("status", "no_entry") if p == "af2" else "n/a"
        interpretable = (p == "boltz2") or dom in ("calibrated", "domain_only")
        grp = {c: g for c, g in sub.groupby("cand_id")}
        for r in rk.itertuples():
            g = grp.get(r.cand_id)
            row = {"cand_id": r.cand_id, "draft_position": r.draft_position if r.in_draft15 else None, "in_draft15": bool(r.in_draft15),
                   "in_depth_complete_pool": bool(r.in_depth_complete_pool), "rank_position": r.rank_position, "novelty_review": r.nov_eligibility_review,
                   "boltz2_terminal_class": r.rev_terminal_robustness, "af2_terminal_class": r.rev_terminal_second_predictor, "family": r.id_family,
                   "length": len(r.sequence) if isinstance(r.sequence, str) else None,
                   "predictor": p, "receptor_model": m, "scenario": s, "construct_group": construct_group(m), "af2_domain_status": dom,
                   "interpretable_stratum": interpretable, "n_structures": 0 if g is None else len(g)}
            for fid, col, direction in FIELDS:
                v = np.nan if g is None else (float(np.nanmedian(g[col].to_numpy(float))) if np.isfinite(g[col].to_numpy(float)).any() else np.nan)
                row[f"{fid}"] = v
                if not interpretable:
                    row[f"{fid}_pos_ctrl"] = "af2_outside_domain" if p == "af2" else "not_evaluable"
                    row[f"{fid}_pos_ctrl_ctrllevel"] = row[f"{fid}_pos_ctrl"]
                else:
                    sv = None if not np.isfinite(v) else float(signed([v], direction)[0])
                    iv = ref_struct[(p, m, s)][fid]
                    row[f"{fid}_pos_ctrl"] = position_label(sv, iv["F"], iv["P"], iv["A"])
                    iv2 = ref_ctrl[(p, m, s)][fid]
                    row[f"{fid}_pos_ctrl_ctrllevel"] = position_label(sv, iv2["F"], iv2["P"], iv2["A"])
                if (m, s) == ("6X18_active", "mature") and interpretable:
                    sv = None if not np.isfinite(v) else float(signed([v], direction)[0])
                    row[f"{fid}_pos_native"] = position_label(sv, nat_iv[fid]["F"], nat_iv[fid]["P"], None)
                else:
                    row[f"{fid}_pos_native"] = ""
            for col in CONTEXT_COLS:
                if col in sub.columns:
                    row[col] = np.nan if g is None else float(np.nanmedian(g[col].to_numpy(float))) if np.isfinite(g[col].to_numpy(float)).any() else np.nan
            rows.append(row)
    return rows


BASE_LABELS = ["in_or_above_full", "in_partial_range", "between_partial_and_full", "below_partial_range", "not_evaluable"]


def pool_summary(cand: pd.DataFrame) -> pd.DataFrame:
    """Descriptive distribution of every field and counts of position labels in the PRIMARY strata (6X18_active, mature), per candidate group. Counts per label and field only:
    no per-candidate aggregate, no ranking."""
    rows = []
    groups = {"draft15": cand.in_draft15, "depth_complete_pool": cand.in_depth_complete_pool,
              "depth_complete_pool_novelty_cleared": cand.in_depth_complete_pool & cand.novelty_review.eq("computational_review_cleared")}
    for gname, mask in groups.items():
        for p in PREDICTORS:
            q = cand[mask & (cand.predictor == p) & (cand.receptor_model == "6X18_active") & (cand.scenario == "mature")]
            for fid, col, direction in FIELDS:
                v = finite(q[fid].to_numpy(float))
                row = {"group": gname, "predictor": p, "field": fid, "n_candidates": len(q), "n_defined": len(v)}
                if len(v):
                    row.update({"min": v.min(), "p25": np.percentile(v, 25), "median": np.median(v), "p75": np.percentile(v, 75), "max": v.max()})
                for kind in ("pos_ctrl", "pos_ctrl_ctrllevel", "pos_native"):
                    lab = q[f"{fid}_{kind}"].fillna("").astype(str)
                    for b in BASE_LABELS:
                        row[f"{kind}__{b}"] = int(lab.str.startswith(b).sum())
                    row[f"{kind}__above_full_max_flag"] = int(lab.str.contains("above_full_max").sum())
                    row[f"{kind}__other"] = int((~lab.str.startswith(tuple(BASE_LABELS)) & lab.ne("")).sum())
                rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------------------- run
def verify_prereg(root: Path) -> dict:
    t = (root / "reports/activation_discrimination.md").read_text()
    a = t.index("\n" + PREREG_START) + 1
    b = t.index("\n" + PREREG_END) + 1 + len(PREREG_END)
    h = hashlib.sha256(t[a:b].encode()).hexdigest()
    lock = (root / "tmp/actdisc/prereg_lock.txt").read_text().split("\n")
    want = lock[0].split()[-1]
    if h != want:
        raise SystemExit(f"PREREGISTRATION CHANGED: sha256 {h} != locked {want}; refusing to compute")
    return {"sha256": h, "lock_lines": lock[:3]}


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    df.to_csv(tmp, sep="\t", index=False, float_format="%.6g")
    os.replace(tmp, path)


def run(out: Path, root: Path = ROOT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    lock = verify_prereg(root)
    summary: dict[str, Any] = {"prereg": lock, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    af2_status = load_af2_status(root)
    ctrl = load_controls(root)
    summary["controls_structures"] = int(len(ctrl))
    summary["controls_duplicate_prediction_rows_dropped"] = ctrl.attrs.get("n_duplicate_prediction_rows_dropped", 0)
    summary["controls_sha256"] = {
        "frozen": hashlib.sha256((root / "runs/20261013_controls_001/controls/results_structures.tsv").read_bytes()).hexdigest(),
        "extension": hashlib.sha256((root / "runs/20261015_controls_001/controls/results_structures.tsv").read_bytes()).hexdigest()}
    # ---- (i) predicted controls
    stat_rows, val_rows = [], []
    for p in PREDICTORS:
        for m in MODELS_PRINCIPAL + MODELS_OTHER_CONSTRUCT:
            for s in SCENARIOS:
                st = stratum_frame(ctrl, p, m, s)
                if st.empty:
                    continue
                dom = af2_status.get(f"{m}|{s}", {}).get("status", "no_entry") if p == "af2" else "n/a"
                stat_rows += compare_rows(st, p, m, s, dom)
                if p == "boltz2":
                    stat_rows += compare_rows(st, p, m, s, dom, rank0_only=True)
                val_rows += class_value_rows(st, p, m, s)
    stats = pd.DataFrame(stat_rows)
    write_tsv(stats, out / "activation_discrimination_controls.tsv")
    write_tsv(pd.DataFrame(val_rows), out / "activation_discrimination_control_values.tsv")
    # ---- (ii) natives
    nat = load_natives(root)
    nrows = pd.DataFrame(native_rows(nat))
    write_tsv(nrows, out / "activation_discrimination_natives.tsv")
    nat_cols = ["pdb_id", "control_id", "cls", "functional_class", "geom_contact_class"] + [FIELD_COL[f] for f in FIELD_COL if f != "F9"] + ["geom_n_ecd_residues_contacted"]
    write_tsv(nat[nat_cols], out / "activation_discrimination_native_values.tsv")
    # ---- (iii) register-matched
    prof, integ = register_predicted(ctrl)
    reg = register_rows_predicted(prof)
    nat_reg, integ_n = register_natives(nat)
    regdf = pd.DataFrame(reg + nat_reg)
    write_tsv(regdf, out / "activation_discrimination_register.tsv")
    summary["register_integrity_predicted"] = integ
    summary["register_integrity_natives"] = integ_n
    # ---- candidates
    rk, pr, meta = freeze_pool(root, out)
    summary["pool"] = {k: v for k, v in meta.items() if k not in ("draft_ids", "pool_ids")}
    cand = pd.DataFrame(candidate_rows(rk, pr, ctrl, nat, af2_status))
    cols_front = ["cand_id", "draft_position", "in_draft15", "in_depth_complete_pool", "rank_position", "novelty_review", "boltz2_terminal_class", "af2_terminal_class", "family", "length",
                  "predictor", "receptor_model", "scenario", "construct_group", "af2_domain_status", "interpretable_stratum", "n_structures"]
    cand = cand[cols_front + [c for c in cand.columns if c not in cols_front]]
    write_tsv(cand[cand.in_draft15], out / "activation_features_draft15.tsv")
    write_tsv(cand, out / "activation_features_pool.tsv")
    # one row per draft candidate, primary strata
    prim = cand[(cand.receptor_model == "6X18_active") & (cand.scenario == "mature") & cand.in_draft15]
    wide = None
    for p in PREDICTORS:
        q = prim[prim.predictor == p].drop(columns=["predictor", "receptor_model", "scenario", "construct_group", "af2_domain_status", "interpretable_stratum"])
        keep = ["cand_id", "n_structures"] + [f for f, _, _ in FIELDS] + [f"{f}_pos_ctrl" for f, _, _ in FIELDS] + [f"{f}_pos_native" for f, _, _ in FIELDS] + CONTEXT_COLS
        q = q[[c for c in keep if c in q.columns]].rename(columns=lambda c: c if c == "cand_id" else f"{p}_6X18_mature_{c}")
        wide = q if wide is None else wide.merge(q, on="cand_id")
    ident = prim[prim.predictor == "boltz2"][["cand_id", "draft_position", "family", "length", "novelty_review", "boltz2_terminal_class", "af2_terminal_class"]]
    wide = ident.merge(wide, on="cand_id").sort_values("draft_position")
    write_tsv(wide, out / "activation_features_draft15_summary.tsv")
    write_tsv(pool_summary(cand), out / "activation_features_pool_summary.tsv")
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


INSTALL = {
    "activation_discrimination_controls.tsv": "reports/activation_discrimination_controls.tsv",
    "activation_discrimination_control_values.tsv": "reports/activation_discrimination_control_values.tsv",
    "activation_discrimination_natives.tsv": "reports/activation_discrimination_natives.tsv",
    "activation_discrimination_native_values.tsv": "reports/activation_discrimination_native_values.tsv",
    "activation_discrimination_register.tsv": "reports/activation_discrimination_register.tsv",
    "activation_features_draft15.tsv": "reports/activation_features_draft15.tsv",
    "activation_features_draft15_summary.tsv": "reports/activation_features_draft15_summary.tsv",
    "activation_features_pool.tsv": "reports/activation_features_pool.tsv",
    "activation_features_pool_summary.tsv": "reports/activation_features_pool_summary.tsv",
}


def install(out: Path, root: Path = ROOT) -> None:
    bk = root / "tmp/ev_backup"
    bk.mkdir(parents=True, exist_ok=True)
    for name, dest in INSTALL.items():
        src, dst = out / name, root / dest
        if not src.exists():
            raise SystemExit(f"missing output {src}")
        if dst.exists():
            shutil.copy2(dst, bk / (dst.name + f".{time.strftime('%Y%m%dT%H%M%S')}.bak"))
        tmp = dst.with_name(dst.name + ".part")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        print("installed", dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "install"])
    ap.add_argument("--out-dir", default=str(ROOT / "tmp/actdisc/out"))
    a = ap.parse_args()
    out = Path(a.out_dir)
    if a.cmd == "run":
        s = run(out)
        print(json.dumps({k: v for k, v in s.items() if k != "controls_sha256"}, indent=2, default=str))
    else:
        install(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

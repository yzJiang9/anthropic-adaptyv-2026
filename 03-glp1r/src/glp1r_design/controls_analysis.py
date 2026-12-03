"""Analysis half of the control benchmark: applies the PREREGISTERED rules of reports/control_benchmark_preregistration.md to the merged table written by
`controls_collect.collect` and renders reports/control_benchmark.md, results.json/.tsv and configs/thresholds_proposal.yaml.

No rule is chosen after looking at results: directions, contrasts, the fixture families and the label criteria are constants below that mirror the
preregistration (section numbers in comments). The functions are pure (DataFrame in, dict out) so that tests can run them on constructed tables."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from . import campaign, controls as C, controls_registry as CR, geometry as G, paths
from .common import atomic_write_json, atomic_write_text, get_logger, read_json, sha256_file, utc_now_iso

log = get_logger("glp1r.controls.analysis")

AGONISTS = ("CTRL-GLP1-7-36NH2", "CTRL-GLP1-7-37", "CTRL-EXENDIN4")          # prereg 7(c): full agonists on the agonist side of K1/K2
ANTAGONIST = "CTRL-EXENDIN9-39"
WEAK_PARTIAL = "CTRL-GLP1-9-36NH2"
NO_EXPECTATION = ("CTRL-OXM", "CTRL-GLUCAGON", "CTRL-LIXISENATIDE")             # reported descriptively, on neither side
OTHER_ACTIVE = ("7KI0_active", "7S1M_active", "7RGP_active")
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261013

# (column, family, direction up|down, short label). Directions are preregistered: "more consistent with the intended GLP-1-like pose / agonist hypothesis".
PRED_METRICS = [("pred_iptm", "up"), ("pred_ipsae_min", "up"), ("pred_ipae_b2r_mean", "down"), ("pred_complex_iplddt", "up"), ("pred_plddt_binder", "up"),
                ("pred_ptm", "up")]
GEOM_METRICS = [("geom_tip_contact_fraction", "up"), ("geom_tip_containment", "up"), ("geom_region_fill", "up"), ("geom_tip_depth_res1_A", "up"),
                ("geom_tip_depth_res1to3_A", "up"), ("geom_tip_mindist_median_A", "down"), ("geom_orientation_angle_deg", "down"),
                ("geom_n_tmd_residues_contacted", "up"), ("geom_n_ecd_residues_contacted", "up"), ("geom_mem_atoms_exterior_n", "down"),
                ("geom_n_severe_overlaps", "down"), ("geom_tanimoto_native_tip", "up"), ("geom_tanimoto_native_tmd", "up"),
                ("geomx_is_dual", "up"), ("geomx_forward", "up"), ("geomx_order_consistent", "up")]
DIRECTION = dict(PRED_METRICS + GEOM_METRICS)
FIXTURE_FAMILIES = {                                                            # prereg 7(b): family -> predicate on fixture_id
    "displaced_normal_ge10A": lambda f: bool(re.match(r"FIX-DISPLACED-NORMAL-(\d+)A", f)) and int(re.match(r"FIX-DISPLACED-NORMAL-(\d+)A", f).group(1)) >= 10,
    "displaced_lateral_ge10A": lambda f: bool(re.match(r"FIX-DISPLACED-LATERAL-(\d+)A", f)) and int(re.match(r"FIX-DISPLACED-LATERAL-(\d+)A", f).group(1)) >= 10,
    "reversed": lambda f: f.startswith("FIX-REVERSED"),
    "ecd_only": lambda f: f.startswith("FIX-ECDONLY"),
    "membrane_exterior": lambda f: f.startswith("FIX-MEMEXT"),
}


# ---------------------------------------------------------------------------------------------------------------- derived columns


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "geom_contact_class" in df:
        cc = df["geom_contact_class"]
        df["geomx_is_dual"] = np.where(cc.isna(), np.nan, (cc == "dual").astype(float))
    if "geom_reverse_orientation" in df:
        r = df["geom_reverse_orientation"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0, "true": 1.0, "false": 0.0})
        df["geomx_forward"] = 1.0 - r
    if "geom_order_consistent" in df:
        df["geomx_order_consistent"] = df["geom_order_consistent"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0, "true": 1.0, "false": 0.0})
    return df


def _sgn(direction: str) -> float:
    return 1.0 if direction == "up" else -1.0


# ---------------------------------------------------------------------------------------------------------------- replicate / control summaries


def rep_values(df: pd.DataFrame, metric: str) -> dict[str, dict[str, float]]:
    """binder -> {replicate -> median over samples of that replicate (NaN dropped; NaN if all NaN)}"""
    out: dict[str, dict[str, float]] = {}
    if metric not in df:
        return out
    for (b, r), g in df.groupby(["binder_id", "replicate"]):
        v = pd.to_numeric(g[metric], errors="coerce").dropna()
        out.setdefault(b, {})[r] = float(v.median()) if len(v) else float("nan")
    return out


def _iqr(x: Sequence[float]) -> float:
    a = np.array([v for v in x if v == v], dtype=float)
    return float(np.percentile(a, 75) - np.percentile(a, 25)) if len(a) >= 2 else float("nan")


def control_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    rv = rep_values(df, metric)
    rows = []
    for b, d in rv.items():
        vals = [v for v in d.values() if v == v]
        r0 = pd.to_numeric(df[(df.binder_id == b) & (df["rank"].astype(int) == 0)][metric], errors="coerce").dropna()
        rows.append({"binder_id": b, "n_replicates": len(d), "n_defined": len(vals), "value": float(np.median(vals)) if vals else float("nan"), "iqr": _iqr(vals),
                     "min": float(np.min(vals)) if vals else float("nan"), "max": float(np.max(vals)) if vals else float("nan"),
                     "rank0_median": float(r0.median()) if len(r0) else float("nan")})
    return pd.DataFrame(rows).set_index("binder_id") if rows else pd.DataFrame()


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float | None:
    a = [x for x in a if x == x]
    b = [x for x in b if x == x]
    if not a or not b:
        return None
    gt = sum(x > y for x in a for y in b)
    lt = sum(x < y for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def auc_mw(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    pos = [x for x in pos if x == x]
    neg = [x for x in neg if x == x]
    if not pos or not neg:
        return None
    s = sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in pos for y in neg)
    return s / (len(pos) * len(neg))


# ---------------------------------------------------------------------------------------------------------------- prereg 7(c): class separation in one stratum


def contrast(rv: Mapping[str, Mapping[str, float]], direction: str, *, agonists: Sequence[str] = AGONISTS, non_agonists: Sequence[str] = (ANTAGONIST, WEAK_PARTIAL),
             bootstrap: bool = True) -> dict[str, Any]:
    """Criteria (i), (ii), (iv), (v) of prereg 7(c) in one stratum. `rv` = binder -> replicate -> value. Values are multiplied by the metric direction so
    that larger is always 'more agonist-like' (so `gap` is sign-adjusted: positive = the intended ordering, in the metric's own units). Missing controls or undefined values make the contrast not evaluable (never a pass)."""
    s = _sgn(direction)
    need = list(agonists) + list(non_agonists)
    out: dict[str, Any] = {"evaluable": False, "i_strict_order": None, "ii_seeds_with_order": None, "n_seeds": None, "iv_gap_exceeds_iqr": None, "gap": None,
                           "max_iqr": None, "cliffs_delta": None, "gap_ci95": None, "p_gap_positive": None, "reason": None}
    if any(b not in rv for b in need):
        out["reason"] = "missing control(s): " + ",".join(b for b in need if b not in rv)
        return out
    reps = sorted(set.intersection(*[set(rv[b]) for b in need]))
    mat = {b: np.array([s * rv[b][r] for r in reps], dtype=float) for b in need}
    if not reps or any(np.isnan(m).any() for m in mat.values()):
        out["reason"] = "undefined (null) values in at least one control/replicate (iv/v: null never separates)"
        return out
    ctrl = {b: float(np.median(m)) for b, m in mat.items()}
    gap = min(ctrl[a] for a in agonists) - max(ctrl[n] for n in non_agonists)
    per_seed = int(sum(min(mat[a][k] for a in agonists) > max(mat[n][k] for n in non_agonists) for k in range(len(reps))))
    max_iqr = max(_iqr(list(mat[b])) for b in need)
    out.update({"evaluable": True, "i_strict_order": bool(gap > 0), "ii_seeds_with_order": per_seed, "n_seeds": len(reps), "gap": gap,
                "max_iqr": max_iqr, "iv_gap_exceeds_iqr": bool(gap > max_iqr) if max_iqr == max_iqr else None,
                "cliffs_delta": cliffs_delta([x for a in agonists for x in mat[a]], [x for n in non_agonists for x in mat[n]]),
                "control_values": {b: ctrl[b] * s + 0.0 for b in need}})
    if bootstrap:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        gaps = []
        for _ in range(BOOTSTRAP_B):
            idx = rng.integers(0, len(reps), len(reps))
            cv = {b: float(np.median(m[idx])) for b, m in mat.items()}
            gaps.append(min(cv[a] for a in agonists) - max(cv[n] for n in non_agonists))
        out["gap_ci95"] = [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))]
        out["p_gap_positive"] = float(np.mean(np.array(gaps) > 0))
    return out


def class_label(primary: Mapping[str, Any], others: Mapping[str, Mapping[str, Any]], min_seeds: int = 3, min_other_models: int = 2) -> dict[str, Any]:
    """Prereg 7(c) (i)-(v): `separates_functional_classes` only if ALL hold; returns the verdict and the per-criterion record."""
    n_other = sum(1 for v in others.values() if v.get("evaluable") and v.get("i_strict_order"))
    crit = {"i": bool(primary.get("i_strict_order")), "ii": (primary.get("ii_seeds_with_order") or 0) >= min_seeds, "iii": n_other >= min_other_models,
            "iv": bool(primary.get("iv_gap_exceeds_iqr")), "v": bool(primary.get("evaluable"))}
    return {"separates": all(crit.values()), "criteria": crit, "n_other_models_with_order": n_other, "n_other_models_evaluable": sum(1 for v in others.values() if v.get("evaluable"))}


# ---------------------------------------------------------------------------------------------------------------- prereg 7(b): fixture separation


def fixture_separation(fx: pd.DataFrame, metric: str, direction: str) -> dict[str, Any]:
    """Native fixtures vs each preregistered fixture family: strict separation on the intended side (numeric) or all-different (binary)."""
    s = _sgn(direction)
    nat = pd.to_numeric(fx[fx.family == "native"][metric], errors="coerce")
    res: dict[str, Any] = {"families": {}, "separates_all": None}
    if nat.isna().any() or nat.empty:
        return {"families": {}, "separates_all": False, "reason": "native fixture value undefined"}
    nmin = float((s * nat).min())
    ok_all = True
    for fam, pred in FIXTURE_FAMILIES.items():
        sub = fx[fx.fixture_id.map(pred)]
        v = pd.to_numeric(sub[metric], errors="coerce")
        if sub.empty:
            res["families"][fam] = {"n": 0, "separates": None}
            ok_all = False
            continue
        undefined = int(v.isna().sum())
        fmax = float((s * v).max()) if v.notna().any() else float("nan")
        sep = bool(v.notna().all() and nmin > fmax)
        res["families"][fam] = {"n": int(len(sub)), "n_undefined": undefined, "native_worst": nmin * s + 0.0, "fixture_best": fmax * s + 0.0 if fmax == fmax else None, "separates": sep}
        ok_all &= sep
    # resolution: smallest displacement (normal) at which the metric still separates native from fixture
    res["separates_all"] = bool(ok_all)
    res["resolution_normal_A"] = _resolution(fx, metric, s, nmin, "FIX-DISPLACED-NORMAL-")
    res["resolution_lateral_A"] = _resolution(fx, metric, s, nmin, "FIX-DISPLACED-LATERAL-")
    return res


def _resolution(fx: pd.DataFrame, metric: str, s: float, nmin: float, prefix: str) -> float | None:
    best = None
    for _, r in fx[fx.fixture_id.str.startswith(prefix)].iterrows():
        m = re.match(prefix + r"(\d+)A", r.fixture_id)
        v = pd.to_numeric(pd.Series([r[metric]]), errors="coerce").iloc[0]
        if m and v == v and nmin > s * v:
            d = float(m.group(1))
            best = d if best is None else min(best, d)
    return best


# ---------------------------------------------------------------------------------------------------------------- decoys (prereg 7(a))


def decoy_separation(df: pd.DataFrame, metric: str, direction: str) -> dict[str, Any]:
    """Real control sequences (all label tiers: this test does not use class labels) vs the shuffle decoys, control-level medians over replicates.
    A decoy whose metric is undefined (e.g. ipSAE with no residue pair under the PAE cutoff) is reported as undefined, never as zero."""
    s = _sgn(direction)
    rv = rep_values(df, metric)
    prim = [b for b in rv if not b.startswith("DECOY")]
    dec = [b for b in rv if b.startswith("DECOY")]
    if not prim or not dec:
        return {"evaluable": False}

    def med(b):
        v = [x for x in rv[b].values() if x == x]
        return float(np.median(v)) if v else float("nan")
    cv = {b: med(b) for b in prim + dec}
    pdef = [s * cv[b] for b in prim if cv[b] == cv[b]]
    ddef = [s * cv[b] for b in dec if cv[b] == cv[b]]
    out = {"evaluable": True, "n_primary": len(prim), "n_decoys": len(dec), "n_primary_defined": len(pdef), "n_decoys_defined": len(ddef), "control_values": cv}
    if not pdef or not ddef:
        out.update({"separates_decoys": None, "primary_worst": None, "decoy_best": None, "auc_seed_level": None,
                    "note": "decoy values undefined (null) for all decoys" if not ddef else "control values undefined"})
        return out
    out.update({"separates_decoys": bool(min(pdef) > max(ddef)) and len(pdef) == len(prim), "primary_worst": min(pdef) * s + 0.0, "decoy_best": max(ddef) * s + 0.0,
                "auc_seed_level": auc_mw([s * x for b in prim for x in rv[b].values()], [s * x for b in dec for x in rv[b].values()])})
    return out


# ---------------------------------------------------------------------------------------------------------------- experimental natives


def native_support(nat: pd.DataFrame, metric: str, direction: str) -> dict[str, Any]:
    """Ordering in deposited structures: agonist natives vs antagonist / weak-partial natives (supportive evidence only; null values are reported)."""
    s = _sgn(direction)

    def vals(cids):
        return [(r.pdb_id, (s * float(r[metric])) if pd.notna(r[metric]) else None) for _, r in nat[nat.control_id.isin(cids)].iterrows()]
    ag, an, wp = vals(AGONISTS), vals([ANTAGONIST]), vals([WEAK_PARTIAL])
    return {"agonist": ag, "antagonist": an, "weak_partial": wp}


# ---------------------------------------------------------------------------------------------------------------- thresholds (prereg 8)

GRID_KEYS = ("min_tip_depth_delta_A", "min_tip_contact_fraction_rel", "min_ecd_residues", "max_exterior_atoms")


def early_filter_grid(fixtures_dir: Path, struct_rows: pd.DataFrame, native_rows: pd.DataFrame, out_tsv: Path) -> pd.DataFrame:
    """Early-filter status of fixtures, primary-stratum control structures (rank 0 per seed) and experimental natives for the default and every one-at-a-time
    grid value of `early_filter.sensitivity` (configs/geometry.yaml). Heavy-ish (a few minutes of CPU): cached in out_tsv by signature."""
    P = G.load_params()
    grid = P["early_filter.sensitivity"]
    settings = [("default", None, {})] + [(f"{k}={v}", k, {f"early_filter.{k}": v}) for k, vals in grid.items() for v in vals]
    recs, _ = G.load_fixture_records()
    rows = []
    items: list[tuple[str, str, Any, str, str]] = []
    for fx in recs:
        builds = G.build_random_decoys(fx, P) if fx["family"] == "random_rigid_decoys" else [G.build_fixture(fx, P, records=recs)]
        for b in builds:
            items.append(("fixture", b.fixture_id, b.complex, b.family, b.record.get("source_model_id", C.PRIMARY_MODEL)))
    for _, r in struct_rows.iterrows():
        ref = G.get_reference(r["receptor_model_id"])
        try:
            cx = G.load_complex(r["structure_path"], r["receptor_chain"], r["designed_chain"], reference=ref, receptor_numbering="auto", backbone_only=True, params=P,
                                design_first_residue=int(r["design_first_residue"]), design_last_residue=int(r["design_last_residue"]))
        except G.GeometryError:
            continue
        items.append(("control_prediction", r["prediction_id"], cx, str(r["binder_id"]), str(r["receptor_model_id"])))
    for _, r in native_rows.iterrows():
        try:
            cx = G.load_complex(r["structure_path"], r["receptor_chain"], r["designed_chain"], reference=G.get_reference(C.PRIMARY_MODEL), receptor_numbering="auto",
                                backbone_only=True, params=P)
        except G.GeometryError:
            continue
        items.append(("experimental_native", r["prediction_id"], cx, str(r["control_id"]), C.PRIMARY_MODEL))
    for kind, ident, cx, grp, ref_id in items:                  # each object is measured against ITS OWN reference frame (a fixture built from 7RGP is not a 6X18 object)
        for name, key, ov in settings:
            res = G.early_filter(cx, P, reference_model_id=ref_id, overrides=ov or None)
            rows.append({"object_kind": kind, "object_id": ident, "group": grp, "setting": name, "param": key, "status": res.status, "reasons": ";".join(res.reasons)})
    out = pd.DataFrame(rows)
    out.to_csv(out_tsv, sep="\t", index=False)
    return out


# ---------------------------------------------------------------------------------------------------------------- report helpers


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    if df is None or len(df) == 0:
        return "_(no rows)_\n"
    cols = list(df.columns)

    def fmt(v):
        if v is None or (isinstance(v, float) and v != v):
            return "null"
        if isinstance(v, (float, np.floating)):
            return floatfmt.format(v)
        return str(v)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def report_main(args) -> int:  # pragma: no cover - orchestration, exercised by the real run
    from . import controls_report as CRP  # noqa: PLC0415

    return CRP.render(args)


# ---------------------------------------------------------------------------------------------------------------- fixture sensitivity (prereg section 5)

FIXTURE_SENS_METRICS = [("geom_tip_contact_fraction", "up"), ("geom_tip_containment", "up"), ("geom_region_fill", "up"), ("geom_n_severe_overlaps", "down"),
                        ("geomx_is_dual", "up")]


def fixture_sensitivity() -> pd.DataFrame:
    """Re-measure every non-random fixture on the geometry module's sensitivity grid (cutoff, tip length, overlap, dilation, region radius, minimum residue
    count) and apply the fixture-separation rule per setting. Rows: setting, metric, n of the 5 registered families separated, resolution (normal, A)."""
    P = G.load_params()
    recs, _ = G.load_fixture_records()
    long: dict[str, list[dict]] = {}
    for fx in recs:
        if fx["family"] == "random_rigid_decoys":
            continue
        b = G.build_fixture(fx, P, records=recs)
        ref = G.get_reference(b.record.get("source_model_id", "6X18_active"))
        for setting, vals in G.sensitivity_grid(b.complex, ref, P).items():
            row = {"fixture_id": b.fixture_id, "family": b.family, **vals}
            row["geomx_is_dual"] = (1.0 if vals.get("geom_contact_class") == "dual" else 0.0) if vals.get("geom_contact_class") is not None else float("nan")
            long.setdefault(setting, []).append(row)
    rows = []
    for setting, rs in long.items():
        t = pd.DataFrame(rs)
        for metric, direction in FIXTURE_SENS_METRICS:
            if metric not in t:
                continue
            r = fixture_separation(t, metric, direction)
            fam = r.get("families", {})
            rows.append({"setting": setting, "metric": metric, "families_separated": f"{sum(1 for v in fam.values() if v.get('separates'))}/{len(FIXTURE_FAMILIES)}",
                         "resolution_normal_A": r.get("resolution_normal_A")})
    return pd.DataFrame(rows)

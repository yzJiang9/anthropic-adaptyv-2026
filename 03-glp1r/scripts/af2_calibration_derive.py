#!/usr/bin/env python
"""Derive the AF2 (second-predictor) criteria of the terminal-robustness evidence from MATCHED control structures only.

Rules S1-S7 are fixed in reports/af2_calibration.md section "Plan (written before candidate-level labels)". This script applies them to
  runs/20261013_controls_001/controls/results_structures.tsv   (Boltz-2 and AF2 control structures, raw per-structure geometry columns)
and re-measures the designed-receptor heavy-atom overlaps from the raw structure files (geometry-module definition). It never reads a candidate.

    envs/analysis/bin/python scripts/af2_calibration_derive.py controls   --out reports/af2_calibration_controls.tsv --stats tmp/af2cal/derivation.json
    envs/analysis/bin/python scripts/af2_calibration_derive.py config     --stats tmp/af2cal/derivation.json --controls reports/af2_calibration_controls.tsv --out configs/predictor_criteria.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONNOUSERSITE", "1")
import numpy as np
import pandas as pd
import yaml

ROOT = Path(os.environ.get("GLP1R_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ---- fixed by the plan (reports/af2_calibration.md, P3) ---------------------------------------------------------------------------------------------
PERCENTILE = 90.0                 # S1
DOMAIN_MIN_FRACTION = 0.5         # S3 (the evidence rule's own majority convention)
MIN_STRUCTURES = 10               # S4
MIN_SEQUENCES = 3                 # S4
BOOT_N, BOOT_SEED = 2000, 20261014    # S7
CONTROLS_TSV = ROOT / "runs/20261013_controls_001/controls/results_structures.tsv"
GEOMETRY_YAML = ROOT / "configs/geometry.yaml"

CLASS_OF = {"full_agonist": "positive_full_agonist", "biased_agonist": "other_agonist", "agonist_unspecified_efficacy": "other_agonist",
            "partial_agonist": "partial_agonist", "antagonist": "antagonist"}
CRIT_IDS = ("T_DUAL", "T_FORWARD", "T_NO_EXTERIOR", "T_NO_SEVERE_OVERLAP", "T_TIP_CONTACT_FRACTION", "T_TIP_CONTAINMENT")
POSE_IDS = ("T_DUAL", "T_FORWARD", "T_NO_EXTERIOR", "T_TIP_CONTACT_FRACTION", "T_TIP_CONTAINMENT")


def _bool(v: Any) -> Any:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return None
    s = str(v).strip().lower()
    return True if s == "true" else False if s == "false" else None


def geometry_criteria() -> dict[str, Any]:
    return dict(yaml.safe_load(GEOMETRY_YAML.read_text())["criteria"])


def criterion_flags(row: pd.Series, crit: dict[str, Any]) -> dict[str, Any]:
    """Re-derive T_* from the raw measured columns (1 pass, 0 fail, None not evaluable). Overlap flag uses the SHIPPED (Boltz-2 derived) limit: informational only."""
    def num(c):
        v = row.get(c)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
    cc = row.get("geom_contact_class")
    f = {"T_DUAL": None if cc is None or (isinstance(cc, float) and math.isnan(cc)) else int(str(cc) == str(crit["require_contact_class"]))}
    rv = _bool(row.get("geom_reverse_orientation"))
    f["T_FORWARD"] = None if rv is None else int(not rv)
    ex = num("geom_mem_atoms_exterior_n")
    f["T_NO_EXTERIOR"] = None if ex is None else int(ex <= float(crit["max_exterior_atoms"]))
    sv = num("geom_n_severe_overlaps")
    f["T_NO_SEVERE_OVERLAP"] = None if sv is None else int(sv <= float(crit["max_severe_overlaps"]))
    tf, tc = num("geom_tip_contact_fraction"), num("geom_tip_containment")
    f["T_TIP_CONTACT_FRACTION"] = None if tf is None else int(tf >= float(crit["min_tip_contact_fraction"]))
    f["T_TIP_CONTAINMENT"] = None if tc is None else int(tc >= float(crit["min_tip_containment"]))
    return f


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------------ per-structure table

def build_controls(recompute: str = "af2+boltz2_primary") -> pd.DataFrame:
    import af2_calibration_lib as L
    from glp1r_design import geometry as G
    P = G.load_params()
    crit = geometry_criteria()
    d = pd.read_csv(CONTROLS_TSV, sep="\t", low_memory=False)
    d["control_set"] = [("decoy" if k == "decoy" else CLASS_OF.get(fc, "other")) for k, fc in zip(d["kind"], d["functional_class"])]
    d["conf_score"] = 0.8 * d["pred_iptm"].astype(float) + 0.2 * d["pred_ptm"].astype(float)
    # structure the pipeline would carry forward: AF2 = best of the 5 models; Boltz-2 = best of the 5 samples of each seed
    grp = ["predictor", "receptor_model_id", "terminal_scenario", "binder_id"] + (["seed"] if True else [])
    sel = np.zeros(len(d), dtype=bool)
    for (pred, *_), g in d.groupby(grp, sort=False, dropna=False):
        idx = g["conf_score"].idxmax() if g["conf_score"].notna().any() else None
        if idx is not None:
            sel[d.index.get_loc(idx)] = True
    d["selected_by_confidence"] = sel
    rows = []
    t0 = time.time()
    for i, r in d.iterrows():
        out: dict[str, Any] = {}
        do = (r.predictor == "af2") or (recompute != "af2" and r.predictor == "boltz2" and r.receptor_model_id == "6X18_active" and r.functional_class == "full_agonist")
        if do:
            try:
                ref, cx = L.load(r.structure_path, r.receptor_model_id, r.receptor_chain, r.designed_chain, r.design_first_residue, r.design_last_residue, P)
                c = L.counts_by_threshold(ref, cx, P)
                pairs = L.overlap_pairs(ref, cx, P)
                out.update({"severe_recomputed": c["n_severe"], "moderate_recomputed": c["n_moderate"], "overlap_max_recomputed_A": c["overlap_max_A"]})
                out["severe_design_backbone"] = sum(1 for p in pairs if p["design_part"] == "backbone")
                out["severe_design_sidechain"] = sum(1 for p in pairs if p["design_part"] == "sidechain")
                out["severe_receptor_backbone"] = sum(1 for p in pairs if p["receptor_part"] == "backbone")
                out["severe_receptor_sidechain"] = sum(1 for p in pairs if p["receptor_part"] == "sidechain")
                for s in ("tip", "linker", "anchor"):
                    out[f"severe_seg_{s}"] = sum(1 for p in pairs if p["segment"] == s)
                for g_ in ("ecd", "tmd", "ecl", "other"):
                    out[f"severe_rec_{g_}"] = sum(1 for p in pairs if p["receptor_group"] == g_)
                out["severe_distinct_residue_pairs"] = len({(p["design_index"], p["receptor_uniprot_pos"]) for p in pairs})
            except Exception as e:  # recorded, never silently zero
                out["recompute_error"] = f"{type(e).__name__}: {str(e)[:120]}"
        rows.append(out)
        if (i + 1) % 200 == 0:
            print(f"  re-measured {i + 1}/{len(d)} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    d = pd.concat([d, pd.DataFrame(rows, index=d.index)], axis=1)
    flags = pd.DataFrame([criterion_flags(r, crit) for _, r in d.iterrows()], index=d.index)
    flags.columns = [f"crit_{c}" for c in flags.columns]
    d = pd.concat([d, flags], axis=1)
    pm = pd.Series(True, index=d.index)
    for cid in POSE_IDS:
        pm &= d[f"crit_{cid}"].fillna(-1).astype(float).eq(1)
    d["pose_matched"] = pm
    d["severe_used"] = d["geom_n_severe_overlaps"]
    d["severe_stored_equals_recomputed"] = [("" if pd.isna(a) else str(int(a) == int(b))) for a, b in zip(d.get("severe_recomputed", pd.Series(np.nan, index=d.index)), d["geom_n_severe_overlaps"])]
    return d


# ------------------------------------------------------------------------------------------------------------------ statistics

def pctl(x: np.ndarray, q: float = PERCENTILE) -> float:
    return float(np.percentile(np.asarray(x, dtype=float), q))


def condition_stats(g: pd.DataFrame) -> dict[str, Any]:
    """Statistics of the positive-control (full agonist) structures of ONE condition (predictor, receptor model, scenario)."""
    pos = g[g["control_set"] == "positive_full_agonist"]
    n = len(pos)
    out: dict[str, Any] = {"n_positive": n, "n_positive_sequences": int(pos["binder_id"].nunique())}
    if n == 0:
        return out
    pm = pos[pos["pose_matched"]]
    sv_all, sv_pm = pos["geom_n_severe_overlaps"].astype(float).to_numpy(), pm["geom_n_severe_overlaps"].astype(float).to_numpy()
    out.update({"n_pose_matched": int(len(pm)), "n_pose_matched_sequences": int(pm["binder_id"].nunique()),
                "pose_matched_fraction": len(pm) / n,
                "severe_all": {"p50": pctl(sv_all, 50), "p75": pctl(sv_all, 75), "p90": pctl(sv_all), "max": float(sv_all.max()), "frac_zero": float((sv_all == 0).mean())}})
    if len(pm):
        out["severe_pose_matched"] = {"p50": pctl(sv_pm, 50), "p75": pctl(sv_pm, 75), "p90": pctl(sv_pm), "max": float(sv_pm.max()), "frac_zero": float((sv_pm == 0).mean()),
                                      "values_sorted": [int(v) for v in sorted(sv_pm)]}
        rng = np.random.default_rng(BOOT_SEED)
        boots = [pctl(rng.choice(sv_pm, size=len(sv_pm), replace=True)) for _ in range(BOOT_N)]
        out["severe_pose_matched"]["p90_bootstrap_95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        loco = {}
        for b in sorted(pm["binder_id"].unique()):
            rest = pm[pm["binder_id"] != b]["geom_n_severe_overlaps"].astype(float).to_numpy()
            loco[b] = pctl(rest) if len(rest) else None
        out["severe_pose_matched"]["p90_leave_one_control_out"] = loco
    sel = pos[pos["selected_by_confidence"]]
    if len(sel):
        v = sel["geom_n_severe_overlaps"].astype(float).to_numpy()
        out["severe_confidence_selected"] = {"n": int(len(sel)), "values": [int(x) for x in sorted(v)], "p90": pctl(v), "max": float(v.max()),
                                             "n_pose_matched": int(sel["pose_matched"].sum())}
    return out


def decide(st: dict[str, Any]) -> dict[str, Any]:
    """S1-S5 applied to the statistics of one condition."""
    if st.get("n_positive", 0) == 0:
        return {"status": "no_matched_controls", "reason": "no full-agonist control structure in this condition"}
    frac = st["pose_matched_fraction"]
    if frac < DOMAIN_MIN_FRACTION:
        return {"status": "outside_domain", "reason": f"only {st['n_pose_matched']}/{st['n_positive']} full-agonist structures reproduce the intended pose (< {DOMAIN_MIN_FRACTION:.0%})"}
    if st["n_pose_matched"] >= MIN_STRUCTURES and st["n_pose_matched_sequences"] >= MIN_SEQUENCES:
        p90 = st["severe_pose_matched"]["p90"]
        return {"status": "calibrated", "p90": p90, "limit": int(math.floor(p90 + 1e-9)), "reason": "S1: floor(p90) of the pose-matched full-agonist structures"}
    return {"status": "domain_only", "reason": f"in domain but only {st['n_pose_matched']} pose-matched structures from {st['n_pose_matched_sequences']} sequences "
                                               f"(need >= {MIN_STRUCTURES} and >= {MIN_SEQUENCES}): overlap criterion not calibrated"}


def criterion_shares(g: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cs, gg in g.groupby("control_set"):
        out[cs] = {"n": int(len(gg))}
        for cid in CRIT_IDS:
            col = gg[f"crit_{cid}"]
            ev = col.notna()
            out[cs][cid] = [int((col[ev] == 1).sum()), int(ev.sum())]
        out[cs]["pose_matched"] = [int(gg["pose_matched"].sum()), int(len(gg))]
    return out


def derive(d: pd.DataFrame) -> dict[str, Any]:
    res: dict[str, Any] = {"percentile": PERCENTILE, "domain_min_fraction": DOMAIN_MIN_FRACTION, "min_structures": MIN_STRUCTURES, "min_sequences": MIN_SEQUENCES,
                           "conditions": {}}
    for (pred, model, scen), g in d.groupby(["predictor", "receptor_model_id", "terminal_scenario"]):
        st = condition_stats(g)
        dec = decide(st)
        key = f"{pred}|{model}|{scen}"
        res["conditions"][key] = {"predictor": pred, "receptor_model_id": model, "terminal_scenario": scen, "state": str(g["receptor_state"].iloc[0]),
                                  "stats": st, "decision": dec, "criterion_pass_shares": criterion_shares(g)}
        # sensitivity pooled over the active receptor models of this predictor/scenario (labelled sensitivity only)
    for pred, scen in (("af2", "mature"), ("boltz2", "mature")):
        g = d[(d.predictor == pred) & (d.terminal_scenario == scen) & (d.receptor_state == "active")]
        res.setdefault("pooled_active_sensitivity", {})[f"{pred}|{scen}"] = condition_stats(g)
    return res


# ------------------------------------------------------------------------------------------------------------------ config file

CONFIG_HEADER = """\
# configs/predictor_criteria.yaml -- predictor-specific criteria of the SECOND-predictor strata of the terminal-robustness evidence (rank.py, schema predictor-criteria/v1).
# Generated by scripts/af2_calibration_derive.py from the MATCHED control structures only (rules S1-S5 of reports/af2_calibration.md, fixed before any candidate-level label);
# reproduce with `envs/analysis/bin/python scripts/af2_calibration_derive.py config ...`. Everything here is a screening convention derived from a small control set
# (3 full-agonist sequences, 2 of them with the C-terminal amide dropped because AF2 cannot represent it; the native complexes are in AF2's training data, so the numbers are an
# OPTIMISTIC reference): it is not a validated predictor of activation. Edits by hand are not allowed: re-derive.
#   status calibrated        : the severe-overlap limit comes from pose-matched AF2 full-agonist structures of the SAME receptor model and terminal scenario (p90, floor)
#   status domain_only       : the pose criteria apply, the overlap criterion is informational (not calibrated: too few matched control structures)
#   status outside_domain    : AF2 does not reproduce the control pose in this condition (< 50% of the full agonists): replicates are NOT EVALUABLE (neither pass nor failure)
#   status no_matched_controls: no AF2 control structure exists for this condition: "not calibrated: informational"; replicates are NOT EVALUABLE
# A condition without its own entry takes `default`. Conditions are never pooled and no number is carried from one condition to another.
# Only rank/export read this file; the shared criteria of configs/geometry.yaml (Boltz-2 derived) are untouched and still apply to every predictor without an entry here.
"""


def build_config(stats: dict[str, Any], controls_tsv: Path) -> str:
    conds: dict[str, Any] = {}
    for key, v in sorted(stats["conditions"].items()):
        pred, model, scen = key.split("|")
        if pred != "af2":
            continue
        st, dec = v["stats"], v["decision"]
        n, npm, nseq = st["n_positive"], st.get("n_pose_matched", 0), st.get("n_pose_matched_sequences", 0)
        entry: dict[str, Any] = {"status": dec["status"]}
        if dec["status"] == "calibrated":
            entry.update({"max_severe_overlaps": int(dec["limit"]), "n_positive": n, "n_pose_matched": npm, "n_pose_matched_sequences": nseq,
                          "percentile": PERCENTILE, "p90": round(dec["p90"], 4),
                          "provenance": (f"derived from AF2 positive controls (full agonists, pose-matched), receptor model {model}, scenario {scen}: n={npm} structures from {nseq} control "
                                         f"sequences (of {n} full-agonist structures), percentile {PERCENTILE:.0f} = {dec['p90']:.2f} -> limit {int(dec['limit'])} (floor); "
                                         "rules S1-S4 of reports/af2_calibration.md; two of the three controls have the C-terminal amide dropped; native complexes are in the AF2 training data")})
        elif dec["status"] == "outside_domain":
            entry.update({"n_positive": n, "n_pose_matched": npm, "n_pose_matched_sequences": nseq,
                          "provenance": (f"not calibrated: informational. Outside the AF2 applicability domain in {model}/{scen}: only {npm}/{n} full-agonist structures reproduce the "
                                         f"intended pose (< {DOMAIN_MIN_FRACTION:.0%}); replicates are not evaluable (neither pass nor failure)")})
        elif dec["status"] == "domain_only":
            entry.update({"n_positive": n, "n_pose_matched": npm, "n_pose_matched_sequences": nseq, "provenance": f"not calibrated: informational (overlap criterion). {dec['reason']}"})
        else:
            entry.update({"provenance": f"not calibrated: informational. {dec['reason']}"})
        conds[f"{model}|{scen}"] = entry
    doc = {"schema": "predictor-criteria/v1", "predictors": {"af2_multimer_v3": {
        "derivation": {"report": "reports/af2_calibration.md", "script": "scripts/af2_calibration_derive.py", "controls_table": str(controls_tsv.relative_to(ROOT)),
                       "controls_table_sha256": sha256_file(controls_tsv), "source_table": stats["source_table"], "source_table_sha256": stats["source_table_sha256"],
                       "geometry_yaml_sha256": stats["geometry_yaml_sha256"],
                       "rule": {"percentile": PERCENTILE, "positive_class": "full_agonist", "pose_matched": list(POSE_IDS), "domain_min_fraction": DOMAIN_MIN_FRACTION,
                                "min_structures": MIN_STRUCTURES, "min_sequences": MIN_SEQUENCES, "sampling": "all 5 AF2 parameter sets of every control (as the Boltz-2 derivation used all 25 samples)"}},
        "conditions": conds,
        "default": {"status": "no_matched_controls",
                    "provenance": ("not calibrated: informational. No AF2 control structure exists for this receptor model / terminal scenario (AF2 controls were run for `mature` only); "
                                   "replicates are not evaluable; matched AF2 control runs are needed before this condition can carry a pass/fail")}}}}
    return CONFIG_HEADER + yaml.safe_dump(doc, sort_keys=False, width=200, default_flow_style=False, allow_unicode=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("controls")
    a.add_argument("--out", required=True)
    a.add_argument("--stats", required=True)
    a.add_argument("--recompute", default="af2+boltz2_primary")
    c = sub.add_parser("config")
    c.add_argument("--stats", required=True)
    c.add_argument("--controls", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "config":
        stats = json.loads(Path(a.stats).read_text())
        Path(a.out).write_text(build_config(stats, Path(a.controls).resolve()))
        print(f"wrote {a.out}")
        return 0
    if a.cmd == "controls":
        d = build_controls(a.recompute)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        keep = [c for c in d.columns if c not in ("binder_sequence", "structure_sha256", "cand_id", "run_id", "task_id")]
        d[keep].to_csv(a.out, sep="\t", index=False)
        stats = derive(d)
        stats["controls_table"] = str(a.out)
        stats["controls_table_sha256"] = sha256_file(Path(a.out))
        stats["source_table"] = str(CONTROLS_TSV.relative_to(ROOT))
        stats["source_table_sha256"] = sha256_file(CONTROLS_TSV)
        stats["geometry_yaml_sha256"] = sha256_file(GEOMETRY_YAML)
        Path(a.stats).write_text(json.dumps(stats, indent=1, sort_keys=True, default=str))
        print(f"wrote {a.out} ({len(d)} structures) and {a.stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

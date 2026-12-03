"""Renderer of the control benchmark: runs the preregistered analysis (controls_analysis) on the merged tables of `controls_collect` and writes
reports/control_benchmark.md, runs/<run_id>/controls/results.json|tsv and configs/thresholds_proposal.yaml. Every number in the report is computed here
from files on disk; interpretive prose that does not depend on the numbers is static and conservative."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from . import campaign, controls as C, controls_analysis as CA, controls_registry as CR, geometry as G, paths
from .common import atomic_write_json, atomic_write_text, read_json, sha256_file, utc_now_iso

PRIMARY = C.PRIMARY_MODEL
KEY_BINDING = ["pred_iptm", "pred_ipsae_min", "pred_ipae_b2r_mean", "pred_complex_iplddt", "pred_plddt_binder"]
KEY_GEOM = ["geom_tip_contact_fraction", "geom_tip_containment", "geom_region_fill", "geom_tip_depth_res1_A", "geom_tip_depth_res1to3_A", "geom_orientation_angle_deg",
            "geom_n_ecd_residues_contacted", "geom_n_tmd_residues_contacted", "geom_mem_atoms_exterior_n", "geom_n_severe_overlaps", "geomx_is_dual", "geomx_forward"]
SHORT = {"pred_iptm": "ipTM", "pred_ipsae_min": "ipSAE(min)", "pred_ipae_b2r_mean": "iPAE b->r mean (A)", "pred_complex_iplddt": "interface pLDDT", "pred_plddt_binder": "binder pLDDT",
         "pred_ptm": "pTM", "geom_tip_contact_fraction": "tip contact fraction", "geom_tip_containment": "tip containment", "geom_region_fill": "region fill",
         "geom_tip_depth_res1_A": "tip depth res1 (A)", "geom_tip_depth_res1to3_A": "tip depth res1-3 (A)", "geom_orientation_angle_deg": "orientation angle (deg)",
         "geom_n_ecd_residues_contacted": "ECD residues contacted", "geom_n_tmd_residues_contacted": "TMD residues contacted",
         "geom_mem_atoms_exterior_n": "exterior atoms", "geom_n_severe_overlaps": "severe overlaps", "geomx_is_dual": "contact class = dual",
         "geomx_forward": "forward orientation", "geom_tip_mindist_median_A": "tip min-dist median (A)", "geom_tanimoto_native_tip": "Tanimoto tip", "geom_tanimoto_native_tmd": "Tanimoto TMD",
         "geomx_order_consistent": "order consistent"}
LABEL_ORDER = {"descriptive_only": 0, "separates_geometry_fixtures": 1, "separates_functional_classes": 2}


# ---------------------------------------------------------------------------------------------------------------- loading


def _runs_and_dirs():
    runs = C._runs()
    prim = runs["ctrl_boltz2"]
    return runs, prim, prim.dir / "controls"


def load() -> dict[str, Any]:
    runs, prim, out = _runs_and_dirs()
    d: dict[str, Any] = {"runs": runs, "primary_run": prim, "dir": out}
    f = out / "results_structures.tsv"
    df = pd.read_csv(f, sep="\t", low_memory=False) if f.exists() else pd.DataFrame()
    df = CA.add_derived(df) if len(df) else df
    d["df"] = df
    fx = out / "fixtures" / "fixtures_geometry.tsv"
    d["fx"] = CA.add_derived(pd.read_csv(fx, sep="\t", low_memory=False)) if fx.exists() else pd.DataFrame()
    nd = out / "geometry" / "experimental_natives"
    if (nd / "geom_structures.tsv").exists():
        g = pd.read_csv(nd / "geom_structures.tsv", sep="\t", low_memory=False)
        m = pd.read_csv(nd / "manifest.tsv", sep="\t", dtype=str)[["prediction_id", "control_id", "pdb_id", "ref_role", "functional_class", "tier", "peptide_observed_runs"]]
        d["nat"] = CA.add_derived(g.merge(m, on="prediction_id", how="left"))
    else:
        d["nat"] = pd.DataFrame()
    ff = out / "failures.tsv"
    d["failures"] = pd.read_csv(ff, sep="\t", dtype=str).fillna("") if ff.exists() and ff.stat().st_size > 1 else pd.DataFrame()
    d["summary"] = read_json(out / "collect_summary.json") if (out / "collect_summary.json").exists() else {}
    return d


# ---------------------------------------------------------------------------------------------------------------- analysis


def stratum(df: pd.DataFrame, predictor: str, model: str, scenario: str = "mature") -> pd.DataFrame:
    if not len(df):
        return df
    return df[(df.predictor == predictor) & (df.receptor_model_id == model) & (df.terminal_scenario == scenario)]


def control_summary_long(df: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    rows = []
    for (pred, model, scen), sub in df.groupby(["predictor", "receptor_model_id", "terminal_scenario"]):
        meta = sub.drop_duplicates("binder_id").set_index("binder_id")[["kind", "functional_class", "label_inherited", "tier_group"]]
        for m in metrics:
            if m not in sub or sub[m].notna().sum() == 0:
                continue
            t = CA.control_table(sub, m)
            for b, r in t.iterrows():
                rows.append({"predictor": pred, "receptor_model_id": model, "terminal_scenario": scen, "binder_id": b, **meta.loc[b].to_dict(), "metric": m, **r.to_dict()})
    return pd.DataFrame(rows)


def analyse(d: Mapping[str, Any]) -> dict[str, Any]:
    df, fx, nat = d["df"], d["fx"], d["nat"]
    A: dict[str, Any] = {"utc": utc_now_iso(), "predictors": {}, "fixtures": {}, "natives": {}, "decoys": {}}
    mets = CA.PRED_METRICS + CA.GEOM_METRICS
    for predictor in sorted(df.predictor.unique()) if len(df) else []:
        res: dict[str, Any] = {}
        prim = stratum(df[df.kind == "control"], predictor, PRIMARY)
        prim_all = stratum(df, predictor, PRIMARY)
        for metric, direction in mets:
            if not len(prim) or metric not in prim or prim[metric].notna().sum() == 0:
                res[metric] = {"evaluable": False, "label": "descriptive_only", "reason": "no values in the primary stratum"}
                continue
            rv = CA.rep_values(prim, metric)
            k12 = CA.contrast(rv, direction)
            k1 = CA.contrast(rv, direction, non_agonists=(CA.ANTAGONIST,), bootstrap=False)
            k2 = CA.contrast(rv, direction, non_agonists=(CA.WEAK_PARTIAL,), bootstrap=False)
            others = {}
            for m in CA.OTHER_ACTIVE:
                sub = stratum(df[df.kind == "control"], predictor, m)
                others[m] = CA.contrast(CA.rep_values(sub, metric), direction, bootstrap=False) if len(sub) and metric in sub else {"evaluable": False, "reason": "stratum not available"}
            lab = CA.class_label(k12, others)
            dec = CA.decoy_separation(prim_all, metric, direction) if len(prim_all) else {"evaluable": False}
            res[metric] = {"direction": direction, "k12": k12, "k1": k1, "k2": k2, "others": others, "class": lab, "decoys": dec, "evaluable": k12.get("evaluable", False)}
        A["predictors"][predictor] = res
    if len(fx):
        for metric, direction in CA.GEOM_METRICS:
            if metric in fx:
                A["fixtures"][metric] = CA.fixture_separation(fx, metric, direction)
    if len(nat):
        for metric, direction in CA.GEOM_METRICS:
            if metric in nat:
                A["natives"][metric] = CA.native_support(nat, metric, direction)
    # final label per (predictor, metric): highest earned
    labels: dict[str, dict[str, str]] = {}
    for predictor, res in A["predictors"].items():
        for metric, r in res.items():
            lab = "descriptive_only"
            if metric in A["fixtures"] and A["fixtures"][metric].get("separates_all"):
                lab = "separates_geometry_fixtures"
            if r.get("class", {}).get("separates"):
                lab = "separates_functional_classes"
            labels.setdefault(metric, {})[predictor] = lab
            r["label"] = lab
    A["labels"] = labels
    return A


# ---------------------------------------------------------------------------------------------------------------- formatting helpers


def f3(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "null"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):.{nd}g}"


def cell(t: pd.DataFrame, b: str) -> str:
    if t is None or not len(t) or b not in t.index:
        return "null"
    r = t.loc[b]
    if r["value"] != r["value"]:
        return f"null (n={int(r['n_defined'])}/{int(r['n_replicates'])})"
    return f"{f3(r['value'])} [{f3(r['iqr'])}]"


def per_control_table(sub: pd.DataFrame, metrics: Sequence[str], order: Sequence[str]) -> pd.DataFrame:
    tabs = {m: CA.control_table(sub, m) for m in metrics if m in sub and sub[m].notna().any()}
    rows = []
    for b in order:
        if b not in set(sub.binder_id):
            continue
        r = {"binder": b, "n_struct": int((sub.binder_id == b).sum())}
        for m, t in tabs.items():
            r[SHORT.get(m, m)] = cell(t, b)
        rows.append(r)
    return pd.DataFrame(rows)


def verdict_cell(r: Mapping[str, Any]) -> str:
    k = r.get("k12", {})
    if not k.get("evaluable"):
        return "not evaluable"
    c = r["class"]["criteria"]
    return "separates" if r["class"]["separates"] else "no (" + ",".join(x for x, v in c.items() if not v) + " fail)"


# ---------------------------------------------------------------------------------------------------------------- thresholds


def build_thresholds(d: Mapping[str, Any], A: Mapping[str, Any]) -> dict[str, Any]:
    """Prereg section 8: most permissive grid value per early-filter parameter that rejects every non-native fixture of the five registered families; report
    pass shares of controls / natives / decoy sequences at each grid value."""
    out_dir: Path = d["dir"]
    df, nat = d["df"], d["nat"]
    P = G.load_params()
    sel = df[(df.predictor == "boltz2") & (df.receptor_model_id == PRIMARY) & (df.terminal_scenario == "mature") & (df["rank"].astype(int) == 0)] if len(df) else df
    grid_file = out_dir / "early_filter_grid.tsv"
    sig = json.dumps({"v": 2, "n": len(sel), "P": P.digest(), "nat": len(nat)})
    sigf = out_dir / "early_filter_grid.sig"
    if not (grid_file.exists() and sigf.exists() and sigf.read_text() == sig):
        natrows = nat[nat.ref_role == "receptor_complex"] if len(nat) else nat
        CA.early_filter_grid(out_dir / "fixtures", sel, natrows, grid_file)
        sigf.write_text(sig)
    g = pd.read_csv(grid_file, sep="\t")
    g["pass"] = g.status == "pass"
    fxm = {fid: fam for fid, fam in zip(d["fx"].fixture_id, d["fx"].family)} if len(d["fx"]) else {}
    fam_of = lambda fid: next((n for n, p in CA.FIXTURE_FAMILIES.items() if p(fid)), None)   # noqa: E731
    g["fx_family"] = g.apply(lambda r: fam_of(r.object_id) if r.object_kind == "fixture" else None, axis=1)
    summ = []
    for setting, sub in g.groupby("setting", sort=False):
        bad = sub[(sub.object_kind == "fixture") & sub.fx_family.notna()]
        nat_fx = sub[(sub.object_kind == "fixture") & sub.object_id.str.startswith("FIX-NATIVE")]
        row = {"setting": setting, "param": sub.param.iloc[0],
               "fixture_reject_all": bool((~bad["pass"]).all()) if len(bad) else None, "n_bad_fixtures": int(len(bad)),
               "native_fixtures_pass": f"{int(nat_fx['pass'].sum())}/{len(nat_fx)}"}
        ctrl = sub[sub.object_kind == "control_prediction"]
        for lab, cids in (("agonist_controls", CA.AGONISTS), ("antagonist", (CA.ANTAGONIST,)), ("weak_partial", (CA.WEAK_PARTIAL,)), ("other_controls", CA.NO_EXPECTATION)):
            s = ctrl[ctrl.group.isin(cids)]
            row[f"{lab}_pass"] = f"{int(s['pass'].sum())}/{len(s)}"
        s = ctrl[ctrl.group.str.startswith("DECOY")]
        row["decoy_pass"] = f"{int(s['pass'].sum())}/{len(s)}"
        s = sub[sub.object_kind == "experimental_native"]
        row["experimental_native_pass"] = f"{int(s['pass'].sum())}/{len(s)}"
        summ.append(row)
    dflt = g[(g.setting == "default") & (g.object_kind != "fixture")].copy()
    rrows = []
    for (kind, grp), sub in dflt.groupby(["object_kind", "group"]):
        cnt = Counter(r for rs in sub.reasons.fillna("") for r in str(rs).split(";") if r)
        rrows.append({"object_kind": kind, "group": grp, "n": len(sub), "pass": int(sub["pass"].sum()), "failed_criteria (count)": "; ".join(f"{k}:{v}" for k, v in cnt.most_common())})
    return {"grid": g, "summary": pd.DataFrame(summ), "default_reasons": pd.DataFrame(rrows)}


def absolute_criteria(fx: pd.DataFrame, df: pd.DataFrame, nat: pd.DataFrame, metrics: Sequence[str] = ("geom_tip_contact_fraction", "geom_tip_containment")) -> dict[str, dict]:
    """Proposed absolute tip-occupancy conventions (`criteria.min_tip_contact_fraction`, `criteria.min_tip_containment`; all-atom measurements). Rule (written
    with this benchmark, before any candidate evaluation): the admissible interval is (max over every non-native fixture of the registered families plus the
    random rigid decoys, min over the native fixtures); a value is proposed only if that interval is non-empty and equals its midpoint rounded to 2 decimals;
    the pass shares of every control group at the proposed value and at both ends of the interval are reported so the choice can be judged. No universal value is
    claimed: the numbers are relative to the 6X18/7KI0/7RGP/7S1M native poses measured in all-atom mode with configs/geometry.yaml."""
    out: dict[str, dict] = {}
    allatom = df[(df.predictor == "boltz2") & (df.receptor_model_id == PRIMARY) & (df.terminal_scenario == "mature")] if len(df) else df
    for m in metrics:
        if m not in fx:
            continue
        nat_fx = pd.to_numeric(fx[fx.family == "native"][m], errors="coerce")
        bad_ids = fx[(fx.family == "random_rigid_decoys") | fx.fixture_id.map(lambda f: any(p(f) for p in CA.FIXTURE_FAMILIES.values()))]
        bad = pd.to_numeric(bad_ids[m], errors="coerce")
        rec: dict[str, Any] = {"metric": m, "native_fixture_min": None if nat_fx.empty else float(nat_fx.min()), "bad_fixture_max": None if bad.empty else float(bad.max()),
                               "n_bad_fixtures": int(len(bad)), "n_bad_undefined": int(bad.isna().sum())}
        lo, hi = rec["bad_fixture_max"], rec["native_fixture_min"]
        if lo is None or hi is None or bad.isna().any() or not lo < hi:
            rec.update({"interval": None, "proposed": None, "status": "descriptive_only_no_separating_interval"})
            out[m] = rec
            continue
        prop = round((lo + hi) / 2, 2)
        rec.update({"interval": [lo, hi], "proposed": prop, "status": "proposed_midpoint_of_fixture_interval"})

        def share(sub: pd.DataFrame, t: float) -> str:
            if m not in sub or not len(sub):
                return "n/a"
            v = pd.to_numeric(sub[m], errors="coerce")
            return f"{int((v > t).sum())}/{int(v.notna().sum())}" if len(v) else "n/a"
        shares = {}
        for name, t in (("at_proposed", prop), ("just_above_bad_max", lo), ("just_below_native_min", hi - 1e-9)):
            sh = {"threshold": t}
            for lab, cids in (("full_agonist_structures", CA.AGONISTS), ("antagonist_structures", (CA.ANTAGONIST,)), ("weak_partial_structures", (CA.WEAK_PARTIAL,)),
                              ("biased_or_unspecified_structures", CA.NO_EXPECTATION)):
                sh[lab] = share(allatom[allatom.binder_id.isin(cids)] if len(allatom) else allatom, t)
            sh["shuffle_decoy_structures"] = share(allatom[allatom.binder_id.str.startswith("DECOY")] if len(allatom) else allatom, t)
            if len(nat):
                n2 = nat[nat.ref_role == "receptor_complex"]
                sh["experimental_native_complexes"] = share(n2, t)
            shares[name] = sh
        rec["pass_shares_(value > threshold)"] = shares
        out[m] = rec
    return out


def propose_thresholds(summary: pd.DataFrame, grids: Mapping[str, Sequence[Any]], current: Mapping[str, Any]) -> dict[str, dict]:
    """Prereg section 8 as a pure function. `summary` has one row per setting ('default' or '<key>=<value>') with `fixture_reject_all`; the proposed value of
    a parameter is the most permissive grid value that rejects every non-native fixture of the registered families (lower bound `min_*`: the smallest such
    value; upper bound `max_*`: the largest). None when no grid value rejects them all."""
    out: dict[str, dict] = {}
    default_ok = None
    if (summary.setting == "default").any():
        default_ok = bool(summary[summary.setting == "default"].iloc[0].fixture_reject_all)
    for key in CA.GRID_KEYS:
        grid = list(grids[key])
        ok = []
        for v in grid:
            row = summary[summary.setting == f"{key}={v}"]
            if len(row) and bool(row.iloc[0].fixture_reject_all):
                ok.append(v)
        prop = (min(ok) if key.startswith("min_") else max(ok)) if ok else None
        out[key] = {"current_default": current[key], "grid": grid, "grid_values_rejecting_all_bad_fixtures": ok, "proposed": prop,
                    "default_setting_rejects_all_bad_fixtures": default_ok,
                    "status": "proposed_from_fixtures" if prop is not None else "descriptive_only_no_grid_value_rejects_all_fixtures"}
    return out


def thresholds_yaml(T: Mapping[str, Any], d: Mapping[str, Any], A: Mapping[str, Any]) -> str:
    P = G.load_params()
    proposals = propose_thresholds(T["summary"], P["early_filter.sensitivity"], P["early_filter"])
    doc = {"schema": "thresholds_proposal/v1",
           "statement": ("PROPOSED screening conventions derived from the control benchmark (reports/control_benchmark.md) BEFORE any candidate was evaluated. They are conventions "
                         "with the sensitivity ranges below, not validated activation evidence, and they must not be retuned to admit particular candidates. Derivation rule: "
                         "reports/control_benchmark_preregistration.md section 8."),
           "written_utc": utc_now_iso(), "geometry_params_digest": P.digest(), "geometry_config_sha256": sha256_file(paths.CONFIGS / "geometry.yaml"),
           "benchmark_run_id": d["primary_run"].run_id, "early_filter_proposals": proposals,
           "pass_shares_per_grid_value": [{k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.items()} for r in T["summary"].to_dict("records")],
           "metric_labels": {m: dict(v) for m, v in A.get("labels", {}).items()},
           "absolute_tip_criteria": absolute_criteria(d["fx"], d["df"], d["nat"]),
           "absolute_tip_criteria_note": "`criteria.min_tip_contact_fraction` / `criteria.min_tip_containment` of configs/geometry.yaml were null until the coordinator adopted the midpoints (0.66 / 0.94, decision s1 advance 2026-10-13T07:52Z) from these "
                                         "intervals; the early-filter parameters above are NOT changed by this proposal (production keeps the native-relative defaults, see that decision) and remain native-relative. Both are screening conventions, never evidence of binding or activation.",
           "no_universal_thresholds": "pocket-depth and contact-count values are NOT claimed to be universal: they are relative to the 6X18 native pose measured with the same atom mode"}
    return yaml.safe_dump(doc, sort_keys=False, default_flow_style=False, width=140)


# ---------------------------------------------------------------------------------------------------------------- report text


def identity_table(d: Mapping[str, Any]) -> pd.DataFrame:
    plan = read_json(d["primary_run"].dir / "controls" / "plan.json")
    ran_b2 = {b["binder_id"]: b for j in plan["jobs"] for b in j["binders"] if j["predictor"] == "boltz2"}
    miss = {m["control_id"] for m in plan["missing_comparisons"]["boltz2"]}
    rows = []
    for c in CR.load_controls():
        cid = c["control_id"]
        b = ran_b2.get(cid)
        status = ("run (label inherited)" if b and b["label_inherited"] else "run (label NOT inherited)" if b else "missing comparison (not run)" if cid in miss else "?")
        rows.append({"control": cid, "len": c["length"], "C-terminus": f"{c['c_terminus']['form']} ({c['c_terminus']['verification']})",
                     "class (confidence)": f"{c['functional_class']} ({c['functional_class_confidence']})", "tier": c["tier"], "Boltz-2": status,
                     "structures": ",".join(r["pdb_id"] for r in c.get("structural_references", [])) or "-"})
    return pd.DataFrame(rows)


def job_table(d: Mapping[str, Any]) -> pd.DataFrame:
    f = paths.REPORTS / "resource_accounting.tsv"
    if not f.exists():
        return pd.DataFrame()
    a = pd.read_csv(f, sep="\t", dtype=str).fillna("")
    ids = set()
    for run in d["runs"].values():
        ids |= {t.task_id for t in campaign.list_tasks(run).values()}
    a = a[a.task_id.isin(ids)]
    keep = [c for c in ("task_id", "job_id", "partition_actual", "gpu_type_allocated", "elapsed_s", "gpu_hours", "gpu_peak_mem_mib", "state", "exit_code", "classification") if c in a]
    return a[keep]


def render(args) -> int:
    d = load()
    if not len(d["df"]):
        print("no merged results: run `glp1r controls collect` first")
        return 2
    A = analyse(d)
    df, fx, nat = d["df"], d["fx"], d["nat"]
    out: Path = d["dir"]
    metrics_all = [m for m, _ in CA.PRED_METRICS + CA.GEOM_METRICS]
    long = control_summary_long(df, metrics_all)
    long.to_csv(out / "results.tsv", sep="\t", index=False)
    T = None if args.no_thresholds else build_thresholds(d, A)
    md = render_markdown(d, A, T)
    atomic_write_text(paths.REPORTS / "control_benchmark.md", md)
    if T is not None:
        atomic_write_text(paths.CONFIGS / "thresholds_proposal.yaml", thresholds_yaml(T, d, A))
        T["summary"].to_csv(out / "early_filter_summary.tsv", sep="\t", index=False)
    js = {"schema": "control_benchmark_results/v1", "written_utc": utc_now_iso(), "experiment_hash": C.experiment_hash(), "n_structures": int(len(df)),
          "analysis": json.loads(json.dumps(A, default=lambda o: None if o is None else (float(o) if isinstance(o, (np.floating,)) else (int(o) if isinstance(o, np.integer) else str(o))))),
          "collect_summary": d["summary"], "failures_n": int(len(d["failures"])), "results_tsv": str(out / "results.tsv"), "structures_tsv": str(out / "results_structures.tsv")}
    atomic_write_json(out / "results.json", js)
    print(f"wrote reports/control_benchmark.md ({len(md)} chars), {out/'results.json'}")
    return 0


# The long-form markdown is assembled in controls_report_md.py to keep this module readable.
def render_markdown(d, A, T) -> str:
    from . import controls_report_md as M  # noqa: PLC0415

    return M.build(d, A, T)

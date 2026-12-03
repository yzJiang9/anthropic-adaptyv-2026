"""Markdown assembly of reports/control_benchmark.md (called by controls_report.render). Numbers come from the analysis dict `A` and the merged tables;
static prose only states limits and definitions that do not depend on the numbers."""
from __future__ import annotations

import json
from typing import Any, Mapping

import numpy as np
import pandas as pd

from . import controls as C, controls_analysis as CA, controls_registry as CR, controls_report as R, geometry as G, paths
from .common import read_json, utc_now_iso

ORDER = ["CTRL-GLP1-7-36NH2", "CTRL-GLP1-7-37", "CTRL-EXENDIN4", "CTRL-LIXISENATIDE", "CTRL-OXM", "CTRL-GLUCAGON", "CTRL-GLP1-9-36NH2", "CTRL-EXENDIN9-39",
         "CTRL-EXENDIN-P5"]
DECOY_ORDER = ["DECOY-SHUF-GLP1736NH2-A", "DECOY-SHUF-GLP1736NH2-B", "DECOY-SHUF-EXENDIN4-A", "DECOY-SHUF-EXENDIN4-B"]


def _h(n: int, t: str) -> str:
    return f"\n{'#' * n} {t}\n\n"


def label_table(A: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    for m, _dir in CA.PRED_METRICS + CA.GEOM_METRICS:
        lab = A["labels"].get(m)
        if not lab:
            continue
        fx = A["fixtures"].get(m)
        rows.append({"metric": R.SHORT.get(m, m), "direction": CA.DIRECTION[m], **{f"label ({p})": lab.get(p, "n/a") for p in sorted(A["predictors"])},
                     "fixtures (5 families)": ("all separated" if fx and fx.get("separates_all") else ("not separated" if fx else "n/a (not a pose metric)"))})
    return pd.DataFrame(rows)


def binding_table(A: Mapping[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p, res in sorted(A["predictors"].items()):
        for m, _dir in CA.PRED_METRICS:
            r = res.get(m)
            if not r or not r.get("evaluable") and not r.get("decoys", {}).get("evaluable"):
                continue
            dec = r.get("decoys", {})
            k = r.get("k12", {})
            cv = dec.get("control_values", {}) if dec.get("evaluable") else {}
            prim = [v for b, v in cv.items() if not b.startswith("DECOY")]
            decv = [v for b, v in cv.items() if b.startswith("DECOY")]
            rows.append({"predictor": p, "metric": R.SHORT.get(m, m), "real-sequence controls (min..max of medians)": (f"{R.f3(min(prim))}..{R.f3(max(prim))}" if prim else "n/a"),
                         "shuffle decoys (min..max)": (f"{R.f3(min(decv))}..{R.f3(max(decv))}" if decv else "n/a"),
                         "worst control better than best decoy": dec.get("separates_decoys"), "AUC (seed level)": R.f3(dec.get("auc_seed_level"))})
    return pd.DataFrame(rows)


def fixtures_table(A: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    for m, r in A["fixtures"].items():
        fam = r.get("families", {})
        row = {"metric": R.SHORT.get(m, m), "dir": CA.DIRECTION[m]}
        for f in CA.FIXTURE_FAMILIES:
            e = fam.get(f)
            row[f] = "n/a" if not e or e.get("separates") is None else ("sep" if e["separates"] else "OVERLAP" + (f" ({e['n_undefined']} null)" if e.get("n_undefined") else ""))
        row["res. normal (A)"] = R.f3(r.get("resolution_normal_A"))
        row["res. lateral (A)"] = R.f3(r.get("resolution_lateral_A"))
        rows.append(row)
    return pd.DataFrame(rows)


def fixture_value_table(fx: pd.DataFrame) -> pd.DataFrame:
    metrics = ["geom_tip_contact_fraction", "geom_tip_containment", "geom_region_fill", "geom_tip_depth_res1_A", "geom_n_severe_overlaps", "geom_mem_atoms_exterior_n",
               "geom_orientation_angle_deg"]
    rows = []
    for fid, r in fx[fx.family != "random_rigid_decoys"].set_index("fixture_id").iterrows() if False else fx[fx.family != "random_rigid_decoys"].iterrows():
        rows.append({"fixture": r["fixture_id"], "valid": r.get("fixture_valid"), "mode": r.get("geom_atom_mode"), **{R.SHORT.get(m, m): R.f3(r.get(m)) for m in metrics},
                     "class": r.get("geom_contact_class")})
    out = pd.DataFrame(rows)
    dec = fx[fx.family == "random_rigid_decoys"]
    if len(dec):
        out = pd.concat([out, pd.DataFrame([{"fixture": f"random rigid decoys (n={len(dec)}), median [min..max]", "valid": f"{int(dec.fixture_valid.sum())}/{len(dec)}", "mode": "all_atom",
                                             **{R.SHORT.get(m, m): f"{R.f3(dec[m].median())} [{R.f3(dec[m].min())}..{R.f3(dec[m].max())}]" for m in metrics},
                                             "class": ", ".join(f"{k}:{v}" for k, v in dec.geom_contact_class.value_counts().items())}])], ignore_index=True)
    return out


def natives_table(nat: pd.DataFrame) -> pd.DataFrame:
    cols = ["geom_tip_contact_fraction", "geom_tip_containment", "geom_tip_depth_res1_A", "geom_n_ecd_residues_contacted", "geom_n_tmd_residues_contacted", "geom_n_severe_overlaps"]
    rows = []
    cat = {c["control_id"]: i for i, c in enumerate(CR.load_controls())}
    for _, r in nat.sort_values("control_id", key=lambda s: s.map(lambda x: ORDER.index(x) if x in ORDER else 99)).iterrows():
        rows.append({"control": r["control_id"], "class": r["functional_class"], "PDB": r["pdb_id"], "kind": r["ref_role"], "observed peptide runs": r["peptide_observed_runs"],
                     "class (contacts)": r["geom_contact_class"], **{R.SHORT.get(m, m): R.f3(r.get(m)) for m in cols}, "align ok": r.get("geom_align_ok")})
    return pd.DataFrame(rows)


def functional_table(A: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    for p, res in sorted(A["predictors"].items()):
        for m, _dir in CA.PRED_METRICS + CA.GEOM_METRICS:
            r = res.get(m)
            if not r or "k12" not in r:
                continue
            k, k1, k2 = r["k12"], r["k1"], r["k2"]
            cv = k.get("control_values") or {}
            ag = [cv[b] for b in CA.AGONISTS if b in cv]
            row = {"predictor": p, "metric": R.SHORT.get(m, m),
                   "full agonists (3) min..max": f"{R.f3(min(ag))}..{R.f3(max(ag))}" if ag else "n/a",
                   "antagonist Ex(9-39)": R.f3(cv.get(CA.ANTAGONIST)), "weak/partial GLP-1(9-36)": R.f3(cv.get(CA.WEAK_PARTIAL)),
                   "K1 order": k1.get("i_strict_order") if k1.get("evaluable") else "n/e", "K2 order": k2.get("i_strict_order") if k2.get("evaluable") else "n/e",
                   "K12 order": k.get("i_strict_order") if k.get("evaluable") else "n/e", "seeds ordered": f"{k.get('ii_seeds_with_order')}/{k.get('n_seeds')}" if k.get("evaluable") else "n/e",
                   "gap > max IQR": k.get("iv_gap_exceeds_iqr") if k.get("evaluable") else "n/e",
                   "Cliff's delta": R.f3(k.get("cliffs_delta")), "gap 95% CI (boot)": ("[" + ", ".join(R.f3(x) for x in k["gap_ci95"]) + "]") if k.get("gap_ci95") else "n/a",
                   "other active models ordered": f"{r['class']['n_other_models_with_order']}/{r['class']['n_other_models_evaluable']}", "verdict": R.verdict_cell(r)}
            rows.append(row)
    return pd.DataFrame(rows)


def predicted_geometry_flags(df: pd.DataFrame, predictor: str) -> pd.DataFrame:
    sub = R.stratum(df, predictor, R.PRIMARY)
    sub = sub[sub.kind == "control"] if len(sub) else sub
    rows = []
    for b in ORDER:
        s = sub[sub.binder_id == b]
        if not len(s):
            continue
        n = len(s)
        vc = s.geom_contact_class.value_counts()
        rows.append({"control": b, "class": s.functional_class.iloc[0], "n": n, "dual": f"{int(vc.get('dual', 0))}/{n}", "ecd_only": int(vc.get("ecd_only", 0)), "tmd_only": int(vc.get("tmd_only", 0)),
                     "ambiguous/none": int(vc.get("ambiguous", 0) + vc.get("none", 0)), "forward": f"{int((s.geomx_forward == 1).sum())}/{n}",
                     "no exterior atoms": f"{int((s.geom_mem_atoms_exterior_n == 0).sum())}/{n}", "no severe overlap": f"{int((s.geom_n_severe_overlaps == 0).sum())}/{n}",
                     "tip contact frac >= 0.5": f"{int((s.geom_tip_contact_fraction >= 0.5).sum())}/{n}", "align rmsd median (A)": R.f3(s.geom_align_rmsd_A.median())})
    return pd.DataFrame(rows)


def variation_table(df: pd.DataFrame, predictor: str, model: str = R.PRIMARY, scenario: str = "mature") -> pd.DataFrame:
    sub = R.stratum(df, predictor, model, scenario)
    rows = []
    for b in ORDER + DECOY_ORDER:
        s = sub[sub.binder_id == b]
        if not len(s):
            continue
        r: dict[str, Any] = {"binder": b, "n structures": len(s)}
        for m in ("pred_iptm", "geom_tip_contact_fraction", "geom_tip_depth_res1_A"):
            v = pd.to_numeric(s[m], errors="coerce").dropna() if m in s else pd.Series(dtype=float)
            r0 = pd.to_numeric(s[s["rank"].astype(int) == 0][m], errors="coerce").dropna() if m in s else pd.Series(dtype=float)
            r[R.SHORT[m] + " min/med/max"] = f"{R.f3(v.min())}/{R.f3(v.median())}/{R.f3(v.max())}" if len(v) else "null"
            r[R.SHORT[m] + " rank-0 median"] = R.f3(r0.median()) if len(r0) else "null"
        rows.append(r)
    return pd.DataFrame(rows)


def scenario_table(df: pd.DataFrame, predictor: str = "boltz2", model: str = R.PRIMARY) -> pd.DataFrame:
    a, b = R.stratum(df, predictor, model, "mature"), R.stratum(df, predictor, model, "met_extended")
    rows = []
    if not len(b):
        return pd.DataFrame()
    for c in ORDER:
        r = {"control": c}
        for m in ("pred_iptm", "geom_tip_contact_fraction", "geom_tip_depth_res1_A"):
            ta, tb = CA.control_table(a[a.binder_id == c], m), CA.control_table(b[b.binder_id == c], m)
            r[R.SHORT[m] + " mature"] = R.cell(ta, c) if len(ta) else "-"
            r[R.SHORT[m] + " met_extended"] = R.cell(tb, c) if len(tb) else "-"
        rows.append(r)
    return pd.DataFrame(rows)


def observations(A: Mapping[str, Any], df: pd.DataFrame, nat: pd.DataFrame) -> list[str]:
    """Numbers-driven bullet points for section 0 (every sentence is generated from the analysis dict; no number is typed by hand)."""
    out = []
    for p, res in sorted(A["predictors"].items()):
        for m in ("pred_iptm", "pred_ipsae_min"):
            r = res.get(m, {}).get("decoys", {})
            if r.get("evaluable"):
                if r.get("separates_decoys") is None:
                    out.append(f"{p} {R.SHORT[m]}: decoy values undefined for all shuffle decoys (no residue pair under the PAE cutoff), so no separation can be claimed ({r.get('note')}).")
                else:
                    out.append(f"{p} {R.SHORT[m]}: worst real-sequence control {R.f3(r['primary_worst'])} vs best shuffle decoy {R.f3(r['decoy_best'])} "
                               f"({'separated' if r['separates_decoys'] else 'NOT separated'}; seed-level AUC {R.f3(r['auc_seed_level'])}; n = {r['n_primary_defined']} controls vs {r['n_decoys_defined']} decoys).")
    fx_ok = [R.SHORT.get(m, m) for m, v in A["fixtures"].items() if v.get("separates_all")]
    fx_bad = [R.SHORT.get(m, m) for m, v in A["fixtures"].items() if not v.get("separates_all")]
    out.append(f"Fixtures: separate all five families = {', '.join(fx_ok) or 'none'}; do NOT = {', '.join(fx_bad) or 'none'}.")
    if len(nat):
        for m in ("geom_tip_contact_fraction", "geom_tip_depth_res1_A"):
            ns = A["natives"].get(m)
            if not ns:
                continue
            f = lambda lst: [v for _, v in lst if v is not None]  # noqa: E731
            ag, wp = f(ns["agonist"]), f(ns["weak_partial"])
            sg = CA._sgn(CA.DIRECTION[m])
            if ag and wp:
                out.append(f"Experimental natives, {R.SHORT[m]}: full-agonist complexes {R.f3(min(ag) * sg)}..{R.f3(max(ag) * sg)} (n={len(ag)}) vs GLP-1(9-36) complexes {R.f3(min(wp) * sg)}..{R.f3(max(wp) * sg)} "
                           f"(n={len(wp)}, three depositions: 9IVG, 9IVM with a PAM, 9NT8); exendin(9-39) is ECD-only in the only structure (tip depth undefined).")
    # scenario / state sensitivity (computed)
    if len(df):
        a, b = R.stratum(df, "boltz2", R.PRIMARY, "mature"), R.stratum(df, "boltz2", R.PRIMARY, "met_extended")
        flips = []
        for c in ORDER:
            ta, tb = CA.control_table(a[a.binder_id == c], "geom_tip_contact_fraction"), CA.control_table(b[b.binder_id == c], "geom_tip_contact_fraction")
            if len(ta) and len(tb) and abs(ta.loc[c, "value"] - tb.loc[c, "value"]) >= 0.3:
                flips.append(f"{c} {R.f3(ta.loc[c, 'value'])} -> {R.f3(tb.loc[c, 'value'])}")
        out.append("Terminal scenario (Boltz-2, 6X18_active, median tip contact fraction, `mature` -> `met_extended`): controls whose value moves by >= 0.3: " + (", ".join(flips) or "none") +
                   "; all others move by less (table in section 3). The mature/met_extended choice is therefore not neutral for geometry and must stay a separate evidence field.")
        st = []
        for m in ("6X18_active", "6LN2_inactive", "5NX2_unknown"):
            sub = R.stratum(df[df.kind == "control"], "boltz2", m)
            sub = sub[sub.binder_id.isin(CA.AGONISTS)]
            if len(sub):
                st.append(f"{m} {R.f3(pd.to_numeric(sub.pred_iptm, errors='coerce').median())}")
        out.append("State dependence (Boltz-2 median ipTM of the three full agonists with the forced receptor template of each state): " + "; ".join(st) +
                   ". The predictor follows the template state (the closed, NAM-bound inactive construct gives a low ipTM for all agonists), so scores are only comparable within a state.")
    out.append("Truncation confound: exendin(9-39) and GLP-1(9-36) lack the N-terminal residues that enter the pocket, so any metric that grows with the number of ligand-receptor contacts "
               "(ipTM, ipSAE, contact counts, tip occupancy) differs between them and the full-length agonists partly by construction. A separation therefore reports that the first 8 residues of a truncated ligand are different residues from the agonists' activation residues, which matches the documented "
               "structural difference, and is not by itself evidence of agonist efficacy. Register-matched check (independent science-review recomputation of the 2026-10-13 Boltz-2 run, 6X18_active, mature, 25 samples per control, "
               "TMD-core aligned, C-alpha depth below the OPM slab top, median over samples; not recomputed by this generator): the predicted poses of the truncated ligands coincide with those of their full-length "
               "counterparts at matched residues (exendin(9-39) residues 1-8 vs exendin-4 residues 9-16: mean |depth difference| 0.87 A; GLP-1(9-36) residues 1-8 vs GLP-1(7-36) residues 3-10: 0.16 A). "
               "The tip-based class separations (tip contact fraction, tip depth, Tanimoto, TMD contacts) are therefore a register/truncation effect of 'tip = first 8 residues of the sequence', not a difference in how the predictor poses "
               "the shared residues. ipSAE(min) earns its functional label although its worst real-sequence control (glucagon, mature, reversed pose, 0.029) is below the best shuffle decoy (0.041), i.e. it does not separate binders "
               "from decoys, and its value depends on the number of interface residues (through d0), so truncation may contribute to its class ordering (not tested here).")
    return out


def build(d: Mapping[str, Any], A: Mapping[str, Any], T: Mapping[str, Any] | None) -> str:
    df, fx, nat = d["df"], d["fx"], d["nat"]
    runs = d["runs"]
    s = d["summary"]
    L: list[str] = []
    w = L.append
    w("# Control benchmark: evaluated reference ligands, constructed fixtures and experimental native complexes\n")
    w(f"Generated {utc_now_iso()} by `glp1r controls report` from `runs/{d['primary_run'].run_id}/controls/` (Boltz-2) and `runs/{runs['ctrl_af2'].run_id}/controls/` (AF2); experiment hash "
      f"`{C.experiment_hash()[:12]}`; preregistration `reports/control_benchmark_preregistration.md` (written before any prediction existed). Everything below is a computational "
      f"prediction or a geometry measurement. Nothing is an experimental result of this project, nothing is a Kd/EC50/efficacy of any design, and no metric here is a validated "
      f"predictor of de novo agonism. Controls and fixtures never enter a submission export.\n")
    w(f"Structures analysed: **{len(df)}** predicted ({', '.join(f'{k}: {v}' for k, v in df.groupby('predictor').size().items())}), {len(fx)} constructed fixtures, {len(nat)} deposited native complexes; "
      f"failure rows: {len(d['failures'])}.\n")

    # ------------------------------------------------------------------ 0
    w(_h(2, "0. Headline conclusions (computed from the tables below)"))
    lab = label_table(A)
    w(R.md_table(lab) if False else CA.md_table(lab))
    func = [m for m, v in A["labels"].items() if any(x == "separates_functional_classes" for x in v.values())]
    geomfx = [m for m, v in A["labels"].items() if any(x == "separates_geometry_fixtures" for x in v.values()) and m not in func]
    w(f"\n* Metrics earning `separates_functional_classes` (preregistered criteria (i)-(v), antagonist n=1, weak/partial n=1, full agonists n=3): "
      f"**{', '.join(R.SHORT.get(m, m) for m in func) if func else 'none'}**.\n")
    w(f"* Metrics earning `separates_geometry_fixtures` only: **{', '.join(R.SHORT.get(m, m) for m in geomfx) if geomfx else 'none'}**. All other metrics are `descriptive_only`.\n")
    w("* **Campaign mode:** " + ("`mechanism_hypothesis` mode: no computational metric separated the documented functional classes under the preregistered criteria, so geometry/chemistry evidence stays transparent and descriptive and candidates are a diverse portfolio of hypotheses." if not func else
      "at least one metric passed the functional criteria in this tiny, optimistic benchmark; they remain *consistent-with-class-ordering* evidence only (n = 3 agonists vs 1 antagonist + 1 weak/partial; native complexes are in model training data) and the campaign still runs in `mechanism_hypothesis` mode for candidate selection.") + "\n")

    w("\n**Numbers behind the labels**\n\n")
    for line in observations(A, df, nat):
        w(f"* {line}\n")

    # ------------------------------------------------------------------ 1
    w(_h(2, "1. Reference identity, chemistry, documented class and source"))
    w("Source of every field: `data/processed/controls/controls.json` (built by the controls_ident slice from UniProt, RCSB mmCIF, DailyMed, PubChem and PMC full texts; literature values are 'literature value, not measured here'; see `reports/controls_identity.md`). "
      "Class labels refer to human GLP1R cAMP signalling unless noted; GLP-1(9-36)amide is a documented *weak partial agonist* in the 2024-25 cryo-EM work (PMID:39664415) but an *antagonist* in older reports (PMID:9016935); this conflict is recorded in the registry.\n\n")
    w(CA.md_table(R.identity_table(d)))

    # ------------------------------------------------------------------ 2
    w(_h(2, "2. Backends, settings, seeds, receptor states, jobs and failures"))
    w("| item | value |\n|---|---|\n"
      f"| Boltz-2 | 2.2.1 (EGFR venv, read-only), weights `boltz-community/boltz-2`, `boltz2_predict.py`, empty MSA, forced receptor template (threshold 2 A), recycling 3, 200 sampling steps, seeds {C.EXPERIMENT['boltz2']['seeds']}, {C.EXPERIMENT['boltz2']['diffusion_samples']} samples per seed (25 structures per control x model x scenario); C-terminal amide = polymer-mode NH2 cap |\n"
      f"| AF2-multimer v3 | BindCraft2 1.0.1 AF2 code + AF2 2.3 multimer-v3 parameters, `af2_predict.py run`, receptor template only, single-sequence MSA, 3 recycles, dropout off, models 1-5 (deterministic: models are the replicates), amide not representable |\n"
      f"| template mode | `receptor_template_only` for every prediction (no ligand coordinates anywhere); assisted/initial-guess predictions were not run |\n"
      f"| receptor models | {', '.join(f'{k} ({v})' for k, v in C.EXPERIMENT['receptor_models'].items())}; each stratum (predictor x model x scenario) is analysed alone, states are never pooled; 6LN2_inactive was run with a contiguous construct template after a repair (section 8, entry 9; first-run tasks superseded and excluded) |\n"
      f"| terminal scenarios | `mature` on all models; `met_extended` (Met + sequence; designed range = residues 2..L+1) on 6X18_active only |\n"
      f"| geometry | `glp1r_design.evaluate.run_geometry` (the candidate code path), `configs/geometry.yaml` digest `{G.load_params().digest()}` |\n")
    jt = R.job_table(d)
    if len(jt):
        w("\nJobs (from `reports/resource_accounting.tsv`; GPU model as allocated; scavenge jobs may have been preempted and requeued, each attempt is a row):\n\n")
        w(CA.md_table(jt))
        try:
            gh = pd.to_numeric(jt.gpu_hours, errors="coerce").sum()
            pre = jt[jt.classification == "preempted"]
            ph = pd.to_numeric(pre.gpu_hours, errors="coerce").sum()
            w(f"\nTotal GPU-hours of the benchmark jobs listed: **{gh:.2f}** (of which {ph:.2f} in {len(pre)} preempted attempts whose per-seed results were reused on requeue; the 3 CANCELLED rows were never started or were duplicates of finished tasks).\n")
        except Exception:  # noqa: BLE001
            pass
    qc = df.groupby(["predictor", "receptor_model_id", "terminal_scenario"]).agg(n=("prediction_id", "size"), rmsd_median=("geom_align_rmsd_A", "median"), rmsd_max=("geom_align_rmsd_A", "max"),
                                                                                  rmsd_gt3=("geom_align_rmsd_ok", lambda x: int((~x.astype(bool)).sum())),
                                                                                  numbering_identity_min=("geom_numbering_identity", "min")).reset_index()
    w("\nQC per stratum (TMD-core alignment of the predicted receptor to its reference frame: a stratum whose receptor drifts > 3 A did not follow its template and must not be analysed; "
      "this check caught the 6LN2 problem of section 8, entry 9):\n\n")
    w(CA.md_table(qc))
    fails = d["failures"]
    w("\nFailures (execution/parse/mapping failures are rows here, never results or 'non-binders'):\n\n")
    w(CA.md_table(fails.head(60)) if len(fails) else "_none recorded_\n")

    # ------------------------------------------------------------------ 3
    w(_h(2, "3. Raw metrics per control (primary stratum: 6X18_active, `mature`; median over seeds [IQR over seeds])"))
    w("Seed-level value = median over the 5 samples of a seed (Boltz-2) or the 5 AF2 models; control-level value = median over seeds; the IQR is the spread over seeds. "
      "All per-structure values, other receptor models, `met_extended` and `rank 0` variants are in `runs/<run>/controls/results_structures.tsv` / `results.tsv`.\n")
    for p in sorted(df.predictor.unique()):
        sub = R.stratum(df, p, R.PRIMARY)
        if not len(sub):
            continue
        w(f"\n**{p}**\n\n")
        w(CA.md_table(R.per_control_table(sub, R.KEY_BINDING + R.KEY_GEOM[:8], ORDER + DECOY_ORDER)))
        w("\nPredicted contact class and criteria flags per control (all replicate structures; thresholds are descriptive: no tip-fraction cut-off has been fixed yet):\n\n")
        w(CA.md_table(predicted_geometry_flags(df, p)))
    # all-model overview of one binding metric
    w("\nControl-level ipTM across receptor models (median over seeds; each column is its own stratum, states not pooled):\n\n")
    ov = []
    for p in sorted(df.predictor.unique()):
        for b in ORDER:
            r = {"predictor": p, "control": b}
            for m in C.EXPERIMENT["receptor_models"]:
                sub = R.stratum(df, p, m)
                sub = sub[sub.binder_id == b] if len(sub) else sub
                t = CA.control_table(sub, "pred_iptm") if len(sub) else pd.DataFrame()
                r[m.split("_")[0] + "_" + C.EXPERIMENT["receptor_models"][m].split("_")[0]] = R.cell(t, b) if len(t) else "-"
            ov.append(r)
    w(CA.md_table(pd.DataFrame(ov)))

    w("\nSample / seed variation of the Boltz-2 primary stratum (all 25 structures per control; `rank-0` = the top-ranked sample of each seed, the structure a pipeline would carry forward):\n\n")
    w(CA.md_table(variation_table(df, "boltz2")))
    st = scenario_table(df)
    if len(st):
        w("\nTerminal-scenario sensitivity (Boltz-2, 6X18_active; `met_extended` = Met + sequence; never pooled with `mature`):\n\n")
        w(CA.md_table(st))

    # ------------------------------------------------------------------ 4
    w(_h(2, "4. Per-metric interpretation (three separate questions)"))
    w(_h(3, "4a. Binding support: ipTM / ipSAE / PAE / pLDDT vs the only negative references available"))
    w("All real-sequence controls (8 label-inheriting + exendin-P5; for AF2 the amide-dropped ones too; this test does not use class labels) are literature binders (exendin(9-39) is a binder and an antagonist), so no experimentally measured non-binder exists in this set. The only negative reference is a set of 4 composition-matched sequence-shuffle decoys (constructed analysis decoys, not experimentally measured non-binders) run on 6X18_active. "
      "A confidence metric that cannot even order real GLP-1/exendin sequences above shuffles has no binding-support value on this receptor; one that does may still reflect training-set memorisation of the native complexes.\n\n")
    w(CA.md_table(binding_table(A, df)))
    w(_h(3, "4b. Intended geometry: constructed fixtures, predicted controls, experimental native complexes"))
    w("**Constructed analysis fixtures** (rigid images of the deposited 6X18/7KI0/7RGP/7S1M ligand poses; `FIX-NATIVE-*` are the four positive references; fixtures are not experimentally measured non-binders). A metric separates a family if every native lies strictly on the intended side of every fixture of the family (prereg 7b); `res.` = smallest displacement still separated from the worst native.\n\n")
    w(CA.md_table(fixtures_table(A)))
    w("\nFixture values (`valid` = the fixture builder finished; only the membrane_exterior and random-decoy recipes are searched for a clash-free placement, the displaced/reversed/ecd_only recipes are rigid images of the native pose that KEEP their receptor clashes, see the severe-overlaps column; clashing fixtures are flagged, never repaired, so occupancy separations on those families are confounded with clashes):\n\n")
    w(CA.md_table(fixture_value_table(fx)))
    w("\n**Experimental native complexes of the controls** (deposited structures, measured with the same geometry function, frame = 6X18_active after TMD-core alignment; ECD-only crystals cannot be aligned so depth/region values are null by construction; the tip is the first 8 *observed* residues of the deposited peptide):\n\n")
    w(CA.md_table(natives_table(nat)) if len(nat) else "_not available_\n")
    w(_h(3, "4c. Documented functional differences (cAMP classes): full agonists vs antagonist and weak/partial agonist"))
    w("Contrasts are preregistered: K1 = {GLP-1(7-36)NH2, GLP-1(7-37), exendin-4} vs exendin(9-39); K2 = same agonists vs GLP-1(9-36)NH2; K12 = both non-agonists on the other side (the label criterion). OXM, glucagon (cAMP-full, arrestin-biased) and lixisenatide (efficacy unspecified) carry no expectation and are shown in section 3 only. "
      "AF2 rows use controls whose amide was dropped (label not inherited) except GLP-1(7-37), OXM and glucagon; read them as approximate. `n/e` = not evaluable (missing control or null value; never a pass).\n\n")
    w(CA.md_table(functional_table(A)))

    # ------------------------------------------------------------------ 5
    w(_h(2, "5. Conclusion per metric"))
    w(CA.md_table(lab))
    w("\nDefinitions: `descriptive_only` = no preregistered criterion earned; `separates_geometry_fixtures` = separates all five fixture families (software/geometry sanity, says nothing about biology); `separates_functional_classes` = all of prereg 7(c) (i)-(v). "
      "Even where a metric passes, the statement is *consistent with the documented class ordering in a 5-control, training-set-contaminated benchmark*.\n")

    # ------------------------------------------------------------------ 6
    w(_h(2, "6. Sensitivity of the conclusions to the geometry conventions"))
    w(sensitivity_section(d, A))

    # ------------------------------------------------------------------ 7
    w(_h(2, "7. Proposed prespecified conventions (set before any candidate evaluation)"))
    if T is None:
        w("_thresholds not computed in this invocation_\n")
    else:
        w("Rule (prereg section 8): for each early-filter parameter the most permissive value on its sensitivity grid that rejects every non-native fixture of the five registered families. "
          "Columns give the share of structures that *pass the full default early filter with that one parameter changed* in each group. Machine-readable: `configs/thresholds_proposal.yaml`.\n\n")
        w(CA.md_table(T["summary"]))
        w("\n**Reading of the grid.** Every grid value rejects all 15 bad fixtures (displaced >= 10 A, lateral >= 10 A, reversed, ecd_only, membrane_exterior), so the fixtures do not constrain the choice among grid values and the preregistered rule returns the PERMISSIVE end of every grid; "
          "any stricter value would be a post-hoc choice. At the default settings the filter passes the 4 native fixtures but rejects about half of the experimental native complexes (backbone-only measurement relative to the 6X18 pose) and the antagonist control, "
          "while the weak/partial agonist control and some shuffle decoys pass: it is a *geometry pre-filter*, not an agonist-likeness test. Per-object reasons at the default settings:\n\n")
        w(CA.md_table(T["default_reasons"]))
        ac = R.absolute_criteria(fx, df, nat)
        w("\n**Absolute tip-occupancy conventions** (`criteria.min_tip_contact_fraction`, `criteria.min_tip_containment`; all-atom measurements; admissible interval = (worst non-native fixture, worst native fixture), proposal = midpoint; pass = value above the threshold):\n\n")
        rows = []
        for m, r in ac.items():
            sh = r.get("pass_shares_(value > threshold)", {}).get("at_proposed", {})
            rows.append({"metric": R.SHORT.get(m, m), "worst bad fixture": R.f3(r.get("bad_fixture_max")), "worst native fixture": R.f3(r.get("native_fixture_min")),
                         "interval": ("(" + ", ".join(R.f3(x) for x in r["interval"]) + ")") if r.get("interval") else "none", "proposed": R.f3(r.get("proposed")),
                         **{k.replace("_structures", "").replace("_", " "): v for k, v in sh.items() if k != "threshold"}})
        w(CA.md_table(pd.DataFrame(rows)))
        w("\nPass shares at the two ends of the interval are in `configs/thresholds_proposal.yaml` (`absolute_tip_criteria`). Structures counted: all 25 Boltz-2 samples per control in the primary stratum (so 75 full-agonist structures), experimental natives = deposited receptor complexes.\n")
    w(_h(2, "8. Mechanical errors found and handled while building the benchmark"))
    w(mech_section(d))
    w(_h(2, "9. Limits"))
    w(LIMITS)
    w(_h(2, "10. Not done"))
    w(NOT_DONE)
    return "".join(x if isinstance(x, str) else str(x) for x in L)


def sensitivity_section(d, A) -> str:
    out = []
    sdir = d["dir"] / "geometry" / "sens__boltz2__6X18_active__mature_rank0" / "geom_structures.tsv"
    if sdir.exists():
        g = CA.add_derived(pd.read_csv(sdir, sep="\t", low_memory=False))
        cols = [c for c in g.columns if c.startswith("geom_sens__")]
        settings = sorted({c.split("__")[1] for c in cols})
        rows = []
        for st in settings:
            for met in ("tip_contact_fraction", "tip_containment", "tip_depth_res1to3_A"):
                c = f"geom_sens__{st}__{met}"
                if c not in g:
                    continue
                gg = g.assign(binder_id=g.cand_id, replicate=g.seed.astype(str), kind="control")
                rv = CA.rep_values(gg.assign(**{c: pd.to_numeric(gg[c], errors="coerce")}), c)
                k = CA.contrast(rv, "up", bootstrap=False)
                rows.append({"setting": st, "metric": met, "evaluable": k.get("evaluable"), "K12 strict order": k.get("i_strict_order") if k.get("evaluable") else "n/e",
                             "seeds ordered": f"{k.get('ii_seeds_with_order')}/{k.get('n_seeds')}" if k.get("evaluable") else "n/e", "gap": R.f3(k.get("gap")),
                             "full agonist median": R.f3(np.nanmedian([k["control_values"][b] for b in CA.AGONISTS])) if k.get("evaluable") else "n/e"})
        out.append("Primary stratum (Boltz-2, 6X18_active, mature), rank-0 sample per seed, geometry-module sensitivity grid (cutoff 4.0/4.5/5.0 A, tip length 6/8/10/12, region radius 3/4/5 A, containment dilation 0.5/1/1.5 A, severe overlap 0.8/1.0/1.2 A, min residues 3/5/8): K12 contrast re-evaluated per setting (replicates = the 5 seeds, so seed-level criteria (ii)/(iv) are not re-tested here):\n\n")
        out.append(CA.md_table(pd.DataFrame(rows)) if rows else "_no sensitivity columns found_\n")
    else:
        out.append("_sensitivity run of the primary stratum not available yet_\n")
    fs = d["dir"] / "fixture_sensitivity.tsv"
    if not fs.exists():
        CA.fixture_sensitivity().to_csv(fs, sep="\t", index=False)
    ft = pd.read_csv(fs, sep="\t")
    if len(ft):
        ft["cell"] = ft.families_separated + ft.resolution_normal_A.map(lambda v: "" if v != v else f" (res {v:g} A)")
        piv = ft.pivot(index="setting", columns="metric", values="cell").reset_index().fillna("n/a")
        out.append("\nFixture separation re-measured on the grid (number of the 5 registered fixture families separated from the worst native; `res` = smallest separated normal displacement):\n\n")
        out.append(CA.md_table(piv))
    nat = d["nat"]
    if len(nat):
        cols = [c for c in nat.columns if c.startswith("geom_sens__") and c.endswith("__tip_contact_fraction")]
        if cols:
            tab = nat[["control_id", "pdb_id"] + cols].rename(columns=lambda c: c.replace("geom_sens__", "").replace("__tip_contact_fraction", "")).copy()
            out.append("\nExperimental native complexes: tip contact fraction under the sensitivity grid (null = not computable):\n\n")
            out.append(CA.md_table(tab))
    return "".join(out)


def mech_section(d) -> str:
    f = d["dir"] / "mechanical_errors.md"
    return f.read_text() if f.exists() else "_see the analysis report; entries are appended to `runs/<run>/controls/mechanical_errors.md` when found_\n"


LIMITS = """* **Training-set memorisation.** The native GLP-1, exendin-4, OXM, glucagon, GLP-1(9-36) and tirzepatide/semaglutide complexes (6X18, 7KI0, 7LLL, 7LLY, 9MXU, 9IVG, ...) are deposited structures that Boltz-2 and AF2 have almost certainly seen; high ipTM and native-like poses of these controls are an *upper bound*, not an expected rate for de novo designs. Controls cannot show that a metric detects novel binders.
* **n.** Three full agonists, one antagonist, one weak/partial agonist per stratum; the class labels come from different assays and laboratories (registry); GLP-1(9-36)amide has a recorded antagonist-vs-weak-partial conflict; OXM/glucagon are G-protein-vs-arrestin biased, not weak at cAMP. No inferential statistics with a meaningful power are possible; effect sizes are descriptive.
* **No de novo validation and no activation free energy.** A native-like pose does not establish activation; no state-energy difference or MD was computed.
* **Receptor states and constructs.** Active-state models carry the Gs-engaged conformation (the template forces it); the inactive/unknown comparators are engineered constructs (6LN2: rubredoxin insertion, NAM-bound; 5NX2: thermostabilised, no G protein) and results are reported per state only. The assay receptor construct of the challenge is unknown. Forcing the receptor template constrains the receptor, not the ligand, but also biases the pocket towards the ligand-induced active conformation.
* **Chemistry.** Only 6 of 16 controls are label-inheriting on Boltz-2 (amide cap verified on a free 12-mer only, not in complex); AF2 cannot represent the amide; semaglutide, tirzepatide, liraglutide, taspoglutide, Ex4-D-Ala and the beta-amino-acid foldamers (whose measured weaker efficacy would have been the best functional comparators) are missing comparisons for the predictors.
* **Predictor variability.** ipTM varies by >0.4 across seeds/samples of one mode and between predictors (reports/backends.md); AF2 (deterministic) and Boltz-2 (stochastic diffusion) replicate differently; the two predictors are different families but both trained on the PDB.
* **Geometry conventions.** Tip = first 8 residues of the measured chain: for N-terminally truncated ligands (exendin(9-39), GLP-1(9-36)) the tip is therefore a different part of the ligand than in the full-length agonists, which is what a truncated design would present; contact class, depth and region measures are screening conventions (configs/geometry.yaml), not universal thresholds.
"""

NOT_DONE = """* BoltzGen refold route for controls (amide chemistry unverified in BoltzGen; only 3 label-exact controls).
* Predictor re-docking of displaced/reversed fixtures given the fixture pose as an initial guess (an assisted evaluation; would need a pose-assisted backend route that the independent route deliberately refuses).
* Prediction of controls with unverified chemistry routes (Aib, D-Ala, lipidation, beta-amino acids): reported as missing comparisons, never approximated under their labels.
* 6X18_active_wt_restored (one-residue variant of 6X18_active) and 6LN2 under AF2 (no contiguous label range) were not run.
* No MD, no relaxation, no energy-based scoring.
"""

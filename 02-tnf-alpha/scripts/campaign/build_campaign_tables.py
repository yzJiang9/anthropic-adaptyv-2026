#!/usr/bin/env python
"""Formal campaign tables (replace the pilot-stage tables, which are kept as tables/pilot_*.csv):
  tables/candidates.csv        one row per registered design (generated, screened, rejected, research set, selected) with the columns required by the project spec
  tables/prediction_runs.csv   one row per ACTUAL run: BoltzGen generation-time refold, Boltz-2 (design x species x seed), AF2-multimer (design x species x model x seed x mode)
  tables/rejection_log.csv     one row per design that did not advance, with the stage and the failed criterion
Everything is read from files; a missing value stays empty (never 0, never 'pass'). human_support / mouse_support are conservative composites
min(AF2 worst model ipSAE, Boltz-2 median ipSAE) per species (mouse = structural compatibility only; neither predictor discriminates mouse binding).
usage: build_campaign_tables.py [--selection tables/final_selection.tsv]
"""
import argparse, glob, os, shutil, sys
import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
T = f"{PROJ}/tables"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--selection", default=f"{T}/final_selection.tsv"); a = ap.parse_args()
    for n in ("candidates.csv", "prediction_runs.csv", "rejection_log.csv"):                  # keep the pilot-stage tables once, never overwrite the archive
        if os.path.exists(f"{T}/{n}") and not os.path.exists(f"{T}/pilot_{n}"): shutil.copy2(f"{T}/{n}", f"{T}/pilot_{n}")
    reg = pd.read_csv(f"{T}/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    u = pd.read_csv(f"{T}/unified_candidates.tsv", sep="\t", index_col=0)
    sys.path.insert(0, f"{PROJ}/scripts/campaign")
    import subprocess
    subprocess.run([f"{PROJ}/environment/venv_analysis/bin/python", f"{PROJ}/scripts/campaign/final_select.py", "--pool", "all", "--out", f"{PROJ}/work/_fs_all.tsv", "--log", f"{PROJ}/work/_fs_all_log.tsv"], check=True, capture_output=True)
    gl = pd.read_csv(f"{PROJ}/work/_fs_all_log.tsv", sep="\t", index_col=0)
    rs = set(pd.read_csv(f"{T}/research_set_v1.tsv", sep="\t", index_col=0).index) if os.path.exists(f"{T}/research_set_v1.tsv") else set()
    sel = pd.read_csv(a.selection, sep="\t") if os.path.exists(a.selection) else pd.DataFrame(columns=["design_id"])
    selected = set(sel.design_id)
    # generation-stage tiers (BoltzGen filters) for designs that were never validated
    tiers = pd.concat([pd.read_csv(f, sep="\t") for f in (f"{T}/wave2_tiers.tsv", f"{T}/wave3_tiers.tsv", f"{T}/pilot1_tiers.tsv") if os.path.exists(f)], ignore_index=True, sort=False).drop_duplicates("design_id").set_index("design_id")
    mono = pd.read_csv(f"{T}/shortlist_monomer.tsv", sep="\t").set_index("design_id") if os.path.exists(f"{T}/shortlist_monomer.tsv") else pd.DataFrame()
    dev = pd.read_csv(f"{T}/shortlist_developability.tsv", sep="\t").set_index("design_id") if os.path.exists(f"{T}/shortlist_developability.tsv") else pd.DataFrame()
    nov = pd.read_csv(f"{T}/shortlist_novelty.tsv", sep="\t").set_index("design_id") if os.path.exists(f"{T}/shortlist_novelty.tsv") else pd.DataFrame()
    per = pd.concat([pd.read_csv(f, sep="\t").assign(source_table=os.path.basename(f)) for f in sorted(glob.glob(f"{T}/af2mm_af2_*.tsv")) if "agg" not in f and "cal" not in f and "neg1" not in f], ignore_index=True)
    per = per[per.design_id.astype(str).str.startswith("tnf_")].drop_duplicates(["prediction", "seed", "recycles"], keep="last")
    best_af2 = {}
    for sp in ("human", "mouse"):
        x = per[(per.species == sp) & (per["mode"] == "fused_template") & (per.seed == 0)].sort_values("ipsae_binder_to_target", ascending=False).drop_duplicates("design_id")
        best_af2[sp] = x.set_index("design_id").cif
    rows, rej = [], []
    for d, r in reg.iterrows():
        row = u.loc[d] if d in u.index else None
        hs = ms = None
        if row is not None:
            vh = [v for v in (row.af2_h_ipsae_min, row.boltz_h_ipsae_median) if v == v]; vm = [v for v in (row.af2_m_ipsae_min, row.boltz_m_ipsae_median) if v == v]
            hs = min(vh) if len(vh) == 2 else None; ms = min(vm) if len(vm) == 2 else None
        if d in selected: status, why = "shortlist_provisional", "passes every gate of the rules version in tables/final_selection.tsv (tier column); NOT a final selection: awaiting final researcher selection"
        elif d in rs: status, why = "research_set", ""
        elif row is None:
            t = tiers.loc[d] if d in tiers.index else None
            if t is not None and not (bool(t.get("tier0_pass", True)) and (bool(t.get("tier1_pass", False)) or bool(t.get("tier1_composition_waiver", False)))):
                status, why = "rejected_generation_filter", ";".join(x for x in (str(t.get("tier0_fail", "") or ""), "" if bool(t.get("tier1_pass", False)) else "boltzgen_pass_filters_false") if x and x != "nan")
            else: status, why = "generated_not_validated", ""
        else:
            g = gl.loc[d] if d in gl.index else None
            gates = [c for c in gl.columns if c.startswith("G")]
            bz_low = (row.boltz_h_ipsae_median == row.boltz_h_ipsae_median and row.boltz_m_ipsae_median == row.boltz_m_ipsae_median and row.boltz_h_ipsae_median < 0.30 and row.boltz_m_ipsae_median < 0.30)
            if g is not None and bool(g.all_pass): status, why = "gate_pass_not_in_research_set", ""
            elif g is not None and g.G2_af2_human == "fail": status, why = "rejected_af2_human", f"G2: AF2 human worst-model ipSAE {row.af2_h_ipsae_min:.2f} / mean iPAE {row.af2_h_ipae_mean:.1f}"
            elif g is not None and g.G2_af2_human == "pass":
                fails = [c for c in gates if g[c] == "fail"]; pend = [c for c in gates if g[c] == "pending"]
                status, why = ("rejected_later_gate", "failed: " + ",".join(fails)) if fails else ("af2_pass_evidence_pending", "pending: " + ",".join(pend))
            elif bz_low: status, why = "rejected_boltz_screen", "Boltz-2 human and mouse ipSAE < 0.30"
            else: status, why = "evaluated_incomplete", "AF2 human result missing"
        if why or status.startswith("rejected"): rej.append(dict(design_id=d, status=status, stage=("generation" if "generation" in status else ("boltz_screen" if "boltz" in status else ("later_gate" if "later" in status else "af2_human_gate"))), reason=why))
        paths = ";".join(p for p in (str(best_af2["human"].get(d, "")), str(best_af2["mouse"].get(d, ""))) if p and p != "nan")
        rows.append(dict(design_id=d, parent_id=r.parent_id, family_id=(row.root_id if row is not None else r.parent_id or d), sequence=r.sequence, length=r.length, molecule_class="protein",
                         generator=r.generator, generator_version=r.generator_version, seed=r.seed_or_batch or "not seedable", epitope_id=r.epitope_id,
                         human_support=hs, mouse_support=ms, cross_species_bottleneck=(min(hs, ms) if hs is not None and ms is not None else None),
                         ph_support=(row.ph_mechanism_state if row is not None else "unresolved"),
                         folding_support=(mono.loc[d].get("boltz_monomer_plddt_median", np.nan) if (not mono.empty and d in mono.index) else None),
                         developability_flags=(";".join(f"{k}={v}" for k, v in dev.loc[d].items() if str(v).lower() in ("true", "1")) if (not dev.empty and d in dev.index) else "not_run"),
                         novelty_flags=(f"best_seq_identity={nov.loc[d].get('best_seq_identity')}" if (not nov.empty and d in nov.index) else "not_run"),
                         status=status, rejection_reason=why, structure_paths=paths, provenance_path=f"tables/designs_registry.tsv#{d}"))
    cand = pd.DataFrame(rows); cand.to_csv(f"{T}/candidates.csv", index=False)
    pd.DataFrame(rej).to_csv(f"{T}/rejection_log.csv", index=False)
    # ---- prediction runs
    runs = []
    bz = []
    for f in sorted(glob.glob(f"{T}/*_predictions.tsv")):
        b = os.path.basename(f)
        if any(k in b for k in ("cal1", "cal2")): continue
        d = pd.read_csv(f, sep="\t"); d["source_table"] = b; seed = 1
        import re
        m = re.search(r"zseed(\d+)", b)
        if m: seed = int(m.group(1))
        d["seed"] = seed; bz.append(d)
    bz = pd.concat(bz, ignore_index=True, sort=False); bz = bz[bz.design_id.astype(str).str.startswith("tnf_")].drop_duplicates(["prediction", "seed"])
    for r in bz.itertuples():
        runs.append(dict(design_id=r.design_id, species=r.species, software="Boltz-2 2.2.1", mode="single-sequence trimer, forced template", model="boltz2_conf", seed=r.seed, recycles=3, target_chains="A,B,C", binder_chain="Z",
                         ipsae_binder_to_target=r.ipsae_binder_to_target, interface_pae_median_A=r.interface_pae_median, iptm=r.iptm, binder_plddt_median=getattr(r, "binder_plddt_median", None), source=r.source_table, prediction=r.prediction))
    for r in per.itertuples():
        runs.append(dict(design_id=r.design_id, species=r.species, software="AF2-multimer v3 (BindCraft2 1.0.1 AF2 module)", mode=r.mode, model=r.model, seed=r.seed, recycles=r.recycles, target_chains="A,B,C (one fused chain)", binder_chain="Z",
                         ipsae_binder_to_target=r.ipsae_binder_to_target, interface_pae_median_A=r.interface_pae_median, iptm=r.iptm, binder_plddt_median=getattr(r, "binder_plddt_median", None), source=r.source_table, prediction=r.prediction))
    gen = tiers.reset_index()
    for r in gen.itertuples():
        if getattr(r, "design_to_target_iptm", None) is None: continue
        runs.append(dict(design_id=r.design_id, species=getattr(r, "design_species", "human") if isinstance(getattr(r, "design_species", None), str) else "", software="BoltzGen 0.3.2 design + Boltz-2 refold (cropped target)", mode="generation-stage", model="boltz2_conf_final", seed="not seedable",
                         iptm=r.design_to_target_iptm, interface_pae_median_A=getattr(r, "min_design_to_target_pae", None), source="wave tiers", prediction=f"{r.design_id}__generation"))
    pd.DataFrame(runs).to_csv(f"{T}/prediction_runs.csv", index=False)
    print(f"candidates.csv {len(cand)} rows {cand.status.value_counts().to_dict()}; prediction_runs.csv {len(runs)} rows; rejection_log.csv {len(rej)} rows")


if __name__ == "__main__":
    main()

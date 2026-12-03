#!/usr/bin/env python
"""Round next_round_20261010: per-candidate decision table (no single total score) and the full uncapped pool table.

Reads ONLY frozen/published files (no model inference, no thresholds of its own) and the round's analysis tables (tables/nr_*.tsv, optional); the curated decision text lives in
scripts/next_round/decisions.py (one reviewed place) and is joined by design_id.  Column groups (prefix): elig_, struct_, human_, mouse_, ph_, dec_.
Four things are kept in SEPARATE fields and never merged into one score:
  dec_reached_formal_improvement  (pre-registered criterion verdict_prereg; true/false)
  dec_exploratory_change          (A6 descriptive verdict)
  dec_allowed_research_design_for_draft (project rule: no failed gate, novelty >= 3, class != negative_persistent; the user decides the final submission)
  dec_satisfies_competition_function    ('unproven (no experiment)' for every row)
usage: build_decision_table.py [--outdir reports/next_round_20261010]
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/next_round")
from decisions import FOCUS, DECISIONS  # noqa: E402

PUB = f"{PROJ}/tables/final_selection_v4_sidebyside.tsv"


def rd(rel, **kw):
    p = rel if os.path.isabs(rel) else f"{PROJ}/{rel}"
    return pd.read_csv(p, sep="\t", low_memory=False, **kw) if os.path.exists(p) else pd.DataFrame()


def sha16(p):
    p = p if os.path.isabs(p) else f"{PROJ}/{p}"
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.exists(p) else "missing"


def f3(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--outdir", default=f"{PROJ}/reports/next_round_20261010"); a = ap.parse_args()
    pub = rd(PUB).set_index("design_id")
    pj = json.load(open(f"{PROJ}/tables/PUBLISHED.json"))
    u = rd("tables/unified_candidates.tsv").set_index("design_id")
    reg = rd("tables/designs_registry.tsv", dtype=str).set_index("design_id")
    mech = rd("tables/ph_mechanism_v3.tsv").set_index("design_id")
    apo = rd("tables/ph_apo_target_sensitivity_v3_designs.tsv")
    pair = rd("tables/paired_comparisons_v1.tsv").set_index("variant_id")
    fold = rd("tables/nr_fold_geometry.tsv").set_index("design_id")
    dev = rd("tables/shortlist_developability.tsv").set_index("design_id")
    nov = pd.concat([pd.read_csv(f, sep="\t").assign(_src=f.split("/")[-2]) for f in sorted(glob.glob(f"{PROJ}/novelty/*/novelty_summary.tsv")) if "triage" not in f], ignore_index=True)
    nov = nov[nov.screen_complete == 1].drop_duplicates("design_id", keep="last").set_index("design_id")
    cq = rd("tables/coordinate_quality_v3.tsv")
    nr = {k: rd(f"tables/nr_{k}.tsv") for k in ("mouse_divergence", "sensitivity_matrix", "threshold_edge", "prep_sensitivity", "chain_relabel_invariance", "assignment_sensitivity", "mechanism_site_evidence")}
    cand = rd("tables/redesign_candidates_v1.tsv").set_index("design_id")
    prs = rd("tables/ph_multiconf_pairs_v3.tsv")

    rows = []
    for d in FOCUS:
        r = dict(design_id=d)
        s = pub.loc[d] if d in pub.index else None
        sq = reg.loc[d]
        par = sq.parent_id if isinstance(sq.parent_id, str) and sq.parent_id.startswith("tnf_") else ""
        # ---- eligibility
        r["role_in_round"] = DECISIONS[d]["role"]
        r["elig_parent_id"] = par; r["elig_family_root_id"] = s.family_root_id if s is not None else ""
        r["elig_mutations_vs_parent"] = ";".join(f"{x}{i + 1}{y}" for i, (x, y) in enumerate(zip(reg.at[par, "sequence"], sq.sequence)) if x != y) if par in reg.index and len(reg.at[par, "sequence"]) == len(sq.sequence) else ""
        r["elig_length"] = len(sq.sequence); r["elig_sequence"] = sq.sequence; r["elig_sequence_sha256"] = hashlib.sha256(sq.sequence.encode()).hexdigest()
        r["elig_generator_run_tag"] = f"{sq.generator}:{sq.run_tag}"
        n = nov.loc[d] if d in nov.index else None
        r["elig_novelty_level_local"] = int(n.novelty_level) if n is not None else ""
        r["elig_novelty_structural"] = n.structural_level if n is not None else ""
        r["elig_novelty_seq_max_pident"] = f3(n.seq_max_pident) if n is not None else ""
        v = dev.loc[d] if d in dev.index else None
        r["elig_dev_max_kd_window19"] = f3(v.max_kd_window19) if v is not None else ""; r["elig_dev_low_complexity_run"] = v.longest_low_complexity_run if v is not None else ""
        r["elig_n_his"] = int(v.his_count) if v is not None else ""; r["elig_net_charge_pH7p4"] = v.net_charge_pH7p4 if v is not None else ""; r["elig_net_charge_pH6p0"] = v.net_charge_pH6p0 if v is not None else ""
        r["elig_pI"] = v.pI if v is not None else ""
        for g in ("G1_sequence", "G7_developability", "G8_novelty"):
            r["elig_" + g] = s[g] if s is not None else ""
        # ---- structure
        r["struct_G4_pose_human"] = s["G4_pose_human"] if s is not None else ""
        r["struct_G6_Qmain"] = s["G6_structure_quality_Qmain"] if s is not None else ""
        r["struct_best_af2_human_source"] = u.at[d, "sq_best_af2_h_source"] if d in u.index else ""
        q = cq[(cq.design_id == d) & (cq.species == "human") & (cq.source.astype(str) == str(r["struct_best_af2_human_source"]))]
        o, rl = q[q["prep"] == "original"], q[q["prep"] == "relaxed"]
        r["struct_G6_original_Qmain"] = (str(o.Q_main.iloc[0]) if len(o) else "no_row"); r["struct_G6_original_fail_reasons"] = (str(o.q_fail_reasons.iloc[0]) if len(o) else "")
        r["struct_G6_relaxed_Qmain"] = (str(rl.Q_main.iloc[0]) if len(rl) else "no_row"); r["struct_G6_relaxed_pose_kept_status"] = (str(rl.relax_pose_status.iloc[0]) if len(rl) else "")
        r["struct_G6_original_structure"] = (o.structure.iloc[0] if len(o) else ""); r["struct_G6_original_sha256"] = (o.structure_sha256.iloc[0][:16] if len(o) else "")
        r["struct_G6_relaxed_structure"] = (rl.structure.iloc[0] if len(rl) else ""); r["struct_G6_relaxed_sha256"] = (rl.structure_sha256.iloc[0][:16] if len(rl) else "")
        r["struct_pose_h_worst_pair_rmsd_A"] = f3(u.at[d, "pose_h_worst_pair_rmsd_A"]) if d in u.index else ""
        fr = fold.loc[d] if d in fold.index else None
        r["struct_esmfold_plddt_median"] = fr.esm_plddt_median if fr is not None else ""; r["struct_esmfold_vs_af2_best_rmsd_A"] = fr.rmsd_esm_vs_af2_best_A if fr is not None else ""
        r["struct_monomer_flag_track_definition"] = fr.monomer_flag_track_definition if fr is not None else ""
        # ---- human
        for k in (1, 2):
            r[f"human_af2_ipsae_m{k}"] = f3(u.at[d, f"af2_h_ipsae_m{k}"])
        r["human_af2_ipsae_min"] = f3(u.at[d, "af2_h_ipsae_min"]); r["human_G2_af2"] = s["G2_af2_human"] if s is not None else ""
        r["human_af2_seed_replicate_n"] = f3(u.at[d, "af2_h_rep_n"]); r["human_af2_seed_replicate_ipsae_min"] = f3(u.at[d, "af2_h_rep_ipsae_min"])
        r["human_G5_af2_seed_replicate"] = s["G5_af2_seed_replicate"] if s is not None else ""
        r["human_G5_note"] = "technical replicate only (AF2 dropout off): bit-identical to seed 0 on the same GPU type (74/74 panel predictions of job 12887120); small numeric differences on another GPU type (older d36 replicate run: median |d| 0.002, maximum 0.72); not independent evidence"
        for k in range(1, 7):
            r[f"human_boltz_ipsae_s{k}"] = f3(u.at[d, f"boltz_h_ipsae_s{k}"])
        r["human_boltz_ipsae_min"] = f3(u.at[d, "boltz_h_ipsae_min"]); r["human_boltz_ipsae_median"] = f3(u.at[d, "boltz_h_ipsae_median"]); r["human_G3_boltz"] = s["G3_boltz_human_seeds"] if s is not None else ""
        # ---- mouse (structural compatibility only; protocol uncalibrated)
        for k in (1, 2):
            r[f"mouse_af2_ipsae_m{k}"] = f3(u.at[d, f"af2_m_ipsae_m{k}"])
        for k in range(1, 7):
            r[f"mouse_boltz_ipsae_s{k}"] = f3(u.at[d, f"boltz_m_ipsae_s{k}"])
        r["mouse_boltz_ipsae_median"] = f3(u.at[d, "boltz_m_ipsae_median"]); r["mouse_boltz_n_runs"] = f3(u.at[d, "boltz_m_n_runs"])
        r["mouse_pose_worst_pair_rmsd_A"] = f3(u.at[d, "pose_m_worst_pair_rmsd_A"])
        r["mouse_calibration_limit"] = "AF2-mouse AUC 0.389 / Boltz-mouse AUC 0.519 (seed 1) or 0.556 (seeds 1-3) on public data (3 true mouse binders all scored 0 by AF2); structural compatibility only, not binding evidence"
        # ---- pH
        m = mech.loc[d]; r["ph_class_main"] = m.state; r["ph_n_main"] = int(m.n_main); r["ph_n_families_main"] = int(m.n_families_main)
        r["ph_P_off_median_main"] = f3(m.P_off_median_main); r["ph_P_off_q25_main"] = f3(m.P_off_q25_main); r["ph_P_on_median_main"] = f3(m.P_on_median_main)
        r["ph_frac_pos_off"] = f3(m.frac_pos_off); r["ph_modal_top_site"] = m.modal_top_site; r["ph_modal_top_frac"] = f3(m.modal_top_frac); r["ph_pair_class_agreement"] = f3(m.pair_class_agreement)
        for src in ("cut", "apo"):
            x = apo[(apo.design_id == d) & (apo.free_target_source == src)]
            r[f"ph_class_{src}_free_target"] = x.state.iloc[0] if len(x) else ""
        r["ph_class_excl_rebuilt_boltz"] = s.ph_state_excl_rebuilt_boltz if s is not None else ""; r["ph_n_main_excl_rebuilt"] = s.ph_n_main_excl_rebuilt if s is not None else ""
        r["ph_class_by_chain_assignment"] = s.ph_class_by_assignment if s is not None else ""; r["ph_assignment_sensitive"] = s.ph_assignment_sensitive if s is not None else ""
        pr = pair.loc[d] if d in pair.index else None
        r["ph_paired_vs_parent_dP_off_median"] = f3(pr.d_off_median) if pr is not None else ""; r["ph_paired_ci95"] = (f"[{f3(pr.ci95_lo)}, {f3(pr.ci95_hi)}]" if pr is not None else "")
        r["ph_paired_frac_positive"] = f3(pr.frac_pairs_positive) if pr is not None else ""; r["ph_prep_sign_flip_rate"] = f3(pr.prep_sign_flip_rate) if pr is not None else ""
        r["ph_single_site_ceiling"] = 0.60
        # --- round tables (NR_mech / NR_chain); labels use MATURE numbering
        lab = {"tnf_710d8f6b6048": "710", "tnf_d966d65a9354": "d966", "tnf_ce93a0f593a3": "ce93", "tnf_db5e518eb906": "db5", "tnf_53fc93d7102e": "53fc", "tnf_ce86350da214": "ce86",
               "tnf_7c24a9f4c502": "7c24", "tnf_6f7731a6dde0": "6f77", "tnf_ae570f7172a3": "ae57"}[d]
        NC = "not_computed_in_round (design outside the NR_mech / NR_chain / NR_mouse focus set)"
        te = nr["threshold_edge"]
        if len(te) and lab not in set(te.design_label):
            r["ph_stats_exactly_on_threshold"] = NC; r["ph_leave_one_cluster_out_keeps_class1"] = NC
        elif len(te):
            rs = te[(te.design_label == lab) & (te.level == "rule_statistic")]
            on = rs[rs.detail.astype(str).str.contains("ON THE THRESHOLD")]
            r["ph_stats_exactly_on_threshold"] = ";".join(f"{x.statistic}={x.value:g}" for x in on.itertuples()) or "none"
            lo = te[(te.design_label == lab) & (te.level == "leave_one_cluster_out")]
            r["ph_leave_one_cluster_out_keeps_class1"] = (f"{int(lo.n_runs_class1.iloc[0])}/{int(lo.n_runs.iloc[0])}" if len(lo) else "not_applicable (design is not class 1)")
        sm = nr["sensitivity_matrix"]
        if len(sm) and lab not in set(sm.design_label):
            for k in ("ph_sens_apo_free_target", "ph_sens_exclude_rebuilt_boltz", "ph_sens_free_binder_esmfold_AF2_clusters_only", "ph_sens_free_binder_esmfold_hybrid_ONE_SIDED_STRESS_TEST"):
                r[k] = NC
            ax = apo[(apo.design_id == d) & (apo.free_target_source == "apo")]
            r["ph_sens_apo_free_target"] = ax.state.iloc[0] if len(ax) else NC
            r["ph_sens_apo_P_off_median"] = f3(ax.P_off_median_main.iloc[0]) if len(ax) else NC
            r["ph_sens_exclude_rebuilt_boltz"] = (f"{s.ph_state_excl_rebuilt_boltz} (n_main={s.ph_n_main_excl_rebuilt}; published tables/ph_rule_sensitivity_v3.tsv; insufficient evidence by construction)" if s is not None else NC)
        elif len(sm):
            q = sm[sm.design_label == lab].set_index("variant")
            for k, v in (("ph_sens_apo_free_target", "apo_free_target"), ("ph_sens_exclude_rebuilt_boltz", "exclude_boltz_target_rebuilt"), ("ph_sens_free_binder_esmfold_AF2_clusters_only", "free_binder_esmfold_monomer_af2_clusters_only"),
                         ("ph_sens_free_binder_esmfold_hybrid_ONE_SIDED_STRESS_TEST", "free_binder_esmfold_hybrid_af2_swapped_boltz_as_published")):
                r[k] = (q.at[v, "state"] if v in q.index else "")
            r["ph_sens_apo_P_off_median"] = f3(q.at["apo_free_target", "P_off_median_main"]) if "apo_free_target" in q.index else ""
            r["ph_sens_note_by_construction"] = "af2_only / boltz2_only / exclude_rebuilt cannot reach class 1 by construction (n_main>=4 and >=2 predictor families): insufficient evidence quantity, NOT a refuted mechanism"
        pp = nr["prep_sensitivity"]
        if len(pp):
            x = pp[(pp.design_label == lab) & (pp.scope == "focus_design")]
            if not len(x):
                px = prs[(prs.design_id == d) & (prs.main_eligible.astype(str) == "True")]
                if len(px):                                  # same definitions as NR_mech (reproduces its numbers for ce93, 6f77, db5, 710), derived from the frozen pairs table
                    r["ph_prep_pairs"] = len(px); r["ph_prep_class_crossings"] = int((px.class_a != px.class_b).sum()); r["ph_prep_literal_sign_flips_P_off"] = int((px.P_off_a * px.P_off_b < 0).sum())
                    r["ph_prep_median_abs_dP_off"] = f3(px.dP_off.abs().median()); r["ph_prep_note"] = "derived by the coordinator from tables/ph_multiconf_pairs_v3.tsv (NR_mech did not cover this design)"
                else:
                    r["ph_prep_pairs"] = NC
            if len(x):
                x = x.iloc[0]
                r["ph_prep_pairs"] = int(x.n_pairs); r["ph_prep_class_crossings"] = int(x.n_class_crossing_dead_band); r["ph_prep_literal_sign_flips_P_off"] = int(x.n_literal_sign_flip_P_off)
                r["ph_prep_median_abs_dP_off"] = f3(x.median_abs_dP_off)
        cr = nr["chain_relabel_invariance"]
        if len(cr):
            y = cr[(cr.design_id == d) & (cr.perm != "orig")]
            r["ph_chain_relabel_invariance"] = (f"{len(y)} permuted rows; max|dP_off|={pd.to_numeric(y.dP_off_vs_orig, errors='coerce').abs().max():g}; all invariant={bool(y.invariant.astype(str).eq('True').all())} (unit test, not extra samples)"
                                                if len(y) else NC)
        ms = nr["mechanism_site_evidence"]
        if len(ms) and lab not in set(ms.design_label):
            r["ph_top_forward_sites_mature"] = NC; r["ph_top_counter_sites_mature"] = NC
        elif len(ms):
            z = ms[(ms.design_label == lab) & (ms.scope == "all") & (ms.termini == "off") & (ms.selection == "named_site")].copy()
            z = z.reindex(z.ddg_median_zerofill.abs().sort_values(ascending=False).index)
            pos = z[z.ddg_median_zerofill > 0].head(2); neg = z[z.ddg_median_zerofill < 0].head(2)
            r["ph_top_forward_sites_mature"] = "; ".join(f"{x.site_key_mature}={x.ddg_median_zerofill:+.3f}" for x in pos.itertuples())
            r["ph_top_counter_sites_mature"] = "; ".join(f"{x.site_key_mature}={x.ddg_median_zerofill:+.3f}(min {x.ddg_min_zerofill:+.2f})" for x in neg.itertuples())
        md = nr["mouse_divergence"]
        if len(md) and d not in set(md.design_id):
            r["mouse_af2_converged"] = NC
        elif len(md):
            a2 = md[(md.design_id == d) & (md.predictor == "AF2-multimer-v3")]; bz = md[(md.design_id == d) & (md.predictor == "Boltz-2")]
            r["mouse_af2_binder_rmsd_mouse_vs_human_A"] = ";".join(str(f3(x)) for x in a2.binder_ca_rmsd_mouse_vs_human)
            r["mouse_af2_interface_recovery"] = ";".join(str(f3(x)) for x in a2.frac_recovered)
            r["mouse_boltz_binder_rmsd_mouse_vs_human_A_max"] = f3(bz.binder_ca_rmsd_mouse_vs_human.max()); r["mouse_boltz_interface_recovery_min"] = f3(bz.frac_recovered.min())
            r["mouse_af2_converged"] = "yes" if (a2.mouse_ipsae > 0).all() else "no (ipSAE 0.000 in at least one model: AF2-mouse non-convergence; this is also the output for 3/3 true mouse binders)"
        r["mouse_statement"] = "structural compatibility only; function not experimentally established; both predictors uncalibrated for mouse (AF2 AUC 0.389 CI 0.222-0.500; Boltz AUC 0.519 CI 0.000-0.963 on seed 1, 0.556 CI 0.000-1.000 on seeds 1-3; 3 positives from 1 family)"
        # ---- decision fields: four separate things
        r["dec_reached_formal_improvement"] = (str(pr.verdict_prereg).startswith("improve") if pr is not None else "not_applicable_parent_or_reference")
        r["dec_formal_verdict_prereg"] = pr.verdict_prereg if pr is not None else ""
        r["dec_exploratory_change_A6"] = pr.verdict_paired_exploratory if pr is not None else "not_applicable_parent_or_reference"
        r["dec_neutral_binding_kept_HUMAN_ONLY_A9"] = pr.neutral_support_ok_human if pr is not None else "not_applicable_parent_or_reference"
        r["dec_mouse_change_reported_separately_boltz_median_delta"] = f3(pr.boltz_m_median_delta_warning) if pr is not None else ""
        D = DECISIONS[d]
        r["dec_group"] = D["group"]; r["dec_reason"] = D["reason"]; r["dec_weakest_condition"] = D["weakest"]; r["dec_what_would_overturn"] = D["overturn"]
        r["dec_allowed_research_design_for_draft"] = D["allowed"]; r["dec_satisfies_competition_function"] = "unproven (no experiment)"
        # ---- list display facts (published build, cap = 3 per family)
        if s is not None:
            r["list_v4_status"] = s.v4_status; r["list_P_rank_uncapped"] = s.P_rank_uncapped; r["list_P_displayed"] = s.P_displayed; r["list_X_rank_uncapped"] = s.X_rank_uncapped; r["list_X_displayed"] = s.X_displayed
            r["list_gates_pending_display"] = s.gates_pending_display
        r["published_build_id"] = pj.get("build_id", "")
        rows.append(r)
    out = pd.DataFrame(rows)
    os.makedirs(a.outdir, exist_ok=True)
    tmp = f"{a.outdir}/candidate_decision_table.tsv.tmp"; out.to_csv(tmp, sep="\t", index=False); os.replace(tmp, f"{a.outdir}/candidate_decision_table.tsv")
    print("wrote", len(out), "rows x", out.shape[1], "columns; build", pj.get("build_id"))


if __name__ == "__main__":
    main()

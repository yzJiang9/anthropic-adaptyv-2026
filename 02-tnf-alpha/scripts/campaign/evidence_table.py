#!/usr/bin/env python
"""Unified candidate evidence table (response to the independent review of 2026-10-08, sections 6, 8 and 9.5).

Keeps EVERY run (design x species x model/seed x protocol) and summarises with median / worst / success counts / joint pass inside the same run set; max is a diagnostic
column only. Boltz-2 seed 1 comes from the tables of the main runs, seeds 2/3 from tables/zseed*_predictions.tsv (previously excluded). AF2-multimer rows come from the
per-prediction tables tables/af2mm_af2_*.tsv (two models per design/species), NOT from the *_agg.tsv max. A design is never ranked by its best single run.

Columns (all recomputed from files; missing = empty, never 0):
  provenance : generator, run_tag, spec_name, design_species (target used at generation), epitope_id, parent_id, root_id (first ancestor), length, sequence
  boltz_*    : n_runs, median/min/max ipSAE, median iPAE, n runs with ipSAE>=0.30 per species
  af2_*      : per species: ipSAE of model 1 / model 2, min (worst) / mean / max, mean interface PAE, n models >= 0.65
  joint      : af2_h_joint_strong (both AF2 human models ipSAE>=0.65 and mean iPAE<=7), af2_m_joint (both AF2 mouse models >=0.65), boltz_h/m_all_runs_pass (all runs >=0.30)
  ph         : P (PROPKA linkage) and A (APBS fast) from tables/ph_score_*.tsv, labelled UNCALIBRATED DIAGNOSTIC; ph_mechanism_state = 'unresolved' unless tables/ph_mechanism.tsv says otherwise
  quality    : structure-quality columns from tables/structure_quality.tsv when present (min cross-chain heavy-atom distance, clash count, peptide-bond breaks)
  missing    : semicolon list of evidence still missing
Protocol/threshold version is written to the header comment of tables/unified_candidates.version.txt.
usage: evidence_table.py [--out tables/unified_candidates.tsv] [--min-any 1]
"""
import argparse, glob, os, sys, datetime
import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
VERSION = "evidence_table v1 (2026-10-08); AF2 strong = both models ipSAE>=0.65 & mean iPAE<=7; Boltz pass = ipSAE>=0.30 & iPAE<=10; thresholds are project choices, not calibrated"


def load_boltz():
    rows = []
    for f in sorted(glob.glob(f"{PROJ}/tables/*_predictions.tsv")):
        b = os.path.basename(f)
        if any(k in b for k in ("cal1", "cal2")): continue
        d = pd.read_csv(f, sep="\t")
        d["seed"] = 1
        m = pd.Series(b).str.extract(r"zseed(\d+)")[0].iloc[0]
        if m == m: d["seed"] = int(m)
        d["source"] = b
        rows.append(d)
    d = pd.concat(rows, ignore_index=True, sort=False)
    d = d[d.design_id.astype(str).str.startswith("tnf_")]
    d = d.drop_duplicates(["design_id", "species", "seed", "prediction"])
    # the same protocol re-run under another tag (e.g. a design present in two queues) is one run: average within (design, species, seed)
    g = d.groupby(["design_id", "species", "seed"]).agg(ipsae=("ipsae_binder_to_target", "mean"), ipae=("interface_pae_median", "mean"), iptm=("iptm", "mean")).reset_index()
    return g


def load_af2():
    """every stored AF2 prediction keeps its protocol: (mode, seed, recycles); a duplicate is the SAME prediction name AND the same seed/recycles (a restarted job), never a different seed"""
    fr = []
    for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_af2_*.tsv")):
        b = os.path.basename(f)
        if "agg" in b or "cal" in b or "neg1" in b: continue
        fr.append(pd.read_csv(f, sep="\t"))
    d = pd.concat(fr, ignore_index=True, sort=False).drop_duplicates(["prediction", "seed", "recycles"], keep="last")
    d = d[d.design_id.astype(str).str.startswith("tnf_")]
    return d[["design_id", "species", "mode", "model", "recycles", "seed", "ipsae_binder_to_target", "interface_pae_median", "iptm"]]


def lineage(reg):
    memo = {}
    def root(d):
        path = []
        while d in reg.index and isinstance(reg.at[d, "parent_id"], str) and reg.at[d, "parent_id"] and d not in path:
            path.append(d); d = reg.at[d, "parent_id"]
        return d
    return lambda d: memo.setdefault(d, root(d))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PROJ}/tables/unified_candidates.tsv"); a = ap.parse_args()
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    bz = load_boltz(); af = load_af2()
    ids = sorted(set(bz.design_id) | set(af.design_id))
    t = pd.DataFrame(index=ids)
    for c in ("generator", "run_tag", "spec_name", "epitope_id", "parent_id", "target_species_generation", "length", "sequence"):
        t[c] = reg[c].reindex(ids)
    t["design_species"] = t.spec_name.map(lambda s: "mouse" if str(s).startswith("mouse_") else ("human" if str(s).startswith("human_") else ""))
    root = lineage(reg); t["root_id"] = [root(d) for d in ids]
    # ---- Boltz-2 (all seeds)
    for sp, lab in (("human", "h"), ("mouse", "m")):
        g = bz[bz.species == sp].groupby("design_id")
        t[f"boltz_{lab}_n_runs"] = g.size().reindex(ids)
        t[f"boltz_{lab}_ipsae_median"] = g.ipsae.median().reindex(ids); t[f"boltz_{lab}_ipsae_min"] = g.ipsae.min().reindex(ids); t[f"boltz_{lab}_ipsae_max"] = g.ipsae.max().reindex(ids)
        t[f"boltz_{lab}_ipae_median"] = g.ipae.median().reindex(ids)
        t[f"boltz_{lab}_n_pass"] = bz[(bz.species == sp) & (bz.ipsae >= 0.30) & (bz.ipae <= 10)].groupby("design_id").size().reindex(ids).fillna(0).where(t[f"boltz_{lab}_n_runs"].notna())
        for k_ in range(1, 7):                                                                 # per-seed ipSAE (mean within a seed if a run exists under two tags); used by the seed-level QC of G3 (reports/g3_seed_calibration_plan.md)
            t[f"boltz_{lab}_ipsae_s{k_}"] = bz[(bz.species == sp) & (bz.seed == k_)].groupby("design_id").ipsae.mean().reindex(ids)
        t[f"boltz_{lab}_n_ge30"] = bz[(bz.species == sp) & (bz.ipsae >= 0.30)].groupby("design_id").size().reindex(ids).fillna(0).where(t[f"boltz_{lab}_n_runs"].notna())      # runs with ipSAE >= 0.30 (iPAE not considered), for G3-majority
        t[f"boltz_{lab}_all_runs_pass"] = (t[f"boltz_{lab}_n_pass"] == t[f"boltz_{lab}_n_runs"]) & t[f"boltz_{lab}_n_runs"].notna()
    # ---- AF2-multimer (per model). Primary protocol = fused_template, seed 0, 3 recycles (the one used for selection). Replicates (other seed) and the held-out protocol (chains_template) are kept apart.
    prim = af[(af["mode"] == "fused_template") & (af.seed == 0)]
    repl = af[(af["mode"] == "fused_template") & (af.seed != 0)]
    held = af[af["mode"] == "chains_template"]
    for sp, lab in (("human", "h"), ("mouse", "m")):
        x = prim[prim.species == sp]
        for k in (1, 2):
            y = x[x.model == f"model_{k}_multimer_v3"].drop_duplicates("design_id", keep="last").set_index("design_id")
            t[f"af2_{lab}_ipsae_m{k}"] = y.ipsae_binder_to_target.reindex(ids); t[f"af2_{lab}_ipae_m{k}"] = y.interface_pae_median.reindex(ids)
        v = t[[f"af2_{lab}_ipsae_m1", f"af2_{lab}_ipsae_m2"]]
        t[f"af2_{lab}_n_models"] = v.notna().sum(axis=1)
        t[f"af2_{lab}_ipsae_min"] = v.min(axis=1, skipna=False); t[f"af2_{lab}_ipsae_mean"] = v.mean(axis=1, skipna=False); t[f"af2_{lab}_ipsae_max"] = v.max(axis=1, skipna=False)
        t[f"af2_{lab}_ipae_mean"] = t[[f"af2_{lab}_ipae_m1", f"af2_{lab}_ipae_m2"]].mean(axis=1, skipna=False)
        t[f"af2_{lab}_n_ge65"] = (v >= 0.65).sum(axis=1).where(t[f"af2_{lab}_n_models"] > 0)
        r = repl[repl.species == sp].groupby("design_id").ipsae_binder_to_target
        t[f"af2_{lab}_rep_n"] = r.size().reindex(ids); t[f"af2_{lab}_rep_ipsae_min"] = r.min().reindex(ids)
        t[f"af2_{lab}_allruns_ipsae_min"] = pd.concat([t[f"af2_{lab}_ipsae_min"], t[f"af2_{lab}_rep_ipsae_min"]], axis=1).min(axis=1, skipna=False).where(t[f"af2_{lab}_rep_n"].notna())
        h = held[held.species == sp].groupby("design_id")
        t[f"af2_{lab}_heldout_ct_ipsae_min"] = h.ipsae_binder_to_target.min().reindex(ids); t[f"af2_{lab}_heldout_ct_ipae_mean"] = h.interface_pae_median.mean().reindex(ids)
    t["af2_h_joint_strong"] = (t.af2_h_n_models == 2) & (t.af2_h_ipsae_min >= 0.65) & (t.af2_h_ipae_mean <= 7)
    t["af2_m_joint"] = (t.af2_m_n_models == 2) & (t.af2_m_ipsae_min >= 0.65)
    t["max_only_flag"] = (t.af2_h_ipsae_max >= 0.65) & ~(t.af2_h_ipsae_min >= 0.65)           # high only because of the better of two models
    # ---- cross-model pose consistency (scripts/campaign/pose_consistency.py): binder CA RMSD between AF2 model 1, AF2 model 2 and Boltz-2 seed 1 on the same trimer (C3-aware)
    pc = f"{PROJ}/tables/pose_consistency.tsv"
    if os.path.exists(pc):
        q = pd.read_csv(pc, sep="\t")
        for sp, lab in (("human", "h"), ("mouse", "m")):
            y = q[q.species == sp].set_index("design_id")
            worst = y[["rmsd_af2_m1_vs_m2_A", "rmsd_af2_m1_vs_boltz_A", "rmsd_af2_m2_vs_boltz_A"]].max(axis=1, skipna=False)
            t[f"pose_{lab}_worst_pair_rmsd_A"] = worst.reindex(ids); t[f"pose_{lab}_consistent_le2A"] = (worst <= 2.0).reindex(ids)
    # ---- pH diagnostics (uncalibrated)
    ph = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{PROJ}/tables/ph_score_*.tsv"))], ignore_index=True).drop_duplicates("id", keep="last").set_index("id")
    t["ph_P_propka_UNCALIBRATED"] = ph.ddg_P_propka_kcal.reindex(ids); t["ph_A_apbs_UNCALIBRATED"] = ph.ddg_A_kcal.reindex(ids); t["n_binder_his"] = ph.n_binder_his.reindex(ids)
    t["ph_proxies_agree_in_sign"] = np.sign(t.ph_P_propka_UNCALIBRATED) == np.sign(t.ph_A_apbs_UNCALIBRATED)
    t["ph_mechanism_state"] = "unresolved"
    mech = f"{PROJ}/tables/ph_mechanism.tsv"
    if os.path.exists(mech):
        m = pd.read_csv(mech, sep="\t")
        mx = f"{PROJ}/tables/ph_mechanism_v2x.tsv"                                       # designs added after the quality track started (scripts/quality/ph_multiconf_v2x.py fork); the main table wins
        if os.path.exists(mx):
            m2 = pd.read_csv(mx, sep="\t"); m = pd.concat([m, m2[~m2.design_id.isin(m.design_id)]], ignore_index=True)
        m = m.drop_duplicates("design_id", keep="last").set_index("design_id")
        t["ph_mechanism_state"] = m.state.reindex(ids).fillna("unresolved")
    # multi-conformer PROPKA P (termini on): median over the originals + relaxed conformers, the quantity the frozen state rule uses (the legacy ph_P_propka_UNCALIBRATED above is the LAST single-structure record per design and may come from a Boltz structure)
    sms = [f"{PROJ}/tables/ph_multiconf_summary.tsv", f"{PROJ}/tables/ph_multiconf_summary_v2x.tsv"]
    sm = pd.concat([pd.read_csv(f, sep="\t") for f in sms if os.path.exists(f)], ignore_index=True).drop_duplicates("design_id", keep="first").set_index("design_id") if any(os.path.exists(f) for f in sms) else pd.DataFrame()
    if len(sm):
        t["ph_P_mc_median"] = sm.P_on_median.reindex(ids); t["ph_P_mc_min"] = sm.P_on_min.reindex(ids); t["ph_P_mc_max"] = sm.P_on_max.reindex(ids)
        t["ph_P_mc_relaxed_median"] = sm.P_on_relaxed_median.reindex(ids); t["ph_n_conformers_mc"] = sm.n_conformers.reindex(ids)
    # ---- structure quality. Rule G6 (selection_rules_v1) is about the BEST AF2 human complex = the AF2 model (1 or 2, seed 0, fused_template) with the higher human ipSAE
    # (ties -> model 1). Its quality row feeds the sq_* columns. The worst min distance over every stored structure of the design is kept as a diagnostic (sq_worst_any_structure_*).
    # (2026-10-08 fix: the first version of this block used the worst structure of any source for sq_*, which did not match the rule text; no result had been evaluated with it.)
    sq = f"{PROJ}/tables/structure_quality.tsv"
    if os.path.exists(sq):
        q = pd.read_csv(sq, sep="\t")
        sqx = f"{PROJ}/tables/structure_quality_v2x.tsv"                                  # extension to the designs added after the quality track's run (scripts/quality with TNF_RESEARCH_IDS); the main table wins on duplicates
        if os.path.exists(sqx):
            qx = pd.read_csv(sqx, sep="\t")
            key = ["design_id", "source", "species", "structure_sha256"]
            q = pd.concat([q, qx[~qx.set_index(key).index.isin(q.set_index(key).index)]], ignore_index=True)
        if "design_id" in q.columns:
            qh = q[q.species == "human"]
            if "canonical" in qh.columns: qh = qh[qh.canonical.astype(str) == "True"]
            best_src = pd.Series(np.where(t.af2_h_ipsae_m1.fillna(-1) >= t.af2_h_ipsae_m2.fillna(-1), "af2_m1", "af2_m2"), index=ids)
            t["sq_best_af2_h_source"] = best_src.where(t.af2_h_n_models > 0)
            b = qh[qh.source.isin(["af2_m1", "af2_m2"])].drop_duplicates(["design_id", "source"], keep="last").set_index(["design_id", "source"])
            key = pd.MultiIndex.from_arrays([ids, best_src.values])
            for c in [c for c in b.columns if c not in ("structure", "source", "design_id", "species")]: t[f"sq_{c}"] = b[c].reindex(key).values
            t["sq_worst_any_structure_min_dist_A"] = q[q.species == "human"].groupby("design_id").min_cross_chain_heavy_dist_A.min().reindex(ids)
            t["sq_worst_any_structure_source"] = q[q.species == "human"].sort_values("min_cross_chain_heavy_dist_A").drop_duplicates("design_id").set_index("design_id").source.reindex(ids)
    # restrained relaxation of the best AF2 human complex (scripts/quality/relax_restrained.py -> collect_relax.py): pose declared stable if binder CA RMSD <= 1.0 A and >= 80% of the contacts are kept
    rx = f"{PROJ}/tables/structure_quality_relax.tsv"
    if os.path.exists(rx):
        r_ = pd.read_csv(rx, sep="\t")
        rxx = f"{PROJ}/tables/structure_quality_relax_v2x.tsv"
        if os.path.exists(rxx):
            rx2 = pd.read_csv(rxx, sep="\t"); k2 = ["design_id", "source", "species"]
            r_ = pd.concat([r_, rx2[~rx2.set_index(k2).index.isin(r_.set_index(k2).index)]], ignore_index=True)
        r_ = r_[(r_.species == "human") & (r_.best_af2.astype(str) == "True")].drop_duplicates("design_id", keep="last").set_index("design_id")
        t["sq_relaxed_pose_stable"] = (r_.pose_status == "pose_kept").reindex(ids).astype(object).where(r_.pose_status.reindex(ids).notna())
        t["sq_relaxed_source"] = r_.source.reindex(ids)
        for c_, n_ in (("binder_ca_rmsd_A", "sq_relaxed_binder_ca_rmsd_A"), ("contacts_retained_frac", "sq_relaxed_contacts_retained_frac"), ("out_min_cross_dist_A", "sq_relaxed_out_min_dist_A"), ("out_n_clash_pairs", "sq_relaxed_out_n_clash_pairs")):
            t[n_] = r_[c_].reindex(ids)
        if "sq_best_af2_h_source" in t.columns:
            mism = t.index[t.sq_relaxed_source.notna() & t.sq_best_af2_h_source.notna() & (t.sq_relaxed_source != t.sq_best_af2_h_source)]
            if len(mism): print("WARNING: relaxed 'best AF2' source differs from this table's choice for", list(mism))
    # ---- missing evidence (novelty: pipeline summaries with screen_complete == 1; monomer fold / developability: tables of the shortlist track)
    have_nov = set()
    for f in sorted(glob.glob(f"{PROJ}/novelty/research_set_v*/novelty_summary.tsv")):
        n_ = pd.read_csv(f, sep="\t"); have_nov |= set(n_[n_.screen_complete == 1].design_id)
    def _ids(path): return set(pd.read_csv(path, sep="\t").design_id) if os.path.exists(path) else set()
    have_mono, have_dev = _ids(f"{PROJ}/tables/shortlist_monomer.tsv"), _ids(f"{PROJ}/tables/shortlist_developability.tsv")
    miss = []
    for d, r in t.iterrows():
        m = []
        if not r.boltz_h_n_runs == r.boltz_h_n_runs: m.append("boltz_human")
        if not r.boltz_m_n_runs == r.boltz_m_n_runs: m.append("boltz_mouse")
        if (r.boltz_h_n_runs or 0) < 2: m.append("boltz_seed_replicate_human")
        if r.af2_h_n_models != 2: m.append("af2_human_2models")
        if r.af2_m_n_models != 2: m.append("af2_mouse_2models")
        if not (r.af2_h_rep_n == r.af2_h_rep_n): m.append("af2_human_seed_replicate")
        if not (r.af2_h_heldout_ct_ipsae_min == r.af2_h_heldout_ct_ipsae_min): m.append("af2_human_heldout_protocol")
        if not any(c.startswith("sq_") for c in t.columns) or r.get("sq_min_cross_chain_heavy_dist_A", np.nan) != r.get("sq_min_cross_chain_heavy_dist_A", np.nan): m.append("structure_quality")
        d_ = r.get("sq_min_cross_chain_heavy_dist_A", np.nan)
        if d_ == d_ and d_ < 1.5 and r.get("sq_relaxed_pose_stable", np.nan) not in (True, False): m.append("restrained_relaxation")
        if r.ph_mechanism_state == "unresolved": m.append("ph_mechanism")
        if "pose_h_worst_pair_rmsd_A" in t.columns and not (r.pose_h_worst_pair_rmsd_A == r.pose_h_worst_pair_rmsd_A): m.append("cross_model_pose_check")
        if d not in have_nov: m.append("novelty")
        if d not in have_mono: m.append("monomer_fold")
        if d not in have_dev: m.append("developability")
        miss.append(";".join(m))
    t["missing_evidence"] = miss
    t.index.name = "design_id"
    os.makedirs(os.path.dirname(a.out), exist_ok=True); t.to_csv(a.out, sep="\t")
    open(a.out.replace(".tsv", ".version.txt"), "w").write(f"{VERSION}\ngenerated {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}\n")
    print(f"{len(t)} designs -> {a.out}; AF2 human joint strong: {int(t.af2_h_joint_strong.sum())}; max-only-high flag: {int(t.max_only_flag.sum())}; roots: {t.root_id.nunique()}")


if __name__ == "__main__":
    main()

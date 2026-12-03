#!/usr/bin/env python
"""Apply reports/selection_rules_v1.md to tables/unified_candidates.tsv (deterministic). Thresholds are the ones fixed BEFORE the final checks; changing them requires a new rules file.

usage: final_select.py [--rules v1|v2|v3] [--g8 strict|seqonly] [--pool tables/research_set_v2.tsv|all] [--out tables/final_selection.tsv] [--log tables/final_selection_log.tsv] [--max-n 20]
  v1 = selection_rules_v1.md; v2 = v1 + G7 amendment; v3 = v2 + G3 'majority of seeds' (only meaningful if reports/selection_rules_v3.md exists: written after the G3 calibration, see reports/g3_seed_calibration_plan.md)
  --g8 strict (default, as written in v1: best sequence identity <= 30 % AND structural similarity not 'high'); seqonly = diagnostic list that ignores the structure axis (applies only if the organisers' min_novelty_score turns out to be <= 2)
Gate status per design: pass / fail / pending (missing evidence is never counted as a pass). Only designs whose gates are all 'pass' can be selected.
Developability / novelty / structure-quality tables are read when present (written by the shortlist and quality tracks); absent => the gate is 'pending'.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

PROJ = os.environ.get("TNF_PROJ", "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha")      # TNF_PROJ lets the unit test run on a synthetic tree
RULES = "selection_rules_v1"
AA = set("ACDEFGHIKLMNPQRSTVWY")


def ident(al, a, b):
    aln = al.align(a, b)[0]
    n = sum(1 for (s1, e1), (s2, e2) in zip(*aln.aligned) for k in range(e1 - s1) if a[s1 + k] == b[s2 + k])
    return n / max(len(a), len(b))


def tri(cond, known):
    """True/False when the evidence exists, None (pending) otherwise"""
    return np.where(known, np.where(cond, "pass", "fail"), "pending")


def greedy_select(g, seq, cl, max_n, total="total", extra_ok=None, id_cap=0.85):
    """diversity-constrained greedy selection among all-pass designs, best `total` first (stable: ties broken by design_id): <= 3 per root lineage, two-root cap 8, pairwise global
    identity < `id_cap` (0.85 in every adopted rule set; other values only for the labelled, non-adopted proposal) to anything already selected, <= 6 per structure cluster. `extra_ok`: optional set of design ids that are allowed (further restriction). Returns (picked, reasons)."""
    al = Align.PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62"); al.open_gap_score, al.extend_gap_score, al.mode = -10, -0.5, "global"
    cand = g[g.all_pass & (g.index.isin(extra_ok) if extra_ok is not None else True)]
    cand = cand.assign(_id=cand.index).sort_values([total, "_id"], ascending=[False, True], kind="mergesort")
    picked, per_root, per_cl, reason = [], {}, {}, {}
    for d, r in cand.iterrows():
        if len(picked) >= max_n: reason[d] = "n_max"; continue
        if per_root.get(r.root_id, 0) >= 3: reason[d] = "root_cap_3"; continue
        if any(ident(al, seq[d], seq[p]) >= id_cap for p in picked): reason[d] = f"identity>={id_cap} to a selected design"; continue
        c = cl.get(d)
        if c is not None and per_cl.get(c, 0) >= 6: reason[d] = "structure_cluster_cap_6"; continue
        top2 = pd.Series(per_root).sort_values(ascending=False).head(2).sum() if per_root else 0
        if per_root.get(r.root_id, 0) > 0 and top2 + 1 > 8 and r.root_id in pd.Series(per_root).sort_values(ascending=False).head(2).index: reason[d] = "two_root_cap_8"; continue
        picked.append(d); per_root[r.root_id] = per_root.get(r.root_id, 0) + 1
        if c is not None: per_cl[c] = per_cl.get(c, 0) + 1
    return picked, reason


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PROJ}/tables/final_selection.tsv"); ap.add_argument("--log", default=f"{PROJ}/tables/final_selection_log.tsv"); ap.add_argument("--max-n", type=int, default=20); ap.add_argument("--rules", choices=["v1", "v2", "v3"], default="v1", help="v1 = reports/selection_rules_v1.md; v2 = amendment of G7 (reports/selection_rules_v2.md); v3 = v2 + G3 majority-of-seeds (reports/selection_rules_v3.md, only if adopted)")
    ap.add_argument("--g8", choices=["strict", "seqonly"], default="strict")
    ap.add_argument("--pool", default=f"{PROJ}/tables/research_set_v2.tsv", help="designs that have the full evidence set (default: the frozen research set); use 'all' for the whole table")
    a = ap.parse_args()
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    if a.pool != "all": u = u.loc[pd.read_csv(a.pool, sep="\t", index_col=0).index.intersection(u.index)]
    seq = u.sequence.fillna("")
    g = pd.DataFrame(index=u.index)
    HUMAN = open(f"{PROJ}/targets/human.fasta").read().split("\n", 1)[1].replace("\n", ""); MOUSE = open(f"{PROJ}/targets/mouse.fasta").read().split("\n", 1)[1].replace("\n", "")
    ok1 = seq.map(lambda s: bool(s) and not (set(s) - AA) and 70 <= len(s) <= 100 and "C" not in s and s not in (HUMAN, MOUSE)) & ~seq.duplicated() & ~u.index.str.startswith("cal_")
    g["G1_sequence"] = tri(ok1, np.ones(len(u), bool))
    g["G2_af2_human"] = tri((u.af2_h_ipsae_min >= 0.65) & (u.af2_h_ipae_mean <= 7), u.af2_h_n_models == 2)
    g3_note = ""
    if a.rules == "v3":                                                              # mode from tables/g3_verdict.json (written by g3_seed_calibration.py; pre-registered in reports/g3_seed_calibration_plan.md)
        vj = f"{PROJ}/tables/g3_verdict.json"
        verdict = json.load(open(vj)) if os.path.exists(vj) else {"mode": "none", "defective_seeds": []}
        g3_note = f"v3 G3 mode = {verdict['mode']} (defective seeds {verdict.get('defective_seeds')})"
        if verdict["mode"] == "qc_strict":                                           # v1 criterion on the seeds that passed the seed-level QC: >= 4 seeds, all ipSAE >= 0.30, median >= 0.50
            cols = [f"boltz_h_ipsae_s{k}" for k in range(1, 7) if k not in verdict["defective_seeds"] and f"boltz_h_ipsae_s{k}" in u.columns]
            v = u[cols]
            g["G3_boltz_human_seeds"] = tri((v.min(axis=1) >= 0.30) & (v.median(axis=1) >= 0.50), v.notna().sum(axis=1) >= 4)
        elif verdict["mode"] == "majority":                                          # >= 5 seeds, median >= 0.50, >= 60 % of the seeds with ipSAE >= 0.30
            frac_ok = u.boltz_h_n_ge30.fillna(0) / u.boltz_h_n_runs.where(u.boltz_h_n_runs > 0) if "boltz_h_n_ge30" in u.columns else pd.Series(np.nan, index=u.index)
            g["G3_boltz_human_seeds"] = tri((u.boltz_h_ipsae_median >= 0.50) & (frac_ok >= 0.60), (u.boltz_h_n_runs.fillna(0) >= 5) & frac_ok.notna())
        else:
            known3 = u.boltz_h_n_runs.fillna(0) >= 2
            g["G3_boltz_human_seeds"] = tri((u.boltz_h_ipsae_min >= 0.30) & (u.boltz_h_ipsae_median >= 0.50), known3)
    else:
        known3 = u.boltz_h_n_runs.fillna(0) >= 2
        g["G3_boltz_human_seeds"] = tri((u.boltz_h_ipsae_min >= 0.30) & (u.boltz_h_ipsae_median >= 0.50), known3)
    g["G4_pose_human"] = tri(u.get("pose_h_consistent_le2A", pd.Series(False, index=u.index)).fillna(False).astype(bool), u.get("pose_h_worst_pair_rmsd_A", pd.Series(np.nan, index=u.index)).notna())
    g["G5_af2_seed_replicate"] = tri(u.af2_h_rep_ipsae_min >= 0.50, u.af2_h_rep_n.notna())
    q = u.get("sq_min_cross_chain_heavy_dist_A", pd.Series(np.nan, index=u.index))
    relax_ok = u.get("sq_relaxed_pose_stable", pd.Series(np.nan, index=u.index))
    # G6 as written: best AF2 human complex min cross-chain heavy-atom distance >= 1.5 A, OR pose stable after restrained relaxation. A complex below 1.5 A without a relaxation result is 'pending', not 'fail'.
    g["G6_structure_quality"] = tri((q >= 1.5) | (relax_ok == True), (q >= 1.5) | relax_ok.notna())
    dev = pd.read_csv(f"{PROJ}/tables/shortlist_developability.tsv", sep="\t").set_index("design_id") if os.path.exists(f"{PROJ}/tables/shortlist_developability.tsv") else pd.DataFrame()
    nov = pd.read_csv(f"{PROJ}/tables/shortlist_novelty.tsv", sep="\t").set_index("design_id") if os.path.exists(f"{PROJ}/tables/shortlist_novelty.tsv") else pd.DataFrame()
    def devgate(d):
        if dev.empty or d not in dev.index: return "pending"
        r = dev.loc[d]; bad = []
        need = ["has_cys", "his_tag_mimic", "longest_low_complexity_run", "max_kd_window19"] + (["nglyc_sequon"] if a.rules == "v1" else [])
        if any(k not in dev.columns or pd.isna(r[k]) for k in need): return "pending"                 # missing / NaN evidence is never a pass (audit M3)
        for k in dev.columns:
            if k in ("his_tag_mimic", "has_cys") and str(r[k]).lower() in ("true", "1", "yes"): bad.append(k)
            if k == "nglyc_sequon" and a.rules == "v1" and str(r[k]).lower() in ("true", "1", "yes"): bad.append(k)                 # v2: advisory only
        if "longest_low_complexity_run" in dev.columns and r["longest_low_complexity_run"] > (12 if a.rules == "v1" else 22): bad.append("low_complexity")
        if "max_kd_window19" in dev.columns and r["max_kd_window19"] > 1.6: bad.append("hydrophobic_window")
        return "fail" if bad else "pass"
    g["G7_developability"] = [devgate(d) for d in u.index]
    # G8 (selection_rules_v1): best sequence identity over significant hits <= 30 % AND structural similarity not 'high' (pipeline definitions: scripts/novelty/novelty_screen.py, blog thresholds).
    # Source: the pipeline summaries novelty/research_set_v*/novelty_summary.tsv (screen_complete == 1), else tables/shortlist_novelty.tsv (best_seq_identity [, structural_level]).
    nfr = [pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{PROJ}/novelty/research_set_v*/novelty_summary.tsv"))]
    nsum = pd.concat(nfr, ignore_index=True).drop_duplicates("design_id", keep="last").set_index("design_id") if nfr else pd.DataFrame()
    def novgate(d, structure=True):
        if not nsum.empty and d in nsum.index and int(nsum.at[d, "screen_complete"]) == 1:
            r = nsum.loc[d]
            if pd.isna(r["seq_max_pident"]) or str(r["structural_level"]) not in ("high", "moderate", "low"): return "pending"      # NaN / unknown label is never a pass (audit M3)
            seq_ok = float(r["seq_max_pident"]) <= 30.0; st_ok = str(r["structural_level"]) in ("moderate", "low")
            return "pass" if seq_ok and (st_ok or not structure) else "fail"
        if not nov.empty and d in nov.index and "best_seq_identity" in nov.columns:
            r = nov.loc[d]; seq_ok = float(r["best_seq_identity"]) <= 0.30
            if "structural_level" in nov.columns: return "pass" if seq_ok and (str(r["structural_level"]) != "high" or not structure) else "fail"
            return "pending" if structure else ("pass" if seq_ok else "fail")
        return "pending"
    g["G8_novelty"] = [novgate(d, structure=(a.g8 == "strict")) for d in u.index]
    g["novelty_level_blog"] = [int(nsum.at[d, "novelty_level"]) if (not nsum.empty and d in nsum.index) else np.nan for d in u.index]
    g["novelty_struct_level"] = [str(nsum.at[d, "structural_level"]) if (not nsum.empty and d in nsum.index) else "" for d in u.index]
    g["novelty_seq_max_pident"] = [float(nsum.at[d, "seq_max_pident"]) if (not nsum.empty and d in nsum.index) else np.nan for d in u.index]
    mech = pd.read_csv(f"{PROJ}/tables/ph_mechanism.tsv", sep="\t") if os.path.exists(f"{PROJ}/tables/ph_mechanism.tsv") else pd.DataFrame()
    if os.path.exists(f"{PROJ}/tables/ph_mechanism_v2x.tsv"):                          # designs added after the quality track started; the main table wins
        mx = pd.read_csv(f"{PROJ}/tables/ph_mechanism_v2x.tsv", sep="\t")
        mech = pd.concat([mech, mx[~mx.design_id.isin(mech.design_id)]], ignore_index=True) if len(mech) else mx
    mech = mech.drop_duplicates("design_id", keep="last").set_index("design_id") if len(mech) else pd.DataFrame()
    st = pd.Series({d: (str(mech.at[d, "state"]) if (not mech.empty and d in mech.index) else "unresolved") for d in u.index})
    g["ph_analysed"] = [bool((not mech.empty) and d in mech.index) for d in u.index]                  # False = default 'unresolved' (no multi-conformer analysis yet): the ranking is NOT fair until it is True for every candidate
    gcols = [c for c in g.columns if c.startswith("G") and c[1:2].isdigit()]                         # the eight gate columns only (not the novelty diagnostics)
    # a design without the multi-conformer pH analysis cannot be ranked fairly (its default 'unresolved' scores higher than any analysed state): treated as pending evidence 'PH' (audit M3)
    g["all_pass"] = (g[gcols] == "pass").all(axis=1) & g["ph_analysed"]
    g["any_pending"] = (g[gcols] == "pending").any(axis=1) | ~g["ph_analysed"]
    g["n_fail"] = (g[gcols] == "fail").sum(axis=1)                                                   # near-pass bookkeeping: which gates a design fails (not used for selection)
    g["fails"] = [",".join(c.split("_")[0] for c in gcols if g.at[d, c] == "fail") for d in g.index]
    g["pendings"] = [",".join([c.split("_")[0] for c in gcols if g.at[d, c] == "pending"] + ([] if g.at[d, "ph_analysed"] else ["PH"])) for d in g.index]
    g["score_ph"] = st.map({"consistent_positive_site_mechanism": 1.0, "unresolved": 0.5, "sign_unstable": 0.25, "consistent_negative": 0.0}).fillna(0.5)
    pm = u.get("pose_m_consistent_le2A", pd.Series(False, index=u.index)).fillna(False).astype(float)
    g["score_mouse"] = (pm + (u.boltz_m_ipsae_median / 0.6).clip(upper=1).fillna(0) + (u.af2_m_ipsae_min / 0.65).clip(upper=1).fillna(0)) / 3
    g["score_human"] = (np.minimum(u.af2_h_ipsae_min, u.boltz_h_ipsae_median) / 0.8).clip(upper=1)
    g["total"] = 0.40 * g.score_ph + 0.35 * g.score_mouse + 0.25 * g.score_human
    g["root_id"] = u.root_id
    cl = pd.read_csv(f"{PROJ}/tables/shortlist_structure_clusters.tsv", sep="\t").set_index("design_id").cluster if os.path.exists(f"{PROJ}/tables/shortlist_structure_clusters.tsv") else pd.Series(dtype=object)
    picked, reason = greedy_select(g, seq, cl, a.max_n)
    g["selected"] = g.index.isin(picked); g["rank"] = g.index.map({d: i + 1 for i, d in enumerate(picked)})
    g["not_selected_reason"] = [("" if d in picked else (reason.get(d) or ("gate_fail" if not g.at[d, "all_pass"] and not g.at[d, "any_pending"] else ("evidence_pending" if g.at[d, "any_pending"] and not g.at[d, "all_pass"] else "")))) for d in g.index]
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    g.sort_values(["selected", "total"], ascending=False).to_csv(a.log, sep="\t")
    sel = g[g.selected].sort_values("rank").reset_index().rename(columns={"index": "design_id"})
    sel["role"] = {"v1": "selection_rules_v1", "v2": "selection_rules_v2", "v3": "selection_rules_v3"}[a.rules] + ("" if a.g8 == "strict" else "+G8seqonly")
    sel[["rank", "design_id", "role", "total", "score_ph", "score_mouse", "score_human"]].to_csv(a.out, sep="\t", index=False)
    print(f"pool {len(g)}; gates: " + "; ".join(f"{c}: pass {int((g[c]=='pass').sum())} fail {int((g[c]=='fail').sum())} pending {int((g[c]=='pending').sum())}" for c in g.columns if c.startswith("G") and c[1:2].isdigit()))
    unan = [d for d in sel.design_id if not g.at[d, "ph_analysed"]]
    if unan: print(f"WARNING: selected designs without multi-conformer pH analysis (default 'unresolved' used in the ranking): {unan}")
    print(f"all gates pass: {int(g.all_pass.sum())}; selected: {len(sel)} -> {a.out}" + (f"  [{g3_note}]" if g3_note else ""))


if __name__ == "__main__":
    main()

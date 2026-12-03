#!/usr/bin/env python3
"""Mechanism-level yield per generation route (review 2026-11-01 §3: count what the routes achieve, not how many sequences they emit).

    route_yield.py --screen analysis/screen_W1_all.tsv [--matrix analysis/evidence_matrix_novelty.tsv] [--class analysis/novelty_class_status.tsv] \
                   [--d1 analysis/evidence_matrix_D1_none.tsv analysis/evidence_matrix_D1_hla_b2m_common.tsv] [--pose analysis/pose_summary_D1.tsv] --out analysis/route_yield_W1.tsv

One row per (route, design target state).  Columns are cumulative funnel stages, every count a number of designs:
  n_designs            collected designs (after quarantine / integrity)               stage1_pass        passed hygiene + geometry flags
  peptide_contact      >= 20 peptide contact pairs in the generator's own refold     refold_d6_sidechain  the refold has a binder atom on the Asp6 side chain
  three_state_screened in the Boltz-2 evidence matrix (first screen)                  class_ok / class_unresolved   molecule-class status (novelty_gate)
  seq_clean            no >= 30 % identity hit (necessary for novelty, not sufficient)
  screen_nopep_drop    first-screen peptide-free 'predicted_drop'                     screen_wt_drop     first-screen WT 'predicted_drop' (4 models/state: regresses to the mean)
  d1_n                 binders of the route re-predicted in D1 (20 models/state/template)
  d1_nopep_robust      D1 peptide-free drop that also holds on the shared chains, in the template mode `none`
  d1_wt_drop_none / d1_wt_drop_common   D1 WT predicted_drop in template none / hla_b2m_common;  d1_wt_drop_both = in both
  d1_d6_contact_ge20   binders touching the Asp6 side chain in >= 20 % of their 20 G12D models
Not computed here: valid pose clusters of the generator refolds (needs HLA-frame clustering of the refold complexes; planned with the W2 collection).  Hit rates are fractions of n_designs.
Predictions only; routes with a few designs per cell have no reliable rate -- read the counts."""
import argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--screen", nargs="+", required=True); ap.add_argument("--matrix"); ap.add_argument("--class", dest="cls"); ap.add_argument("--d1", nargs="*", default=[]); ap.add_argument("--pose")
ap.add_argument("--out", required=True); a = ap.parse_args()
s = pd.concat([pd.read_csv(p, sep="\t") for p in a.screen], ignore_index=True)
s["peptide_contact"] = s.contact_pairs_PEPTIDE.fillna(0) >= 20
s["refold_d6_sidechain"] = s.binder_contacts_pos6_sidechain.astype(str).str.lower().eq("true")
s["stage1_pass"] = s.stage1_pass.astype(bool)
import hashlib
s["binder"] = ["c" + hashlib.sha256(q.encode()).hexdigest()[:8] for q in s.sequence]          # public id of generated designs: 'c' + first 8 hex of sha256(sequence)
if a.matrix:
    m = pd.read_csv(a.matrix, sep="\t").set_index("candidate_id")
    s["binder"] = [m.loc[c, "binder"] if c in m.index else b for c, b in zip(s.candidate_id, s.binder)]   # the pilot designs (R001s0x) carry their own names
    s["three_state_screened"] = s.candidate_id.isin(m.index)
    for src, dst in (("nopep_category", "screen_nopep_drop"), ("wt_category", "screen_wt_drop")):
        s[dst] = [bool(m.loc[c, src] == "predicted_drop") if c in m.index else False for c in s.candidate_id]
    s["seq_clean"] = [bool(m.loc[c, "seq_max_pident"] == 0 or pd.isna(m.loc[c, "seq_max_pident"]) or m.loc[c, "seq_max_pident"] < 30) if c in m.index else False for c in s.candidate_id]
if a.cls:
    c = pd.read_csv(a.cls, sep="\t").set_index("binder")
    s["class_unresolved"] = [bool(c.loc[b, "class_status"] == "class_unresolved") if b in c.index else False for b in s.binder]
    s["class_ok"] = [bool(c.loc[b, "class_status"] == "non_antibody") if b in c.index else False for b in s.binder]
if a.d1:
    d = {pd.read_csv(p, sep="\t")["template_mode"].iloc[0]: pd.read_csv(p, sep="\t").set_index("binder") for p in a.d1}
    dn = d.get("none"); dc = d.get("hla_b2m_common")
    s["d1_n"] = s.binder.isin(dn.index) if dn is not None else False
    if dn is not None:
        s["d1_nopep_robust"] = [bool(dn.loc[b, "nopep_drop_robust"]) if b in dn.index else False for b in s.binder]
        s["d1_wt_drop_none"] = [bool(dn.loc[b, "wt_category"] == "predicted_drop") if b in dn.index else False for b in s.binder]
    if dc is not None: s["d1_wt_drop_common"] = [bool(dc.loc[b, "wt_category"] == "predicted_drop") if b in dc.index else False for b in s.binder]
    if dn is not None and dc is not None: s["d1_wt_drop_both"] = s.d1_wt_drop_none & s.d1_wt_drop_common
if a.pose and a.d1:
    pz = pd.read_csv(a.pose, sep="\t").set_index("binder")
    s["d1_d6_contact_ge20"] = [bool(pz.loc[b, "pos6_sidechain_contact_freq"] >= 0.2) if b in pz.index else False for b in s.binder]
cols = ["n_designs"] + [c for c in ("boltzgen_pass_filters", "stage1_pass", "peptide_contact", "refold_d6_sidechain", "three_state_screened", "class_ok", "class_unresolved", "seq_clean", "screen_nopep_drop", "screen_wt_drop",
                                     "d1_n", "d1_nopep_robust", "d1_wt_drop_none", "d1_wt_drop_common", "d1_wt_drop_both", "d1_d6_contact_ge20") if c in s.columns]
s["n_designs"] = 1
g = s.groupby(["route", "target_state"])[[c for c in cols if c in s.columns]].sum().astype(int).reset_index()
tot = s[[c for c in cols if c in s.columns]].sum().astype(int); tot["route"] = "ALL"; tot["target_state"] = ""
g = pd.concat([g, pd.DataFrame([tot])], ignore_index=True)
g["stage1_rate"] = (g.stage1_pass / g.n_designs).round(3)
g.to_csv(a.out, sep="\t", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30); print(g.to_string(index=False))

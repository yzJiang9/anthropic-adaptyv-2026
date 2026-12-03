#!/usr/bin/env python3
"""Stage-A gate for the RFD3 route (pre-registered in DECISIONS D-034, before any Boltz-2 result existed).

    stage_a_gate.py --posneg analysis/pos_neg_S004_R3P1_shard??_s1.tsv --selection analysis/stageA_R3P1_selection.tsv --out analysis/stageA_R3P1_result.tsv

A binder advances to Stage B (three states) if, over its G12D Boltz-2 models (template none, seed 1, 2 samples):
    median interface ipTM >= 0.70         (interface ipTM = max over binder->{HLA,B2M,PEPTIDE} pair ipTM per model, as in evidence_matrix.py; the 'moderate'-or-better bin)
    median binder-peptide contact pairs >= 20  and  median binder-beta2m contact pairs <= 50   (the stage-1 geometric gates, here on Boltz-2 geometry)
A binder with fewer than 2 ok G12D models is `unknown` (not a failure; it is re-run), never silently dropped.  Stage A concludes nothing about WT or peptide-free states.
*.summary.tsv (best-sample digests) are refused as inputs.
"""
import argparse, sys
import numpy as np, pandas as pd

GATE = dict(min_iface_iptm=0.70, min_pep_contact_pairs=20, max_b2m_contact_pairs=50, min_models=2)


def gate(posneg_frames, selection):
    d = pd.concat(posneg_frames, ignore_index=True)
    dup = d.groupby(["binder", "state", "template_mode", "seed", "sample"]).size()
    if (dup > 1).any(): raise SystemExit(f"refusing: {(dup > 1).sum()} duplicate model keys (overlapping input tables)")
    g = d[(d.state == "G12D") & (d.template_mode == "none")].copy(); n_rows = len(g)
    pc = [c for c in g.columns if c.startswith("pair_iptm_b2t_")]
    g["iface_iptm"] = g[pc].max(axis=1, skipna=True); ok = g[g.status.isin(["ok", "ok_partial"])]
    agg = ok.groupby("binder").agg(n_ok=("iface_iptm", "size"), iface_iptm_med=("iface_iptm", "median"), pep_contacts_med=("contact_pairs_PEPTIDE", "median"), b2m_contacts_med=("contact_pairs_B2M", "median"),
                                   pep_pair_iptm_med=("pair_iptm_b2t_PEPTIDE", "median")).reset_index()
    out = selection.merge(agg, left_on="name", right_on="binder", how="left")
    st, why = [], []
    for _, r in out.iterrows():
        if pd.isna(r.n_ok) or r.n_ok < GATE["min_models"]: st.append("unknown"); why.append("fewer than 2 ok G12D models (not run, failed, or not yet aggregated)"); continue
        f = []
        if r.iface_iptm_med < GATE["min_iface_iptm"]: f.append("iface_iptm<0.70")
        if (np.nan_to_num(r.pep_contacts_med) < GATE["min_pep_contact_pairs"]): f.append("peptide_contacts<20")
        if (np.nan_to_num(r.b2m_contacts_med) > GATE["max_b2m_contact_pairs"]): f.append("beta2m_contacts>50")
        st.append("advance" if not f else "fail"); why.append(";".join(f))
    out["stageA"] = st; out["stageA_reason"] = why; return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--posneg", nargs="+", required=True); ap.add_argument("--selection", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    if any(str(p).endswith(".summary.tsv") for p in a.posneg): sys.exit("refusing: a *.summary.tsv (best-sample digest) was passed as a model table")
    o = gate([pd.read_csv(p, sep="\t") for p in a.posneg], pd.read_csv(a.selection, sep="\t")); o.to_csv(a.out, sep="\t", index=False)
    print("gate:", GATE); print(o.stageA.value_counts().to_dict()); print(o[o.stageA == "fail"].stageA_reason.value_counts().to_dict())

#!/usr/bin/env python3
"""Assemble the candidate pool table (analysis/candidate_pool.tsv) from the stored result tables.  Nothing here is new data: every column is read from an analysis table that has its own DECISIONS entry.
Ordering rule (fixed here, in words, before the table is read):  1 novelty level >= 3 under BOTH the single-TM and the mutual-TM rule;  2 WT predicted_drop under both template modes in the deep replication;
3 number of the four HLA/b2m conformer templates (E4/E6) with WT predicted_drop;  4 peptide-free predicted_drop under both modes;  5 P6A response (<= -0.15);  6 G12D support tier.
Ties (all of the above equal) are broken by the larger of the two smallest WT-minus-G12D gaps (more negative = better).  FAMILIES (the novelty-risk group is ordered separately and stays last): designs from the same backbone (ProteinMPNN resamples of one RFD3 backbone) share one family id; the final order is
interleaved round-robin over families (best member of each family in rule order first, then the second members, ...), so that the top of the list never consists of one backbone only.
The order is a presentation order of Boltz-2 predictions, not a ranking of expected affinity.   Usage: build_candidate_pool.py --out analysis/candidate_pool.tsv"""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
rd = lambda p, **k: pd.read_csv(ROOT / p, sep=k.pop("sep", "\t"), **k)


def nov_levels(csv):
    d = pd.read_csv(ROOT / csv); return d.set_index("name")[["novelty_level", "novelty_level_mutual", "structural_level", "struct_best_mtm"]]


def e5_table(files):
    d = pd.concat([pd.read_csv(p, sep="\t") for p in files if "summary" not in p]); d = d[d.status.isin(["ok", "ok_partial"])]
    pc = [c for c in d.columns if c.startswith("pair_iptm_b2t_")]; d["iface"] = d[pc].max(axis=1)
    g = d.groupby(["binder", "state"]).iface.median().unstack(); return pd.DataFrame({"P6A_minus_G12D": g.P6A - g.G12D, "P6K_minus_G12D": g.P6K - g.G12D, "WT_minus_G12D_pepruns": g.WT - g.G12D})


def conformer_counts(prefix, templates, binders):
    cnt = pd.Series(0, index=binders); low = pd.Series(0, index=binders)
    for t in templates:
        m = rd(f"analysis/evidence_matrix_{prefix}_hla_b2m-{t}.tsv").set_index("binder")
        cnt = cnt.add((m.reindex(binders).wt_category == "predicted_drop").astype(int), fill_value=0); low = low.add((m.reindex(binders).wt_delta_iface_iptm < 0).astype(int), fill_value=0)
    return cnt, low


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); T = ["G12D_7OW4_c1", "G12D_7OW4_c3", "WT_7OW3_c1", "WT_7OW3_c4"]; rows = []
    flags = rd("analysis/peptide_motif_flags.tsv").drop_duplicates("binder").set_index("binder")
    # ---- RFD3 route C (D3 / E5 / E6 / N008 / PS4 / F10)
    n3, h3 = rd("analysis/evidence_matrix_D3_none.tsv").set_index("binder"), rd("analysis/evidence_matrix_D3_hla_b2m_common.tsv").set_index("binder"); c3 = rd("analysis/D3_cohort.tsv").set_index("binder")
    e5 = e5_table(glob.glob(str(ROOT / "analysis/pos_neg_E5_*_s??.tsv"))); nv = nov_levels("runs/N008_struct_R3P1/out.csv"); ps = rd("runs/PS4_R3P1_B/out/report.csv", sep=",").set_index("id")
    rep3 = [b for b in n3.index if n3.loc[b, "wt_category"] == "predicted_drop" and h3.loc[b, "wt_category"] == "predicted_drop"]
    cnt, low = conformer_counts("E6", T, rep3)
    for b in rep3:
        rows.append(dict(binder=b, source="D3_R3P1_RFD3", route="C_rfd3", design_target_state=c3.loc[b, "design_target_state"], length=len(c3.loc[b, "sequence"]), sequence=c3.loc[b, "sequence"], G12D_iface=n3.loc[b, "G12D_iface_iptm_med"],
                         WT_iface_none=n3.loc[b, "WT_iface_iptm_med"], WT_iface_hbc=h3.loc[b, "WT_iface_iptm_med"], wt_drop_modes=2, nopep_drop_modes=int(n3.loc[b, "nopep_category"] == "predicted_drop") + int(h3.loc[b, "nopep_category"] == "predicted_drop"),
                         conformer_wt_drop_of4=int(cnt[b]), conformer_wt_lower_of4=int(low[b]), P6A_minus_G12D=e5.loc[b, "P6A_minus_G12D"], P6K_minus_G12D=e5.loc[b, "P6K_minus_G12D"], tier=n3.loc[b, "pos_tier"],
                         novelty_level_single=nv.loc[b, "novelty_level"], novelty_level_mutual=nv.loc[b, "novelty_level_mutual"], struct_best_tm=nv.loc[b, "struct_best_mtm"], prescreen=ps.loc[b, "verdict"], peptide_motif_run=flags.loc[b, "longest_run"]))
    # ---- W2 pair (D2 / E3pep / E4 / N007 / PS3)
    n2, h2 = rd("analysis/evidence_matrix_D2_none.tsv").set_index("binder"), rd("analysis/evidence_matrix_D2_hla_b2m_common.tsv").set_index("binder"); c2 = rd("analysis/D2_cohort.tsv").set_index("binder")
    e3 = e5_table(glob.glob(str(ROOT / "analysis/pos_neg_E3pep_*_s??.tsv"))); nv2 = nov_levels("runs/N007_struct_W2/out.csv"); ps2 = rd("runs/PS3_full/out/report.csv", sep=",").set_index("id")
    pair = ["c6d06d98c", "c567463d4"]; cnt2, low2 = conformer_counts("E4", T, pair)
    for b in pair:
        rows.append(dict(binder=b, source="D2_W2_BoltzGen", route=c2.loc[b, "route"], design_target_state=c2.loc[b, "design_target_state"], length=len(c2.loc[b, "sequence"]), sequence=c2.loc[b, "sequence"], G12D_iface=n2.loc[b, "G12D_iface_iptm_med"],
                         WT_iface_none=n2.loc[b, "WT_iface_iptm_med"], WT_iface_hbc=h2.loc[b, "WT_iface_iptm_med"], wt_drop_modes=2, nopep_drop_modes=int(n2.loc[b, "nopep_category"] == "predicted_drop") + int(h2.loc[b, "nopep_category"] == "predicted_drop"),
                         conformer_wt_drop_of4=int(cnt2[b]), conformer_wt_lower_of4=int(low2[b]), P6A_minus_G12D=e3.loc[b, "P6A_minus_G12D"], P6K_minus_G12D=e3.loc[b, "P6K_minus_G12D"], tier=n2.loc[b, "pos_tier"],
                         novelty_level_single=nv2.loc[b, "novelty_level"], novelty_level_mutual=nv2.loc[b, "novelty_level_mutual"], struct_best_tm=nv2.loc[b, "struct_best_mtm"], prescreen=ps2.loc[b, "verdict"], peptide_motif_run=flags.loc[b, "longest_run"]))
    # ---- RFD3 resampled members (D7 / E8 / E9 / N011 / PS5)
    n7, h7 = rd("analysis/evidence_matrix_D7_none.tsv").set_index("binder"), rd("analysis/evidence_matrix_D7_hla_b2m_common.tsv").set_index("binder"); c7 = rd("analysis/D7_cohort.tsv").set_index("name")
    e8 = e5_table(glob.glob(str(ROOT / "analysis/pos_neg_E8_*_s??.tsv"))); nv7 = nov_levels("runs/N011_struct_R3P2/out.csv"); ps7 = rd("runs/PS5_R3P2/out/report.csv", sep=",").set_index("id")
    rep7 = [b for b in n7.index if c7.loc[b, "cohort"].startswith("A") and n7.loc[b, "wt_category"] == "predicted_drop" and h7.loc[b, "wt_category"] == "predicted_drop"]
    cnt7, low7 = conformer_counts("E9", T, rep7); import sys; sys.path.insert(0, str(ROOT / "scripts")); import peptide_motif_flags as PM
    for b in rep7:
        rows.append(dict(binder=b, source="D7_R3P2_RFD3_resample", route="C_rfd3_resample", design_target_state=c7.loc[b, "target_state"], length=len(c7.loc[b, "sequence"]), sequence=c7.loc[b, "sequence"], G12D_iface=n7.loc[b, "G12D_iface_iptm_med"],
                         WT_iface_none=n7.loc[b, "WT_iface_iptm_med"], WT_iface_hbc=h7.loc[b, "WT_iface_iptm_med"], wt_drop_modes=2, nopep_drop_modes=int(n7.loc[b, "nopep_category"] == "predicted_drop") + int(h7.loc[b, "nopep_category"] == "predicted_drop"),
                         conformer_wt_drop_of4=int(cnt7[b]), conformer_wt_lower_of4=int(low7[b]), P6A_minus_G12D=e8.loc[b, "P6A_minus_G12D"], P6K_minus_G12D=e8.loc[b, "P6K_minus_G12D"], tier=n7.loc[b, "pos_tier"],
                         novelty_level_single=nv7.loc[b, "novelty_level"], novelty_level_mutual=nv7.loc[b, "novelty_level_mutual"], struct_best_tm=nv7.loc[b, "struct_best_mtm"], prescreen=ps7.loc[b, "verdict"],
                         peptide_motif_run=PM.longest_run(c7.loc[b, "sequence"], "VVVGADGVGK")[0], wt_gap_min=min(n7.loc[b, "wt_delta_iface_iptm"], h7.loc[b, "wt_delta_iface_iptm"]), wt_gap_max=max(n7.loc[b, "wt_delta_iface_iptm"], h7.loc[b, "wt_delta_iface_iptm"]), family=c7.loc[b, "parent"]))
    # ---- BoltzGen wave 3 (D8 / E10 / E11 / N014 / PS6)
    n8, h8 = rd("analysis/evidence_matrix_D8_none.tsv").set_index("binder"), rd("analysis/evidence_matrix_D8_hla_b2m_common.tsv").set_index("binder"); c8 = rd("analysis/D8_cohort.tsv").set_index("binder")
    e10 = e5_table(glob.glob(str(ROOT / "analysis/pos_neg_E10_*_s??.tsv"))); nv8 = nov_levels("runs/N014_struct_W3/out.csv"); ps8 = rd("runs/PS6_W3/out/report.csv", sep=",").set_index("id")
    rep8 = [b for b in n8.index if c8.loc[b, "cohort"].startswith("A") and n8.loc[b, "wt_category"] == "predicted_drop" and h8.loc[b, "wt_category"] == "predicted_drop"]
    cnt8, low8 = conformer_counts("E11", T, rep8)
    for b in rep8:
        rows.append(dict(binder=b, source="D8_W3_BoltzGen", route=c8.loc[b, "route"], design_target_state=c8.loc[b, "design_target_state"], length=len(c8.loc[b, "sequence"]), sequence=c8.loc[b, "sequence"], G12D_iface=n8.loc[b, "G12D_iface_iptm_med"],
                         WT_iface_none=n8.loc[b, "WT_iface_iptm_med"], WT_iface_hbc=h8.loc[b, "WT_iface_iptm_med"], wt_drop_modes=2, nopep_drop_modes=int(n8.loc[b, "nopep_category"] == "predicted_drop") + int(h8.loc[b, "nopep_category"] == "predicted_drop"),
                         conformer_wt_drop_of4=int(cnt8[b]), conformer_wt_lower_of4=int(low8[b]), P6A_minus_G12D=e10.loc[b, "P6A_minus_G12D"], P6K_minus_G12D=e10.loc[b, "P6K_minus_G12D"], tier=n8.loc[b, "pos_tier"],
                         novelty_level_single=nv8.loc[b, "novelty_level"], novelty_level_mutual=nv8.loc[b, "novelty_level_mutual"], struct_best_tm=nv8.loc[b, "struct_best_mtm"], prescreen=ps8.loc[b, "verdict"],
                         peptide_motif_run=PM.longest_run(c8.loc[b, "sequence"], "VVVGADGVGK")[0], wt_gap_min=min(n8.loc[b, "wt_delta_iface_iptm"], h8.loc[b, "wt_delta_iface_iptm"]), wt_gap_max=max(n8.loc[b, "wt_delta_iface_iptm"], h8.loc[b, "wt_delta_iface_iptm"]), family=np.nan))
    d = pd.DataFrame(rows)
    # families = connected components of pairwise sequence identity > 0.7 (SequenceMatcher ratio); label = the member whose id sorts first
    import difflib
    ids = list(d.binder); par = {b: b for b in ids}
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    seqs = dict(zip(d.binder, d.sequence))
    for i, a_ in enumerate(ids):
        for b_ in ids[i + 1:]:
            if difflib.SequenceMatcher(None, seqs[a_], seqs[b_], autojunk=False).ratio() > 0.7: par[find(a_)] = find(b_)
    comp = {}
    for b_ in ids: comp.setdefault(find(b_), []).append(b_)
    d["family"] = [min(comp[find(b_)]) for b_ in ids]
    # WT-gap tie-breaker for the other sources
    def _gap(r):
        if r.source.startswith("D3"): return n3.loc[r.binder, "wt_delta_iface_iptm"], h3.loc[r.binder, "wt_delta_iface_iptm"]
        if r.source.startswith("D2"): return n2.loc[r.binder, "wt_delta_iface_iptm"], h2.loc[r.binder, "wt_delta_iface_iptm"]
        if r.source.startswith("D8"): return n8.loc[r.binder, "wt_delta_iface_iptm"], h8.loc[r.binder, "wt_delta_iface_iptm"]
        return r.get("wt_gap_min", np.nan), r.get("wt_gap_max", np.nan)
    g = d.apply(_gap, axis=1, result_type="expand"); d["wt_gap_worst"] = g.max(axis=1)      # the smaller (less negative) of the two per-mode gaps
    d["novelty_ok_both"] = (d.novelty_level_single >= 3) & (d.novelty_level_mutual >= 3); d["P6A_response"] = d.P6A_minus_G12D <= -0.15; d["P6K_response"] = d.P6K_minus_G12D <= -0.15
    d["tier_rank"] = d.tier.map({"strong": 0, "moderate": 1, "weak": 2})
    d = d.sort_values(["novelty_ok_both", "wt_drop_modes", "conformer_wt_drop_of4", "nopep_drop_modes", "P6A_response", "tier_rank", "wt_gap_worst"], ascending=[False, False, False, False, False, True, True]).drop(columns="tier_rank").reset_index(drop=True)
    d["rule_rank"] = np.arange(1, len(d) + 1); d["rank_in_family"] = d.groupby("family").cumcount() + 1
    # round-robin over families WITHIN each novelty group (designs whose local novelty level is >= 3 under both TM rules come first; the others stay last)
    d = d.sort_values(["novelty_ok_both", "rank_in_family", "rule_rank"], ascending=[False, True, True]).reset_index(drop=True)
    d.insert(0, "order", np.arange(1, len(d) + 1)); d.to_csv(a.out, sep="\t", index=False)
    pd.set_option("display.width", 220); print(d[["order", "binder", "family", "source", "length", "G12D_iface", "WT_iface_none", "WT_iface_hbc", "nopep_drop_modes", "conformer_wt_drop_of4", "P6A_minus_G12D", "P6K_minus_G12D", "tier", "novelty_level_single", "novelty_level_mutual"]].round(2).to_string(index=False))


if __name__ == "__main__": main()

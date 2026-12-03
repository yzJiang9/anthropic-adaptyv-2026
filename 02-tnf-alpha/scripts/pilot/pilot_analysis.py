#!/usr/bin/env python
"""Pilot analysis: apply the versioned filters (configs/filters.yaml tiers 0-2) to collected BoltzGen results, cluster sequence families,
summarise per epitope and choose designs for the expensive full-trimer human/mouse validation.

usage: pilot_analysis.py --designs tables/pilot1_designs.tsv --out-prefix tables/pilot1 [--k-per-epitope 5] [--family-identity 0.4]
Nothing is dropped silently: every design keeps its tier flags and a reason string; selection fall-backs are labelled.
"""
import argparse, os, re, sys
import numpy as np
import pandas as pd
import yaml
from Bio import Align
from Bio.Align import substitution_matrices

HERE = os.path.dirname(__file__)
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
AA = set("ACDEFGHIKLMNPQRSTVWY")


def load_filters(path=f"{PROJ}/configs/filters.yaml"):
    return yaml.safe_load(open(path))


def seq_identity(a, b, aligner):
    """GLOBAL identity over the longer sequence (local identity normalised by the shorter one merges every low-complexity helical bundle)."""
    aln = aligner.align(a, b)[0]
    ident = sum(1 for (s1, e1), (s2, e2) in zip(*aln.aligned) for k in range(e1 - s1) if a[s1 + k] == b[s2 + k])
    return ident / max(len(a), len(b))


def families(seqs, thr):
    al = Align.PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score, al.mode = -10, -0.5, "global"
    n = len(seqs); parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    k3 = [{s[i:i + 3] for i in range(len(s) - 2)} for s in seqs]       # prefilter for large sets: identity >= 0.5 implies many shared 3-mers; random pairs share ~1
    for i in range(n):
        for j in range(i + 1, n):
            if n > 400 and len(k3[i] & k3[j]) < 3:
                continue
            if seq_identity(seqs[i], seqs[j], al) >= thr:
                parent[find(i)] = find(j)
    roots = {}
    return [roots.setdefault(find(i), len(roots) + 1) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", required=True); ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--k-per-epitope", type=int, default=5); ap.add_argument("--family-identity", type=float, default=0.5)
    a = ap.parse_args()
    f = load_filters()
    df = pd.read_csv(a.designs, sep="\t")
    df = df.rename(columns={"designfolding-filter_rmsd": "designfolding_filter_rmsd"})
    t0, t2 = f["tier0_sequence_validity"], f["tier2_human_cropped_refold"]
    lo, hi = t0["length_range"]["value"]
    # tier 0
    why0 = []
    dup = df.duplicated("sequence", keep="first")
    for i, r in df.iterrows():
        w = []
        if set(r.sequence) - AA: w.append("alphabet")
        if not lo <= len(r.sequence) <= hi: w.append("length")
        if bool(r.memorised_fold_flag): w.append("memorised_fold")
        if dup[i]: w.append("duplicate_sequence")
        why0.append(";".join(w))
    df["tier0_fail"] = why0; df["tier0_pass"] = df["tier0_fail"] == ""
    # tier 1
    df["tier1_pass"] = df["pass_filters"].astype(str).str.lower().eq("true")
    # tier 2 (each criterion kept as its own column; a missing metric FAILS the criterion, never passes)
    def ge(c, thr): return df[c].notna() & (df[c] >= thr)
    def le(c, thr): return df[c].notna() & (df[c] <= thr)
    c2 = {
        "t2_design_ptm": ge("design_ptm", t2["design_ptm_min"]["value"]),
        "t2_binder_alone_rmsd": le("designfolding_filter_rmsd", t2["binder_alone_refold_rmsd_max_A"]["value"]),
        "t2_complex_rmsd": le("filter_rmsd", t2["complex_refold_rmsd_max_A"]["value"]),
        "t2_min_pae": le("min_design_to_target_pae", t2["min_design_to_target_pae_max_A"]["value"]),
        "t2_iptm": ge("design_to_target_iptm", t2["design_to_target_iptm_min"]["value"]),
        "t2_bridges": df["bridges_donor_neighbor"].astype(str).str.lower().eq("true"),
        "t2_hotspots": ge("n_hotspots_contacted", t2["hotspots_contacted_min"]["value"]),
    }
    for k, v in c2.items(): df[k] = v
    df["tier2_pass"] = np.all([v.to_numpy() for v in c2.values()], axis=0)
    df["tier2_failed_criteria"] = [";".join(k[3:] for k, v in c2.items() if not v.iloc[i]) for i in range(len(df))]
    # families() is O(n^2) alignments and exceeded gen_cycle.sh's 1500 s timeout once wave2 passed ~5000 designs (tiers stopped updating at 08:44Z on 2026-10-08, so ~2000 newer designs were never screened);
    # PILOT_SKIP_FAMILIES=1 skips it (family_id = 0); the campaign pipeline does not use family_id (lineage roots come from the registry)
    df["family_id"] = 0 if os.environ.get("PILOT_SKIP_FAMILIES") == "1" else families(df["sequence"].tolist(), a.family_identity)
    # explicit, labelled waiver: every structural BoltzGen filter passes and ONLY the composition-cap filters (ALA/GLY/GLU/LEU/VAL fraction) fail
    comp = [c for c in df.columns if c.startswith("pass_") and c.endswith("_fraction_filter")]
    struct = [c for c in ("pass_filter_rmsd_filter", "pass_filter_rmsd_design_filter", "pass_designfolding-filter_rmsd_filter") if c in df.columns]
    if comp and struct:
        sp = np.all([df[c].astype(str).str.lower().eq("true").to_numpy() for c in struct], axis=0)
        cf = np.any([~df[c].astype(str).str.lower().eq("true").to_numpy() for c in comp], axis=0)
        df["tier1_composition_waiver"] = (~df["tier1_pass"].to_numpy()) & sp & cf
    else:
        df["tier1_composition_waiver"] = False
    df.to_csv(f"{a.out_prefix}_tiers.tsv", sep="\t", index=False)
    # per-epitope summary
    rows = []
    for ep, g in df.groupby("epitope_id"):
        rows.append(dict(epitope=ep, n=len(g), tier0=int(g.tier0_pass.sum()), tier1=int(g.tier1_pass.sum()), tier2=int(g.tier2_pass.sum()),
                         families=int(g.family_id.nunique()),
                         median_iptm=round(g.design_to_target_iptm.median(), 3), median_design_ptm=round(g.design_ptm.median(), 3),
                         median_filter_rmsd=round(g.filter_rmsd.median(), 2), median_min_pae=round(g.min_design_to_target_pae.median(), 2),
                         median_hotspots=float(g.n_hotspots_contacted.median()), bridging=int(g.bridges_donor_neighbor.astype(str).str.lower().eq("true").sum())))
    summ = pd.DataFrame(rows); summ.to_csv(f"{a.out_prefix}_summary_by_epitope.tsv", sep="\t", index=False)
    print(summ.to_string(index=False))
    # selection: per epitope, tier0+tier1+tier2 first (rank by iptm), then tier0+tier1 fall-back (flagged); one design per family
    sel = []
    for ep, g in df.groupby("epitope_id"):
        g = g[g.tier0_pass].copy()
        order = []
        for label, mask in (("tier2", g.tier2_pass & g.tier1_pass), ("tier2_composition_waiver", g.tier2_pass & g.tier1_composition_waiver),
                            ("tier1_only_fallback", g.tier1_pass & ~g.tier2_pass)):
            gg = g[mask].sort_values("design_to_target_iptm", ascending=False)
            for _, r in gg.iterrows():
                order.append((label, r))
        used, got = set(), 0
        for label, r in order:
            if r.family_id in used: continue
            sel.append(dict(r, selection_basis=label)); used.add(r.family_id); got += 1
            if got >= a.k_per_epitope: break
    out = pd.DataFrame(sel)
    out.to_csv(f"{a.out_prefix}_selected_for_validation.tsv", sep="\t", index=False)
    print(f"selected {len(out)} designs for validation:", out.groupby('epitope_id').size().to_dict(), "| basis:", out.selection_basis.value_counts().to_dict())


if __name__ == "__main__":
    main()

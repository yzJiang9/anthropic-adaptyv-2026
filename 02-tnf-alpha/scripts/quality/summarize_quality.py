#!/usr/bin/env python
"""summarize_quality.py - counts for the report from tables/structure_quality.tsv (+ tables/structure_quality_relax.tsv): how many structures fail which criterion.
Writes work/quality/quality_summary.json and prints a plain-text summary (all numbers come from the saved tables)."""
import json
import os
import sys

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def crit(df):
    return dict(n=int(len(df)),
                lt2A=int((df.min_cross_chain_heavy_dist_A < 2.0).sum()), lt1p5A=int((df.min_cross_chain_heavy_dist_A < 1.5).sum()), lt1p0A=int((df.min_cross_chain_heavy_dist_A < 1.0).sum()),
                lt2A_excl_tail=int((df.min_dist_excl_tail_A < 2.0).sum()), clash_ge1=int((df.n_clash_pairs > 0).sum()), clash_median=float(df.n_clash_pairs.median()),
                clash_max=int(df.n_clash_pairs.max()), worst_overlap_median=float(df.worst_overlap_A.median()), worst_overlap_max=float(df.worst_overlap_A.max()),
                min_dist_min=float(df.min_cross_chain_heavy_dist_A.min()), min_dist_median=float(df.min_cross_chain_heavy_dist_A.median()),
                breaks_ge1=int((df.n_peptide_breaks > 0).sum()), breaks_median=float(df.n_peptide_breaks.median()), breaks_max=int(df.n_peptide_breaks.max()),
                max_cn_max=float(df.max_cn_A.max()), missing_ge1=int((df.n_missing_heavy_atoms > 0).sum()), placeholder_ge1=int((df.n_placeholder_atoms > 0).sum()),
                gate_pass=int(df.gate_pass.sum()), severity=df.severity.value_counts().to_dict(),
                internal_clash_median=float(df.n_clash_internal.median()), no_oxt=int(df["flags"].str.contains("NO_OXT").sum()))


def main():
    q = pd.read_csv(f"{PROJ}/tables/structure_quality.tsv", sep="\t")
    out = {}
    ph = q[q.ph_input]
    out["ph_input_133"] = crit(ph)
    out["ph_input_by_source"] = {s: crit(g) for s, g in ph.groupby("source")}
    orig = q[~q.source.str.endswith("_relaxed") & q.research_set]
    out["research_by_source_species"] = {f"{s}|{sp}": crit(g) for (s, sp), g in orig.groupby(["source", "species"])}
    rel = q[q.source.str.endswith("_relaxed")]
    if len(rel):
        out["relaxed_by_source_species"] = {f"{s}|{sp}": crit(g) for (s, sp), g in rel.groupby(["source", "species"])}
        out["relaxed_all"] = crit(rel)
    json.dump(out, open(f"{PROJ}/work/quality/quality_summary.json", "w"), indent=1, default=str)
    for k in ("ph_input_133",):
        print(k, json.dumps(out[k]))
    for k, v in out["research_by_source_species"].items():
        print("research", k, json.dumps({a: v[a] for a in ("n", "lt2A", "lt1p5A", "clash_ge1", "clash_median", "min_dist_median", "min_dist_min", "breaks_ge1", "breaks_median", "gate_pass", "severity")}))
    for k, v in out.get("relaxed_by_source_species", {}).items():
        print("relaxed", k, json.dumps({a: v[a] for a in ("n", "lt2A", "clash_ge1", "clash_median", "min_dist_median", "min_dist_min", "breaks_ge1", "breaks_median", "gate_pass", "severity")}))


if __name__ == "__main__":
    main()

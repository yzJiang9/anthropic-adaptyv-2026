#!/usr/bin/env python
"""Differences between the novelty summary of the coordinator's earlier run (jobs 12355994-12355999, unmodified scripts/novelty pipeline; copied to
novelty/research_set_v1/prev_coordinator_run_*/ by publish_novelty.py) and the summary of the shortlist run (scripts/shortlist copy with the union of prefilter and exhaustive
MMseqs2 hits for the small databases and the exhaustive sensitivity search on Swiss-Prot / PDB / PLAbDab).  Writes work/shortlist/novelty_delta_vs_coordinator_run.tsv.

usage: compare_novelty_runs.py [--old <summary.tsv>] [--new <summary.tsv>]
"""
import argparse
import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import PROJ, SHORT

COLS = ["seq_max_pident", "seq_max_pident_db", "seq_max_pident_target", "seq_max_pident_qcov", "seq_sig_hit_dbs", "structural_level", "novelty_level", "novelty_level_formtext", "struct_best_tm"]


def main():
    ap = argparse.ArgumentParser()
    old_default = sorted(glob.glob(f"{PROJ}/novelty/research_set_v1/prev_coordinator_run_*/novelty_summary.tsv"))
    ap.add_argument("--old", default=old_default[0] if old_default else "")
    ap.add_argument("--new", default=f"{PROJ}/novelty/research_set_v1/shortlist_run/novelty_summary.tsv")
    ap.add_argument("--out", default=f"{SHORT}/novelty_delta_vs_coordinator_run.tsv")
    a = ap.parse_args()
    o = pd.read_csv(a.old, sep="\t").set_index("design_id")
    n = pd.read_csv(a.new, sep="\t").set_index("design_id")
    rows = []
    for d in o.index:
        r = dict(design_id=d)
        changed = []
        for c in COLS:
            ov, nv = o.at[d, c], n.at[d, c]
            r[f"old_{c}"], r[f"new_{c}"] = ov, nv
            same = (str(ov) == str(nv)) or (pd.notna(ov) and pd.notna(nv) and isinstance(ov, (int, float)) and abs(float(ov) - float(nv)) < 1e-9)
            if not same:
                changed.append(c)
        r["changed_columns"] = ";".join(changed)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, sep="\t", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    ch = df[df.changed_columns != ""]
    print(f"{len(ch)} of {len(df)} designs differ in at least one of {COLS}")
    print(ch[["design_id", "old_seq_max_pident", "new_seq_max_pident", "old_seq_max_pident_db", "new_seq_max_pident_db", "old_seq_sig_hit_dbs", "new_seq_sig_hit_dbs", "old_novelty_level", "new_novelty_level", "changed_columns"]].to_string(index=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

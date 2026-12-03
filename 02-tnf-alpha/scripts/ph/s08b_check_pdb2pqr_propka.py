#!/usr/bin/env python
"""Consistency check: the PROPKA pKa values that PDB2PQR used internally (log of each pdb2pqr run, on the structure after PDB2PQR's atom repair)
versus my stand-alone PROPKA runs on the same prepared structure (propka_pkas_extended_all_variants.tsv).  The protonation states of the PB calculations
therefore trace back to the reported pKa values.  Output: targets/ph/electrostatics/pdb2pqr_propka_vs_standalone.tsv (+ stdout summary).
"""
import os
import re
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_ph import *   # noqa

LINE = re.compile(r"^\s+(ASP|GLU|C-|HIS|CYS|TYR|LYS|ARG|N\+)\s+(\d+)\s+([A-Z])\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")


def parse_log(path):
    out = {}
    on = False
    for l in open(path):
        if "SUMMARY OF THIS PREDICTION" in l:
            on = True
            continue
        if on:
            m = LINE.match(l.rstrip("\n"))
            if m:
                out[(m.group(1), int(m.group(2)), m.group(3))] = float(m.group(4))
    return out


def main():
    ext = pd.read_csv(os.path.join(PH, "propka_pkas_extended_all_variants.tsv"), sep="\t")
    rows = []
    for variant in ("human", "mouse", "human_deposited", "human_mouseD143"):
        sub = ext[ext.variant == variant]
        mine = {(r.residue, int(r.mature_position), r.chain): r.pKa_trimer for r in sub.itertuples() if not pd.isna(r.pKa_trimer)}
        for nt in ("neutralN", "chargedN"):
            for ph in (7.4, 6.0):
                lp = os.path.join(ELEC, "pqr", f"{variant}_pH{ph:.1f}_{nt}.log")
                if not os.path.exists(lp):
                    continue
                theirs = parse_log(lp)
                common = set(mine) & set(theirs)
                diffs = {k: theirs[k] - mine[k] for k in common}
                big = {k: round(v, 2) for k, v in diffs.items() if abs(v) > 0.05}
                rows.append(dict(variant=variant, nterm=nt, pH=ph, n_groups_standalone=len(mine), n_groups_in_pdb2pqr_log=len(theirs), n_common=len(common),
                                 max_abs_diff=round(max(abs(v) for v in diffs.values()), 3) if diffs else np.nan,
                                 n_diff_gt_0p05=len(big),
                                 groups_diff_gt_0p05="; ".join(f"{k[0]}{k[1]}{k[2]}:{v:+.2f}" for k, v in sorted(big.items())),
                                 only_in_pdb2pqr="; ".join(f"{k[0]}{k[1]}{k[2]}={theirs[k]:.2f}" for k in sorted(set(theirs) - set(mine)))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ELEC, "pdb2pqr_propka_vs_standalone.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

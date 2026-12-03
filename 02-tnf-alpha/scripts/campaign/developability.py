#!/usr/bin/env python
"""Developability / sequence-liability table for a list of designs (research set by default). Reuses scripts/pilot/seqflags.py for the flag logic and adds the columns
read by scripts/campaign/final_select.py (his_tag_mimic, nglyc_sequon, has_cys, longest_low_complexity_run, max_kd_window19).
Charge model: Henderson-Hasselbalch with pKa N-term 8.0, C-term 3.1, Asp 3.9, Glu 4.1, His 6.0, Cys 8.5, Tyr 10.1, Lys 10.5, Arg 12.5 (a coarse table; His 6.0 is a free-residue value
and pKa in a folded protein can differ by more than 1 unit).
usage: developability.py [--ids work/research_set_v1.txt] [--out tables/shortlist_developability.tsv]
"""
import argparse, os, re, sys
import numpy as np
import pandas as pd
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/pilot")
import seqflags as sf
PKA = dict(Nterm=8.0, Cterm=3.1, D=3.9, E=4.1, H=6.0, C=8.5, Y=10.1, K=10.5, R=12.5)

def charge(seq, pH):
    q = 1 / (1 + 10 ** (pH - PKA["Nterm"])) - 1 / (1 + 10 ** (PKA["Cterm"] - pH))
    for aa in "KRH": q += seq.count(aa) / (1 + 10 ** (pH - PKA[aa]))
    for aa in "DECY": q -= seq.count(aa) / (1 + 10 ** (PKA[aa] - pH))
    return q

def pI(seq):
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if charge(seq, mid) > 0 else (lo, mid)
    return (lo + hi) / 2

def longest_low_complexity(seq, w=12, max_distinct=4):
    """longest stretch (>= w) in which every w-window has <= max_distinct distinct residues"""
    best = cur = 0
    for i in range(len(seq) - w + 1):
        if len(set(seq[i:i + w])) <= max_distinct: cur = cur + 1 if cur else w; best = max(best, cur)
        else: cur = 0
    return best

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ids", default=f"{PROJ}/work/research_set_v1.txt"); ap.add_argument("--out", default=f"{PROJ}/tables/shortlist_developability.tsv"); a = ap.parse_args()
    ids = open(a.ids).read().split()
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    rows = []
    for d in ids:
        s = reg.at[d, "sequence"]; fl = sf.flag_sequence(s)
        kd19 = sf._max_kd_window(s, 19)
        rows.append(dict(design_id=d, length=len(s), has_cys=("C" in s), cys_count=s.count("C"), his_count=s.count("H"),
                         his_tag_mimic=bool(re.search(r"H{3,}", s) or sf._max_his_in_window(s, 8) >= 4), nglyc_sequon=bool(re.search(r"N[^P][ST]", s)),
                         deamidation_NG=len(re.findall("NG", s)), isomerization_DG=len(re.findall("DG", s)), met_count=s.count("M"), trp_count=s.count("W"),
                         net_charge_pH7p4=round(charge(s, 7.4), 2), net_charge_pH6p0=round(charge(s, 6.0), 2), pI=round(pI(s), 2),
                         frac_acidic=round((s.count("D") + s.count("E")) / len(s), 3), frac_basic=round((s.count("K") + s.count("R")) / len(s), 3), frac_hydrophobic=round(sum(s.count(c) for c in "AVILMFWC") / len(s), 3),
                         longest_low_complexity_run=longest_low_complexity(s), longest_hydrophobic_run=sf._longest_hydrophobic_run(s), max_kd_window19=round(kd19, 2),
                         max_single_residue_fraction=round(max(s.count(c) for c in set(s)) / len(s), 3), seqflags=";".join(f"{k}" for k in (fl.get("flags") or []) ) if isinstance(fl.get("flags"), (list, tuple)) else str(fl.get("flags"))))
    df = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out), exist_ok=True); tmp = a.out + ".tmp"; df.to_csv(tmp, sep="\t", index=False); os.replace(tmp, a.out)
    pd.set_option("display.width", 250); print(df.drop(columns=["seqflags"]).round(2).to_string(index=False))

if __name__ == "__main__":
    main()

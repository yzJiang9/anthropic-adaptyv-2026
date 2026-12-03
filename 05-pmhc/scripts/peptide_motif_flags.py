#!/usr/bin/env python3
"""Flag designs that contain a stretch copied from the TARGET PEPTIDE (G12D or WT 10-mer): a binder that carries >= 5 contiguous peptide residues can 'complete' or mimic the epitope instead of
recognising it, so a G12D/WT difference for such a design is not evidence of epitope reading.  Internal convention (threshold 5), not an official rule.

    peptide_motif_flags.py --out analysis/peptide_motif_flags.tsv [--min-run 5]
Pools: the 142 matrix binders (runs/PS0_smoke/binders142.csv), all W2 designs (analysis/screen_W2_all.tsv), all route-C sequences (analysis/screen_R3P1.tsv).  Ids: 'c'+sha256(seq)[:8]."""
import argparse, hashlib, sys
from difflib import SequenceMatcher
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
PEPS = {"G12D": "VVVGADGVGK", "WT": "VVVGAGGVGK"}


def longest_run(seq, pep):
    m = SequenceMatcher(None, seq, pep, autojunk=False).find_longest_match(0, len(seq), 0, len(pep)); return m.size, seq[m.a:m.a + m.size]


def flags(seqs, min_run=5):
    rows = []
    for s in seqs:
        best = max((longest_run(s, p) + (k,) for k, p in PEPS.items()), key=lambda x: x[0])
        rows.append(dict(sequence=s, longest_run=best[0], motif=best[1], vs_peptide=best[2], peptide_motif_copy=best[0] >= min_run))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--min-run", type=int, default=5); a = ap.parse_args()
    parts = []
    for tag, f, sep in (("matrix142", "runs/PS0_smoke/binders142.csv", ","), ("W2", "analysis/screen_W2_all.tsv", "\t"), ("R3P1", "analysis/screen_R3P1.tsv", "\t")):
        d = pd.read_csv(ROOT / f, sep=sep); ids = d["name"] if "name" in d else d["candidate_id"]
        x = flags(d["sequence"].tolist(), a.min_run); x.insert(0, "pool", tag); x.insert(1, "id", ids.values); x.insert(2, "binder", ["c" + hashlib.sha256(q.encode()).hexdigest()[:8] for q in d["sequence"]]); parts.append(x)
    o = pd.concat(parts, ignore_index=True); o.to_csv(a.out, sep="\t", index=False)
    print(o.groupby("pool").peptide_motif_copy.agg(["size", "sum"]).rename(columns={"sum": "flagged"}).to_string())

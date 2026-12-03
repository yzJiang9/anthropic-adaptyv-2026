"""Reference measure for the pairwise sequence-identity constraint among submitted designs (project convention; the organisers' own measure is not public).

pair_identity(a, b) = max(global_identity(a, b), ungapped_best_offset_identity(a, b))
  global_identity   = identical aligned positions in the optimal GLOBAL alignment (match 1, mismatch 0, gap open -0.5, gap extend -0.5) / max(len a, len b)
  ungapped identity = best identity over diagonal offsets -3..+3 / min(len a, len b)   (the convention of rank.sequence_clusters)
Used on 2026-10-16 to measure the provisional pool (max 0.89) and the feasibility of low-similarity final sets. Run: python scripts/pair_identity_reference.py SEQ1 SEQ2
"""
from __future__ import annotations

import sys

from Bio import Align

_AL = Align.PairwiseAligner()
_AL.mode = "global"
_AL.match_score, _AL.mismatch_score, _AL.open_gap_score, _AL.extend_gap_score = 1, 0, -0.5, -0.5


def global_identity(a: str, b: str) -> float:
    aln = _AL.align(a, b)[0]
    matches = sum(1 for x, y in zip(aln[0], aln[1]) if x == y and x != "-")
    return matches / max(len(a), len(b))


def ungapped_identity(a: str, b: str, max_offset: int = 3) -> float:
    best = 0.0
    for off in range(-max_offset, max_offset + 1):
        x, y = (a[off:], b) if off >= 0 else (a, b[-off:])
        n = min(len(x), len(y))
        if n:
            best = max(best, sum(1 for i in range(n) if x[i] == y[i]) / min(len(a), len(b)))
    return best


def pair_identity(a: str, b: str) -> float:
    return max(global_identity(a, b), ungapped_identity(a, b))


if __name__ == "__main__":
    s1, s2 = sys.argv[1], sys.argv[2]
    print(f"global {global_identity(s1, s2):.3f} ungapped {ungapped_identity(s1, s2):.3f} union {pair_identity(s1, s2):.3f}")

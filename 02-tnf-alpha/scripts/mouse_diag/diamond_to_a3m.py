#!/usr/bin/env python
"""Track 'mouse': DIAMOND tabular hits (with gapped alignments) -> query-anchored A3M (query first; lower case = insertions relative to the query).

DIAMOND must have been run with  --outfmt 6 qseqid sseqid pident length qstart qend sstart send evalue bitscore qseq_gapped sseq_gapped
Filters (fixed here, before any result was seen): query coverage >= 0.50, identity to the query >= 20 %, redundancy reduction at 95 % identity (greedy, best bit score
first), at most --max-rows rows. Unknown / non-canonical subject letters become X. Only the TARGET (TNF) query is processed; nothing about any binder is involved.
usage: diamond_to_a3m.py --query mouse_query.fasta --hits mouse_uniref90.tsv --out mouse_uniref90.a3m
"""
import argparse
import sys

import numpy as np

AA = "ARNDCQEGHILKMFPSTWYV"
CANON = set(AA)


def read_fasta(path):
    name, seq = None, []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0]
        elif line:
            seq.append(line)
    return name, "".join(seq)


def hit_to_row(L, qstart, qgap, sgap):
    """returns (aligned columns as a list of L letters ('-' = gap/deletion/not covered), insertions-before-column list of L strings)"""
    cols = ["-"] * L
    ins = [""] * L
    pending = ""
    qpos = qstart - 1
    for qc, sc in zip(qgap, sgap):
        if qc == "-":                               # residue only in the subject: insertion (lower case), attached to the next aligned column
            if sc != "-":
                pending += (sc if sc in CANON else "X").lower()
        else:
            cols[qpos] = "-" if sc == "-" else (sc.upper() if sc.upper() in CANON else "X")
            ins[qpos] = pending
            pending = ""
            qpos += 1
    return cols, ins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--hits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-cov", type=float, default=0.50)
    ap.add_argument("--min-id", type=float, default=20.0)
    ap.add_argument("--max-id", type=float, default=0.95)
    ap.add_argument("--max-rows", type=int, default=3000)
    a = ap.parse_args()
    qname, qseq = read_fasta(a.query)
    L = len(qseq)
    rows = []
    n_in = n_cov = n_id = 0
    for line in open(a.hits):
        f = line.rstrip("\n").split("\t")
        if len(f) < 12 or f[0] != qname:
            continue
        n_in += 1
        sid, pid, qs, qe, bits = f[1], float(f[2]), int(f[4]), int(f[5]), float(f[9])
        qgap, sgap = f[10], f[11]
        cols, ins = hit_to_row(L, qs, qgap, sgap)
        cov = sum(1 for c in cols if c != "-") / L
        if cov < a.min_cov:
            n_cov += 1
            continue
        if pid < a.min_id:
            n_id += 1
            continue
        rows.append((bits, sid, cols, ins, pid))
    rows.sort(key=lambda r: -r[0])
    kept, kept_arr = [], []
    qarr = np.array([AA.index(c) if c in CANON else 20 for c in qseq], np.int8)
    for bits, sid, cols, ins, pid in rows:
        arr = np.array([AA.index(c) if c in CANON else (20 if c == "X" else 21) for c in cols], np.int8)
        if kept_arr:
            M = np.stack(kept_arr)
            both = (M < 21) & (arr[None] < 21)
            same = (M == arr[None]) & both
            ident = same.sum(1) / np.maximum(both.sum(1), 1)
            if ident.max() >= a.max_id:
                continue
        kept_arr.append(arr)
        kept.append((sid, cols, ins, pid, bits))
        if len(kept) >= a.max_rows - 1:
            break
    with open(a.out, "w") as fh:
        fh.write(f">{qname}\n{qseq}\n")
        for sid, cols, ins, pid, bits in kept:
            fh.write(f">{sid} pident={pid:.1f} bits={bits:.0f}\n" + "".join(i + c for i, c in zip(ins, cols)) + "\n")
    print(f"{a.out}: {len(kept) + 1} rows incl. query (hits read {n_in}, dropped by coverage {n_cov}, by identity {n_id}, redundancy/cap {len(rows) - len(kept)})")


if __name__ == "__main__":
    sys.exit(main())

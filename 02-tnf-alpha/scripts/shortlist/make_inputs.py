#!/usr/bin/env python
"""Input tables of the shortlist evidence track for the frozen research set.

Writes (all under work/shortlist/inputs/):
  designs.tsv           design_id, sequence, complex_cif, binder_chain  -> input of the novelty pipeline (best AF2 human model, binder chain Z)
  af2_complexes.tsv     per design: both AF2 human models (ipSAE, cif path, sha256), which one is 'best', chain-Z sequence check
  queries.fasta         the 22 sequences
It also compares the selection with the table used by the earlier coordinator run (novelty/research_set_v1_in/designs.tsv).

usage: make_inputs.py [--ids work/research_set_v1.txt]
"""
import argparse
import os
import sys

import gemmi
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROJ, SHORT, abspath, af2_human_predictions, best_af2_human, design_id_of, registry, research_ids, sha256_file


def chain_seq(cif, chain="Z"):
    st = gemmi.read_structure(cif)
    ch = next((c for c in st[0] if c.name == chain), None)
    if ch is None:
        return None, 0
    return gemmi.one_letter_code([r.name for r in ch]), len(ch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=f"{PROJ}/work/research_set_v1.txt")
    ap.add_argument("--outdir", default=f"{SHORT}/inputs")
    a = ap.parse_args()
    ids = research_ids(a.ids)
    reg = registry()
    os.makedirs(a.outdir, exist_ok=True)
    per = af2_human_predictions(ids)
    best = best_af2_human(ids)
    rows, det = [], []
    for d in ids:
        seq = reg.at[d, "sequence"]
        assert design_id_of(seq) == d, f"design_id/sequence hash mismatch for {d}"
        b = best.loc[d]
        both = per[per.design_id == d].set_index("model_k")
        rec = dict(design_id=d, length=len(seq), best_model=int(b.model_k), best_ipsae=float(b.ipsae_binder_to_target), best_cif=b.cif_abs)
        for k in (1, 2):
            if k in both.index:
                c = both.at[k, "cif_abs"]
                s, n = chain_seq(c)
                rec.update({f"m{k}_ipsae": float(both.at[k, "ipsae_binder_to_target"]), f"m{k}_cif": c, f"m{k}_sha256": sha256_file(c),
                            f"m{k}_chainZ_len": n, f"m{k}_chainZ_seq_identical": bool(s == seq)})
        rows.append(dict(design_id=d, sequence=seq, complex_cif=b.cif_abs, binder_chain="Z"))
        det.append(rec)
    pd.DataFrame(rows).to_csv(f"{a.outdir}/designs.tsv", sep="\t", index=False)
    D = pd.DataFrame(det)
    D.to_csv(f"{a.outdir}/af2_complexes.tsv", sep="\t", index=False)
    with open(f"{a.outdir}/queries.fasta", "w") as f:
        for r in rows:
            f.write(f">{r['design_id']}\n{r['sequence']}\n")
    # compare with the earlier input (coordinator run of 2026-10-08 05:23Z)
    old = f"{PROJ}/novelty/research_set_v1_in/designs.tsv"
    if os.path.exists(old):
        o = pd.read_csv(old, sep="\t").set_index("design_id")
        diff = [d for d in ids if o.at[d, "complex_cif"] != D.set_index("design_id").at[d, "best_cif"]]
        print(f"complex_cif differs from {old} for {len(diff)} of {len(ids)} designs: {diff}")
    print(f"{len(ids)} designs; chain Z sequence identical to registry: model 1 {int(D.m1_chainZ_seq_identical.sum())}, model 2 {int(D.m2_chainZ_seq_identical.sum())}")
    print(D[["design_id", "length", "best_model", "best_ipsae", "m1_ipsae", "m2_ipsae"]].to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Integrity scan of every AF2-multimer output directory (validation/af2mm/<TAG>/raw/*.npz): each array must load, carry the expected keys, have a PAE matrix whose size equals
the number of residues, and (when the per-prediction table exists) the table must contain exactly the arrays on disk. Also reports stale *.tmp* files and, per tag, how many
different job ids appear in job_history.tsv (duplicates). Written after the independent review found duplicate submissions to the same TAG.
usage: check_af2_integrity.py [--out tables/af2_integrity.tsv]
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
KEYS = {"coords", "atom_mask", "plddt", "pae", "ptm", "iptm", "chain_id", "resnum", "design_id", "species", "mode", "model", "recycles", "seed", "binder_sequence", "n_residues"}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PROJ}/tables/af2_integrity.tsv"); a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(f"{PROJ}/validation/af2mm/*/")):
        tag = os.path.basename(d.rstrip("/")); raw = glob.glob(f"{d}raw/*.npz")
        good = [f for f in raw if ".tmp" not in os.path.basename(f)]; tmp = len(raw) - len(good); bad = []
        recy, seeds = set(), set()
        for f in good:
            try:
                z = np.load(f, allow_pickle=False)
                ok = KEYS <= set(z.files) and z["pae"].shape == (int(z["n_residues"]), int(z["n_residues"])) and np.isfinite(z["pae"].astype(np.float32)).all()
                recy.add(int(z["recycles"])); seeds.add(int(z["seed"]))
                if not ok: bad.append(os.path.basename(f))
            except Exception as e:
                bad.append(os.path.basename(f) + ":" + type(e).__name__)
        t = f"{PROJ}/tables/af2mm_{tag}.tsv"; nrows = None; extra = missing = None
        if os.path.exists(t):
            tab = pd.read_csv(t, sep="\t"); names = {os.path.basename(f)[:-4] for f in good}
            extra = len(set(tab.prediction) - names); missing = len(names - set(tab.prediction)); nrows = len(tab)
        jobs = set()
        hist = f"{d}job_history.tsv"
        if os.path.exists(hist): jobs = {l.split("\t")[0] for l in open(hist) if l.strip()}
        rows.append(dict(tag=tag, n_npz=len(good), n_tmp_files=tmp, n_unreadable_or_inconsistent=len(bad), bad_examples=";".join(bad[:3]), recycles=",".join(map(str, sorted(recy))), seeds=",".join(map(str, sorted(seeds))),
                         table_rows=nrows, table_rows_without_array=extra, arrays_not_in_table=missing, distinct_job_ids_in_history=len(jobs), has_protocol_json=os.path.exists(f"{d}protocol.json")))
    df = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out), exist_ok=True); df.to_csv(a.out, sep="\t", index=False)
    print(f"{len(df)} tags, {int(df.n_npz.sum())} arrays; unreadable/inconsistent: {int(df.n_unreadable_or_inconsistent.sum())}; tmp files: {int(df.n_tmp_files.sum())}; tags with several job ids: {int((df.distinct_job_ids_in_history > 1).sum())}; mixed recycles/seeds: {int(df.recycles.str.contains(',').sum() + df.seeds.str.contains(',').sum())}")
    print(df[(df.n_unreadable_or_inconsistent > 0) | (df.table_rows_without_array.fillna(0) > 0)].to_string(index=False))

if __name__ == "__main__":
    main()

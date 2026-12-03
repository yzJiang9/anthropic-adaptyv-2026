"""Collect tier-B/C candidate sequences into one table for AF2 + Rosetta evaluation: round2/tierC/variants_all.tsv (name, vid, seq, parent_pdb, source, meta).
sources: Proton-PottsMPNN (round2/tierC/potts/*.tsv), Rosetta shaving (round2/tierB/val_list_shave.csv via r3b_assemble.py), MPNN weak-baseline (round2/tierB/design/variants_T.csv if present).
usage: python r3c_collect.py"""
import csv, glob, os, re
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; rows = []; seen = set()
def add(name, vid, seq, parent_pdb, src, meta):
    if seq in seen: return
    seen.add(seq); rows.append(dict(name=name, vid=vid, seq=seq, parent_pdb=parent_pdb, source=src, meta=meta))
for sub, pref, src in (("potts_real", "pr", "ProtonPottsMPNN"), ("potts_q", "q", "ProtonPottsMPNN_gen2"), ("potts", "pp", "ProtonPottsMPNN_shim")):
  for f in sorted(glob.glob(f"{E}/round2/tierC/{sub}/*.tsv")):
    for i, r in enumerate(csv.DictReader(open(f), delimiter="\t")):
        nm = r["name"]; add(nm, f"{pref}{i:03d}", r["seq"], r.get("parent_pdb") or f"{E}/round2/relaxed_v2/{nm}_m1_relaxed.pdb", src, f"{r['family']} lam{r['lam']} nmut{r['n_mut']} centres {r['centres']} sel {float(r['selective_energy']):.1f}")
p = f"{E}/round2/tierB/val_list_shave.csv"
if os.path.exists(p):
    for r in csv.DictReader(open(p)):
        nm = f"{r['backbone']}__{r['parent_variant']}"; add(nm, r["variant"], r["seq"], f"{E}/round2/relaxed_v2/{nm}_m1_relaxed.pdb", "RosettaShave", f"{r['phase']} {r['muts']} S_k05 {r['S_k05']} Eapp65 {r['Eapp65_k1']}")
p = f"{E}/round2/tierB/design/variants_T.csv"
if os.path.exists(p):
    for r in csv.DictReader(open(p)):
        nm = f"{r['backbone']}__{r['parent']}" if "parent" in r and not r["parent"].startswith(r["backbone"]) else r["parent"]
        add(nm, r["variant"], r["seq"], f"{E}/round2/relaxed_v2/{nm}_m1_relaxed.pdb", "MPNNweakbase", f"hbias {r.get('hbias','')} nHisAcid {r.get('n_his_acid','')}")
with open(f"{E}/round2/tierC/variants_all.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["name", "vid", "seq", "parent_pdb", "source", "meta"], delimiter="\t"); w.writeheader(); w.writerows(rows)
import collections; print(len(rows), "candidate sequences", dict(collections.Counter(r["source"] for r in rows)), "from", len({r["name"] for r in rows}), "parents")

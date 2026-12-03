#!/usr/bin/env python
"""H73 panel: point mutants of well-supported parents that test ONE physical hypothesis about the pH requirement.

Hypothesis (declared 2026-10-08, before any variant was predicted): human TNF His73 (face 2 of the receptor groove; PROPKA pKa 5.4-6.6; mouse has Tyr72) is protonated at pH 6.0.
A binder carboxylate next to the imidazole then forms a salt bridge that STRENGTHENS binding at pH 6.0 (the wrong direction for the task); a binder cation next to it is repelled
(weakens binding at pH 6.0; mouse Tyr72 is unaffected, which is what the task needs: pH dependence only for human).  Many research-set designs have a Glu within 4-6 A of His73.
Edit classes, all computed from the parent's own best AF2 human complex (fused_template, seed 0):
  N   binder Asp/Glu with a carboxylate O <= --max-dist A from an imidazole N of His73 (any protomer)  ->  Asn / Gln   (removes the pH-6-dependent attraction; neutral isostere)
  KR  same positions                                                                                    ->  Lys / Arg   (adds repulsion at pH 6.0)
  C   the binder residue (not Gly/Pro/Cys, not within 2 residues of a terminus, not already charged) whose side-chain heavy atom is closest to the imidazole (<= --max-cation-dist)
      ->  Lys / Arg                                                                                      (introduces a cation where there is no acid)
At most --max-pos acidic positions and one C position per parent.  Every new sequence is registered (generator 'h73_panel', parent_id = parent); nothing else is written.
usage: h73_panel.py --ids work/research_set_v2.txt --out-prefix tables/h73panel1 [--only-g2]
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import gemmi

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/pilot"); sys.path.insert(0, f"{PROJ}/scripts/campaign")
import registry as rg
from interface_report import find_cif

ACID = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def analyse(cif, seq, max_dist, max_pos, max_cation_dist):
    st = gemmi.read_structure(cif); st.setup_entities(); m = st[0]
    im = [a.pos for ch in "ABC" for r in m[ch] if r.seqid.num == 73 and r.name == "HIS" for a in r if a.name in ("ND1", "NE2")]
    if not im: return [], None
    acid, cat = [], []
    for r in m["Z"]:
        i = int(r.seqid.num); aa = ONE.get(r.name)
        if aa is None or seq[i - 1] != aa: continue
        if r.name in ACID:
            d = min(a.pos.dist(p) for a in r if a.name in ACID[r.name] for p in im)
            if d <= max_dist: acid.append((d, i, aa))
        elif aa not in "GPCKRDE" and 3 <= i <= len(seq) - 2:
            sc = [a for a in r if a.name not in ("N", "C", "O", "CA", "OXT")]
            if sc:
                d = min(a.pos.dist(p) for a in sc for p in im)
                if d <= max_cation_dist: cat.append((d, i, aa))
    acid.sort(); cat.sort()
    return acid[:max_pos], (cat[0] if cat else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ids", required=True); ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--max-dist", type=float, default=6.0); ap.add_argument("--max-pos", type=int, default=2); ap.add_argument("--max-cation-dist", type=float, default=5.0)
    ap.add_argument("--only-g2", action="store_true", help="only parents whose two AF2 human models are both >= 0.65 with mean iPAE <= 7 (gate G2)")
    a = ap.parse_args()
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    if a.only_g2: ids = [d for d in ids if d in u.index and u.at[d, "af2_h_n_models"] == 2 and u.at[d, "af2_h_ipsae_min"] >= 0.65 and u.at[d, "af2_h_ipae_mean"] <= 7]
    rows = []
    for pid in ids:
        seq = reg.at[pid, "sequence"]; cif = find_cif(pid, "human")
        if cif is None: print("no human complex for", pid); continue
        acid, cat = analyse(cif, seq, a.max_dist, a.max_pos, a.max_cation_dist)
        muts = []
        for d, i, aa in acid:
            for new, cls in (("Q" if aa == "E" else "N", "N"), ("K", "KR"), ("R", "KR")): muts.append((i, aa, new, cls, d))
        if cat:
            d, i, aa = cat
            for new in ("K", "R"): muts.append((i, aa, new, "C", d))
        for (i, aa, new, cls, d) in muts:
            s2 = seq[:i - 1] + new + seq[i:]
            rows.append(dict(parent_id=pid, sequence=s2, mutations=f"{aa}{i}{new}", edit_types=cls, n_mut=1, dist_to_H73_imidazole_A=round(d, 2), complex_cif=os.path.relpath(cif, PROJ)))
        print(f"{pid}: acid positions near H73 {[(i, aa, round(d, 1)) for d, i, aa in acid]}; cation position {None if not cat else (cat[1], cat[2], round(cat[0], 1))} -> {len(muts)} variants")
    d = pd.DataFrame(rows).drop_duplicates("sequence")
    d = d[~d.sequence.isin(set(reg.sequence))].reset_index(drop=True)
    ids2 = rg.register([dict(sequence=r.sequence, generator="h73_panel", generator_version="h73_panel.py v1", run_tag=os.path.basename(a.out_prefix), generator_native_id=f"{r.parent_id}:{r.mutations}",
                             parent_id=r.parent_id, epitope_id=reg.at[r.parent_id, "epitope_id"], notes="H73 panel: acid next to His73 -> neutral / cation (declared 2026-10-08)") for r in d.itertuples()])
    d.insert(0, "design_id", ids2)
    d.to_csv(f"{a.out_prefix}_variants.tsv", sep="\t", index=False)
    print(len(d), "new variants ->", f"{a.out_prefix}_variants.tsv"); print(d.edit_types.value_counts().to_dict())


if __name__ == "__main__":
    main()

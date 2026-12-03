#!/usr/bin/env python
"""Minimal-edit pH panel around a well-supported parent: point mutants (and a few double mutants) chosen from the parent's own complex geometry.

Edit classes (acid-OFF logic, all hypotheses):
  A  binder Asp/Glu whose carboxylate sits <= 4.5 A from a target Arg/Lys  ->  Asn/Gln   (removes a pH-INDEPENDENT salt bridge that would keep binding at pH 6.0;
                                                                                         the amide keeps the H-bond partner and size)
  R  binder Asn/Gln/Ser/Thr/Ala/Leu/Met/Val/Ile within 5 A of a CONSERVED target carboxylate (D143, E146, ...)  ->  Arg or Lys  (a salt bridge that depends on the target
                                                                                         carboxylate charge; PROPKA puts E146/D143 pKa at 6.2-7.6, so it can weaken at pH 6.0)
  H  binder Asn/Gln/Ser/Thr/Ala/Tyr 4.5-6.5 A from a conserved target Arg/Lys but not touching a target acid  ->  His   (neutral at 7.4, positive at 6.0, repelled by the cation)
Targets residue conservation uses scripts/pilot/make_specs.nonconserved_positions (human numbering; mouse numbering converted). Registers every new sequence (generator
'panel_edit', parent_id = parent) and writes <out-prefix>_variants.tsv. Never writes tables other than its own outputs.
usage: ph_panel.py --parents tnf_a tnf_b ... --out-prefix tables/panel1 [--n-singles 24] [--n-doubles 24] [--seed 1]
"""
import argparse, glob, itertools, os, random, sys
import numpy as np
import pandas as pd
import gemmi
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/pilot"); sys.path.insert(0, f"{PROJ}/scripts/campaign")
import make_specs as ms, registry as rg
from interface_report import find_cif

CAT = {"ARG": ("NE", "NH1", "NH2"), "LYS": ("NZ",)}
ACID = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
THREE = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL"}
ONE = {v: k for k, v in THREE.items()}


def candidates(cif, species, seq):
    st = gemmi.read_structure(cif); st.setup_entities(); m = st[0]
    bad = ms.nonconserved_positions("human"); to_h = (lambda x: x) if species == "human" else (lambda x: x if x <= 71 else x + 1)
    tgt = []
    for ch in m:
        if ch.name == "Z": continue
        for r in ch:
            for a in r:
                if a.element.name != "H": tgt.append((ch.name, int(r.seqid.num), r.name, a.name, a.pos))
    ns_cat = [t for t in tgt if t[2] in CAT and t[3] in CAT[t[2]] and to_h(t[1]) not in bad and to_h(t[1]) > 8]
    ns_acid = [t for t in tgt if t[2] in ACID and t[3] in ACID[t[2]] and to_h(t[1]) not in bad and to_h(t[1]) > 8]
    any_acid = [t for t in tgt if t[2] in ACID and t[3] in ACID[t[2]]]
    out = []
    for r in m["Z"]:
        i = int(r.seqid.num); aa = ONE.get(r.name)
        if aa is None or seq[i - 1] != aa or aa in "GPC" or i <= 2 or i >= len(seq) - 1: continue
        sc = [a for a in r if a.name not in ("N", "C", "O", "CA")]
        if not sc: continue
        def mind(lst, atoms):
            return min((a.pos.dist(t[4]) for a in atoms for t in lst), default=99)
        d_cat_acid = mind(ns_cat, [a for a in r if a.name in ACID.get(r.name, ())]) if r.name in ACID else 99
        d_acid_sc = mind(ns_acid, sc); d_cat_sc = mind(ns_cat, sc); d_anyacid_sc = mind(any_acid, sc)
        if r.name in ACID and d_cat_acid <= 4.5:
            out.append((i, aa, "N" if aa == "D" else "Q", "A", d_cat_acid))
        if aa in "NQSTALMVI" and d_acid_sc <= 5.0:
            out.append((i, aa, "R", "R", d_acid_sc)); out.append((i, aa, "K", "R", d_acid_sc))
        if aa in "NQSTAY" and 4.5 <= d_cat_sc <= 6.5 and d_anyacid_sc > 4.5:
            out.append((i, aa, "H", "H", d_cat_sc))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parents", nargs="+", required=True); ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--n-singles", type=int, default=24); ap.add_argument("--n-doubles", type=int, default=24); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--species", default="human")
    a = ap.parse_args()
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t").set_index("design_id")
    rows, new = [], []
    rnd = random.Random(a.seed)
    for pid in a.parents:
        seq = reg.loc[pid, "sequence"]; cif = find_cif(pid, a.species)
        if cif is None: print("no", a.species, "complex for", pid); continue
        c = candidates(cif, a.species, seq)
        singles = {}
        for (i, o, n, cls, d) in c: singles[(i, n)] = (o, cls, d)
        keys = sorted(singles, key=lambda k: singles[k][2])
        # keep class balance: take the closest candidates of each class first
        picked, per = [], {"A": 0, "R": 0, "H": 0}
        cap = {"A": a.n_singles // 3 + 2, "R": a.n_singles // 2, "H": a.n_singles // 4 + 2}
        for k in keys:
            cls = singles[k][1]
            if per[cls] < cap[cls] and len(picked) < a.n_singles: picked.append(k); per[cls] += 1
        muts = []
        for (i, n) in picked: muts.append(((i, n),))
        pairs = [(x, y) for x, y in itertools.combinations(picked, 2) if x[0] != y[0] and abs(x[0] - y[0]) >= 3]
        rnd.shuffle(pairs)
        for x, y in pairs[:a.n_doubles]: muts.append((x, y))
        for mm in muts:
            s2 = list(seq)
            for (i, n) in mm: s2[i - 1] = n
            s2 = "".join(s2)
            desc = ";".join(f"{singles[(i, n)][0]}{i}{n}" for (i, n) in mm)
            types = "".join(sorted({singles[(i, n)][1] for (i, n) in mm}))
            rows.append(dict(parent_id=pid, sequence=s2, mutations=desc, edit_types=types, n_mut=len(mm), complex_cif=os.path.relpath(cif, PROJ)))
        print(f"{pid}: {len(c)} candidate edits -> {len(picked)} singles + {min(len(pairs), a.n_doubles)} doubles")
    d = pd.DataFrame(rows).drop_duplicates("sequence")
    d = d[~d.sequence.isin(set(reg.sequence))].reset_index(drop=True)
    ids = rg.register([dict(sequence=r.sequence, generator="panel_edit", generator_version="ph_panel.py v1", run_tag=os.path.basename(a.out_prefix), generator_native_id=f"{r.parent_id}:{r.mutations}",
                            parent_id=r.parent_id, epitope_id=reg.loc[r.parent_id, "epitope_id"], notes="minimal-edit pH panel") for r in d.itertuples()])
    d.insert(0, "design_id", ids)
    d.to_csv(f"{a.out_prefix}_variants.tsv", sep="\t", index=False)
    print(len(d), "new variants ->", f"{a.out_prefix}_variants.tsv"); print(d.edit_types.value_counts().to_dict())


if __name__ == "__main__":
    main()

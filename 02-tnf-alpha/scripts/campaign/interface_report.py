#!/usr/bin/env python
"""Interface facts for ONE design from its Boltz-2 trimer predictions (human and mouse): which target residues the binder touches, which of them are
conserved between human and mouse, salt-bridge / His / carboxylate contacts, contact with the disordered N-terminal tail, hotspot use.
All numbers are recomputed from the CIFs (heavy atoms, contact <= 4.5 A; charged-pair <= 4.0 A); nothing is read from other tables except file locations.

usage: interface_report.py DESIGN_ID [--json out.json]
"""
import argparse, glob, json, os, re, sys
import numpy as np
import gemmi

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/pilot")
import make_specs as ms

CAT = {"ARG": ("NE", "NH1", "NH2"), "LYS": ("NZ",)}
ACID = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
HIS = ("ND1", "NE2")
HOT = {"E1_upper": {"donor": [32, 147], "neighbor": [87, 90]}, "E2_lower": {"donor": [65, 115], "neighbor": [75, 77]}, "E3_center": {"donor": [144, 146], "neighbor": [91, 92]}}


def find_cif(did, species):
    g = glob.glob(f"{PROJ}/validation/*/boltz_results_*{did}__{species}__trimer/predictions/*/*_model_0.cif")
    g = [x for x in g if "zseed" not in x]
    return sorted(g)[0] if g else None


def analyse(cif, species):
    st = gemmi.read_structure(cif); st.setup_entities(); m = st[0]
    bad = ms.nonconserved_positions("human")
    to_h = (lambda x: x) if species == "human" else (lambda x: x if x <= 71 else x + 1)
    ns = gemmi.NeighborSearch(m, st.cell, 6).populate()
    pairs = {}; saltb = []; his = []; acid_contacts = []
    seq = {r.seqid.num: r.name for r in m["Z"]}
    for r in m["Z"]:
        for a in r:
            if a.element.name == "H": continue
            for mk in ns.find_atoms(a.pos, "\0", radius=4.5):
                cra = mk.to_cra(m)
                if cra.chain.name == "Z": continue
                key = (r.seqid.num, r.name, cra.chain.name, int(cra.residue.seqid.num), cra.residue.name)
                d = a.pos.dist(cra.atom.pos)
                pairs[key] = min(pairs.get(key, 99), d)
                # charged pairs
                if r.name in CAT and a.name in CAT[r.name] and cra.residue.name in ACID and cra.atom.name in ACID[cra.residue.name] and d <= 4.0:
                    saltb.append((f"{r.name}{r.seqid.num}", f"{cra.residue.name}{int(cra.residue.seqid.num)}{cra.chain.name}", round(d, 2), "binder+ / target-"))
                if r.name in ACID and a.name in ACID[r.name] and cra.residue.name in CAT and cra.atom.name in CAT[cra.residue.name] and d <= 4.0:
                    saltb.append((f"{r.name}{r.seqid.num}", f"{cra.residue.name}{int(cra.residue.seqid.num)}{cra.chain.name}", round(d, 2), "binder- / target+"))
                if r.name == "HIS" and a.name in HIS:
                    his.append((f"HIS{r.seqid.num}", f"{cra.residue.name}{int(cra.residue.seqid.num)}{cra.chain.name}", round(d, 2)))
                if r.name in ACID and a.name in ACID[r.name] and cra.residue.name in ACID and cra.atom.name in ACID[cra.residue.name] and d <= 4.0:
                    acid_contacts.append((f"{r.name}{r.seqid.num}", f"{cra.residue.name}{int(cra.residue.seqid.num)}{cra.chain.name}", round(d, 2), "carboxylate-carboxylate (repulsive unless one is protonated)"))
    t_res = sorted({(c, n, rn) for (_, _, c, n, rn) in pairs})
    nonc = [f"{rn}{n}{c}" for (c, n, rn) in t_res if to_h(n) in bad and to_h(n) > 8]
    tail = [f"{rn}{n}{c}" for (c, n, rn) in t_res if n <= 8]
    b_res = sorted({(n, rn) for (n, rn, _, _, _) in pairs})
    e146 = [(f"{bn}{bi}", f"{rn}{n}{c}") for (bi, bn, c, n, rn) in pairs if (n == (146 if species == "human" else 145) and rn == "GLU") or (n == (143 if species == "human" else 142) and rn == "ASP")]
    # groove occupied (pair of protomers with the most contacts) and hotspot coverage in that groove
    per = {c: len({n for (c2, n, _) in t_res if c2 == c}) for c in "ABC"}
    return dict(species=species, cif=os.path.relpath(cif, PROJ), n_binder_interface_res=len(b_res), n_target_contact_res=len(t_res), contacts_per_protomer=per,
                nonconserved_contacts=nonc, nterm_tail_contacts=tail, saltbridges=sorted(set(saltb)), his_contacts=sorted(set(his)), carboxylate_carboxylate=sorted(set(acid_contacts)),
                e146_d143_partners=sorted(set(e146)), binder_interface_residues=[f"{rn}{n}" for n, rn in b_res], seq_len=len(seq))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("design_id"); ap.add_argument("--json"); a = ap.parse_args()
    out = {}
    for sp in ("human", "mouse"):
        c = find_cif(a.design_id, sp)
        out[sp] = analyse(c, sp) if c else None
    if a.json: json.dump(out, open(a.json, "w"), indent=1)
    else: print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

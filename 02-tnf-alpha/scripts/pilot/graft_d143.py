#!/usr/bin/env python
"""Coordinator's insurance copy of the human design target: 1TNF assembly with the deposited L143 replaced by the official Asp143.

1TNF carries D143L relative to the official human construct (UniProt P01375) - verified by local alignment of the entity
sequence to the official sequence.  Asp143 side-chain atoms (CG, OD1, OD2) are grafted from wild-type human TNF structures
by superposing the local backbone (N, CA, C, CB) of residue 143, the Leu atoms (CG, CD1, CD2) are removed and the residue is
renamed ASP, in all three chains.  The entity sequence in the mmCIF is updated so that it equals the official sequence.
Donor choice: the wild-type donor chain whose grafted OD atoms give the largest minimum distance to non-bonded atoms.
usage: graft_d143.py OUT.cif OUT_modifications.tsv
"""
import sys, itertools
import numpy as np
import gemmi

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
SRC = f"{PROJ}/targets/raw/1TNF-assembly1.cif"
DONORS = [("4TWT", ch) for ch in "ABCD"] + [("5YOY", ch) for ch in "ABC"] + [("7KPB", ch) for ch in "ABC"] + [("9BN7", ch) for ch in "ABC"]
MATURE = 143


def get_res(path, chain, mature):
    st = gemmi.read_structure(path); st.setup_entities()
    for r in st[0][chain]:
        if r.label_seq == mature:
            return r
    return None


def frame_atoms(res, names=("N", "CA", "C", "CB")):
    return np.array([res.find_atom(n, "*").pos.tolist() for n in names])


def kabsch(P, Q):
    Pc, Qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(U @ Vt)); R = U @ np.diag([1, 1, d]) @ Vt
    return R, Qc - Pc @ R


def main(out_cif, out_tsv):
    st = gemmi.read_structure(SRC); st.setup_entities()
    model = st[0]
    official = gemmi.one_letter_code(st.entities[0].full_sequence)
    assert official[MATURE - 1] == "L", "expected deposited L143"
    # donors
    donors = []
    for pid, ch in DONORS:
        r = get_res(f"{PROJ}/references/complexes/raw/{pid}.cif", ch, MATURE)
        if r is not None and r.name == "ASP" and all(r.find_atom(n, "*") for n in ("N", "CA", "C", "CB", "CG", "OD1", "OD2")):
            donors.append((pid, ch, r))
    assert donors, "no wild-type donors found"
    ns = gemmi.NeighborSearch(model, st.cell, 5).populate()
    rows = []
    for chain in model:
        tgt = next(r for r in chain if r.label_seq == MATURE)
        assert tgt.name == "LEU"
        best = None
        for pid, ch, dr in donors:
            R, t = kabsch(frame_atoms(dr), frame_atoms(tgt))
            rmsd = float(np.sqrt(np.mean(np.sum((frame_atoms(dr) @ R + t - frame_atoms(tgt)) ** 2, axis=1))))
            new = {n: np.array(dr.find_atom(n, "*").pos.tolist()) @ R + t for n in ("CG", "OD1", "OD2")}
            # steric score: min distance of grafted atoms to all atoms of the structure except the residue's own backbone/CB
            mind = 99.0
            for n, xyz in new.items():
                for mk in ns.find_atoms(gemmi.Position(*xyz), "\0", radius=4.0):
                    cra = mk.to_cra(model)
                    if cra.residue is tgt or (cra.chain.name == chain.name and cra.residue.seqid.num == tgt.seqid.num):
                        if cra.atom.name in ("N", "CA", "C", "O", "CB"):
                            continue
                        if cra.atom.name in ("CG", "CD1", "CD2"):     # Leu atoms are about to be removed
                            continue
                    d = cra.atom.pos.dist(gemmi.Position(*xyz))
                    # bonded neighbours of the graft within the residue are excluded above; neighbouring residues' backbone C(i-1)/N(i+1) are not bonded to the side chain
                    mind = min(mind, d)
            cand = (mind, pid, ch, rmsd, new)
            if best is None or cand[0] > best[0]:
                best = cand
        mind, pid, ch, rmsd, new = best
        # apply: remove Leu side-chain atoms beyond CB, rename, add grafted atoms
        for n in ("CG", "CD1", "CD2"):
            for i in range(len(tgt) - 1, -1, -1):
                if tgt[i].name == n:
                    del tgt[i]
        tgt.name = "ASP"
        for n, el in (("CG", "C"), ("OD1", "O"), ("OD2", "O")):
            a = gemmi.Atom(); a.name = n; a.element = gemmi.Element(el); a.pos = gemmi.Position(*new[n])
            a.occ = 1.0; a.b_iso = float(np.mean([x.b_iso for x in tgt if x.name in ("CA", "CB")]))
            tgt.add_atom(a)
        rows.append((chain.name, MATURE, "LEU", "ASP", f"{pid}:{ch}", round(rmsd, 3), round(mind, 2)))
    # update entity sequence so it equals the official sequence
    seq = list(st.entities[0].full_sequence)
    seq[MATURE - 1] = "ASP"
    st.entities[0].full_sequence = seq
    assert gemmi.one_letter_code(st.entities[0].full_sequence) == official[:MATURE - 1] + "D" + official[MATURE:]
    doc = st.make_mmcif_document()
    doc.write_file(out_cif)
    with open(out_tsv, "w") as fh:
        fh.write("chain\tmature_position\told\tnew\tdonor\tlocal_backbone_rmsd_A\tmin_dist_graft_to_other_atoms_A\n")
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    print("wrote", out_cif); print(open(out_tsv).read())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

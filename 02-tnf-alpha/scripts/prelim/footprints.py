#!/usr/bin/env python
"""Coordinator's independent first-pass footprint calculation (cross-check for the complexes agent).

For each complex mmCIF: find TNF chains by alignment to the official human/mouse sequences, map each TNF residue to
species-specific MATURE numbering by pairwise alignment (not by assuming offsets), then list TNF residues with any heavy atom
within CUTOFF A of any non-TNF protein chain (receptor / antibody). Output one TSV row per (complex, TNF chain, residue).
"""
import sys, os, csv, collections
import gemmi
from Bio import Align
from Bio.Align import substitution_matrices

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
HUMAN = "VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL"
MOUSE = "LRSSSQNSSDKPVAHVVANHQVEEQLEWLSQRANALLANGMDLKDNQLVVPADGLYLVYSQVLFKGQGCPDYVLLTHTVSRFAISYQEKVNLLSAVKSPCPKDTPEGAELKPWYEPIYLGGVFQLEKGDQLSAEVNLPKYLDFAESGQVYFGVIAL"
CUTOFF = 4.5

aligner = Align.PairwiseAligner()
aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
aligner.open_gap_score, aligner.extend_gap_score = -10, -0.5
aligner.mode = "local"


def tnf_species(seq):
    """Return (species, identity_fraction_over_chain) if chain looks like TNF-alpha, else (None, 0)."""
    best = (None, 0.0)
    for sp, ref in (("human", HUMAN), ("mouse", MOUSE)):
        a = aligner.align(ref, seq)[0]
        ident = sum(1 for (r0, r1), (q0, q1) in zip(*a.aligned) for k in range(r1 - r0) if ref[r0 + k] == seq[q0 + k])
        frac = ident / max(1, len(seq))
        if frac > best[1]:
            best = (sp, frac)
    return best if best[1] > 0.6 and len(seq) > 100 else (None, best[1])


def residue_map(species, chain):
    """Map each polymer residue (index in chain) -> mature position via local alignment with the official sequence."""
    ref = HUMAN if species == "human" else MOUSE
    res = [r for r in chain if r.het_flag != "H" or r.name in ("MSE",)]
    seq = gemmi.one_letter_code([r.name for r in res])
    a = aligner.align(ref, seq)[0]
    m = {}
    for (r0, r1), (q0, q1) in zip(*a.aligned):
        for k in range(r1 - r0):
            if ref[r0 + k] == seq[q0 + k] or True:      # keep engineered/mutated positions too; identity reported separately
                m[q0 + k] = (r0 + k + 1, ref[r0 + k], seq[q0 + k])
    return res, m


def main(pdb_ids, out_tsv):
    rows = []
    for pid in pdb_ids:
        path = f"{PROJ}/references/complexes/raw/{pid}.cif"
        st = gemmi.read_structure(path)
        st.setup_entities()
        st.remove_hydrogens()
        model = st[0]
        ns = gemmi.NeighborSearch(model, st.cell, 6).populate()
        tnf_chains, other = {}, []
        for ch in model:
            polymer = [r for r in ch if r.het_flag != "H"]
            if len(polymer) < 20:
                continue
            seq = gemmi.one_letter_code([r.name for r in polymer])
            sp, frac = tnf_species(seq)
            if sp:
                tnf_chains[ch.name] = sp
            else:
                other.append(ch.name)
        for cname, sp in tnf_chains.items():
            ch = model[cname]
            res, m = residue_map(sp, ch)
            for i, r in enumerate(res):
                if i not in m:
                    continue
                mature, refaa, aa = m[i]
                touching = collections.defaultdict(float)
                for atom in r:
                    for mark in ns.find_atoms(atom.pos, "\0", radius=CUTOFF):
                        cra = mark.to_cra(model)
                        if cra.chain.name in other:
                            d = atom.pos.dist(cra.atom.pos)
                            if d <= CUTOFF:
                                touching[cra.chain.name] = min(touching.get(cra.chain.name, 99.0), d) if cra.chain.name in touching else d
                if touching:
                    rows.append(dict(pdb=pid, tnf_chain=cname, species=sp, mature=mature, ref_aa=refaa, pdb_aa=aa,
                                     auth=f"{r.seqid.num}{r.seqid.icode.strip()}", partner_chains=",".join(sorted(touching)),
                                     min_dist=round(min(touching.values()), 2)))
    with open(out_tsv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pdb", "tnf_chain", "species", "mature", "ref_aa", "pdb_aa", "auth", "partner_chains", "min_dist"], delimiter="\t")
        w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out_tsv}")


if __name__ == "__main__":
    os.makedirs(f"{PROJ}/targets/epitopes_prelim", exist_ok=True)
    ids = sys.argv[1:] or ["3ALQ", "7KP7", "7KPB", "3WD5", "4G3Y"]
    main(ids, f"{PROJ}/targets/epitopes_prelim/footprints_coord_prelim.tsv")

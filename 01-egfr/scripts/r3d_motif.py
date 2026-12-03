"""Tier-D part B: docked complex (chain A target 306-484, chain B helix, Rosetta pdb with H and caps) -> clean heavy-atom motif PDB (chain A target, chain B helix numbered 1..L, caps removed)
+ BoltzGen scaffolding spec (helix = fixed motif in structure group 1 together with the target, helical segments inserted before / after it).
Designable helix positions = non-His residues with no heavy atom within 5.0 A of the target (the target-facing residues keep Ala/Ser/Thr/Gln so that no pH-independent hydrophobic contact is introduced).
usage as module: make_motif(complex_pdb, out_pdb) -> (L, his_positions, design_positions) ; write_spec(name, motif_pdb, L, design_pos, out_yaml, n_lo, n_hi, c_lo, c_hi)"""
import sys, numpy as np
from Bio import PDB
import warnings; warnings.filterwarnings("ignore")
STD = {"ALA": "N CA C O CB", "ARG": "N CA C O CB CG CD NE CZ NH1 NH2", "ASN": "N CA C O CB CG OD1 ND2", "ASP": "N CA C O CB CG OD1 OD2", "CYS": "N CA C O CB SG",
       "GLN": "N CA C O CB CG CD OE1 NE2", "GLU": "N CA C O CB CG CD OE1 OE2", "GLY": "N CA C O", "HIS": "N CA C O CB CG ND1 CD2 CE1 NE2",
       "ILE": "N CA C O CB CG1 CG2 CD1", "LEU": "N CA C O CB CG CD1 CD2", "LYS": "N CA C O CB CG CD CE NZ", "MET": "N CA C O CB CG SD CE", "PHE": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ",
       "PRO": "N CA C O CB CG CD", "SER": "N CA C O CB OG", "THR": "N CA C O CB OG1 CG2", "TRP": "N CA C O CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2", "TYR": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH",
       "VAL": "N CA C O CB CG1 CG2"}
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
       "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

def make_motif(cpdb, out, contact=5.0):
    m = PDB.PDBParser(QUIET=True).get_structure("x", cpdb)[0]
    A = [r for r in m["A"] if r.get_resname() in STD]; B = [r for r in m["B"] if r.get_resname() in STD]      # HETATM-flagged capped residues included
    tx = np.array([a.coord for r in A for a in r if a.element != "H"])
    lines = []; k = 0
    def emit(r, ch, num):
        nonlocal k
        keep = STD[r.get_resname()].split()
        for nm in keep:
            if nm not in r: raise ValueError(f"{r.get_resname()} {r.id[1]} lacks {nm}")
            a = r[nm]; k += 1; x, y, z = a.coord
            lines.append(f"ATOM  {k:5d} {nm:<4s} {r.get_resname()} {ch}{num:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {nm[0]:>2s}")
    for r in A: emit(r, "A", r.id[1])
    lines.append("TER")
    his, design, seq = [], [], ""
    for i, r in enumerate(B, 1):
        emit(r, "B", i); seq += ONE[r.get_resname()]
        if r.get_resname() == "HIS": his.append(i); continue
        d = min(np.linalg.norm(tx - a.coord, axis=1).min() for a in r if a.element != "H")
        if d > contact: design.append(i)
    lines.append("END")
    open(out, "w").write("\n".join(lines) + "\n")
    return len(B), his, design, seq

def write_spec(name, motif_pdb, L, design_pos, out_yaml, n_helix="14..22", n_loop="3..5", c_helix="14..22", c_loop="3..5", tot=(54, 80), ss_ins="HELIX", rel="../../../.."):
    des = ",".join(map(str, design_pos))
    y = f"""# BoltzGen motif scaffolding: docked His helix ({name}) fixed together with EGFR D3 (structure group 1); helices + loops inserted before/after it.
entities:
  - file:
      path: {motif_pdb}
      include:
        - chain:
            id: A
        - chain:
            id: B
      design:
        - chain:
            id: B
            res_index: {des}
      design_insertions:
        - insertion:
            id: B
            res_index: 1
            num_residues: {n_helix}
            secondary_structure: {ss_ins}
        - insertion:
            id: B
            res_index: 1
            num_residues: {n_loop}
            secondary_structure: UNSPECIFIED
        - insertion:
            id: B
            res_index: {L + 1}
            num_residues: {c_loop}
            secondary_structure: UNSPECIFIED
        - insertion:
            id: B
            res_index: {L + 1}
            num_residues: {c_helix}
            secondary_structure: {ss_ins}
constraints:
  - total_len:
      min: {179 + tot[0]}
      max: {179 + tot[1]}
"""
    open(out_yaml, "w").write(y)

if __name__ == "__main__":
    L, his, design, seq = make_motif(sys.argv[1], sys.argv[2]); print(L, his, design, seq)

"""Full-ECD geometry for designs made on Domain III (306-484): clashes with domains I, II, IV of 6ARU chain A, plus where on Domain III the binder sits
(overlap with the EGF-binding site from 1IVO and the cetuximab epitope from 6ARU). Complex chain A must be the full Domain III in residue order."""
import sys, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import E, load_complex
from Bio import PDB
import warnings; warnings.filterwarnings("ignore")
P = PDB.PDBParser(QUIET=True)
aru = P.get_structure("a", f"{E}/data/6ARU.pdb")[0]["A"]
d3nums = [r.id[1] for r in P.get_structure("f", f"{E}/data/EGFR_D3_306-484.pdb")[0]["A"] if r.id[0] == ' ']
ivo = P.get_structure("i", f"{E}/data/1IVO.pdb")[0]
egf_atoms = [a for c in ("C", "D") if c in ivo for r in ivo[c] if r.id[0] == ' ' for a in r]
ns = PDB.NeighborSearch(egf_atoms)
EGF = {r.id[1] for r in ivo["A"] if r.id[0] == ' ' and 306 <= r.id[1] <= 484 and any(ns.search(a.coord, 4.5) for a in r)}
CET = {349, 350, 353, 382, 384, 408, 409, 411, 412, 415, 417, 418, 438, 440, 441, 443, 465, 466, 467, 468, 469, 471, 472, 473}
dom = lambda n: "I" if n <= 165 else "II" if n <= 309 else "III" if n <= 480 else "IV"
def analyse_ecd(pdb):
    T, B = load_complex(pdb); tres = [r for r in T if r.id[0] == ' ']; n = min(len(tres), len(d3nums))
    ar = {r.id[1]: r for r in aru}
    sup = PDB.Superimposer(); sup.set_atoms([tres[i]["CA"] for i in range(n)], [ar[d3nums[i]]["CA"] for i in range(n)]); rot, tran = sup.rotran
    bxyz = np.array([a.coord for r in B if r.id[0] == ' ' for a in r])
    clash, near = {}, {}
    for r in aru:
        if r.id[0] != ' ' or 306 <= r.id[1] <= 484: continue
        x = np.array([np.dot(a.coord, rot) + tran for a in r]); dm = np.linalg.norm(bxyz[:, None, :] - x[None, :, :], axis=2).min()
        if dm < 2.2: clash[dom(r.id[1])] = clash.get(dom(r.id[1]), 0) + 1
        elif dm < 4.5: near[dom(r.id[1])] = near.get(dom(r.id[1]), 0) + 1
    contacted = set()
    for i in range(n):
        if np.linalg.norm(bxyz[:, None, :] - np.array([a.coord for a in tres[i]])[None, :, :], axis=2).min() < 4.5: contacted.add(d3nums[i])
    return dict(dom_clash=sum(clash.values()), dom_clash_detail=clash, dom_near=sum(near.values()), n_contact=len(contacted),
                epi_egf=len(contacted & EGF), epi_cet=len(contacted & CET), contacted=sorted(contacted))

"""Crop the Domain III target to a spatial neighbourhood of each hotspot patch to cut AF2 cost.
Keeps residues with any Calpha within R A of the hotspot centroid; fills gaps <=3 aa; drops fragments <8 aa."""
import json, numpy as np, sys
from Bio import PDB
import warnings; warnings.filterwarnings("ignore")
E="/gpfs/gibbs/pi/gerstein/yj329/EGFR"; R=float(sys.argv[1]) if len(sys.argv)>1 else 26.0
s=PDB.PDBParser(QUIET=True).get_structure("t",f"{E}/data/EGFR_D3_306-484.pdb")[0]["A"]
res={r.id[1]:r for r in s}; hot=json.load(open(f"{E}/data/hotspot_sets.json"))
for p,hs in hot.items():
    c=np.mean([res[h]["CA"].coord for h in hs],axis=0)
    keep=sorted(n for n,r in res.items() if np.linalg.norm(r["CA"].coord-c)<=R)
    ks=set(keep)
    for a,b in zip(keep,keep[1:]):
        if 1<b-a<=4: ks.update(range(a+1,b))
    ks=sorted(ks); segs=[]; cur=[ks[0]]
    for n in ks[1:]:
        if n==cur[-1]+1: cur.append(n)
        else: segs.append(cur); cur=[n]
    segs.append(cur); segs=[g for g in segs if len(g)>=8 or any(h in g for h in hs)]
    final={n for g in segs for n in g}
    class Sel(PDB.Select):
        def accept_residue(self,r): return r.id[1] in final
    io=PDB.PDBIO(); io.set_structure(s); io.save(f"{E}/data/target_{p}.pdb",Sel())
    print(f"{p}: hotspots {hs}  kept {len(final)} aa in {len(segs)} segment(s): {[(g[0],g[-1]) for g in segs]}")

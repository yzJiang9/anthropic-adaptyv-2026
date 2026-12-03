"""Audit accepted BindCraft complexes for pH-independence and His-installation sites.
Chain A = EGFR target, chain B = binder. Contact cutoff 4.5 A; salt bridge = charged atoms within 4.0 A."""
import glob, os, sys, numpy as np
from Bio import PDB
import warnings; warnings.filterwarnings("ignore")
POS={"LYS":["NZ"],"ARG":["NH1","NH2","NE"]}; NEG={"ASP":["OD1","OD2"],"GLU":["OE1","OE2"]}
def atoms(res,names): return [res[n].coord for n in names if n in res]
def audit(pdb):
    s=PDB.PDBParser(QUIET=True).get_structure("x",pdb)[0]; T=s["A"]; B=s["B"]
    tr=[r for r in T if r.id[0]==' ']; br=[r for r in B if r.id[0]==' ']
    tat=[a for r in tr for a in r]; ns=PDB.NeighborSearch(tat)
    contact={}
    for r in br:
        near={x.get_parent() for a in r for x in ns.search(a.coord,4.5)}
        if near: contact[r.id[1]]=(r,near)
    sb_pi=0; hbind=[]   # attractive pH-independent salt bridges; His candidate positions
    for n,(r,near) in contact.items():
        rn=r.get_resname()
        for t in near:
            tn=t.get_resname()
            if rn in NEG and tn in POS:
                d=min(np.linalg.norm(a-b) for a in atoms(r,NEG[rn]) for b in atoms(t,POS[tn]) ) if atoms(t,POS[tn]) else 9
                sb_pi+= d<4.0
    # His candidates: uncharged binder interface residues within 5 A of a target Asp/Glu carboxylate O
    tacid=[(t,atoms(t,NEG[t.get_resname()])) for t in tr if t.get_resname() in NEG]
    for n,(r,near) in contact.items():
        if r.get_resname() in ("ASP","GLU","LYS","ARG","HIS","PRO","GLY","CYS"): continue
        for t,oa in tacid:
            if oa and min(np.linalg.norm(a.coord-o) for a in r if a.get_id() not in("N","C","O","CA") or True for o in oa)<=5.0:
                hbind.append((r.get_resname()+str(n),t.get_resname()+str(t.id[1]))); break
    seq="".join(PDB.Polypeptide.three_to_index(r.get_resname()) is not None and PDB.Polypeptide.index_to_one(PDB.Polypeptide.three_to_index(r.get_resname())) or "X" for r in br)
    ic=[r for n,(r,_) in contact.items()]
    return dict(n_iface=len(ic),iface_seq="".join(PDB.Polypeptide.index_to_one(PDB.Polypeptide.three_to_index(r.get_resname())) for r in ic),
                salt_bridges=sb_pi,his_sites=hbind,iface_charged=sum(r.get_resname() in NEG or r.get_resname() in POS for r in ic))
for f in sorted(glob.glob("bindcraft/results/P*_r*/Accepted/*.pdb")):
    a=audit(f); print(f"\n{os.path.basename(f)[:48]}")
    print(f"  binder interface residues {a['n_iface']} (charged {a['iface_charged']}); existing binder-acid/target-basic salt bridges (pH-independent): {a['salt_bridges']}")
    print(f"  interface His already: {a['iface_seq'].count('H')}; His-installable positions near target Asp/Glu: {len(a['his_sites'])} -> {a['his_sites'][:8]}")
    print(f"  interface composition: {a['iface_seq']}")

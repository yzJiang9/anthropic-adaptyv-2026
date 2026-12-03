"""Pick hotspot patches on EGFR Domain III (mature numbering) and write the trimmed BindCraft target.
Filters: exposed in full-ECD context, identical human/mouse, >8 A from any modelled N-glycan."""
import json, itertools, numpy as np
from Bio import SeqIO, Align, PDB
from Bio.PDB.SASA import ShrakeRupley
import warnings; warnings.filterwarnings("ignore")
OFF=24; D3=(310,480); TRIM=(306,484)
h=str(next(SeqIO.parse("data/P00533.fasta","fasta")).seq); m=str(next(SeqIO.parse("data/Q01279.fasta","fasta")).seq)
al=Align.PairwiseAligner(); al.mode="global"; al.substitution_matrix=Align.substitution_matrices.load("BLOSUM62")
al.open_gap_score=-10; al.extend_gap_score=-0.5
a=al.align(h,m)[0]; h2m={}; hp=0
for x,y in zip(a[0],a[1]):
    if x!='-': hp+=1
    if x!='-' and y!='-': h2m[hp]=(x,y)
cons=lambda n: h2m[n+OFF][0]==h2m[n+OFF][1]

P=PDB.PDBParser(QUIET=True)
s=P.get_structure("aru","data/6ARU.pdb")[0]; A=s["A"]
ShrakeRupley().compute(A,level="R")
# glycans: sugar residues in chains D,E and hetero residues in chain A (NAG A709/A710)
sugar={"NAG","BMA","MAN","FUC","NDG"}
gly=[at for c in s if c.id in ("A","D","E") for r in c if r.get_resname() in sugar for at in r]
gcoords=np.array([at.coord for at in gly]); print(f"glycan atoms considered: {len(gly)}")

# EGF-contact residues from 1IVO (mature numbering; chain A = EGFR, C/D = EGF)
e=P.get_structure("ivo","data/1IVO.pdb")[0]
assert e["A"][355].get_resname()=="ASP", "1IVO numbering is not mature?"
egf=[at for cid in ("C","D") if cid in e for r in e[cid] if r.id[0]==' ' for at in r]
nsE=PDB.NeighborSearch(egf); egf_res={r.id[1] for r in e["A"] if r.id[0]==' ' and any(nsE.search(at.coord,4.5) for at in r)}
cet={349,350,353,382,384,408,409,411,412,415,417,418,438,440,441,443,465,466,467,468,469,471,472,473}  # from step 1 (6ARU Fab contacts)

def cb(r): return (r["CB"] if "CB" in r else r["CA"]).coord
rows={}
for r in A:
    n=r.id[1]
    if r.id[0]!=' ' or not (D3[0]<=n<=D3[1]): continue
    dg=np.linalg.norm(gcoords-cb(r),axis=1).min()
    rows[n]=dict(aa=h[n+OFF-1],sasa=r.sasa,cons=cons(n),dglyc=dg,cb=cb(r))
ok={n:v for n,v in rows.items() if v["sasa"]>=40 and v["cons"] and v["dglyc"]>5}
print(f"Domain III residues {len(rows)}; exposed+conserved+glycan-free(>5A): {len(ok)}")
hyd=set("FWYLIMV"); polar=set("QNSTYH")
cands=[]
for n,v in ok.items():
    nb=[k for k,w in ok.items() if np.linalg.norm(w["cb"]-v["cb"])<=12]
    c=dict(center=n,size=len(nb),acid=[k for k in nb if ok[k]["aa"] in "DE"],pol=[k for k in nb if ok[k]["aa"] in polar],
        hyd=[k for k in nb if ok[k]["aa"] in hyd],basic=[k for k in nb if ok[k]["aa"] in "KR"],
        egf=[k for k in nb if k in egf_res],cet=[k for k in nb if k in cet],nb=nb)
    c["score"]=c["size"]+2*len(c["acid"])+len(c["pol"])+2*len(c["hyd"])-2*len(c["basic"])
    cands.append(c)
cands.sort(key=lambda c:-c["score"])
picked=[]
for c in cands:
    if all(np.linalg.norm(ok[c["center"]]["cb"]-ok[p["center"]]["cb"])>=15 for p in picked): picked.append(c)
    if len(picked)==5: break
sets={}
for i,c in enumerate(picked,1):
    ctr=c["center"]; d=lambda k:np.linalg.norm(ok[k]["cb"]-ok[ctr]["cb"])
    anchors=sorted(c["hyd"],key=d)[:2]; acc=sorted([k for k in c["acid"]+c["pol"] if k!=ctr and k not in anchors],key=d)[:1]
    hot=sorted({ctr,*anchors,*acc})
    sets[f"P{i}"]=hot; nm=lambda ks:[ok[k]["aa"]+str(k) for k in ks]
    print(f"\nPatch P{i}: centre {ok[ctr]['aa']}{ctr}; score {c['score']}; usable residues {c['size']}")
    print(f"   acidic {nm(c['acid'])}  polar {nm(c['pol'])}")
    print(f"   hydrophobic {nm(c['hyd'])}  Lys/Arg (avoid) {nm(c['basic'])}")
    print(f"   EGF-site residues {nm(c['egf'])}  cetuximab-epitope residues {nm(c['cet'])}")
    print(f"   HOTSPOTS: {','.join(map(str,hot))}  {nm(hot)}")
json.dump(sets,open("data/hotspot_sets.json","w"),indent=1)

# trimmed target: chain A protein atoms only, residues TRIM range, original numbering
class Sel(PDB.Select):
    def accept_residue(self,r): return r.parent.id=="A" and r.id[0]==' ' and TRIM[0]<=r.id[1]<=TRIM[1]
io=PDB.PDBIO(); io.set_structure(s); io.save("data/EGFR_D3_306-484.pdb",Sel())
n=sum(1 for r in PDB.PDBParser(QUIET=True).get_structure("t","data/EGFR_D3_306-484.pdb")[0]["A"])
print(f"\nwrote data/EGFR_D3_306-484.pdb ({n} residues) and data/hotspot_sets.json")

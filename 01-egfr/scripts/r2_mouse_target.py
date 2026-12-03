"""Mouse-ised Domain III template: human D3 backbone (6ARU, mature 306-484) with residue identities swapped to mouse Q01279.
Side chains of swapped residues are dropped (AF2 templates only need backbone + CB)."""
import sys
from Bio import SeqIO, Align, PDB
from Bio.SeqUtils import seq3
E="/gpfs/gibbs/pi/gerstein/yj329/EGFR"; OFF=24
h=str(next(SeqIO.parse(f"{E}/data/P00533.fasta","fasta")).seq); m=str(next(SeqIO.parse(f"{E}/data/Q01279.fasta","fasta")).seq)
al=Align.PairwiseAligner(); al.mode="global"; al.substitution_matrix=Align.substitution_matrices.load("BLOSUM62"); al.open_gap_score=-10; al.extend_gap_score=-0.5
a=al.align(h,m)[0]; h2m={}; hp=0
for x,y in zip(a[0],a[1]):
    if x!='-': hp+=1
    if x!='-' and y!='-': h2m[hp]=(x,y)
s=PDB.PDBParser(QUIET=True).get_structure("t",f"{E}/data/EGFR_D3_306-484.pdb")
diff=[]
for r in list(s[0]["A"]):
    hx,my=h2m[r.id[1]+OFF]
    if hx!=my:
        diff.append(f"{hx}{r.id[1]}{my}"); r.resname=seq3(my).upper()
        for at in [a.get_id() for a in r if a.get_id() not in ("N","CA","C","O","CB")]: r.detach_child(at)
io=PDB.PDBIO(); io.set_structure(s); io.save(f"{E}/data/EGFR_D3_306-484_mouse.pdb")
print(len(diff),"human->mouse differences in 306-484:"," ".join(diff))

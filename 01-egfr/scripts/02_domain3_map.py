"""Domain III map in MATURE numbering (= 6ARU PDB numbering = UniProt - 24).
Standard EGFR domains, mature numbering: I 1-165, II 166-309, III 310-480, IV 481-621."""
from Bio import SeqIO, Align, PDB
from Bio.PDB.SASA import ShrakeRupley
import warnings; warnings.filterwarnings("ignore")
OFF=24
h = str(next(SeqIO.parse("data/P00533.fasta","fasta")).seq)
m = str(next(SeqIO.parse("data/Q01279.fasta","fasta")).seq)
al = Align.PairwiseAligner(); al.mode="global"
al.substitution_matrix = Align.substitution_matrices.load("BLOSUM62"); al.open_gap_score=-10; al.extend_gap_score=-0.5
a = al.align(h,m)[0]; h2m={}; hp=mp=0
for x,y in zip(a[0],a[1]):
    if x!='-': hp+=1
    if y!='-': mp+=1
    if x!='-' and y!='-': h2m[hp]=(x,y)
mat = lambda u: u-OFF
print("Identity human/mouse, mature numbering:")
for n,(lo,hi) in {"ECD 1-621":(1,621),"Dom I 1-165":(1,165),"Dom II 166-309":(166,309),
                  "Dom III 310-480":(310,480),"Dom IV 481-621":(481,621)}.items():
    k=sum(1 for i in range(lo,hi+1) if h2m[i+OFF][0]==h2m[i+OFF][1]); print(f"  {n:16s} {k}/{hi-lo+1} = {100*k/(hi-lo+1):.0f}%")

print("\nThird-party claim check (mature numbering Asp355, Glu367, Asp392):")
for r in (355,367,392):
    x,y=h2m[r+OFF]; print(f"  mature {r}: human {x}, mouse {y}  (UniProt {r+OFF})")

s = PDB.PDBParser(QUIET=True).get_structure("x","data/6ARU.pdb")[0]
A = s["A"]
# SASA of EGFR alone (chain A) so epitope residues are counted as exposed
ShrakeRupley().compute(A, level="R")
rows=[]
for r in A:
    if r.id[0]!=' ' or not (310<=r.id[1]<=480): continue
    u=r.id[1]+OFF
    if u not in h2m: continue
    hx,my=h2m[u]
    rows.append((r.id[1],hx,my,hx==my,r.sasa))
exp=[x for x in rows if x[4]>=40]
print(f"\nDomain III modelled residues: {len(rows)}; exposed (SASA>=40 A^2): {len(exp)}; "
      f"exposed & identical in mouse: {sum(1 for x in exp if x[3])}")
print("Exposed non-conserved:", " ".join(f"{a}{b}>{c}" for a,b,c,d,e in exp if not d) or "none")
print("Exposed conserved acidic (D/E):", " ".join(f"{b}{a}" for a,b,c,d,e in exp if d and b in "DE"))
print("Exposed conserved His/Ser/Thr/Asn/Gln/Tyr (possible partners):",
      " ".join(f"{b}{a}" for a,b,c,d,e in exp if d and b in "HSTNQY"))
print("Exposed Lys/Arg (avoid next to interface His):", " ".join(f"{b}{a}" for a,b,c,d,e in exp if b in "KR"))

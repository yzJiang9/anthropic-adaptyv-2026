"""Human vs mouse EGFR conservation + cetuximab epitope map on 6ARU chain A.
Numbering: UniProt P00533 full-length (signal peptide = 1-24, ECD construct = 25-645)."""
from Bio import SeqIO, Align, PDB
from Bio.SeqUtils import seq1
import warnings; warnings.filterwarnings("ignore")

h = str(next(SeqIO.parse("data/P00533.fasta","fasta")).seq)
m = str(next(SeqIO.parse("data/Q01279.fasta","fasta")).seq)
print(f"human {len(h)} aa, mouse {len(m)} aa; human ECD 25-645 = {len(h[24:645])} aa")

al = Align.PairwiseAligner(); al.mode="global"
al.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
al.open_gap_score=-10; al.extend_gap_score=-0.5
a = al.align(h, m)[0]
h2m = {}; hp=mp=0
for x,y in zip(a[0], a[1]):
    if x!='-': hp+=1
    if y!='-': mp+=1
    if x!='-' and y!='-': h2m[hp]=(mp,x,y)
ident = lambda i: h2m.get(i, (None,None,None))[1]==h2m.get(i,(None,None,None))[2]

def frac(lo,hi):
    n=sum(1 for i in range(lo,hi+1) if i in h2m); k=sum(1 for i in range(lo,hi+1) if i in h2m and ident(i))
    return k,hi-lo+1
print("\nIdentity human vs mouse (UniProt numbering):")
for name,(lo,hi) in {"ECD 25-645":(25,645),"Domain I 25-189":(25,189),"Domain II 190-309":(190,309),
                     "Domain III 310-480":(310,480),"Domain IV 481-621":(481,621)}.items():
    k,n=frac(lo,hi); print(f"  {name:20s} {k}/{n} = {100*k/n:.0f}%")

# --- 6ARU: find EGFR chain and map PDB residues -> UniProt numbering by alignment
s = PDB.PDBParser(QUIET=True).get_structure("6aru","data/6ARU.pdb")[0]
print("\n6ARU chains:", {c.id: sum(1 for r in c if r.id[0]==' ') for c in s})
A = s["A"]
res = [r for r in A if r.id[0]==' ']
pdbseq = "".join(seq1(r.get_resname()) for r in res)
al2 = Align.PairwiseAligner(); al2.mode="global"; al2.open_gap_score=-10; al2.extend_gap_score=-0.5
al2.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
b = al2.align(pdbseq, h)[0]
pdb2uni = {}; ip=iu=0
for x,y in zip(b[0], b[1]):
    if x!='-': ip+=1
    if y!='-': iu+=1
    if x!='-' and y!='-': pdb2uni[ip-1]=iu
mism = sum(1 for i,r in enumerate(res) if i in pdb2uni and seq1(r.get_resname())!=h[pdb2uni[i]-1])
print(f"chain A: {len(res)} modelled residues, PDB resnum {res[0].id[1]}..{res[-1].id[1]}, "
      f"maps to UniProt {min(pdb2uni.values())}..{max(pdb2uni.values())}, seq mismatches vs P00533: {mism}")
offset = {res[i].id[1]: pdb2uni[i] for i in pdb2uni}
print("PDB-resnum -> UniProt offset (first, mid, last):",
      [(k,v,v-k) for k,v in list(offset.items())[::max(1,len(offset)//3)][:3]])

# --- epitope: EGFR residues within 4.5 A of any non-A chain protein atom
others = [c for c in s if c.id!="A"]
atoms = [a for c in others for r in c if r.id[0]==' ' for a in r]
ns = PDB.NeighborSearch(atoms)
epi = {}
for r in res:
    for at in r:
        near = ns.search(at.coord, 4.5)
        if near:
            epi.setdefault(r.id[1], set()).update({x.get_parent().get_parent().id for x in near}); break
print(f"\nEGFR residues within 4.5 A of Fab chains: {len(epi)}")
print(f"{'PDBnum':>6} {'UniProt':>7} {'hum':>3} {'mou':>3} {'same':>4}  chains")
nsame=0
for pn in sorted(epi):
    u = offset.get(pn)
    if u is None: continue
    mu, hx, my = h2m.get(u,(None,h[u-1],'-'))
    same = hx==my; nsame+=same
    print(f"{pn:>6} {u:>7} {hx:>3} {my:>3} {'yes' if same else 'NO':>4}  {','.join(sorted(epi[pn]))}")
print(f"\nepitope identity human/mouse: {nsame}/{len(epi)}")

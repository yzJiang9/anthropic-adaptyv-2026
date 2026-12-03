"""Build Boltz-2 full-ECD yaml inputs (human or mouse ECD, 6ARU template forced, binder single-sequence) for the designs in a TSV (name, seq, ref_pdb).
usage: python r4_ecd_prep.py <todo.tsv> <species h|m> <outdir> <nshards>"""
import sys, os, re
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip()]; sp, outd, ns = sys.argv[2], sys.argv[3], int(sys.argv[4])
y = open(f"{E}/round2/boltz/ecd/in_0/egfr_phgate_01.yaml").read(); hum = re.search(r"id: A\n\s+sequence: (\S+)", y).group(1)
if sp == "m":
    from Bio import Align
    mouse = open(f"{E}/data/mouse_ECD_25_645.txt").read().strip(); al = Align.PairwiseAligner(); al.mode = "global"; al.open_gap_score = -10; al.extend_gap_score = -1
    al.substitution_matrix = Align.substitution_matrices.load("BLOSUM62"); a = al.align(hum, mouse)[0]; tseq = mouse[a.aligned[1][0][0]:a.aligned[1][-1][1]]
else: tseq = hum
for k in range(ns): os.makedirs(f"{outd}/in_{k}", exist_ok=True)
for i, r in enumerate(rows):
    open(f"{outd}/in_{i % ns}/{r[0]}.yaml", "w").write(f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {tseq}
      msa: empty
  - protein:
      id: B
      sequence: {r[1]}
      msa: empty
templates:
  - cif: {E}/data/EGFR_ECD_6ARU.cif
    chain_id: A
    force: true
    threshold: 2
""")
print(len(rows), "yaml files for", "mouse" if sp == "m" else "human", "ECD in", ns, "shards")

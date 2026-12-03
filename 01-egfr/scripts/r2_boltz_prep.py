"""Write Boltz-2 YAML inputs (independent structure model) for shortlisted variants: target = Domain III (human or mouse) with the 6ARU domain as a template, binder single-sequence.
usage: python r2_boltz_prep.py <shortlist.csv: backbone,variant,seq,pdb> <outdir>"""
import sys, os, csv
from Bio import PDB
from Bio.SeqUtils import seq1
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
def seq_of(pdb): return "".join(seq1(r.get_resname()) for r in PDB.PDBParser(QUIET=True).get_structure("x", pdb)[0]["A"] if r.id[0] == ' ')
HUM, MOU = seq_of(f"{E}/data/EGFR_D3_306-484.pdb"), seq_of(f"{E}/data/EGFR_D3_306-484_mouse.pdb")
rows = list(csv.DictReader(open(sys.argv[1]))); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
for r in rows:
    for sp, tseq, tpdb in (("h", HUM, f"{E}/data/EGFR_D3_306-484.pdb"), ("m", MOU, f"{E}/data/EGFR_D3_306-484_mouse.pdb")):
        name = f"{r['backbone']}__{r['variant']}__{sp}"
        open(f"{out}/{name}.yaml", "w").write(f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {tseq}
      msa: empty
  - protein:
      id: B
      sequence: {r['seq']}
      msa: empty
templates:
  - cif: {tpdb[:-4]}.cif
    chain_id: A
    force: true
    threshold: 2
""")
print(len(rows) * 2, "yaml files in", out)

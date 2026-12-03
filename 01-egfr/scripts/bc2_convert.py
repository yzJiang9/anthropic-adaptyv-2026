"""Convert BindCraft2 ranked-design CIFs to PDB with chain A = Domain III target, chain B = binder (run with the BC2 venv python: has biotite)."""
import glob, os, numpy as np
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import biotite.structure.io.pdb as pdb
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
n = 0
for f in sorted(glob.glob(f"{E}/bc2/results/*_hm*/3_Ranked/*_seq0_[hm]EGFR_D3.cif")):
    job = f.split("/")[-3]; arr = pdbx.get_structure(pdbx.CIFFile.read(f), model=1)
    chains = sorted(set(arr.chain_id), key=lambda c: -np.sum(arr.chain_id == c))
    tgt, bnd = chains[0], chains[-1]                       # longest chain = Domain III (179), shortest = binder
    arr = arr[arr.hetero == False]
    out = arr.copy(); out.chain_id[arr.chain_id == tgt] = "A"; out.chain_id[arr.chain_id == bnd] = "B"
    out = out[np.isin(out.chain_id, ["A", "B"])]
    pf = pdb.PDBFile(); pdb.set_structure(pf, out)
    name = os.path.basename(f).replace(".cif", ".pdb"); pf.write(f"{E}/bc2/pdb/{job}__{name}"); n += 1
print(n, "pdb files written; example chains:", chains, "sizes", [int(np.sum(arr.chain_id == c) > 0) for c in chains])

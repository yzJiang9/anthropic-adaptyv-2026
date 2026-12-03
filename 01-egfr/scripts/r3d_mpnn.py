"""Tier-D: ProteinMPNN (ColabDesign, soluble weights) sequence design for grafted complexes (chain A target, chain B scaffold with the docked His kept fixed).
Per graft and mode:
  strict : residues of the scaffold facing the target (CB <= 8.0 A from any target heavy atom, or any heavy atom <= 4.5 A) may only be A/S/T/Q/N  (no charge, no hydrophobic contact: any interface energy must come from His)
  mixed  : the same positions also allow V/I/L/M (some pH-independent baseline contact; no aromatics, no charge)
all other non-His positions: free except Cys and His (His only where docked); target fixed.
usage: python r3d_mpnn.py <graft_list.txt> <out.tsv> [n_samples=24] [temp=0.2] [shard nshards]"""
import sys, os, csv, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
from Bio import PDB
from colabdesign.mpnn import mk_mpnn_model
from colabdesign.af.alphafold.common import residue_constants
import warnings; warnings.filterwarnings("ignore")
AA = residue_constants.restype_order; ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
MODES = {"strict": "ASTQN", "mixed": "ASTQNVILM", "mixed2": "ASTQNVILM"}          # mixed2 = mixed + Ala penalty (less poly-Ala, more real core hydrophobics)
MODE_LIST = os.environ.get("MODES", "strict,mixed").split(",")

def analyse(pdb):
    m = PDB.PDBParser(QUIET=True).get_structure("x", pdb)[0]
    A = [r for r in m["A"] if r.id[0] == " "]; B = [r for r in m["B"] if r.id[0] == " "]
    tx = np.array([a.coord for r in A for a in r if a.element != "H"])
    info = []
    for i, r in enumerate(B):
        cb = (r["CB"] if "CB" in r else r["CA"]).coord
        dcb = np.linalg.norm(tx - cb, axis=1).min(); dany = min(np.linalg.norm(tx - a.coord, axis=1).min() for a in r if a.element != "H")
        info.append(dict(i=i, num=r.id[1], aa=ONE[r.get_resname()], his=r.get_resname() == "HIS" and dany < 5.0 or (r.get_resname() == "HIS"), contact=(dcb <= 8.0 or dany <= 4.5)))
    return len(A), info

def design(model, pdb, n, temp, mode):
    LA, info = analyse(pdb); fixed = [r["num"] for r in info if r["his"]]
    model.prep_inputs(pdb_filename=pdb, chain="A,B", fix_pos="A," + ",".join(f"B{x}" for x in fixed), rm_aa="C")
    bias = model._inputs["bias"]
    for r in info:
        if r["his"]: continue
        p = LA + r["i"]; allowed = MODES[mode] if r["contact"] else None
        if allowed:
            for a, k in AA.items():
                if a not in allowed: bias[p, k] -= 1e6
        else: bias[p, AA["H"]] -= 1e6
        if mode == "mixed2": bias[p, AA["A"]] -= (0.5 if allowed else 1.0)
    out = model.sample(temperature=temp, num=1, batch=n); L = len(info)
    return [(s[-L:], float(sc)) for s, sc in zip(out["seq"], out["score"])], info

if __name__ == "__main__":
    paths = [l.strip() for l in open(sys.argv[1]) if l.strip()]; out = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 24; temp = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
    if len(sys.argv) > 6: k, nk = int(sys.argv[5]), int(sys.argv[6]); paths = paths[k::nk]
    model = mk_mpnn_model(backbone_noise=0.0, model_name="v_48_020", weights="soluble", seed=int(os.environ.get("SEED", "0")))
    new = not os.path.exists(out); fh = open(out, "a", newline=""); w = csv.writer(fh, delimiter="\t")
    if new: w.writerow(["graft", "mode", "k", "seq", "score", "n_his", "n_contact", "contact_pos"]); fh.flush()
    for pdb in paths:
        for mode in MODE_LIST:
            try: res, info = design(model, pdb, n, temp, mode)
            except Exception as e: print("FAIL", pdb, mode, repr(e)[:200], flush=True); continue
            seen = set(); kk = 0
            for s, sc in sorted(res, key=lambda x: x[1]):
                if s in seen: continue
                seen.add(s); w.writerow([os.path.basename(pdb)[:-4], mode, kk, s, round(sc, 3), s.count("H"), sum(r["contact"] for r in info), ",".join(str(r["num"]) for r in info if r["contact"])]); kk += 1
            fh.flush(); print(os.path.basename(pdb), mode, len(seen), "unique", flush=True)

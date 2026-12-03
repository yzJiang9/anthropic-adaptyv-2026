"""Proton-PottsMPNN redesign of our EGFR binders for pH 6.5 (protonated His centres pinned, neighbourhood redesigned for the protonated state).
Seed = relaxed complex (chain A target, chain B binder). Engine: tools/ProtonPottsMPNN (Jacobsen et al. 2026, MIT; v6 checkpoint). Run with tools/pottsmpnn_venv.
For every seed three families of runs (each x lambda in LAMBDAS, selectivity weight; 0 = pure stability, 1 = pure selectivity):
  keep   : pin the seed's own gate His (HIS-P) and redesign around them
  extra  : pin gate His + up to 2 extra acid-facing positions as HIS-P (more essential His -> larger predicted pH selectivity)
  scan   : let the model place 3 HIS-P centres at the interface (scan_potts)
Writes <outdir>/<name>.tsv (one row per design: seq, family, lambda, centres, energies, n_mut vs seed) and <outdir>/<name>.fasta.
usage: python r3c_potts.py <seed relaxed pdb> <outdir> [samples_per_site=3]       env NJOBS (default 4)"""
import os, sys, csv, json
os.environ.pop("DEBUG", None); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
from biotite.structure.io.pdb import PDBFile
import biotite.structure as bs
from pathlib import Path
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; PKG = Path(f"{E}/tools/ProtonPottsMPNN")
sys.path[:0] = [str(PKG / "inference"), str(PKG / "scoring")]
from mpnn.inference_engines.potts_mpnn_ph import PottsMPNNPHEngine, PHDesignCriteria
CKPT = PKG / "checkpoints" / "potts_v6_afdb_edge_his0.3_acid0.06" / "epoch-0125.ckpt"
LAMBDAS = [0.3, 0.6, 0.9]; ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
                                  "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

def load(pdb):
    aa = PDBFile.read(pdb).get_structure(model=1)
    aa = aa[(aa.element != "H") & np.isin(aa.chain_id, ["A", "B"])]
    return aa

def interface_info(aa):
    """gate His (binder His within 5 A of target) and acid-facing non-His positions (CB within 7 A of a target Asp/Glu carboxylate O)."""
    tgt = aa[aa.chain_id == "A"]; bnd = aa[aa.chain_id == "B"]
    acidO = tgt[((tgt.res_name == "ASP") & np.isin(tgt.atom_name, ["OD1", "OD2"])) | ((tgt.res_name == "GLU") & np.isin(tgt.atom_name, ["OE1", "OE2"]))].coord
    gate, acid_facing = [], []
    for rid in np.unique(bnd.res_id):
        r = bnd[bnd.res_id == rid]; name = r.res_name[0]
        d = np.linalg.norm(r.coord[:, None, :] - tgt.coord[None, :, :], axis=2).min()
        if d > 5.0: continue
        if name == "HIS": gate.append(int(rid)); continue
        cb = r.coord[r.atom_name == "CB"]; cb = cb[0] if len(cb) else r.coord[r.atom_name == "CA"][0]
        if len(acidO) and np.linalg.norm(acidO - cb, axis=1).min() <= 7.0 and name not in ("GLY", "PRO", "CYS"):
            acid_facing.append((float(np.linalg.norm(acidO - cb, axis=1).min()), int(rid)))
    return gate, [rid for _, rid in sorted(acid_facing)]

def main(pdb, outdir, sps=3):
    name = os.path.basename(pdb)
    for suf in ("_m1_relaxed.pdb", "_relaxed.pdb", ".pdb"):
        if name.endswith(suf): name = name[:-len(suf)]; break
    os.makedirs(outdir, exist_ok=True)
    aa = load(pdb); gate, facing = interface_info(aa); bnd = aa[aa.chain_id == "B"]
    seed_seq = "".join(ONE.get(n, "X") for n in bnd.res_name[bs.get_residue_starts(bnd)])
    print(name, "binder len", len(seed_seq), "gate His", gate, "acid-facing candidates", facing[:6], flush=True)
    engine = PottsMPNNPHEngine(checkpoint_path=str(CKPT), extended_vocab="v6", out_directory=None, write_fasta=False, write_structures=False)
    common = dict(method="block_descent", backend="potts", temperature=0.05, samples_per_site=sps, block_size=3, seed_source="native", dep_map={"HIS-P": ["HIS-S"]},
                  forbidden_tokens=["HIS-A", "ASP-A", "GLU-A", "UNK"], repetitive_window_parents=["ARG", "LYS", "HIS", "ASP", "GLU"], repetitive_window_radius=2, repetitive_window_weight=1.0,
                  neighbour_k=16, max_mutations=20, record_trajectory=False)
    crits, fam = [], []
    for lam in LAMBDAS:
        if gate:
            crits.append(PHDesignCriteria(**common, combined_lambda=lam, center_types=["HIS-P"] * len(gate[:5]), explicit_centers=[dict(res_id=int(r), protonation_type="HIS-P") for r in gate[:5]], placement_by="scan_potts")); fam.append(("keep", lam))
            extra = [r for r in facing if r not in gate][:2]
            if extra:
                pins = (gate[:4] + extra)[:5]
                crits.append(PHDesignCriteria(**common, combined_lambda=lam, center_types=["HIS-P"] * len(pins), explicit_centers=[dict(res_id=int(r), protonation_type="HIS-P") for r in pins], placement_by="scan_potts")); fam.append(("extra", lam))
        crits.append(PHDesignCriteria(**common, combined_lambda=lam, center_types=["HIS-P"] * 3, placement_region=["interface"], placement_by="scan_potts")); fam.append(("scan", lam))
    rows, seen = [], set()
    for crit, (f, lam) in zip(crits, fam):
        try: ds = engine.run_ph_redesign(atom_array=aa, binder_chain="B", criteria_list=[crit], seed=0, n_jobs=int(os.environ.get("NJOBS", "4")))
        except Exception as e: print("FAIL", f, lam, repr(e)[:200], flush=True); continue
        for d in ds:
            seq = d.canonical_sequence
            if seq in seen or seq == seed_seq: continue
            seen.add(seq)
            rows.append(dict(name=name, parent_pdb=os.path.abspath(pdb), family=f, lam=lam, seq=seq, n_mut=sum(a != b for a, b in zip(seq, seed_seq)), n_centres=getattr(d, "n_centers", ""),
                             centres=";".join(f"{r}:{t}" for r, t in zip(getattr(d, "center_res_ids", []), getattr(d, "center_protonation_types", []))),
                             potts_energy=d.final_potts_energy, selective_energy=d.selective_energy, global_dH=d.global_protonation_dH, ext_tokens=" ".join(d.extended_tokens[:0])))
        print(f, lam, "->", len(rows), "unique designs so far", flush=True)
    if rows:
        with open(f"{outdir}/{name}.tsv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
        with open(f"{outdir}/{name}.fasta", "w") as fh:
            for i, r in enumerate(rows): fh.write(f">{name}|pp{i:03d}|{r['family']}|lam{r['lam']}\n{r['seq']}\n")
    print("done", name, len(rows))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)

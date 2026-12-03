"""Round-2 helpers: interface classification, His-biased MPNN sampling, AF2 complex prediction (BindCraft-style)."""
import os, sys, re, glob
import numpy as np
from Bio import PDB
import warnings; warnings.filterwarnings("ignore")
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
AF_PARAMS = "/gpfs/gibbs/data/alphafold-2.3"
ACID_O = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
BASE_N = {"LYS": ("NZ",), "ARG": ("NH1", "NH2", "NE")}
ONE = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
       "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}

def load_complex(pdb):
    m = PDB.PDBParser(QUIET=True).get_structure("x", pdb)[0]
    return m["A"], m["B"]

def classify_interface(pdb, iface_cut=5.0, reach=7.0):
    """Per binder position: does it touch the target (<=iface_cut A), and does it face a target carboxylate / cation?
    kind = acid (His can pair with Asp/Glu) | base (near Lys/Arg: no His, no Asp/Glu) | mixed | neutral."""
    T, B = load_complex(pdb)
    tres = [r for r in T if r.id[0] == ' ']; bres = [r for r in B if r.id[0] == ' ']
    ns = PDB.NeighborSearch([a for r in tres for a in r])
    acidO = np.array([a.coord for r in tres if r.get_resname() in ACID_O for a in r if a.get_id() in ACID_O[r.get_resname()]] or [[1e3]*3])
    baseN = np.array([a.coord for r in tres if r.get_resname() in BASE_N for a in r if a.get_id() in BASE_N[r.get_resname()]] or [[1e3]*3])
    rows = []
    for i, r in enumerate(bres):
        cb = (r["CB"] if "CB" in r else r["CA"]).coord
        touch = any(ns.search(a.coord, iface_cut) for a in r)
        da = np.linalg.norm(acidO - cb, axis=1).min(); db = np.linalg.norm(baseN - cb, axis=1).min()
        a_, b_ = da <= reach, db <= reach
        kind = "mixed" if (a_ and b_) else "acid" if a_ else "base" if b_ else "neutral"
        rows.append(dict(i=i, num=r.id[1], aa=ONE.get(r.get_resname(), "X"), touch=touch, kind=kind, da=da, db=db))
    return rows, len(tres)

def mpnn_sample(pdb, n=30, temp=0.2, hbias=2.0, weights="soluble", seed=None):
    """Redesign only interface positions of chain B; fix everything else. His biased up where the binder faces a target acid;
    Lys/Arg removed there (they would form pH-independent salt bridges); His/Asp/Glu removed where it faces a target cation."""
    from colabdesign.mpnn import mk_mpnn_model
    from colabdesign.af.alphafold.common import residue_constants
    aa = residue_constants.restype_order
    rows, LA = classify_interface(pdb)
    design = [r for r in rows if r["touch"]]
    fixed = [r["num"] for r in rows if not r["touch"]]
    if os.environ.get("FIXHIS", "0") == "1":     # round 3: keep the seed's gating His, redesign the rest of the interface around them
        fixed += [r["num"] for r in rows if r["touch"] and r["kind"] == "acid" and r["aa"] == "H"]
        design = [r for r in design if not (r["kind"] == "acid" and r["aa"] == "H")]
    m = mk_mpnn_model(backbone_noise=0.0, model_name="v_48_020", weights=weights, seed=seed)
    spec = "A" + ("," + ",".join(f"B{x}" for x in fixed) if fixed else "")
    m.prep_inputs(pdb_filename=pdb, chain="A,B", fix_pos=spec, rm_aa="C")
    bias = m._inputs["bias"]
    for r in design:
        p = LA + r["i"]
        if r["kind"] == "acid":
            bias[p, aa["H"]] += hbias; bias[p, aa["K"]] -= 1e6; bias[p, aa["R"]] -= 1e6
        elif r["kind"] == "base":
            for x in "HDE": bias[p, aa[x]] -= 1e6
        elif r["kind"] == "mixed":
            bias[p, aa["H"]] -= 1e6
    out = m.sample(temperature=temp, num=1, batch=n)
    L = len(rows)
    return [dict(seq=s[-L:], score=float(sc)) for s, sc in zip(out["seq"], out["score"])], rows

def his_stats(seq, rows):
    """His at designed positions facing a target acid (intended gate) and His anywhere."""
    acid = sum(1 for r in rows if r["touch"] and r["kind"] == "acid" and seq[r["i"]] == "H")
    return acid, seq.count("H")

def make_af_model(target_pdb, binder_len, recycles=3):
    from colabdesign import mk_afdesign_model
    m = mk_afdesign_model(protocol="binder", num_recycles=recycles, data_dir=AF_PARAMS, use_multimer=False,
                          use_initial_guess=False, use_initial_atom_pos=False)
    m.prep_inputs(pdb_filename=target_pdb, chain="A", binder_len=binder_len, rm_target_seq=False, rm_target_sc=False)
    return m

def predict(m, seq, prefix, models=(0, 1), recycles=3):
    res = {}
    for k in models:
        m.predict(seq=seq, models=[k], num_recycles=recycles, verbose=False)
        m.save_pdb(f"{prefix}_m{k+1}.pdb")
        lg = m.aux["log"]
        res[k + 1] = dict(plddt=float(lg["plddt"]), ptm=float(lg["ptm"]), i_ptm=float(lg["i_ptm"]), pae=float(lg["pae"]), i_pae=float(lg["i_pae"]))
    return res

def pose_rmsd(ref_pdb, pred_pdb):
    """Superpose on target CA (matched by order, common length), return binder CA RMSD: does the prediction keep the design pose?"""
    rt, rb = load_complex(ref_pdb); pt, pb = load_complex(pred_pdb)
    ca = lambda ch: [r["CA"] for r in ch if r.id[0] == ' ' and "CA" in r]
    a, b = ca(rt), ca(pt); n = min(len(a), len(b))
    sup = PDB.Superimposer(); sup.set_atoms(a[:n], b[:n]); sup.apply(list(pt.get_atoms()) + list(pb.get_atoms()))
    x, y = ca(rb), ca(pb); k = min(len(x), len(y))
    return float(np.sqrt(np.mean([(p.coord - q.coord) @ (p.coord - q.coord) for p, q in zip(x[:k], y[:k])])))

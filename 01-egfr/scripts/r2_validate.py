"""AF2 validation of shortlisted variants, beyond the single-model stage-1 check:
 (1) complex on FULL Domain III, human and mouse, all 5 AF2 models: mean/min i_pTM, mean i_pAE, pose consistency across models;
 (2) the binder ALONE (no target, no template): does it fold by itself, and into the same shape as in the complex?
usage: python r2_validate.py <shortlist.csv: backbone,variant,seq,pdb> <out.csv> [shard nshards] [models]"""
import sys, os, csv, collections, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import *
from colabdesign import mk_afdesign_model, clear_mem
from Bio import PDB
lst, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(lst)))
if len(sys.argv) > 4: k, n = int(sys.argv[3]), int(sys.argv[4]); rows = rows[k::n]
MODELS = tuple(range(int(sys.argv[5]))) if len(sys.argv) > 5 else (0, 1, 2, 3, 4)
SC = f"{E}/round2/validate"; HUMAN = f"{E}/data/EGFR_D3_306-484.pdb"; MOUSE = f"{E}/data/EGFR_D3_306-484_mouse.pdb"
cols = ["backbone", "variant", "h_i_ptm_mean", "h_i_ptm_min", "h_i_pae_mean", "h_plddt_mean", "h_rmsd_max", "m_i_ptm_mean", "m_i_ptm_min", "m_i_pae_mean", "m_rmsd_max", "mono_plddt", "mono_rmsd"]
done = set()
if os.path.exists(out): done = {(r["backbone"], r["variant"]) for r in csv.DictReader(open(out))}
else: csv.writer(open(out, "w")).writerow(cols)
def run_complex(af, seq, pre, ref):
    r = {"i_ptm": [], "i_pae": [], "plddt": [], "rmsd": []}
    for kk in MODELS:
        af.predict(seq=seq, models=[kk], num_recycles=3, verbose=False); af.save_pdb(f"{pre}_m{kk+1}.pdb"); lg = af.aux["log"]
        r["i_ptm"].append(float(lg["i_ptm"])); r["i_pae"].append(float(lg["i_pae"])); r["plddt"].append(float(lg["plddt"])); r["rmsd"].append(pose_rmsd(ref, f"{pre}_m{kk+1}.pdb"))
        os.remove(f"{pre}_m{kk+1}.pdb")
    return r
def binder_ca(pdb, chain):
    s = PDB.PDBParser(QUIET=True).get_structure("x", pdb)[0]; return [r["CA"] for r in s[chain] if r.id[0] == ' ' and "CA" in r]
bylen = collections.defaultdict(list)
for r in rows:
    if (r["backbone"], r["variant"]) not in done: bylen[len(r["seq"])].append(r)
for L, rs in bylen.items():
    res = {}
    for sp, tgt in (("h", HUMAN), ("m", MOUSE)):
        clear_mem(); af = make_af_model(tgt, L)
        for r in rs: res[(r["backbone"], r["variant"], sp)] = run_complex(af, r["seq"], f"{SC}/tmp_{os.getpid()}", r["pdb"])
    clear_mem(); mono = mk_afdesign_model(protocol="hallucination", use_templates=False, initial_guess=False, use_initial_atom_pos=False, num_recycles=3, data_dir=AF_PARAMS, use_multimer=False); mono.prep_inputs(length=L)
    for r in rs:
        mono.predict(seq=r["seq"], models=[0, 1], num_recycles=3, verbose=False); mono.save_pdb(f"{SC}/mono_{os.getpid()}.pdb"); pl = float(mono.aux["log"]["plddt"])
        a, b = binder_ca(f"{SC}/mono_{os.getpid()}.pdb", "A"), binder_ca(r["pdb"], "B"); mr = ""
        if len(a) == len(b):
            sup = PDB.Superimposer(); sup.set_atoms(b, a); mr = round(float(sup.rms), 2)
        os.remove(f"{SC}/mono_{os.getpid()}.pdb")
        H, M = res[(r["backbone"], r["variant"], "h")], res[(r["backbone"], r["variant"], "m")]
        csv.writer(open(out, "a")).writerow([r["backbone"], r["variant"], round(np.mean(H["i_ptm"]), 3), round(min(H["i_ptm"]), 3), round(np.mean(H["i_pae"]), 3), round(np.mean(H["plddt"]), 3), round(max(H["rmsd"]), 2),
            round(np.mean(M["i_ptm"]), 3), round(min(M["i_ptm"]), 3), round(np.mean(M["i_pae"]), 3), round(max(M["rmsd"]), 2), round(pl, 3), mr])
    print("validated length", L, len(rs), "variants", flush=True)

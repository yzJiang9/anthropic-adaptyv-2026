"""Forced two-state Rosetta interface energy for pH gating.
neutral: interface His forced to HIS or HIS_D (best of the two);  protonated: forced to HIS_P (+1). Rosetta's own pH mode did NOT give a clean switch in testing, so states are set by hand.
ddG_pH = dG(protonated) - dG(neutral): NEGATIVE = binding gets stronger when His is protonated (pH 6.5). Units: Rosetta REU.
Also geometry: His ring N within 4 A of a target carboxylate O; pH-independent salt bridges within 4 A.
usage: python r2_phscore.py <list.txt> <out.csv> [shard nshards]   (list = one complex PDB path per line)"""
import sys, os, csv, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
from r2lib import load_complex, ACID_O, BASE_N
import pyrosetta as pr
from pyrosetta import rosetta
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
SEED = int(os.environ.get("SEED", "11"))
pr.init("-run:constant_seed -run:jran %d -ignore_unrecognized_res -ignore_zero_occupancy -mute all -corrections::beta_nov16 true -relax:default_repeats 1 -ex1 -ex2 -use_input_sc -pH:pH_mode -pH:value_pH 7.4" % SEED)   # pH mode only needed so the HIS_P residue type is loaded; states are forced explicitly
SF = pr.get_fa_scorefxn()

from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.protocols.relax import FastRelax
RELAXED = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib/relaxed_s%d" % SEED; os.makedirs(RELAXED, exist_ok=True)

def relax(pdb):
    """Same protocol as BindCraft's pr_relax (FastRelax, 200 iterations, constrained to start coordinates). AF2 output is clashed and must be relaxed first."""
    out = os.path.join(RELAXED, os.path.basename(os.path.dirname(pdb)) + "__" + os.path.basename(pdb).replace(".pdb", "_relaxed.pdb"))   # backbone dir + variant: variant names repeat across backbones
    if os.path.exists(out): return out
    pose = pr.pose_from_pdb(pdb)
    mm = MoveMap(); mm.set_chi(True); mm.set_bb(True); mm.set_jump(False)
    fr = FastRelax(); fr.set_scorefxn(SF); fr.set_movemap(mm); fr.max_iter(200)
    fr.min_type("lbfgs_armijo_nonmonotone"); fr.constrain_relax_to_start_coords(True); fr.apply(pose)
    pose.dump_pdb(out); return out

def geo(pdb):
    T, B = load_complex(pdb); tres = [r for r in T if r.id[0] == ' ']
    acidO = [a.coord for r in tres if r.get_resname() in ACID_O for a in r if a.get_id() in ACID_O[r.get_resname()]]
    baseN = [a.coord for r in tres if r.get_resname() in BASE_N for a in r if a.get_id() in BASE_N[r.get_resname()]]
    tall = np.array([a.coord for r in tres for a in r])
    near = lambda c, pts, d: len(pts) and np.linalg.norm(np.array(pts) - c, axis=1).min() < d
    gate, his_acid, salt = [], 0, 0
    for r in B:
        if r.id[0] != ' ': continue
        rn = r.get_resname()
        if rn == "HIS":
            if min(np.linalg.norm(tall - a.coord, axis=1).min() for a in r) < 5.0: gate.append(r.id[1])
            if any(near(a.coord, acidO, 4.0) for a in r if a.get_id() in ("ND1", "NE2")): his_acid += 1
        elif rn in ("ASP", "GLU"):
            if any(near(a.coord, baseN, 4.0) for a in r if a.get_id() in ACID_O[rn]): salt += 1
        elif rn in ("LYS", "ARG"):
            if any(near(a.coord, acidO, 4.0) for a in r if a.get_id() in BASE_N[rn]): salt += 1
    return gate, his_acid, salt

def set_type(pose, i, name):
    new = rosetta.core.conformation.ResidueFactory.create_residue(pose.residue_type_set_for_pose().name_map(name))
    rosetta.core.conformation.copy_residue_coordinates_and_rebuild_missing_atoms(pose.residue(i), new, pose.conformation())
    pose.replace_residue(i, new, False)

NREP = int(os.environ.get("NREP", "1"))
def dG_state(pose0, his, name):
    """Force every interface His to residue type `name` (HIS / HIS_D neutral, HIS_P +1) and freeze it; repack neighbours within 10 A, NREP independent packs.
    The packer is stochastic and a single pack can land >5 REU above the best minimum, so the state energy is the LOWEST of NREP packs (mean also returned)."""
    base = pose0.clone()
    for i in his: set_type(base, i, name)
    shell = set()
    for i in his:
        for j in range(1, base.size() + 1):
            if base.residue(j).nbr_atom_xyz().distance(base.residue(i).nbr_atom_xyz()) <= 10.0: shell.add(j)
    vals = []
    for _ in range(NREP):
        p = base.clone(); task = pr.standard_packer_task(p); task.restrict_to_repacking()
        for j in range(1, p.size() + 1):
            if j not in shell or j in his: task.nonconst_residue_task(j).prevent_repacking()
        rosetta.core.pack.pack_rotamers(p, SF, task)
        iam = InterfaceAnalyzerMover(); iam.set_interface("A_B"); iam.set_scorefunction(SF)
        iam.set_pack_separated(True); iam.set_compute_packstat(False); iam.apply(p); vals.append(float(iam.get_interface_dG()))
    return vals

def score(pdb):
    pdb = relax(pdb)
    gate, his_acid, salt = geo(pdb)
    row = dict(pdb=pdb, n_gate_his=len(gate), his_acid_contacts=his_acid, salt_pH_indep=salt)
    if not gate: return dict(row, dG_neutral="", dG_prot="", ddG_pH="", ddG_mean="", dG_n_spread="", dG_p_spread="")
    pose = pr.pose_from_pdb(pdb)
    idx = [pose.pdb_info().pdb2pose("B", n) for n in gate]
    n1, n2, pr_ = dG_state(pose, idx, "HIS"), dG_state(pose, idx, "HIS_D"), dG_state(pose, idx, "HIS_P")
    neut = n1 + n2                                   # best of the two neutral tautomers, over all packs
    dn, dp = min(neut), min(pr_)
    mn = min(sum(n1) / len(n1), sum(n2) / len(n2)); mp = sum(pr_) / len(pr_)
    return dict(row, dG_neutral=round(dn, 2), dG_prot=round(dp, 2), ddG_pH=round(dp - dn, 2), ddG_mean=round(mp - mn, 2),
                dG_n_spread=round(max(neut) - min(neut), 2), dG_p_spread=round(max(pr_) - min(pr_), 2))

if __name__ == "__main__":
    paths = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    if len(sys.argv) > 4: k, n = int(sys.argv[3]), int(sys.argv[4]); paths = paths[k::n]
    out = sys.argv[2]; cols = ["pdb", "n_gate_his", "his_acid_contacts", "salt_pH_indep", "dG_neutral", "dG_prot", "ddG_pH", "ddG_mean", "dG_n_spread", "dG_p_spread"]
    done = set(r["pdb"] for r in csv.DictReader(open(out))) if os.path.exists(out) else set()
    if not os.path.exists(out): csv.writer(open(out, "w")).writerow(cols)
    for p in paths:
        if p in done: continue
        try: r = score(p)
        except Exception as e: print("FAIL", p, e, flush=True); continue
        csv.DictWriter(open(out, "a"), fieldnames=cols).writerow(r); print(os.path.basename(p), r["n_gate_his"], r["ddG_pH"], flush=True)

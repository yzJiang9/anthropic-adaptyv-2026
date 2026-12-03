"""Computational His knock-out control for the pH-gating hypothesis (Rosetta, relaxed complexes: chain A target, chain B binder).
For every interface His of the binder (within 5 A of the target) it computes the interface dG (lowest of NREP packs, same shell/packing protocol as r2_phscore.py) for
  neutral   all gate His forced neutral (best of HIS / HIS_D)
  prot      all gate His forced HIS_P (+1)
  ko_all    all gate His -> Ala
  ko_<pos>  that single His -> Ala, the others neutral (best of all-HIS / all-HIS_D)
Reading (REU, negative dG = stronger binding):
  neutral_contrib = dG_neutral - dG_ko_all   (< 0: the neutral His still helps binding at pH 7.4, i.e. NOT gated by protonation)
  prot_contrib    = dG_prot    - dG_ko_all   (< 0: the protonated His helps binding; pH-gate pattern needs prot_contrib <= -2 and neutral_contrib >= -2)
Caveats: fixed backbone, His->Ala also opens a cavity (biases toward 'His needed'); no pKa shifts; one relaxation per pose.
usage: python r3_hisko.py <list.txt (one relaxed complex pdb per line)> <out.csv> [shard nshards]   env: NREP (default 5), SEED"""
import sys, os, csv, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
from r2lib import load_complex
import pyrosetta as pr
from pyrosetta import rosetta
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
pr.init("-run:constant_seed -run:jran %d -ignore_unrecognized_res -ignore_zero_occupancy -mute all -corrections::beta_nov16 true -ex1 -ex2 -use_input_sc -pH:pH_mode -pH:value_pH 7.4" % int(os.environ.get("SEED", "31")))
SF = pr.get_fa_scorefxn(); NREP = int(os.environ.get("NREP", "5"))

def gate_his(pdb):
    T, B = load_complex(pdb); tall = np.array([a.coord for r in T if r.id[0] == ' ' for a in r])
    return [r.id[1] for r in B if r.id[0] == ' ' and r.get_resname() == "HIS" and min(np.linalg.norm(tall - a.coord, axis=1).min() for a in r) < 5.0]

def set_type(pose, i, name):
    new = rosetta.core.conformation.ResidueFactory.create_residue(pose.residue_type_set_for_pose().name_map(name))
    rosetta.core.conformation.copy_residue_coordinates_and_rebuild_missing_atoms(pose.residue(i), new, pose.conformation())
    pose.replace_residue(i, new, False)

def dG(pose0, types, shell_of):
    """types: {pose index: residue type name}; shell = residues within 10 A of any index in shell_of; the mutated positions stay frozen."""
    base = pose0.clone()
    for i, t in types.items(): set_type(base, i, t)
    shell = {j for i in shell_of for j in range(1, base.size() + 1) if base.residue(j).nbr_atom_xyz().distance(base.residue(i).nbr_atom_xyz()) <= 10.0}
    vals = []
    for _ in range(NREP):
        p = base.clone(); task = pr.standard_packer_task(p); task.restrict_to_repacking()
        for j in range(1, p.size() + 1):
            if j not in shell or j in types: task.nonconst_residue_task(j).prevent_repacking()
        rosetta.core.pack.pack_rotamers(p, SF, task)
        iam = InterfaceAnalyzerMover(); iam.set_interface("A_B"); iam.set_scorefunction(SF); iam.set_pack_separated(True); iam.set_compute_packstat(False); iam.apply(p); vals.append(float(iam.get_interface_dG()))
    return min(vals)

def run(pdb):
    his = gate_his(pdb)
    if not his: return None
    pose = pr.pose_from_pdb(pdb); idx = {n: pose.pdb_info().pdb2pose("B", n) for n in his}; allp = list(idx.values())
    neutral = min(dG(pose, {i: t for i in allp}, allp) for t in ("HIS", "HIS_D"))
    prot = dG(pose, {i: "HIS_P" for i in allp}, allp)
    ko_all = dG(pose, {i: "ALA" for i in allp}, allp)
    per = {}
    for n, i in idx.items():
        per[n] = min(dG(pose, {**{j: t for j in allp if j != i}, i: "ALA"}, [i]) for t in ("HIS", "HIS_D"))
    return dict(pdb=pdb, n_gate_his=len(his), gate_his=";".join(map(str, his)), dG_neutral=round(neutral, 2), dG_prot=round(prot, 2), dG_ko_all=round(ko_all, 2),
                neutral_contrib=round(neutral - ko_all, 2), prot_contrib=round(prot - ko_all, 2), ddG_pH=round(prot - neutral, 2),
                per_his_ko_minus_neutral=";".join(f"H{n}:{per[n] - neutral:+.1f}" for n in his))

if __name__ == "__main__":
    paths = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    if len(sys.argv) > 4: k, n = int(sys.argv[3]), int(sys.argv[4]); paths = paths[k::n]
    out = sys.argv[2]; cols = ["pdb", "n_gate_his", "gate_his", "dG_neutral", "dG_prot", "dG_ko_all", "neutral_contrib", "prot_contrib", "ddG_pH", "per_his_ko_minus_neutral"]
    done = {r["pdb"] for r in csv.DictReader(open(out))} if os.path.exists(out) else set()
    if not os.path.exists(out): csv.writer(open(out, "w")).writerow(cols)
    for p in paths:
        if p in done: continue
        try: r = run(p)
        except Exception as e: print("FAIL", p, e, flush=True); continue
        if r:
            with open(out, "a", newline="") as fh: csv.DictWriter(fh, fieldnames=cols).writerow(r)
            print(os.path.basename(p), r["n_gate_his"], r["ddG_pH"], r["neutral_contrib"], r["prot_contrib"], flush=True)

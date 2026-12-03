"""Tier-D part A: Monte-Carlo rigid-body docking of ideal His helices (HIS_P) onto the EGFR Domain III acidic cluster with ambiguous N...O restraints.
usage: python r3d_dock.py <helices.tsv> <cluster A|B> <outdir> <shard> <nshards> [ntraj=20] [keep=4]      env SEED
For every (helix, trajectory): random placement above the cluster -> rigid-body MC with ramped fa_rep and the restraints (jump + His chi) -> 3 rounds pack/min (helix + target
shell within 8 A, jump + chi) with the full score function -> unrestrained interface analysis. One CSV row per trajectory; the best `keep` poses per helix are written as PDB
(chain A target, chain B helix). Ranking key: salt bridges (N...O <= 3.3 A) then protonated-state interface dG, glycan-core distance >= 3.0 A required for 'ok'."""
import sys, os, csv, math, time, zlib, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3d_lib as L
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.protocols.minimization_packing import MinMover
from pyrosetta.rosetta.protocols.moves import MonteCarlo
from pyrosetta.rosetta.protocols.rigid import RigidBodyPerturbMover
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
pr, R, SF = L.pr, L.R, L.SF

def shell(pose, helix_idx, cut=8.0):
    out = set()
    for j in range(1, pose.size() + 1):
        if j in helix_idx: continue
        if min(pose.residue(j).nbr_atom_xyz().distance(pose.residue(i).nbr_atom_xyz()) for i in helix_idx) <= cut + 4.0: out.add(j)
    return sorted(out)

def make_mm(pose, chi_res):
    mm = MoveMap(); mm.set_bb(False); mm.set_jump(1, True)
    for i in chi_res: mm.set_chi(i, True)
    return mm

def dock_one(tpose, hseq, his_pos, cluster, rng, tag, outpdb=None):
    nums = L.CLUSTERS[cluster]; carb = L.carboxylate_atoms(tpose, nums)
    cen = np.mean([L.xyz(tpose.residue(ci).xyz(o)) for _, ci, oo in carb for o in oo], axis=0)
    nrm = L.surface_normal(tpose, cen)
    hpose = L.build_helix(hseq); nT = tpose.size(); hn = hpose.size()
    hp = L.place_helix(hpose, his_pos, cen, nrm, rng)
    pose = L.combine(tpose, hp); helix_idx = list(range(nT + 1, nT + hn + 1)); his_idx = [nT + p for p in his_pos]
    L.add_ambiguous_constraints(pose, carb, his_idx)
    # ---- stage 1: rigid-body MC with ramped repulsion; His chi free
    sfd = pr.ScoreFunction(); sfd.set_weight(R.core.scoring.fa_atr, 1.0); sfd.set_weight(R.core.scoring.fa_elec, 0.3)
    sfd.set_weight(R.core.scoring.atom_pair_constraint, 3.0)
    mm = make_mm(pose, his_idx)
    pert = RigidBodyPerturbMover(1, 2.5, 0.8)
    for rep in (0.02, 0.06, 0.15, 0.3, 0.55):
        sfd.set_weight(R.core.scoring.fa_rep, rep)
        mn = MinMover(mm, sfd, "lbfgs_armijo_nonmonotone", 0.01, True); mn.apply(pose)
        mc = MonteCarlo(pose, sfd, 0.8)
        for _ in range(15):
            pert.apply(pose); mn.apply(pose); mc.boltzmann(pose)
        mc.recover_low(pose)
    gcore, gall = L.glycan_dist(pose, helix_idx)
    if gcore < 2.6: return None, dict(tag=tag, status="glycan_stage1", glycan_core=round(gcore, 2))
    # ---- stage 2: pack / min with the full score function and restraints
    sfc = SF.clone()
    sh = shell(pose, helix_idx); packres = sorted(set(sh) | set(helix_idx))
    for rnd, wc in enumerate((4.0, 3.0, 2.0)):
        sfc.set_weight(R.core.scoring.atom_pair_constraint, wc)
        task = pr.standard_packer_task(pose); task.restrict_to_repacking()
        for j in range(1, pose.size() + 1):
            if j not in packres: task.nonconst_residue_task(j).prevent_repacking()
        nm = R.utility.vector1_std_string(); nm.append("HIS"); nm.append("HIS_D")
        for j in his_idx: task.nonconst_residue_task(j).disable_restypes(nm)               # keep HIS_P (protonated) at the designed His
        R.core.pack.pack_rotamers(pose, sfc, task)
        mmf = make_mm(pose, packres); mn = MinMover(mmf, sfc, "lbfgs_armijo_nonmonotone", 0.001, True); mn.apply(pose)
    nsb_r = L.salt_bridges(pose, carb, his_idx, 3.3)[0]
    pose.remove_constraints()                                                              # final unrestrained minimisation (jump + chi)
    mmf = make_mm(pose, packres); MinMover(mmf, SF, "lbfgs_armijo_nonmonotone", 0.001, True).apply(pose)
    # ---- unrestrained evaluation
    for i in his_idx: assert pose.residue(i).type().name().startswith("HIS_P") or pose.residue(i).name() == "HIS_P", pose.residue(i).name()
    etot = float(SF(pose))
    iam = InterfaceAnalyzerMover("A_B"); iam.set_scorefunction(SF); iam.set_pack_separated(True); iam.set_compute_packstat(False); iam.apply(pose)
    dg, dsasa = float(iam.get_interface_dG()), float(iam.get_interface_delta_sasa())
    nsb, desc, mind = L.salt_bridges(pose, carb, his_idx, 3.3); nsb35, _, _ = L.salt_bridges(pose, carb, his_idx, 3.6)
    gcore, gall = L.glycan_dist(pose, helix_idx)
    tidx = list(range(1, nT + 1)); hp_ = L.hphob_polar(pose, helix_idx, tidx)
    cont = L.contact_residues(pose, helix_idx, tidx)
    nhis_c = sum(cont[i] for i in his_idx); ncont = sum(cont.values())
    row = dict(tag=tag, status="ok" if gcore >= 3.0 else "glycan_clash", n_sb_cst=nsb_r, E_total=round(etot, 1), dG_prot=round(dg, 2), dSASA=round(dsasa), n_sb=nsb, n_sb36=nsb35, sb=desc,
               mind=";".join(f"{c}:{d:.1f}" for c, d in mind.items()), n_his_contact=nhis_c, n_helix_contact=ncont, hphob_polar=hp_, glycan_core=round(gcore, 2), glycan_all=round(gall, 2))
    if outpdb:
        pose.dump_pdb(outpdb)
    return pose, row

def main():
    hel = list(csv.DictReader(open(sys.argv[1]), delimiter="\t")); cluster = sys.argv[2]; outd = sys.argv[3]
    k, n = int(sys.argv[4]), int(sys.argv[5]); ntraj = int(sys.argv[6]) if len(sys.argv) > 6 else 20; keep = int(sys.argv[7]) if len(sys.argv) > 7 else 4
    os.makedirs(f"{outd}/pdb", exist_ok=True); seed = int(os.environ.get("SEED", "31")); tpose = L.load_target()
    csvp = f"{outd}/dock_{cluster}_{k}.csv"; cols = ["helix", "cluster", "traj", "status", "E_total", "dG_prot", "dSASA", "n_sb_cst", "n_sb", "n_sb36", "sb", "mind", "n_his_contact", "n_helix_contact",
                                                    "hphob_polar", "glycan_core", "glycan_all", "pdb", "sec"]
    done = set()
    if os.path.exists(csvp): done = {(r["helix"], r["traj"]) for r in csv.DictReader(open(csvp))}
    else: csv.writer(open(csvp, "w")).writerow(cols)
    for hrow in hel[k::n]:
        hid, hseq = hrow["id"], hrow["seq"]; his_pos = [int(x) for x in hrow["his"].split(",")]
        rng = np.random.default_rng(zlib.crc32(f'{hid}|{cluster}|{seed}'.encode())); best = []
        for t in range(ntraj):
            if (hid, str(t)) in done: continue
            t0 = time.time(); tmp = f"{outd}/pdb/tmp_{cluster}_{hid}_{t}.pdb"
            try: pose, row = dock_one(tpose, hseq, his_pos, cluster, rng, f"{hid}_{cluster}_{t}", tmp)
            except Exception as e: print("FAIL", hid, cluster, t, repr(e)[:200], flush=True); continue
            row.update(helix=hid, cluster=cluster, traj=t, sec=round(time.time() - t0, 1)); row.setdefault("pdb", "")
            keepit = row["status"] == "ok"
            if keepit:
                best.append((-row["n_sb"], row["dG_prot"], t, tmp)); best.sort()
                for b in best[keep:]:
                    if os.path.exists(b[3]): os.remove(b[3])
                best = best[:keep]
                if (-row["n_sb"], row["dG_prot"], t, tmp) in best: row["pdb"] = f"{outd}/pdb/{cluster}_{hid}_{t}.pdb"
            elif os.path.exists(tmp): os.remove(tmp)
            with open(csvp, "a", newline="") as fh: csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore").writerow(row)
            print(hid, cluster, t, row["status"], row.get("n_sb"), row.get("dG_prot"), row.get("sb", ""), row["sec"], flush=True)
        for b in best:                                                 # finalise names (tmp -> kept)
            if os.path.exists(b[3]): os.replace(b[3], b[3].replace("tmp_", "").replace(f"{cluster}_{hid}_{b[2]}", f"{cluster}_{hid}_{b[2]}"))
if __name__ == "__main__": main()

"""Tier-D: thread MPNN sequences onto grafted complexes (fixed backbone), HIS_P at the docked His, repack (binder + target shell), chi minimisation, then the pipeline pH metric
(scripts/r3b_metric.py) on the resulting complex. Independent of AF2: tells whether the grafted bundle keeps the docked-helix selectivity at the design pose.
usage: python r3d_thread.py <variants.tsv (name,vid,seq,parent_pdb,...)> <outdir> [shard nshards]      env NREP (metric packs, default 3), PACKREP (default 3)"""
import sys, os, csv
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3_hisko as h
import r3b_metric as M
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.protocols.minimization_packing import MinMover
pr, R, SF = h.pr, h.pr.rosetta, h.SF
PACKREP = int(os.environ.get("PACKREP", "3"))

def thread(parent, seq, out_pdb):
    pose = pr.pose_from_pdb(parent); nB = len(seq)
    idx = [pose.pdb_info().pdb2pose("B", i + 1) for i in range(nB)]
    his_idx = []
    for i, a in zip(idx, seq):
        cur = pose.residue(i).name3()
        if a == "H":
            if cur != "HIS": MutateResidue(i, "HIS").apply(pose)
            h.set_type(pose, i, "HIS_P"); his_idx.append(i)
        elif R.core.chemical.oneletter_code_from_aa(pose.residue(i).aa()) != a: MutateResidue(i, {"A":"ALA","R":"ARG","N":"ASN","D":"ASP","C":"CYS","Q":"GLN","E":"GLU","G":"GLY","I":"ILE","L":"LEU","K":"LYS","M":"MET","F":"PHE","P":"PRO","S":"SER","T":"THR","W":"TRP","Y":"TYR","V":"VAL"}[a]).apply(pose)
    nA = pose.size() - nB
    shell = {j for j in range(1, pose.size() + 1) if min(pose.residue(j).nbr_atom_xyz().distance(pose.residue(i).nbr_atom_xyz()) for i in idx) <= 14.0}
    best = None
    nm = R.utility.vector1_std_string(); nm.append("HIS"); nm.append("HIS_D")
    for _ in range(PACKREP):
        p = pose.clone(); task = pr.standard_packer_task(p); task.restrict_to_repacking()
        for j in range(1, p.size() + 1):
            if j not in shell: task.nonconst_residue_task(j).prevent_repacking()
        for j in his_idx: task.nonconst_residue_task(j).disable_restypes(nm)
        R.core.pack.pack_rotamers(p, SF, task)
        mm = MoveMap(); mm.set_bb(False); mm.set_jump(False)
        for j in shell: mm.set_chi(j, True)
        MinMover(mm, SF, "lbfgs_armijo_nonmonotone", 0.001, True).apply(p)
        e = float(SF(p))
        if best is None or e < best[0]: best = (e, p)
    p = best[1]; p.dump_pdb(out_pdb); return out_pdb, best[0]

COLS = ["name", "vid", "seq", "threaded"] + [c for c in M.COLS if c != "pdb"]
if __name__ == "__main__":
    inp, outd = sys.argv[1], sys.argv[2]; os.makedirs(outd + "/pdb", exist_ok=True)
    rows = list(csv.DictReader(open(inp), delimiter="\t"))
    if len(sys.argv) > 4: k, n = int(sys.argv[3]), int(sys.argv[4]); rows = rows[k::n]; tag = f"_{k}"
    else: tag = ""
    out = f"{outd}/thread{tag}.csv"; done = {(r["name"], r["vid"]) for r in csv.DictReader(open(out))} if os.path.exists(out) else set()
    if not os.path.exists(out): csv.writer(open(out, "w")).writerow(COLS)
    for r in rows:
        if (r["name"], r["vid"]) in done: continue
        try:
            pdb, e = thread(r["parent_pdb"], r["seq"], f"{outd}/pdb/{r['name']}__{r['vid']}.pdb"); m = M.metric(pdb)
            if not m: print("noHis", r["name"], r["vid"], flush=True); continue
        except Exception as ex: print("FAIL", r["name"], r["vid"], repr(ex)[:200], flush=True); continue
        row = dict(name=r["name"], vid=r["vid"], seq=r["seq"], threaded=pdb, **{c: m[c] for c in M.COLS if c != "pdb"})
        with open(out, "a", newline="") as fh: csv.DictWriter(fh, fieldnames=COLS).writerow(row)
        print(r["name"], r["vid"], m["n_gate_his"], m["E0"], m["S_k05"], m["Eapp65_k05"], m["Eapp74_k05"], flush=True)

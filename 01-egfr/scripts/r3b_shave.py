"""Tier-B Rosetta design loop on one relaxed parent complex (chain A target, chain B binder; fixed backbone, repack only).
Phase A  raise the predicted pH selectivity S (scripts/r3b_metric.py) by
           - X -> His at binder interface positions facing a target carboxylate (new gate His),
           - removing anti-gate His (protonation weakens binding): His -> Ala / Ser.
         greedy, full metric per candidate (NREP packs), a move is accepted if S_k05 rises by >= 10 %.
Phase B  weaken the pH-independent baseline: interface non-His residues -> Ala, ranked by how much they weaken the neutral state (E0 only); a move is accepted only if the
         full S_k05 does not drop > 15 %; every accepted step is stored so that variants with different absolute binding levels (Eapp65) are available (hedge: the REU -> affinity mapping is unknown).
Why: under additive microstates S does not depend on E0 (it cancels), it depends on the number of essential His and their protonation contributions;
     baseline weakening only sets the absolute level at which pH 7.4 binding falls below detection while pH 6.5 binding stays above it.
Writes <outdir>/<parent>/steps.csv (step, phase, mutation list, sequence, metrics) and <outdir>/<parent>/step<NN>.pdb.
usage: python r3b_shave.py <parent relaxed pdb> <outdir> [max_A=6] [max_B=8]      env NREP (default 2), SEED"""
import sys, os, csv, math, itertools, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3_hisko as h
import r3b_metric as M
from r2lib import classify_interface
pr, SF, rosetta = h.pr, h.SF, h.rosetta
AA3 = {"A": "ALA", "S": "SER", "H": "HIS"}
THREE2ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HID": "H", "HIE": "H", "HIS_D": "H", "HIP": "H", "HIS_P": "H", "ILE": "I",
             "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

def v3(v): return [v.x, v.y, v.z]
def atoms_xyz(res): return np.array([v3(res.xyz(k)) for k in range(1, res.natoms() + 1)])

class Parent:
    def __init__(self, pdb):
        self.pose = pr.pose_from_pdb(pdb); p = self.pose
        self.B = [i for i in range(1, p.size() + 1) if p.pdb_info().chain(i) == "B"]; self.A = [i for i in range(1, p.size() + 1) if p.pdb_info().chain(i) == "A"]
        self.tgt = np.vstack([atoms_xyz(p.residue(i)) for i in self.A])
        pts = []
        for i in self.A:
            r = p.residue(i)
            if r.name3() in ("ASP", "GLU"):
                for nm in (("OD1", "OD2") if r.name3() == "ASP" else ("OE1", "OE2")): pts.append(v3(r.xyz(nm)))
        self.acidO = np.array(pts)

def mind(res, pts):
    xs = atoms_xyz(res)
    return float(np.linalg.norm(xs[:, None, :] - pts[None, :, :], axis=2).min())

def iface(P, pose):
    """binder positions (pose index) within 5 A of the target; acid-facing = CB within 7 A of a target carboxylate O (same rule as r2lib.classify_interface)."""
    out = []
    for i in P.B:
        r = pose.residue(i)
        if mind(r, P.tgt) <= 5.0:
            cb = np.array(v3(r.xyz("CB") if r.has("CB") else r.xyz("CA")))
            out.append(dict(i=i, aa=THREE2ONE.get(r.name3(), "X"), name=r.name(), acid=float(np.linalg.norm(P.acidO - cb, axis=1).min()) <= 7.0 if len(P.acidO) else False))
    return out

def gate_his_pose(P, pose, ifc):
    return [d["i"] for d in ifc if d["aa"] == "H"][:M.MAXHIS]

def repack_mut(P, pose, muts, tries=3):
    """apply {pose idx: type}, repack residues within 8 A of any mutated position (both chains), keep the lowest-total-energy of `tries` packs."""
    base = pose.clone()
    for i, t in muts.items(): h.set_type(base, i, t)
    shell = {j for i in muts for j in range(1, base.size() + 1) if base.residue(j).nbr_atom_xyz().distance(base.residue(i).nbr_atom_xyz()) <= 8.0}
    best = None
    for _ in range(tries):
        p = base.clone(); task = pr.standard_packer_task(p); task.restrict_to_repacking()
        for j in range(1, p.size() + 1):
            if j not in shell or j in muts: task.nonconst_residue_task(j).prevent_repacking()
        rosetta.core.pack.pack_rotamers(p, SF, task); e = SF(p)
        if best is None or e < best[0]: best = (e, p)
    return best[1]

def relax_local(P, pose, muts):
    """constrained FastRelax (1 repeat) with backbone + side chains free only within 8 A of the mutated positions: lets the backbone make room for a new His."""
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.protocols.relax import FastRelax
    p = pose.clone(); mm = MoveMap(); mm.set_bb(False); mm.set_chi(False); mm.set_jump(False)
    for j in range(1, p.size() + 1):
        if any(p.residue(j).nbr_atom_xyz().distance(p.residue(i).nbr_atom_xyz()) <= 8.0 for i in muts): mm.set_bb(j, True); mm.set_chi(j, True)
    fr = FastRelax(SF, 1); fr.set_movemap(mm); fr.max_iter(100); fr.min_type("lbfgs_armijo_nonmonotone"); fr.constrain_relax_to_start_coords(True); fr.apply(p)
    return p

def full_metric(P, pose):
    try: return _full_metric(P, pose)
    except (ZeroDivisionError, OverflowError, ValueError): return None

def _full_metric(P, pose):
    ifc = iface(P, pose); his = gate_his_pose(P, pose, ifc)
    if not his: return None
    E0 = min(h.dG(pose, {i: t for i in his}, his) for t in ("HIS", "HIS_D"))
    d = []
    for i in his:
        e = min(h.dG(pose, {**{j: t for j in his if j != i}, i: "HIS_P"}, [i]) for t in ("HIS", "HIS_D")) if len(his) > 1 else h.dG(pose, {i: "HIS_P"}, [i])
        d.append(e - E0)
    out = dict(his=his, d=d, E0=E0)
    for kappa, tag in ((1.0, "k1"), (0.5, "k05")):
        k6, k7 = M.apparent(E0, d, 6.5, kappa), M.apparent(E0, d, 7.4, kappa)
        out[f"S_{tag}"] = k6 / k7; out[f"Eapp65_{tag}"] = -(M.RT / kappa) * math.log(k6); out[f"Eapp74_{tag}"] = -(M.RT / kappa) * math.log(k7)
    return out

def seq_of(P, pose): return "".join(THREE2ONE.get(pose.residue(i).name3(), "X") for i in P.B)
def mutlist(P, pose0, pose):
    return ",".join(f"{THREE2ONE.get(pose0.residue(i).name3(), 'X')}{n + 1}{THREE2ONE.get(pose.residue(i).name3(), 'X')}" for n, i in enumerate(P.B) if pose0.residue(i).name3() != pose.residue(i).name3() and not (pose0.residue(i).name3().startswith("HI") and pose.residue(i).name3().startswith("HI")))

def main(pdb, outdir, maxA=6, maxB=8):
    name = os.path.basename(pdb).replace("_m1_relaxed.pdb", ""); od = f"{outdir}/{name}"; os.makedirs(od, exist_ok=True)
    P = Parent(pdb); pose0 = P.pose.clone(); cur = P.pose.clone(); rows = []
    def record(step, phase, move, pose, m):
        pose.dump_pdb(f"{od}/step{step:02d}.pdb")
        rows.append(dict(step=step, phase=phase, move=move, muts=mutlist(P, pose0, pose), seq=seq_of(P, pose), n_his=len(m["his"]), E0=round(m["E0"], 2), d=";".join(f"{x:+.1f}" for x in m["d"]),
                         S_k1=round(m["S_k1"], 2), S_k05=round(m["S_k05"], 2), Eapp65_k1=round(m["Eapp65_k1"], 2), Eapp74_k1=round(m["Eapp74_k1"], 2), Eapp65_k05=round(m["Eapp65_k05"], 2), Eapp74_k05=round(m["Eapp74_k05"], 2)))
        with open(f"{od}/steps.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(name[-30:], step, phase, move, "n_his", len(m["his"]), "E0 %.1f" % m["E0"], "S_k05 %.2f" % m["S_k05"], "Eapp65_k1 %.1f" % m["Eapp65_k1"], flush=True)
    m = full_metric(P, cur)
    if m is None: print("no gate His", name); return
    step = 0; record(step, "parent", "-", cur, m)
    # ---------------- phase A: raise S
    for _ in range(maxA):
        ifc = iface(P, cur); his = set(gate_his_pose(P, cur, ifc)); cands = []
        for i, dj in zip(m["his"], m["d"]):
            if dj > 0.5: cands += [({i: "ALA"}, f"rm_His{cur.pdb_info().number(i)}A"), ({i: "SER"}, f"rm_His{cur.pdb_info().number(i)}S")]
        if len(his) < M.MAXHIS:
            for d in ifc:
                if d["acid"] and d["aa"] not in ("H", "G", "P", "C") and d["i"] not in his: cands.append(({d["i"]: "HIS"}, f"add_His_{d['aa']}{cur.pdb_info().number(d['i'])}H"))
        best = None
        for muts, tag in cands:
            try:
                pose = repack_mut(P, cur, muts)
                if "add_His" in tag: pose = relax_local(P, pose, muts)
                mm = full_metric(P, pose)
            except Exception as e: print("skip", tag, e, flush=True); continue
            if mm and mm["S_k05"] >= 1.10 * m["S_k05"] and (best is None or mm["S_k05"] > best[0]["S_k05"]): best = (mm, pose, tag)
        if best is None: break
        m, cur, tag = best; step += 1; record(step, "A", tag, cur, m)
    # ---------------- phase B: shave the baseline
    target_stop = -24.0
    for _ in range(maxB):
        if m["Eapp65_k1"] >= target_stop: break
        ifc = iface(P, cur); his = set(gate_his_pose(P, cur, ifc)); rank = []
        for d in ifc:
            if d["aa"] in ("H", "G", "P", "C", "A") or d["i"] in his: continue
            try: pose = repack_mut(P, cur, {d["i"]: "ALA"}, tries=2)
            except Exception: continue
            E0 = min(h.dG(pose, {i: t for i in m["his"]}, m["his"]) for t in ("HIS", "HIS_D"))
            rank.append((E0 - m["E0"], d, pose))                 # > 0: neutral state binds weaker without this residue
        rank.sort(key=lambda x: -x[0]); acc = None
        for dE0, d, pose in rank[:6]:
            if dE0 < 1.0: break
            mm = full_metric(P, pose)
            if mm and mm["S_k05"] >= 0.85 * m["S_k05"]: acc = (mm, pose, f"shave_{d['aa']}{cur.pdb_info().number(d['i'])}A"); break
        if acc is None: break
        m, cur, tag = acc; step += 1; record(step, "B", tag, cur, m)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6, int(sys.argv[4]) if len(sys.argv) > 4 else 8)

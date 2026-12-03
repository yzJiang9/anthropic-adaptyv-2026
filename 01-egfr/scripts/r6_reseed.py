"""One extra independent relaxation + scoring of one candidate's own AF2 complex (same protocol as pool A seeds s21-s24 and pool B eval/evalseed):
constrained FastRelax (200 iterations, own random seed) -> predicted pH selectivity S / apparent energies (r3b_metric.metric, NREP packs per state) -> His->Ala knock-out contributions (r3_hisko.run).
Used for matched same-protocol parent/variant comparisons and for robust medians of the top candidates.
usage: python r6_reseed.py <tasks.tsv: key<TAB>start_pdb<TAB>seed> <line index>      env NREP (default 3)      -> round2/v3/reseed/<key>__s<seed>.csv"""
import sys, os, csv
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
key, start, seed = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip()][int(sys.argv[2])]
os.environ["SEED"] = seed; os.environ.setdefault("NREP", "3")
sys.path.insert(0, f"{E}/scripts")
import r3_hisko as h
import r3b_metric as M
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.protocols.relax import FastRelax
pr, SF = h.pr, h.SF
OUT = f"{E}/round2/v3/reseed"; RD = f"{E}/round2/v3/relaxed"; os.makedirs(OUT, exist_ok=True); os.makedirs(RD, exist_ok=True)
o = f"{RD}/{key}__s{seed}_relaxed.pdb"; res = f"{OUT}/{key}__s{seed}.csv"
if os.path.exists(res): sys.exit(0)
if not os.path.exists(o):
    pose = pr.pose_from_pdb(start); mm = MoveMap(); mm.set_chi(True); mm.set_bb(True); mm.set_jump(False)
    fr = FastRelax(); fr.set_scorefxn(SF); fr.set_movemap(mm); fr.max_iter(200); fr.min_type("lbfgs_armijo_nonmonotone"); fr.constrain_relax_to_start_coords(True); fr.apply(pose); pose.dump_pdb(o)
m = M.metric(o); ko = h.run(o) if m else None
cols = ["key", "seed", "relaxed"] + [c for c in M.COLS if c != "pdb"] + ["dG_ko_all", "neutral_contrib", "prot_contrib"]
row = dict(key=key, seed=seed, relaxed=o, **({c: m[c] for c in M.COLS if c != "pdb"} if m else {}), dG_ko_all=ko["dG_ko_all"] if ko else "", neutral_contrib=ko["neutral_contrib"] if ko else "", prot_contrib=ko["prot_contrib"] if ko else "")
with open(res, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=cols, restval=""); w.writeheader(); w.writerow(row)
print(key, seed, row.get("n_gate_his"), row.get("E0"), "S_k05", row.get("S_k05"), flush=True)

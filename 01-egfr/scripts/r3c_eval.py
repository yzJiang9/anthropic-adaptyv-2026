"""Rosetta evaluation of AF2-passed tier-B/C complexes: constrained FastRelax (pipeline protocol) -> predicted pH selectivity S (scripts/r3b_metric.py) + His->Ala knock-out contributions (scripts/r3_hisko.py).
Input: CSV from r3c_af2.py (columns name, vid, seq, passed, pdb); only passed=1 rows. Output: <out.csv> (name,vid,seq, metric columns). Run with the BindCraft module (CPU).
usage: python r3c_eval.py <af2 csv glob dir> <out.csv> [shard nshards]      env NREP (default 3)"""
import sys, os, csv, glob
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3_hisko as h
import r3b_metric as M
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.protocols.relax import FastRelax
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; pr, SF = h.pr, h.SF
indir, out = sys.argv[1], sys.argv[2]
SEEDTAG = os.environ.get("SEEDTAG", "")                       # e.g. "s21": independent relaxation of the same AF2 complex (different Rosetta seed); outputs go to evalseed_<tag>_*.csv
ONLY = {tuple(l.strip().split(",")[:2]) for l in open(os.environ["ONLY"]) if l.strip()} if os.environ.get("ONLY") else None
rows = [r for f in sorted(glob.glob(f"{indir}/af2*.csv")) for r in csv.DictReader(open(f)) if r["passed"] == "1" and r["pdb"]]
_done0 = {(r["name"], r["vid"]) for f in glob.glob(f"{indir}/eval_*.csv") for r in csv.DictReader(open(f))}
rows = [r for r in rows if (r["name"], r["vid"]) not in _done0] if not SEEDTAG else rows
if ONLY is not None: rows = [r for r in rows if (r["name"], r["vid"]) in ONLY]
if len(sys.argv) > 4: k, n = int(sys.argv[3]), int(sys.argv[4]); rows = rows[k::n]
RD = f"{E}/round2/tierC/relaxed"; os.makedirs(RD, exist_ok=True)
def relax(pdb, key):
    o = f"{RD}/{key}{'_' + SEEDTAG if SEEDTAG else ''}_relaxed.pdb"
    if os.path.exists(o): return o
    pose = pr.pose_from_pdb(pdb); mm = MoveMap(); mm.set_chi(True); mm.set_bb(True); mm.set_jump(False)
    fr = FastRelax(); fr.set_scorefxn(SF); fr.set_movemap(mm); fr.max_iter(200); fr.min_type("lbfgs_armijo_nonmonotone"); fr.constrain_relax_to_start_coords(True); fr.apply(pose); pose.dump_pdb(o); return o
cols = ["name", "vid", "seq", "h_i_ptm", "m_i_ptm", "relaxed"] + [c for c in M.COLS if c != "pdb"] + ["dG_ko_all", "neutral_contrib", "prot_contrib"]
done = {(r["name"], r["vid"]) for f in glob.glob(f"{indir}/eval_*.csv") for r in csv.DictReader(open(f))} if not SEEDTAG else set()      # any shard of any earlier run
if not os.path.exists(out): csv.writer(open(out, "w")).writerow(cols)
for r in rows:
    if (r["name"], r["vid"]) in done: continue
    try:
        rel = relax(r["pdb"], f"{r['name']}__{r['vid']}"); m = M.metric(rel)
        if not m: continue
        ko = h.run(rel)
        row = dict(name=r["name"], vid=r["vid"], seq=r["seq"], h_i_ptm=r["h_i_ptm"], m_i_ptm=r["m_i_ptm"], relaxed=rel, **{c: m[c] for c in M.COLS if c != "pdb"},
                   dG_ko_all=ko["dG_ko_all"] if ko else "", neutral_contrib=ko["neutral_contrib"] if ko else "", prot_contrib=ko["prot_contrib"] if ko else "")
    except Exception as e: print("FAIL", r["name"], r["vid"], repr(e)[:150], flush=True); continue
    with open(out, "a", newline="") as fh: csv.DictWriter(fh, fieldnames=cols).writerow(row)
    print(r["name"][-24:], r["vid"], row["n_gate_his"], row["E0"], "S_k05", row["S_k05"], flush=True)

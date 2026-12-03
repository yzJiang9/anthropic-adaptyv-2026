"""Fixed-backbone evaluation of candidate sequences: thread the sequence onto the parent's relaxed complex (chain B), repack the neighbourhood of every mutated position (best of 3 packs),
then the predicted pH selectivity S (r3b_shave.full_metric: E0, per-His single-protonation contributions, kappa 1 / 0.5) and the energy of the neutral state. This is the check that matches how
the Potts model designs (fixed backbone); AF2 re-prediction (r3c_af2.py) is the independent check.
usage: python r3c_thread.py <variants.tsv> <out.csv> [shard nshards]      env NREP (default 2), SEED"""
import sys, os, csv
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3b_shave as S
h = S.h; pr = S.pr
ONE2 = {v: k for k, v in S.THREE2ONE.items() if k in ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL")}
inp, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(inp), delimiter="\t"))
if len(sys.argv) > 4: k, n = int(sys.argv[3]), int(sys.argv[4]); rows = rows[k::n]
cols = ["name", "vid", "source", "seq", "n_mut", "n_his", "E0", "S_k05", "S_k1", "Eapp65_k1", "Eapp74_k1", "d_per_his", "pose"]
done = {(r["name"], r["vid"]) for r in csv.DictReader(open(out))} if os.path.exists(out) else set()
if not os.path.exists(out): csv.writer(open(out, "w")).writerow(cols)
PD = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/tierC/threaded"; os.makedirs(PD, exist_ok=True); cache = {}
for r in rows:
    if (r["name"], r["vid"]) in done: continue
    try:
        if r["parent_pdb"] not in cache: cache = {r["parent_pdb"]: S.Parent(r["parent_pdb"])}
        P = cache[r["parent_pdb"]]; pose0 = P.pose; pseq = S.seq_of(P, pose0)
        if len(pseq) != len(r["seq"]): print("length mismatch", r["name"], r["vid"]); continue
        muts = {P.B[i]: ONE2[b] for i, (a, b) in enumerate(zip(pseq, r["seq"])) if a != b}
        pose = S.repack_mut(P, pose0, muts, tries=3)
        m = S.full_metric(P, pose)
        if m is None: print("no gate His / clash", r["name"], r["vid"], flush=True); continue
        o = f"{PD}/{r['name']}__{r['vid']}.pdb"; pose.dump_pdb(o)
        row = dict(name=r["name"], vid=r["vid"], source=r.get("source", ""), seq=r["seq"], n_mut=len(muts), n_his=len(m["his"]), E0=round(m["E0"], 2), S_k05=round(m["S_k05"], 2), S_k1=round(m["S_k1"], 2),
                   Eapp65_k1=round(m["Eapp65_k1"], 2), Eapp74_k1=round(m["Eapp74_k1"], 2), d_per_his=";".join(f"{x:+.1f}" for x in m["d"]), pose=o)
    except Exception as e: print("FAIL", r["name"], r["vid"], repr(e)[:150], flush=True); continue
    with open(out, "a", newline="") as fh: csv.DictWriter(fh, fieldnames=cols).writerow(row)
    print(r["name"][-24:], r["vid"], "nmut", len(muts), "nHis", row["n_his"], "E0", row["E0"], "S_k05", row["S_k05"], "Eapp65", row["Eapp65_k1"], flush=True)

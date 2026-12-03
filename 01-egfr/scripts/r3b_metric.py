"""Predicted pH selectivity of a binder-target complex from forced His protonation states (Rosetta), used as the optimisation target for tier-B designs
(weak pH-independent baseline, strong His-dependent part).

Per relaxed complex (chain A target, chain B binder) with n interface His (within 5 A of the target; at most 5 are analysed):
  E0     interface dG, all gate His neutral (best of HIS / HIS_D, lowest of NREP packs)
  d_j    E(only His j protonated, others neutral) - E0   (< 0: protonating j strengthens binding)
  E_all  interface dG, all gate His protonated (HIS_P)        (cooperativity diagnostic: E_all - (E0 + sum d_j))
Thermodynamic linkage (free-binder protonation with intrinsic pKa, additive microstates):
  K_app(pH) = sum_s P_free(s | pH) * exp(-kappa * E_s / RT),   E_s = E0 + sum_{j in s} d_j
  S = K_app(6.5) / K_app(7.4)           predicted gain of apparent affinity at pH 6.5 over pH 7.4 (ceiling for n essential His: ~4.5^n at pKa 6.5)
  Eapp(pH) = -(RT/kappa) ln K_app       apparent interface energy in REU at that pH (more negative = tighter)
kappa converts REU to kcal/mol (unknown; 1.0 optimistic, 0.5 pessimistic). pKa_j = 6.5 for every His unless PKA env var is set.
Caveats: fixed backbone, no pKa shifts from the complex (PROPKA is a separate check), REU is not affinity; a diagnostic for RANKING variants only.
usage: python r3b_metric.py <list.txt of relaxed complexes> <out.csv> [shard nshards]     env NREP (default 3), SEED"""
import sys, os, csv, itertools, math, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3_hisko as h
RT = 0.593; PKA = float(os.environ.get("PKA", "6.5")); MAXHIS = 5

def apparent(E0, d, pH, kappa):
    f = 1.0 / (1.0 + 10 ** (pH - PKA)); tot = 0.0
    for s in itertools.product((0, 1), repeat=len(d)):
        p = 1.0; e = E0
        for sj, dj in zip(s, d):
            p *= f if sj else (1 - f); e += dj * sj
        tot += p * math.exp(-kappa * e / RT)
    return tot

def metric(pdb):
    his = h.gate_his(pdb)
    if not his: return None
    pose = h.pr.pose_from_pdb(pdb); idx = [h.pose_idx(pose, n) if hasattr(h, "pose_idx") else pose.pdb_info().pdb2pose("B", n) for n in his]
    cand = idx[:MAXHIS]; his = his[:MAXHIS]
    E0 = min(h.dG(pose, {i: t for i in cand}, cand) for t in ("HIS", "HIS_D"))
    d = []
    for i in cand:
        e = min(h.dG(pose, {**{j: t for j in cand if j != i}, i: "HIS_P"}, [i]) for t in ("HIS", "HIS_D")) if len(cand) > 1 else h.dG(pose, {i: "HIS_P"}, [i])
        d.append(e - E0)
    Eall = h.dG(pose, {i: "HIS_P" for i in cand}, cand)
    row = dict(pdb=pdb, n_gate_his=len(his), gate_his=";".join(map(str, his)), E0=round(E0, 2), E_all=round(Eall, 2), pH_gap=round(Eall - E0, 2),
               d_per_his=";".join(f"H{n}:{x:+.1f}" for n, x in zip(his, d)), coop=round(Eall - (E0 + sum(d)), 2))
    for kappa, tag in ((1.0, "k1"), (0.5, "k05")):
        k6, k7 = apparent(E0, d, 6.5, kappa), apparent(E0, d, 7.4, kappa)
        row[f"S_{tag}"] = round(k6 / k7, 2); row[f"Eapp65_{tag}"] = round(-(RT / kappa) * math.log(k6), 2); row[f"Eapp74_{tag}"] = round(-(RT / kappa) * math.log(k7), 2)
    return row

COLS = ["pdb", "n_gate_his", "gate_his", "E0", "E_all", "pH_gap", "d_per_his", "coop", "S_k1", "Eapp65_k1", "Eapp74_k1", "S_k05", "Eapp65_k05", "Eapp74_k05"]
if __name__ == "__main__":
    paths = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    if len(sys.argv) > 4: k, n = int(sys.argv[3]), int(sys.argv[4]); paths = paths[k::n]
    out = sys.argv[2]
    done = {r["pdb"] for r in csv.DictReader(open(out))} if os.path.exists(out) else set()
    if not os.path.exists(out): csv.writer(open(out, "w")).writerow(COLS)
    for p in paths:
        if p in done: continue
        try: r = metric(p)
        except Exception as e: print("FAIL", p, e, flush=True); continue
        if r:
            with open(out, "a", newline="") as fh: csv.DictWriter(fh, fieldnames=COLS).writerow(r)
            print(os.path.basename(p), r["n_gate_his"], r["E0"], r["S_k1"], r["S_k05"], flush=True)

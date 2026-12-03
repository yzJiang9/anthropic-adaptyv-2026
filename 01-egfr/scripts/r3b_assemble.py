"""Pick tier-B variants from the shaving trajectories (round2/tierB/shave/<parent>/steps.csv) and write the lists for AF2 validation, Boltz-2 and the novelty screen.
Per parent: the best-S phase-A step (if any move was accepted) and the phase-B steps whose Eapp65_k1 is closest to the targets -52, -44, -36 (hedge over absolute binding level),
only with S_k05 >= 5 and >= 85 % of the parent's S. Names: backbone = parent backbone, variant = <parent variant>s<step> (e.g. v38s03), pdb = the step pose.
usage: python r3b_assemble.py    -> round2/tierB/val_list_shave.csv (backbone,variant,seq,pdb,parent_variant,muts,S_k05,S_k1,Eapp65_k1,E0,n_his,phase)"""
import csv, glob, os, re
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; rows = []
for sf in sorted(glob.glob(f"{E}/round2/tierB/shave/*/steps.csv")):
    d = os.path.dirname(sf); name = os.path.basename(d); m = re.match(r"(.+)__(v\d+)$", name); bb, pv = m.group(1), m.group(2)
    st = list(csv.DictReader(open(sf))); par = st[0]; pS = float(par["S_k05"])
    cand = [r for r in st[1:] if float(r["S_k05"]) >= max(5.0, 0.85 * pS) and r["muts"]]
    picks = {}
    A = [r for r in cand if r["phase"] == "A"]
    if A: b = max(A, key=lambda r: float(r["S_k05"])); picks[b["step"]] = b
    for tgt in (-52.0, -44.0, -36.0):
        Bs = [r for r in cand if r["phase"] == "B" and abs(float(r["Eapp65_k1"]) - tgt) <= 5.0]
        if Bs: b = min(Bs, key=lambda r: abs(float(r["Eapp65_k1"]) - tgt)); picks.setdefault(b["step"], b)
    seen = set()
    for stp, r in picks.items():
        if r["seq"] in seen: continue
        seen.add(r["seq"])
        rows.append(dict(backbone=bb, variant=f"{pv}s{int(stp):02d}", seq=r["seq"], pdb=f"{d}/step{int(stp):02d}.pdb", parent_variant=pv, muts=r["muts"], S_k05=r["S_k05"], S_k1=r["S_k1"],
                         Eapp65_k1=r["Eapp65_k1"], E0=r["E0"], n_his=r["n_his"], phase=r["phase"]))
if rows:
    with open(f"{E}/round2/tierB/val_list_shave.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "tier-B variants from", len(glob.glob(f"{E}/round2/tierB/shave/*/steps.csv")), "parents")
for r in rows: print(f"  {r['backbone'][-26:]:27s}{r['variant']:8s} {r['phase']} nHis {r['n_his']} S_k05 {r['S_k05']:>6s} Eapp65 {r['Eapp65_k1']:>7s} muts {r['muts'][:60]}")

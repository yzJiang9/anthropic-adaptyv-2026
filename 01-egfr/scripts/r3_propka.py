"""Orthogonal pH-dependence estimate: PROPKA3 pKa of every interface His of the designed binder, in the complex vs the binder alone (relaxed AF2 complexes).
A His whose pKa is RAISED by the target (acid neighbour) binds the target more tightly when protonated; the pKa shift (complex - alone) sets the size of the pH effect:
affinity ratio pH6.5/pH7.4 ~ [(1+10^(pKc-6))/(1+10^(pKa-6))] / [(1+10^(pKc-7.4))/(1+10^(pKa-7.4))] for one His (pKc = pKa in complex, pKa = alone).
usage (boltz venv python): python r3_propka.py [out.csv] ; reads round2/audit/audit_table.csv, rows with gated==1"""
import csv, os, re, subprocess, sys, tempfile, shutil, math
import numpy as np
from Bio import PDB
from multiprocessing import Pool
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; PROPKA = f"{E}/tools/boltz_venv/bin/propka3"
class Sel(PDB.Select):
    def __init__(s, ch): s.ch = ch
    def accept_chain(s, c): return c.id == s.ch
def run_propka(pdb, tmp):
    subprocess.run([PROPKA, "-q", "--quiet", pdb], cwd=tmp, capture_output=True)
    pka = {}; f = os.path.join(tmp, os.path.basename(pdb).replace(".pdb", ".pka")); on = False
    for l in open(f):
        if "SUMMARY OF THIS PREDICTION" in l: on = True; continue
        if on and re.match(r"\s+HIS\s+\d+\s+\w\s+[\d.]+", l):
            p = l.split(); pka[(p[2], int(p[1]))] = float(p[3])
    return pka
def one(r):
    rel = f"{E}/round2/relaxed_v2/{r['backbone']}__{r['variant']}_m1_relaxed.pdb"
    if not os.path.exists(rel): return None
    tmp = tempfile.mkdtemp(dir=f"{E}/round2/audit")
    try:
        s = PDB.PDBParser(QUIET=True).get_structure("x", rel); m = s[0]
        tgt = [a for res in m["A"] if res.id[0] == " " for a in res]; ns = PDB.NeighborSearch(tgt)
        his = [res.id[1] for res in m["B"] if res.get_resname() in ("HIS", "HID", "HIE", "HIP") and any(ns.search(a.coord, 4.5) for a in res)]
        if not his: return None
        shutil.copy(rel, f"{tmp}/cplx.pdb"); io = PDB.PDBIO(); io.set_structure(s); io.save(f"{tmp}/alone.pdb", Sel("B"))
        pc, pa = run_propka(f"{tmp}/cplx.pdb", tmp), run_propka(f"{tmp}/alone.pdb", tmp)
        out = []
        for h in his:
            c, a = pc.get(("B", h)), pa.get(("B", h))
            if c is None or a is None: continue
            ratio = ((1 + 10 ** (c - 6.5)) / (1 + 10 ** (a - 6.5))) / ((1 + 10 ** (c - 7.4)) / (1 + 10 ** (a - 7.4)))      # pH 6.5 (acidic condition of the challenge) vs 7.4
            out.append((h, c, a, ratio))
        return dict(backbone=r["backbone"], variant=r["variant"], n_iface_his=len(his), his=";".join(f"H{h}:{c:.1f}/{a:.1f}" for h, c, a, _ in out),
                    max_dpKa=round(max((c - a for _, c, a, _ in out), default=float("nan")), 2), pH65_over_pH74_affinity_ratio=round(float(np.prod([x[3] for x in out])), 2) if out else "")
    finally: shutil.rmtree(tmp, ignore_errors=True)
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else f"{E}/round2/audit/propka.csv"
    rows = [r for r in csv.DictReader(open(f"{E}/round2/audit/audit_table.csv")) if r["gated"] == "1" and r["status"] in ("PASS", "NEEDS_VALIDATION")]
    with Pool(8) as p: res = [x for x in p.map(one, rows) if x]
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(res[0])); w.writeheader(); w.writerows(res); print(len(res), "designs ->", out)

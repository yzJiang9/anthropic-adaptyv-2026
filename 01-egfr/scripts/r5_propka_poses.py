"""PROPKA3 (pH 6.5 vs 7.4 apparent-affinity ratio from interface-His pKa shifts) for arbitrary relaxed complexes (chain A target, chain B binder).
usage (tools/boltz_venv python): python r5_propka_poses.py <tsv: key<TAB>pdb> <out csv>"""
import sys, os, csv, tempfile, shutil, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3_propka as P
from Bio import PDB
from multiprocessing import Pool
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
def one(kv):
    key, rel = kv
    if not os.path.exists(rel): return None
    tmp = tempfile.mkdtemp(dir=f"{E}/round2/audit")
    try:
        s = PDB.PDBParser(QUIET=True).get_structure("x", rel); m = s[0]
        tgt = [a for res in m["A"] if res.id[0] == " " for a in res]; ns = PDB.NeighborSearch(tgt)
        his = [res.id[1] for res in m["B"] if res.get_resname() in ("HIS", "HID", "HIE", "HIP") and any(ns.search(a.coord, 4.5) for a in res)]
        if not his: return None
        shutil.copy(rel, f"{tmp}/cplx.pdb"); io = PDB.PDBIO(); io.set_structure(s); io.save(f"{tmp}/alone.pdb", P.Sel("B"))
        pc, pa = P.run_propka(f"{tmp}/cplx.pdb", tmp), P.run_propka(f"{tmp}/alone.pdb", tmp); out = []
        for h in his:
            c, a = pc.get(("B", h)), pa.get(("B", h))
            if c is None or a is None: continue
            ratio = ((1 + 10 ** (c - 6.5)) / (1 + 10 ** (a - 6.5))) / ((1 + 10 ** (c - 7.4)) / (1 + 10 ** (a - 7.4))); out.append((h, c, a, ratio))
        return dict(key=key, n_iface_his=len(his), his=";".join(f"H{h}:{c:.1f}/{a:.1f}" for h, c, a, _ in out), pH65_over_pH74_affinity_ratio=round(float(np.prod([x[3] for x in out])), 2) if out else "")
    except Exception: return None
    finally: shutil.rmtree(tmp, ignore_errors=True)
if __name__ == "__main__":
    rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip()]
    with Pool(8) as p: res = [x for x in p.map(one, [(r[0], r[1]) for r in rows]) if x]
    w = csv.DictWriter(open(sys.argv[2], "w", newline=""), fieldnames=list(res[0])); w.writeheader(); w.writerows(res); print(len(res), "of", len(rows), "->", sys.argv[2])

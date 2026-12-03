"""Parse Boltz-2 predictions: iptm / complex pLDDT per design and species, plus binder pose RMSD against the AF2 relaxed human complex.
usage: python r2_boltz_parse.py <boltz_out_dir> <shortlist.csv> <out.csv>"""
import sys, os, csv, json, glob, re
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import pose_rmsd, E
import warnings; warnings.filterwarnings("ignore")
d, lst, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = list(csv.DictReader(open(lst))); res = {}
for r in rows:
    for sp in ("h", "m"):
        name = f"{r['backbone']}__{r['variant']}__{sp}"
        cj = glob.glob(f"{d}/**/confidence_{name}_model_0.json", recursive=True)
        pdbs = glob.glob(f"{d}/**/{name}_model_0.pdb", recursive=True)
        if not cj: res[(r["backbone"], r["variant"], sp)] = None; continue
        c = json.load(open(cj[0])); rm = ""
        if pdbs:
            try: rm = round(pose_rmsd(r["pdb"], pdbs[0]), 2)
            except Exception: rm = ""
        res[(r["backbone"], r["variant"], sp)] = dict(iptm=c.get("iptm"), ptm=c.get("ptm"), cplddt=c.get("complex_plddt"), ciplddt=c.get("complex_iplddt"), rmsd=rm)
cols = ["backbone", "variant", "bz_h_iptm", "bz_h_ciplddt", "bz_h_rmsd", "bz_m_iptm", "bz_m_ciplddt", "bz_m_rmsd"]
w = csv.writer(open(out, "w")); w.writerow(cols)
for r in rows:
    h, m = res.get((r["backbone"], r["variant"], "h")), res.get((r["backbone"], r["variant"], "m"))
    f = lambda x, k: round(x[k], 3) if x and x.get(k) not in (None, "") else ""
    w.writerow([r["backbone"], r["variant"], f(h, "iptm"), f(h, "ciplddt"), h["rmsd"] if h else "", f(m, "iptm"), f(m, "ciplddt"), m["rmsd"] if m else ""])
print("wrote", out)

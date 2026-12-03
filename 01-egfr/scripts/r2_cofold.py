"""Re-predict every AF2-passing round-2 design on the FULL Domain III (306-484), human and mouse. Checks cropping artefacts and mouse cross-reactivity.
usage: python r2_cofold.py <tag>"""
import sys, os, csv, glob, collections
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import *
from colabdesign import clear_mem
tag = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{E}/round2/designs/stage1_s*.csv")): rows += [r for r in csv.DictReader(open(f)) if r["passed"] == "1"]
groups = collections.defaultdict(list)
for r in rows: groups[r["backbone"]].append(r)
out = f"{E}/round2/designs/cofold_{tag}.csv"; cols = ["backbone", "variant", "species", "plddt", "i_ptm", "i_pae", "pose_rmsd"]
if not os.path.exists(out): csv.writer(open(out, "w")).writerow(cols)
T = {"human": f"{E}/data/EGFR_D3_306-484.pdb", "mouse": f"{E}/data/EGFR_D3_306-484_mouse.pdb"}
for bb, vs in groups.items():
    L = len(vs[0]["seq"])
    for sp, tpdb in T.items():
        clear_mem(); af = make_af_model(tpdb, L)
        for v in vs:
            pre = f"{E}/round2/cofold/{bb}_{v['variant']}_{sp}"
            res = predict(af, v["seq"], pre)
            avg = {k: sum(x[k] for x in res.values()) / len(res) for k in ("plddt", "i_ptm", "i_pae")}
            rm = pose_rmsd(v["pdb"], f"{pre}_m1.pdb")   # vs stage-1 cropped-target pose
            if os.path.exists(f"{pre}_m2.pdb"): os.remove(f"{pre}_m2.pdb")
            csv.writer(open(out, "a")).writerow([bb, v["variant"], sp, round(avg["plddt"], 3), round(avg["i_ptm"], 3), round(avg["i_pae"], 3), round(rm, 2)])
    print(f"[{bb}] cofolded {len(vs)} designs x 2 species", flush=True)

"""Budget acceptance for the local redesign round (round2/v4): among the AF2-passing variants of each parent, keep those whose AF2 complex has a clearly smaller non-polar buried interface than the parent's own AF2 control
(same predictor, same settings), still has polar contacts, and keeps >= 2 interface His within 4 A of a target Asp/Glu.
usage: python r7_area_filter.py [max_ratio=0.85]   reads round2/v4/design/stage1_Tv4p*.csv (+ _mouse.csv, _ctrl.csv)   writes round2/v4/survivors.csv and prints the yield per parent"""
import sys, os, csv, glob, copy, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r7_budget_lib as B
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; RATIO = float(sys.argv[1]) if len(sys.argv) > 1 else 0.85
D = f"{E}/round2/v4/design"; rows = []; ctrl = {}
for fn in glob.glob(f"{D}/stage1_Tv4p*_ctrl.csv"):
    for r in csv.DictReader(open(fn)): ctrl[r["backbone"]] = r
mouse = {(r["backbone"], r["variant"]): r for fn in glob.glob(f"{D}/stage1_Tv4p*_mouse.csv") for r in csv.DictReader(open(fn))}
carea = {bb: B.one(f"{D}/{bb}/ctrl_parent_m1.pdb") for bb in ctrl if os.path.exists(f"{D}/{bb}/ctrl_parent_m1.pdb")}
out = []; stats = {}
for fn in sorted(glob.glob(f"{D}/stage1_Tv4p?.csv")):
    for r in csv.DictReader(open(fn)):
        s = stats.setdefault(r["backbone"], dict(n=0, passed=0, small=0, keep=0)); s["n"] += 1
        if r["passed"] != "1" or not r["pdb"] or not os.path.exists(r["pdb"]): continue
        s["passed"] += 1; a = B.one(r["pdb"]); c = carea.get(r["backbone"])
        if not c: continue
        ratio = a["np_bur"] / c["np_bur"]
        if ratio <= RATIO: s["small"] += 1
        m = mouse.get((r["backbone"], r["variant"]))
        keep = ratio <= RATIO and a["pol_bur"] >= 0.8 * c["pol_bur"] and B.his_acid_pairs(r["pdb"]) >= 2 and m is not None
        if keep: s["keep"] += 1
        out.append(dict(backbone=r["backbone"], variant=r["variant"], seq=r["seq"], profile=r["profile"], hbias=r["hbias"], h_ptm=r["i_ptm"], h_pae=r["i_pae"], rmsd=r["pose_rmsd"], m_ptm=(m or {}).get("m_i_ptm", ""),
                        np_bur=round(a["np_bur"]), parent_np_bur=round(c["np_bur"]), ratio=round(ratio, 2), pol_bur=round(a["pol_bur"]), parent_pol_bur=round(c["pol_bur"]), arom=a["arom"], his_acid_pairs=B.his_acid_pairs(r["pdb"]), keep=int(keep), pdb=r["pdb"]))
with open(f"{E}/round2/v4/survivors.csv", "w", newline="") as fh:
    if out: w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for bb, s in stats.items(): print(f"{bb[-50:]:50s} predicted {s['n']:4d} | AF2-passed {s['passed']:4d} | area ratio <= {RATIO}: {s['small']:3d} | kept (also polar, His-acid pairs, mouse): {s['keep']:3d} | parent AF2-control area {carea.get(bb, {}).get('np_bur', float('nan')):.0f}")

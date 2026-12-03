"""Merge the tier-B generative-route stage-1 outputs (<OUT>/stage1_T<k>.csv, *_mouse.csv, *_ctrl.csv) into
  (pass 1 = r3b_run.sh, variants v600-749, files ...T...;  pass 2 = r3b_run2.sh, v800+, stage1_Tm<k>, files ...T2...;  'all' = both, files ...Tall...)
  <OUT>/variants_T.csv    variants that pass human AF2 (relaxed weak-binder thresholds) AND mouse i_pTM >= MOUSE_MIN (0.35)
                          columns: backbone,variant,seq,parent,hbias,n_his_acid,h_i_ptm,h_i_pae,h_plddt,m_i_ptm,  then profile,n_his,n_changed,n_bighyd_iface,h_rmsd,m_i_pae,m_rmsd,pdb
  <OUT>/variants_T_all.csv  same columns for every variant that passed human AF2 (m_i_ptm empty if the mouse run is missing)
  <OUT>/complexes_T.txt   one AF2 model-1 human complex per variants_T.csv row
  <OUT>/summary_T.txt     per-parent counts and AF2 i_ptm quantiles of ALL predicted candidates and of the parent control
usage: python r3b_collect.py [OUT] [pass=1|2|all]"""
import sys, os, csv, glob, statistics as st
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; OUT = sys.argv[1] if len(sys.argv) > 1 else f"{E}/round2/tierB/design"; MOUSE_MIN = 0.35
PASS = sys.argv[2] if len(sys.argv) > 2 else "1"; SUF = {"1": "T", "2": "T2", "all": "Tall"}[PASS]
PRE = {"1": ["T[0-9]"], "2": ["Tm[0-9]"], "all": ["T[0-9]", "Tm[0-9]"]}[PASS]
gl = lambda suffix: sorted(f for pre in PRE for f in glob.glob(f"{OUT}/stage1_{pre}{suffix}.csv"))
rd = lambda f: list(csv.DictReader(open(f)))
S = [r for f in gl("") for r in rd(f)]
M = {(r["backbone"], r["variant"]): r for f in gl("_mouse") for r in rd(f)}
C = {r["backbone"]: r for f in gl("_ctrl") for r in rd(f)}
cols = ["backbone", "variant", "seq", "parent", "hbias", "n_his_acid", "h_i_ptm", "h_i_pae", "h_plddt", "m_i_ptm", "profile", "n_his", "n_changed", "n_bighyd_iface", "h_rmsd", "m_i_pae", "m_rmsd", "pdb"]
rows = []
for r in S:
    if r["passed"] != "1": continue
    m = M.get((r["backbone"], r["variant"]), {})
    rows.append(dict(backbone=r["backbone"], variant=r["variant"], seq=r["seq"], parent=r["parent"], hbias=r["hbias"], n_his_acid=r["n_his_acid"], h_i_ptm=r["i_ptm"], h_i_pae=r["i_pae"],
                     h_plddt=r["plddt"], m_i_ptm=m.get("m_i_ptm", ""), profile=r["profile"], n_his=r["n_his"], n_changed=r["n_changed"], n_bighyd_iface=r["n_bighyd_iface"], h_rmsd=r["pose_rmsd"],
                     m_i_pae=m.get("m_i_pae", ""), m_rmsd=m.get("m_rmsd", ""), pdb=r["pdb"]))
good = [r for r in rows if r["m_i_ptm"] != "" and float(r["m_i_ptm"]) >= MOUSE_MIN and os.path.exists(r["pdb"])]
for name, rr in ((f"variants_{SUF}_all.csv", rows), (f"variants_{SUF}.csv", good)):
    with open(f"{OUT}/{name}", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rr)
with open(f"{OUT}/complexes_{SUF}.txt", "w") as fh: fh.write("".join(r["pdb"] + "\n" for r in good))
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
lines = [f"{len(S)} candidates predicted, {len(rows)} passed human AF2, {len(good)} also mouse i_ptm >= {MOUSE_MIN} -> {OUT}/variants_{SUF}.csv, complexes_{SUF}.txt",
         f"{'backbone':58s} {'pred':>4s} {'hPass':>5s} {'+mouse':>6s} | i_ptm all candidates: median  p90  max | parent control i_ptm/plddt/i_pae/rmsd"]
for bb in sorted({r["backbone"] for r in S}):
    s = [r for r in S if r["backbone"] == bb]; ip = [float(r["i_ptm"]) for r in s]; c = C.get(bb, {})
    lines.append(f"{bb[:58]:58s} {len(s):4d} {sum(r['passed'] == '1' for r in s):5d} {sum(r['backbone'] == bb for r in good):6d} | {st.median(ip):6.2f} {q(ip, .9):5.2f} {max(ip):5.2f} | "
                 f"{c.get('i_ptm', '?')}/{c.get('plddt', '?')}/{c.get('i_pae', '?')}/{c.get('pose_rmsd', '?')}")
open(f"{OUT}/summary_{SUF}.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

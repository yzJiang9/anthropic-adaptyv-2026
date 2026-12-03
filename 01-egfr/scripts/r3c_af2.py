"""AF2 (ColabDesign, 2 models) complex prediction of tier-B/C variant sequences on the human and mouse Domain III, with relaxed thresholds suited to weak-baseline binders.
Input TSV/CSV columns: name (parent label '<backbone>__<variant>'), vid, seq, parent_pdb (relaxed parent complex, chain A target, chain B binder). Run with the BindCraft module (GPU).
Pass: plddt >= 0.75, i_ptm >= 0.45, i_pae <= 0.45, binder pose RMSD to the parent <= 4.0 A; mouse i_ptm >= 0.35 for those.
usage: python r3c_af2.py <variants.tsv> <outdir> [shard nshards]"""
import sys, os, csv, collections
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import *
from colabdesign import clear_mem
inp, outd = sys.argv[1], sys.argv[2]
delim = "\t" if inp.endswith(".tsv") else ","
rows = list(csv.DictReader(open(inp), delimiter=delim)); os.makedirs(outd, exist_ok=True)
by = collections.OrderedDict()
for r in rows: by.setdefault(r["name"], []).append(r)
names = list(by)
if len(sys.argv) > 4: k, n = int(sys.argv[3]), int(sys.argv[4]); names = names[k::n]
HUMAN = f"{E}/data/EGFR_D3_306-484.pdb"; MOUSE = f"{E}/data/EGFR_D3_306-484_mouse.pdb"
tag = f"_{sys.argv[3]}" if len(sys.argv) > 4 else ""
out_csv = f"{outd}/af2{tag}.csv"; cols = ["name", "vid", "seq", "h_plddt", "h_i_ptm", "h_i_pae", "h_rmsd", "m_i_ptm", "m_i_pae", "passed", "pdb"]
import glob
done = {(r["name"], r["vid"]) for f in glob.glob(f"{outd}/af2*.csv") for r in csv.DictReader(open(f))}      # any shard of any earlier run
if not os.path.exists(out_csv): csv.writer(open(out_csv, "w")).writerow(cols)
for nm in names:
    rs = [r for r in by[nm] if (nm, r["vid"]) not in done]
    if not rs: continue
    L = len(rs[0]["seq"]); d = f"{outd}/{nm}"; os.makedirs(d, exist_ok=True)
    clear_mem(); af = make_af_model(HUMAN, L); pend = []
    for r in rs:
        pre = f"{d}/{r['vid']}"
        try: res = predict(af, r["seq"], pre)
        except Exception as e: print("FAIL", nm, r["vid"], repr(e)[:150], flush=True); continue
        avg = {k: sum(x[k] for x in res.values()) / len(res) for k in ("plddt", "i_ptm", "i_pae")}
        rm = pose_rmsd(r["parent_pdb"], f"{pre}_m1.pdb")
        ok = avg["plddt"] >= 0.75 and avg["i_ptm"] >= 0.45 and avg["i_pae"] <= 0.45 and rm <= 4.0
        if os.path.exists(f"{pre}_m2.pdb"): os.remove(f"{pre}_m2.pdb")
        if not ok and os.path.exists(f"{pre}_m1.pdb"): os.remove(f"{pre}_m1.pdb")
        row = dict(name=nm, vid=r["vid"], seq=r["seq"], h_plddt=round(avg["plddt"], 3), h_i_ptm=round(avg["i_ptm"], 3), h_i_pae=round(avg["i_pae"], 3), h_rmsd=round(rm, 2), m_i_ptm="", m_i_pae="", passed=int(ok), pdb=f"{pre}_m1.pdb" if ok else "")
        if ok: pend.append((r, row, pre))
        else:
            with open(out_csv, "a", newline="") as fh: csv.DictWriter(fh, fieldnames=cols).writerow(row)
        print(nm[-24:], r["vid"], "h", row["h_plddt"], row["h_i_ptm"], row["h_i_pae"], row["h_rmsd"], "PASS" if ok else "fail", flush=True)
    if pend:
        clear_mem(); am = make_af_model(MOUSE, L)
        for r, row, pre in pend:
            res = predict(am, r["seq"], pre + "_mouse"); avg = {k: sum(x[k] for x in res.values()) / len(res) for k in ("i_ptm", "i_pae")}
            for f in (f"{pre}_mouse_m1.pdb", f"{pre}_mouse_m2.pdb"):
                if os.path.exists(f): os.remove(f)
            row["m_i_ptm"], row["m_i_pae"] = round(avg["i_ptm"], 3), round(avg["i_pae"], 3)
            if avg["i_ptm"] < 0.35: row["passed"] = 0
            with open(out_csv, "a", newline="") as fh: csv.DictWriter(fh, fieldnames=cols).writerow(row)

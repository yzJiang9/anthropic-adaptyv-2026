"""Ingest NEW accepted backbones (BindCraft v1 on full Domain III, results_full/*/Accepted; BindCraft2 human+mouse, bc2/pdb) that round 2 has not processed yet.
Computes interface classes + glycan/domain checks, keeps backbones with a clean glycan core and >= MIN_ACID acid-facing interface positions, and writes
round2/sel/backbones_new_<tag>.csv (same columns as backbones_full_sel.csv). Already-seen backbones are logged in round2/sel/processed_backbones.txt.
usage: python r3_ingest.py <tag> [min_acid=2]   (BC2 CIFs must be converted first: tools/BindCraft2/.venv/bin/python scripts/bc2_convert.py)"""
import glob, os, re, csv, sys
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import *; import r2_geom as g
tag = sys.argv[1]; MIN_ACID = int(sys.argv[2]) if len(sys.argv) > 2 else 2
seen_f = f"{E}/round2/sel/processed_backbones.txt"
seen = set(open(seen_f).read().split()) if os.path.exists(seen_f) else set()
for f in glob.glob(f"{E}/round2/designs/stage1_*.csv"):                                  # everything round 2 already designed on
    if f.endswith("_mouse.csv"): continue
    seen |= {r["backbone"] for r in csv.DictReader(open(f))}
TARGET = f"{E}/data/EGFR_D3_306-484.pdb"; cands = {}
for f in sorted(glob.glob(f"{E}/bindcraft/results_full/*/Accepted/*.pdb")):          # BindCraft v1
    job = f.split("/")[-3]; name = re.match(r"(.*)_model(\d)\.pdb", os.path.basename(f)).group(1); bb = name.split("_mpnn")[0]
    if bb in seen or (job, bb) in cands: continue
    cands[(job, bb)] = dict(job=job, backbone=bb, design=name, pdb=f)
for f in sorted(glob.glob(f"{E}/bc2/pdb/*_hEGFR_D3.pdb")):                           # BindCraft2 (human-target prediction of the dual-target design)
    b = os.path.basename(f); job, rest = b.split("__", 1); name = rest.replace("_hEGFR_D3.pdb", ""); bb = "BC2_" + name[len("egfr_"):]
    if bb in seen or (job, bb) in cands: continue
    cands[(job, bb)] = dict(job=job, backbone=bb, design=name, pdb=f"bc2/pdb/{b}")
bgf = f"{E}/boltzgen/designs_all.csv"                                                  # BoltzGen (run boltzgen/collect.py --mode passed --drop-vhh first); complex = Boltz-2 refold, chain A target, chain B binder
if os.path.exists(bgf):
    for r in csv.DictReader(open(bgf)):
        if r.get("complex_pdb") in (None, "") or r.get("pass_filters") not in ("True", "true", "1") or r.get("vhh_like") in ("True", "true") or r.get("ubq_like") in ("True", "true"): continue
        bb = "BG_" + re.sub(r"[^A-Za-z0-9_]", "_", r["name"])
        if bb in seen or ("BG", bb) in cands: continue
        cands[("BG_" + r.get("set", "X"), bb)] = dict(job="BG_" + r.get("set", "X"), backbone=bb, design=r["name"], pdb=r["complex_pdb"])
print(len(cands), "unseen backbones")
stats = {}
for f in glob.glob(f"{E}/bindcraft/results_full/*/final_design_stats.csv"):
    for r in csv.DictReader(open(f)): stats[r["Design"]] = r
rows = []
for (job, bb), c in cands.items():
    try:
        cl, LA = classify_interface(c["pdb"] if os.path.isabs(c["pdb"]) else f"{E}/{c['pdb']}"); a = g.analyse(c["pdb"] if os.path.isabs(c["pdb"]) else f"{E}/{c['pdb']}", None)
    except Exception as ex:
        print("skip", bb, ex); continue
    touch = [x for x in cl if x["touch"]]; s = stats.get(c["design"], {})
    rows.append(dict(job=job, patch=job.split("_")[0], backbone=bb, design=c["design"], pdb=c["pdb"], length=len(cl), n_iface=len(touch),
        n_acid=sum(x["kind"] == "acid" for x in touch), n_base=sum(x["kind"] == "base" for x in touch), n_mixed=sum(x["kind"] == "mixed" for x in touch),
        i_ptm=float(s.get("Average_i_pTM", 0) or 0), i_pae=float(s.get("Average_i_pAE", 1) or 1), glycan_core=a["glycan_core_clash"], glycan_outer=a["glycan_outer_clash"],
        mouse_diff=a["mouse_diff_contacts"], target=TARGET))
keep = [r for r in rows if r["glycan_core"] == 0 and r["n_acid"] >= MIN_ACID]
MAXKEEP = int(os.environ.get("MAXKEEP", "60"))
if MAXKEEP and len(keep) > MAXKEEP:   # cap per wave: best-ranked first, round-robin over design sets (job) so no set or method floods the wave; the rest stay unprocessed for the next wave
    score = lambda r: -(r["n_acid"] - 0.5 * r["n_base"] - 0.3 * r["mouse_diff"] + 5 * r["i_ptm"] - 0.2 * r["glycan_outer"])
    groups = {}
    for r in sorted(keep, key=score): groups.setdefault(r["job"], []).append(r)
    rr, i = [], 0
    while len(rr) < MAXKEEP and any(groups.values()):
        for g_ in list(groups.values()):
            if g_ and len(rr) < MAXKEEP: rr.append(g_.pop(0))
    print(f"MAXKEEP={MAXKEEP}: {len(keep)} eligible, taking {len(rr)} round-robin over {len(groups)} sets; the rest wait for the next wave")
    keep = rr
if os.environ.get("MARK", "1") == "1": open(seen_f, "a").write("".join(r["backbone"] + "\n" for r in keep))   # only handed-over backbones count as processed
keep.sort(key=lambda r: -(r["n_acid"] - 0.5 * r["n_base"] - 0.3 * r["mouse_diff"] + 5 * r["i_ptm"] - 0.2 * r["glycan_outer"]))
print(f"{len(rows)} analysed | glycan-core clean {sum(r['glycan_core'] == 0 for r in rows)} | n_acid>={MIN_ACID} {sum(r['n_acid'] >= MIN_ACID for r in rows)} | kept {len(keep)}")
out = f"{E}/round2/sel/backbones_new_{tag}.csv"
if keep:
    with open(out, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(keep[0])); w.writeheader(); w.writerows(keep)
    print("wrote", out)
for r in keep: print(f"  {r['backbone'][-34:]:36s} L{r['length']:3d} acid {r['n_acid']} base {r['n_base']} glyc_outer {r['glycan_outer']} i_ptm {r['i_ptm']}")

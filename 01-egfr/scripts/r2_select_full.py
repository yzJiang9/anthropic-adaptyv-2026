"""Select round-2 starting backbones from FULL-Domain-III designs (BindCraft v1 results_full, and any other accepted complexes). Adds glycan checks."""
import glob, os, re, csv, collections, sys
sys.path.insert(0, "scripts"); from r2lib import *; import r2_geom as g
E_ = E; best = {}
for f in sorted(glob.glob(f"{E}/bindcraft/results_full/F*/Accepted/*.pdb")):
    job = f.split("/")[-3]; name = re.match(r"(.*)_model(\d)\.pdb", os.path.basename(f)).group(1)
    best.setdefault((job, name.split("_mpnn")[0]), (name, f))
stats = {}
for f in glob.glob(f"{E}/bindcraft/results_full/F*/final_design_stats.csv"):
    for r in csv.DictReader(open(f)): stats[r["Design"]] = r
rows = []
for (job, bb), (name, f) in best.items():
    cl, LA = classify_interface(f); touch = [c for c in cl if c["touch"]]; s = stats.get(name, {})
    try: a = g.analyse(f, None)
    except Exception as e: a = dict(out_clash=-1, glycan_core_clash=-1, glycan_outer_clash=-1, mouse_diff_contacts=-1)
    rows.append(dict(job=job, patch=job[1:3], backbone=bb, design=name, pdb=f, length=len(cl), n_iface=len(touch),
        n_acid=sum(c["kind"] == "acid" for c in touch), n_base=sum(c["kind"] == "base" for c in touch), n_mixed=sum(c["kind"] == "mixed" for c in touch),
        i_ptm=float(s.get("Average_i_pTM", 0) or 0), i_pae=float(s.get("Average_i_pAE", 1) or 1), glycan_core=a["glycan_core_clash"], glycan_outer=a["glycan_outer_clash"],
        mouse_diff=a["mouse_diff_contacts"], target=f"{E}/data/EGFR_D3_306-484.pdb"))
print(len(rows), "full-D3 backbones")
if rows:
    print("glycan-core clean:", sum(r["glycan_core"] == 0 for r in rows), "| all-glycan clean:", sum(r["glycan_core"] == 0 and r["glycan_outer"] == 0 for r in rows), "| n_acid>=2:", sum(r["n_acid"] >= 2 for r in rows))
    rows.sort(key=lambda r: -(r["n_acid"] - 0.5 * r["n_base"] - 0.3 * r["mouse_diff"] + 5 * r["i_ptm"] - 2 * (r["glycan_core"] > 0)))
    with open(f"{E}/round2/sel/backbones_full.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

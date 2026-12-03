"""Choose round-2 starting backbones from round-1 accepted designs."""
import glob, os, re, csv, collections, sys
sys.path.insert(0, "scripts"); from r2lib import *
best = {}
for f in sorted(glob.glob(f"{E}/bindcraft/results/P*_r*/Accepted/*.pdb")):
    job = f.split("/")[-3]; m = re.match(r"(.*)_model(\d)\.pdb", os.path.basename(f)); name = m.group(1)
    best.setdefault((job, name.split("_mpnn")[0]), (name, f))
stats = {}
for f in glob.glob(f"{E}/bindcraft/results/P*_r*/final_design_stats.csv"):
    for r in csv.DictReader(open(f)): stats[r["Design"]] = r
rows = []
for (job, bb), (name, f) in best.items():
    cl, LA = classify_interface(f)
    touch = [c for c in cl if c["touch"]]
    s = stats.get(name, {})
    rows.append(dict(job=job, patch=job.split("_")[0], backbone=bb, design=name, pdb=f, length=len(cl), n_iface=len(touch),
                     n_acid=sum(c["kind"] == "acid" for c in touch), n_base=sum(c["kind"] == "base" for c in touch),
                     n_mixed=sum(c["kind"] == "mixed" for c in touch), i_ptm=float(s.get("Average_i_pTM", 0) or 0),
                     i_pae=float(s.get("Average_i_pAE", 1) or 1), target=f"{E}/data/target_{job.split('_')[0]}.pdb"))
print(len(rows), "backbones")
print("n_acid distribution:", sorted(collections.Counter(r["n_acid"] for r in rows).items()))
rows.sort(key=lambda r: -(r["n_acid"] - 0.5 * r["n_base"] + 5 * r["i_ptm"]))
cap = {"P3": 22, "P2": 12, "P4": 4, "P1": 1}; sel = []; used = collections.Counter()
for r in rows:
    if r["n_acid"] >= 2 and used[r["patch"]] < cap.get(r["patch"], 0): sel.append(r); used[r["patch"]] += 1
print("selected", len(sel), dict(used))
with open(f"{E}/round2/sel/backbones.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(sel[0])); w.writeheader(); w.writerows(sel)
for r in sel[:8]: print(r["backbone"][:38], "len", r["length"], "iface", r["n_iface"], "acid", r["n_acid"], "base", r["n_base"], "i_pTM", r["i_ptm"])

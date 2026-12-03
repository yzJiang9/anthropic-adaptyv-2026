"""Merge docking CSVs (salt bridges, glycan, hydrophobic diagnostics) with pH-metric score CSVs, rank, and write the best poses to <outdir> (chain B renumbered 1..L).
usage: python r3d_select_poses.py <dockdir> <scoredir> <outdir> [n=30] [per_helix=2]"""
import sys, csv, glob, os, re, shutil, collections
dockd, scored, outd = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 30; PER = int(sys.argv[5]) if len(sys.argv) > 5 else 2
dock = {r["pdb"]: r for f in glob.glob(f"{dockd}/dock_*.csv") for r in csv.DictReader(open(f)) if r.get("pdb")}
sc = {r["pdb"]: r for f in glob.glob(f"{scored}/score_*.csv") for r in csv.DictReader(open(f))}
rows = []
for p, s in sc.items():
    d = dock.get(p)
    if not d: continue
    r = {**d, **s}; rows.append(r)
def ok(r): return (int(r["n_sb"]) >= 3 and float(r["glycan_core"]) >= 3.5 and int(r["hphob_polar"]) <= 1 and int(r["n_gate_his"]) >= 3
                   and float(r["E0"]) >= -4.0 and float(r["S_k05"]) >= 8.0 and float(r["Eapp65_k05"]) <= -5.0)      # weak neutral binding, S_k05 >= 8, tight at pH 6.5
for r in rows: r["pass"] = ok(r)
rows.sort(key=lambda r: (not r["pass"], float(r["Eapp65_k05"])))
cols = ["rank", "helix", "cluster", "traj", "n_sb", "sb", "dG_prot", "dSASA", "n_gate_his", "E0", "E_all", "d_per_his", "S_k05", "S_k1", "Eapp65_k05", "Eapp74_k05", "Eapp65_k1", "Eapp74_k1", "glycan_core", "hphob_polar", "pass", "pdb"]
with open(f"{outd}/scored_all.tsv", "w") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore"); w.writeheader()
    for i, r in enumerate(rows, 1): r["rank"] = i; w.writerow(r)
def renumber(src, dst):
    seen = {}; out = []
    for l in open(src):
        if l.startswith(("ATOM", "HETATM")) and l[21] == "B":
            key = l[22:27]; seen.setdefault(key, len(seen) + 1); l = l[:22] + f"{seen[key]:4d} " + l[27:]
        out.append(l)
    open(dst, "w").writelines(out)
cnt = collections.Counter(); sel = []
for r in rows:
    if not r["pass"]: continue
    k = (r["helix"], r["cluster"])
    if cnt[k] >= PER: continue
    cnt[k] += 1; sel.append(r)
    if len(sel) >= N: break
os.makedirs(outd, exist_ok=True)
with open(f"{outd}/best.tsv", "w") as fh:
    w = csv.DictWriter(fh, fieldnames=cols + ["file"], delimiter="\t", extrasaction="ignore"); w.writeheader()
    for i, r in enumerate(sel, 1):
        name = f"D{i:02d}_{r['cluster']}_{r['helix']}_t{r['traj']}"; dst = f"{outd}/{name}.pdb"; renumber(r["pdb"], dst); r["file"] = dst; r["rank"] = i; w.writerow(r)
print(len(rows), "scored;", sum(r["pass"] for r in rows), "pass filters;", len(sel), "written to", outd)

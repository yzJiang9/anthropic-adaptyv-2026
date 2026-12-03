"""Aggregate tier-D docking CSVs: per-(helix, cluster) summary + list of kept docked PDBs for pH-metric scoring.
usage: python r3d_collect_dock.py <dockdir> <out_prefix>"""
import sys, csv, glob, os, collections
d, pref = sys.argv[1], sys.argv[2]
rows = [r for f in sorted(glob.glob(f"{d}/dock_*.csv")) for r in csv.DictReader(open(f))]
by = collections.defaultdict(list)
for r in rows: by[(r["helix"], r["cluster"])].append(r)
with open(f"{pref}_summary.tsv", "w") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(["helix", "cluster", "n_traj", "n_ok", "n_glycan_rej", "n_sb3", "best_dG_prot_sb3", "median_dG_prot_sb3", "best_dG_prot_any"])
    for (hid, cl), rs in sorted(by.items()):
        ok = [r for r in rs if r["status"] == "ok"]; sb3 = sorted(float(r["dG_prot"]) for r in ok if int(r["n_sb"]) >= 3)
        anyd = sorted(float(r["dG_prot"]) for r in ok)
        w.writerow([hid, cl, len(rs), len(ok), len(rs) - len(ok), len(sb3), sb3[0] if sb3 else "", sb3[len(sb3) // 2] if sb3 else "", anyd[0] if anyd else ""])
kept = []
for r in rows:
    p = r.get("pdb", "")
    if p and os.path.exists(p): kept.append(p)
open(f"{pref}_list.txt", "w").write("\n".join(sorted(set(kept))) + "\n")
print(len(rows), "trajectories;", len(set(kept)), "kept pdbs")

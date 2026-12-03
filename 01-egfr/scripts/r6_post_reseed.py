"""After the extra relaxations (round2/v3/reseed/*.csv) exist: geometry and PROPKA of the new structures, so that every pose of a candidate has the same measurements.
usage: python r6_post_reseed.py list   -> writes round2/v3/poses_reseed.tsv (key, tag, pdb) and round2/v3/propka_in_reseed.tsv
then:  python r6_geom.py round2/v3/poses_reseed.tsv round2/v3/pose_geom_reseed.csv  and  tools/boltz_venv/bin/python r5_propka_poses.py round2/v3/propka_in_reseed.tsv round2/v3/propka_poses_reseed.csv"""
import sys, glob, csv
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r6_lib as L
rows = []
for fn in sorted(glob.glob(f"{L.V3}/reseed/*.csv")):
    for r in L.rcsv(fn):
        if r.get("S_k05") not in (None, ""): rows.append(dict(key=r["key"], tag="s" + r["seed"], pdb=r["relaxed"]))
with open(f"{L.V3}/poses_reseed.tsv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=["key", "tag", "pdb"], delimiter="\t"); w.writeheader(); w.writerows(rows)
with open(f"{L.V3}/propka_in_reseed.tsv", "w") as fh:
    for r in rows: fh.write(f"{r['key']}|{r['tag']}\t{r['pdb']}\n")
print(len(rows), "reseed poses")

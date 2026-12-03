"""Shortlist for multi-relaxation pH scoring: audit rows (not FAIL) with >= 1 His-acid contact and ddG min <= -1.5 that have no phS_* score yet.
writes raw AF2 complex paths to round2/sel/ph_robust_list_<tag>.txt   usage: python r3_ph_list.py <tag>"""
import csv, glob, re, sys
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; tag = sys.argv[1]
done = set()
for f in glob.glob(f"{E}/round2/designs/phS_*.csv"):
    for r in csv.DictReader(open(f)):
        m = re.search(r"/([^/]+?)__(v\d+)_m1_relaxed\.pdb", r["pdb"])
        if m: done.add((m.group(1), m.group(2)))
out = []
for r in csv.DictReader(open(f"{E}/round2/audit/audit_table.csv")):
    if r["status"] != "FAIL" and int(r["his_acid_contacts"]) >= 1 and float(r["ddG_min"]) <= -1.5 and (r["backbone"], r["variant"]) not in done:
        out.append(f"{E}/round2/designs/{r['backbone']}/{r['variant']}_m1.pdb")
open(f"{E}/round2/sel/ph_robust_list_{tag}.txt", "w").write("\n".join(out) + ("\n" if out else "")); print(len(out), "complexes for multi-relaxation scoring")

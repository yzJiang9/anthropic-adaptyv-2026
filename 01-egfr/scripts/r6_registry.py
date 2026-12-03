"""Build the unified registry (scripts/r6_lib.py), apply the identical hard filters, write round2/v3/registry.csv and a drop-reason report.
usage: python r6_registry.py"""
import csv, sys, collections
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r6_lib as L
rows = L.build()
for r in rows: r["fails"] = ";".join(L.hard_filters(r)); r["eligible"] = int(not r["fails"])
cols = list(rows[0])
with open(f"{L.V3}/registry.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
print("registry:", len(rows), "candidates ->", f"{L.V3}/registry.csv")
print("eligible:", collections.Counter((r["src"]) for r in rows if r["eligible"]), "of", collections.Counter(r["src"] for r in rows))
why = collections.Counter(); first = collections.Counter()
for r in rows:
    if r["fails"]:
        for x in r["fails"].split(";"): why[(r["src"], x)] += 1
print("failure reasons (a candidate can have several):")
for (s, x), n in sorted(why.items(), key=lambda t: (t[0][0], -t[1])): print(f"  {s}  {x:34s} {n}")

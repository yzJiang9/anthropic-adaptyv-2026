#!/usr/bin/env python
"""Merge OUTROOT/<id>/record.tsv (one line per complex written by apbs_linkage.py) into one TSV; list failures.
usage: collect_ph_apbs.py OUTROOT OUT.tsv"""
import csv, glob, os, sys

root, out = sys.argv[1], sys.argv[2]
rows = []
fields = None
for p in sorted(glob.glob(os.path.join(root, "*", "record.tsv"))):
    with open(p) as fh:
        r = list(csv.DictReader(fh, delimiter="\t"))
    if not r:
        continue
    fields = fields or list(r[0].keys())
    rows.append(r[0])
fails = sorted(glob.glob(os.path.join(root, "*", "FAILED.txt")))
if rows:
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
print(f"{len(rows)} records -> {out}; {len(fails)} failures")
for f in fails:
    print("FAILED:", os.path.basename(os.path.dirname(f)), open(f).read().strip()[:200])

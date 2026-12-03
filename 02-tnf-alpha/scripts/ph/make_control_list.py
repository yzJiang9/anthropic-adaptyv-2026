#!/usr/bin/env python
"""Write the apbs_linkage.py list file for the literature control set (references/ph_controls/controls_manifest.tsv, checked against the literature; this script only converts chain lists).  Columns: id, cif, binder_chains, target_chains.  Usage: make_control_list.py OUT_LIST"""
import csv, os, sys
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
rows = list(csv.DictReader(open(f"{PROJ}/references/ph_controls/controls_manifest.tsv"), delimiter="\t"))
with open(sys.argv[1], "w") as fh:
    for r in rows:
        cif = f"{PROJ}/references/ph_controls/raw/{r['pdb_id']}.cif"
        assert os.path.exists(cif), cif
        fh.write(f"{r['control_id']}\t{cif}\t{r['binder_chains']}\t{r['target_chains']}\n")
print(len(rows), "controls ->", sys.argv[1])

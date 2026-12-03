#!/usr/bin/env python
"""Numerical-noise summary of apbs_linkage.py: (i) grid-translation noise (grid centre shifted by 0.4 A along x, y, z; pdie 4), (ii) grid-spacing convergence
(dime 129 / 161 [default] / 193), (iii) dielectric sensitivity (pdie 2/4/8) on the val1 designs, (iv) attribution closure.
Reads work/ph/noise/*/<id>/summary.json, work/ph/val1/out_pdie*/<id>/summary.json.  Writes tables/ph_apbs_numerics.tsv.  usage: summarize_ph_numerics.py"""
import csv
import json
import os
import numpy as np

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
W = f"{PROJ}/work/ph"
ids = ["tnf_04e629a62845", "tnf_df852b1c9a46"]


def get(path):
    return json.load(open(path)) if os.path.exists(path) else None


rows = []
for d in ids:
    base = get(f"{W}/val1/out_pdie4/{d}/summary.json")
    for m in ("A", "B"):
        r = dict(design_id=d, method=m)
        vals = {}
        vals["default_dime161_shift0"] = base["methods"][m]["ddg_low_vs_ref_kcal"] if base else None
        for tag in ("shift_x", "shift_y", "shift_z", "dime129", "dime193"):
            js = get(f"{W}/noise/{tag}/{d}/summary.json")
            vals[tag] = js["methods"][m]["ddg_low_vs_ref_kcal"] if js else None
            if js:
                r[f"spacing_{tag}_A"] = round(js["grid"]["spacing_A"], 3)
        r.update({k: v for k, v in vals.items()})
        sh = [vals[k] for k in ("default_dime161_shift0", "shift_x", "shift_y", "shift_z") if vals[k] is not None]
        r["shift_sd_kcal"] = round(float(np.std(sh, ddof=1)), 3) if len(sh) > 2 else None
        r["shift_range_kcal"] = round(float(max(sh) - min(sh)), 3) if len(sh) > 1 else None
        dm = [vals[k] for k in ("dime129", "default_dime161_shift0", "dime193") if vals[k] is not None]
        r["dime_range_kcal"] = round(float(max(dm) - min(dm)), 3) if len(dm) > 1 else None
        rows.append(r)
# dielectric sensitivity over all val1 designs
for r in list(csv.reader(open(f"{W}/val1/list.tsv"), delimiter="\t")):
    d = r[0]
    for m in ("A", "B"):
        row = dict(design_id=d, method=m, kind="pdie_sensitivity")
        for p in (2, 4, 8):
            js = get(f"{W}/val1/out_pdie{p}/{d}/summary.json")
            row[f"pdie{p}"] = js["methods"][m]["ddg_low_vs_ref_kcal"] if js else None
            if js and p == 4:
                row["closure_kcal"] = js["methods"][m]["attribution_closure_kcal"]
        rows.append(row)
cols = []
for r in rows:
    for k in r:
        if k not in cols:
            cols.append(k)
with open(f"{PROJ}/tables/ph_apbs_numerics.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
for r in rows[:4]:
    print(r)
print("wrote tables/ph_apbs_numerics.tsv", len(rows))

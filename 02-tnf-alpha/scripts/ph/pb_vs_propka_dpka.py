#!/usr/bin/env python
"""Does the PB part of Method B agree with PROPKA about the SIGN/SIZE of the pKa shift of each titratable site on binding?
For every site with |dtheta_B| > 0.15 between pH 7.4 and 6.0 and min distance to the partner <= 6 A (all val1 designs, one solute dielectric):
  PB-implied pKa shift = -(B_PB / dtheta_B) / (RT ln10)      (B_PB: PB part of the attribution = binding-energy change caused by the protonation change;
                                                                positive = protonation weakens binding = pKa lower in the complex than in the free partner)
  PROPKA shift         = pKa_complex - pKa_free              (sites.tsv)
Writes tables/ph_pb_vs_propka_dpka.tsv (per site) and prints Spearman / sign agreement for pdie 2, 4, 8.  usage: pb_vs_propka_dpka.py"""
import csv
import glob
import math
import os
import numpy as np
from scipy.stats import spearmanr

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
K = 0.0019872041 * 298.15 * math.log(10)
out_rows = []
for pdie in (4, 8, 2):
    xs, ys = [], []
    for f in sorted(glob.glob(f"{PROJ}/work/ph/val1/out_pdie{pdie}/*/sites.tsv")):
        d = f.split("/")[-2]
        for r in csv.DictReader(open(f), delimiter="\t"):
            dth = float(r["theta_B_low"]) - float(r["theta_B_ref"])
            dist = r["min_dist_to_partner_A"]
            if abs(dth) < 0.15 or not dist or float(dist) > 6.0:
                continue
            pb = -(float(r["B_PB"]) / dth) / K
            xs.append(float(r["delta_pka"]))
            ys.append(pb)
            out_rows.append(dict(pdie=pdie, design_id=d, site=r["label"], orig=r["orig"], dist_A=dist, theta_B_ref=r["theta_B_ref"], theta_B_low=r["theta_B_low"],
                                 propka_dpKa=r["delta_pka"], pb_implied_dpKa=round(pb, 2)))
    xs, ys = np.array(xs), np.array(ys)
    rho = spearmanr(xs, ys)
    print(f"pdie {pdie}: n={len(xs)} Spearman={rho.statistic:.2f} (p={rho.pvalue:.3f}) sign agreement {int(np.sum(np.sign(xs) == np.sign(ys)))}/{len(xs)}; "
          f"median |PB-implied|={np.median(abs(ys)):.1f}, median |PROPKA|={np.median(abs(xs)):.1f}")
with open(f"{PROJ}/tables/ph_pb_vs_propka_dpka.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()), delimiter="\t")
    w.writeheader()
    w.writerows(out_rows)
print("wrote tables/ph_pb_vs_propka_dpka.tsv", len(out_rows))

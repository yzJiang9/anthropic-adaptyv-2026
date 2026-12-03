#!/usr/bin/env python
"""Analytic benchmark of the APBS set-up used in TASK I (single charged sphere, linearised PBE, 0.15 M 1:1 salt).

Exterior potential of a central point charge q (units e) inside a sphere (radius a) in an electrolyte of Debye length 1/kappa with
ion-exclusion radius = a:   phi(r) [kT/e] = q * lB * exp(kappa*a) / (1 + kappa*a) * exp(-kappa*r) / r   (r >= a);
independent of the interior dielectric constant.  lB = e^2/(4 pi eps0 eps_w kT), kappa^2 = 4 pi lB sum_s n_s z_s^2.
The test uses the same grid focusing scheme (mg-auto, cglen/fglen, dime) as the TNF calculations but a smaller box.
"""
import os
import sys
import json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_ph import *       # noqa
from apbs_run import run_apbs, apbs_version
from dx_io import read_dx, interp

OUT = os.path.join(ELEC, "benchmark")
os.makedirs(OUT, exist_ok=True)

E = 1.602176634e-19
EPS0 = 8.8541878128e-12
KB = 1.380649e-23
NA = 6.02214076e23


def analytic(r, q, a, conc_M, eps_w, T=298.15):
    lB = E ** 2 / (4 * np.pi * EPS0 * eps_w * KB * T) * 1e10          # Angstrom
    n_s = conc_M * NA / 1e27                                           # per A^3 per species
    kappa = np.sqrt(4 * np.pi * lB * 2 * n_s)
    return q * lB * np.exp(kappa * a) / (1 + kappa * a) * np.exp(-kappa * r) / r, lB, kappa


def apbs_input(pqr, dime, cglen, fglen, conc, ion_radius, name, eq="lpbe"):
    return f"""read
    mol pqr {pqr}
end
elec name {name}
    mg-auto
    dime {dime} {dime} {dime}
    cglen {cglen} {cglen} {cglen}
    fglen {fglen} {fglen} {fglen}
    cgcent mol 1
    fgcent mol 1
    mol 1
    {eq}
    bcfl sdh
    pdie 2.0
    sdie 78.54
    srfm smol
    chgm spl2
    srad 1.4
    swin 0.3
    sdens 10.0
    ion charge 1 conc {conc} radius {ion_radius}
    ion charge -1 conc {conc} radius {ion_radius}
    temp 298.15
    calcenergy total
    calcforce no
    write pot dx {name}_pot
end
quit
"""


def main():
    res = {"apbs": apbs_version(), "tests": []}
    for (q, a, conc, eq) in ((1.0, 2.0, 0.150, "lpbe"), (1.0, 3.0, 0.150, "npbe"), (-2.0, 3.0, 0.050, "lpbe")):
        tag = f"ion_q{q:+.0f}_a{a:.0f}_c{int(conc*1000)}_{eq}"
        pqr = os.path.join(OUT, tag + ".pqr")
        with open(pqr, "w") as fh:
            fh.write(f"ATOM      1  ION ION     1       0.000   0.000   0.000 {q:7.4f} {a:6.4f}\nEND\n")
        inp = os.path.join(OUT, tag + ".in")
        with open(inp, "w") as fh:
            fh.write(apbs_input(os.path.basename(pqr), 129, 120.0, 60.0, conc, 0.0, tag, eq))
        rc, dt = run_apbs(os.path.basename(inp), OUT, os.path.join(OUT, tag + ".log"))
        dx = os.path.join(OUT, tag + "_pot.dx")
        entry = dict(tag=tag, q=q, a=a, conc_M=conc, equation=eq, ion_radius_in_input=0.0, exit_code=rc, seconds=round(dt, 1))
        if rc == 0 and os.path.exists(dx):
            g = read_dx(dx)
            rs = np.array([4.0, 5.0, 6.0, 8.0, 10.0, 14.0])
            rows = []
            for r in rs:
                pts = np.array([[r, 0, 0], [0, r, 0], [0, 0, r], [-r, 0, 0], [0, -r, 0], [0, 0, -r]], float)
                v = np.nanmean(interp(g, pts))
                an, lB, kap = analytic(r, q, a, conc, 78.54)
                rows.append(dict(r_A=float(r), apbs_kT_e=round(float(v), 4), analytic_kT_e=round(float(an), 4),
                                 rel_err_pct=round(100 * (float(v) - float(an)) / float(an), 2)))
            entry["lB_A"] = round(float(lB), 4); entry["kappa_per_A"] = round(float(kap), 5)
            entry["grid_spacing_A"] = [round(float(x), 3) for x in g["delta"]]
            entry["points"] = rows
        res["tests"].append(entry)
        print(json.dumps(entry))
    dump_json(res, os.path.join(OUT, "benchmark_summary.json"))


if __name__ == "__main__":
    main()

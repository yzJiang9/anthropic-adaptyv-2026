#!/usr/bin/env python
"""site_determinants.py - WHY does PROPKA move the pKa of a site in the complex?  For selected (design, conformer, site) triples the PROPKA determinant list of the COMPLEX
(termini 'on') is printed: burial (%), desolvation, side-chain / backbone hydrogen bonds, Coulomb terms with their partner groups (scripts/ph/propka_parse.py), next to the pKa of
the same site in the partner alone (free) - all cut from the same coordinates.  Used to describe the sites of the review's examples (TNF E146, D143, binder H35 / E64) in the original
and the relaxed structure.  Output: tables/ph_multiconf_site_determinants.tsv (one row per determinant) and a compact printout.
usage: site_determinants.py [--out tables/ph_multiconf_site_determinants.tsv]"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/scripts/ph")
import ph_multiconf as pm
import propka_parse as pp
import apbs_linkage as al

PROJ = pm.PROJ
# (design, conformer, [site labels as in tables/ph_multiconf_sites.tsv])
DEFAULT = [("tnf_e3cdaa27275d", ["af2_m2", "af2_m2+rlx", "af2_m1", "af2_m1+rlx"], ["E146", "H35"]),
           ("tnf_06dac7339ec3", ["af2_m1", "af2_m1+rlx", "af2_m2", "af2_m2+rlx"], ["E146"]),
           ("tnf_ec794794fed2", ["af2_m1", "af2_m1+rlx"], ["E64", "D143"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=f"{PROJ}/work/quality/multiconf_conformers.tsv")
    ap.add_argument("--out", default=f"{PROJ}/tables/ph_multiconf_site_determinants.tsv")
    a = ap.parse_args()
    conf = pd.DataFrame(pm.read_list(a.list))
    sites = pd.read_csv(f"{PROJ}/tables/ph_multiconf_sites.tsv", sep="\t")
    sites = sites[sites.termini == "on"]
    rows = []
    al.PROPKA = pm.PROPKA_VARIANT
    for d, confs, keys in DEFAULT:
        for cid in confs:
            c = conf[(conf.design_id == d) & (conf.conf_id == cid)]
            if not len(c):
                continue
            path = c.iloc[0].path
            wd = os.path.join(pm.WORK, "determinants", d, cid.replace("+", "_"))
            os.makedirs(wd, exist_ok=True)
            paths, resmap, warns, uid2key = al.prepare_structure(path, [pm.BINDER], list(pm.TARGETS), wd)
            pm.add_oxt(paths["complex"], os.path.join(wd, "complex_on.pdb"))
            os.environ.pop("TNF_PROPKA_TERMINI", None)
            al.run_propka(os.path.join(wd, "complex_on.pdb"), wd)
            groups = pp.parse_pka(os.path.join(wd, "complex_on.pka"))
            for k in keys:
                s = sites[(sites.design_id == d) & (sites.conformer == cid) & (sites.key.str.endswith(":" + k)) & (sites.in_shell == True)]  # noqa: E712
                if not len(s):
                    continue
                y = s.loc[s.ddg_in_P.abs().idxmax()]
                g = [x for x in groups if x["chain"] == y.chain and x["resnum"] == int(y.resnum) and x["group"] == y.group]
                if not g:
                    continue
                g = g[0]
                base = dict(design_id=d, conformer=cid, site=y.label, group=y.group, pka_free=y.pka_free, pka_bound=g["pka"], buried_pct=g["buried_pct"], desolv_regular=g["desolv_regular"],
                            desolv_re=g["desolv_re"], sc_hb=round(g["sc_hb"], 2), bb_hb=round(g["bb_hb"], 2), coulomb=round(g["coulomb"], 2), min_dist_to_partner_A=y.min_dist_A, ddg_site=y.ddg_site)
                top = sorted([p for p in g["partners"] if abs(p[1]) >= 0.2], key=lambda p: -abs(p[1]))[:6]
                rows.append(dict(base, determinant="; ".join(f"{kind}:{lab}:{e:+.2f}" for kind, e, lab in top)))
            shutil.rmtree(wd, ignore_errors=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, sep="\t", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print(df.to_string())


if __name__ == "__main__":
    main()

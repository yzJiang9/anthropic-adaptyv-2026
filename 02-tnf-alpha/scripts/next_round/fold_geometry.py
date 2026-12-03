#!/usr/bin/env python
"""Round next_round_20261010, B6: monomer-fold and complex-geometry facts for the focus designs, from files that already exist (no new model inference).

For every design: ESMFold monomer pLDDT (existing ESMFold run files), CA RMSD of the ESMFold monomer to the binder chain (Z) of the best AF2 human complex
(the same structure G6 names: unified sq_best_af2_h_source, exact CIF + sha256 taken from tables/coordinate_quality_v3.tsv), all-CA and core (pLDDT >= 70 in both) RMSD,
binder pLDDT of the AF2 complex.  Nothing here is a threshold test; the monomer-vs-complex flag thresholds (3 A, pLDDT 70) are those fixed by the track definition in
scripts/shortlist/monomer_metrics.py and are only reported.
usage: fold_geometry.py [--out tables/nr_fold_geometry.tsv]
"""
import argparse
import glob
import hashlib
import os
import sys

import gemmi
import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/shortlist"); sys.path.insert(0, f"{PROJ}/scripts/pilot")
from monomer_metrics import ca_and_b, rmsd   # noqa: E402  (pure functions; importing runs no inference)

FOC = ["tnf_710d8f6b6048", "tnf_d966d65a9354", "tnf_ce93a0f593a3", "tnf_db5e518eb906", "tnf_53fc93d7102e", "tnf_ce86350da214", "tnf_7c24a9f4c502", "tnf_6f7731a6dde0", "tnf_ae570f7172a3"]
ESM_DIRS = [f"{PROJ}/work/redesign/d36/esmfold", f"{PROJ}/work/redesign/indep/esm", f"{PROJ}/work/shortlist/esmfold"] + sorted(glob.glob(f"{PROJ}/novelty/*/work/esm"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PROJ}/tables/nr_fold_geometry.tsv"); ap.add_argument("--ids", nargs="*", default=FOC); a = ap.parse_args()
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).set_index("design_id")
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", usecols=["design_id", "sq_best_af2_h_source"], low_memory=False).set_index("design_id")
    q = pd.read_csv(f"{PROJ}/tables/coordinate_quality_v3.tsv", sep="\t", low_memory=False)
    rows = []
    for d in a.ids:
        seq = reg.at[d, "sequence"]; r = dict(design_id=d, length=len(seq))
        src = u.at[d, "sq_best_af2_h_source"] if d in u.index else np.nan
        r["best_af2_human_source"] = src
        qq = q[(q.design_id == d) & (q.species == "human") & (q.source.astype(str) == str(src)) & (q.prep == "original")]
        # exact structure file of the best AF2 human complex: the quality table names it (structure + sha256); the first row is used and all rows must agree on the hash
        if len(qq) == 0:
            r["note"] = "no coordinate-quality row for the best AF2 source"; rows.append(r); continue
        hs = sorted(set(qq.structure_sha256.astype(str)))
        r["best_af2_structure"] = qq.iloc[0].structure; r["best_af2_structure_sha256"] = qq.iloc[0].structure_sha256
        r["n_identical_copies_in_quality_table"] = len(qq); r["all_copies_same_hash"] = len(hs) == 1
        cif = f"{PROJ}/{qq.iloc[0].structure}"
        s, xyz_c, b_c = ca_and_b(cif, "Z")
        assert s == seq, f"{d}: AF2 binder chain sequence differs from the registry"
        r["af2_binder_plddt_median"] = round(float(np.median(b_c)), 1)
        esm = [p for p in (f"{x}/{d}.pdb" for x in ESM_DIRS) if os.path.exists(p)]
        if not esm:
            r["note"] = "no ESMFold monomer file"; rows.append(r); continue
        s2, xyz_e, b_e = ca_and_b(esm[0])
        assert s2 == seq, f"{d}: ESMFold sequence mismatch"
        r["esmfold_file"] = os.path.relpath(esm[0], PROJ); r["esmfold_file_sha256"] = sha(esm[0])
        r["esm_plddt_mean"] = round(float(b_e.mean()), 2); r["esm_plddt_median"] = round(float(np.median(b_e)), 2); r["esm_plddt_min"] = round(float(b_e.min()), 2)
        r["esm_frac_plddt_lt70"] = round(float((b_e < 70).mean()), 3)
        r["rmsd_esm_vs_af2_best_A"] = round(rmsd(xyz_e, xyz_c), 2)
        core = (b_e >= 70) & (b_c >= 70)
        r["core_rmsd_esm_vs_af2_best_A"] = round(rmsd(xyz_e, xyz_c, core), 2); r["core_frac"] = round(float(core.mean()), 3)
        r["monomer_flag_track_definition"] = "FLAG" if (r["rmsd_esm_vs_af2_best_A"] > 3.0 or r["esm_plddt_median"] < 70) else "ok"
        rows.append(r)
    out = pd.DataFrame(rows)
    tmp = a.out + ".tmp"; out.to_csv(tmp, sep="\t", index=False); os.replace(tmp, a.out)
    print(out.drop(columns=[c for c in ("best_af2_structure", "esmfold_file", "best_af2_structure_sha256", "esmfold_file_sha256") if c in out.columns]).to_string())


if __name__ == "__main__":
    main()

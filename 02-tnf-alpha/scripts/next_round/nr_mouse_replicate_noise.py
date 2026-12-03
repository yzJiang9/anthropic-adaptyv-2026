#!/usr/bin/env python
"""NR_mouse: WITHIN-species replicate noise floor for the binder pose, so that the cross-species RMSDs of
tables/nr_mouse_divergence.tsv can be read against the predictor's own reproducibility.

For every design and predictor: binder CA RMSD between two replicates of the SAME species (AF2 model_1 vs model_2, seed 0;
Boltz-2 seed 1 vs 2, 1 vs 3, 2 vs 3), after target-only superposition minimised over the three cyclic relabellings
(trimer_metrics.c3_pose_rmsd; same-species numbering, so no alignment mapping is needed).
Output: work/next_round/mouse/replicate_noise.tsv (not a tables/ deliverable; descriptive only).
"""
import csv, glob, os, sys
import gemmi

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/pilot")
from trimer_metrics import c3_pose_rmsd
sys.path.insert(0, f"{PROJ}/scripts/next_round")
from nr_mouse_divergence import DESIGNS, af2_rows, boltz_cif, read_model


def main():
    af2 = af2_rows()
    rows = []
    for d in DESIGNS:
        for sp in ("human", "mouse"):
            # AF2 model_1 vs model_2 (seed 0, fused_template)
            p = {}
            for mi in (1, 2):
                r = af2.get(d, {}).get((sp, f"model_{mi}_multimer_v3", "0"))
                if r:
                    p[mi] = f"{PROJ}/{r['cif']}"
            if len(p) == 2:
                try:
                    v = c3_pose_rmsd(read_model(p[1]), read_model(p[2]), ("A", "B", "C"))
                    rows.append(dict(design_id=d, species=sp, predictor="AF2-multimer-v3", pair="model_1_vs_model_2",
                                     binder_ca_rmsd=round(v["best_rmsd"], 2), c3_shift=v["best_shift"], n_target_ca=v["n_target_ca"]))
                except Exception as e:
                    rows.append(dict(design_id=d, species=sp, predictor="AF2-multimer-v3", pair="model_1_vs_model_2", note=str(e)[:80]))
            # Boltz-2 seed pairs
            cifs = {}
            for s in (1, 2, 3):
                tag, c = boltz_cif(d, sp, s)
                if c:
                    cifs[s] = c
            for s1, s2 in ((1, 2), (1, 3), (2, 3)):
                if s1 in cifs and s2 in cifs:
                    try:
                        v = c3_pose_rmsd(read_model(cifs[s1]), read_model(cifs[s2]), ("A", "B", "C"))
                        rows.append(dict(design_id=d, species=sp, predictor="Boltz-2", pair=f"seed_{s1}_vs_seed_{s2}",
                                         binder_ca_rmsd=round(v["best_rmsd"], 2), c3_shift=v["best_shift"], n_target_ca=v["n_target_ca"]))
                    except Exception as e:
                        rows.append(dict(design_id=d, species=sp, predictor="Boltz-2", pair=f"seed_{s1}_vs_seed_{s2}", note=str(e)[:80]))
    out = f"{PROJ}/work/next_round/mouse/replicate_noise.tsv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cols = ["design_id", "species", "predictor", "pair", "binder_ca_rmsd", "c3_shift", "n_target_ca", "note"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", restval="")
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows")


if __name__ == "__main__":
    main()

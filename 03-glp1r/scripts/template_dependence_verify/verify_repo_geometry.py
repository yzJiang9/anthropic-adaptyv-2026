#!/usr/bin/env python
"""Reproducibility check: re-run the repo geometry code (evaluate.run_geometry, same call as template_dependence.strata_geometry) on the raw CIFs of the sampled cells and
compare every geom_* column with the stored per-structure value. Output only below tmp/tdep_verify/geom_rerun."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from glp1r_design import evaluate as EV
ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")
OUT = ROOT / "tmp/tdep_verify/geom_rerun"
cells = json.loads((ROOT / "tmp/tdep_verify/random_cells.json").read_text())["cells"]
cells += [{"model": "6X18_active", "arm": "none", "binder": "CTRL-GLP1-7-36NH2"}, {"model": "6X18_active", "arm": "soft", "binder": "G1R-PEP1-defab2c10f24"}, {"model": "7KI0_active", "arm": "soft", "binder": "CTRL-GLP1-9-36NH2"}]
idx = pd.read_csv(ROOT / "runs/20261016_controls_001/controls/predictions_index.tsv", sep="\t", low_memory=False)
pub = pd.read_csv(ROOT / "reports/template_dependence_per_structure.tsv", sep="\t", low_memory=False).set_index("prediction_id")
cols = ["cand_id", "prediction_id", "structure_path", "receptor_model_id", "receptor_state", "receptor_chain", "designed_chain", "receptor_numbering", "receptor_construct", "terminal_scenario",
        "template_mode", "seed", "design_first_residue", "design_last_residue"]
TM = {"forced": "receptor_template_only", "soft": "receptor_template_only", "none": "none"}
tot_bad = {}
n_cmp = 0
for (m, a), grp in pd.DataFrame(cells).groupby(["model", "arm"]):
    sub = idx[(idx.receptor_model_id == m) & (idx.arm == a) & (idx.binder_id.isin(list(grp.binder)))]
    man = pd.DataFrame({"cand_id": sub.binder_id, "prediction_id": sub.prediction_id, "structure_path": sub.structure_path, "receptor_model_id": m, "receptor_state": sub.receptor_state,
                        "receptor_chain": sub.receptor_chain, "designed_chain": sub.designed_chain, "receptor_numbering": "auto", "receptor_construct": m, "terminal_scenario": "mature",
                        "template_mode": TM[a], "seed": sub.replicate, "design_first_residue": sub.design_first_residue, "design_last_residue": sub.design_last_residue})[cols]
    d = OUT / f"{m}__{a}"
    d.mkdir(parents=True, exist_ok=True)
    man.to_csv(d / "manifest.tsv", sep="\t", index=False)
    rc = EV.run_geometry(d / "manifest.tsv", d, state="active", reference_model=m, write_mechanism=False, force=True)
    print(m, a, "rc", rc, "n", len(man), flush=True)
    g = pd.read_csv(d / "geom_structures.tsv", sep="\t", low_memory=False).set_index("prediction_id")
    for c in [c for c in g.columns if c.startswith("geom_") and c in pub.columns]:
        x = g.loc[sub.prediction_id, c]; y = pub.loc[sub.prediction_id, c]
        xn = pd.to_numeric(x, errors="coerce"); yn = pd.to_numeric(y, errors="coerce")
        if xn.notna().sum() + yn.notna().sum() > 0 and (xn.notna().any() or yn.notna().any()) and not (x.map(lambda v: str(v) in ("True", "False")).any()):
            diff = ((xn - yn).abs() > 1e-6) | (xn.isna() != yn.isna())
        else:
            diff = x.astype(str).fillna("") .values != y.astype(str).fillna("").values
            diff = pd.Series(diff, index=x.index)
        n_cmp += len(diff)
        if diff.any():
            tot_bad[c] = tot_bad.get(c, 0) + int(diff.sum())
print("compared values:", n_cmp, "columns with any difference:", tot_bad)
Path(ROOT / "tmp/tdep_verify/geom_rerun_summary.json").write_text(json.dumps({"n_compared": n_cmp, "columns_with_differences": tot_bad}, indent=1))

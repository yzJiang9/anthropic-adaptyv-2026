#!/usr/bin/env python
"""GPU-path check of scripts/shortlist/esmfold_monomer.py: compares the 3-design GPU test (job 12374439, RTX 3090, fp16 language model) with the CPU run used for the 22 designs (job 12372077):
mean pLDDT, pTM, CA RMSD after superposition.  Output: work/shortlist/esmfold_gpu_test/compare_gpu_cpu.tsv"""
import os
import sys

import gemmi
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/scripts/pilot")
from common import SHORT
import trimer_metrics as tm

g = pd.read_csv(f"{SHORT}/esmfold_gpu_test/out/esm_monomer_metrics.tsv", sep="\t").set_index("name")
c = pd.read_csv(f"{SHORT}/esmfold/esm_monomer_metrics.tsv", sep="\t").set_index("name")


def ca(p):
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for r in gemmi.read_structure(p)[0][0] for a in r if a.name == "CA"])


rows = []
for d in g.index:
    P, Q = ca(f"{SHORT}/esmfold_gpu_test/out/{d}.pdb"), ca(f"{SHORT}/esmfold/{d}.pdb")
    R, t = tm.kabsch(P, Q)
    rows.append(dict(design_id=d, mean_plddt_gpu=g.at[d, "mean_plddt"], mean_plddt_cpu=c.at[d, "mean_plddt"], ptm_gpu=g.at[d, "ptm"], ptm_cpu=c.at[d, "ptm"],
                     ca_rmsd_gpu_vs_cpu_A=round(float(np.sqrt(np.mean(np.sum(((P @ R + t) - Q) ** 2, axis=1)))), 4), seconds_gpu=g.at[d, "seconds"], seconds_cpu=c.at[d, "seconds"]))
df = pd.DataFrame(rows)
df.to_csv(f"{SHORT}/esmfold_gpu_test/compare_gpu_cpu.tsv", sep="\t", index=False)
print(df.to_string(index=False))

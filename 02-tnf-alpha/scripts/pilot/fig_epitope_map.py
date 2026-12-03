#!/usr/bin/env python
"""1D epitope map: contact classes from the complexes analysis (references/epitope_sets/epitope_matrix_by_class.tsv), mouse differences and
the three hotspot hypotheses. Hotspot definitions are imported from make_specs.EPITOPES so figure and specs cannot diverge."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from make_specs import EPITOPES
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
m = pd.read_csv(f"{PROJ}/references/epitope_sets/epitope_matrix_by_class.tsv", sep="\t")
pos = m.human_mature_position.to_numpy()
col = lambda c: m[c].to_numpy(dtype=float)
colors = {"E1_upper": "#d62728", "E2_lower": "#1f77b4", "E3_center": "#2ca02c"}
ypos = {"E1_upper": 3, "E2_lower": 2, "E3_center": 1}
fig, ax = plt.subplots(5, 1, figsize=(12, 7.6), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 0.55, 1.2]})
ax[0].bar(pos, col("n_groups_core_receptor_TNFR1") / 3.0, color="#444", width=0.9); ax[0].set_ylabel("TNFR1 core\n(fraction of 3\ngrooves)")
ax[1].bar(pos, col("n_groups_core_receptor_TNFR2"), color="#888", width=0.9); ax[1].set_ylabel("TNFR2 core\n(3ALQ, 1 groove;\nK65S/K90P in 3ALQ)")
ax[2].bar(pos - 0.2, np.minimum(col("n_groups_core_antibody"), 4) / 4.0, color="#9467bd", width=0.4, label="antibodies")
ax[2].bar(pos + 0.2, np.minimum(col("n_groups_core_nanobody"), 2) / 2.0, color="#ff7f0e", width=0.4, label="nanobodies")
ax[2].set_ylabel("core contact\nfraction"); ax[2].legend(loc="upper right", fontsize=7, ncol=2)
ax[3].bar(pos, 1 - m.human_mouse_identical.fillna(0).to_numpy(dtype=float), color="#e377c2", width=0.9); ax[3].set_ylabel("differs\nin mouse"); ax[3].set_yticks([0, 1])
for name, e in EPITOPES.items():
    items = [(k, "o") for k in e["donor"]] + [(k, "s") for k in e["neighbor"]]
    items.sort()
    for n, (k, mk) in enumerate(items):
        ax[4].scatter(k, ypos[name], s=70, color=colors[name], marker=mk)
        ax[4].text(k, ypos[name] + (0.2 if n % 2 == 0 else -0.33), f"{m.human_residue[k - 1]}{k}", ha="center", fontsize=7)
ax[4].set_yticks([1, 2, 3]); ax[4].set_yticklabels(["E3_center", "E2_lower", "E1_upper"]); ax[4].set_ylim(0.4, 3.8)
ax[4].set_xlabel("TNF-alpha human mature numbering (V77 = 1); circles = hotspots on the face-1 (donor) protomer, squares = face-2 (neighbour) protomer")
for a in ax: a.set_xlim(1, 157)
for a in ax[:4]: a.spines[["top", "right"]].set_visible(False)
fig.suptitle("TNF-alpha receptor groove: structure-derived contact classes, human-mouse differences and the three hotspot hypotheses", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(f"{PROJ}/reports/figures/epitope_map_1d.png", dpi=170)
print("saved")

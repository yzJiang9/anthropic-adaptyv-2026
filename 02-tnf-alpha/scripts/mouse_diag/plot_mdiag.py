#!/usr/bin/env python
"""Track 'mouse': strip plots of the design-level mean ipSAE per protocol (tables/mouse_diag_designlevel.tsv) -> work/mouse_diag/figs/*.png

Form: dodged strip plot (one column per protocol, three role groups: POS = the 3 mouse binders, NEG9 = the 9 human binders that do not bind mouse, DECOY = the 2 human non-binders),
the pre-registered PASS threshold ipSAE >= 0.50 as a reference line. Colours: categorical slots 1-2 of the reference palette (blue, orange; validated with
dataviz/scripts/validate_palette.py --pairs all, light surface) + the muted grey for the context group; identity is ALSO carried by marker shape (circle / diamond / square)
and by the legend; the numbers behind every dot are in tables/mouse_diag_designlevel.tsv and in the report tables (table view = relief for the sub-3:1 grey).
usage: plot_mdiag.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
STYLE = {"POS": dict(color="#2a78d6", marker="o", label="mouse binders (POS, n=3)"),
         "NEG9": dict(color="#eb6834", marker="D", label="human binders that do not bind mouse (NEG9, n=9)"),
         "DECOY": dict(color="#898781", marker="s", label="non-binders of both species (DECOY, n=2)")}
OFFSET = {"POS": -0.27, "NEG9": 0.0, "DECOY": 0.27}
ORDER_B = ["B0_cal2_orig", "B0_s2", "B0_s3", "B1_msa", "B1_msa_s2", "B1_msa_s3", "B1b_msa_uniref", "B1b_msa_uniref_s2", "B1b_msa_uniref_s3", "B2_tpl", "B3_notpl", "B4a_rec10", "B4b_steps500", "B5_ds5", "B6a_forcefalse", "B6b_thr5", "B6c_thr10"]
ORDER_A = ["A0_cal2_orig", "A1_chtpl", "A2_tpl", "A2h_5m2i", "A3_rec12", "A4_msa", "A5_models345"]


def panel(ax, dl, protos, species, title):
    ax.set_facecolor(SURFACE)
    for i, p in enumerate(protos):
        d = dl[(dl.protocol == p) & (dl.species == species)]
        for role, st in STYLE.items():
            v = d[d.role == role].sort_values("design_id").ipsae_mean.values
            if len(v) == 0:
                continue
            n = len(v)
            jit = np.linspace(-0.09, 0.09, n) if n > 1 else np.zeros(1)
            if role == "NEG9":
                jit = np.array([-0.11, -0.055, 0, 0.055, 0.11, -0.083, -0.028, 0.028, 0.083])[:n]
            ax.plot(i + OFFSET[role] + jit, v, linestyle="none", marker=st["marker"], markersize=6.2, markerfacecolor=st["color"], markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=3)
            ax.plot([i + OFFSET[role] - 0.10, i + OFFSET[role] + 0.10], [v.mean(), v.mean()], color=INK, linewidth=1.6, solid_capstyle="round", zorder=4)
    ax.axhline(0.5, color=INK2, linewidth=1.0, zorder=2)
    ax.text(len(protos) - 0.45, 0.515, "PASS: ipSAE ≥ 0.50", ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlim(-0.6, len(protos) - 0.4)
    ax.set_ylim(-0.04, 1.02)
    ax.set_xticks(range(len(protos)))
    ax.set_xticklabels([p.replace("_cal2_orig", "\n(campaign)").replace("_", "\n", 1) for p in protos], fontsize=7.5, color=INK2)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="y", labelsize=8, colors=MUTED, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("design-level mean ipSAE", fontsize=8.5, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="semibold", pad=8)


def main():
    dl = pd.read_csv(f"{PROJ}/tables/mouse_diag_designlevel.tsv", sep="\t")
    sm = pd.read_csv(f"{PROJ}/tables/mouse_diag_summary.tsv", sep="\t")
    ok = set(sm[(sm.n_human_covered == 14) & ((sm.n_mouse_covered == 14) | sm.protocol.str.startswith("A2h"))].protocol)      # complete protocols only
    dl = dl[dl.protocol.isin(ok)]
    outdir = f"{PROJ}/work/mouse_diag/figs"
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    have = set(dl.protocol)
    for species, fname, ttl in (("mouse", "fig_mouse_ipsae.png", "Mouse ipSAE"), ("human", "fig_human_control.png", "Human control: ipSAE of the same sequences")):
        has = lambda p: bool(((dl.protocol == p) & (dl.species == species)).any())
        pb = [p for p in ORDER_B if has(p)]
        pa = [p for p in ORDER_A if has(p)]
        fig, axes = plt.subplots(2, 1, figsize=(max(7.5, 0.62 * max(len(pb), len(pa)) + 2.4), 7.6), dpi=170, facecolor=SURFACE,
                                 gridspec_kw=dict(height_ratios=[1, 1], hspace=0.55))
        panel(axes[0], dl, pb, species, f"{ttl}: Boltz-2 (seed 1 unless the column says otherwise)")
        panel(axes[1], dl, pa, species, f"{ttl}: AF2-multimer v3 (models 1+2 unless the column says otherwise)")
        handles = [Line2D([0], [0], linestyle="none", marker=st["marker"], markersize=6.2, markerfacecolor=st["color"], markeredgecolor=SURFACE, markeredgewidth=1.0, label=st["label"]) for st in STYLE.values()]
        handles.append(Line2D([0], [0], color=INK, linewidth=1.6, label="group mean"))
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.8, labelcolor=INK2, bbox_to_anchor=(0.5, -0.005))
        fig.savefig(f"{outdir}/{fname}", bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)
        print("wrote", f"{outdir}/{fname}")


if __name__ == "__main__":
    sys.exit(main())

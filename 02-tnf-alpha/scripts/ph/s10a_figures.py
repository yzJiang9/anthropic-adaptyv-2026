#!/usr/bin/env python
"""Figures for reports/target_ionization.md  ->  targets/ph/figures/*.png

Design (dataviz skill): two categorical series only (human = slot-1 blue #2a78d6, mouse = slot-2 orange #eb6834; validated on surface #fcfcfb: all checks
PASS, CVD dE 24.7, normal-vision dE 33.6, contrast >= 3:1), thin marks, hairline solid grid, legends present, selective direct labels, no dual axis,
secondary encoding by marker fill / line style (hollow = pH 7.4, filled = pH 6.0; solid = total, dotted = His only).
Fig 1 net_charge_vs_pH.png      (a) net charge of the trimer vs pH, (b) change relative to pH 7.4: all groups vs His only
Fig 2 his_pKa_vs_burial.png     PROPKA pKa of every His (trimer) vs relative SASA; window 5-8 and the two assay pH values
Fig 3 groove_potential_pH.png   area-weighted mean potential on the groove surface patches at pH 7.4 (hollow) and 6.0 (filled)
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_ph import *   # noqa

FIG = os.path.join(PH, "figures")
os.makedirs(FIG, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"human": "#2a78d6", "mouse": "#eb6834"}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "normal",
                     "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6})


def style(ax):
    ax.grid(True, axis="both", linestyle="-")
    ax.set_axisbelow(True)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def fig_charge():
    d = pd.read_csv(os.path.join(PH, "net_charge_vs_pH_scan.tsv"), sep="\t")
    d = d[(d.charge_model == "construct") & d.variant.isin(["human", "mouse"])]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    ax = axs[0]
    for sp in ("human", "mouse"):
        s = d[d.variant == sp]
        ax.plot(s.pH, s.Q_total, color=COL[sp], label=sp)
        ax.text(8.03, s.Q_total.iloc[-1], f"{sp}", color=INK, va="center", fontsize=8.5)
    for ph in (6.0, 7.4):
        ax.axvline(ph, color=INK2, lw=0.8)
        ax.text(ph, ax.get_ylim()[1], f" pH {ph}", color=INK2, fontsize=8, va="top", ha="left")
    ax.set_xlabel("pH"); ax.set_ylabel("net charge of the trimer (e)")
    ax.set_title("(a) Net charge from PROPKA pKa (Henderson-Hasselbalch)")
    ax.set_xlim(5, 8); style(ax)
    ax = axs[1]
    for sp in ("human", "mouse"):
        s = d[d.variant == sp].set_index("pH")
        q0 = s.loc[7.5 if 7.5 in s.index else s.index[np.argmin(abs(s.index - 7.4))]]
        # reference exactly pH 7.4 from the table of end-point values
        tot = pd.read_csv(os.path.join(PH, "net_charge_trimer_vs_pH.tsv"), sep="\t")
        t74 = tot[(tot.variant == sp) & (tot.charge_model == "construct") & (tot.pH == 7.4)].iloc[0]
        ax.plot(s.index, s.Q_total - t74.Q_total, color=COL[sp], ls="-")
        ax.plot(s.index, s.Q_His_only - t74.Q_His_only, color=COL[sp], ls=":")
    for ph in (6.0, 7.4):
        ax.axvline(ph, color=INK2, lw=0.8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("pH"); ax.set_ylabel("charge change relative to pH 7.4 (e)")
    ax.set_title("(b) All groups (solid) vs His only (dotted)")
    ax.set_xlim(5, 8); style(ax)
    handles = [Line2D([0], [0], color=COL["human"], lw=1.6, label="human"), Line2D([0], [0], color=COL["mouse"], lw=1.6, label="mouse"),
               Line2D([0], [0], color=INK2, lw=1.6, ls="-", label="all titratable groups"), Line2D([0], [0], color=INK2, lw=1.6, ls=":", label="His only")]
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=8)
    fig.savefig(os.path.join(FIG, "net_charge_vs_pH.png"), dpi=170)
    plt.close(fig)


def fig_his():
    h = pd.read_csv(os.path.join(PH, "his_inventory.tsv"), sep="\t")
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.axhspan(5.0, 8.0, color="#eeedea", lw=0)
    for ph in (6.0, 7.4):
        ax.axhline(ph, color=INK2, lw=0.8)
        ax.text(101.5, ph, f"pH {ph}", color=INK2, fontsize=8, va="center")
    for sp in ("human", "mouse"):
        s = h[h.species == sp]
        groove = s.groove_lining_member != "no"
        ax.scatter(s[~groove].rSASA_trimer_pct, s[~groove].pKa_trimer, s=34, color=COL[sp], edgecolor=SURF, linewidth=1.2, marker="o", zorder=3)
        ax.scatter(s[groove].rSASA_trimer_pct, s[groove].pKa_trimer, s=52, color=COL[sp], edgecolor=SURF, linewidth=1.2, marker="^", zorder=3)
        off = {("human", "A"): (6, 4), ("human", "B"): (-34, 5), ("human", "C"): (6, -10), ("mouse", "A"): (6, 5), ("mouse", "B"): (-36, -12), ("mouse", "C"): (6, 5)}
        for r in s[groove].itertuples():
            ax.annotate(f"H{r.mature_position} ({r.chain})", (r.rSASA_trimer_pct, r.pKa_trimer), textcoords="offset points", xytext=off[(sp, r.chain)], fontsize=7.5, color=INK)
    ax.set_xlim(-2, 100); ax.set_ylim(2.5, 8.5)
    ax.set_xlabel("relative SASA of the His residue in the trimer (%)"); ax.set_ylabel("PROPKA pKa (trimer)")
    ax.set_title("Histidines: only the exposed groove His approach pH 6")
    style(ax)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=COL["human"], markeredgecolor=SURF, markersize=7, label="human, core/buried His15, His78"),
               Line2D([0], [0], marker="^", color="none", markerfacecolor=COL["human"], markeredgecolor=SURF, markersize=8, label="human, groove His73 (3 chains)"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor=COL["mouse"], markeredgecolor=SURF, markersize=7, label="mouse, core/buried His15, His77"),
               Line2D([0], [0], marker="^", color="none", markerfacecolor=COL["mouse"], markeredgecolor=SURF, markersize=8, label="mouse, groove His20 (3 chains)")]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=7.5)
    fig.savefig(os.path.join(FIG, "his_pKa_vs_burial.png"), dpi=170)
    plt.close(fig)


def fig_potential():
    p = os.path.join(PH, "electrostatics_groove_summary.tsv")
    if not os.path.exists(p):
        print("electrostatics summary missing; skip fig 3")
        return
    d = pd.read_csv(p, sep="\t")
    d = d[(d.nterm == "neutralN") & d.model.isin(["human", "mouse"]) & d.groove.isin(["A-B", "B-C", "C-A"])]
    patches = [("P1_lining_union_SAS", "(a) SAS of groove-lining residues (TNFR1 + TNFR2 footprint)"), ("P2_TNFR2_contact_SAS(3ALQ superposition)", "(b) SAS within 4 A of the superposed TNFR2")]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True, constrained_layout=True)
    rows = [(m, g) for m in ("human", "mouse") for g in ("A-B", "B-C", "C-A")]
    for ax, (patch, title) in zip(axs, patches):
        for i, (m, g) in enumerate(rows):
            r = d[(d.model == m) & (d.groove == g) & (d.patch == patch)].iloc[0]
            y = len(rows) - 1 - i
            ax.plot([r.phi_pH7p4_mean, r.phi_pH6p0_mean], [y, y], color=COL[m], lw=1.4, zorder=2)
            ax.scatter([r.phi_pH7p4_mean], [y], s=44, facecolor=SURF, edgecolor=COL[m], linewidth=1.6, zorder=3)
            ax.scatter([r.phi_pH6p0_mean], [y], s=44, facecolor=COL[m], edgecolor=COL[m], linewidth=1.6, zorder=3)
            ax.text(max(r.phi_pH7p4_mean, r.phi_pH6p0_mean) + 0.08, y, f"{r.dphi_6p0_minus_7p4_mean:+.2f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{m} {g}" for m, g in rows][::-1])
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel("area-weighted mean potential (kT/e)")
        ax.set_title(title, fontsize=9)
        style(ax)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=SURF, markeredgecolor=INK2, markeredgewidth=1.5, markersize=7, label="pH 7.4"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor=INK2, markeredgecolor=INK2, markersize=7, label="pH 6.0"),
               Line2D([0], [0], color=COL["human"], lw=1.6, label="human"), Line2D([0], [0], color=COL["mouse"], lw=1.6, label="mouse")]
    axs[1].legend(handles=handles, frameon=False, loc="lower right", fontsize=8, ncol=2)
    fig.suptitle("Mean electrostatic potential on the receptor-groove surface (number = pH 6.0 minus pH 7.4)", fontsize=9.5, color=INK2)
    fig.savefig(os.path.join(FIG, "groove_potential_pH.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_charge()
    fig_his()
    fig_potential()
    print("figures written to", FIG)

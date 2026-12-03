#!/usr/bin/env python
"""Step 08: figures (matplotlib) for the structure-derived TNF-alpha epitope map.

Reads  references/epitope_sets/{epitope_matrix_by_class.tsv, epitope_matrix_by_binder_core.tsv, binder_sites.tsv, footprint_overlap_pairs.tsv}
Writes references/epitope_sets/figures/
   tnf_epitope_classes_by_position.{png,pdf}   (required figure: positions coloured by number of binder classes touching them)
   tnf_epitope_tracks_by_binder.{png,pdf}      (supplement: one row per binder group/site)
   tnf_footprint_overlap_matrix.{png,pdf}      (supplement: pairwise footprint Jaccard in the common 1TNF frame)
Colour logic (dataviz method): magnitude -> ONE hue, light->dark (blue ramp steps 100..700); counts 1..4 -> ordinal steps 250/350/500/650
(validated with --ordinal, light mode).  Text uses ink tokens, never the data colour.  Light surface only (static report figure).
"""
import os, sys, re
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
EP = f"{PROJ}/references/epitope_sets"
FIG = f"{EP}/figures"
os.makedirs(FIG, exist_ok=True)

SURFACE = "#fcfcfb"; INK = "#0b0b0b"; INK2 = "#52514e"; GRID = "#e6e5e1"; MUTED = "#8a8984"
RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("blue_seq", RAMP)
CMAP.set_bad(SURFACE)
ORD = {1: "#86b6ef", 2: "#5598e7", 3: "#256abf", 4: "#104281"}

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

LABEL_RES = {21: "Q21", 32: "R32", 59: "Y59", 87: "Y87", 119: "Y119", 143: "D143", 146: "E146"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIG}/{name}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def fig1():
    c = pd.read_csv(f"{EP}/epitope_matrix_by_class.tsv", sep="\t", keep_default_na=False)
    pos = c["human_mature_position"].to_numpy()
    cnt = c["n_classes_core_of4"].to_numpy()
    # number of binder groups per class (class aggregate = primary set, site1)
    s = pd.read_csv(f"{EP}/binder_sites.tsv", sep="\t", keep_default_na=False)
    agg = s[s["counted_in_class_aggregates"] == 1].drop_duplicates("group_key")
    ng = agg["binder_class"].value_counts().to_dict()
    rows = [("Receptor TNFR2", "n_groups_core_receptor_TNFR2", ng.get("receptor_TNFR2", 0)),
            ("Receptor TNFR1", "n_groups_core_receptor_TNFR1", ng.get("receptor_TNFR1", 0)),
            ("Antibody (Fab/Fv)", "n_groups_core_antibody", ng.get("antibody", 0)),
            ("Nanobody / VNAR", "n_groups_core_nanobody", ng.get("nanobody", 0)),
            ("Small molecule", "n_groups_core_small_molecule", ng.get("small_molecule", 0)),
            ("Other engineered / viral*", "n_groups_core_other_binder", ng.get("other_binder", 0))]
    M = np.array([c[col].to_numpy(dtype=float) / max(1, n) for _, col, n in rows])
    fig = plt.figure(figsize=(11.2, 5.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.1, 2.6, 0.35], width_ratios=[1, 0.012], hspace=0.12, wspace=0.02)
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[1, 0], sharex=axA); axC = fig.add_subplot(gs[2, 0], sharex=axA)
    # ---- panel A: bars coloured by number of classes (ordinal ramp)
    for k in (1, 2, 3, 4):
        m = cnt == k
        axA.bar(pos[m], cnt[m], width=0.8, color=ORD[k], linewidth=0, zorder=3)
    axA.set_ylim(0, 4.6); axA.set_yticks([0, 1, 2, 3, 4]); axA.set_ylabel("binder classes touching\n(of 4)")
    axA.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0); axA.set_axisbelow(True)
    for sp in ("top", "right"):
        axA.spines[sp].set_visible(False)
    plt.setp(axA.get_xticklabels(), visible=False)
    for p, lab in LABEL_RES.items():
        h = cnt[p - 1]
        axA.text(p, h + 0.12, lab, rotation=90, fontsize=6.2, ha="center", va="bottom", color=INK2)
    present = [k for k in (1, 2, 3, 4) if (cnt == k).any()]
    handles = [Patch(facecolor=ORD[k], label=str(k)) for k in present]
    leg = axA.legend(handles=handles, title="classes", ncol=len(handles), frameon=False, loc="upper left", fontsize=7, title_fontsize=7,
                     handlelength=1.1, columnspacing=0.8)
    leg.get_title().set_color(INK2)
    axA.set_title("TNF-α mature positions touched by binder classes (structure-derived 'core' residues)", loc="left", fontsize=10, color=INK, pad=14)
    axA.text(0, 1.02, "core residue = heavy-atom contact ≤ 4.5 Å AND ΔSASA ≥ 1 Å² (probe 1.4 Å); classes: receptor (TNFR1/2), antibody, nanobody/VNAR, small molecule; "
                      "max observed = %d" % cnt.max(), transform=axA.transAxes, fontsize=7, color=INK2, va="bottom")
    # ---- panel B: per-class fraction heatmap
    X = np.arange(0.5, len(pos) + 1.5)
    Mm = np.ma.masked_where(M <= 0, M)
    axB.pcolormesh(X, np.arange(len(rows) + 1), Mm, cmap=CMAP, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=0.5, rasterized=True)
    axB.set_ylim(len(rows), 0)
    axB.set_yticks(np.arange(len(rows)) + 0.5)
    axB.set_yticklabels([f"{r[0]}  (n={r[2]})" for r in rows], fontsize=7.5, color=INK)
    axB.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left", "bottom"):
        axB.spines[sp].set_visible(False)
    axB.axhline(len(rows) - 1, color=GRID, linewidth=0.8)
    plt.setp(axB.get_xticklabels(), visible=False)
    axB.tick_params(axis="x", length=0)
    # ---- panel C: human/mouse identity strip (ticks where the aligned mouse residue differs)
    ident = c["human_mouse_identical"].to_numpy()
    diff = pos[ident == 0]
    axC.vlines(diff, 0, 1, color=INK2, linewidth=0.9)
    axC.set_ylim(0, 1); axC.set_yticks([])
    axC.set_ylabel("")
    axC.text(-0.005, 0.5, "human ≠ mouse", transform=axC.transAxes, ha="right", va="center", fontsize=7.5, color=INK)
    for sp in ("top", "right", "left"):
        axC.spines[sp].set_visible(False)
    axC.set_xlim(0.5, len(pos) + 0.5)
    axC.set_xticks(np.arange(10, 158, 10)); axC.set_xticks(np.arange(5, 158, 10), minor=True)
    axC.set_xlabel("human mature position (1 = V77 of UniProt P01375); mouse positions via global alignment (T72 has no mouse partner)")
    # ---- colourbar legend for panel B
    cax = fig.add_subplot(gs[1, 1])
    grad = np.linspace(1, 0, 256).reshape(-1, 1)
    cax.imshow(grad, aspect="auto", cmap=CMAP, extent=[0, 1, 0, 1])
    cax.set_xticks([]); cax.yaxis.tick_right(); cax.set_yticks([0, 0.5, 1]); cax.set_yticklabels(["0", "0.5", "1"], fontsize=7)
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.set_ylabel("fraction of the class's binders\ncontacting the position", fontsize=7, labelpad=26, rotation=270, color=INK2)
    cax.yaxis.set_label_position("right")
    fig.text(0.01, -0.035, "*other engineered/viral = tetranectin CTLD (3L9J), poxvirus 2L (3IT8), bicyclic peptide M21 (4TWT), alpha-peptide (7TA3): shown for context, NOT counted in the 4-class number.\n"
             "Primary set only (supplementary entries 5M2J, 8Z8M and secondary ligand sites excluded). Receptor TNFR1 includes 7KP7 (mouse TNF, human-equivalent numbering). "
             "Labelled residues have verified literature statements (receptor contact / mutagenesis, or small-molecule pocket); see report.",
             fontsize=6.3, color=INK2, ha="left", va="top", linespacing=1.5)
    save(fig, "tnf_epitope_classes_by_position")


def short_label(gk):
    pid = gk.split(":")[0]
    nm = gk.split(":", 1)[1]
    nm = re.sub(r"\(P\d+\) ECD", "", nm)
    nm = nm.replace("(human receptor on MOUSE TNF)", "[mouse TNF]").replace("(cryo-EM binary cluster)", "(cryo-EM)")
    nm = nm.replace(" (PDB entity 'Anti-(ED-B) scFV')", "").replace("Yaba-like disease virus 2L protein", "viral 2L")
    nm = nm.replace("tetranectin-derived TNF antagonist", "tetranectin CTLD").replace(" (CCD 307)", "").replace(" (CCD JNI)", "")
    nm = nm.replace("UCB benzimidazole A6Y", "UCB A6Y").replace("isoquinoline cpd 4 (UTM)", "isoquinoline UTM").replace("compound 1 (A1CB1)", "cpd 1 A1CB1")
    nm = nm.replace("quinoline VGY", "quinoline VGY").replace("bicyclic peptide M21", "bicyclic peptide M21")
    nm = nm.replace(" (supplementary)", " (suppl.)")
    return f"{pid} {nm}".strip()


def fig2():
    m = pd.read_csv(f"{EP}/epitope_matrix_by_binder_core.tsv", sep="\t", keep_default_na=False)
    s = pd.read_csv(f"{EP}/binder_sites.tsv", sep="\t", keep_default_na=False).drop_duplicates("group_key")
    cls = dict(zip(s["group_key"], s["binder_class"]))
    order_cls = ["receptor_TNFR2", "receptor_TNFR1", "antibody", "nanobody", "small_molecule", "other_binder"]
    names = {"receptor_TNFR2": "receptor TNFR2", "receptor_TNFR1": "receptor TNFR1", "antibody": "antibody", "nanobody": "nanobody / VNAR",
             "small_molecule": "small molecule", "other_binder": "other engineered / viral"}
    cols = [c for c in m.columns if c not in ("human_mature_position", "human_residue")]
    cols = sorted(cols, key=lambda g: (order_cls.index(cls[g]), "(suppl" in g or "[site" in g and "[site1]" not in g, g))
    pos = m["human_mature_position"].to_numpy()
    Mx = np.array([m[g].to_numpy(dtype=float) for g in cols])
    n = len(cols)
    fig, ax = plt.subplots(figsize=(11.2, 0.22 * n + 1.9))
    X = np.arange(0.5, len(pos) + 1.5)
    ax.pcolormesh(X, np.arange(n + 1), np.ma.masked_where(Mx <= 0, Mx), cmap=CMAP, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=0.5, rasterized=True)
    ax.set_ylim(n, 0)
    ax.set_yticks(np.arange(n) + 0.5); ax.set_yticklabels([short_label(g) for g in cols], fontsize=6.8, color=INK)
    ax.tick_params(axis="y", length=0)
    prev = None
    for i, g in enumerate(cols):
        c = cls[g]
        if prev is not None and c != prev:
            ax.axhline(i, color=INK2, linewidth=0.6)
        prev = c
    # class bracket labels on the right
    for c in order_cls:
        idx = [i for i, g in enumerate(cols) if cls[g] == c]
        if idx:
            ax.text(len(pos) + 4, np.mean(idx) + 0.5, names[c], fontsize=7.5, color=INK, va="center", ha="left", rotation=0)
    ax.set_xlim(0.5, len(pos) + 0.5)
    ax.set_xticks(np.arange(10, 158, 10)); ax.set_xticks(np.arange(5, 158, 10), minor=True)
    ax.set_xlabel("human mature position (1 = V77 of UniProt P01375)")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Core epitope residues of every analysed TNF-α binder (fraction of the entry's binder copies)", loc="left", fontsize=10, color=INK, pad=10)
    sm = mpl.cm.ScalarMappable(cmap=CMAP, norm=mpl.colors.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.025, pad=0.07, aspect=40)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, length=0)
    cb.set_label("fraction of copies in which the residue is core (contact ≤ 4.5 Å and ΔSASA ≥ 1 Å²)", fontsize=7, color=INK2)
    save(fig, "tnf_epitope_tracks_by_binder")


def fig3():
    o = pd.read_csv(f"{EP}/footprint_overlap_pairs.tsv", sep="\t", keep_default_na=False)
    s = pd.read_csv(f"{EP}/binder_sites.tsv", sep="\t", keep_default_na=False).drop_duplicates("group_key")
    cls = dict(zip(s["group_key"], s["binder_class"]))
    order_cls = ["receptor_TNFR2", "receptor_TNFR1", "antibody", "nanobody", "small_molecule", "other_binder"]
    groups = sorted(set(o["binder_A"]) | set(o["binder_B"]), key=lambda g: (order_cls.index(cls[g]), g))
    # drop secondary / sporadic ligand sites for readability
    groups = [g for g in groups if not re.search(r"\[site[2-9]\]", g)]
    idx = {g: i for i, g in enumerate(groups)}
    n = len(groups)
    J = np.full((n, n), np.nan)
    for r in o.itertuples():
        if r.binder_A in idx and r.binder_B in idx:
            J[idx[r.binder_A], idx[r.binder_B]] = J[idx[r.binder_B], idx[r.binder_A]] = float(r.jaccard)
    np.fill_diagonal(J, 1.0)
    fig, ax = plt.subplots(figsize=(8.6, 8.2))
    ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), np.ma.masked_invalid(J), cmap=CMAP, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=0.5)
    ax.set_xlim(0, n); ax.set_ylim(n, 0)
    lab = [short_label(g) for g in groups]
    ax.set_xticks(np.arange(n) + 0.5); ax.set_xticklabels(lab, rotation=90, fontsize=6.2, color=INK)
    ax.set_yticks(np.arange(n) + 0.5); ax.set_yticklabels(lab, fontsize=6.2, color=INK)
    ax.tick_params(length=0)
    prev = None
    for i, g in enumerate(groups):
        c = cls[g]
        if prev is not None and c != prev:
            ax.axhline(i, color=INK2, linewidth=0.5); ax.axvline(i, color=INK2, linewidth=0.5)
        prev = c
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Pairwise overlap of TNF-α footprints in the common 1TNF frame (Jaccard of core residues)", loc="left", fontsize=9.5, color=INK, pad=10)
    sm = mpl.cm.ScalarMappable(cmap=CMAP, norm=mpl.colors.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.03, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, length=0); cb.set_label("Jaccard (core residues, per 1TNF-frame protomer)", fontsize=7, color=INK2)
    save(fig, "tnf_footprint_overlap_matrix")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
    print("figures written to", FIG)

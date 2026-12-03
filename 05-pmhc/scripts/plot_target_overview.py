#!/usr/bin/env python3
"""Text-free sanity figure of the groove: HLA alpha1/alpha2 helix CA traces + peptide backbone/side chain at position 6, projected on the
plane spanned by the first two principal axes of the helix CAs (top view into the groove).  Panels: TCR-bound G12D (7OW6), TCR-bound WT (7OW5),
free WT (7OW3 copy 1).  Only experimental coordinates are drawn."""
import json, sys
from pathlib import Path
import numpy as np, gemmi
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
states = ["G12D_7OW6_c1", "WT_7OW5_c1", "WT_7OW3_c1"]
def load(s):
    st = gemmi.read_structure(str(ROOT / f"data/processed/structures/{s}.cif")); return st[0]
def xyz(a): return np.array([a.pos.x, a.pos.y, a.pos.z])
ref = load(states[0])
helix_ids = list(range(50, 86)) + list(range(138, 181))
H = np.array([xyz(r.find_atom("CA", "*")) for r in ref["A"] if r.seqid.num in helix_ids])
c = H.mean(0); U, S, Vt = np.linalg.svd(H - c); ax1, ax2, ax3 = Vt  # ax3 = view direction (normal to the platform)
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
for ax, s in zip(axes, states):
    m = load(s)
    # superpose HLA platform CA (1-180) on the reference so that all panels share one frame
    comm = [r.seqid.num for r in m["A"] if r.seqid.num <= 180 and r.find_atom("CA", "*")]
    refd = {r.seqid.num: xyz(r.find_atom("CA", "*")) for r in ref["A"] if r.find_atom("CA", "*")}
    P = np.array([xyz({r.seqid.num: r for r in m["A"]}[i].find_atom("CA", "*")) for i in comm if i in refd]); Q = np.array([refd[i] for i in comm if i in refd])
    pc, qc = P.mean(0), Q.mean(0); Hm = (P - pc).T @ (Q - qc); u, _, vt = np.linalg.svd(Hm); d = np.sign(np.linalg.det(vt.T @ u.T)); R = vt.T @ np.diag([1, 1, d]) @ u.T
    T = lambda p: (p - pc) @ R.T + qc
    proj = lambda p: np.array([(p - c) @ ax1, (p - c) @ ax2])
    for ids, col, lab in ((range(50, 86), "#4c78a8", "α1 helix"), (range(138, 181), "#72b7b2", "α2 helix")):
        pts = np.array([proj(T(xyz(r.find_atom("CA", "*")))) for r in m["A"] if r.seqid.num in ids and r.find_atom("CA", "*")])
        ax.plot(pts[:, 0], pts[:, 1], "-", color=col, lw=2.2, label=lab)
    pep = {r.seqid.num: r for r in m["C"]}
    pts = np.array([proj(T(xyz(pep[i].find_atom("CA", "*")))) for i in sorted(pep)]); ids = sorted(pep)
    ax.plot(pts[:, 0], pts[:, 1], "-o", color="#e45756", lw=2, ms=4, label="peptide CA")
    for (x, y), i in zip(pts, ids):
        ax.annotate(str(i), (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points", color="#e45756")
    if 6 in pep and pep[6].name == "ASP":
        for a in pep[6]:
            if a.name in ("OD1", "OD2"):
                p = proj(T(xyz(a))); ax.plot(*p, "s", color="k", ms=6)
        ax.plot([], [], "ks", ms=6, label="Asp6 carboxylate O")
    for rn, col in ((114, "#f58518"), (70, "#b279a2")):
        r = {x.seqid.num: x for x in m["A"]}[rn]
        sc = np.array([proj(T(xyz(a))) for a in r if a.name not in ("N", "C", "O")])
        ax.plot(sc[:, 0], sc[:, 1], "-", color=col, lw=3, alpha=.85, label=f"HLA {r.name.title()}{rn} side chain")
    ax.set_title(f"{s}\n(peptide res. with coordinates: {len(pep)})", fontsize=10); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
axes[0].legend(fontsize=7, loc="lower left")
fig.suptitle("Groove top view (HLA platform superposed on 7OW6); experimental coordinates only", fontsize=11)
fig.tight_layout(); fig.savefig(ROOT / "figures/target_overview.png", dpi=110)
print("saved figures/target_overview.png")

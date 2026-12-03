"""Shared helpers of the AF2 calibration analysis (raw-structure re-measurement of designed-receptor heavy-atom overlaps).

Definition = glp1r_design.geometry.measure_structure sterics block: designed REAL heavy atoms (atom-mode filter) vs the query's own receptor REAL heavy atoms within 4 A,
overlap = r_a + r_b - d with the Bondi radii of configs/geometry.yaml, severe = overlap > sterics.severe_overlap_A (1.0), cysteine SG-SG <= 2.3 A is a disulfide (excluded).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONNOUSERSITE", "1")
from glp1r_design import geometry as G  # noqa: E402

BACKBONE = {"N", "CA", "C", "O", "OXT"}
_UP = None


def uniprot() -> str:
    global _UP
    if _UP is None:
        _UP = G.uniprot_sequence()
    return _UP


def _int(v):
    try:
        return int(v) if v not in (None, "") and v == v else None
    except (TypeError, ValueError):
        return None


def load(path: str | Path, model_id: str, receptor_chain: str, designed_chain: str, first, last, P):
    ref = G.get_reference(model_id)
    cx = G.load_complex(str(path), receptor_chain or "auto", designed_chain or "rest", reference=ref, params=P,
                        design_first_residue=_int(first), design_last_residue=_int(last))
    return ref, cx


def overlap_pairs(ref, cx, P, *, min_overlap: float | None = None) -> list[dict[str, Any]]:
    """All designed-receptor heavy-atom pairs with overlap > min_overlap (default: sterics.severe_overlap_A), one dict per pair."""
    design, _extra = cx.design_part()
    used = G._used_mask(design, cx.atom_mode, P)
    rreal = cx.receptor.real
    da, ra = np.flatnonzero(used), np.flatnonzero(rreal)
    if len(da) == 0 or len(ra) == 0:
        return []
    ii, jj, dd = G.atom_pairs(design.xyz[da], cx.receptor.xyz[ra], 4.0)
    pi, pj = da[ii], ra[jj]
    rad = G.vdw_radii(design.element[pi], P) + G.vdw_radii(cx.receptor.element[pj], P)
    ov = rad - dd
    sg = (design.atom_name[pi] == "SG") & (cx.receptor.atom_name[pj] == "SG") & (dd <= float(P["sterics.disulfide_sg_max_A"]))
    ov = np.where(sg, -np.inf, ov)
    thr = float(P["sterics.severe_overlap_A"]) if min_overlap is None else float(min_overlap)
    keep = np.flatnonzero(ov > thr)
    n = design.n_res
    sb = G.segment_bounds(n, P)
    seg_of = np.full(n, "", dtype="U6")
    for s, (a, b) in sb.items():
        seg_of[a:b] = s
    up = uniprot()
    r_uni = cx.receptor_uniprot[cx.receptor.res_idx]
    out = []
    for k in keep:
        a_i, r_j = int(pi[k]), int(pj[k])
        pos = int(r_uni[r_j])
        dres = int(design.res_idx[a_i])
        out.append({
            "design_index": dres + 1, "design_aa": design.aa[dres], "segment": str(seg_of[dres]), "design_atom": str(design.atom_name[a_i]),
            "design_part": "backbone" if design.atom_name[a_i] in BACKBONE else "sidechain",
            "receptor_uniprot_pos": pos, "receptor_aa": (up[pos - 1] if 0 < pos <= len(up) else ""), "receptor_resname": str(cx.receptor.resname_atom[r_j]),
            "receptor_atom": str(cx.receptor.atom_name[r_j]), "receptor_part": "backbone" if cx.receptor.atom_name[r_j] in BACKBONE else "sidechain",
            "receptor_group": (ref.group_of(pos) if pos > 0 else "other"), "receptor_domain": (ref.domain_of(pos) if pos > 0 else ""),
            "dist_A": float(dd[k]), "overlap_A": float(ov[k]),
        })
    return out


def counts_by_threshold(ref, cx, P) -> dict[str, int]:
    pairs = overlap_pairs(ref, cx, P, min_overlap=0.6)
    ov = np.array([p["overlap_A"] for p in pairs]) if pairs else np.zeros(0)
    return {"n_moderate": int((ov > 0.6).sum()), "n_severe": int((ov > float(P["sterics.severe_overlap_A"])).sum()),
            "n_ge_0p8": int((ov > 0.8).sum()), "n_ge_1p2": int((ov > 1.2).sum()), "overlap_max_A": float(ov.max()) if len(ov) else float("nan")}

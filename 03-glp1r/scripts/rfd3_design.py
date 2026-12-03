#!/usr/bin/env python3
"""rfd3_design.py -- prototype adapter for RFdiffusion3 (RosettaCommons Foundry) receptor-conditioned peptide/protein design.

PROTOTYPE (wave1b foundry_route).  Everything this script produces is a computational generation output / geometry
measurement, never experimental evidence.  Run it with the Foundry venv interpreter (``envs/foundry/bin/python``).

Provenance rules enforced here:
  * the generation input contains RECEPTOR atoms only (the clean input CIF is rebuilt from one named receptor chain; every other
    chain/ligand/water in the source file is dropped and only counted in the manifest; a guard re-checks the written file);
  * nothing is seeded from a known GLP1R ligand: hotspot residue lists are receptor residues, anchors are receptor-derived
    geometry (buried-void centroids computed from receptor atoms alone) and are tagged ``geometric_hypothesis``;
  * the optional "pin" pseudo-residues are single glycine tokens whose only fixed atom is the C-alpha placed at a
    receptor-derived anchor point -- they carry no ligand coordinates, no ligand sequence and no ligand backbone.

Sub-commands
  anchors   receptor-only buried-void analysis -> anchors.json (+ anchors.npz): pocket / groove void centroids, lining residues,
            candidate hotspot atoms (all ``geometric_hypothesis``)
  crop      receptor-only crop around the pocket-groove axis -> crop CIF + crop.json
  prepare   write the RFD3 input (clean receptor CIF [+ pin residues], spec JSON, manifest) for ONE task / seed
  run       run ``rfd3 design`` for a prepared task, collect designs.tsv (RFD3 metrics + receptor-frame geometry), DONE/FAILED
  analyze   (re)compute the geometry sanity measurements for a finished task
  mpnn      Foundry MPNN (ProteinMPNN / SolubleMPNN weights) sequence design for the binder chain of every RFD3 output of a task
            (receptor chains fixed; outputs are backbone-only CIFs + FASTA, so contacts/clashes must be judged on an all-atom
            RF3/Boltz/AF2 refold, never on the MPNN CIF)
  all       prepare + run (+ analyze)

Numbering: RFD3 reads mmCIF with AtomWorks, which uses label_asym_id/label_seq_id as chain/residue ids (verified 2026-10-13 by
parsing 6X18).  This adapter therefore writes its own clean CIF in which chain id and residue number are exactly the ids used in
the contig, the hotspot lists and ``input_residue_map.tsv`` (chosen with --numbering).  Contiguous runs of residues become
separate contig segments (``/0`` chain breaks) because RFD3 would otherwise treat residues across an unresolved gap as sequence-
adjacent.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R")).resolve()
sys.path.insert(0, str(ROOT / "src"))
try:  # shared project helpers (stdlib only); the script still works without them
    from glp1r_design import common as _common  # type: ignore
except Exception:  # pragma: no cover - fallback keeps the adapter usable outside the repo
    _common = None

FOUNDRY_ENV = ROOT / "envs" / "foundry"
FOUNDRY_BIN = FOUNDRY_ENV / "bin"
CKPT_DIR = FOUNDRY_ENV / "checkpoints"
RFD3_CKPT = CKPT_DIR / "rfd3_latest.ckpt"
ADAPTER_VERSION = "0.1.0-prototype"

STANDARD_AA = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
               "THR", "TRP", "TYR", "VAL"}
BACKBONE = {"N", "CA", "C", "O", "OXT"}
ONE_TO_THREE = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS",
                "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
                "Y": "TYR", "V": "VAL"}
THREE_TO_ONE = {v: k for k, v in ONE_TO_THREE.items()}


# ------------------------------------------------------------------------------------------------------------- small utils
def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: str | os.PathLike, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n")
    os.replace(tmp, p)


def _json_default(o: Any):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def read_json(path: str | os.PathLike) -> Any:
    return json.loads(Path(path).read_text())


def die(msg: str, code: int = 2) -> None:
    print(f"rfd3_design.py: ERROR: {msg}", file=sys.stderr)
    raise SystemExit(code)


# ------------------------------------------------------------------------------------------------------ structure reading
def _import_biotite():
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx
    return struc, pdbx


def read_receptor_atoms(path: str | os.PathLike, chain: str, id_scheme: str = "auth"):
    """Heavy atoms of ONE protein chain.  Returns (AtomArray, info).  Other chains are only counted, never retained.

    id_scheme 'auth' -> chain/residue ids = auth_asym_id/auth_seq_id (UniProt-like numbering for 6X18);
    id_scheme 'label' -> label_asym_id/label_seq_id (the ids AtomWorks itself would use).
    """
    struc, pdbx = _import_biotite()
    p = Path(path)
    if p.suffix == ".gz":
        text = gzip.open(p, "rt").read()
        cif = pdbx.CIFFile.read(io.StringIO(text))
    elif p.suffix.lower() == ".pdb":
        import biotite.structure.io.pdb as pdb
        arr = pdb.PDBFile.read(str(p)).get_structure(model=1, altloc="first", extra_fields=["b_factor", "occupancy"])
        cif = None
    else:
        cif = pdbx.CIFFile.read(str(p))
    if cif is not None:
        arr = pdbx.get_structure(cif, model=1, altloc="first", use_author_fields=(id_scheme == "auth"),
                                 extra_fields=["b_factor", "occupancy"])
    chains_seen: dict[str, dict[str, Any]] = {}
    for c in sorted(set(arr.chain_id.tolist())):
        m = arr.chain_id == c
        chains_seen[c] = {"n_atoms": int(m.sum()), "n_hetero_atoms": int((arr.hetero & m).sum()),
                          "resnames": sorted(set(arr.res_name[m].tolist()))[:12]}
    if chain not in chains_seen:
        die(f"chain {chain!r} not found in {p} (chains: {sorted(chains_seen)}; id_scheme={id_scheme})")
    keep = (arr.chain_id == chain) & (~arr.hetero) & (arr.element != "H")
    rec = arr[keep]
    names = set(rec.res_name.tolist())
    nonstd = sorted(names - STANDARD_AA)
    if nonstd:
        die(f"receptor chain {chain!r} contains non-standard residues {nonstd}; clean the receptor input first")
    # duplicate atom guard (alt locs / models)
    keys = list(zip(rec.res_id.tolist(), rec.ins_code.tolist(), rec.atom_name.tolist()))
    if len(keys) != len(set(keys)):
        die("duplicate (residue, atom) entries in the receptor chain (alternate locations?); clean the input")
    info = {
        "source": str(p), "source_sha256": sha256_file(p), "chain": chain, "id_scheme": id_scheme,
        "n_heavy_atoms": int(len(rec)), "n_residues": int(len(set(zip(rec.res_id.tolist(), rec.ins_code.tolist())))),
        "dropped_chains": {c: v for c, v in chains_seen.items() if c != chain},
        "dropped_hetero_atoms_in_receptor_chain": int(((arr.chain_id == chain) & arr.hetero).sum()),
        "ligand_or_other_chain_coordinates_retained": False,
    }
    return rec, info


def contiguous_segments(res_ids: Iterable[int]) -> list[tuple[int, int]]:
    segs: list[list[int]] = []
    for n in sorted(set(int(x) for x in res_ids)):
        if segs and n == segs[-1][1] + 1:
            segs[-1][1] = n
        else:
            segs.append([n, n])
    return [(a, b) for a, b in segs]


def seg_token(chain: str, a: int, b: int) -> str:
    return f"{chain}{a}" if a == b else f"{chain}{a}-{b}"


# --------------------------------------------------------------------------------------------------------------- void analysis
def fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], -1)


DEFAULT_VOID_PARAMS = {
    # SCREENING CONVENTIONS (not evidence-backed constants); values chosen for reproducibility, sensitivity is reported by `anchors`.
    "spacing_A": 1.0,          # grid spacing
    "probe_min_A": 3.2,        # grid point must be >= this far from every receptor heavy atom (1.4 A probe + ~1.8 A vdW)
    "probe_max_A": 8.0,        # only points within this distance of the receptor surface are evaluated (cost control)
    "n_rays": 24,              # Fibonacci directions for the buriedness estimate
    "ray_step_A": 2.0,
    "ray_length_A": 18.0,
    "ray_hit_radius_A": 2.0,   # a ray is blocked if a receptor atom lies within this distance of a sample point
    "buried_threshold": 0.70,  # fraction of blocked rays for "buried"
    "groove_buried_threshold": 0.60,  # shallow ECD groove: lower threshold (convention)
    "min_void_points": 8,
    "lining_cutoff_A": 4.5,
}


def compute_voids(coords: np.ndarray, params: dict[str, float]):
    """Buried-void grid analysis on receptor heavy atoms ONLY.  Returns (grid_points, buriedness, tree)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(coords)
    sp = params["spacing_A"]
    lo = coords.min(0) - 6.0
    hi = coords.max(0) + 6.0
    shape = np.ceil((hi - lo) / sp).astype(int) + 1
    axes = [lo[i] + sp * np.arange(shape[i]) for i in range(3)]
    gx = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    d_min, _ = tree.query(gx, k=1)
    empty = (d_min >= params["probe_min_A"]) & (d_min <= params["probe_max_A"])
    idx = np.where(empty)[0]
    pts = gx[idx]
    dirs = fibonacci_sphere(int(params["n_rays"]))
    steps = np.arange(params["ray_step_A"], params["ray_length_A"] + 1e-6, params["ray_step_A"])
    blocked = np.zeros(len(pts), dtype=int)
    for d in dirs:
        hit = np.zeros(len(pts), dtype=bool)
        for s in steps:
            dd, _ = tree.query(pts + d * s, k=1, distance_upper_bound=params["ray_hit_radius_A"])
            hit |= np.isfinite(dd)
        blocked += hit
    bur = blocked / len(dirs)
    return {"lo": lo, "shape": shape, "idx": idx, "pts": pts, "bur": bur, "spacing": sp}, tree


def void_components(grid: dict, threshold: float, min_points: int):
    from scipy import ndimage
    shape = grid["shape"]
    flat = np.zeros(int(np.prod(shape)), dtype=bool)
    sel = grid["bur"] >= threshold
    flat[grid["idx"][sel]] = True
    vol = flat.reshape(tuple(shape))
    lab, n = ndimage.label(vol, structure=np.ones((3, 3, 3)))
    comps = []
    for k in range(1, n + 1):
        ijk = np.argwhere(lab == k)
        if len(ijk) < min_points:
            continue
        comps.append(grid["lo"] + grid["spacing"] * ijk)
    comps.sort(key=lambda a: -len(a))
    return comps


def describe_void(points: np.ndarray, atoms, tree, ecd_end: int, params: dict[str, float], ca_index: dict[int, np.ndarray]):
    near = tree.query_ball_point(points, r=params["lining_cutoff_A"])
    atom_ids = sorted({j for lst in near for j in lst})
    resids = atoms.res_id
    lining = sorted({int(resids[j]) for j in atom_ids})
    n_ecd = sum(1 for r in lining if r <= ecd_end)
    return {
        "n_points": int(len(points)),
        "volume_A3": float(len(points) * params["spacing_A"] ** 3),
        "centroid_xyz": [float(x) for x in points.mean(0)],
        "lining_residues": lining,
        "lining_fraction_in_ecd": float(n_ecd / max(1, len(lining))),
    }


def analyse_anchors(atoms, params: dict[str, float], ecd_end: int, top_hotspots_tmd: int, top_hotspots_ecd: int,
                    out_npz: Path | None):
    coords = atoms.coord.astype(float)
    grid, tree = compute_voids(coords, params)
    # extracellular axis: from the TMD centroid towards the ECD centroid (receptor-only geometry)
    ca = atoms[atoms.atom_name == "CA"]
    ecd_ca = ca.coord[ca.res_id <= ecd_end]
    tmd_ca = ca.coord[ca.res_id > ecd_end]
    if len(ecd_ca) < 10 or len(tmd_ca) < 50:
        die("cannot split receptor into ECD/TMD with --ecd-end; check numbering")
    ecd_c, tmd_c = ecd_ca.mean(0), tmd_ca.mean(0)
    ext_axis = (ecd_c - tmd_c) / np.linalg.norm(ecd_c - tmd_c)
    ca_index = {int(r): c for r, c in zip(ca.res_id, ca.coord)}
    result: dict[str, Any] = {"ext_axis_unit": ext_axis.tolist(), "ecd_centroid": ecd_c.tolist(), "tmd_centroid": tmd_c.tolist()}
    selected_points: dict[str, np.ndarray] = {}

    def pick(threshold: float, kind: str):
        comps = void_components(grid, threshold, int(params["min_void_points"]))
        described = [describe_void(c, atoms, tree, ecd_end, params, ca_index) for c in comps]
        chosen = None
        for i, d in enumerate(described):
            cen = np.array(d["centroid_xyz"])
            proj_above_tmd_centre = float((cen - tmd_c) @ ext_axis)
            d["rank"] = i
            d["extracellular_offset_from_tmd_centroid_A"] = proj_above_tmd_centre
            if kind == "pocket" and chosen is None and d["lining_fraction_in_ecd"] < 0.5 and proj_above_tmd_centre > 0:
                chosen = i
            if kind == "groove" and chosen is None and d["lining_fraction_in_ecd"] >= 0.5:
                chosen = i
        return comps, described, chosen

    comps_p, desc_p, pocket_i = pick(params["buried_threshold"], "pocket")
    # groove: look first at the SAME threshold as the pocket; only if no ECD-dominated void exists there, fall back to the lower
    # (groove) threshold, where the ECD cleft tends to merge with the pocket void into one channel (reported, not used)
    comps_g, desc_g, groove_i = pick(params["buried_threshold"], "groove")
    groove_threshold_used = params["buried_threshold"]
    comps_low, desc_low, _ = pick(params["groove_buried_threshold"], "groove")
    if groove_i is None:
        comps_g, desc_g, groove_i = pick(params["groove_buried_threshold"], "groove")
        groove_threshold_used = params["groove_buried_threshold"]
    result["voids_pocket_threshold"] = desc_p[:6]
    result["voids_low_threshold_for_channel_context"] = desc_low[:8]
    result["groove_threshold_used"] = groove_threshold_used
    if pocket_i is None:
        die("no buried void on the extracellular side of the TMD centroid was found; set anchors manually (--tip-anchor-xyz)")
    result["tip_anchor"] = {
        "xyz": desc_p[pocket_i]["centroid_xyz"], "void_rank": int(pocket_i), "evidence": "geometric_hypothesis",
        "rule": f"largest buried void (>= {params['buried_threshold']} blocked rays) with < 50% of lining residues in the ECD "
                f"(res <= {ecd_end}) and centroid on the extracellular side of the TMD C-alpha centroid",
        "n_points": desc_p[pocket_i]["n_points"], "lining_residues": desc_p[pocket_i]["lining_residues"],
    }
    selected_points["pocket"] = comps_p[pocket_i]
    if groove_i is not None:
        result["groove_anchor"] = {
            "xyz": desc_g[groove_i]["centroid_xyz"], "void_rank": int(groove_i), "evidence": "geometric_hypothesis",
            "rule": f"largest buried void (>= {groove_threshold_used} blocked rays) with >= 50% of lining residues in "
                    f"the ECD (res <= {ecd_end})",
            "n_points": desc_g[groove_i]["n_points"], "lining_residues": desc_g[groove_i]["lining_residues"],
        }
        selected_points["groove"] = comps_g[groove_i]
    else:
        result["groove_anchor"] = None

    def hotspot_candidates(points: np.ndarray, top_k: int):
        near = tree.query_ball_point(points, r=params["lining_cutoff_A"])
        per_atom = np.zeros(len(atoms), dtype=int)
        for lst in near:
            for j in lst:
                per_atom[j] += 1
        rows: dict[int, dict[str, Any]] = {}
        for j in np.where(per_atom > 0)[0]:
            r = int(atoms.res_id[j])
            nm = str(atoms.atom_name[j])
            row = rows.setdefault(r, {"res_id": r, "res_name": str(atoms.res_name[j]), "atoms": {}, "score": 0})
            if nm in BACKBONE and row["res_name"] != "GLY":
                continue
            if row["res_name"] == "GLY" and nm != "CA":
                continue
            row["atoms"][nm] = int(per_atom[j])
            row["score"] += int(per_atom[j])
        ranked = sorted((r for r in rows.values() if r["atoms"]), key=lambda r: -r["score"])[:top_k]
        for r in ranked:
            r["atom_names"] = [a for a, n in sorted(r["atoms"].items(), key=lambda kv: -kv[1]) if n >= 2] or list(r["atoms"])[:1]
        return ranked

    result["hotspot_candidates"] = {
        "tmd_pocket": hotspot_candidates(selected_points["pocket"], top_hotspots_tmd),
        "ecd_groove": hotspot_candidates(selected_points["groove"], top_hotspots_ecd) if "groove" in selected_points else [],
        "evidence": "geometric_hypothesis",
        "definition": "receptor residues whose side-chain heavy atoms lie within the lining cutoff of >= 2 void grid points of the "
                      "selected void; ranked by the number of (atom, void point) contacts; atoms listed are those facing the void",
    }
    if out_npz is not None:
        np.savez_compressed(out_npz, **{f"void_{k}": v.astype(np.float32) for k, v in selected_points.items()})
    return result


def cmd_anchors(args: argparse.Namespace) -> int:
    atoms, info = read_receptor_atoms(args.receptor_cif, args.chain, args.id_scheme)
    params = dict(DEFAULT_VOID_PARAMS)
    for kv in args.void_param or []:
        k, v = kv.split("=", 1)
        if k not in params:
            die(f"unknown void parameter {k!r}; known: {sorted(params)}")
        params[k] = float(v)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = analyse_anchors(atoms, params, args.ecd_end, args.top_hotspots_tmd, args.top_hotspots_ecd, out.with_suffix(".npz"))
    res.update({
        "method": "receptor_only_buried_void_v1", "adapter_version": ADAPTER_VERSION, "created_utc": utc_now(),
        "runtime_s": round(time.time() - t0, 1), "params": params, "ecd_end": args.ecd_end, "receptor_input": info,
        "provenance": {
            "ligand_atoms_read_into_geometry": False,
            "statement": "grid, rays and lining residues were computed from the atoms of the named receptor chain only; "
                         "no peptide/ligand/G-protein coordinates entered any step",
        },
        "interpretation": "geometry only: voids are enclosed empty space in the (ligand-removed) receptor model; selecting the "
                          "pocket/groove void is a hypothesis, not a measurement of where an agonist binds",
    })
    if args.tip_anchor_xyz:
        res["tip_anchor_override"] = {"xyz": [float(x) for x in args.tip_anchor_xyz], "evidence": "user_supplied"}
    write_json(out, res)
    print(f"anchors written: {out}  pocket void n={res['tip_anchor']['n_points']} centroid={np.round(res['tip_anchor']['xyz'], 1).tolist()}"
          f"  groove={'none' if not res['groove_anchor'] else np.round(res['groove_anchor']['xyz'], 1).tolist()}")
    return 0


# ----------------------------------------------------------------------------------------------------------------------- crop
def crop_residues(atoms, axis_points: Sequence[np.ndarray], radius: float, pad: int, bridge: int, minseg: int,
                  must_keep: Iterable[int] = ()) -> list[int]:
    present = sorted(set(int(r) for r in atoms.res_id))
    present_set = set(present)
    p0, p1 = np.asarray(axis_points[0], float), np.asarray(axis_points[-1], float)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    u = axis / length if length > 0 else np.zeros(3)
    keep: set[int] = set()
    for r in present:
        xyz = atoms.coord[atoms.res_id == r].astype(float)
        t = np.clip((xyz - p0) @ u, 0.0, length)
        q = p0 + np.outer(t, u)
        if float(np.linalg.norm(xyz - q, axis=1).min()) <= radius:
            keep.add(r)
    keep |= {int(r) for r in must_keep if int(r) in present_set}
    padded = set(keep)
    for r in keep:
        for k in range(-pad, pad + 1):
            if r + k in present_set:
                padded.add(r + k)
    keep = padded
    srt = sorted(keep)
    for a, b in zip(srt, srt[1:]):
        if 1 < b - a <= bridge + 1:
            keep |= {n for n in range(a + 1, b) if n in present_set}
    segs = [s for s in contiguous_segments(keep) if s[1] - s[0] + 1 >= minseg or any(m in range(s[0], s[1] + 1) for m in must_keep)]
    return sorted(n for a, b in segs for n in range(a, b + 1) if n in present_set)


def write_receptor_cif(atoms, res_ids: Iterable[int], chain: str, path: Path, extra: Sequence[Any] = ()) -> None:
    struc, pdbx = _import_biotite()
    keep = np.isin(atoms.res_id, np.array(sorted(set(int(r) for r in res_ids))))
    arr = atoms[keep].copy()
    arr.chain_id[:] = chain
    arr.hetero[:] = False
    if extra:
        arr = struc.concatenate([arr, *extra])
    out = pdbx.CIFFile()
    pdbx.set_structure(out, arr, data_block="RFD3_INPUT")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write(str(path))


def cmd_crop(args: argparse.Namespace) -> int:
    atoms, info = read_receptor_atoms(args.receptor_cif, args.chain, args.id_scheme)
    anc = read_json(args.anchors)
    pts = [np.array(anc["tip_anchor"]["xyz"], float)]
    if anc.get("groove_anchor"):
        pts.append(np.array(anc["groove_anchor"]["xyz"], float))
    must = []
    for region in anc.get("hotspot_candidates", {}).values():
        if isinstance(region, list):
            must += [h["res_id"] for h in region]
    keep = crop_residues(atoms, pts, args.radius, args.pad, args.bridge, args.min_segment, must_keep=must)
    out = Path(args.out)
    write_receptor_cif(atoms, keep, args.chain, out)
    segs = contiguous_segments(keep)
    meta = {"crop_cif": str(out), "sha256": sha256_file(out), "n_residues": len(keep), "segments": segs,
            "radius_A": args.radius, "pad": args.pad, "bridge": args.bridge, "min_segment": args.min_segment,
            "anchors": str(args.anchors), "receptor_input": info,
            "rule": "residues with any atom within `radius` of the pocket-groove anchor axis, +/- pad residues, gaps <= bridge "
                    "bridged where residues exist, segments shorter than min_segment dropped unless they hold a hotspot residue"}
    write_json(out.with_suffix(".crop.json"), meta)
    print(f"crop: {len(keep)} residues in {len(segs)} segments -> {out}")
    return 0


# ------------------------------------------------------------------------------------------------------------------ prepare
def parse_len(s: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", s.strip())
    if not m:
        die(f"--length must be N or MIN-MAX, got {s!r}")
    a = int(m.group(1))
    b = int(m.group(2) or a)
    if b < a:
        die("--length MAX < MIN")
    return a, b


def load_residue_map(path: str | os.PathLike, chain: str):
    """data/processed/structures/<model_id>/residue_map.tsv  ->  {(auth_chain, auth_seq, icode): uniprot_pos}."""
    m: dict[tuple[str, int, str], int] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if str(row.get("has_coords", "")).strip().lower() not in {"true", "1", "yes", "t"}:
                continue
            if row["auth_asym_id"] != chain:
                continue
            ic = (row.get("auth_ins_code") or "").strip()
            ic = "" if ic in {".", "?"} else ic
            m[(row["auth_asym_id"], int(row["auth_seq_id"]), ic)] = int(row["uniprot_pos"])
    return m


def parse_hotspot_arg(spec: str) -> tuple[str, dict[int, list[str] | str]]:
    """'tmd_pocket=306:CZ2+CH2,310,364:CD+OE1'  ->  ('tmd_pocket', {306: [...], 310: 'TIP', 364: [...]}); positions are in the
    numbering chosen with --numbering."""
    name, _, rest = spec.partition("=")
    out: dict[int, list[str] | str] = {}
    for tok in rest.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            r, a = tok.split(":", 1)
            out[int(r)] = [x for x in a.split("+") if x]
        else:
            out[int(tok)] = "TIP"
    return name, out


def build_pin_residue(chain: str, ca_xyz: Sequence[float]):
    """Single glycine token (N, CA, C, O) whose CA sits at ca_xyz.  Only the CA is later declared fixed; the other atoms are
    placeholders (RFD3 diffuses every atom that is not fixed).  No ligand coordinates are involved."""
    struc, _ = _import_biotite()
    a = struc.AtomArray(4)
    a.chain_id[:] = chain
    a.res_id[:] = 1
    a.ins_code[:] = ""
    a.res_name[:] = "GLY"
    a.hetero[:] = False
    a.atom_name[:] = ["N", "CA", "C", "O"]
    a.element[:] = ["N", "C", "C", "O"]
    ca = np.asarray(ca_xyz, float)
    a.coord[:] = np.array([ca + [-1.2, 0.6, 0.0], ca, ca + [1.2, 0.7, 0.2], ca + [1.3, 1.9, 0.3]], dtype=np.float32)
    a.set_annotation("b_factor", np.zeros(4, dtype=float))
    a.set_annotation("occupancy", np.ones(4, dtype=float))
    return a


def guard_receptor_only(path: Path, allowed_chains: set[str]) -> dict[str, Any]:
    """Re-read the WRITTEN input and assert that it holds only receptor residues (+ declared pin glycines)."""
    struc, pdbx = _import_biotite()
    cif = pdbx.CIFFile.read(str(path))
    arr = pdbx.get_structure(cif, model=1, use_author_fields=True)
    chains = sorted(set(arr.chain_id.tolist()))
    unexpected = [c for c in chains if c not in allowed_chains]
    bad_res = sorted(set(arr.res_name.tolist()) - STANDARD_AA)
    if unexpected or bad_res:
        raise RuntimeError(f"provenance guard failed for {path}: unexpected chains {unexpected}, non-standard residues {bad_res}")
    return {"chains": chains, "n_atoms": int(len(arr)), "only_standard_amino_acids": True}


def prepare_task(args: argparse.Namespace) -> dict[str, Any]:
    task_dir = Path(args.task_dir).resolve()
    (task_dir / "input").mkdir(parents=True, exist_ok=True)
    atoms, info = read_receptor_atoms(args.receptor_cif, args.chain, args.id_scheme)
    atoms = atoms[np.argsort(atoms.res_id, kind="stable")]   # ascending residue order == contig order == output chain order

    # numbering: optionally translate to UniProt positions via the structures-slice residue map (strict)
    numbering = args.numbering
    map_rows: list[dict[str, Any]] = []
    if numbering == "uniprot":
        if not args.residue_map:
            die("--numbering uniprot needs --residue-map data/processed/structures/<model_id>/residue_map.tsv")
        rmap = load_residue_map(args.residue_map, args.chain)
        new_ids = []
        for rid, ic in zip(atoms.res_id.tolist(), atoms.ins_code.tolist()):
            key = (args.chain, int(rid), "" if ic in {"", ".", "?"} else ic)
            if key not in rmap:
                die(f"receptor residue {key} is not in the residue map (has_coords rows); refusing to renumber silently")
            new_ids.append(rmap[key])
        original = atoms.res_id.copy()
        atoms.res_id[:] = np.array(new_ids)
        for o, n in sorted({(int(a), int(b)) for a, b in zip(original, atoms.res_id)}):
            map_rows.append({"source_res_id": o, "input_res_id": n})
    else:
        for r in sorted(set(int(x) for x in atoms.res_id)):
            map_rows.append({"source_res_id": r, "input_res_id": r})
    chain_in = args.input_chain

    # crop (optional) given as explicit residue list file or anchors-based
    keep_ids = sorted(set(int(x) for x in atoms.res_id))
    if args.keep_residues:
        wanted = set()
        for tok in args.keep_residues.split(","):
            a, _, b = tok.partition("-")
            wanted |= set(range(int(a), int(b or a) + 1))
        keep_ids = [r for r in keep_ids if r in wanted]
    segs = contiguous_segments(keep_ids)
    if len(segs) > 20:
        die(f"{len(segs)} contiguous receptor segments > 20: RFD3 assigns one chain letter per segment; merge gaps or recrop")

    # ----- anchors & hotspots
    anchors = read_json(args.anchors) if args.anchors else None
    hotspots: dict[str, dict[int, Any]] = {}
    evidence: dict[str, str] = {}
    if args.hotspot:
        for spec in args.hotspot:
            name, hs = parse_hotspot_arg(spec)
            hotspots[name] = hs
            evidence[name] = args.hotspot_evidence
    elif anchors:
        limits = {"tmd_pocket": args.n_hotspots_tmd, "ecd_groove": args.n_hotspots_ecd}
        for region, rows in anchors["hotspot_candidates"].items():
            if not isinstance(rows, list):
                continue
            rows = [r for r in rows if int(r["res_id"]) in set(keep_ids)]       # only residues kept in the crop
            if limits.get(region) is not None:
                rows = rows[: limits[region]]                                   # rows are ranked by void-contact score
            hotspots[region] = {int(r["res_id"]): list(r["atom_names"]) for r in rows}
            evidence[region] = "geometric_hypothesis"
    # validate hotspot residues & atoms against the receptor actually kept
    res_atoms: dict[int, set[str]] = {}
    res_names: dict[int, str] = {}
    for rid, nm, rn in zip(atoms.res_id.tolist(), atoms.atom_name.tolist(), atoms.res_name.tolist()):
        res_atoms.setdefault(int(rid), set()).add(nm)
        res_names[int(rid)] = rn
    spec_hotspots: dict[str, Any] = {}
    hotspot_table = []
    for region, hs in hotspots.items():
        for rid, at in hs.items():
            if rid not in keep_ids:
                die(f"hotspot residue {rid} ({region}) is not in the kept receptor residues")
            if at != "TIP":
                missing = [a for a in at if a not in res_atoms[rid]]
                if missing:
                    die(f"hotspot residue {rid} {res_names[rid]} has no atom(s) {missing}")
            spec_hotspots[f"{chain_in}{rid}"] = ",".join(at) if at != "TIP" else "TIP"
            hotspot_table.append({"region": region, "res_id": rid, "res_name": res_names[rid],
                                  "atoms": at if at == "TIP" else list(at), "evidence": evidence[region]})
    # the same residue in two regions would silently overwrite: refuse
    if len(spec_hotspots) != len(hotspot_table):
        die("a residue appears in more than one hotspot region; make the regions disjoint")

    # ----- pins (receptor-derived anchors; CA only)
    pins = []
    extra_atoms = []
    mode = args.mode
    tip_xyz = None
    groove_xyz = None
    if anchors:
        tip_xyz = (anchors.get("tip_anchor_override") or anchors["tip_anchor"])["xyz"]
        groove_xyz = anchors["groove_anchor"]["xyz"] if anchors.get("groove_anchor") else None
    if args.tip_anchor_xyz:
        tip_xyz = [float(x) for x in args.tip_anchor_xyz]
    if args.groove_anchor_xyz:
        groove_xyz = [float(x) for x in args.groove_anchor_xyz]
    if mode in {"tip_pin", "both_pins"}:
        if tip_xyz is None:
            die("--mode tip_pin needs --anchors or --tip-anchor-xyz")
        extra_atoms.append(build_pin_residue("T", tip_xyz))
        pins.append({"chain": "T", "res": 1, "role": "N-terminal pin", "ca_xyz": tip_xyz, "evidence": "geometric_hypothesis"})
    if mode == "both_pins":
        if groove_xyz is None:
            die("--mode both_pins needs a groove anchor")
        extra_atoms.append(build_pin_residue("U", groove_xyz))
        pins.append({"chain": "U", "res": 1, "role": "C-terminal pin", "ca_xyz": groove_xyz, "evidence": "geometric_hypothesis"})

    # ----- write the clean input CIF
    atoms_out = atoms.copy()
    atoms_out.chain_id[:] = chain_in
    input_cif = task_dir / "input" / "receptor_input.cif"
    write_receptor_cif(atoms_out, keep_ids, chain_in, input_cif, extra=extra_atoms)
    guard = guard_receptor_only(input_cif, {chain_in} | {p["chain"] for p in pins})

    # ----- contig
    lo, hi = parse_len(args.length)
    n_pin = len(pins)
    dlo, dhi = lo - n_pin, hi - n_pin
    if dlo < 1:
        die("designed length (excluding pin residues) must be >= 1")
    design = f"{dlo}" if dlo == dhi else f"{dlo}-{dhi}"
    parts = []
    if mode in {"tip_pin", "both_pins"}:
        parts.append("T1")
    parts.append(design)
    if mode == "both_pins":
        parts.append("U1")
    parts.append("/0")
    seg_tokens = [seg_token(chain_in, a, b) for a, b in segs]
    contig = ",".join(parts + [",/0,".join(seg_tokens)])
    contig = contig.replace(",/0,,", ",/0,")
    fixed: dict[str, str] = {seg_token(chain_in, a, b): "ALL" for a, b in segs}
    spec: dict[str, Any] = {
        "dialect": 2,
        "input": str(input_cif),
        "contig": contig,
        "select_fixed_atoms": dict(fixed, **{f"{p['chain']}{p['res']}": "CA" for p in pins}),
        "select_hotspots": spec_hotspots or None,
        "redesign_motif_sidechains": False,
    }
    if pins:
        spec["select_unfixed_sequence"] = ",".join(f"{p['chain']}{p['res']}" for p in pins)
    if not spec_hotspots:
        spec.pop("select_hotspots")
    # origin
    ori_desc = None
    ori_mode = args.ori
    if ori_mode == "auto":
        ori_mode = "midpoint" if (tip_xyz is not None and groove_xyz is not None) else ("hotspots" if spec_hotspots else "none")
    if ori_mode == "hotspots":
        spec["infer_ori_strategy"] = "hotspots"
        ori_desc = "RFD3 infer_ori_strategy=hotspots (10 A outward from the hotspot centre)"
    elif ori_mode == "midpoint":
        if tip_xyz is None or groove_xyz is None:
            die("--ori midpoint needs both anchors")
        mid = (np.array(tip_xyz) + np.array(groove_xyz)) / 2.0
        spec["ori_token"] = [round(float(x), 2) for x in mid]
        ori_desc = "midpoint between receptor-derived pocket and groove anchors"
    elif ori_mode == "tip":
        if tip_xyz is None:
            die("--ori tip needs the tip anchor")
        spec["ori_token"] = [round(float(x), 2) for x in tip_xyz]
        ori_desc = "receptor-derived pocket anchor"
    elif ori_mode not in {"none", None}:
        xyz = [float(x) for x in ori_mode.split(",")]
        if len(xyz) != 3:
            die("--ori must be hotspots|midpoint|tip|none|x,y,z")
        spec["ori_token"] = xyz
        ori_desc = "explicit coordinates"
    if args.is_non_loopy is not None:
        spec["is_non_loopy"] = args.is_non_loopy
    task_id = args.task_id or task_dir.name
    spec_file = {task_id: spec}
    write_json(task_dir / "rfd3_spec.json", spec_file)
    write_json(task_dir / "input" / "input_residue_map.json",
               {"chain_in_input": chain_in, "numbering": numbering, "rows": map_rows, "kept_input_res_ids": keep_ids,
                "segments": segs})
    task = {
        "task_id": task_id, "adapter": "rfd3_design.py", "adapter_version": ADAPTER_VERSION, "created_utc": utc_now(),
        "mode": mode, "model_id": args.model_id, "receptor_state": args.receptor_state,
        "family": args.family, "seed": args.seed, "n_batches": args.n_batches, "diffusion_batch_size": args.diffusion_batch_size,
        "length_requested_total_chain": args.length, "n_pin_residues": n_pin, "contig": contig,
        "receptor_segments": segs, "n_receptor_residues": len(keep_ids), "chain_in_input": chain_in, "numbering": numbering,
        "hotspots": hotspot_table, "pins": pins, "ori": ori_desc, "ori_token": spec.get("ori_token"),
        "tip_anchor_xyz": tip_xyz, "groove_anchor_xyz": groove_xyz,
        "anchors_file": str(args.anchors) if args.anchors else None,
        "anchors_sha256": sha256_file(args.anchors) if args.anchors else None,
        "sampler": {"step_scale": args.step_scale, "gamma_0": args.gamma_0, "num_timesteps": args.num_timesteps,
                    "is_non_loopy": args.is_non_loopy},
        "receptor_input": info, "written_input_guard": guard,
        "provenance_statement": "receptor atoms only; hotspots are receptor residues; anchors/pins are receptor-derived "
                                "geometric hypotheses (no ligand coordinates, motif or sequence)",
        "origin_compliance_hint": "pass_documented_de_novo (generation input contains no known-binder information)",
        "unsupported_or_not_used": ["hydrogen-bond conditioning (needs HBPLUS, academic-only licence)", "partial diffusion",
                                    "RASA conditioning (applies to input atoms only, not to designed residues)"],
    }
    write_json(task_dir / "task.json", task)
    return task


def cmd_prepare(args: argparse.Namespace) -> int:
    task = prepare_task(args)
    print(f"prepared {task['task_id']}: contig={task['contig'][:100]}... segments={len(task['receptor_segments'])}"
          f" receptor_residues={task['n_receptor_residues']} mode={task['mode']}")
    return 0


# ---------------------------------------------------------------------------------------------------------------------- run
class GpuMemPoller(threading.Thread):
    """Poll nvidia-smi for the peak memory.used of the visible GPU(s) (job has the GPU to itself)."""

    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_flag = threading.Event()
        self.peak_mib = 0
        self.name_gpu = None
        self.samples = 0

    def run(self):
        while not self.stop_flag.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,name", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
                for line in out:
                    mem, _, nm = line.partition(",")
                    self.peak_mib = max(self.peak_mib, int(float(mem)))
                    self.name_gpu = nm.strip()
                self.samples += 1
            except Exception:
                pass
            self.stop_flag.wait(self.interval)


def foundry_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "PATH": f"{FOUNDRY_BIN}:{env.get('PATH', '')}",
        "FOUNDRY_CHECKPOINT_DIRS": str(CKPT_DIR),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "disabled",
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
    })
    cache = ROOT / "envs" / "cache"
    for k, sub in {"XDG_CACHE_HOME": "xdg", "TORCH_HOME": "torch", "TRITON_CACHE_DIR": "triton",
                   "TORCHINDUCTOR_CACHE_DIR": "inductor", "NUMBA_CACHE_DIR": "numba", "MPLCONFIGDIR": "mpl"}.items():
        env.setdefault(k, str(cache / sub))
    env.setdefault("TMPDIR", str(cache / "tmp"))
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(k, None)
    return env


def rfd3_command(task_dir: Path, task: dict[str, Any], out_dir: Path, extra: Sequence[str]) -> list[str]:
    s = task["sampler"]
    cmd = [str(FOUNDRY_BIN / "rfd3"), "design",
           f"inputs={task_dir / 'rfd3_spec.json'}", f"out_dir={out_dir}", f"ckpt_path={RFD3_CKPT}",
           f"n_batches={task['n_batches']}", f"diffusion_batch_size={task['diffusion_batch_size']}",
           "skip_existing=True", "prevalidate_inputs=True", "dump_trajectories=False"]
    if task.get("seed") is not None:
        cmd.append(f"seed={task['seed']}")
    if s.get("step_scale") is not None:
        cmd.append(f"inference_sampler.step_scale={s['step_scale']}")
    if s.get("gamma_0") is not None:
        cmd.append(f"inference_sampler.gamma_0={s['gamma_0']}")
    if s.get("num_timesteps") is not None:
        cmd.append(f"inference_sampler.num_timesteps={s['num_timesteps']}")
    cmd.extend(extra)
    return cmd


def kabsch(P: np.ndarray, Q: np.ndarray):
    """Rotation R and translation t minimising |R P + t - Q| (rows are points)."""
    Pc, Qc = P.mean(0), Q.mean(0)
    H = (P - Pc).T @ (Q - Qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = Qc - R @ Pc
    rmsd = float(np.sqrt(((P @ R.T + t - Q) ** 2).sum(1).mean()))
    return R, t, rmsd


def read_cif_any(path: Path):
    struc, pdbx = _import_biotite()
    if path.suffix == ".gz":
        cif = pdbx.CIFFile.read(io.StringIO(gzip.open(path, "rt").read()))
    else:
        cif = pdbx.CIFFile.read(str(path))
    return pdbx.get_structure(cif, model=1, use_author_fields=True, extra_fields=["b_factor"])


def design_binder_ca_in_input_frame(cif_path: Path, receptor_ref, binder_chain: str = "A"):
    """CA coordinates (N->C) of the RFD3-designed binder expressed in the receptor INPUT frame (fixed receptor C-alphas are
    superposed onto the input receptor).  Used only for post-hoc comparison (design vs refold), never as a model input."""
    arr = read_cif_any(cif_path)
    binder = arr[arr.chain_id == binder_chain]
    rec = arr[arr.chain_id != binder_chain]
    ref_ca = receptor_ref[receptor_ref.atom_name == "CA"]
    out_ca = rec[rec.atom_name == "CA"]
    if len(ref_ca) != len(out_ca):
        raise ValueError(f"receptor CA count mismatch (input {len(ref_ca)} vs output {len(out_ca)})")
    R, t, _ = kabsch(out_ca.coord.astype(float), ref_ca.coord.astype(float))
    b = binder[binder.atom_name == "CA"]
    return b.coord.astype(float) @ R.T + t, [THREE_TO_ONE.get(x, "X") for x in b.res_name.tolist()]


def analyze_design(cif_path: Path, task: dict[str, Any], anchors: dict[str, Any] | None, void_pts: dict[str, np.ndarray],
                   receptor_ref) -> dict[str, Any]:
    """Receptor-frame geometry sanity measurements for ONE RFD3 output.  Definitions are written into the returned keys; they are
    measurements, not success criteria."""
    arr = read_cif_any(cif_path)
    binder = arr[arr.chain_id == "A"]
    rec = arr[arr.chain_id != "A"]
    out: dict[str, Any] = {"n_binder_residues": int(len(set(binder.res_id.tolist())))}
    # --- map the output back to the input frame by superposing fixed receptor C-alphas (same order as the input table)
    ref_ca = receptor_ref[receptor_ref.atom_name == "CA"]
    out_ca = rec[rec.atom_name == "CA"]
    if len(ref_ca) != len(out_ca) or len(ref_ca) == 0:
        out["frame_fit_error"] = f"receptor CA count mismatch (input {len(ref_ca)} vs output {len(out_ca)})"
        return out
    R, t, rmsd = kabsch(out_ca.coord.astype(float), ref_ca.coord.astype(float))
    out["receptor_frame_fit_rmsd_A"] = round(rmsd, 4)
    bxyz = binder.coord.astype(float) @ R.T + t
    b_ca = binder.atom_name == "CA"
    ca_first = bxyz[b_ca][0]
    ca_last = bxyz[b_ca][-1]
    tip = np.array((anchors or {}).get("tip_xyz")) if anchors and anchors.get("tip_xyz") else None
    groove = np.array(anchors["groove_xyz"]) if anchors and anchors.get("groove_xyz") else None
    if tip is not None:
        out["nterm_ca_to_tip_anchor_A"] = round(float(np.linalg.norm(ca_first - tip)), 2)
        out["cterm_ca_to_tip_anchor_A"] = round(float(np.linalg.norm(ca_last - tip)), 2)
        out["min_binder_atom_to_tip_anchor_A"] = round(float(np.linalg.norm(bxyz - tip, axis=1).min()), 2)
        out["nterm_closer_to_tip_anchor"] = bool(out["nterm_ca_to_tip_anchor_A"] < out["cterm_ca_to_tip_anchor_A"])
    if groove is not None:
        out["cterm_ca_to_groove_anchor_A"] = round(float(np.linalg.norm(ca_last - groove)), 2)
        out["nterm_ca_to_groove_anchor_A"] = round(float(np.linalg.norm(ca_first - groove)), 2)
    out["nterm_ca_to_cterm_ca_A"] = round(float(np.linalg.norm(ca_first - ca_last)), 2)
    # --- void occupancy (receptor-derived pocket void points)
    if "pocket" in void_pts:
        from scipy.spatial import cKDTree
        bt = cKDTree(bxyz)
        d, _ = bt.query(void_pts["pocket"], k=1)
        out["pocket_void_points"] = int(len(void_pts["pocket"]))
        out["pocket_void_frac_within_1p5A_of_binder_atom"] = round(float((d <= 1.5).mean()), 4)
        out["pocket_void_frac_within_3p0A_of_binder_atom"] = round(float((d <= 3.0).mean()), 4)
    # --- contacts / clashes with the fixed receptor (heavy atoms, 4.5 A convention; clash 2.2 A convention)
    from scipy.spatial import cKDTree
    rxyz_tree = cKDTree(receptor_ref.coord.astype(float))
    dmin, nn = rxyz_tree.query(bxyz, k=1)
    out["min_binder_receptor_atom_distance_A"] = round(float(dmin.min()), 2)
    out["n_binder_atoms_closer_than_2p2A_to_receptor"] = int((dmin < 2.2).sum())
    # backbone-only overlap (side-chain overlaps are expected to be repaired by sequence redesign / refolding; backbone overlaps are
    # not).  2.2 A / 2.5 A are SCREENING CONVENTIONS for heavy-atom overlap, not validated thresholds.
    bb = np.isin(binder.atom_name, ["N", "CA", "C", "O"])
    if bb.any():
        out["min_binder_backbone_receptor_atom_distance_A"] = round(float(dmin[bb].min()), 2)
        out["n_binder_backbone_atoms_closer_than_2p5A_to_receptor"] = int((dmin[bb] < 2.5).sum())
    res_ids_b = binder.res_id
    contact_res = sorted({int(r) for r, dd in zip(res_ids_b, dmin) if dd <= 4.5})
    out["n_binder_residues_in_contact_4p5A"] = len(contact_res)
    ecd_end = int(task.get("ecd_end") or 139)
    rec_res_of_nn = receptor_ref.res_id[nn]
    ecd_contacts = sorted({int(r) for r, dd, rr in zip(res_ids_b, dmin, rec_res_of_nn) if dd <= 4.5 and rr <= ecd_end})
    tmd_contacts = sorted({int(r) for r, dd, rr in zip(res_ids_b, dmin, rec_res_of_nn) if dd <= 4.5 and rr > ecd_end})
    out["n_binder_residues_contacting_ecd_4p5A"] = len(ecd_contacts)
    out["n_binder_residues_contacting_tmd_4p5A"] = len(tmd_contacts)
    # --- hotspot atom contacts
    btree = cKDTree(bxyz)
    by_region: dict[str, list[float]] = {}
    for h in task.get("hotspots", []):
        rows = receptor_ref[receptor_ref.res_id == h["res_id"]]
        names = h["atoms"]
        if names == "TIP":
            sel = ~np.isin(rows.atom_name, list(BACKBONE))
        else:
            sel = np.isin(rows.atom_name, names)
        if not sel.any():
            continue
        dd, _ = btree.query(rows.coord[sel].astype(float), k=1)
        by_region.setdefault(h["region"], []).extend(dd.tolist())
    for region, dd in by_region.items():
        out[f"hotspot_{region}_atoms_n"] = len(dd)
        out[f"hotspot_{region}_frac_atoms_within_4p5A_of_binder"] = round(float((np.array(dd) <= 4.5).mean()), 3)
    return out


def load_anchor_summary(task: dict[str, Any]):
    anchors = None
    void_pts: dict[str, np.ndarray] = {}
    if task.get("anchors_file") and Path(task["anchors_file"]).exists():
        a = read_json(task["anchors_file"])
        tip = (a.get("tip_anchor_override") or a["tip_anchor"])["xyz"]
        anchors = {"tip_xyz": tip, "groove_xyz": a["groove_anchor"]["xyz"] if a.get("groove_anchor") else None}
        npz = Path(task["anchors_file"]).with_suffix(".npz")
        if npz.exists():
            z = np.load(npz)
            void_pts = {k.replace("void_", ""): z[k].astype(float) for k in z.files}
    if task.get("tip_anchor_xyz") is not None or task.get("groove_anchor_xyz") is not None:
        anchors = anchors or {}
        if task.get("tip_anchor_xyz") is not None:
            anchors["tip_xyz"] = task["tip_anchor_xyz"]
        if task.get("groove_anchor_xyz") is not None:
            anchors["groove_xyz"] = task["groove_anchor_xyz"]
    return anchors, void_pts


def collect_and_analyze(task_dir: Path, out_dir: Path, task: dict[str, Any]) -> list[dict[str, Any]]:
    anchors, void_pts = load_anchor_summary(task)
    ref = None
    if (task_dir / "input" / "receptor_input.cif").exists():
        full = read_cif_any(task_dir / "input" / "receptor_input.cif")
        ref = full[full.chain_id == task["chain_in_input"]]
    rows: list[dict[str, Any]] = []
    for cif in sorted(out_dir.glob("*_model_*.cif.gz")):
        m = re.search(r"_(\d+)_model_(\d+)\.cif\.gz$", cif.name)
        js = cif.with_name(cif.name.replace(".cif.gz", ".json"))
        row: dict[str, Any] = {"design_file": cif.name, "batch": int(m.group(1)) if m else None,
                               "model": int(m.group(2)) if m else None, "sha256": sha256_file(cif)}
        if js.exists():
            meta = read_json(js)
            for k, v in (meta.get("metrics") or {}).items():
                if isinstance(v, (int, float, bool, str)) or v is None:
                    row[f"rfd3_{k}"] = v
            row["rfd3_sampled_contig"] = (meta.get("specification", {}).get("extra", {}) or {}).get("sampled_contig", "")[:60]
        try:
            row.update(analyze_design(cif, task, anchors, void_pts, ref))
        except Exception as e:  # keep a visible failure marker instead of silently dropping the design
            row["analysis_error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    return rows


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def cmd_run(args: argparse.Namespace) -> int:
    task_dir = Path(args.task_dir).resolve()
    task = read_json(task_dir / "task.json")
    task["ecd_end"] = args.ecd_end
    out_dir = task_dir / "rfd3_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = task_dir / "rfd3.log"
    inputs = {"rfd3_spec": task_dir / "rfd3_spec.json", "receptor_input": task_dir / "input" / "receptor_input.cif",
              "checkpoint": RFD3_CKPT}
    params = {"task": {k: task[k] for k in ("mode", "seed", "n_batches", "diffusion_batch_size", "contig", "sampler")}}
    sig = _common.input_signature(inputs, params) if _common else sha256_file(task_dir / "rfd3_spec.json")
    if _common and _common.is_done(task_dir, sig):
        print("task already DONE with identical inputs; skipping (delete DONE.json to rerun)")
        return 0
    cmd = rfd3_command(task_dir, task, out_dir, args.extra_arg or [])
    env = foundry_env()
    t0 = time.time()
    started = utc_now()
    poller = GpuMemPoller()
    poller.start()
    with open(log, "w") as fh:
        fh.write(f"# {started} cmd: {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(task_dir))
    poller.stop_flag.set()
    wall = time.time() - t0
    log_text = log.read_text(errors="replace")
    batch_times = [float(x) for x in re.findall(r"Finished inference batch in ([0-9.]+) seconds", log_text)]
    res = {"exit_code": proc.returncode, "wall_s": round(wall, 1), "batch_inference_s": batch_times,
           "gpu_peak_used_mib_nvidia_smi": poller.peak_mib or None, "gpu_name": poller.name_gpu,
           "nvidia_smi_samples": poller.samples, "started_utc": started, "finished_utc": utc_now(),
           "foundry_commit": "c97ad246877e2c7cb3b50e60aab7d76d02e8d393", "checkpoint": str(RFD3_CKPT),
           "checkpoint_sha256": _ckpt_sha(RFD3_CKPT)}
    if proc.returncode != 0:
        res["reason"] = "rfd3 exited non-zero; see rfd3.log"
        write_json(task_dir / "run_result.json", res)
        if _common:
            _common.mark_failed(task_dir, sig, proc.returncode, res["reason"])
        print(f"RFD3 FAILED exit={proc.returncode}; see {log}", file=sys.stderr)
        return proc.returncode
    rows = collect_and_analyze(task_dir, out_dir, task)
    for r in rows:
        r["task_id"] = task["task_id"]
        r["seed"] = task.get("seed")
        r["mode"] = task["mode"]
        r["model_id"] = task.get("model_id")
    write_tsv(task_dir / "designs.tsv", rows)
    res["n_designs"] = len(rows)
    res["n_designs_expected"] = int(task["n_batches"]) * int(task["diffusion_batch_size"])
    res["s_per_design_incl_load"] = round(wall / max(1, len(rows)), 1)
    write_json(task_dir / "run_result.json", res)
    if _common:
        _common.write_manifest(task_dir, task_id=task["task_id"], command=cmd, inputs=inputs,
                               outputs={"designs_tsv": task_dir / "designs.tsv"}, params=params, exit_code=0,
                               started=started, finished=res["finished_utc"], extra={"run_result": res})
        if len(rows) != res["n_designs_expected"]:
            _common.mark_failed(task_dir, sig, 3, f"expected {res['n_designs_expected']} designs, found {len(rows)}")
            print("design count mismatch; recorded FAILED", file=sys.stderr)
            return 3
        _common.mark_done(task_dir, sig, 0, f"{len(rows)} designs")
    print(f"RFD3 done: {len(rows)} designs in {wall:.0f}s (batch times {batch_times}); peak GPU mem (nvidia-smi) {poller.peak_mib} MiB")
    return 0


_CKPT_SHA_CACHE: dict[str, str] = {}


def _ckpt_sha(p: Path) -> str | None:
    sums = CKPT_DIR / "SHA256SUMS.txt"
    if sums.exists():
        for line in sums.read_text().splitlines():
            h, _, n = line.partition("  ")
            if n.strip() == p.name:
                return h
    return None


def cmd_analyze(args: argparse.Namespace) -> int:
    task_dir = Path(args.task_dir).resolve()
    task = read_json(task_dir / "task.json")
    task["ecd_end"] = args.ecd_end
    rows = collect_and_analyze(task_dir, task_dir / "rfd3_out", task)
    for r in rows:
        r["task_id"] = task["task_id"]
        r["seed"] = task.get("seed")
        r["mode"] = task["mode"]
    write_tsv(task_dir / "designs.tsv", rows)
    print(f"analysed {len(rows)} designs -> {task_dir / 'designs.tsv'}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    prepare_task(args)
    return cmd_run(args)



# ------------------------------------------------------------------------------------------------------------- MPNN (sequence design)
MPNN_WEIGHTS = {"proteinmpnn": "proteinmpnn_v_48_020.pt", "solublempnn": "solublempnn_v_48_020.pt"}


def binder_sequence_from_cif(path: Path, chain: str = "A") -> str:
    arr = read_cif_any(path)
    b = arr[(arr.chain_id == chain) & (arr.atom_name == "CA")]
    return "".join(THREE_TO_ONE.get(r, "X") for r in b.res_name.tolist())


def cmd_mpnn(args: argparse.Namespace) -> int:
    """Design sequences for chain A of every RFD3 output of a task with the Foundry MPNN (receptor chains fixed)."""
    task_dir = Path(args.task_dir).resolve()
    task = read_json(task_dir / "task.json")
    out_cifs = sorted((task_dir / "rfd3_out").glob("*_model_*.cif.gz"))
    if args.only:
        wanted = set(args.only.split(","))
        out_cifs = [c for c in out_cifs if any(c.name.endswith(f"_model_{w}.cif.gz") for w in wanted)]
    if not out_cifs:
        die(f"no RFD3 outputs in {task_dir / 'rfd3_out'}")
    ck = CKPT_DIR / MPNN_WEIGHTS[args.weights]
    if not ck.exists():
        die(f"missing checkpoint {ck}")
    mdir = task_dir / f"mpnn_{args.weights}"
    mdir.mkdir(parents=True, exist_ok=True)
    omit = ["UNK"] + (["CYS"] if args.omit_cys else [])
    inputs = []
    for i, c in enumerate(out_cifs):
        stem = c.name.replace(".cif.gz", "")
        inputs.append({"structure_path": str(c), "name": stem, "seed": (args.seed + i) if args.seed is not None else None,
                       "batch_size": args.n_seqs, "number_of_batches": 1, "designed_chains": [args.binder_chain],
                       "temperature": args.temperature, "omit": omit})
    cfg = {"model_type": "protein_mpnn", "checkpoint_path": str(ck), "is_legacy_weights": True, "out_directory": str(mdir / "out"),
           "write_fasta": True, "write_structures": True, "inputs": inputs}
    write_json(mdir / "mpnn_config.json", cfg)
    cmd = [str(FOUNDRY_BIN / "mpnn"), "--config_json", str(mdir / "mpnn_config.json")]
    t0 = time.time()
    poller = GpuMemPoller()
    poller.start()
    with open(mdir / "mpnn.log", "w") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=foundry_env(), cwd=str(mdir))
    poller.stop_flag.set()
    wall = time.time() - t0
    res = {"exit_code": proc.returncode, "wall_s": round(wall, 1), "gpu_peak_used_mib_nvidia_smi": poller.peak_mib or None,
           "n_inputs": len(out_cifs), "n_seqs_each": args.n_seqs, "weights": str(ck), "weights_sha256": _ckpt_sha(ck),
           "model_type": "protein_mpnn", "is_legacy_weights": True, "temperature": args.temperature, "omit": omit,
           "seed": args.seed}
    if proc.returncode != 0:
        res["reason"] = "mpnn exited non-zero; see mpnn.log"
        write_json(mdir / "run_result.json", res)
        print(f"MPNN FAILED rc={proc.returncode}; see {mdir / 'mpnn.log'}", file=sys.stderr)
        return proc.returncode
    rows = []
    for c in out_cifs:
        stem = c.name.replace(".cif.gz", "")
        for f in sorted((mdir / "out").glob(f"{stem}_b*_d*.cif*")):
            m = re.search(r"_b(\d+)_d(\d+)\.cif", f.name)
            seq = binder_sequence_from_cif(f, args.binder_chain)
            rows.append({"design_file": c.name, "mpnn_file": f.name, "batch_idx": int(m.group(1)), "design_idx": int(m.group(2)),
                         "sequence": seq, "length": len(seq), "weights": args.weights, "temperature": args.temperature,
                         "seq_hash12": hashlib.sha256(seq.upper().encode()).hexdigest()[:12]})
    # per-design MPNN confidence from the FASTA headers (written as returned)
    conf: dict[tuple[str, int], str] = {}
    for fa in (mdir / "out").glob("*.fa"):
        header = None
        for line in fa.read_text().splitlines():
            if line.startswith(">"):
                header = line[1:]
            elif header is not None:
                conf[(fa.stem, len(conf))] = header
                header = None
    res["n_designs_written"] = len(rows)
    res["fasta_headers_example"] = list(conf.values())[:2]
    write_json(mdir / "run_result.json", res)
    write_tsv(mdir / "mpnn_designs.tsv", rows)
    print(f"MPNN done: {len(rows)} sequences for {len(out_cifs)} backbones in {wall:.0f}s")
    return 0

# ------------------------------------------------------------------------------------------------------------------------ CLI
def add_common_receptor_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--receptor-cif", required=True, help="mmCIF/PDB holding the receptor (other chains are dropped and only counted)")
    p.add_argument("--chain", default="R", help="receptor chain id in the source file (default R = 6X18 author chain)")
    p.add_argument("--id-scheme", choices=["auth", "label"], default="auth", help="which source ids to read (default auth)")


def add_prepare_args(p: argparse.ArgumentParser) -> None:
    add_common_receptor_args(p)
    p.add_argument("--task-dir", required=True)
    p.add_argument("--task-id", default=None)
    p.add_argument("--mode", choices=["hotspot", "tip_pin", "both_pins"], default="hotspot",
                   help="hotspot = hotspots (+ori) only; tip_pin = additionally pin the CA of the N-terminal residue at the "
                        "receptor-derived pocket anchor; both_pins = also pin the C-terminal CA at the groove anchor")
    p.add_argument("--length", required=True, help="total length of the new chain (N or MIN-MAX), pin residues included")
    p.add_argument("--n-batches", type=int, default=1, help="batches; every batch shares one sampled length")
    p.add_argument("--diffusion-batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=None, help="RFD3 seed (seed_everything at engine start); recorded")
    p.add_argument("--anchors", default=None, help="anchors.json from `anchors`")
    p.add_argument("--tip-anchor-xyz", type=float, nargs=3, default=None)
    p.add_argument("--groove-anchor-xyz", type=float, nargs=3, default=None)
    p.add_argument("--hotspot", action="append", help="REGION=resid[:ATOM+ATOM],resid,...  (numbering as --numbering); repeatable. "
                                                      "If absent the hotspot candidates in --anchors are used")
    p.add_argument("--n-hotspots-tmd", type=int, default=None, help="use only the top-N void-ranked TMD pocket hotspot candidates")
    p.add_argument("--n-hotspots-ecd", type=int, default=None, help="use only the top-N void-ranked ECD groove hotspot candidates")
    p.add_argument("--hotspot-evidence", default="user_supplied", choices=["measured_function", "observed_contact",
                                                                           "geometric_hypothesis", "user_supplied"])
    p.add_argument("--keep-residues", default=None, help="comma list of residue ranges to keep, e.g. 29-48,62-104")
    p.add_argument("--numbering", choices=["auth", "uniprot"], default="auth")
    p.add_argument("--residue-map", default=None)
    p.add_argument("--input-chain", default="R", help="chain id written into the RFD3 input (default R)")
    p.add_argument("--ori", default="auto", help="auto | hotspots | midpoint | tip | none | x,y,z.  auto = midpoint of the two "
                                                 "receptor-derived anchors when both exist, else RFD3 infer_ori_strategy=hotspots "
                                                 "when hotspots exist, else none")
    p.add_argument("--is-non-loopy", dest="is_non_loopy", type=lambda s: s.lower() in {"1", "true", "yes"}, default=None)
    p.add_argument("--step-scale", type=float, default=None, help="RFD3 default 1.5; docs recommend 3 for PPI designability")
    p.add_argument("--gamma-0", type=float, default=None, help="RFD3 default 0.6; docs recommend 0.2 for PPI designability")
    p.add_argument("--num-timesteps", type=int, default=None, help="RFD3 default 200")
    p.add_argument("--model-id", default=None, help="receptor model id, e.g. 6X18_active (recorded)")
    p.add_argument("--receptor-state", default=None, choices=[None, "active", "inactive", "unknown"])
    p.add_argument("--family", default=None, help="design family tag (recorded)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("anchors", help="receptor-only buried-void analysis")
    add_common_receptor_args(p)
    p.add_argument("--out", required=True, help="anchors.json (+ anchors.npz next to it)")
    p.add_argument("--ecd-end", type=int, default=139, help="last ECD residue in the chosen numbering (UniProt P43220 topology: 24-139)")
    p.add_argument("--top-hotspots-tmd", type=int, default=8)
    p.add_argument("--top-hotspots-ecd", type=int, default=5)
    p.add_argument("--void-param", action="append", help="NAME=VALUE override of a void parameter (see DEFAULT_VOID_PARAMS)")
    p.add_argument("--tip-anchor-xyz", type=float, nargs=3, default=None)
    p.set_defaults(func=cmd_anchors)

    p = sub.add_parser("crop", help="receptor crop around the pocket-groove axis")
    add_common_receptor_args(p)
    p.add_argument("--anchors", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--radius", type=float, default=14.0)
    p.add_argument("--pad", type=int, default=4)
    p.add_argument("--bridge", type=int, default=8)
    p.add_argument("--min-segment", type=int, default=8)
    p.set_defaults(func=cmd_crop)

    p = sub.add_parser("prepare", help="write RFD3 input for one task")
    add_prepare_args(p)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("run", help="run a prepared task (GPU job)")
    p.add_argument("--task-dir", required=True)
    p.add_argument("--ecd-end", type=int, default=139)
    p.add_argument("--extra-arg", action="append", help="extra hydra override passed to `rfd3 design`, e.g. low_memory_mode=True")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze", help="recompute geometry sanity measurements")
    p.add_argument("--task-dir", required=True)
    p.add_argument("--ecd-end", type=int, default=139)
    p.set_defaults(func=cmd_analyze)


    p = sub.add_parser("mpnn", help="Foundry MPNN sequence design for chain A of the RFD3 outputs (GPU job)")
    p.add_argument("--task-dir", required=True)
    p.add_argument("--weights", choices=sorted(MPNN_WEIGHTS), default="solublempnn")
    p.add_argument("--n-seqs", type=int, default=4, help="sequences per backbone")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--omit-cys", action="store_true", help="omit cysteine (avoid unpaired Cys)")
    p.add_argument("--binder-chain", default="A")
    p.add_argument("--only", default=None, help="comma list of model indices to use, e.g. 0,1")
    p.set_defaults(func=cmd_mpnn)

    p = sub.add_parser("all", help="prepare + run")
    add_prepare_args(p)
    p.add_argument("--ecd-end", type=int, default=139)
    p.add_argument("--extra-arg", action="append")
    p.set_defaults(func=cmd_all)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

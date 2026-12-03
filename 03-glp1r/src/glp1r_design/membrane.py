"""Membrane orientation and a point classifier for the GLP1R receptor models.

Orientation sources (recorded side by side, never silently merged):
  * OPM  (Orientations of Proteins in Membranes) -- coordinates are rigidly transformed so the membrane normal is z and the
    centre is the origin; DUM atoms mark the slab. We recover the transform by Kabsch superposition of the matched atoms and
    express normal/centre in the deposited frame.
  * PDBTM -- JSON with a 3x4 transformation (deposited -> membrane frame) and `normal` whose length is the half-thickness.
  * ESTIMATE -- documented estimate from the TM helices of the model itself (mean oriented helix axis; centre = centroid of
    TM C-alpha; half-thickness from the C-alpha extent of the TM helices).
All three are automated, model-dependent annotations with disagreements of 7-15 degrees in the normal and 15-18 A in
thickness; they are *annotations with uncertainty*, not measurements of the real bilayer.

Classifier classes (for any point, in the receptor model frame):
  aqueous_orthosteric_cavity  inside the TM-bundle footprint within the slab and solvent-accessible from the extracellular side
  extracellular               above the slab (w > +h), or in the interfacial buffer just below +h and outside the bundle; not inside the receptor
  cytoplasmic                 below the slab (w < -h), or inside the bundle but only reachable from the cytoplasmic side
  membrane_facing_exterior    within the slab but outside the TM-bundle footprint (lipid-facing surface and beyond)
  inside_receptor             overlapping the receptor (nearest heavy atom closer than `inside_receptor_dist_A`) or in a
                              closed, solvent-inaccessible interior void
Allowed for a designed chain: aqueous_orthosteric_cavity and extracellular. Everything is a screening convention with the
parameters below (documented in configs/structures.yaml) and sensitivity runs.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .structures import kabsch

CLASSES = ("aqueous_orthosteric_cavity", "extracellular", "cytoplasmic", "membrane_facing_exterior", "inside_receptor")
ALLOWED_CLASSES = ("aqueous_orthosteric_cavity", "extracellular")


@dataclass
class MembraneFrame:
    source: str
    normal: np.ndarray            # unit vector, points to the EXTRACELLULAR side
    center: np.ndarray            # a point on the mid-plane (deposited frame)
    half_thickness: float | None  # Angstrom (None = not provided by the source)
    details: dict = field(default_factory=dict)

    def w(self, xyz: np.ndarray) -> np.ndarray:
        return (np.asarray(xyz, float) - self.center) @ self.normal

    def to_json(self) -> dict:
        return {"source": self.source, "normal": [float(x) for x in self.normal], "center": [float(x) for x in self.center],
                "half_thickness_A": None if self.half_thickness is None else float(self.half_thickness), "details": self.details}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "MembraneFrame":
        return cls(d["source"], np.array(d["normal"], float), np.array(d["center"], float), d.get("half_thickness_A"),
                   dict(d.get("details", {})))


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(_unit(a) @ _unit(b), -1.0, 1.0))))


# --------------------------------------------------------------------------------------------------- OPM / PDBTM parsers


def parse_opm_pdb(path: str | Path) -> dict:
    """Atoms keyed by (chain, resnum, icode, atom name) plus the REMARK half-thickness; DUM atoms are returned separately."""
    atoms: dict[tuple, tuple[float, float, float]] = {}
    dum: list[tuple[str, float, float, float]] = []
    half = None
    for line in Path(path).read_text().splitlines():
        if line.startswith("REMARK") and "1/2 of bilayer thickness" in line:
            try:
                half = float(line.split(":")[1])
            except ValueError:
                half = None
        elif line.startswith("ATOM") or line.startswith("HETATM"):
            resn = line[17:20].strip()
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            if resn == "DUM":
                dum.append((line[12:16].strip(), *xyz))
            elif line.startswith("ATOM"):
                atoms[(line[21], int(line[22:26]), line[26].strip(), line[12:16].strip())] = xyz
    return {"half_thickness": half, "atoms": atoms, "dum": dum}


def opm_frame(opm: Mapping[str, Any], deposited_atoms: Mapping[tuple, Sequence[float]]) -> MembraneFrame:
    """Frame in the deposited coordinate system from an OPM entry (sign of the normal still arbitrary: orient later)."""
    keys = [k for k in deposited_atoms if k in opm["atoms"]]
    if len(keys) < 50:
        raise ValueError(f"only {len(keys)} atoms match between the deposited model and the OPM file")
    P = np.array([deposited_atoms[k] for k in keys], float)
    Q = np.array([opm["atoms"][k] for k in keys], float)
    R, t, rmsd = kabsch(P, Q)
    normal = R.T @ np.array([0.0, 0.0, 1.0])
    center = R.T @ (np.zeros(3) - t)
    return MembraneFrame("OPM", _unit(normal), center, opm["half_thickness"],
                         {"n_matched_atoms": len(keys), "rigid_fit_rmsd_A": round(rmsd, 4),
                          "note": "OPM hydrophobic half-thickness from REMARK; membrane z axis recovered by rigid superposition"})


def parse_pdbtm_json(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text())
    m = d.get("additional_entry_annotations", {}).get("membrane")
    if not m:
        raise ValueError("no membrane annotation in PDBTM entry")
    tm = m["transformation_matrix"]
    M = np.array([[tm[k][c] for c in "xyz"] for k in ("rowx", "rowy", "rowz")], float)
    T = np.array([tm[k]["t"] for k in ("rowx", "rowy", "rowz")], float)
    nz = np.array([m["normal"]["x"], m["normal"]["y"], m["normal"]["z"]], float)
    return {"M": M, "T": T, "normal_vec": nz, "half_thickness": float(np.linalg.norm(nz)), "release": d.get("resource_version"),
            "software": d.get("software_version"), "tm_type": d.get("additional_entry_annotations", {}).get("tm_type")}


def pdbtm_frame(p: Mapping[str, Any]) -> MembraneFrame:
    M, T, nz = p["M"], p["T"], p["normal_vec"]
    normal = M.T @ (nz / np.linalg.norm(nz))
    center = M.T @ (-T)
    return MembraneFrame("PDBTM", _unit(normal), center, p["half_thickness"],
                         {"pdbtm_resource_version": p.get("release"), "pdbtm_software": p.get("software"),
                          "transformation_determinant": round(float(np.linalg.det(M)), 4)})


# --------------------------------------------------------------------------------------------------- helix-based estimate


def helix_axis_points(ca: np.ndarray, window: int = 4) -> np.ndarray:
    """Axis points of an alpha helix: the mean of `window` consecutive C-alpha atoms (4 ~ one turn) lies on the axis."""
    ca = np.asarray(ca, float)
    if len(ca) < window:
        return np.empty((0, 3))
    return np.array([ca[i:i + window].mean(axis=0) for i in range(len(ca) - window + 1)])


def estimate_frame(helices_ca: Sequence[np.ndarray], runs_ext_to_int: Sequence[bool], hydrophobic_mask: Sequence[np.ndarray] | None = None
                   ) -> MembraneFrame:
    """Documented estimate from the TM helices of ONE model.

    helices_ca[k]        C-alpha coordinates (sequence order) of helix k, resolved residues only
    runs_ext_to_int[k]   True if the helix runs from the extracellular to the cytoplasmic side in sequence order
                         (TM1, TM3, TM5, TM7 of a 7TM receptor with extracellular N terminus)
    The normal is the mean of the helix axes (principal axis of each helix, oriented extracellular-ward); the centre is the
    centroid of all TM C-alpha; the half-thickness is half the 5-95 percentile span of TM C-alpha along the normal.
    Splayed helices make the normal uncertain by several degrees; this is reported, not hidden."""
    axes, pts = [], []
    for ca, e2i in zip(helices_ca, runs_ext_to_int):
        ca = np.asarray(ca, float)
        if len(ca) < 12:
            continue
        c = ca.mean(0)
        _u, _s, vt = np.linalg.svd(ca - c)
        ax = vt[0]
        seq_dir = ca[-1] - ca[0]
        if e2i:
            seq_dir = -seq_dir
        if ax @ seq_dir < 0:
            ax = -ax
        axes.append(ax)
        pts.append(ca)
    if len(axes) < 4:
        raise ValueError("fewer than 4 resolved TM helices: cannot estimate a membrane frame")
    normal = _unit(np.mean(axes, axis=0))
    allp = np.vstack(pts)
    center = allp.mean(0)
    w = (allp - center) @ normal
    lo, hi = np.percentile(w, [5, 95])
    # centre on the middle of the central 90% span, halve the span
    center = center + normal * (lo + hi) / 2.0
    half = (hi - lo) / 2.0
    spread = [angle_deg(a, normal) for a in axes]
    return MembraneFrame("ESTIMATE_TM_helices", normal, center, float(half),
                         {"n_helices": len(axes), "helix_axis_angle_to_mean_deg": [round(x, 1) for x in spread],
                          "note": "mean oriented TM-helix axis; centre/half-thickness from the 5-95 percentile TM C-alpha span "
                                  "(upper bound of the lipid slab: loops/helix ends extend beyond it)"})


def orient_frame(frame: MembraneFrame, extracellular_points: np.ndarray, cytoplasmic_points: np.ndarray) -> MembraneFrame:
    """Flip the normal if needed so extracellular points have larger w than cytoplasmic points (topology from UniProt)."""
    w_ext = float(np.mean(frame.w(extracellular_points)))
    w_cyt = float(np.mean(frame.w(cytoplasmic_points)))
    n = frame.normal if w_ext > w_cyt else -frame.normal
    return MembraneFrame(frame.source, n, frame.center, frame.half_thickness,
                         {**frame.details, "mean_w_extracellular_points_A": round(float(np.mean((np.asarray(extracellular_points) - frame.center) @ n)), 2),
                          "mean_w_cytoplasmic_points_A": round(float(np.mean((np.asarray(cytoplasmic_points) - frame.center) @ n)), 2)})


def compare_frames(frames: Sequence[MembraneFrame]) -> dict:
    out: dict[str, Any] = {"pairs": []}
    for i, a in enumerate(frames):
        for b in frames[i + 1:]:
            out["pairs"].append({"a": a.source, "b": b.source, "normal_angle_deg": round(angle_deg(a.normal, b.normal), 2),
                                 "center_offset_along_a_normal_A": round(float((b.center - a.center) @ a.normal), 2),
                                 "center_distance_A": round(float(np.linalg.norm(b.center - a.center)), 2),
                                 "half_thickness_difference_A": None if a.half_thickness is None or b.half_thickness is None
                                 else round(float(b.half_thickness - a.half_thickness), 2)})
    return out


# --------------------------------------------------------------------------------------------------- classifier


DEFAULT_PARAMS = {
    "grid_spacing_A": 1.0,               # [convention] lattice for the accessibility map
    "inside_receptor_dist_A": 2.2,       # [convention] nearest receptor heavy atom closer than this = overlap (non-bonded C-C contacts are >= ~3.3 A)
    "accessibility_exclusion_A": 3.0,    # [convention] lattice points closer than this to a receptor heavy atom are not solvent accessible
                                         # (1.4 A probe + ~1.6 A atom radius); at <= 2.8 the extracellular and cytoplasmic cavities merge in 6X18
    "accessibility_exclusion_max_A": 3.6,  # [convention] upper bound of the adaptive search for a radius that separates the two cavities
    "snap_max_A": 2.5,                   # [convention] a point is assigned the connectivity of the nearest accessible lattice cell within this distance
    "bundle_margin_A": 6.0,              # [convention] in-plane dilation of the hull of TM helix axes that delimits the bundle footprint
    "slab_margin_A": 0.0,                # [convention] extra thickness added to each side of the slab
    "top_buffer_A": 3.0,                 # [convention] no 'membrane_facing_exterior' call within this distance below the extracellular
                                         # slab boundary (interfacial zone; OPM and PDBTM thicknesses disagree by ~3 A)
    "bulk_extracellular_w_A": 20.0,      # lattice points above h + this are bulk extracellular seeds
    "bulk_cytoplasmic_w_A": 12.0,        # lattice points below -(h + this) are bulk cytoplasmic seeds
    "helix_window": 4,
    "slice_A": 2.0,                      # w-resolution of the bundle footprint polygons
    "slice_halfwidth_A": 3.0,            # axis points within this distance in w contribute to a slice
}


class MembraneClassifier:
    """Classify points relative to one receptor model + one membrane frame.

    Build once (`MembraneClassifier(receptor_xyz, tm_helices_ca, frame)`), then call `.classify(points)`.
    receptor_xyz must contain REAL heavy atoms of the receptor only (no ligand, no placeholders)."""

    def __init__(self, receptor_xyz: np.ndarray, tm_helices_ca: Sequence[np.ndarray], frame: MembraneFrame,
                 params: Mapping[str, Any] | None = None):
        from scipy.ndimage import generate_binary_structure, label
        from scipy.spatial import ConvexHull, cKDTree

        self.p = dict(DEFAULT_PARAMS)
        if params:
            self.p.update(params)
        if frame.half_thickness is None:
            raise ValueError("membrane frame has no half-thickness")
        self.frame = frame
        self.h = float(frame.half_thickness) + float(self.p["slab_margin_A"])
        self.xyz = np.asarray(receptor_xyz, float)
        self.tree = cKDTree(self.xyz)
        # in-plane basis
        n = frame.normal
        a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        self.e1 = _unit(np.cross(n, a))
        self.e2 = np.cross(n, self.e1)
        # bundle footprint polygons per w-slice (from helix axis points)
        axis_pts = np.vstack([helix_axis_points(c, self.p["helix_window"]) for c in tm_helices_ca if len(c) >= self.p["helix_window"]])
        w_ax = frame.w(axis_pts)
        uv = np.stack([(axis_pts - frame.center) @ self.e1, (axis_pts - frame.center) @ self.e2], axis=1)
        step = float(self.p["slice_A"])
        self.w_levels = np.arange(np.floor(w_ax.min() / step) * step, np.ceil(w_ax.max() / step) * step + step, step)
        self._hulls: list[tuple[np.ndarray, np.ndarray] | None] = []
        hw = float(self.p["slice_halfwidth_A"])
        for lv in self.w_levels:
            sel = np.abs(w_ax - lv) <= hw
            if sel.sum() < 3:
                self._hulls.append(None)
                continue
            try:
                hull = ConvexHull(uv[sel])
            except Exception:
                self._hulls.append(None)
                continue
            eq = hull.equations  # a*u + b*v + c <= 0 inside; (a,b) is the outward unit normal => signed distance
            self._hulls.append((eq[:, :2].copy(), eq[:, 2].copy()))
        # fill missing levels with nearest available
        avail = [i for i, hh in enumerate(self._hulls) if hh is not None]
        if not avail:
            raise ValueError("could not build any bundle footprint polygon from the TM helices")
        for i in range(len(self._hulls)):
            if self._hulls[i] is None:
                j = min(avail, key=lambda k: abs(k - i))
                self._hulls[i] = self._hulls[j]
        # accessibility lattice and connectivity RESTRICTED to the bundle interior (+ everything outside the slab); the lipid-exposed exterior
        # inside the slab is excluded from the graph, otherwise the extracellular and cytoplasmic bulks connect around the helices
        from scipy.ndimage import distance_transform_edt

        sp = float(self.p["grid_spacing_A"])
        lo = self.xyz.min(0) - 16.0
        hi = self.xyz.max(0) + 16.0
        self.origin = lo
        self.shape = tuple(int(np.ceil((hi[i] - lo[i]) / sp)) + 1 for i in range(3))
        ax = [lo[i] + sp * np.arange(self.shape[i]) for i in range(3)]
        gx, gy, gz = np.meshgrid(*ax, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        d, _ = self.tree.query(pts, k=1)
        w = self.frame.w(pts)
        inb = self._inside_bundle(pts)
        in_slab = np.abs(w) <= self.h
        # adaptive exclusion radius: start at `accessibility_exclusion_A` and grow (step 0.1 A) until the cavities reachable from the
        # extracellular and the cytoplasmic bulk no longer merge, or `accessibility_exclusion_max_A` is reached (then recorded as failed)
        excl = float(self.p["accessibility_exclusion_A"])
        excl_max = float(self.p["accessibility_exclusion_max_A"])
        while True:
            accessible = d >= excl
            graph = accessible & ((in_slab & inb) | (w > self.h) | (w < -self.h))
            lab, _n = label(graph.reshape(self.shape), structure=generate_binary_structure(3, 1))
            labr = lab.ravel()
            ext_seed = np.unique(labr[graph & (w > self.h + float(self.p["bulk_extracellular_w_A"]))])
            cyt_seed = np.unique(labr[graph & (w < -(self.h + float(self.p["bulk_cytoplasmic_w_A"])))])
            ext_seed, cyt_seed = ext_seed[ext_seed > 0], cyt_seed[cyt_seed > 0]
            shared = int(len(np.intersect1d(ext_seed, cyt_seed)))
            if shared == 0 or excl + 1e-9 >= excl_max:
                break
            excl = round(excl + 0.1, 3)
        self.exclusion_used_A = excl
        self.n_shared_components = shared
        self.accessible_grid = accessible.reshape(self.shape)
        self.ext_conn = (np.isin(labr, ext_seed) & graph).reshape(self.shape)
        self.cyt_conn = (np.isin(labr, cyt_seed) & graph & ~np.isin(labr, ext_seed)).reshape(self.shape)
        # code per graph cell: 0 none, 1 extracellular-connected, 2 cytoplasmic-connected (extracellular wins if the two merge)
        code = np.zeros(self.shape, dtype=np.int8)
        code[self.cyt_conn] = 2
        code[self.ext_conn] = 1
        graph_grid = graph.reshape(self.shape)
        dist, idx = distance_transform_edt(~graph_grid, return_indices=True, sampling=sp)
        self._snap_dist = dist.astype(np.float32)
        self._snap_code = code[idx[0], idx[1], idx[2]]  # code of the nearest graph cell (valid where snap distance is small)
        self.n_grid = int(np.prod(self.shape))
        self.n_accessible = int(accessible.sum())

    # -------- geometry helpers
    def lattice_points(self, accessible_only: bool = True) -> np.ndarray:
        """Coordinates of the accessibility lattice points (optionally only the solvent-accessible ones)."""
        sp = float(self.p["grid_spacing_A"])
        ax = [self.origin[i] + sp * np.arange(self.shape[i]) for i in range(3)]
        gx, gy, gz = np.meshgrid(*ax, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        if accessible_only:
            pts = pts[self.accessible_grid.ravel()]
        return pts

    def _inside_bundle(self, pts: np.ndarray) -> np.ndarray:
        """True where the in-plane position is within `bundle_margin_A` of the hull of TM helix axes at that w-level."""
        w = self.frame.w(pts)
        u = (pts - self.frame.center) @ self.e1
        v = (pts - self.frame.center) @ self.e2
        idx = np.clip(np.round((w - self.w_levels[0]) / float(self.p["slice_A"])).astype(int), 0, len(self.w_levels) - 1)
        out = np.zeros(len(pts), bool)
        for k in np.unique(idx):
            sel = idx == k
            nrm, off = self._hulls[k]
            sd = (np.outer(u[sel], nrm[:, 0]) + np.outer(v[sel], nrm[:, 1]) + off[None, :]).max(axis=1)  # signed distance (>0 outside)
            out[sel] = sd <= float(self.p["bundle_margin_A"])
        return out

    def _snap_codes(self, pts: np.ndarray) -> np.ndarray:
        """Connectivity code (0 none/closed, 1 extracellular-connected, 2 cytoplasmic-connected) of the nearest accessible graph cell
        within `snap_max_A`; points outside the lattice are far from the receptor and count as extracellular-connected."""
        sp = float(self.p["grid_spacing_A"])
        ijk = np.round((pts - self.origin) / sp).astype(int)
        inb = ((ijk >= 0) & (ijk < np.array(self.shape))).all(axis=1)
        out = np.ones(len(pts), dtype=np.int8)
        ii = ijk[inb]
        near = self._snap_dist[ii[:, 0], ii[:, 1], ii[:, 2]] <= float(self.p["snap_max_A"])
        codes = np.where(near, self._snap_code[ii[:, 0], ii[:, 1], ii[:, 2]], 0)
        out[inb] = codes
        return out

    def classify(self, points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points, float))
        out = np.empty(len(pts), dtype=object)
        finite = np.isfinite(pts).all(axis=1)
        out[~finite] = None
        P = pts[finite]
        if len(P) == 0:
            return out
        d, _ = self.tree.query(P, k=1)
        w = self.frame.w(P)
        inside_bundle = self._inside_bundle(P)
        codes = self._snap_codes(P)
        ext_c = codes == 1
        cyt_c = codes == 2
        top = self.h - float(self.p["top_buffer_A"])
        conds = [
            d < float(self.p["inside_receptor_dist_A"]),
            w < -self.h,
            w > self.h,
            w > top,
            ~inside_bundle,
            ext_c,
            cyt_c,
        ]
        choices = [
            "inside_receptor",
            "cytoplasmic",
            "extracellular",
            np.where(inside_bundle & ext_c, "aqueous_orthosteric_cavity", "extracellular"),
            "membrane_facing_exterior",
            "aqueous_orthosteric_cavity",
            "cytoplasmic",
        ]
        cls = np.select(conds, choices, default="inside_receptor").astype(object)
        out[finite] = cls
        return out

    def summary(self, points: np.ndarray) -> dict[str, int]:
        labs = self.classify(points)
        return {c: int(sum(1 for x in labs if x == c)) for c in CLASSES} | {"unclassified_nonfinite": int(sum(1 for x in labs if x is None))}

    def to_json_params(self) -> dict:
        return {**self.p, "effective_half_thickness_A": self.h, "n_lattice_points": self.n_grid, "n_accessible_lattice_points": self.n_accessible,
                "n_footprint_slices": len(self.w_levels), "n_components_shared_by_extracellular_and_cytoplasmic_bulk": self.n_shared_components,
                "accessibility_exclusion_used_A": self.exclusion_used_A, "cavity_separation_ok": self.n_shared_components == 0}


def exterior_probe_point(classifier: MembraneClassifier, tm_xyz: np.ndarray, distance_A: float = 5.0) -> np.ndarray:
    """A constructed point on the TM exterior: the TM atom farthest from the bundle axis in the mid-plane slab, displaced
    `distance_A` further outward along that radial direction. Used by tests/validation (a constructed geometry, not data)."""
    fr = classifier.frame
    w = fr.w(tm_xyz)
    sel = np.abs(w) < 4.0
    P = tm_xyz[sel]
    u = (P - fr.center) @ classifier.e1
    v = (P - fr.center) @ classifier.e2
    cu, cv = float(np.mean(u)), float(np.mean(v))
    r = np.hypot(u - cu, v - cv)
    k = int(np.argmax(r))
    direction = (u[k] - cu) * classifier.e1 + (v[k] - cv) * classifier.e2
    direction /= np.linalg.norm(direction)
    return P[k] + direction * distance_A

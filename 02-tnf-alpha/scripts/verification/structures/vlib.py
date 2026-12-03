"""vlib.py - small independent helper library for independent structure verification.

NOTHING here imports or reuses code from scripts/targets/ (the primary pipeline). Only third-party libraries:
gemmi (used as a *tokenizer* for mmCIF tables / for crystal symmetry), numpy, scipy, Biopython (BLOSUM62 matrix + one cross-check aligner).
Every external file is treated as untrusted DATA: it is parsed, compared with values re-derived from the raw RCSB files, and never
used as a source of truth.
"""
import csv
import hashlib
import json
import math
import os
import tempfile
import re
from collections import Counter, defaultdict
from pathlib import Path

import gemmi
import numpy as np

PROJ = Path("/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha")
T = PROJ / "targets"
RAW = T / "raw"
OUT = PROJ / "scripts" / "verification" / "structures" / "results"
SCRATCH = Path(os.environ.get("TNF_SCRATCH") or tempfile.gettempdir())

# Official design sequences: typed again from the shared preamble (page snapshot 2026-10-06T02:14Z), NOT read from the primary analysis files.
HUMAN = "VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL"
MOUSE = "LRSSSQNSSDKPVAHVVANHQVEEQLEWLSQRANALLANGMDLKDNQLVVPADGLYLVYSQVLFKGQGCPDYVLLTHTVSRFAISYQEKVNLLSAVKSPCPKDTPEGAELKPWYEPIYLGGVFQLEKGDQLSAEVNLPKYLDFAESGQVYFGVIAL"
OFF = {"human": HUMAN, "mouse": MOUSE}
PDBID = {"human": "1TNF", "mouse": "2TNF"}
ACC = {"human": "P01375", "mouse": "P06804"}
CHAINS = "ABC"

AA3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P",
           SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
AA1TO3 = {v: k for k, v in AA3.items()}

# heavy atoms expected for each residue type (without OXT); used to detect incomplete side chains
EXPECTED_ATOMS = {
    "ALA": "N CA C O CB", "ARG": "N CA C O CB CG CD NE CZ NH1 NH2", "ASN": "N CA C O CB CG OD1 ND2", "ASP": "N CA C O CB CG OD1 OD2",
    "CYS": "N CA C O CB SG", "GLN": "N CA C O CB CG CD OE1 NE2", "GLU": "N CA C O CB CG CD OE1 OE2", "GLY": "N CA C O",
    "HIS": "N CA C O CB CG ND1 CD2 CE1 NE2", "ILE": "N CA C O CB CG1 CG2 CD1", "LEU": "N CA C O CB CG CD1 CD2", "LYS": "N CA C O CB CG CD CE NZ",
    "MET": "N CA C O CB CG SD CE", "PHE": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ", "PRO": "N CA C O CB CG CD", "SER": "N CA C O CB OG",
    "THR": "N CA C O CB OG1 CG2", "TRP": "N CA C O CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2", "TYR": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH",
    "VAL": "N CA C O CB CG1 CG2",
}
EXPECTED_ATOMS = {k: v.split() for k, v in EXPECTED_ATOMS.items()}


# ---------------------------------------------------------------------------------------------------------------------- generic IO
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def read_tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path, rows, cols=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if cols is None:
        cols = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=False, default=str)


def nz(v):
    """mmCIF null ('?' or '.') -> None"""
    return None if v in ("?", ".") else v


# ---------------------------------------------------------------------------------------------------------------------- mmCIF / PDB readers
def read_cif_block(path):
    return gemmi.cif.read_file(str(path)).sole_block()


def read_atom_site(path):
    """All _atom_site rows of an mmCIF file as dicts (own column handling; optional columns -> None)."""
    blk = read_cif_block(path)
    cat = blk.get_mmcif_category("_atom_site.", raw=True)
    n = len(cat["id"])
    rows = []
    for i in range(n):
        g = lambda k, i=i: (nz(cat[k][i]) if k in cat else None)
        rows.append(dict(
            group=g("group_PDB"), id=int(cat["id"][i]), elem=g("type_symbol"), atom=g("label_atom_id").strip('"'), alt=g("label_alt_id"), comp=g("label_comp_id"),
            asym=g("label_asym_id"), ent=g("label_entity_id"), label_seq=(int(g("label_seq_id")) if g("label_seq_id") else None), icode=(g("pdbx_PDB_ins_code") or ""),
            xyz=(float(cat["Cartn_x"][i]), float(cat["Cartn_y"][i]), float(cat["Cartn_z"][i])), occ=float(cat["occupancy"][i]), b=float(cat["B_iso_or_equiv"][i]),
            auth_seq=(int(g("auth_seq_id")) if g("auth_seq_id") else None), auth_asym=g("auth_asym_id"), auth_comp=g("auth_comp_id"),
            auth_atom=(g("auth_atom_id") or "").strip('"'), model=int(g("pdbx_PDB_model_num") or 1)))
    return rows, blk


def read_pdb_atoms(path):
    """Fixed-column PDB parser (own). Returns (atoms, other_lines). Atoms: dicts for ATOM/HETATM records with model number."""
    atoms, other, model = [], [], 1
    for line in open(path):
        rec = line[:6]
        if rec.startswith("MODEL"):
            model = int(line[10:14])
        if rec in ("ATOM  ", "HETATM"):
            atoms.append(dict(group=rec.strip(), serial=int(line[6:11]), atom=line[12:16].strip(), alt=line[16].strip(), comp=line[17:20].strip(), chain=line[21],
                              resseq=int(line[22:26]), icode=line[26].strip(), xyz=(float(line[30:38]), float(line[38:46]), float(line[46:54])),
                              occ=float(line[54:60]), b=float(line[60:66]), elem=line[76:78].strip(), model=model))
        else:
            other.append(line.rstrip("\n"))
    return atoms, other


def entity_poly_seq(blk):
    """{entity_id: [(num, mon_id)]} from _entity_poly_seq."""
    cat = blk.get_mmcif_category("_entity_poly_seq.", raw=True)
    out = defaultdict(list)
    for e, n, m in zip(cat["entity_id"], cat["num"], cat["mon_id"]):
        out[e].append((int(n), m))
    return {k: [m for _, m in sorted(v)] for k, v in out.items()}


def seq_one_letter(three_list):
    return "".join(AA3.get(x, "X") for x in three_list)


# ---------------------------------------------------------------------------------------------------------------------- geometry
def kabsch(P, Q):
    """Rotation R, translation t such that R @ p + t ~ q (least squares). Returns R, t, rmsd. Proper rotation guaranteed."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = qc - R @ pc
    rmsd = float(np.sqrt((((P @ R.T + t) - Q) ** 2).sum(1).mean()))
    return R, t, rmsd


def rot_angle_axis(R):
    """(angle in degrees, unit axis) of a proper rotation matrix; axis sign follows the right-hand rule (R v = v rotated by +angle)."""
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    ang = math.degrees(math.acos(c))
    w, v = np.linalg.eig(R)
    k = int(np.argmin(abs(w - 1)))
    ax = np.real(v[:, k])
    ax /= np.linalg.norm(ax)
    # fix sign by the antisymmetric part: (R - R^T)/2 = sin(theta) [ax]x
    asym = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    if np.dot(asym, ax) < 0:
        ax = -ax
    return ang, ax


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = np.dot(v, w)
    y = np.dot(np.cross(b1n, v), w)
    return math.degrees(math.atan2(y, x))


def angle3(p, q, r):
    v1, v2 = p - q, r - q
    return math.degrees(math.acos(float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))))


# ---------------------------------------------------------------------------------------------------------------------- SASA (own Shrake-Rupley)
BONDI = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}


def sphere_points(n=480):
    """Golden-spiral points on the unit sphere."""
    i = np.arange(n) + 0.5
    phi = math.pi * (3.0 - math.sqrt(5.0)) * i
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def atom_sasa(xyz, radii, probe=1.4, n_points=480):
    """Per-atom SASA (A^2) of an atom set (own implementation; no solvent-exposure cutoff tricks)."""
    from scipy.spatial import cKDTree
    xyz = np.asarray(xyz, float)
    rr = np.asarray(radii, float) + probe
    sp = sphere_points(n_points)
    tree = cKDTree(xyz)
    maxr = rr.max()
    out = np.zeros(len(xyz))
    for i in range(len(xyz)):
        nb = [j for j in tree.query_ball_point(xyz[i], rr[i] + maxr) if j != i]
        pts = xyz[i] + rr[i] * sp
        if nb:
            nb = np.array(nb)
            d2 = ((pts[:, None, :] - xyz[nb][None, :, :]) ** 2).sum(-1)
            buried = (d2 < (rr[nb] ** 2)[None, :]).any(1)
            free = (~buried).sum()
        else:
            free = len(pts)
        out[i] = 4 * math.pi * rr[i] ** 2 * free / n_points
    return out


def elem_radius(elem):
    return BONDI.get(elem.upper(), 1.7)


# ---------------------------------------------------------------------------------------------------------------------- alignment (own Gotoh DP with traceback)
def blosum62():
    from Bio.Align import substitution_matrices
    return substitution_matrices.load("BLOSUM62")


def gotoh_align_all(a, b, B62, go=-10.0, ge=-0.5):
    """Global affine-gap alignment (gap of length k costs go + (k-1)*ge, EMBOSS Needle convention; no end-gap penalty modification).
    Returns (best_score, list_of_all_optimal_alignments[(a_aligned, b_aligned)] up to 200)."""
    n, m = len(a), len(b)
    NEG = -1e18
    M = np.full((n + 1, m + 1), NEG)
    X = np.full((n + 1, m + 1), NEG)   # gap in b (a residue vs '-')
    Y = np.full((n + 1, m + 1), NEG)   # gap in a
    M[0, 0] = 0.0
    for i in range(1, n + 1):
        X[i, 0] = go + (i - 1) * ge
    for j in range(1, m + 1):
        Y[0, j] = go + (j - 1) * ge
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            M[i, j] = max(M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1]) + B62[a[i - 1]][b[j - 1]]
            X[i, j] = max(M[i - 1, j] + go, X[i - 1, j] + ge, Y[i - 1, j] + go)
            Y[i, j] = max(M[i, j - 1] + go, Y[i, j - 1] + ge, X[i, j - 1] + go)
    best = max(M[n, m], X[n, m], Y[n, m])
    eps = 1e-9
    results = []

    def tb(i, j, state, ra, rb):
        if len(results) >= 200:
            return
        if i == 0 and j == 0:
            results.append(("".join(reversed(ra)), "".join(reversed(rb))))
            return
        if state == "M":
            if i == 0 or j == 0:
                return
            prev = M[i, j] - B62[a[i - 1]][b[j - 1]]
            for ps, arr in (("M", M), ("X", X), ("Y", Y)):
                if abs(arr[i - 1, j - 1] - prev) < eps:
                    tb(i - 1, j - 1, ps, ra + [a[i - 1]], rb + [b[j - 1]])
        elif state == "X":
            if i == 0:
                return
            for ps, arr, pen in (("M", M, go), ("X", X, ge), ("Y", Y, go)):
                if abs(arr[i - 1, j] + pen - X[i, j]) < eps:
                    tb(i - 1, j, ps, ra + [a[i - 1]], rb + ["-"])
        else:
            if j == 0:
                return
            for ps, arr, pen in (("M", M, go), ("Y", Y, ge), ("X", X, go)):
                if abs(arr[i, j - 1] + pen - Y[i, j]) < eps:
                    tb(i, j - 1, ps, ra + ["-"], rb + [b[j - 1]])

    for st, arr in (("M", M), ("X", X), ("Y", Y)):
        if abs(arr[n, m] - best) < eps:
            tb(n, m, st, [], [])
    return float(best), sorted(set(results))


def aln_pairs(ha, ma):
    """[(i_in_a (1-based), j_in_b (1-based))] for aligned (non-gap) columns."""
    ia = ib = 0
    out = []
    for x, y in zip(ha, ma):
        if x != "-":
            ia += 1
        if y != "-":
            ib += 1
        if x != "-" and y != "-":
            out.append((ia, ib))
    return out


def score_aln(ha, ma, B62, go=-10.0, ge=-0.5):
    s, ing = 0.0, None
    for x, y in zip(ha, ma):
        if x == "-" or y == "-":
            k = "h" if x == "-" else "m"
            s += ge if ing == k else go
            ing = k
        else:
            s += B62[x][y]
            ing = None
    return s

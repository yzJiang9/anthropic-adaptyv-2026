"""Shared helpers for TASK S (TNF-alpha target dossier, part 1: structures).

Numbering vocabulary used in every script/table of this task
------------------------------------------------------------
uniprot_position  : residue number in the UniProt entry (P01375 human, P06804 mouse). Always DERIVED by locating the
                    official sequence inside the UniProt sequence (never assumed).
mature_position   : 1 = first residue of the soluble construct (human V = UniProt P01375 77; mouse L = UniProt P06804 80).
auth_seq_id       : residue number written by the depositors in the original RCSB file (PDB "resSeq"), plus insertion code.
label_seq_id      : mmCIF entity-sequence index (position in _entity_poly_seq) of the ORIGINAL RCSB mmCIF.
model_input_index : 1-based per-chain residue index used by BoltzGen (= label_seq_id of the PREPARED mmCIF; see
                    targets/prepared/README.md and targets/prepared/boltzgen_check/).

This file was rewritten from scratch by the second (complete) run of TASK S; nothing is imported from the interrupted
first attempt except raw RCSB files / metadata that were re-verified by scripts s01_verify_raw.py and s01b_fetch_metadata.py.
"""
import csv
import datetime as _dt
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

PROJ = Path(os.environ.get("TNF", "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"))
T = PROJ / "targets"
RAW = T / "raw"
META = T / "meta"
PREP = T / "prepared"
TV = T / "trimer_verification"
SA = T / "structure_alignment"
LOGS = T / "logs"
BGCHECK = PREP / "boltzgen_check"
REPORTS = PROJ / "reports"
SCRIPTS = PROJ / "scripts" / "targets"

# Official design-target sequences (page snapshot 2026-10-06T02:14Z, copied from the shared preamble).
# They are re-verified against UniProt REST (s02) and against the saved page snapshot (s02, soft check).
OFFICIAL = {
    "human": "VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL",
    "mouse": "LRSSSQNSSDKPVAHVVANHQVEEQLEWLSQRANALLANGMDLKDNQLVVPADGLYLVYSQVLFKGQGCPDYVLLTHTVSRFAISYQEKVNLLSAVKSPCPKDTPEGAELKPWYEPIYLGGVFQLEKGDQLSAEVNLPKYLDFAESGQVYFGVIAL",
}
SPECIES = {
    "human": dict(pdb="1TNF", uniprot="P01375", u_start=77, u_end=233, n=157, chains=("A", "B", "C")),
    "mouse": dict(pdb="2TNF", uniprot="P06804", u_start=80, u_end=235, n=156, chains=("A", "B", "C")),
}
PAGE_SNAPSHOT_TEXT = PROJ / "rules" / "snapshots" / "20261006T022746Z" / "text" / "challenge_tnf-alpha.next_f_payload.txt"

AA1 = "ACDEFGHIKLMNPQRSTVWY"
THREE2ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I",
                 LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
ONE2THREE = {v: k for k, v in THREE2ONE.items()}

# Heavy atoms expected per standard residue (no OXT, no hydrogens). Used only to flag incomplete side chains;
# the table itself is cross-checked against the data in s03 (the commonest observed atom count per residue type must agree).
BACKBONE = ("N", "CA", "C", "O")
SIDECHAIN = dict(
    GLY=(), ALA=("CB",), SER=("CB", "OG"), CYS=("CB", "SG"), VAL=("CB", "CG1", "CG2"), THR=("CB", "OG1", "CG2"),
    LEU=("CB", "CG", "CD1", "CD2"), ILE=("CB", "CG1", "CG2", "CD1"), PRO=("CB", "CG", "CD"),
    MET=("CB", "CG", "SD", "CE"), ASP=("CB", "CG", "OD1", "OD2"), ASN=("CB", "CG", "OD1", "ND2"),
    GLU=("CB", "CG", "CD", "OE1", "OE2"), GLN=("CB", "CG", "CD", "OE1", "NE2"), LYS=("CB", "CG", "CD", "CE", "NZ"),
    ARG=("CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"), HIS=("CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    PHE=("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"), TYR=("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    TRP=("CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
)


def expected_atoms(resname3):
    return BACKBONE + SIDECHAIN[resname3]


def max_asa_table():
    """Maximum residue ASA (A^2): Tien et al. 2013 'theoretical' set, taken from the installed Biopython
    (Bio.PDB.DSSP.residue_max_acc['Wilke'], whose source comment reads 'Wilke: Tien et al. 2013
    https://doi.org/10.1371/journal.pone.0080635')."""
    from Bio.PDB.DSSP import residue_max_acc
    return dict(residue_max_acc["Wilke"])


# ----------------------------------------------------------------------------------------------------------------------
# generic utilities
# ----------------------------------------------------------------------------------------------------------------------
def utc_now():
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def write_tsv(path, rows, columns):
    """Write list-of-dicts as TSV with exactly the given columns. None -> empty string; bool -> true/false;
    floats are written with up to 4 decimals (no scientific notation unless tiny)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def fmt(v):
        if v is None:
            return ""
        if isinstance(v, (bool, np.bool_)):
            return "true" if v else "false"
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return ""
            return f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) >= 1e-4 or v == 0 else f"{v:.3e}"
        if isinstance(v, (np.integer,)):
            return str(int(v))
        return str(v)

    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in columns])


def read_tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def uniprot_json(acc):
    return json.load(open(META / f"uniprot_{acc}.json"))


def uniprot_seq(acc):
    return uniprot_json(acc)["sequence"]["value"]


def uniprot_offset(species):
    """mature -> uniprot offset derived from sequences: uniprot_position = mature_position + offset."""
    useq = uniprot_seq(SPECIES[species]["uniprot"])
    first = useq.find(OFFICIAL[species])
    if first < 0:
        raise ValueError(f"{species}: official sequence not found in UniProt {SPECIES[species]['uniprot']}")
    if useq.find(OFFICIAL[species], first + 1) >= 0:
        raise ValueError(f"{species}: official sequence occurs more than once in UniProt sequence")
    return first  # 0-based start index == offset, since mature 1 <-> uniprot (first+1)


def wrap(s, n=60):
    return "\n".join(s[i:i + n] for i in range(0, len(s), n))


def ranges(nums):
    """[1,2,3,7,8] -> '1-3,7-8'"""
    nums = sorted(nums)
    out = []
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}-{nums[j]}" if j > i else f"{nums[i]}")
        i = j + 1
    return ",".join(out)


# ----------------------------------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------------------------------
def kabsch(P, Q):
    """Least-squares rigid superposition of P onto Q (both (n,3)). Returns R (3,3), t (3,), rmsd with  Q ~ P @ R.T + t."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = qc - R @ pc
    diff = (P @ R.T + t) - Q
    rmsd = float(np.sqrt((diff ** 2).sum() / len(P)))
    return R, t, rmsd


def rot_axis_angle(R):
    """Rotation matrix -> (unit axis, angle in degrees [0,180]) ; axis oriented by right-hand rule."""
    cos = (np.trace(R) - 1.0) / 2.0
    cos = max(-1.0, min(1.0, cos))
    ang = np.degrees(np.arccos(cos))
    if ang < 1e-6:
        return np.array([0.0, 0.0, 1.0]), 0.0
    if abs(ang - 180.0) < 1e-4:
        w, v = np.linalg.eigh((R + R.T) / 2.0)
        return v[:, np.argmax(w)], 180.0
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return ax / np.linalg.norm(ax), float(ang)


def screw_decompose(R, t):
    """Rigid motion x -> R x + t  ==> (axis u, angle deg, translation along axis, a point p on the axis).
    A pure rotation about an axis (no screw) has translation ~ 0."""
    u, ang = rot_axis_angle(R)
    t_par = float(t @ u)
    t_perp = t - t_par * u
    # point on axis: (I - R) p = t_perp, solve in the plane perpendicular to u
    A = np.eye(3) - R
    p, *_ = np.linalg.lstsq(A, t_perp, rcond=None)
    p = p - (p @ u) * u  # closest point to origin on the axis
    return u, ang, t_par, p


def angle_between_axes(u, v):
    """Smallest angle (deg) between two axis directions regardless of sign."""
    c = abs(float(np.clip(u @ v, -1, 1)))
    return float(np.degrees(np.arccos(c)))


def line_distance(p1, u1, p2, u2):
    """Distance between two (nearly parallel or skew) infinite lines."""
    n = np.cross(u1, u2)
    nn = np.linalg.norm(n)
    if nn < 1e-8:  # parallel
        d = p2 - p1
        return float(np.linalg.norm(d - (d @ u1) * u1))
    return float(abs((p2 - p1) @ n) / nn)


def rodrigues(u, theta_deg):
    th = np.radians(theta_deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


# ----------------------------------------------------------------------------------------------------------------------
# SASA (Shrake-Rupley via biotite, ProtOr radii) -- one implementation, used identically in s03/s04
# ----------------------------------------------------------------------------------------------------------------------
SASA_PROBE = 1.4
SASA_POINTS = 1000
SASA_RADII = "ProtOr"  # united-atom radii of Tsai et al. 1999 as implemented in biotite.structure.info.vdw_radius_protor


def biotite_atoms(chains_atoms):
    """chains_atoms: list of dicts with keys chain, res_id, res_name, atom_name, element, xyz  (one dict per atom).
    Returns biotite AtomArray."""
    import biotite.structure as struc
    n = len(chains_atoms)
    arr = struc.AtomArray(n)
    arr.coord = np.array([a["xyz"] for a in chains_atoms], dtype=np.float32)
    arr.chain_id = np.array([a["chain"] for a in chains_atoms])
    arr.res_id = np.array([a["res_id"] for a in chains_atoms], dtype=int)
    arr.res_name = np.array([a["res_name"] for a in chains_atoms])
    arr.atom_name = np.array([a["atom_name"] for a in chains_atoms])
    arr.element = np.array([a["element"] for a in chains_atoms])
    arr.hetero = np.zeros(n, dtype=bool)
    return arr


def atom_sasa(arr, probe=SASA_PROBE, points=SASA_POINTS, radii=SASA_RADII):
    import biotite.structure as struc
    s = struc.sasa(arr, probe_radius=probe, point_number=points, vdw_radii=radii, ignore_ions=False)
    if np.isnan(s).any():
        raise ValueError(f"NaN SASA for atoms: {[(arr.res_name[i], arr.atom_name[i]) for i in np.where(np.isnan(s))[0][:5]]}")
    return s


def sh(cmd, **kw):
    """run a shell command, return CompletedProcess (text mode)."""
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, **kw)


# ----------------------------------------------------------------------------------------------------------------------
# structure loading (gemmi) and the documented altloc rule
# ----------------------------------------------------------------------------------------------------------------------
def load_asu(species, kind="cif"):
    """Original RCSB mmCIF of the entry (asymmetric unit) read with gemmi (never modified on disk)."""
    import gemmi
    fn = RAW / f"{SPECIES[species]['pdb']}.{kind}"
    st = gemmi.read_structure(str(fn))
    st.setup_entities()
    return st


def polymer_entity(st):
    ents = [e for e in st.entities if e.entity_type.name == "Polymer"]
    assert len(ents) == 1, f"expected one polymer entity, found {len(ents)}"
    return ents[0]


def entity_sequence_1(st):
    """One-letter sequence of the polymer entity (_entity_poly_seq)."""
    return "".join(THREE2ONE[x] for x in polymer_entity(st).full_sequence)


def resolve_altlocs(res):
    """DOCUMENTED ALTLOC RULE.  Atoms without an altloc id are always kept.  If a residue carries alternate-conformer atoms,
    the atoms of exactly ONE conformer are kept: the altloc id with the highest mean occupancy over its atoms; ties are broken
    by the alphabetically first id.  Returns (kept_atoms, chosen_altloc_or_None, all_altloc_ids).  (Neither 1TNF nor 2TNF contains
    any altloc atom, so the rule is implemented and tested for completeness but never triggered on these two entries.)"""
    alts = sorted({a.altloc for a in res if a.altloc != "\0"})
    if not alts:
        return list(res), None, []
    occ = {}
    for alt in alts:
        o = [a.occ for a in res if a.altloc == alt]
        occ[alt] = sum(o) / len(o)
    best = sorted(alts, key=lambda k: (-occ[k], k))[0]
    return [a for a in res if a.altloc in ("\0", best)], best, alts


def chain_atom_dicts(st, chain_name, relabel=None):
    """Polymer atoms (altloc rule applied) of one chain as dicts for biotite_atoms().  res_id = label_seq_id."""
    out = []
    ch = st[0][chain_name]
    for res in ch.get_polymer():
        kept, _, _ = resolve_altlocs(res)
        for a in kept:
            out.append(dict(chain=relabel or chain_name, res_id=int(res.label_seq), res_name=res.name, atom_name=a.name,
                            element=a.element.name, xyz=(a.pos.x, a.pos.y, a.pos.z), b=a.b_iso, occ=a.occ))
    return out


def per_residue_sum(arr, values):
    """Sum per-atom values per (chain_id,res_id) -> dict[(chain,res_id)] = float."""
    out = {}
    for c, r, v in zip(arr.chain_id, arr.res_id, values):
        out[(str(c), int(r))] = out.get((str(c), int(r)), 0.0) + float(v)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Asp143 side-chain graft (used by s03b_d143_audit.py for planning and s04_prepare_trimers.py for execution)
# ----------------------------------------------------------------------------------------------------------------------
def dihedral(p0, p1, p2, p3):
    """Dihedral angle in degrees (IUPAC sign convention) for four points."""
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    b0 = p0 - p1
    b1 = p2 - p1
    b1 = b1 / np.linalg.norm(b1)
    b2 = p3 - p2
    v = b0 - (b0 @ b1) * b1
    w = b2 - (b2 @ b1) * b1
    x = v @ w
    y = np.cross(b1, v) @ w
    return float(np.degrees(np.arctan2(y, x)))


GRAFT_ATOMS = ("CG", "OD1", "OD2")          # atoms taken from the donor Asp
LEU_REMOVED = ("CG", "CD1", "CD2")          # Leu side-chain atoms beyond CB that are deleted
ANCHOR = ("N", "CA", "C", "CB")             # local backbone + CB used for the superposition


def graft_asp(target_xyz, donor_xyz):
    """Graft CG/OD1/OD2 of a donor Asp onto a target residue.

    target_xyz / donor_xyz: dict atom name -> xyz (target needs N, CA, C, CB; donor needs N, CA, C, CB, CG, OD1, OD2).
    1) Kabsch superposition of the donor N/CA/C/CB onto the target N/CA/C/CB (local_rmsd4 reported);
    2) rotation from (1) is kept, but the translation is chosen so that the donor CB lands exactly on the target CB
       (so the CB-CG bond length of the donor is preserved); the residual of N/CA/C after this CB-anchored transform is reported.
    Returns dict(new={atom: xyz}, local_rmsd4, anchored_rmsd_NCAC, R, t_anchored)."""
    d_bb = np.array([donor_xyz[n] for n in ANCHOR], float)
    t_bb = np.array([target_xyz[n] for n in ANCHOR], float)
    R, t, rmsd4 = kabsch(d_bb, t_bb)
    t_anch = t_bb[3] - R @ d_bb[3]
    new = {n: (R @ np.asarray(donor_xyz[n], float) + t_anch) for n in GRAFT_ATOMS}
    res = (d_bb[:3] @ R.T + t_anch) - t_bb[:3]
    return dict(new=new, local_rmsd4=float(rmsd4), anchored_rmsd_NCAC=float(np.sqrt((res ** 2).sum(1).mean())), R=R, t_anchored=t_anch)


def best_pairing_rmsd(graft_xyz, leu_xyz):
    """RMSD between grafted {CG, OD1, OD2} and the observed Leu {CG, CD1, CD2}; OD1/OD2 may pair with CD1/CD2 in either order."""
    g = {n: np.asarray(graft_xyz[n], float) for n in GRAFT_ATOMS}
    l = {n: np.asarray(leu_xyz[n], float) for n in LEU_REMOVED}
    best = None
    for od1, od2 in (("CD1", "CD2"), ("CD2", "CD1")):
        d2 = ((g["CG"] - l["CG"]) ** 2).sum() + ((g["OD1"] - l[od1]) ** 2).sum() + ((g["OD2"] - l[od2]) ** 2).sum()
        r = float(np.sqrt(d2 / 3.0))
        if best is None or r < best[0]:
            best = (r, {"OD1": od1, "OD2": od2})
    return best

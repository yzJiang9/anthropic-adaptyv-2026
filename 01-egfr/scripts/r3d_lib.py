"""Tier-D helpers: ideal His-bearing helices, placement on the EGFR Domain III acidic cluster, constrained Rosetta rigid-body docking in the protonated state (HIS_P),
salt-bridge / glycan / hydrophobic-patch diagnostics.  Imports scripts/r3_hisko.py (same PyRosetta flags, same beta_nov16 score function, set_type, dG).
Target = data/EGFR_D3_306-484.pdb (chain A, 306-484, same frame as 6ARU); helix = chain B."""
import sys, os, math, itertools, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3_hisko as h
import r2_geom as G
pr, SF = h.pr, h.SF
R = pr.rosetta
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
TARGET = f"{E}/data/EGFR_D3_306-484.pdb"
CLUSTERS = {"A": [364, 367, 369], "B": [367, 369, 397]}
ACIDO = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
APOLAR = {"LEU", "ILE", "VAL", "PHE", "PRO", "MET", "TRP", "TYR", "ALA", "CYS"}

# ---------------------------------------------------------------- helix library
def wheel_class(L, his):
    """classify each helix position by angular distance (100 deg / residue) from the His face centre."""
    ang = np.deg2rad([100.0 * k for k in range(1, L + 1)]); ha = ang[[p - 1 for p in his]]
    centre = math.atan2(np.sin(ha).mean(), np.cos(ha).mean())
    d = np.abs(np.rad2deg(np.angle(np.exp(1j * (ang - centre)))))
    return ["face" if x <= 45 else "flank" if x <= 100 else "back" for x in d]

def make_seq(L, his, rng):
    """His on one face; the rest Ala/Ser/Thr/Gln near the target-facing side, Glu/Lys/Gln/Ala/Ser on the back; no Leu/Ile/Val/aromatics, no Asp, no Cys, no Pro."""
    cls = wheel_class(L, his); s = []
    for k in range(1, L + 1):
        if k in his: s.append("H"); continue
        c = cls[k - 1]
        if c == "face": s.append(rng.choice(list("AAASSTQ")))
        elif c == "flank": s.append(rng.choice(list("AAASQQT")))
        else: s.append(rng.choice(list("EEKKQAS")))
    s[0] = rng.choice("ST") if 1 not in his else s[0]            # N-cap
    # avoid acidic residue directly next to His (i+-1) and reduce E/K clashes with the acid cluster: back-face only, already
    return "".join(s)

def build_helix(seq):
    """Ideal alpha helix (phi -57 psi -47 omega 180), N-acetyl / C-methylamide capped, all His in the protonated HIS_P state."""
    pose = pr.pose_from_sequence(seq, "fa_standard"); n = pose.size()
    R.core.pose.remove_lower_terminus_type_from_pose_residue(pose, 1); R.core.pose.remove_upper_terminus_type_from_pose_residue(pose, n)
    from pyrosetta.rosetta.core.chemical import VariantType
    R.core.pose.add_variant_type_to_pose_residue(pose, VariantType.ACETYLATED_NTERMINUS_VARIANT, 1)
    R.core.pose.add_variant_type_to_pose_residue(pose, VariantType.METHYLATED_CTERMINUS_VARIANT, n)
    for i in range(1, n + 1): pose.set_phi(i, -57.0); pose.set_psi(i, -47.0); pose.set_omega(i, 180.0)
    for i, a in enumerate(seq, 1):
        if a == "H": h.set_type(pose, i, "HIS_P")
    pi = R.core.pose.PDBInfo(pose); pose.pdb_info(pi)
    for i in range(1, n + 1): pi.set_resinfo(i, "B", i)
    return pose

def xyz(v): return np.array([v.x, v.y, v.z])

def get_coords(pose):
    return [(i, k, xyz(pose.residue(i).xyz(k))) for i in range(1, pose.size() + 1) for k in range(1, pose.residue(i).natoms() + 1)]

def transform(pose, Rm, t):
    for i in range(1, pose.size() + 1):
        for k in range(1, pose.residue(i).natoms() + 1):
            p = Rm @ xyz(pose.residue(i).xyz(k)) + t
            pose.set_xyz(R.core.id.AtomID(k, i), R.numeric.xyzVector_double_t(*p))

def helix_frame(pose, his_idx):
    ca = np.array([xyz(pose.residue(i).xyz("CA")) for i in range(1, pose.size() + 1)]); c = ca.mean(0)
    a = np.linalg.svd(ca - c)[2][0]
    if np.dot(ca[-1] - ca[0], a) < 0: a = -a
    cb = np.mean([xyz(pose.residue(i).xyz("CB")) for i in his_idx], axis=0); f = cb - c; f -= np.dot(f, a) * a
    return c, a, f / np.linalg.norm(f)

def rotmat_from_basis(b_from, b_to):
    return b_to.T @ b_from                                      # rows of b_* are orthonormal basis vectors

def rodrigues(axis, ang):
    axis = axis / np.linalg.norm(axis); K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K

def load_target():
    return pr.pose_from_pdb(TARGET)

def carboxylate_atoms(tpose, nums):
    out = []
    for n in nums:
        i = tpose.pdb_info().pdb2pose("A", n); r = tpose.residue(i); out.append((n, i, [r.atom_index(a) for a in ACIDO[r.name3()]]))
    return out

def surface_normal(tpose, centre):
    X = np.array([xyz(tpose.residue(i).xyz(k)) for i in range(1, tpose.size() + 1) for k in range(1, tpose.residue(i).natoms() + 1)
                  if not tpose.residue(i).atom_is_hydrogen(k)])
    d = X - centre; r = np.linalg.norm(d, axis=1); m = r < 14
    n = -(d[m] / r[m, None] ** 3).sum(0); return n / np.linalg.norm(n)

def place_helix(hpose, his_idx, centre, normal, rng):
    """random placement of the helix above the cluster centre with the His face pointing at the target; returns a transformed copy."""
    hp = hpose.clone(); c, a, f = helix_frame(hp, his_idx)
    th = rng.uniform(0, 2 * math.pi); e1 = np.cross(normal, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(normal, e1)
    at = math.cos(th) * e1 + math.sin(th) * e2; ft = -normal
    b_from = np.array([a, f, np.cross(a, f)]); b_to = np.array([at, ft, np.cross(at, ft)])
    Rm = rotmat_from_basis(b_from, b_to); Rm = rodrigues(at, rng.normal(0, math.radians(25))) @ Rm
    t3 = np.cross(at, ft)
    cen = centre + normal * rng.uniform(7.5, 10.5) + at * rng.uniform(-5, 5) + t3 * rng.uniform(-3, 3)
    transform(hp, Rm, cen - Rm @ c)
    return hp

def combine(tpose, hpose):
    p = tpose.clone(); R.core.pose.append_pose_to_pose(p, hpose, True)
    mj = R.utility.vector1_int(); mj.append(1)
    R.protocols.docking.setup_foldtree(p, "A_B", mj)
    return p

# ---------------------------------------------------------------- constraints
def add_ambiguous_constraints(pose, carb, his_idx, lo=2.55, hi=3.10, sd=0.4):
    """per carboxylate: ambiguous (min over helix His x {ND1,NE2} x {O1,O2}) flat-harmonic distance restraint 2.55-3.10 A (protonated N...O salt bridge)."""
    pose.remove_constraints()
    AP, AC, FH, AID = R.core.scoring.constraints.AtomPairConstraint, R.core.scoring.constraints.AmbiguousConstraint, R.core.scoring.func.FlatHarmonicFunc, R.core.id.AtomID
    V = R.utility.vector1_std_shared_ptr_const_core_scoring_constraints_Constraint_t
    for n, ci, oidx in carb:
        v = V()
        for hi_ in his_idx:
            hr = pose.residue(hi_)
            for nn in ("ND1", "NE2"):
                for oi in oidx:
                    v.append(AP(AID(hr.atom_index(nn), hi_), AID(oi, ci), FH((lo + hi) / 2, sd, (hi - lo) / 2)))
        pose.add_constraint(AC(v))

# ---------------------------------------------------------------- diagnostics
def his_n_atoms(pose, his_idx):
    return [(hi_, nn, xyz(pose.residue(hi_).xyz(nn))) for hi_ in his_idx for nn in ("ND1", "NE2")]

def salt_bridges(pose, carb, his_idx, cut=3.3):
    """max matching carboxylate <-> distinct His ring N within cut (heavy-atom N...O); returns (n, description, best distances per carboxylate)."""
    N = his_n_atoms(pose, his_idx); best = {}
    for n, ci, oidx in carb:
        O = [xyz(pose.residue(ci).xyz(o)) for o in oidx]
        best[n] = [min(np.linalg.norm(p - o) for o in O) for (_, _, p) in N]
    cn = [c[0] for c in carb]; bestn = (-1, None)
    for assign in itertools.product(range(-1, len(N)), repeat=len(cn)):
        used = [a for a in assign if a >= 0]
        if len(set(used)) != len(used): continue
        ok = [(c, a) for c, a in zip(cn, assign) if a >= 0 and best[c][a] <= cut]
        if len(ok) != len([a for a in assign if a >= 0]): continue
        score = (len(ok), -sum(best[c][a] for c, a in ok))
        if bestn[1] is None or score > bestn[0]: bestn = (score, ok)
    ok = bestn[1] or []
    desc = ";".join(f"{c}:H{N[a][0]}.{N[a][1]}:{best[c][a]:.2f}" for c, a in ok)
    mind = {c: min(best[c]) for c in cn}
    return len(ok), desc, mind

def glycan_dist(pose, helix_idx):
    """min heavy-atom distance helix <-> glycan core atoms (NAG1/2 + chain A NAGs) and <-> all glycan atoms; target frame == 6ARU frame."""
    gx = np.array([a.coord for a, _ in G.glyc]); cm = np.array(G.core)
    H = np.array([xyz(pose.residue(i).xyz(k)) for i in helix_idx for k in range(1, pose.residue(i).natoms() + 1) if not pose.residue(i).atom_is_hydrogen(k)])
    d = np.linalg.norm(H[:, None, :] - gx[None, :, :], axis=2)
    return float(d[:, cm].min()), float(d.min())

def hphob_polar(pose, helix_idx, tidx):
    """number of helix residues (non-His, non-Ala) with a side-chain polar atom (N/O) within 4.0 A of >=3 apolar target carbons: desolvation / wrong-patch diagnostic."""
    TX = np.array([xyz(pose.residue(i).xyz(k)) for i in tidx if pose.residue(i).name3() in APOLAR for k in range(1, pose.residue(i).natoms() + 1)
                   if pose.residue(i).atom_type(k).element() == "C" and not pose.residue(i).atom_is_hydrogen(k) and k > pose.residue(i).last_backbone_atom()])
    cnt = 0
    for i in helix_idx:
        r = pose.residue(i)
        if r.name3() in ("HIS", "ALA", "GLY") : continue
        P = [xyz(r.xyz(k)) for k in range(r.first_sidechain_atom(), r.nheavyatoms() + 1) if r.atom_type(k).element() in ("N", "O")]
        if not P or len(TX) == 0: continue
        n = max(int((np.linalg.norm(TX - p, axis=1) < 4.0).sum()) for p in P)
        cnt += n >= 3
    return cnt

def contact_residues(pose, helix_idx, tidx, cut=4.0):
    H = [(i, np.array([xyz(pose.residue(i).xyz(k)) for k in range(1, pose.residue(i).nheavyatoms() + 1)])) for i in helix_idx]
    T = np.array([xyz(pose.residue(i).xyz(k)) for i in tidx for k in range(1, pose.residue(i).nheavyatoms() + 1)])
    return {i: bool((np.linalg.norm(X[:, None] - T[None], axis=2) < cut).any()) for i, X in H}

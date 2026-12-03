"""Shared helpers for the TNF-alpha complex / epitope analysis (agent 'complexes').

Numbering policy (project-wide): mature_position 1 = first residue of the soluble construct
  human : UniProt P01375 residue 77 (V77)  -> mature = uniprot - 76
  mouse : UniProt P06804 residue 80 (L80)  -> mouse_mature = uniprot - 79 ; human-equivalent mature position via the human/mouse alignment.
Every residue number that leaves this module is labelled with its numbering system in the column name.

Only light CPU work (numpy / scipy / gemmi / biotite).  Nothing here writes outside the paths it is told to write to.
"""
import os, re, json, gzip, math, itertools, hashlib, collections
import numpy as np
import gemmi
from Bio import Align
from Bio.Align import substitution_matrices

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
RAW = f"{PROJ}/references/complexes/raw"
TARGETS = f"{PROJ}/targets"          # READ-ONLY for this agent

# ----------------------------------------------------------------------------------------------------------------------
# reference sequences (read from the targets dossier files; asserted against the sequences quoted in the shared preamble)
# ----------------------------------------------------------------------------------------------------------------------
HUMAN_OFFICIAL = ("VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL")
MOUSE_OFFICIAL = ("LRSSSQNSSDKPVAHVVANHQVEEQLEWLSQRANALLANGMDLKDNQLVVPADGLYLVYSQVLFKGQGCPDYVLLTHTVSRFAISYQEKVNLLSAVKSPCPKDTPEGAELKPWYEPIYLGGVFQLEKGDQLSAEVNLPKYLDFAESGQVYFGVIAL")
assert len(HUMAN_OFFICIAL) == 157 and len(MOUSE_OFFICIAL) == 156
HUMAN_UNIPROT_OFFSET = 76    # mature = uniprot - 76
MOUSE_UNIPROT_OFFSET = 79    # mouse mature = uniprot - 79


def read_fasta_seq(path):
    seq = []
    for line in open(path):
        if not line.startswith(">"):
            seq.append(line.strip())
    return "".join(seq)


def load_uniprot_full():
    """Full-length P01375 / P06804 precursor sequences (files saved by the targets agent; read-only) - verified against official."""
    h = read_fasta_seq(f"{TARGETS}/meta/uniprot_P01375.fasta")
    m = read_fasta_seq(f"{TARGETS}/meta/uniprot_P06804.fasta")
    assert h[76:233] == HUMAN_OFFICIAL, "human official != UniProt 77-233"
    assert m[79:235] == MOUSE_OFFICIAL, "mouse official != UniProt 80-235"
    return h, m


THREE2ONE = {}
def one_letter(resname):
    """3-letter -> 1-letter (modified residues mapped to parent where tabulated, else 'X')."""
    if resname in THREE2ONE:
        return THREE2ONE[resname]
    info = gemmi.find_tabulated_residue(resname)
    ol = info.one_letter_code.upper() if info is not None and info.one_letter_code != " " else "X"
    if not ol.strip():
        ol = "X"
    THREE2ONE[resname] = ol
    return ol


def make_aligner(mode="global", end_gap_free=True, open_gap=-10.0, extend_gap=-0.5):
    al = Align.PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.mode = mode
    al.open_gap_score = open_gap
    al.extend_gap_score = extend_gap
    if end_gap_free:
        al.end_gap_score = 0.0
    return al


def aligned_index_map(target, query, aligner=None):
    """Return dict query_index(0-based) -> target_index(0-based) for aligned (match/mismatch) columns of the best alignment."""
    aligner = aligner or make_aligner()
    aln = aligner.align(target, query)[0]
    mp = {}
    for (t0, t1), (q0, q1) in zip(*aln.aligned):
        for k in range(t1 - t0):
            mp[q0 + k] = t0 + k
    return mp, aln.score


def human_mouse_map():
    """Global alignment of the official mature sequences -> dict mouse_mature(1-based) -> human_mature(1-based) for aligned columns."""
    al = make_aligner(end_gap_free=False, open_gap=-10.0, extend_gap=-0.5)
    mp, _ = aligned_index_map(HUMAN_OFFICIAL, MOUSE_OFFICIAL, al)
    return {q + 1: t + 1 for q, t in mp.items()}


# ----------------------------------------------------------------------------------------------------------------------
# TNF protomer residue mapping
# ----------------------------------------------------------------------------------------------------------------------
class ResMap:
    """Per-residue numbering map of one TNF polymer chain (author chain id) of an mmCIF file."""
    def __init__(self, chain_name, rows, method, identity, n_aligned, n_modeled, notes):
        self.chain = chain_name
        self.rows = rows               # list of dict, in chain order
        self.method = method
        self.identity = identity
        self.n_aligned = n_aligned
        self.n_modeled = n_modeled
        self.notes = notes


def entity_full_seq_one_letter(ent):
    return "".join(one_letter(m) for m in ent.full_sequence)


def map_tnf_chain(st, chain, species, uni_h, uni_m, hm_map):
    """Map every modeled polymer residue of `chain` to UniProt / mature / human-mature numbering.

    Primary method: align the entity SEQRES (full construct, including unmodeled residues) to the UniProt precursor (semi-global,
    free end gaps so tags overhang), then follow label_seq_id.  Cross-check: align the modeled-residue sequence independently
    and compare.  Returns ResMap.
    """
    species_ref = uni_h if species == "human" else uni_m
    ref_off = HUMAN_UNIPROT_OFFSET if species == "human" else MOUSE_UNIPROT_OFFSET
    poly = chain.get_polymer()
    residues = list(poly)
    ent = st.get_entity_of(poly)
    full = entity_full_seq_one_letter(ent) if ent is not None and len(ent.full_sequence) > 0 else None
    aln1 = None
    notes = []
    label2uni = {}
    if full:
        mp, sc = aligned_index_map(species_ref, full)
        label2uni = {q + 1: t + 1 for q, t in mp.items()}        # label_seq_id (1-based) -> uniprot position (1-based)
    # independent alignment of the modeled-residue sequence
    coord_seq = "".join(one_letter(r.name) for r in residues)
    mp2, sc2 = aligned_index_map(species_ref, coord_seq)
    rows = []
    n_ident = 0
    n_al = 0
    disagree = 0
    for i, r in enumerate(residues):
        uni2 = mp2.get(i)
        uni2 = uni2 + 1 if uni2 is not None else None
        uni1 = label2uni.get(r.label_seq) if (full and r.label_seq) else None
        uni = uni1 if uni1 is not None else uni2
        if uni1 is not None and uni2 is not None and uni1 != uni2:
            disagree += 1
        mature = None
        hmature = None
        wt = None
        if uni is not None:
            wt = species_ref[uni - 1]
            n_al += 1
            if wt == one_letter(r.name):
                n_ident += 1
            mature = uni - ref_off
            if species == "human":
                hmature = mature if 1 <= mature <= 157 else (mature if mature <= 0 else None)
            else:
                hmature = hm_map.get(mature) if 1 <= mature <= 156 else None
        rows.append(dict(auth_resnum=r.seqid.num, ins_code=(r.seqid.icode if r.seqid.icode != " " else ""),
                         resname=r.name, one=one_letter(r.name), label_seq=r.label_seq, uniprot_pos=uni,
                         native_mature=mature, human_mature=hmature, wt_aa=wt,
                         mismatch=(wt is not None and wt != one_letter(r.name)), idx=i))
    if disagree:
        notes.append(f"{disagree} residues where SEQRES-based and coordinate-based alignments disagree")
    nm = sum(1 for x in rows if x["mismatch"])
    if nm:
        notes.append(f"{nm} modeled residues differ from the {species} reference sequence")
    return ResMap(chain.name, rows, "SEQRES->UniProt semi-global BLOSUM62 (cross-checked with coordinate-sequence alignment)",
                  (n_ident / n_al if n_al else 0.0), n_al, len(residues), "; ".join(notes))


# ----------------------------------------------------------------------------------------------------------------------
# assemblies / atom tables
# ----------------------------------------------------------------------------------------------------------------------
ADDITIVES = {"HOH", "DOD", "GOL", "EDO", "SO4", "PO4", "MRD", "MPD", "TRS", "IPA", "CL", "K", "NA", "MG", "ZN", "NI", "CO",
             "CA", "ACT", "PEG", "PGE", "PG4", "FMT", "DMS", "BME", "CD", "MN", "TLA", "MES", "EPE", "IMD", "ACY", "CIT", "NO3"}
GLYCAN_RES = {"NAG", "BMA", "MAN", "FUC", "NDG", "GAL", "SIA", "BGC", "FUL"}

_RADIUS_CACHE = {}
def atom_radius(resname, atomname, element):
    from biotite.structure import info
    key = (resname, atomname, element)
    r = _RADIUS_CACHE.get(key)
    if r is None:
        try:
            r = float(info.vdw_radius_protor(resname, atomname))
        except Exception:
            try:
                r = float(info.vdw_radius_single(element.upper()))
            except Exception:
                r = 1.7
        _RADIUS_CACHE[key] = r
    return r


def _transform_xyz(tr, xyz):
    """gemmi.Transform (mat, vec) applied to (n,3) array."""
    mat = np.array(tr.mat.tolist()); vec = np.array(tr.vec.tolist())
    return xyz @ mat.T + vec


class Cx:
    """Atom table + unit table of one complex (an assembly, the ASU, or a custom assembly)."""
    pass


def identity_copy(op_name="1"):
    return dict(op=op_name, transform=gemmi.Transform(), subchains=None)


def assembly_copies(assembly):
    out = []
    for gi, gen in enumerate(assembly.generators):
        subs = set(gen.subchains) if len(gen.subchains) else None
        for op in gen.operators:
            out.append(dict(op=op.name, transform=op.transform, subchains=subs, chains=set(gen.chains) if len(gen.chains) else None, gen=gi))
    return out


def build_complex(st, copies, tnf_chain_names, ligand_resnames=(), model_index=0):
    """Build the heavy-atom table for the given copies.

    Atoms: heavy atoms only, one conformer per residue (lowest altloc letter), waters and crystallisation additives dropped.
    Hetero residues: kept if (a) their name is in ligand_resnames (they become their own 'ligand' unit) or (b) they are
    glycans / other non-additive hetero groups sitting inside a NON-TNF chain (they stay with that chain's unit).
    Hetero groups inside a TNF chain that are not listed ligands are dropped.
    """
    model = st[model_index]
    ligand_resnames = set(ligand_resnames)
    rows = []   # dict per atom
    units = {}  # uid -> dict
    xyz_list = []
    for cp in copies:
        subs = cp.get("subchains"); chs = cp.get("chains")
        for chain in model:
            for res in chain:
                if subs is not None and res.subchain not in subs:
                    continue
                if chs is not None and chain.name not in chs:
                    continue
                if res.is_water():
                    continue
                is_poly = (res.entity_type == gemmi.EntityType.Polymer)
                is_tnf_chain = chain.name in tnf_chain_names
                if is_poly:
                    if is_tnf_chain:
                        kind = "tnf"
                    else:
                        kind = "binder_poly"
                    uid = f"{chain.name}|{cp['op']}"
                else:
                    nm = res.name
                    if nm in ligand_resnames:
                        kind = "ligand"
                        uid = f"{chain.name}|{cp['op']}|{nm}{res.seqid.num}{res.seqid.icode.strip()}"
                    elif nm in ADDITIVES:
                        continue
                    elif is_tnf_chain:
                        continue
                    else:
                        kind = "binder_poly"        # glycan / cap group of a binder chain: stays with that chain
                        uid = f"{chain.name}|{cp['op']}"
                if uid not in units:
                    units[uid] = dict(uid=uid, auth=chain.name, op=cp["op"], kind=kind, label_asym=res.subchain,
                                      entity_id=res.entity_id, resnames=set())
                units[uid]["resnames"].add(res.name)
                # choose conformer
                altlocs = sorted({a.altloc for a in res if a.altloc != "\0"})
                keep = altlocs[0] if altlocs else None
                for a in res:
                    if a.is_hydrogen():
                        continue
                    if a.altloc != "\0" and a.altloc != keep:
                        continue
                    rows.append((uid, chain.name, cp["op"], res.subchain, res.entity_id, res.name, res.seqid.num,
                                 res.seqid.icode.strip(), res.label_seq if res.label_seq else -1, a.name, a.element.name,
                                 kind, 1 if is_poly else 0))
                    xyz_list.append(_apply_tr(cp["transform"], a.pos))
    cx = Cx()
    cx.units = units
    cols = ["uid", "chain", "op", "label_asym", "entity_id", "resname", "resnum", "icode", "label_seq", "atom", "element", "kind", "is_poly"]
    for i, c in enumerate(cols):
        arr = np.array([r[i] for r in rows])
        setattr(cx, c, arr)
    cx.xyz = np.array(xyz_list, dtype=float).reshape(-1, 3)
    cx.n = len(rows)
    # residue index (unique residue key per atom)
    keys = {}
    ridx = np.empty(cx.n, dtype=int)
    for i in range(cx.n):
        k = (cx.uid[i], cx.resnum[i], cx.icode[i], cx.resname[i])
        j = keys.get(k)
        if j is None:
            j = len(keys); keys[k] = j
        ridx[i] = j
    cx.ridx = ridx
    cx.res_keys = list(keys.keys())
    cx.radius = np.array([atom_radius(cx.resname[i], cx.atom[i], cx.element[i]) for i in range(cx.n)])
    return cx


# ----------------------------------------------------------------------------------------------------------------------
# contacts / SASA
# ----------------------------------------------------------------------------------------------------------------------
from scipy.spatial import cKDTree

def unit_atom_idx(cx, uids):
    uids = set(uids)
    return np.array([i for i in range(cx.n) if cx.uid[i] in uids], dtype=int)


def atoms_of_kind(cx, kind):
    return np.where(cx.kind == kind)[0]


def contact_table(cx, idx_a, idx_b, cutoff=4.5):
    """All heavy-atom pairs (a in idx_a, b in idx_b) with distance <= cutoff.  Returns (ia, ib, d) arrays of global indices."""
    if len(idx_a) == 0 or len(idx_b) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    ta = cKDTree(cx.xyz[idx_a]); tb = cKDTree(cx.xyz[idx_b])
    sm = ta.sparse_distance_matrix(tb, cutoff, output_type="coo_matrix")
    ia = idx_a[sm.row]; ib = idx_b[sm.col]
    return ia, ib, sm.data


def residue_contacts(cx, idx_a, idx_b, cutoff=4.5, search=8.0):
    """Per residue of the A set: min distance to any B atom (searched up to `search` A), number of A-B atom pairs <= cutoff, set of
    B chains (auth ids) within cutoff, B chain of the nearest atom.  Returns dict ridx -> (min_dist, n_pairs, chains_within_cutoff, nearest_chain)."""
    out = {}
    if len(idx_a) == 0 or len(idx_b) == 0:
        return out
    ta = cKDTree(cx.xyz[idx_a]); tb = cKDTree(cx.xyz[idx_b])
    sm = ta.sparse_distance_matrix(tb, search, output_type="coo_matrix")
    ia = idx_a[sm.row]; ib = idx_b[sm.col]; d = sm.data
    for a_i, b_i, dist in zip(ia, ib, d):
        r = cx.ridx[a_i]
        e = out.get(r)
        if e is None:
            e = [dist, 0, set(), cx.chain[b_i]]
            out[r] = e
        if dist < e[0]:
            e[0] = dist; e[3] = cx.chain[b_i]
        if dist <= cutoff:
            e[1] += 1
            e[2].add(str(cx.chain[b_i]))
    return {k: (v[0], v[1], v[2], str(v[3])) for k, v in out.items()}


def sasa_per_atom(cx, include_idx, compute_idx=None, probe=1.4, n_points=1000):
    """Shrake-Rupley SASA (biotite) with explicit per-atom radii (ProtOr-style radii for residues known to biotite, element radii otherwise).
    `include_idx`: atoms present in the calculation (occluders); SASA is returned (len(include_idx),) in the same order,
    only atoms in `compute_idx` (subset of include_idx) get a value; others NaN."""
    import biotite.structure as struc
    include_idx = np.asarray(include_idx)
    n = len(include_idx)
    arr = struc.AtomArray(n)
    arr.coord = cx.xyz[include_idx].astype(np.float32)
    arr.element = np.array([e.upper() for e in cx.element[include_idx]])
    arr.res_name = cx.resname[include_idx]
    arr.atom_name = cx.atom[include_idx]
    arr.chain_id = cx.uid[include_idx]
    arr.res_id = cx.ridx[include_idx]
    arr.hetero = np.zeros(n, dtype=bool)
    radii = cx.radius[include_idx]
    if compute_idx is None:
        filt = np.ones(n, dtype=bool)
    else:
        s = set(int(x) for x in compute_idx)
        filt = np.array([int(i) in s for i in include_idx])
    sa = struc.sasa(arr, probe_radius=probe, atom_filter=filt, ignore_ions=False, point_number=n_points, vdw_radii=radii)
    return sa


def residue_sums(cx, include_idx, values):
    """Sum per-atom values (aligned with include_idx) into dict ridx -> sum, ignoring NaN."""
    out = {}
    for i, v in zip(include_idx, values):
        if np.isnan(v):
            continue
        r = cx.ridx[i]
        out[r] = out.get(r, 0.0) + float(v)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# crystal-symmetry trimer builder (for entries whose asymmetric unit holds one TNF protomer, e.g. 3WD5, 3L9J)
# ----------------------------------------------------------------------------------------------------------------------
class AffineT:
    """Cartesian affine map x' = M x + v (used for crystal-symmetry copies; gemmi.Transform has no setters)."""
    def __init__(self, M, v):
        self.M = np.asarray(M, dtype=float); self.v = np.asarray(v, dtype=float)
    def apply_xyz(self, xyz):
        return np.asarray(xyz, dtype=float) @ self.M.T + self.v


def make_transform(M, v):
    return AffineT(M, v)


def _apply_tr(tr, pos):
    """Apply gemmi.Transform or AffineT to a gemmi.Position, returning [x,y,z]."""
    if isinstance(tr, AffineT):
        return tr.apply_xyz([pos.x, pos.y, pos.z]).tolist()
    p = tr.apply(pos)
    return [p.x, p.y, p.z]


def _cart_ops(st, shifts=range(-2, 3)):
    """Yield (op_index, shift(3,), M(3x3), v(3,)) Cartesian affine maps for every space-group operation x lattice translation."""
    cell = st.cell
    sg = st.find_spacegroup()
    F = np.array(cell.frac.mat.tolist()); O = np.array(cell.orth.mat.tolist())
    for k, op in enumerate(sg.operations()):
        R = np.array(op.rot, dtype=float) / gemmi.Op.DEN
        t = np.array(op.tran, dtype=float) / gemmi.Op.DEN
        for s in itertools.product(shifts, repeat=3):
            # X' = O (R F X + t + s)
            M = O @ R @ F
            v = O @ (t + np.array(s, dtype=float))
            yield k, s, M, v


def crystal_trimer_copies(st, tnf_chain_names, seed_chain, min_contacts=100, cutoff=4.5, model_index=0):
    """Find (space-group op, lattice shift) pairs T1,T2 such that {seed, T1(seed), T2(seed)} is a TNF trimer
    (all three protomer pairs in contact with >= min_contacts heavy-atom pairs <= cutoff).  Returns
    (copies, report) where copies = [identity, T1, T2] usable by build_complex (applied to ALL ASU chains)."""
    model = st[model_index]
    seed = None
    for ch in model:
        if ch.name == seed_chain:
            seed = ch
    pts = []
    for res in seed.get_polymer():
        a = res.find_atom("CA", "*")
        for at in res:
            if not at.is_hydrogen():
                pts.append([at.pos.x, at.pos.y, at.pos.z])
    P = np.array(pts)
    cen = P.mean(axis=0)
    tree0 = cKDTree(P)
    cands = []
    ident = None
    for k, s, M, v in _cart_ops(st):
        Q = P @ M.T + v
        if np.linalg.norm(Q.mean(axis=0) - cen) > 60:
            continue
        # identity?
        if np.allclose(M, np.eye(3), atol=1e-6) and np.allclose(v, 0, atol=1e-6):
            ident = (k, s)
            continue
        tq = cKDTree(Q)
        n = tree0.count_neighbors(tq, cutoff)
        if n >= min_contacts:
            cands.append((k, s, M, v, Q, int(n)))
    best = None
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            ti = cKDTree(cands[i][4]); tj = cKDTree(cands[j][4])
            n12 = ti.count_neighbors(tj, cutoff)
            if n12 >= min_contacts:
                score = cands[i][5] + cands[j][5] + n12
                if best is None or score > best[0]:
                    best = (score, i, j, int(n12))
    if best is None:
        return None, dict(n_candidates=len(cands), found=False)
    _, i, j, n12 = best
    copies = [identity_copy("1")]
    for nm, c in (("sym2", cands[i]), ("sym3", cands[j])):
        copies.append(dict(op=nm, transform=make_transform(c[2], c[3]), subchains=None, chains=None))
    rep = dict(found=True, n_candidates=len(cands), contacts_seed_T1=cands[i][5], contacts_seed_T2=cands[j][5], contacts_T1_T2=n12,
               ops=[dict(op_index=c[0], shift=list(c[1])) for c in (cands[i], cands[j])])
    return copies, rep


# ----------------------------------------------------------------------------------------------------------------------
# superposition onto the 1TNF trimer
# ----------------------------------------------------------------------------------------------------------------------
REF_1TNF_PDB = f"{TARGETS}/raw/1TNF.pdb"      # produced by the 'structures' agent (READ-ONLY here)
CORE_RANGE = (12, 155)                         # mature positions used for Cα superposition


def kabsch(P, Q):
    """R, t with Q ~ P @ R.T + t (least-squares)."""
    Pc = P.mean(axis=0); Qc = Q.mean(axis=0)
    H = (P - Pc).T @ (Q - Qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = Qc - Pc @ R.T
    return R, t


def superpose_pruned(P, Q, cycles=5, cutoff=2.0):
    """Iterative Cα superposition (PyMOL-'align'-like): re-fit after discarding pairs farther than `cutoff` A."""
    keep = np.ones(len(P), dtype=bool)
    for _ in range(cycles):
        R, t = kabsch(P[keep], Q[keep])
        d = np.linalg.norm(P @ R.T + t - Q, axis=1)
        newkeep = d <= cutoff
        if newkeep.sum() < 10 or (newkeep == keep).all():
            break
        keep = newkeep
    R, t = kabsch(P[keep], Q[keep])
    d = np.linalg.norm(P[keep] @ R.T + t - Q[keep], axis=1)
    return R, t, float(np.sqrt((d ** 2).mean())), int(keep.sum())


def load_1tnf_reference():
    """Cα coordinates by mature position for chains A,B,C of the 1TNF reference trimer (mature numbering == auth numbering for 1TNF)."""
    st = gemmi.read_structure(REF_1TNF_PDB)
    ref = {}
    for ch in st[0]:
        d = {}
        for res in ch:
            if res.name == "HOH":
                continue
            ca = res.find_atom("CA", "*")
            if ca is not None and CORE_RANGE[0] <= res.seqid.num <= CORE_RANGE[1]:
                d[res.seqid.num] = np.array([ca.pos.x, ca.pos.y, ca.pos.z])
        ref[ch.name] = d
    return ref


def protomer_ca(cx, uid, rm_index):
    """Cα by human-mature position for protomer `uid` of a built complex."""
    out = {}
    chain = cx.units[uid]["auth"]
    sel = np.where((cx.uid == uid) & (cx.atom == "CA"))[0]
    for i in sel:
        r = rm_index.get((chain, int(cx.resnum[i]), str(cx.icode[i])))
        if r is None or r["human_mature"] is None:
            continue
        m = r["human_mature"]
        if CORE_RANGE[0] <= m <= CORE_RANGE[1]:
            out[m] = cx.xyz[i]
    return out


def fit_mapping(cx, rm_index, assign, ref):
    """assign: list of (complex protomer uid, 1TNF chain).  Returns (R, t, rmsd, n_pairs)."""
    P = []; Q = []
    for uid, rch in assign:
        ca = protomer_ca(cx, uid, rm_index)
        for m, x in ca.items():
            if m in ref[rch]:
                P.append(x); Q.append(ref[rch][m])
    P = np.array(P); Q = np.array(Q)
    if len(P) < 15:
        return None
    return superpose_pruned(P, Q)


def group_orientation(cx, rm_index, group, ref):
    """Cyclic order of the protomers of one trimer/dimer consistent with the 1TNF chain order A->B->C.
    Returns dict(next={uid: uid|None}, perm=..., rmsd_good, rmsd_bad, all=[...])."""
    n = len(group)
    chains = ["A", "B", "C"]
    res = []
    if n == 3:
        perms = list(itertools.permutations(range(3)))
    elif n == 2:
        perms = list(itertools.permutations(range(2)))
    else:
        return dict(next={group[0]: None}, perm=(0,), rmsd_good=None, rmsd_bad=None, all=[])
    for p in perms:
        assign = [(group[p[k]], chains[k]) for k in range(len(p))]
        f = fit_mapping(cx, rm_index, assign, ref)
        res.append((p, f[2] if f else 99.0))
    # parity classes (for n==3); for n==2 the two perms are the two classes
    def parity(p):
        inv = sum(1 for i in range(len(p)) for j in range(i + 1, len(p)) if p[i] > p[j])
        return inv % 2
    cls = collections.defaultdict(list)
    for p, r in res:
        cls[parity(p)].append((r, p))
    good_par = min(cls, key=lambda k: np.mean([x[0] for x in cls[k]]))
    bad_par = 1 - good_par
    best_r, best_p = min(cls[good_par])
    nxt = {}
    for k in range(n):
        nxt[group[best_p[k]]] = group[best_p[k + 1]] if k + 1 < n else (group[best_p[0]] if n == 3 else None)
    return dict(next=nxt, perm=best_p, rmsd_good=float(np.mean([x[0] for x in cls[good_par]])),
                rmsd_bad=float(np.mean([x[0] for x in cls[bad_par]])) if cls.get(bad_par) else None,
                best=float(best_r), all=[(tuple(p), round(r, 2)) for p, r in res])

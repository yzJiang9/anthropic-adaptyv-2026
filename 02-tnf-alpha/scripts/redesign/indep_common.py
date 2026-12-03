#!/usr/bin/env python
"""D2 shared helpers for the independent-backbone redesign round (rd4_ind).

Self-contained on purpose: scripts/redesign/rd_common.py implements a separate analysis, so nothing is imported from it.

Contents
  * locked_register()  - append rows to tables/designs_registry.tsv under an exclusive fcntl.flock on
                         tables/.designs_registry.lock, doing the WHOLE read-modify-write inside the lock
                         (coordinator instruction 2026-10-10T01:48Z; several agents append in parallel).
  * structure readers, one-letter code maps
  * per-residue side-chain SASA / relative SASA (biotite Shrake-Rupley, Tien et al. 2013 Max-ASA reference)
  * heavy-atom contact counting between the binder chain and the target chains
"""
import csv
import fcntl
import hashlib
import os
import shutil
import subprocess
from datetime import datetime, timezone

import numpy as np

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
REGISTRY = f"{PROJ}/tables/designs_registry.tsv"
LOCKFILE = f"{PROJ}/tables/.designs_registry.lock"
USALIGN = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/USalign"

FIELDS = ["design_id", "seq_sha256", "sequence", "length", "generator", "generator_version", "run_tag",
          "generator_native_id", "spec_name", "epitope_id", "groove", "crop", "ss_condition",
          "target_species_generation", "target_file", "target_sha256", "parent_id", "backbone_sha256",
          "family_id", "seed_or_batch", "design_cif", "refold_cif", "registered_utc", "notes"]
AA20 = set("ACDEFGHIKLMNPQRSTVWY")

THREE2ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
             "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
             "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
ONE2THREE = {v: k for k, v in THREE2ONE.items()}

# Tien et al. 2013 (PLoS ONE 8:e80635) theoretical max ASA of the WHOLE residue in a Gly-X-Gly tripeptide.
MAXASA = {"A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0, "E": 223.0, "Q": 225.0, "G": 104.0,
          "H": 224.0, "I": 197.0, "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0, "S": 155.0,
          "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0}
BACKBONE = {"N", "CA", "C", "O", "OXT"}
TARGET_CATION_ATOMS = {"ARG": ("NE", "NH1", "NH2"), "LYS": ("NZ",)}
TARGET_ACID_ATOMS = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def seq_sha(seq):
    return hashlib.sha256(seq.encode()).hexdigest()


def make_id(seq):
    return "tnf_" + seq_sha(seq)[:12]


# --------------------------------------------------------------------------- registry (locked)
def locked_register(new_rows, agent="d2", backup=True):
    """Append rows to the registry under an exclusive lock. Returns (ids, n_new, backup_path).

    new_rows: list of dicts with at least 'sequence' plus provenance fields. Rows whose design_id already
    exists are SKIPPED (never rewritten) - existing rows stay byte-identical.
    """
    for r in new_rows:
        s = str(r["sequence"]).strip()
        if not s or set(s) - AA20:
            raise ValueError(f"illegal sequence {s[:40]!r}")
    os.makedirs(os.path.dirname(LOCKFILE), exist_ok=True)
    fd = os.open(LOCKFILE, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with open(REGISTRY, newline="") as fh:
            rd = csv.DictReader(fh, delimiter="\t")
            header = rd.fieldnames
            existing = list(rd)
        if header != FIELDS:
            raise RuntimeError(f"registry header changed: {header}")
        have = {r["design_id"] for r in existing}
        bpath = ""
        if backup:
            bpath = f"{PROJ}/tables/designs_registry.pre_rd4_{agent}_{utc().replace(':', '')}.tsv"
            shutil.copy2(REGISTRY, bpath)
        ids, add = [], []
        for r in new_rows:
            seq = str(r["sequence"]).strip()
            did = make_id(seq)
            ids.append(did)
            if did in have or did in {a["design_id"] for a in add}:
                continue
            row = {f: "" for f in FIELDS}
            row.update({k: ("" if v is None else str(v)) for k, v in r.items() if k in FIELDS})
            row.update(design_id=did, seq_sha256=seq_sha(seq), sequence=seq, length=str(len(seq)))
            row.setdefault("registered_utc", utc())
            if not row["registered_utc"]:
                row["registered_utc"] = utc()
            add.append(row)
        if add:
            tmp = f"{PROJ}/tables/.designs_registry.{agent}.{os.getpid()}.tmp"
            with open(tmp, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore")
                w.writeheader()
                for r in existing + add:
                    w.writerow({f: r.get(f, "") for f in FIELDS})
            os.replace(tmp, REGISTRY)
        return ids, len(add), bpath
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# --------------------------------------------------------------------------- structures
def read_model(path):
    import gemmi
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    return st[0]


def chain_seq(model, chain):
    out = []
    for r in model[chain]:
        o = THREE2ONE.get(r.name)
        if o:
            out.append((int(r.seqid.num), o))
    return out


def write_chain_pdb(src_cif, chain, out_pdb):
    """binder-only PDB (for USalign / ESMFold comparisons); returns number of residues written"""
    import gemmi
    st = gemmi.read_structure(src_cif)
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_ligands_and_waters()
    keep = gemmi.Structure()
    keep.add_model(gemmi.Model("1"))
    ch = gemmi.Chain("A")
    n = 0
    for r in st[0][chain]:
        if r.name in THREE2ONE:
            ch.add_residue(r)
            n += 1
    keep[0].add_chain(ch)
    keep.setup_entities()
    os.makedirs(os.path.dirname(out_pdb), exist_ok=True)
    keep.write_pdb(out_pdb)
    return n


def ca_coords(model, chain):
    out = {}
    for r in model[chain]:
        a = r.find_atom("CA", "*")
        if a is not None and r.name in THREE2ONE:
            out[int(r.seqid.num)] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def kabsch_rmsd(P, Q):
    """RMSD after optimal superposition (P,Q: (n,3))"""
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    V, S, Wt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])
    R = V @ D @ Wt
    return float(np.sqrt(((Pc @ R - Qc) ** 2).sum() / len(P)))


# --------------------------------------------------------------------------- SASA
def _biotite_array(model, chains):
    """biotite AtomArray from selected gemmi chains (heavy atoms only)"""
    import biotite.structure as struc
    recs = []
    for ci, chn in enumerate(chains):
        for r in model[chn]:
            if r.name not in THREE2ONE:
                continue
            for a in r:
                if a.element.name == "H":
                    continue
                recs.append((chn, int(r.seqid.num), r.name, a.name, a.element.name.upper(),
                             a.pos.x, a.pos.y, a.pos.z))
    arr = struc.AtomArray(len(recs))
    arr.chain_id = np.array([r[0] for r in recs])
    arr.res_id = np.array([r[1] for r in recs])
    arr.res_name = np.array([r[2] for r in recs])
    arr.atom_name = np.array([r[3] for r in recs])
    arr.element = np.array([r[4] for r in recs])
    arr.coord = np.array([[r[5], r[6], r[7]] for r in recs], dtype=np.float32)
    arr.hetero = np.zeros(len(recs), dtype=bool)
    return arr


def residue_sasa(model, chains, probe=1.4, n_points=500):
    """{(chain,resnum): dict(total, sidechain, resname1)} atom-wise Shrake-Rupley over the given chains together"""
    import biotite.structure as struc
    arr = _biotite_array(model, chains)
    s = struc.sasa(arr, probe_radius=probe, point_number=n_points, vdw_radii="Single")
    s = np.nan_to_num(s, nan=0.0)
    out = {}
    for i in range(len(arr)):
        k = (str(arr.chain_id[i]), int(arr.res_id[i]))
        o = out.setdefault(k, dict(total=0.0, sidechain=0.0, resname1=THREE2ONE.get(str(arr.res_name[i]), "X")))
        o["total"] += float(s[i])
        if str(arr.atom_name[i]) not in BACKBONE:
            o["sidechain"] += float(s[i])
    for k, o in out.items():
        mx = MAXASA.get(o["resname1"], 200.0)
        o["rsasa_total"] = o["total"] / mx
        o["rsasa_sidechain"] = o["sidechain"] / mx
    return out


# --------------------------------------------------------------------------- contacts
def binder_target_contacts(model, binder="Z", targets=("A", "B", "C"), cut=4.5):
    """per binder residue: contact pair count, min distance, partner list (heavy atoms only, side chain + backbone)"""
    tatoms = []
    for chn in targets:
        if chn not in [c.name for c in model]:
            continue
        for r in model[chn]:
            if r.name not in THREE2ONE:
                continue
            for a in r:
                if a.element.name == "H":
                    continue
                tatoms.append((chn, int(r.seqid.num), r.name, a.name,
                               np.array([a.pos.x, a.pos.y, a.pos.z])))
    T = np.array([t[4] for t in tatoms]) if tatoms else np.zeros((0, 3))
    res = {}
    for r in model[binder]:
        if r.name not in THREE2ONE:
            continue
        i = int(r.seqid.num)
        pts, names = [], []
        for a in r:
            if a.element.name == "H":
                continue
            pts.append([a.pos.x, a.pos.y, a.pos.z])
            names.append(a.name)
        if not pts:
            continue
        P = np.array(pts)
        D = np.linalg.norm(P[:, None, :] - T[None, :, :], axis=2) if len(T) else np.zeros((len(P), 0))
        sc = np.array([n not in BACKBONE for n in names])
        rec = dict(resnum=i, resname1=THREE2ONE[r.name],
                   n_pairs=int((D <= cut).sum()) if D.size else 0,
                   n_pairs_sidechain=int((D[sc] <= cut).sum()) if D.size and sc.any() else 0,
                   min_dist=float(D.min()) if D.size else float("nan"),
                   min_dist_sidechain=float(D[sc].min()) if D.size and sc.any() else float("nan"),
                   partners=[])
        if D.size:
            hit = np.where(D.min(0) <= cut)[0]
            seen = {}
            for j in hit:
                chn, num, rn, an, _ = tatoms[j]
                d = float(D[:, j].min())
                k = (chn, num, rn)
                if k not in seen or d < seen[k]:
                    seen[k] = d
            rec["partners"] = sorted(((f"{c}:{rn}{n}", round(d, 2)) for (c, n, rn), d in seen.items()),
                                     key=lambda x: x[1])
        res[i] = rec
    return res


def nearby_target_groups(model, binder="Z", targets=("A", "B", "C"), radius=7.0):
    """per binder residue: nearest target cationic N atoms and carboxylate O atoms within `radius` of the SIDE CHAIN"""
    groups = {"cation": [], "acid": []}
    for chn in targets:
        if chn not in [c.name for c in model]:
            continue
        for r in model[chn]:
            if r.name in TARGET_CATION_ATOMS:
                for a in r:
                    if a.name in TARGET_CATION_ATOMS[r.name]:
                        groups["cation"].append((chn, int(r.seqid.num), r.name, a.name,
                                                 np.array([a.pos.x, a.pos.y, a.pos.z])))
            if r.name in TARGET_ACID_ATOMS:
                for a in r:
                    if a.name in TARGET_ACID_ATOMS[r.name]:
                        groups["acid"].append((chn, int(r.seqid.num), r.name, a.name,
                                               np.array([a.pos.x, a.pos.y, a.pos.z])))
    out = {}
    for r in model[binder]:
        if r.name not in THREE2ONE:
            continue
        i = int(r.seqid.num)
        sc = [np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r
              if a.name not in BACKBONE and a.element.name != "H"]
        if not sc:
            sc = [np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r if a.name == "CA"]
        P = np.array(sc)
        rec = {}
        for kind in ("cation", "acid"):
            hits = []
            for (chn, num, rn, an, q) in groups[kind]:
                d = float(np.linalg.norm(P - q[None, :], axis=1).min())
                if d <= radius:
                    hits.append((round(d, 2), chn, num, rn, an))
            hits.sort()
            rec[kind] = hits
            rec[f"min_{kind}_dist"] = hits[0][0] if hits else float("nan")
        out[i] = rec
    return out


# --------------------------------------------------------------------------- US-align
def tm_score(pdb1, pdb2):
    """US-align TM-scores normalised by each structure + seq identity; returns dict or {} on failure"""
    try:
        p = subprocess.run([USALIGN, pdb1, pdb2, "-outfmt", "2"], capture_output=True, text=True, timeout=600)
    except Exception as e:
        return dict(error=str(e)[:120])
    lines = [l for l in p.stdout.splitlines() if l.strip() and not l.startswith("#")]
    if not lines:
        return dict(error=(p.stderr or p.stdout)[:120])
    f = lines[0].split("\t")
    try:
        return dict(tm1=float(f[2]), tm2=float(f[3]), rmsd=float(f[4]), seq_id_ali=float(f[7]),
                    tm_max=max(float(f[2]), float(f[3])), tm_min=min(float(f[2]), float(f[3])))
    except Exception:
        return dict(error="parse:" + lines[0][:100])


def seq_identity(a, b):
    """global identity from a simple Needleman-Wunsch (BLOSUM-free, match=1/mismatch=-1/gap=-2); % of the shorter"""
    n, m = len(a), len(b)
    sc = np.zeros((n + 1, m + 1))
    sc[0, :] = -2 * np.arange(m + 1)
    sc[:, 0] = -2 * np.arange(n + 1)
    DIAG, UP, LEFT = 1, 2, 3                       # ptr codes; UP consumes a, LEFT consumes b
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    ptr[0, 1:] = LEFT
    ptr[1:, 0] = UP
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            d = sc[i - 1, j - 1] + (1 if ai == b[j - 1] else -1)
            u = sc[i - 1, j] - 2
            l = sc[i, j - 1] - 2
            k = int(np.argmax([d, u, l]))
            sc[i, j] = (d, u, l)[k]
            ptr[i, j] = (DIAG, UP, LEFT)[k]
    i, j, ident, alen = n, m, 0, 0
    while i > 0 or j > 0:
        k = ptr[i, j]
        if k == UP:
            i -= 1
        elif k == LEFT:
            j -= 1
        else:
            ident += int(a[i - 1] == b[j - 1])
            alen += 1
            i -= 1
            j -= 1
    return dict(identities=ident, aligned=alen, pct_of_shorter=round(100.0 * ident / min(n, m), 2))


def atomic_write_tsv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)
    return path

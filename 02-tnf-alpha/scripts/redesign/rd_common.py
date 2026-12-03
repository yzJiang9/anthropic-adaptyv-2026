#!/usr/bin/env python
"""Shared helpers for the redesign_v4 round (d36 family).

Nothing here writes into a table owned by another agent. All paths are absolute under PROJ.
Numbering conventions (always stated in the output columns):
  design numbering = 1-based position along the binder chain (chain Z in every complex CIF of this project)
  target numbering = mature TNF numbering as stored in seqid.num (human V1 = UniProt 77)
Run with $TNF_PY (gemmi, numpy, pandas, biotite).
"""
import csv
import fcntl
import hashlib
import os
import shutil
from datetime import datetime, timezone

import gemmi
import numpy as np

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
REGISTRY = os.path.join(PROJ, "tables", "designs_registry.tsv")
REG_LOCK = os.path.join(PROJ, "tables", ".designs_registry.lock")

# registry schema, copied from scripts/pilot/registry.py (that module is NOT ours to modify)
FIELDS = ["design_id", "seq_sha256", "sequence", "length", "generator", "generator_version", "run_tag", "generator_native_id",
          "spec_name", "epitope_id", "groove", "crop", "ss_condition", "target_species_generation", "target_file", "target_sha256",
          "parent_id", "backbone_sha256", "family_id", "seed_or_batch", "design_cif", "refold_cif", "registered_utc", "notes"]
AA = set("ACDEFGHIKLMNPQRSTVWY")

THREE2ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L",
                 LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V",
                 HIP="H", HID="H", HIE="H", HSD="H", HSE="H", HSP="H")
ONE2THREE = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS",
             "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
             "Y": "TYR", "V": "VAL"}
BACKBONE = ("N", "CA", "C", "O", "OXT")
CATION_ATOMS = {"ARG": ("NE", "NH1", "NH2"), "LYS": ("NZ",)}
ACID_ATOMS = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
HIS_RING = ("CG", "ND1", "CD2", "CE1", "NE2")
# Tien et al. 2013 theoretical maximum side-chain+backbone SASA of a free residue (Gly-X-Gly), A^2
MAXASA = dict(ALA=129, ARG=274, ASN=195, ASP=193, CYS=167, GLN=225, GLU=223, GLY=104, HIS=224, ILE=197, LEU=201,
              LYS=236, MET=224, PHE=240, PRO=159, SER=155, THR=172, TRP=285, TYR=263, VAL=174)
BINDER_CHAIN = "Z"
TARGET_CHAINS = ("A", "B", "C")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def seq_sha(seq):
    return hashlib.sha256(seq.encode()).hexdigest()


def make_id(seq):
    return "tnf_" + seq_sha(seq)[:12]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_tsv(path, rows, columns):
    """Atomic write with a process-unique temp file (the shared *.tmp of registry.py races under parallel agents)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            def _v(c):
                x = r.get(c)
                if x is None:
                    return ""
                # pandas turns empty TSV fields into NaN; writing them back as the literal string "nan"
                # corrupted tables/redesign_candidates_d36.tsv on 2026-10-10 (21 rows). Treat NaN as empty.
                if isinstance(x, float) and x != x:
                    return ""
                return x
            w.writerow({c: _v(c) for c in columns})
    os.replace(tmp, path)
    return path


def register_rows_locked(new_rows, agent="d1"):
    """Append rows to tables/designs_registry.tsv under an exclusive flock, byte-preserving for existing rows.

    Protocol (coordinator note 2026-10-10 01:48Z): flock for the WHOLE read-modify-write, re-read inside the lock,
    skip ids already present, backup inside the lock, write temp in tables/ then os.replace.
    Returns (ids_in_input_order, n_appended, backup_path).
    """
    prepared = []
    for r in new_rows:
        seq = str(r["sequence"]).strip()
        if not seq or set(seq) - AA:
            raise ValueError(f"illegal sequence: {seq[:40]}")
        row = dict(r)
        row.update(design_id=make_id(seq), seq_sha256=seq_sha(seq), sequence=seq, length=len(seq))
        row.setdefault("registered_utc", utc_now())
        prepared.append(row)

    os.makedirs(os.path.dirname(REG_LOCK), exist_ok=True)
    with open(REG_LOCK, "a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            with open(REGISTRY, newline="") as fh:
                raw = fh.read()
            lines = raw.splitlines()
            header = lines[0].split("\t")
            if header != FIELDS:
                raise RuntimeError(f"registry header changed, refusing to append: {header}")
            present = {ln.split("\t", 1)[0] for ln in lines[1:] if ln}
            backup = os.path.join(PROJ, "tables", f"designs_registry.pre_rd4_{agent}_{utc_now().replace(':', '')}.tsv")
            shutil.copyfile(REGISTRY, backup)
            seen, uniq = set(), []
            for r in prepared:
                did = r["design_id"]
                if did in present or did in seen:
                    continue
                seen.add(did)
                uniq.append(r)
            if uniq:
                tmp = os.path.join(PROJ, "tables", f".designs_registry.append.{os.getpid()}.tsv")
                with open(tmp, "w", newline="") as fh:
                    fh.write(raw if raw.endswith("\n") else raw + "\n")
                    w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore",
                                       lineterminator="\n")
                    for r in uniq:
                        w.writerow({f: ("" if r.get(f) is None else str(r.get(f))) for f in FIELDS})
                os.replace(tmp, REGISTRY)
            return [r["design_id"] for r in prepared], len(uniq), backup
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------- structures

def load_complex(path):
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    return st[0]


def atoms_of(model, chains=None, heavy_only=True):
    """-> list of dicts: chain, resnum, resname, aa1, atom, pos(np.array)"""
    out = []
    for ch in model:
        if chains is not None and ch.name not in chains:
            continue
        for r in ch:
            rn = r.name.upper()
            for a in r:
                if heavy_only and a.element == gemmi.Element("H"):
                    continue
                out.append(dict(chain=ch.name, resnum=int(r.seqid.num), resname=rn, aa1=THREE2ONE.get(rn, "X"),
                                atom=a.name, pos=np.array([a.pos.x, a.pos.y, a.pos.z])))
    return out


def coords(atom_list):
    return np.asarray([a["pos"] for a in atom_list], dtype=float)


def sasa_per_residue(model, chains):
    """Shrake-Rupley SASA per residue (A^2) over the given chains only, via biotite. -> {(chain,resnum): area}"""
    import biotite.structure as struc

    rec = []
    for ch in model:
        if ch.name not in chains:
            continue
        for r in ch:
            rn = r.name.upper()
            for a in r:
                if a.element == gemmi.Element("H"):
                    continue
                rec.append((ch.name, int(r.seqid.num), rn, a.name, a.element.name.upper(),
                            a.pos.x, a.pos.y, a.pos.z))
    arr = struc.AtomArray(len(rec))
    arr.chain_id = np.array([r[0] for r in rec])
    arr.res_id = np.array([r[1] for r in rec])
    arr.res_name = np.array([r[2] for r in rec])
    arr.atom_name = np.array([r[3] for r in rec])
    arr.element = np.array([r[4] for r in rec])
    arr.coord = np.array([[r[5], r[6], r[7]] for r in rec], dtype=np.float32)
    a_sasa = struc.sasa(arr, vdw_radii="Single", point_number=300)
    out, sc = {}, {}
    for i in range(arr.array_length()):
        k = (str(arr.chain_id[i]), int(arr.res_id[i]))
        v = 0.0 if np.isnan(a_sasa[i]) else float(a_sasa[i])
        out[k] = out.get(k, 0.0) + v
        if str(arr.atom_name[i]) not in BACKBONE:
            sc[k] = sc.get(k, 0.0) + v
    return out, sc

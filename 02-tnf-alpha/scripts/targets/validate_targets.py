#!/usr/bin/env python
"""validate_targets.py - independent validation of everything TASK S produced (targets/**).

DESIGN: the checks deliberately do NOT import the pipeline code (common.py, s0x scripts) and do not trust the pipeline's tables:
  * official sequences are re-typed here and compared with the FASTA files, UniProt JSON slices and the page snapshot;
  * the human-mouse alignment is recomputed by an own pure-python Gotoh DP (only the BLOSUM62 matrix is taken from Biopython) and the
    alignment stored in the files must reach the DP-optimal score (so a shifted/edited alignment is caught);
  * residue_mapping.tsv is checked row by row against the ORIGINAL RCSB mmCIF atom_site records (parsed with gemmi.cif tables, not the
    structure API used by the pipeline), against UniProt, against the alignment and against the prepared files;
  * prepared PDB files are parsed with plain fixed-column text parsing, prepared CIF files with gemmi.cif tables;
  * per-residue SASA is cross-checked with an independent implementation (Biopython Bio.PDB.SASA.ShrakeRupley, different radii).
Every section runs inside its own try/except: malformed inputs produce named FAIL lines, never an uncaught crash.

usage:  validate_targets.py [--mapping PATH] [--prepared DIR] [--quiet]   run all checks (exit code 0 = all passed)
        validate_targets.py --selftest                                    seed deliberate errors into COPIES of the mapping / prepared files
                                                                          and confirm that every one of them is reported as a FAIL
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

PROJ = Path(os.environ.get("TNF", Path(__file__).resolve().parents[2]))
T = PROJ / "targets"

# ---- official sequences (typed again here on purpose; source: shared preamble / competition page snapshot 2026-10-06T02:14Z)
OFF = {
    "human": "VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL",
    "mouse": "LRSSSQNSSDKPVAHVVANHQVEEQLEWLSQRANALLANGMDLKDNQLVVPADGLYLVYSQVLFKGQGCPDYVLLTHTVSRFAISYQEKVNLLSAVKSPCPKDTPEGAELKPWYEPIYLGGVFQLEKGDQLSAEVNLPKYLDFAESGQVYFGVIAL",
}
INFO = {"human": dict(pdb="1TNF", acc="P01375", n=157, ustart=77, uend=233), "mouse": dict(pdb="2TNF", acc="P06804", n=156, ustart=80, uend=235)}
CH = "ABC"
T2O = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P",
           SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
KNOWN_DIFF = {"human": {143: ("L", "D")}}   # 1TNF coordinates/SEQRES: Leu143; official/UniProt: Asp143 (documented in the dossier)
MODELS = {"human_trimer": ("human", "design"), "human_trimer_1TNF_asdeposited": ("human", "asdeposited"), "mouse_trimer": ("mouse", "design")}

RESULTS = []   # (status, name, detail)


def check(name, cond, detail=""):
    RESULTS.append(("PASS" if cond else "FAIL", name, detail))
    return bool(cond)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def read_tsv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def tri(v):
    return {"true": True, "false": False, "": None}[v]


# ----------------------------------------------------------------------------------------------------------------------
# independent readers
# ----------------------------------------------------------------------------------------------------------------------
def read_cif_atoms(path):
    blk = gemmi.cif.read(str(path)).sole_block()
    tags = ["group_PDB", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z",
            "occupancy", "B_iso_or_equiv", "auth_seq_id", "auth_asym_id"]
    t = blk.find("_atom_site.", tags)
    out = []
    for r in t:
        out.append(dict(group=r[0], atom=r[1], alt=r[2], comp=r[3], asym=r[4], label_seq=(int(r[5]) if r[5] not in ("?", ".") else None),
                        icode=("" if r[6] in ("?", ".") else r[6]), xyz=(float(r[7]), float(r[8]), float(r[9])), occ=float(r[10]), b=float(r[11]),
                        auth_seq=int(r[12]), auth_asym=r[13]))
    return out, blk


def cif_entity_seq(blk):
    t = blk.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"])
    seqs = defaultdict(list)
    for r in t:
        seqs[r[0]].append((int(r[1]), r[2]))
    return {k: [m for _, m in sorted(v)] for k, v in seqs.items()}


def read_pdb_atoms(path):
    atoms, seqres = [], defaultdict(list)
    lines = open(path).read().splitlines()
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")):
            atoms.append(dict(group=line[:6].strip(), atom=line[12:16].strip(), alt=line[16].strip(), comp=line[17:20].strip(), chain=line[21],
                              resseq=int(line[22:26]), icode=line[26].strip(), xyz=(float(line[30:38]), float(line[38:46]), float(line[46:54])),
                              occ=float(line[54:60]), b=float(line[60:66])))
        elif line.startswith("SEQRES"):
            seqres[line[11]] += line[19:].split()
    return atoms, dict(seqres), lines


# ----------------------------------------------------------------------------------------------------------------------
# independent alignment (Gotoh) -- only the BLOSUM62 matrix comes from Biopython
# ----------------------------------------------------------------------------------------------------------------------
def gotoh_score(a, bq, B62, go=-10.0, ge=-0.5):
    n, m = len(a), len(bq)
    NEG = -1e18
    M = [[NEG] * (m + 1) for _ in range(n + 1)]
    X = [[NEG] * (m + 1) for _ in range(n + 1)]
    Y = [[NEG] * (m + 1) for _ in range(n + 1)]
    M[0][0] = 0.0
    for i in range(1, n + 1):
        X[i][0] = go + (i - 1) * ge
    for j in range(1, m + 1):
        Y[0][j] = go + (j - 1) * ge
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            M[i][j] = max(M[i - 1][j - 1], X[i - 1][j - 1], Y[i - 1][j - 1]) + B62[a[i - 1]][bq[j - 1]]
            X[i][j] = max(M[i - 1][j] + go, X[i - 1][j] + ge, Y[i - 1][j] + go)
            Y[i][j] = max(M[i][j - 1] + go, Y[i][j - 1] + ge, X[i][j - 1] + go)
    return max(M[n][m], X[n][m], Y[n][m])


def score_gapped(ha, ma, B62, go=-10.0, ge=-0.5):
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


def read_fasta_aln(p):
    recs, name = {}, None
    for line in open(p):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:]
            recs[name] = ""
        elif name:
            recs[name] += line
    return recs


# ======================================================================================================================
# sections (each one isolated by try/except in run_checks)
# ======================================================================================================================
def sec_A(ctx):
    for d in (T / "raw", T / "raw" / "donors"):
        cs = d / "CHECKSUMS.sha256"
        if cs.exists():
            bad = []
            for line in open(cs):
                h, fn = line.split()
                if not (d / fn).exists() or sha256(d / fn) != h:
                    bad.append(fn)
            check(f"A1 sha256 of all files listed in {cs.relative_to(PROJ)} match", not bad, f"mismatch: {bad}")
        else:
            check(f"A1 {cs.relative_to(PROJ)} exists", False)
    check("A2 raw files present (original PDB + mmCIF + assembly files of 1TNF and 2TNF)",
          all((T / "raw" / f).exists() for pid in ("1TNF", "2TNF") for f in (f"{pid}.pdb", f"{pid}.cif", f"{pid}.pdb1", f"{pid}-assembly1.cif")))
    uni = {}
    for sp, inf in INFO.items():
        j = json.load(open(T / "meta" / f"uniprot_{inf['acc']}.json"))
        uni[sp] = j["sequence"]["value"]
        check(f"A3 {sp}: official sequence == UniProt {inf['acc']} {inf['ustart']}-{inf['uend']}", uni[sp][inf["ustart"] - 1:inf["uend"]] == OFF[sp])
        check(f"A4 {sp}: length {inf['n']}", len(OFF[sp]) == inf["n"])
        check(f"A5 {sp}: official sequence occurs exactly once in the UniProt sequence at start {inf['ustart']}",
              uni[sp].count(OFF[sp]) == 1 and uni[sp].find(OFF[sp]) + 1 == inf["ustart"])
    ctx["uni"] = uni
    snap = PROJ / "rules" / "snapshots" / "20261006T022746Z" / "text" / "challenge_tnf-alpha.next_f_payload.txt"
    if snap.exists():
        txt = snap.read_text()
        check("A6 official sequences == sequences in the saved competition-page snapshot", OFF["human"] in txt and OFF["mouse"] in txt)


def sec_B(ctx):
    for sp in OFF:
        lines = [l.strip() for l in open(T / f"{sp}.fasta") if l.strip()]
        seq = "".join(l for l in lines if not l.startswith(">"))
        check(f"B1 targets/{sp}.fasta: single record, equals official sequence, length {INFO[sp]['n']}, no tag",
              sum(l.startswith(">") for l in lines) == 1 and seq == OFF[sp] and len(seq) == INFO[sp]["n"])
    note = T / "NOTE_mouse_His_tag.txt"
    check("B2 NOTE_mouse_His_tag.txt exists; no invented His-tag sequence (no run of >=6 consecutive H in the note or in mouse.fasta)",
          note.exists() and not re.search(r"H{6,}", note.read_text()) and not re.search(r"H{6,}", (T / "mouse.fasta").read_text()))


def sec_C(ctx):
    from Bio.Align import substitution_matrices
    B62 = substitution_matrices.load("BLOSUM62")
    ctx["B62"] = B62
    H, M = OFF["human"], OFF["mouse"]
    opt = gotoh_score(H, M, B62)
    recs = read_fasta_aln(T / "human_mouse_alignment.fasta")
    check("C1 aligned FASTA has exactly two records with accession + mature range in headers",
          len(recs) == 2 and any("P01375" in k and "mature:1-157" in k for k in recs) and any("P06804" in k and "mature:1-156" in k for k in recs))
    ha = [v for k, v in recs.items() if "P01375" in k][0]
    ma = [v for k, v in recs.items() if "P06804" in k][0]
    check("C2 aligned sequences without gaps == official sequences", ha.replace("-", "") == H and ma.replace("-", "") == M and len(ha) == len(ma))
    sc = score_gapped(ha, ma, B62)
    check("C3 stored alignment reaches the score of an independent Gotoh DP optimum (BLOSUM62, open -10, extend -0.5)", abs(sc - opt) < 1e-6, f"stored {sc} vs DP optimum {opt}")
    pairs = [(sum(c != "-" for c in ha[:i + 1]), sum(c != "-" for c in ma[:i + 1])) for i in range(len(ha)) if ha[i] != "-" and ma[i] != "-"]
    n_id = sum(H[h - 1] == M[m - 1] for h, m in pairs)
    gaps = [i for i, (x, y) in enumerate(zip(ha, ma)) if x == "-" or y == "-"]
    check("C4 page claim: 124 identical of 156 aligned residues (79 %)", len(pairs) == 156 and n_id == 124 and round(100 * n_id / len(pairs)) == 79, f"{n_id}/{len(pairs)}")
    check("C5 the single gap is in the mouse sequence opposite human T72 (157 - 156 = 1)",
          len(gaps) == 1 and ma[gaps[0]] == "-" and ha[gaps[0]] == "T" and sum(c != "-" for c in ha[:gaps[0] + 1]) == 72)
    ctx["pairs"] = pairs
    ctx["h2m"] = dict(pairs)
    ctx["m2h"] = {m: h for h, m in pairs}


def sec_D(ctx):
    rows = read_tsv(ctx["mapping_path"])
    ctx["rows"] = rows
    need = ["species", "chain_id", "uniprot_position", "mature_position", "pdb_residue_id", "residue", "aligned_partner_position", "conserved", "modeled_missing_residue",
            "auth_asym_id", "label_asym_id", "label_seq_id", "auth_seq_id", "ins_code", "model_input_index", "partner_residue", "conserved_class", "altloc_flag",
            "bfactor_mean", "rsasa_trimer", "rsasa_monomer"]
    check("D1 residue_mapping.tsv has all required + requested extra columns", all(c in rows[0] for c in need), str([c for c in need if c not in rows[0]]))
    check("D2 row counts: 3 x 157 human + 3 x 156 mouse = 939", Counter(r["species"] for r in rows) == {"human": 471, "mouse": 468}, str(Counter(r["species"] for r in rows)))
    keys = [(r["species"], r["chain_id"], r["mature_position"]) for r in rows]
    dups = [k for k, n in Counter(keys).items() if n > 1]
    check("D3 no duplicate (species, chain, mature_position)", not dups, str(dups[:3]))
    per = Counter((r["species"], r["chain_id"]) for r in rows)
    check("D4 exactly 3 chains (A,B,C) per species with 157 / 156 rows each", all(per.get((sp, c), 0) == INFO[sp]["n"] for sp in OFF for c in CH) and len(per) == 6, str(dict(per)))
    ok_pos = all(sorted(int(r["mature_position"]) for r in rows if r["species"] == sp and r["chain_id"] == c) == list(range(1, INFO[sp]["n"] + 1)) for sp in OFF for c in CH)
    check("D5 mature_position runs 1..N contiguously in every chain", ok_pos)
    bad_off, bad_res, bad_idx = [], [], []
    for r in rows:
        sp, k = r["species"], int(r["mature_position"])
        off = INFO[sp]["ustart"] - 1
        if int(r["uniprot_position"]) - k != off:
            bad_off.append((sp, r["chain_id"], k))
        up = int(r["uniprot_position"])
        if r["residue"] != OFF[sp][k - 1] or not (1 <= up <= len(ctx["uni"][sp])) or r["residue"] != ctx["uni"][sp][up - 1]:
            bad_res.append((sp, r["chain_id"], k, r["residue"]))
        if int(r["model_input_index"]) != k or int(r["label_seq_id"]) != k:
            bad_idx.append((sp, r["chain_id"], k))
    check("D6 uniprot_position - mature_position == offset derived from UniProt (76 human / 79 mouse) for every row", not bad_off, str(bad_off[:3]))
    check("D7 `residue` equals the official sequence and the UniProt sequence at uniprot_position for every row", not bad_res, str(bad_res[:3]))
    check("D8 model_input_index == label_seq_id == mature_position for every row", not bad_idx, str(bad_idx[:3]))


def sec_E(ctx):
    rows = ctx["rows"]
    raw = {}
    for sp, inf in INFO.items():
        atoms, blk = read_cif_atoms(T / "raw" / f"{inf['pdb']}.cif")
        res = {}
        for a in atoms:
            if a["group"] == "ATOM":
                res.setdefault((a["asym"], a["label_seq"]), dict(auth_seq=a["auth_seq"], icode=a["icode"], comp=a["comp"], auth_asym=a["auth_asym"]))
        raw[sp] = res
        unobs = blk.find("_pdbx_unobs_or_zero_occ_residues.", ["auth_asym_id", "label_seq_id", "label_comp_id"])
        raw[sp + "_unobs"] = {(r[0], int(r[1])): r[2] for r in unobs}
        ent = cif_entity_seq(blk)
        eseq = "".join(T2O[x] for x in list(ent.values())[0])
        diffs = [(i + 1, eseq[i], OFF[sp][i]) for i in range(len(OFF[sp])) if eseq[i] != OFF[sp][i]]
        check(f"E0 {sp}: raw {inf['pdb']} entity sequence differs from the official sequence only at the documented positions",
              diffs == [(k, v[0], v[1]) for k, v in KNOWN_DIFF.get(sp, {}).items()], str(diffs))
    ctx["raw"] = raw
    bad = defaultdict(list)
    for r in rows:
        sp, c, k = r["species"], r["chain_id"], int(r["mature_position"])
        miss = tri(r["modeled_missing_residue"])
        rr = raw[sp].get((c, k))
        if miss:
            if rr is not None:
                bad["missing_but_has_atoms"].append((sp, c, k))
            if r["pdb_residue_id"] != "":
                bad["missing_but_pdb_id"].append((sp, c, k))
            if (c, k) not in raw[sp + "_unobs"]:
                bad["missing_not_in_unobserved_list"].append((sp, c, k))
        else:
            if rr is None:
                bad["modelled_but_no_atoms"].append((sp, c, k))
                continue
            if f"{rr['auth_seq']}{rr['icode']}" != r["pdb_residue_id"] or str(rr["auth_seq"]) != r["auth_seq_id"] or rr["icode"] != r["ins_code"]:
                bad["pdb_id_mismatch"].append((sp, c, k, r["pdb_residue_id"], rr["auth_seq"]))
            if rr["auth_asym"] != r["auth_asym_id"]:
                bad["chain_mismatch"].append((sp, c, k))
            if T2O[rr["comp"]] != r["residue"] and not (sp in KNOWN_DIFF and k in KNOWN_DIFF[sp] and T2O[rr["comp"]] == KNOWN_DIFF[sp][k][0]):
                bad["residue_vs_raw"].append((sp, c, k, r["residue"], rr["comp"]))
            if rr["comp"] != r["pdb_resname"]:
                bad["pdb_resname"].append((sp, c, k))
            if (tri(r["resname_matches_official"]) is not None) and (tri(r["resname_matches_official"]) != (T2O[rr["comp"]] == OFF[sp][k - 1])):
                bad["resname_flag"].append((sp, c, k))
    for key in ("missing_but_has_atoms", "missing_but_pdb_id", "missing_not_in_unobserved_list", "modelled_but_no_atoms", "pdb_id_mismatch", "chain_mismatch", "residue_vs_raw",
                "pdb_resname", "resname_flag"):
        check(f"E1 mapping vs raw mmCIF: {key} == 0", not bad[key], str(bad[key][:3]))
    for sp in OFF:
        for c in CH:
            m1 = {r["pdb_residue_id"]: int(r["mature_position"]) for r in rows if r["species"] == sp and r["chain_id"] == c and r["pdb_residue_id"]}
            m2 = {f"{v['auth_seq']}{v['icode']}": k for (cc, k), v in raw[sp].items() if cc == c}
            check(f"E2 {sp} chain {c}: pdb_residue_id -> mature_position equals the raw file's auth_seq_id -> label_seq_id map ({len(m1)} residues)", m1 == m2)
    nm = {sp: sum(1 for r in rows if r["species"] == sp and tri(r["modeled_missing_residue"])) for sp in OFF}
    check("E3 unmodelled residue rows: human 3 x 5 = 15, mouse 3 x 8 = 24", nm == {"human": 15, "mouse": 24}, str(nm))


def sec_F(ctx):
    rows, B62, h2m, m2h = ctx["rows"], ctx["B62"], ctx["h2m"], ctx["m2h"]
    byk = {(r["species"], r["chain_id"], int(r["mature_position"])): r for r in rows}
    bad = defaultdict(list)
    for r in rows:
        sp, k = r["species"], int(r["mature_position"])
        part = (h2m.get(k) if sp == "human" else m2h.get(k))
        got = int(r["aligned_partner_position"]) if r["aligned_partner_position"] else None
        if got != part:
            bad["partner"].append((sp, r["chain_id"], k, got, part))
            continue
        other = "mouse" if sp == "human" else "human"
        pres = OFF[other][part - 1] if part else ""
        if r["partner_residue"] != pres:
            bad["partner_residue"].append((sp, r["chain_id"], k))
        exp_cons = bool(part and pres == OFF[sp][k - 1])
        if tri(r["conserved"]) != exp_cons:
            bad["conserved"].append((sp, r["chain_id"], k, r["conserved"], exp_cons))
        exp_cls = "gap" if not part else ("identical" if pres == OFF[sp][k - 1] else ("similar" if B62[OFF[sp][k - 1]][pres] > 0 else "different"))
        if r["conserved_class"] != exp_cls:
            bad["class"].append((sp, r["chain_id"], k, r["conserved_class"], exp_cls))
        if part:
            back = byk.get((other, r["chain_id"], part))
            if back is None or back["aligned_partner_position"] != str(k):
                bad["symmetry"].append((sp, r["chain_id"], k, part, None if back is None else back["aligned_partner_position"]))
    for key in ("partner", "partner_residue", "conserved", "class", "symmetry"):
        check(f"F1 mapping alignment columns: {key} consistent with the independent alignment (partner symmetry A->B implies B->A)", not bad[key], str(bad[key][:3]))
    check("F2 conserved == true for exactly 124 residues per human chain and 124 per mouse chain (identical aligned residues)",
          all(sum(1 for r in rows if r["species"] == sp and r["chain_id"] == c and tri(r["conserved"])) == 124 for sp in OFF for c in CH))


def sec_G(ctx):
    rows, prep = ctx["rows"], ctx["prep"]
    mdl_info = {}
    for name, (sp, variant) in MODELS.items():
        cif_atoms, blk = read_cif_atoms(prep / f"{name}.cif")
        pdb_atoms, seqres, pdb_lines = read_pdb_atoms(prep / f"{name}.pdb")
        N = INFO[sp]["n"]
        ent = cif_entity_seq(blk)
        ent_seq = "".join(T2O[x] for x in list(ent.values())[0])
        exp_seq = OFF[sp] if variant == "design" else OFF[sp][:142] + "L" + OFF[sp][143:]
        check(f"G1 {name}.cif: _entity_poly_seq == {'official sequence' if variant == 'design' else '1TNF as deposited (official with L143)'} ({N} aa)", ent_seq == exp_seq)
        check(f"G2 {name}.cif: protein-only (no HETATM / water / ligand), chains exactly A,B,C, label_asym_id == auth_asym_id, no altloc, no insertion codes",
              all(a["group"] == "ATOM" and a["alt"] in (".", "?") and a["icode"] == "" and a["asym"] == a["auth_asym"] for a in cif_atoms) and sorted({a["asym"] for a in cif_atoms}) == list(CH))
        check(f"G3 {name}.cif: auth_seq_id == label_seq_id (== mature_position) for every atom", all(a["auth_seq"] == a["label_seq"] for a in cif_atoms))
        miss_expected = {c: {int(r["mature_position"]) for r in rows if r["species"] == sp and r["chain_id"] == c and tri(r["modeled_missing_residue"])} for c in CH}
        ok_miss, bad_names = True, []
        for c in CH:
            resmap = {}
            for a in cif_atoms:
                if a["asym"] == c:
                    resmap.setdefault(a["label_seq"], a["comp"])
            ok_miss &= (set(resmap) == set(range(1, N + 1)) - miss_expected[c])
            for k, comp in resmap.items():
                if T2O[comp] != exp_seq[k - 1]:
                    bad_names.append((c, k, comp))
        check(f"G4 {name}.cif: modelled residue names equal the expected sequence at every position (differences: {bad_names[:3]})", not bad_names)
        check(f"G5 {name}.cif: unmodelled positions == modeled_missing_residue rows of residue_mapping.tsv (no coordinates invented)", ok_miss)
        same = ([(a["chain"], a["resseq"], a["comp"], a["atom"]) for a in pdb_atoms] == [(a["asym"], a["label_seq"], a["comp"], a["atom"]) for a in cif_atoms])
        dev = max((max(abs(p - q) for p, q in zip(a["xyz"], z["xyz"])) for a, z in zip(pdb_atoms, cif_atoms)), default=9e9) if len(pdb_atoms) == len(cif_atoms) else 9e9
        check(f"G6 {name}.pdb: chains A,B,C, residue numbers == mature_position == CIF label_seq_id, same atoms and coordinates (<= 1e-3 A) as the CIF", same and dev < 1.001e-3)
        pdb_seq = {c: "".join(T2O[x] for x in v) for c, v in seqres.items()}
        check(f"G7 {name}.pdb: SEQRES of each chain == expected full-length sequence ({N} aa)", set(pdb_seq) == set(CH) and all(pdb_seq[c] == exp_seq for c in CH))
        check(f"G8 {name}.pdb: no HETATM, no CRYST1/EXPDTA/MTRIX/BIOMT records", all(a["group"] == "ATOM" for a in pdb_atoms) and
              not any(l.startswith(("CRYST1", "EXPDTA", "MTRIX", "ORIGX", "SCALE")) or "BIOMT" in l for l in pdb_lines))
        key = defaultdict(set)
        for a in cif_atoms:
            key[tuple(round(v, 3) for v in a["xyz"])].add(a["asym"])
        dup = sum(1 for v in key.values() if len(v) > 1)
        xyz = {c: np.array([a["xyz"] for a in cif_atoms if a["asym"] == c]) for c in CH}
        mind = min(cKDTree(xyz[x]).query(xyz[y])[0].min() for x, y in itertools.combinations(CH, 2))
        check(f"G9 {name}: no atom shares identical coordinates with an atom of another chain; min inter-chain distance {mind:.2f} A > 1.5 A", dup == 0 and mind > 1.5, f"{dup} duplicates")
        ca = {c: {a["label_seq"]: np.array(a["xyz"]) for a in cif_atoms if a["asym"] == c and a["atom"] == "CA"} for c in CH}
        com = sorted(set(ca["A"]) & set(ca["B"]) & set(ca["C"]))
        P = np.array([ca["A"][k] for k in com])
        Q = np.array([ca["B"][k] for k in com])
        pc, qc = P.mean(0), Q.mean(0)
        U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
        Rm = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        rms = float(np.sqrt((((P - pc) @ Rm.T + qc - Q) ** 2).sum(1).mean()))
        check(f"G10 {name}: chain A and chain B are distinct copies (CA RMSD after superposition {rms:.2f} A > 0.1 A)", rms > 0.1)
        ang = math.degrees(math.acos(max(-1, min(1, (np.trace(Rm) - 1) / 2))))
        check(f"G11 {name}: A->B superposition is a ~120 deg rotation ({ang:.1f} deg) -> chains form a C3 trimer, not copies of one chain", abs(ang - 120) < 8)
        mdl_info[name] = dict(cif=cif_atoms, sp=sp, variant=variant)
    ctx["mdl_info"] = mdl_info
    # unmodified atoms: prepared coordinates equal the raw file atom-by-atom, except the replaced Leu143 side chain atoms
    for name, (sp, variant) in MODELS.items():
        rawa = {}
        for a in read_cif_atoms(T / "raw" / f"{INFO[sp]['pdb']}.cif")[0]:
            if a["group"] == "ATOM":
                rawa[(a["asym"], a["label_seq"], a["atom"])] = a
        prepa = {(a["asym"], a["label_seq"], a["atom"]): a for a in mdl_info[name]["cif"]}
        extra, lost = set(prepa) - set(rawa), set(rawa) - set(prepa)
        diff = [k for k in set(prepa) & set(rawa) if max(abs(p - q) for p, q in zip(prepa[k]["xyz"], rawa[k]["xyz"])) > 1e-6 or abs(prepa[k]["b"] - rawa[k]["b"]) > 1e-6
                or abs(prepa[k]["occ"] - rawa[k]["occ"]) > 1e-6]
        if name == "human_trimer":
            exp_extra = {(c, 143, a) for c in CH for a in ("OD1", "OD2")}
            exp_lost = {(c, 143, a) for c in CH for a in ("CD1", "CD2")}
            check("G12 human_trimer vs raw 1TNF: only residue 143 differs (CG at the grafted position, CD1/CD2 -> OD1/OD2); all other atoms identical",
                  extra == exp_extra and lost == exp_lost and set(diff) == {(c, 143, "CG") for c in CH}, f"extra {sorted(extra)[:4]} lost {sorted(lost)[:4]} diff {sorted(diff)[:4]}")
        else:
            check(f"G12 {name} vs raw {INFO[sp]['pdb']}: polymer atoms identical in name, coordinates, B and occupancy; only waters/ligands absent",
                  not extra and not lost and not diff, f"extra {sorted(extra)[:3]} lost {sorted(lost)[:3]} diff {sorted(diff)[:3]}")
    # graft geometry from the files themselves
    allh = [(a["asym"], a["label_seq"], a["atom"], np.array(a["xyz"])) for a in mdl_info["human_trimer"]["cif"]]
    hp = {(c, k, n): xyz for c, k, n, xyz in allh}
    pts = np.array([x[3] for x in allh])
    tree = cKDTree(pts)

    def ang3(p, q, r):
        v1, v2 = p - q, r - q
        return math.degrees(math.acos(float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))))

    mods = {r["chain"]: r for r in read_tsv(prep / "modifications.tsv")}
    for c in CH:
        cb, cg, o1, o2 = (hp[(c, 143, n)] for n in ("CB", "CG", "OD1", "OD2"))
        geo = bool(1.45 < np.linalg.norm(cb - cg) < 1.60 and 1.18 < np.linalg.norm(cg - o1) < 1.32 and 1.18 < np.linalg.norm(cg - o2) < 1.32
                   and 112 < ang3(o1, cg, o2) < 128 and 110 < ang3(cb, cg, o1) < 125 and 110 < ang3(cb, cg, o2) < 125)
        dmin = 9e9
        for n in ("CG", "OD1", "OD2"):
            for j in tree.query_ball_point(hp[(c, 143, n)], 4.0):
                cc, kk, an, _ = allh[j]
                if cc == c and kk == 143:
                    continue
                dmin = min(dmin, float(np.linalg.norm(hp[(c, 143, n)] - pts[j])))
        check(f"G13 grafted Asp143 chain {c}: carboxylate bond lengths/angles ok and min distance to all other atoms {dmin:.2f} A >= 2.8 A (coordinator rule)", geo and dmin >= 2.8, f"geometry ok: {geo}")
        check(f"G14 modifications.tsv chain {c}: LEU->ASP and min_dist_after_graft ({float(mods[c]['min_dist_after_graft_to_other_atoms']):.2f}) matches the file ({dmin:.2f})",
              abs(float(mods[c]["min_dist_after_graft_to_other_atoms"]) - dmin) < 0.02 and mods[c]["residue_old"] == "LEU" and mods[c]["residue_new"] == "ASP")
    diffs = read_tsv(prep / "prepared_vs_official_differences.tsv")
    cnt = Counter((d["model"], d["difference"]) for d in diffs)
    check("G15 prepared_vs_official_differences.tsv: design targets have 0 residue_identity differences; as-deposited human has 3 (L143 x3 chains)",
          cnt[("human_trimer", "residue_identity")] == 0 and cnt[("mouse_trimer", "residue_identity")] == 0 and cnt[("human_trimer_1TNF_asdeposited", "residue_identity")] == 3)
    check("G16 prepared_vs_official_differences.tsv lists every unmodelled residue (human 15, mouse 24)", cnt[("human_trimer", "unmodelled_residue")] == 15 and cnt[("mouse_trimer", "unmodelled_residue")] == 24)


def sec_H(ctx):
    prep = ctx["prep"]
    from Bio.PDB import PDBParser
    from Bio.PDB.DSSP import residue_max_acc
    from Bio.PDB.SASA import ShrakeRupley
    from scipy.stats import spearmanr
    for name, sp in (("human_trimer", "human"), ("mouse_trimer", "mouse")):
        s = PDBParser(QUIET=True).get_structure(name, str(prep / f"{name}.pdb"))
        ShrakeRupley(probe_radius=1.4, n_points=200, radii_dict=None).compute(s[0], level="R")
        bp = {(ch.id, r.id[1]): r.sasa for ch in s[0] for r in ch}
        tab = {(r["chain"], int(r["mature_position"])): r for r in read_tsv(prep / f"per_residue_sasa_{sp}.tsv")}
        keys = sorted(set(bp) & set(tab))
        x = np.array([bp[k] for k in keys])
        y = np.array([float(tab[k]["sasa_trimer"]) for k in keys])
        rho = float(spearmanr(x, y)[0]) if len(keys) > 3 else float("nan")
        check(f"H1 {name}: per-residue trimer SASA (pipeline, ProtOr radii) vs Biopython ShrakeRupley (Bondi-type radii): Spearman {rho:.3f} > 0.93, totals within 25 % ({y.sum():.0f} vs {x.sum():.0f})",
              rho > 0.93 and abs(y.sum() / x.sum() - 1) < 0.25 and len(keys) == len(tab) == len(bp))
        mx = residue_max_acc["Wilke"]
        ok = all(abs(float(r["rsasa_trimer"]) - float(r["sasa_trimer"]) / mx[r["resname_prepared"]]) < 1e-3 for r in tab.values())
        check(f"H2 {name}: rsasa_trimer == sasa_trimer / Tien et al. 2013 theoretical max (Biopython 'Wilke' table) for every residue", ok)
        check(f"H3 {name}: SASA in the isolated protomer >= SASA in the trimer for every residue", all(float(r["sasa_monomer"]) + 1e-6 >= float(r["sasa_trimer"]) for r in tab.values()))


def sec_I(ctx):
    rows, pairs, mdl_info = ctx["rows"], ctx["pairs"], ctx["mdl_info"]
    sa = json.load(open(T / "structure_alignment" / "structure_alignment_summary.json"))
    ca_h = {c: {a["label_seq"]: np.array(a["xyz"]) for a in mdl_info["human_trimer"]["cif"] if a["asym"] == c and a["atom"] == "CA"} for c in CH}
    ca_m = {c: {a["label_seq"]: np.array(a["xyz"]) for a in mdl_info["mouse_trimer"]["cif"] if a["asym"] == c and a["atom"] == "CA"} for c in CH}
    usable = [(h, m) for h, m in pairs if h in ca_h["A"] and m in ca_m["A"]]
    cmap = sa["selected_chain_mapping_human_to_mouse"]
    P = np.vstack([[ca_h[hc][h] for h, m in usable] for hc in CH])
    Q = np.vstack([[ca_m[cmap[hc]][m] for h, m in usable] for hc in CH])
    pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    Rm = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    rms = float(np.sqrt((((P - pc) @ Rm.T + qc - Q) ** 2).sum() / len(P)))
    check(f"I1 structure_alignment_summary: sequence-based whole-trimer CA RMSD {sa['sequence_based']['trimer_rmsd_CA']:.3f} A over {sa['sequence_based']['trimer_n_CA']} CA == independent recomputation {rms:.3f} A over {len(P)}",
          abs(rms - sa["sequence_based"]["trimer_rmsd_CA"]) < 0.005 and len(P) == sa["sequence_based"]["trimer_n_CA"] == 444)


def sec_J(ctx):
    prep = ctx["prep"]
    bj = prep / "boltzgen_check" / "boltzgen_check_summary.json"
    if not bj.exists():
        check("J1 boltzgen_check_summary.json exists", False)
        return
    s = json.load(open(bj))
    check("J1 BoltzGen check cases all PASS (CPU `boltzgen check`; ARG32/GLU146 etc. marked on the intended chains, 3 chains keep resolved residues)", s.get("all_cases_pass") is True,
          str([c["name"] for c in s["cases"] if not c.get("PASS")]))
    check("J2 BoltzGen results were produced from the CURRENT prepared files (sha256 of the targets equals the stored value)",
          all(sha256(prep / c["target_file"]) == c["target_sha256"] for c in s["cases"]))
    pp = s["parse_probe"]
    check("J3 BoltzGen's parser reads the full official sequence (157/156 aa) for chains A,B,C of human_trimer.cif / mouse_trimer.cif and ASP143 / ASP142",
          bool(pp["human_trimer.cif"]["entity_sequence_equals_official"]) and bool(pp["mouse_trimer.cif"]["entity_sequence_equals_official"])
          and set(pp["human_trimer.cif"]["residue_at_143"].values()) == {"ASP"} and set(pp["mouse_trimer.cif"]["residue_at_142"].values()) == {"ASP"})
    check("J4 EGFR (read-only reference) not modified by the BoltzGen runs", s.get("egfr_entries_modified_during_run") == [])


def sec_K(ctx):
    dec = read_tsv(T / "trimer_verification" / "trimer_decision_table.tsv")
    check("K1 trimer decision table: no FAIL/CHECK rows; only documented DIFFERENCE is human C16 (D143L)",
          not [r for r in dec if r["result"] in ("FAIL", "CHECK")] and [(r["species"], r["check_id"]) for r in dec if r["result"] == "DIFFERENCE"] == [("human", "C16")])


SECTIONS = (sec_A, sec_B, sec_C, sec_D, sec_E, sec_F, sec_G, sec_H, sec_I, sec_J, sec_K)


def run_checks(mapping_path, prep_dir=None):
    RESULTS.clear()
    ctx = dict(mapping_path=mapping_path, prep=Path(prep_dir) if prep_dir else T / "prepared")
    for fn in SECTIONS:
        try:
            fn(ctx)
        except Exception as e:   # malformed input must be REPORTED as a failed check, never crash the validator
            check(f"{fn.__name__}: section could not complete ({fn.__doc__ or 'see detail'})", False, f"{type(e).__name__}: {e}")
    return list(RESULTS)


# ======================================================================================================================
def write_mapping(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def selftest(mapping_path):
    """seed deliberate errors into COPIES of residue_mapping.tsv and of the prepared files; the validator must report a FAIL every time."""
    rows = read_tsv(mapping_path)
    cols = list(rows[0].keys())

    def idx(sp, c, k):
        return next(i for i, r in enumerate(rows) if r["species"] == sp and r["chain_id"] == c and int(r["mature_position"]) == k)

    mut_map = {}

    def mutate(name, fn):
        new = [dict(r) for r in rows]
        fn(new)
        mut_map[name] = new

    mutate("mapping: shift mature_position of one mouse residue by +1", lambda n: n[idx("mouse", "B", 70)].__setitem__("mature_position", "71"))
    mutate("mapping: shift pdb_residue_id of one human residue by one", lambda n: n[idx("human", "A", 50)].__setitem__("pdb_residue_id", "51"))
    mutate("mapping: swap the residues of two human positions", lambda n: (n[idx("human", "C", 20)].__setitem__("residue", n[idx("human", "C", 21)]["residue"]),
                                                                           n[idx("human", "C", 21)].__setitem__("residue", "P")))
    mutate("mapping: flip one conserved flag", lambda n: n[idx("mouse", "A", 100)].__setitem__("conserved", "false" if n[idx("mouse", "A", 100)]["conserved"] == "true" else "true"))
    mutate("mapping: change one aligned_partner_position (breaks partner symmetry)", lambda n: n[idx("human", "B", 120)].__setitem__("aligned_partner_position", "121"))
    mutate("mapping: shift one uniprot_position by one", lambda n: n[idx("human", "A", 33)].__setitem__("uniprot_position", str(int(n[idx("human", "A", 33)]["uniprot_position"]) + 1)))
    mutate("mapping: mark a modelled residue as missing", lambda n: n[idx("mouse", "C", 60)].__setitem__("modeled_missing_residue", "true"))
    mutate("mapping: remove one row (chain of 156 rows instead of 157)", lambda n: n.pop(idx("human", "B", 77)))
    mutate("mapping: duplicate one row", lambda n: n.append(dict(n[idx("human", "A", 5)])))
    mutate("mapping: wrong chain id in one row", lambda n: n[idx("mouse", "A", 33)].__setitem__("chain_id", "B"))
    mutate("mapping: shift model_input_index of one row by one", lambda n: n[idx("human", "C", 90)].__setitem__("model_input_index", "91"))
    mutate("mapping: auth_seq_id of a mouse residue after the numbering jump replaced by mature number", lambda n: (n[idx("mouse", "A", 100)].__setitem__("pdb_residue_id", "100"),
                                                                                                                      n[idx("mouse", "A", 100)].__setitem__("auth_seq_id", "100")))

    def prepared_mutation(name, fn):
        return name, fn

    def f_pdb_shift(d):      # renumber one residue (all atoms) of chain B in human_trimer.pdb: 50 -> 51
        p = d / "human_trimer.pdb"
        out = []
        for l in p.read_text().splitlines(keepends=True):
            if l.startswith("ATOM  ") and l[21] == "B" and int(l[22:26]) == 50:
                l = l[:22] + f"{51:4d}" + l[26:]
            out.append(l)
        p.write_text("".join(out))

    def f_cif_rename(d):     # rename residue 20 of chain A in mouse_trimer.cif (HIS -> GLN) in every atom row
        p = d / "mouse_trimer.cif"
        out = []
        for l in p.read_text().splitlines(keepends=True):
            c = l.split()
            if len(c) > 18 and c[0] == "ATOM" and c[6] == "A" and c[8] == "20" and c[5] == "HIS":   # c[5]=label_comp c[6]=label_asym c[8]=label_seq
                l = l.replace(" HIS ", " GLN ", 2)
            out.append(l)
        p.write_text("".join(out))

    def f_cif_copy_chain(d):  # make chain B of human_trimer.cif an exact coordinate copy of chain A (the forbidden case)
        p = d / "human_trimer.cif"
        lines = p.read_text().splitlines(keepends=True)
        atoms = [(i, l.split()) for i, l in enumerate(lines) if l.startswith("ATOM ") and len(l.split()) > 18]
        a = [(i, c) for i, c in atoms if c[6] == "A"]
        bb = [(i, c) for i, c in atoms if c[6] == "B"]
        for (ia, ca), (ib, cb) in zip(a, bb):
            cb[10:13] = ca[10:13]
            lines[ib] = " ".join(cb) + "\n"
        p.write_text("".join(lines))

    def f_cif_drop_residue(d):  # delete all atoms of residue 77 of chain C in mouse_trimer.cif (mapping says it is modelled)
        p = d / "mouse_trimer.cif"
        lines = [l for l in p.read_text().splitlines(keepends=True)
                 if not (l.startswith("ATOM ") and len(l.split()) > 18 and l.split()[6] == "C" and l.split()[8] == "77")]
        p.write_text("".join(lines))

    def f_cif_move_atom(d):  # displace one atom of the human design target: no longer identical to raw 1TNF
        p = d / "human_trimer.cif"
        out, done = [], False
        for l in p.read_text().splitlines(keepends=True):
            c = l.split()
            if not done and l.startswith("ATOM ") and len(c) > 18 and c[6] == "A" and c[8] == "50" and c[3] == "CA":
                c[10] = f"{float(c[10]) + 0.5:.3f}"
                l = " ".join(c) + "\n"
                done = True
            out.append(l)
        p.write_text("".join(out))

    prep_mut = {
        "prepared: renumber one PDB residue (human_trimer.pdb chain B 50 -> 51)": f_pdb_shift,
        "prepared: rename a residue in the CIF (mouse_trimer.cif A20 HIS -> GLN)": f_cif_rename,
        "prepared: chain B of human_trimer.cif overwritten with the coordinates of chain A": f_cif_copy_chain,
        "prepared: delete a modelled residue from mouse_trimer.cif (C77)": f_cif_drop_residue,
        "prepared: displace one CA atom in human_trimer.cif by 0.5 A": f_cif_move_atom,
    }
    tmp = Path(tempfile.mkdtemp(prefix="validate_selftest_"))
    out = []
    base = run_checks(mapping_path)
    base_fail = [r for r in base if r[0] == "FAIL"]
    try:
        for name, new in mut_map.items():
            p = tmp / "residue_mapping_mutated.tsv"
            write_mapping(p, cols, new)
            res = run_checks(p)
            failed = [r for r in res if r[0] == "FAIL"]
            out.append((name, len(failed) > 0, [f[1][:70] for f in failed][:2]))
        for name, fn in prep_mut.items():
            d = tmp / "prepared_copy"
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(T / "prepared", d, ignore=shutil.ignore_patterns("out"))
            before = {f.name: f.read_bytes() for f in d.iterdir() if f.is_file()}
            fn(d)
            changed = [f.name for f in d.iterdir() if f.is_file() and f.read_bytes() != before[f.name]]
            assert changed, f"selftest mutation '{name}' did not change any file - the test itself would be vacuous"
            res = run_checks(mapping_path, prep_dir=d)
            failed = [r for r in res if r[0] == "FAIL"]
            out.append((name, len(failed) > 0, [f[1][:70] for f in failed][:2]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"baseline (unmodified inputs): {len(base) - len(base_fail)} pass, {len(base_fail)} fail")
    for name, caught, which in out:
        print(f"  seeded error: {name:100s} -> {'CAUGHT' if caught else '*** NOT CAUGHT ***'}  {which}")
    return all(c for _, c, _ in out) and not base_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", default=str(T / "residue_mapping.tsv"))
    ap.add_argument("--prepared", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        ok = selftest(a.mapping)
        print("SELFTEST", "OK: all seeded errors were reported as FAIL" if ok else "FAILED")
        sys.exit(0 if ok else 1)
    res = run_checks(a.mapping, a.prepared)
    nfail = 0
    for status, name, detail in res:
        if status == "FAIL":
            nfail += 1
        if not a.quiet or status == "FAIL":
            print(f"[{status}] {name}" + (f"   -> {detail}" if (detail and status == "FAIL") else ""))
    print(f"\nvalidate_targets: {len(res) - nfail} passed, {nfail} failed, {len(res)} checks total")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()

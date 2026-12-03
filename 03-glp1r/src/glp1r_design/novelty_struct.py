"""Structure-side primitives for the novelty screen: binder-chain extraction BY ENTITY / SEQUENCE (never by chain letter),
secondary-structure summary, optional domain segmentation, Foldseek and US-align wrappers and parsers.

All structural similarity produced here is an APPROXIMATION of Adaptyv's published annotation (predicted structure ->
TED-style domain segmentation -> Foldseek -> TM-align on AFDB50 / PDB100 / CATH50, coverage-weighted); see
reports/novelty_policy.md for the differences.
"""
from __future__ import annotations

import csv
import dataclasses
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .novelty_refs import CCD_PARENT, ONE_TO_THREE, THREE_TO_ONE
from .novelty_seq import SearchFailure, _run

# ================================================================================================== chain extraction


def residue_letter(name: str) -> str:
    if name in THREE_TO_ONE:
        return THREE_TO_ONE[name]
    return CCD_PARENT.get(name, ("X", ""))[0]


@dataclasses.dataclass
class PolyChain:
    chain_name: str            # auth chain id as gemmi reports it
    label_asym_id: str
    entity_id: str
    modelled: str              # one-letter sequence of modelled residues (X for unknown)
    entity_sequence: str       # full entity sequence if the file lists it, else ''
    n_modelled: int


@dataclasses.dataclass
class ChainMatch:
    ok: bool
    reason: str = ""
    relation: str = ""         # exact | entity_exact | candidate_in_chain | chain_in_candidate | none
    chain_name: str = ""
    label_asym_id: str = ""
    entity_id: str = ""
    n_matching_chains: int = 0
    offset: int = 0            # 0-based start of the candidate within the chain's modelled residues
    n_residues: int = 0
    modelled_sequence: str = ""
    hint_mismatch: bool = False
    note: str = ""


def read_structure(path: str | Path):
    import gemmi
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    return st


def list_polymer_chains(st) -> list[PolyChain]:
    out: list[PolyChain] = []
    ent_seq: dict[str, str] = {}
    ent_of_sub: dict[str, str] = {}
    for e in st.entities:
        if e.entity_type.name != "Polymer":
            continue
        ent_seq[e.name] = "".join(residue_letter(n) for n in e.full_sequence)
        for sc in e.subchains:
            ent_of_sub[sc] = e.name
    for ch in st[0]:
        for sub in ch.subchains():
            sid = sub.subchain_id()
            if not len(sub):
                continue
            names = [r.name for r in sub]
            # polymer = amino-acid-like residues (skip waters / ligands that share a chain id)
            if sid not in ent_of_sub:
                continue
            letters = "".join(residue_letter(n) for n in names)
            out.append(PolyChain(ch.name, sid, ent_of_sub[sid], letters, ent_seq.get(ent_of_sub[sid], ""), len(names)))
    return out


def locate_binder(st, sequence: str, *, chain_hint: str | None = None) -> ChainMatch:
    """Find the polymer that carries `sequence` — by ENTITY sequence first, then by modelled-residue sequence.

    A chain-letter hint is only used to break ties among sequence-matching chains; it is never trusted on its own."""
    chains = list_polymer_chains(st)
    if not chains:
        return ChainMatch(False, "no polymer chains in structure", "none")
    cands: list[tuple[int, PolyChain, str, int]] = []
    for ch in chains:
        if ch.entity_sequence and ch.entity_sequence == sequence and ch.modelled == sequence:
            cands.append((0, ch, "entity_exact", 0))
        elif ch.modelled == sequence:
            cands.append((1, ch, "exact", 0))
        elif ch.entity_sequence == sequence:
            cands.append((2, ch, "entity_exact_partial_model", 0))
    for ch in chains:
        if any(ch is c[1] for c in cands):
            continue
        k = ch.modelled.find(sequence)
        if k >= 0 and len(sequence) >= 8:
            cands.append((3, ch, "candidate_in_chain", k))
        elif len(ch.modelled) >= 8 and sequence.find(ch.modelled) >= 0 and len(ch.modelled) >= 0.9 * len(sequence):
            cands.append((4, ch, "chain_in_candidate", 0))
    if not cands:
        return ChainMatch(False, f"no polymer matches the candidate sequence (chains: {[(c.chain_name, c.n_modelled) for c in chains]})", "none",
                          hint_mismatch=bool(chain_hint))
    cands.sort(key=lambda c: (c[0], c[1].entity_id, c[1].label_asym_id))
    best_rank = cands[0][0]
    top = [c for c in cands if c[0] == best_rank]
    pick = top[0]
    if chain_hint:
        hinted = [c for c in top if c[1].chain_name == chain_hint]
        if hinted:
            pick = hinted[0]
    _, ch, rel, off = pick
    return ChainMatch(True, "", rel, ch.chain_name, ch.label_asym_id, ch.entity_id, len(top), off, len(sequence) if rel != "chain_in_candidate" else len(ch.modelled),
                      ch.modelled, hint_mismatch=bool(chain_hint) and not any(c[1].chain_name == chain_hint for c in top))


def extract_chain_pdb(st, match: ChainMatch, out_path: Path, *, sequence: str) -> int:
    """Write the matched residues as a single-chain PDB (chain A, residues renumbered 1..n, ATOM records)."""
    import gemmi
    sub = st[0].get_subchain(match.label_asym_id)
    residues = [r for r in sub]
    sel = residues[match.offset: match.offset + (len(sequence) if match.relation != "chain_in_candidate" else len(residues))]
    new = gemmi.Structure()
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    k = 0
    for res in sel:
        name = res.name
        if name == "NH2":
            continue
        if name not in THREE_TO_ONE:
            parent = CCD_PARENT.get(name, (None, None))[0]
            name = ONE_TO_THREE[parent] if parent else "UNK"
        k += 1
        r = gemmi.Residue()
        r.name, r.seqid, r.het_flag = name, gemmi.SeqId(k, " "), "A"
        seen: set[str] = set()
        for a in res:
            if a.altloc not in ("\0", "A", " ") or a.name in seen:
                continue
            seen.add(a.name)
            a2 = gemmi.Atom()
            a2.name, a2.element, a2.pos, a2.occ, a2.b_iso = a.name, a.element, a.pos, a.occ, a.b_iso
            r.add_atom(a2)
        if len(r):
            chain.add_residue(r)
    model.add_chain(chain)
    new.add_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new.write_pdb(str(out_path))
    return k


# ================================================================================================== secondary structure
def ca_coordinates(pdb_path: Path) -> np.ndarray:
    xyz = []
    with open(pdb_path) as fh:
        for ln in fh:
            if ln.startswith(("ATOM", "HETATM")) and ln[12:16] == " CA ":
                xyz.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return np.array(xyz, dtype=float)


def ss_summary(pdb_path: Path, *, min_helix: int = 5) -> dict[str, Any]:
    """P-SEA secondary-structure assignment (biotite `annotate_sse`; C-alpha geometry only) summarised for the chain."""
    import biotite.structure as bs
    import biotite.structure.io.pdb as bpdb
    pf = bpdb.PDBFile.read(str(pdb_path))
    atoms = pf.get_structure(model=1)
    atoms = atoms[bs.filter_amino_acids(atoms) | (atoms.res_name == "UNK")]
    sse = bs.annotate_sse(atoms)
    s = "".join(sse)
    n = len(s)
    helices = [m.group(0) for m in re.finditer(r"a+", s) if len(m.group(0)) >= min_helix]
    strands = [m.group(0) for m in re.finditer(r"b+", s) if len(m.group(0)) >= 3]
    structured = [i for i, c in enumerate(s) if c in "ab"]
    core = (structured[0] + 1, structured[-1] + 1) if structured else (1, n)
    return {"n_res": n, "sse": s, "helix_fraction": s.count("a") / n if n else 0.0, "strand_fraction": s.count("b") / n if n else 0.0,
            "n_helices": len(helices), "longest_helix": max((len(h) for h in helices), default=0), "n_strands": len(strands),
            "core_start": core[0], "core_end": core[1], "core_length": core[1] - core[0] + 1}


def segment_domains(xyz: np.ndarray, *, min_chain: int = 150, min_seg: int = 50, ratio_cut: float = 0.25) -> list[tuple[int, int]]:
    """Very simple contiguous-domain parser on the C-alpha contact map (heuristic; only for chains >= min_chain). Returns
    0-based half-open (start, end) segments. NOT the TED consensus used by Adaptyv."""
    n = len(xyz)
    if n < min_chain:
        return [(0, n)]
    d2 = ((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1)
    cont = (d2 < 64.0).astype(float)
    idx = np.arange(n)
    cont[np.abs(idx[:, None] - idx[None, :]) < 4] = 0.0

    def dens(a0: int, a1: int, b0: int, b1: int) -> float:
        return float(cont[a0:a1, b0:b1].sum()) / max(1, (a1 - a0) * (b1 - b0))

    def split(lo: int, hi: int) -> list[tuple[int, int]]:
        best = None
        for k in range(lo + min_seg, hi - min_seg + 1):
            inter = dens(lo, k, k, hi)
            intra = (dens(lo, k, lo, k) * (k - lo) + dens(k, hi, k, hi) * (hi - k)) / (hi - lo)
            r = inter / max(intra, 1e-9)
            if best is None or r < best[0]:
                best = (r, k)
        if best and best[0] < ratio_cut:
            return split(lo, best[1]) + split(best[1], hi)
        return [(lo, hi)]

    return split(0, n)


# ================================================================================================== Foldseek
FS_FIELDS = "query,target,qtmscore,ttmscore,alntmscore,qcov,tcov,alnlen,fident,rmsd,evalue,bits,qstart,qend,tstart,tend,theader"
FS_COLS = FS_FIELDS.split(",")


@dataclasses.dataclass
class StructHit:
    query: str
    db: str
    target: str
    qtm: float
    ttm: float
    alntm: float
    qcov: float
    tcov: float
    alnlen: int
    fident: float
    rmsd: float
    evalue: float
    bits: float
    qstart: int
    qend: int
    tstart: int
    tend: int
    desc: str

    @property
    def mutual_tm(self) -> float:
        return min(self.qtm, self.ttm)


STRUCT_HIT_COLUMNS = ["query", "db", "target", "qtm", "ttm", "alntm", "qcov", "tcov", "alnlen", "fident", "rmsd", "evalue", "bits",
                      "qstart", "qend", "tstart", "tend", "desc"]


def _f(x: str) -> float:
    try:
        return float(x)
    except ValueError:
        return float("nan")


def _parse_fs_row(ln: str, db_label: str) -> StructHit | None:
    f = ln.rstrip("\n").split("\t")
    if len(f) < 16:
        return None
    return StructHit(f[0], db_label, f[1], _f(f[2]), _f(f[3]), _f(f[4]), _f(f[5]), _f(f[6]), int(float(f[7])), _f(f[8]),
                     _f(f[9]), _f(f[10]), _f(f[11]), int(float(f[12])), int(float(f[13])), int(float(f[14])), int(float(f[15])),
                     f[16] if len(f) > 16 else "")


def stream_top_hits(m8: Path, db_label: str, *, keep: Mapping[str, Any]) -> tuple[list[StructHit], dict[str, int]]:
    """Single pass over a (possibly 100 MB+) Foldseek table keeping, per query, the union of: top `by_qtm` rows by query-normalised
    TM-score, top `by_ttm` by target-normalised TM-score, top `by_evalue` by E-value and every row with residue identity >= `fident_min` over >= `fident_min_alnlen` aligned residues.
    Returns (kept hits, {query: total rows seen}); the total row count is the evidence that the exhaustive search really ran."""
    import heapq
    n_q = int(keep.get("by_qtm", 100))
    n_t = int(keep.get("by_ttm", 50))
    n_e = int(keep.get("by_evalue", 50))
    fid = float(keep.get("fident_min", 0.9))
    fid_len = int(keep.get("fident_min_alnlen", 15))
    heaps: dict[str, list] = {}
    totals: dict[str, int] = {}
    extra: dict[str, list[StructHit]] = {}
    with open(m8) as fh:
        for ln in fh:
            h = _parse_fs_row(ln, db_label)
            if h is None or h.qtm != h.qtm:
                continue
            q = h.query
            totals[q] = totals.get(q, 0) + 1
            hp = heaps.setdefault(q, [[], [], []])
            for k, (heap, key, cap) in enumerate(((hp[0], h.qtm, n_q), (hp[1], h.ttm, n_t), (hp[2], -h.evalue, n_e))):
                if cap <= 0:
                    continue
                item = (key, totals[q], h)
                if len(heap) < cap:
                    heapq.heappush(heap, item)
                elif key > heap[0][0]:
                    heapq.heapreplace(heap, item)
            if h.fident >= fid and h.alnlen >= fid_len:      # tiny local alignments (<15 aa) are 100 % identical by chance for peptide queries (~35,000 rows per query in calibration)
                extra.setdefault(q, []).append(h)
    kept: list[StructHit] = []
    for q, hp in heaps.items():
        seen: set[tuple[str, str]] = set()
        for heap in hp:
            for _, _, h in sorted(heap, key=lambda t: -t[0]):
                if (h.target, str(h.qstart)) not in seen:
                    seen.add((h.target, str(h.qstart)))
                    kept.append(h)
        for h in extra.get(q, []):
            if (h.target, str(h.qstart)) not in seen:
                seen.add((h.target, str(h.qstart)))
                kept.append(h)
    return kept, totals


def run_foldseek(foldseek: str, query_dir: Path, db: str, *, db_label: str, work: Path, params: Mapping[str, Any], threads: int = 8,
                 log: Path | None = None, positive_control: Mapping[str, Any] | None = None) -> tuple[list[StructHit], dict[str, Any]]:
    """Exhaustive Foldseek search of every query PDB in `query_dir` against `db`, in batches, with streaming top-k filtering.

    Calibration (reports/novelty_policy.md): with the stock settings (prefilter or TM-align + -e 10) even a GLP-1 chain does NOT find
    its own PDB entry for 30-mers, so a zero-hit search is meaningless unless a positive control proves sensitivity. The control
    (a known agonist chain that must hit `positive_control['target_regex']` with qtm >= `min_qtm`) is searched in the first batch of
    every call; failing it raises SearchFailure, so the database becomes `incomplete`, never a pass."""
    work.mkdir(parents=True, exist_ok=True)
    queries = sorted(p for p in Path(query_dir).iterdir() if p.suffix in (".pdb", ".cif", ".ent"))
    batch = int(params.get("batch_size", 8))
    keep = params.get("keep", {})
    all_hits: list[StructHit] = []
    totals: dict[str, int] = {}
    elapsed = 0.0
    control_info: dict[str, Any] | None = None
    ctrl_path = Path(positive_control["query"]) if positive_control and positive_control.get("query") else None
    if positive_control and (ctrl_path is None or not ctrl_path.exists()):
        raise SearchFailure(f"positive-control structure missing: {ctrl_path}")
    batches = [queries[i:i + batch] for i in range(0, len(queries), batch)] or [[]]
    for bi, qs in enumerate(batches):
        bdir = work / f"batch_{db_label}_{bi:04d}"
        if bdir.exists():
            shutil.rmtree(bdir)
        (bdir / "q").mkdir(parents=True)
        for q in qs:
            os.symlink(q.resolve(), bdir / "q" / q.name)
        ctrl_name = None
        if bi == 0 and ctrl_path is not None:
            ctrl_name = "zz_control__" + ctrl_path.name
            shutil.copy(ctrl_path, bdir / "q" / ctrl_name)
        if not any((bdir / "q").iterdir()):
            continue
        out = bdir / "out.m8"
        tmp = bdir / "tmp"
        tmp.mkdir()
        cmd = [foldseek, "easy-search", str(bdir / "q"), db, str(out), str(tmp), "--alignment-type", str(params["alignment_type"]),
               "-e", str(params["evalue"]), "--max-seqs", str(params["max_seqs"]), "--threads", str(threads), "--format-output", FS_FIELDS,
               "-v", "1"]
        if params.get("exact_tmscore", False):
            cmd += ["--exact-tmscore", "1"]
        if params.get("exhaustive", True):
            cmd += ["--exhaustive-search", "1"]
        rc, err, dt = _run(cmd, log=log)
        elapsed += dt
        if rc != 0:
            raise SearchFailure(f"foldseek easy-search vs {db_label} failed (batch {bi})", rc, err)
        hits, tot = stream_top_hits(out, db_label, keep=keep)
        ctrl_stem = ctrl_name.rsplit(".", 1)[0] if ctrl_name else None
        is_ctrl = lambda q: ctrl_stem is not None and Path(q).name.startswith(ctrl_stem)        # noqa: E731
        if ctrl_stem is not None:
            rx = re.compile(positive_control["target_regex"], re.I)
            ctrl_hits = [h for h in hits if is_ctrl(h.query)]
            ok = [h for h in ctrl_hits if rx.search(h.target) and h.qtm >= float(positive_control.get("min_qtm", 0.9))
                  and h.fident >= float(positive_control.get("min_fident", 0.95))]
            control_info = {"query": str(ctrl_path), "target_regex": positive_control["target_regex"], "min_qtm": positive_control.get("min_qtm", 0.9), "min_fident": positive_control.get("min_fident", 0.95),
                            "recovered": bool(ok), "best_matching": (max(ok, key=lambda h: h.qtm).target if ok else None),
                            "rows_seen": sum(v for k, v in tot.items() if is_ctrl(k))}
        all_hits += [h for h in hits if not is_ctrl(h.query)]
        for k, v in tot.items():
            if not is_ctrl(k):
                totals[k] = totals.get(k, 0) + v
        shutil.rmtree(bdir, ignore_errors=True)
    meta = {"tool": "foldseek", "db": db, "db_label": db_label, "params": dict(params), "n_hits_kept": len(all_hits),
            "n_queries": len(queries), "n_queries_with_rows": len(totals), "rows_per_query_min": min(totals.values()) if totals else 0,
            "rows_per_query_max": max(totals.values()) if totals else 0, "elapsed_s": round(elapsed, 1), "threads": threads,
            "positive_control": control_info}
    if positive_control and not (control_info and control_info["recovered"]):
        raise SearchFailure(f"foldseek vs {db_label}: positive control not recovered ({control_info}); search sensitivity unproven", 0, "")
    return all_hits, meta


def write_struct_hits(path: Path, hits: Iterable[StructHit]) -> int:
    n = 0
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh, delimiter="\t", lineterminator="\n")
        wr.writerow(STRUCT_HIT_COLUMNS)
        for h in hits:
            wr.writerow([h.query, h.db, h.target, f"{h.qtm:.4f}", f"{h.ttm:.4f}", f"{h.alntm:.4f}", f"{h.qcov:.4f}", f"{h.tcov:.4f}", h.alnlen,
                         f"{h.fident:.4f}", f"{h.rmsd:.3f}", f"{h.evalue:.3g}", f"{h.bits:.1f}", h.qstart, h.qend, h.tstart, h.tend, h.desc[:200].replace("\t", " ")])
            n += 1
    return n


def read_struct_hits(path: Path) -> list[StructHit]:
    out = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out.append(StructHit(r["query"], r["db"], r["target"], float(r["qtm"]), float(r["ttm"]), float(r["alntm"]), float(r["qcov"]), float(r["tcov"]),
                                 int(r["alnlen"]), float(r["fident"]), float(r["rmsd"]), float(r["evalue"]), float(r["bits"]), int(r["qstart"]),
                                 int(r["qend"]), int(r["tstart"]), int(r["tend"]), r["desc"]))
    return out


# ================================================================================================== US-align
@dataclasses.dataclass
class UsalignRow:
    query: str
    target: str
    tm_query: float            # TM-score normalised by the query length
    tm_target: float           # normalised by the target (reference) length
    rmsd: float
    id_query: float
    id_target: float
    id_aligned: float
    qlen: int
    tlen: int
    lali: int

    @property
    def qcov(self) -> float:
        return self.lali / self.qlen if self.qlen else 0.0

    @property
    def tcov(self) -> float:
        return self.lali / self.tlen if self.tlen else 0.0


def run_usalign(usalign: str, query_pdb: Path, ref_dir: Path, ref_files: Sequence[str], *, work: Path, log: Path | None = None
                ) -> list[UsalignRow]:
    """Align one query against many single-chain reference files (sequence-independent structural alignment, protein mode)."""
    work.mkdir(parents=True, exist_ok=True)
    lst = work / f"{query_pdb.stem}.list"
    lst.write_text("\n".join(ref_files) + "\n")
    cmd = [usalign, str(query_pdb), "-dir2", str(ref_dir) + "/", str(lst), "-outfmt", "2", "-mol", "prot"]
    rc, out, err = _run_capture(cmd)
    if log is not None:
        with open(log, "a") as fh:
            fh.write("$ " + " ".join(cmd) + f"\n[exit {rc}]\n")
    if rc != 0:
        raise SearchFailure("USalign failed", rc, err[-500:])
    rows: list[UsalignRow] = []
    for ln in out.splitlines():
        if not ln or ln.startswith("#"):
            continue
        f = ln.split("\t")
        if len(f) < 11:
            continue
        rows.append(UsalignRow(Path(f[0].split(":")[0]).name, Path(f[1].split(":")[0]).name, float(f[2]), float(f[3]), float(f[4]), float(f[5]),
                               float(f[6]), float(f[7]), int(f[8]), int(f[9]), int(f[10])))
    return rows


def _run_capture(cmd: Sequence[str]) -> tuple[int, str, str]:
    import subprocess
    cp = subprocess.run(list(cmd), capture_output=True, text=True)
    return cp.returncode, cp.stdout, cp.stderr


# ================================================================================================== synthetic fixtures
def _nerf(a: np.ndarray, b: np.ndarray, c: np.ndarray, length: float, angle_deg: float, dihedral_deg: float) -> np.ndarray:
    """Place atom D bonded to C (|CD| = length, angle B-C-D = angle, dihedral A-B-C-D = dihedral)."""
    th, ph = math.radians(angle_deg), math.radians(dihedral_deg)
    bc = c - b
    bc = bc / np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n = n / np.linalg.norm(n)
    m = np.cross(n, bc)
    d2 = np.array([-length * math.cos(th), length * math.sin(th) * math.cos(ph), length * math.sin(th) * math.sin(ph)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def ideal_helix_structure(sequence: str, phi: float = -57.0, psi: float = -47.0):
    """Idealised alpha-helix backbone (N, CA, C, O, virtual CB) built with NeRF from standard Engh-Huber-like internal
    coordinates (phi=-57, psi=-47, omega=180). A software fixture ONLY: a generic helix with a chosen sequence, not a
    prediction or a measurement."""
    import gemmi
    L_N_CA, L_CA_C, L_C_N, L_C_O = 1.458, 1.525, 1.329, 1.231
    A_N_CA_C, A_CA_C_N, A_C_N_CA, A_CA_C_O = 111.2, 116.2, 121.7, 120.8
    omega = 180.0
    coords: list[dict[str, np.ndarray]] = []
    n0 = np.array([0.0, 0.0, 0.0])
    ca0 = np.array([L_N_CA, 0.0, 0.0])
    c0 = np.array([L_N_CA - L_CA_C * math.cos(math.radians(180 - A_N_CA_C)), L_CA_C * math.sin(math.radians(180 - A_N_CA_C)), 0.0])
    prev = {"N": n0, "CA": ca0, "C": c0}
    prev["O"] = _nerf(prev["N"], prev["CA"], prev["C"], L_C_O, A_CA_C_O, psi + 180.0)
    coords.append(prev)
    for i in range(1, len(sequence)):
        p = coords[-1]
        n = _nerf(p["N"], p["CA"], p["C"], L_C_N, A_CA_C_N, psi)
        ca = _nerf(p["CA"], p["C"], n, L_N_CA, A_C_N_CA, omega)
        c = _nerf(p["C"], n, ca, L_CA_C, A_N_CA_C, phi)
        o = _nerf(n, ca, c, L_C_O, A_CA_C_O, psi + 180.0)
        coords.append({"N": n, "CA": ca, "C": c, "O": o})
    st = gemmi.Structure()
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for i, (aa, xyz) in enumerate(zip(sequence, coords), start=1):
        res = gemmi.Residue()
        res.name, res.seqid, res.het_flag = ONE_TO_THREE.get(aa, "UNK"), gemmi.SeqId(i, " "), "A"
        names = [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]
        if aa != "G":
            b, c_ = xyz["CA"] - xyz["N"], xyz["C"] - xyz["CA"]
            a_ = np.cross(b, c_)
            xyz["CB"] = -0.58273431 * a_ + 0.56802827 * b - 0.54067466 * c_ + xyz["CA"]
            names.append(("CB", "C"))
        for name, el in names:
            a = gemmi.Atom()
            a.name, a.element, a.pos, a.occ, a.b_iso = name, gemmi.Element(el), gemmi.Position(*[float(v) for v in xyz[name]]), 1.0, 20.0
            res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    return st

"""Sequence-comparison primitives for the novelty screen (no decisions are made here).

* exact / windowed local identity against the known-ligand set (all ungapped placements, numpy);
* Smith-Waterman local alignment (BLOSUM62, gap 11/1) with explicit identity / coverage arithmetic;
* wrappers that run MMseqs2 / DIAMOND, parse their tab output into a common hit record, and compute per-hit window
  statistics from the aligned strings;
* a background-composition null for short exact matches (binomial window E-value).

Identity/coverage definitions (used everywhere, stated once here):
  alnlen        number of alignment columns (gap columns included)
  nident        identical aligned residue pairs
  pident        100 * nident / alnlen                 (BLAST-style identity of the aligned region)
  qcov / tcov   (qend - qstart + 1) / qlen  and  (tend - tstart + 1) / tlen   (fractions of query / target spanned)
  ident_query   nident / qlen        identity relative to the whole candidate (penalises short local hits)
  ident_target  nident / tlen        identity relative to the whole known/target sequence
'X' (unknown / non-standard residue) never counts as identical.
"""
from __future__ import annotations

import csv
import dataclasses
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
_AA_IDX = {a: i for i, a in enumerate(AA)}
UNK = 20          # 'X' and any non-canonical letter: never identical to anything
SENT = 21         # separator between concatenated target sequences


def encode(seq: str) -> np.ndarray:
    return np.fromiter((_AA_IDX.get(c, UNK) for c in seq.upper()), dtype=np.int8, count=len(seq))


# ================================================================================================== exact / window scans
@dataclasses.dataclass
class TargetIndex:
    """Concatenated, sentinel-separated targets for vectorised scans."""
    ids: list[str]
    seqs: list[str]
    concat: np.ndarray
    starts: np.ndarray            # start offset of each target in `concat`
    lengths: np.ndarray

    @classmethod
    def build(cls, targets: Mapping[str, str]) -> "TargetIndex":
        ids = list(targets)
        seqs = [targets[i] for i in ids]
        parts: list[np.ndarray] = []
        starts: list[int] = []
        pos = 0
        sep = np.array([SENT], dtype=np.int8)
        for s in seqs:
            starts.append(pos)
            e = encode(s)
            parts += [e, sep]
            pos += len(e) + 1
        concat = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int8)
        return cls(ids, seqs, concat, np.array(starts, dtype=np.int64), np.array([len(s) for s in seqs], dtype=np.int64))


def _match_matrix(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = q[:, None] == t[None, :]
    m &= (q != UNK)[:, None]
    m &= (t != UNK)[None, :] & (t != SENT)[None, :]
    return m


@dataclasses.dataclass
class WindowHit:
    window: int
    identical: int            # identical residues in the window
    fraction: float
    target_id: str
    query_start: int          # 1-based
    target_start: int         # 1-based within the target sequence
    query_segment: str
    target_segment: str


def window_scan(query: str, index: TargetIndex, windows: Sequence[int]) -> dict[int, list[WindowHit]]:
    """For each window length w: the best ungapped window (max identical residues) PER TARGET, sorted best-first.

    Every placement of a w-residue query window against every w-residue target window is examined (no heuristics)."""
    q = encode(query)
    out: dict[int, list[WindowHit]] = {}
    if len(q) == 0 or len(index.concat) == 0:
        return {w: [] for w in windows}
    M = _match_matrix(q, index.concat).astype(np.int16)
    wmax = max(windows)
    S = {1: M}
    cur = M
    for w in range(2, wmax + 1):
        if len(q) - w + 1 <= 0:
            break
        nxt = cur[: len(q) - w + 1, : M.shape[1] - w + 1] + M[w - 1:, w - 1:][: len(q) - w + 1, : M.shape[1] - w + 1]
        S[w] = nxt
        cur = nxt
    for w in windows:
        hits: list[WindowHit] = []
        if w not in S:
            out[w] = hits
            continue
        Sw = S[w]
        for tid, tseq, st, ln in zip(index.ids, index.seqs, index.starts, index.lengths):
            if ln < w:
                continue
            sub = Sw[:, st: st + ln - w + 1]
            if sub.size == 0:
                continue
            flat = int(np.argmax(sub))
            qi, tj = divmod(flat, sub.shape[1])
            k = int(sub[qi, tj])
            hits.append(WindowHit(w, k, k / w, tid, qi + 1, tj + 1, query[qi: qi + w], tseq[tj: tj + w]))
        hits.sort(key=lambda h: (-h.identical, h.target_id))
        out[w] = hits
    return out


def longest_exact_match(query: str, index: TargetIndex) -> tuple[int, str, str, int, int]:
    """Longest common substring between the query and ANY target: (length, segment, target_id, q_start, t_start), 1-based."""
    q = encode(query)
    if len(q) == 0 or len(index.concat) == 0:
        return 0, "", "", 0, 0
    M = _match_matrix(q, index.concat)
    run = np.zeros(M.shape[1] + 1, dtype=np.int32)
    best = (0, 0, 0)
    for i in range(len(q)):
        new = np.zeros_like(run)
        new[1:] = np.where(M[i], run[:-1] + 1, 0)
        j = int(np.argmax(new))
        if new[j] > best[0]:
            best = (int(new[j]), i, j - 1)          # j-1 = 0-based end position in concat
        run = new
    ln, qend, tend_concat = best
    if ln == 0:
        return 0, "", "", 0, 0
    tpos = int(np.searchsorted(index.starts, tend_concat, side="right") - 1)
    tstart = tend_concat - ln + 1 - int(index.starts[tpos])
    return ln, query[qend - ln + 1: qend + 1], index.ids[tpos], qend - ln + 2, tstart + 1


def substring_relations(query: str, targets: Mapping[str, str]) -> dict[str, list[str]]:
    """identical / query_is_substring_of_target / target_is_substring_of_query / (no shorter-than-10 targets)."""
    rel: dict[str, list[str]] = {"identical": [], "query_in_target": [], "target_in_query": []}
    for tid, t in targets.items():
        if t == query:
            rel["identical"].append(tid)
        elif query in t:
            rel["query_in_target"].append(tid)
        elif len(t) >= 10 and t in query:
            rel["target_in_query"].append(tid)
    return rel


# ================================================================================================== Smith-Waterman
_ALIGNER = None
KA_LAMBDA, KA_K = 0.267, 0.041    # NCBI gapped Karlin-Altschul parameters for BLOSUM62, gap open 11 / extend 1 (approximate)


def _aligner():
    global _ALIGNER
    if _ALIGNER is None:
        from Bio import Align
        from Bio.Align import substitution_matrices
        a = Align.PairwiseAligner()
        a.mode = "local"
        a.substitution_matrix = substitution_matrices.load("BLOSUM62")
        a.open_gap_score = -11.0
        a.extend_gap_score = -1.0
        _ALIGNER = a
    return _ALIGNER


@dataclasses.dataclass
class LocalAlignment:
    target_id: str
    score: float
    bits: float
    evalue_approx: float          # Karlin-Altschul with m=query length, n=total residues of the searched set (APPROXIMATE)
    nident: int
    alnlen: int
    gaps: int
    qstart: int
    qend: int
    tstart: int
    tend: int
    qlen: int
    tlen: int
    qaln: str
    taln: str

    @property
    def pident(self) -> float:
        return 100.0 * self.nident / self.alnlen if self.alnlen else 0.0

    @property
    def qcov(self) -> float:
        return (self.qend - self.qstart + 1) / self.qlen if self.qlen else 0.0

    @property
    def tcov(self) -> float:
        return (self.tend - self.tstart + 1) / self.tlen if self.tlen else 0.0

    @property
    def ident_query(self) -> float:
        return self.nident / self.qlen if self.qlen else 0.0

    @property
    def ident_target(self) -> float:
        return self.nident / self.tlen if self.tlen else 0.0


def alignment_strings(q: str, t: str, aln) -> tuple[str, str, int, int, int, int]:
    """Gapped strings of the first/best local alignment from a Biopython alignment object + coordinates (1-based, inclusive)."""
    qb = aln.aligned[0]
    tb = aln.aligned[1]
    qa, ta = [], []
    for k, ((qs, qe), (ts, te)) in enumerate(zip(qb, tb)):
        if k > 0:
            pqe, pte = qb[k - 1][1], tb[k - 1][1]
            gq, gt = qs - pqe, ts - pte
            if gq > 0:           # residues of the query inserted relative to the target
                qa.append(q[pqe:qs])
                ta.append("-" * gq)
            if gt > 0:
                qa.append("-" * gt)
                ta.append(t[pte:ts])
        qa.append(q[qs:qe])
        ta.append(t[ts:te])
    return "".join(qa), "".join(ta), int(qb[0][0]) + 1, int(qb[-1][1]), int(tb[0][0]) + 1, int(tb[-1][1])


def count_identities(qaln: str, taln: str) -> tuple[int, int, int]:
    """-> (nident, alnlen, gap_columns); 'X' never counts as identical."""
    n = sum(1 for a, b in zip(qaln, taln) if a == b and a not in "-X*")
    g = sum(1 for a, b in zip(qaln, taln) if a == "-" or b == "-")
    return n, len(qaln), g


def local_align(query: str, targets: Mapping[str, str], *, top: int = 8, total_target_residues: int | None = None) -> list[LocalAlignment]:
    """Smith-Waterman (BLOSUM62, 11/1) of the query against every target; the `top` best by score are fully aligned."""
    al = _aligner()
    n_total = total_target_residues or sum(len(t) for t in targets.values())
    scored = []
    for tid, t in targets.items():
        s = al.score(query, t)
        scored.append((s, tid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    res: list[LocalAlignment] = []
    for s, tid in scored[:top]:
        if s <= 0:
            continue
        t = targets[tid]
        aln = al.align(query, t)[0]
        qa, ta, qs, qe, ts, te = alignment_strings(query, t, aln)
        nid, alnlen, gaps = count_identities(qa, ta)
        bits = (KA_LAMBDA * s - math.log(KA_K)) / math.log(2)
        ev = KA_K * len(query) * n_total * math.exp(-KA_LAMBDA * s)
        res.append(LocalAlignment(tid, float(s), bits, ev, nid, alnlen, gaps, qs, qe, ts, te, len(query), len(t), qa, ta))
    return res


# ================================================================================================== alignment-string statistics
def window_best_in_alignment(qaln: str, taln: str, w: int) -> tuple[int, int]:
    """Best identical-residue count in any w consecutive alignment columns (gap columns count as non-identical) and its start
    column (0-based). Returns (0, 0) if the alignment is shorter than w."""
    if len(qaln) < w:
        return (sum(1 for a, b in zip(qaln, taln) if a == b and a not in "-X*"), 0) if qaln else (0, 0)
    m = np.fromiter((1 if (a == b and a not in "-X*") else 0 for a, b in zip(qaln, taln)), dtype=np.int32, count=len(qaln))
    c = np.convolve(m, np.ones(w, dtype=np.int32), mode="valid")
    i = int(np.argmax(c))
    return int(c[i]), i


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Binomial(n, p) (exact sum; n is small)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    tot = 0.0
    for i in range(k, n + 1):
        tot += math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    return min(1.0, tot)


def window_evalue(k: int, w: int, p0: float, n_query_windows: int, n_target_residues: float) -> float:
    """Expected number of windows with >= k identities among w columns by chance (uniform-position null with per-position
    identity probability p0 = sum_a f_query(a) f_background(a)). A supporting statistic, not a calibrated probability: real
    proteins have families, repeats and low-complexity regions (calibrated empirically in reports/novelty_policy.md)."""
    return binom_sf(k, w, p0) * max(1, n_query_windows) * n_target_residues


def identity_probability(query: str, background: Mapping[str, float]) -> float:
    """p0 = sum_a f_q(a) * f_bg(a)."""
    if not query:
        return 0.0
    cnt: dict[str, int] = {}
    for c in query:
        cnt[c] = cnt.get(c, 0) + 1
    return sum((cnt.get(a, 0) / len(query)) * background.get(a, 0.0) for a in AA)


def low_complexity(seq: str, *, max_distinct: int = 3) -> bool:
    return len(set(seq)) <= max_distinct


# ================================================================================================== search records
@dataclasses.dataclass
class Hit:
    query: str
    db: str
    target: str
    desc: str
    pident: float
    alnlen: int
    nident: int
    gaps: int
    qstart: int
    qend: int
    tstart: int
    tend: int
    evalue: float
    bits: float
    qlen: int
    tlen: int
    qaln: str
    taln: str
    # window statistics from the aligned strings, computed by `annotate_windows`
    win: dict[int, int] = dataclasses.field(default_factory=dict)

    @property
    def qcov(self) -> float:
        return (self.qend - self.qstart + 1) / self.qlen if self.qlen else 0.0

    @property
    def tcov(self) -> float:
        return (self.tend - self.tstart + 1) / self.tlen if self.tlen else 0.0

    @property
    def ident_query(self) -> float:
        return self.nident / self.qlen if self.qlen else 0.0

    @property
    def ident_target(self) -> float:
        return self.nident / self.tlen if self.tlen else 0.0


HIT_COLUMNS = ["query", "db", "target", "desc", "pident", "alnlen", "nident", "gaps", "qstart", "qend", "tstart", "tend", "evalue",
               "bits", "qlen", "tlen", "qcov", "tcov", "ident_query", "ident_target", "win", "qaln", "taln"]


def annotate_windows(h: Hit, windows: Sequence[int]) -> Hit:
    h.win = {w: window_best_in_alignment(h.qaln, h.taln, w)[0] for w in windows}
    return h


def write_hits(path: Path, hits: Iterable[Hit]) -> int:
    n = 0
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh, delimiter="\t", lineterminator="\n")
        wr.writerow(HIT_COLUMNS)
        for h in hits:
            wr.writerow([h.query, h.db, h.target, h.desc.replace("\t", " ")[:200], f"{h.pident:.3f}", h.alnlen, h.nident, h.gaps, h.qstart,
                         h.qend, h.tstart, h.tend, f"{h.evalue:.3g}", f"{h.bits:.1f}", h.qlen, h.tlen, f"{h.qcov:.4f}", f"{h.tcov:.4f}",
                         f"{h.ident_query:.4f}", f"{h.ident_target:.4f}", ";".join(f"{k}:{v}" for k, v in sorted(h.win.items())), h.qaln, h.taln])
            n += 1
    return n


def read_hits(path: Path) -> list[Hit]:
    out: list[Hit] = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            win = {int(a): int(b) for a, b in (kv.split(":") for kv in r["win"].split(";") if kv)}
            out.append(Hit(r["query"], r["db"], r["target"], r["desc"], float(r["pident"]), int(r["alnlen"]), int(r["nident"]), int(r["gaps"]),
                           int(r["qstart"]), int(r["qend"]), int(r["tstart"]), int(r["tend"]), float(r["evalue"]), float(r["bits"]),
                           int(r["qlen"]), int(r["tlen"]), r["qaln"], r["taln"], win))
    return out


# ================================================================================================== tool wrappers
class SearchFailure(RuntimeError):
    def __init__(self, msg: str, returncode: int | None = None, stderr_tail: str = ""):
        super().__init__(msg)
        self.returncode = returncode
        self.stderr_tail = stderr_tail


def _run(cmd: Sequence[str], *, log: Path | None = None, env: Mapping[str, str] | None = None) -> tuple[int, str, float]:
    t0 = time.time()
    e = dict(os.environ)
    if env:
        e.update(env)
    cp = subprocess.run(list(cmd), capture_output=True, text=True, env=e)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as fh:
            fh.write("$ " + " ".join(cmd) + f"\n[exit {cp.returncode}] {time.time() - t0:.1f}s\n")
            fh.write(cp.stdout[-4000:] + cp.stderr[-4000:] + "\n")
    return cp.returncode, cp.stderr[-600:], time.time() - t0


def write_fasta(path: Path, seqs: Mapping[str, str]) -> None:
    with open(path, "w") as fh:
        for k, s in seqs.items():
            fh.write(f">{k}\n{s}\n")


def tool_version(cmd: Sequence[str]) -> str:
    try:
        cp = subprocess.run(list(cmd), capture_output=True, text=True, timeout=60)
        return (cp.stdout + cp.stderr).strip().splitlines()[0][:120] if (cp.stdout + cp.stderr).strip() else "unknown"
    except Exception as ex:                     # noqa: BLE001
        return f"unavailable: {ex!r}"


MMSEQS_FIELDS = "query,target,pident,alnlen,nident,gapopen,qstart,qend,tstart,tend,evalue,bits,qlen,tlen,qaln,taln,theader"


def run_mmseqs_search(mmseqs: str, queries: Mapping[str, str], db: str, *, work: Path, params: Mapping[str, Any], db_label: str,
                      windows: Sequence[int], threads: int = 4, log: Path | None = None) -> tuple[list[Hit], dict[str, Any]]:
    """MMseqs2 search of `queries` against the MMseqs2 database `db`; raises SearchFailure on any non-zero exit."""
    work.mkdir(parents=True, exist_ok=True)
    fa = work / "queries.fasta"
    write_fasta(fa, queries)
    qdb, res, tmp, out = work / "qdb", work / "res", work / "tmp", work / "hits.m8"
    tmp.mkdir(exist_ok=True)
    rc, err, t1 = _run([mmseqs, "createdb", str(fa), str(qdb), "--dbtype", "1", "-v", "1"], log=log)
    if rc != 0:
        raise SearchFailure("mmseqs createdb failed", rc, err)
    cmd = [mmseqs, "search", str(qdb), db, str(res), str(tmp), "-s", str(params["sensitivity"]), "-e", str(params["evalue"]),
           "--max-seqs", str(params["max_seqs"]), "-a", "--threads", str(threads), "-v", "1"] + list(params.get("extra_args", []))
    rc, err, t2 = _run(cmd, log=log)
    if rc != 0:
        raise SearchFailure("mmseqs search failed", rc, err)
    rc, err, t3 = _run([mmseqs, "convertalis", str(qdb), db, str(res), str(out), "--format-output", MMSEQS_FIELDS, "-v", "1"], log=log)
    if rc != 0:
        raise SearchFailure("mmseqs convertalis failed", rc, err)
    hits: list[Hit] = []
    with open(out) as fh:
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if len(f) < 17:
                continue
            q, t, pid, aln, nid, gop, qs, qe, ts, te, ev, bits, ql, tl, qa, ta = f[:16]
            nid_i, alnlen, gaps = count_identities(qa, ta)       # recomputed from the strings ('X' never identical)
            hits.append(annotate_windows(Hit(q, db_label, t, f[16], 100.0 * nid_i / alnlen if alnlen else 0.0, alnlen, nid_i, gaps, int(qs),
                                              int(qe), int(ts), int(te), float(ev), float(bits), int(ql), int(tl), qa, ta), windows))
    for p in (res, out):
        pass
    meta = {"tool": "mmseqs2", "version": tool_version([mmseqs, "version"]), "db": db, "params": dict(params), "n_hits": len(hits),
            "n_queries": len(queries), "elapsed_s": round(t1 + t2 + t3, 1), "threads": threads}
    return hits, meta


DIAMOND_FIELDS = ["qseqid", "sseqid", "pident", "length", "nident", "gaps", "qstart", "qend", "sstart", "send", "evalue", "bitscore",
                  "qlen", "slen", "qseq_gapped", "sseq_gapped", "stitle"]


def run_diamond_search(diamond: str, queries: Mapping[str, str], db: str, *, work: Path, params: Mapping[str, Any], db_label: str,
                       windows: Sequence[int], threads: int = 8, log: Path | None = None, tmpdir: Path | None = None
                       ) -> tuple[list[Hit], dict[str, Any]]:
    work.mkdir(parents=True, exist_ok=True)
    fa = work / "queries.fasta"
    write_fasta(fa, queries)
    out = work / "hits.tsv"
    td = tmpdir or (work / "tmp")
    td.mkdir(parents=True, exist_ok=True)
    cmd = [diamond, "blastp", "-q", str(fa), "-d", db, "-o", str(out), f"--{params['mode']}", "-e", str(params["evalue"]),
           "-k", str(params["max_target_seqs"]), "--max-hsps", "1", "--threads", str(threads), "-b", str(params["block_size"]),
           "-c", str(params.get("index_chunks", 4)), "--tmpdir", str(td), "--outfmt", "6"] + DIAMOND_FIELDS + list(params.get("extra_args", []))
    rc, err, t1 = _run(cmd, log=log)
    if rc != 0:
        raise SearchFailure("diamond blastp failed", rc, err)
    hits: list[Hit] = []
    with open(out) as fh:
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if len(f) < 17:
                continue
            q, t, pid, aln, nid, gaps, qs, qe, ts, te, ev, bits, ql, tl, qa, ta = f[:16]
            nid_i, alnlen, gaps_i = count_identities(qa, ta)
            hits.append(annotate_windows(Hit(q, db_label, t, f[16], 100.0 * nid_i / alnlen if alnlen else 0.0, alnlen, nid_i, gaps_i, int(qs),
                                              int(qe), int(ts), int(te), float(ev), float(bits), int(ql), int(tl), qa, ta), windows))
    meta = {"tool": "diamond", "version": tool_version([diamond, "version"]), "db": db, "params": dict(params), "n_hits": len(hits),
            "n_queries": len(queries), "elapsed_s": round(t1, 1), "threads": threads}
    return hits, meta


# ================================================================================================== sequence generators (fixtures)
NATURAL_AA_FREQ_FALLBACK = None   # real background frequencies are measured from Swiss-Prot (see background_composition.json)


def shuffled(seq: str, seed: int) -> str:
    r = random.Random(seed)
    s = list(seq)
    r.shuffle(s)
    return "".join(s)


def random_peptide(length: int, freqs: Mapping[str, float], seed: int) -> str:
    r = random.Random(seed)
    letters = list(freqs)
    w = [freqs[a] for a in letters]
    return "".join(r.choices(letters, weights=w, k=length))


def point_mutate(seq: str, n_mut: int, seed: int) -> str:
    r = random.Random(seed)
    pos = r.sample(range(len(seq)), n_mut)
    s = list(seq)
    for p in pos:
        s[p] = r.choice([a for a in AA if a != s[p]])
    return "".join(s)

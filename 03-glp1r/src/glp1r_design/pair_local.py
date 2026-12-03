"""Local-alignment view of the pairwise-identity constraint (docs/pairwise_identity_spec.md section 4).

Why. The organisers' own check of the similarity between a participant's submitted sequences (measure and threshold) is NOT public. The project owner asked for the
STRICTEST reading (2026-10-16): a pair of designs is incompatible when ANY of two views flags it --
  (i)  the union identity (global alignment / ungapped best offset, ``pair_identity.py``) exceeds the threshold, or
  (ii) the LOCAL-alignment view: an MMseqs2 all-vs-all search (``easy-search -s 8 --min-seq-id 0 -e 100000``, fields query,target,pident,alnlen,qcov,tcov) reports an
       alignment with identity >= the threshold whose coverage is >= ``min_coverage`` (0.5) on EITHER the query or the target side. A short shared window already counts:
       two designs that are 0.40 by the union measure can share a 23-residue window with 65 percent identity.

This module is the ranker's implementation of view (ii): the configuration, the tool call, a deterministic Biopython fallback and a lazy pair store. ``export.py`` re-derives
the same view with its OWN code (own tool call, own parser, own fallback) and does not import this module.

* ``mmseqs`` backend. Every call is a CANONICAL run: the unique sequences sorted lexicographically are written as ``>s00000`` ... and searched against themselves with
  ``--max-seqs max(300, n)`` (no hit is cut off by the default of 300 targets per query). ``pident`` is a percentage (divide by 100); a pair is "qualifying" when
  ``max(qcov, tcov) >= min_coverage``; the local identity of a pair is the largest ``pident`` of a qualifying alignment in either direction (0 = none). MMseqs2's prefilter
  depends slightly on the size of the database: a SMALLER database reports a superset of the hits of a larger one (measured: 17 of 3,058 pairs for 100 of 524 sequences;
  values never differ). The store therefore OR-merges every run (a pair keeps its largest local identity), and the ranker finally verifies each selected list in a run of
  exactly that list -- the run the export performs -- until no new conflict appears (``PairIdentity.verify_group``).
* ``biopython`` backend (tests and tool-less environments; NOT the production setting). A deterministic Smith-Waterman local alignment: BLOSUM62, gap of length k costs 11 + (k - 1),
  the alignment chosen lexicographically by (score, identical positions, fewest columns) through an integer encoding of the score (``K1*score + K2*identical - columns``), so
  the optimum is the same in every Biopython version; identity = identical / alignment columns, coverage = aligned span / sequence length (the larger of the two).
  It approximates MMseqs2 and is not identical to it.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

BACKENDS = ("mmseqs", "biopython")
LOCAL_KEYS = ("backend", "min_coverage", "sensitivity", "threads", "batch")
LOCAL_REQUIRED = ("backend", "min_coverage", "sensitivity")
LOCAL_DEFAULTS: dict[str, Any] = {"threads": 2, "batch": 256}
MMSEQS_FIELDS = "query,target,pident,alnlen,qcov,tcov"
MMSEQS_EVALUE = "100000"
MMSEQS_TIMEOUT_S = 900
COVERAGE_TOLERANCE = 1e-9
NOVELTY_CONFIG = Path("configs") / "novelty.yaml"          # tools.mmseqs names the binary (the project's MMseqs2)

_K1 = 1 << 20                                              # integer encoding of the lexicographic (score, identical, -columns) optimum of the fallback
_K2 = 1 << 10
_GAP_OPEN, _GAP_EXTEND = 11, 1


class LocalViewError(ValueError):
    """The local-alignment view is invalid, unavailable or failed (the constraint fails closed; the ranker turns this into a ConfigError, exit 2)."""


def _is_real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(float(v)) != float("inf")


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class LocalViewConfig:
    backend: str
    min_coverage: float
    sensitivity: float
    threads: int = LOCAL_DEFAULTS["threads"]
    batch: int = LOCAL_DEFAULTS["batch"]

    def as_dict(self) -> dict[str, Any]:
        return {"backend": self.backend, "min_coverage": self.min_coverage, "sensitivity": self.sensitivity, "threads": self.threads, "batch": self.batch}

    def describe(self) -> str:
        if self.backend == "mmseqs":
            return (f"MMseqs2 all-vs-all local alignment (easy-search -s {self.sensitivity:g} --min-seq-id 0 -e {MMSEQS_EVALUE}): identity >= the threshold with coverage >= "
                    f"{self.min_coverage:g} on the query or the target side")
        return (f"Biopython Smith-Waterman fallback (BLOSUM62, gap 11/1): identity >= the threshold with coverage >= {self.min_coverage:g} on either sequence "
                f"(approximates MMseqs2; not the production setting)")


def validate_local_view(lv: Any) -> list[str]:
    """Problems of ``selection.pairwise_identity.local_view`` (empty = valid). ``None`` disables the view explicitly; it is not an error here."""
    if lv is None:
        return []
    if not isinstance(lv, Mapping):
        return ["selection.pairwise_identity.local_view must be null (explicitly disabled) or a mapping with the keys backend, min_coverage, sensitivity"]
    problems: list[str] = []
    unknown, missing = sorted(set(map(str, lv)) - set(LOCAL_KEYS)), [k for k in LOCAL_REQUIRED if k not in lv]
    if unknown:
        problems.append(f"selection.pairwise_identity.local_view has unknown key(s) {unknown} (allowed: {list(LOCAL_KEYS)})")
    if missing:
        problems.append(f"selection.pairwise_identity.local_view lacks the key(s) {missing} (required: {list(LOCAL_REQUIRED)})")
    if "backend" in lv and lv["backend"] not in BACKENDS:
        problems.append(f"selection.pairwise_identity.local_view.backend must be one of {list(BACKENDS)}, got {lv['backend']!r}")
    if "min_coverage" in lv and not (_is_real(lv["min_coverage"]) and 0.0 < float(lv["min_coverage"]) <= 1.0):
        problems.append(f"selection.pairwise_identity.local_view.min_coverage must be a number in (0, 1], got {lv['min_coverage']!r}")
    if "sensitivity" in lv and not (_is_real(lv["sensitivity"]) and 1.0 <= float(lv["sensitivity"]) <= 8.5):
        problems.append(f"selection.pairwise_identity.local_view.sensitivity must be a number in [1, 8.5] (MMseqs2 -s), got {lv['sensitivity']!r}")
    if "threads" in lv and not (_is_int(lv["threads"]) and 1 <= lv["threads"] <= 64):
        problems.append("selection.pairwise_identity.local_view.threads must be an integer in [1, 64]")
    if "batch" in lv and not (_is_int(lv["batch"]) and 8 <= lv["batch"] <= 2000):
        problems.append("selection.pairwise_identity.local_view.batch must be an integer in [8, 2000] (candidates searched ahead of the greedy walk per MMseqs2 call)")
    return problems


def parse_local_view(lv: Any) -> LocalViewConfig | None:
    problems = validate_local_view(lv)
    if problems:
        raise LocalViewError("; ".join(problems))
    if lv is None:
        return None
    return LocalViewConfig(str(lv["backend"]), float(lv["min_coverage"]), float(lv["sensitivity"]),
                           int(lv.get("threads", LOCAL_DEFAULTS["threads"])), int(lv.get("batch", LOCAL_DEFAULTS["batch"])))


# --------------------------------------------------------------------------------------------- the tool


def resolve_mmseqs(root: Path | str) -> str:
    """Path of the project's MMseqs2 binary (``tools.mmseqs`` of <root>/configs/novelty.yaml, first token). Raises LocalViewError when it cannot be used."""
    import yaml

    p = Path(root) / NOVELTY_CONFIG
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        exe = str(data["tools"]["mmseqs"]).split()[0]
    except (OSError, KeyError, TypeError, IndexError, ValueError, yaml.YAMLError) as e:
        raise LocalViewError(f"local-alignment view: tools.mmseqs cannot be read from {NOVELTY_CONFIG} ({type(e).__name__})") from None
    if not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
        raise LocalViewError(f"local-alignment view: the MMseqs2 binary named in {NOVELTY_CONFIG} is not an executable file ({exe}); the constraint fails closed")
    return exe


def tool_version(exe: str) -> str:
    try:
        cp = subprocess.run([exe, "version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        raise LocalViewError(f"local-alignment view: `{Path(exe).name} version` failed ({type(e).__name__})") from None
    if cp.returncode != 0 or not cp.stdout.strip():
        raise LocalViewError(f"local-alignment view: `{Path(exe).name} version` exited with code {cp.returncode}")
    return cp.stdout.strip().splitlines()[0]


def canonical_fasta(seqs: Iterable[str]) -> tuple[list[str], str]:
    """(unique sequences sorted lexicographically, FASTA text with the names s00000, s00001, ... in that order): the exact input of every MMseqs2 run."""
    uniq = sorted(set(seqs))
    return uniq, "".join(f">s{k:05d}\n{s}\n" for k, s in enumerate(uniq))


def parse_mmseqs_hits(text: str, uniq: Sequence[str], min_coverage: float, self_seen: set[int] | None = None) -> dict[tuple[str, str], float]:
    """{(seq_a, seq_b) with seq_a < seq_b: largest identity (fraction) of a qualifying alignment in either direction} from the easy-search table. A malformed line is an error.
    ``self_seen`` (optional) collects the indices of the sequences that report an alignment with themselves."""
    out: dict[tuple[str, str], float] = {}
    for ln_no, ln in enumerate(text.splitlines(), start=1):
        if not ln.strip():
            continue
        f = ln.split("\t")
        if len(f) < 6:
            raise LocalViewError(f"local-alignment view: MMseqs2 output line {ln_no} has {len(f)} fields, expected 6")
        try:
            qi, ti = int(f[0][1:]), int(f[1][1:])
            ident, qcov, tcov = float(f[2]) / 100.0, float(f[4]), float(f[5])
            if not (f[0].startswith("s") and f[1].startswith("s") and 0 <= qi < len(uniq) and 0 <= ti < len(uniq)):
                raise ValueError
        except ValueError:
            raise LocalViewError(f"local-alignment view: MMseqs2 output line {ln_no} is not in the expected format") from None
        if qi == ti:
            if self_seen is not None:
                self_seen.add(qi)
            continue
        if max(qcov, tcov) + COVERAGE_TOLERANCE < min_coverage:
            continue
        a, b = uniq[qi], uniq[ti]
        k = (a, b) if a < b else (b, a)
        if ident > out.get(k, 0.0):
            out[k] = ident
    return out


MIN_SELF_HIT_FRACTION = 0.5       # a working search reports each sequence's alignment with itself (measured: 1 of 9,600 real candidate sequences has none)


def check_self_hits(n_seen: int, n_sequences: int) -> None:
    """Fail closed on an empty or truncated result table: an exit code 0 with (almost) no self alignments means the search did not run properly, and the absence of hits would be
    read as 'no similar pair'. A handful of sequences without a self hit (tantan masking of a low-complexity sequence) is tolerated."""
    if n_sequences >= 2 and n_seen < max(1, int(math.ceil(MIN_SELF_HIT_FRACTION * n_sequences))):
        raise LocalViewError(f"local-alignment view: the MMseqs2 result reports the alignment of only {n_seen} of {n_sequences} sequences with themselves (an empty or truncated table); "
                             "the constraint fails closed")


def run_mmseqs(exe: str, seqs: Iterable[str], cfg: LocalViewConfig, *, timeout_s: float = MMSEQS_TIMEOUT_S) -> dict[tuple[str, str], float]:
    """One canonical all-vs-all run over the unique ``seqs``; returns the qualifying local identities per unordered pair of sequences (module docstring)."""
    uniq, fasta = canonical_fasta(seqs)
    if len(uniq) < 2:
        return {}
    td = tempfile.mkdtemp(prefix="glp1r_pairwise_")
    try:
        os.chmod(td, 0o700)
        fa, res, tmp = os.path.join(td, "in.fa"), os.path.join(td, "res.m8"), os.path.join(td, "tmp")
        with open(fa, "w", encoding="ascii") as fh:
            fh.write(fasta)
        cmd = [exe, "easy-search", fa, fa, res, tmp, "-s", f"{cfg.sensitivity:g}", "--min-seq-id", "0", "-e", MMSEQS_EVALUE, "--format-output", MMSEQS_FIELDS,
               "--max-seqs", str(max(300, len(uniq))), "--threads", str(cfg.threads), "-v", "1"]
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            raise LocalViewError(f"local-alignment view: MMseqs2 did not finish within {timeout_s:g} s for {len(uniq)} sequences") from None
        except OSError as e:
            raise LocalViewError(f"local-alignment view: MMseqs2 could not be started ({type(e).__name__})") from None
        if cp.returncode != 0 or not os.path.exists(res):
            raise LocalViewError(f"local-alignment view: MMseqs2 failed (exit code {cp.returncode}): {(cp.stderr or cp.stdout or '').strip()[-300:]}")
        with open(res, encoding="ascii") as fh:
            seen: set[int] = set()
            hits = parse_mmseqs_hits(fh.read(), uniq, cfg.min_coverage, seen)
        check_self_hits(len(seen), len(uniq))
        return hits
    finally:
        shutil.rmtree(td, ignore_errors=True)


# --------------------------------------------------------------------------------------------- the Biopython fallback

_BIO_ALIGNER = None


def _bio_aligner():
    global _BIO_ALIGNER
    if _BIO_ALIGNER is None:
        from Bio import Align
        from Bio.Align import substitution_matrices as sm

        b62 = sm.load("BLOSUM62")
        letters = "ACDEFGHIKLMNPQRSTVWY"
        arr = sm.Array(alphabet=letters, dims=2)
        for a in letters:
            for b in letters:
                arr[a, b] = _K1 * b62[a, b] + (_K2 if a == b else 0) - 1
        al = Align.PairwiseAligner()
        al.mode = "local"
        al.substitution_matrix = arr
        al.open_gap_score, al.extend_gap_score = -(_K1 * _GAP_OPEN + 1), -(_K1 * _GAP_EXTEND + 1)
        _BIO_ALIGNER = al
    return _BIO_ALIGNER


def bio_local_stats(a: str, b: str) -> tuple[float, float, int, int] | None:
    """(identity, coverage, identical positions, alignment columns) of the lexicographically best local alignment of ``a`` and ``b`` (the pair is ordered canonically first, so
    the result is symmetric); ``None`` when there is no positive-scoring alignment. identity = identical / columns; coverage = max(span in a / len a, span in b / len b)."""
    if not a or not b:
        return None
    if a > b:
        a, b = b, a
    al = _bio_aligner()
    score = al.score(a, b)
    if score <= 0:
        return None
    v = int(round(score))
    cols = (-v) % _K2
    w = (v + cols) // _K2
    ident = w % (_K1 // _K2)
    if cols <= 0 or ident <= 0:
        return None
    aln = al.align(a, b)[0]
    (sa, ea), (sb, eb) = (int(aln.aligned[0][0][0]), int(aln.aligned[0][-1][1])), (int(aln.aligned[1][0][0]), int(aln.aligned[1][-1][1]))
    return ident / cols, max((ea - sa) / len(a), (eb - sb) / len(b)), ident, cols


def bio_local_identity(a: str, b: str, min_coverage: float) -> float:
    """Local identity of the pair when its alignment qualifies (coverage >= ``min_coverage``), else 0.0."""
    st = bio_local_stats(a, b)
    if st is None or st[1] + COVERAGE_TOLERANCE < min_coverage:
        return 0.0
    return float(st[0])


# --------------------------------------------------------------------------------------------- the pair store used by PairIdentity


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


@dataclass
class LocalStore:
    """Lazy store of local identities per unordered pair of sequences. ``covered(a, b)`` says whether the pair has been searched; ``value`` is its local identity (0.0 when the
    search reported no qualifying alignment). MMseqs2 runs cover all pairs of their database; the fallback computes single pairs."""
    cfg: LocalViewConfig
    exe: str | None = None
    version: str | None = None
    values: dict[tuple[str, str], float] = field(default_factory=dict)
    _runs: dict[str, set[int]] = field(default_factory=dict)
    _done: set[tuple[str, str]] = field(default_factory=set)
    n_runs: int = 0
    n_pairs_aligned: int = 0
    seconds: float = 0.0
    max_run_size: int = 0

    @property
    def batched(self) -> bool:
        return self.cfg.backend == "mmseqs"

    def covered(self, a: str, b: str) -> bool:
        if a == b:
            return True
        if self.batched:
            ra, rb = self._runs.get(a), self._runs.get(b)
            return bool(ra and rb and not ra.isdisjoint(rb))
        return _pair(a, b) in self._done

    def value(self, a: str, b: str) -> float:
        return self.values.get(_pair(a, b), 0.0)

    def run(self, seqs: Iterable[str]) -> dict[tuple[str, str], float]:
        """Search the unique ``seqs`` against each other (one MMseqs2 run) and merge the hits (largest identity per pair). Returns the hits of THIS run."""
        uniq = sorted(set(seqs))
        t0 = time.monotonic()
        hits = run_mmseqs(self.exe or "", uniq, self.cfg)
        self.seconds += time.monotonic() - t0
        self.n_runs += 1
        self.max_run_size = max(self.max_run_size, len(uniq))
        rid = self.n_runs
        for s in uniq:
            self._runs.setdefault(s, set()).add(rid)
        for k, v in hits.items():
            if v > self.values.get(k, 0.0):
                self.values[k] = v
        return hits

    def run_pairs(self, pairs: Iterable[tuple[str, str]]) -> None:
        """Fallback backend: align exactly these pairs (not yet done)."""
        t0 = time.monotonic()
        for a, b in pairs:
            k = _pair(a, b)
            if a == b or k in self._done:
                continue
            self._done.add(k)
            self.n_pairs_aligned += 1
            v = bio_local_identity(k[0], k[1], self.cfg.min_coverage)
            if v > 0:
                self.values[k] = v
        self.seconds += time.monotonic() - t0

    def as_work(self) -> dict[str, Any]:
        return {"backend": self.cfg.backend, "n_runs": self.n_runs, "max_run_size": self.max_run_size, "n_pairs_aligned": self.n_pairs_aligned,
                "n_pairs_with_qualifying_alignment": len(self.values), "seconds": round(self.seconds, 2)}


def make_store(cfg: LocalViewConfig, root: Path | str | None) -> LocalStore:
    """The store for a configured view. The MMseqs2 backend needs the binary (``tools.mmseqs`` of <root>/configs/novelty.yaml): an unavailable tool is an error (fail closed)."""
    if cfg.backend == "mmseqs":
        if root is None:
            raise LocalViewError("local-alignment view: the MMseqs2 backend needs the project root to find tools.mmseqs")
        exe = resolve_mmseqs(root)
        return LocalStore(cfg, exe, tool_version(exe))
    try:
        import Bio  # noqa: F401
        _bio_aligner()
    except Exception as e:                                  # noqa: BLE001
        raise LocalViewError(f"local-alignment view: the Biopython fallback is unavailable ({type(e).__name__})") from None
    return LocalStore(cfg, None, None)

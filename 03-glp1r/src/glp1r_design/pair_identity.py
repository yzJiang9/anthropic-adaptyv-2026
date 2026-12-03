"""Pairwise sequence identity among a participant's OWN submitted designs (docs/pairwise_identity_spec.md).

Why this module exists (user report 2026-10-16): the competition checks the similarity between the sequences one participant submits and they must satisfy a
condition. The organisers' public pages only say that designs must be unique; the actual threshold and the actual measure are NOT public. Everything here is
therefore a PROJECT CONVENTION: a configurable maximum pairwise identity (``selection.pairwise_identity`` in configs/ranking.yaml; default 0.40, the user's stated
rule "40 percent or below", chosen before looking at which candidates it admits) over a deliberately conservative measure. It is not the organisers' rule and
passing it proves nothing about the organisers' check.

The measure (``conservative_union``), for two designed chains a and b (mature form: no Met, no tag):

    pair_identity(a, b) = max(global_identity(a, b), ungapped_identity(a, b))

* ``global_identity`` = identical aligned positions in the optimal GLOBAL alignment (match +1, mismatch 0, every gap position -0.5, i.e. open = extend = -0.5)
  divided by max(len a, len b). Several alignments share the optimal score but differ in the number of identical positions (two gap positions can be traded
  for one more match at the same score); the identity uses the LARGEST number of identical positions among all optimal-score alignments. That tie rule is
  deterministic, symmetric in (a, b), independent of the order in which an aligner enumerates ties (and so of the Biopython version) and never understates the
  similarity. scripts/pair_identity_reference.py reports the first alignment Biopython happens to return, which is never larger (the spec quantifies the
  difference on the real candidate pool).
* ``ungapped_identity`` = best number of identical positions over diagonal offsets -3..+3 divided by min(len a, len b) (the convention of
  ``rank.sequence_clusters``).

STRICTEST VIEW (project owner's decision 2026-10-16: "follow the strictest, keep the redundancy of my sequences low"). A pair is INCOMPATIBLE when ANY of two views flags
it: (i) the union identity above exceeds the threshold, (ii) the LOCAL-alignment view (``pair_local.py``: an MMseqs2 all-vs-all search reports an alignment with identity >=
the threshold and coverage >= ``local_view.min_coverage`` on the query or the target side). ``local_view: null`` disables view (ii) explicitly. For the optimiser, the sensitivity
table and the priority table the two views are folded into ONE decision value, ``max(union, local + 2e-9)``: it exceeds ``threshold + 1e-9`` exactly when
``union > threshold`` (up to 1e-9) or ``local >= threshold`` (up to 1e-9), so every consumer of an identity matrix sees the strict rule; displayed identities use
``max(union, local)``.

BOUNDARY (user decision 2026-10-18, logged as ``adapt``: "below 40 percent", exactly 0.400 is NOT compatible). The optional key ``equal_is_incompatible`` (default false = the
first reading: an identity exactly equal to the threshold passes in the union view) makes the union view flag ``union >= threshold`` (up to 1e-9) like the local view. The decision value
then folds ``union + 2e-9`` as well, so ``max(union + 2e-9, local + 2e-9) > threshold + 1e-9`` is again the single test every consumer of an identity matrix applies.

The two component measures are also selectable (``global_alignment``, ``ungapped_best_offset``) so that the project owner can switch to the organisers' measure
once it is known; the default is the conservative union.

The Biopython aligner computes the optimal score with an integer encoding: match = 2K+1, mismatch = 0, gap position = -K with K = 2**16 (K exceeds any sequence
length used here), so score = K*(2*matches - gap_positions) + matches and the identical-position count is score mod K. The maximum of this score is exactly the
lexicographic optimum (best alignment score, then most identical positions). ``export.py`` re-derives the same quantity with its own pure-python dynamic
programme and does not import this module.
"""
from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import common, pair_local as PL

PAIRWISE_VERSION = "2.0.0"
MEASURES = ("conservative_union", "global_alignment", "ungapped_best_offset")
DEFAULT_MEASURE = "conservative_union"
LISTS = ("provisional", "final", "reserve", "exploratory")        # selection.pairwise_identity.applies_to
CONFIG_KEYS = ("max", "measure", "applies_to", "local_view")      # required (`local_view: null` disables the local-alignment view explicitly)
OPTIONAL_KEYS = ("external_sequences_file", "optimise", "equal_is_incompatible")
OPTIMISE_DEFAULTS: dict[str, Any] = {"enabled": True, "window": 300, "time_limit_s": 120.0, "priority_max_candidates": 2000, "priority_time_limit_s": 60.0,
                                     "sensitivity_time_limit_s": 10.0, "polish": False}
OPTIMISE_KEYS = tuple(OPTIMISE_DEFAULTS)
MAX_OFFSET = 3
TOLERANCE = 1e-9                  # floating-point noise never blocks: by default an identity k/n equal to the threshold passes (union view); with equal_is_incompatible it is flagged
LOCAL_EPS = 2 * TOLERANCE         # folds "local >= threshold" into the single decision value max(union, local + LOCAL_EPS) > threshold + TOLERANCE
_K = 1 << 16                      # integer encoding of the lexicographic (alignment score, identical positions) optimum
SENS_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CACHE_MAX_ENTRIES = 4_000_000
EXTERNAL_LABEL = "external:"      # label prefix of a teammate sequence in blocker texts (followed by the first 10 hex characters of its sha256)

MEASURE_DEFINITIONS = {
    "conservative_union": "max(global_alignment, ungapped_best_offset)",
    "global_alignment": "identical aligned positions of the optimal global alignment (match 1, mismatch 0, gap -0.5 per gap position; most identical positions among "
                        "optimal-score alignments) / max(len a, len b)",
    "ungapped_best_offset": "best identical-position count over diagonal offsets -3..+3 / min(len a, len b)",
}
ORGANISER_NOTE = ("The organisers' own check of the similarity between a participant's submitted sequences (threshold and measure) is NOT public; this limit is a project "
                  "convention taken from the project owner's statement that identity should be 40 percent or below, over a deliberately conservative measure. Passing it does "
                  "not establish that the organisers' check will pass.")


class PairwiseConfigError(ValueError):
    """selection.pairwise_identity is missing or invalid."""


# --------------------------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class PairwiseConfig:
    max: float | None                   # None = the constraint is explicitly disabled
    measure: str
    applies_to: tuple[str, ...]
    external_sequences_file: str | None = None
    optimise: Mapping[str, Any] = field(default_factory=lambda: dict(OPTIMISE_DEFAULTS))
    local_view: PL.LocalViewConfig | None = None
    equal_is_incompatible: bool = False             # union view: an identity exactly equal to ``max`` is incompatible ("below 40 percent", user decision 2026-10-18); default: it passes

    @property
    def enabled(self) -> bool:
        return self.max is not None

    @property
    def local_enabled(self) -> bool:
        return self.max is not None and self.local_view is not None

    def applies(self, lst: str) -> bool:
        return self.enabled and lst in self.applies_to

    def as_dict(self) -> dict[str, Any]:
        return {"max": self.max, "measure": self.measure, "applies_to": list(self.applies_to), "external_sequences_file": self.external_sequences_file,
                "optimise": dict(self.optimise), "local_view": None if self.local_view is None else self.local_view.as_dict(),
                "equal_is_incompatible": bool(self.equal_is_incompatible)}


def _is_real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_config(selection: Mapping[str, Any] | None) -> list[str]:
    """Problems of ``selection.pairwise_identity`` (empty = valid). The key is REQUIRED: a missing key must never silently mean "no constraint"; ``max: null`` disables
    the constraint explicitly (a warning is then written into the ranking report and the readiness file)."""
    if not isinstance(selection, Mapping):
        return ["selection block missing"]
    if "pairwise_identity" not in selection:
        return ["selection.pairwise_identity is required (configs/ranking.yaml: {max: 0.40, measure: conservative_union, applies_to: [provisional, final, reserve, exploratory], "
                "local_view: {backend: mmseqs, min_coverage: 0.5, sensitivity: 8}}; `max: null` disables the constraint explicitly)"]
    pw = selection["pairwise_identity"]
    if not isinstance(pw, Mapping):
        return ["selection.pairwise_identity must be a mapping with the keys max, measure, applies_to, local_view"]
    problems: list[str] = []
    allowed = set(CONFIG_KEYS) | set(OPTIONAL_KEYS)
    unknown, missing = sorted(set(map(str, pw)) - allowed), [k for k in CONFIG_KEYS if k not in pw]
    if unknown:
        problems.append(f"selection.pairwise_identity has unknown key(s) {unknown} (allowed: {sorted(allowed)})")
    if missing:
        problems.append(f"selection.pairwise_identity lacks the key(s) {missing} (all of {list(CONFIG_KEYS)} are required; `max: null` disables the constraint and "
                        f"`local_view: null` the local-alignment view explicitly)")
    if "max" in pw and pw["max"] is not None and not (_is_real(pw["max"]) and 0.0 < float(pw["max"]) <= 1.0):
        problems.append(f"selection.pairwise_identity.max must be null (explicitly disabled) or a number in (0, 1], got {pw['max']!r}")
    if "measure" in pw and pw["measure"] not in MEASURES:
        problems.append(f"selection.pairwise_identity.measure must be one of {list(MEASURES)}, got {pw['measure']!r}")
    if "applies_to" in pw:
        at = pw["applies_to"]
        if not (isinstance(at, list) and at and all(isinstance(x, str) for x in at)):
            problems.append(f"selection.pairwise_identity.applies_to must be a non-empty list of {list(LISTS)}")
        else:
            bad = sorted(set(at) - set(LISTS))
            if bad:
                problems.append(f"selection.pairwise_identity.applies_to lists unknown list(s) {bad} (known: {list(LISTS)})")
            if len(set(at)) != len(at):
                problems.append("selection.pairwise_identity.applies_to repeats a list")
    if "local_view" in pw:
        problems += PL.validate_local_view(pw["local_view"])
    ext = pw.get("external_sequences_file")
    if "external_sequences_file" in pw and ext is not None and not (isinstance(ext, str) and ext.strip()):
        problems.append("selection.pairwise_identity.external_sequences_file must be null or a non-empty path string (relative to the project root)")
    if "equal_is_incompatible" in pw and not isinstance(pw["equal_is_incompatible"], bool):
        problems.append(f"selection.pairwise_identity.equal_is_incompatible must be true or false, got {pw['equal_is_incompatible']!r}")
    opt = pw.get("optimise")
    if "optimise" in pw:
        if not isinstance(opt, Mapping):
            problems.append(f"selection.pairwise_identity.optimise must be a mapping with keys from {list(OPTIMISE_KEYS)}")
        else:
            bad = sorted(set(map(str, opt)) - set(OPTIMISE_KEYS))
            if bad:
                problems.append(f"selection.pairwise_identity.optimise has unknown key(s) {bad} (allowed: {list(OPTIMISE_KEYS)})")
            if "enabled" in opt and not isinstance(opt["enabled"], bool):
                problems.append("selection.pairwise_identity.optimise.enabled must be true or false")
            if "polish" in opt and not isinstance(opt["polish"], bool):
                problems.append("selection.pairwise_identity.optimise.polish must be true or false")
            if "window" in opt and not (_is_int(opt["window"]) and 2 <= opt["window"] <= 5000):
                problems.append("selection.pairwise_identity.optimise.window must be an integer in [2, 5000]")
            for k in ("time_limit_s", "priority_time_limit_s", "sensitivity_time_limit_s"):
                if k in opt and not (_is_real(opt[k]) and float(opt[k]) >= 0):
                    problems.append(f"selection.pairwise_identity.optimise.{k} must be a number >= 0 (seconds of wall-clock)")
            if "priority_max_candidates" in opt and not (_is_int(opt["priority_max_candidates"]) and opt["priority_max_candidates"] >= 0):
                problems.append("selection.pairwise_identity.optimise.priority_max_candidates must be an integer >= 0")
    return problems


def parse_config(selection: Mapping[str, Any]) -> PairwiseConfig:
    problems = validate_config(selection)
    if problems:
        raise PairwiseConfigError("; ".join(problems))
    pw = selection["pairwise_identity"]
    mx = None if pw["max"] is None else float(pw["max"])
    opt = dict(OPTIMISE_DEFAULTS) | {k: v for k, v in dict(pw.get("optimise") or {}).items()}
    opt["time_limit_s"], opt["priority_time_limit_s"], opt["sensitivity_time_limit_s"] = (float(opt[k]) for k in ("time_limit_s", "priority_time_limit_s", "sensitivity_time_limit_s"))
    ext = pw.get("external_sequences_file")
    return PairwiseConfig(mx, str(pw["measure"]), tuple(pw["applies_to"]), None if ext is None else str(ext).strip(), opt, PL.parse_local_view(pw["local_view"]),
                          bool(pw.get("equal_is_incompatible", False)))


def disabled_warning() -> str:
    return ("PAIRWISE IDENTITY CONSTRAINT DISABLED (selection.pairwise_identity.max is null): the selected lists may contain highly similar sequences. "
            "The organisers check the similarity between a participant's own submitted sequences; their rule is not public.")


def local_disabled_warning() -> str:
    return ("LOCAL-ALIGNMENT VIEW DISABLED (selection.pairwise_identity.local_view is null): only the union identity (global alignment / ungapped best offset) is enforced; "
            "two designs that share a short, highly identical window are not excluded. A local-alignment tool (BLAST, MMseqs2) would flag such pairs.")


def views_description(cfg: "PairwiseConfig") -> list[dict[str, Any]]:
    """The views a pair is checked with, for ranking_report.json and readiness.json."""
    if not cfg.enabled:
        return []
    thr = cfg.max
    out = [{"view": "union_identity", "measure": cfg.measure, "definition": MEASURE_DEFINITIONS[cfg.measure],
            "flags_when": (f"identity >= {thr:g} (an identity equal to the threshold is incompatible)" if cfg.equal_is_incompatible
                           else f"identity > {thr:g} (an identity equal to the threshold passes)")}]
    if cfg.local_view is not None:
        out.append({"view": "local_alignment", "backend": cfg.local_view.backend, "min_coverage": cfg.local_view.min_coverage, "sensitivity": cfg.local_view.sensitivity,
                    "definition": cfg.local_view.describe(), "flags_when": f"local identity >= {thr:g} with coverage >= {cfg.local_view.min_coverage:g} on either side"})
    return out


# --------------------------------------------------------------------------------------------- external (teammate) sequences


@dataclass(frozen=True)
class ExternalSeqs:
    """Sequences already committed by teammates. Never exported or written anywhere except as counts and hashes."""
    seqs: tuple[str, ...] = ()
    file_sha256: str | None = None
    n_rows: int = 0                       # sequence rows read (before de-duplication)

    @property
    def n(self) -> int:
        return len(self.seqs)

    @property
    def hashes(self) -> tuple[str, ...]:
        return tuple(common.sha256_text(s) for s in self.seqs)

    def labels(self) -> list[str]:
        return [EXTERNAL_LABEL + h[:10] for h in self.hashes]


def _clean_sequence(raw: str) -> str:
    return "".join(raw.split()).upper().rstrip("*")


def parse_external_sequences(data: bytes) -> ExternalSeqs:
    """Sequences of a CSV (a ``sequence`` column; or one bare sequence per line) or FASTA file. Invalid content raises PairwiseConfigError naming the LINE numbers only
    (never the sequences)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise PairwiseConfigError(f"external sequences file is not valid UTF-8 ({e.reason})") from None
    lines = [(i, ln) for i, ln in enumerate(text.splitlines(), start=1) if ln.strip()]
    if not lines:
        raise PairwiseConfigError("external sequences file is empty")
    raw: list[tuple[int, str]] = []
    if lines[0][1].lstrip().startswith(">"):                              # FASTA
        cur: list[str] = []
        cur_line = 0
        for i, ln in lines:
            if ln.lstrip().startswith(">"):
                if cur:
                    raw.append((cur_line, "".join(cur)))
                cur, cur_line = [], i
            else:
                cur.append(ln)
        if cur:
            raw.append((cur_line, "".join(cur)))
    else:                                                                 # CSV with a sequence column, or bare one-per-line
        rows = list(csv.reader(io.StringIO(text)))
        first = [c.strip().lower() for c in rows[0]] if rows else []
        if "sequence" in first:
            col = first.index("sequence")
            for i, row in enumerate(rows[1:], start=2):
                if any(c.strip() for c in row):
                    if col >= len(row):
                        raise PairwiseConfigError(f"external sequences file: line {i} has no sequence column")
                    raw.append((i, row[col]))
        elif all(len(r) == 1 for r in rows if any(c.strip() for c in r)):
            raw = [(i, r[0]) for i, r in enumerate(rows, start=1) if r and r[0].strip()]
        else:
            raise PairwiseConfigError("external sequences file: a CSV needs a header with a `sequence` column (or contain one bare sequence per line, or be FASTA)")
    bad_lines, seqs = [], []
    for i, s in raw:
        c = _clean_sequence(s)
        if not c or set(c) - common.CANONICAL_AA:
            bad_lines.append(i)
        else:
            seqs.append(c)
    if bad_lines:
        raise PairwiseConfigError(f"external sequences file: line(s) {bad_lines[:10]} are empty or contain non-canonical residues")
    if not seqs:
        raise PairwiseConfigError("external sequences file holds no sequences")
    return ExternalSeqs(tuple(dict.fromkeys(seqs)), common.sha256_bytes(data), len(seqs))


def load_external_sequences(root: Path, rel_path: str | None) -> ExternalSeqs | None:
    """``None`` when the config key is null. A configured file that is missing or unreadable is an ERROR: a silently ignored teammate file would drop the constraint."""
    if rel_path is None:
        return None
    p = Path(rel_path)
    p = p if p.is_absolute() else Path(root) / p
    try:
        data = p.read_bytes()
    except OSError as e:
        raise PairwiseConfigError(f"selection.pairwise_identity.external_sequences_file {rel_path!r} cannot be read: {type(e).__name__}") from None
    return parse_external_sequences(data)


# --------------------------------------------------------------------------------------------- the measure


def ungapped_identity(a: str, b: str, max_offset: int = MAX_OFFSET) -> float:
    """Best identity over diagonal offsets -max_offset..+max_offset, divided by the shorter length."""
    if not a or not b:
        return 0.0
    best = 0
    for off in range(-max_offset, max_offset + 1):
        x, y = (a[off:], b) if off >= 0 else (a, b[-off:])
        n = min(len(x), len(y))
        if n > 0:
            best = max(best, sum(1 for k in range(n) if x[k] == y[k]))
    return best / min(len(a), len(b))


_ALIGNER = None


def _aligner():
    global _ALIGNER
    if _ALIGNER is None:
        from Bio import Align
        al = Align.PairwiseAligner()
        al.mode = "global"
        al.match_score, al.mismatch_score = 2 * _K + 1, 0
        al.open_gap_score = al.extend_gap_score = -_K
        _ALIGNER = al
    return _ALIGNER


def global_matches(a: str, b: str) -> int:
    """Identical aligned positions of the optimal global alignment; the largest count among the optimal-score alignments (module docstring)."""
    if not a or not b:
        return 0
    if max(len(a), len(b)) >= _K:
        raise ValueError(f"sequence of {max(len(a), len(b))} residues exceeds the supported length {_K - 1}")
    return int(round(_aligner().score(a, b))) % _K


def global_identity(a: str, b: str) -> float:
    return global_matches(a, b) / max(len(a), len(b)) if a and b else 0.0


def pair_identity(a: str, b: str, measure: str = DEFAULT_MEASURE) -> float:
    if measure == "ungapped_best_offset":
        return ungapped_identity(a, b)
    if measure == "global_alignment":
        return global_identity(a, b)
    if measure == "conservative_union":
        return max(global_identity(a, b), ungapped_identity(a, b))
    raise ValueError(f"unknown identity measure {measure!r} (known: {list(MEASURES)})")


def exceeds(value: float, threshold: float) -> bool:
    return value > threshold + TOLERANCE


# --------------------------------------------------------------------------------------------- cached, vectorised evaluation over an indexed list


class PairIdentity:
    """Cached pairwise identity among an indexed list of sequences (the ranker's candidate rows) and, optionally, a fixed set of external sequences (teammates). The ungapped
    component is vectorised over many partners at once; the global component is one aligner call per pair. Values are cached by (sequence hash, sequence hash), symmetric, so the
    many lists of one ranking (exploratory, provisional, final, reserve, sensitivity table, weight-perturbation draws) share every computed pair. Only pairs that are tested are
    computed.

    Views. ``union`` is the identity measure of ``measure``; ``local`` is the local-alignment identity of ``pair_local`` (0.0 = no qualifying alignment; always 0.0 and never
    searched when no ``local`` store is given). ``decision`` = ``max(union, local + LOCAL_EPS)`` (local > 0 only): it exceeds ``threshold + TOLERANCE`` exactly when the strict rule
    flags the pair; ``display`` = ``max(union, local)`` (what reports show). With an MMseqs2 store, the pairs a walk needs are searched in batches: the first request of a candidate
    searches it TOGETHER WITH the next ``batch`` candidates of the walk order (``begin_walk``) and all the members it is compared with, so a long greedy walk costs one search per
    ``batch`` candidates and not one per candidate."""

    def __init__(self, seqs: Sequence[str], measure: str = DEFAULT_MEASURE, max_offset: int = MAX_OFFSET, max_cache: int = CACHE_MAX_ENTRIES,
                 external: Sequence[str] = (), local: "PL.LocalStore | None" = None, union_eq: bool = False):
        if measure not in MEASURES:
            raise ValueError(f"unknown identity measure {measure!r} (known: {list(MEASURES)})")
        self.seqs = [str(s) for s in seqs]
        self.external = [str(s) for s in external]
        self.measure = measure
        self.max_offset = int(max_offset)
        self.max_cache = int(max_cache)
        self.local = local
        self.union_eq = bool(union_eq)       # union view: an identity equal to the threshold is incompatible (decision value gets the same LOCAL_EPS offset as the local view)
        n = len(self.seqs)
        self.hash = [common.sha256_text(s)[:20] for s in self.seqs]
        self.ext_hash = [common.sha256_text(s) for s in self.external]
        self.len = np.array([len(s) for s in self.seqs], dtype=np.int64)
        width = int(self.len.max()) if n else 1
        self._enc = np.full((n, max(width, 1)), -1, dtype=np.int32)
        for i, s in enumerate(self.seqs):
            if s:
                self._enc[i, :len(s)] = [ord(c) for c in s]
        self._u: dict[tuple[str, str], float] = {}
        self._g: dict[tuple[str, str], float] = {}
        self._walk: list[int] = []
        self._walk_pos: dict[int, int] = {}
        self.n_global_calls = 0
        self.n_pairs_evaluated = 0

    def __len__(self) -> int:
        return len(self.seqs)

    @property
    def n_external(self) -> int:
        return len(self.external)

    def label(self, ref: int, ids: Sequence[str] | None = None) -> str:
        """Text for a member reference: a candidate index (``ids[ref]`` when given) or an external sequence (negative reference -(k+1))."""
        if ref < 0:
            return EXTERNAL_LABEL + self.ext_hash[-ref - 1][:10]
        return str(ids[ref]) if ids is not None else str(ref)

    def _key(self, i: int, j: int) -> tuple[str, str]:
        hi, hj = self.hash[i], self.hash[j]
        return (hi, hj) if hi <= hj else (hj, hi)

    def _trim(self) -> None:
        if len(self._u) + len(self._g) > self.max_cache:
            self._u.clear()
            self._g.clear()

    def _ungapped_vs(self, a_idx: int, B: np.ndarray, lens_b: np.ndarray, len_a: int) -> np.ndarray:
        a = self._enc[a_idx]
        width = max(self._enc.shape[1], B.shape[1])
        if a.shape[0] < width:
            a = np.concatenate([a, np.full(width - a.shape[0], -1, dtype=a.dtype)])
        if B.shape[1] < width:
            B = np.concatenate([B, np.full((B.shape[0], width - B.shape[1]), -1, dtype=B.dtype)], axis=1)
        best = np.zeros(B.shape[0])
        for off in range(-self.max_offset, self.max_offset + 1):
            x, y = (a[off:], B[:, :width - off]) if off >= 0 else (a[:width + off], B[:, -off:])
            w = min(x.shape[0], y.shape[1])
            if w <= 0:
                continue
            match = ((y[:, :w] == x[None, :w]) & (x[None, :w] >= 0)).sum(axis=1)
            best = np.maximum(best, match)
        denom = np.minimum(len_a, lens_b)
        return np.where(denom > 0, best / np.maximum(denom, 1), 0.0)

    def ungapped_many(self, i: int, idx: Sequence[int]) -> np.ndarray:
        idx = np.asarray(list(idx), dtype=np.int64)
        out = np.zeros(len(idx))
        if not len(idx):
            return out
        keys = [self._key(i, int(j)) for j in idx]
        have = {p: self._u[k] for p, k in enumerate(keys) if k in self._u}       # read BEFORE the cache may be trimmed (a trim clears values still needed here)
        miss = [p for p in range(len(keys)) if p not in have]
        if miss:
            self._trim()
            sub = idx[miss]
            vals = self._ungapped_vs(i, self._enc[sub], self.len[sub], int(self.len[i]))
            for p, v in zip(miss, vals):
                have[p] = float(v)
                self._u[keys[p]] = float(v)
        for p in range(len(keys)):
            out[p] = have[p]
        return out

    def global_one(self, i: int, j: int) -> float:
        k = self._key(i, j)
        v = self._g.get(k)
        if v is None:
            self._trim()
            v = global_identity(self.seqs[i], self.seqs[j])
            self.n_global_calls += 1
            self._g[k] = v
        return v

    # ----------------------------------------------------------------------------------------- union view

    def _union(self, i: int, idx: Sequence[int]) -> np.ndarray:
        if self.measure == "ungapped_best_offset":
            return self.ungapped_many(i, idx)
        g = np.array([self.global_one(i, int(j)) for j in idx])
        if self.measure == "global_alignment":
            return g
        return np.maximum(g, self.ungapped_many(i, idx))

    def _external_union(self, i: int) -> np.ndarray:
        m = len(self.external)
        out = np.zeros(m)
        a = self.seqs[i]
        for k, e in enumerate(self.external):
            key = (self.hash[i], "x" + self.ext_hash[k][:20])
            v = self._g.get(key)
            if v is None:
                v = pair_identity(a, e, self.measure)
                self._g[key] = v
            out[k] = v
        return out

    # ----------------------------------------------------------------------------------------- local-alignment view

    def begin_walk(self, order: Sequence[int]) -> None:
        """Announce the candidates a greedy walk may ask about, in order (the next ``batch`` of them are searched together with the first one it needs)."""
        self._walk = [int(x) for x in order]
        self._walk_pos = {x: p for p, x in enumerate(self._walk)}

    def _local_ensure(self, i: int, idx: Sequence[int], with_external: bool) -> None:
        st = self.local
        a = self.seqs[i]
        partners = [self.seqs[int(j)] for j in idx] + (self.external if with_external else [])
        missing = [b for b in partners if not st.covered(a, b)]
        if not missing:
            return
        if st.batched:
            items = {a, *partners, *self.external}
            pos = self._walk_pos.get(i)
            if pos is not None:
                items.update(self.seqs[k] for k in self._walk[pos:pos + st.cfg.batch])
            st.run(items)
        else:
            st.run_pairs((a, b) for b in missing)

    def ensure_group(self, members: Sequence[int], with_external: bool = True) -> None:
        """Make sure every pair among ``members`` (and with the external sequences) has been searched: one MMseqs2 run over the group when anything is missing."""
        st = self.local
        if st is None:
            return
        mem = [self.seqs[int(m)] for m in members]
        need = any(not st.covered(mem[a], mem[b]) for a in range(len(mem)) for b in range(a + 1, len(mem)))
        if with_external and not need:
            need = any(not st.covered(m, e) for m in mem for e in self.external)
        if not need:
            return
        if st.batched:
            st.run(set(mem) | set(self.external))
        else:
            st.run_pairs([(mem[a], mem[b]) for a in range(len(mem)) for b in range(a + 1, len(mem))] + ([(m, e) for m in mem for e in self.external] if with_external else []))

    def _local(self, i: int, idx: Sequence[int]) -> np.ndarray:
        if self.local is None or not len(idx):
            return np.zeros(len(idx))
        self._local_ensure(i, idx, with_external=False)
        a = self.seqs[i]
        return np.array([self.local.value(a, self.seqs[int(j)]) for j in idx])

    def _external_local(self, i: int) -> np.ndarray:
        if self.local is None or not self.external:
            return np.zeros(len(self.external))
        self._local_ensure(i, (), with_external=True)
        a = self.seqs[i]
        return np.array([self.local.value(a, e) for e in self.external])

    # ----------------------------------------------------------------------------------------- combined access

    def combine(self, u: np.ndarray, l: np.ndarray, view: str) -> np.ndarray:
        """``union_decision``: the union view alone folded for the clique solver (``u`` plus LOCAL_EPS when an equal identity is incompatible). ``decision``: both views folded."""
        if view == "union":
            return u
        if view == "local":
            return l
        if view == "display":
            return np.maximum(u, l)
        ue = u + LOCAL_EPS if self.union_eq else u
        if view == "union_decision":
            return ue
        if view == "decision":
            return np.where(l > 0, np.maximum(ue, l + LOCAL_EPS), ue)
        raise ValueError(f"unknown view {view!r}")

    def views(self, i: int, idx: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """(union, local) identity of candidate ``i`` against every index in ``idx`` (an index equal to ``i`` is not special-cased: callers pass the OTHER members)."""
        idx = list(idx)
        self.n_pairs_evaluated += len(idx)
        return self._union(i, idx), self._local(i, idx)

    def values(self, i: int, idx: Sequence[int], view: str = "decision") -> np.ndarray:
        """Identity of candidate ``i`` against ``idx`` in the requested view: ``decision`` (the strict rule folded into one number), ``display``, ``union`` or ``local``."""
        u, l = self.views(i, idx)
        return self.combine(u, l, view)

    def value(self, i: int, j: int, view: str = "decision") -> float:
        return float(self.values(i, [j], view)[0])

    def external_views(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(union, local) identity of candidate ``i`` against every external (teammate) sequence; cached by hash like the candidate pairs."""
        if not self.external:
            return np.zeros(0), np.zeros(0)
        return self._external_union(i), self._external_local(i)

    def external_values(self, i: int, view: str = "decision") -> np.ndarray:
        u, l = self.external_views(i)
        return self.combine(u, l, view)

    def max_to_others(self, members: Sequence[int], view: str = "display") -> dict[int, float]:
        """Largest value of each member against the other members of the same list (a list of one member has no entry)."""
        mem = [int(m) for m in members]
        self.ensure_group(mem, with_external=False)
        out: dict[int, float] = {}
        for m in mem:
            others = [o for o in mem if o != m]
            if others:
                out[m] = float(self.values(m, others, view).max())
        return out

    def pair_values(self, members: Sequence[int], view: str = "display") -> np.ndarray:
        """Values of all unordered pairs among ``members`` (empty for fewer than two)."""
        mem = [int(m) for m in members]
        self.ensure_group(mem, with_external=False)
        vals: list[float] = []
        for a, m in enumerate(mem):
            rest = mem[a + 1:]
            if rest:
                vals += self.values(m, rest, view).tolist()
        return np.array(vals, dtype=float)

    def matrix(self, members: Sequence[int], view: str = "decision") -> np.ndarray:
        """Symmetric matrix of the view over ``members`` (zero diagonal)."""
        mem = [int(m) for m in members]
        self.ensure_group(mem, with_external=False)
        n = len(mem)
        M = np.zeros((n, n))
        for a in range(n):
            if a + 1 < n:
                v = self.values(mem[a], mem[a + 1:], view)
                M[a, a + 1:] = v
                M[a + 1:, a] = v
        return M

    def verify_group(self, members: Sequence[int]) -> int:
        """Re-search ``members`` (and the external sequences) in ONE run of exactly that set -- the run the export performs -- and merge the hits. MMseqs2 reports a superset of
        the hits for a smaller database, so a pair that a larger run missed can appear here. Returns the number of pairs whose local identity is NEW or HIGHER. A no-op (0) for the
        fallback backend, whose pair values do not depend on the batch."""
        st = self.local
        if st is None or not st.batched:
            return 0
        seqs = {self.seqs[int(m)] for m in members} | set(self.external)
        if len(seqs) < 2:
            return 0
        before = dict(st.values)
        st.run(seqs)
        return sum(1 for k, v in st.values.items() if v > before.get(k, 0.0))


class PairRule:
    """The selection rule: a candidate conflicts with a list member (or with an external sequence) when their STRICT identity flags the pair: union identity above
    ``threshold`` or local-alignment identity at or above it (view ``local``)."""

    def __init__(self, pi: PairIdentity, threshold: float):
        self.pi = pi
        self.threshold = float(threshold)

    def begin_walk(self, order: Sequence[int]) -> None:
        self.pi.begin_walk(order)

    def union_flag(self, u: np.ndarray | float) -> np.ndarray | bool:
        """The union view flags an identity above the threshold -- or at it, when ``pi.union_eq`` (equal_is_incompatible)."""
        t = self.threshold
        return (u > t - TOLERANCE) if self.pi.union_eq else (u > t + TOLERANCE)

    def flags(self, u: np.ndarray, l: np.ndarray) -> np.ndarray:
        """Boolean array: the pair conflicts (union above the threshold -- or at it with equal_is_incompatible --, or local at or above it)."""
        t = self.threshold
        return self.union_flag(u) | ((l > 0) & (l > t - TOLERANCE))

    @staticmethod
    def view_name(u_flag: bool, l_flag: bool) -> str:
        return "union+local" if (u_flag and l_flag) else ("local" if l_flag else "union")

    def conflicts(self, i: int, members: Sequence[int]) -> list[tuple[int, float, str]]:
        """[(member reference, displayed identity, flagging view)] of the members -- and external sequences, reference -(k+1) -- that conflict with candidate ``i``,
        largest displayed identity first (ties by reference). The view is ``union``, ``local`` or ``union+local``."""
        out: list[tuple[int, float, str]] = []
        t = self.threshold
        if len(members):
            mem = [int(m) for m in members]
            u, l = self.pi.views(i, mem)
            fl = self.flags(u, l)
            for k in np.where(fl)[0]:
                out.append((mem[k], float(max(u[k], l[k])), self.view_name(bool(self.union_flag(u[k])), bool(l[k] > 0 and l[k] > t - TOLERANCE))))
        if self.pi.n_external:
            eu, el = self.pi.external_views(i)
            fl = self.flags(eu, el)
            for k in np.where(fl)[0]:
                out.append((-(int(k) + 1), float(max(eu[k], el[k])), self.view_name(bool(self.union_flag(eu[k])), bool(el[k] > 0 and el[k] > t - TOLERANCE))))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def compatible(self, i: int, members: Sequence[int]) -> bool:
        return not self.conflicts(i, members)


# --------------------------------------------------------------------------------------------- summaries


def summarize_pairs(vals: np.ndarray, n_members: int, threshold: float | None, *, union: np.ndarray | None = None, local: np.ndarray | None = None,
                    union_eq: bool = False) -> dict[str, Any]:
    """Max / median / 90th percentile of the pairwise (displayed) identities of a list and the number of pairs the strict rule flags; null (never 0) when there is no pair.
    ``union`` / ``local`` (the same pairs in the two views; ``local=None`` = the local-alignment view is off) add the per-view maxima and the number of pairs each view flags."""
    n_pairs = int(len(vals))
    out: dict[str, Any] = {"n": int(n_members), "n_pairs": n_pairs}
    per_view = union is not None
    if n_pairs == 0:
        out |= {"max": None, "median": None, "p90": None, "n_pairs_above_threshold": None if threshold is None else 0}
        if per_view:
            out |= {"max_union": None, "max_local": None, "n_pairs_flagged_union": None if threshold is None else 0,
                    "n_pairs_flagged_local": None if (threshold is None or local is None) else 0}
        return out
    out |= {"max": round(float(vals.max()), 6), "median": round(float(np.median(vals)), 6), "p90": round(float(np.percentile(vals, 90)), 6)}
    if threshold is None:
        out["n_pairs_above_threshold"] = None
    else:
        u_ = union if per_view else vals
        fu = (u_ > threshold - TOLERANCE) if union_eq else (u_ > threshold + TOLERANCE)
        fl = (local > 0) & (local > threshold - TOLERANCE) if local is not None else np.zeros(n_pairs, dtype=bool)
        out["n_pairs_above_threshold"] = int((fu | fl).sum())
    if per_view:
        out |= {"max_union": round(float(union.max()), 6), "max_local": None if local is None else round(float(local.max()), 6),
                "n_pairs_flagged_union": None if threshold is None else int(((union > threshold - TOLERANCE) if union_eq else (union > threshold + TOLERANCE)).sum()),
                "n_pairs_flagged_local": None if (threshold is None or local is None) else int(((local > 0) & (local > threshold - TOLERANCE)).sum())}
    return out


def json_blockers(blockers: Iterable[tuple[str, float] | tuple[str, float, str]], list_name: str | None = None) -> str:
    """Compact JSON text of (label, identity[, view]) for ``rank_pair_blocked_by`` (at most the strongest three, largest identity first)."""
    items = []
    for b in blockers:
        it: dict[str, Any] = {"cand_id": b[0], "identity": round(float(b[1]), 4)}
        if len(b) > 2:
            it["view"] = b[2]
        items.append(it)
    if list_name is not None:
        items = [{"list": list_name} | it for it in items]
    return json.dumps(items, separators=(",", ":"))

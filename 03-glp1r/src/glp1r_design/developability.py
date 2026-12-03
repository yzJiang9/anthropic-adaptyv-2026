"""Sequence-level developability / liability scan (`dev_` ledger columns).

Scope and honesty
-----------------
* Everything here is a *sequence-level screening proxy*. It never predicts expression yield, solubility,
  stability, immunogenicity or activity, and it never edits a sequence: residues are only *listed*.
* Every severity and numeric cutoff below is a **screening convention** (see ``PARAM_DOC``); only the
  Kyte-Doolittle scale values and the pKa tables are published/tabulated reference data (the pKa table is copied
  from Biopython's ``IsoelectricPoint`` module and cross-checked against it in the tests).
* Optional per-residue flags let a caller exempt hydrophobic residues that contact the receptor from the
  hydrophobicity penalties (contact hydrophobics are function-bearing, exposed hydrophobics are the concern).
  Exempt liabilities are still listed (with ``exempt=True``) so reviewers see them; they just do not add to
  ``dev_penalty_load``.
* Positions are 1-based on the *designed* sequence (terminal scenarios such as a leading Met are not renumbered).

Public API: ``DevParams``, ``scan_sequence``, ``dev_columns``, ``scan_many``, ``net_charge``, ``isoelectric_point``,
``kd_profile``, ``load_params``.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, fields
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

SCAN_VERSION = "1.0.0"
SEVERITIES = ("info", "low", "medium", "high")
CANONICAL = "ACDEFGHIKLMNPQRSTVWY"

# Kyte & Doolittle (1982) J Mol Biol 157:105-132 hydropathy scale (published reference values).
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Ionisable-group pKa tables: copied from Biopython 1.88 ``Bio.SeqUtils.IsoelectricPoint`` (tabulated reference
# values; the test-suite compares this module's charge/pI with Biopython's implementation).
POSITIVE_PKA = {"Nterm": 7.5, "K": 10.0, "R": 12.0, "H": 5.98}
NEGATIVE_PKA = {"Cterm": 3.55, "D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
PKA_NTERM_SPECIFIC = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}
PKA_CTERM_SPECIFIC = {"D": 4.55, "E": 4.75}

# --------------------------------------------------------------------------------------------- parameters


@dataclass(frozen=True)
class DevParams:
    """Parameters of the scan. All are screening conventions unless ``PARAM_DOC`` says otherwise."""

    # accidental transmembrane-like segment: mean Kyte-Doolittle over a window (K&D proposed 19-residue windows
    # with a mean above 1.6 as the signature of a membrane-spanning segment; used here only as a flag)
    kd_window: int = 19
    kd_tm_threshold: float = 1.6
    # hydrophobic stretch: consecutive residues from `hydrophobic_residues`
    hydrophobic_residues: str = "ILVFMWC"
    hydrophobic_run_medium: int = 6
    hydrophobic_run_high: int = 8
    # low complexity: Shannon entropy (bits) of a sliding window (SEG-inspired, NOT the SEG algorithm)
    lc_window: int = 12
    lc_entropy_bits: float = 2.2
    # homopolymer runs
    homopolymer_low: int = 4
    homopolymer_medium: int = 5
    homopolymer_high: int = 6
    # charge / pI (net charge at `ph`, Henderson-Hasselbalch with the tabulated pKa)
    ph: float = 7.4
    charge_density_medium: float = 0.25
    charge_density_high: float = 0.35
    pi_low: float = 4.0
    pi_high: float = 10.5
    # composition outliers
    single_residue_fraction_medium: float = 0.25
    single_residue_fraction_high: float = 0.35
    gly_pro_fraction_medium: float = 0.35
    charged_fraction_medium: float = 0.50
    hydrophobic_fraction_medium: float = 0.45
    min_distinct_residue_types: int = 7
    composition_min_length: int = 20
    # penalty weights per severity (used for ``dev_penalty_load``; a convention, exposed with its sensitivity)
    weight_high: float = 1.0
    weight_medium: float = 0.5
    weight_low: float = 0.1
    weight_info: float = 0.0

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any] | None) -> "DevParams":
        if not m:
            return cls()
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(m) - set(known))
        if unknown:
            raise ValueError(f"unknown developability parameters: {unknown}; known: {sorted(known)}")
        kw: dict[str, Any] = {}
        for k, v in m.items():
            default = getattr(cls, k)
            if isinstance(default, bool):
                raise TypeError("no boolean developability parameters are defined")
            if isinstance(default, int):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v:
                    raise TypeError(f"developability parameter {k} must be an integer, got {v!r}")
                kw[k] = int(v)
            elif isinstance(default, float):
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise TypeError(f"developability parameter {k} must be numeric, got {v!r}")
                kw[k] = float(v)
            else:
                if not isinstance(v, str):
                    raise TypeError(f"developability parameter {k} must be a string, got {v!r}")
                kw[k] = v
        p = cls(**kw)
        p.validate()
        return p

    def validate(self) -> None:
        if self.kd_window < 3 or self.lc_window < 3:
            raise ValueError("windows must be >= 3")
        if not (self.hydrophobic_run_medium <= self.hydrophobic_run_high):
            raise ValueError("hydrophobic_run_medium must be <= hydrophobic_run_high")
        if not (self.homopolymer_low <= self.homopolymer_medium <= self.homopolymer_high):
            raise ValueError("homopolymer thresholds must be ordered low <= medium <= high")
        if not (self.charge_density_medium <= self.charge_density_high):
            raise ValueError("charge density thresholds must be ordered")
        if set(self.hydrophobic_residues) - set(CANONICAL):
            raise ValueError("hydrophobic_residues must be canonical one-letter codes")

    def weights(self) -> dict[str, float]:
        return {"high": self.weight_high, "medium": self.weight_medium, "low": self.weight_low, "info": self.weight_info}

    def hash(self) -> str:
        import hashlib

        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


PARAM_DOC: dict[str, tuple[str, str]] = {
    "kd_window / kd_tm_threshold": ("screening_convention",
                                    "Kyte & Doolittle (1982) proposed ~19-residue windows with mean hydropathy above 1.6 as a "
                                    "membrane-spanning signature; applied here only as a *flag*, and only when the sequence is "
                                    "at least one window long."),
    "hydrophobic_residues / hydrophobic_run_*": ("screening_convention",
                                                 "Strongly hydrophobic residues (ILVFMWC; Ala excluded as small/helix-compatible). "
                                                 "Runs of >=6 (medium) / >=8 (high) are listed."),
    "lc_window / lc_entropy_bits": ("screening_convention",
                                    "Shannon-entropy window in the spirit of SEG low-complexity masking (window 12, ~2.2 bits). "
                                    "Not the SEG algorithm; flags repeats/few-residue-type segments typical of idealised helices."),
    "homopolymer_*": ("screening_convention", "Identical-residue runs of >=4 (low), >=5 (medium), >=6 (high)."),
    "ph / charge_density_* / pi_*": ("screening_convention",
                                     "Net charge from Henderson-Hasselbalch with the Biopython pKa tables (free termini assumed: "
                                     "mature scenario). pH 7.4 is a convention; the assay buffer pH is unverified."),
    "composition thresholds": ("screening_convention",
                               "Fixed fractions (single residue, Gly+Pro, charged, hydrophobic, distinct residue types). No "
                               "natural-composition background is used."),
    "penalty weights": ("screening_convention",
                        "Severity weights for dev_penalty_load; liabilities are not independent (one residue can be flagged by "
                        "several rules), so the load is an ordinal proxy only."),
    "severity tables": ("screening_convention",
                        "NG/DG = high, NS = medium, DP = medium (acid conditions only), Met = medium, Trp = low, KR/RR = medium, "
                        "KK/RK = low, odd Cys = high. These follow commonly used liability tables but are NOT validated for this "
                        "assay or expression system."),
    "pKa table / Kyte-Doolittle scale": ("tabulated_reference",
                                         "Copied from Biopython 1.88 (IsoelectricPoint, ProtParamData.kd); cross-checked in tests."),
}


# --------------------------------------------------------------------------------------------- data classes


@dataclass(frozen=True)
class Liability:
    kind: str
    start: int
    end: int
    residues: str
    severity: str
    reason: str
    exempt: bool = False
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


@dataclass(frozen=True)
class ScanResult:
    sequence: str
    liabilities: tuple[Liability, ...]
    summary: dict[str, Any]
    params_hash: str

    def by_kind(self, kind: str) -> list[Liability]:
        return [x for x in self.liabilities if x.kind == kind]


# --------------------------------------------------------------------------------------------- numeric helpers


def _check_sequence(seq: str) -> str:
    if not isinstance(seq, str) or not seq:
        raise ValueError("empty sequence")
    bad = sorted(set(seq) - set(CANONICAL))
    if bad:
        raise ValueError("non-canonical residues (upper-case one-letter codes only): " + "".join(bad))
    return seq


def kd_profile(seq: str, window: int, mask: Iterable[int] | None = None) -> np.ndarray:
    """Mean Kyte-Doolittle hydropathy of every full window; ``mask`` positions (1-based) are made neutral
    (value min(KD, 0)), i.e. masking can only lower the profile."""
    _check_sequence(seq)
    kd = np.array([KYTE_DOOLITTLE[a] for a in seq], dtype=float)
    for p in (mask or ()):
        if 1 <= p <= len(seq):
            kd[p - 1] = min(kd[p - 1], 0.0)  # masking can only remove hydrophobic contribution, never add one
    if len(seq) < window:
        return np.array([])
    return np.convolve(kd, np.ones(window) / window, mode="valid")


def net_charge(seq: str, ph: float = 7.4) -> float:
    """Net charge at ``ph`` assuming free (mature) termini; same model as Biopython's ``charge_at_pH``."""
    _check_sequence(seq)
    pos = dict(POSITIVE_PKA)
    neg = dict(NEGATIVE_PKA)
    if seq[0] in PKA_NTERM_SPECIFIC:
        pos["Nterm"] = PKA_NTERM_SPECIFIC[seq[0]]
    if seq[-1] in PKA_CTERM_SPECIFIC:
        neg["Cterm"] = PKA_CTERM_SPECIFIC[seq[-1]]
    counts = {a: seq.count(a) for a in "KRHDECY"}
    counts["Nterm"] = 1
    counts["Cterm"] = 1
    q = 0.0
    for aa, pk in pos.items():
        q += counts[aa] / (10 ** (ph - pk) + 1.0)
    for aa, pk in neg.items():
        q -= counts[aa] / (10 ** (pk - ph) + 1.0)
    return q


def isoelectric_point(seq: str) -> float:
    """pH at which the net charge is zero (bisection to 1e-4 pH units)."""
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if net_charge(seq, mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-5:
            break
    return (lo + hi) / 2.0


def _entropy_bits_windows(seq: str, window: int) -> np.ndarray:
    """Shannon entropy (bits) for each full window."""
    n = len(seq)
    if n < window:
        return np.array([])
    idx = np.array([CANONICAL.index(a) for a in seq])
    onehot = np.zeros((n + 1, len(CANONICAL)), dtype=np.int32)
    onehot[np.arange(1, n + 1), idx] = 1
    cum = np.cumsum(onehot, axis=0)
    counts = cum[window:] - cum[:-window]          # (n-window+1, 20)
    p = counts / float(window)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(p > 0, p * np.log2(p), 0.0)
    return -term.sum(axis=1)


def _overlapping(pattern: str, seq: str) -> list[int]:
    return [m.start() + 1 for m in re.finditer(f"(?=({pattern}))", seq)]


def _merge_intervals(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


# --------------------------------------------------------------------------------------------- the scan


def scan_sequence(seq: str, params: DevParams | None = None,
                  residue_flags: Mapping[str, Iterable[int]] | None = None) -> ScanResult:
    """Scan one canonical sequence for sequence-level liabilities.

    ``residue_flags`` (all optional, 1-based positions of the designed chain):
      * ``receptor_contact`` - residues in contact with the receptor in the evaluated complex. Hydrophobic residues in
        this set are *exempt* from hydrophobic-stretch / TM-like / oxidation penalties (they stay listed).
      * ``exposed`` - residues exposed in the evaluated complex. If given, hydrophobic residues NOT in this set are not
        counted as exposed hydrophobics (buried hydrophobics are normal).
      * ``paired_cys`` - Cys positions known (from a structure) to form disulfides; these are not flagged as unpaired.
    """
    p = params or DevParams()
    seq = _check_sequence(seq)
    n = len(seq)
    flags = {k: {int(i) for i in v} for k, v in (residue_flags or {}).items()}
    unknown_flags = sorted(set(flags) - {"receptor_contact", "exposed", "paired_cys"})
    if unknown_flags:
        raise ValueError(f"unknown residue flag sets: {unknown_flags}")
    contact = flags.get("receptor_contact", set())
    exposed = flags.get("exposed")
    paired = flags.get("paired_cys", set())
    hydrophobic = set(p.hydrophobic_residues)

    def penalisable_hydrophobic(i: int) -> bool:  # i is 1-based
        a = seq[i - 1]
        if a not in hydrophobic:
            return False
        if i in contact:
            return False
        if exposed is not None and i not in exposed:
            return False
        return True

    items: list[Liability] = []

    # -- cysteines
    cys = [i + 1 for i, a in enumerate(seq) if a == "C"]
    unpaired_pool = [i for i in cys if i not in paired]
    if cys:
        if len(unpaired_pool) % 2 == 1:
            for i in unpaired_pool:
                items.append(Liability("unpaired_cys", i, i, "C", "high",
                                       f"{len(unpaired_pool)} Cys without a documented partner: an odd number cannot all be "
                                       "disulfide-paired (which Cys is unpaired is not known at sequence level)"))
        elif len(unpaired_pool) >= 2:
            for i in unpaired_pool:
                items.append(Liability("cys_pairing_unverified", i, i, "C", "low",
                                       f"{len(unpaired_pool)} Cys: pairing is possible but unverified (no structure-level "
                                       "disulfide check at sequence level)"))

    # -- N-glycosylation sequons (informational)
    for i in _overlapping(r"N[^P][ST]", seq):
        items.append(Liability("nglyc_sequon", i, i + 2, seq[i - 1:i + 2], "info",
                               "N-X-S/T sequon (X != P); informational: whether any glycosylation occurs in the assay "
                               "expression system is unverified"))

    # -- deamidation / isomerisation / acid-labile
    for motif, sev in (("NG", "high"), ("NS", "medium")):
        for i in _overlapping(motif, seq):
            items.append(Liability("deamidation", i, i + 1, motif, sev, f"{motif} motif: asparagine deamidation hot spot"))
    for i in _overlapping("DG", seq):
        items.append(Liability("isomerisation", i, i + 1, "DG", "high", "DG motif: aspartate isomerisation hot spot"))
    for i in _overlapping("DP", seq):
        items.append(Liability("acid_labile_dp", i, i + 1, "DP", "medium",
                               "Asp-Pro bond is acid-labile (relevant for low-pH handling; not for neutral assays)"))

    # -- oxidation (sequence-level only; exposure not assessed)
    for i, a in enumerate(seq, start=1):
        if a in "MW":
            sev = "medium" if a == "M" else "low"
            ex = i in contact
            items.append(Liability(f"oxidation_{a}", i, i, a, sev,
                                   f"{'Met' if a == 'M' else 'Trp'} is oxidation-prone (sequence-level only; solvent exposure "
                                   "not assessed)", exempt=ex,
                                   note="receptor-contact residue (retained by design; not penalised)" if ex else ""))

    # -- protease-prone dibasic sites
    for motif, sev in (("KR", "medium"), ("RR", "medium"), ("KK", "low"), ("RK", "low")):
        for i in _overlapping(motif, seq):
            items.append(Liability("dibasic_site", i, i + 1, motif, sev,
                                   f"{motif}: dibasic site prone to trypsin-like / prohormone-convertase-like cleavage"))

    # -- DPP-4-type N-terminal motifs (informational; scenario-specific)
    if n >= 2 and seq[1] in "PA":
        items.append(Liability("dpp4_nterminal", 1, 2, seq[:2], "info",
                               "mature scenario: residue 2 is Pro/Ala (DPP-4-type N-terminal dipeptide-cleavage motif); "
                               "informational, relevance to the assay medium is unverified", note="scenario=mature"))
    if n >= 1 and seq[0] in "PA":
        items.append(Liability("dpp4_nterminal", 1, 1, seq[:1], "info",
                               "met_extended scenario: the designed first residue would be position 2 (Pro/Ala): "
                               "DPP-4-type motif; informational", note="scenario=met_extended"))

    # -- hydrophobic stretches (contact hydrophobics exempt)
    max_run = 0
    i = 0
    while i < n:
        if seq[i] in hydrophobic:
            j = i
            while j + 1 < n and seq[j + 1] in hydrophobic:
                j += 1
            raw = j - i + 1
            max_run = max(max_run, raw)
            eff = sum(1 for k in range(i + 1, j + 2) if penalisable_hydrophobic(k))
            sev_raw = "high" if raw >= p.hydrophobic_run_high else "medium" if raw >= p.hydrophobic_run_medium else None
            if sev_raw is not None:
                sev_eff = "high" if eff >= p.hydrophobic_run_high else "medium" if eff >= p.hydrophobic_run_medium else None
                if sev_eff is not None:
                    items.append(Liability("hydrophobic_run", i + 1, j + 1, seq[i:j + 1], sev_eff,
                                           f"{eff} exposed non-contact hydrophobic residues in a {raw}-residue stretch"))
                else:
                    items.append(Liability("hydrophobic_run", i + 1, j + 1, seq[i:j + 1], sev_raw,
                                           f"{raw}-residue hydrophobic stretch, but only {eff} are exposed non-contact residues",
                                           exempt=True, note="driven by receptor-contact / buried residues (not penalised)"))
            i = j + 1
        else:
            i += 1

    # -- accidental transmembrane-like window
    prof = kd_profile(seq, p.kd_window)
    max_kd = float(prof.max()) if prof.size else float("nan")
    window_used = p.kd_window if prof.size else n
    if not prof.size:  # shorter than one window: report whole-sequence mean, never flag as TM-like
        max_kd = float(np.mean([KYTE_DOOLITTLE[a] for a in seq]))
    tm_like = False
    if prof.size and max_kd >= p.kd_tm_threshold:
        masked_pos = [k for k in range(1, n + 1) if seq[k - 1] in hydrophobic and not penalisable_hydrophobic(k)]
        mprof = kd_profile(seq, p.kd_window, mask=masked_pos)
        # report every maximal run of windows over threshold as one segment
        over = np.where(prof >= p.kd_tm_threshold)[0]
        segs = _merge_intervals([(int(w) + 1, int(w) + p.kd_window) for w in over])
        for s, e in segs:
            wins = [w for w in over if s <= w + 1 and w + p.kd_window <= e]
            masked_over = any(mprof[w] >= p.kd_tm_threshold for w in wins)
            if masked_over:
                tm_like = True
                items.append(Liability("tm_like_segment", s, e, seq[s - 1:e], "high",
                                       f"{p.kd_window}-residue Kyte-Doolittle window mean >= {p.kd_tm_threshold} "
                                       "(accidental membrane-spanning-like segment)"))
            else:
                items.append(Liability("tm_like_segment", s, e, seq[s - 1:e], "high",
                                       f"{p.kd_window}-residue window mean >= {p.kd_tm_threshold} only because of receptor-"
                                       "contact/buried hydrophobic residues", exempt=True,
                                       note="driven by receptor-contact / buried residues (not penalised)"))

    # -- low complexity
    ent = _entropy_bits_windows(seq, p.lc_window)
    lc_cov = 0.0
    if ent.size:
        low = np.where(ent < p.lc_entropy_bits)[0]
        segs = _merge_intervals([(int(w) + 1, int(w) + p.lc_window) for w in low])
        covered = sum(e - s + 1 for s, e in segs)
        lc_cov = covered / n
        for s, e in segs:
            items.append(Liability("low_complexity", s, e, seq[s - 1:e], "medium",
                                   f"Shannon entropy < {p.lc_entropy_bits} bits in a {p.lc_window}-residue window "
                                   "(repeat / few residue types)"))

    # -- homopolymer runs
    max_homo = max(len(m.group(0)) for m in re.finditer(r"(.)\1*", seq))
    for m in re.finditer(r"(.)\1{%d,}" % (p.homopolymer_low - 1), seq):
        run = m.end() - m.start()
        sev = "high" if run >= p.homopolymer_high else "medium" if run >= p.homopolymer_medium else "low"
        a = m.group(1)
        note = ""
        if a == "H":
            sev = max(sev, "medium", key=SEVERITIES.index)
            note = "His run may interfere with polyhistidine-tag based detection/purification (assay format unverified)"
        items.append(Liability("homopolymer_run", m.start() + 1, m.end(), m.group(0), sev,
                               f"run of {run} identical residues ({a})", note=note))

    # -- charge / pI
    z = net_charge(seq, p.ph)
    pI = isoelectric_point(seq)
    dens = abs(z) / n
    if dens >= p.charge_density_high:
        items.append(Liability("extreme_charge", 1, n, "", "high",
                               f"|net charge| per residue {dens:.2f} >= {p.charge_density_high} at pH {p.ph} (z={z:+.1f})"))
    elif dens >= p.charge_density_medium:
        items.append(Liability("extreme_charge", 1, n, "", "medium",
                               f"|net charge| per residue {dens:.2f} >= {p.charge_density_medium} at pH {p.ph} (z={z:+.1f})"))
    if pI <= p.pi_low or pI >= p.pi_high:
        items.append(Liability("extreme_pi", 1, n, "", "medium", f"calculated pI {pI:.2f} outside [{p.pi_low}, {p.pi_high}]"))

    # -- composition outliers
    comp_out: list[dict[str, Any]] = []
    if n >= p.composition_min_length:
        frac = {a: seq.count(a) / n for a in CANONICAL}
        for a, f in sorted(frac.items()):
            if f >= p.single_residue_fraction_high:
                comp_out.append({"name": f"frac_{a}", "value": round(f, 4), "threshold": p.single_residue_fraction_high,
                                 "severity": "high"})
            elif f >= p.single_residue_fraction_medium:
                comp_out.append({"name": f"frac_{a}", "value": round(f, 4), "threshold": p.single_residue_fraction_medium,
                                 "severity": "medium"})
        gp = frac["G"] + frac["P"]
        if gp >= p.gly_pro_fraction_medium:
            comp_out.append({"name": "frac_G+P", "value": round(gp, 4), "threshold": p.gly_pro_fraction_medium, "severity": "medium"})
        ch = sum(frac[a] for a in "DEKR")
        if ch >= p.charged_fraction_medium:
            comp_out.append({"name": "frac_DEKR", "value": round(ch, 4), "threshold": p.charged_fraction_medium, "severity": "medium"})
        hy = sum(frac[a] for a in p.hydrophobic_residues)
        if hy >= p.hydrophobic_fraction_medium:
            comp_out.append({"name": "frac_hydrophobic", "value": round(hy, 4), "threshold": p.hydrophobic_fraction_medium,
                             "severity": "medium"})
        nd = len(set(seq))
        if nd < p.min_distinct_residue_types:
            comp_out.append({"name": "n_distinct_residue_types", "value": nd, "threshold": p.min_distinct_residue_types,
                             "severity": "medium"})
        for c in comp_out:
            items.append(Liability("composition_outlier", 1, n, "", c["severity"],
                                   f"{c['name']} = {c['value']} (convention threshold {c['threshold']})"))

    # -- summary / dev_ columns
    w = p.weights()
    pen = [x for x in items if not x.exempt]
    counts = {s: sum(1 for x in pen if x.severity == s) for s in SEVERITIES}
    load = float(sum(w[x.severity] for x in pen))

    def sites(kind: str) -> list[int]:
        return sorted({x.start for x in items if x.kind == kind})

    summary: dict[str, Any] = {
        "dev_scan_version": SCAN_VERSION,
        "dev_params_hash": p.hash(),
        "dev_scan_error": None,
        "dev_flags_used": {k: sorted(v) for k, v in sorted(flags.items())},
        "dev_n_liabilities": len(items),
        "dev_n_high": counts["high"],
        "dev_n_medium": counts["medium"],
        "dev_n_low": counts["low"],
        "dev_n_info": counts["info"],
        "dev_n_exempt": sum(1 for x in items if x.exempt),
        "dev_penalty_load": load,
        "dev_n_cys": len(cys),
        "dev_unpaired_cys": bool(len(unpaired_pool) % 2 == 1),
        "dev_nglyc_sites": sites("nglyc_sequon"),
        "dev_deamidation_sites": sites("deamidation"),
        "dev_isomerisation_sites": sites("isomerisation"),
        "dev_acid_labile_dp_sites": sites("acid_labile_dp"),
        "dev_oxidation_sites": sorted({x.start for x in items if x.kind.startswith("oxidation_")}),
        "dev_dibasic_sites": sites("dibasic_site"),
        "dev_dpp4_nterm_mature": bool(n >= 2 and seq[1] in "PA"),
        "dev_dpp4_nterm_met_extended": bool(n >= 1 and seq[0] in "PA"),
        "dev_gravy": float(np.mean([KYTE_DOOLITTLE[a] for a in seq])),
        "dev_max_hydropathy_window_mean": max_kd,
        "dev_hydropathy_window_used": int(window_used),
        "dev_tm_like_segment": bool(tm_like),
        "dev_max_hydrophobic_run": int(max_run),
        "dev_max_homopolymer_run": int(max_homo),
        "dev_low_complexity_fraction": float(lc_cov),
        "dev_net_charge": float(z),
        "dev_charge_ph": float(p.ph),
        "dev_charge_density": float(dens),
        "dev_pi": float(pI),
        "dev_composition_outliers": comp_out,
        "dev_liabilities_json": [x.as_dict() for x in items],
    }
    return ScanResult(seq, tuple(items), summary, p.hash())


def dev_columns(result: ScanResult) -> dict[str, Any]:
    """Flat dict of ``dev_`` ledger columns; list/dict values are JSON strings."""
    out: dict[str, Any] = {}
    for k, v in result.summary.items():
        if isinstance(v, (list, dict)):
            out[k] = json.dumps(v, sort_keys=True, separators=(",", ":"))
        elif isinstance(v, float) and math.isnan(v):
            out[k] = None
        else:
            out[k] = v
    return out


def failed_scan_columns(error: str) -> dict[str, Any]:
    """Explicit-null ``dev_`` columns for a sequence that could not be scanned (never zeros)."""
    cols = {k: None for k in DEV_COLUMN_NAMES}
    cols["dev_scan_version"] = SCAN_VERSION
    cols["dev_scan_error"] = error
    return cols


def scan_many(sequences: Sequence[str], params: DevParams | None = None,
              flags: Sequence[Mapping[str, Iterable[int]] | None] | None = None) -> list[dict[str, Any]]:
    """``dev_`` columns for many sequences; an unscannable sequence yields explicit nulls plus ``dev_scan_error``."""
    rows: list[dict[str, Any]] = []
    for k, s in enumerate(sequences):
        try:
            rows.append(dev_columns(scan_sequence(s, params, flags[k] if flags is not None else None)))
        except ValueError as e:
            rows.append(failed_scan_columns(str(e)))
    return rows


def load_params(config: Mapping[str, Any] | None) -> DevParams:
    """Parameters from the ``developability.params`` block of ``configs/ranking.yaml`` (or defaults)."""
    block = (config or {}).get("developability", {}) if config else {}
    return DevParams.from_mapping((block or {}).get("params"))


# names of every dev_ column, derived from a scan of a neutral sequence so the list cannot drift from the code
DEV_COLUMN_NAMES: tuple[str, ...] = tuple(dev_columns(scan_sequence("ACDEFGHIKLMNPQRSTVWY")).keys())

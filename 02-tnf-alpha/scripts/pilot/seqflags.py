#!/usr/bin/env python
"""Cheap, explanatory sequence-level risk flags for designed binders (spec section 8.1).

These are interpretive markers, NOT universal laws: every threshold is listed in THRESHOLDS with its
provenance ('heuristic' = starting point chosen by the project, 'official' = from the challenge page).
Flags never remove a design by themselves; filters.yaml decides what is a hard filter.

usage: seqflags.py SEQ [SEQ ...]      or      seqflags.py --fasta file.fasta
"""
import math
import re
import sys
from collections import Counter

from Bio.SeqUtils.ProtParam import ProteinAnalysis

AA20 = "ACDEFGHIKLMNPQRSTVWY"
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
      "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}

THRESHOLDS = {
    "length_min": (10, "official"), "length_max": (250, "official"),          # challenge page: 10-250 aa single chain
    "minibinder_range": ((40, 100), "official"),                              # FAQ: protein minibinders 40-100 aa inclusive
    "entropy_bits_min": (3.2, "heuristic"),                                   # Shannon entropy of residue composition
    "homopolymer_run": (5, "heuristic"),
    "dipeptide_repeat_units": (4, "heuristic"),                               # e.g. (AE)x4
    "kmer_len": (4, "heuristic"), "kmer_max_copies": (3, "heuristic"),
    "hydrophobic_run": (8, "heuristic"),                                      # consecutive residues from AVILMFWC
    "kd_window": (19, "Kyte-Doolittle 1982"), "kd_tm_mean": (1.6, "Kyte-Doolittle 1982"),
    "single_residue_fraction_max": (0.30, "heuristic (BoltzGen default composition cap)"),
    "his_window": (8, "heuristic"), "his_window_count": (3, "heuristic"),
}
HYDROPHOBIC = set("AVILMFWC")


def _entropy_bits(seq: str) -> float:
    n = len(seq)
    return -sum((c / n) * math.log2(c / n) for c in Counter(seq).values()) if n else 0.0


def _max_run(seq: str) -> int:
    best = cur = 0
    prev = ""
    for ch in seq:
        cur = cur + 1 if ch == prev else 1
        prev = ch
        best = max(best, cur)
    return best


def _longest_hydrophobic_run(seq: str) -> int:
    best = cur = 0
    for ch in seq:
        cur = cur + 1 if ch in HYDROPHOBIC else 0
        best = max(best, cur)
    return best


def _max_kd_window(seq: str, w: int) -> float:
    if len(seq) < w:
        return float("nan")
    vals = [KD[c] for c in seq]
    s = sum(vals[:w])
    best = s
    for i in range(w, len(vals)):
        s += vals[i] - vals[i - w]
        best = max(best, s)
    return best / w


def _max_his_in_window(seq: str, w: int) -> int:
    best = 0
    for i in range(max(1, len(seq) - w + 1)):
        best = max(best, seq[i:i + w].count("H"))
    return best


def flag_sequence(seq: str) -> dict:
    """Return {'metrics': {...}, 'flags': [(name, level, detail), ...]}. level in {'error','warn','info'}."""
    flags, m = [], {}
    raw = seq
    seq = seq.strip()
    bad = sorted(set(seq) - set(AA20))
    if bad or seq != seq.upper() or not seq:
        flags.append(("invalid_chars", "error", f"characters outside the 20 canonical upper-case residues: {bad or 'empty/lowercase'}"))
        return {"metrics": {"length": len(seq)}, "flags": flags}
    L = len(seq)
    m["length"] = L
    lo, hi = THRESHOLDS["length_min"][0], THRESHOLDS["length_max"][0]
    if not lo <= L <= hi:
        flags.append(("length_out_of_range", "error", f"length {L} outside official {lo}-{hi}"))
    m["length_class"] = ("microbinder(<40)" if L < 40 else "minibinder(40-100)" if L <= 100 else "large(>100)")

    ent = _entropy_bits(seq)
    m["entropy_bits"] = round(ent, 3)
    if ent < THRESHOLDS["entropy_bits_min"][0]:
        flags.append(("low_complexity", "warn", f"composition entropy {ent:.2f} bits < {THRESHOLDS['entropy_bits_min'][0]}"))
    run = _max_run(seq)
    m["max_homopolymer_run"] = run
    if run >= THRESHOLDS["homopolymer_run"][0]:
        flags.append(("homopolymer_run", "warn", f"run of {run} identical residues"))
    u = THRESHOLDS["dipeptide_repeat_units"][0]
    mrep = re.search(r"(..)\1{%d,}" % (u - 1), seq)
    if mrep and len(set(mrep.group(1))) > 1:
        flags.append(("dipeptide_repeat", "warn", f"{mrep.group(1)} repeated >= {u} times"))
    k, kmax = THRESHOLDS["kmer_len"][0], THRESHOLDS["kmer_max_copies"][0]
    kc = Counter(seq[i:i + k] for i in range(L - k + 1))
    top = kc.most_common(1)[0] if kc else ("", 0)
    m["max_kmer_copies"] = top[1]
    if top[1] >= kmax:
        flags.append(("repeated_kmer", "info", f"{k}-mer {top[0]} occurs {top[1]} times"))

    hr = _longest_hydrophobic_run(seq)
    m["longest_hydrophobic_run"] = hr
    if hr >= THRESHOLDS["hydrophobic_run"][0]:
        flags.append(("long_hydrophobic_run", "warn", f"{hr} consecutive residues from {''.join(sorted(HYDROPHOBIC))}"))
    w = THRESHOLDS["kd_window"][0]
    kdmax = _max_kd_window(seq, w)
    m["max_kd_window_mean"] = None if math.isnan(kdmax) else round(kdmax, 3)
    if not math.isnan(kdmax) and kdmax > THRESHOLDS["kd_tm_mean"][0]:
        flags.append(("tm_like_window", "warn", f"max {w}-residue Kyte-Doolittle mean {kdmax:.2f} > {THRESHOLDS['kd_tm_mean'][0]} (membrane-spanning-like; may be benign in designed helical bundles)"))

    ncys = seq.count("C")
    m["n_cys"] = ncys
    if ncys % 2 == 1:
        flags.append(("unpaired_cys", "warn", f"{ncys} Cys (odd number cannot all form disulfides)"))
    elif ncys > 0:
        flags.append(("cys_present", "info", f"{ncys} Cys: disulfide geometry/expression compatibility must be checked, not assumed"))

    comp = Counter(seq)
    top_aa, top_n = comp.most_common(1)[0]
    m["top_residue"], m["top_residue_fraction"] = top_aa, round(top_n / L, 3)
    if top_n / L > THRESHOLDS["single_residue_fraction_max"][0]:
        flags.append(("composition_bias", "warn", f"{top_aa} makes up {top_n / L:.0%} of the sequence"))

    nh = seq.count("H")
    hw, hc = THRESHOLDS["his_window"][0], THRESHOLDS["his_window_count"][0]
    maxh = _max_his_in_window(seq, hw)
    m["n_his"], m["max_his_in_window"] = nh, maxh
    if "HHH" in seq or maxh >= hc + 1:
        flags.append(("his_tag_mimic_risk", "warn", f"His cluster (max {maxh} His in {hw}-residue window); the mouse target carries a C-terminal His tag so His-rich surfaces risk metal/anti-His assay artefacts"))
    elif maxh >= hc or re.search(r"H.H", seq):
        flags.append(("his_cluster", "info", f"{maxh} His in an {hw}-residue window or an HxH motif; check surface exposure"))

    pa = ProteinAnalysis(seq)
    m["pI"] = round(pa.isoelectric_point(), 2)
    m["charge_pH7.4"] = round(pa.charge_at_pH(7.4), 2)
    m["charge_pH6.0"] = round(pa.charge_at_pH(6.0), 2)
    m["gravy"] = round(pa.gravy(), 3)
    if abs(m["pI"] - 6.0) < 0.6 or abs(m["pI"] - 7.4) < 0.6:
        flags.append(("pI_near_assay_pH", "warn", f"pI {m['pI']} close to an assay pH (6.0/7.4): reduced solubility risk"))
    if m["gravy"] > 0:
        flags.append(("high_gravy", "info", f"GRAVY {m['gravy']} > 0"))
    return {"metrics": m, "flags": flags}


def main(argv):
    seqs = []
    if len(argv) >= 2 and argv[0] == "--fasta":
        name, buf = None, []
        for line in open(argv[1]):
            line = line.rstrip()
            if line.startswith(">"):
                if name: seqs.append((name, "".join(buf)))
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line)
        if name: seqs.append((name, "".join(buf)))
    else:
        seqs = [(f"seq{i + 1}", s) for i, s in enumerate(argv)]
    for name, s in seqs:
        r = flag_sequence(s)
        print(name, r["metrics"], [f"{n}[{lv}]" for n, lv, _ in r["flags"]])


if __name__ == "__main__":
    main(sys.argv[1:])

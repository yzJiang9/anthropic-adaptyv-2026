#!/usr/bin/env python
"""pool_inventory.py -- CPU-only, idempotent diversity inventory for ANY candidate table / backbone set (GLP1R campaign). Version 1.0.0.

Every number is a computational SCREENING DESCRIPTOR of designed backbones / sequences; nothing here is experimental evidence, all thresholds are descriptive
conventions (CONV below; `mirror` = copy of a project convention), nothing here is a gate.

Sub-commands (each writes tab-separated tables + a JSON summary below --out; re-running recomputes only what changed):
  yield        runs/*/tasks/*/{task.json,early_filter.tsv}: per-task and per-recipe acceptance of the early backbone filter (Wilson interval, task-cluster bootstrap, ICC /
               design effect), tasks (= hotspot draws) with >= 1 pass, polarity (N-terminus nearer the pocket), failure reasons, accepted-lineage table with backbone paths
               (+ tips + taskdep: tips_inventory.tsv, per-hotspot-residue association, covariate tables, beta-binomial heterogeneity)
  tips         accepted stage-1 tips x stage-2 tasks: extended / never extended / planned-but-not-run, extension yield per tip, tip-feature correlations
  tipclusters  clusters ALL accepted stage-1 tips with the autopilot definition (read-only reuse of glp1r_design.autopilot): clusters per run, tips selectable at K per cluster
  seq          composition (vs Swiss-Prot / Proteinbase), entropy, identity within backbone / within root / same task / between recipes / between families (pipeline definition:
               global alignment, match 1, mismatch 0, gap open -1, extend -0.5, matches / max(len)), composition-matched shuffle null, leader clusters at 0.5 and 0.7 (same algorithm
               as glp1r_design.cluster), richness per group, one-sequence-per-backbone / per-root counts, rarefaction, extension-only identity for staged chains
  struct       per designed chain: DSSP (module DSSP/4.4.7-GCC-12.2.0; phi/psi classifier as documented fallback and cross-check), P-SEA (biotite; the assignment of the novelty
               module's STRUCT_COMMON_HELIX), segment pattern, helix count / lengths, kinks (HELANAL-like local axes), strands, topology class, Rg relative to an ideal helix, long-range
               CA contacts, PCA shape, inter-helix angle / loop length; US-align TM-score (query-normalised) and aligned coverage to the 52 known-agonist reference chains
               (classes GLP-1-like / exendin-4-like / all), the exact STRUCT_KNOWN_AGONIST_SIMILAR rule, and the same numbers for an idealised alpha-helix of the same length
  relate       join with novelty_results.tsv: flags vs topology / length / helix fraction / bend, Fisher tests, Spearman correlations, offline-rule agreement
  rejected     topology of a random sample of REJECTED backbones (rejected_backbones.tar.gz of production tasks), analysed exactly like accepted ones (filter-selection bias)
  roots        sequences vs backbones vs independent roots vs hotspot-draw tasks per variant / recipe / family
  summary      aggregate tables of backbone_descriptors.tsv (summary_means_by_variant.tsv, struct_summary.json; --markdown prints tables to stdout)
  all          yield + tips (+taskdep) [only with --ledger] + roots + seq + struct + summary + relate

Typical use (heavy parts MUST run under Slurm; the login/devel host has 2 CPUs and refuses > --local-max structures):
  sbatch -A gerstein -p day -c 8 --mem=32G -t 04:00:00 --wrap \
    "module load DSSP/4.4.7-GCC-12.2.0; cd $GLP1R; PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/pool_inventory.py all --ledger --out reports/genexp_inventory_data --workers 8 \
       --novelty-results runs/20261013_autopilot_nov00*/novelty/novelty_results.tsv"
  # any other candidate table (columns: sequence [+ cand_id, lineage_id, structure_path, structure_chain, gen_recipe_id, family, gen_root_lineage_id, gen_tip_sequence, ...]; ALIASES):
  scripts/pool_inventory.py all --candidates my_candidates.tsv --out tmp/my_inventory
  # structures only (designed chain auto = shortest protein chain):
  scripts/pool_inventory.py struct --backbones 'dir/*.cif' --chain auto --out tmp/bb_inventory
Resumable and idempotent: structure rows are keyed by file size / mtime / parameters and appended to a partial file (a preempted job resumes), unchanged sequence sets are skipped,
`--force` recomputes. Needs the project analysis env (numpy, pandas, scipy, gemmi, biotite, biopython; glp1r_design only for `tipclusters`), no network, no GPU. Writes only below --out.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

VERSION = "1.0.0"
ROOT = Path(os.environ.get("GLP1R", Path(__file__).resolve().parents[1]))
AA20 = "ACDEFGHIKLMNPQRSTVWY"
THREE = dict(zip("ACDEFGHIKLMNPQRSTVWY", "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split()))
ONE = {v: k for k, v in THREE.items()}

# ---- descriptive conventions (NOT evidence-backed constants, NOT gates). `mirror` = copy of a value defined elsewhere in the project.
CONV: dict[str, Any] = {
    "helix_min_len": 5,           # a helix segment has >= 5 helical residues (DSSP H/G/I, or phi/psi helical), after merging runs separated by <= helix_merge_gap residues
    "helix_merge_gap": 1,         # DSSP breaks helices at prolines/kinks: runs separated by <= 1 non-helical residue are one (possibly kinked) helix ...
    "helix_split_deg": 45.0,      # ... unless the axes of the two runs differ by >= 45 deg (then a helix-corner-helix: two helix elements)
    "strand_min_len": 3,          # an E run >= 3 residues is a strand segment
    "kink_deg": 20.0,             # global bend >= 20 deg (HELANAL-like local axes, first vs last third of a helix) or max one-turn-averaged local bend >= local_bend_deg: 'kinked'
    "local_bend_deg": 40.0,
    "common_helix_frac": 0.80,    # mirror configs/novelty.yaml structure_decision.common_helix.helix_fraction_min
    "common_helix_max_n": 2,      # mirror ... max_helices
    "ka_tm_min": 0.5,             # mirror configs/novelty.yaml structure_decision.known_agonist_similar.tm_min (TM normalised by the query = the design)
    "ka_cov_min": 0.7,            # mirror ... coverage_min (aligned length / query length, strictly greater)
    "lr_sep": 6, "lr_cut_A": 8.0,  # long-range CA-CA contact: |i-j| >= 6 and distance <= 8 A
    "id_thresholds": [0.5, 0.7],  # sequence-identity leader clustering (0.7 = configs/cluster.yaml; 0.5 = the looser sensitivity level)
    "pair_sample": 20000,         # sampled pairs per between-group category
}
ALIASES = {
    "cand_id": ["cand_id", "id", "name", "candidate_id", "id_cand_id"],
    "sequence": ["sequence", "seq", "seq_sequence", "sequence_aa"],
    "lineage_id": ["lineage_id", "id_primary_lineage_id", "nov_lineage_id"],
    "root_id": ["gen_root_lineage_id", "root_lineage_id", "root_id"],
    "parent_id": ["gen_parent_lineage_id", "parent_lineage_id"],
    "recipe_id": ["gen_recipe_id", "recipe_id"],
    "family": ["family", "id_family", "nov_family"],
    "structure_path": ["structure_path", "id_structure_design_path", "design_structure", "structure", "pdb", "cif", "path"],
    "chain": ["structure_chain", "chain", "chain_id"],
    "task_id": ["task_id"],
    "run_id": ["run_id"],
    "tip_seq": ["gen_tip_sequence", "tip_sequence"],
    "alt": ["gen_if_alternative"],
}
# explicit reference classes (PDB entry -> class) are derived from the index modelled_sequence, see load_refs()
GLP1_MOTIF, EX4_MOTIFS = "AAKEFIAWL", ("LFIEWL", "KQMEEE")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*a: Any) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)


def write_json(obj: Any, path: Path) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1, sort_keys=True, default=_json_default) + "\n")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def sha1(*parts: Any) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


# ================================================================================================== statistics
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default); (nan, nan) for n == 0."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt_rate(k: int, n: int) -> str:
    if n <= 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.3f} ({lo:.3f}-{hi:.3f})"


def icc_binary(k: Sequence[int], n: Sequence[int]) -> dict[str, float]:
    """One-way ANOVA intra-cluster correlation of a binary outcome with unequal cluster sizes (clusters = tasks / hotspot draws) and the design effect
    1 + (mean size - 1) * ICC. ICC can be slightly negative by chance; it is reported unclipped."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    m = len(k)
    N = n.sum()
    if m < 2 or N <= m:
        return {"icc": float("nan"), "design_effect": float("nan"), "n_clusters": m}
    keep = n > 0
    k, n, m, N = k[keep], n[keep], int(keep.sum()), n[keep].sum()
    if m < 2:
        return {"icc": float("nan"), "design_effect": float("nan"), "n_clusters": m}
    p = k.sum() / N
    msb = (n * (k / n - p) ** 2).sum() / (m - 1)
    msw = (k - k ** 2 / n).sum() / (N - m)          # sum_i n_i p_i (1 - p_i) / (N - m)
    n0 = (N - (n ** 2).sum() / N) / (m - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw) if (msb + (n0 - 1) * msw) > 0 else float("nan")
    return {"icc": float(icc), "design_effect": float(1 + (N / m - 1) * icc), "n_clusters": m, "mean_cluster_size": float(N / m)}


def cluster_bootstrap_rate(k: Sequence[int], n: Sequence[int], reps: int = 4000, seed: int = 7) -> tuple[float, float, float]:
    """Percentile 95% interval of the pooled pass rate when TASKS (hotspot draws) are resampled with replacement."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    keep = n > 0
    k, n = k[keep], n[keep]
    if len(k) < 2:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(k), size=(reps, len(k)))
    r = k[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return (float(k.sum() / n.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))


def benjamini_hochberg(p: Sequence[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


# ================================================================================================== table loading
def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p, sep="," if p.suffix == ".csv" else "\t", dtype=str, keep_default_na=False, na_values=[""])


def pick(df: pd.DataFrame, key: str) -> pd.Series | None:
    for c in ALIASES.get(key, [key]):
        if c in df.columns:
            return df[c]
    return None


def standardise(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for k in ALIASES:
        s = pick(df, k)
        out[k] = s.astype(object).where(s.notna(), None) if s is not None else None
    out["sequence"] = out["sequence"].map(lambda x: str(x).strip().upper() if x else None)
    return out


def derive_ids(pool: pd.DataFrame) -> pd.DataFrame:
    """Fill task_id/run_id from lineage_id (<run>/<task>/d<i>), the root (tip) id for staged chains, and the recipe variant from the recipe name."""
    def parse(lin: Any, i: int) -> str | None:
        if not lin or "/" not in str(lin):
            return None
        parts = str(lin).split("/")
        return parts[i] if len(parts) > i else None

    pool["run_id"] = [r if r else parse(l, 0) for r, l in zip(pool["run_id"], pool["lineage_id"])]
    pool["task_id"] = [t if t else parse(l, 1) for t, l in zip(pool["task_id"], pool["lineage_id"])]
    pool["staged"] = pool["root_id"].notna() & (pool["root_id"].astype(str) != "None")
    pool["root_id"] = np.where(pool["staged"], pool["root_id"], pool["lineage_id"])

    def variant(rec: Any, staged: bool) -> str:
        r = str(rec or "")
        if staged or "stage2" in r:
            return "staged_stage2"
        if "stage1" in r or "tip_" in r:
            return "staged_stage1"
        if "single" in r:
            return "single_stage"
        return "unknown"

    pool["variant"] = [variant(r, s) for r, s in zip(pool["recipe_id"], pool["staged"])]
    pool["length"] = pool["sequence"].map(lambda s: len(s) if s else np.nan)
    return pool


def load_ledger_pool(ledger_dir: Path) -> pd.DataFrame:
    """Sequence-level pool from ledger/designs.parquet (one row per candidate sequence; structure = design-step backbone)."""
    d = pd.read_parquet(ledger_dir / "designs.parquet")
    c = pd.read_parquet(ledger_dir / "candidates.parquet", columns=["cand_id", "seq_length", "id_run_stages"])
    pool = standardise(d)
    pool["stage"] = d["run_stage"].values if "run_stage" in d.columns else None
    pool = derive_ids(pool)
    pool = pool.merge(c[["cand_id"]], on="cand_id", how="inner")
    return pool


def resolve_path(p: Any, base: Path = ROOT) -> str | None:
    if p is None or (isinstance(p, float) and math.isnan(p)) or str(p) in ("", "None", "nan"):
        return None
    q = Path(str(p))
    return str(q if q.is_absolute() else base / q)


# ================================================================================================== backbone geometry / secondary structure
def read_chain_arrays(path: str, chain: str = "auto") -> dict[str, Any]:
    """Backbone arrays of the designed chain: seq, CA (n,3), N, C, O (n,3, NaN where absent), chain id used."""
    import gemmi

    st = gemmi.read_structure(path)
    st.remove_hydrogens()
    model = st[0]
    if not any(len(ch.get_polymer()) > 0 for ch in model):      # PDB files carry no entity records
        st.setup_entities()
    cands = [ch for ch in model if len(ch.get_polymer()) > 0]
    if not cands:
        raise ValueError("no polymer chain")
    if chain in (None, "", "auto"):
        ch = min(cands, key=lambda c: len(c.get_polymer()))
    else:
        ch = next((c for c in cands if c.name == chain), None)
        if ch is None:
            raise ValueError(f"chain {chain!r} not in {[c.name for c in cands]}")
    res = [r for r in ch.get_polymer() if r.find_atom("CA", "*") is not None]
    n = len(res)
    arr = {k: np.full((n, 3), np.nan) for k in ("N", "CA", "C", "O")}
    seq = []
    for i, r in enumerate(res):
        for k in arr:
            a = r.find_atom(k, "*")
            if a is not None:
                arr[k][i] = (a.pos.x, a.pos.y, a.pos.z)
        seq.append(ONE.get(r.name, "X"))
    return {"seq": "".join(seq), "chain": ch.name, "n": n, "st": st, **arr}


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-9)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    x = (v * w).sum(-1)
    y = (np.cross(b1n, v) * w).sum(-1)
    return np.degrees(np.arctan2(y, x))


def phi_psi(N: np.ndarray, CA: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(CA)
    phi, psi = np.full(n, np.nan), np.full(n, np.nan)
    if n > 1:
        phi[1:] = dihedral(C[:-1], N[1:], CA[1:], C[1:])
        psi[:-1] = dihedral(N[:-1], CA[:-1], C[:-1], N[1:])
    return phi, psi


def classify_phipsi(phi: np.ndarray, psi: np.ndarray) -> str:
    """Documented fallback classifier (used only when DSSP is unavailable; always computed as a cross-check). Residue regions: helical = phi in [-100,-30]
    and psi in [-80,-5]; extended = phi in [-180,-45] and (psi >= 90 or psi <= -150); else coil. Runs: helix >= 4 consecutive helical residues, strand >= 2."""
    n = len(phi)
    raw = []
    for f, s in zip(phi, psi):
        if not (math.isfinite(f) and math.isfinite(s)):
            raw.append("L")
        elif -100 <= f <= -30 and -80 <= s <= -5:
            raw.append("H")
        elif -180 <= f <= -45 and (s >= 90 or s <= -150):
            raw.append("E")
        else:
            raw.append("L")
    s = "".join(raw)
    out = list("L" * n)
    for m in re.finditer(r"H+", s):
        if m.end() - m.start() >= 4:
            out[m.start():m.end()] = "H" * (m.end() - m.start())
    for m in re.finditer(r"E+", s):
        if m.end() - m.start() >= 2:
            out[m.start():m.end()] = "E" * (m.end() - m.start())
    return "".join(out)


def psea(ca: np.ndarray) -> str:
    """P-SEA (biotite annotate_sse, C-alpha geometry only): 'a' helix, 'b' strand, 'c' coil. The novelty module's STRUCT_COMMON_HELIX uses this assignment."""
    import biotite.structure as bs

    n = len(ca)
    arr = bs.AtomArray(n)
    arr.coord = ca.astype(np.float32)
    arr.atom_name[:] = "CA"
    arr.res_id[:] = np.arange(1, n + 1)
    arr.chain_id[:] = "A"
    arr.res_name[:] = "ALA"
    arr.element[:] = "C"
    return "".join(bs.annotate_sse(arr))


class Dssp:
    """mkdssp wrapper. Resolution order: --dssp path, $MKDSSP, PATH, then `module load DSSP/4.4.7-GCC-12.2.0` (environment captured once)."""

    def __init__(self, exe: str | None = None, env: Mapping[str, str] | None = None):
        self.exe, self.env = None, None
        if exe and env:                 # captured by the parent process (workers do not re-run `module load`)
            self.exe, self.env = exe, dict(env)
            return
        cands = [exe, os.environ.get("MKDSSP"), shutil.which("mkdssp")]
        for c in cands:
            if c and Path(c).exists() and self._works(c, os.environ.copy()):
                self.exe, self.env = c, os.environ.copy()
                return
        try:    # capture the Lmod environment of the DSSP module once
            cp = subprocess.run(["bash", "-lc", "module load DSSP/4.4.7-GCC-12.2.0 >/dev/null 2>&1 && printf '%s\\0' \"$(command -v mkdssp)\" && env -0"], capture_output=True, timeout=90)
            parts = cp.stdout.split(b"\0")
            exe2 = parts[0].decode()
            env = dict(p.decode(errors="replace").split("=", 1) for p in parts[1:] if b"=" in p)
            if exe2 and Path(exe2).exists() and self._works(exe2, env):
                self.exe, self.env = exe2, env
        except Exception:
            pass

    @staticmethod
    def _works(exe: str, env: Mapping[str, str]) -> bool:
        try:
            return subprocess.run([exe, "--version"], capture_output=True, env=dict(env), timeout=30).returncode == 0
        except Exception:
            return False

    @property
    def available(self) -> bool:
        return self.exe is not None

    def run(self, pdb_path: Path, workdir: Path) -> str:
        out = workdir / (pdb_path.stem + ".dssp")
        cp = subprocess.run([self.exe, "--output-format", "dssp", str(pdb_path), str(out)], capture_output=True, text=True, env=dict(self.env), timeout=120)
        if cp.returncode != 0 or not out.exists():
            raise RuntimeError(f"mkdssp rc={cp.returncode}: {cp.stderr[-200:]}")
        ss, on = [], False
        for ln in out.read_text().splitlines():
            if ln.startswith("  #  RESIDUE"):
                on = True
                continue
            if on and len(ln) > 16 and ln[13] != "!":
                ss.append(ln[16] if ln[16] != " " else "-")
        out.unlink(missing_ok=True)
        return "".join(ss)


def write_chain_pdb(path: Path, d: Mapping[str, Any]) -> None:
    """Designed chain only (all atoms) as PDB for DSSP."""
    import gemmi

    st = d["st"]
    ch = st[0][d["chain"]]
    new = gemmi.Structure()
    new.cell = gemmi.UnitCell(200, 200, 200, 90, 90, 90)
    new.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    m.add_chain(ch)
    new.add_model(m)
    new.setup_entities()
    new.write_pdb(str(path))


def write_ca_pdb(path: Path, ca: np.ndarray, seq: str) -> None:
    lines = []
    for i, (xyz, aa) in enumerate(zip(ca, seq), start=1):
        if np.isfinite(xyz).all():
            lines.append(f"ATOM  {i:5d}  CA  {THREE.get(aa, 'GLY')} A{i:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C")
    path.write_text("\n".join(lines) + "\nEND\n")


def ss3_from_dssp(ss8: str) -> str:
    """H/G/I -> H (helical), E -> E (strand), everything else (B, T, S, P, '-') -> L."""
    return "".join("H" if c in "HGI" else ("E" if c == "E" else "L") for c in ss8)


def run_axis(ca: np.ndarray, s: int, e: int) -> np.ndarray | None:
    """Mean local helix axis (unit, oriented N->C) of residues s..e; None for runs shorter than 6 residues."""
    if e - s + 1 < 6:
        return None
    ax = local_axes(ca[s:e + 1])
    ax = np.where((ax @ (ca[e] - ca[s]))[:, None] < 0, -ax, ax)
    m = ax.mean(0)
    return m / max(np.linalg.norm(m), 1e-9)


def segments(ss3: str, helix_min: int, merge_gap: int, strand_min: int, ca: np.ndarray | None = None, split_deg: float = 45.0) -> list[tuple[str, int, int, int]]:
    """(type, start, end_inclusive, n_residues_of_type). Helix runs shorter than 4 are coil; helix runs separated by <= merge_gap residues are merged into one helix
    (a break = kink/proline) unless their axes differ by >= split_deg (needs `ca`); merged helices below helix_min helical residues become coil; E runs below
    strand_min become coil."""
    runs = [(m.group(0)[0], m.start(), m.end() - 1) for m in re.finditer(r"H+|E+|L+", ss3)]
    h = [(s, e) for t, s, e in runs if t == "H" and e - s + 1 >= 4]
    merged: list[list[int]] = []
    for s, e in h:
        if merged and s - merged[-1][1] - 1 <= merge_gap:
            if ca is not None:
                a1, a2 = run_axis(ca, merged[-1][0], merged[-1][1]), run_axis(ca, s, e)
                if a1 is not None and a2 is not None and angle_deg(a1, a2) >= split_deg:
                    merged.append([s, e, e - s + 1])
                    continue
            merged[-1][1] = e
            merged[-1][2] += e - s + 1
        else:
            merged.append([s, e, e - s + 1])
    segs: list[tuple[str, int, int, int]] = [("H", s, e, nres) for s, e, nres in merged if nres >= helix_min]
    segs += [("E", s, e, e - s + 1) for t, s, e in runs if t == "E" and e - s + 1 >= strand_min]
    return sorted(segs, key=lambda x: x[1])


def pattern_string(segs: Sequence[tuple[str, int, int, int]], n: int) -> str:
    """Run-length pattern over the chain, e.g. L2-H14-L5-H12-L3 (L = everything that is neither a counted helix nor a counted strand)."""
    out, pos = [], 0
    for t, s, e, _ in segs:
        if s > pos:
            out.append(f"L{s - pos}")
        out.append(f"{t}{e - s + 1}")
        pos = e + 1
    if pos < n:
        out.append(f"L{n - pos}")
    return "-".join(out) if out else f"L{n}"


def local_axes(ca: np.ndarray) -> np.ndarray:
    """Local helix axis directions (Bansal et al. / HELANAL style): bisector b_i of the CA(i-1),CA(i),CA(i+1) angle; axis a_i = b_i x b_(i+1) (unit)."""
    v1, v2 = ca[:-2] - ca[1:-1], ca[2:] - ca[1:-1]
    b = v1 / np.linalg.norm(v1, axis=1, keepdims=True) + v2 / np.linalg.norm(v2, axis=1, keepdims=True)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    a = np.cross(b[:-1], b[1:])
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    c = float(np.clip(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9), -1, 1))
    return math.degrees(math.acos(c))


def helix_geometry(ca: np.ndarray, s: int, e: int) -> dict[str, float]:
    """Axis of one (merged) helix segment and its bending. Global bend = angle between the mean local axes of the first and last third (segments >= 9 residues).
    Local bend = max angle between one-turn averages (4 consecutive local axes) that are 4 axes apart (segments >= 12 residues); a straight ideal helix gives 0.
    Axis direction is oriented N->C."""
    seg = ca[s:e + 1]
    m = len(seg)
    out = {"axis": np.full(3, np.nan), "global_bend": float("nan"), "max_local_bend": float("nan"), "length_A": float("nan")}
    if m < 6:
        return out
    ax = local_axes(seg)
    ax = np.where((ax @ (seg[-1] - seg[0]))[:, None] < 0, -ax, ax)
    mean_axis = ax.mean(0)
    out["axis"] = mean_axis / max(np.linalg.norm(mean_axis), 1e-9)
    out["length_A"] = float(np.linalg.norm(seg[-1] - seg[0]))
    if m >= 9 and len(ax) >= 6:
        t = max(len(ax) // 3, 2)
        out["global_bend"] = angle_deg(ax[:t].mean(0), ax[-t:].mean(0))
    if len(ax) >= 12:
        w = np.stack([ax[i:i + 4].mean(0) for i in range(len(ax) - 3)])
        out["max_local_bend"] = max(angle_deg(w[i], w[i + 4]) for i in range(len(w) - 4))
    return out


def ideal_helix_ca(n: int) -> np.ndarray:
    """CA trace of an idealised alpha-helix: radius 2.30 A, rise 1.50 A/residue, 100 deg/residue (a generic-helix fixture, not a measurement)."""
    t = np.arange(n) * math.radians(100.0)
    return np.stack([2.30 * np.cos(t), 2.30 * np.sin(t), 1.50 * np.arange(n)], 1)


def rg(xyz: np.ndarray) -> float:
    return float(np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1).mean()))


_IDEAL_RG: dict[int, float] = {}


def ideal_rg(n: int) -> float:
    if n not in _IDEAL_RG:
        _IDEAL_RG[n] = rg(ideal_helix_ca(n))
    return _IDEAL_RG[n]


def analyse_backbone(path: str, chain: str, dssp: Dssp | None, workdir: Path, conv: Mapping[str, Any] = CONV, d: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """All structure descriptors of one designed chain. Never fabricates: failures are returned in `error` with the other columns missing."""
    row: dict[str, Any] = {"struct_path": path, "chain_req": chain}
    if d is None:
        try:
            d = read_chain_arrays(path, chain)
        except Exception as e:  # noqa: BLE001
            row["error"] = f"read: {type(e).__name__}: {str(e)[:120]}"
            return row
    n, ca = d["n"], d["CA"]
    row.update({"chain": d["chain"], "n_res": n, "seq_in_structure": d["seq"]})
    # secondary structure: DSSP (primary) + phi/psi (documented fallback / cross-check) + P-SEA (novelty definition)
    phi, psi = phi_psi(d["N"], ca, d["C"])
    ss_pp = classify_phipsi(phi, psi)
    row["ss_phipsi"] = ss_pp
    ss8 = None
    if dssp is not None and dssp.available:
        try:
            tmp = workdir / f"{sha1(path, chain)}.pdb"
            write_chain_pdb(tmp, d)
            ss8 = dssp.run(tmp, workdir)
            tmp.unlink(missing_ok=True)
            if len(ss8) != n:
                row["warn_dssp_len"] = f"{len(ss8)}!={n}"
                ss8 = None
        except Exception as e:  # noqa: BLE001
            row["warn_dssp"] = f"{type(e).__name__}: {str(e)[:100]}"
            ss8 = None
    row["ss_source"] = "dssp" if ss8 else "phipsi"
    row["ss_dssp8"] = ss8 or ""
    ss3 = ss3_from_dssp(ss8) if ss8 else ss_pp
    row["ss3"] = ss3
    try:
        sse = psea(ca)
    except Exception:  # noqa: BLE001
        sse = ""
    row["ss_psea"] = sse
    if sse:
        m = [len(x.group(0)) for x in re.finditer(r"a+", sse) if len(x.group(0)) >= 5]
        row.update({"psea_helix_fraction": sse.count("a") / n, "psea_n_helices": len(m), "psea_longest_helix": max(m, default=0), "psea_strand_fraction": sse.count("b") / n,
                    "psea_common_helix_rule": bool(sse.count("a") / n >= conv["common_helix_frac"] and len(m) <= conv["common_helix_max_n"])})
    row["agree_dssp_phipsi"] = float(np.mean([a == b for a, b in zip(ss3, ss_pp)])) if ss8 else float("nan")
    # segments and topology
    segs = segments(ss3, conv["helix_min_len"], conv["helix_merge_gap"], conv["strand_min_len"], ca, conv["helix_split_deg"])
    helices = [s for s in segs if s[0] == "H"]
    strands = [s for s in segs if s[0] == "E"]
    n_h = sum(s[3] for s in helices)
    row.update({"n_helices": len(helices), "n_strands": len(strands), "helix_fraction": n_h / n, "strand_fraction": sum(s[3] for s in strands) / n,
                "coil_fraction": 1 - (n_h + sum(s[3] for s in strands)) / n, "helix_lengths": ",".join(str(s[2] - s[1] + 1) for s in helices),
                "longest_helix": max((s[2] - s[1] + 1 for s in helices), default=0), "any_strand_residue": int(ss3.count("E") > 0 or (ss8 or "").count("B") > 0),
                "pattern": pattern_string(segs, n), "n_residues_helix_runs_strict": ss3.count("H")})
    # kinks / helix geometry
    kinks, gb, lb, axes = [], [], [], []
    for _, s, e, _ in helices:
        g = helix_geometry(ca, s, e)
        axes.append((g["axis"], s, e))
        if math.isfinite(g["global_bend"]):
            gb.append(g["global_bend"])
        if math.isfinite(g["max_local_bend"]):
            lb.append(g["max_local_bend"])
        kinks.append(bool((math.isfinite(g["global_bend"]) and g["global_bend"] >= conv["kink_deg"]) or (math.isfinite(g["max_local_bend"]) and g["max_local_bend"] >= conv["local_bend_deg"])))
    row.update({"max_global_bend_deg": max(gb, default=float("nan")), "max_local_bend_deg": max(lb, default=float("nan")), "n_kinked_helices": int(sum(kinks)),
                "any_kinked_helix": int(any(kinks)),
                "merged_helix_breaks": int(sum(1 for t, s, e, nres in helices if (e - s + 1) > nres))})
    # inter-helix geometry (consecutive helices)
    ang, loops = [], []
    for (a1, s1, e1), (a2, s2, e2) in zip(axes[:-1], axes[1:]):
        if np.isfinite(a1).all() and np.isfinite(a2).all():
            ang.append(angle_deg(a1, a2))
        loops.append(s2 - e1 - 1)
    row.update({"interhelix_angle_deg_first": ang[0] if ang else float("nan"), "interhelix_loop_len_first": loops[0] if loops else float("nan"),
                "loop_lens_between_helices": ",".join(map(str, loops))})
    # topology class (exclusive; priority order)
    if len(strands) > 0:
        topo = "has_strand"
    elif len(helices) >= 3:
        topo = "multi_helix_3plus"
    elif len(helices) == 2:
        topo = "helix_loop_helix"
    elif len(helices) == 1:
        hf = row["helix_fraction"]
        topo = "single_helix_full" if hf >= conv["common_helix_frac"] else ("single_helix_plus_coil" if hf >= 0.5 else "short_helix_mostly_coil")
    else:
        topo = "no_helix"
    row["topology"] = topo
    row["single_helix_kinked"] = int(topo.startswith("single_helix") and bool(kinks and kinks[0]))
    # N-terminal / C-terminal element and tip region (first 8 residues)
    row["ss3_first8"] = ss3[:8]
    row["tip8_helical_fraction"] = ss3[:8].count("H") / max(len(ss3[:8]), 1)
    row["nterm_coil_len"] = len(re.match(r"L*", ss3).group(0)) if ss3 else 0
    row["cterm_coil_len"] = len(re.search(r"L*$", ss3).group(0)) if ss3 else 0
    # global shape
    ok = np.isfinite(ca).all(1)
    xyz = ca[ok]
    if len(xyz) >= 5:
        row["rg_A"] = rg(xyz)
        row["rg_ratio_ideal_helix"] = row["rg_A"] / ideal_rg(len(xyz))
        row["end_to_end_A"] = float(np.linalg.norm(xyz[-1] - xyz[0]))
        row["end_to_end_over_contour"] = row["end_to_end_A"] / (3.8 * (len(xyz) - 1))
        ev = np.sort(np.linalg.eigvalsh(np.cov((xyz - xyz.mean(0)).T)))[::-1]
        row["pca_l2_over_l1"] = float(ev[1] / ev[0]) if ev[0] > 0 else float("nan")
        row["pca_l3_over_l1"] = float(ev[2] / ev[0]) if ev[0] > 0 else float("nan")
        dm = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        iu = np.triu_indices(len(xyz), k=int(conv["lr_sep"]))
        row["lr_contacts_per_res"] = float((dm[iu] <= conv["lr_cut_A"]).sum() / len(xyz))
    return row


# ================================================================================================== US-align against the known-agonist references
def find_usalign(exe: str | None = None) -> str | None:
    cands = [exe, os.environ.get("USALIGN"), shutil.which("USalign")]
    try:
        import yaml

        cfg = yaml.safe_load((ROOT / "configs" / "novelty.yaml").read_text())
        cands.append(cfg["tools"]["usalign"])
    except Exception:  # noqa: BLE001
        pass
    cands.append("/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/USalign")
    for c in cands:
        if c and Path(c).exists():
            return str(c)
    return None


def load_refs(ref_dir: Path) -> pd.DataFrame:
    idx = pd.read_csv(ref_dir / "index.tsv", sep="\t", dtype=str, keep_default_na=False)
    idx = idx[(idx["status"] == "ok") & idx["file"].map(lambda f: (ref_dir / f).exists())].copy()
    idx["n_modelled"] = idx["modeled_residues"].astype(int)
    cls = []
    for s in idx["modeled_sequence"]:
        if GLP1_MOTIF in s:
            cls.append("glp1")
        elif all(m in s for m in EX4_MOTIFS) or ("LFIEWL" in s and "KQMEEE" in s):
            cls.append("ex4")
        else:
            cls.append("other")
    idx["ref_class"] = cls
    return idx[["file", "entry", "description", "n_modelled", "modeled_sequence", "ref_class"]].reset_index(drop=True)


def run_usalign_rows(usalign: str, query_pdb: Path, ref_dir: Path, ref_files: Sequence[str], workdir: Path) -> list[dict[str, Any]]:
    lst = workdir / f"{query_pdb.stem}.list"
    lst.write_text("\n".join(ref_files) + "\n")
    cp = subprocess.run([usalign, str(query_pdb), "-dir2", str(ref_dir) + "/", str(lst), "-outfmt", "2", "-mol", "prot"], capture_output=True, text=True, timeout=600)
    lst.unlink(missing_ok=True)
    if cp.returncode != 0:
        raise RuntimeError(f"USalign rc={cp.returncode}: {cp.stderr[-200:]}")
    rows = []
    for ln in cp.stdout.splitlines():
        f = ln.split("\t")
        if not ln or ln.startswith("#") or len(f) < 11:
            continue
        rows.append({"ref": Path(f[1].split(":")[0]).name, "tm_q": float(f[2]), "tm_t": float(f[3]), "rmsd": float(f[4]), "qlen": int(f[8]), "tlen": int(f[9]), "lali": int(f[10])})
    return rows


def summarise_usalign(rows: Sequence[Mapping[str, Any]], refs: pd.DataFrame, conv: Mapping[str, Any] = CONV, prefix: str = "") -> dict[str, Any]:
    """Best-TM(query-normalised) row per reference class and over all references; coverage = lali / query length; STRUCT_KNOWN_AGONIST_SIMILAR rule replicated
    exactly as glp1r_design.novelty.decide_structure does it (best row by TM; flag iff TM >= tm_min and coverage > cov_min)."""
    cls = dict(zip(refs["file"], refs["ref_class"]))
    out: dict[str, Any] = {}
    for name, sel in (("glp1", lambda r: cls.get(r["ref"]) == "glp1"), ("ex4", lambda r: cls.get(r["ref"]) == "ex4"), ("all", lambda r: True)):
        rr = [r for r in rows if sel(r)]
        if not rr:
            continue
        b = max(rr, key=lambda r: r["tm_q"])
        out[f"{prefix}tm_q_{name}"] = b["tm_q"]
        out[f"{prefix}tm_t_{name}"] = b["tm_t"]
        out[f"{prefix}qcov_{name}"] = b["lali"] / b["qlen"]
        out[f"{prefix}rmsd_{name}"] = b["rmsd"]
        out[f"{prefix}best_ref_{name}"] = b["ref"]
        out[f"{prefix}maxcov_at_tm05_{name}"] = max((r["lali"] / r["qlen"] for r in rr if r["tm_q"] >= conv["ka_tm_min"]), default=float("nan"))
    if f"{prefix}tm_q_all" in out:
        out[f"{prefix}ka_rule_flag"] = int(out[f"{prefix}tm_q_all"] >= conv["ka_tm_min"] and out[f"{prefix}qcov_all"] > conv["ka_cov_min"])
    return out


def run_ideal_helix_baseline(usalign: str, ref_dir: Path, refs: pd.DataFrame, lengths: Iterable[int], workdir: Path) -> pd.DataFrame:
    recs = []
    for L in sorted(set(int(x) for x in lengths)):
        q = workdir / f"ideal_helix_{L}.pdb"
        write_ca_pdb(q, ideal_helix_ca(L), "A" * L)
        rows = run_usalign_rows(usalign, q, ref_dir, list(refs["file"]), workdir)
        q.unlink(missing_ok=True)
        rec = {"length": L, **summarise_usalign(rows, refs)}
        recs.append(rec)
    return pd.DataFrame(recs)


def tm_to_ideal_helix(usalign: str, ca: np.ndarray, seq: str, wd: Path) -> tuple[float, int] | None:
    """TM-score (normalised by the design) and aligned length of the design CA trace to an idealised alpha-helix of the same length."""
    n = len(ca)
    q, ih = wd / "q_ih.pdb", wd / f"ih_{n}.pdb"
    write_ca_pdb(q, ca, seq)
    if not ih.exists():
        write_ca_pdb(ih, ideal_helix_ca(n), "A" * n)
    cp = subprocess.run([usalign, str(q), str(ih), "-outfmt", "2", "-mol", "prot"], capture_output=True, text=True, timeout=120)
    q.unlink(missing_ok=True)
    for ln in cp.stdout.splitlines():
        f = ln.split("\t")
        if len(f) >= 11 and not ln.startswith("#"):
            return float(f[2]), int(f[10])
    return None


def worker_struct(task: tuple[list[tuple[str, str]], dict[str, Any]]) -> list[dict[str, Any]]:
    """One chunk of (path, chain) items: DSSP/phi-psi/P-SEA descriptors + US-align to the reference chains. Returns one row per item (with `_usalign` rows)."""
    items, cfg = task
    dssp = Dssp(cfg.get("dssp_exe"), cfg.get("dssp_env")) if cfg.get("dssp_exe") else None
    refs = pd.DataFrame(cfg["refs"]) if cfg.get("refs") else None
    ref_dir = Path(cfg["ref_dir"]) if cfg.get("ref_dir") else None
    usalign = cfg.get("usalign")
    out = []
    with tempfile.TemporaryDirectory(dir=cfg["tmp"]) as td:
        wd = Path(td)
        for path, chain in items:
            key = cfg["keys"][f"{path}|{chain}"]
            try:
                d = read_chain_arrays(path, chain)
            except Exception as e:  # noqa: BLE001
                out.append({"key": key, "struct_path": path, "chain_req": chain, "error": f"read: {type(e).__name__}: {str(e)[:120]}", "_usalign": []})
                continue
            row = analyse_backbone(path, chain, dssp, wd, cfg["conv"], d=d)
            row["key"], row["_usalign"] = key, []
            if usalign and refs is not None and "error" not in row:
                try:
                    q = wd / f"q_{key}.pdb"
                    write_ca_pdb(q, d["CA"], d["seq"])
                    rows = run_usalign_rows(usalign, q, ref_dir, list(refs["file"]), wd)
                    q.unlink(missing_ok=True)
                    row.update(summarise_usalign(rows, refs, cfg["conv"]))
                    row["_usalign"] = rows
                    r = tm_to_ideal_helix(usalign, d["CA"], d["seq"], wd)
                    if r:
                        row["tm_to_ideal_helix"], row["lali_to_ideal_helix"] = r
                except Exception as e:  # noqa: BLE001
                    row["warn_usalign"] = f"{type(e).__name__}: {str(e)[:100]}"
            out.append(row)
    return out


# ================================================================================================== sequence descriptors / identity / clustering
def seq_descriptors(seq: str) -> dict[str, float]:
    n = len(seq)
    cnt = Counter(seq)
    f = {f"f_{a}": cnt.get(a, 0) / n for a in AA20}
    p = np.array([v / n for v in cnt.values()])
    run = max((len(m.group(0)) for m in re.finditer(r"(.)\1*", seq)), default=1)
    f.update({"length": n, "entropy_bits": float(-(p * np.log2(p)).sum()), "distinct_aa": len(cnt), "max_homopolymer_run": run,
              "A_R_E_frac": sum(cnt.get(a, 0) for a in "ARE") / n, "A_R_E_L_K_frac": sum(cnt.get(a, 0) for a in "ARELK") / n, "net_charge": (cnt.get("K", 0) + cnt.get("R", 0) - cnt.get("D", 0) - cnt.get("E", 0)),
              "hydrophobic_frac": sum(cnt.get(a, 0) for a in "AILMFVWC") / n, "aromatic_frac": sum(cnt.get(a, 0) for a in "FWY") / n, "top3_aa_frac": sum(sorted(cnt.values(), reverse=True)[:3]) / n})
    return f


_ALIGNER = None


def aligner():
    global _ALIGNER
    if _ALIGNER is None:
        from Bio import Align

        al = Align.PairwiseAligner(mode="global")
        al.match_score, al.mismatch_score, al.open_gap_score, al.extend_gap_score = 1.0, 0.0, -1.0, -0.5
        _ALIGNER = al
    return _ALIGNER


def seq_identity(a: str, b: str) -> float:
    """Pipeline definition (glp1r_design.cluster.seq_identity): identities of the best global alignment / max(len)."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return aligner().align(a, b)[0].counts().identities / max(len(a), len(b))


def leader_cluster_sequences(seqs: Mapping[str, str], thr: float) -> dict[str, int]:
    """Deterministic leader clustering (same algorithm and ordering as glp1r_design.cluster.cluster_sequences: longest first, ties by id)."""
    order = sorted(seqs, key=lambda k: (-len(seqs[k]), k))
    reps: list[str] = []
    out: dict[str, int] = {}
    for k in order:
        hit = None
        for ci, r in enumerate(reps):
            if seq_identity(seqs[r], seqs[k]) >= thr:
                hit = ci
                break
        if hit is None:
            reps.append(k)
            hit = len(reps) - 1
        out[k] = hit
    return out


def _cluster_job(args: tuple[dict[str, str], float]) -> dict[str, int]:
    return leader_cluster_sequences(*args)


def cluster_stats(labels: Sequence[Any]) -> dict[str, float]:
    cnt = Counter(labels)
    n = sum(cnt.values())
    if n == 0:
        return {"n_items": 0, "n_clusters": 0}
    p = np.array(sorted(cnt.values(), reverse=True), float) / n
    return {"n_items": n, "n_clusters": len(cnt), "largest": int(max(cnt.values())), "singletons": int(sum(1 for v in cnt.values() if v == 1)),
            "effective_n_inverse_simpson": float(1.0 / (p ** 2).sum())}


# ================================================================================================== pool assembly
def stage_of_run(run_id: str) -> str:
    m = re.search(r"_(controls|smoke|pilot|prod|final)_", run_id or "")
    return m.group(1) if m else "unknown"


def list_backbone_files(task_dir: Path) -> dict[int, Path]:
    d = task_dir / "boltzgen" / "intermediate_designs"
    out: dict[int, Path] = {}
    if d.is_dir():
        for f in d.iterdir():
            m = re.fullmatch(r".+_(\d+)\.cif", f.name)
            if m:
                out[int(m.group(1))] = f
    return out


def _parse_json(x: Any, default: Any = None) -> Any:
    try:
        return json.loads(x) if isinstance(x, str) and x else default
    except ValueError:
        return default


ES_COLS = {"geom_early_val_geom_tip_depth_res1_A": "tip_depth_A", "geom_early_val_geom_tip_contact_fraction": "tip_contact_fraction",
           "geom_early_val_geom_tip_containment": "tip_containment", "geom_early_val_geom_n_ecd_residues_contacted": "n_ecd_res",
           "geom_early_val_geom_n_tmd_residues_contacted": "n_tmd_res", "geom_early_val_geom_orientation_angle_deg": "orientation_angle_deg",
           "geom_early_val_geom_n_severe_overlaps": "n_severe_overlaps", "geom_early_val_geom_align_rmsd_A": "align_rmsd_A",
           "geom_early_val_diag_nterm_closer_to_pocket": "nterm_closer_to_pocket", "geom_early_val_geom_contact_class": "contact_class"}


def read_task(td: Path) -> tuple[dict[str, Any], pd.DataFrame] | None:
    """One generation task directory -> (task row, per-lineage frame with early-filter values). None when it is not a generation task."""
    tj, ef = td / "task.json", td / "early_filter.tsv"
    if not tj.exists():
        return None
    try:
        t = json.loads(tj.read_text())
    except ValueError:
        return None
    if "hotspots" not in t:
        return None
    run_id = td.parent.parent.name
    done = (td / "DONE.json").exists()
    row: dict[str, Any] = {"run_id": run_id, "task_id": td.name, "stage": stage_of_run(run_id), "recipe_id": t.get("recipe_id"), "family": t.get("family"),
                           "variant": (t.get("params") or {}).get("variant") or t.get("variant"), "done": int(done), "seed": t.get("seed"), "length": t.get("length"),
                           "num_designs": t.get("num_designs"), "diffusion_batch_size": t.get("diffusion_batch_size"), "crop": (t.get("params") or {}).get("crop"),
                           "crop_radius_A": t.get("crop_radius_A")}
    ssd = t.get("secondary_structure") or {}
    ss_txt = json.dumps(ssd, sort_keys=True)
    tip_ss = "unspecified"
    for key in ("helix", "loop", "sheet"):
        if key in ssd and any(seg.strip().startswith("1..") for seg in str(ssd[key]).split(",")):
            tip_ss = key
    if "extension" in ssd:
        tip_ss = "stage1_fixed"
    row.update({"ss_spec": ss_txt, "tip_ss": tip_ss, "tip_k": (t.get("tip") or {}).get("k"), "anchor_ss": (t.get("anchor") or {}).get("ss"), "anchor_len": (t.get("anchor") or {}).get("len")})
    roles = (t.get("hotspots") or {}).get("roles") or {}
    act, anc = roles.get("activation") or {}, roles.get("anchor") or {}
    row.update({"act_uniprot": ",".join(map(str, sorted(act.get("uniprot", [])))), "n_act": len(act.get("uniprot", [])), "act_spread_A": act.get("cluster_spread_A"),
                "act_mode": act.get("mode"), "anc_uniprot": ",".join(map(str, sorted(anc.get("uniprot", [])))), "n_anc": len(anc.get("uniprot", [])), "anc_spread_A": anc.get("cluster_spread_A")})
    row["draw_id"] = sha1(row["act_uniprot"], row["anc_uniprot"], row["tip_ss"], row["tip_k"], row["length"])
    opt = (t.get("optimization_steps") or [{}])[0]
    row.update({"parent_lineage_id": opt.get("parent_lineage_id"), "parent_run_id": opt.get("parent_run_id"), "parent_tip_sequence": opt.get("parent_tip_sequence"),
                "extension_residues": opt.get("inserted_residues"), "extension_ss": opt.get("extension_ss")})
    tr = td / "task_result.json"
    gpu = None
    if tr.exists():
        try:
            g = json.loads(tr.read_text()).get("gpu") or {}
            gpu = (g.get("gpus") or [None])[0]
            row["node"] = g.get("node")
        except ValueError:
            pass
    row["gpu_model"] = re.sub(r",.*$", "", gpu) if gpu else None
    row["early_filter_present"] = int(ef.exists())
    if not ef.exists():
        return row, pd.DataFrame()
    df = pd.read_csv(ef, sep="\t", dtype=str, keep_default_na=False)
    keep = ["lineage_id", "geom_early_pass", "geom_early_status", "geom_early_reasons"] + [c for c in ES_COLS if c in df.columns]
    df = df[keep].rename(columns=ES_COLS)
    df["reasons"] = df["geom_early_reasons"].map(lambda x: _parse_json(x, []) or [])
    df["pass"] = (df["geom_early_pass"] == "true")
    df["not_evaluable"] = (df["geom_early_status"] == "fail") & df["reasons"].map(lambda r: set(r) == {"alignment_failed"})
    df["decisive"] = df["geom_early_status"].isin(["pass", "fail"]) & ~df["not_evaluable"]
    df["task_id"], df["run_id"] = td.name, run_id
    df["design_index"] = df["lineage_id"].map(lambda x: int(str(x).rsplit("/d", 1)[1]))
    n_dec = int(df["decisive"].sum())
    fwd = df.loc[df["decisive"], "nterm_closer_to_pocket"].map(lambda v: v == "true") if "nterm_closer_to_pocket" in df.columns else pd.Series(dtype=bool)
    row.update({"n_rows": len(df), "n_pass": int(df["pass"].sum()), "n_fail": int((df["geom_early_status"] == "fail").sum()), "n_error": int((df["geom_early_status"] == "error").sum()),
                "n_incomplete": int((df["geom_early_status"] == "incomplete").sum()), "n_not_evaluable": int(df["not_evaluable"].sum()), "n_decisive": n_dec,
                "n_nterm_nearer_pocket": int(fwd.sum()) if len(fwd) else None, "n_polarity_known": len(fwd) if len(fwd) else 0})
    for rsn in ("tip_not_deep", "tip_not_in_activation_region", "reverse_orientation", "severe_backbone_overlap", "no_ecd_anchor", "exterior_penetration", "cytoplasmic_penetration", "chain_break"):
        row[f"n_reason_{rsn}"] = int(df.loc[df["decisive"] & ~df["pass"], "reasons"].map(lambda r, x=rsn: x in r).sum())
    if row["n_pass"] and ("single" in str(row["variant"]) or "stage1" in str(row["variant"])) or (row["n_pass"] and "stage2" in str(row["variant"])):
        files = list_backbone_files(td)
        df["struct_path"] = df["design_index"].map(lambda i: str(files[i]) if i in files else None)
    else:
        df["struct_path"] = None
    return row, df


def stage_yield(out: Path, runs_glob: str, workers: int, force: bool) -> dict[str, Any]:
    """Task-level and lineage-level tables of the early backbone filter. Idempotent: re-reads every task (cheap) and rewrites the tables atomically."""
    from concurrent.futures import ThreadPoolExecutor

    tdirs = sorted(Path(p) for p in glob.glob(str(ROOT / runs_glob)) if Path(p).is_dir())
    log(f"yield: {len(tdirs)} task directories")
    with ThreadPoolExecutor(max_workers=max(2, workers)) as ex:
        res = [r for r in ex.map(read_task, tdirs) if r]
    tasks = pd.DataFrame([r[0] for r in res])
    lin = pd.concat([r[1] for r in res if len(r[1])], ignore_index=True)
    lin["reasons"] = lin["reasons"].map(json.dumps)
    write_tsv(tasks, out / "yield_tasks.tsv")
    write_tsv(lin[lin["pass"]].drop(columns=["geom_early_pass", "geom_early_reasons"]), out / "yield_accepted_lineages.tsv")
    # per-lineage failure bookkeeping is kept compact: counts per task are in yield_tasks.tsv
    gen = tasks[tasks["early_filter_present"] == 1].copy()
    rows = []
    for (stage, recipe, fam, var), g in gen.groupby(["stage", "recipe_id", "family", "variant"], dropna=False):
        g = g[g["done"] == 1]
        if g.empty:
            continue
        k, n_dec = int(g["n_pass"].sum()), int(g["n_decisive"].sum())
        lo, hi = wilson(k, n_dec)
        gd = g[g["n_decisive"] > 0]
        per = gd["n_pass"].values / np.maximum(gd["n_decisive"].values, 1)
        icc = icc_binary(gd["n_pass"].values, gd["n_decisive"].values)
        bs = cluster_bootstrap_rate(gd["n_pass"].values, gd["n_decisive"].values)
        pol_k, pol_n = int(g["n_nterm_nearer_pocket"].fillna(0).sum()), int(g["n_polarity_known"].sum())
        rows.append({"stage": stage, "recipe_id": recipe, "family": fam, "variant": var, "tasks_done": len(g), "tasks_with_pass": int((g["n_pass"] > 0).sum()),
                     "distinct_hotspot_draws": g["draw_id"].nunique(), "backbones": int(g["n_rows"].sum()), "not_evaluable": int(g["n_not_evaluable"].sum()), "decisive": n_dec,
                     "pass": k, "rate": k / n_dec if n_dec else np.nan, "wilson_lo": lo, "wilson_hi": hi, "task_bootstrap_lo": bs[1], "task_bootstrap_hi": bs[2],
                     "per_task_rate_median": float(np.median(per)) if len(per) else np.nan, "per_task_rate_p10": float(np.percentile(per, 10)) if len(per) else np.nan,
                     "per_task_rate_p90": float(np.percentile(per, 90)) if len(per) else np.nan, "frac_tasks_zero_pass": float((gd["n_pass"] == 0).mean()) if len(gd) else np.nan, "icc": icc["icc"], "design_effect": icc["design_effect"],
                     "nterm_nearer_pocket": pol_k / pol_n if pol_n else np.nan, "nterm_wilson_lo": wilson(pol_k, pol_n)[0], "nterm_wilson_hi": wilson(pol_k, pol_n)[1],
                     "gpu_models": ";".join(sorted(set(map(str, g["gpu_model"].dropna())))) or None})
    byrec = pd.DataFrame(rows)
    write_tsv(byrec, out / "yield_by_recipe.tsv")
    reasons = gen[gen["done"] == 1].groupby(["stage", "recipe_id"])[[c for c in gen.columns if c.startswith("n_reason_")] + ["n_decisive", "n_pass"]].sum().reset_index()
    write_tsv(reasons, out / "yield_reasons_by_recipe.tsv")
    return {"n_tasks": len(tasks), "n_generation_tasks": len(gen), "n_lineages": len(lin), "n_accepted": int(lin["pass"].sum())}


def hotspot_residue_association(tasks: pd.DataFrame, role: str = "act", n_perm: int = 5000, seed: int = 11) -> pd.DataFrame:
    """Association of each hotspot residue (UniProt position) with the task-level pass rate: difference of mean per-task pass fraction (tasks containing the residue minus
    tasks without it), permutation p-value (task labels shuffled; residue-membership matrix fixed), Benjamini-Hochberg q over the residues tested (>= 8 tasks each side)."""
    g = tasks[(tasks["done"] == 1) & (tasks["n_decisive"] > 0)].copy()
    col = f"{role}_uniprot"
    sets = [set(int(x) for x in str(v).split(",") if x) for v in g[col]]
    resid = sorted(set().union(*sets)) if sets else []
    y = (g["n_pass"] / g["n_decisive"]).values
    rng = np.random.default_rng(seed)
    out = []
    M = np.array([[r in s for r in resid] for s in sets], bool) if resid else np.zeros((len(g), 0), bool)
    for j, r in enumerate(resid):
        m = M[:, j]
        if m.sum() < 8 or (~m).sum() < 8:
            continue
        d = y[m].mean() - y[~m].mean()
        perm = np.array([(lambda p: y[p].mean() - y[~p].mean())(rng.permutation(m)) for _ in range(n_perm)])
        out.append({"uniprot_pos": r, "role": role, "n_tasks_with": int(m.sum()), "n_tasks_without": int((~m).sum()), "mean_rate_with": float(y[m].mean()), "mean_rate_without": float(y[~m].mean()),
                    "diff": float(d), "p_perm": float((np.abs(perm) >= abs(d)).mean())})
    df = pd.DataFrame(out)
    if len(df):
        df["q_bh"] = benjamini_hochberg(df["p_perm"].values)
    return df.sort_values("p_perm") if len(df) else df


def beta_binomial_mle(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """MLE of Beta(a, b) heterogeneity of per-task pass probabilities (scipy)."""
    from scipy.optimize import minimize
    from scipy.special import betaln, gammaln

    def nll(th: np.ndarray) -> float:
        a, b = np.exp(th)
        return float(-(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + betaln(k + a, n - k + b) - betaln(a, b)).sum())

    best = minimize(nll, x0=np.log([0.5, 5.0]), method="Nelder-Mead")
    return tuple(np.exp(best.x))   # type: ignore[return-value]


def stage_taskdep(out: Path) -> dict[str, Any]:
    tasks = pd.read_csv(out / "yield_tasks.tsv", sep="\t", keep_default_na=True)
    res: dict[str, Any] = {}
    parts = []
    for (recipe_group, sel) in (("stage1_production", (tasks["stage"] == "prod") & tasks["variant"].eq("staged_stage1")),
                                ("single_stage_pep2_production", (tasks["stage"] == "prod") & tasks["recipe_id"].str.contains("pep2_single", na=False)),
                                ("stage2_production_all", (tasks["stage"] == "prod") & tasks["variant"].eq("staged_stage2"))):
        g = tasks[sel & (tasks["done"] == 1) & (tasks["n_decisive"] > 0)]
        if len(g) < 5:
            continue
        k, n = g["n_pass"].values.astype(float), g["n_decisive"].values.astype(float)
        a, b = beta_binomial_mle(k, n)
        icc = icc_binary(k, n)
        pol = g[g["n_polarity_known"] > 0]
        pk, pn = pol["n_nterm_nearer_pocket"].values.astype(float), pol["n_polarity_known"].values.astype(float)
        picc = icc_binary(pk, pn) if len(pol) > 2 else {}
        qs = np.percentile(k / n, [10, 25, 50, 75, 90])
        res[recipe_group] = {"n_tasks": len(g), "mean_backbones_per_task": float(n.mean()), "pooled_rate": float(k.sum() / n.sum()), "per_task_rate_quantiles_p10_25_50_75_90": qs.round(4).tolist(),
                             "frac_tasks_zero": float((k == 0).mean()), "beta_a": float(a), "beta_b": float(b), "beta_mean": float(a / (a + b)), "beta_overdispersion_rho": float(1 / (a + b + 1)),
                             "icc_pass": icc, "icc_polarity": picc, "polarity_per_task_quantiles": np.percentile(pk / pn, [10, 25, 50, 75, 90]).round(3).tolist() if len(pol) else None,
                             "polarity_pooled": float(pk.sum() / pn.sum()) if len(pol) else None}
        # covariates (task-level means, with permutation-free descriptive tables)
        cov = []
        for col in ("tip_ss", "tip_k", "n_act", "length", "gpu_model", "act_mode", "recipe_id"):
            if col in g.columns and g[col].nunique(dropna=True) > 1:
                for lev, gg in g.groupby(col, dropna=True):
                    kk, nn = int(gg["n_pass"].sum()), int(gg["n_decisive"].sum())
                    cov.append({"group": recipe_group, "covariate": col, "level": lev, "n_tasks": len(gg), "pass": kk, "decisive": nn, "rate": kk / nn if nn else np.nan,
                                "wilson_lo": wilson(kk, nn)[0], "wilson_hi": wilson(kk, nn)[1], "mean_task_rate": float((gg["n_pass"] / gg["n_decisive"]).mean()),
                                "task_bootstrap_lo": cluster_bootstrap_rate(gg["n_pass"].values, gg["n_decisive"].values)[1], "task_bootstrap_hi": cluster_bootstrap_rate(gg["n_pass"].values, gg["n_decisive"].values)[2]})
        parts.append(pd.DataFrame(cov))
        if recipe_group in ("stage1_production", "single_stage_pep2_production"):
            ha = hotspot_residue_association(g, "act")
            ha["group"] = recipe_group
            write_tsv(ha, out / f"taskdep_hotspot_residues_{recipe_group}.tsv")
            # relation of spread / n hotspots with the task rate (Spearman)
            from scipy.stats import spearmanr

            for col in ("act_spread_A", "n_act", "n_anc", "anc_spread_A"):
                if col in g.columns and g[col].notna().sum() > 10 and g[col].nunique() > 2:
                    rho, p = spearmanr(g[col].astype(float), k / n, nan_policy="omit")
                    res[recipe_group][f"spearman_{col}"] = {"rho": float(rho), "p": float(p)}
    if parts:
        write_tsv(pd.concat(parts, ignore_index=True), out / "taskdep_covariates.tsv")
    write_json(res, out / "taskdep_summary.json")
    return res


def stage_tips(out: Path) -> dict[str, Any]:
    """Which accepted stage-1 tips were extended (stage-2 tasks by parent_lineage_id), how many extensions per tip passed, what remains unused."""
    tasks = pd.read_csv(out / "yield_tasks.tsv", sep="\t", keep_default_na=True)
    acc = pd.read_csv(out / "yield_accepted_lineages.tsv", sep="\t", keep_default_na=True)
    s1 = acc.merge(tasks[["task_id", "recipe_id", "variant", "stage", "tip_ss", "tip_k", "length", "draw_id", "act_uniprot", "n_act"]], on="task_id", how="left")
    s1 = s1[s1["variant"] == "staged_stage1"].copy()
    s2 = tasks[(tasks["variant"] == "staged_stage2")].copy()
    ext = s2.groupby("parent_lineage_id").agg(n_tasks_planned=("task_id", "size"), n_tasks_done=("done", "sum"), n_samples=("n_rows", "sum"), n_pass=("n_pass", "sum"),
                                              recipes=("recipe_id", lambda x: ",".join(sorted(set(x)))), bins=("family", lambda x: ",".join(sorted(set(map(str, x)))))).reset_index()
    tips = s1.merge(ext, left_on="lineage_id", right_on="parent_lineage_id", how="left")
    tips["n_tasks_planned"] = tips["n_tasks_planned"].fillna(0).astype(int)
    tips["n_tasks_done"] = tips["n_tasks_done"].fillna(0).astype(int)
    tips["extended"] = (tips["n_tasks_done"] > 0).astype(int)
    tips["planned_not_done"] = ((tips["n_tasks_planned"] > 0) & (tips["n_tasks_done"] == 0)).astype(int)
    keep = ["lineage_id", "run_id", "task_id", "recipe_id", "stage", "tip_ss", "tip_k", "length", "draw_id", "n_act", "tip_depth_A", "tip_contact_fraction", "tip_containment", "n_tmd_res",
            "nterm_closer_to_pocket", "struct_path", "n_tasks_planned", "n_tasks_done", "n_samples", "n_pass", "recipes", "bins", "extended", "planned_not_done"]
    tips = tips[[c for c in keep if c in tips.columns]]
    write_tsv(tips, out / "tips_inventory.tsv")
    # per-tip yield of the extensions, restricted to tips with >= 1 finished task
    ex = tips[tips["extended"] == 1]
    summ: dict[str, Any] = {"accepted_tips_total": int(len(tips))}
    for stg, g in tips.groupby("stage"):
        summ[f"accepted_tips_{stg}"] = int(len(g))
        summ[f"extended_{stg}"] = int(g["extended"].sum())
        summ[f"planned_not_done_{stg}"] = int(g["planned_not_done"].sum())
    for rec, g in tips.groupby("recipe_id"):
        summ.setdefault("by_stage1_recipe", {})[rec] = {"accepted": int(len(g)), "extended": int(g["extended"].sum()), "planned_not_done": int(g["planned_not_done"].sum()),
                                                        "distinct_hotspot_draws": int(g["draw_id"].nunique())}
    summ["extended_tips"] = int(len(ex))
    summ["extended_tips_with_any_pass"] = int((ex["n_pass"] > 0).sum())
    summ["extended_tips_pass_fraction_quantiles_p10_25_50_75_90"] = np.percentile(ex["n_pass"] / np.maximum(ex["n_samples"], 1), [10, 25, 50, 75, 90]).round(3).tolist() if len(ex) else None
    if len(ex) >= 8:
        for col in ("tip_ss", "tip_k", "stage"):
            if col in ex.columns:
                summ[f"extended_yield_by_{col}"] = {str(l): {"n_tips": int(len(g)), "tips_with_pass": int((g["n_pass"] > 0).sum()), "pass": int(g["n_pass"].sum()), "samples": int(g["n_samples"].sum())}
                                                    for l, g in ex.groupby(col, dropna=False)}
        from scipy.stats import spearmanr

        for col in ("tip_depth_A", "tip_contact_fraction", "tip_containment", "n_tmd_res"):
            if col in ex.columns and ex[col].notna().sum() >= 8:
                rho, p = spearmanr(ex[col].astype(float), ex["n_pass"] / np.maximum(ex["n_samples"], 1), nan_policy="omit")
                summ.setdefault("spearman_tip_feature_vs_extension_yield", {})[col] = {"rho": float(rho), "p": float(p), "n": int(ex[col].notna().sum())}
    write_json(summ, out / "tips_summary.json")
    return summ


# ================================================================================================== pool for sequence / structure stages
def build_pool(a: argparse.Namespace) -> pd.DataFrame:
    frames = []
    if a.ledger:
        frames.append(load_ledger_pool(Path(a.ledger_dir)))
    for pat in a.candidates or []:
        for f in sorted(glob.glob(pat)) or [pat]:
            df = derive_ids(standardise(read_table(f)))
            df["stage"] = df["run_id"].map(lambda r: stage_of_run(str(r)))
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=list(ALIASES) + ["staged", "variant", "length", "stage"])
    pool = pd.concat(frames, ignore_index=True)
    pool = pool[pool["sequence"].notna() & pool["sequence"].map(lambda s: bool(s) and set(str(s)) <= set(AA20))].copy()
    if pool["cand_id"].isna().any():
        pool["cand_id"] = [c if c else "S" + sha1(s)[:12] for c, s in zip(pool["cand_id"], pool["sequence"])]
    pool = pool.drop_duplicates("cand_id").reset_index(drop=True)
    pool["lineage_id"] = pool["lineage_id"].where(pool["lineage_id"].notna(), "L:" + pool["cand_id"])
    pool["root_id"] = pool["root_id"].where(pool["root_id"].notna(), pool["lineage_id"])
    pool["task_id"] = pool["task_id"].where(pool["task_id"].notna(), "T:" + pool["lineage_id"].str.rsplit("/", n=1).str[0])
    pool["recipe_id"] = pool["recipe_id"].where(pool["recipe_id"].notna(), "unknown")
    pool["family"] = pool["family"].where(pool["family"].notna(), "unknown")
    pool["struct_path"] = [resolve_path(p) for p in pool["structure_path"]]
    pool["chain"] = pool["chain"].where(pool["chain"].notna(), "A")
    return pool


# ================================================================================================== sequence stage
def sample_pairs(pool: pd.DataFrame, n_per_cat: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    P = pool.reset_index(drop=True)
    seqs, lin, root, task, rec, fam, staged = (P["sequence"].tolist(), P["lineage_id"].tolist(), P["root_id"].tolist(), P["task_id"].tolist(), P["recipe_id"].tolist(),
                                              P["family"].tolist(), P["staged"].astype(bool).tolist())
    tipl = [len(t) if isinstance(t, str) else 0 for t in P["tip_seq"]]
    pairs: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def cat(i: int, j: int) -> str:
        if lin[i] == lin[j]:
            return "same_backbone"
        if staged[i] and staged[j] and root[i] == root[j]:
            return "same_root_diff_backbone"
        if task[i] == task[j]:
            return "same_task_diff_backbone"
        if rec[i] == rec[j]:
            return "diff_task_same_recipe"
        if fam[i] == fam[j]:
            return "diff_recipe_same_family"
        return "diff_family"

    groups: dict[str, list[int]] = defaultdict(list)
    for i, l in enumerate(lin):
        groups[l].append(i)
    for idx in groups.values():
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                pairs["same_backbone"].append((idx[x], idx[y]))
    for key, label in ((root, "same_root_diff_backbone"), (task, "same_task_diff_backbone")):
        g2: dict[str, list[int]] = defaultdict(list)
        for i, k in enumerate(key):
            if label == "same_root_diff_backbone" and not staged[i]:
                continue
            g2[k].append(i)
        for idx in g2.values():
            if len(idx) < 2:
                continue
            cap = 400 if label == "same_root_diff_backbone" else 120
            tries = 0
            got: set[tuple[int, int]] = set()
            while len(got) < min(cap, len(idx) * (len(idx) - 1) // 2) and tries < cap * 20:
                tries += 1
                i, j = rng.sample(idx, 2)
                if cat(i, j) == label:
                    got.add((min(i, j), max(i, j)))
            pairs[label].extend(got)
    n = len(P)
    want = ("diff_task_same_recipe", "diff_recipe_same_family", "diff_family")
    tries = 0
    while any(len(pairs[c]) < n_per_cat for c in want) and tries < n_per_cat * 400:
        tries += 1
        i, j = rng.randrange(n), rng.randrange(n)
        if i == j:
            continue
        c = cat(i, j)
        if c in want and len(pairs[c]) < n_per_cat:
            pairs[c].append((min(i, j), max(i, j)))
    for c in ("same_backbone", "same_root_diff_backbone", "same_task_diff_backbone"):
        if len(pairs[c]) > 4 * n_per_cat:
            pairs[c] = rng.sample(pairs[c], 4 * n_per_cat)
    rows = []
    for c, lst in pairs.items():
        for i, j in lst:
            rows.append({"category": c, "a": P["cand_id"][i], "b": P["cand_id"][j], "identity": seq_identity(seqs[i], seqs[j]),
                         "identity_ext_only": (seq_identity(seqs[i][tipl[i]:], seqs[j][tipl[j]:]) if (staged[i] and staged[j] and tipl[i] and tipl[j] and seqs[i].startswith(P["tip_seq"][i])
                                                                                                         and seqs[j].startswith(P["tip_seq"][j])) else np.nan),
                         "recipe_a": rec[i], "recipe_b": rec[j], "family_a": fam[i], "family_b": fam[j]})
    return pd.DataFrame(rows)


def summarise_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for c, g in pairs.groupby("category"):
        for col in ("identity", "identity_ext_only"):
            v = g[col].dropna().values
            if len(v):
                out.append({"category": c, "measure": col, "n_pairs": len(v), "mean": float(v.mean()), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                            "frac_ge_0.5": float((v >= 0.5).mean()), "frac_ge_0.7": float((v >= 0.7).mean())})
    return pd.DataFrame(out)


def load_background(proteinbase: bool = True) -> dict[str, dict[str, float]]:
    bg: dict[str, dict[str, float]] = {}
    f = ROOT / "data/processed/novelty/calibration/background_composition.json"
    if f.exists():
        d = json.loads(f.read_text())
        fr = d["frequencies"]
        bg["swissprot"] = {a: float(v) for a, v in (fr.items() if isinstance(fr, dict) else fr)}
    pb = ROOT / "data/processed/novelty/proteinbase_union.fasta"
    if proteinbase and pb.exists():
        cnt: Counter = Counter()
        for ln in pb.read_text().splitlines():
            if not ln.startswith(">"):
                cnt.update(c for c in ln.strip().upper() if c in AA20)
        tot = sum(cnt.values())
        if tot:
            bg["proteinbase_union"] = {a: cnt[a] / tot for a in AA20}
    return bg


def stage_seq(pool: pd.DataFrame, out: Path, workers: int, seed: int = 20261013) -> dict[str, Any]:
    t0 = time.time()
    desc = pd.DataFrame([{"cand_id": c, **seq_descriptors(s)} for c, s in zip(pool["cand_id"], pool["sequence"])])
    meta = pool[["cand_id", "lineage_id", "root_id", "task_id", "recipe_id", "variant", "family", "stage", "staged", "length"]].rename(columns={"length": "len"})
    desc = meta.merge(desc, on="cand_id")
    write_tsv(desc, out / "seq_descriptors.tsv")
    # composition by group (+ reference compositions)
    bg = load_background()
    comp_rows = []
    for gname, gcol in (("all", None), ("family", "family"), ("variant", "variant"), ("recipe", "recipe_id")):
        for lev, g in ([("all", desc)] if gcol is None else desc.groupby(gcol)):
            tot = g["len"].sum()
            row = {"grouping": gname, "group": lev, "n_sequences": len(g)}
            row.update({a: float((g[f"f_{a}"] * g["len"]).sum() / tot) for a in AA20})
            row.update({"mean_entropy_bits": float(g["entropy_bits"].mean()), "frac_A_R_E_ge_0.4": float((g["A_R_E_frac"] >= 0.4).mean()), "mean_top3_aa_frac": float(g["top3_aa_frac"].mean()),
                        "mean_net_charge": float(g["net_charge"].mean()), "mean_hydrophobic_frac": float(g["hydrophobic_frac"].mean())})
            comp_rows.append(row)
    for name, f in bg.items():
        comp_rows.append({"grouping": "reference", "group": name, "n_sequences": np.nan, **{a: f.get(a, np.nan) for a in AA20}})
    write_tsv(pd.DataFrame(comp_rows), out / "seq_composition.tsv")
    # pairwise identity
    pairs = sample_pairs(pool, int(CONV["pair_sample"]), seed)
    write_tsv(pairs, out / "seq_pair_identity.tsv")
    ps = summarise_pairs(pairs)
    write_tsv(ps, out / "seq_pair_identity_summary.tsv")
    log(f"seq: {len(pairs)} sampled pairs ({time.time() - t0:.0f} s)")
    # clusters
    seqs = dict(zip(pool["cand_id"], pool["sequence"]))
    thr = list(CONV["id_thresholds"])
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(thr)))) as ex:
        labs = list(ex.map(_cluster_job, [(seqs, t) for t in thr]))
    cl = pd.DataFrame({"cand_id": list(seqs)})
    for t, lab in zip(thr, labs):
        cl[f"seq_cluster_{int(t * 100)}"] = [f"SQ{lab[c]:04d}" for c in cl["cand_id"]]
    cl = cl.merge(meta, on="cand_id")
    write_tsv(cl, out / "seq_clusters.tsv")
    log(f"seq: clusters done ({time.time() - t0:.0f} s)")
    summ: dict[str, Any] = {"n_sequences": len(pool), "n_backbones": int(pool["lineage_id"].nunique()), "n_roots": int(pool["root_id"].nunique()), "n_tasks": int(pool["task_id"].nunique())}
    cs = []
    for t in thr:
        col = f"seq_cluster_{int(t * 100)}"
        summ[f"clusters_{int(t * 100)}_all"] = cluster_stats(cl[col])
        for gname, gcol in (("family", "family"), ("variant", "variant"), ("recipe", "recipe_id")):
            for lev, g in cl.groupby(gcol):
                st = cluster_stats(g[col])
                bb, rt = g["lineage_id"].nunique(), g["root_id"].nunique()
                cs.append({"threshold": t, "grouping": gname, "group": lev, "n_sequences": len(g), "n_backbones": bb, "n_roots": rt, "n_clusters": st["n_clusters"], "singletons": st["singletons"],
                           "largest": st["largest"], "effective_n_inverse_simpson": st["effective_n_inverse_simpson"], "clusters_per_root": st["n_clusters"] / rt, "clusters_per_backbone": st["n_clusters"] / bb})
        # one sequence per backbone / per root
        for lab, key in (("one_per_backbone", "lineage_id"), ("one_per_root", "root_id")):
            summ[f"clusters_{int(t * 100)}_{lab}"] = cluster_stats(cl.drop_duplicates(key)[col])
    write_tsv(pd.DataFrame(cs), out / "seq_cluster_richness.tsv")
    # rarefaction on the global 0.7 / 0.5 partitions
    rng = np.random.default_rng(seed)
    rr = []
    for t in thr:
        col = f"seq_cluster_{int(t * 100)}"
        for gname, sub in (("all", cl), ("single_stage", cl[cl["variant"] == "single_stage"]), ("staged_stage2", cl[cl["variant"] == "staged_stage2"])):
            vals = sub[col].values
            roots = sub["root_id"].values
            for n_s in [25, 50, 100, 200, 400, 800, 1600, 3200, len(sub)]:
                if n_s > len(sub):
                    continue
                d_seq = [len(set(vals[rng.choice(len(sub), n_s, replace=False)])) for _ in range(8)]
                ur = pd.unique(roots)
                n_r = min(n_s, len(ur))
                d_root = []
                for _ in range(8):
                    pick_roots = set(rng.choice(ur, n_r, replace=False))
                    first = sub[sub["root_id"].isin(pick_roots)].drop_duplicates("root_id")
                    d_root.append(len(set(first[col])))
                rr.append({"threshold": t, "subset": gname, "n_sampled": n_s, "mean_distinct_clusters_sequences": float(np.mean(d_seq)), "mean_distinct_clusters_one_seq_per_root": float(np.mean(d_root)),
                           "n_roots_sampled": n_r})
    write_tsv(pd.DataFrame(rr), out / "seq_rarefaction.tsv")
    # stage-2: clusters on the extension-only sequences
    s2 = pool[pool["staged"] & pool["tip_seq"].notna()].copy()
    if len(s2):
        s2["ext"] = [s[len(t):] if s.startswith(t) else None for s, t in zip(s2["sequence"], s2["tip_seq"])]
        s2 = s2[s2["ext"].map(lambda x: bool(x) and len(x) >= 10)]
        eseq = dict(zip(s2["cand_id"], s2["ext"]))
        for t in thr:
            lab = leader_cluster_sequences(eseq, t)
            summ[f"stage2_extension_only_clusters_{int(t * 100)}"] = cluster_stats(list(lab.values()))
        summ["stage2_n_extension_sequences"] = len(eseq)
    write_json(summ, out / "seq_summary.json")
    return summ


# ================================================================================================== structure stage
def struct_signature(refs: pd.DataFrame | None, usalign: str | None, dssp: Dssp | None) -> str:
    return sha1(VERSION, json.dumps(CONV, sort_keys=True), "refs:" + (",".join(refs["file"]) if refs is not None else "none"), "ua:" + str(bool(usalign)), "dssp:" + str(bool(dssp and dssp.available)))


def collect_backbone_items(a: argparse.Namespace, out: Path, pool: pd.DataFrame) -> pd.DataFrame:
    """Unique (structure, chain) items with their lineage metadata. Sources: accepted lineages of the yield tables (all accepted backbones incl. stage-1 tips without sequences),
    the sequence pool (structure_path of the table), user backbones, and Boltz-2 binder chains of novelty runs."""
    parts = []
    acc_f = out / "yield_accepted_lineages.tsv"
    if a.ledger and acc_f.exists():
        acc = pd.read_csv(acc_f, sep="\t", keep_default_na=True)
        tk = pd.read_csv(out / "yield_tasks.tsv", sep="\t", keep_default_na=True)[["task_id", "recipe_id", "variant", "family", "stage", "tip_ss", "tip_k", "draw_id", "parent_lineage_id"]]
        acc = acc.merge(tk, on="task_id", how="left")
        acc["chain"] = "A"
        acc["src"] = "design_backbone"
        acc["root_id"] = np.where(acc["parent_lineage_id"].notna(), acc["parent_lineage_id"], acc["lineage_id"])
        parts.append(acc[["struct_path", "chain", "src", "lineage_id", "root_id", "task_id", "run_id", "recipe_id", "variant", "family", "stage", "tip_ss", "tip_k", "draw_id"]
                         + [c for c in ("tip_depth_A", "tip_contact_fraction", "tip_containment", "n_ecd_res", "n_tmd_res", "orientation_angle_deg", "n_severe_overlaps", "nterm_closer_to_pocket") if c in acc.columns]])
    if len(pool):
        pp = pool[pool["struct_path"].notna()].copy()
        pp["src"] = "design_backbone"
        g = pp.groupby("struct_path", sort=False).agg(chain=("chain", "first"), lineage_id=("lineage_id", "first"), root_id=("root_id", "first"), task_id=("task_id", "first"),
                                                       run_id=("run_id", "first"), recipe_id=("recipe_id", "first"), variant=("variant", "first"), family=("family", "first"),
                                                       stage=("stage", "first"), cand_ids=("cand_id", lambda x: ";".join(x)), src=("src", "first")).reset_index()
        parts.append(g)
    for pat in a.backbones or []:
        for f in sorted(glob.glob(pat)):
            parts.append(pd.DataFrame([{"struct_path": str(Path(f).resolve()), "chain": a.chain, "src": "user", "lineage_id": Path(f).stem, "root_id": Path(f).stem, "task_id": "user",
                                        "run_id": "user", "recipe_id": "user", "variant": "user", "family": "user", "stage": "user"}]))
    for nf in a.novelty_results or []:
        si = Path(nf).parent / "struct_instances.json"
        if si.exists():
            for inst in json.loads(si.read_text()):
                if inst.get("ok") and inst.get("pdb") and Path(inst["pdb"]).exists():
                    parts.append(pd.DataFrame([{"struct_path": inst["pdb"], "chain": "auto", "src": "boltz2_novelty_binder", "lineage_id": inst["cand_id"], "root_id": inst["cand_id"], "task_id": "novelty",
                                                "run_id": Path(nf).parts[-3] if len(Path(nf).parts) >= 3 else "novelty", "recipe_id": "novelty", "variant": "novelty", "family": "unknown", "stage": "novelty",
                                                "cand_ids": inst["cand_id"]}]))
    if not parts:
        return pd.DataFrame()
    items = pd.concat(parts, ignore_index=True)
    items = items[items["struct_path"].notna()].copy()
    items["chain"] = items["chain"].fillna("A")
    # an accepted-lineage item and a pool item of the same file are merged (pool provides cand_ids)
    # one row per (structure, chain): first non-null value of every column (the accepted-lineage row and the sequence-pool row of one backbone are merged, so cand_ids survive)
    items = items.sort_values("src", kind="stable").groupby(["struct_path", "chain"], sort=False, dropna=False).first().reset_index()
    return items


def stage_struct(items: pd.DataFrame, out: Path, workers: int, a: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    ref_dir = Path(a.ref_dir) if a.ref_dir else ROOT / "data/processed/novelty/known_agonist_structures"
    refs = load_refs(ref_dir) if (ref_dir / "index.tsv").exists() else None
    usalign = None if a.no_usalign else find_usalign(a.usalign)
    dssp = None if a.no_dssp else Dssp(a.dssp)
    log(f"struct: DSSP={'yes ' + str(dssp.exe) if dssp and dssp.available else 'NO (phi/psi fallback)'}; US-align={usalign}; refs={0 if refs is None else len(refs)}; items={len(items)}")
    sig = struct_signature(refs, usalign, dssp)
    if refs is not None:
        write_tsv(refs, out / "refs_used.tsv")
    items = items.copy()
    st = [Path(p).stat() for p in items["struct_path"]]
    items["key"] = [sha1(p, c, s.st_size, s.st_mtime_ns, sig) for p, c, s in zip(items["struct_path"], items["chain"], st)]
    desc_f, ua_f = out / "backbone_descriptors.tsv", out / "usalign_rows.tsv.gz"
    cache = pd.read_csv(desc_f, sep="\t", keep_default_na=True, low_memory=False) if desc_f.exists() and not a.force else pd.DataFrame()
    have = set(cache["key"]) if len(cache) and "key" in cache.columns else set()
    todo = items[~items["key"].isin(have)]
    if a.max_backbones:
        todo = todo.head(a.max_backbones)
    log(f"struct: {len(have & set(items['key']))} cached, {len(todo)} to compute")
    if len(todo) > a.local_max and "SLURM_JOB_ID" not in os.environ:
        raise SystemExit(f"refusing to analyse {len(todo)} structures outside Slurm (> --local-max {a.local_max}); submit with sbatch -p day (see the module docstring) or raise --local-max")
    tmp = out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    cfg = {"conv": CONV, "dssp_exe": dssp.exe if dssp and dssp.available else None, "dssp_env": dssp.env if dssp and dssp.available else None,
           "refs": refs.to_dict("list") if refs is not None else None, "ref_dir": str(ref_dir), "usalign": usalign, "tmp": str(tmp),
           "keys": {f"{p}|{c}": k for p, c, k in zip(items["struct_path"], items["chain"], items["key"])}}
    new_rows, ua_rows = [], []
    partial = out / "backbone_descriptors.partial.jsonl"
    if partial.exists() and not a.force:                      # resume after a preemption / crash: rows already finished by an earlier attempt of the SAME inputs
        wanted = set(todo["key"])
        for ln in partial.read_text().splitlines():
            try:
                rec = json.loads(ln)
            except ValueError:
                continue
            if rec["r"].get("key") in wanted:
                new_rows.append(rec["r"])
                ua_rows += rec["u"]
        wanted -= {r["key"] for r in new_rows}
        todo = todo[todo["key"].isin(wanted)]
        log(f"struct: resumed {len(new_rows)} rows from the partial file; {len(todo)} left")
    elif partial.exists():
        partial.unlink()
    chunks = [list(zip(todo["struct_path"].iloc[i:i + a.chunk], todo["chain"].iloc[i:i + a.chunk])) for i in range(0, len(todo), a.chunk)]
    if workers <= 1 or len(chunks) <= 1:
        results = (worker_struct((c, cfg)) for c in chunks)
        pool_ex = None
    else:
        pool_ex = ProcessPoolExecutor(max_workers=workers)
        results = pool_ex.map(worker_struct, [(c, cfg) for c in chunks])
    done = 0
    with open(partial, "a") as fh:
        for rows in results:
            for r in rows:
                ua = r.pop("_usalign", [])
                uu = [{"key": r["key"], **{k: u[k] for k in ("ref", "tm_q", "tm_t", "rmsd", "lali", "qlen", "tlen")}} for u in ua]
                ua_rows += uu
                new_rows.append(r)
                fh.write(json.dumps({"r": r, "u": uu}, default=_json_default) + "\n")
            fh.flush()
            done += len(rows)
            if done % (a.chunk * 10) < a.chunk:
                log(f"struct: {done}/{len(todo)} ({time.time() - t0:.0f} s)")
    if pool_ex:
        pool_ex.shutdown()
    new = pd.DataFrame(new_rows)
    keep_cache = cache[cache["key"].isin(set(items["key"]))] if len(cache) else cache
    allrows = pd.concat([keep_cache, new], ignore_index=True) if len(new) else keep_cache
    meta_cols = [c for c in items.columns if c not in ("struct_path", "chain", "key")]
    allrows = allrows.drop(columns=[c for c in meta_cols if c in allrows.columns and c != "key"], errors="ignore").merge(items[["key"] + meta_cols], on="key", how="left")
    # ideal-helix baseline (generic-helix expectation), same US-align settings
    lengths = sorted(set(int(x) for x in allrows["n_res"].dropna()) | set(range(10, 91, 1)))
    base_f = out / "ideal_helix_baseline.tsv"
    if usalign and refs is not None:
        base = pd.read_csv(base_f, sep="\t") if base_f.exists() and not a.force else pd.DataFrame()
        if not (len(base) and set(base.get("sig", [])) == {sig} and set(lengths) <= set(base["length"])):
            with tempfile.TemporaryDirectory(dir=tmp) as td:
                base = run_ideal_helix_baseline(usalign, ref_dir, refs, lengths, Path(td))
            base["sig"] = sig
            write_tsv(base, base_f)
        bb = base.rename(columns={c: f"ideal_{c}" for c in base.columns if c not in ("length", "sig")}).drop(columns=["sig"]).rename(columns={"length": "n_res"})
        allrows = allrows.drop(columns=[c for c in allrows.columns if c.startswith("ideal_")], errors="ignore").merge(bb, on="n_res", how="left")
        for nm in ("glp1", "ex4", "all"):
            if f"tm_q_{nm}" in allrows.columns and f"ideal_tm_q_{nm}" in allrows.columns:
                allrows[f"delta_tm_q_{nm}_vs_ideal_helix"] = allrows[f"tm_q_{nm}"] - allrows[f"ideal_tm_q_{nm}"]
                allrows[f"delta_qcov_{nm}_vs_ideal_helix"] = allrows[f"qcov_{nm}"] - allrows[f"ideal_qcov_{nm}"]
    write_tsv(allrows, desc_f)
    if ua_rows:
        old = pd.read_csv(ua_f, sep="\t") if ua_f.exists() and not a.force else pd.DataFrame()
        old = old[old["key"].isin(set(items["key"]))] if len(old) else old
        pd.concat([old, pd.DataFrame(ua_rows)], ignore_index=True).to_csv(ua_f, sep="\t", index=False, compression="gzip")
    partial.unlink(missing_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    errs = int(allrows["error"].notna().sum()) if "error" in allrows.columns else 0
    return {"n_items": len(items), "n_computed_now": len(new), "n_errors": errs, "seconds": round(time.time() - t0), "signature": sig}


# ================================================================================================== novelty relation
STRUCT_FLAGS = ["STRUCT_KNOWN_AGONIST_SIMILAR", "STRUCT_HIGH_SIMILARITY", "STRUCT_MODERATE_SIMILARITY", "STRUCT_COMMON_HELIX", "STRUCT_SIMILAR_TO_GLP1R_COMPLEX", "STRUCT_SIMILAR_TO_CLASS_B_LIGAND"]


def stage_relate(out: Path, nov_files: Sequence[str]) -> dict[str, Any]:
    desc = pd.read_csv(out / "backbone_descriptors.tsv", sep="\t", keep_default_na=True, low_memory=False)
    nov = pd.concat([pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False, na_values=[""]).assign(nov_batch=Path(f).parts[-3]) for f in nov_files], ignore_index=True).drop_duplicates("cand_id", keep="last")
    for c in ("nov_struct_helix_fraction", "nov_struct_n_helices", "nov_known_agonist_struct_tm_query", "nov_known_agonist_struct_qcov", "nov_known_agonist_struct_lali", "nov_struct_best_qtm",
              "nov_struct_best_qcov", "nov_struct_n_res"):
        if c in nov.columns:
            nov[c] = pd.to_numeric(nov[c], errors="coerce")
    for f in STRUCT_FLAGS:
        nov[f] = nov["nov_struct_reasons"].fillna("").map(lambda s, f=f: int(f in s.split(";")))
    seqflags = sorted({r for s in nov["nov_seq_reasons"].fillna("") for r in s.split(";") if r})
    for f in seqflags:
        nov[f] = nov["nov_seq_reasons"].fillna("").map(lambda s, f=f: int(f in s.split(";")))
    # boltz2 binder-chain descriptors (the structure the novelty flags were computed on)
    b2 = desc[desc["src"] == "boltz2_novelty_binder"].copy()
    b2["cand_id"] = b2["cand_ids"] if "cand_ids" in b2.columns else b2["lineage_id"]
    bb = desc[desc["src"] == "design_backbone"].copy()
    rows_bb = []
    for _, r in bb.iterrows():
        for c in str(r.get("cand_ids", "")).split(";"):
            if c:
                rows_bb.append({**r.to_dict(), "cand_id": c})
    bbc = pd.DataFrame(rows_bb)
    keep = ["cand_id", "n_res", "topology", "pattern", "n_helices", "helix_fraction", "longest_helix", "any_kinked_helix", "max_global_bend_deg", "n_strands", "rg_ratio_ideal_helix", "lr_contacts_per_res",
            "pca_l2_over_l1", "psea_helix_fraction", "psea_n_helices", "psea_common_helix_rule", "tm_to_ideal_helix", "tm_q_all", "qcov_all", "tm_q_glp1", "tm_q_ex4", "ka_rule_flag", "ideal_tm_q_all",
            "ideal_qcov_all", "ideal_ka_rule_flag", "delta_tm_q_all_vs_ideal_helix"]
    j = nov.merge(b2[[c for c in keep if c in b2.columns]].add_prefix("b2_").rename(columns={"b2_cand_id": "cand_id"}), on="cand_id", how="left")
    if len(bbc):
        j = j.merge(bbc[[c for c in keep if c in bbc.columns]].add_prefix("bb_").rename(columns={"bb_cand_id": "cand_id"}), on="cand_id", how="left")
    write_tsv(j.drop(columns=[c for c in j.columns if c.startswith("nov_") and c not in ("nov_family", "nov_lineage_id", "nov_struct_reasons", "nov_seq_reasons", "nov_eligibility_review", "nov_struct_helix_fraction",
                                                                                  "nov_struct_n_helices", "nov_struct_n_res", "nov_known_agonist_struct_tm_query", "nov_known_agonist_struct_qcov",
                                                                                  "nov_known_agonist_struct_best", "nov_known_agonist_struct_lali", "nov_struct_best_qtm", "nov_struct_best_qcov", "nov_struct_level")]),
              out / "relate_novelty_candidates.tsv")
    res: dict[str, Any] = {"n_candidates": len(j), "flag_rates": {f: [int(j[f].sum()), len(j)] for f in STRUCT_FLAGS + seqflags}}
    tabs = []
    j["len_bin"] = pd.cut(j["nov_struct_n_res"], [0, 29, 34, 39, 44, 49, 100], labels=["<=29", "30-34", "35-39", "40-44", "45-49", ">=50"])
    j["nh_bin"] = j["b2_n_helices"].map(lambda x: "NA" if pd.isna(x) else ("1" if x == 1 else ("2" if x == 2 else "3+")))
    j["hf_bin"] = pd.cut(j["nov_struct_helix_fraction"], [-0.01, 0.6, 0.8, 0.9, 1.01], labels=["<0.6", "0.6-0.8", "0.8-0.9", ">=0.9"])
    for dim in ("b2_topology", "len_bin", "nh_bin", "hf_bin", "b2_any_kinked_helix", "nov_family"):
        if dim not in j.columns:
            continue
        for lev, g in j.groupby(dim, dropna=False, observed=True):
            rec = {"dimension": dim, "level": str(lev), "n": len(g)}
            for f in STRUCT_FLAGS:
                rec[f] = f"{int(g[f].sum())}/{len(g)}"
            rec["mean_ka_tm"] = float(g["nov_known_agonist_struct_tm_query"].mean())
            rec["mean_ka_qcov"] = float(g["nov_known_agonist_struct_qcov"].mean())
            rec["mean_foldseek_best_qtm"] = float(g["nov_struct_best_qtm"].mean())
            tabs.append(rec)
    write_tsv(pd.DataFrame(tabs), out / "relate_novelty_crosstabs.tsv")
    # agreement of the offline rule with the observed flags
    if "b2_ka_rule_flag" in j.columns:
        ok = j["b2_ka_rule_flag"].notna()
        res["agree_ka_rule_boltz2_binder_vs_novelty_flag"] = [int((j.loc[ok, "b2_ka_rule_flag"].astype(int) == j.loc[ok, "STRUCT_KNOWN_AGONIST_SIMILAR"]).sum()), int(ok.sum())]
    if "b2_psea_common_helix_rule" in j.columns:
        ok = j["b2_psea_common_helix_rule"].notna()
        res["agree_common_helix_rule_boltz2_binder_vs_novelty_flag"] = [int((j.loc[ok, "b2_psea_common_helix_rule"].astype(int) == j.loc[ok, "STRUCT_COMMON_HELIX"]).sum()), int(ok.sum())]
    if "bb_ka_rule_flag" in j.columns:
        ok = j["bb_ka_rule_flag"].notna()
        res["agree_ka_rule_design_backbone_vs_novelty_flag"] = [int((j.loc[ok, "bb_ka_rule_flag"].astype(int) == j.loc[ok, "STRUCT_KNOWN_AGONIST_SIMILAR"]).sum()), int(ok.sum())]
    if "bb_psea_common_helix_rule" in j.columns:
        ok = j["bb_psea_common_helix_rule"].notna()
        res["agree_common_helix_rule_design_backbone_vs_novelty_flag"] = [int((j.loc[ok, "bb_psea_common_helix_rule"].astype(int) == j.loc[ok, "STRUCT_COMMON_HELIX"]).sum()), int(ok.sum())]
    from scipy.stats import spearmanr

    sp = {}
    for x in ("nov_struct_n_res", "nov_struct_helix_fraction", "b2_n_helices", "b2_max_global_bend_deg", "b2_rg_ratio_ideal_helix", "b2_lr_contacts_per_res", "b2_tm_to_ideal_helix", "b2_pca_l2_over_l1"):
        for y in ("nov_known_agonist_struct_tm_query", "nov_known_agonist_struct_qcov", "nov_struct_best_qtm"):
            if x in j.columns and j[x].notna().sum() > 10:
                rho, p = spearmanr(j[x], j[y], nan_policy="omit")
                sp[f"{x}~{y}"] = {"rho": float(rho), "p": float(p), "n": int(j[[x, y]].dropna().shape[0])}
    res["spearman"] = sp
    write_json(res, out / "relate_novelty_summary.json")
    return res


# ================================================================================================== stage-1 tip clusters (autopilot definition, read-only reuse)
def stage_tipclusters(out: Path, workers: int, k_per_cluster: int = 2) -> dict[str, Any]:
    """Cluster ALL accepted stage-1 tips with the autopilot's own tip definition (receptor-aligned pose RMSD <= 4 A without superposition AND sequence identity >= 0.7,
    leader clustering in sha256(lineage_id) order; configs/autopilot.yaml stage2.tip_cluster) to count how many independent tip clusters exist per stage-1 run and overall,
    and how many tips the K-per-cluster rule could select. Reuses glp1r_design.autopilot functions read-only (its feature cache ledger/autopilot_tipcache.json is only read)."""
    sys.path.insert(0, str(ROOT / "src"))
    from glp1r_design import autopilot as AP
    from glp1r_design.common import load_yaml

    cfg = load_yaml(ROOT / "configs" / "autopilot.yaml")
    tc = cfg["stage2"]["tip_cluster"]
    tips = pd.read_csv(out / "tips_inventory.tsv", sep="\t", keep_default_na=True)
    tips = tips[tips["struct_path"].notna()].copy()
    cache_in = ROOT / cfg["stage2"]["feature_cache"]
    cache: dict[str, Any] = json.loads(cache_in.read_text()) if cache_in.exists() else {}
    mine = out / "tip_features_cache.json"
    if mine.exists():
        cache.update(json.loads(mine.read_text()))
    todo = [r for r in tips.itertuples() if r.lineage_id not in cache]
    log(f"tipclusters: {len(tips)} accepted tips, {len(tips) - len(todo)} cached, {len(todo)} to featurise")
    for i, r in enumerate(todo):
        try:
            cache[r.lineage_id] = AP._tip_features({"cif": r.struct_path}, "6X18_active")
        except Exception as e:  # noqa: BLE001
            cache[r.lineage_id] = {"seq": None, "ca": None, "reason": f"{type(e).__name__}: {str(e)[:120]}"}
        if (i + 1) % 200 == 0:
            log(f"tipclusters: featurised {i + 1}/{len(todo)}")
    atomic_write_text(mine, json.dumps({k: cache[k] for k in tips["lineage_id"] if k in cache}))
    feats = {k: cache[k] for k in tips["lineage_id"]}
    rows, summ = [], {"definition": dict(tc), "K_per_tip_cluster": k_per_cluster}
    scopes = [("ALL_RUNS", tips)] + [(rid, g) for rid, g in tips.groupby("run_id")]
    for name, g in scopes:
        sub = {k: feats[k] for k in g["lineage_id"]}
        groups = AP.cluster_tips(sub, tc)
        sizes = sorted((len(v) for v in groups.values()), reverse=True)
        summ[name] = {"n_tips": len(g), "n_tip_clusters": len(groups), "singleton_clusters": int(sum(1 for z in sizes if z == 1)), "largest_cluster": sizes[0] if sizes else 0,
                      "tips_selectable_at_K": int(sum(min(k_per_cluster, z) for z in sizes)), "n_unfeaturised": int(sum(1 for v in sub.values() if not v.get("ca")))}
        if name == "ALL_RUNS":
            for ci, members in groups.items():
                for m in members:
                    rows.append({"lineage_id": m, "tip_cluster_all": f"TC{ci:04d}", "tip_cluster_size": len(members)})
    tc_df = pd.DataFrame(rows).merge(tips[["lineage_id", "run_id", "recipe_id", "stage", "extended", "n_pass", "n_samples"]], on="lineage_id", how="left")
    write_tsv(tc_df, out / "tip_clusters.tsv")
    ext = tc_df[tc_df["extended"] == 1]
    summ["extended_tips_cover_n_tip_clusters"] = int(ext["tip_cluster_all"].nunique())
    summ["extended_tips_with_pass_cover_n_tip_clusters"] = int(ext[ext["n_pass"] > 0]["tip_cluster_all"].nunique())
    write_json(summ, out / "tip_clusters_summary.json")
    return summ


# ================================================================================================== rejected-backbone sample / roots table
def pool_roots(pool: pd.DataFrame) -> pd.DataFrame:
    """Sequences vs backbones vs independent roots vs hotspot-draw tasks, per variant / recipe / family (the unit of independence is the root, then the task)."""
    rows = []
    for (var, rec, fam), g in pool.groupby(["variant", "recipe_id", "family"], dropna=False):
        rows.append({"variant": var, "recipe_id": rec, "family": fam, "sequences": len(g), "distinct_sequences": g["sequence"].nunique(), "backbones": g["lineage_id"].nunique(),
                     "independent_roots": g["root_id"].nunique(), "tasks": g["task_id"].nunique(), "sequences_per_backbone": len(g) / g["lineage_id"].nunique(),
                     "backbones_per_root": g["lineage_id"].nunique() / g["root_id"].nunique()})
    tot = {"variant": "ALL", "recipe_id": "ALL", "family": "ALL", "sequences": len(pool), "distinct_sequences": pool["sequence"].nunique(), "backbones": pool["lineage_id"].nunique(),
           "independent_roots": pool["root_id"].nunique(), "tasks": pool["task_id"].nunique(), "sequences_per_backbone": len(pool) / max(pool["lineage_id"].nunique(), 1),
           "backbones_per_root": pool["lineage_id"].nunique() / max(pool["root_id"].nunique(), 1)}
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([tot])], ignore_index=True)


def stage_rejected(out: Path, a: argparse.Namespace, workers: int) -> dict[str, Any]:
    """Topology of REJECTED backbones of a random sample of production tasks (archives rejected_backbones.tar.gz), analysed exactly like accepted ones (no US-align), so that
    the early filter's own bias toward / against topologies can be measured within the same tasks. Never alters any run directory (extraction goes below --out)."""
    import tarfile

    tasks = pd.read_csv(out / "yield_tasks.tsv", sep="\t", keep_default_na=True)
    rng = random.Random(a.seed)
    sel = []
    for rx, n in (("pep2_single", a.rej_pep2), ("pep1_single", a.rej_pep1), ("cmp_single", a.rej_cmp)):
        g = tasks[(tasks["stage"] == "prod") & (tasks["done"] == 1) & tasks["recipe_id"].str.contains(rx, na=False)]
        g = g[[(Path(ROOT) / "runs" / r / "tasks" / t / "rejected_backbones.tar.gz").exists() for r, t in zip(g["run_id"], g["task_id"])]]
        ids = list(g["task_id"])
        rng.shuffle(ids)
        sel += [(rx, t) for t in sorted(ids[:n])]
    rows = []
    tmp = out / "tmp_rej"
    tmp.mkdir(parents=True, exist_ok=True)
    for rx, t in sel:
        rec = tasks[tasks["task_id"] == t].iloc[0]
        td = ROOT / "runs" / rec["run_id"] / "tasks" / t
        idx = pd.read_csv(td / "rejected_backbones_index.tsv", sep="\t", dtype=str, keep_default_na=False)
        idx = idx[idx["design_file"].str.endswith(".cif")]
        dest = tmp / t
        dest.mkdir(exist_ok=True)
        with tarfile.open(td / "rejected_backbones.tar.gz") as tf:
            for m in tf.getmembers():
                if m.name.endswith(".cif") and not (dest / Path(m.name).name).exists():
                    tf.extract(m, path=dest, filter="data")
        for r in idx.itertuples():
            f = dest / "rejected_backbones" / r.design_file
            if f.exists():
                rows.append({"struct_path": str(f), "chain": "A", "src": "rejected_backbone", "lineage_id": r.lineage_id, "task_id": t, "run_id": rec["run_id"], "recipe_id": rec["recipe_id"],
                             "variant": rec["variant"], "family": rec["family"], "stage": "prod", "early_status": r.geom_early_status, "early_reasons": r.geom_early_reasons})
    items = pd.DataFrame(rows)
    log(f"rejected sample: {len(sel)} tasks, {len(items)} rejected backbones")
    a2 = argparse.Namespace(**{**vars(a), "no_usalign": True, "out": str(out / "rej")})
    (out / "rej").mkdir(exist_ok=True)
    res = stage_struct(items, out / "rej", workers, a2)
    d = pd.read_csv(out / "rej" / "backbone_descriptors.tsv", sep="\t", keep_default_na=True, low_memory=False)
    write_tsv(d, out / "rejected_sample_descriptors.tsv")
    shutil.rmtree(tmp, ignore_errors=True)
    return {"tasks": [t for _, t in sel], **res}


# ================================================================================================== structure summaries
def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    if df.empty:
        return "_(empty)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def stage_summary(out: Path, markdown: bool = False) -> dict[str, Any]:
    """Aggregate tables of backbone_descriptors.tsv (by variant / recipe / family): topology classes, helix lengths, kinks, TM/coverage vs references and vs the ideal helix."""
    d = pd.read_csv(out / "backbone_descriptors.tsv", sep="\t", keep_default_na=True, low_memory=False)
    d = d[d["error"].isna()] if "error" in d.columns else d
    res: dict[str, Any] = {"n_backbones": len(d), "ss_source": d["ss_source"].value_counts().to_dict()}
    lines = ["# pool_inventory structural summary", f"generated {utc_now()} by pool_inventory.py {VERSION}; {len(d)} backbones; descriptive only", ""]
    d["topology5"] = d["topology"].map({"single_helix_full": "single helix (>=80% helical)", "single_helix_plus_coil": "helix + long coil", "short_helix_mostly_coil": "helix + long coil",
                                         "helix_loop_helix": "two helices", "multi_helix_3plus": "three or more helices", "has_strand": "any strand", "no_helix": "no helix"})
    for grp in ("src", "variant", "recipe_id", "family"):
        if grp not in d.columns:
            continue
        t = d.groupby([grp, "topology5"]).size().unstack(fill_value=0)
        t["n"] = t.sum(axis=1)
        res[f"topology_by_{grp}"] = t.to_dict("index")
        lines += [f"## topology by {grp}", md_table(t.reset_index()), ""]
    num = ["n_res", "helix_fraction", "n_helices", "longest_helix", "max_global_bend_deg", "rg_ratio_ideal_helix", "lr_contacts_per_res", "tm_to_ideal_helix", "tm_q_glp1", "qcov_glp1", "tm_q_ex4", "qcov_ex4",
           "tm_q_all", "qcov_all", "ideal_tm_q_all", "ideal_qcov_all", "delta_tm_q_all_vs_ideal_helix", "ka_rule_flag", "ideal_ka_rule_flag", "psea_common_helix_rule", "any_kinked_helix", "any_strand_residue"]
    num = [c for c in num if c in d.columns]
    agg = d.groupby("variant")[num].mean().round(3).reset_index()
    lines += ["## means by variant", md_table(agg), ""]
    write_tsv(agg, out / "summary_means_by_variant.tsv")
    write_json(res, out / "struct_summary.json")
    if markdown:
        print("\n".join(lines))
    return res


# ================================================================================================== CLI
def add_common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--out", required=True, help="output directory (created; everything is written below it)")
    ap.add_argument("--ledger", action="store_true", help="use the project ledger (ledger/designs.parquet + the accepted lineages found under --runs-glob) as the pool")
    ap.add_argument("--ledger-dir", default=str(ROOT / "ledger"))
    ap.add_argument("--candidates", nargs="*", default=[], help="candidate tables (tsv/csv/parquet; globs allowed; column aliases in ALIASES)")
    ap.add_argument("--backbones", nargs="*", default=[], help="structure files / globs (designed chain selected by --chain)")
    ap.add_argument("--chain", default="auto", help="designed chain id for --backbones (auto = shortest protein chain)")
    ap.add_argument("--runs-glob", default="runs/2026*/tasks/*", help="generation task directories (relative to the project root) for the yield tables")
    ap.add_argument("--novelty-results", nargs="*", default=[], help="novelty_results.tsv files (cand_id + nov_* columns) to relate to the descriptors")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    ap.add_argument("--force", action="store_true", help="recompute cached results")
    ap.add_argument("--dssp", default=None, help="mkdssp executable (default: $MKDSSP, PATH, `module load DSSP/4.4.7-GCC-12.2.0`)")
    ap.add_argument("--no-dssp", action="store_true", help="use only the phi/psi classifier")
    ap.add_argument("--usalign", default=None)
    ap.add_argument("--no-usalign", action="store_true")
    ap.add_argument("--ref-dir", default=None, help="known-agonist reference chains (default data/processed/novelty/known_agonist_structures)")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--markdown", action="store_true", help="print the structural summary tables as markdown to stdout (no file is written)")
    ap.add_argument("--max-backbones", type=int, default=0, help="debug: analyse at most this many NEW structures")
    ap.add_argument("--local-max", type=int, default=150, help="max structures analysed outside Slurm")
    ap.add_argument("--seed", type=int, default=20261013, help="seed of the random task sample of `rejected`")
    ap.add_argument("--rej-pep2", type=int, default=12, help="`rejected`: number of PEP2 single-stage production tasks sampled")
    ap.add_argument("--rej-pep1", type=int, default=4)
    ap.add_argument("--rej-cmp", type=int, default=4)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pool_inventory.py", description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("yield", "tips", "seq", "struct", "relate", "all", "summary", "tipclusters", "rejected", "roots"):
        add_common(sub.add_parser(name, help=f"stage: {name}"))
    a = ap.parse_args(list(argv) if argv is not None else None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"version": VERSION, "utc": utc_now(), "cmd": a.cmd}
    pool = build_pool(a) if a.cmd in ("seq", "struct", "all", "relate", "summary", "roots") else pd.DataFrame()
    if a.cmd == "yield" or (a.cmd == "all" and a.ledger) or (a.ledger and a.cmd in ("struct", "tips", "relate", "rejected", "tipclusters") and not (out / "yield_tasks.tsv").exists()):
        res["yield"] = stage_yield(out, a.runs_glob, a.workers, a.force)
    if (a.cmd in ("yield", "tips") or (a.cmd == "all" and a.ledger)) and (out / "yield_tasks.tsv").exists():
        res["tips"] = stage_tips(out)
        res["taskdep"] = {k: v for k, v in stage_taskdep(out).items()}
    if a.cmd in ("seq", "all") and len(pool):
        write_tsv(pool_roots(pool), out / "pool_roots.tsv")
        sig = sha1(VERSION, json.dumps(CONV, sort_keys=True), len(pool), hashlib.sha1("\n".join(sorted(f"{c}:{q}:{l}:{r}" for c, q, l, r in zip(pool["cand_id"], pool["sequence"], pool["lineage_id"], pool["root_id"]))).encode()).hexdigest())
        sf = out / "seq_summary.json"
        if not a.force and sf.exists() and (out / "seq_clusters.tsv").exists() and json.loads(sf.read_text()).get("input_signature") == sig:
            log("seq: inputs unchanged since the last run (signature match); skipped (use --force to recompute)")
            res["seq"] = {"skipped": "unchanged", "input_signature": sig}
        else:
            res["seq"] = stage_seq(pool, out, a.workers)
            res["seq"]["input_signature"] = sig
            write_json(res["seq"], sf)
    if a.cmd in ("struct", "all", "relate"):
        items = collect_backbone_items(a, out, pool)
        if len(items):
            res["struct"] = stage_struct(items, out, a.workers, a)
            res["struct_summary"] = stage_summary(out, a.markdown)
        else:
            log("struct: no structures to analyse")
    if a.cmd in ("relate", "all") and a.novelty_results and (out / "backbone_descriptors.tsv").exists():
        res["relate"] = stage_relate(out, a.novelty_results)
    if a.cmd == "tipclusters":
        res["tipclusters"] = stage_tipclusters(out, a.workers)
    if a.cmd == "rejected":
        res["rejected"] = stage_rejected(out, a, a.workers)
    if a.cmd == "roots" and len(pool):
        write_tsv(pool_roots(pool), out / "pool_roots.tsv")
    if a.cmd == "summary" and (out / "backbone_descriptors.tsv").exists():
        res["struct_summary"] = stage_summary(out, a.markdown)
    write_json(res, out / f"run_{a.cmd}.json")
    log("done", json.dumps({k: (v if not isinstance(v, dict) else list(v)[:6]) for k, v in res.items()}, default=_json_default)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

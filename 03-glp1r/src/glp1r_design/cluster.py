"""Diversity clustering of candidates (`glp1r predict cluster ...`, `python -m glp1r_design.cluster ...`).

Four distinct clusterings are computed and stored separately (columns `clu_*`, one row per cand_id, `ledger/evidence/clusters_<tag>.tsv`, the file pattern the ledger merges):

  clu_sequence_id    sequence identity (global alignment identity over the LONGER sequence, so coverage is built in; or MMseqs2 easy-cluster for large sets)
  clu_backbone_id    backbone/topology: designed-chain C-alpha RMSD after optimal superposition of the two designed chains on each other (best ungapped register
                     within +-max_shift residues, overlap >= min_overlap of the longer chain) -- independent of where the chain sits on the receptor
  clu_pose_id        receptor-aligned interface pose: designed-chain C-alpha RMSD with NO superposition, both chains in the 6X18 TMD-core reference frame
                     (index-aligned from the N-terminus, overlap >= min_overlap): the tip register and the placement on the receptor both count
  clu_contact_fp_id  contact fingerprint: Jaccard of the receptor-residue contact sets (UniProt positions, heavy-atom cutoff of configs/geometry.yaml), ECD and TMD
                     separately; two candidates are similar only if BOTH domain Jaccards reach the threshold (an empty-vs-empty domain counts as identical)
  clu_pose_group     the portfolio-constraint group = (backbone cluster, pose cluster) pair: candidates are 'closely related' iff they share BOTH; the policy
                     "at most N closely related candidates per group" (configs/campaign.yaml max_candidates_per_backbone_cluster) is applied on this id

Clustering algorithm: deterministic LEADER clustering (items sorted by a stable key; an item joins the first earlier representative within the threshold,
else founds a cluster). Every member is within the threshold of its representative; members of one cluster are NOT guaranteed to be within the threshold of
each other (reported as `max_member_distance`). All thresholds are screening conventions with a stated sensitivity (`--sensitivity`), never fitted to admit
preferred candidates. Pose/backbone/contact clustering needs structures: the stratum (receptor model, terminal scenario, predictor, template mode) is explicit,
strata are never pooled; with `--source design` the design-step structures are used instead (labelled).
Independent generation lineage counts per family are reported next to the clusters (correlated sequences of one backbone count once).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import geometry as G
from . import paths
from .common import atomic_write_json, atomic_write_text, get_logger, utc_now_iso

log = get_logger("glp1r.cluster")

# Screening conventions (NOT evidence-backed constants); see configs/cluster.yaml for the documented copy.
DEFAULTS: dict[str, Any] = {
    "sequence": {"min_identity": 0.7, "method": "auto", "mmseqs_threshold_n": 3000, "mmseqs_cov": 0.8, "mmseqs_sensitivity": 7.5},
    "backbone": {"method": "rmsd", "max_rmsd_A": 3.0, "min_overlap": 0.8, "max_shift": 8, "min_tm": 0.5},
    "pose": {"max_rmsd_A": 4.0, "min_overlap": 0.8},
    "contact": {"min_jaccard": 0.7, "cutoff_A": None},          # None = geometry params contacts.cutoff_A
    "max_per_group": 2,
}


def load_cluster_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    f = paths.CONFIGS / "cluster.yaml"
    if f.exists():
        from .common import load_yaml
        for k, v in (load_yaml(f) or {}).items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


# --------------------------------------------------------------------------------------------------------------------------------- geometry helpers
def kabsch_superpose(p: np.ndarray, q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """RMSD after optimal rigid superposition of p onto q (rows = corresponding points) and the transform (R, t): p @ R.T + t ~ q."""
    pc, qc = p.mean(0), q.mean(0)
    H = (p - pc).T @ (q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = qc - pc @ R.T
    diff = p @ R.T + t - q
    return float(np.sqrt((diff ** 2).sum(1).mean())), R, t


def ca_rmsd(a: np.ndarray, b: np.ndarray) -> float | None:
    """Plain RMSD (no superposition) over residues finite in both arrays of equal length; None when fewer than 3 pairs."""
    if a.shape != b.shape:
        return None
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    if ok.sum() < 3:
        return None
    return float(np.sqrt(((a[ok] - b[ok]) ** 2).sum(1).mean()))


def rmsd_super(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    if ok.sum() < 3:
        return None
    return kabsch_superpose(a[ok], b[ok])[0]


@dataclasses.dataclass
class PoseFeatures:
    ok: bool
    reason: str | None = None
    source: str = ""
    n_res: int = 0
    seq: str = ""
    ca: np.ndarray | None = None               # (n,3) designed-span C-alpha in the REFERENCE frame
    bb: np.ndarray | None = None               # (n,3,3) N, CA, C in the reference frame (NaN where missing)
    contacts: dict[str, frozenset] | None = None   # group ('ecd'|'tmd'|'ecl'|'other') -> UniProt positions contacted by the designed span
    align_rmsd: float | None = None
    numbering_mode: str | None = None
    tip_n: int = 8


def pose_features(structure: str | Path, model_id: str, receptor_chain: Any = "auto", designed_chain: Any = "rest", *, numbering: str = "auto",
                  design_range: tuple[int, int] | None = None, backbone_only: bool | None = None, params: G.Params | None = None) -> PoseFeatures:
    """Designed-chain geometry in the reference model's TMD-core frame (same alignment/numbering code path as `evaluate geometry`). A structure that cannot be
    loaded, numbered or aligned returns ok=False with the reason (never a zero-filled pose)."""
    P = params or G.load_params()
    try:
        ref = G.get_reference(model_id)
        a, b = (design_range or (None, None))
        cx = G.load_complex(structure, receptor_chain, designed_chain, reference=ref, receptor_numbering=numbering, backbone_only=backbone_only, params=P,
                            design_first_residue=a, design_last_residue=b)
        al = G.align_to_reference(cx, ref, P)
        if not al.ok:
            return PoseFeatures(False, f"alignment failed: {al.reason}", str(structure))
        cr = cx.transformed(al.R, al.t)
        part, _ = cr.design_part()
        n = part.n_res
        ca = part.ca_xyz()
        bb = np.full((n, 3, 3), np.nan)
        for k, nm in enumerate(("N", "CA", "C")):
            m = (part.atom_name == nm) & part.real
            bb[part.res_idx[m], k] = part.xyz[m]
        # contacts (heavy atoms of the designed span vs receptor, in the reference frame)
        from scipy.spatial import cKDTree

        cut = float(P["contacts.cutoff_A"])
        rec = cr.receptor
        pos_atom = np.where(rec.res_idx >= 0, cx.receptor_uniprot[rec.res_idx], -1)
        mr = rec.real & (pos_atom > 0)
        dm = part.real
        contacts: dict[str, set] = {"ecd": set(), "tmd": set(), "ecl": set(), "other": set()}
        if mr.any() and dm.any():
            tree = cKDTree(rec.xyz[mr])
            hits = tree.query_ball_point(part.xyz[dm], r=cut)
            rp = pos_atom[mr]
            for h in hits:
                for j in h:
                    contacts[ref.group_of(int(rp[j]))].add(int(rp[j]))
        return PoseFeatures(True, None, str(structure), n, part.aa, ca, bb, {k: frozenset(v) for k, v in contacts.items()}, al.rmsd_A, cx.numbering.get("mode"),
                            int(P["segments.tip_length"]))
    except (G.GeometryError, ValueError, KeyError, OSError, RuntimeError) as e:
        return PoseFeatures(False, f"{type(e).__name__}: {str(e)[:200]}", str(structure))


def design_vs_prediction_rmsd(d: PoseFeatures, p: PoseFeatures) -> tuple[float | None, float | None]:
    """(backbone N/CA/C RMSD of the whole designed chain, same for the first `tip_n` residues) between two receptor-aligned designed chains of equal length."""
    if d.bb is None or p.bb is None or d.n_res != p.n_res:
        return None, None

    def rms(x: np.ndarray, y: np.ndarray) -> float | None:
        a, b = x.reshape(-1, 3), y.reshape(-1, 3)
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        return float(np.sqrt(((a[ok] - b[ok]) ** 2).sum(1).mean())) if ok.sum() >= 3 else None

    k = min(p.tip_n, p.n_res)
    return rms(d.bb, p.bb), rms(d.bb[:k], p.bb[:k])


# --------------------------------------------------------------------------------------------------------------------------------- distances
def backbone_distance(a: np.ndarray, b: np.ndarray, *, min_overlap: float = 0.8, max_shift: int = 8) -> float:
    """Topology distance: minimum, over ungapped registers |shift| <= max_shift with overlap >= min_overlap*max(La, Lb), of the C-alpha RMSD after optimal
    superposition. inf when no register qualifies (e.g. very different lengths)."""
    la, lb = len(a), len(b)
    need = int(math.ceil(min_overlap * max(la, lb)))
    best = math.inf
    for s in range(-max_shift, max_shift + 1):
        i0, j0 = max(0, s), max(0, -s)
        n = min(la - i0, lb - j0)
        if n < max(need, 3):
            continue
        v = rmsd_super(a[i0:i0 + n], b[j0:j0 + n])
        if v is not None and v < best:
            best = v
    return best


def pose_distance(a: np.ndarray, b: np.ndarray, *, min_overlap: float = 0.8) -> float:
    """Receptor-aligned pose distance: index-aligned from the N-terminus, no superposition; inf when the overlap is below min_overlap of the longer chain."""
    n = min(len(a), len(b))
    if n < max(3, math.ceil(min_overlap * max(len(a), len(b)))):
        return math.inf
    v = ca_rmsd(a[:n], b[:n])
    return math.inf if v is None else v


def jaccard(a: frozenset | set, b: frozenset | set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def contact_similarity(a: Mapping[str, frozenset], b: Mapping[str, frozenset]) -> float:
    """min(Jaccard ECD, Jaccard TMD): two fingerprints are alike only if both domains agree."""
    return min(jaccard(a.get("ecd", frozenset()), b.get("ecd", frozenset())), jaccard(a.get("tmd", frozenset()), b.get("tmd", frozenset())))


# --------------------------------------------------------------------------------------------------------------------------------- US-align topology (compact proteins)
_THREE = dict(zip("ACDEFGHIKLMNPQRSTVWY", "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split()))


def usalign_exe() -> str:
    return os.environ.get("USALIGN") or str(paths.EGFR_RO / "tools" / "USalign")


def write_ca_pdb(path: Path, ca: np.ndarray, seq: str) -> None:
    """C-alpha-only PDB (chain A) for US-align; residues without a finite C-alpha are skipped."""
    lines = []
    for i, (xyz, aa) in enumerate(zip(ca, seq), start=1):
        if np.isfinite(xyz).all():
            lines.append(f"ATOM  {i:5d}  CA  {_THREE.get(aa, 'GLY')} A{i:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C")
    atomic_write_text(path, "\n".join(lines) + "\nEND\n")


def usalign_tm(a_pdb: Path, b_pdb: Path, exe: str | None = None) -> tuple[float, float] | None:
    """(TM-score normalised by chain a, by chain b) from `USalign -outfmt 2`; None when the tool fails. Sequence-independent structural alignment."""
    pr = subprocess.run([exe or usalign_exe(), str(a_pdb), str(b_pdb), "-outfmt", "2"], capture_output=True, text=True)
    if pr.returncode != 0:
        return None
    for line in pr.stdout.splitlines():
        t = line.split("\t")
        if len(t) >= 4 and not line.startswith("#"):
            try:
                return float(t[2]), float(t[3])
            except ValueError:
                return None
    return None


# --------------------------------------------------------------------------------------------------------------------------------- leader clustering
def leader_cluster(keys: Sequence[str], dist: Callable[[str, str], float], threshold: float, *, order: Sequence[str] | None = None) -> dict[str, Any]:
    """Deterministic leader clustering on `dist(a, b) <= threshold`. `order` (default sorted keys) fixes both the representative choice and the cluster numbering.
    Returns {'cluster_of': {key: int}, 'rep_of': {cluster: key}, 'max_member_distance': float}."""
    ordered = list(order) if order is not None else sorted(keys)
    reps: list[str] = []
    cluster_of: dict[str, int] = {}
    worst = 0.0
    for k in ordered:
        hit = None
        for ci, r in enumerate(reps):
            d = dist(r, k)
            if d <= threshold:
                hit = ci
                worst = max(worst, d)
                break
        if hit is None:
            reps.append(k)
            hit = len(reps) - 1
        cluster_of[k] = hit
    return {"cluster_of": cluster_of, "rep_of": {i: r for i, r in enumerate(reps)}, "max_member_distance": worst}


# --------------------------------------------------------------------------------------------------------------------------------- sequence clustering
def seq_identity(a: str, b: str) -> float:
    """Global-alignment identity over the LONGER sequence (matches / max(len)); gaps cost, so coverage is built in. Symmetric."""
    from Bio import Align

    if not hasattr(seq_identity, "_al"):
        al = Align.PairwiseAligner(mode="global")
        al.match_score, al.mismatch_score, al.open_gap_score, al.extend_gap_score = 1.0, 0.0, -1.0, -0.5
        seq_identity._al = al        # type: ignore[attr-defined]
    al = seq_identity._al           # type: ignore[attr-defined]
    if a == b:
        return 1.0
    aln = al.align(a, b)[0]
    n_match = sum(1 for (s1, e1), (s2, e2) in zip(*aln.aligned) for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return n_match / max(len(a), len(b))


def mmseqs_cluster(seqs: Mapping[str, str], min_id: float, cov: float, sensitivity: float, workdir: Path, threads: int = 4) -> dict[str, str]:
    """MMseqs2 easy-cluster (greedy set cover, coverage mode 0 = both) -> {member: representative}. Parameters are recorded by the caller."""
    mm = os.environ.get("MMSEQS") or str(paths.EGFR_RO / "tools" / "mmseqs_static" / "bin" / "mmseqs")
    if not Path(mm).exists():
        raise FileNotFoundError(f"mmseqs binary not found: {mm}")
    workdir.mkdir(parents=True, exist_ok=True)
    fa = workdir / "seqs.fasta"
    atomic_write_text(fa, "".join(f">{k}\n{v}\n" for k, v in sorted(seqs.items())))
    pref = str(workdir / "clu")
    cmd = [mm, "easy-cluster", str(fa), pref, str(workdir / "tmp"), "--min-seq-id", str(min_id), "-c", str(cov), "--cov-mode", "0", "-s", str(sensitivity), "-k", "5",
           "--threads", str(threads), "-v", "1"]
    pr = subprocess.run(cmd, capture_output=True, text=True)
    if pr.returncode != 0:
        raise RuntimeError(f"mmseqs easy-cluster failed rc={pr.returncode}: {pr.stderr[-300:]}")
    out = {}
    for line in Path(pref + "_cluster.tsv").read_text().splitlines():
        rep, mem = line.split("\t")
        out[mem] = rep
    return out


def cluster_sequences(seqs: Mapping[str, str], cfg: Mapping | None = None, workdir: Path | None = None) -> dict[str, Any]:
    cfg = (cfg or load_cluster_config())["sequence"]
    method = cfg["method"]
    if method == "auto":
        method = "mmseqs" if len(seqs) > cfg["mmseqs_threshold_n"] else "python_global_identity"
    keys = sorted(seqs, key=lambda k: (-len(seqs[k]), k))
    params = {"method": method, "min_identity": cfg["min_identity"]}
    if method == "python_global_identity":
        res = leader_cluster(keys, lambda r, k: 1.0 - seq_identity(seqs[r], seqs[k]), 1.0 - cfg["min_identity"], order=keys)
        res["params"] = {**params, "identity": "matches / max(len) in a global alignment (match 1, mismatch 0, gap open -1, extend -0.5)", "algorithm": "leader"}
        return res
    wd = workdir or Path(tempfile.mkdtemp(prefix="mmseqs_", dir=str(paths.TMP)))
    rep_of = mmseqs_cluster(seqs, cfg["min_identity"], cfg["mmseqs_cov"], cfg["mmseqs_sensitivity"], wd)
    reps = sorted(set(rep_of.values()), key=lambda k: (-len(seqs[k]), k))
    idx = {r: i for i, r in enumerate(reps)}
    return {"cluster_of": {k: idx[rep_of.get(k, k)] for k in seqs}, "rep_of": {i: r for r, i in idx.items()}, "max_member_distance": None,
            "params": {**params, "coverage": cfg["mmseqs_cov"], "cov_mode": 0, "sensitivity": cfg["mmseqs_sensitivity"], "k": 5, "algorithm": "mmseqs2 easy-cluster (set cover)"}}


# --------------------------------------------------------------------------------------------------------------------------------- table assembly
def _read_tsv(path: str | Path) -> list[dict]:
    p = Path(path)
    with open(p, newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh, delimiter="," if p.suffix == ".csv" else "\t")]


def expand_paths(patterns: Sequence[str]) -> list[str]:
    """Shell-style globs given quoted on the command line are expanded here; a literal existing path is kept; no match is an error (never silently empty)."""
    import glob

    out: list[str] = []
    for p in patterns:
        hits = sorted(glob.glob(p)) or ([p] if Path(p).exists() else [])
        if not hits:
            raise FileNotFoundError(f"no file matches {p!r}")
        out += hits
    return out


def group_ids(backbone: Mapping[str, int], pose: Mapping[str, int]) -> dict[str, str]:
    return {k: f"BB{backbone[k]:04d}|PO{pose[k]:04d}" for k in backbone if k in pose}


def cluster_candidates(items: Mapping[str, Mapping[str, Any]], cfg: Mapping | None = None, *, workdir: Path | None = None) -> dict[str, Any]:
    """items: cand_id -> {'seq': str, 'pose': PoseFeatures|None, 'family': str|None, 'lineage_id': str|None, 'rank_key': sortable}.
    Candidates without a usable pose get null backbone/pose/contact ids (never a fabricated singleton) and are listed in `no_structure`."""
    cfg = cfg or load_cluster_config()
    keys = sorted(items, key=lambda k: (items[k].get("rank_key", 0), k))
    out: dict[str, Any] = {"params": {k: cfg[k] for k in ("sequence", "backbone", "pose", "contact", "max_per_group")}}
    seqs = {k: items[k]["seq"] for k in items}
    sres = cluster_sequences(seqs, cfg, workdir)
    out["sequence"] = sres
    with_pose = [k for k in keys if items[k].get("pose") is not None and items[k]["pose"].ok]
    out["no_structure"] = {k: (items[k]["pose"].reason if items[k].get("pose") is not None else "no structure supplied") for k in keys if k not in with_pose}
    pf = {k: items[k]["pose"] for k in with_pose}
    b, p, c = cfg["backbone"], cfg["pose"], cfg["contact"]
    if b.get("method", "rmsd") == "usalign":
        td = Path(tempfile.mkdtemp(prefix="usalign_", dir=str(paths.TMP)))
        for k in with_pose:
            write_ca_pdb(td / f"{k}.pdb", pf[k].ca, pf[k].seq)

        def tm_dist(r: str, k: str) -> float:
            v = usalign_tm(td / f"{r}.pdb", td / f"{k}.pdb")
            return math.inf if v is None else 1.0 - min(v)         # TM normalised by the SHORTER-covered chain: both normalisations must reach min_tm

        out["backbone"] = leader_cluster(with_pose, tm_dist, 1.0 - float(b.get("min_tm", 0.5)), order=with_pose)
        out["backbone"]["params"] = {"method": "usalign", "min_tm": b.get("min_tm", 0.5), "statistic": "min(TM1, TM2)", "tool": usalign_exe()}
    else:
        out["backbone"] = leader_cluster(with_pose, lambda r, k: backbone_distance(pf[r].ca, pf[k].ca, min_overlap=b["min_overlap"], max_shift=b["max_shift"]), b["max_rmsd_A"], order=with_pose)
        out["backbone"]["params"] = {"method": "rmsd", **{k_: b[k_] for k_ in ("max_rmsd_A", "min_overlap", "max_shift")}}
    out["pose"] = leader_cluster(with_pose, lambda r, k: pose_distance(pf[r].ca, pf[k].ca, min_overlap=p["min_overlap"]), p["max_rmsd_A"], order=with_pose)
    out["contact"] = leader_cluster(with_pose, lambda r, k: 1.0 - contact_similarity(pf[r].contacts, pf[k].contacts), 1.0 - c["min_jaccard"], order=with_pose)
    out["pose_group"] = group_ids(out["backbone"]["cluster_of"], out["pose"]["cluster_of"])
    # independent lineage counts per family and cluster statistics (items[k]['lineage_id'] is the ROOT lineage for staged chains, see build_items)
    lin: dict[str, set] = defaultdict(set)
    for k in items:
        lin[str(items[k].get("family") or "unknown")].add(items[k].get("lineage_id") or f"seq:{k}")
    out["lineages_per_family"] = {f: len(v) for f, v in sorted(lin.items())}
    out["stats"] = {name: cluster_stats(out[name]["cluster_of"]) for name in ("sequence", "backbone", "pose", "contact")}
    out["stats"]["pose_group"] = cluster_stats({k: v for k, v in out["pose_group"].items()})
    return out


def cluster_stats(cluster_of: Mapping[str, Any]) -> dict:
    cnt = Counter(cluster_of.values())
    n = sum(cnt.values())
    if n == 0:
        return {"n_items": 0, "n_clusters": 0}
    p = np.array(sorted(cnt.values(), reverse=True), float) / n
    return {"n_items": n, "n_clusters": len(cnt), "largest": int(max(cnt.values())), "singletons": int(sum(1 for v in cnt.values() if v == 1)),
            "effective_n_clusters_inverse_simpson": float(1.0 / (p ** 2).sum())}


def select_with_group_cap(order: Sequence[str], group: Mapping[str, str], cap: int) -> tuple[list[str], list[str]]:
    """Walk candidates in the given priority order and keep at most `cap` per pose group (the portfolio constraint); candidates without a group are kept
    (an unknown group cannot be shown to be redundant) but reported. Returns (kept, dropped)."""
    seen: Counter = Counter()
    kept, dropped = [], []
    for k in order:
        g = group.get(k)
        if g is None:
            kept.append(k)
            continue
        if seen[g] < cap:
            seen[g] += 1
            kept.append(k)
        else:
            dropped.append(k)
    return kept, dropped


CLU_COLUMNS = ["cand_id", "clu_sequence_id", "clu_backbone_id", "clu_pose_id", "clu_contact_fp_id", "clu_pose_group", "clu_sequence_rep", "clu_backbone_rep", "clu_pose_rep",
               "clu_contact_fp_rep", "clu_pose_group_size", "clu_pose_source", "clu_stratum"]


def write_clusters(res: Mapping[str, Any], items: Mapping[str, Mapping], out: Path, *, tag: str, stratum: Mapping[str, Any], source: str) -> Path:
    def cid(prefix: str, name: str, k: str) -> str | None:
        v = res[name]["cluster_of"].get(k)
        return None if v is None else f"{prefix}{v:04d}"

    def rep(name: str, k: str) -> str | None:
        v = res[name]["cluster_of"].get(k)
        return None if v is None else res[name]["rep_of"][v]

    sizes = Counter(res["pose_group"].values())
    lines = ["\t".join(CLU_COLUMNS)]
    for k in sorted(items):
        row = {"cand_id": k, "clu_sequence_id": cid("SQ", "sequence", k), "clu_backbone_id": cid("BB", "backbone", k), "clu_pose_id": cid("PO", "pose", k),
               "clu_contact_fp_id": cid("CF", "contact", k), "clu_pose_group": res["pose_group"].get(k), "clu_sequence_rep": rep("sequence", k), "clu_backbone_rep": rep("backbone", k),
               "clu_pose_rep": rep("pose", k), "clu_contact_fp_rep": rep("contact", k), "clu_pose_group_size": sizes.get(res["pose_group"].get(k)) if k in res["pose_group"] else None,
               "clu_pose_source": source, "clu_stratum": json.dumps(stratum, sort_keys=True)}
        lines.append("\t".join("" if row[c] is None else str(row[c]) for c in CLU_COLUMNS))
    atomic_write_text(out, "\n".join(lines) + "\n")
    meta = {"schema": "clusters/v1", "tag": tag, "created_utc": utc_now_iso(), "n_candidates": len(items), "stratum": stratum, "pose_source": source, "params": res["params"],
            "sequence_params": res["sequence"].get("params"), "backbone_params": res["backbone"].get("params"), "stats": res["stats"], "lineages_per_family": res["lineages_per_family"], "no_structure": res["no_structure"],
            "max_member_distance": {n: res[n]["max_member_distance"] for n in ("sequence", "backbone", "pose", "contact")},
            "definitions": {"clu_pose_group": "(backbone cluster, pose cluster) pair: 'closely related' = both equal; portfolio cap = max_per_group per group",
                            "leader": "deterministic leader clustering; members are within the threshold of their representative, not necessarily of each other"},
            "note": "screening conventions (not evidence-backed constants); structures come from the stated stratum only, strata are never pooled"}
    atomic_write_json(out.with_suffix(".params.json"), meta)
    return out


# --------------------------------------------------------------------------------------------------------------------------------- CLI
def build_items(args: argparse.Namespace) -> tuple[dict[str, dict], dict, str]:
    cands: dict[str, dict] = {}
    for f in expand_paths(args.candidates):
        for r in _read_tsv(f):
            seq = (r.get("sequence") or "").strip().upper()
            if not r.get("cand_id") or not seq:
                continue
            # independent-lineage unit: the ROOT lineage. Stage-2 chains are extensions of ONE campaign-generated stage-1 tip (gen_root_lineage_id): their backbones share the
            # tip and are dependent, so counting each extension's own lineage_id would overstate independent lineages (real data: 114 backbones from 20 roots)
            cands.setdefault(r["cand_id"], {"seq": seq, "family": r.get("family"), "lineage_id": (r.get("gen_root_lineage_id") or "").strip() or r.get("lineage_id"),
                                            "design_structure": r.get("structure_path"), "rank_key": 0})
    stratum = {"receptor_model_id": args.model_id, "terminal_scenario": args.scenario, "predictor": args.predictor, "template_mode": "receptor_template_only"}
    source = args.source
    if source == "design":
        for k, c in cands.items():
            if c["design_structure"]:
                c["pose"] = pose_features(paths.ROOT / c["design_structure"], args.model_id, "auto", "rest", numbering="auto", backbone_only=True)
        return cands, {**stratum, "terminal_scenario": "design_step", "predictor": "design"}, "design"
    # predictions: choose, per candidate, the medoid structure among seeds of the requested stratum (min summed designed-chain pose RMSD to the others)
    preds: dict[str, list[dict]] = defaultdict(list)
    for f in expand_paths(args.predictions):
        for r in _read_tsv(f):
            if (r.get("status") == "ok" and r.get("model_id") == args.model_id and r.get("terminal_scenario") == args.scenario and r.get("predictor") == args.predictor
                    and r.get("template_mode") == "receptor_template_only" and r.get("structure_path")):
                preds[r["cand_id"]].append(r)
    numbering = "boltz2_index" if args.predictor == "boltz2" else "auto"
    for k, c in cands.items():
        rows = sorted(preds.get(k, []), key=lambda r: r["prediction_id"])
        if not rows:
            continue
        feats = [(r, pose_features(paths.ROOT / r["structure_path"], args.model_id, "A", "B", numbering=numbering,
                                   design_range=(int(r["design_first_residue"]), int(r["design_last_residue"])))) for r in rows]
        good = [(r, p) for r, p in feats if p.ok]
        if not good:
            c["pose"] = feats[0][1]
            continue
        if len(good) == 1:
            best = good[0]
        else:
            tot = [(sum(pose_distance(p.ca, q.ca, min_overlap=0.0) for _, q in good if q is not p), r["prediction_id"], (r, p)) for r, p in good]
            best = min(tot, key=lambda t: (t[0], t[1]))[2]
        c["pose"] = best[1]
        c["pose_prediction_id"] = best[0]["prediction_id"]
        c["rank_key"] = -(float(best[0].get("pred_iptm") or 0.0))
    return cands, stratum, "predictions"


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--candidates", nargs="+", required=True, help="candidate tables (cand_id, sequence, family, lineage_id, structure_path)")
    ap.add_argument("--predictions", nargs="*", default=[], help="predictions.tsv files (source=predictions)")
    ap.add_argument("--source", choices=["predictions", "design"], default="predictions")
    ap.add_argument("--model-id", default="6X18_active")
    ap.add_argument("--scenario", default="mature")
    ap.add_argument("--predictor", default="boltz2")
    ap.add_argument("--tag", required=True, help="evidence name: ledger/evidence/clusters_<tag>.tsv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seq-identity", type=float)
    ap.add_argument("--backbone-rmsd", type=float)
    ap.add_argument("--backbone-method", choices=["rmsd", "usalign"], help="usalign: TM-score topology clustering for compact proteins (min(TM1,TM2) >= --min-tm)")
    ap.add_argument("--min-tm", type=float)
    ap.add_argument("--pose-rmsd", type=float)
    ap.add_argument("--contact-jaccard", type=float)
    ap.add_argument("--max-per-group", type=int)


def run(a: argparse.Namespace) -> int:
    cfg = load_cluster_config()
    if a.seq_identity is not None:
        cfg["sequence"]["min_identity"] = a.seq_identity
    if a.backbone_rmsd is not None:
        cfg["backbone"]["max_rmsd_A"] = a.backbone_rmsd
    if a.backbone_method:
        cfg["backbone"]["method"] = a.backbone_method
    if a.min_tm is not None:
        cfg["backbone"]["min_tm"] = a.min_tm
    if a.pose_rmsd is not None:
        cfg["pose"]["max_rmsd_A"] = a.pose_rmsd
    if a.contact_jaccard is not None:
        cfg["contact"]["min_jaccard"] = a.contact_jaccard
    if a.max_per_group is not None:
        cfg["max_per_group"] = a.max_per_group
    items, stratum, source = build_items(a)
    res = cluster_candidates(items, cfg)
    out = Path(a.out or paths.LEDGER / "evidence" / f"clusters_{a.tag}.tsv")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_clusters(res, items, out, tag=a.tag, stratum=stratum, source=source)
    print(json.dumps({"out": str(out), "n_candidates": len(items), "stats": res["stats"], "lineages_per_family": res["lineages_per_family"],
                      "n_without_structure": len(res["no_structure"])}, indent=1))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="glp1r predict cluster", description=__doc__.split("\n")[0])
    add_arguments(ap)
    return run(ap.parse_args(list(argv) if argv is not None else None))


if __name__ == "__main__":
    raise SystemExit(main())

"""BoltzGen receptor-conditioned generation adapters with an early geometric filter (`glp1r generate ...`).

Scientific frame: new chains are sampled FROM SCRATCH
against receptor coordinates only (a prepared receptor crop with the reference ligand chain absent). Hotspot residue lists are RECEPTOR
residue sets from ``regions.json`` with evidence tags; no ligand sequence or coordinates ever enter a generation input. BoltzGen cannot flag
residues of the designed chain and nothing forces a designed terminus to touch a receptor region (reports/backends.md 3.3), therefore terminal
placement is decided by a post-generation geometric filter (``geometry.early_filter``) applied to every backbone BEFORE inverse folding and
refolding; rejected backbones are MOVED aside (never deleted) and acceptance is tallied by reason with independent-lineage denominators.

Task layout (created by ``glp1r campaign`` / ``generate launch``; ``task_spec.json``, ``run_task.sh`` and the manifest belong to the Slurm layer)::

    runs/<run_id>/tasks/<task_id>/
        task.json            sampled settings (length, tip, hotspots, RNG), receptor/spec hashes, provenance guards   [prepare-task]
        spec/<stem>.yaml     BoltzGen 0.3.2 design spec (validated by backends.boltzgen_spec + `boltzgen check`)     [prepare-task]
        boltzgen/            BoltzGen output tree (intermediate_designs/, ..._inverse_folded/, final_ranked_designs/ ...)
        rejected_backbones/  design-step files of backbones rejected by the early filter (moved, never deleted)
        early_filter.tsv     one row per backbone: geom_early_pass / geom_early_reasons / raw values
        lineages.tsv         one row per backbone (sequence-less records included)
        candidates.tsv       one row per designed sequence (ledger DESIGN_COLUMNS + gen_* provenance + BoltzGen's own metrics)
        boltzgen_metrics.tsv full all_designs_metrics.csv rows of this task (names as returned; nulls where absent)
        task_result.json     phase timings, counts, GPU/host facts, seed records
        result_summary.json  {"n_candidates_completed": ...} for the Slurm layer

Everything is resumable: ``stage_state.json`` records finished phases; the design step is never repeated after ``design_done.json`` exists
(re-running ``--reuse`` after backbones were moved would re-generate them).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from . import backends, common, paths
from .common import atomic_write_json, atomic_write_text, json_hash, read_json, sha256_file, utc_now_iso

GENERATOR_VERSION = "1.0.0"
TASK_JSON = "task.json"
SPEC_DIR = "spec"
BG_OUT = "boltzgen"
REJECT_DIR = "rejected_backbones"
STATE_FILE = "stage_state.json"
DESIGN_DONE = "design_done.json"
FILTER_DONE = "filter_done.json"
RESULT_FILE = "task_result.json"
SUMMARY_FILE = "result_summary.json"
EARLY_TSV = "early_filter.tsv"
LINEAGES_TSV = "lineages.tsv"
CANDIDATES_TSV = "candidates.tsv"
METRICS_TSV = "boltzgen_metrics.tsv"

EXIT_OK, EXIT_ERROR, EXIT_INPUT = 0, 1, 64
EXIT_NO_FILTER = 66  # not used as failure: design-only completion is a valid, labelled outcome

FAMILY_BINS = {"A_ext_peptide_25_39": (25, 39), "A_ext_peptide_40_50": (40, 50), "B_compact_50_90": (50, 90)}
STRUCT_ROOT = paths.PROCESSED / "structures"

# keys the recipe `params` may carry (typos must not silently change a batch)
PARAM_KEYS = {
    "variant", "model_id", "crop", "crop_radius_A", "protocol", "length", "tip", "anchor", "hotspots", "not_binding",
    "inverse_fold_num_sequences", "diffusion_batch_size", "budget", "alpha", "early_filter", "on_missing_filter", "analysis_processes",
    "starts_with_met", "binder_chain_id", "stage1", "stage2", "reference_note", "refold_survivors", "exercise_downstream_n",
    "entity_order", "design_checkpoints", "step_scale", "noise_scale", "compact", "inverse_fold_avoid",
}
TIP_SS = ("unspecified", "loop", "helix")
ANCHOR_SS = ("unspecified", "helix")
EVIDENCE_TIERS = ("measured_function", "observed_contact", "geometric_hypothesis")

# literature-text receptor residues that are NOT coordinate contacts in 6X18 (reports/contact_rationale.md section 3, verified statement
# `deganutti_His7_contacts`, PMID 35013280: the N-terminal His is enclosed by E364, E387, R310, Y241, W306, I313, Q234). Receptor residues only.
LITERATURE_TEXT_SETS = {"deganutti_E364": {"uniprot": [364], "source": "reports/contact_rationale.md section 3 `deganutti_His7_contacts` (PMID 35013280); not a 4.5 A contact in 6X18"}}


class GenerateError(RuntimeError):
    """A generation input/provenance guard failed (exit 64: an input error, never a scientific result)."""


# ---------------------------------------------------------------------------------------------------------------- inverse-fold residue restriction
INVERSE_FOLD_AVOID_MAX = 8
# BoltzGen 0.3.2 (cli/boltzgen.py): `--inverse_fold_avoid` defaults to "" for protein-anything and to "C" for these protocols; passing the flag REPLACES the default.
_AVOID_C_DEFAULT_PROTOCOLS = ("peptide-anything", "nanobody-anything", "antibody-anything")


def normalise_inverse_fold_avoid(value: Any, protocol: str | None = None) -> str:
    """Validate ``params.inverse_fold_avoid`` (residues the inverse-folding step may not place, BoltzGen ``--inverse_fold_avoid``) and return it as a string.

    None / absent / "" = no restriction (BoltzGen's own default; the flag is then NOT passed, so the argv of every existing recipe stays byte-identical). Otherwise: a str of
    upper-case canonical one-letter codes, no duplicates, at most INVERSE_FOLD_AVOID_MAX letters. A list or a quoted string would be mis-parsed by BoltzGen (it iterates the
    characters), so only a plain string is accepted. For the protocols whose BoltzGen default is 'C' (peptide/antibody/nanobody) a non-empty value would silently drop that default,
    so 'C' must then be listed explicitly. The restriction is a hard -inf mask on the inverse-folding logits of the designed positions (boltzgen/model/modules/inverse_fold.py); it
    changes the sequence-design step only, never the backbone generator, and no residue of any known binder is involved."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise GenerateError(f"params.inverse_fold_avoid must be a string of one-letter amino-acid codes, e.g. 'AE' (got {type(value).__name__}: {value!r})")
    if len(value) > INVERSE_FOLD_AVOID_MAX:
        raise GenerateError(f"params.inverse_fold_avoid {value!r} has {len(value)} letters; at most {INVERSE_FOLD_AVOID_MAX} (more would leave too little sequence space)")
    bad = sorted({c for c in value if c not in backends.CANONICAL20})
    if bad:
        raise GenerateError(f"params.inverse_fold_avoid {value!r}: {bad} are not upper-case canonical one-letter codes ({backends.CANONICAL20}); quotes, spaces, lower case and X are refused")
    dup = sorted({c for c in value if value.count(c) > 1})
    if dup:
        raise GenerateError(f"params.inverse_fold_avoid {value!r}: duplicate letters {dup}")
    if value and protocol in _AVOID_C_DEFAULT_PROTOCOLS and "C" not in value:
        raise GenerateError(f"params.inverse_fold_avoid {value!r} with protocol {protocol}: BoltzGen's default for this protocol is to avoid 'C' and an explicit value replaces it; list 'C' explicitly")
    return value


def inverse_fold_avoid_note(avoid: str) -> str:
    """Sentence appended to the task's origin statement when residues are disallowed ('' for the unrestricted default, so legacy statements stay byte-identical)."""
    if not avoid:
        return ""
    return (f" The inverse-folding (sequence-design) step was run with BoltzGen --inverse_fold_avoid {avoid!r} (residues that may not be placed): a design-time composition option "
            "applied to chains generated from scratch, not a modification of any known binder.")


# ================================================================================================================ utilities


def _rel(p: str | os.PathLike) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(paths.ROOT.resolve()))
    except ValueError:
        return str(p)


def _abs(p: str | os.PathLike) -> Path:
    p = Path(p)
    return p if p.is_absolute() else paths.ROOT / p


def _json_cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, sort_keys=True, default=str)
    if isinstance(v, float):
        return "" if (math.isnan(v) or math.isinf(v)) else repr(v)
    if isinstance(v, np.generic):
        return _json_cell(v.item())
    return str(v)


def write_tsv(path: str | os.PathLike, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> Path:
    """Atomic TSV with explicit nulls (empty cell = missing; never 0)."""
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(columns)
    for r in rows:
        w.writerow([_json_cell(r.get(c)) for c in columns])
    atomic_write_text(path, buf.getvalue())
    return Path(path)


def read_tsv(path: str | os.PathLike) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def stream_rng(seed: int, name: str) -> np.random.Generator:
    """Independent RNG stream per sampled variable: adding or removing one variable in a recipe does not change the draws of the others, so
    two recipes with the same seeds and the same hotspot/length parameters produce identical hotspot subsets (paired A/B comparisons)."""
    h = int(hashlib.sha256(f"glp1r.generate|{name}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, h]))


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float | None, float | None]:
    """Wilson score interval (None, None when n == 0). Implemented locally so the funnel needs no pandas/scipy."""
    if n <= 0:
        return None, None
    z = 1.959963984540054 if abs(conf - 0.95) < 1e-12 else _norm_ppf(1 - (1 - conf) / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _norm_ppf(q: float) -> float:
    from scipy.stats import norm  # only for non-default confidence levels

    return float(norm.ppf(q))


# ================================================================================================================ receptor model


@dataclasses.dataclass
class Receptor:
    model_id: str
    state: str | None
    dir: Path
    crop: str
    cif: Path
    chain: str
    crop_label_ids: frozenset[int] | None   # residues present in the generation input (None = every resolved residue)
    resolved: frozenset[int]
    uni_to_label: dict[int, int]
    label_to_uni: dict[int, int]
    sets: dict[str, list[dict]]
    exterior_label: list[int]
    reference_ligand_chain: str | None
    n_tokens: int
    sha256: dict[str, str]
    pos_of_label: dict[int, int] = dataclasses.field(default_factory=dict)   # label_seq_id -> 1-based POSITION in the CIF's _entity_poly_seq
    ca: dict[int, tuple[float, float, float]] = dataclasses.field(default_factory=dict)   # label_seq_id -> C-alpha xyz of the generation input (receptor only)

    def positions(self, labels: Iterable[int]) -> list[int]:
        """BoltzGen ``binding``/``not_binding``/``res_index`` ranges are POSITIONAL (1-based index in the chain's _entity_poly_seq order), not label_seq_id: the
        prepared crop/receptor files list only the resolved residues (numbers 38..405 with gaps), so label ids must be converted (verified with
        `boltzgen check`: passing label ids flags the wrong residues or fails). Raises for residues absent from the file."""
        out = []
        for lab in labels:
            if int(lab) not in self.pos_of_label:
                raise GenerateError(f"label_seq_id {lab} is not a residue of {self.cif.name}")
            out.append(self.pos_of_label[int(lab)])
        return out

    def label_of(self, uniprot_pos: int) -> int:
        if uniprot_pos not in self.uni_to_label:
            raise GenerateError(f"UniProt {uniprot_pos} has no resolved residue in {self.model_id} (residue_map.tsv)")
        return self.uni_to_label[uniprot_pos]


def _cif_label_chains(cif: Path) -> dict[str, int]:
    """label_asym_id -> number of atoms, read from the CIF text (no model needed)."""
    import gemmi

    st = gemmi.read_structure(str(cif))
    out: dict[str, int] = {}
    for ch in st[0]:
        for r in ch:
            out[r.subchain] = out.get(r.subchain, 0) + len(r)
    return out


def load_receptor(model_id: str, crop: str = "design_crop", root: str | os.PathLike | None = None) -> Receptor:
    """Load a prepared receptor representation and verify the generation-input guards.

    Guards (all raise GenerateError): the generation CIF holds exactly the receptor polymer chain (label id from crop.json / registry), the
    reference-ligand label chain of regions.json is absent, region residue ids agree with residue_map.tsv, and every hotspot residue is
    resolved. ``crop`` is ``design_crop`` (the prepared crop, no ligand-pose dependence) or ``receptor_only`` (full resolved receptor)."""
    base = Path(root) if root else STRUCT_ROOT
    d = base / model_id
    if not d.is_dir():
        raise GenerateError(f"receptor model directory missing: {d}")
    regions = read_json(d / "regions.json")
    cropj = read_json(d / "crop.json")
    if crop not in ("design_crop", "receptor_only"):
        raise GenerateError(f"unknown crop {crop!r} (design_crop | receptor_only)")
    cif = d / f"{crop}.cif"
    if not cif.is_file():
        raise GenerateError(f"{cif} missing")
    chain = (cropj.get("boltzgen_notes") or {}).get("chain_id_in_file") or None
    ligand_chain = (regions.get("reference_ligand") or {}).get("label_asym_id")
    # residue map: uniprot <-> BoltzGen label_seq_id (never arithmetic offsets)
    uni_to_label: dict[int, int] = {}
    resolved: set[int] = set()
    with open(d / "residue_map.tsv", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r.get("has_coords", "").strip().lower() != "true":
                continue
            lab = (r.get("boltzgen_label_seq_id") or r.get("label_seq_id") or "").strip()
            if not lab:
                continue
            resolved.add(int(lab))
            up = (r.get("uniprot_pos") or "").strip()
            if up:
                uni_to_label[int(up)] = int(lab)
    label_to_uni = {v: k for k, v in uni_to_label.items()}
    import gemmi

    nums = [int(x) for x in gemmi.cif.read(str(cif)).sole_block().find_values("_entity_poly_seq.num")]
    if len(set(nums)) != len(nums) or nums != sorted(nums):
        raise GenerateError(f"{cif.name}: _entity_poly_seq numbers are not a strictly increasing list (cannot derive BoltzGen positions)")
    pos_of_label = {n: i + 1 for i, n in enumerate(nums)}
    chains = _cif_label_chains(cif)
    if chain is None:
        if len(chains) != 1:
            raise GenerateError(f"cannot infer the receptor label chain of {cif}: {sorted(chains)}")
        chain = next(iter(chains))
    if set(chains) != {chain}:
        raise GenerateError(f"generation input {cif} must contain exactly the receptor chain {chain!r}; found label chains {sorted(chains)} "
                            "(ligand/extra chains would put non-receptor coordinates into the generation input)")
    if ligand_chain and ligand_chain in chains:
        raise GenerateError(f"reference-ligand chain {ligand_chain!r} is present in {cif}")
    if crop == "design_crop":
        crop_ids: frozenset[int] | None = frozenset(int(x) for x in cropj["label_seq_ids"])
        n_tokens = len(crop_ids)
    else:
        crop_ids = None
        n_tokens = len(resolved)
    sets: dict[str, list[dict]] = {}
    for name, blk in (regions.get("contact_sets") or {}).items():
        if isinstance(blk, dict) and "receptor_residues" in blk:
            sets[name] = [dict(x) for x in blk["receptor_residues"]]
    pr = (regions.get("pocket_residues") or {}).get("residues")
    if pr:
        sets["pocket_residues"] = [dict(x) for x in pr]
    for name, lst in sets.items():
        for x in lst:
            lab, up = int(x["label_seq_id"]), x.get("uniprot_pos")
            if lab not in resolved:
                raise GenerateError(f"{model_id} region set {name}: label {lab} is not a resolved residue in residue_map.tsv")
            if up is not None and uni_to_label.get(int(up)) != lab:
                raise GenerateError(f"{model_id} region set {name}: UniProt {up} -> label {lab} disagrees with residue_map.tsv "
                                    f"({uni_to_label.get(int(up))})")
    ext = ((regions.get("forbidden_surfaces") or {}).get("membrane_facing_exterior_tm_residues") or {}).get("residues") or []
    exterior = sorted(int(x["label_seq_id"]) for x in ext if (crop_ids is None or int(x["label_seq_id"]) in crop_ids) and int(x["label_seq_id"]) in resolved)
    reg = json.loads((d / "DONE.json").read_text()) if (d / "DONE.json").exists() else {}
    shas = {"cif": sha256_file(cif), "regions.json": sha256_file(d / "regions.json"), "residue_map.tsv": sha256_file(d / "residue_map.tsv"),
            "crop.json": sha256_file(d / "crop.json"), "prepare_signature": str(reg.get("signature"))}
    state = model_id.rsplit("_", 1)[-1] if model_id.rsplit("_", 1)[-1] in ("active", "inactive", "unknown") else None
    st_ca = gemmi.read_structure(str(cif))
    ca = {r.label_seq: (a.pos.x, a.pos.y, a.pos.z) for ch in st_ca[0] for r in ch for a in [r.find_atom("CA", "*")] if a is not None and r.subchain == chain}
    return Receptor(model_id, state, d, crop, cif, chain, crop_ids, frozenset(resolved), uni_to_label, label_to_uni, sets, exterior,
                    ligand_chain, n_tokens, shas, pos_of_label, ca)


# ================================================================================================================ sampling


def _as_range(v: Any, name: str) -> tuple[int, int]:
    if isinstance(v, int):
        return v, v
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, int) for x in v) and v[0] <= v[1]:
        return int(v[0]), int(v[1])
    raise GenerateError(f"{name}: expected an integer or [lo, hi], got {v!r}")


def validate_params(params: Mapping[str, Any], family: str | None) -> None:
    extra = sorted(set(params) - PARAM_KEYS)
    if extra:
        raise GenerateError(f"unknown generation params {extra}; allowed: {sorted(PARAM_KEYS)}")
    if (params.get("protocol") or "protein-anything") not in backends.BOLTZGEN_PROTOCOLS:
        raise GenerateError(f"protocol must be one of {backends.BOLTZGEN_PROTOCOLS}")
    normalise_inverse_fold_avoid(params.get("inverse_fold_avoid"), params.get("protocol") or "protein-anything")
    ln = params.get("length")
    if ln is None:
        raise GenerateError("params.length is required: {choices: [...]} or {min, max}")
    if not isinstance(ln, Mapping) or not (("choices" in ln) ^ ("min" in ln and "max" in ln)):
        raise GenerateError("params.length must be {choices: [...]} or {min:, max:}")
    for k in (ln.get("choices") or [ln.get("min"), ln.get("max")]):
        if not isinstance(k, int) or not (10 <= k <= 250):
            raise GenerateError(f"binder length {k!r} outside the challenge range 10..250")
    tip = params.get("tip") or {}
    for s in tip.get("ss_choices", ["unspecified"]):
        if s not in TIP_SS:
            raise GenerateError(f"tip.ss_choices contains {s!r}; allowed {TIP_SS}")
    for s in (params.get("anchor") or {}).get("ss_choices", ["unspecified"]):
        if s not in ANCHOR_SS:
            raise GenerateError(f"anchor.ss_choices contains {s!r}; allowed {ANCHOR_SS}")
    for role in ("activation", "anchor"):
        blk = (params.get("hotspots") or {}).get(role)
        if blk is not None:
            for t in blk.get("tiers", EVIDENCE_TIERS):
                if t not in EVIDENCE_TIERS:
                    raise GenerateError(f"hotspots.{role}.tiers contains {t!r}; allowed {EVIDENCE_TIERS}")
            _as_range(blk.get("n", [1, 1]), f"hotspots.{role}.n")
            if blk.get("mode", "random") not in ("random", "cluster"):
                raise GenerateError(f"hotspots.{role}.mode must be random | cluster")
    st2 = params.get("stage2") or {}
    if st2.get("domain") is not None:
        validate_domain(st2["domain"])
    lit = (params.get("hotspots") or {}).get("literature_text")
    if lit is not None:
        for nm in lit.get("sets", []):
            if nm not in LITERATURE_TEXT_SETS:
                raise GenerateError(f"hotspots.literature_text.sets: unknown {nm!r}; known {sorted(LITERATURE_TEXT_SETS)}")


def sample_length(params: Mapping[str, Any], seed: int) -> int:
    ln = params["length"]
    rng = stream_rng(seed, "length")
    if "choices" in ln:
        return int(rng.choice(sorted(int(x) for x in ln["choices"])))
    lo, hi = int(ln["min"]), int(ln["max"])
    return int(rng.integers(lo, hi + 1))


def sample_tip(params: Mapping[str, Any], seed: int, length: int) -> dict:
    tip = params.get("tip") or {}
    rng = stream_rng(seed, "tip")
    ks = sorted(int(k) for k in tip.get("k_choices", [8]))
    k = int(rng.choice(ks))
    ss = str(rng.choice(list(tip.get("ss_choices", ["unspecified"]))))
    frac = float(tip.get("max_fraction", 0.5))   # the tip may cover at most this fraction of the chain (stage-1 tips: 1.0 = the whole short chain)
    k = max(1, min(k, max(1, int(length * frac))))
    return {"k": k, "ss": ss}


def sample_anchor(params: Mapping[str, Any], seed: int, length: int, tip_k: int) -> dict:
    anc = params.get("anchor") or {}
    rng = stream_rng(seed, "anchor")
    ss = str(rng.choice(list(anc.get("ss_choices", ["unspecified"]))))
    lo, hi = _as_range(anc.get("len", [8, 12]), "anchor.len")
    m = int(rng.integers(lo, hi + 1))
    m = max(0, min(m, length - tip_k - 3))
    return {"ss": ss, "len": m if ss != "unspecified" else 0}


def _pool(rec: Receptor, set_name: str, tiers: Sequence[str]) -> list[dict]:
    if set_name not in rec.sets:
        raise GenerateError(f"region set {set_name!r} not in {rec.model_id}: {sorted(rec.sets)}")
    tset = set(tiers)
    out = [x for x in rec.sets[set_name] if x.get("evidence") in tset and (rec.crop_label_ids is None or int(x["label_seq_id"]) in rec.crop_label_ids)]
    return sorted(out, key=lambda x: int(x["label_seq_id"]))


def sample_hotspots(params: Mapping[str, Any], rec: Receptor, seed: int) -> dict:
    """Receptor-residue hotspot subsets drawn with a recorded RNG stream. Evidence tags travel with each residue (never merged silently)."""
    hs = params.get("hotspots") or {}
    out: dict[str, Any] = {"roles": {}, "literature_text": None, "not_binding": None}
    binding: dict[int, str] = {}
    for role in ("activation", "anchor"):
        blk = hs.get(role)
        if not blk:
            continue
        tiers = list(blk.get("tiers", EVIDENCE_TIERS))
        pool = _pool(rec, blk["set"], tiers)
        if not pool:
            raise GenerateError(f"hotspots.{role}: empty pool for set {blk['set']} tiers {tiers}")
        lo, hi = _as_range(blk.get("n", [len(pool), len(pool)]), f"hotspots.{role}.n")
        rng = stream_rng(seed, f"hotspots.{role}")
        n = int(rng.integers(min(lo, len(pool)), min(hi, len(pool)) + 1))
        mode = str(blk.get("mode", "random"))
        extra: dict[str, Any] = {}
        if mode == "cluster":
            # spatially COMPACT subset from receptor C-alpha coordinates only: a random seed residue plus its n-1 nearest pool residues
            xyz = np.array([rec.ca[int(x["label_seq_id"])] for x in pool])
            si = int(rng.integers(0, len(pool)))
            order = np.argsort(np.linalg.norm(xyz - xyz[si], axis=1), kind="stable")[:n]
            idx = sorted(int(i) for i in order)
            sub = xyz[idx]
            extra = {"cluster_seed_label": int(pool[si]["label_seq_id"]), "cluster_spread_A": round(float(np.mean(np.linalg.norm(sub - sub.mean(0), axis=1))), 2),
                     "cluster_max_distance_to_seed_A": round(float(np.max(np.linalg.norm(sub - xyz[si], axis=1))), 2)}
        else:
            idx = sorted(int(i) for i in rng.choice(len(pool), size=n, replace=False))
            if all(rec.ca.get(int(pool[i]["label_seq_id"])) is not None for i in idx):
                sub = np.array([rec.ca[int(pool[i]["label_seq_id"])] for i in idx])
                extra = {"cluster_spread_A": round(float(np.mean(np.linalg.norm(sub - sub.mean(0), axis=1))), 2)}
        chosen = [pool[i] for i in idx]
        for x in chosen:
            binding.setdefault(int(x["label_seq_id"]), x["evidence"])
        out["roles"][role] = {"set": blk["set"], "tiers": tiers, "pool_n": len(pool), "n": n, "mode": mode, **extra,
                              "label_ids": [int(x["label_seq_id"]) for x in chosen], "uniprot": [x.get("uniprot_pos") for x in chosen],
                              "aa": [x.get("aa") for x in chosen], "evidence": [x["evidence"] for x in chosen]}
    lit = hs.get("literature_text")
    if lit and lit.get("sets"):
        rng = stream_rng(seed, "hotspots.literature_text")
        take = float(lit.get("p", 1.0)) >= 1.0 or float(rng.random()) < float(lit.get("p", 1.0))
        labs, ups, srcs = [], [], []
        if take:
            for nm in lit["sets"]:
                for up in LITERATURE_TEXT_SETS[nm]["uniprot"]:
                    lab = rec.label_of(int(up))
                    if rec.crop_label_ids is not None and lab not in rec.crop_label_ids:
                        raise GenerateError(f"literature_text residue UniProt {up} (label {lab}) is outside the crop {rec.crop}")
                    labs.append(lab)
                    ups.append(int(up))
                    srcs.append(LITERATURE_TEXT_SETS[nm]["source"])
                    binding.setdefault(lab, "literature_text")
        out["literature_text"] = {"included": bool(take), "p": float(lit.get("p", 1.0)), "label_ids": labs, "uniprot": ups, "evidence": "literature_text",
                                  "sources": srcs}
    out["binding_label_ids"] = sorted(binding)
    out["binding_evidence"] = {str(k): binding[k] for k in sorted(binding)}
    nb = params.get("not_binding") or {}
    notb: list[int] = []
    if nb.get("exterior_membrane"):
        protected = {int(x["label_seq_id"]) for lst in rec.sets.values() for x in lst}   # every contact/pocket residue of any region set stays unflagged
        notb = [x for x in rec.exterior_label if x not in binding and x not in protected]
        out["not_binding"] = {"source": "regions.json forbidden_surfaces.membrane_facing_exterior_tm_residues intersected with the crop, minus every residue of "
                                        "any contact/pocket region set",
                              "label_ids": notb, "n": len(notb), "geometric_hypothesis": True}
    out["not_binding_label_ids"] = notb
    return out


def _ranges(vals: Sequence[int]) -> str:
    return backends.compress_ranges(sorted(set(int(v) for v in vals)))


def secondary_structure_for(length: int, tip: Mapping[str, Any], anchor: Mapping[str, Any]) -> dict[str, str] | None:
    """loop/helix ranges (1-based, within the minimum binder length) for the tip and the C-terminal anchor segment; None = all unspecified."""
    loops: list[str] = []
    helices: list[str] = []
    k = int(tip["k"])
    if tip["ss"] == "loop":
        loops.append(f"1..{k}")
    elif tip["ss"] == "helix":
        helices.append(f"1..{k}")
    m = int(anchor.get("len", 0))
    if anchor.get("ss") == "helix" and m > 0:
        helices.append(f"{length - m + 1}..{length}")
    ss: dict[str, str] = {}
    if loops:
        ss["loop"] = ",".join(loops)
    if helices:
        ss["helix"] = ",".join(helices)
    return ss or None


def spec_stem(length: int, variant: str = "single") -> str:
    """BoltzGen reserves *_<digits>.yaml and *_native*: the stem never ends in an underscore plus digits."""
    return f"spec_{re.sub(r'[^A-Za-z0-9]', '', variant)}_len{length}x"


def build_spec(rec: Receptor, *, length: int, hotspots: Mapping[str, Any], secondary_structure: Mapping[str, str] | None, crop_radius: float | None,
               binder_chain_id: str, spec_path: Path | None, entity_order: str = "protein_first") -> dict:
    """BoltzGen spec through backends.boltzgen_spec (no invented keys). The structure check inside boltzgen_spec is skipped because gemmi cannot read the
    SEQRES of the prepared files (``_entity_poly_seq`` numbering starts at 38 with gaps); residues are validated here against residue_map.tsv and the
    labels are converted to BoltzGen's positional indices (see Receptor.positions); the task's check phase verifies the flags round-trip."""
    bind = list(hotspots["binding_label_ids"])
    notb = list(hotspots.get("not_binding_label_ids") or [])
    bad = [b for b in bind + notb if b not in rec.resolved or b not in rec.pos_of_label or (rec.crop_label_ids is not None and b not in rec.crop_label_ids)]
    if bad:
        raise GenerateError(f"binding/not_binding residues not resolved/in the generation input: {bad[:10]}")
    bpos, npos = rec.positions(bind), rec.positions(notb)
    spec = backends.boltzgen_spec(
        receptor_cif=rec.cif, receptor_chain=rec.chain, binder_length=length, binder_chain_id=binder_chain_id,
        binding_residues=bpos or None, not_binding_residues=npos or None,
        crop_radius=crop_radius if (crop_radius and rec.crop == "receptor_only") else None, crop_anchor_residues=bpos or None,
        secondary_structure=dict(secondary_structure) if secondary_structure else None,
        reference_ligand_chains=[rec.reference_ligand_chain] if rec.reference_ligand_chain else [], spec_path=spec_path, check_structure=False)
    if entity_order == "file_first":     # diagnostic knob: token order of the designed chain relative to the target (output chain naming changes: target A, design B)
        spec["entities"] = [spec["entities"][1], spec["entities"][0]]
    elif entity_order != "protein_first":
        raise GenerateError(f"entity_order must be protein_first | file_first, got {entity_order!r}")
    backends.assert_spec_has_no_reference_ligand(spec, [rec.reference_ligand_chain] if rec.reference_ligand_chain else [])
    return spec


# ================================================================================================================ task preparation


def _read_task_spec(task_dir: Path) -> dict:
    f = task_dir / "task_spec.json"
    if not f.exists():
        raise GenerateError(f"{f} missing: create tasks with `glp1r campaign enqueue`, `glp1r generate make-specs` or `generate launch`")
    return read_json(f)


def prepare_task(task_dir: str | os.PathLike, *, spec_overrides: Mapping[str, Any] | None = None) -> dict:
    """Sample this task's settings with its seed, write ``spec/<stem>.yaml`` and ``task.json``. Deterministic: same seed + params + inputs give
    byte-identical files. Re-running with unchanged inputs is a no-op; changed inputs overwrite (the Slurm layer's input hashes decide staleness)."""
    td = Path(task_dir).resolve()
    ts = _read_task_spec(td)
    params = dict(ts.get("params") or {})
    if spec_overrides:
        params.update(spec_overrides)
    family = ts.get("family")
    validate_params(params, family)
    avoid = normalise_inverse_fold_avoid(params.get("inverse_fold_avoid"), params.get("protocol") or "protein-anything")
    seed = int(ts["seed"])
    rec = load_receptor(params.get("model_id", "6X18_active"), params.get("crop", "design_crop"))
    length = sample_length(params, seed)
    if family in FAMILY_BINS and str(params.get("variant", "single_stage")).startswith("single_stage"):   # diagnostic / intermediate variants are not family members
        lo, hi = FAMILY_BINS[family]
        variant = params.get("variant", "single_stage")
        if not (lo <= length <= hi):
            raise GenerateError(f"sampled length {length} is outside the family bin {family} {lo}..{hi} (starting settings; widen the bin by a logged decision)")
    variant = str(params.get("variant", "single_stage"))
    if variant == "staged_stage2":
        return _prepare_stage2(td, ts, params, rec)
    tip = sample_tip(params, seed, length)
    anchor = sample_anchor(params, seed, length, tip["k"])
    hotspots = sample_hotspots(params, rec, seed)
    ss = secondary_structure_for(length, tip, anchor)
    stem = spec_stem(length, variant.split("_")[0] if variant else "single")
    spec_file = td / SPEC_DIR / f"{stem}.yaml"
    spec_file.parent.mkdir(parents=True, exist_ok=True)
    binder_chain = str(params.get("binder_chain_id", "Z"))
    spec = build_spec(rec, length=length, hotspots=hotspots, secondary_structure=ss, crop_radius=params.get("crop_radius_A"),
                      binder_chain_id=binder_chain, spec_path=spec_file, entity_order=str(params.get("entity_order", "protein_first")))
    header = (f"Generated by glp1r_design.generate {GENERATOR_VERSION} for task {ts['task_id']} (seed {seed}). Receptor coordinates only: "
              f"{rec.model_id} chain {rec.chain} ({rec.crop}); reference ligand chain absent. Hotspots are receptor residues (regions.json); "
              "terminal placement of the designed chain is NOT constrained by BoltzGen and is decided by the early geometric filter.")
    backends.write_boltzgen_spec(spec, spec_file, header)
    task = {
        "schema": "glp1r.generate.task/v1", "generator_version": GENERATOR_VERSION, "task_id": ts["task_id"], "run_id": ts["run_id"],
        "recipe_id": ts["recipe_id"], "family": family, "stage": ts.get("stage"), "seed": seed, "variant": variant,
        "protocol": params.get("protocol", "protein-anything"),
        "receptor": {"model_id": rec.model_id, "state": rec.state, "crop": rec.crop, "cif": _rel(rec.cif), "chain_label_asym_id": rec.chain,
                     "n_tokens": rec.n_tokens, "sha256": rec.sha256, "reference_ligand_chain_absent": rec.reference_ligand_chain},
        "length": length, "tip": tip, "anchor": anchor, "secondary_structure": ss, "hotspots": hotspots, "crop_radius_A": params.get("crop_radius_A"),
        "spec_positions": {"binding": rec.positions(hotspots["binding_label_ids"]), "not_binding": rec.positions(hotspots["not_binding_label_ids"]),
                           "note": "BoltzGen indices are positions in _entity_poly_seq order of the prepared file, NOT label_seq_id (verified by boltzgen check b-factor flags)"},
        "num_designs": int(ts.get("designs_per_task") or 1), "diffusion_batch_size": int(params.get("diffusion_batch_size", 2)),
        "inverse_fold_num_sequences": int(params.get("inverse_fold_num_sequences", 2)), "budget": int(params.get("budget", 10)),
        "alpha": float(params.get("alpha", 0.01)), "analysis_processes": int(params.get("analysis_processes", 4)),
        "early_filter": {"overrides": dict((params.get("early_filter") or {}).get("overrides") or {}),
                         "tip_length": (params.get("early_filter") or {}).get("tip_length")},
        "on_missing_filter": params.get("on_missing_filter", "stop_after_design"), "starts_with_met": bool(params.get("starts_with_met", False)),
        "refold_survivors": bool(params.get("refold_survivors", True)), "exercise_downstream_n": int(params.get("exercise_downstream_n", 0)),
        "entity_order": str(params.get("entity_order", "protein_first")), "compact": bool(params.get("compact", True)),
        "design_knobs": {"design_checkpoints": params.get("design_checkpoints"), "step_scale": params.get("step_scale"), "noise_scale": params.get("noise_scale")},
        "spec": {"path": _rel(spec_file), "stem": stem, "sha256": sha256_file(spec_file), "binder_chain_id": binder_chain},
        "rng": {"streams": ["length", "tip", "anchor", "hotspots.activation", "hotspots.anchor", "hotspots.literature_text"], "base_seed": seed,
                "method": "numpy SeedSequence([seed, sha256('glp1r.generate|<stream>')[:8]]); one stream per variable"},
        # inverse_fold_avoid is written only when the recipe sets the param (legacy task.json files stay byte-identical); "" = explicit unrestricted control arm
        **({"inverse_fold_avoid": avoid} if "inverse_fold_avoid" in params else {}),
        "params": params, "created_utc": utc_now_iso(),
        "origin_statement": ("Generated from scratch by BoltzGen diffusion conditioned on receptor coordinates only "
                             f"({rec.model_id} chain {rec.chain}, {rec.crop}); no ligand sequence or coordinates in any input; hotspots are receptor "
                             "residues from regions.json." + inverse_fold_avoid_note(avoid)),
    }
    if variant.startswith("staged_stage2"):
        task["stage2"] = params.get("stage2")
    atomic_write_json(td / TASK_JSON, task)
    return task


# ---------------------------------------------------------------------------------------------------------------- staged variant (tip first, then extend)


def accepted_tips(parent_run: str, parent_recipe: str | None = None, root: Path | None = None) -> list[dict]:
    """Backbones of finished stage-1 tasks that PASSED the (tip-mode) early filter, sorted by lineage id. Only chains generated in this campaign qualify."""
    rroot = Path(root) if root else paths.RUNS
    out: list[dict] = []
    tdir = rroot / parent_run / "tasks"
    for td in sorted(p for p in tdir.iterdir() if p.is_dir()) if tdir.is_dir() else []:
        status, _ = _task_status(td)
        if status != "done" or not (td / TASK_JSON).exists() or not (td / EARLY_TSV).exists():
            continue
        tj = read_json(td / TASK_JSON)
        if tj.get("variant") != "staged_stage1" or (parent_recipe and tj.get("recipe_id") != parent_recipe):
            continue
        for r in read_tsv(td / EARLY_TSV):
            if r["geom_early_pass"] != "true":
                continue
            idx = int(r["lineage_id"].rsplit("/d", 1)[1])
            cif = find_backbone(td, tj["spec"]["stem"], idx)
            if cif is not None:       # kept in intermediate_designs/, or moved to rejected_backbones/ when the first evaluation was an error and a re-evaluation passed it
                out.append({"lineage_id": r["lineage_id"], "task_id": td.name, "run_id": parent_run, "design_index": idx, "cif": cif, "task_json": tj})
    return sorted(out, key=lambda x: x["lineage_id"])


def control_kmer_overlap(seq: str, k: int = 6) -> dict:
    """Shared k-mers between ``seq`` and the known-control sequences (controls.fasta): a hit means possible derivation from a known molecule and blocks use."""
    f = paths.PROCESSED / "controls" / "controls.fasta"
    if not f.exists():
        return {"performed": False, "reason": f"{_rel(f)} missing", "hits": []}
    hits, name = [], None
    ctrl: dict[str, str] = {}
    for ln in f.read_text().splitlines():
        if ln.startswith(">"):
            name = ln[1:].split("|")[0].strip()
            ctrl[name] = ""
        elif name:
            ctrl[name] += ln.strip().upper()
    ks = {seq[i:i + k] for i in range(len(seq) - k + 1)}
    for nm, cs in ctrl.items():
        shared = sorted(x for x in ks if x in cs)
        if shared:
            hits.append({"control": nm, "shared_kmers": shared[:5]})
    return {"performed": True, "k": k, "n_controls": len(ctrl), "hits": hits}


def _chain_label_order(cif: Path, chain: str) -> list[int]:
    st = _read_structure(cif)
    return [r.label_seq for ch in st[0] for r in ch if ch.name == chain]


def _read_structure(cif: Path):
    import gemmi

    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    return st


def write_stage2_input(parent_cif: Path, rec: Receptor, out_path: Path, *, min_common: int = 20, max_rmsd_A: float = 0.5) -> dict:
    """Combined BoltzGen input of stage 2: chain A = the stage-1 tip (campaign-generated coordinates, moved into the receptor frame), chain B = the FULL prepared
    receptor crop (``rec.cif``). The stage-1 receptor may be a local crop in BoltzGen's own frame: the rigid transform is fitted on the C-alpha atoms of the
    residues both files share (BoltzGen keeps target coordinates fixed, so the fit must be ~exact) and applied to the tip. Chain B keeps its label numbering in
    _entity_poly_seq (BoltzGen's parser requires that numbering and the residue names agree)."""
    import gemmi

    par = _read_structure(parent_cif)
    recst = _read_structure(rec.cif)
    pa, pb = par[0]["A"], par[0]["B"]
    rchain = next(c for c in recst[0] if any(r.subchain == rec.chain for r in c))
    rca = {r.label_seq: np.array(r.find_atom("CA", "*").pos.tolist()) for r in rchain if r.find_atom("CA", "*") is not None}
    pca = {r.label_seq: np.array(r.find_atom("CA", "*").pos.tolist()) for r in pb if r.find_atom("CA", "*") is not None}
    common_ids = sorted(set(rca) & set(pca))
    if len(common_ids) < min_common:
        raise GenerateError(f"stage-1 receptor shares only {len(common_ids)} C-alpha atoms with {rec.cif.name} (< {min_common})")
    P = np.array([pca[i] for i in common_ids])
    Q = np.array([rca[i] for i in common_ids])
    pc, qc = P.mean(0), Q.mean(0)
    U, _S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    fit = (P - pc) @ R.T + qc
    rmsd = float(np.sqrt(np.mean(np.sum((fit - Q) ** 2, axis=1))))
    if rmsd > max_rmsd_A:
        raise GenerateError(f"stage-1 receptor does not superpose on {rec.cif.name} (C-alpha RMSD {rmsd:.2f} A > {max_rmsd_A}): the target moved, refusing")
    new = gemmi.Structure()
    new.name = "stage2_input"
    new.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
    model = gemmi.Model("1")
    ca_ = gemmi.Chain("A")
    for i, r in enumerate(pa):
        rr = gemmi.Residue()
        rr.name, rr.seqid, rr.label_seq, rr.entity_type = r.name, gemmi.SeqId(i + 1, " "), i + 1, gemmi.EntityType.Polymer
        rr.subchain = "A"
        for a in r:
            na = gemmi.Atom()
            na.name, na.element, na.occ, na.b_iso = a.name, a.element, 1.0, 0.0
            x = (np.array(a.pos.tolist()) - pc) @ R.T + qc
            na.pos = gemmi.Position(*[float(v) for v in x])
            rr.add_atom(na)
        ca_.add_residue(rr)
    cb_ = gemmi.Chain("B")
    for r in rchain:
        if r.subchain != rec.chain:
            continue
        rr = gemmi.Residue()
        rr.name, rr.seqid, rr.label_seq, rr.entity_type = r.name, gemmi.SeqId(r.label_seq, " "), r.label_seq, gemmi.EntityType.Polymer
        rr.subchain = "B"
        for a in r:
            na = gemmi.Atom()
            na.name, na.element, na.occ, na.b_iso, na.pos = a.name, a.element, a.occ, 0.0, a.pos
            rr.add_atom(na)
        cb_.add_residue(rr)
    model.add_chain(ca_)
    model.add_chain(cb_)
    new.add_model(model)
    new.setup_entities()
    doc = new.make_mmcif_document()
    blk = doc.sole_block()
    for item in list(blk):
        if item.loop is not None and item.loop.tags and item.loop.tags[0].startswith("_entity_poly_seq."):
            item.erase()
    loop = blk.init_loop("_entity_poly_seq.", ["entity_id", "num", "mon_id", "hetero"])
    ent_of = {}
    for ent in new.entities:
        for sc in ent.subchains:
            ent_of[sc] = ent.name
    for i, r in enumerate(pa):
        loop.add_row([ent_of["A"], str(i + 1), r.name, "n"])
    for r in cb_:
        loop.add_row([ent_of["B"], str(r.label_seq), r.name, "n"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.write_file(str(out_path))
    return {"n_common_ca": len(common_ids), "fit_rmsd_A": round(rmsd, 4), "parent_receptor_residues": len(pb), "combined_receptor_residues": len(cb_), "tip_residues": len(pa)}


# ---------------------------------------------------------------------------------------------------------------- stage 2 with an explicit designed domain (x1fuse)
# A stage-2 task may design, instead of a plain C-terminal extension of one secondary-structure type, a DOMAIN with an explicit per-residue secondary-structure
# pattern behind the fixed campaign-generated tip (linker + helix/loop/strand elements, e.g. a helical hairpin or a three-helix bundle). Two spellings of the same
# BoltzGen conditioning exist and are both supported (verified 2026-10-13 with BoltzGen's own YamlDesignParser: identical design mask / secondary-structure /
# structure-group arrays for the designed residues):
#   mode "blocks": one `design_insertions` entry per segment at the SAME res_index (BoltzGen shifts later insertions of one chain behind the earlier ones);
#   mode "fuse"  : a `protein` entity (designed sequence + per-residue secondary_structure string) with `fuse: A` appended to the fixed tip chain.
# BoltzGen 0.3.2 caveat found while testing `fuse` (reports/genexp_x1fuse): Structure.fuse() inserts the fused residues directly behind the target chain, while the
# design mask / binding / secondary-structure / structure-group arrays are appended in ENTITY order; if the target chain is not the last chain parsed so far, every
# flag is shifted onto the wrong residues WITHOUT any error (designed residues unflagged, hotspot flags on designed residues). The fuse spec therefore lists the
# receptor first and the tip chain last, and `assert_fuse_target_is_last` refuses any other order.
DOMAIN_MODES = ("fuse", "blocks")
DOMAIN_SS_NAMES = {"H": "HELIX", "L": "LOOP", "S": "SHEET", "E": "SHEET", "U": "UNSPECIFIED"}   # 'E' is accepted as an alias of 'S' (BoltzGen's protein-entity parser takes u/l/h/s only)
DOMAIN_SS_LETTER = {"H": "H", "L": "L", "S": "S", "E": "S", "U": "u"}
DOMAIN_MAX_TRIES = 500


def validate_domain(domain: Any) -> None:
    """Syntax check of ``params.stage2.domain`` (typos must not silently change a batch)."""
    if not isinstance(domain, Mapping):
        raise GenerateError("stage2.domain must be a mapping {mode, patterns, [total_len]}")
    extra = sorted(set(domain) - {"mode", "patterns", "total_len"})
    if extra:
        raise GenerateError(f"stage2.domain: unknown keys {extra}")
    if str(domain.get("mode", "fuse")) not in DOMAIN_MODES:
        raise GenerateError(f"stage2.domain.mode must be one of {DOMAIN_MODES}")
    pats = domain.get("patterns")
    if not isinstance(pats, (list, tuple)) or not pats:
        raise GenerateError("stage2.domain.patterns must be a non-empty list of {id, segments}")
    seen: set[str] = set()
    for p in pats:
        if not isinstance(p, Mapping) or set(p) - {"id", "segments"} or not p.get("id") or not p.get("segments"):
            raise GenerateError(f"stage2.domain.patterns entries need exactly {{id, segments}}: {p!r}")
        if str(p["id"]) in seen:
            raise GenerateError(f"stage2.domain.patterns: duplicate id {p['id']!r}")
        seen.add(str(p["id"]))
        for sg in p["segments"]:
            if not isinstance(sg, Mapping) or set(sg) != {"ss", "len"}:
                raise GenerateError(f"stage2.domain segment must be {{ss, len}}: {sg!r}")
            if str(sg["ss"]).upper() not in DOMAIN_SS_NAMES:
                raise GenerateError(f"stage2.domain segment ss {sg['ss']!r}: allowed {sorted(DOMAIN_SS_NAMES)}")
            lo, hi = _as_range(sg["len"], "stage2.domain segment len")
            if lo < 1:
                raise GenerateError("stage2.domain segment len must be >= 1")
    tl = domain.get("total_len")
    if tl is not None:
        lo, hi = _as_range(tl, "stage2.domain.total_len")
        if not (10 <= lo <= hi <= 250):
            raise GenerateError("stage2.domain.total_len must lie inside 10..250")


def sample_domain(domain: Mapping[str, Any], seed: int, tip_len: int, family: str | None) -> dict:
    """Draw one pattern and its segment lengths with the recorded RNG stream ``stage2.domain``. The TOTAL chain length (tip + designed domain) must lie inside the family
    bin (or ``total_len``); out-of-range draws are re-sampled (whole pattern, same stream) up to DOMAIN_MAX_TRIES times, then the task is refused."""
    validate_domain(domain)
    pats = list(domain["patterns"])
    lo_t, hi_t = (FAMILY_BINS[family] if family in FAMILY_BINS else (10, 250))
    if domain.get("total_len") is not None:
        lo_t, hi_t = _as_range(domain["total_len"], "stage2.domain.total_len")
    rng = stream_rng(seed, "stage2.domain")
    for tries in range(1, DOMAIN_MAX_TRIES + 1):
        pat = pats[int(rng.integers(0, len(pats)))]
        segs = []
        for sg in pat["segments"]:
            lo, hi = _as_range(sg["len"], "len")
            segs.append({"ss": str(sg["ss"]).upper(), "len": int(rng.integers(lo, hi + 1))})
        n = sum(x["len"] for x in segs)
        if lo_t <= tip_len + n <= hi_t:
            letters = "".join(DOMAIN_SS_LETTER[x["ss"]] * x["len"] for x in segs)
            return {"mode": str(domain.get("mode", "fuse")), "pattern_id": str(pat["id"]), "segments": segs, "ss_string": letters, "n_designed": n, "tries": tries,
                    "total_len_bin": [lo_t, hi_t]}
    raise GenerateError(f"stage2.domain: no draw with tip {tip_len} + domain inside {lo_t}..{hi_t} in {DOMAIN_MAX_TRIES} tries: widen the segment lengths or total_len")


def assert_fuse_target_is_last(spec: Mapping[str, Any]) -> None:
    """Refuse a spec in which a `fuse` entity targets a chain that is not the LAST chain parsed so far (BoltzGen 0.3.2 would silently shift every per-residue flag, see above).
    File entities contribute their `include` chains in order; a protein/ligand entity contributes its id(s)."""
    order: list[str] = []
    for ent in spec.get("entities", []):
        kind = next(iter(ent))
        body = ent[kind]
        if body.get("fuse") is not None:
            tgt = str(body["fuse"])
            if not order or order[-1] != tgt:
                raise GenerateError(f"fuse target {tgt!r} is not the last chain parsed before this entity (chain order {order}): BoltzGen 0.3.2 would misplace the design "
                                    "mask / secondary-structure / binding flags without an error; list the fuse target last")
            continue                                         # the fused entity becomes part of the target chain
        if kind == "file":
            inc = body.get("include", "all")
            if inc == "all":
                raise GenerateError("fuse specs must list their file chains explicitly (include)")
            order.extend(str(i["chain"]["id"]) for i in inc)
        else:
            ids = body.get("id")
            order.extend([str(ids)] if isinstance(ids, str) else [str(i) for i in ids])


def _prepare_stage2(td: Path, ts: Mapping[str, Any], params: Mapping[str, Any], rec: Receptor) -> dict:
    """Stage 2 of the staged variant: extend the C-terminus of ONE accepted stage-1 tip (a chain generated in this campaign) with BoltzGen
    ``design_insertions`` toward the ECD anchor hotspots. The tip enters as a campaign-generated file input; provenance is asserted and recorded
    (optimization_steps). This is within-campaign optimisation of a chain generated from scratch, never a known-ligand derivative."""
    st2 = params.get("stage2") or {}
    if not st2.get("parent_run"):
        raise GenerateError("staged_stage2 needs params.stage2.parent_run (the run id of the stage-1 tips)")
    avoid = normalise_inverse_fold_avoid(params.get("inverse_fold_avoid"), params.get("protocol") or "protein-anything")
    seed, k = int(ts["seed"]), int(ts.get("k", 0))
    tips = accepted_tips(st2["parent_run"], st2.get("parent_recipe"))
    if k >= len(tips):
        raise GenerateError(f"stage-2 task slot k={k} but only {len(tips)} accepted stage-1 tips exist in {st2['parent_run']}")
    tip = tips[k]
    tj = tip["task_json"]
    # ---- provenance guards
    cif_src = Path(tip["cif"]).resolve()
    root_runs = paths.RUNS.resolve()
    if root_runs not in cif_src.parents or "tasks" not in cif_src.parts or (BG_OUT not in cif_src.parts and REJECT_DIR not in cif_src.parts):
        raise GenerateError(f"parent backbone {cif_src} is not a campaign-generated BoltzGen design under {root_runs}")
    s1, s2 = tj["receptor"]["sha256"], rec.sha256
    if tj["receptor"]["model_id"] != rec.model_id or any(s1.get(k) != s2.get(k) for k in ("regions.json", "residue_map.tsv", "prepare_signature")):
        raise GenerateError("stage-1 task used a different receptor model/preparation than this stage-2 task (crop variants of the SAME prepared model are allowed)")
    st = _read_structure(cif_src)
    chains = {ch.name: ch for ch in st[0]}
    if set(chains) != {"A", "B"}:
        raise GenerateError(f"parent backbone must hold exactly chains A (tip) and B (receptor); found {sorted(chains)}")
    labB = [r.label_seq for r in chains["B"]]
    foreign = sorted(set(labB) - set(rec.resolved))
    if foreign:
        raise GenerateError(f"receptor chain B of the parent backbone contains residues that are not resolved residues of the prepared receptor {rec.model_id}: "
                            f"{foreign[:8]}; it is not the prepared receptor (or a crop of it)")
    from gemmi import find_tabulated_residue

    tip_seq = "".join((find_tabulated_residue(r.name).one_letter_code or "X").upper() for r in chains["A"])
    tip_len = len(tip_seq)
    ctl = control_kmer_overlap(tip_seq)
    if ctl["hits"]:
        raise GenerateError(f"stage-1 tip {tip_seq} shares a 6-mer with known control(s) {[h['control'] for h in ctl['hits']]}: refused (possible derivation)")
    pdir = td / "parent"
    pdir.mkdir(exist_ok=True)
    parent_cif = pdir / f"{tip['task_id']}__{cif_src.name}"
    shutil.copy2(cif_src, parent_cif)                                  # verbatim copy of the campaign-generated stage-1 backbone (provenance)
    stage2_cif = pdir / f"stage2_input_{tip['task_id']}__{cif_src.stem}.cif"
    comb = write_stage2_input(parent_cif, rec, stage2_cif)             # tip + FULL receptor crop in one file (relative geometry fixed)
    labB = list(rec.pos_of_label)                                       # chain B of the combined file = the full crop in _entity_poly_seq order
    posB = {lab: i + 1 for i, lab in enumerate(labB)}
    # ---- sampling (independent streams; the anchor hotspots follow the same sampler as single-stage tasks)
    dom: dict[str, Any] | None = None
    if st2.get("domain") is not None:                                   # x1fuse: explicit designed domain (linker + secondary-structure pattern) instead of one extension block
        dom = sample_domain(st2["domain"], seed, tip_len, ts.get("family"))
        m, ext_ss = int(dom["n_designed"]), f"domain:{dom['pattern_id']}"
    else:
        rng = stream_rng(seed, "stage2.extension")
        ch = sorted(int(x) for x in (st2.get("extension_len") or {}).get("choices", [20]))
        m = int(rng.choice(ch))
        ssc = list(st2.get("extension_ss_choices", ["unspecified"]))
        ext_ss = str(rng.choice(ssc))
        if ext_ss not in ("unspecified", "loop", "helix"):
            raise GenerateError(f"extension_ss_choices {ext_ss!r}")
    length = tip_len + m
    fam = ts.get("family")
    if fam in FAMILY_BINS and not (FAMILY_BINS[fam][0] <= length <= FAMILY_BINS[fam][1]):
        raise GenerateError(f"stage-2 total length {length} (tip {tip_len} + extension {m}) is outside the family bin {fam} {FAMILY_BINS[fam]}: "
                            "choose extension_len so that every tip length keeps the chain inside the bin")
    hs_params = {"hotspots": {"anchor": (params.get("hotspots") or {}).get("anchor"), "literature_text": None}, "not_binding": params.get("not_binding") or {}}
    if hs_params["hotspots"]["anchor"] is None:
        raise GenerateError("staged_stage2 needs params.hotspots.anchor (ECD anchor hotspots for the extension)")
    hd = st2.get("hotspot_draw") or {}                                  # optional: draw the anchor hotspots from the TIP (not the task seed) so that arms on one tip share them (paired arms)
    if str(hd.get("mode", "task")) not in ("task", "tip"):
        raise GenerateError("stage2.hotspot_draw.mode must be task | tip")
    hs_seed = seed if str(hd.get("mode", "task")) == "task" else int(hashlib.sha256(f"{tip['lineage_id']}|{hd.get('salt', '')}".encode()).hexdigest()[:8], 16)
    hotspots = sample_hotspots(hs_params, rec, hs_seed)
    bind_pos = [posB[b] for b in hotspots["binding_label_ids"]]
    nb_pos = [posB[b] for b in hotspots["not_binding_label_ids"] if b in posB]
    btypes = [{"chain": {"id": "B", "binding": backends.compress_ranges(bind_pos), **({"not_binding": backends.compress_ranges(nb_pos)} if nb_pos else {})}}]
    stem = f"spec_stagedstage2_len{length}x" if dom is None else f"spec_stage2{dom['mode']}_len{length}x"
    spec_file = td / SPEC_DIR / f"{stem}.yaml"
    spec_file.parent.mkdir(parents=True, exist_ok=True)
    rel_in = os.path.relpath(stage2_cif, spec_file.parent)
    if dom is None:
        ins: dict[str, Any] = {"id": "A", "res_index": tip_len + 1, "num_residues": m}
        if ext_ss != "unspecified":
            ins["secondary_structure"] = ext_ss.upper()
        spec = {"entities": [{"file": {"path": rel_in, "include": [{"chain": {"id": "A"}}, {"chain": {"id": "B"}}], "binding_types": btypes,
                                       "design_insertions": [{"insertion": ins}]}}]}
    elif dom["mode"] == "blocks":
        blocks = [{"insertion": {"id": "A", "res_index": tip_len + 1, "num_residues": x["len"], "secondary_structure": DOMAIN_SS_NAMES[x["ss"]]}} for x in dom["segments"]]
        spec = {"entities": [{"file": {"path": rel_in, "include": [{"chain": {"id": "A"}}, {"chain": {"id": "B"}}], "binding_types": btypes, "design_insertions": blocks}}]}
    else:                                                               # fuse: receptor first, tip chain LAST (see the BoltzGen 0.3.2 caveat above), designed block fused behind the tip
        spec = {"entities": [
            {"file": {"path": rel_in, "include": [{"chain": {"id": "B"}}], "binding_types": btypes}},
            {"file": {"path": rel_in, "include": [{"chain": {"id": "A"}}]}},
            {"protein": {"id": "C", "sequence": str(m), "secondary_structure": dom["ss_string"], "fuse": "A"}}]}
        assert_fuse_target_is_last(spec)
    backends.validate_boltzgen_spec_keys(spec)
    backends.check_spec_file_name(spec_file)
    backends.assert_spec_has_no_reference_ligand(spec, [rec.reference_ligand_chain] if rec.reference_ligand_chain else [])
    header = (f"Generated by glp1r_design.generate {GENERATOR_VERSION} for task {ts['task_id']} (seed {seed}): STAGE 2 of the staged variant. The file input is the "
              f"campaign-generated stage-1 backbone {tip['lineage_id']} (chain A tip, chain B receptor crop); {m} residues are inserted after the tip C-terminus"
              + ("." if dom is None else f" as a designed domain (pattern {dom['pattern_id']}, mode {dom['mode']}): {dom['ss_string']}."))
    backends.write_boltzgen_spec(spec, spec_file, header)
    steps = [{"step": "stage2_extension", "tool": ("boltzgen design_insertions" if dom is None or dom["mode"] == "blocks" else "boltzgen fuse (designed protein entity fused to the tip chain)"),
              "parent_lineage_id": tip["lineage_id"], "parent_task_id": tip["task_id"],
              "parent_run_id": tip["run_id"], "parent_backbone": _rel(cif_src), "parent_backbone_sha256": sha256_file(cif_src), "parent_tip_sequence": tip_seq,
              "parent_tip_length": tip_len, "inserted_residues": m, "insert_position": "after the tip C-terminus", "extension_ss": ext_ss,
              **({"domain": {k: dom[k] for k in ("mode", "pattern_id", "segments", "ss_string")}} if dom is not None else {}),
              "note": "parent is a chain generated from scratch in this campaign (stage 1); its sequence and backbone stay fixed during stage 2"}]
    task = {
        "schema": "glp1r.generate.task/v1", "generator_version": GENERATOR_VERSION, "task_id": ts["task_id"], "run_id": ts["run_id"], "recipe_id": ts["recipe_id"],
        "family": ts.get("family"), "stage": ts.get("stage"), "seed": seed, "variant": "staged_stage2", "protocol": params.get("protocol", "protein-anything"),
        "receptor": {"model_id": rec.model_id, "state": rec.state, "crop": rec.crop, "cif": _rel(rec.cif), "chain_label_asym_id": rec.chain, "n_tokens": rec.n_tokens,
                     "sha256": rec.sha256, "reference_ligand_chain_absent": rec.reference_ligand_chain},
        "length": length, "n_designed": m, "tip": {"k": tip_len, "ss": "stage1_fixed", "sequence": tip_seq}, "anchor": {"ss": ext_ss, "len": m},
        "secondary_structure": ({"extension": ext_ss} if dom is None else {"extension": ext_ss, "pattern": dom["ss_string"]}), "hotspots": hotspots, "crop_radius_A": None,
        **({"domain": dom} if dom is not None else {}),
        **({"hotspot_draw": {"mode": "tip", "salt": hd.get("salt", ""), "seed": hs_seed}} if str(hd.get("mode", "task")) == "tip" else {}),
        "spec_positions": {"binding": bind_pos, "not_binding": nb_pos, "chain": "B",
                           "note": "positions in the order of chain B residues of the parent backbone file (verified by boltzgen check b-factor flags)"},
        "num_designs": int(ts.get("designs_per_task") or 1), "diffusion_batch_size": int(params.get("diffusion_batch_size", 2)),
        "inverse_fold_num_sequences": int(params.get("inverse_fold_num_sequences", 2)), "budget": int(params.get("budget", 10)), "alpha": float(params.get("alpha", 0.01)),
        "analysis_processes": int(params.get("analysis_processes", 4)),
        "early_filter": {"overrides": dict((params.get("early_filter") or {}).get("overrides") or {}), "tip_length": None},
        "on_missing_filter": params.get("on_missing_filter", "stop_after_design"), "starts_with_met": False, "refold_survivors": bool(params.get("refold_survivors", True)),
        "exercise_downstream_n": int(params.get("exercise_downstream_n", 0)), "compact": bool(params.get("compact", True)),
        "spec": {"path": _rel(spec_file), "stem": stem, "sha256": sha256_file(spec_file), "binder_chain_id": "B" if (dom is not None and dom["mode"] == "fuse") else "A"},
        "stage2": {"parent": steps[0], "parent_copy": _rel(parent_cif), "parent_copy_sha256": sha256_file(parent_cif), "control_check": ctl,
                   "combined_input": _rel(stage2_cif), "combined_input_sha256": sha256_file(stage2_cif), "combine_fit": comb,
                   "refold_template_note": "BoltzGen refolding templates every non-design token: the stage-1 tip is templated (assisted), never pooled with independent predictions"},
        "optimization_steps": steps,
        "rng": {"streams": ["stage2.domain" if dom is not None else "stage2.extension", "hotspots.anchor"], "base_seed": seed,
                "method": "numpy SeedSequence([seed, sha256('glp1r.generate|<stream>')[:8]])"},
        # x1fuse: stage-2 tasks used to IGNORE params.design_checkpoints / step_scale / noise_scale (no `design_knobs` key => no flag reached BoltzGen; the x1fuse 'adherence' arm was an exact
        # duplicate of the default arm). The key is written only when a knob is actually set, so every legacy stage-2 task.json stays byte-identical.
        **({"design_knobs": {k: params.get(k) for k in ("design_checkpoints", "step_scale", "noise_scale")}}
           if any(params.get(k) is not None for k in ("design_checkpoints", "step_scale", "noise_scale")) else {}),
        **({"inverse_fold_avoid": avoid} if "inverse_fold_avoid" in params else {}),      # only when the recipe sets it: legacy stage-2 task.json files stay byte-identical
        "params": dict(params), "created_utc": utc_now_iso(),
        "origin_statement": ("Within-campaign two-stage generation: stage 1 tip generated from scratch by BoltzGen against receptor coordinates only; stage 2 extends that "
                             f"tip ({tip['lineage_id']}) with BoltzGen {'design_insertions' if dom is None or dom['mode'] == 'blocks' else 'fuse of a designed domain'} against "
                             f"{rec.model_id} receptor coordinates; no ligand sequence or coordinates in any input." + inverse_fold_avoid_note(avoid)),
    }
    atomic_write_json(td / TASK_JSON, task)
    return task


# ================================================================================================================ early filter


@dataclasses.dataclass
class FilterResult:
    """One backbone's early-filter outcome. status: pass | fail | incomplete (a criterion could not be evaluated: never a pass, never counted as a
    geometric failure) | error (unreadable structure: execution outcome) | not_applied (no filter available)."""

    name: str
    index: int
    status: str
    reasons: list[str]
    values: dict[str, Any]
    criteria: dict[str, Any] = dataclasses.field(default_factory=dict)
    thresholds: dict[str, Any] = dataclasses.field(default_factory=dict)
    error: str | None = None

    @property
    def passed(self) -> bool | None:
        return True if self.status == "pass" else (False if self.status == "fail" else None)


def chains_for(task: Mapping[str, Any]) -> tuple[str, str]:
    """(receptor chain, designed chain) of BoltzGen output files: protein entity first -> designed A / receptor B (also stage 2); file entity first -> receptor A / designed B.
    Passed explicitly because the geometry module's automatic receptor identification fails on small local crops (sequence identity to the full receptor < threshold)."""
    if str((task.get("domain") or {}).get("mode")) == "fuse":      # x1fuse: the receptor file entity is listed FIRST (the fuse target must be last) -> receptor A, designed (tip + fused domain) B
        return ("A", "B")
    return ("A", "B") if task.get("entity_order") == "file_first" else ("B", "A")


def _accepts_chains(fn: Callable) -> bool:
    import inspect

    try:
        ps = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    return len(ps) >= 3 or any(p.name == "chains" for p in ps)


def get_early_filter(reference_model_id: str | None = None) -> tuple[Callable[[str, Mapping[str, Any]], Any] | None, str | None]:
    """Adapter to ``geometry.early_filter`` (path, params) from the geometry slice. The thresholds are configs/geometry.yaml ``early_filter.*`` (native-relative
    screening conventions, never edited here); recipe overrides are explicit dotted keys and are recorded in task.json. Returns (None, why) when the
    function does not exist, so the caller saves backbones and stops (no ad-hoc substitute filter exists)."""
    try:
        from . import geometry
    except Exception as e:  # pragma: no cover - depends on the other slice
        return None, f"geometry module unavailable: {type(e).__name__}: {e}"
    fn = getattr(geometry, "early_filter", None)
    if fn is None:
        return None, "geometry.early_filter not present yet"
    import inspect

    accepts = set(inspect.signature(fn).parameters)

    def call(path: str, overrides: Mapping[str, Any], chains: tuple[str, str] | None = None) -> Any:
        kw: dict[str, Any] = {}
        if chains:
            kw["receptor_chain"], kw["designed_chain"] = chains
        if reference_model_id and "reference_model_id" in accepts:
            kw["reference_model_id"] = reference_model_id
        ov = {(k if k.startswith("early_filter.") else f"early_filter.{k}"): v for k, v in (overrides or {}).items()}
        if ov:
            if "overrides" in accepts:
                kw["overrides"] = ov
            else:
                kw["params"] = geometry.load_params().override(**ov)
        return fn(path, **kw)

    return call, None


def _normalise_filter_output(out: Any) -> tuple[str, list[str], dict[str, Any], dict[str, Any], dict[str, Any], str | None]:
    """Accept the geometry slice's EarlyFilterResult (status/reasons/criteria/values/thresholds) or the plain mapping (pass/reasons/values)."""
    if isinstance(out, Mapping):
        if "pass" not in out:
            raise GenerateError("early_filter returned a mapping without a 'pass' key")
        return ("pass" if out["pass"] else "fail"), [str(r) for r in (out.get("reasons") or [])], dict(out.get("values") or {}), {}, {}, None
    status = getattr(out, "status", None)
    if status not in ("pass", "fail", "incomplete", "error"):
        raise GenerateError(f"early_filter returned unsupported object {type(out).__name__} (status={status!r})")
    reasons = [str(r) for r in (getattr(out, "reasons", None) or [])]
    crit = dict(getattr(out, "criteria", None) or {})
    if status == "incomplete":
        reasons = reasons + [f"unevaluated:{k}" for k, v in crit.items() if v is None]
    return status, reasons, dict(getattr(out, "values", None) or {}), crit, dict(getattr(out, "thresholds", None) or {}), getattr(out, "error", None)


def terminal_polarity(cif: str, model_id: str = "6X18_active", chains: tuple[str, str] | None = None) -> dict[str, Any]:
    """DESCRIPTIVE terminal-polarity diagnostic (not a filter criterion): C-alpha distances of the first / last three residues of the designed chain to the
    centroid of the receptor activation_core C-alpha atoms (pocket) and anchor_core C-alpha atoms (ECD groove) after superposing the receptor TMD core on
    the reference model (geometry.align_to_reference). The centroids are receptor residue sets of regions.json; no ligand coordinates are used."""
    from . import geometry as geo

    ref = geo.get_reference(model_id)
    P = geo.load_params()
    cx = geo.load_complex(cif, chains[0] if chains else "auto", chains[1] if chains else "rest", reference=ref, backbone_only=True, params=P)
    al = geo.align_to_reference(cx, ref, P)
    if not al.ok:
        return {}
    ca = al.apply(cx.designed.ca_xyz())
    if len(ca) < 6 or not np.isfinite(ca).all():
        return {}

    def centroid(name: str) -> np.ndarray:
        ups = [int(x["uniprot_pos"]) for x in ref.contact_sets[name]["receptor_residues"] if x.get("uniprot_pos") is not None]
        return np.mean(np.array([ref.ca_by_pos[u] for u in ups if u in ref.ca_by_pos]), axis=0)

    pc, ac = centroid("activation_core"), centroid("anchor_core")
    dp, da = np.linalg.norm(ca - pc, axis=1), np.linalg.norm(ca - ac, axis=1)
    n3, c3 = float(dp[:3].mean()), float(dp[-3:].mean())
    return {"diag_nterm_to_pocket_A": round(n3, 2), "diag_cterm_to_pocket_A": round(c3, 2), "diag_nterm_to_anchor_A": round(float(da[:3].mean()), 2),
            "diag_cterm_to_anchor_A": round(float(da[-3:].mean()), 2), "diag_nterm_closer_to_pocket": bool(n3 < c3),
            "diag_closest_to_pocket_residue": int(dp.argmin()) + 1, "diag_closest_to_pocket_A": round(float(dp.min()), 2),
            "diag_closest_to_anchor_residue": int(da.argmin()) + 1, "diag_closest_to_anchor_A": round(float(da.min()), 2)}


REJECT_ARCHIVE = "rejected_backbones.tar.gz"
REJECT_INDEX = "rejected_backbones_index.tsv"


def extract_rejected(task_dir: Path, name_or_lineage: str, out_dir: Path | None = None) -> list[Path]:
    """AUDIT RETRIEVAL of a backbone moved aside by the early filter after the task was compacted: the files live in ``<task>/rejected_backbones.tar.gz`` (members
    ``rejected_backbones/<design file>``; index ``rejected_backbones_index.tsv``: design_file, member, sha256, bytes, lineage_id, early-filter status/reasons).
    ``name_or_lineage`` = a design file stem/name (``spec_x_len12x_07``), a design index, or a lineage id (``<run>/<task>/d7``). Returns the extracted paths (sha256-verified)
    under ``out_dir`` (default: tmp/generation_rejected_cache/<task_id>/)."""
    import tarfile

    td = Path(task_dir)
    idx_f, arc = td / REJECT_INDEX, td / REJECT_ARCHIVE
    if not (idx_f.exists() and arc.exists()):
        raise GenerateError(f"{td.name}: no {REJECT_ARCHIVE} (task not compacted or nothing was rejected)")
    key = str(name_or_lineage)
    rows = read_tsv(idx_f)
    hits = [r for r in rows if key in (r["design_file"], Path(r["design_file"]).stem, r["lineage_id"]) or (key.isdigit() and r["lineage_id"].endswith(f"/d{int(key)}"))]
    if not hits:
        raise GenerateError(f"{key!r} not in {idx_f.name}")
    out = Path(out_dir) if out_dir else paths.TMP / "generation_rejected_cache" / td.name
    out.mkdir(parents=True, exist_ok=True)
    done = []
    with tarfile.open(arc, "r:gz") as tf:
        for r in hits:
            data = tf.extractfile(r["member"]).read()
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise GenerateError(f"sha256 mismatch for {r['member']} in {arc}")
            dst = out / r["design_file"]
            dst.write_bytes(data)
            done.append(dst)
    return done


def find_backbone(task_dir: Path, stem: str, idx: int, suffix: str = ".cif") -> Path | None:
    """Design-step file of backbone ``idx``: BoltzGen zero-pads the index when a run has >= 11 designs (``stem_07.cif``), so names are never rebuilt by
    formatting; the file is found by its numeric index in the kept directory first, then in rejected_backbones/."""
    for d in (task_dir / BG_OUT / "intermediate_designs", task_dir / REJECT_DIR):
        if d.is_dir():
            for f in d.glob(f"{stem}_*{suffix}"):
                m = re.fullmatch(re.escape(stem) + r"_(\d+)" + re.escape(suffix), f.name)
                if m and int(m.group(1)) == int(idx):
                    return f
    if suffix == ".cif" and (Path(task_dir) / REJECT_INDEX).exists():          # compacted task: the backbone is in the archive
        for r in read_tsv(Path(task_dir) / REJECT_INDEX):
            m = re.fullmatch(re.escape(stem) + r"_(\d+)\.cif", r["design_file"])
            if m and int(m.group(1)) == int(idx):
                try:
                    return next(iter(extract_rejected(Path(task_dir), r["design_file"])), None)
                except GenerateError:
                    return None
    return None


def list_backbones(design_dir: Path) -> list[dict]:
    return [r for r in backends.list_boltzgen_designs(design_dir) if r["design_index"] is not None]


def apply_early_filter(task_dir: Path, *, stem: str, overrides: Mapping[str, Any], filter_fn: Callable | None, why_missing: str | None = None,
                       move_rejected: bool = True, diagnostics_fn: Callable[..., Mapping[str, Any]] | None = None,
                       chains: tuple[str, str] | None = None) -> list[FilterResult]:
    """Evaluate every backbone of the design step (also those already moved aside by an earlier attempt) and move every backbone that is not a
    clean ``pass`` (fail, incomplete, error) into ``rejected_backbones/`` (moved, never deleted), so BoltzGen's continuation sees survivors only.
    Without a filter every result is ``not_applied`` and NOTHING is moved (the caller stops after design; no substitute filter is invented)."""
    ddir = task_dir / BG_OUT / "intermediate_designs"
    rdir = task_dir / REJECT_DIR
    found: dict[int, Path] = {}
    for d in (ddir, rdir):
        if d.is_dir():
            for b in list_backbones(d):
                if b["spec_stem"] == stem:
                    found.setdefault(int(b["design_index"]), Path(b["cif"]))
    results: list[FilterResult] = []
    for idx in sorted(found):
        cif = found[idx]
        if filter_fn is None:
            results.append(FilterResult(cif.name, idx, "not_applied", [], {}, error=why_missing))
            continue
        try:
            raw = filter_fn(str(cif), overrides, chains) if (chains and _accepts_chains(filter_fn)) else filter_fn(str(cif), overrides)
            status, reasons, values, crit, thr, err = _normalise_filter_output(raw)
            if diagnostics_fn is not None and status != "error":
                try:
                    values = {**values, **dict(diagnostics_fn(str(cif), chains) if (chains and _accepts_chains(diagnostics_fn)) else diagnostics_fn(str(cif)))}
                except Exception as e:  # diagnostics are descriptive only: a failure never changes the filter outcome
                    values = {**values, "diag_error": f"{type(e).__name__}: {e}"[:120]}
            results.append(FilterResult(cif.name, idx, status, reasons, values, crit, thr, err))
        except Exception as e:  # unparseable backbone / filter crash: recorded, never a pass and never a geometric fail
            results.append(FilterResult(cif.name, idx, "error", [], {}, error=f"{type(e).__name__}: {e}"[:300]))
    if move_rejected and filter_fn is not None:
        rdir.mkdir(exist_ok=True)
        for r in results:
            if r.status != "pass":
                for suffix in (".cif", ".npz"):
                    src = ddir / (Path(r.name).stem + suffix)
                    if src.exists():
                        shutil.move(str(src), str(rdir / src.name))
    return results


def _value_columns(results: Sequence[FilterResult]) -> list[str]:
    keys: list[str] = []
    for r in results:
        for k in r.values:
            if k not in keys:
                keys.append(k)
    return keys


def write_early_tables(task_dir: Path, task: Mapping[str, Any], results: Sequence[FilterResult], filter_digest: str | None) -> None:
    run_id, task_id = task["run_id"], task["task_id"]
    vkeys = _value_columns(results)
    rows, lrows = [], []
    for r in results:
        lid = f"{run_id}/{task_id}/d{r.index}"
        evaluated = r.status in ("pass", "fail")
        row = {"lineage_id": lid, "geom_early_pass": r.passed, "geom_early_reasons": (r.reasons if r.status != "not_applied" else None),
               "geom_early_status": r.status, "geom_early_criteria": (r.criteria or None), "geom_early_error": r.error,
               "geom_early_params_digest": filter_digest}
        for k in vkeys:
            row[f"geom_early_val_{k}"] = r.values.get(k)
        rows.append(row)
        lrows.append({"lineage_id": lid, "family": task["family"], "design_index": r.index, "geom_early_pass": r.passed,
                      "geom_early_reasons": (r.reasons if evaluated else None)})
    cols = ["lineage_id", "geom_early_pass", "geom_early_reasons", "geom_early_status", "geom_early_criteria", "geom_early_error",
            "geom_early_params_digest"] + [f"geom_early_val_{k}" for k in vkeys]
    write_tsv(task_dir / EARLY_TSV, cols, rows)
    write_tsv(task_dir / LINEAGES_TSV, ["lineage_id", "family", "design_index", "geom_early_pass", "geom_early_reasons"], lrows)


# ================================================================================================================ BoltzGen runner


class Runner:
    """Subprocess runner (overridable in tests): runs argv with the log in ``log`` and returns (returncode, elapsed_s)."""

    def __init__(self, env: Mapping[str, str] | None = None):
        self.env = dict(os.environ)
        self.env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "WANDB_MODE": "disabled"})
        self.env.update(env or {})

    def run(self, argv: Sequence[str], log: Path, cwd: Path) -> tuple[int, float]:
        log.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(log, "ab") as fh:
            fh.write(f"\n===== {utc_now_iso()} {shlex.join(map(str, argv))}\n".encode())
            fh.flush()
            rc = subprocess.run([str(a) for a in argv], stdout=fh, stderr=subprocess.STDOUT, env=self.env, cwd=str(cwd)).returncode
        return rc, time.time() - t0


def gpu_facts() -> dict:
    out: dict[str, Any] = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                           "node": os.uname().nodename.split(".")[0]}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        if r.returncode == 0:
            out["gpus"] = [ln.strip() for ln in r.stdout.strip().splitlines()]
    except Exception:  # pragma: no cover
        pass
    return out


def checkpoint_record(cfg: Mapping[str, Any] | None = None) -> dict:
    cfg = cfg or backends.load_backends()
    ck = cfg["backends"]["boltzgen"]["checkpoints"]
    keep = ("design_diverse", "design_adherence", "inverse_fold", "folding_boltz2_conf_final")
    return {k: {"sha256": ck[k]["sha256"], "file": Path(ck[k]["path"]).name} for k in keep}


class State:
    def __init__(self, td: Path):
        self.path = td / STATE_FILE
        self.d: dict[str, Any] = read_json(self.path) if self.path.exists() else {"phases": {}}

    def done(self, name: str) -> bool:
        return name in self.d["phases"] and self.d["phases"][name].get("ok") is True

    def mark(self, name: str, **info: Any) -> None:
        self.d["phases"][name] = {"ok": True, "utc": utc_now_iso(), **info}
        atomic_write_json(self.path, self.d)

    def note(self, key: str, value: Any) -> None:
        self.d[key] = value
        atomic_write_json(self.path, self.d)


def verify_check_flags(check_cif: str | os.PathLike, binding: Sequence[int], not_binding: Sequence[int]) -> None:
    """Round trip of the hotspot flags through `boltzgen check`: the check mmCIF keeps label_seq_id and carries B=80 on binding and B=160 on not_binding
    residues of the receptor chain (verified 2026-10-13). A mismatch means the spec would condition on the WRONG residues (positional addressing)."""
    import gemmi

    st = gemmi.read_structure(str(check_cif))
    chains = sorted(st[0], key=lambda c: -len(c))
    if not chains:
        raise GenerateError(f"{check_cif}: no chains")
    ch = chains[0]
    present = {r.label_seq for r in ch}
    got_b = sorted(r.label_seq for r in ch if abs(r[0].b_iso - 80.0) < 1e-3)
    got_n = sorted(r.label_seq for r in ch if abs(r[0].b_iso - 160.0) < 1e-3)
    exp_n = sorted(set(not_binding) & present)   # a local crop (include_proximity) legitimately drops not_binding residues that lie outside it
    if got_b != sorted(binding) or got_n != exp_n:
        raise GenerateError(f"hotspot flags do not round-trip through boltzgen check: binding expected {sorted(binding)[:12]}.. got {got_b[:12]}..; "
                            f"not_binding expected {len(exp_n)} (of {len(not_binding)} requested, the rest outside the crop) got {len(got_n)} residues")


def _verify_inputs(td: Path, task: Mapping[str, Any]) -> None:
    """Stale-input detection: the spec and the receptor files must hash to what prepare-task recorded."""
    spec = _abs(task["spec"]["path"])
    if not spec.is_file():
        raise GenerateError(f"spec file missing: {spec}")
    if sha256_file(spec) != task["spec"]["sha256"]:
        raise GenerateError(f"spec file {spec.name} changed after prepare-task (sha256 mismatch): re-run prepare-task or create a new task")
    rc = task["receptor"]
    cif = _abs(rc["cif"])
    if not cif.is_file() or sha256_file(cif) != rc["sha256"]["cif"]:
        raise GenerateError(f"receptor file {cif} changed after prepare-task (sha256 mismatch): results would be stale")
    base = cif.parent
    for key in ("regions.json", "residue_map.tsv", "crop.json"):
        f = base / key
        if not f.is_file() or sha256_file(f) != rc["sha256"][key]:
            raise GenerateError(f"{f} changed after prepare-task (sha256 mismatch)")
    chains = _cif_label_chains(cif)
    if set(chains) != {rc["chain_label_asym_id"]}:
        raise GenerateError(f"{cif} chains {sorted(chains)} != receptor-only {rc['chain_label_asym_id']!r}")
    if task.get("variant") == "staged_stage2":
        for key in ("parent_copy", "combined_input"):
            pc = _abs(task["stage2"][key])
            if not pc.is_file() or sha256_file(pc) != task["stage2"][key + "_sha256"]:
                raise GenerateError(f"stage-1 parent backbone {key.replace('_', ' ')} {pc.name} changed or is missing (sha256 mismatch)")


def _boltzgen_argv(task: Mapping[str, Any], spec: Path, out: Path, *, steps: Sequence[str], num_designs: int, extra_config: Mapping[str, Sequence[str]] | None = None,
                   budget: int | None = None, if_n: int | None = None, cfg: Mapping | None = None) -> list[str]:
    cfg = cfg or backends.load_backends()
    bg = cfg["backends"]["boltzgen"]
    proto = task["protocol"]
    overrides: dict[str, list[str]] = dict(extra_config or {})
    if "analysis" in steps:
        overrides.setdefault("analysis", []).append(f"num_processes={int(task['analysis_processes'])}")
    extra: list[str] = []
    # residues the inverse-folding step may not place: passed whenever that step is part of the call (continuation, exercise and resume calls all go through here);
    # an empty/absent value passes NO flag (BoltzGen's own default), so the argv of every legacy recipe is unchanged
    avoid = normalise_inverse_fold_avoid(task.get("inverse_fold_avoid"), task.get("protocol")) if "inverse_folding" in steps else ""
    knobs = task.get("design_knobs") or {}
    if "design" in steps:
        if knobs.get("design_checkpoints"):
            ck = bg["checkpoints"]
            names = {"diverse": "design_diverse", "adherence": "design_adherence"}
            bad = [n for n in knobs["design_checkpoints"] if n not in names]
            if bad:
                raise GenerateError(f"design_checkpoints {bad}: allowed {sorted(names)}")
            extra += ["--design_checkpoints", *[ck[names[n]]["path"] for n in knobs["design_checkpoints"]]]
        if knobs.get("step_scale") is not None:
            extra += ["--step_scale", str(float(knobs["step_scale"]))]
        if knobs.get("noise_scale") is not None:
            extra += ["--noise_scale", str(float(knobs["noise_scale"]))]
    return backends.boltzgen_command(
        [spec], out, protocol=proto, num_designs=num_designs, diffusion_batch_size=int(task["diffusion_batch_size"]), budget=budget,
        alpha=task["alpha"] if budget is not None else None, steps=list(steps), reuse=True, inverse_fold_num_sequences=if_n,
        inverse_fold_avoid=(avoid or None), config_overrides=overrides or None, extra_args=extra, cache=bg["cache"], num_workers=1, seed=int(task["seed"]), cfg=cfg)


def parse_design_id(design_id: str, stem: str) -> tuple[int, int | None] | None:
    m = re.fullmatch(re.escape(stem) + r"_(\d+)(?:_(\d+))?", design_id)
    if not m:
        return None
    return int(m.group(1)), (int(m.group(2)) if m.group(2) is not None else None)


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(x) or math.isinf(x)) else x


class TaskRun:
    """One generation task: check -> design -> early filter -> (survivors) inverse folding/refolding/analysis -> records."""

    def __init__(self, task_dir: str | os.PathLike, *, runner: Runner | None = None, filter_fn: Callable | None | str = "auto", standalone: bool = False,
                 phase: str = "full", cfg: Mapping[str, Any] | None = None, skip_check: bool = False,
                 diagnostics_fn: Callable | None | str = "auto"):
        self.td = Path(task_dir).resolve()
        self.runner = runner or Runner()
        self.standalone = standalone
        self.phase = phase
        self.cfg = cfg or backends.load_backends()
        self.skip_check = skip_check
        self._diag_arg = diagnostics_fn
        self.filter_why: str | None = None
        self._filter_arg = filter_fn
        self.task: dict[str, Any] = {}
        self.timings: dict[str, float] = {}
        self.state = State(self.td)

    # ---- helpers
    def _fail(self, code: int, reason: str, kind: str = "execution_error") -> int:
        rec = {"exit_code": code, "reason": reason, "fail_class": kind, "finished_utc": utc_now_iso(), "task_id": self.task.get("task_id")}
        atomic_write_json(self.td / "generate_failure.json", rec)
        if self.standalone:
            atomic_write_json(self.td / "FAILED.json", {"signature": self.task.get("spec", {}).get("sha256"), "exit_code": code, "reason": reason,
                                                        "finished_utc": rec["finished_utc"]})
        print(f"[generate] FAILED exit={code} {reason}", file=sys.stderr)
        return code

    def _timed(self, name: str, fn: Callable[[], Any]) -> Any:
        t0 = time.time()
        try:
            return fn()
        finally:
            self.timings[name] = round(self.timings.get(name, 0.0) + time.time() - t0, 2)

    # ---- phases
    def run(self) -> int:
        try:
            if not (self.td / TASK_JSON).exists():
                prepare_task(self.td)
            self.task = read_json(self.td / TASK_JSON)
            _verify_inputs(self.td, self.task)
        except GenerateError as e:
            return self._fail(EXIT_INPUT, f"input error: {e}", "input_error")
        t = self.task
        if self._filter_arg == "auto":
            self.filter_fn, self.filter_why = get_early_filter(t["receptor"]["model_id"])
        else:
            self.filter_fn = self._filter_arg  # type: ignore[assignment]
        spec = _abs(t["spec"]["path"])
        stem = t["spec"]["stem"]
        out = self.td / BG_OUT
        out.mkdir(exist_ok=True)
        log = self.td / "logs" / "boltzgen.log"
        # 1. boltzgen check (CPU, fail fast)
        if not self.skip_check and not self.state.done("check"):
            try:
                chk = self._timed("check", lambda: backends.run_boltzgen_check(spec, out / "check", cfg=self.cfg))
            except Exception as e:
                return self._fail(EXIT_INPUT, f"boltzgen check failed: {e}", "input_error")
            n_exp = t.get("n_designed", t["length"])
            if chk.get("designed_residues") not in (None, n_exp):
                return self._fail(EXIT_INPUT, f"boltzgen check reports {chk.get('designed_residues')} designed residues, expected {n_exp}", "input_error")
            try:
                verify_check_flags(chk["check_cif"], t["hotspots"]["binding_label_ids"], t["hotspots"]["not_binding_label_ids"])
            except GenerateError as e:
                return self._fail(EXIT_INPUT, str(e), "input_error")
            self.state.mark("check", **{k: chk[k] for k in ("designed_residues", "unresolved_residues", "unresolved_atoms")})
        # 2. design step
        if not self.state.done("design"):
            argv = _boltzgen_argv(t, spec, out, steps=["design"], num_designs=t["num_designs"], cfg=self.cfg)
            rc, el = self._timed("design", lambda: self.runner.run(argv, log, self.td))
            self.timings["design_wall_s"] = round(el, 1)
            if rc != 0:
                return self._fail(rc, f"boltzgen design step exited {rc}; see {_rel(log)}")
            bbs = [b for b in list_backbones(out / "intermediate_designs") if b["spec_stem"] == stem]
            if not bbs:
                return self._fail(EXIT_ERROR, "design step exited 0 but wrote no backbones", "execution_error")
            self.state.mark("design", n_backbones=len(bbs), wall_s=round(el, 1), gpu=gpu_facts(), argv=[str(a) for a in argv],
                            files=[{"file": Path(b["cif"]).name, "sha256": sha256_file(b["cif"])} for b in bbs])
            atomic_write_json(self.td / DESIGN_DONE, self.state.d["phases"]["design"])
        # 3. early filter
        if not self.state.done("filter"):
            digest = None
            if self.filter_fn is not None:
                try:
                    from . import geometry

                    digest = geometry.load_params().override(**{(k if k.startswith("early_filter.") else f"early_filter.{k}"): v
                                                                for k, v in t["early_filter"]["overrides"].items()}).digest()
                except Exception:  # pragma: no cover
                    digest = None
            mid = t["receptor"]["model_id"]
            diag = (lambda p, chains=None: terminal_polarity(p, mid, chains)) if self._diag_arg == "auto" else self._diag_arg
            results = self._timed("early_filter", lambda: apply_early_filter(self.td, stem=stem, overrides=t["early_filter"]["overrides"], filter_fn=self.filter_fn,
                                                                              why_missing=self.filter_why, diagnostics_fn=(diag if self.filter_fn else None),
                                                                              chains=chains_for(t)))
            write_early_tables(self.td, t, results, digest)
            thr = next((r.thresholds for r in results if r.thresholds), None)
            self.state.mark("filter", applied=self.filter_fn is not None, why_not_applied=self.filter_why, n_backbones=len(results),
                            n_pass=sum(r.status == "pass" for r in results), n_fail=sum(r.status == "fail" for r in results),
                            n_incomplete=sum(r.status == "incomplete" for r in results), n_error=sum(r.status == "error" for r in results),
                            params_digest=digest, thresholds_example=thr)
            atomic_write_json(self.td / FILTER_DONE, self.state.d["phases"]["filter"])
        fst = self.state.d["phases"]["filter"]
        survivors = self._survivor_names(stem)
        if fst.get("applied") is False:
            if t["on_missing_filter"] == "stop_after_design":
                return self._finish(design_only=True, note=f"early filter not applied ({fst.get('why_not_applied')}): backbones saved, nothing refolded")
        if self.phase == "design":
            return self._finish(design_only=True, note="phase=design")
        # 4. continue on survivors only
        n_surv = len(survivors)
        if n_surv and t["refold_survivors"] and not self.state.done("continue"):
            steps = ["inverse_folding", "folding"] + (["design_folding"] if t["protocol"] == "protein-anything" else []) + ["analysis", "filtering"]
            n_seq = n_surv * t["inverse_fold_num_sequences"]
            argv = _boltzgen_argv(t, spec, out, steps=steps, num_designs=t["num_designs"], budget=max(1, n_seq), if_n=t["inverse_fold_num_sequences"],
                                  cfg=self.cfg)
            rc, el = self._timed("continue", lambda: self.runner.run(argv, log, self.td))
            self.timings["continue_wall_s"] = round(el, 1)
            if rc != 0:
                return self._fail(rc, f"boltzgen continuation (inverse folding/refolding/analysis) exited {rc}; see {_rel(log)}")
            self.state.mark("continue", n_survivors=n_surv, n_sequences_requested=n_seq, wall_s=round(el, 1), argv=[str(a) for a in argv])
        if n_surv == 0 and t.get("exercise_downstream_n", 0) > 0 and fst.get("applied") and not self.state.done("exercise"):
            rc = self._exercise_downstream(spec, stem, log)
            if rc != 0:
                return rc
        rc = self._finish(design_only=False)
        if rc == EXIT_OK and t.get("compact", False):
            try:
                compact_task(self.td)
            except Exception as e:      # a compaction problem never fails a finished task; it is recorded and the files stay loose
                res = read_json(self.td / RESULT_FILE)
                res["compaction"] = {"error": f"{type(e).__name__}: {e}"[:300], "utc": utc_now_iso()}
                atomic_write_json(self.td / RESULT_FILE, res)
        return rc

    def _exercise_downstream(self, spec: Path, stem: str, log: Path) -> int:
        """SOFTWARE PATH CHECK ONLY: when no backbone passed the early filter, run inverse folding/refolding/analysis on the first N filter-REJECTED backbones in a
        separate output tree so that the downstream parsers and resource records are exercised on real BoltzGen output. Results go to exercise_*.tsv (never
        candidates.tsv): they are not candidates, are not counted in any funnel and carry no scientific meaning."""
        t = self.task
        n = int(t.get("exercise_downstream_n", 0))
        rej = sorted((p for p in (self.td / REJECT_DIR).glob(f"{stem}_*.cif")), key=lambda p: int(p.stem.rsplit("_", 1)[1]))[:n]
        if not rej:
            self.state.mark("exercise", n=0)
            return EXIT_OK
        exo = self.td / "exercise" / BG_OUT
        idir = exo / "intermediate_designs"
        idir.mkdir(parents=True, exist_ok=True)
        for p in rej:
            for suf in (".cif", ".npz"):
                src = p.with_suffix(suf)
                if src.exists() and not (idir / src.name).exists():
                    shutil.copy2(src, idir / src.name)
        steps = ["inverse_folding", "folding"] + (["design_folding"] if t["protocol"] == "protein-anything" else []) + ["analysis", "filtering"]
        argv = _boltzgen_argv(t, spec, exo, steps=steps, num_designs=t["num_designs"], budget=max(1, n * t["inverse_fold_num_sequences"]),
                              if_n=t["inverse_fold_num_sequences"], cfg=self.cfg)
        rc, el = self._timed("exercise", lambda: self.runner.run(argv, log, self.td))
        if rc != 0:
            return self._fail(rc, f"exercise continuation exited {rc}; see {_rel(log)}")
        csv_path = exo / "final_ranked_designs" / "all_designs_metrics.csv"
        n_rows = 0
        if csv_path.exists():
            parsed = backends.parse_boltzgen_metrics(csv_path)
            mrows, crows = self._records(parsed, stem, out=exo)
            for r in crows:
                r["exercise_only"] = True
            write_tsv(self.td / "exercise_candidates.tsv", self._candidate_columns(crows), crows)
            n_rows = len(crows)
        self.state.mark("exercise", n=len(rej), n_rows=n_rows, wall_s=round(el, 1), note="software path check on filter-rejected backbones; not candidates")
        return EXIT_OK

    def _survivor_names(self, stem: str) -> list[str]:
        rows = read_tsv(self.td / EARLY_TSV) if (self.td / EARLY_TSV).exists() else []
        keep = {int(r["lineage_id"].rsplit("/d", 1)[1]) for r in rows if r["geom_early_pass"] == "true"}
        out = []
        for i in sorted(keep):
            f = find_backbone(self.td, stem, i)
            out.append(f.name if f else f"{stem}_{i}.cif")
        return out

    # ---- records
    def _finish(self, design_only: bool, note: str | None = None) -> int:
        t = self.task
        stem = t["spec"]["stem"]
        out = self.td / BG_OUT
        cand_rows: list[dict] = []
        metric_rows: list[dict] = []
        csv_path = out / "final_ranked_designs" / "all_designs_metrics.csv"
        if not design_only and csv_path.exists():
            parsed = backends.parse_boltzgen_metrics(csv_path)
            metric_rows, cand_rows = self._records(parsed, stem)
        elif not design_only and self._survivor_names(stem) and t["refold_survivors"]:
            return self._fail(EXIT_ERROR, f"continuation finished but {csv_path} is missing: no metrics were produced", "execution_error")
        cand_cols = self._candidate_columns(cand_rows)
        write_tsv(self.td / CANDIDATES_TSV, cand_cols, cand_rows)
        if metric_rows:
            mcols = ["cand_id", "lineage_id", "design_id"] + sorted({k for r in metric_rows for k in r} - {"cand_id", "lineage_id", "design_id"})
            write_tsv(self.td / METRICS_TSV, mcols, metric_rows)
        else:
            write_tsv(self.td / METRICS_TSV, ["cand_id", "lineage_id", "design_id"], [])
        fst = self.state.d["phases"].get("filter", {})
        # wall times of phases finished in earlier attempts live in the state file; a records rebuild must not erase them either
        timings = {f"{k}_wall_s": v["wall_s"] for k, v in self.state.d["phases"].items() if isinstance(v, dict) and v.get("wall_s") is not None}
        if not self.timings and (self.td / RESULT_FILE).exists():
            timings = {**(read_json(self.td / RESULT_FILE).get("timings_s") or {}), **timings}
        timings = {**timings, **self.timings}
        prev_comp = (read_json(self.td / RESULT_FILE).get("compaction") if (self.td / RESULT_FILE).exists() else None)
        res = {"schema": "glp1r.generate.result/v1", "task_id": t["task_id"], "design_only": design_only, "note": note, "timings_s": timings,
               **({"compaction": prev_comp} if prev_comp else {}),
               "phases": self.state.d["phases"], "n_backbones": fst.get("n_backbones"), "n_early_pass": fst.get("n_pass") if fst.get("applied") else None,
               "n_early_fail": fst.get("n_fail") if fst.get("applied") else None, "n_early_incomplete": fst.get("n_incomplete"),
               "n_early_error": fst.get("n_error"), "n_sequences": len(cand_rows), "gpu": gpu_facts(),
               "boltzgen_seed_records": sorted(p.name for p in out.glob("seed_record_*.json")), "finished_utc": utc_now_iso()}
        atomic_write_json(self.td / RESULT_FILE, res)
        n_done = len([r for r in cand_rows if r.get("pred_bg_design_to_target_iptm") is not None or r.get("pred_bg_complex_plddt") is not None])
        atomic_write_json(self.td / SUMMARY_FILE, {"n_candidates_completed": (n_done if not (design_only or not t["refold_survivors"]) else None), "n_backbones": fst.get("n_backbones"),
                                                   "n_early_pass": res["n_early_pass"], "design_only": design_only})
        if self.standalone:
            common.mark_done(self.td, t["spec"]["sha256"], 0, note=note)
        print(f"[generate] task {t['task_id']} finished: backbones={fst.get('n_backbones')} early_pass={res['n_early_pass']} sequences={len(cand_rows)} "
              f"design_only={design_only}")
        return EXIT_OK

    def _records(self, parsed: list[dict], stem: str, out: Path | None = None) -> tuple[list[dict], list[dict]]:
        t = self.task
        out = out or (self.td / BG_OUT)
        cfg = self.cfg
        ck = checkpoint_record(cfg)
        bgv = cfg["backends"]["boltzgen"]["version"]
        seed_files = sorted(out.glob("seed_record_*.json"))
        gpu_name = None
        for sf in seed_files:
            try:
                gpu_name = read_json(sf).get("gpu_name") or gpu_name
            except Exception:
                pass
        gpu = gpu_facts()
        early = {r["lineage_id"]: r for r in read_tsv(self.td / EARLY_TSV)} if (self.td / EARLY_TSV).exists() else {}
        cand_rows, metric_rows = [], []
        for row in parsed:
            pid = parse_design_id(str(row.get("id")), stem)
            if pid is None or pid[1] is None:
                continue
            idx, k = pid
            seq = row.get("designed_chain_sequence") or row.get("designed_sequence")
            if not seq or not isinstance(seq, str):
                continue
            lid = f"{t['run_id']}/{t['task_id']}/d{idx}"
            seq_note = None
            if t.get("variant") == "staged_stage2":
                if len(seq) == t["n_designed"]:                       # BoltzGen reported only the inserted residues: the fixed stage-1 tip precedes them
                    seq, seq_note = t["tip"]["sequence"] + seq, "tip sequence prepended (BoltzGen reported the designed residues only)"
                elif len(seq) != t["length"]:
                    seq_note = f"unexpected chain length {len(seq)} (expected {t['length']})"
            cid = _cand_id(seq, t["family"])
            did = str(row["id"])
            bb = find_backbone(self.td, stem, idx) or (out / "intermediate_designs" / f"{stem}_{idx}.cif")
            ifc = out / "intermediate_designs_inverse_folded" / f"{did}.cif"
            # the refolded complex of a sequence is written as final_ranked_designs/final_<budget>_designs/rank<k>_<id>.cif (budget = all sequences of the task)
            refold = next(iter(sorted((out / "final_ranked_designs").glob(f"final_*_designs/rank*_{did}.cif"))), None)
            refold_npz = out / "intermediate_designs_inverse_folded" / "fold_out_npz" / f"{did}.npz"
            probs = common.validate_sequence(seq)
            er = early.get(lid, {})
            c = {
                "sequence": seq, "family": t["family"], "design_index": idx, "lineage_id": lid, "cand_id": cid, "parent_cand_id": None, "optimization_steps": None,
                "structure_path": _rel(bb) if bb.exists() else None, "structure_chain": chains_for(t)[1], "is_fixture": False, "is_control": False,
                "gen_known_ligand_input": False, "gen_backend": "boltzgen", "gen_backend_version": bgv, "gen_checkpoint": json.dumps(ck, sort_keys=True),
                "gen_seed": t["seed"], "gen_recipe_id": t["recipe_id"], "gen_model_id": t["receptor"]["model_id"],
                "gen_hotspots": {"binding_label_ids": t["hotspots"]["binding_label_ids"], "evidence": t["hotspots"]["binding_evidence"],
                                 "roles": {k: {kk: vv for kk, vv in v.items() if kk in ("set", "label_ids", "uniprot", "evidence", "tiers")}
                                           for k, v in t["hotspots"]["roles"].items()},
                                 "literature_text": t["hotspots"]["literature_text"], "not_binding_label_ids": t["hotspots"]["not_binding_label_ids"],
                                 "numbering": "label_seq_id of the receptor chain (BoltzGen); UniProt via residue_map.tsv"},
                "gen_crop": f"{t['receptor']['crop']} ({t['receptor']['n_tokens']} residues; chain {t['receptor']['chain_label_asym_id']})",
                "gen_settings": {k: t[k] for k in ("variant", "protocol", "tip", "anchor", "secondary_structure", "diffusion_batch_size", "num_designs",
                                                   "inverse_fold_num_sequences", "budget", "alpha", "early_filter", "starts_with_met", "crop_radius_A")}
                | {"spec_sha256": t["spec"]["sha256"], "gpu": gpu.get("gpus"), "gpu_note": "seeded generation reproducible per GPU model only"}
                | ({"domain": {k: t["domain"][k] for k in ("mode", "pattern_id", "segments", "ss_string")}} if t.get("domain") else {})
                | ({"inverse_fold_avoid": t["inverse_fold_avoid"]} if "inverse_fold_avoid" in t else {}),
                "gen_target_length": t["length"], "gen_origin_statement": t["origin_statement"], "gen_spec_path": t["spec"]["path"],
                "gen_structure_inverse_folded": _rel(ifc) if ifc.exists() else None, "gen_structure_inverse_folded_sha256": sha256_file(ifc) if ifc.exists() else None,
                "gen_structure_refolded": _rel(refold) if refold else None, "gen_structure_refolded_sha256": sha256_file(refold) if refold else None,
                "gen_structure_design_sha256": sha256_file(bb) if bb.exists() else None, "gen_if_alternative": k, "gen_sequence_problems": probs or None,
                "gen_gpu_model": gpu_name or (gpu.get("gpus") or [None])[0],
                "gen_early_filter_status": er.get("geom_early_status") or None, "gen_early_filter_reasons": er.get("geom_early_reasons") or None,
                "gen_early_filter_values": ({k[len("geom_early_val_"):]: v for k, v in er.items() if k.startswith("geom_early_val_") and v != ""} or None),
                "gen_refold_template_mode": ("receptor_and_stage1_tip (assisted)" if t.get("variant") == "staged_stage2" else "receptor_only"),
            }
            if t.get("variant") == "staged_stage2":
                st = t["optimization_steps"][0]
                c["optimization_steps"] = t["optimization_steps"]
                c["gen_parent_lineage_id"] = st["parent_lineage_id"]
                c["gen_root_lineage_id"] = st["parent_lineage_id"]
                c["gen_tip_sequence"] = st["parent_tip_sequence"]
            c["gen_sequence_note"] = seq_note
            core = row.get("core") or {}
            for name, v in core.items():
                c[name] = v
            c["pred_bg_pass_filters"] = row.get("pass_filters")
            c["pred_bg_num_filters_passed"] = row.get("num_filters_passed")
            cand_rows.append(c)
            mr = {kk: vv for kk, vv in row.items() if kk not in ("core", "missing_core")}
            mr.update({"cand_id": cid, "lineage_id": lid, "design_id": did})
            metric_rows.append(mr)
        return metric_rows, cand_rows

    @staticmethod
    def _candidate_columns(rows: Sequence[Mapping[str, Any]]) -> list[str]:
        base = ["sequence", "family", "design_index", "lineage_id", "cand_id", "parent_cand_id", "optimization_steps", "structure_path", "structure_chain",
                "is_fixture", "is_control", "gen_known_ligand_input"]
        seen = list(base)
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.append(k)
        return seen


# ---------------------------------------------------------------------------------------------------------------- compaction (file-count / size control)

SCRATCH_DIRS = [   # regenerable BoltzGen scratch, relative to <task>/boltzgen (nothing here is an input of any later step of OUR pipeline)
    "check", "previous-config-*", "intermediate_designs/lightning_logs", "intermediate_designs/molecules_out_dir", "intermediate_designs/*.pkl.gz",
    "intermediate_designs_inverse_folded/lightning_logs", "intermediate_designs_inverse_folded/molecules_out_dir", "intermediate_designs_inverse_folded/metrics_tmp",
    "intermediate_designs_inverse_folded/des_pdbs", "intermediate_designs_inverse_folded/des_refold_pdbs", "intermediate_designs_inverse_folded/fold_out_npz",
    "intermediate_designs_inverse_folded/fold_out_design_npz", "intermediate_designs_inverse_folded/refold_cif", "intermediate_designs_inverse_folded/refold_design_cif",
    "intermediate_designs_inverse_folded/*.pkl.gz", "intermediate_designs_inverse_folded/*metrics_analyze.csv", "final_ranked_designs/intermediate_ranked_10_designs",
    "final_ranked_designs/results_overview.pdf", "final_ranked_designs/final_*_designs/before_refolding", "final_ranked_designs/final_designs_metrics_*.csv",
]


def _tree_stats(root: Path) -> dict:
    n = b = 0
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            try:
                b += os.lstat(os.path.join(dp, f)).st_size
                n += 1
            except OSError:
                pass
    return {"files": n, "bytes": b}


def _rm(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def compact_task(task_dir: str | os.PathLike, *, force: bool = False) -> dict:
    """Idempotent end-of-task compaction. (1) pack ``rejected_backbones/`` into ONE ``rejected_backbones.tar.gz`` + ``rejected_backbones_index.tsv``; loose copies are
    deleted only after the archive was re-opened and every member's sha256 matched the loose file; (2) drop regenerable BoltzGen scratch (SCRATCH_DIRS), the
    ``exercise/`` scratch tree (its tsv is kept) and empty directories. KEPT: spec/, seed records, config/, steps.yaml, logs/, parent/, all task tables, accepted
    backbones (+npz), inverse-folded CIFs, refolded CIFs (final_ranked_designs/final_*_designs/rank*.cif) and all_designs_metrics.csv. Sizes before/after go to
    task_result.json (``compaction``). Refuses (no change) unless the DONE-critical tables exist and are non-empty."""
    import tarfile

    td = Path(task_dir).resolve()
    need = [td / EARLY_TSV, td / LINEAGES_TSV, td / CANDIDATES_TSV, td / RESULT_FILE, td / TASK_JSON]
    missing = [p.name for p in need if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise GenerateError(f"{td.name}: not compacting, DONE-critical outputs missing/empty: {missing}")
    res = read_json(td / RESULT_FILE)
    if res.get("design_only"):
        raise GenerateError(f"{td.name}: design-only task (no early filter was applied): backbones are not filtered, not compacting")
    before = _tree_stats(td)
    task = read_json(td / TASK_JSON)
    rdir, arc, idx_f = td / REJECT_DIR, td / REJECT_ARCHIVE, td / REJECT_INDEX
    members: dict[str, bytes] = {}
    if arc.exists():
        with tarfile.open(arc, "r:gz") as tf:
            for m in tf.getmembers():
                if m.isfile():
                    members[Path(m.name).name] = tf.extractfile(m).read()
    loose = {f.name: f for f in sorted(rdir.glob("*"))} if rdir.is_dir() else {}
    changed = False
    for name, f in loose.items():
        data = f.read_bytes()
        if name in members and members[name] != data:
            raise GenerateError(f"{td.name}: {name} differs between rejected_backbones/ and the archive: refusing to overwrite evidence")
        if name not in members:
            members[name] = data
            changed = True
    if members and (changed or not arc.exists() or not idx_f.exists()):
        early = {int(r["lineage_id"].rsplit("/d", 1)[1]): r for r in read_tsv(td / EARLY_TSV)}
        stem = task["spec"]["stem"]
        tmp = td / (REJECT_ARCHIVE + ".tmp")
        rows = []
        with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
            for name in sorted(members):
                ti = tarfile.TarInfo(f"rejected_backbones/{name}")
                ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = len(members[name]), 0, 0o644, 0, 0, "", ""
                tf.addfile(ti, io.BytesIO(members[name]))
                m = re.fullmatch(re.escape(stem) + r"_(\d+)\.(cif|npz)", name)
                er = early.get(int(m.group(1))) if m else None
                rows.append({"design_file": name, "member": f"rejected_backbones/{name}", "sha256": hashlib.sha256(members[name]).hexdigest(), "bytes": len(members[name]),
                             "lineage_id": er["lineage_id"] if er else None, "geom_early_status": er.get("geom_early_status") if er else None,
                             "geom_early_reasons": er.get("geom_early_reasons") if er else None})
        os.replace(tmp, arc)
        write_tsv(idx_f, ["design_file", "member", "sha256", "bytes", "lineage_id", "geom_early_status", "geom_early_reasons"], rows)
    # verify the archive against the index (and the loose files) BEFORE anything is deleted
    if arc.exists():
        idx = {r["design_file"]: r for r in read_tsv(idx_f)}
        with tarfile.open(arc, "r:gz") as tf:
            names = {Path(m.name).name: m for m in tf.getmembers() if m.isfile()}
            if set(names) != set(idx):
                raise GenerateError(f"{td.name}: archive members differ from the index")
            for name, m in names.items():
                if hashlib.sha256(tf.extractfile(m).read()).hexdigest() != idx[name]["sha256"]:
                    raise GenerateError(f"{td.name}: archive member {name} fails its sha256")
        for name, f in loose.items():
            if name not in idx or hashlib.sha256(f.read_bytes()).hexdigest() != idx[name]["sha256"]:
                raise GenerateError(f"{td.name}: loose {name} does not match the verified archive")
        if rdir.exists():
            shutil.rmtree(rdir)
    removed: list[str] = []
    bg = td / BG_OUT
    for pat in SCRATCH_DIRS:
        for hit in sorted(bg.glob(pat)):
            removed.append(str(hit.relative_to(td)))
            _rm(hit)
    ex = td / "exercise"
    if ex.exists():
        removed.append("exercise/")
        shutil.rmtree(ex)
    for dp, dn, _fn in os.walk(td, topdown=False):       # empty directories (BoltzGen leaves many)
        for d in dn:
            q = Path(dp) / d
            if q.name not in ("logs", SPEC_DIR) and not any(q.iterdir()):
                q.rmdir()
    after = _tree_stats(td)
    rec = {"utc": utc_now_iso(), "before": before, "after": after, "rejected_archive": {"file": REJECT_ARCHIVE, "members": len(members), "bytes": arc.stat().st_size if arc.exists() else 0},
           "removed_scratch": removed, "retrieval": f"glp1r generate rejected-backbone --task-dir {_rel(td)} --lineage-id <run>/<task>/d<i>  (or tar -xzOf {REJECT_ARCHIVE} rejected_backbones/<file>)"}
    res = read_json(td / RESULT_FILE)
    prev = res.get("compaction") or {}
    if isinstance(prev.get("before"), dict) and prev["before"]["files"] > rec["before"]["files"]:
        rec["before"] = prev["before"]                       # repeated compaction keeps the ORIGINAL pre-compaction size
        rec["first_compacted_utc"] = prev.get("first_compacted_utc") or prev.get("utc")
    res["compaction"] = rec
    atomic_write_json(td / RESULT_FILE, res)
    return rec


def compact_run(run_id: str, root: Path | None = None) -> dict:
    rroot = Path(root) if root else paths.RUNS
    out = {"run_id": run_id, "compacted": 0, "skipped": {}, "files_before": 0, "files_after": 0, "bytes_before": 0, "bytes_after": 0}
    for td in sorted(p for p in (rroot / run_id / "tasks").iterdir() if p.is_dir()):
        if _task_status(td)[0] != "done" or not (td / TASK_JSON).exists():
            continue
        try:
            r = compact_task(td)
        except GenerateError as e:
            out["skipped"][td.name] = str(e)[:140]
            continue
        out["compacted"] += 1
        for k in ("files", "bytes"):
            out[f"{k}_before"] += r["before"][k]
            out[f"{k}_after"] += r["after"][k]
    return out


def _first_existing(cands: Iterable[Path]) -> Path | None:
    for c in cands:
        if c.exists():
            return c
    return None


def _cand_id(sequence: str, family: str) -> str:
    from . import schemas

    return schemas.make_cand_id(sequence, family)


# ================================================================================================================ collection / funnel


def _task_status(td: Path) -> tuple[str, dict]:
    f, d = td / "FAILED.json", td / "DONE.json"
    if f.exists():
        try:
            return "failed", read_json(f)
        except Exception:
            return "failed", {}
    if d.exists():
        try:
            rec = read_json(d)
        except Exception:
            return "incomplete", {}
        return ("done" if rec.get("exit_code") == 0 else "failed"), rec
    return "incomplete", {}


def _is_true(s: str | None) -> bool | None:
    if s is None or s == "":
        return None
    return s.strip().lower() == "true"


def collect_run(run_id: str, *, root: Path | None = None) -> dict:
    """Read the task records of one run (DONE tasks only enter the scientific denominators; FAILED/incomplete are listed separately)."""
    rd = (Path(root) if root else paths.RUNS) / run_id / "tasks"
    tasks = []
    for td in sorted(p for p in rd.iterdir() if p.is_dir()) if rd.is_dir() else []:
        status, rec = _task_status(td)
        tj = read_json(td / TASK_JSON) if (td / TASK_JSON).exists() else {}
        t = {"run_id": run_id, "task_id": td.name, "status": status, "fail_class": (rec or {}).get("fail_class"), "reason": (rec or {}).get("reason"),
             "recipe_id": tj.get("recipe_id"), "family": tj.get("family"), "variant": tj.get("variant"), "protocol": tj.get("protocol"),
             "length": tj.get("length"), "tip": tj.get("tip"), "anchor": tj.get("anchor"), "seed": tj.get("seed"), "dir": td,
             "model_id": (tj.get("receptor") or {}).get("model_id"), "n_binding_hotspots": len((tj.get("hotspots") or {}).get("binding_label_ids") or []),
             "crop": (tj.get("receptor") or {}).get("crop"), "crop_radius_A": tj.get("crop_radius_A"),
             "hotspot_mode": "+".join(sorted(((tj.get("hotspots") or {}).get("roles") or {}))) or None,
             "parent_lineage_id": ((tj.get("stage2") or {}).get("parent") or {}).get("parent_lineage_id"),
             "parent_run_id": ((tj.get("stage2") or {}).get("parent") or {}).get("parent_run_id"), "stage2_params": (tj.get("params") or {}).get("stage2")}
        t["early"] = read_tsv(td / EARLY_TSV) if status == "done" and (td / EARLY_TSV).exists() else []
        t["cands"] = read_tsv(td / CANDIDATES_TSV) if status == "done" and (td / CANDIDATES_TSV).exists() else []
        t["result"] = read_json(td / RESULT_FILE) if (td / RESULT_FILE).exists() else {}
        tasks.append(t)
    return {"run_id": run_id, "tasks": tasks}


def _not_evaluable(r: Mapping[str, Any]) -> bool:
    """A lineage whose ONLY failed criterion is ``alignment_failed`` could not be evaluated at all (the receptor frame is not obtainable from the generation input,
    e.g. a crop with < 20 TMD-core C-alpha atoms): it is neither a geometric pass nor a geometric negative and never enters a pass-rate denominator
    (reviewer fix: these rows used to be counted as decisive failures, e.g. the 8 A crops 0/32 and 32 of 192 backbones of one hotspot arm)."""
    try:
        return list(json.loads(r.get("geom_early_reasons") or "[]")) == ["alignment_failed"]
    except (ValueError, TypeError):
        return False


def _decisive(r: Mapping[str, Any]) -> bool:
    """Pass or fail with a measured criterion (incomplete / error / not_applied / not evaluable are excluded)."""
    return _is_true(r.get("geom_early_pass")) is not None and not _not_evaluable(r)


def funnel_rows(tasks: Sequence[Mapping[str, Any]], group_keys: Sequence[str] = ("recipe_id", "family", "variant", "protocol")) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Per-group funnel with independent-lineage denominators (one lineage = one backbone/trajectory) and task-level sensitivity rows."""
    groups: dict[tuple, list[Mapping[str, Any]]] = {}
    for t in tasks:
        groups.setdefault(tuple(t.get(k) for k in group_keys), []).append(t)
    rows: list[dict] = []
    reason_rows: list[dict] = []
    value_rows: list[dict] = []
    cat_rows: list[dict] = []

    def add(g: tuple, stage: str, k: int | None, n: int, unit: str, note: str = "") -> None:
        lo, hi = wilson(k, n) if k is not None else (None, None)
        rows.append({**dict(zip(group_keys, g)), "stage": stage, "numerator": k, "denominator": n, "rate": (k / n if (k is not None and n) else None),
                     "ci95_low": lo, "ci95_high": hi, "ci_method": "wilson", "unit": unit, "note": note})

    for g, ts in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        done = [t for t in ts if t["status"] == "done"]
        failed = [t for t in ts if t["status"] == "failed"]
        incomplete = [t for t in ts if t["status"] == "incomplete"]
        rows.append({**dict(zip(group_keys, g)), "stage": "tasks_total", "numerator": len(ts), "denominator": None, "unit": "task",
                     "note": f"done={len(done)} failed={len(failed)} incomplete={len(incomplete)}; failed/incomplete tasks are EXECUTION outcomes and excluded from every scientific denominator"})
        for fc in sorted({(t.get("fail_class") or "unclassified") for t in failed}):
            rows.append({**dict(zip(group_keys, g)), "stage": f"tasks_failed_{fc}", "numerator": sum(1 for t in failed if (t.get("fail_class") or "unclassified") == fc),
                         "denominator": None, "unit": "task", "note": ""})
        lineages = [(t, r) for t in done for r in t["early"]]
        n_lin = len(lineages)
        evaluated = [(t, r) for t, r in lineages if _decisive(r)]
        passed = [(t, r) for t, r in evaluated if _is_true(r["geom_early_pass"])]
        is_s2 = any(t.get("variant") == "staged_stage2" for t in done)
        # stage-2 extension backbones of ONE stage-1 tip share the tip and its receptor context: dependent samples, never independent lineages
        lin_unit = "dependent_extension_sample" if is_s2 else "lineage"
        lin_note = ("DEPENDENT samples: extensions of the same stage-1 tip (root lineage) share its sequence and pose; the interval is optimistic, use the root_lineage rows"
                    if is_s2 else "independent backbones (one diffusion trajectory each); correlated within a task (shared spec)")
        add(g, "lineages_generated", n_lin, n_lin, lin_unit, lin_note)
        n_ne = sum(1 for _, r in lineages if _not_evaluable(r))
        if n_ne:
            rows.append({**dict(zip(group_keys, g)), "stage": "lineages_not_evaluable", "numerator": n_ne, "denominator": n_lin, "unit": lin_unit,
                         "note": "only failed criterion = alignment_failed (receptor frame not obtainable from the generation input): neither pass nor negative, excluded from the pass-rate denominator"})
        for st in ("incomplete", "error", "not_applied"):
            k = sum(1 for _, r in lineages if (r.get("geom_early_status") or "") == st)
            if k:
                rows.append({**dict(zip(group_keys, g)), "stage": f"lineages_filter_{st}", "numerator": k, "denominator": n_lin, "unit": "lineage",
                             "note": {"incomplete": "a criterion could not be evaluated: never a pass, excluded from the pass-rate denominator",
                                      "error": "unreadable backbone / filter crash: execution outcome, excluded from the pass-rate denominator",
                                      "not_applied": "no early filter was available: backbones saved only"}[st]})
        add(g, "early_filter_pass", len(passed), len(evaluated), lin_unit,
            "pass rate among samples with a decisive filter outcome (pass or fail; not-evaluable rows excluded)" + (" -- " + lin_note if is_s2 else ""))
        # task-level sensitivity (clustered): tasks with >= 1 pass among tasks with >= 1 evaluated lineage
        tasks_eval = [t for t in done if any(_decisive(r) for r in t["early"])]
        tasks_any = [t for t in tasks_eval if any(_decisive(r) and _is_true(r.get("geom_early_pass")) for r in t["early"])]
        add(g, "tasks_with_any_early_pass", len(tasks_any), len(tasks_eval), "task", "cluster-robust view: lineages of one task share length/hotspots/seed stream")
        if is_s2:
            by_root: dict[Any, list[bool]] = {}
            for t, r in evaluated:
                by_root.setdefault(t.get("parent_lineage_id") or t["task_id"], []).append(bool(_is_true(r["geom_early_pass"])))
            add(g, "root_lineages_extended", len(by_root), len(by_root), "root_lineage", "stage-1 tips (independent root lineages) with >= 1 decisive extension sample")
            add(g, "root_lineages_with_any_early_pass", sum(1 for v in by_root.values() if any(v)), len(by_root), "root_lineage",
                "INDEPENDENT unit of the stage-2 recipe: tips with >= 1 extension passing the full early filter")
        # reasons (a lineage may fail several; counts are NOT exclusive)
        counts: dict[str, int] = {}
        for _, r in evaluated:
            if _is_true(r["geom_early_pass"]):
                continue
            try:
                rs = json.loads(r.get("geom_early_reasons") or "[]")
            except ValueError:
                rs = ["unparseable_reasons"]
            for x in rs or ["failed_without_named_reason"]:
                counts[x] = counts.get(x, 0) + 1
        for reason, k in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            lo, hi = wilson(k, len(evaluated))
            reason_rows.append({**dict(zip(group_keys, g)), "reason": reason, "n_lineages_failing": k, "n_evaluated": len(evaluated), "rate": k / len(evaluated),
                                "ci95_low": lo, "ci95_high": hi, "note": "non-exclusive: a backbone can fail several reasons"})
        # numeric early-filter values summary; categorical values (contact class, reverse-orientation flag, atom mode) as counts
        vkeys = sorted({k for _, r in lineages for k in r if k.startswith("geom_early_val_")})
        for vk in vkeys:
            raw_vals = [r.get(vk) for _, r in evaluated if r.get(vk) not in (None, "")]
            if raw_vals and all(_f(v) is None for v in raw_vals):
                cnt: dict[str, int] = {}
                for v in raw_vals:
                    cnt[str(v)] = cnt.get(str(v), 0) + 1
                for cat, k in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
                    lo, hi = wilson(k, len(raw_vals))
                    cat_rows.append({**dict(zip(group_keys, g)), "variable": vk[len("geom_early_val_"):], "category": cat, "n": k, "n_total": len(raw_vals),
                                     "rate": k / len(raw_vals), "ci95_low": lo, "ci95_high": hi})
                continue
            xs = [x for x in (_f(r.get(vk)) for _, r in evaluated) if x is not None]
            xp = [x for x in (_f(r.get(vk)) for _, r in passed) if x is not None]
            if xs:
                a = np.array(xs)
                value_rows.append({**dict(zip(group_keys, g)), "value": vk[len("geom_early_val_"):], "n_evaluated": len(xs), "median": float(np.median(a)),
                                   "q25": float(np.quantile(a, 0.25)), "q75": float(np.quantile(a, 0.75)), "min": float(a.min()), "max": float(a.max()),
                                   "median_among_pass": (float(np.median(xp)) if xp else None)})
        # downstream
        cands = [(t, c) for t in done for c in t["cands"]]
        lin_with_seq = {c["lineage_id"] for _, c in cands}
        add(g, "lineages_with_refolded_sequence", len(lin_with_seq), len(passed), lin_unit, "early-pass samples that yielded >= 1 sequence with BoltzGen metrics (execution losses included)" + (" -- DEPENDENT extension samples" if is_s2 else ""))
        add(g, "sequences", len(cands), len(cands), "sequence", "inverse-folded alternatives; not independent (sequence variants of one lineage)")
        add(g, "distinct_sequences", len({c["cand_id"] for _, c in cands}), len(cands), "sequence", "")
        bgp = [c for _, c in cands if _is_true(c.get("pred_bg_pass_filters")) is not None]
        add(g, "boltzgen_pass_filters", sum(1 for c in bgp if _is_true(c["pred_bg_pass_filters"])), len(bgp), "sequence",
            "BoltzGen's own default filters (its conventions; tool-internal numbers, not evidence of binding or activation)")
    return rows, reason_rows, value_rows, cat_rows


def _bin_len(n: Any) -> str | None:
    try:
        n = int(n)
    except (TypeError, ValueError):
        return None
    for lo, hi in ((8, 14), (15, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 50), (51, 60), (61, 70), (71, 90)):
        if lo <= n <= hi:
            return f"{lo}-{hi}"
    return str(n)


ORIENT_VARS = ("recipe_id", "family", "variant", "protocol", "hotspot_mode", "crop", "length_bin", "tip_ss", "tip_k", "anchor_ss", "anchor_len_bin")


def orientation_rows(tasks: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Orientation diagnostics by recipe variable (protocol section 2.2: a systematic geometry failure must be traced to the variable that changes it).
    Per level of each variable: lineages with a measured terminal polarity, the fraction whose N-terminus is nearer the pocket than the C-terminus
    (descriptive diag_nterm_closer_to_pocket) and the fraction flagged reverse by the early filter, with Wilson 95% intervals over lineages (correlated
    within a task; the task count is reported alongside)."""
    recs = []
    for t in tasks:
        if t["status"] != "done" or t.get("variant") == "staged_stage2":     # stage-2 chains carry a FIXED stage-1 tip: their polarity is imposed, not measured
            continue
        tip, anc = t.get("tip") or {}, t.get("anchor") or {}
        al = anc.get("len")
        var = str(t.get("variant") or "")
        scope = "full_length" if (var.startswith("single_stage") or var == "software_exercise") else ("tips_design_crop" if str(t.get("crop")) == "design_crop" else "tips_local_crop")
        feats = {"scope": scope, "recipe_id": t.get("recipe_id"), "family": t.get("family"), "variant": t.get("variant"), "protocol": t.get("protocol"),
                 "hotspot_mode": t.get("hotspot_mode"), "crop": (f"{t.get('crop')}" + (f"+r{t.get('crop_radius_A')}A" if t.get("crop_radius_A") else "")),
                 "length_bin": _bin_len(t.get("length")), "tip_ss": tip.get("ss"), "tip_k": tip.get("k"), "anchor_ss": anc.get("ss"),
                 "anchor_len_bin": (None if al is None else ("0" if int(al) == 0 else ("1-7" if int(al) < 8 else ("8-9" if int(al) < 10 else "10+"))))}
        for r in t["early"]:
            nc = _is_true(r.get("geom_early_val_diag_nterm_closer_to_pocket"))
            rev = _is_true(r.get("geom_early_val_geom_reverse_orientation"))
            if nc is None and rev is None:
                continue
            recs.append((t["task_id"], feats, nc, rev, _is_true(r.get("geom_early_pass"))))
    out: list[dict] = []
    for scope in sorted({x[1]["scope"] for x in recs}):
        sub = [x for x in recs if x[1]["scope"] == scope]
        for var in ORIENT_VARS:
            levels: dict[Any, list] = {}
            for tid, f, nc, rev, ps in sub:
                levels.setdefault(f.get(var), []).append((tid, nc, rev, ps))
            for lev, items in sorted(levels.items(), key=lambda kv: str(kv[0])):
                if lev is None:
                    continue
                nn = [x for x in items if x[1] is not None]
                rr = [x for x in items if x[2] is not None]
                k1, k2 = sum(1 for x in nn if x[1]), sum(1 for x in rr if x[2])
                lo1, hi1 = wilson(k1, len(nn))
                lo2, hi2 = wilson(k2, len(rr))
                pp = [x for x in items if x[3] is not None]
                k3 = sum(1 for x in pp if x[3])
                lo3, hi3 = wilson(k3, len(pp))
                out.append({"scope": scope, "n_filter_decisive": len(pp), "n_early_pass": k3, "frac_early_pass": (k3 / len(pp) if pp else None), "pass_ci95_low": lo3, "pass_ci95_high": hi3, "variable": var, "level": lev, "n_tasks": len({x[0] for x in items}), "n_lineages_polarity": len(nn), "n_nterm_closer_to_pocket": k1,
                            "frac_nterm_closer_to_pocket": (k1 / len(nn) if nn else None), "ci95_low": lo1, "ci95_high": hi1, "n_lineages_filter": len(rr),
                            "n_reverse_orientation_flag": k2, "frac_reverse_orientation_flag": (k2 / len(rr) if rr else None), "rev_ci95_low": lo2, "rev_ci95_high": hi2})
    return out


ORIENT_COLS = ["scope", "variable", "level", "n_tasks", "n_lineages_polarity", "n_nterm_closer_to_pocket", "frac_nterm_closer_to_pocket", "ci95_low", "ci95_high", "n_lineages_filter",
               "n_reverse_orientation_flag", "frac_reverse_orientation_flag", "rev_ci95_low", "rev_ci95_high", "n_filter_decisive", "n_early_pass", "frac_early_pass",
               "pass_ci95_low", "pass_ci95_high"]


def staged_comparison(tasks: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Staged (tip first, then extension) versus single-stage acceptance on a common unit: the INDEPENDENT ROOT LINEAGE (one stage-1 tip backbone / one
    single-stage backbone). Extension samples of one tip are dependent (shared tip and receptor context) and are never counted as independent.
    Rows per stage-2 recipe: stage-1 tips, accepted tips, extension samples, extension passes, roots with >= 1 passing extension, roots with >= 1 passing
    extension per stage-1 lineage (the headline rate, comparable with single-stage ``early_filter_pass``), total diffusion samples used."""
    out: list[dict] = []
    done = [t for t in tasks if t["status"] == "done"]
    by_group: dict[tuple, list[Mapping[str, Any]]] = {}
    for t in done:
        if t.get("variant") == "staged_stage2":
            sp = t.get("stage2_params") or {}
            by_group.setdefault((t["recipe_id"], t.get("family"), sp.get("parent_run"), sp.get("parent_recipe")), []).append(t)
    for (rid, fam, prun, prec), s2 in sorted(by_group.items(), key=lambda kv: str(kv[0])):
        s1 = [t for t in done if t.get("variant") == "staged_stage1" and t["run_id"] == prun and (not prec or t["recipe_id"] == prec)]
        n1 = sum(1 for t in s1 for r in t["early"] if _decisive(r))            # decisive rows only (incomplete / error / not-evaluable rows are not denominators)
        acc = {r["lineage_id"] for t in s1 for r in t["early"] if _decisive(r) and _is_true(r.get("geom_early_pass"))}
        n2 = sum(1 for t in s2 for r in t["early"] if _decisive(r))
        p2 = sum(1 for t in s2 for r in t["early"] if _decisive(r) and _is_true(r.get("geom_early_pass")))
        roots = {}
        for t in s2:
            roots.setdefault(t.get("parent_lineage_id"), 0)
            roots[t.get("parent_lineage_id")] += sum(1 for r in t["early"] if _decisive(r) and _is_true(r.get("geom_early_pass")))
        k_roots = sum(1 for v in roots.values() if v > 0)
        seqs = sum(len(t["cands"]) for t in s2)

        def add(stage: str, k: int | None, n: int | None, note: str = "") -> None:
            lo, hi = wilson(k, n) if (k is not None and n) else (None, None)
            out.append({"stage2_recipe": rid, "family": fam, "parent_run": prun, "stage": stage, "numerator": k, "denominator": n, "rate": (k / n if (k is not None and n) else None),
                        "ci95_low": lo, "ci95_high": hi, "note": note})

        add("stage1_tip_lineages", n1, n1, "independent root lineages (stage-1 tip backbones)")
        add("stage1_accepted_tips", len(acc), n1, "tip-mode early filter pass (ECD-anchor criterion switched off)")
        add("stage2_tasks_with_parent", len(roots), len(acc), "accepted tips that have a finished stage-2 task")
        add("stage2_extension_lineages", n2, n2, "dependent samples (extensions of the same tip)")
        add("stage2_extension_early_pass", p2, n2, "full early filter; dependent samples, intervals optimistic")
        add("roots_with_stage2_pass", k_roots, len(roots), "tips with >= 1 passing extension, among tips extended")
        add("roots_with_stage2_pass_per_stage1_lineage", k_roots, n1, "HEADLINE: comparable with single-stage early_filter_pass per independent lineage")
        add("diffusion_samples_total", n1 + n2, n1 + n2, "stage-1 + stage-2 diffusion samples (compute, not independence)")
        add("stage2_refolded_sequences", seqs, seqs, "inverse-folded alternatives of passing extensions (BoltzGen refolding templates the tip: assisted)")
    return out


STAGED_COLS = ["stage2_recipe", "family", "parent_run", "stage", "numerator", "denominator", "rate", "ci95_low", "ci95_high", "note"]
FUNNEL_COLS = ["recipe_id", "family", "variant", "protocol", "stage", "numerator", "denominator", "rate", "ci95_low", "ci95_high", "ci_method", "unit", "note"]
REASON_COLS = ["recipe_id", "family", "variant", "protocol", "reason", "n_lineages_failing", "n_evaluated", "rate", "ci95_low", "ci95_high", "note"]
CAT_COLS = ["recipe_id", "family", "variant", "protocol", "variable", "category", "n", "n_total", "rate", "ci95_low", "ci95_high"]
VALUE_COLS = ["recipe_id", "family", "variant", "protocol", "value", "n_evaluated", "median", "q25", "q75", "min", "max", "median_among_pass"]


def collect(run_ids: Sequence[str] | None = None, *, stage_prefix: Sequence[str] = ("smoke", "pilot", "prod"), out_dir: Path | None = None, merge_ledger: bool = False,
            root: Path | None = None) -> dict:
    """Merge task outputs into ``reports/generation_funnel.tsv`` (+ reasons/values) and optionally the ledger (single writer: ledger.merge_all)."""
    rroot = Path(root) if root else paths.RUNS
    if not run_ids:
        run_ids = sorted(d.name for d in rroot.iterdir() if d.is_dir() and any(f"_{s}_" in d.name for s in stage_prefix) and (d / "tasks").is_dir())
    tasks: list[dict] = []
    for rid in run_ids:
        tasks.extend(collect_run(rid, root=rroot)["tasks"])
    # only runs that contain generation tasks (task.json present) belong to this funnel
    tasks = [t for t in tasks if t.get("recipe_id")]
    rows, reasons, values, cats = funnel_rows(tasks)
    od = Path(out_dir) if out_dir else paths.REPORTS
    od.mkdir(parents=True, exist_ok=True)
    write_tsv(od / "generation_funnel.tsv", FUNNEL_COLS, rows)
    write_tsv(od / "generation_reasons.tsv", REASON_COLS, reasons)
    write_tsv(od / "generation_values.tsv", VALUE_COLS, values)
    write_tsv(od / "generation_categories.tsv", CAT_COLS, cats)
    write_tsv(od / "generation_orientation.tsv", ORIENT_COLS, orientation_rows(tasks))
    write_tsv(od / "generation_staged_vs_single.tsv", STAGED_COLS, staged_comparison(tasks))
    summary = {"runs": list(run_ids), "n_tasks": len(tasks), "n_done": sum(1 for t in tasks if t["status"] == "done"), "n_failed": sum(1 for t in tasks if t["status"] == "failed"),
               "n_incomplete": sum(1 for t in tasks if t["status"] == "incomplete"), "funnel": _rel(od / "generation_funnel.tsv")}
    if merge_ledger:
        from . import ledger

        res = ledger.merge_all(run_ids=list(run_ids))
        summary["ledger"] = str(getattr(res, "counts", None) or "merged")
    return summary


def backfill_diagnostics(run_id: str, *, root: Path | None = None) -> dict:
    """Add (or repair) the descriptive terminal-polarity columns (geom_early_val_diag_*) of early_filter.tsv rows that lack them (tasks that predate the diagnostics, or
    whose diagnostics failed). Chains are passed explicitly. Filter outcomes are never changed."""
    rroot = Path(root) if root else paths.RUNS
    n_tasks = n_rows = 0
    key = "geom_early_val_diag_nterm_closer_to_pocket"
    for td in sorted(p for p in (rroot / run_id / "tasks").iterdir() if p.is_dir()):
        if _task_status(td)[0] != "done" or not (td / EARLY_TSV).exists() or not (td / TASK_JSON).exists():
            continue
        rows = read_tsv(td / EARLY_TSV)
        todo = [r for r in rows if r.get("geom_early_status") in ("pass", "fail", "incomplete") and not r.get(key)]
        if not todo:
            continue
        tj = read_json(td / TASK_JSON)
        stem, mid, chains = tj["spec"]["stem"], tj["receptor"]["model_id"], chains_for(tj)
        for r in todo:
            idx = int(r["lineage_id"].rsplit("/d", 1)[1])
            cif = find_backbone(td, stem, idx)
            vals: dict[str, Any] = {}
            if cif is not None:
                try:
                    vals = terminal_polarity(str(cif), mid, chains)
                except Exception as e:
                    vals = {"diag_error": f"{type(e).__name__}: {e}"[:120]}
            for k, v in vals.items():
                r[f"geom_early_val_{k}"] = _json_cell(v)
            n_rows += 1
        cols = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        write_tsv(td / EARLY_TSV, cols, rows)
        n_tasks += 1
    return {"run_id": run_id, "tasks_updated": n_tasks, "rows_updated": n_rows}


# Stage-2 extension residues inserted after the fixed stage-1 tip (tip 10-14 aa + extension = family length bin); mirrors configs/recipes/prod_tip_stage2_* params.stage2.extension_len
STAGE2_EXTENSIONS = {
    "A_ext_peptide_25_39": [15, 17, 19, 21, 23, 25],
    "A_ext_peptide_40_50": [30, 32, 34, 36],
}


def make_stage2_recipe(parent_run: str, recipe_id: str, family: str = "A_ext_peptide_25_39", *, stage: str = "smoke", designs_per_task: int = 8, seed_base: int = 3000,
                       parent_recipe: str | None = None, out_dir: Path | None = None) -> dict:
    """Write configs/recipes/<recipe_id>.yaml for the stage-2 extension of every accepted tip of ``parent_run`` (one task per accepted tip).
    Built from the stage-2 template so that the hypothesis/measurement text and all params stay in one reviewed place."""
    import yaml

    tpl = common.load_yaml(paths.CONFIGS / "recipes" / "_smoke_tip_stage2_template.yaml")
    tips = accepted_tips(parent_run, parent_recipe)
    if not tips:
        raise GenerateError(f"no accepted stage-1 tips in {parent_run}")
    if family not in STAGE2_EXTENSIONS:
        raise GenerateError(f"stage 2 supports families {sorted(STAGE2_EXTENSIONS)}")
    r = json.loads(json.dumps(tpl))
    r.update({"recipe_id": recipe_id, "stage": stage, "family": family, "n_tasks_target": len(tips), "designs_per_task": designs_per_task})
    r["seeds"] = {"policy": "sequential", "base": seed_base}
    r["scheduling"]["active"] = True
    r["params"]["stage2"].update({"parent_run": parent_run, "parent_recipe": parent_recipe or tips[0]["task_json"]["recipe_id"],
                                  "extension_len": {"choices": STAGE2_EXTENSIONS[family]}})
    r["description"] = f"{stage.upper()} stage 2 of the staged variant for {family}: extend each accepted stage-1 tip of {parent_run} (n={len(tips)}) with BoltzGen design_insertions"
    head = "".join(f"# {ln}\n" for ln in (r["description"], "Hypothesis (a computational hypothesis, not a result): " + str(r.get("hypothesis")),
                                         "Measurement: " + str(r.get("measurement")),
                                         "Provenance: the file input of every task is a BACKBONE GENERATED IN THIS CAMPAIGN (stage 1, receptor-only conditioning), copied into the task directory "
                                         "with its sha256; parent lineage and tip sequence are recorded in optimization_steps."))
    out = (Path(out_dir) if out_dir else paths.CONFIGS / "recipes") / f"{recipe_id}.yaml"
    atomic_write_text(out, head + yaml.safe_dump(r, sort_keys=False, width=160))
    return {"recipe": _rel(out), "n_tasks": len(tips), "parent_run": parent_run}


SENSITIVITY_GRID = [   # one-factor-at-a-time around configs/geometry.yaml early_filter.* (the geometry slice's own sensitivity grid + the forward-orientation switch)
    {}, {"min_tip_depth_delta_A": -9.0}, {"min_tip_depth_delta_A": -3.0}, {"min_tip_contact_fraction_rel": 0.25}, {"min_tip_contact_fraction_rel": 0.75},
    {"min_ecd_residues": 1}, {"min_ecd_residues": 5}, {"max_exterior_atoms": 2}, {"max_exterior_atoms": 5}, {"require_forward_orientation": False},
    {"min_tip_depth_delta_A": -9.0, "min_tip_contact_fraction_rel": 0.25, "min_ecd_residues": 1, "max_exterior_atoms": 5},
]


def sensitivity(run_ids: Sequence[str], *, grid: Sequence[Mapping[str, Any]] = SENSITIVITY_GRID, out_dir: Path | None = None, root: Path | None = None,
                filter_fn: Callable | None = None) -> list[dict]:
    """Re-evaluate every saved backbone (kept and moved aside) of done tasks under one-factor-at-a-time changes of the early-filter conventions and tabulate the
    pass fraction per recipe (Wilson, per independent lineage). The conventions are screening settings pending the control benchmark: this table shows how
    much each one decides the outcome. The recorded outcomes of the tasks are not changed."""
    rroot = Path(root) if root else paths.RUNS
    why = None
    if filter_fn is None:
        filter_fn, why = get_early_filter("6X18_active")
    if filter_fn is None:
        raise GenerateError(f"no early filter: {why}")
    tasks = []
    for rid in run_ids:
        tasks.extend(t for t in collect_run(rid, root=rroot)["tasks"] if t["status"] == "done" and t.get("recipe_id"))
    by_recipe: dict[str, list[Mapping[str, Any]]] = {}
    for t in tasks:
        by_recipe.setdefault(t["recipe_id"], []).append(t)
    rows: list[dict] = []
    for rec_id, ts in sorted(by_recipe.items()):
        files: list[tuple[Path, Mapping[str, Any]]] = []
        for t in ts:
            tj = read_json(t["dir"] / TASK_JSON)
            for lr in t["early"]:
                f = find_backbone(Path(t["dir"]), tj["spec"]["stem"], int(lr["lineage_id"].rsplit("/d", 1)[1]))
                if f is not None:
                    files.append((f, tj["early_filter"]["overrides"], chains_for(tj)))
        for ov in grid:
            npass = nfail = ninc = 0
            for f, base_ov, ch in files:
                try:
                    status, reasons_, *_ = _normalise_filter_output(filter_fn(str(f), {**base_ov, **ov}, ch) if _accepts_chains(filter_fn) else filter_fn(str(f), {**base_ov, **ov}))
                    if status == "fail" and list(reasons_) == ["alignment_failed"]:
                        status = "incomplete"          # not evaluable (no receptor frame): neither pass nor negative (same rule as funnel_rows)
                except Exception:
                    status = "error"
                npass += status == "pass"
                nfail += status == "fail"
                ninc += status in ("incomplete", "error")
            n = npass + nfail
            lo, hi = wilson(npass, n)
            rows.append({"recipe_id": rec_id, "override": json.dumps(ov, sort_keys=True) if ov else "(recorded conventions)", "n_backbones": len(files), "n_pass": npass, "n_fail": nfail,
                         "n_incomplete_or_error": ninc, "pass_rate": (npass / n if n else None), "ci95_low": lo, "ci95_high": hi})
    od = Path(out_dir) if out_dir else paths.REPORTS
    write_tsv(od / "generation_sensitivity.tsv", ["recipe_id", "override", "n_backbones", "n_pass", "n_fail", "n_incomplete_or_error", "pass_rate", "ci95_low", "ci95_high"], rows)
    return rows


# ================================================================================================================ campaign integration (create + submit)


def _ensure_run(recipe: Any, run_id: str | None = None) -> Any:
    from . import campaign

    rhash = campaign.recipe_task_hash(recipe)
    runs = campaign.list_runs()
    if run_id:
        hit = next((r for r in runs if r.run_id == run_id), None)
        if hit is not None:
            if hit.recipe_id != recipe.recipe_id or hit.recipe_hash != rhash:
                raise GenerateError(f"run {run_id} belongs to another recipe snapshot (recipe or input content changed): use a new run id")
            return hit
        raise GenerateError(f"run {run_id} does not exist; omit --run-id to create one (ids are allocated by the campaign layer: <yyyymmdd>_<stage>_<nnn>)")
    hit = next((r for r in reversed(runs) if r.recipe_id == recipe.recipe_id and r.recipe_hash == rhash), None)
    return hit or campaign.create_run(recipe, rhash, time.time())


def _load_recipe(recipe: str) -> Any:
    from . import campaign

    p = Path(recipe)
    if not p.suffix:
        p = paths.CONFIGS / "recipes" / f"{recipe}.yaml"
    raw = common.load_yaml(p if p.is_absolute() else (paths.ROOT / p if (paths.ROOT / p).exists() else p))
    rec, errs, _warn = campaign.validate_recipe(raw, source=str(p))
    if rec is None:
        raise GenerateError(f"recipe {p} invalid: {errs}")
    return rec


def make_specs(recipe: str, n_tasks: int, run_id: str | None = None, *, prepare: bool = True) -> dict:
    """Create tasks (task_spec.json, run_task.sh, manifest.json via the campaign layer) with sampled spec.yaml/task.json; nothing is submitted."""
    from . import campaign

    r = _load_recipe(recipe)
    run = _ensure_run(r, run_id)
    existing = campaign.list_tasks(run)
    made = []
    for k in range(len(existing), n_tasks):
        t = campaign.create_task(r, run, k, now=time.time())
        if prepare and not (t.dir / "FAILED.json").exists():
            prepare_task(t.dir)
        made.append(t.task_id)
    return {"run_id": run.run_id, "recipe_id": r.recipe_id, "tasks_existing": sorted(existing), "tasks_created": made}


def launch(recipe: str, n_tasks: int, run_id: str | None = None, *, dry_run: bool = False, array: bool = False, array_concurrency: int | None = None) -> dict:
    """make-specs + submit every not-yet-finished task through the Slurm layer (duplicate-protected). Single mode: one job per task, job name == task id.
    ``array=True``: ONE job array for all ready tasks of the recipe (identified by job id + comment, not by name): the cluster allows ~200 sbatch calls per
    user and hour for all projects together, so large batches must use arrays."""
    from . import campaign, slurm

    info = make_specs(recipe, n_tasks, run_id)
    r = _load_recipe(recipe)
    run = _ensure_run(r, info["run_id"])
    cfg = slurm.load_config()
    submitted, skipped, throttled = [], {}, None
    ready: list[tuple[str, Any]] = []
    for tid, t in sorted(campaign.list_tasks(run).items()):
        if campaign.done_valid(t.dir, t.spec["signature"]):
            skipped[tid] = "done"
            continue
        ff = t.dir / "FAILED.json"
        if ff.exists() and read_json(ff).get("writer") == "campaign.prepare":
            skipped[tid] = f"prepare failed: {read_json(ff).get('reason', '')[:160]} (fix the recipe and create a new run; not submitted)"
            continue
        ready.append((tid, t))

    def ref(tid: str, t: Any) -> dict:
        return {"task_id": tid, "task_dir": str(t.dir), "run_id": run.run_id, "recipe_id": r.recipe_id, "stage": r.stage, "family": r.family, "backend": r.backend,
                "role": r.role, "attempt": 1}

    groups = [ready] if (array and len(ready) > 1) else [[x] for x in ready]
    for grp in groups:
        if not grp:
            continue
        res, _ov = campaign.resolve_task_resources(r, grp[0][1].dir, cfg)
        try:
            sr = slurm.submit(res, tasks=[ref(tid, t) for tid, t in grp], as_array=(len(grp) > 1) or None, array_concurrency=array_concurrency, dry_run=dry_run, cfg=cfg)
        except slurm.SubmitThrottled as e:     # resume with the same command later
            throttled = {"retry_after_s": getattr(e, "retry_after_s", None), "message": str(e)}
            break
        for tid, _t in grp:
            if tid in sr.skipped:
                skipped[tid] = sr.skipped[tid]
        got = [tid for tid, _t in grp if tid not in sr.skipped]
        if got and (sr.job_id or dry_run):
            submitted.append({"task_ids": got, "job_id": sr.job_id, "array": sr.array, "partitions": list(res.partitions)})
    return {**info, "submitted": submitted, "skipped": skipped, "throttled": throttled, "dry_run": dry_run}


# ================================================================================================================ CLI


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def cmd_prepare_task(a: argparse.Namespace) -> int:
    try:
        t = prepare_task(a.task_dir)
    except GenerateError as e:
        print(f"[generate] input error: {e}", file=sys.stderr)
        return EXIT_INPUT
    print(f"[generate] prepared {t['task_id']}: length={t['length']} tip={t['tip']} anchor={t['anchor']} n_binding={len(t['hotspots']['binding_label_ids'])} spec={t['spec']['path']}")
    return EXIT_OK


def cmd_run_task(a: argparse.Namespace) -> int:
    tr = TaskRun(a.task_dir, standalone=a.standalone, phase=a.phase, skip_check=a.skip_check)

    def _term(signum, frame):  # the Slurm wrapper classifies; state files are atomic, so a stop is always resumable
        print(f"[generate] signal {signum}: stopping (resumable)", file=sys.stderr)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _term)
    return tr.run()


def cmd_make_specs(a: argparse.Namespace) -> int:
    try:
        _print(make_specs(a.recipe, a.n_tasks, a.run_id))
    except GenerateError as e:
        print(f"[generate] {e}", file=sys.stderr)
        return EXIT_INPUT
    return EXIT_OK


def cmd_launch(a: argparse.Namespace) -> int:
    try:
        _print(launch(a.recipe, a.n_tasks, a.run_id, dry_run=a.dry_run, array=a.array, array_concurrency=a.array_concurrency))
    except GenerateError as e:
        print(f"[generate] {e}", file=sys.stderr)
        return EXIT_INPUT
    return EXIT_OK


def cmd_backfill(a: argparse.Namespace) -> int:
    for rid in a.run_id:
        _print(backfill_diagnostics(rid))
    return EXIT_OK


def cmd_stage2_recipe(a: argparse.Namespace) -> int:
    try:
        _print(make_stage2_recipe(a.parent_run, a.recipe_id, a.family, stage=a.stage, designs_per_task=a.designs_per_task, seed_base=a.seed_base,
                                  parent_recipe=a.parent_recipe))
    except GenerateError as e:
        print(f"[generate] {e}", file=sys.stderr)
        return EXIT_INPUT
    return EXIT_OK


def reevaluate_errors(run_id: str, *, root: Path | None = None, filter_fn: Callable | None = None, diagnostics_fn: Callable | None | str = "auto") -> dict:
    """Re-run the early filter (with explicit chain ids) on backbones of DONE tasks whose recorded outcome is ``error`` (the geometry module could not identify the
    receptor chain of a small local crop). Rows of early_filter.tsv / lineages.tsv are updated in place; the original error text is kept in ``geom_early_prev_error``.
    Backbones that now pass in a task that refolds survivors are reported (they would need the continuation step)."""
    rroot = Path(root) if root else paths.RUNS
    if filter_fn is None:
        filter_fn, why = get_early_filter("6X18_active")
        if filter_fn is None:
            raise GenerateError(f"no early filter: {why}")
    n_fix = n_new_pass = 0
    needs_continuation: list[str] = []
    for td in sorted(p for p in (rroot / run_id / "tasks").iterdir() if p.is_dir()):
        if _task_status(td)[0] != "done" or not (td / EARLY_TSV).exists() or not (td / TASK_JSON).exists():
            continue
        rows = read_tsv(td / EARLY_TSV)
        if not any(r.get("geom_early_status") == "error" for r in rows):
            continue
        tj = read_json(td / TASK_JSON)
        chains = chains_for(tj)
        diag = (lambda pth, chains=None: terminal_polarity(pth, tj["receptor"]["model_id"], chains)) if diagnostics_fn == "auto" else diagnostics_fn
        for r in rows:
            if r.get("geom_early_status") != "error":
                continue
            idx = int(r["lineage_id"].rsplit("/d", 1)[1])
            cif = find_backbone(td, tj["spec"]["stem"], idx)
            if cif is None:
                continue
            try:
                raw = filter_fn(str(cif), tj["early_filter"]["overrides"], chains) if _accepts_chains(filter_fn) else filter_fn(str(cif), tj["early_filter"]["overrides"])
                status, reasons, values, crit, _thr, err = _normalise_filter_output(raw)
                if diag is not None and status != "error":
                    try:
                        values = {**values, **dict(diag(str(cif), chains) if _accepts_chains(diag) else diag(str(cif)))}
                    except Exception as e:
                        values = {**values, "diag_error": f"{type(e).__name__}: {e}"[:120]}
            except Exception as e:
                status, reasons, values, crit, err = "error", [], {}, {}, f"{type(e).__name__}: {e}"[:300]
            r["geom_early_prev_error"] = r.get("geom_early_error")
            r["geom_early_status"] = status
            r["geom_early_pass"] = _json_cell({"pass": True, "fail": False}.get(status))
            r["geom_early_reasons"] = _json_cell(reasons if status != "error" else None)
            r["geom_early_criteria"] = _json_cell(crit or None)
            r["geom_early_error"] = err or ""
            for k, v in values.items():
                r[f"geom_early_val_{k}"] = _json_cell(v)
            n_fix += status != "error"
            if status == "pass":
                n_new_pass += 1
                if tj.get("refold_survivors"):
                    needs_continuation.append(r["lineage_id"])
        cols = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        write_tsv(td / EARLY_TSV, cols, rows)
        lrows = [{"lineage_id": r["lineage_id"], "family": tj["family"], "design_index": int(r["lineage_id"].rsplit("/d", 1)[1]), "geom_early_pass": r["geom_early_pass"],
                  "geom_early_reasons": r["geom_early_reasons"] if r["geom_early_status"] in ("pass", "fail") else ""} for r in rows]
        write_tsv(td / LINEAGES_TSV, ["lineage_id", "family", "design_index", "geom_early_pass", "geom_early_reasons"], lrows)
    return {"run_id": run_id, "rows_reevaluated_ok": n_fix, "new_passes": n_new_pass, "passes_needing_continuation": needs_continuation}


def rebuild_records(run_id: str, root: Path | None = None) -> dict:
    """Re-derive candidates.tsv / boltzgen_metrics.tsv / result files of DONE tasks from their state files and BoltzGen outputs (no GPU, no BoltzGen call)."""
    rroot = Path(root) if root else paths.RUNS
    n = 0
    for td in sorted(p for p in (rroot / run_id / "tasks").iterdir() if p.is_dir()):
        if _task_status(td)[0] == "done" and (td / STATE_FILE).exists() and (td / TASK_JSON).exists():
            st = State(td)
            if all(st.done(x) for x in ("design", "filter")):
                rc = TaskRun(td, skip_check=True, diagnostics_fn=None, filter_fn=None).run()
                n += int(rc == 0)
    return {"run_id": run_id, "tasks_rebuilt": n}


def cmd_compact(a: argparse.Namespace) -> int:
    for rid in a.run_id:
        _print(compact_run(rid))
    return EXIT_OK


def cmd_rejected(a: argparse.Namespace) -> int:
    try:
        for f in extract_rejected(Path(a.task_dir), a.lineage_id or a.name, Path(a.out) if a.out else None):
            print(f)
    except GenerateError as e:
        print(f"[generate] {e}", file=sys.stderr)
        return EXIT_INPUT
    return EXIT_OK


def cmd_reeval(a: argparse.Namespace) -> int:
    for rid in a.run_id:
        _print(reevaluate_errors(rid))
    return EXIT_OK


def cmd_rebuild(a: argparse.Namespace) -> int:
    for rid in a.run_id:
        _print(rebuild_records(rid))
    return EXIT_OK


def cmd_sensitivity(a: argparse.Namespace) -> int:
    try:
        rows = sensitivity(a.run_id)
    except GenerateError as e:
        print(f"[generate] {e}", file=sys.stderr)
        return EXIT_INPUT
    print(f"[generate] wrote reports/generation_sensitivity.tsv ({len(rows)} rows)")
    return EXIT_OK


def cmd_collect(a: argparse.Namespace) -> int:
    _print(collect(a.run_id or None, merge_ledger=a.ledger))
    return EXIT_OK


def _add_subcommands(sub: Any) -> None:
    p = sub.add_parser("prepare-task", help="sample settings with the task seed and write spec/<stem>.yaml + task.json (recipe prepare_command)")
    p.add_argument("--task-dir", required=True)
    p.set_defaults(gfunc=cmd_prepare_task)
    p = sub.add_parser("run-task", help="GPU task body: check, design, early filter, survivors-only inverse folding/refolding, records")
    p.add_argument("--task-dir", required=True)
    p.add_argument("--phase", choices=["full", "design"], default="full")
    p.add_argument("--standalone", action="store_true", help="write DONE/FAILED.json itself (outside the Slurm wrapper)")
    p.add_argument("--skip-check", action="store_true")
    p.set_defaults(gfunc=cmd_run_task)
    p = sub.add_parser("make-specs", help="create tasks + specs of a recipe (no submission)")
    p.add_argument("--recipe", required=True, help="recipe id or path")
    p.add_argument("--run-id")
    p.add_argument("--n-tasks", type=int, required=True)
    p.set_defaults(gfunc=cmd_make_specs)
    p = sub.add_parser("launch", help="make-specs + submit unfinished tasks through slurm.submit (duplicate-protected)")
    p.add_argument("--recipe", required=True)
    p.add_argument("--run-id")
    p.add_argument("--n-tasks", type=int, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--array", action="store_true", help="submit all ready tasks as ONE job array (needed for large batches: sbatch rate limit)")
    p.add_argument("--array-concurrency", type=int, help="the %%N of --array (scheduler fair-share only, not a GPU cap)")
    p.set_defaults(gfunc=cmd_launch)
    p = sub.add_parser("backfill-diagnostics", help="add terminal-polarity diagnostics to early_filter.tsv of tasks that predate them")
    p.add_argument("--run-id", nargs="+", required=True)
    p.set_defaults(gfunc=cmd_backfill)
    p = sub.add_parser("stage2-recipe", help="write the stage-2 recipe (one task per accepted stage-1 tip) from the template")
    p.add_argument("--parent-run", required=True)
    p.add_argument("--recipe-id", required=True)
    p.add_argument("--family", default="A_ext_peptide_25_39")
    p.add_argument("--stage", default="smoke")
    p.add_argument("--parent-recipe")
    p.add_argument("--designs-per-task", type=int, default=8)
    p.add_argument("--seed-base", type=int, default=3000)
    p.set_defaults(gfunc=cmd_stage2_recipe)
    p = sub.add_parser("compact", help="compact DONE tasks of runs (rejected backbones -> one tar.gz + index, drop regenerable BoltzGen scratch)")
    p.add_argument("--run-id", nargs="+", required=True)
    p.set_defaults(gfunc=cmd_compact)
    p = sub.add_parser("rejected-backbone", help="audit retrieval of a backbone moved aside by the early filter (from rejected_backbones.tar.gz)")
    p.add_argument("--task-dir", required=True)
    p.add_argument("--lineage-id")
    p.add_argument("--name", help="design file name/stem or index")
    p.add_argument("--out")
    p.set_defaults(gfunc=cmd_rejected)
    p = sub.add_parser("reevaluate-errors", help="re-run the early filter with explicit chain ids on backbones recorded as `error` (small local crops)")
    p.add_argument("--run-id", nargs="+", required=True)
    p.set_defaults(gfunc=cmd_reeval)
    p = sub.add_parser("rebuild-records", help="re-derive candidate/metric tables of DONE tasks from state + BoltzGen outputs (CPU)")
    p.add_argument("--run-id", nargs="+", required=True)
    p.set_defaults(gfunc=cmd_rebuild)
    p = sub.add_parser("sensitivity", help="re-evaluate saved backbones under one-factor-at-a-time early-filter conventions (CPU; reports/generation_sensitivity.tsv)")
    p.add_argument("--run-id", nargs="+", required=True)
    p.set_defaults(gfunc=cmd_sensitivity)
    p = sub.add_parser("collect", help="rebuild reports/generation_funnel.tsv (+reasons, values); --ledger also runs the ledger merge")
    p.add_argument("--run-id", nargs="*")
    p.add_argument("--ledger", action="store_true")
    p.set_defaults(gfunc=cmd_collect)


def register(subparsers: Any) -> None:
    sp = subparsers.add_parser("generate", help="BoltzGen receptor-conditioned generation with an early geometric filter (src/glp1r_design/generate.py)")
    sub = sp.add_subparsers(dest="generate_cmd", metavar="<subcommand>")
    _add_subcommands(sub)
    sp.set_defaults(func=lambda args: (sp.print_help() or EXIT_ERROR) if not getattr(args, "generate_cmd", None) else args.gfunc(args))


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m glp1r_design.generate <subcommand>` (used by task commands so they do not depend on the `glp1r` entry point)."""
    p = argparse.ArgumentParser(prog="python -m glp1r_design.generate")
    sub = p.add_subparsers(dest="generate_cmd", metavar="<subcommand>")
    _add_subcommands(sub)
    args = p.parse_args(argv)
    if not getattr(args, "generate_cmd", None):
        p.print_help()
        return EXIT_ERROR
    return int(args.gfunc(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

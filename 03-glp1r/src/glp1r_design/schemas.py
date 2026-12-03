"""Column dictionaries, vocabularies, identifier helpers and project layout for the candidate ledger.

This module is the single place that states what every ledger column *means* (name, dtype, unit, definition,
missingness semantics). ``write_schema`` serialises the dictionaries to ``ledger/schema.json``.

Conventions (docs/data_contracts.md is binding; this extends it):
* ``cand_id`` identifies a *sequence*; one wide row per ``cand_id`` in ``ledger/candidates.parquet``.
* Stratified measurements (receptor state x construct x terminal scenario x template mode x predictor) are NOT flattened
  into the wide table: they live in ``ledger/predictions.parquet`` (one row per prediction) and ``ledger/strata.parquet``
  (replicate aggregates within a stratum). The wide table carries counts, availability flags and a *principal-stratum
  summary* produced by ``glp1r rank`` (columns ``rank_*``, ``rev_*``, ``geom_principal_*``, ``pred_principal_*``).
* Missing values are explicit nulls (empty string in TSV, JSON null, NaN/NA in parquet). Never 0/False for "not measured".
* No column in this package may hold an experimental measurement (Kd, EC50, Emax, efficacy, activity).
* ``json`` dtype columns hold JSON text (lists/dicts) so tables stay flat and parquet-friendly.

Task record contract (what per-task collectors read; written by generation / prediction / evaluation adapters):
    runs/<run_id>/run_config.yaml                 optional; {stage: controls|smoke|pilot|prod|final}
    runs/<run_id>/tasks/<task_id>/manifest.json   common.write_manifest (inputs with sha256 -> stale detection)
    runs/<run_id>/tasks/<task_id>/DONE.json       or FAILED.json
    runs/<run_id>/tasks/<task_id>/candidates.tsv|jsonl    one row per generated design (DESIGN_COLUMNS)
    runs/<run_id>/tasks/<task_id>/lineages.tsv|jsonl      optional, one row per backbone/trajectory (LINEAGE_COLUMNS)
    runs/<run_id>/tasks/<task_id>/predictions.tsv|jsonl   optional, one row per prediction (PREDICTION_COLUMNS)
    runs/<run_id>/tasks/<task_id>/geometry*.tsv           optional, per-prediction geom_ columns keyed by prediction_id
Evidence tables outside task directories (novelty, clusters, review annotations) are discovered through the
``ledger.sources`` block of ``configs/ranking.yaml``.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import common, paths

SCHEMA_VERSION = "1.0.0"

# --------------------------------------------------------------------------------------------- layout


@dataclass(frozen=True)
class Layout:
    """Project directory layout rooted anywhere (tests use a temporary root; production uses ``paths.ROOT``)."""

    root: Path

    @classmethod
    def default(cls) -> "Layout":
        return cls(paths.ROOT)

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).resolve())

    configs = property(lambda s: s.root / "configs")
    runs = property(lambda s: s.root / "runs")
    ledger = property(lambda s: s.root / "ledger")
    reports = property(lambda s: s.root / "reports")
    submission = property(lambda s: s.root / "submission")
    data = property(lambda s: s.root / "data")
    processed = property(lambda s: s.root / "data" / "processed")
    references = property(lambda s: s.root / "references")
    controls_json = property(lambda s: s.root / "data" / "processed" / "controls" / "controls.json")
    registry_json = property(lambda s: s.root / "data" / "processed" / "structures" / "registry.json")
    format_decisions = property(lambda s: s.root / "configs" / "format_decisions")
    ranking_yaml = property(lambda s: s.root / "configs" / "ranking.yaml")
    campaign_yaml = property(lambda s: s.root / "configs" / "campaign.yaml")
    geometry_yaml = property(lambda s: s.root / "configs" / "geometry.yaml")

    def rel(self, p: str | Path | None) -> str | None:
        """Path relative to the project root (posix). Paths outside the root are returned unchanged but flagged by callers."""
        if p is None:
            return None
        pp = Path(p)
        try:
            return pp.resolve().relative_to(self.root).as_posix() if pp.is_absolute() else pp.as_posix()
        except ValueError:
            return str(pp)

    def abs(self, p: str | Path) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else self.root / pp


def load_ranking_yaml(layout: Layout) -> dict[str, Any]:
    f = layout.ranking_yaml
    if not f.exists():
        raise FileNotFoundError(f"ranking configuration missing: {f}")
    cfg = common.load_yaml(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{f} must contain a YAML mapping")
    return cfg


def load_campaign_yaml(layout: Layout) -> dict[str, Any]:
    f = layout.campaign_yaml
    if not f.exists():
        raise FileNotFoundError(f"campaign configuration missing: {f}")
    cfg = common.load_yaml(f)
    if not isinstance(cfg, dict) or "campaign" not in cfg:
        raise ValueError(f"{f} must contain a `campaign:` mapping")
    return cfg


# --------------------------------------------------------------------------------------------- vocabularies

VOCAB: dict[str, tuple[str, ...]] = {
    "receptor_state": ("active", "inactive", "unknown"),
    "terminal_scenario": ("mature", "met_extended"),            # plus tag_<name>
    "template_mode": ("receptor_template_only", "design_initial_guess", "none"),
    "terminus_compatibility": ("confirmed", "plausible", "unresolved", "incompatible"),
    "origin_compliance": ("pass_documented_de_novo", "review_required", "hard_fail"),
    "search_status": ("complete_no_significant_match", "complete_informational_matches", "complete_review", "complete_hard_match", "incomplete"),
    "eligibility_review": ("rejected", "review_required", "computational_review_cleared"),
    "run_stage": ("controls", "smoke", "pilot", "prod", "final"),
    "family_code": ("PEP1", "PEP2", "CMP", "EXP"),
    "contact_class": ("dual", "ecd_only", "tmd_only", "none", "ambiguous"),
    "severity": ("info", "low", "medium", "high"),
    "prediction_status": ("ok", "failed"),
    "rank_mode": ("calibrated", "mechanism_hypothesis"),
    "evidence_tier": ("independent", "assisted_only", "none"),
    "export_class": ("ranked", "reserve", "review_bundle"),
    "task_status": ("done", "failed", "incomplete", "stale_inputs", "no_manifest", "invalid_record"),
    "rank_status": ("rejected_gate1", "rejected_gate2", "insufficient_evidence", "failed_gate3", "gated_in",
                    "selected", "reserve", "not_selected_diversity", "not_selected_cap"),
    "independent_template_modes": ("receptor_template_only", "none"),
    "assisted_template_modes": ("design_initial_guess",),
    # candidate-level terminal-scenario robustness (descriptive geometry statement on predicted poses; docs/format_gate_spec.md section 1)
    "terminal_robustness": ("robust", "partial", "fragile", "not_evaluated"),
    "terminal_scenario_state": ("holds", "fails", "insufficient", "not_evaluated"),
    # visible format flag: FORMAT_UNRESOLVED (blocking) or its user-accepted, always-visible non-blocking counterpart
    "format_flag": ("FORMAT_UNRESOLVED", "FORMAT_UNRESOLVED_ACCEPTED_BY_USER"),
    "second_predictor_policy": ("report_only", "require_if_evaluated"),
    # evidence depth of a candidate (docs/evidence_depth_selection_spec.md; module evidence_depth.py holds the same tuples), the minimum depth of the final pool, the pool label
    "evidence_depth": ("minimal", "partial", "complete"),
    "require_evidence_depth": ("any", "partial", "complete"),
    "pool_label": ("final_pool", "final_reserve", "provisional_complete", "exploratory: evidence incomplete"),
    # readiness status: never a bare 'ready'; the *_exploratory_format variants are used only when a ranked candidate relies on the
    # user's exploratory-format acceptance
    "readiness_status": ("no_candidates", "no_cleared_candidates", "partial_shortfall", "complete_pending_human_review",
                         "partial_shortfall_exploratory_format", "complete_pending_human_review_exploratory_format"),
}

FAMILY_CODES: dict[str, str] = {
    "A_ext_peptide_25_39": "PEP1",
    "A_ext_peptide_40_50": "PEP2",
    "B_compact_50_90": "CMP",
}
ALLOWED_RUN_STAGES_DEFAULT = ("prod", "final")
NEVER_EXPORTABLE_STAGES = ("controls",)

PREFIXES = ("id_", "gen_", "seq_", "pred_", "geom_", "dev_", "fmt_", "nov_", "clu_", "rank_", "rev_", "res_")
DTYPES = ("str", "int", "float", "bool", "json")

RUN_ID_RE = re.compile(r"^(?P<date>\d{8})_(?P<stage>controls|smoke|pilot|prod|final)_(?P<n>\d{3})$")
TASK_ID_RE = re.compile(r"^(?P<recipe>.+)_s(?P<seed>\d+)_(?P<k>\d+)$")
LINEAGE_ID_RE = re.compile(r"^(?P<run>[^/]+)/(?P<task>[^/]+)/d(?P<idx>\d+)$")
CAND_ID_RE = re.compile(r"^G1R-(?P<fam>PEP1|PEP2|CMP|EXP)-(?P<hash>[0-9a-f]{12})$")
MODEL_ID_RE = re.compile(r"^(?P<pdb>[0-9A-Za-z]{4})_(?P<state>active|inactive|unknown)(?:_(?P<variant>.+))?$")

STRATUM_KEYS = ("receptor_state", "receptor_construct", "terminal_scenario", "template_mode")
STRATUM_KEYS_WITH_PREDICTOR = STRATUM_KEYS + ("predictor",)


def family_code(family: str, extra: Mapping[str, str] | None = None) -> str:
    """``A_ext_peptide_25_39`` -> ``PEP1`` etc.; any ``X_<name>`` exploratory family -> ``EXP``; unknown -> ValueError."""
    if not isinstance(family, str) or not family.strip():
        raise ValueError("family is empty")
    fam = family.strip()
    if fam in FAMILY_CODES:
        return FAMILY_CODES[fam]
    if extra and fam in extra:
        code = extra[fam]
        if code not in VOCAB["family_code"]:
            raise ValueError(f"configured family code {code!r} for {fam!r} is not one of {VOCAB['family_code']}")
        return code
    if re.fullmatch(r"X_[A-Za-z0-9][A-Za-z0-9_]*", fam):
        return "EXP"
    raise ValueError(f"unknown family {family!r}; expected one of {sorted(FAMILY_CODES)} or X_<short_name>")


def make_cand_id(sequence: str, family: str, extra_families: Mapping[str, str] | None = None) -> str:
    return f"G1R-{family_code(family, extra_families)}-{common.seq_hash(sequence)}"


def cand_hash12(cand_id: str) -> str:
    m = CAND_ID_RE.match(cand_id)
    if not m:
        raise ValueError(f"not a candidate id: {cand_id!r}")
    return m.group("hash")


def make_lineage_id(run_id: str, task_id: str, design_index: int) -> str:
    return f"{run_id}/{task_id}/d{int(design_index)}"


def parse_run_id(run_id: str) -> dict[str, str] | None:
    m = RUN_ID_RE.match(run_id)
    return m.groupdict() if m else None


def parse_task_id(task_id: str) -> dict[str, str] | None:
    m = TASK_ID_RE.match(task_id)
    return m.groupdict() if m else None


def model_state(model_id: str) -> str | None:
    """Receptor state encoded in a ``model_id`` (``6X18_active`` -> ``active``); None if it does not follow the contract."""
    m = MODEL_ID_RE.match(model_id or "")
    return m.group("state") if m else None


def valid_terminal_scenario(s: str) -> bool:
    return s in VOCAB["terminal_scenario"] or bool(re.fullmatch(r"tag_[A-Za-z0-9][A-Za-z0-9_]*", s or ""))


def make_prediction_id(cand_id: str, predictor: str, model_id: str, terminal_scenario: str, template_mode: str,
                       seed: int | str) -> str:
    return f"{cand_id}__{predictor}__{model_id}__{terminal_scenario}__{template_mode}__s{seed}"


def normalise_track(value: Any) -> int | None:
    """Participant track from campaign.yaml: unknown/None -> None; 1/2/3, '1', 'track_2', 'Track 3' -> int."""
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in ("", "unknown", "none", "null", "unverified"):
        return None
    m = re.fullmatch(r"(?:track[ _-]?)?([123])", s)
    if not m:
        raise ValueError(f"unrecognised participant_track {value!r} (use unknown, 1, 2 or 3)")
    return int(m.group(1))


def submission_cap(campaign_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Number of designs allowed in ``candidates_ranked.csv`` from configs/campaign.yaml.

    unknown track -> min(target, 20) (valid under every track); Track 1 -> configured target within the allowed range
    (default 20-40; out-of-range is an error, never silently clamped); Tracks 2/3 -> min(target, 20).
    ``min_required`` is 20 for Track 1 (the page requires 20-40 designs) and None otherwise.
    """
    c = campaign_cfg["campaign"] if "campaign" in campaign_cfg else campaign_cfg
    track = normalise_track(c.get("participant_track"))
    target = int(c.get("target_final_candidates", 20))
    lo, hi = (int(x) for x in c.get("final_candidates_allowed_range", [20, 40]))
    note = ""
    if track is None:
        cap = min(target, 20)
        note = "participant track unknown: capped at 20 (valid under every track)"
        min_required = None
    elif track == 1:
        if not (lo <= target <= hi):
            raise ValueError(f"Track 1 target_final_candidates={target} is outside the allowed range [{lo}, {hi}]")
        cap, min_required = target, lo
        note = "Track 1 confirmed in configuration"
    else:
        cap, min_required = min(target, 20), None
        note = f"Track {track}: at most 20 designs"
    if cap < 1:
        raise ValueError("submission cap must be >= 1")
    return {"track": track, "target": target, "cap": cap, "min_required": min_required, "allowed_range": [lo, hi],
            "note": note}


# --------------------------------------------------------------------------------------------- columns

MISS_NEVER = "never missing: derived deterministically by the merge"
MISS_STAGE = "null until the producing stage has run, failed, or is not applicable; never imputed as 0/False"
MISS_METRIC = ("null when the predictor/metric module did not return the value, the run failed, or the quantity is not "
               "computable for this structure; never 0")


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str
    definition: str
    unit: str | None = None
    missingness: str = MISS_STAGE
    required: bool = False
    chain_assignment: str | None = None
    source: str = ""
    pattern: bool = False        # True: ``name`` is a template (e.g. rank_comp_<axis>__<component>) not a literal column

    def __post_init__(self) -> None:
        if self.dtype not in DTYPES:
            raise ValueError(f"column {self.name}: dtype {self.dtype!r} not in {DTYPES}")

    @property
    def prefix(self) -> str:
        for p in PREFIXES:
            if self.name.startswith(p):
                return p
        return ""

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prefix"] = self.prefix
        return d


def _c(name: str, dtype: str, definition: str, unit: str | None = None, missing: str = MISS_STAGE, *, required: bool = False,
       chain: str | None = None, source: str = "", pattern: bool = False) -> Column:
    return Column(name, dtype, definition, unit, missing, required, chain, source, pattern)


CH_PRED = ("designed chain = `designed_chain_id`, receptor chain = `receptor_chain_id` of the same prediction row "
           "(author chain ids as written in the structure file)")

# ---- design records (one per generated sequence; per-task input contract)
DESIGN_COLUMNS: tuple[Column, ...] = (
    _c("sequence", "str", "Designed amino-acid sequence, one-letter canonical codes, designed chain only (no tags/Met unless it is "
       "part of the design).", missing="required", required=True, source="generation adapter"),
    _c("family", "str", "Design family label (data_contracts: A_ext_peptide_25_39, A_ext_peptide_40_50, B_compact_50_90 or X_<name>).",
       missing="required", required=True, source="generation adapter"),
    _c("design_index", "int", "Index of the backbone/trajectory inside the task; lineage_id = <run_id>/<task_id>/d<design_index>. "
       "Sequence variants of one backbone share it.", unit="index", missing="required", required=True, source="generation adapter"),
    _c("lineage_id", "str", "Optional explicit lineage id; must equal <run_id>/<task_id>/d<design_index> when given.",
       missing="derived from run/task/design_index when absent", source="generation adapter"),
    _c("parent_cand_id", "str", "Parent cand_id for within-campaign optimisation of a chain generated from scratch; null otherwise.",
       missing="null = no parent (generated from scratch)", source="generation adapter"),
    _c("optimization_steps", "json", "JSON list describing every optimisation step applied to the parent (tool, settings, positions).",
       missing="null = none", source="generation adapter"),
    _c("structure_path", "str", "Design-step structure file (path relative to the project root).", missing=MISS_STAGE,
       source="generation adapter"),
    _c("structure_chain", "str", "Chain id (author id) of the designed chain in `structure_path`.", missing=MISS_STAGE,
       source="generation adapter"),
    _c("is_fixture", "bool", "True for synthetic software fixtures; such rows are refused by the export outside test mode.",
       missing="null treated as False only for rows from tasks that declare no fixture flag", source="generation adapter"),
    _c("is_control", "bool", "True for known reference molecules (controls); controls can never be exported.",
       missing="null treated as False; controls are additionally detected by registry/sequence match", source="generation adapter"),
    _c("gen_known_ligand_input", "bool", "Declared by the generator: True if any known ligand/binder sequence or coordinates entered the "
       "generation inputs (prohibited for submission candidates).", missing="null = not declared (origin stays review_required)",
       source="generation adapter"),
)

GEN_COLUMNS: tuple[Column, ...] = (
    _c("gen_backend", "str", "Generation backend name (e.g. boltzgen).", source="generation adapter"),
    _c("gen_backend_version", "str", "Backend version/commit.", source="generation adapter"),
    _c("gen_checkpoint", "str", "Checkpoint identifier/hash used for generation.", source="generation adapter"),
    _c("gen_seed", "int", "Generation seed (task seed).", unit="seed", source="generation adapter / task_id"),
    _c("gen_recipe_id", "str", "Recipe id (configs/recipes) = task_id prefix before `_s<seed>_<k>`.", source="task_id"),
    _c("gen_model_id", "str", "Receptor model_id (registry) used as generation input (the name the novelty provenance check expects).",
       source="generation adapter"),
    _c("gen_hotspots", "json", "Hotspot/binding-type specification passed to the backend (UniProt positions and label ids).",
       source="generation adapter"),
    _c("gen_crop", "str", "Receptor crop identifier or description used for generation.", source="generation adapter"),
    _c("gen_settings", "json", "Full generation settings as JSON.", source="generation adapter"),
    _c("gen_target_length", "int", "Requested binder length.", unit="residues", source="generation adapter"),
    _c("gen_origin_statement", "str", "Generator's statement of de novo origin (free text, descriptive).", source="generation adapter"),
)

ID_COLUMNS: tuple[Column, ...] = (
    _c("cand_id", "str", "Candidate id G1R-<family_code>-<seq_hash12>; identity of a sequence (duplicates share it).", missing=MISS_NEVER,
       required=True, source="merge"),
    _c("sequence", "str", "Candidate sequence exactly as generated (one-letter code).", missing=MISS_NEVER, required=True, source="merge"),
    _c("id_family", "str", "Family label of the primary design record (first record in run/task/design order).", missing=MISS_NEVER,
       source="merge"),
    _c("id_family_code", "str", "PEP1 / PEP2 / CMP / EXP.", missing=MISS_NEVER, source="merge"),
    _c("id_families_all", "json", "All distinct family labels among duplicate records of this sequence.", missing=MISS_NEVER, source="merge"),
    _c("id_primary_lineage_id", "str", "First lineage_id (deterministic order).", missing=MISS_NEVER, source="merge"),
    _c("id_lineage_ids", "json", "Every lineage_id that produced this sequence (duplicates retain all).", missing=MISS_NEVER, source="merge"),
    _c("id_n_lineages", "int", "Number of distinct lineage_ids.", unit="count", missing=MISS_NEVER, source="merge"),
    _c("id_n_design_records", "int", "Number of design records (rows) carrying this sequence.", unit="count", missing=MISS_NEVER, source="merge"),
    _c("id_run_ids", "json", "Distinct run_ids.", missing=MISS_NEVER, source="merge"),
    _c("id_run_stages", "json", "Distinct run stages (controls/smoke/pilot/prod/final) of the source runs; null entries mean unknown stage.",
       missing=MISS_NEVER, source="merge"),
    _c("id_task_ids", "json", "Distinct task_ids.", missing=MISS_NEVER, source="merge"),
    _c("id_parent_cand_id", "str", "Parent cand_id (within-campaign optimisation) or null.", missing="null = generated from scratch",
       source="design record"),
    _c("id_optimization_steps", "json", "Optimisation steps from the primary record.", missing="null = none", source="design record"),
    _c("id_is_fixture", "bool", "Any source record flagged is_fixture.", missing=MISS_NEVER, source="merge"),
    _c("id_is_control", "bool", "Any source record flagged is_control, from a `controls` run, or matched to a control by registry/sequence.",
       missing=MISS_NEVER, source="merge"),
    _c("id_control_match", "str", "Which control matched (id or 'sequence') when id_is_control came from the guard; null otherwise.",
       missing="null = no guard match", source="merge"),
    _c("id_structure_design_path", "str", "Design-step structure path (relative) of the primary record.", missing=MISS_STAGE, source="design record"),
    _c("id_first_finished_utc", "str", "Earliest DONE.json finished_utc among source tasks (ISO 8601 UTC).", missing=MISS_STAGE, source="DONE.json"),
)

SEQ_COLUMNS: tuple[Column, ...] = (
    _c("seq_length", "int", "Sequence length.", unit="residues", missing=MISS_NEVER, source="merge"),
    _c("seq_valid", "bool", "common.validate_sequence(...) returned no problems (canonical alphabet, 10-250 residues, no whitespace).",
       missing=MISS_NEVER, source="merge"),
    _c("seq_problems", "json", "List of validation problems (empty list when valid).", missing=MISS_NEVER, source="merge"),
    _c("seq_hash12", "str", "Short sha256 of the upper-cased sequence (identity key shared by duplicates).", missing=MISS_NEVER, source="merge"),
)

PRED_COLUMNS: tuple[Column, ...] = (
    _c("pred_n_predictions", "int", "Prediction rows (any status) for this candidate.", unit="count", missing=MISS_NEVER, source="merge"),
    _c("pred_n_ok", "int", "Predictions with status ok.", unit="count", missing=MISS_NEVER, source="merge"),
    _c("pred_n_failed", "int", "Predictions with status failed: execution failures, NOT evidence of non-binding.", unit="count",
       missing=MISS_NEVER, source="merge"),
    _c("pred_predictors", "json", "Distinct predictor names with at least one ok prediction.", missing=MISS_NEVER, source="merge"),
    _c("pred_states_available", "json", "Receptor states with at least one ok prediction.", missing=MISS_NEVER, source="merge"),
    _c("pred_has_independent", "bool", "At least one ok prediction with an independent template mode (receptor_template_only or none).",
       missing=MISS_NEVER, source="merge"),
    _c("pred_n_predictors_principal", "int", "Distinct predictor families with ok predictions in the principal state/scenario "
       "(2 or more = a second predictor family was run).", unit="count", missing="null until `glp1r rank` has run", source="rank"),
)

GEOM_CAND_COLUMNS: tuple[Column, ...] = (
    _c("geom_early_pass", "bool", "Early (design-step, backbone-level) geometric filter result for the primary lineage: True = passed.",
       missing="null = filter not applied/evaluated", source="evaluate early-filter"),
    _c("geom_early_reasons", "json", "JSON list of named filter reasons that failed (empty when passed).",
       missing="null = filter not applied/evaluated", source="evaluate early-filter"),
    _c("geom_mechanism_record_path", "str", "Path (relative) of the per-candidate mechanism-record JSON written by the evaluation module.",
       missing=MISS_STAGE, source="evaluate geometry"),
)

DEV_CANDIDATE_COLUMNS: tuple[Column, ...] = (
    _c("dev_scan_version", "str", "Version of the sequence-liability scan.", missing=MISS_NEVER, source="developability"),
    _c("dev_params_hash", "str", "Hash of the scan parameter set (conventions) used.", missing=MISS_STAGE, source="developability"),
    _c("dev_scan_error", "str", "Reason the sequence could not be scanned (e.g. non-canonical residue); null when scanned.",
       missing="null = scan succeeded", source="developability"),
    _c("dev_flags_used", "json", "JSON object {flag_name: sorted 1-based positions} of the per-residue flag sets supplied to the scan "
       "(receptor_contact/exposed/paired_cys); {} = none supplied.", missing=MISS_STAGE,
       source="developability"),
    _c("dev_n_liabilities", "int", "All listed liability items (including informational and exempt ones).", unit="count", source="developability"),
    _c("dev_n_high", "int", "Non-exempt items of severity high.", unit="count", source="developability"),
    _c("dev_n_medium", "int", "Non-exempt items of severity medium.", unit="count", source="developability"),
    _c("dev_n_low", "int", "Non-exempt items of severity low.", unit="count", source="developability"),
    _c("dev_n_info", "int", "Informational items (not penalised).", unit="count", source="developability"),
    _c("dev_n_exempt", "int", "Items exempted by per-residue flags (receptor-contact hydrophobics); listed but not penalised.", unit="count",
       source="developability"),
    _c("dev_penalty_load", "float", "Sum of severity weights of non-exempt items (conventional weights; ordinal proxy, not a yield predictor).",
       unit="dimensionless", source="developability"),
    _c("dev_n_cys", "int", "Number of Cys.", unit="count", source="developability"),
    _c("dev_unpaired_cys", "bool", "True if the number of Cys not known to be paired is odd (at least one cannot be disulfide-paired).",
       source="developability"),
    _c("dev_nglyc_sites", "json", "Start positions (1-based) of N-X-S/T sequons (informational).", source="developability"),
    _c("dev_deamidation_sites", "json", "Start positions of NG/NS.", source="developability"),
    _c("dev_isomerisation_sites", "json", "Start positions of DG.", source="developability"),
    _c("dev_acid_labile_dp_sites", "json", "Start positions of DP.", source="developability"),
    _c("dev_oxidation_sites", "json", "Positions of Met/Trp (sequence-level only).", source="developability"),
    _c("dev_dibasic_sites", "json", "Start positions of KR/RR/KK/RK.", source="developability"),
    _c("dev_dpp4_nterm_mature", "bool", "Residue 2 is Pro/Ala (DPP-4-type N-terminal motif, informational) in the mature scenario.",
       source="developability"),
    _c("dev_dpp4_nterm_met_extended", "bool", "Designed residue 1 is Pro/Ala, i.e. position 2 after an N-terminal Met (informational).",
       source="developability"),
    _c("dev_gravy", "float", "Mean Kyte-Doolittle hydropathy of the whole sequence.", unit="KD units", source="developability"),
    _c("dev_max_hydropathy_window_mean", "float", "Maximum mean Kyte-Doolittle hydropathy over `dev_hydropathy_window_used` residues (whole-sequence mean "
       "when shorter than one window).", unit="KD units", source="developability"),
    _c("dev_hydropathy_window_used", "int", "Window length behind dev_max_hydropathy_window_mean.", unit="residues", source="developability"),
    _c("dev_tm_like_segment", "bool", "A non-exempt window reaches the TM-like hydropathy convention (flag only).", source="developability"),
    _c("dev_max_hydrophobic_run", "int", "Longest run of strongly hydrophobic residues (raw, before contact exemption).", unit="residues",
       source="developability"),
    _c("dev_max_homopolymer_run", "int", "Longest run of one residue type.", unit="residues", source="developability"),
    _c("dev_low_complexity_fraction", "float", "Fraction of residues inside low-entropy windows.", unit="fraction (0-1)", source="developability"),
    _c("dev_net_charge", "float", "Net charge at `dev_charge_ph` with free termini (mature scenario).", unit="elementary charges",
       source="developability"),
    _c("dev_charge_ph", "float", "pH used for dev_net_charge (a convention; assay buffer pH unverified).", unit="pH", source="developability"),
    _c("dev_charge_density", "float", "|net charge| / length.", unit="charges per residue", source="developability"),
    _c("dev_pi", "float", "Calculated isoelectric point (Biopython pKa tables).", unit="pH", source="developability"),
    _c("dev_composition_outliers", "json", "List of {name,value,threshold,severity} composition outliers.", source="developability"),
    _c("dev_liabilities_json", "json", "Every liability item: kind,start,end,residues,severity,reason,exempt,note (1-based positions).",
       source="developability"),
)

FMT_COLUMNS: tuple[Column, ...] = (
    _c("fmt_terminus_compatibility", "str", "Family-level molecular-format status from configs/format_decisions/<family>.json "
       "(confirmed = documented tested-format compatibility only; never agonism).", missing="null = no decision record: treated as unresolved",
       source="format decision record"),
    _c("fmt_branch_decision", "str", "documented_compatible / exploratory_format_unresolved / retire.", missing="null = no decision record",
       source="format decision record"),
    _c("fmt_expected_tested_form", "str", "Expected tested form of the sequence (free text from the decision record).",
       missing="null = no decision record", source="format decision record"),
    _c("fmt_modeled_scenarios", "json", "Terminal scenarios modelled as alternatives for this family.", missing="null = no decision record",
       source="format decision record"),
    _c("fmt_decision_path", "str", "Relative path of the decision record.", missing="null = no decision record", source="merge"),
    _c("fmt_decision_sha256", "str", "sha256 of the decision record file.", missing="null = no decision record", source="merge"),
)

NOV_COLUMNS: tuple[Column, ...] = (
    _c("nov_policy_id", "str", "Versioned competition-policy interpretation, not organiser approval.", source="novelty"),
    _c("nov_policy_source", "str", "Official rule source URL.", source="novelty"),
    # names follow the columns of `novelty_results.tsv` written by `glp1r novelty run`; any other nov_* column is carried as an
    # undocumented extension column (listed in ledger_state.json) rather than dropped
    _c("nov_origin_compliance", "str", "pass_documented_de_novo / review_required / hard_fail (provenance-based, sequence evidence of a "
       "derivative overrides a documented origin).", source="novelty"),
    _c("nov_seq_search_status", "str", "complete_no_significant_match / complete_informational_matches / complete_review / complete_hard_match / incomplete.", source="novelty"),
    _c("nov_struct_search_status", "str", "Same vocabulary for the structural search.", source="novelty"),
    _c("nov_eligibility_review", "str", "rejected / review_required / computational_review_cleared: the novelty module's internal assessment "
       "(not organiser approval).", source="novelty"),
    _c("nov_eligibility_reasons", "str", "Semicolon-joined reason codes behind the eligibility decision.", source="novelty"),
    _c("nov_review_rationale", "str", "Who/what performed the review, evidence, remaining uncertainty (descriptive text).", source="novelty"),
    _c("nov_nearest_known_agonist", "str", "Identifier of the nearest known GLP1R ligand in the sequence search.",
       missing="empty when no known-ligand alignment was found or the search is incomplete", source="novelty"),
    _c("nov_nka_ident_query", "float", "Identities / query length of the best alignment to a known GLP1R ligand (fraction 0-1).",
       unit="fraction (0-1)", missing="empty when no alignment was found or the search is incomplete (not 0)", source="novelty"),
    _c("nov_nka_best_window12", "str", "Best 12-residue window match to a known ligand, text 'k/12 target qstart:segment'.",
       missing="empty when no window hit was reported", source="novelty"),
    _c("nov_max_pident_all_dbs", "float", "Maximum percent identity (aligned region, E-value filtered) over all searched sequence databases.",
       unit="percent (0-100)", missing="null when the sequence search did not run", source="novelty"),
    _c("nov_max_pident_blog_dbs", "float", "Same, restricted to the databases named by the Adaptyv novelty post (approximation).",
       unit="percent (0-100)", source="novelty"),
    _c("nov_struct_best_qtm", "float", "Best query-normalised TM-score among structural-neighbour hits (approximate local Foldseek/US-align).",
       unit="TM-score (0-1)", missing="empty when no hit was found or the structure search is incomplete (not 0)", source="novelty"),
    _c("nov_known_agonist_struct_tm_query", "float", "Query-normalised TM-score to the nearest known-agonist structure (US-align).",
       unit="TM-score (0-1)", source="novelty"),
    _c("nov_adaptyv_scale_level", "int", "APPROXIMATE level 1-4 of the Adaptyv generic novelty scale (4 = least similar); labelled approximation.",
       unit="ordinal 1-4", missing="null when either search is incomplete", source="novelty"),
    _c("nov_adaptyv_scale_annotation", "str", "Text annotation of the approximate scale position.", source="novelty"),
    _c("nov_duplicate_of", "str", "cand_id of an identical sequence, when the novelty module saw duplicates.", source="novelty"),
    _c("nov_nearest_overall_hit", "str", "Nearest hit in any searched database.", source="novelty"),
    _c("nov_nearest_overall_pident", "float", "Percent identity of the nearest overall hit.", unit="percent (0-100)", source="novelty"),
)

CLU_COLUMNS: tuple[Column, ...] = (
    _c("clu_backbone_id", "str", "Backbone/topology cluster id.", source="clustering"),
    _c("clu_pose_id", "str", "Receptor-aligned interface-pose cluster id.", source="clustering"),
    _c("clu_contact_fp_id", "str", "Contact-fingerprint cluster id.", source="clustering"),
    _c("clu_sequence_id", "str", "Sequence-identity cluster id.", source="clustering"),
)

RES_COLUMNS: tuple[Column, ...] = (
    _c("res_gpu_hours_predictions", "float", "Sum of `res_gpu_hours` of this candidate's prediction rows when reported.", unit="GPU-h",
       source="merge"),
)

# Reviewer annotations written by humans/agents into evidence tables (inputs to ranking)
REV_ANN_COLUMNS: tuple[Column, ...] = (
    _c("rev_ann_independent_eval_limitation", "str", "Documented reason an independent (no binder coordinates) evaluation could not be completed "
       "after trying available alternatives; non-empty text waives the independent-evaluation export requirement but stays visible.",
       source="review annotation"),
    _c("rev_ann_second_predictor_limitation", "str", "Documented reason a second predictor family could not be run.", source="review annotation"),
    _c("rev_ann_reviewer", "str", "Who/what wrote the annotation (descriptive).", source="review annotation"),
)

RANK_COLUMNS: tuple[Column, ...] = (
    _c("rank_mode", "str", "calibrated / mechanism_hypothesis. mechanism_hypothesis = transparent geometry/chemistry criteria without "
       "control-benchmark-calibrated cutoffs.", missing=MISS_STAGE, source="rank"),
    _c("rank_status", "str", "Outcome of the sequential gates and selection (vocabulary rank_status).", source="rank"),
    _c("rank_gate1_pass", "bool", "Gate 1 (eligibility, valid sequence/format, not control/fixture, allowed run stage).", source="rank"),
    _c("rank_gate2_pass", "bool", "Gate 2 (no serious geometry/assay incompatibility in the principal active-state stratum); null = not evaluable.",
       source="rank"),
    _c("rank_gate3_pass", "bool", "Gate 3 (support for binding and a specific activation hypothesis); null = not evaluable.", source="rank"),
    _c("rank_gate_fail_reasons", "json", "JSON list of reason codes behind a gate failure.", source="rank"),
    _c("rank_evidence_tier", "str", "independent (principal stratum from predictions without binder coordinates) / assisted_only / none; tiers "
       "are never pooled or compared.", source="rank"),
    _c("rank_principal_stratum", "str", "Key of the stratum used for gates and axes: state|construct|scenario|template_mode|predictor.",
       source="rank"),
    _c("rank_n_principal_replicates", "int", "Ok predictions (replicates) in the principal stratum.", unit="count", source="rank"),
    _c("rank_principal_joint_pass_rate", "float", "Fraction of evaluable principal-stratum replicates satisfying all gate-2 criteria together.",
       unit="fraction (0-1)", source="rank"),
    _c("rank_axis_activation_plausibility", "float", "Pareto axis 1 (0-1, higher = better): geometry-based plausibility of the activation-segment "
       "placement; a hypothesis ranking component, not a probability of activation.", unit="dimensionless (0-1)", source="rank"),
    _c("rank_axis_binding_support", "float", "Pareto axis 2 (0-1): ONE predictor-confidence axis (correlated confidence metrics are averaged "
       "inside it and count once).", unit="dimensionless (0-1)", source="rank"),
    _c("rank_axis_assay_robustness", "float", "Pareto axis 3 (0-1): within-stratum pose reproducibility and construct-sensitivity indicators.",
       unit="dimensionless (0-1)", source="rank"),
    _c("rank_axis_expression_prospects", "float", "Pareto axis 4 (0-1): sequence-liability proxy only; not a yield prediction.",
       unit="dimensionless (0-1)", source="rank"),
    _c("rank_axis_novelty", "float", "Pareto axis 5 (0-1): distance from nearest known agonist/overall hits as reported by the novelty module.",
       unit="dimensionless (0-1)", source="rank"),
    _c("rank_comp_<axis>__<component>", "float", "Exposed sub-measure (normalised to 0-1, higher better) feeding each axis; names follow "
       "configs/ranking.yaml axes.<axis>.components.", unit="dimensionless (0-1)", source="rank", pattern=True),
    _c("rank_pareto_front", "int", "Non-dominated front index within the evidence tier (1 = non-dominated over the five axes).", unit="index",
       source="rank"),
    _c("rank_scalar_equal_weights", "float", "Convenience scalar = equal-weight mean of the five axes (an arbitrary convention used only to order "
       "candidates inside a front; see rank_selection_frequency for weight sensitivity).", unit="dimensionless (0-1)", source="rank"),
    _c("rank_position", "int", "Overall order within the tier (front, then scalar, then cand_id).", unit="index", source="rank"),
    _c("rank_selected", "bool", "Selected for candidates_ranked.csv (cleared, complete evaluations, diversity cap, submission cap, and an evidence depth that "
       "reaches configs/ranking.yaml selection.require_evidence_depth: the FINAL pool).", source="rank"),
    _c("rank_reserve", "bool", "Eligible reserve (same requirements as selected, next in order; also depth-gated).", source="rank"),
    _c("rank_selected_provisional", "bool", "Would be selected if every other unresolved issue (format, novelty, review) were resolved, among candidates whose "
       "evidence depth reaches selection.require_evidence_depth (depth-gated since 2026-10-14; the ungated exploratory selection is rank_selected_exploratory).",
       source="rank"),
    _c("rank_selection_frequency", "float", "Fraction of weight-perturbation draws in which the candidate is selected (stability, not probability of "
       "success).", unit="fraction (0-1)", source="rank"),
    _c("rank_diversity_blocked_by", "str", "Cluster column/value that kept the candidate out of the selected set (cap per cluster).", source="rank"),
    _c("rank_cluster_lineage", "str", "Backbone proxy: primary lineage id (sequence variants of one backbone share it).", source="rank"),
    _c("rank_cluster_sequence", "str", "Fallback sequence-identity cluster (single linkage at the configured identity) used when clu_sequence_id is absent.",
       source="rank"),
    _c("rank_sensitivity_strata", "json", "Compact per-stratum summaries for NON-principal strata (other states, scenarios, template modes, "
       "constructs, predictors), reported separately and never pooled; full detail in strata.parquet.", source="rank"),
    _c("rank_ledger_base_signature", "str", "Signature of the merged ledger inputs this ranking was computed from.", missing=MISS_NEVER, source="rank"),
    # ---- evidence depth and the exploratory / final-pool separation (docs/evidence_depth_selection_spec.md); computed from the ledger exactly as the autopilot's
    # finalist definition (configs/predict.yaml profiles.finalist), geometry evaluated for every required row
    _c("rank_selected_exploratory", "bool", "EXPLORATORY selection: the diversity-capped top of the order among ALL gated-in candidates whatever their evidence "
       "depth (what rank_selected_provisional was before the evidence-depth gate). Allocates compute and review attention; never a submission list.", source="rank"),
    _c("rank_reserve_exploratory", "bool", "EXPLORATORY reserve: the next candidates of the ungated order after rank_selected_exploratory (same diversity caps counted "
       "over both lists). Tells the autopilot which candidates would fill the reserve once their evidence is complete.", source="rank"),
    _c("rank_evidence_depth", "str", "complete (every required finalist prediction row present AND analysed by the geometry module) / partial (not complete, but "
       "deep checks started: an ok row beyond the triage/screen rows) / minimal (otherwise, including no ok row). Null only in a root without a predict configuration "
       "and gate `any`. A missing geometry result is never a failure; failed/infrastructure-failed rows are not evidence.", source="rank"),
    _c("rank_depth_required_n", "int", "Number of required prediction rows of the evidence-depth definition (96 with the shipped finalist profile).", unit="count",
       source="rank"),
    _c("rank_depth_ok_n", "int", "Required rows with an ok, stratum-valid, receptor_template_only prediction row in the ledger.", unit="count", source="rank"),
    _c("rank_depth_geometry_n", "int", "Required rows that are ok AND have a geometry result (geom_contact_class not null).", unit="count", source="rank"),
    _c("rank_depth_gaps", "json", "JSON object {missing_prediction: {<predictor>|<model>: n}, missing_geometry: {...}}; {} = complete.", source="rank"),
    _c("rank_pool_label", "str", "final_pool / final_reserve / provisional_complete (evidence complete) or `exploratory: evidence incomplete` (gated-in, depth not "
       "complete: shown for review and compute allocation only); null when not gated in or no depth could be computed.", source="rank"),
    # ---- pairwise sequence identity among the selected lists (docs/pairwise_identity_spec.md): a PROJECT CONVENTION (selection.pairwise_identity in configs/ranking.yaml);
    # the organisers' own threshold and measure for the similarity between a participant's submitted sequences are not public
    _c("rank_pair_blocked_by", "json", "JSON list of at most three {list, cand_id, identity, view}: members of the final / provisional / exploratory list (or `external:<hash10>` "
       "teammate sequences) that conflict with this candidate under selection.pairwise_identity (union identity above max, or a local alignment at or above max with enough "
       "coverage), so that it cannot join that list. `identity` is the larger of the two views, `view` names the flagging one (union, local or union+local). Null = not blocked "
       "by the pairwise-identity rule. `list` names the first of final (ranked + reserve), provisional, exploratory that blocks it.", missing="null = not blocked", source="rank"),
    _c("rank_pair_enlarges_set", "bool", "Prioritisation aid (ledger/<rank dir>/pairwise_priority.tsv): True = this gated-in candidate, which is not yet in the pool (evidence depth not reached "
       "and/or novelty not yet screened), would enlarge the largest mutually compatible set of the pool if it joined it; False = it would not; null = not assessed (it is in the pool, "
       "outside the assessed rows, the constraint is disabled, or the time limit was hit). A scheduling hint for finalist evaluation, not a statement about activity.",
       missing="null = not assessed", source="rank"),
    _c("rank_max_pair_identity_list", "float", "Largest pairwise identity (the larger of the union measure selection.pairwise_identity.measure and the local-alignment view, when "
       "enabled) between this candidate and the OTHER members of the list it belongs to: ranked + reserve when it is in the final pool or reserve, else the provisional list, else "
       "the exploratory list + reserve. Null when it is in no list or its list has no other member.", unit="fraction (0-1)", missing="null = in no list or alone in it", source="rank"),
)

PRINCIPAL_PATTERN_COLUMNS: tuple[Column, ...] = (
    _c("geom_principal_<metric>_median", "float", "Median over the principal-stratum replicates of a geom_ metric; the stratum is in "
       "`rank_principal_stratum`; min/max and all other strata are in strata.parquet.", unit="as the underlying metric", source="rank", pattern=True),
    _c("pred_principal_<metric>_median", "float", "Median over the principal-stratum replicates of a pred_ metric (single predictor; aggregation "
       "within the stratum only).", unit="as the underlying metric", source="rank", pattern=True),
)

REV_COLUMNS: tuple[Column, ...] = (
    _c("rev_eligibility_review", "str", "rejected / review_required / computational_review_cleared after combining provenance, novelty, format "
       "status, validity and guards. Internal computational assessment, NOT organiser approval.", source="rank"),
    _c("rev_eligibility_reasons", "json", "Reason codes behind the eligibility outcome.", source="rank"),
    _c("rev_blockers", "json", "Codes keeping the candidate out of candidates_ranked.csv (unresolved format/novelty, missing evaluation, "
       "stage, diversity cap, ...).", source="rank"),
    _c("rev_stage_eligible", "bool", "Has at least one lineage in an allowed run stage (default prod/final).", source="rank"),
    _c("rev_terminal_status", "str", "Family terminal/format status used: confirmed/plausible/unresolved/incompatible (missing = unresolved).",
       source="rank"),
    _c("rev_novelty_resolved", "bool", "Origin passes and both searches complete with a cleared novelty assessment.", source="rank"),
    _c("rev_eval_geometry_principal", "bool", "Required evaluation: enough principal-stratum replicates with geometry measurements.", source="rank"),
    _c("rev_eval_independent_prediction", "bool", "Required evaluation: independent (no binder coordinates) prediction present, or a documented limitation.",
       source="rank"),
    _c("rev_eval_second_predictor", "bool", "A second predictor family ran in the principal state/scenario (reported; required only if configured).",
       source="rank"),
    _c("rev_eval_novelty_complete", "bool", "Required evaluation: origin pass and both searches complete.", source="rank"),
    _c("rev_eval_format_decision", "bool", "Required evaluation: format status resolved (not unresolved/incompatible), or accepted by the user's "
       "explicit exploratory-format acceptance (flag FORMAT_UNRESOLVED_ACCEPTED_BY_USER; the family status itself stays unresolved).", source="rank"),
    _c("rev_eval_developability", "bool", "Required evaluation: sequence liability scan succeeded.", source="rank"),
    _c("rev_eval_mechanism_record", "bool", "Required evaluation: per-candidate mechanism record available.", source="rank"),
    _c("rev_evaluations_complete", "bool", "All required evaluations of ranking.yaml export.required_evaluations satisfied.", source="rank"),
    _c("rev_export_class", "str", "ranked / reserve / review_bundle / null (not exportable).", source="rank"),
    # ---- candidate-level terminal-scenario robustness (docs/format_gate_spec.md section 1); informational, computed for every candidate,
    # changes no gate, axis, order or selection. Scenario strata are evaluated separately and never pooled.
    _c("rev_terminal_robustness", "str", "robust / partial / fragile / not_evaluated: whether the descriptive geometry criteria of configs/geometry.yaml "
       "hold in EVERY evaluated terminal scenario (mature, met_extended, tag_*) of the principal stratum keys (separate strata, never pooled). A statement about "
       "predicted poses, not evidence of activity or of the tested molecular form.", source="rank"),
    _c("rev_terminal_holds_in", "json", "JSON list of terminal scenarios whose stratum holds (enough evaluable replicates and the pass fraction rule met).",
       missing="null until `glp1r rank` has run", source="rank"),
    _c("rev_terminal_fails_in", "json", "JSON list of terminal scenarios whose stratum fails (enough evaluable replicates, pass fraction below the rule).",
       missing="null until `glp1r rank` has run", source="rank"),
    _c("rev_terminal_pass_mature", "bool", "Scenario mature: True holds, False fails, null = not evaluated or insufficient replicates.", source="rank"),
    _c("rev_terminal_pass_met_extended", "bool", "Scenario met_extended: True holds, False fails, null = not evaluated or insufficient replicates.", source="rank"),
    _c("rev_terminal_pass_tag_adaptyv_cterm", "bool", "Scenario tag_adaptyv_cterm: True holds, False fails, null = not evaluated or insufficient replicates.",
       source="rank"),
    _c("rev_terminal_pass_tag_adaptyv_cterm_met", "bool", "Scenario tag_adaptyv_cterm_met: True holds, False fails, null = not evaluated or insufficient "
       "replicates.", source="rank"),
    _c("rev_terminal_reasons", "json", "JSON list of TERM_* reason codes (blocking-for-robust codes and informational notes); at most 24.",
       missing="null until `glp1r rank` has run", source="rank"),
    _c("rev_terminal_scenarios_json", "json", "JSON object {principal_keys, rule, scenarios{<scenario>: state, n_ok, n_eval, n_pass, pass_fraction, n_models, "
       "n_seeds, failed_criteria, n_mask_unverified, added_residues_expected, tag_receptor_contacts_median, pred_iptm_median (includes added residues), "
       "pred_ipsae_median, pred_designed_plddt_median}} of the principal stratum keys; each scenario is its own stratum.", source="rank"),
    _c("rev_terminal_second_predictor", "str", "Worst evaluated robustness class (fragile < partial < robust) over the listed second predictors "
       "(a separate stratum, never pooled with the principal predictor): robust / partial / fragile / not_evaluated, or not_present when no stratum exists.",
       source="rank"),
    _c("rev_terminal_second_predictor_json", "json", "JSON object {<predictor>: {class, scenarios{<scenario>: state, n_ok, n_eval, n_pass}}} for the "
       "listed second predictors.", source="rank"),
    _c("rev_terminal_format_flag", "str", "FORMAT_UNRESOLVED (family format status unresolved; blocks clearing) or FORMAT_UNRESOLVED_ACCEPTED_BY_USER (the "
       "blocker was relaxed by the user's explicit exploratory-format acceptance; the family status stays unresolved); null when the family status is "
       "not unresolved.", missing="null = family status not unresolved", source="rank"),
    _c("rev_terminal_acceptance_id", "str", "First 12 hex characters of the acceptance id when the flag is FORMAT_UNRESOLVED_ACCEPTED_BY_USER, else null.",
       missing="null = no acceptance applied", source="rank"),
    _c("rev_eligibility_flags", "json", "JSON list of NON-blocking eligibility flags (currently only FORMAT_UNRESOLVED_ACCEPTED_BY_USER); "
       "rev_eligibility_reasons keeps listing blocking codes only.", source="rank"),
)

CANDIDATE_COLUMNS: tuple[Column, ...] = (
    ID_COLUMNS + SEQ_COLUMNS + GEN_COLUMNS + PRED_COLUMNS + GEOM_CAND_COLUMNS + DEV_CANDIDATE_COLUMNS + FMT_COLUMNS
    + NOV_COLUMNS + CLU_COLUMNS + RES_COLUMNS + REV_ANN_COLUMNS + RANK_COLUMNS + PRINCIPAL_PATTERN_COLUMNS + REV_COLUMNS
)

# ---- lineages (backbone/trajectory records)
LINEAGE_COLUMNS: tuple[Column, ...] = (
    _c("lineage_id", "str", "<run_id>/<task_id>/d<design_index>: one independent backbone/trajectory. Counts of independent lineages use this "
       "field; correlated trajectories are never counted as independent samples.", missing=MISS_NEVER, required=True, source="merge"),
    _c("run_id", "str", "Run id <yyyymmdd>_<stage>_<nnn>.", missing=MISS_NEVER, source="merge"),
    _c("task_id", "str", "Task id <recipe_id>_s<seed>_<k>.", missing=MISS_NEVER, source="merge"),
    _c("run_stage", "str", "Stage of the run (controls/smoke/pilot/prod/final); null if it cannot be determined (treated as not exportable).",
       missing="null = undeterminable", source="run_id / run_config.yaml"),
    _c("family", "str", "Design family label of the lineage.", missing=MISS_NEVER, source="design record"),
    _c("design_index", "int", "Design index inside the task.", unit="index", missing=MISS_NEVER, source="design record"),
    _c("gen_seed", "int", "Task seed.", unit="seed", source="task_id/design record"),
    _c("n_sequences", "int", "Number of distinct sequences emitted for this lineage.", unit="count", missing=MISS_NEVER, source="merge"),
    _c("cand_ids", "json", "cand_ids emitted for this lineage (empty for backbones that never received a sequence).", missing=MISS_NEVER, source="merge"),
    _c("is_fixture", "bool", "Any record of the lineage flagged fixture.", missing=MISS_NEVER, source="merge"),
    _c("geom_early_pass", "bool", "Early geometric filter result for the backbone: True passed, False failed.", missing="null = not evaluated",
       source="evaluate early-filter"),
    _c("geom_early_reasons", "json", "Named filter failure reasons (JSON list).", missing="null = not evaluated", source="evaluate early-filter"),
)

# ---- per-prediction table
PREDICTION_COLUMNS: tuple[Column, ...] = (
    _c("prediction_id", "str", "Identity of one prediction: <cand_id>__<predictor>__<model_id>__<terminal_scenario>__<template_mode>__s<seed>; "
       "re-derived by the merge from those fields.", missing=MISS_NEVER,
       required=True, source="prediction adapter / merge"),
    _c("cand_id", "str", "Candidate (sequence) this prediction belongs to.", missing=MISS_NEVER, required=True, source="prediction adapter"),
    _c("predictor", "str", "Predictor family/name (e.g. boltz2, af2_multimer).", missing="required for a valid stratum", required=True, source="prediction adapter"),
    _c("predictor_version", "str", "Predictor version/commit.", source="prediction adapter"),
    _c("model_id", "str", "Receptor model_id used (registry): conformer within the stratum.", missing="required", required=True, source="prediction adapter"),
    _c("receptor_state", "str", "active / inactive / unknown of the receptor model; derived from model_id when absent.", missing="null = underivable: "
       "row excluded from strata (stratum_valid false)", source="prediction adapter / registry"),
    _c("receptor_construct", "str", "Receptor construct identifier; null becomes the explicit value 'unspecified' (its own stratum).", source="registry"),
    _c("terminal_scenario", "str", "mature / met_extended / tag_<name>.", missing="required", required=True, source="prediction adapter"),
    _c("template_mode", "str", "receptor_template_only / design_initial_guess / none.", missing="required", required=True, source="prediction adapter"),
    _c("seed", "int", "Prediction seed.", unit="seed", source="prediction adapter"),
    _c("status", "str", "ok / failed. failed is an execution failure, never evidence of non-binding.", missing="required", required=True,
       source="prediction adapter"),
    _c("failure_reason", "str", "Verbatim failure reason when status=failed.", missing="null when ok", source="prediction adapter"),
    _c("exit_code", "int", "Backend exit code.", source="prediction adapter"),
    _c("run_id", "str", "Run id.", missing=MISS_NEVER, source="merge"),
    _c("task_id", "str", "Task id.", missing=MISS_NEVER, source="merge"),
    _c("run_stage", "str", "Stage of the run.", source="merge"),
    _c("structure_path", "str", "Predicted complex structure (relative path).", source="prediction adapter"),
    _c("structure_sha256", "str", "sha256 of the structure file at prediction time.", source="prediction adapter"),
    _c("designed_chain_id", "str", "Chain id of the designed chain in structure_path.", source="prediction adapter"),
    _c("receptor_chain_id", "str", "Chain id of the receptor in structure_path.", source="prediction adapter"),
    _c("stratum_valid", "bool", "All stratum fields present and in vocabulary.", missing=MISS_NEVER, source="merge"),
    _c("stratum_problem", "str", "Why stratum_valid is False (missing/unknown state, scenario, template mode or status; state conflicting with "
       "the model_id).", missing="null when stratum_valid is True", source="merge"),
    _c("pred_iptm", "float", "Interface predicted TM-score returned by the predictor for the designed-receptor chain pair (not recomputed here). "
       "Known to depend on chain length; compare across families with care.", unit="dimensionless (0-1)", missing=MISS_METRIC, chain=CH_PRED,
       source="predictor confidence output"),
    _c("pred_ptm", "float", "Predicted TM-score of the whole complex as returned by the predictor.", unit="dimensionless (0-1)", missing=MISS_METRIC,
       source="predictor confidence output"),
    _c("pred_ipsae", "float", "ipSAE-type interface score derived from the predicted aligned error matrix for the designed-receptor pair "
       "(definition and parameters stored by the producing module).", unit="dimensionless (0-1)", missing=MISS_METRIC + "; only when PAE is available",
       chain=CH_PRED, source="evaluate"),
    _c("pred_interface_pae_mean_A", "float", "Mean predicted aligned error over designed x receptor residue pairs (both directions).", unit="A",
       missing=MISS_METRIC, chain=CH_PRED, source="evaluate"),
    _c("pred_designed_plddt_mean", "float", "Mean per-residue pLDDT of the designed chain, normalised to 0-100 (producers convert 0-1 scales).",
       unit="pLDDT (0-100)", missing=MISS_METRIC, chain="designed chain = `designed_chain_id`", source="predictor confidence output"),
    _c("pred_receptor_plddt_mean", "float", "Mean pLDDT of the receptor chain (0-100).", unit="pLDDT (0-100)", missing=MISS_METRIC,
       chain="receptor chain = `receptor_chain_id`", source="predictor confidence output"),
    _c("pred_rmsd_design_vs_refold_A", "float", "RMSD of designed-chain backbone atoms between the design-step structure and this prediction after "
       "superposition on the receptor TMD core (receptor-aligned).", unit="A", missing=MISS_METRIC, chain=CH_PRED, source="evaluate"),
    _c("pred_rmsd_tip_design_vs_refold_A", "float", "Same, restricted to the N-terminal tip residues.", unit="A", missing=MISS_METRIC, chain=CH_PRED,
       source="evaluate"),
    _c("pred_confidence_path", "str", "Raw predictor confidence file (relative path).", source="prediction adapter"),
    _c("geom_contact_class", "str", "dual / ecd_only / tmd_only / none / ambiguous from receptor contacts of the designed chain (screening convention "
       "cutoffs in the geometry module).", missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_reverse_orientation", "bool", "Chain direction reversed relative to the native N->C orientation (C-terminal segment toward the TMD pocket).",
       missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_tip_contact_fraction", "float", "Fraction of activation-region receptor residues contacted by tip heavy atoms at the contact cutoff.",
       unit="fraction (0-1)", missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_tip_containment", "float", "Fraction of tip real heavy atoms inside the (dilated) activation-region volume.", unit="fraction (0-1)",
       missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_region_fill", "float", "Fraction of activation-region grid points within r of tip atoms.", unit="fraction (0-1)", missing=MISS_METRIC,
       chain=CH_PRED, source="evaluate geometry"),
    _c("geom_tip_depth_res1_A", "float", "Depth of the C-alpha of designed residue 1 below the extracellular reference plane of the aligned reference frame "
       "(positive = into the TM bundle).", unit="A", missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_n_ecd_residues_contacted", "int", "Receptor ECD residues contacted by the designed chain at the contact cutoff.", unit="residues",
       missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_n_tmd_residues_contacted", "int", "Receptor TM1-TM7 residues contacted by the designed chain at the contact cutoff.", unit="residues",
       missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_n_severe_overlaps", "int", "Designed-receptor heavy-atom pairs overlapping beyond the severe-overlap convention (real atoms only).",
       unit="pairs", missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_n_chain_breaks", "int", "Chain breaks (consecutive C-alpha distances above the chain-break convention) in the designed chain.", unit="count",
       missing=MISS_METRIC, chain="designed chain = `designed_chain_id`", source="evaluate geometry"),
    _c("geom_mem_residues_exterior_n", "int", "Designed residues with at least one atom classified membrane-facing exterior of the receptor.", unit="residues",
       missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_mem_residues_cytoplasmic_n", "int", "Designed residues with at least one atom classified cytoplasmic.", unit="residues", missing=MISS_METRIC,
       chain=CH_PRED, source="evaluate geometry"),
    _c("geom_assay_construct_end_contacts_n", "int", "Contacted receptor residues within the terminus window of the assay-construct ends (UniProt 24 / 432).",
       unit="residues", missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_assay_engineered_position_contacts_n", "int", "Contacted receptor residues that carry an engineered substitution in the reference structure.",
       unit="residues", missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_tag_receptor_contacts_n", "int", "Residue pairs between tag/extension residues of the modelled designed chain and the receptor.", unit="pairs",
       missing=MISS_METRIC, chain=CH_PRED, source="evaluate geometry"),
    _c("geom_construct_sensitivity_flag", "bool", "True if any construct-sensitivity count (construct-end, engineered-position or tag contacts) is above 0, "
       "False only if every such count is present and 0 (a sensitivity flag, not a failure). Derived by `glp1r rank` from the counts unless the producer "
       "supplies it.", missing=MISS_METRIC, chain=CH_PRED, source="rank (derived) / evaluate geometry"),
    _c("geom_atom_mode", "str", "'all_atom' or 'backbone_only': whether side-chain based measures were computed for this structure.", missing=MISS_METRIC,
       source="evaluate geometry"),
    _c("geom_<name>", "str", "Any other column of the geometry module (documented by that module in geometry_columns.json and reports/geometry_definitions.md); "
       "carried unchanged with its own dtype inferred from the values; missing = null.", source="evaluate geometry", pattern=True),
    _c("geom_contact_positions", "json", "1-based designed-chain positions in contact with the receptor.", missing=MISS_METRIC, chain=CH_PRED,
       source="evaluate geometry"),
    _c("geom_mechanism_record_path", "str", "Per-candidate mechanism-record JSON (relative path).", source="evaluate geometry"),
    _c("res_gpu_hours", "float", "GPU-hours spent on this prediction.", unit="GPU-h", source="prediction adapter / slurm accounting"),
)

# ---- strata (replicate aggregates within one stratum; never pooled across strata)
STRATA_COLUMNS: tuple[Column, ...] = (
    _c("cand_id", "str", "Candidate (sequence) the stratum aggregate belongs to.", missing=MISS_NEVER, required=True, source="rank"),
    _c("receptor_state", "str", "Stratum key: receptor state.", missing=MISS_NEVER, required=True, source="rank"),
    _c("receptor_construct", "str", "Stratum key: receptor construct.", missing=MISS_NEVER, required=True, source="rank"),
    _c("terminal_scenario", "str", "Stratum key: terminal scenario.", missing=MISS_NEVER, required=True, source="rank"),
    _c("template_mode", "str", "Stratum key: template mode.", missing=MISS_NEVER, required=True, source="rank"),
    _c("predictor", "str", "Stratum key: predictor (a refinement of the four contract keys so that scores of different predictors are never pooled).",
       missing=MISS_NEVER, required=True, source="rank"),
    _c("n_predictions", "int", "Ok predictions (replicates) aggregated.", unit="count", missing=MISS_NEVER, source="rank"),
    _c("n_seeds", "int", "Distinct seeds among the replicates.", unit="count", missing=MISS_NEVER, source="rank"),
    _c("n_models", "int", "Distinct receptor model_ids (conformers) among the replicates.", unit="count", missing=MISS_NEVER, source="rank"),
    _c("is_principal", "bool", "This stratum is the one used for the candidate's gates and axes.", missing=MISS_NEVER, source="rank"),
    _c("contact_class_counts", "json", "Counts of geom_contact_class among replicates.", source="rank"),
    _c("crit_<criterion>__n_pass|n_eval|pass_rate", "float", "Replicate-level criterion results: replicates passing, replicates evaluable, pass fraction "
       "(null when none evaluable).", source="rank", pattern=True),
    _c("<metric>__median|min|max", "float", "Replicate aggregate of a pred_/geom_ metric within the stratum (NaN-skipping; null if all missing).",
       source="rank", pattern=True),
)

# ---- rejections
REJECTION_COLUMNS: tuple[Column, ...] = (
    _c("cand_id", "str", "Candidate (null for lineages that never received a sequence).", missing="null for sequence-less backbones", source="merge"),
    _c("lineage_id", "str", "Lineage (null when the rejection concerns the sequence as a whole).", source="merge"),
    _c("stage", "str", "Pipeline stage: generation_validity / early_geometry / gate1_eligibility / gate2_geometry / gate3_support / novelty.",
       missing=MISS_NEVER, required=True, source="merge"),
    _c("reason_code", "str", "Machine-readable reason (UPPER_SNAKE).", missing=MISS_NEVER, required=True, source="merge"),
    _c("detail", "str", "Human-readable detail.", source="merge"),
    _c("evidence_path", "str", "Relative path of the evidence table/record that supports the decision.", source="merge"),
    _c("source", "str", "Which input produced the row (design record, early filter, novelty, rank).", missing=MISS_NEVER, source="merge"),
)

TASK_STATUS_COLUMNS: tuple[Column, ...] = (
    _c("run_id", "str", "Run id.", missing=MISS_NEVER, required=True, source="merge"),
    _c("task_id", "str", "Task id.", missing=MISS_NEVER, required=True, source="merge"),
    _c("run_stage", "str", "Stage of the run.", source="merge"),
    _c("status", "str", "done / failed / incomplete / stale_inputs / no_manifest / invalid_record. Only `done` tasks are merged; failed tasks are "
       "execution failures, never rejections of designs.", missing=MISS_NEVER, source="merge"),
    _c("exit_code", "int", "Exit code recorded in DONE.json/FAILED.json.", source="DONE/FAILED"),
    _c("reason", "str", "Failure/stale/invalid reason (verbatim).", source="DONE/FAILED/merge"),
    _c("finished_utc", "str", "Finish time recorded by the task.", source="DONE/FAILED"),
    _c("n_design_records", "int", "Design records read from the task.", unit="count", source="merge"),
    _c("n_prediction_records", "int", "Prediction records read from the task.", unit="count", source="merge"),
    _c("stale_inputs", "json", "Manifest inputs whose current hash differs from the recorded one (or that vanished).", source="merge"),
    _c("code_changed", "bool", "Manifest code_fingerprint differs from the current code (informational; does not invalidate the task).", source="merge"),
)

# ---- export tables
RANKED_CSV_COLUMNS: tuple[str, ...] = ("name", "sequence", "molecule_class")

REVIEW_EXPORT_COLUMNS: tuple[Column, ...] = (
    _c("name", "str", "Submission name (= cand_id).", missing=MISS_NEVER, required=True, source="export"),
    _c("sequence", "str", "Designed sequence (identical to the modelled chain).", missing=MISS_NEVER, required=True, source="export"),
    _c("molecule_class", "str", "From configs/campaign.yaml (default protein); must be one of the challenge's molecule_class values.",
       missing=MISS_NEVER, required=True, source="export"),
    _c("cand_id", "str", "Candidate id G1R-<family_code>-<seq_hash12> (the submission name).", missing=MISS_NEVER, source="export"),
    _c("export_class", "str", "ranked / reserve / review_bundle.", missing=MISS_NEVER, source="export"),
    _c("review_order", "int", "Order within the file (ranked first, then reserve, then review bundle).", unit="index", missing=MISS_NEVER, source="export"),
    _c("id_family", "str", "Design family label of the candidate (data_contracts family names).", source="export"),
    _c("seq_length", "int", "Sequence length of the candidate.", unit="residues", source="export"),
    _c("rev_eligibility_review", "str", "Internal computational eligibility outcome (not organiser approval).", source="export"),
    _c("rev_blockers", "json", "Codes keeping the candidate out of candidates_ranked.csv.", source="export"),
    _c("nov_origin_compliance", "str", "Provenance-based origin outcome.", source="export"),
    _c("nov_seq_search_status", "str", "Sequence-search completeness/outcome.", source="export"),
    _c("nov_struct_search_status", "str", "Structure-search completeness/outcome.", source="export"),
    _c("fmt_terminus_compatibility", "str", "Terminal/format status of the family.", source="export"),
    _c("rank_mode", "str", "calibrated / mechanism_hypothesis.", source="export"),
    _c("rank_evidence_tier", "str", "independent / assisted_only / none.", source="export"),
    _c("rank_pareto_front", "int", "Non-dominated front within the tier.", unit="index", source="export"),
    _c("rank_axis_activation_plausibility", "float", "Pareto axis 1: activation plausibility (0-1, exposed components; not a probability of activation).", unit="dimensionless (0-1)", source="export"),
    _c("rank_axis_binding_support", "float", "Pareto axis 2: binding support (0-1; one predictor-confidence axis).", unit="dimensionless (0-1)", source="export"),
    _c("rank_axis_assay_robustness", "float", "Pareto axis 3: assay robustness (0-1; within-stratum pose reproducibility).", unit="dimensionless (0-1)", source="export"),
    _c("rank_axis_expression_prospects", "float", "Pareto axis 4: expression prospects (0-1; sequence-liability proxy only).", unit="dimensionless (0-1)", source="export"),
    _c("rank_axis_novelty", "float", "Pareto axis 5: novelty (0-1; distance from known molecules as reported by the novelty module).", unit="dimensionless (0-1)", source="export"),
    _c("rank_scalar_equal_weights", "float", "Convenience scalar (equal weights; arbitrary convention).", unit="dimensionless (0-1)", source="export"),
    _c("rank_selection_frequency", "float", "Selection stability under weight perturbation.", unit="fraction (0-1)", source="export"),
    _c("max_identity_to_final_pool", "float", "Largest pairwise sequence identity (project convention: the larger of the union measure selection.pairwise_identity.measure and the "
       "local-alignment view, when enabled) between this candidate and the other members of the ranked list, re-derived by the export from the ledger sequences (not read from the "
       "ranking). Empty when the ranked list is empty or has no other member. The organisers' own similarity rule is not public.", unit="fraction (0-1)", missing="empty = no ranked list to compare with", source="export"),
    _c("dev_n_high", "int", "High-severity non-exempt sequence liabilities.", unit="count", source="export"),
    _c("dev_n_medium", "int", "Medium-severity non-exempt sequence liabilities.", unit="count", source="export"),
    _c("id_primary_lineage_id", "str", "Primary lineage id.", source="export"),
    _c("id_n_lineages", "int", "Distinct lineages carrying this sequence.", unit="count", source="export"),
    _c("structure_file", "str", "Relative path of the matching structure under submission/structures.", source="export"),
    _c("structure_sha256", "str", "sha256 of the exported structure file.", source="export"),
    _c("experimental_status", "str", "Always 'unvalidated': nothing here is experimental evidence.", missing=MISS_NEVER, source="export"),
    _c("rev_terminal_format_flag", "str", "FORMAT_UNRESOLVED / FORMAT_UNRESOLVED_ACCEPTED_BY_USER when the family format status is unresolved (visible "
       "terminal-format flag); null otherwise.", source="export"),
    _c("rev_terminal_robustness", "str", "Terminal-scenario robustness class (robust / partial / fragile / not_evaluated): a descriptive geometry statement "
       "on predicted poses.", source="export"),
    _c("rev_terminal_holds_in", "json", "Terminal scenarios whose stratum holds (JSON list).", source="export"),
    _c("rev_terminal_fails_in", "json", "Terminal scenarios whose stratum fails (JSON list).", source="export"),
    # evidence depth (docs/evidence_depth_selection_spec.md): appended after the terminal-format columns; re-derived from the ledger at export time
    _c("rank_evidence_depth", "str", "complete / partial / minimal: how much of the required finalist evidence (prediction rows analysed by the geometry module) "
       "exists for the candidate.", source="export"),
    _c("rank_depth_ok_n", "int", "Required prediction rows present (ok).", unit="count", source="export"),
    _c("rank_depth_geometry_n", "int", "Required prediction rows present AND analysed by the geometry module.", unit="count", source="export"),
    _c("rank_depth_required_n", "int", "Number of required prediction rows.", unit="count", source="export"),
    _c("rank_pool_label", "str", "final_pool / final_reserve / provisional_complete / `exploratory: evidence incomplete` (shown for review only; not eligible for "
       "the final pool until its evidence is complete).", source="export"),
)

READINESS_KEYS: dict[str, str] = {
    "status": "no_candidates | no_cleared_candidates | partial_shortfall | complete_pending_human_review, plus the *_exploratory_format variants of "
              "the last two when a ranked candidate relies on the user's exploratory-format acceptance (never a bare 'ready'; human review always pending)",
    "experimental_status": "always 'unvalidated'",
    "counts": "ranked / reserve / review_bundle / target / cap / shortfall",
    "rank_mode": "calibrated or mechanism_hypothesis (with calibration provenance)",
    "unresolved": "terminal/format and novelty counts and per-family status",
    "format_unresolved": "true when any family format status is unresolved or any exported candidate is not `confirmed`; never cleared by the exploratory-format acceptance",
    "exploratory_format": "default-off user switch export.accept_exploratory_format: {switch_enabled, applied}; when enabled also the accepted hypothesis text, "
                          "acceptance id and UTC date, required scenarios, robustness rule, relying counts and the open P1 organiser questions",
    "pairwise_identity": "project convention (the organisers' rule is not public): {enabled, threshold, measure, applies_to, views (union identity and local-alignment view), "
                         "local_view, organiser_rule_known: false, note, max_among_ranked, max_among_ranked_and_reserve (both RE-DERIVED by the export from the ledger sequences "
                         "with its own code and its own MMseqs2 call), max_union_* / max_local_*, n_pairs_checked, external sequences (counts and hash only), warnings when a "
                         "view or the constraint is disabled}",
    "evidence_depth": "evidence-depth gate of the final pool: {require, required rows per candidate, counts of the ranking by depth, exploratory vs provisional vs "
                      "final selections, exact shortfall text, effective independent root lineages / pose groups of the exported pool}",
    "blockers": "machine-readable list of blockers with codes and counts",
    "limitations": "list of stated limitations (e.g. no pose/backbone clusters, no second predictor)",
    "guards": "which hard guards were applied and their outcome",
    "inputs": "ledger/ranking signatures and config hashes the export was built from",
    "files": "sha256 of each exported file",
}

TABLES: dict[str, tuple[Column, ...]] = {
    "candidates": CANDIDATE_COLUMNS,
    "designs": DESIGN_COLUMNS,
    "lineages": LINEAGE_COLUMNS,
    "predictions": PREDICTION_COLUMNS,
    "strata": STRATA_COLUMNS,
    "rejections": REJECTION_COLUMNS,
    "task_status": TASK_STATUS_COLUMNS,
    "review_export": REVIEW_EXPORT_COLUMNS,
}

# columns defined in more than one table legitimately repeat names (cand_id, sequence); uniqueness is per table.


def columns_of(table: str) -> tuple[Column, ...]:
    return TABLES[table]


def literal_columns(table: str) -> list[Column]:
    return [c for c in TABLES[table] if not c.pattern]


def column_index(table: str) -> dict[str, Column]:
    out: dict[str, Column] = {}
    for c in literal_columns(table):
        if c.name in out:
            raise ValueError(f"duplicate column {c.name} in table {table}")
        out[c.name] = c
    return out


# ---- pattern handling for dynamic (extension) columns
_PATTERN_RES: dict[str, list[re.Pattern]] = {
    "candidates": [re.compile(r"^rank_comp_[a-z_]+__[A-Za-z0-9_]+$"),
                   re.compile(r"^(geom|pred)_principal_[A-Za-z0-9_]+_median$")],
    "strata": [re.compile(r"^crit_[A-Za-z0-9_]+__(n_pass|n_eval|pass_rate)$"),
               re.compile(r"^(geom|pred)_[A-Za-z0-9_]+__(median|min|max)$")],
    "predictions": [re.compile(r"^geom_[A-Za-z0-9_]+$")],
}


def is_documented(table: str, name: str) -> bool:
    if name in column_index(table):
        return True
    return any(p.match(name) for p in _PATTERN_RES.get(table, []))


def has_known_prefix(name: str) -> bool:
    return name.startswith(PREFIXES)


# --------------------------------------------------------------------------------------------- dtype coercion

_TRUE = {"true", "t", "1", "yes", "y"}
_FALSE = {"false", "f", "0", "no", "n"}


# text spellings of "no value" that writers of TSV/CSV tables emit for NaN/None; in numeric and boolean columns they are explicit nulls
# (never 0/False). They are NOT applied to free-text `str` columns.
NULL_TEXT = frozenset({"", "nan", "na", "n/a", "null", "none", "<na>"})


def _null_text(v: Any) -> Any:
    return None if (isinstance(v, str) and v.strip().lower() in NULL_TEXT) else v


def _to_bool(v: Any) -> Any:
    import pandas as pd

    if v is None or (isinstance(v, float) and v != v) or v is pd.NA:
        return pd.NA
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    s = str(v).strip().lower()
    if s in NULL_TEXT:
        return pd.NA
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    raise ValueError(f"cannot parse boolean from {v!r}")


def _is_missing(v: Any) -> bool:
    import pandas as pd

    return v is None or v is pd.NA or (isinstance(v, float) and v != v)


def _to_json_text(v: Any) -> Any:
    if _is_missing(v):
        return None
    if isinstance(v, str):
        if v == "":
            return None
        json.loads(v)  # raises ValueError (JSONDecodeError) if the text is not valid JSON
        return v
    return json.dumps(v, sort_keys=True, separators=(",", ":"), default=_json_default)


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, (set, frozenset, tuple)):
        return sorted(o) if isinstance(o, (set, frozenset)) else list(o)
    return str(o)


def coerce_series(s: Any, dtype: str, column: str = "") -> Any:
    """Coerce a pandas Series to the schema dtype with explicit nulls (empty string/NaN -> missing)."""
    import pandas as pd

    try:
        if dtype == "str":
            return s.map(lambda v: None if _is_missing(v) or v == "" else str(v)).astype("str")
        if dtype == "json":
            return s.map(_to_json_text).astype("str")
        if dtype == "int":
            num = pd.to_numeric(s.map(_null_text), errors="raise")
            if (num.dropna() % 1 != 0).any():
                raise ValueError("non-integer values")
            return num.astype("Int64")
        if dtype == "float":
            return pd.to_numeric(s.map(_null_text), errors="raise").astype("float64")
        if dtype == "bool":
            return pd.Series([_to_bool(v) for v in s], index=s.index, dtype="boolean")
    except (ValueError, TypeError) as e:
        bad = _first_bad(s, dtype)
        raise ValueError(f"column {column!r}: cannot coerce to {dtype} ({e}); first offending value: {bad!r}") from e
    raise ValueError(f"unknown dtype {dtype}")


def _first_bad(s: Any, dtype: str) -> Any:
    for v in s:
        try:
            if _is_missing(v) or (isinstance(v, str) and v.strip().lower() in NULL_TEXT and dtype != "json"):
                continue
            if dtype == "int":
                if float(v) % 1 != 0:
                    return v
            elif dtype == "float":
                float(v)
            elif dtype == "bool":
                _to_bool(v)
            elif dtype == "json":
                _to_json_text(v)
        except (ValueError, TypeError):
            return v
    return None


def coerce_frame(df: Any, table: str, *, infer_unknown: bool = True) -> Any:
    """Coerce known columns of ``df`` to the table's dtypes; try numeric inference for undocumented columns."""
    import pandas as pd

    idx = column_index(table)
    out = df.copy()
    for col in list(out.columns):
        spec = idx.get(col)
        if spec is not None:
            out[col] = coerce_series(out[col], spec.dtype, col)
        elif infer_unknown and out[col].dtype in ("object", "str", "string"):
            num = pd.to_numeric(out[col].map(lambda v: None if (isinstance(v, str) and v.strip() == "") else v), errors="coerce")
            nonnull = out[col].notna() & (out[col].astype(str) != "")
            if nonnull.any() and num[nonnull].notna().all():
                out[col] = num.astype("float64") if (num.dropna() % 1 != 0).any() else num.astype("Int64")
    return out


def empty_frame(table: str) -> Any:
    """Zero-row frame carrying the table's literal columns with the right dtypes (header-only; never presented as data)."""
    import pandas as pd

    cols = literal_columns(table)
    data = {c.name: pd.Series([], dtype={"str": "str", "json": "str", "int": "Int64", "float": "float64", "bool": "boolean"}[c.dtype])
            for c in cols}
    return pd.DataFrame(data)


# --------------------------------------------------------------------------------------------- schema.json


def schema_dict() -> dict[str, Any]:
    tables = {}
    for name, cols in TABLES.items():
        tables[name] = {
            "n_columns": len(cols),
            "columns": [c.as_dict() for c in cols],
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "description": "Column dictionaries for the GLP1R candidate ledger. Computational predictions and screening measurements only; "
                       "no column holds an experimental result.",
        "prefixes": list(PREFIXES),
        "dtypes": list(DTYPES),
        "vocabularies": {k: list(v) for k, v in VOCAB.items()},
        "family_codes": FAMILY_CODES,
        "identifier_formats": {
            "cand_id": "G1R-<family_code>-<seq_hash12>",
            "lineage_id": "<run_id>/<task_id>/d<design_index>",
            "run_id": "<yyyymmdd>_<stage>_<nnn>",
            "task_id": "<recipe_id>_s<seed>_<k>",
            "prediction_id": "<cand_id>__<predictor>__<model_id>__<terminal_scenario>__<template_mode>__s<seed>",
        },
        "stratum": {
            "contract_keys": list(STRATUM_KEYS),
            "keys_used_for_aggregation": list(STRATUM_KEYS_WITH_PREDICTOR),
            "rule": "Replicates are aggregated only within a stratum. Strata are never pooled across receptor states, constructs, terminal "
                    "scenarios, template modes (assisted vs independent) or predictors.",
        },
        "ranked_csv_columns": list(RANKED_CSV_COLUMNS),
        "readiness_keys": READINESS_KEYS,
        "tables": tables,
        "storage_notes": {
            "candidates": "ledger/candidates.parquet (+ .tsv mirror): one wide row per cand_id",
            "designs": "ledger/designs.parquet: one row per design record (lineage_id, cand_id)",
            "lineages": "ledger/lineages.parquet: one row per lineage_id (backbone/trajectory)",
            "predictions": "ledger/predictions.parquet: one row per prediction_id",
            "strata": "ledger/strata.parquet: replicate aggregates per candidate x stratum (written by `glp1r rank`)",
            "rejections": "ledger/rejections.tsv",
            "task_status": "ledger/task_status.tsv",
            "missingness": "empty string in TSV, JSON null, NaN/NA in parquet; never 0/False for 'not measured'",
        },
    }


def write_schema(path: str | Path | None = None, layout: Layout | None = None) -> Path:
    lay = layout or Layout.default()
    p = Path(path) if path else lay.ledger / "schema.json"
    common.atomic_write_json(p, schema_dict())
    return p


EXPERIMENTAL_NAME_RE = re.compile(r"(?i)(^|_)(kd|ec50|ic50|emax|affinity|potency|efficacy|k_?on|k_?off|measured_activity|binding_measured)(_|$)")

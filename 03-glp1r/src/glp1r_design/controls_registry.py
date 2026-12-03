"""Registry of verified reference ("control") molecules and constructed geometry fixtures for the GLP1R campaign.

What lives here
  * ``data/processed/controls/controls.json``  - curated, source-backed records of known GLP1R ligands (identity, termini,
    modifications, literature class/values, structural references, per-backend representability).
  * ``data/processed/controls/fixtures.json``  - definitions (not coordinates) of constructed analysis fixtures.
  * helpers to load/validate them, to select controls per backend, and a hard guard (:func:`assert_not_control`) that
    export code calls so a control or a near copy of one can never enter a submission file.

Design rules
  * A literature label (agonist / antagonist / ...) belongs to a *specific chemical form*. ``can_inherit_label`` is true for a
    backend only if every chemistry feature of the molecule is carried by the backend's *default* input convention. A chemistry
    that the input can express but whose effect on predictions has not been verified is NOT enough
    (status ``expressible_unverified_output``); an approximation (e.g. dropping a C-terminal amide) never inherits a label.
  * Literature values are copied from the cited sources and are never measured here.
  * Controls and fixtures are never exported; the match thresholds in ``match_guard`` are screening conventions.
"""
from __future__ import annotations

import argparse
import copy
import functools
import gzip
import hashlib
import html
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import paths
from .common import CANONICAL_AA, seq_hash

# ---------------------------------------------------------------------------------------------- locations / vocabularies

CONTROLS_DIR = paths.PROCESSED / "controls"
CONTROLS_JSON = CONTROLS_DIR / "controls.json"
CONTROLS_FASTA = CONTROLS_DIR / "controls.fasta"
FIXTURES_JSON = CONTROLS_DIR / "fixtures.json"
SOURCES_DIR = CONTROLS_DIR / "sources"

SCHEMA_VERSION = "1.0"
BACKENDS: tuple[str, ...] = ("boltz2", "boltzgen", "af2_multimer_colabdesign")

# vocabulary of the functional class at human GLP1R (literature-derived, system dependent; see per-control notes)
FUNCTIONAL_CLASSES: tuple[str, ...] = (
    "full_agonist", "partial_agonist", "biased_agonist", "agonist_unspecified_efficacy", "antagonist", "inactive",
)
ROLES: tuple[str, ...] = (
    "reference_agonist", "reference_antagonist", "weak_or_low_affinity_ligand", "biased_ligand",
    "documented_partial_agonist", "reference_only_noncanonical",
)
TIERS: tuple[str, ...] = ("core", "extended", "reference_only")
EVIDENCE_LEVELS: tuple[str, ...] = (
    "human_receptor_direct", "other_species_or_indirect", "regulatory_label", "structural_paper_only",
)
LABEL_CONFIDENCE: tuple[str, ...] = ("high", "medium", "low")

# chemistry features a control can carry; capability statuses are ordered from best to worst
CHEMISTRY_FEATURES: tuple[str, ...] = (
    "free_n_terminus_amine", "free_c_terminus_carboxylate", "c_terminal_amide", "n_terminal_acyl", "aib",
    "d_amino_acid", "beta_amino_acid", "other_noncanonical_residue", "lipidation_acylation", "other_modification",
)
DEFAULT_CONVENTION_FEATURES: frozenset[str] = frozenset({"free_n_terminus_amine", "free_c_terminus_carboxylate"})
CAPABILITY_STATUSES: tuple[str, ...] = (
    "default_convention", "verified_faithful", "expressible_unverified_output", "unverified", "approximate_only",
    "not_expressible",
)
_STATUS_RANK = {"default_convention": 0, "verified_faithful": 0.5, "expressible_unverified_output": 1, "unverified": 2,
                "approximate_only": 3, "not_expressible": 4}
INHERITING_STATUSES: frozenset[str] = frozenset({"default_convention", "verified_faithful"})

N_TERMINUS_FORMS = {"free_amine": "free_n_terminus_amine", "acetyl": "n_terminal_acyl"}
C_TERMINUS_FORMS = {"carboxylate": "free_c_terminus_carboxylate", "amide": "c_terminal_amide"}
RESIDUE_CATEGORY_FEATURE = {"aib": "aib", "d_amino_acid": "d_amino_acid", "beta_amino_acid": "beta_amino_acid",
                            "other_noncanonical_residue": "other_noncanonical_residue"}
MODIFICATION_CATEGORY_FEATURE = {"lipidation_acylation": "lipidation_acylation", "other_modification": "other_modification"}

CONTROL_ID_RE = re.compile(r"^CTRL-[A-Z0-9]+(?:-[A-Z0-9]+)*$")
FIXTURE_ID_RE = re.compile(r"^FIX-[A-Z0-9]+(?:-[A-Z0-9]+)*$")
CAND_ID_RE = re.compile(r"^G1R-(PEP1|PEP2|CMP|EXP)-([0-9a-f]{12})$")
PDB_ID_RE = re.compile(r"^[0-9][A-Z0-9]{3}$")
LITERATURE_LABEL = "literature value, not measured here"
FIXTURE_LABEL = "constructed analysis fixtures, not experimentally measured nonbinders"
_COORDINATE_KEYS = {"coords", "coordinates", "xyz", "atoms", "atom_site", "pdb", "mmcif"}

# how well the terminal chemistry of the *experimentally characterised* molecule is known. Only these values allow label inheritance;
# 'inferred' / 'assumed' (e.g. amide inferred from the synthesis resin, or taken from the parent peptide) and 'unverified' block it.
TERMINUS_VERIFICATION: tuple[str, ...] = ("verified", "assumed_unmodified", "inferred", "assumed", "unverified")
VERIFIED_FOR_INHERITANCE: frozenset[str] = frozenset({"verified", "assumed_unmodified"})
SEQ_SOURCE_TYPES: tuple[str, ...] = ("uniprot_range", "uniprot_derived", "pdb_entity", "pubchem_synonym", "dailymed_text_sequence", "text_contains")
THREE_TO_ONE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L",
                "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
_STD_RESNAMES = frozenset(k.upper() for k in THREE_TO_ONE)


class ControlViolation(ValueError):
    """Raised by :func:`assert_not_control` when a sequence/identifier is (or is a near copy of) a control or fixture."""

    def __init__(self, message: str, matches: Sequence["ControlMatch"] = ()):
        super().__init__(message)
        self.matches = list(matches)


@dataclass(frozen=True)
class Issue:
    """One validation finding. ``severity`` is ``error`` (registry unusable) or ``warning``."""

    code: str
    message: str
    control_id: str | None = None
    severity: str = "error"

    def __str__(self) -> str:  # pragma: no cover - formatting only
        where = f"[{self.control_id}] " if self.control_id else ""
        return f"{self.severity.upper()} {self.code}: {where}{self.message}"


# ---------------------------------------------------------------------------------------------- loading


def load_document(path: str | Path | None = None) -> dict:
    """Return the whole ``controls.json`` document (a fresh dict; safe to mutate)."""
    p = Path(path) if path is not None else CONTROLS_JSON
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_controls(path: str | Path | None = None) -> list[dict]:
    """Return the list of control records (fresh copies)."""
    return list(load_document(path)["controls"])


def get_control(control_id: str, path: str | Path | None = None) -> dict:
    for c in load_controls(path):
        if c["control_id"] == control_id:
            return c
    raise KeyError(f"unknown control id: {control_id}")


def load_fixtures(path: str | Path | None = None) -> dict:
    p = Path(path) if path is not None else FIXTURES_JSON
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def fixture_ids(fixtures: Mapping[str, Any] | None = None) -> list[str]:
    fx = fixtures if fixtures is not None else load_fixtures()
    return [f["fixture_id"] for f in fx.get("fixtures", [])]


# ---------------------------------------------------------------------------------------------- chemistry logic


def derive_chemistry_features(control: Mapping[str, Any]) -> set[str]:
    """Chemistry features implied by the termini, non-canonical residues and modifications of a control record."""
    feats: set[str] = set()
    n_form = (control.get("n_terminus") or {}).get("form")
    c_form = (control.get("c_terminus") or {}).get("form")
    if n_form in N_TERMINUS_FORMS:
        feats.add(N_TERMINUS_FORMS[n_form])
    if c_form in C_TERMINUS_FORMS:
        feats.add(C_TERMINUS_FORMS[c_form])
    for r in control.get("noncanonical_residues") or []:
        f = RESIDUE_CATEGORY_FEATURE.get(r.get("category"))
        if f:
            feats.add(f)
    for m in control.get("modifications") or []:
        f = MODIFICATION_CATEGORY_FEATURE.get(m.get("category"))
        if f:
            feats.add(f)
    return feats


def worst_status(statuses: Iterable[str]) -> str:
    """Least favourable capability status (``default_convention`` when there is nothing to represent)."""
    worst = "default_convention"
    for s in statuses:
        if _STATUS_RANK[s] > _STATUS_RANK[worst]:
            worst = s
    return worst


def expected_backend_status(control: Mapping[str, Any], backend_caps: Mapping[str, Any]) -> tuple[str, dict[str, str]]:
    """(worst status, per-feature status) of a control on one backend, from that backend's capability table."""
    per_feature: dict[str, str] = {}
    for f in sorted(derive_chemistry_features(control)):
        cap = (backend_caps.get("features") or {}).get(f)
        per_feature[f] = cap["status"] if cap and cap.get("status") in _STATUS_RANK else "unverified"
    return worst_status(per_feature.values()), per_feature


def label_inheritance_blockers(control: Mapping[str, Any]) -> list[str]:
    """Reasons (independent of the backend) why an experimental label cannot be inherited: the terminal chemistry of the
    experimentally characterised molecule is only inferred/assumed/unverified."""
    out: list[str] = []
    for key in ("n_terminus", "c_terminus"):
        t = control.get(key) or {}
        if t.get("verification") not in VERIFIED_FOR_INHERITANCE:
            out.append(f"{key} form '{t.get('form')}' is '{t.get('verification')}' (not verified for the experimentally characterised molecule)")
    return out


def expected_can_inherit(control: Mapping[str, Any], backend_caps: Mapping[str, Any]) -> bool:
    """True only if every chemistry feature is carried by the backend's default convention (or verified faithful) AND the
    termini of the characterised molecule are verified (:func:`label_inheritance_blockers`)."""
    status, _ = expected_backend_status(control, backend_caps)
    return status in INHERITING_STATUSES and not label_inheritance_blockers(control)


# ---------------------------------------------------------------------------------------------- validation


def _as_document(source: Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path | None) -> dict:
    if source is None or isinstance(source, (str, Path)):
        return load_document(source)
    if isinstance(source, Mapping):
        return dict(source)
    doc = load_document()  # a bare list of controls: reuse the on-disk capability table / sources
    doc["controls"] = [dict(c) for c in source]
    return doc


def validate_controls(
    source: Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path | None = None,
    *,
    check_snapshots: bool = True,
    check_fasta: bool = False,
) -> list[Issue]:
    """Validate the registry. Returns a list of :class:`Issue` (no ``error`` issue = usable).

    ``source`` may be ``None`` (the on-disk document), a path, a document dict, or a list of control dicts (capability table
    and sources then come from disk). Checks (codes): DUPLICATE_ID, BAD_ID_FORMAT, MISSING_FIELD, NONCANONICAL_IN_CANONICAL_FIELD,
    LENGTH_MISMATCH, SOURCE_MISSING, SOURCE_UNRESOLVED, SOURCE_SEQUENCE_MISMATCH, TERMINUS_INVALID, FEATURES_MISMATCH,
    NONCANONICAL_LIST_INCONSISTENT, CLASS_INVALID, CLASS_EVIDENCE_MISSING, LITERATURE_VALUE_INCOMPLETE,
    REPRESENTABILITY_MISSING, REPRESENTABILITY_STATUS_MISMATCH, LABEL_INHERITANCE_UNSUPPORTED, LABEL_INHERITANCE_NO_REASON,
    STRUCT_REF_INVALID, EXPORT_POLICY, FASTA_MISMATCH.
    """
    doc = _as_document(source)
    issues: list[Issue] = []
    caps = doc.get("backend_capabilities") or {}
    sources = doc.get("sources") or {}
    controls = doc.get("controls") or []
    if not controls:
        issues.append(Issue("MISSING_FIELD", "document has no controls"))
    for b in BACKENDS:
        if b not in caps:
            issues.append(Issue("REPRESENTABILITY_MISSING", f"backend_capabilities lacks '{b}'"))
        else:
            for f, cap in (caps[b].get("features") or {}).items():
                if f not in CHEMISTRY_FEATURES:
                    issues.append(Issue("MISSING_FIELD", f"backend '{b}' capability for unknown feature '{f}'", severity="warning"))
                if cap.get("status") not in _STATUS_RANK:
                    issues.append(Issue("REPRESENTABILITY_STATUS_MISMATCH", f"backend '{b}' feature '{f}' has invalid status {cap.get('status')!r}"))

    seen: set[str] = set()
    for c in controls:
        cid = c.get("control_id")
        if not isinstance(cid, str) or not CONTROL_ID_RE.match(cid):
            issues.append(Issue("BAD_ID_FORMAT", f"control_id {cid!r} must match {CONTROL_ID_RE.pattern}", cid if isinstance(cid, str) else None))
            cid = cid if isinstance(cid, str) else None
        elif cid in seen:
            issues.append(Issue("DUPLICATE_ID", f"duplicate control_id {cid}", cid))
        else:
            seen.add(cid)
        issues.extend(_validate_one(c, cid, caps, sources, check_snapshots=check_snapshots, doc_citations=doc.get("citations") or {}))
    if check_fasta and CONTROLS_FASTA.exists():
        issues.extend(_validate_fasta(controls))
    return issues


def _validate_one(c: Mapping[str, Any], cid: str | None, caps: Mapping[str, Any], sources: Mapping[str, Any],
                  *, check_snapshots: bool, doc_citations: Mapping[str, Any] | None = None) -> list[Issue]:
    out: list[Issue] = []

    def err(code: str, msg: str, severity: str = "error") -> None:
        out.append(Issue(code, msg, cid, severity))

    for key in ("name", "sequence_canonical", "n_terminus", "c_terminus", "functional_class", "sequence_source",
                "representability", "can_inherit_label", "export_policy", "chemistry_features", "tier", "role"):
        if key not in c:
            err("MISSING_FIELD", f"missing field '{key}'")
    seq = c.get("sequence_canonical")
    if isinstance(seq, str):
        bad = sorted(set(seq) - CANONICAL_AA)
        if bad or not seq:
            err("NONCANONICAL_IN_CANONICAL_FIELD", f"sequence_canonical contains non-canonical letters {''.join(bad)!r}" if seq else "empty sequence_canonical")
        if c.get("length") != len(seq):
            err("LENGTH_MISMATCH", f"length={c.get('length')} but len(sequence_canonical)={len(seq)}")
    for alt in c.get("alternate_sequences") or []:
        aseq = alt.get("sequence_canonical", "")
        if set(aseq) - CANONICAL_AA or not aseq:
            err("NONCANONICAL_IN_CANONICAL_FIELD", f"alternate sequence {alt.get('alt_id')} has non-canonical letters")
    if c.get("export_policy") != "never_export":
        err("EXPORT_POLICY", "export_policy must be 'never_export' (controls never enter submission exports)")
    if c.get("tier") not in TIERS:
        err("MISSING_FIELD", f"tier {c.get('tier')!r} not in {TIERS}")
    if c.get("role") not in ROLES:
        err("MISSING_FIELD", f"role {c.get('role')!r} not in {ROLES}")

    # termini and non-canonical residue/modification lists must agree with the canonical field and the feature list
    n_form = (c.get("n_terminus") or {}).get("form")
    c_form = (c.get("c_terminus") or {}).get("form")
    if n_form not in N_TERMINUS_FORMS:
        err("TERMINUS_INVALID", f"n_terminus.form {n_form!r} not in {sorted(N_TERMINUS_FORMS)}")
    if c_form not in C_TERMINUS_FORMS:
        err("TERMINUS_INVALID", f"c_terminus.form {c_form!r} not in {sorted(C_TERMINUS_FORMS)}")
    for key in ("n_terminus", "c_terminus"):
        t = c.get(key) or {}
        if t.get("verification") not in TERMINUS_VERIFICATION or not (t.get("basis") or "").strip():
            err("TERMINUS_INVALID", f"{key}.verification must be one of {TERMINUS_VERIFICATION} and {key}.basis must state the evidence")
    n = len(seq) if isinstance(seq, str) else 0
    for r in c.get("noncanonical_residues") or []:
        pos = r.get("position")
        if not isinstance(pos, int) or not 1 <= pos <= n:
            err("NONCANONICAL_LIST_INCONSISTENT", f"noncanonical residue position {pos!r} outside 1..{n}")
            continue
        if r.get("category") not in RESIDUE_CATEGORY_FEATURE:
            err("NONCANONICAL_LIST_INCONSISTENT", f"noncanonical residue category {r.get('category')!r} invalid")
        if isinstance(seq, str) and r.get("parent_letter") != seq[pos - 1]:
            err("NONCANONICAL_LIST_INCONSISTENT", f"parent_letter {r.get('parent_letter')!r} != sequence_canonical[{pos}]={seq[pos-1]!r}")
        if r.get("ccd") is None and not r.get("ccd_status"):
            err("NONCANONICAL_LIST_INCONSISTENT", f"noncanonical residue at {pos} has neither ccd code nor ccd_status")
    for m in c.get("modifications") or []:
        if m.get("category") not in MODIFICATION_CATEGORY_FEATURE:
            err("NONCANONICAL_LIST_INCONSISTENT", f"modification category {m.get('category')!r} invalid")
        mp = m.get("position")
        if mp is not None and (not isinstance(mp, int) or not 1 <= mp <= n):
            err("NONCANONICAL_LIST_INCONSISTENT", f"modification position {mp!r} outside 1..{n}")
    declared = set(c.get("chemistry_features") or [])
    derived = derive_chemistry_features(c)
    if declared != derived:
        err("FEATURES_MISMATCH", f"chemistry_features {sorted(declared)} != features implied by termini/residues/modifications {sorted(derived)}")
    unknown = declared - set(CHEMISTRY_FEATURES)
    if unknown:
        err("FEATURES_MISMATCH", f"unknown chemistry features {sorted(unknown)}")

    # sources and literature
    ss = c.get("sequence_source") or {}
    if not ss or not ss.get("source_key"):
        err("SOURCE_MISSING", "sequence_source with source_key is required (identity must be traceable)")
    elif isinstance(seq, str):
        for code, msg in check_sequence_source(seq, ss, sources, check_snapshots=check_snapshots):
            err(code, msg)
    for i, x in enumerate(c.get("sequence_source_cross_checks") or []):
        if isinstance(seq, str):
            for code, msg in check_sequence_source(seq, x, sources, check_snapshots=check_snapshots):
                err(code, f"cross-check {i}: {msg}")
    for alt in c.get("alternate_sequences") or []:
        asrc = alt.get("sequence_source")
        if not asrc:
            err("SOURCE_MISSING", f"alternate sequence {alt.get('alt_id')} has no sequence_source")
        elif isinstance(alt.get("sequence_canonical"), str):
            for code, msg in check_sequence_source(alt["sequence_canonical"], asrc, sources, check_snapshots=check_snapshots):
                err(code, f"alternate {alt.get('alt_id')}: {msg}")
    citations = doc_citations if doc_citations is not None else {}

    def resolves(key: str | None) -> bool:
        return bool(key) and (key in citations or key in sources)

    cls = c.get("functional_class")
    if cls not in FUNCTIONAL_CLASSES:
        err("CLASS_INVALID", f"functional_class {cls!r} not in {FUNCTIONAL_CLASSES}")
    ev = c.get("functional_class_evidence") or []
    if not ev or any(not e.get("citation_key") or not e.get("evidence_level") for e in ev):
        err("CLASS_EVIDENCE_MISSING", "functional_class needs >=1 evidence entry with citation_key and evidence_level")
    for e in ev:
        if e.get("evidence_level") not in EVIDENCE_LEVELS:
            err("CLASS_EVIDENCE_MISSING", f"evidence_level {e.get('evidence_level')!r} invalid")
        if e.get("citation_key") and not resolves(e.get("citation_key")):
            err("CITATION_UNRESOLVED", f"functional_class_evidence citation {e.get('citation_key')!r} is neither in citations nor in sources")
    if c.get("functional_class_confidence") not in LABEL_CONFIDENCE:
        err("CLASS_INVALID", f"functional_class_confidence {c.get('functional_class_confidence')!r} not in {LABEL_CONFIDENCE}")
    for v in c.get("literature_values") or []:
        missing = [k for k in ("quantity", "value_text", "citation_key", "system", "locator") if not v.get(k)]
        if missing or v.get("label") != LITERATURE_LABEL:
            err("LITERATURE_VALUE_INCOMPLETE", f"literature value {v.get('quantity')!r}: missing {missing}; label must be {LITERATURE_LABEL!r}")
        if v.get("citation_key") and not resolves(v.get("citation_key")):
            err("CITATION_UNRESOLVED", f"literature value {v.get('quantity')!r}: citation {v.get('citation_key')!r} not resolvable")
        if v.get("verify_tokens") and v.get("evidence_source_key") not in sources:
            err("SOURCE_UNRESOLVED", f"literature value {v.get('quantity')!r}: verify_tokens given but evidence_source_key {v.get('evidence_source_key')!r} is not a source")
    for ref in c.get("structural_references") or []:
        out.extend(_validate_structref(ref, cid, n, sources, seq if isinstance(seq, str) else "", resolves))

    # representability / label inheritance
    rep = c.get("representability") or {}
    inh = c.get("can_inherit_label") or {}
    for b in BACKENDS:
        if b not in rep or b not in inh:
            err("REPRESENTABILITY_MISSING", f"representability/can_inherit_label missing for backend '{b}'")
            continue
        r = rep[b]
        if r.get("status") not in _STATUS_RANK:
            err("REPRESENTABILITY_STATUS_MISMATCH", f"backend {b}: invalid status {r.get('status')!r}")
            continue
        if b in caps:
            exp_status, per_feature = expected_backend_status(c, caps[b])
            if r["status"] != exp_status:
                err("REPRESENTABILITY_STATUS_MISMATCH", f"backend {b}: declared status {r['status']!r} but capability table implies {exp_status!r} ({per_feature})")
            if inh[b] is True and not expected_can_inherit(c, caps[b]):
                why = label_inheritance_blockers(c) or f"chemistry {per_feature} is not carried by the default convention / a verified route"
                err("LABEL_INHERITANCE_UNSUPPORTED", f"backend {b}: can_inherit_label=true but {why}")
        if inh[b] is True and r["status"] not in INHERITING_STATUSES:
            err("LABEL_INHERITANCE_UNSUPPORTED", f"backend {b}: can_inherit_label=true with representability status {r['status']!r}")
        if not isinstance(inh[b], bool):
            err("LABEL_INHERITANCE_NO_REASON", f"backend {b}: can_inherit_label must be a boolean")
        if not (r.get("can_inherit_reason") or "").strip():
            err("LABEL_INHERITANCE_NO_REASON", f"backend {b}: can_inherit_reason is required for true and false alike")
        if r.get("can_inherit_label") is not None and r.get("can_inherit_label") != inh[b]:
            err("LABEL_INHERITANCE_UNSUPPORTED", f"backend {b}: representability.can_inherit_label disagrees with can_inherit_label")
    return out


def _validate_structref(ref: Mapping[str, Any], cid: str | None, n_res: int, sources: Mapping[str, Any] | None = None, seq: str = "",
                        resolves: Any = None) -> list[Issue]:
    out: list[Issue] = []
    pdb = ref.get("pdb_id", "")
    if not PDB_ID_RE.match(pdb or ""):
        out.append(Issue("STRUCT_REF_INVALID", f"bad pdb_id {pdb!r}", cid))
        return out
    if sources is not None and ref.get("source_key") not in sources:
        out.append(Issue("SOURCE_UNRESOLVED", f"{pdb}: structural reference source_key {ref.get('source_key')!r} not in sources", cid))
    if resolves is not None and ref.get("primary_citation") and not resolves(ref["primary_citation"]):
        out.append(Issue("CITATION_UNRESOLVED", f"{pdb}: primary_citation {ref['primary_citation']!r} not resolvable", cid))
    can = ((ref.get("peptide") or {}).get("seqres_canonical_one_letter") or "").rstrip("X")
    if seq and can and can != seq:
        out.append(Issue("STRUCT_REF_INVALID", f"{pdb}: peptide entity canonical sequence differs from the control's sequence_canonical", cid))
    pep = ref.get("peptide") or {}
    for k in ("auth_asym_id", "label_asym_id", "auth_residue_range", "observed_auth_runs", "file_sha256"):
        if pep.get(k) in (None, "", []) and k != "observed_auth_runs":
            out.append(Issue("STRUCT_REF_INVALID", f"{pdb}: peptide.{k} missing (must be verified from the file)", cid))
    rng = pep.get("auth_residue_range")
    if isinstance(rng, list) and len(rng) == 2:
        if rng[0] > rng[1]:
            out.append(Issue("STRUCT_REF_INVALID", f"{pdb}: auth_residue_range {rng} is reversed", cid))
        for a, b in pep.get("observed_auth_runs") or []:
            if a < rng[0] or b > rng[1] or a > b:
                out.append(Issue("STRUCT_REF_INVALID", f"{pdb}: observed run {[a, b]} outside {rng}", cid))
    return out


def _read_fasta(path: Path) -> dict[str, str]:
    recs: dict[str, str] = {}
    cur: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            cur = line[1:].split()[0].split("|")[0]
            recs[cur] = ""
        elif cur is not None:
            recs[cur] += line.strip()
    return recs


def _validate_fasta(controls: Sequence[Mapping[str, Any]]) -> list[Issue]:
    out: list[Issue] = []
    recs = _read_fasta(CONTROLS_FASTA)
    for c in controls:
        cid = c.get("control_id")
        if cid not in recs:
            out.append(Issue("FASTA_MISMATCH", "control missing from controls.fasta", cid))
        elif recs[cid] != c.get("sequence_canonical"):
            out.append(Issue("FASTA_MISMATCH", "controls.fasta sequence differs from controls.json", cid))
    return out


def require_valid_controls(**kw: Any) -> None:
    """Raise ``ValueError`` listing every error-level issue (warnings are ignored)."""
    errs = [i for i in validate_controls(**kw) if i.severity == "error"]
    if errs:
        raise ValueError("controls registry invalid:\n" + "\n".join(str(i) for i in errs))


# ---------------------------------------------------------------------------------------------- primary-source readers / verification


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@functools.lru_cache(maxsize=64)
def _snapshot_original_bytes(snapshot: str, encoding: str) -> bytes | None:
    p = CONTROLS_DIR / snapshot
    if not p.exists():
        return None
    raw = p.read_bytes()
    return gzip.decompress(raw) if encoding == "gzip" else raw


def source_original_bytes(src: Mapping[str, Any]) -> bytes | None:
    """Bytes of the ORIGINAL download of a source (None if no snapshot is stored)."""
    if not src.get("snapshot"):
        return None
    return _snapshot_original_bytes(src["snapshot"], src.get("snapshot_encoding", "identity"))


@functools.lru_cache(maxsize=64)
def _compact_text(snapshot: str, encoding: str) -> str | None:
    raw = _snapshot_original_bytes(snapshot, encoding)
    if raw is None:
        return None
    txt = raw.decode("utf-8", errors="replace")
    txt = html.unescape(re.sub(r"<[^>]+>", "", txt))
    return re.sub(r"\s+", "", txt)


def source_compact_text(src: Mapping[str, Any]) -> str | None:
    """Text of a source with markup removed and ALL whitespace removed (for exact-token verification)."""
    if not src.get("snapshot"):
        return None
    return _compact_text(src["snapshot"], src.get("snapshot_encoding", "identity"))


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", html.unescape(s))


def _snapshot_sequence(src: Mapping[str, Any]) -> str | None:
    """Sequence stored in a saved UniProt snapshot (None if the snapshot file is not present)."""
    raw = source_original_bytes(src)
    if raw is None:
        return None
    try:
        return json.loads(raw)["sequence"]["value"]
    except (KeyError, json.JSONDecodeError):
        return None


def peptide_chain_facts(block: Any, entity_id: str) -> dict:
    """Facts about one polymer entity of an mmCIF block (``gemmi.cif.Block``), read from the file: SEQRES canonical one-letter string,
    label/auth chain ids, author residue range, observed author-numbered runs, missing residues, non-standard monomers, terminal atoms
    and covalent partners.  Single-chain entities only (asserts)."""
    def tbl(cat: str, cols: list[str]) -> list[dict]:
        t = block.find(cat + ".", cols)
        return [dict(zip(cols, [r[i] for i in range(len(cols))])) for r in t] if t else []

    ent = {r["id"]: r for r in tbl("_entity", ["id", "pdbx_description"])}[entity_id]
    poly = {r["entity_id"]: r for r in tbl("_entity_poly", ["entity_id", "pdbx_seq_one_letter_code_can"])}[entity_id]
    asym = [r["id"] for r in tbl("_struct_asym", ["id", "entity_id"]) if r["entity_id"] == entity_id]
    if len(asym) != 1:
        raise ValueError(f"entity {entity_id}: expected exactly one asym, found {asym}")
    a = asym[0]
    scheme = [r for r in tbl("_pdbx_poly_seq_scheme", ["asym_id", "seq_id", "mon_id", "pdb_strand_id", "pdb_seq_num"]) if r["asym_id"] == a]
    at = [x for x in tbl("_atom_site", ["label_asym_id", "label_seq_id", "label_atom_id", "auth_asym_id"]) if x["label_asym_id"] == a]
    have = {int(x["label_seq_id"]) for x in at if x["label_seq_id"] not in ("?", ".")}
    auth = sorted({x["auth_asym_id"] for x in at}) or [scheme[0]["pdb_strand_id"]]
    res = [{"label_seq_id": int(r["seq_id"]), "mon_id": r["mon_id"], "auth_seq_id": int(r["pdb_seq_num"])} for r in scheme]
    obs = sorted(r["auth_seq_id"] for r in res if r["label_seq_id"] in have)
    runs: list[list[int]] = []
    for nn in obs:
        if runs and nn == runs[-1][1] + 1:
            runs[-1][1] = nn
        else:
            runs.append([nn, nn])
    last = res[-1]
    last_atoms = {x["label_atom_id"] for x in at if x["label_seq_id"] == str(last["label_seq_id"])}
    conn = tbl("_struct_conn", ["conn_type_id", "ptnr1_label_asym_id", "ptnr1_label_comp_id", "ptnr1_label_seq_id", "ptnr1_label_atom_id",
                                "ptnr2_label_asym_id", "ptnr2_label_comp_id", "ptnr2_label_atom_id", "pdbx_dist_value"])
    partners = [{"peptide_residue": c["ptnr1_label_comp_id"], "peptide_label_seq_id": int(c["ptnr1_label_seq_id"]), "peptide_atom": c["ptnr1_label_atom_id"],
                 "partner_comp": c["ptnr2_label_comp_id"], "partner_atom": c["ptnr2_label_atom_id"], "distance_A": c["pdbx_dist_value"]}
                for c in conn if c["ptnr1_label_asym_id"] == a and c["conn_type_id"] == "covale" and c["ptnr2_label_asym_id"] != a]
    return {
        "entity_id": entity_id, "entity_description": ent["pdbx_description"].strip("'"), "label_asym_id": a, "auth_asym_id": auth[0],
        "seqres_length": len(res), "seqres_canonical_one_letter": poly["pdbx_seq_one_letter_code_can"].replace("\n", "").strip(";"),
        "auth_residue_range": [res[0]["auth_seq_id"], res[-1]["auth_seq_id"]], "observed_auth_runs": runs,
        "missing_auth_residues": [r["auth_seq_id"] for r in res if r["label_seq_id"] not in have],
        "nonstandard_residues": [{"label_seq_id": r["label_seq_id"], "auth_seq_id": r["auth_seq_id"], "mon_id": r["mon_id"]} for r in res if r["mon_id"] not in _STD_RESNAMES],
        "last_residue": last["mon_id"], "terminal_OXT_modelled": "OXT" in last_atoms,
        "terminal_NH2_residue_in_polymer": any(r["mon_id"] == "NH2" for r in res), "covalent_partners": partners,
    }


@functools.lru_cache(maxsize=128)
def _entity_facts_json(snapshot: str, encoding: str, entity_id: str) -> str:
    import gemmi
    raw = _snapshot_original_bytes(snapshot, encoding)
    if raw is None:
        raise FileNotFoundError(snapshot)
    return json.dumps(peptide_chain_facts(gemmi.cif.read_string(raw.decode("utf-8")).sole_block(), entity_id))


def stored_entity_facts(src: Mapping[str, Any], entity_id: str) -> dict:
    """:func:`peptide_chain_facts` of a stored PDB snapshot (cached; returns a fresh dict)."""
    return json.loads(_entity_facts_json(src["snapshot"], src.get("snapshot_encoding", "identity"), str(entity_id)))


def read_structure_block(src: Mapping[str, Any]) -> Any:
    """``gemmi.cif.Block`` of a stored PDB snapshot (gemmi is imported lazily)."""
    import gemmi
    raw = source_original_bytes(src)
    if raw is None:
        raise FileNotFoundError(f"no snapshot stored for {src.get('accession')}")
    return gemmi.cif.read_string(raw.decode("utf-8")).sole_block()


def check_sequence_source(seq: str, spec: Mapping[str, Any], sources: Mapping[str, Any], *, check_snapshots: bool = True) -> list[tuple[str, str]]:
    """Check that ``seq`` (canonical letters) is what ``spec`` says it is.  Returns [(issue_code, message)].

    spec types: uniprot_range {range}; uniprot_derived {range, substitutions[{position (1-based within the range), from, to}]};
    pdb_entity {entity_id} (compared with SEQRES one-letter canonical codes, a trailing 'X' = NH2 residue is ignored);
    pubchem_synonym (a synonym 'H-<ONELETTER>-NH2'); dailymed_text_sequence {expected_text} (three-letter chain in the label, also compared
    with seq); text_contains {expected_text}.  Without a stored snapshot, or with check_snapshots=False, only the static part is checked."""
    out: list[tuple[str, str]] = []
    key, typ = spec.get("source_key"), spec.get("type")
    if key not in sources:
        return [("SOURCE_UNRESOLVED", f"sequence source_key {key!r} not defined in sources")]
    src = sources[key]
    for k in ("retrieved_utc", "sha256"):
        if not src.get(k):
            out.append(("SOURCE_UNRESOLVED", f"source {key!r} lacks {k}"))
    if typ not in SEQ_SOURCE_TYPES:
        return out + [("SOURCE_MISSING", f"sequence source type {typ!r} not in {SEQ_SOURCE_TYPES}")]
    rng = spec.get("range")
    if typ in ("uniprot_range", "uniprot_derived"):
        if not (isinstance(rng, list) and len(rng) == 2 and 1 <= rng[0] <= rng[1]):
            return out + [("SOURCE_MISSING", f"{typ} needs range [start, end]; got {rng!r}")]
        span = rng[1] - rng[0] + 1
        if span != len(seq):
            return out + [("SOURCE_SEQUENCE_MISMATCH", f"UniProt range {rng} spans {span} residues but the sequence has {len(seq)}")]
    if not check_snapshots:
        return out
    if typ in ("uniprot_range", "uniprot_derived"):
        snap = _snapshot_sequence(src)
        if snap is None:
            return out
        base = list(snap[rng[0] - 1: rng[1]])
        for s in spec.get("substitutions") or []:
            pos = s.get("position")
            if not isinstance(pos, int) or not 1 <= pos <= len(base) or base[pos - 1] != s.get("from"):
                out.append(("SOURCE_SEQUENCE_MISMATCH", f"substitution {s} does not match {src.get('accession')}[{rng[0]}:{rng[1]}]"))
                return out
            base[pos - 1] = s.get("to")
        if "".join(base) != seq:
            out.append(("SOURCE_SEQUENCE_MISMATCH", f"sequence differs from {src.get('accession')}[{rng[0]}:{rng[1]}]" + (" with the stated substitutions" if spec.get("substitutions") else "") + " of the saved snapshot"))
    elif typ == "pdb_entity":
        if source_original_bytes(src) is None:
            return out
        try:
            facts = stored_entity_facts(src, str(spec.get("entity_id")))
        except Exception as e:  # noqa: BLE001 - report any parse failure as a data error
            return out + [("SOURCE_SEQUENCE_MISMATCH", f"cannot read entity {spec.get('entity_id')} of {src.get('accession')}: {e}")]
        if facts["seqres_canonical_one_letter"].rstrip("X") != seq:
            out.append(("SOURCE_SEQUENCE_MISMATCH", f"sequence differs from SEQRES of {src.get('accession')} entity {spec.get('entity_id')} ({facts['seqres_canonical_one_letter']})"))
    elif typ == "pubchem_synonym":
        raw = source_original_bytes(src)
        if raw is None:
            return out
        syn = json.loads(raw)["InformationList"]["Information"][0]["Synonym"]
        cands = [m.group(1) for s in syn if (m := re.fullmatch(r"H-([A-Z]+)-NH2", s))]
        if seq not in cands:
            out.append(("SOURCE_SEQUENCE_MISMATCH", f"no PubChem synonym 'H-<seq>-NH2' equals the sequence (found {cands})"))
    elif typ in ("dailymed_text_sequence", "text_contains"):
        text = source_compact_text(src)
        if text is None:
            return out
        exp = spec.get("expected_text") or ""
        if not exp or _compact(exp) not in text:
            out.append(("SOURCE_SEQUENCE_MISMATCH", f"expected_text not found in source {key!r}"))
        if typ == "dailymed_text_sequence":
            toks = [t for t in re.split(r"[-\s]+", exp) if t in THREE_TO_ONE]
            if "".join(THREE_TO_ONE[t] for t in toks) != seq:
                out.append(("SOURCE_SEQUENCE_MISMATCH", "three-letter chain in expected_text does not spell the sequence"))
        elif exp and _compact(exp) != _compact(seq) and seq not in exp:
            out.append(("SOURCE_SEQUENCE_MISMATCH", "text_contains expected_text does not contain the sequence"))
    return out


def deep_verify(source: Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path | None = None) -> list[Issue]:
    """Slow checks against the stored primary-source snapshots (codes: SNAPSHOT_MISSING, SNAPSHOT_HASH, LITERATURE_TOKEN_MISSING,
    STRUCT_REF_MISMATCH).  (1) every snapshot exists and its bytes hash to the recorded sha256 (original and stored); (2) every
    ``verify_tokens`` string of a literature value occurs in its evidence source (whitespace/markup-insensitive); (3) every structural
    reference equals what is read from the stored mmCIF (chain ids, residue ranges, observed runs, non-standard monomers, termini)."""
    doc = _as_document(source)
    sources = doc.get("sources") or {}
    out: list[Issue] = []
    for k, s in sources.items():
        if not s.get("snapshot"):
            continue
        p = CONTROLS_DIR / s["snapshot"]
        if not p.exists():
            out.append(Issue("SNAPSHOT_MISSING", f"source {k}: snapshot {s['snapshot']} not found"))
            continue
        if s.get("snapshot_sha256") and file_sha256(p) != s["snapshot_sha256"]:
            out.append(Issue("SNAPSHOT_HASH", f"source {k}: stored file hash differs from snapshot_sha256"))
        orig = source_original_bytes(s)
        if orig is not None and hashlib.sha256(orig).hexdigest() != s.get("sha256"):
            out.append(Issue("SNAPSHOT_HASH", f"source {k}: original-bytes sha256 differs from the recorded sha256"))
    for c in doc.get("controls") or []:
        cid = c.get("control_id")
        for v in c.get("literature_values") or []:
            toks = v.get("verify_tokens") or []
            src = sources.get(v.get("evidence_source_key"))
            if not toks:
                continue
            text = source_compact_text(src) if src else None
            if text is None:
                out.append(Issue("LITERATURE_TOKEN_MISSING", f"{v.get('quantity')!r}: evidence source has no readable snapshot", cid))
                continue
            for t in toks:
                if _compact(t) not in text:
                    out.append(Issue("LITERATURE_TOKEN_MISSING", f"{v.get('quantity')!r}: token {t!r} not found in {v.get('evidence_source_key')}", cid))
        for ref in c.get("structural_references") or []:
            src = sources.get(ref.get("source_key"))
            if not src or source_original_bytes(src) is None:
                out.append(Issue("STRUCT_REF_MISMATCH", f"{ref.get('pdb_id')}: no stored structure snapshot", cid))
                continue
            try:
                facts = stored_entity_facts(src, str((ref.get("peptide") or {}).get("entity_id")))
            except Exception as e:  # noqa: BLE001
                out.append(Issue("STRUCT_REF_MISMATCH", f"{ref.get('pdb_id')}: cannot read entity: {e}", cid))
                continue
            for k, val in facts.items():
                if (ref.get("peptide") or {}).get(k) != val:
                    out.append(Issue("STRUCT_REF_MISMATCH", f"{ref.get('pdb_id')}: peptide.{k} = {(ref.get('peptide') or {}).get(k)!r} but the stored file gives {val!r}", cid))
            if (ref.get("peptide") or {}).get("file_sha256") != src.get("sha256"):
                out.append(Issue("STRUCT_REF_MISMATCH", f"{ref.get('pdb_id')}: peptide.file_sha256 differs from the source sha256", cid))
    return out


# ---------------------------------------------------------------------------------------------- per-backend views


def controls_for_backend(name: str, *, scope: str = "runnable", path: str | Path | None = None) -> list[dict]:
    """Controls usable on one backend, each annotated with that backend's representability under key ``backend``.

    ``scope``:
      ``exact``     only controls whose label may be inherited on this backend (``can_inherit_label`` true);
      ``runnable``  (default) controls whose chemistry the backend can carry (status default_convention / verified_faithful /
                    expressible_unverified_output) - labels are inherited only where ``backend.can_inherit_label`` is true;
      ``with_approximations``  ``runnable`` plus controls that can only be run as a labelled approximation (status approximate_only,
                    e.g. a plain sequence standing for an amidated peptide) - such runs NEVER inherit the label;
      ``all``       every control, including non-expressible ones (flagged by ``backend.status``).
    """
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; expected one of {BACKENDS}")
    if scope not in {"exact", "runnable", "with_approximations", "all"}:
        raise ValueError("scope must be 'exact', 'runnable', 'with_approximations' or 'all'")
    out: list[dict] = []
    for c in load_controls(path):
        rep = copy.deepcopy(c["representability"][name])
        rep["can_inherit_label"] = bool(c["can_inherit_label"][name])
        status = rep["status"]
        if scope == "exact" and not rep["can_inherit_label"]:
            continue
        if scope == "runnable" and _STATUS_RANK[status] > _STATUS_RANK["expressible_unverified_output"]:
            continue
        if scope == "with_approximations" and _STATUS_RANK[status] > _STATUS_RANK["approximate_only"]:
            continue
        if scope == "with_approximations" and status in ("unverified",):
            continue
        view = copy.deepcopy(c)
        view["backend"] = {"name": name, **rep}
        out.append(view)
    return out


def control_sequences(include_alternates: bool = True, path: str | Path | None = None) -> dict[str, list[str]]:
    """``{control_id: [canonical sequence, alternates...]}`` - what the novelty module cross-checks against."""
    res: dict[str, list[str]] = {}
    for c in load_controls(path):
        seqs = [c["sequence_canonical"]]
        if include_alternates:
            seqs += [a["sequence_canonical"] for a in c.get("alternate_sequences") or []]
        res[c["control_id"]] = seqs
    return res


# ---------------------------------------------------------------------------------------------- hard guard


@dataclass(frozen=True)
class GuardParams:
    """Screening conventions (not evidence-backed constants) for the control/near-copy guard.

    Rationale: a *chance* exact run of >=10 residues, or a local alignment with >=85% identity over >=12 residues, between a
    designed chain and a known GLP1R ligand is vanishingly unlikely; lower tiers are reported as ``review`` for a human.
    """

    hard_identical_run: int = 10
    review_identical_run: int = 7
    hard_local_identity: float = 0.85
    hard_min_identities: int = 12
    hard_cover_identity: float = 0.70
    hard_cover_control_coverage: float = 0.70
    hard_cover_min_identities: int = 15
    review_local_identity: float = 0.50
    review_min_identities: int = 10
    sw_match: int = 2
    sw_mismatch: int = -1
    sw_gap: int = -2

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> "GuardParams":
        mg = {k: v for k, v in (doc.get("match_guard") or {}).items() if k in cls.__dataclass_fields__}
        return cls(**mg)


@dataclass
class ControlMatch:
    control_id: str
    control_name: str
    matched_sequence_id: str
    level: str                      # 'hard' | 'review'
    reasons: list[str] = field(default_factory=list)
    exact: bool = False
    longest_identical_run: int = 0
    local_identities: int = 0
    local_aligned_length: int = 0
    local_identity: float = 0.0
    query_coverage: float = 0.0
    control_coverage: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


def _longest_common_run(a: str, b: str) -> int:
    """Length of the longest identical contiguous stretch shared by a and b."""
    best = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def local_align(q: str, t: str, match: int = 2, mismatch: int = -1, gap: int = -2) -> dict[str, float | int]:
    """Smith-Waterman local alignment (linear gap). Returns identities, aligned length (columns) and coverages."""
    n, m = len(q), len(t)
    if n == 0 or m == 0:
        return {"score": 0, "identities": 0, "aligned_length": 0, "query_coverage": 0.0, "target_coverage": 0.0}
    h = [[0] * (m + 1) for _ in range(n + 1)]
    tb = [[0] * (m + 1) for _ in range(n + 1)]       # 1 diag, 2 up (gap in t), 3 left (gap in q)
    best, bi, bj = 0, 0, 0
    for i in range(1, n + 1):
        qi = q[i - 1]
        hi, hp, ti = h[i], h[i - 1], tb[i]
        for j in range(1, m + 1):
            diag = hp[j - 1] + (match if qi == t[j - 1] else mismatch)
            up = hp[j] + gap
            left = hi[j - 1] + gap
            v = max(0, diag, up, left)
            hi[j] = v
            if v == 0:
                continue
            ti[j] = 1 if v == diag else (2 if v == up else 3)
            if v > best:
                best, bi, bj = v, i, j
    ids = cols = qres = tres = 0
    i, j = bi, bj
    while i > 0 and j > 0 and h[i][j] > 0:
        d = tb[i][j]
        if d == 1:
            ids += q[i - 1] == t[j - 1]
            qres += 1
            tres += 1
            i -= 1
            j -= 1
        elif d == 2:
            qres += 1
            i -= 1
        else:
            tres += 1
            j -= 1
        cols += 1
    return {"score": best, "identities": int(ids), "aligned_length": cols, "query_coverage": qres / n, "target_coverage": tres / m}


def _normalise_sequence(s: str) -> str:
    return re.sub(r"\s+", "", s).upper()


def _classify(seq: str, doc: Mapping[str, Any], params: GuardParams, fast: bool) -> list[ControlMatch]:
    matches: list[ControlMatch] = []
    for c in doc["controls"]:
        variants = [(c["control_id"], c["sequence_canonical"])]
        variants += [(f"{c['control_id']}:{a['alt_id']}", a["sequence_canonical"]) for a in c.get("alternate_sequences") or []]
        for sid, cs in variants:
            reasons: list[str] = []
            level = None
            exact = seq == cs or seq == "M" + cs or cs == "M" + seq
            run = _longest_common_run(seq, cs)
            ident = {"identities": 0, "aligned_length": 0, "query_coverage": 0.0, "target_coverage": 0.0}
            if exact:
                level = "hard"
                reasons.append("identical to a control sequence (also with/without an initiator Met)")
            if run >= params.hard_identical_run:
                level = "hard"
                reasons.append(f"shares an identical contiguous run of {run} residues (>= {params.hard_identical_run})")
            elif run >= params.review_identical_run and level is None:
                level = "review"
                reasons.append(f"shares an identical contiguous run of {run} residues (>= {params.review_identical_run})")
            if not fast or level is None:
                ident = local_align(seq, cs, params.sw_match, params.sw_mismatch, params.sw_gap)
            if ident["aligned_length"]:
                frac = ident["identities"] / ident["aligned_length"]
                if frac >= params.hard_local_identity and ident["identities"] >= params.hard_min_identities:
                    level = "hard"
                    reasons.append(f"local identity {frac:.2f} over {ident['identities']} identical residues")
                elif (frac >= params.hard_cover_identity and ident["target_coverage"] >= params.hard_cover_control_coverage
                      and ident["identities"] >= params.hard_cover_min_identities):
                    level = "hard"
                    reasons.append(f"near-full-length variant: identity {frac:.2f}, control coverage {ident['target_coverage']:.2f}")
                elif frac >= params.review_local_identity and ident["identities"] >= params.review_min_identities and level is None:
                    level = "review"
                    reasons.append(f"local identity {frac:.2f} over {ident['identities']} identical residues")
            if level:
                frac = ident["identities"] / ident["aligned_length"] if ident["aligned_length"] else 0.0
                matches.append(ControlMatch(c["control_id"], c["name"], sid, level, reasons, exact, run, int(ident["identities"]),
                                            int(ident["aligned_length"]), round(frac, 4), round(float(ident["query_coverage"]), 4),
                                            round(float(ident["target_coverage"]), 4)))
    return matches


def check_not_control(sequence_or_id: str, *, params: GuardParams | None = None, fast: bool = False,
                      path: str | Path | None = None) -> list[ControlMatch]:
    """All control / fixture matches for a sequence or identifier (``hard`` and ``review`` levels).

    Identifiers: ``CTRL-...`` (a control id), ``FIX-...`` (reserved fixture namespace) and ``G1R-<fam>-<hash12>`` (a candidate id
    whose sequence hash equals a control sequence hash). Anything else must be a one-letter amino-acid string; other input raises
    ``ValueError`` (the guard fails closed). ``fast=True`` skips alignments once a hard identical-run match is found (bulk screens).
    """
    if not isinstance(sequence_or_id, str) or not sequence_or_id.strip():
        raise ValueError("assert_not_control needs a non-empty sequence or identifier string")
    doc = load_document(path)
    ctrl_by_id = {c["control_id"]: c for c in doc["controls"]}
    s = sequence_or_id.strip()
    up = s.upper()
    if up.startswith("CTRL-") or up.startswith("FIX-"):
        if up in ctrl_by_id:
            c = ctrl_by_id[up]
            return [ControlMatch(up, c["name"], up, "hard", ["identifier is a control id"], exact=True)]
        if up.startswith("FIX-"):
            return [ControlMatch(up, "constructed analysis fixture", up, "hard", ["identifier is in the reserved fixture namespace 'FIX-'"], exact=True)]
        return [ControlMatch(up, "unknown CTRL- identifier", up, "hard", ["identifier uses the reserved control namespace 'CTRL-'"], exact=True)]
    m = CAND_ID_RE.match(s)
    if m:
        h = m.group(2)
        hits = []
        for c in doc["controls"]:
            for sid, cs in [(c["control_id"], c["sequence_canonical"])] + [(f"{c['control_id']}:{a['alt_id']}", a["sequence_canonical"]) for a in c.get("alternate_sequences") or []]:
                if seq_hash(cs) == h:
                    hits.append(ControlMatch(c["control_id"], c["name"], sid, "hard", ["candidate id hash equals the hash of a control sequence"], exact=True))
        return hits
    seq = _normalise_sequence(s)
    if not seq.isalpha():
        raise ValueError(f"not a one-letter sequence nor a recognised identifier: {sequence_or_id[:40]!r}")
    p = params or GuardParams.from_document(doc)
    return _classify(seq, doc, p, fast)


def assert_not_control(sequence_or_id: str, *, include_review: bool = False, params: GuardParams | None = None,
                       fast: bool = False, path: str | Path | None = None) -> list[ControlMatch]:
    """Raise :class:`ControlViolation` if the input is a control/fixture or a hard near copy of one.

    Returns the (non-blocking) ``review``-level matches so callers can record them; with ``include_review=True`` those raise too.
    Exports must call this for every exported sequence/name before writing a file.
    """
    matches = check_not_control(sequence_or_id, params=params, fast=fast, path=path)
    blocking = [m for m in matches if m.level == "hard" or (include_review and m.level == "review")]
    if blocking:
        first = blocking[0]
        raise ControlViolation(
            f"{sequence_or_id[:60]!r} matches control {first.control_id} ({first.control_name}): " + "; ".join(first.reasons)
            + (f" [+{len(blocking) - 1} more]" if len(blocking) > 1 else ""), blocking)
    return [m for m in matches if m.level == "review"]


# ---------------------------------------------------------------------------------------------- fixtures


FIXTURE_FAMILIES: tuple[str, ...] = ("native", "displaced", "reversed", "ecd_only", "membrane_exterior", "random_rigid_decoys")


def validate_fixtures(fixtures: Mapping[str, Any] | None = None) -> list[Issue]:
    """Structural checks of fixtures.json: label, unique ids, per-family recipes present, and no stored coordinates."""
    fx = dict(fixtures) if fixtures is not None else load_fixtures()
    out: list[Issue] = []
    if fx.get("label") != FIXTURE_LABEL:
        out.append(Issue("FIXTURE_LABEL", f"label must be exactly {FIXTURE_LABEL!r}"))
    recipes = fx.get("family_recipes") or {}
    ids: set[str] = set()
    for f in fx.get("fixtures") or []:
        fid = f.get("fixture_id", "")
        if not FIXTURE_ID_RE.match(fid):
            out.append(Issue("FIXTURE_ID", f"bad fixture_id {fid!r}"))
        if fid in ids:
            out.append(Issue("FIXTURE_ID", f"duplicate fixture_id {fid}"))
        ids.add(fid)
        fam = f.get("family")
        if fam not in FIXTURE_FAMILIES:
            out.append(Issue("FIXTURE_FAMILY", f"{fid}: unknown family {fam!r}"))
        elif fam not in recipes:
            out.append(Issue("FIXTURE_RECIPE", f"{fid}: no family recipe for {fam!r}"))
        if f.get("is_biological_control") is not False:
            out.append(Issue("FIXTURE_LABEL", f"{fid}: is_biological_control must be false"))
        if f.get("export_policy") != "never_export":
            out.append(Issue("EXPORT_POLICY", f"{fid}: export_policy must be 'never_export'"))
    for fam in FIXTURE_FAMILIES:
        if fam not in recipes:
            out.append(Issue("FIXTURE_RECIPE", f"family recipe '{fam}' missing"))
    if _contains_key(fx, _COORDINATE_KEYS):
        out.append(Issue("FIXTURE_COORDINATES", "fixtures.json must define recipes only; stored coordinates are not allowed"))
    return out


def _contains_key(obj: Any, keys: set[str]) -> bool:
    if isinstance(obj, Mapping):
        return any(k in keys or _contains_key(v, keys) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_key(v, keys) for v in obj)
    return False


# ---------------------------------------------------------------------------------------------- CLI helper


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m glp1r_design.controls_registry {validate|list|check SEQ}`` (not the ``glp1r controls`` pipeline command)."""
    ap = argparse.ArgumentParser(prog="controls_registry", description="inspect the verified control registry")
    sub = ap.add_subparsers(dest="cmd", required=True)
    vp = sub.add_parser("validate", help="validate controls.json and fixtures.json (exit 1 on errors)")
    vp.add_argument("--deep", action="store_true", help="also verify snapshot hashes, literature tokens and structural references against the stored sources")
    ls = sub.add_parser("list", help="list controls")
    ls.add_argument("--backend", choices=BACKENDS)
    ck = sub.add_parser("check", help="run the control guard on a sequence or id")
    ck.add_argument("value")
    a = ap.parse_args(argv)
    if a.cmd == "validate":
        iss = validate_controls(check_fasta=True) + validate_fixtures() + (deep_verify() if a.deep else [])
        for i in iss:
            print(i)
        n_err = sum(i.severity == "error" for i in iss)
        print(f"{len(load_controls())} controls; {n_err} errors, {len(iss) - n_err} warnings")
        return 1 if n_err else 0
    if a.cmd == "list":
        rows = controls_for_backend(a.backend, scope="all") if a.backend else load_controls()
        for c in rows:
            extra = f" | {a.backend}: {c['backend']['status']} inherit={c['backend']['can_inherit_label']}" if a.backend else ""
            print(f"{c['control_id']:28s} {c['functional_class']:22s} len={c['length']:<3d} {c['name']}{extra}")
        return 0
    try:
        review = assert_not_control(a.value)
    except ControlViolation as e:
        print("CONTROL MATCH:", e)
        return 1
    print("no hard control match" + (f"; {len(review)} review-level match(es)" if review else ""))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

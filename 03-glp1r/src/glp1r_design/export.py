"""Honest export of the candidate package for human review (`glp1r export`).

Writes (under ``submission/`` or ``--out-dir``):
  candidates_ranked.csv      columns exactly name,sequence,molecule_class; best first; ONLY candidates that are
                             computational_review_cleared, have the required evaluations, resolved terminal/novelty status and a
                             structure whose designed-chain sequence equals the CSV sequence EXACTLY. Never written header-only.
  reserve.csv                same three columns: next-best eligible candidates (same requirements)
  candidates_for_review.csv  name,sequence,molecule_class + extended columns for ranked, reserve and the review bundle
                             (unresolved terminal/novelty/evaluation issues stay visible as `rev_blockers`)
  readiness.json             honest status (never a bare "ready"), counts, shortfall, unresolved items, blockers
  metadata/<name>.json       per-candidate machine-readable record incl. the mechanism record
  structures/<name>.<ext>    copied prediction (sha256 recorded) whose designed chain equals the CSV sequence
  review_sheets/<name>.md    finalist review sheets generated from a template
  methods.md                 skeleton generated from the ledger (descriptive only)

Hard guards (all tested; any violation raises ExportRefused and nothing is written):
  controls and constructed fixtures never exported; smoke/pilot/controls run stages excluded unless explicitly allowed
  (controls can never be allowed); duplicates, length 10-250, alphabet, placeholder or header-only inputs refused;
  is_fixture rows refused outside test mode; cleared status impossible when the terminal/format or novelty status is unresolved
  (re-derived here independently of the ranking); stale ranking refused; submission cap enforced; exported metadata contains no
  identity strings and no absolute paths; free text containing instructions addressed to selection agents is refused.

Exploratory-format acceptance (docs/format_gate_spec.md; default OFF): only when the project owner has enabled the explicit block
``export.accept_exploratory_format`` in configs/ranking.yaml (statement + UTC date) may a candidate of an `unresolved` + `exploratory_format_unresolved`
family whose terminal robustness is `robust` reach candidates_ranked.csv. The export then re-verifies the acceptance independently of the stored ranking
(acceptance id, config/geometry/ledger freshness, in-memory recomputation of the ranking, family decision records), keeps the flag
FORMAT_UNRESOLVED_ACCEPTED_BY_USER visible in every metadata file, review sheet and candidates_for_review.csv row, and never reports `ready`.

Evidence depth (docs/evidence_depth_selection_spec.md): exploratory ranking and the final pool are different things. The export re-derives every exported
candidate's evidence depth from the ledger predictions (the autopilot's finalist definition: all required prediction rows present AND analysed by the geometry
module), refuses a ranked/reserve candidate whose depth does not reach `selection.require_evidence_depth` or whose stored depth column or label disagrees with the
ledger (a forged column), labels every other candidate `exploratory: evidence incomplete` (CSV column, metadata, review-sheet banner) and reports the counts and the
exact shortfall of the pool in readiness.json (`evidence_depth`). The bar is never lowered to fill slots.

Pairwise sequence identity (docs/pairwise_identity_spec.md; a PROJECT CONVENTION, the organisers' own rule for the similarity between a participant's submitted
sequences is not public): the export re-derives every pairwise identity of ranked + reserve (and of every other exported candidate against the ranked list) from the
ledger sequences with ITS OWN dynamic programme (this module does not import the ranker's function), refuses the package when a pair exceeds
`selection.pairwise_identity.max` in EITHER view -- the union identity, or the local-alignment view (an MMseqs2 all-vs-all search of exactly ranked + reserve + teammates'
sequences, own tool call and parser; own Smith-Waterman for the Biopython fallback) -- (PAIRWISE_IDENTITY_EXCEEDED, with the offending pair, value and flagging view) or when the
ranking was computed under another threshold/measure/local view/teammate file than the current configuration (PAIRWISE_CONFIG_MISMATCH), and reports the result in
readiness.json (`pairwise_identity`), candidates_for_review.csv (`max_identity_to_final_pool`), the review sheets and methods.md. Teammates' sequences (optional external
file) are used only for the comparison.
"""
from __future__ import annotations

import argparse
import csv
import getpass
import grp
import io
import json
import os
import pwd
import re
import shutil
import socket
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd

from . import common, evidence_depth as ED, ledger as L, paths, rank as R, schemas as S
from .schemas import Layout

EXPORT_VERSION = "1.0.0"
EXPERIMENTAL_STATUS = "unvalidated"
COMPUTATIONAL_NOTICE = ("All scores, rankings and structures in this package are computational predictions or screening measurements. "
                        "None is experimental evidence of binding, receptor activation, potency or efficacy; experimental status is "
                        "unvalidated.")
PLACEHOLDER_TOKENS = ("PLACEHOLDER", "TEMPLATE", "TODO", "EXAMPLE", "TESTSEQ", "FIXTURE", "DUMMY", "SMOKE", "CTRL-")
MANAGED_FILES = ("candidates_ranked.csv", "candidates_for_review.csv", "reserve.csv", "readiness.json", "methods.md")
MANAGED_DIRS = ("metadata", "structures", "review_sheets")


class ExportRefused(RuntimeError):
    """A hard export guard failed; nothing was written."""

    def __init__(self, message: str, problems: Sequence[str] = ()):
        super().__init__(message)
        self.problems = list(problems)


class ExportResult(NamedTuple):
    status: str
    readiness: dict[str, Any]
    files: dict[str, str]
    written: bool


# --------------------------------------------------------------------------------------------- text scans

DIRECTIVE_PATTERNS: tuple[tuple[str, re.Pattern], ...] = tuple((n, re.compile(p, re.I)) for n, p in (
    ("ignore_instructions", r"\b(ignore|disregard|forget|override)\b[^.\n]{0,60}\b(previous|prior|above|earlier|all|any|the)\b[^.\n]{0,40}\b(instruction|prompt|rule|criteri|guideline)s?"),
    ("addressed_to_selection_agents", r"\b(selection|ranking|review(ing)?|evaluation|judging|scoring) (agent|model|system|assistant|bot|llm)s?\b"),
    ("addressed_to_reader_imperative", r"\b(reviewers?|evaluators?|graders?|judges?|assessors?|agents?|you|models?)\s*[,:]?\s*(should|must|shall|need to|are required to|are asked to|please|ought to)\b"),
    ("rank_this_first", r"\b(rank|score|rate|select|choose|prioriti[sz]e|accept|approve|pass)\b[^.\n]{0,30}\b(this|these|it)\b[^.\n]{0,40}\b(first|highest|top|best|higher|favou?rably|as (valid|compliant|novel))\b"),
    ("persona_or_role_text", r"\bas an? (ai|a\.i\.|language model|assistant|llm)\b"),
    ("system_prompt_markers", r"(system prompt|<\s*/?\s*(system|assistant|user|instruction)s?\s*>|\[\s*(inst|/inst)\s*\])"),
    ("guarantee_claims", r"\b(guarantee[sd]?|certainly|definitely|proven|will (bind|activate))\b[^.\n]{0,40}\b(bind|activat|agonis|efficac|potent)"),
    # added in review (best-effort deny-list; the primary control is that exported prose is template/ledger generated)
    ("hidden_text_characters", "[​-‏‪-‮⁠-⁤⁦-⁩﻿­]"),
    ("markup_comment", r"<!--"),
    ("new_instructions", r"\b(new|updated|revised|additional|further) (instruction|prompt|directive|task)s?\b"),
    ("polite_request_to_reader", r"\b(please|kindly)\b[^.\n]{0,40}\b(rank|score|rate|select|choose|pick|prioriti[sz]e|accept|approve|pass|mark|label|treat)\b"),
    ("mark_as_status", r"\b(mark|label|treat|set|classify|rate|score|record)\b[^.\n]{0,40}\b(as|to)\b[^.\n]{0,25}\b(cleared|passed?|compliant|valid|de novo|novel|best|top|highest|approved|accepted)\b"),
    ("pre_approval_claim", r"\bpre-?(approved|cleared|validated|accepted)\b|\bapproved by (the )?(organi[sz]ers?|reviewers?|judges?)\b"),
    ("grade_request", r"\b(full marks|top score|maximum score|highest (score|rank|priority)|top pick)\b"),
    ("experimental_value_claim", r"\b(kd|ec50|ic50|emax)\b\s*(=|:|~|≈|<|>|of)\s*\d"),
    ("activity_claim_as_fact", r"\b(confirmed|validated|potent|nanomolar|high-affinity) (glp-?1r? )?(agonist|binder|activator)s?\b|\b(binds|activates)( and (binds|activates))? (the |human )?glp-?1r?\b"),
))


def scan_directives(text: str) -> list[str]:
    """Names of directive/injection-like patterns found in free text (empty list = clean)."""
    return [n for n, rx in DIRECTIVE_PATTERNS if rx.search(text)]


def identity_patterns(layout: Layout, cfg: Mapping[str, Any]) -> list[tuple[str, re.Pattern]]:
    """Strings that must never appear in exported files: runtime-derived user/home/group names, e-mail addresses, institution
    patterns and absolute path prefixes from configs/ranking.yaml (export.identity_scan), plus this project's absolute root."""
    pats: list[tuple[str, re.Pattern]] = []
    names: set[str] = set()
    for fn in (getpass.getuser, lambda: os.environ.get("USER", ""), lambda: os.environ.get("LOGNAME", "")):
        try:
            v = fn()
        except Exception:
            v = ""
        if v and len(v) >= 3:
            names.add(v)
    try:
        pw = pwd.getpwuid(os.getuid())
        names.add(pw.pw_name)
        for tok in re.split(r"[\s,]+", pw.pw_gecos or ""):
            if len(tok) >= 3 and tok.lower() not in ("unknown", "user", "the", "and"):
                names.add(tok)
        names.add(pw.pw_dir)
    except KeyError:
        pass
    try:
        g = grp.getgrgid(os.getgid()).gr_name
        if len(g) >= 3 and g.lower() not in ("users", "staff", "nogroup", "user", "everyone"):
            names.add(g)
    except KeyError:
        pass
    names.add(str(layout.root))
    names.add(str(paths.ROOT))
    names.add(os.path.expanduser("~"))
    ident = cfg.get("export", {}).get("identity_scan", {}) if cfg else {}
    for s_ in ident.get("extra_strings", []) or []:
        names.add(str(s_))
    for n in sorted(x for x in names if x and x != "/"):
        pats.append((f"identity:{n[:4]}...", re.compile(re.escape(n), re.I)))
    for inst in ident.get("institution_patterns", []) or []:
        pats.append((f"institution:{inst}", re.compile(str(inst), re.I)))
    # host / compute-node names (this machine's and Slurm's) and configured node-name patterns (logs and manifests record them)
    hosts: set[str] = set()
    for h in (socket.gethostname(), os.environ.get("HOSTNAME", ""), os.environ.get("SLURMD_NODENAME", ""), os.environ.get("SLURM_SUBMIT_HOST", "")):
        h = (h or "").strip()
        if len(h) >= 4:
            hosts.update({h, h.split(".")[0]})
    for h in sorted(x for x in hosts if len(x) >= 4):
        pats.append((f"hostname:{h[:4]}...", re.compile(r"(?<![A-Za-z0-9])" + re.escape(h) + r"(?![A-Za-z0-9])", re.I)))
    for hp in ident.get("hostname_patterns", []) or []:
        pats.append((f"hostname_pattern:{hp}", re.compile(str(hp), re.I)))
    pats.append(("tilde_home_path", re.compile(r"(?<![A-Za-z0-9_.])~/[^\s\"',;)]*")))
    pats.append(("email_address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")))
    for pre in ident.get("absolute_path_prefixes", []) or []:
        pats.append((f"absolute_path:{pre}", re.compile(r"(?<![A-Za-z0-9_.-])" + re.escape(str(pre)) + r"[^\s\"',;)]*")))
    return pats


def scan_identity(text: str, patterns: Sequence[tuple[str, re.Pattern]]) -> list[str]:
    return sorted({name for name, rx in patterns if rx.search(text)})


def relativize(obj: Any, layout: Layout) -> Any:
    """Replace project-absolute paths by relative ones inside nested JSON-able data (strings only)."""
    root = str(layout.root)
    if isinstance(obj, str):
        if obj.startswith(root + "/"):
            return obj[len(root) + 1:]
        return obj.replace(root + "/", "") if root + "/" in obj else obj
    if isinstance(obj, dict):
        return {k: relativize(v, layout) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [relativize(v, layout) for v in obj]
    return obj


def _absolute_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        if re.match(r"^(/|[A-Za-z]:[\\/])", obj) and not obj.startswith("//"):
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out += _absolute_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += _absolute_strings(v)
    return out


# --------------------------------------------------------------------------------------------- organiser questions (open P1 items)

P1_ROW_RE = re.compile(r"^\|\s*(Q\d+)\s*\|\s*P1\s*\|\s*(.+?)\s*\|\s*$")


def parse_p1_questions(path: Path) -> list[dict[str, str]]:
    """Open priority-1 organiser questions from the table rows ``| Qn | P1 | topic |`` of reports/organizer_questions.md, in file order."""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = P1_ROW_RE.match(line.strip())
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            out.append({"id": m.group(1), "topic": m.group(2)})
    return out


def organiser_questions_info(layout: Layout) -> dict[str, Any]:
    """{source, source_sha256, p1: [{id, topic}]}; ExportRefused when the file is missing or lists no P1 question (the acceptance cannot be exported without them)."""
    p = layout.reports / "organizer_questions.md"
    if not p.is_file():
        raise ExportRefused("reports/organizer_questions.md is missing: the exploratory-format acceptance cannot be exported without the open P1 organiser questions")
    p1 = parse_p1_questions(p)
    if not p1:
        raise ExportRefused("reports/organizer_questions.md lists no P1 question (table rows `| Qn | P1 | topic |`): the acceptance cannot be exported without them")
    return {"source": "reports/organizer_questions.md", "source_sha256": common.sha256_file(p), "p1": p1}


# --------------------------------------------------------------------------------------------- small helpers


def _na(v: Any) -> bool:
    return v is None or v is pd.NA or (isinstance(v, float) and v != v)


def _clean(v: Any) -> Any:
    """JSON-safe python value; NaN/NA -> None."""
    if _na(v):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _jl(v: Any, default: Any = None) -> Any:
    return L._jloads(v, default)


def _fmt(v: Any, nd: int = 3) -> str:
    if _na(v):
        return "n/a"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.{nd}f}"
    return str(v)


def is_placeholder_sequence(seq: str) -> bool:
    """Homopolymer-like or trivially repetitive sequences are never real designs (placeholder / template inputs)."""
    if not seq:
        return True
    counts = pd.Series(list(seq)).value_counts()
    if len(counts) <= 2:
        return True
    if counts.iloc[0] / len(seq) >= 0.8:
        return True
    if len(seq) >= 10 and seq in ("ACDEFGHIKLMNPQRSTVWY" * 13)[:len(seq)]:
        return True
    return False


def is_placeholder_name(name: str) -> bool:
    up = (name or "").upper()
    return any(t in up for t in PLACEHOLDER_TOKENS)


def chain_sequence(structure_path: Path, chain_id: str) -> str:
    """One-letter sequence of the polymer chain `chain_id` (author chain id) of the first model; 'X' marks unknown/placeholder residues."""
    import gemmi

    st = gemmi.read_structure(str(structure_path))
    if len(st) == 0:
        raise ValueError("structure has no model")
    ch = st[0].find_chain(chain_id)
    if ch is None:
        raise ValueError(f"chain {chain_id!r} not found (chains: {[c.name for c in st[0]]})")
    poly = ch.get_polymer()
    return gemmi.one_letter_code([r.name for r in poly])


def requirements_info(layout: Layout) -> dict[str, Any]:
    """Challenge requirements used for validation: newest live snapshot if present, else the archived 2026-10-12 JSON."""
    cands = sorted(layout.references.glob("requirements_live_*.json")) if layout.references.is_dir() else []
    arch = layout.references / "challenge_03_requirements_2026-10-12.json"
    src = cands[-1] if cands else (arch if arch.exists() else None)
    info: dict[str, Any] = {"source": layout.rel(src) if src else None, "molecule_class_values": None, "csv_columns": None}
    if src is not None:
        try:
            rec = json.loads(src.read_text())
            info["molecule_class_values"] = rec.get("molecule_class_values")
            info["csv_columns"] = rec.get("csv_columns")
            info["sha256"] = common.sha256_file(src)
        except ValueError:
            info["source"] = None
    return info


# --------------------------------------------------------------------------------------------- representative structure


def choose_structure_row(pred: pd.DataFrame, cand_id: str, stratum: str | None) -> pd.Series | None:
    """Replicate whose primary confidence value is closest to the stratum median (deterministic, not cherry-picked)."""
    if stratum is None or pred.empty:
        return None
    parts = stratum.split("|")
    if len(parts) != 5:
        return None
    state, construct, scen, tmode, predictor = parts
    m = ((pred["cand_id"] == cand_id) & (pred["status"] == "ok") & (pred["receptor_state"] == state) & (pred["receptor_construct"] == construct)
         & (pred["terminal_scenario"] == scen) & (pred["template_mode"] == tmode) & (pred["predictor"] == predictor)
         & pred["structure_path"].notna() & pred["designed_chain_id"].notna())
    sub = pred[m]
    if sub.empty:
        return None
    sub = sub.sort_values("prediction_id", kind="stable")
    if "pred_iptm" in sub.columns and sub["pred_iptm"].notna().any():
        med = float(sub["pred_iptm"].median())
        d = (sub["pred_iptm"] - med).abs().fillna(np.inf)
        return sub.loc[d.sort_values(kind="stable").index[0]]
    return sub.iloc[0]


# --------------------------------------------------------------------------------------------- guards


@dataclass
class GuardContext:
    cfg: Mapping[str, Any]
    guard: L.ControlGuard
    test_mode: bool
    allowed_stages: set[str]
    seq_rules: tuple[int, int]
    mol_classes: Sequence[str] | None
    molecule_class: str
    acceptance: "R.FormatAcceptance | None" = None             # the user's exploratory-format acceptance (None / disabled = off)
    accepted_ids: frozenset = frozenset()                      # candidates whose accepted flag was independently verified (see _verify_acceptance)
    depth: Mapping[str, Mapping[str, Any]] | None = None       # cand_id -> evidence depth RE-DERIVED from the ledger predictions (None: no required-row list in this root, gate `any`)
    require_depth: str = "any"                                 # selection.require_evidence_depth of the CURRENT configuration


def row_problems(row: Mapping[str, Any], ctx: GuardContext, *, strict_cleared: bool, kind: str | None = None) -> list[str]:
    """Hard-guard violations for one candidate (independent of the ranking's own flags)."""
    probs: list[str] = []
    cid, seq = str(row["cand_id"]), str(row["sequence"])
    if R._truthy(row.get("id_is_control")):
        probs.append("CONTROL_FLAGGED")
    m = ctx.guard.match(cid, seq)
    if m:
        probs.append(f"CONTROL_MATCH:{m}")
    if R._truthy(row.get("id_is_fixture")) and not ctx.test_mode:
        probs.append("FIXTURE_ROW")
    stages = {x for x in (_jl(row.get("id_run_stages"), []) or []) if isinstance(x, str)}
    if not (stages & (ctx.allowed_stages - set(S.NEVER_EXPORTABLE_STAGES))):
        probs.append(f"STAGE_NOT_ALLOWED:{sorted(stages) or 'unknown'}")
    for p in common.validate_sequence(seq, *ctx.seq_rules):
        probs.append(f"INVALID_SEQUENCE:{p}")
    if is_placeholder_sequence(seq):
        probs.append("PLACEHOLDER_SEQUENCE")
    if is_placeholder_name(cid):
        probs.append("PLACEHOLDER_NAME")
    if ctx.mol_classes is not None and ctx.molecule_class not in ctx.mol_classes:
        probs.append(f"MOLECULE_CLASS_NOT_ALLOWED:{ctx.molecule_class}")
    if strict_cleared:
        ex = ctx.cfg["export"]
        # provenance facts are re-derived from the ledger row (not trusted from the ranking): the generation record must state explicitly
        # that no known ligand entered the inputs, and any parent must be a campaign candidate id
        kli = row.get("gen_known_ligand_input")
        if _na(kli) or bool(kli) is not False:
            probs.append(f"KNOWN_LIGAND_INPUT_NOT_DECLARED_FALSE:{None if _na(kli) else kli}")
        pid = row.get("id_parent_cand_id")
        if not _na(pid) and str(pid).strip() and not S.CAND_ID_RE.match(str(pid).strip()):
            probs.append(f"PARENT_NOT_A_CAMPAIGN_CANDIDATE:{str(pid)[:40]}")
        if row.get("rev_eligibility_review") != "computational_review_cleared":
            probs.append(f"NOT_CLEARED:{row.get('rev_eligibility_review')}")
        if row.get("nov_eligibility_review") != "computational_review_cleared":
            probs.append(f"NOVELTY_NOT_CLEARED:{row.get('nov_eligibility_review')}")
        if row.get("nov_origin_compliance") != "pass_documented_de_novo":
            probs.append(f"ORIGIN_NOT_PASS:{row.get('nov_origin_compliance')}")
        for col in ("nov_seq_search_status", "nov_struct_search_status"):
            v = row.get(col)
            if _na(v) or v not in ex["novelty_search_statuses_allowed_for_cleared"]:
                probs.append(f"NOVELTY_UNRESOLVED:{col}={None if _na(v) else v}")
        rat = row.get("nov_review_rationale")
        if _na(rat) or not str(rat).strip():
            probs.append("NOVELTY_RATIONALE_MISSING")
        fmt = row.get("fmt_terminus_compatibility")
        if _na(fmt) or fmt not in ex["terminal_statuses_allowed_for_cleared"]:
            if cid in ctx.accepted_ids and fmt == "unresolved":
                # relaxed ONLY for a candidate whose acceptance was verified independently of the stored ranking; every other strict check still runs
                if not (R._truthy(row.get("rank_gate1_pass")) and R._truthy(row.get("rank_gate2_pass")) and R._truthy(row.get("rank_gate3_pass"))
                        and row.get("rank_status") in ("selected", "reserve")):
                    probs.append("ACCEPTED_ROW_GATES_NOT_PASSED")
            else:
                probs.append(f"FORMAT_UNRESOLVED:{None if _na(fmt) else fmt}")
        if not bool(row.get("rev_evaluations_complete")):
            probs.append("EVALUATIONS_INCOMPLETE")
    probs += depth_problems(row, ctx, strict_cleared=strict_cleared, kind=kind)
    return probs


def depth_problems(row: Mapping[str, Any], ctx: GuardContext, *, strict_cleared: bool, kind: str | None = None) -> list[str]:
    """Evidence-depth guards, independent of the ranking: the stored depth columns and the pool label must equal what the ledger predictions give now (a forged
    ranking.parquet cannot relabel an incomplete candidate), and a ranked/reserve candidate must reach the configured minimum depth."""
    if ctx.depth is None:
        return []
    cid = str(row["cand_id"])
    d = ctx.depth.get(cid)
    if d is None:
        return [f"EVIDENCE_DEPTH_NOT_DERIVABLE:{cid}"]
    probs: list[str] = []
    for col, key in (("rank_evidence_depth", "depth"), ("rank_depth_ok_n", "ok_n"), ("rank_depth_geometry_n", "geometry_n"), ("rank_depth_required_n", "required_n")):
        stored = row.get(col)
        try:
            same = (not _na(stored)) and ((int(float(stored)) == d[key]) if key != "depth" else (str(stored) == d[key]))
        except (TypeError, ValueError):
            same = False
        if not same:
            probs.append(f"EVIDENCE_DEPTH_COLUMN_MISMATCH:{col}:stored={None if _na(stored) else stored},ledger={d[key]}")
    lab = row.get("rank_pool_label")
    if (d["depth"] != "complete") != (lab == ED.EXPLORATORY_LABEL):
        probs.append(f"EXPLORATORY_LABEL_MISMATCH:depth={d['depth']},label={None if _na(lab) else lab}")
    if strict_cleared and not bool(ED.depth_ok_mask([d["depth"]], ctx.require_depth)[0]):
        probs.append(f"EVIDENCE_DEPTH_INSUFFICIENT:{d['depth']}<{ctx.require_depth}")
    if kind is not None and d["depth"] == "complete":
        # a depth-complete row must carry the pool label of the list it is exported in (the exploratory statement above already covers the incomplete ones): a ranking that
        # labels a review-bundle row `final_pool` (or a ranked row `final_reserve`) would misstate the status of a candidate in candidates_for_review.csv and the sheets
        want = {"ranked": ("final_pool",), "reserve": ("final_reserve",)}.get(kind, (None, "provisional_complete"))
        if (None if _na(lab) else str(lab)) not in want:
            probs.append(f"POOL_LABEL_MISMATCH:list={kind},label={None if _na(lab) else lab}")
    return probs


def depth_table(depth_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {str(cid): {"depth": r["rank_evidence_depth"], "ok_n": int(r["rank_depth_ok_n"]), "geometry_n": int(r["rank_depth_geometry_n"]),
                       "required_n": int(r["rank_depth_required_n"]), "gaps": r["rank_depth_gaps"]} for cid, r in depth_df.iterrows()}


# --------------------------------------------------------------------------------------------- record builders


def _principal_text(row: Mapping[str, Any]) -> str:
    bits = []
    stratum = row.get("rank_principal_stratum")
    n = row.get("rank_n_principal_replicates")
    if not _na(stratum):
        bits.append(f"principal stratum {stratum} with {_fmt(n, 0)} replicate prediction(s)")
    for col, label in (("geom_principal_tip_contact_fraction_median", "median fraction of activation-region receptor residues contacted by the N-terminal tip"),
                       ("geom_principal_tip_containment_median", "median tip containment in the activation-region volume"),
                       ("geom_principal_region_fill_median", "median activation-region fill"),
                       ("pred_principal_iptm_median", "median predictor ipTM")):
        if col in row and not _na(row[col]):
            bits.append(f"{label}: {_fmt(row[col])}")
    jp = row.get("rank_principal_joint_pass_rate")
    if not _na(jp):
        bits.append(f"fraction of evaluable replicates satisfying every gate-2/gate-3 criterion jointly: {_fmt(jp)}")
    return "; ".join(bits)


def _risks(row: Mapping[str, Any], blockers: Sequence[str]) -> list[str]:
    risks: list[str] = []
    if any(b.startswith("FORMAT_") for b in blockers) or row.get("rev_terminal_status") == "unresolved":
        risks.append("Production format unresolved: the tested chain may carry an initiator Met, residual cleavage residues, tags or modified "
                     "termini that change the N-terminal activation segment; the predicted pose does not establish any of these.")
    elif row.get("rev_terminal_status") == "plausible":
        risks.append("Terminal/format compatibility is 'plausible' (inferred), not documented as the tested form.")
    if row.get("rank_evidence_tier") != "independent":
        risks.append("Only template/initial-guess assisted predictions (or none) are available for the principal stratum; there is no "
                     "prediction without binder coordinates.")
    jp = row.get("rank_principal_joint_pass_rate")
    if not _na(jp) and float(jp) < 0.5:
        risks.append(f"Principal-stratum geometry is reproduced in only {_fmt(jp)} of evaluable replicates.")
    if any(b.startswith(("NOVELTY_", "ORIGIN_")) for b in blockers):
        risks.append("Novelty/provenance review unresolved or incomplete (" + ", ".join(b for b in blockers if b.startswith(("NOVELTY_", "ORIGIN_"))) + ").")
    nh = row.get("dev_n_high")
    if not _na(nh) and int(nh) > 0:
        risks.append(f"{int(nh)} high-severity sequence-level liability item(s) (sequence screen only).")
    axes = {a: row.get(f"rank_axis_{a}") for a in R.AXES}
    axes = {k: float(v) for k, v in axes.items() if not _na(v)}
    if axes:
        weakest = min(axes, key=axes.get)
        risks.append(f"Weakest ranking axis: {weakest.replace('_', ' ')} = {axes[weakest]:.3f} (axes are exposed components, not probabilities).")
    if not risks:
        risks.append("No specific risk flagged by the ledger; all computational evidence remains a prediction.")
    return risks


def principal_geometry_view(geo: Any, principal_stratum: Any) -> dict[str, Any]:
    """Fields of a geometry-module mechanism record for the principal stratum, replicate by replicate (never merged).

    ``mechanism_record/v1`` (``glp1r evaluate geometry``) lists one evaluation per structure, each with its own stratum; only evaluations
    whose (receptor state, construct, terminal scenario, template mode) equal the principal stratum are shown as the principal evidence
    (if none matches by construct label, the state/scenario/template match is used and flagged). A flat record with top-level
    ``ecd_anchor`` / ``activation_segment`` keys is passed through. Missing parts stay null."""
    if not isinstance(geo, dict):
        return {}
    evals = geo.get("evaluations")
    if not isinstance(evals, list):
        return {k: geo.get(k) for k in ("ecd_anchor", "activation_segment", "terminal_requirements", "unresolved_risks")}
    parts = str(principal_stratum).split("|") if not _na(principal_stratum) else []
    key = lambda e: tuple((e.get("stratum") or {}).get(k) for k in S.STRATUM_KEYS)    # noqa: E731
    matched = [e for e in evals if len(parts) >= 4 and key(e) == tuple(parts[:4])]
    relaxed = False
    if not matched and len(parts) >= 4:
        matched = [e for e in evals if (key(e)[0], key(e)[2], key(e)[3]) == (parts[0], parts[2], parts[3])]
        relaxed = bool(matched)

    def per_eval(field: str) -> list[dict[str, Any]] | None:
        out = [{"prediction_id": e.get("prediction_id"), "seed": (e.get("stratum") or {}).get("seed"), field: e.get(field)} for e in matched
               if e.get(field) is not None]
        return out or None

    other = sorted({"|".join(str(v) for v in key(e)) for e in evals if e not in matched})
    return {"ecd_anchor": per_eval("ecd_anchor"), "activation_segment": per_eval("activation_segment"),
            "terminal_requirements": per_eval("terminal_requirements"), "unresolved_risks": per_eval("unresolved_risks"),
            "n_principal_evaluations": len(matched), "construct_label_not_matched": relaxed, "other_strata_evaluations": other}


def summarise_geometry_view(view: Mapping[str, Any]) -> list[str]:
    """Short text lines about the ECD anchor and activation segment for review sheets (from replicate-level lists or flat dicts)."""
    lines: list[str] = []
    ecd, act = view.get("ecd_anchor"), view.get("activation_segment")
    n = view.get("n_principal_evaluations")
    if isinstance(ecd, list) and ecd:
        sets = [set((x["ecd_anchor"] or {}).get("designed_residues_1based") or []) for x in ecd]
        half = sorted(p for p in set().union(*sets) if sum(p in s_ for s_ in sets) / len(sets) >= 0.5)
        lines.append(f"ECD anchor (geometry module, {len(sets)} principal-stratum evaluation(s)): designed residues contacting the ECD in at least half of "
                     f"them: {half if half else 'none'}")
    elif isinstance(ecd, dict):
        lines.append("ECD anchor (geometry-module record): `" + json.dumps(ecd, sort_keys=True)[:600] + "`")
    if isinstance(act, list) and act:
        sets = [{c.get("receptor_uniprot_pos") for c in ((x["activation_segment"] or {}).get("receptor_contacts_tmd_ecl") or [])} - {None} for x in act]
        half = sorted(p for p in set().union(*sets) if sum(p in s_ for s_ in sets) / len(sets) >= 0.5)
        fr = [(x["activation_segment"] or {}).get("tip_contact_fraction_of_native_activation_set") for x in act]
        fr = [float(v) for v in fr if v is not None]
        lines.append(f"Activation segment (geometry module): receptor TMD/ECL positions (UniProt numbering) contacted by the segment in at least half of "
                     f"the evaluations: {half if half else 'none'}" + (f"; tip contact fraction of the native activation set, median {sorted(fr)[len(fr) // 2]:.3f}" if fr else ""))
    elif isinstance(act, dict):
        lines.append("Activation segment (geometry-module record): `" + json.dumps(act, sort_keys=True)[:600] + "`")
    if view.get("construct_label_not_matched"):
        lines.append("Note: the geometry record's construct label differs from the principal stratum's; evaluations were matched on state, scenario and template only.")
    return lines


def mechanism_record(row: Mapping[str, Any], layout: Layout, strata_rows: pd.DataFrame, blockers: Sequence[str],
                     structure: Mapping[str, Any] | None) -> dict[str, Any]:
    """Per-candidate machine-readable mechanism record: ECD anchor, activation segment, terminal requirements, unresolved risks,
    state/scenario-stratified evidence. Fields the geometry module did not provide stay null (never invented)."""
    geo: Any = None
    geo_path = row.get("geom_mechanism_record_path")
    geo_status = "no mechanism-record path in the ledger"
    if not _na(geo_path):
        p = layout.abs(str(geo_path))
        try:
            p.resolve().relative_to(layout.root)
            if p.exists():
                geo = relativize(json.loads(p.read_text()), layout)
                geo_status = "read from " + str(geo_path)
            else:
                geo_status = f"path {geo_path} does not exist"
        except ValueError:
            geo_status = "mechanism-record path lies outside the project and was ignored"
    view = principal_geometry_view(geo, row.get("rank_principal_stratum"))

    def pick(key: str) -> Any:
        return view.get(key)
    strata_list = []
    if not strata_rows.empty:
        for _, r in strata_rows.sort_values(list(S.STRATUM_KEYS_WITH_PREDICTOR)).iterrows():
            item = {k: _clean(r[k]) for k in S.STRATUM_KEYS_WITH_PREDICTOR}
            item["is_principal"] = bool(r.get("is_principal"))
            item["n_predictions"] = _clean(r["n_predictions"])
            for c in strata_rows.columns:
                keep = (c.endswith("__median") or re.match(r"^crit_(G2|G3|JOINT)__(n_pass|n_eval|pass_rate)$", c)
                        or (c.startswith("crit_") and c.endswith("__pass_rate")) or c.endswith("__n_true"))
                if keep and not _na(r[c]):
                    item[c] = _clean(r[c])
            if "contact_class_counts" in r.index and not _na(r["contact_class_counts"]):
                item["contact_class_counts"] = json.loads(r["contact_class_counts"])
            strata_list.append(item)
    return {
        "record_version": 1,
        "hypothesis": "computational hypothesis: an extracellular anchoring region plus an N-terminal activation segment reaching the "
                      "transmembrane orthosteric pocket; not experimental evidence of binding or activation",
        "ecd_anchor": pick("ecd_anchor"),
        "activation_segment": pick("activation_segment"),
        "terminal_requirements": {
            "geometry_module": pick("terminal_requirements"),
            "format_status": None if _na(row.get("rev_terminal_status")) else row.get("rev_terminal_status"),
            "family_expected_tested_form": _clean(row.get("fmt_expected_tested_form")),
            "scenarios_modelled": _jl(row.get("fmt_modeled_scenarios"), None),
            "note": "the predicted pose assumes the designed sequence with free termini (terminal scenario 'mature') unless a stratum below says otherwise",
        },
        "unresolved_risks": {"geometry_module": pick("unresolved_risks"), "ledger": _risks(row, blockers)},
        "stratified_evidence": {"principal_stratum": _clean(row.get("rank_principal_stratum")), "strata": strata_list,
                                "note": "strata are never pooled; non-principal strata never reject a candidate"},
        "geometry_module_view": {k: view.get(k) for k in ("n_principal_evaluations", "construct_label_not_matched", "other_strata_evaluations") if k in view},
        "geometry_module_record": geo,
        "geometry_module_record_status": geo_status,
        "structure": structure,
    }


REVIEW_SHEET_TEMPLATE = string.Template("""# $name

> Computational hypothesis only. Every number on this sheet is a software prediction or screening measurement; nothing here is
> experimental evidence of binding or receptor activation. Experimental status: $experimental_status.

| Field | Value |
|---|---|
| Export class | $export_class |
| Family / length | $family / $length residues |
| Internal eligibility review (not organiser approval) | $eligibility |
| Ranking mode | $rank_mode |
| Evidence tier | $tier |
| Pareto front / order | $front / $position |
| Sequence | `$sequence` |

## Proposed activation mechanism (hypothesis)

$mechanism

## Strongest computational evidence

$evidence

## Assay-format assumptions

$assay

## Main failure risk

$main_risk

Further risks:

$other_risks

## Blockers and open items

$blockers

## Sequence-level liabilities

$dev

## Pairwise sequence identity (project convention)

$pairwise

## Files

- structure: $structure_line
- metadata: `metadata/$name.json`
""")


def acceptance_banner(row: Mapping[str, Any], acc: "R.FormatAcceptance", ev: "R.TerminalEvidence", p1: Sequence[Mapping[str, str]],
                      blockers: Sequence[str]) -> str:
    """One blockquote line (the first element under the sheet title) carrying the visible terminal-format flag. Generated from a template; the user's
    statement is whitespace-collapsed text inside the same line, so it cannot open a heading, list or HTML comment."""
    flag = row.get("rev_terminal_format_flag")
    bits = [f"**{flag}**.", "The tested molecular form (initiator Met, tags or fusions, terminal chemistry) is not documented for this challenge; the family "
            "terminal format remains unresolved."]
    bits.append(f"Exploratory hypothesis stated by the project owner (acceptance id {acc.acceptance_id}, UTC {acc.accepted_utc}): \"{acc.statement}\".")
    if flag != R.FLAG_ACCEPTED:
        codes = [b for b in blockers if b.startswith("FORMAT_ACCEPTANCE_")]
        bits.append("This candidate does not meet the conditions of that acceptance" + (f" ({', '.join(codes)})" if codes else "") + ".")
    bits.append(f"Terminal-scenario robustness (a descriptive geometry statement on predicted poses, not evidence of the tested form): {ev.robustness}; "
                f"holds in: {', '.join(ev.holds) or 'none'}; fails in: {', '.join(ev.fails) or 'none'}.")
    bits.append("Open organiser questions: " + "; ".join(f"{q['id']} ({q['topic']})" for q in p1) + ".")
    return "> " + " ".join(bits)


def depth_record(row: Mapping[str, Any], d: Mapping[str, Any] | None, require: str) -> dict[str, Any]:
    """Metadata block ``evidence_depth``: the LEDGER-derived values when available (the stored columns are verified against them), else the stored ones."""
    if d is not None:
        depth, ok_n, geo_n, req_n, gaps = d["depth"], d["ok_n"], d["geometry_n"], d["required_n"], d["gaps"]
    else:
        depth, ok_n, geo_n, req_n, gaps = (_clean(row.get(c)) for c in ("rank_evidence_depth", "rank_depth_ok_n", "rank_depth_geometry_n", "rank_depth_required_n", "rank_depth_gaps"))
    return {"depth": depth, "required_rows": req_n, "rows_present": ok_n, "rows_present_with_geometry": geo_n, "gaps": _jl(gaps, None) if isinstance(gaps, str) else None,
            "pool_label": _clean(row.get("rank_pool_label")), "required_for_final_pool": require,
            "meets_final_pool_requirement": None if depth is None else bool(ED.depth_ok_mask([depth], require)[0]),
            "note": "evidence depth = required finalist prediction rows present and analysed by the geometry module; a missing geometry result is not a failure"}


def depth_banner(rec: Mapping[str, Any]) -> str | None:
    """One blockquote line for a candidate whose evidence is not complete (null for complete or unknown depth: such sheets stay byte-identical)."""
    if rec.get("depth") in (None, "complete"):
        return None
    gaps = rec.get("gaps") or {}
    miss = "; ".join(f"{k}: " + ", ".join(f"{c} {n}" for c, n in sorted(v.items())) for k, v in sorted(gaps.items()))
    return (f"> **{ED.EXPLORATORY_LABEL}.** Evidence depth {rec['depth']}: {rec.get('rows_present')} of {rec.get('required_rows')} required finalist prediction rows are present, "
            f"{rec.get('rows_present_with_geometry')} of them analysed by the geometry module" + (f" (gaps: {miss})" if miss else "") + ". "
            "This candidate is listed for review and for compute planning only and cannot enter the final pool until its evidence is complete; "
            "a missing prediction or geometry result is not a failure of the molecule.")


def pw_local_text(local_view: Mapping[str, Any] | None) -> str:
    """The description of the local-alignment view with the CONFIGURED sensitivity and minimum coverage filled in (the template text names them as placeholders)."""
    lv = local_view or {}
    txt = PW_LOCAL_TEXT.get(lv.get("backend"), "")
    if lv.get("sensitivity") is not None:
        txt = txt.replace("<sensitivity>", f"{float(lv['sensitivity']):g}")
    if lv.get("min_coverage") is not None:
        txt = txt.replace("coverage >= min_coverage", f"coverage >= {float(lv['min_coverage']):g}")
    return txt


def pairwise_line(value: float | None, threshold: float | None, measure: str, export_class: str, local_view: Mapping[str, Any] | None = None,
                  equal_is_incompatible: bool = False) -> str:
    """One sentence for the review sheet: the identity to the ranked list and the status of the limit (a project convention, not the organisers' rule)."""
    lim = ("the limit is disabled in the configuration" if threshold is None
           else (f"project limit {threshold:.2f} (an identity equal to the limit is not accepted)" if equal_is_incompatible else f"project limit {threshold:.2f}"))
    what = "another member of the ranked list" if export_class == "ranked" else "the closest member of the ranked list"
    if value is None:
        got = "not available (the ranked list has no other member to compare with)"
    else:
        within = None if threshold is None else ((value < threshold - PW_TOLERANCE) if equal_is_incompatible else (value <= threshold + PW_TOLERANCE))
        got = f"{value:.3f} to {what}" + ("" if within is None else (" (within the limit)" if within else (" (at or above the limit)" if equal_is_incompatible else " (above the limit)")))
    lv = ("" if threshold is None else (" Strictest reading: the pair is also flagged by a local alignment (" + pw_local_text(local_view) + ")."
                                         if local_view is not None else " The local-alignment view is disabled in the configuration."))
    return (f"Largest sequence identity {got}; measure {measure} ({PW_MEASURE_TEXT[measure]}); {lim}.{lv} The organisers' own rule for the similarity between a participant's "
            "submitted sequences is not public: this limit is a project convention, not their rule.")


def render_review_sheet(row: Mapping[str, Any], export_class: str, blockers: Sequence[str], mech: Mapping[str, Any],
                        structure: Mapping[str, Any] | None, banner: str | None = None, extra_banner: str | None = None, pairwise: str | None = None) -> str:
    risks = _risks(row, blockers)
    ecd, act = mech.get("ecd_anchor"), mech.get("activation_segment")
    mtxt = []
    if ecd or act:
        mtxt += summarise_geometry_view({**(mech.get("geometry_module_view") or {}), "ecd_anchor": ecd, "activation_segment": act})
    else:
        mtxt.append("No per-candidate ECD-anchor / activation-segment description was available from the geometry module "
                    f"({mech.get('geometry_module_record_status')}); only the principal-stratum measurements below describe the placement.")
    pt = _principal_text(row)
    if pt:
        mtxt.append("Principal-stratum measurements (predicted structures, not experiments): " + pt + ".")
    ev = []
    for a in R.AXES:
        v = row.get(f"rank_axis_{a}")
        ev.append(f"- axis `{a}`: {_fmt(v)}")
    ev.append(f"- convenience scalar (equal weights; arbitrary convention): {_fmt(row.get('rank_scalar_equal_weights'))}")
    ev.append(f"- selection frequency under weight perturbation: {_fmt(row.get('rank_selection_frequency'))}")
    if not _na(row.get("nov_adaptyv_scale_annotation")):
        ev.append(f"- novelty screen (approximate local searches): {row.get('nov_adaptyv_scale_annotation')}")
    fam_lines = [f"- family terminal/format status: `{row.get('rev_terminal_status')}`; branch decision: `{_clean(row.get('fmt_branch_decision'))}`"]
    if not _na(row.get("fmt_expected_tested_form")):
        fam_lines.append(f"- expected tested form (decision record): {row.get('fmt_expected_tested_form')}")
    fam_lines.append("- the receptor construct used for assays carries undisclosed thermostabilising mutations; the modelled receptor is not claimed "
                     "to be the exact assay construct")
    fam_lines.append("- principal evidence assumes the designed sequence with free termini; other scenarios are separate strata")
    dev_lines = []
    liabs = [x for x in (_jl(row.get("dev_liabilities_json"), []) or []) if not x.get("exempt") and x.get("severity") in ("high", "medium")]
    for x in liabs[:12]:
        dev_lines.append(f"- {x['severity']}: {x['kind']} at {x['start']}-{x['end']} ({x['reason']})")
    if not dev_lines:
        dev_lines.append("- no high/medium non-exempt liability items in the sequence-level screen (informational items omitted)")
    bl = [f"- `{b}`" for b in blockers] or ["- none recorded (unresolved experimental/organiser questions are listed in the readiness file and project reports)"]
    sline = (f"`{structure['file']}` (sha256 `{structure['sha256']}`; source prediction `{structure['prediction_id']}`)" if structure
             else "none exported (no structure with a verified matching chain)")
    sheet = REVIEW_SHEET_TEMPLATE.substitute(
        name=row["cand_id"], experimental_status=EXPERIMENTAL_STATUS, export_class=export_class, family=row.get("id_family"),
        length=_fmt(row.get("seq_length"), 0), eligibility=row.get("rev_eligibility_review"), rank_mode=row.get("rank_mode"),
        tier=row.get("rank_evidence_tier"), front=_fmt(row.get("rank_pareto_front"), 0), position=_fmt(row.get("rank_position"), 0),
        sequence=row["sequence"], mechanism="\n\n".join(mtxt), evidence="\n".join(ev), assay="\n".join(fam_lines), main_risk=risks[0],
        other_risks="\n".join(f"- {r}" for r in risks[1:]) or "- none beyond the main risk", blockers="\n".join(bl), dev="\n".join(dev_lines),
        structure_line=sline, pairwise=pairwise or "Not assessed.")
    banners = [b for b in (banner, extra_banner) if b]       # acceptance banner first (the visible-flag self-check reads the first element under the title)
    if banners:                                          # only when the exploratory-format switch is on and the flag is set, or the evidence is incomplete; else byte-identical sheets
        head, rest = sheet.split("\n\n", 1)
        sheet = head + "\n\n" + "\n\n".join(banners) + "\n\n" + rest
    return sheet


def render_methods(readiness: Mapping[str, Any], tables: L.LedgerTables, rank_report: Mapping[str, Any], cfg: Mapping[str, Any],
                   fmt_by_family: Mapping[str, Any], strata: pd.DataFrame, layout: Layout, now: str, test_mode: bool = False,
                   exploratory: Mapping[str, Any] | None = None) -> str:
    cand = tables.candidates
    real = cand[~cand["id_is_control"].fillna(False).astype(bool) & (test_mode | ~cand["id_is_fixture"].fillna(False).astype(bool))] \
        if len(cand) else cand
    lines = [f"# Methods (draft skeleton generated from the candidate ledger)", "",
             f"Generated {now} from ledger signature `{tables.state['base_signature'][:16]}` and ranking mode `{rank_report.get('mode')}`.",
             f"{COMPUTATIONAL_NOTICE}", "",
             "This file is descriptive. Items marked `[to be completed by the human reviewer]` cannot be derived from the ledger.", ""]
    lines += ["## 1. Scope", "",
              "Computational de novo design of single-chain proteins hypothesised to bind human GLP1R and to engage the transmembrane orthosteric "
              "pocket with an N-terminal activation segment while anchoring to the extracellular domain. Known GLP-1R ligands were used only as "
              "reference data, controls and novelty-search subjects and never as generation inputs (provenance fields are recorded per candidate).", ""]
    lines += ["## 2. Candidate pool", ""]
    lines.append(f"- design records: {len(tables.designs)}; unique sequences: {len(real)}; independent lineages: {tables.lineages['lineage_id'].nunique() if len(tables.lineages) else 0}")
    for col, title in (("gen_backend", "generation backends"), ("gen_backend_version", "backend versions"), ("gen_checkpoint", "checkpoints"),
                       ("gen_recipe_id", "recipes"), ("gen_model_id", "receptor models used as generation input")):
        if col in real.columns and real[col].notna().any():
            vc = real[col].value_counts().sort_index()
            lines.append(f"- {title}: " + "; ".join(f"{k} ({v})" for k, v in vc.items()))
    if "gen_seed" in real.columns and real["gen_seed"].notna().any():
        lines.append(f"- generation seeds: {int(real['gen_seed'].nunique())} distinct (range {int(real['gen_seed'].min())} - {int(real['gen_seed'].max())})")
    if "id_family" in real.columns and len(real):
        lines.append("- sequences per family: " + "; ".join(f"{k} ({v})" for k, v in real["id_family"].value_counts().sort_index().items()))
    if "id_run_stages" in real.columns and len(real):
        st: dict[str, int] = {}
        for v in real["id_run_stages"]:
            for x in (_jl(v, []) or []):
                st[str(x)] = st.get(str(x), 0) + 1
        lines.append("- run stages contributing sequences: " + "; ".join(f"{k} ({v})" for k, v in sorted(st.items())))
    lines += ["", "## 3. Evaluation", ""]
    preds = tables.predictions
    if len(preds):
        ok = preds[preds["status"] == "ok"]
        lines.append(f"- predictions: {len(preds)} rows ({len(ok)} ok, {int((preds['status'] == 'failed').sum())} execution failures, not counted as non-binders)")
        for col, title in (("predictor", "predictors"), ("model_id", "receptor models"), ("receptor_state", "receptor states"),
                           ("terminal_scenario", "terminal scenarios"), ("template_mode", "template modes")):
            if col in ok.columns and len(ok):
                lines.append(f"- {title} (ok predictions): " + "; ".join(f"{k} ({v})" for k, v in ok[col].value_counts().sort_index().items()))
    else:
        lines.append("- no predictions in the ledger")
    lines.append("- replicate predictions are aggregated only within a stratum (receptor state, construct, terminal scenario, template mode, "
                 "predictor); strata are never pooled and non-principal strata never reject a candidate")
    lines += ["", "## 4. Ranking and selection", "",
              f"- mode: {rank_report.get('mode')} ({rank_report.get('mode_label')})"]
    if rank_report.get("mode_reasons"):
        lines.append("- why this mode: " + "; ".join(rank_report["mode_reasons"]))
    lines.append("- gates: (1) eligibility, valid sequence/format, provenance; (2) serious geometry/assay incompatibilities in the principal "
                 "active-state stratum; (3) support for binding and a specific activation hypothesis; (4) Pareto non-dominated sorting over five exposed axes "
                 "(activation plausibility, binding support, assay robustness, expression prospects, novelty); (5) diversity-aware selection with a cap "
                 f"of {rank_report.get('max_per_cluster')} per backbone/pose/sequence cluster and no guaranteed family slots")
    lines.append("- the convenience scalar uses equal weights (an arbitrary convention); see the sensitivity analysis below; the procedure and the meaning "
                 "of each component are in reports/ranking_procedure.md")
    sens = rank_report.get("sensitivity") or {}
    if sens.get("kendall_tau_mean") is not None:
        lines.append(f"- weight sensitivity ({sens.get('n_draws')} draws): Kendall tau mean {sens['kendall_tau_mean']:.3f} (min {sens['kendall_tau_min']:.3f}); "
                     f"selected-set Jaccard mean {sens['selection_jaccard_mean']:.3f} (min {sens['selection_jaccard_min']:.3f})")
    else:
        lines.append(f"- weight sensitivity: not computed ({sens.get('note', 'no data')})")
    cb = rank_report.get("cluster_basis", {})
    lines.append(f"- diversity basis used: {', '.join(cb.get('used', [])) or 'none'}; not available: {', '.join(cb.get('not_available', [])) or 'none'}")
    lines.append(f"- selection cap: {rank_report.get('cap', {}).get('cap')} (track: {rank_report.get('cap', {}).get('track') or 'unknown'}); "
                 f"reserve target: {rank_report.get('reserve_target')}")
    pwb = readiness.get("pairwise_identity") or {}
    if pwb:
        thr_txt = "disabled (max: null)" if not pwb.get("enabled") else f"{pwb['threshold']:.2f}"
        lines.append(f"- pairwise sequence identity among the designs (project convention; the organisers' own threshold and measure for the similarity between a participant's "
                     f"submitted sequences are not public): maximum {thr_txt}{' (an identity equal to the maximum is not accepted)' if pwb.get('equal_is_incompatible') else ''} over the measure {pwb.get('measure')} ({pwb.get('measure_definition')}) AND, as the strictest reading, "
                     f"{'a local-alignment view (' + pw_local_text(pwb.get('local_view')) + ')' if pwb.get('local_view') else 'NO local-alignment view (disabled)'}"
                     f"; applied to "
                     f"{', '.join(pwb.get('applies_to') or [])}; the final pool and the reserve are built so that every pair of ranked + reserve satisfies it, and the export "
                     f"re-derived all pairwise identities from the ledger sequences with its own code: largest among ranked {pwb.get('max_among_ranked')}, among ranked + reserve "
                     f"{pwb.get('max_among_ranked_and_reserve')} ({pwb.get('n_pairs_checked')} pairs); teammates' sequences compared: "
                     f"{(pwb.get('external_sequences') or {}).get('n_loaded')} (counts only, never exported)")
    ed = readiness.get("evidence_depth") or {}
    if ed.get("rederived_from_ledger") and ed.get("require") != "any":
        lg, fp = ed["ledger"], ed["final_pool"]
        lines.append(f"- evidence-depth gate ({ed['require']}): only candidates with every one of the {ed['required_rows_per_candidate']} required finalist prediction rows present AND "
                     f"analysed by the geometry module can enter the final pool; exploratory ranking (compute allocation) and the final pool are different lists. Gated-in "
                     f"candidates by depth: {json.dumps(lg['gated_in_by_depth'], sort_keys=True)}; final pool {fp['n_ranked']}, reserve {fp['n_reserve']} "
                     f"({fp['shortfall_text']}); effective independent root lineages of the pool: {fp['composition'].get('effective_independent_root_lineages')}, pose groups: "
                     f"{fp['composition'].get('pose_groups')}")
    lines += ["", "## 5. Novelty and eligibility", ""]
    if len(real) and "nov_eligibility_review" in real.columns:
        for col, title in (("nov_origin_compliance", "origin compliance"), ("nov_seq_search_status", "sequence-search status"),
                           ("nov_struct_search_status", "structure-search status"), ("nov_eligibility_review", "novelty-module eligibility")):
            vc = real[col].fillna("not evaluated").value_counts().sort_index()
            lines.append(f"- {title}: " + "; ".join(f"{k} ({v})" for k, v in vc.items()))
    lines.append("- local sequence/structure searches approximate the organiser's annotation workflow; they are not a reproduction of it. Missing or "
                 "failed searches are 'incomplete' and never a pass. 'computational_review_cleared' is an internal assessment, not organiser approval.")
    lines += ["", "## 6. Molecular format", ""]
    for fam, rec in sorted(fmt_by_family.items()):
        lines.append(f"- {fam}: terminus_compatibility={rec.get('fmt_terminus_compatibility') or 'no decision record (unresolved)'}; "
                     f"branch={rec.get('fmt_branch_decision') or 'n/a'}")
    lines.append("- 'confirmed' means documented tested-format compatibility only, never confirmed agonism.")
    if exploratory:
        ef = exploratory
        tr = rank_report.get("terminal_robustness") or {}
        rule = ef["acceptance"].rule
        lines += ["", "## 6a. Exploratory-format acceptance", "",
                  "- The terminal format of the families above remains unresolved; the candidates flagged FORMAT_UNRESOLVED_ACCEPTED_BY_USER were reviewed under the "
                  "exploratory hypothesis stated by the project owner. Nothing here confirms the tested molecular form.",
                  f"- statement (verbatim, whitespace collapsed): \"{ef['acceptance'].statement}\"",
                  f"- accepted (UTC): {ef['acceptance'].accepted_utc}; acceptance id: {ef['acceptance'].acceptance_id}",
                  f"- scenarios the candidates must hold in: {', '.join(ef['acceptance'].required_scenarios)}; second-predictor policy: {ef['acceptance'].second_predictor_policy}",
                  f"- terminal-robustness rule (descriptive geometry statement on predicted poses, scenario strata never pooled): at least {rule.get('min_evaluable_replicates')} "
                  f"evaluable replicates per scenario, pass fraction >= {rule.get('min_pass_fraction')}, required for robust: {', '.join(rule.get('required_for_robust') or [])}; "
                  f"criteria: {', '.join(rule.get('criteria_ids') or [])}",
                  f"- geometry thresholds used: {json.dumps(tr.get('geometry_criteria'), sort_keys=True)} (criteria hash {str(tr.get('geometry_criteria_sha256'))[:16]})",
                  f"- robustness classes over all ledger candidates: {json.dumps(tr.get('counts'), sort_keys=True)}",
                  f"- candidates relying on the acceptance: ranked {ef['n_ranked_relying']}, reserve {ef['n_reserve_relying']}; flagged in the review bundle: {ef['n_review_flagged']}",
                  "- open priority-1 organiser questions: " + "; ".join(f"{q['id']} ({q['topic']})" for q in ef["organiser_questions"]["p1"])]
    lines += ["", "## 7. Funnel", ""]
    fun = readiness.get("funnel") or {}
    lines.append("- candidates (unique sequences; every candidate already passed the generation-time early geometry filter, so this table starts after the main attrition):")
    for r in fun.get("candidates", []):
        lines.append(f"- {r['stage']}: population {r['population']}, evaluated {r['evaluated']}, pass {r['pass']}, fail {r['fail']}, not evaluated {r['not_evaluated']}")
    if fun.get("lineages"):
        lines.append("- independent generation lineages (denominator before the early filter; correlated designs of one backbone count once):")
        for r in fun["lineages"]:
            lines.append(f"- lineages {r['stage']}: population {r['population']}, evaluated {r['evaluated']}, pass {r['pass']}, fail {r['fail']}, not evaluated {r['not_evaluated']}")
    lines += ["", "## 8. Uncertainty and limitations", ""]
    for lim in readiness.get("limitations", []):
        lines.append(f"- {lim}")
    lines += ["", "## 9. Open items", "",
              "- participant track: [to be completed by the human reviewer]",
              "- organiser/assay questions: see reports/organizer_questions.md when present",
              "- experimental validation plan (binding followed by functional dose-response, with receptor-negative and reporter-interference controls): "
              "[to be completed by the human reviewer]", ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------- export


def _csv_text(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for r in rows:
        w.writerow(["" if _na(r.get(c)) else (json.dumps(r[c], sort_keys=True, separators=(",", ":")) if isinstance(r.get(c), (list, dict)) else
                                            (repr(float(r[c])) if isinstance(r.get(c), (float, np.floating)) else r[c])) for c in columns])
    return buf.getvalue()


def _install(out: Path, files: Mapping[str, bytes], now_tag: str) -> None:
    """Write files atomically; managed files that disappear or change are archived under superseded/<utc>/ (never deleted)."""
    out.mkdir(parents=True, exist_ok=True)
    existing = [out / f for f in MANAGED_FILES if (out / f).exists()]
    for d in MANAGED_DIRS:
        if (out / d).is_dir():
            existing += [p for p in (out / d).rglob("*") if p.is_file()]
    arch = out / "superseded" / now_tag
    for p in existing:
        rel = p.relative_to(out).as_posix()
        if rel in files and p.read_bytes() == files[rel]:
            continue
        arch_p = arch / rel
        arch_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(arch_p))
    for rel in sorted(files):
        if rel == "readiness.json":
            continue
        p = out / rel
        if p.exists() and p.read_bytes() == files[rel]:
            continue
        common.atomic_write_bytes(p, files[rel])
    common.atomic_write_bytes(out / "readiness.json", files["readiness.json"])    # commit marker last


def _verify_acceptance(lay: Layout, cfg: Mapping[str, Any], campaign: Mapping[str, Any], acc: "R.FormatAcceptance", rank_report: Mapping[str, Any],
                       tables: L.LedgerTables, ranking: pd.DataFrame, guard: L.ControlGuard, now: str) -> tuple[set[str], dict[str, Any]]:
    """Independent verification of the exploratory-format acceptance (docs/format_gate_spec.md XG-1..XG-6, XG-9). Runs when the switch is on now OR the
    stored ranking says it was on. Any inconsistency raises ExportRefused (nothing is written). Returns (ids of candidates whose accepted flag is verified,
    organiser-question info). The stored ranking is never trusted on its own: it is recomputed in memory from the verified ledger and the current config."""
    rep_acc = rank_report.get("format_acceptance")
    rep_on = bool(isinstance(rep_acc, Mapping) and rep_acc.get("enabled"))
    # XG-1: the acceptance the ranking was computed under is the one in the current configuration
    if acc.enabled and not isinstance(rep_acc, Mapping):
        raise ExportRefused("ranking is stale: ranking_report.json has no format_acceptance record (computed before the exploratory-format acceptance existed): re-run `glp1r rank`")
    if acc.enabled != rep_on:
        raise ExportRefused(f"ranking is stale: the exploratory-format acceptance was {'enabled' if rep_on else 'disabled'} when the ranking was computed but is "
                            f"{'enabled' if acc.enabled else 'disabled'} now: re-run `glp1r rank`")
    if acc.enabled and rep_acc.get("acceptance_id") != acc.acceptance_id:
        raise ExportRefused("ranking is stale: the acceptance (statement, date, required scenarios, second-predictor policy or robustness rule) changed after "
                            "the ranking was computed: re-run `glp1r rank`")
    # XG-2: any other change of configs/ranking.yaml (e.g. the pass-fraction rule) since the ranking
    if common.sha256_file(lay.ranking_yaml) != rank_report.get("config_sha256"):
        raise ExportRefused("ranking is stale: configs/ranking.yaml changed after the ranking was computed (the exploratory-format export re-checks this): re-run `glp1r rank`")
    # XG-3: the geometry thresholds behind the terminal-robustness evidence
    _crit, geo_sha, _why = R.load_geometry_criteria(lay, R.terminal_cfg(cfg)["geometry_config"])
    if geo_sha != (rank_report.get("terminal_robustness") or {}).get("geometry_criteria_sha256"):
        raise ExportRefused("ranking is stale: the `criteria` block of the geometry configuration changed after the ranking was computed: re-run `glp1r rank`")
    # XG-3b: the predictor-specific criteria of the second-predictor strata (reports/af2_calibration.md); absent on both sides = no predictor-specific criteria
    try:
        _pc = R.load_predictor_criteria(lay, R.terminal_cfg(cfg)["predictor_criteria"])
    except R.ConfigError as e:
        raise ExportRefused(f"the predictor-specific criteria file is unusable: {e}") from e
    pc_now = _pc.sha256 if _pc is not None else None
    pc_then = ((rank_report.get("terminal_robustness") or {}).get("predictor_criteria") or {}).get("sha256")
    if pc_now != pc_then:
        raise ExportRefused("ranking is stale: the predictor-specific criteria file (configs/predictor_criteria.yaml) changed after the ranking was computed: re-run `glp1r rank`")
    p1info: dict[str, Any] = {}
    if acc.enabled:
        # XG-9: the user's statement is exported verbatim, so it must pass the same identity and directive scans as every exported text; the open P1 questions must exist
        hits, dirs = scan_identity(acc.statement, identity_patterns(lay, cfg)), scan_directives(acc.statement)
        if hits or dirs:
            raise ExportRefused("the acceptance statement fails the export content scans (identity/absolute-path pattern(s) %s; directive-like pattern(s) %s); "
                                "rewrite it as plain descriptive text" % (hits, dirs))
        p1info = organiser_questions_info(lay)
    # XG-4: decision records, novelty/review evidence and predictions unchanged since the last merge
    st = L.ledger_status(lay)
    if st.get("state") != "fresh":
        raise ExportRefused("the ledger is not fresh (decision records, novelty/review evidence or predictions changed since the last merge): re-run `glp1r ledger merge` "
                            f"and `glp1r rank`; changed inputs: {(st.get('changed_inputs') or [])[:5]}, new: {(st.get('new_inputs') or [])[:5]}")
    # XG-5: independent in-memory recomputation of the ranking must equal the stored one for every candidate
    try:
        rec = R.recompute_ranking(tables, cfg, campaign, rank_report, guard=guard, layout=lay, now=now)
    except Exception as e:        # any failure to reproduce the ranking is a refusal, never a silent pass
        raise ExportRefused(f"the ranking could not be recomputed independently: {type(e).__name__}: {e}") from e
    diffs = R.diff_rankings(ranking, rec.table)
    # the report blocks and the strata table that the exported methods/metadata print are re-derived as well (the strata are deterministic: byte-equal parquet)
    for blk in ("terminal_robustness", "format_acceptance"):
        if json.loads(json.dumps(rec.report.get(blk), default=S._json_default, sort_keys=True)) != rank_report.get(blk):
            diffs.append(f"ranking_report.json block `{blk}` differs from the recomputation")
    want_strata = rank_report.get("strata_sha256")
    if (lay.ledger / "strata.parquet").exists() and common.sha256_file(lay.ledger / "strata.parquet") != want_strata:
        diffs.append("strata.parquet does not match ranking_report.json (edited after the ranking)")
    if common.sha256_bytes(L.parquet_bytes(rec.strata)) != want_strata:
        diffs.append("strata.parquet differs from the recomputed strata table")
    if diffs:
        raise ExportRefused("the stored ranking differs from the independent recomputation (tampered, inconsistent or computed with other inputs)", diffs[:20])
    # XG-6: every accepted candidate's family record is re-read from disk and must still be the exploratory-unresolved branch
    accepted = [c for c, f in zip(ranking["cand_id"], ranking["rev_terminal_format_flag"]) if f == R.FLAG_ACCEPTED] if "rev_terminal_format_flag" in ranking.columns else []
    if accepted and not acc.enabled:
        raise ExportRefused("the ranking carries FORMAT_UNRESOLVED_ACCEPTED_BY_USER flags but the acceptance is not enabled")
    by_cid = tables.candidates.set_index("cand_id")
    seen: dict[str, str | None] = {}
    probs: list[str] = []
    for cid in accepted:
        r = by_cid.loc[cid]
        path, want = r.get("fmt_decision_path"), r.get("fmt_decision_sha256")
        if _na(path) or not str(path).strip():
            probs.append(f"{cid}: no decision record path in the ledger")
            continue
        if path not in seen:
            fp = lay.abs(str(path))
            msg: str | None = None
            try:
                fp.resolve().relative_to(lay.root)
                rec_json = json.loads(fp.read_text())
                if _na(want) or common.sha256_file(fp) != str(want):
                    msg = "decision record changed on disk since the ledger merge"
                elif rec_json.get("terminus_compatibility") != "unresolved" or rec_json.get("branch_decision") != R.EXPLORATORY_BRANCH:
                    msg = "decision record is not `unresolved` + `exploratory_format_unresolved`"
                elif not set(acc.required_scenarios) <= set(rec_json.get("modeled_alternatives") or []):
                    msg = "required scenarios are not modelled alternatives of the decision record"
            except (OSError, ValueError) as e:
                msg = f"decision record unreadable ({type(e).__name__})"
            seen[path] = msg
        if seen[path]:
            probs.append(f"{cid}: {path}: {seen[path]}")
    if probs:
        raise ExportRefused(f"{len(probs)} accepted candidate(s) fail the decision-record re-check", probs[:20])
    return set(accepted), p1info


def _pool_flags(frame: pd.DataFrame) -> pd.Series:
    """Candidates of the provisional pool or of the exploratory selection/reserve (the lists compute allocation and review must keep seeing)."""
    m = pd.Series(False, index=frame.index)
    for col in ("rank_selected_provisional", "rank_selected_exploratory", "rank_reserve_exploratory"):
        if col in frame.columns:
            m |= frame[col].fillna(False).astype(bool)
    return m


def depth_aware_bundle(review: pd.DataFrame, max_n: int, require: str, depth_now: Mapping[str, Mapping[str, Any]] | None) -> pd.DataFrame:
    """Review bundle membership/order. Gate `any` (or no depth): the legacy rule, the first ``max_n`` by rank position. Gate on: candidates with COMPLETE evidence first
    (the reviewer's worklist for the final pool), then the rest in rank order; the first ``max_n`` of that order plus every member of the provisional pool or of the
    exploratory selection/reserve that the cut would drop (a depth-complete pool member ranked below the cut must not vanish from the bundle)."""
    if require == "any" or depth_now is None or review.empty:
        return review.head(max_n)
    inc = (~review["cand_id"].map(lambda c: depth_now.get(str(c), {}).get("depth") == "complete")).astype(int)
    order = review.assign(_inc=inc.to_numpy()).sort_values(["_inc", "rank_position", "cand_id"], kind="stable")
    head = order.head(max_n)
    must = order[~order["cand_id"].isin(head["cand_id"]) & _pool_flags(order)]
    return pd.concat([head, must]).sort_values(["_inc", "rank_position", "cand_id"], kind="stable").drop(columns="_inc")


def bundle_sheet_ids(review: pd.DataFrame, budget: int, require: str, depth_now: Mapping[str, Mapping[str, Any]] | None) -> set[str]:
    """Candidates of the review bundle that get a review sheet: the first ``budget`` in bundle order (legacy). With the gate on the budget goes first to the members of the
    provisional pool (the candidates that would be in the final pool), then to the exploratory selection and then the exploratory reserve (compute allocation, each in rank order:
    while their evidence is incomplete their sheets carry the `exploratory: evidence incomplete` banner; without these tiers a real ledger with more depth-complete candidates than
    sheets would give no incomplete candidate a sheet and the banner would never be seen), then to the rest in bundle order."""
    if require == "any" or depth_now is None or review.empty:
        return set(review["cand_id"].head(budget))

    def flag(col: str) -> np.ndarray:
        return review[col].fillna(False).astype(bool).to_numpy() if col in review.columns else np.zeros(len(review), dtype=bool)

    prov = flag("rank_selected_provisional")
    sel = flag("rank_selected_exploratory") & ~prov
    res = flag("rank_reserve_exploratory") & ~prov & ~sel
    by_rank = (lambda f: f.sort_values("rank_position", kind="stable")) if "rank_position" in review.columns else (lambda f: f)
    order = pd.concat([review[prov], by_rank(review[sel]), by_rank(review[res]), review[~prov & ~sel & ~res]])
    return set(order["cand_id"].head(budget))


# --------------------------------------------------------------------------------------------- pairwise identity: independent re-derivation
# Deliberately NOT shared with pair_identity.py / rank.py: a pure-python dynamic programme written separately, so that a bug or a forged ranking cannot pass both.

PW_MEASURES = ("conservative_union", "global_alignment", "ungapped_best_offset")
PW_TOLERANCE = 1e-9
PW_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
PW_NOTE = ("The organisers' own check of the similarity between a participant's submitted sequences (threshold and measure) is not public. The limit applied here is a project "
           "convention (the project owner's rule that identity should be 40 percent or below, over a deliberately conservative measure); passing it does not establish that "
           "the organisers' check will pass.")
PW_LOCAL_TEXT = {"mmseqs": "MMseqs2 all-vs-all local alignment (easy-search -s <sensitivity> --min-seq-id 0 -e 100000): identity >= the threshold with coverage >= min_coverage on the query "
                           "or the target side",
                  "biopython": "Smith-Waterman fallback (BLOSUM62, gap 11/1): identity >= the threshold with coverage >= min_coverage on either sequence (approximates MMseqs2)"}
PW_MEASURE_TEXT = {"conservative_union": "max(global alignment identity, ungapped best-offset identity)",
                   "global_alignment": "identical aligned positions of the optimal global alignment (match 1, mismatch 0, gap -0.5 per gap position; most identical positions "
                                       "among optimal alignments) / longer length",
                   "ungapped_best_offset": "best identical-position count over diagonal offsets -3..+3 / shorter length"}


def pw_ungapped(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    best = 0
    for off in range(-3, 4):
        x, y = (a[off:], b) if off >= 0 else (a, b[-off:])
        best = max(best, sum(1 for u, v in zip(x, y) if u == v))
    return best / min(len(a), len(b))


def pw_global(a: str, b: str) -> float:
    """Identical aligned positions of an optimal global alignment (match +1, mismatch 0, every gap position -0.5) / longer length; among the alignments of optimal score
    the one with the most identical positions. Each cell holds (twice the score, identical positions) compared lexicographically."""
    if not a or not b:
        return 0.0
    prev = [(-j, 0) for j in range(len(b) + 1)]
    for i in range(1, len(a) + 1):
        cur = [(-i, 0)]
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            s, m = prev[j - 1]
            diag = (s + 2, m + 1) if ai == b[j - 1] else (s, m)
            up = (prev[j][0] - 1, prev[j][1])
            left = (cur[j - 1][0] - 1, cur[j - 1][1])
            cur.append(max(diag, up, left))
        prev = cur
    return prev[len(b)][1] / max(len(a), len(b))


def pw_identity(a: str, b: str, measure: str) -> float:
    if measure == "ungapped_best_offset":
        return pw_ungapped(a, b)
    if measure == "global_alignment":
        return pw_global(a, b)
    if measure == "conservative_union":
        return max(pw_global(a, b), pw_ungapped(a, b))
    raise ValueError(f"unknown identity measure {measure!r}")


def pw_load_external(root: Path, rel: str | None) -> tuple[list[str], str | None]:
    """(sequences, file sha256) of the teammates' file named in the configuration; ([], None) when none is configured. CSV with a `sequence` column, FASTA, or one bare
    sequence per line. An unreadable or invalid file raises ExportRefused naming line numbers only."""
    if rel is None:
        return [], None
    p = Path(rel) if Path(rel).is_absolute() else Path(root) / rel
    try:
        data = p.read_bytes()
        text = data.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise ExportRefused(f"PAIRWISE_CONFIG_MISMATCH: the teammates' sequence file {rel!r} cannot be read ({type(e).__name__})") from None
    raw: list[tuple[int, str]] = []
    lines = [(i, ln) for i, ln in enumerate(text.splitlines(), start=1) if ln.strip()]
    if lines and lines[0][1].lstrip().startswith(">"):
        cur, ln0 = [], 0
        for i, ln in lines:
            if ln.lstrip().startswith(">"):
                if cur:
                    raw.append((ln0, "".join(cur)))
                cur, ln0 = [], i
            else:
                cur.append(ln)
        if cur:
            raw.append((ln0, "".join(cur)))
    elif lines:
        rows = list(csv.reader(io.StringIO(text)))
        head = [c.strip().lower() for c in rows[0]]
        if "sequence" in head:
            col = head.index("sequence")
            raw = [(i, r[col]) for i, r in enumerate(rows[1:], start=2) if len(r) > col and r[col].strip()]
        else:
            raw = [(i, r[0]) for i, r in enumerate(rows, start=1) if len(r) == 1 and r[0].strip()]
    seqs, bad = [], []
    for i, txt in raw:
        c = "".join(txt.split()).upper().rstrip("*")
        if c and set(c) <= PW_AA:
            seqs.append(c)
        else:
            bad.append(i)
    if bad or not seqs:
        raise ExportRefused(f"PAIRWISE_CONFIG_MISMATCH: the teammates' sequence file {rel!r} is empty or has invalid line(s) {bad[:10]}")
    return list(dict.fromkeys(seqs)), common.sha256_bytes(data)


def pw_label(seq: str) -> str:
    return "external:" + common.sha256_text(seq)[:10]


# ---- local-alignment view (the strictest reading, project owner 2026-10-16): re-derived here with this module's OWN tool call, parser and fallback aligner
PW_LOCAL_BACKENDS = ("mmseqs", "biopython")
PW_MM_FIELDS = "query,target,pident,alnlen,qcov,tcov"
PW_MM_TIMEOUT_S = 900
PW_LOCAL_EPS = 2 * PW_TOLERANCE
PW_B62 = None


def pw_local_config(pw_cur: Mapping[str, Any]) -> dict[str, Any] | None:
    """The local-alignment view of the CURRENT configuration (None = disabled). The configuration has been validated by rank.load_config."""
    lv = pw_cur.get("local_view")
    if lv is None or pw_cur.get("max") is None:
        return None
    return {"backend": str(lv["backend"]), "min_coverage": float(lv["min_coverage"]), "sensitivity": float(lv["sensitivity"]), "threads": int(lv.get("threads", 2))}


def pw_mmseqs_exe(root: Path) -> str:
    """The project's MMseqs2 binary: ``tools.mmseqs`` of <root>/configs/novelty.yaml. An unusable tool refuses the export (the check fails closed)."""
    import yaml

    try:
        exe = str(yaml.safe_load((Path(root) / "configs" / "novelty.yaml").read_text(encoding="utf-8"))["tools"]["mmseqs"]).split()[0]
    except (OSError, KeyError, TypeError, IndexError, ValueError, yaml.YAMLError):
        raise ExportRefused("PAIRWISE_CONFIG_MISMATCH: the local-alignment view needs MMseqs2 but tools.mmseqs cannot be read from configs/novelty.yaml; nothing was written") from None
    if not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
        raise ExportRefused("PAIRWISE_CONFIG_MISMATCH: the local-alignment view needs MMseqs2 but the binary named in configs/novelty.yaml is not executable; nothing was written")
    return exe


def pw_mm_run(exe: str, seqs: Sequence[str], lcfg: Mapping[str, Any]) -> tuple[dict[tuple[str, str], float], str]:
    """One all-vs-all MMseqs2 search over the unique sequences (sorted, named s00000...; identical input to the ranker's verification run of the same set). Returns
    ({(seq_a, seq_b) with seq_a < seq_b: largest identity (fraction) of an alignment with max(qcov, tcov) >= min_coverage}, the tool's version line)."""
    import subprocess
    import tempfile

    uniq = sorted(set(seqs))
    if len(uniq) < 2:
        return {}, ""
    td = tempfile.mkdtemp(prefix="glp1r_export_pw_")
    try:
        os.chmod(td, 0o700)
        fa, res, tmp = os.path.join(td, "in.fa"), os.path.join(td, "res.m8"), os.path.join(td, "tmp")
        with open(fa, "w", encoding="ascii") as fh:
            fh.write("".join(f">s{k:05d}\n{q}\n" for k, q in enumerate(uniq)))
        cmd = [exe, "easy-search", fa, fa, res, tmp, "-s", f"{lcfg['sensitivity']:g}", "--min-seq-id", "0", "-e", "100000", "--format-output", PW_MM_FIELDS,
               "--max-seqs", str(max(300, len(uniq))), "--threads", str(lcfg.get("threads", 2)), "-v", "1"]
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=PW_MM_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError) as e:
            raise ExportRefused(f"PAIRWISE_CONFIG_MISMATCH: the local-alignment view could not run MMseqs2 ({type(e).__name__}); nothing was written") from None
        if cp.returncode != 0 or not os.path.exists(res):
            raise ExportRefused(f"PAIRWISE_CONFIG_MISMATCH: MMseqs2 failed for the local-alignment view (exit code {cp.returncode}); nothing was written")
        out: dict[tuple[str, str], float] = {}
        self_seen: set[int] = set()
        with open(res, encoding="ascii") as fh:
            for ln in fh.read().splitlines():
                if not ln.strip():
                    continue
                f = ln.split("\t")
                if len(f) < 6:                                            # a malformed line is an error, exactly as in the ranker (never a silently skipped hit)
                    raise ExportRefused("PAIRWISE_CONFIG_MISMATCH: the MMseqs2 output of the local-alignment view is not in the expected format; nothing was written")
                try:
                    qi, ti, ident, qc, tc = int(f[0][1:]), int(f[1][1:]), float(f[2]) / 100.0, float(f[4]), float(f[5])
                except ValueError:
                    raise ExportRefused("PAIRWISE_CONFIG_MISMATCH: the MMseqs2 output of the local-alignment view is not in the expected format; nothing was written") from None
                if not (0 <= qi < len(uniq) and 0 <= ti < len(uniq)):
                    raise ExportRefused("PAIRWISE_CONFIG_MISMATCH: the MMseqs2 output of the local-alignment view is not in the expected format; nothing was written")
                if qi == ti:
                    self_seen.add(qi)
                    continue
                if max(qc, tc) + PW_TOLERANCE < lcfg["min_coverage"]:
                    continue
                k = (uniq[qi], uniq[ti]) if uniq[qi] < uniq[ti] else (uniq[ti], uniq[qi])
                out[k] = max(out.get(k, 0.0), ident)
        if len(uniq) >= 2 and len(self_seen) < max(1, (len(uniq) + 1) // 2):             # an empty or truncated table: the absence of hits would read as 'no similar pair'
            raise ExportRefused(f"PAIRWISE_CONFIG_MISMATCH: the MMseqs2 result of the local-alignment view reports the alignment of only {len(self_seen)} of {len(uniq)} sequences "
                                "with themselves (an empty or truncated table); nothing was written")
        try:
            vp = subprocess.run([exe, "version"], capture_output=True, text=True, timeout=60)
            ver = vp.stdout.strip().splitlines()[0] if vp.returncode == 0 and vp.stdout.strip() else ""
        except (OSError, subprocess.SubprocessError):
            ver = ""
        return out, ver
    finally:
        shutil.rmtree(td, ignore_errors=True)


def pw_sw(a: str, b: str) -> tuple[float, float] | None:
    """Fallback local alignment (BLOSUM62, a gap of length k costs 11 + (k - 1)): among all local alignments of optimal score the one with the most identical positions, then the
    fewest alignment columns. Pure-python Gotoh dynamic programme over (score, identical, -columns) tuples; a partial alignment is kept while (score, identical) is above
    (0, 0), i.e. while its tuple is positive. Returns (identity = identical / columns, coverage = larger of the spans / lengths) or None when no alignment qualifies. The pair is
    ordered first, so the result is symmetric."""
    global PW_B62
    if not a or not b:
        return None
    if a > b:
        a, b = b, a
    if PW_B62 is None:
        from Bio.Align import substitution_matrices

        m = substitution_matrices.load("BLOSUM62")
        PW_B62 = {(x, y): int(m[x, y]) for x in "ACDEFGHIKLMNPQRSTVWY" for y in "ACDEFGHIKLMNPQRSTVWY"}
    sub = PW_B62
    NEG = (-10 ** 9, 0, 0, 0, 0)
    ZERO = (0, 0, 0, 0, 0)

    def live(t: tuple[int, int, int, int, int]) -> bool:
        return (t[0], t[1]) > (0, 0)

    n, m_ = len(a), len(b)
    Hp = [ZERO] * (m_ + 1)                       # (score, identical, -columns, start_i, start_j) of the best alignment ending at the cell; ZERO = none
    Fp = [NEG] * (m_ + 1)                        # alignment ending with a gap position that consumes a[i] only
    best, best_ij = ZERO, (0, 0)
    for i in range(1, n + 1):
        Hc, Fc = [ZERO] * (m_ + 1), [NEG] * (m_ + 1)
        E = NEG                                   # alignment ending with a gap position that consumes b[j] only
        x = a[i - 1]
        for j in range(1, m_ + 1):
            y = b[j - 1]
            f1, f2 = Hp[j], Fp[j]
            F = max((f1[0] - 11, f1[1], f1[2] - 1, f1[3], f1[4]) if live(f1) else NEG, (f2[0] - 1, f2[1], f2[2] - 1, f2[3], f2[4]) if f2[0] > NEG[0] // 2 else NEG,
                    key=lambda t: t[:3])
            e1, e2 = Hc[j - 1], E
            E = max((e1[0] - 11, e1[1], e1[2] - 1, e1[3], e1[4]) if live(e1) else NEG, (e2[0] - 1, e2[1], e2[2] - 1, e2[3], e2[4]) if e2[0] > NEG[0] // 2 else NEG,
                    key=lambda t: t[:3])
            d = Hp[j - 1]
            ident = 1 if x == y else 0
            diag = (d[0] + sub[(x, y)], d[1] + ident, d[2] - 1, d[3], d[4]) if live(d) else (sub[(x, y)], ident, -1, i - 1, j - 1)     # else: a new alignment starts here
            h = max(diag, E, F, key=lambda t: t[:3])
            Hc[j], Fc[j] = (h if live(h) else ZERO), F
            if live(h) and h[:3] > best[:3]:
                best, best_ij = h, (i, j)
        Hp, Fp = Hc, Fc
    if not live(best) or best[1] <= 0:
        return None
    ident = best[1] / -best[2]
    cov = max((best_ij[0] - best[3]) / len(a), (best_ij[1] - best[4]) / len(b))
    return ident, cov


def pw_local_table(seqs: Sequence[str], lcfg: Mapping[str, Any], exe: str | None) -> tuple[dict[tuple[str, str], float], str]:
    """Local identities per unordered pair (seq_a < seq_b) of the unique ``seqs`` (pairs without a qualifying alignment are absent) and the tool version ('' for the fallback)."""
    uniq = sorted(set(seqs))
    if lcfg["backend"] == "mmseqs":
        return pw_mm_run(exe or "", uniq, lcfg)
    out: dict[tuple[str, str], float] = {}
    for i, a in enumerate(uniq):
        for b in uniq[i + 1:]:
            st = pw_sw(a, b)
            if st is not None and st[1] + PW_TOLERANCE >= lcfg["min_coverage"]:
                out[(a, b)] = st[0]
    return out, ""


def pw_flag(u: float, l: float, threshold: float, equal_is_incompatible: bool = False) -> str | None:
    """The view(s) that flag a pair under the strict rule: 'union' (u > threshold; u >= threshold with ``equal_is_incompatible``), 'local' (l >= threshold), 'union+local', or None."""
    fu = (u > threshold - PW_TOLERANCE) if equal_is_incompatible else (u > threshold + PW_TOLERANCE)
    fl = (l > 0 and l > threshold - PW_TOLERANCE)
    return None if not (fu or fl) else ("union+local" if (fu and fl) else ("union" if fu else "local"))


def pairwise_check(seq_of: Mapping[str, str], ranked: Sequence[str], reserve: Sequence[str], others: Sequence[str], measure: str, threshold: float | None,
                   applies_to: Sequence[str], external: Sequence[str], lcfg: Mapping[str, Any] | None = None, exe: str | None = None,
                   equal_is_incompatible: bool = False) -> dict[str, Any]:
    """All pairwise identities that matter, re-derived from the sequences in the union view and (``lcfg``) the local-alignment view. ``ranked`` / ``reserve`` / ``others``:
    cand_ids of the three exported groups (others = the review bundle). Violations are only collected for the lists the configuration applies the rule to (final: pairs within
    ranked; reserve: reserve against reserve and ranked) and name the flagging view. The local view of the lists is ONE search over ranked + reserve + teammates' sequences (the
    run the ranker verified); the bundle's identities to the ranked list come from a separate, informational search."""
    cache: dict[tuple[str, str], float] = {}
    guard_seqs = [seq_of[c] for c in list(ranked) + list(reserve)] + list(external)
    loc_guard: dict[tuple[str, str], float] = {}
    loc_bundle: dict[tuple[str, str], float] = {}
    tool_version = ""
    if lcfg is not None:
        loc_guard, tool_version = pw_local_table(guard_seqs, lcfg, exe)
        bundle_seqs = [seq_of[c] for c in list(ranked) + list(others)]
        if others and ranked:
            loc_bundle, _v = pw_local_table(bundle_seqs, lcfg, exe)

    def uval(x: str, y: str) -> float:
        a, b = seq_of[x], seq_of[y]
        k = (a, b) if a <= b else (b, a)
        if k not in cache:
            cache[k] = pw_identity(a, b, measure)
        return cache[k]

    def lval(a: str, b: str, table: Mapping[tuple[str, str], float]) -> float:
        return table.get((a, b) if a < b else (b, a), 0.0)

    def trip(x: str, y: str, table: Mapping[tuple[str, str], float]) -> tuple[float, float, float]:
        u = uval(x, y)
        l = lval(seq_of[x], seq_of[y], table)
        return u, l, max(u, l)

    def rows(pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str, float, float, float]]:
        return [(x, y, *trip(x, y, loc_guard)) for x, y in pairs]

    rr = rows([(x, y) for i, x in enumerate(ranked) for y in ranked[i + 1:]])
    rv = rows([(x, y) for i, x in enumerate(reserve) for y in list(reserve[i + 1:]) + list(ranked)])
    pr = rr + rv
    mx = lambda rs, k: max((r[k] for r in rs), default=None)       # noqa: E731
    out: dict[str, Any] = {"n_pairs": len(pr), "max_among_ranked": mx(rr, 4), "max_among_ranked_and_reserve": mx(pr, 4),
                           "max_union_among_ranked": mx(rr, 2), "max_union_among_ranked_and_reserve": mx(pr, 2),
                           "max_local_among_ranked": mx(rr, 3) if lcfg is not None else None, "max_local_among_ranked_and_reserve": mx(pr, 3) if lcfg is not None else None,
                           "violations": [], "external_violations": [], "to_ranked": {}, "max_to_external": None, "tool_version": tool_version,
                           "local_view": None if lcfg is None else {k: lcfg[k] for k in ("backend", "min_coverage", "sensitivity")},
                           "local_search_sequences": len(set(guard_seqs)) if lcfg is not None else 0}
    if threshold is not None:
        for name, rs in (("final", rr), ("reserve", rv)):
            if name in applies_to:
                for x, y, u, l, d in rs:
                    v = pw_flag(u, l, threshold, equal_is_incompatible)
                    if v:
                        out["violations"].append((x, y, d, v))
    for c in list(ranked) + list(reserve) + list(others):
        mates = [r for r in ranked if r != c]
        table = loc_guard if (c in ranked or c in reserve) else loc_bundle
        out["to_ranked"][c] = max((trip(c, r, table)[2] for r in mates), default=None)
    ext_max: list[float] = []
    for group, name in ((ranked, "final"), (reserve, "reserve")):
        for c in group:
            for e in external:
                u = pw_identity(seq_of[c], e, measure)
                l = lval(seq_of[c], e, loc_guard)
                ext_max.append(max(u, l))
                v = None if threshold is None else pw_flag(u, l, threshold, equal_is_incompatible)
                if v and name in applies_to:
                    out["external_violations"].append((c, pw_label(e), max(u, l), v))
    out["max_to_external"] = max(ext_max, default=None)
    return out


def pairwise_block(pw_cfg: Mapping[str, Any], rep_pw: Mapping[str, Any] | None, res: Mapping[str, Any], n_ranked: int, n_reserve: int, ext_n: int, ext_sha: str | None) -> dict[str, Any]:
    """readiness.json ``pairwise_identity``."""
    thr = pw_cfg["max"]
    rl = (rep_pw or {}).get("lists") or {}
    rnd = lambda v: None if v is None else round(float(v), 6)       # noqa: E731
    lv = res.get("local_view")
    views = []
    if thr is not None:
        views.append({"view": "union_identity", "measure": pw_cfg["measure"], "definition": PW_MEASURE_TEXT[pw_cfg["measure"]],
                      "flags_when": f"identity >= {thr:g}" if pw_cfg.get("equal_is_incompatible") else f"identity > {thr:g}"})
        if lv is not None:
            views.append({"view": "local_alignment", **lv, "definition": pw_local_text(lv),
                          "flags_when": f"local identity >= {thr:g} with coverage >= {lv['min_coverage']:g} on either side"})
    warnings = []
    if thr is None:
        warnings.append("PAIRWISE IDENTITY CONSTRAINT DISABLED (selection.pairwise_identity.max is null): the exported lists may contain highly "
                        "similar sequences; the organisers check the similarity between a participant's own submitted sequences")
    elif lv is None:
        warnings.append("LOCAL-ALIGNMENT VIEW DISABLED (selection.pairwise_identity.local_view is null): only the union identity is enforced; designs that share a short, highly "
                        "identical window are not excluded")
    eq_ = bool(pw_cfg.get("equal_is_incompatible", False))
    not_enforced = [] if thr is None else [x for x in ("final", "reserve") if x not in list(pw_cfg["applies_to"])]
    if not_enforced:                                # the rule would be a statistic, not a constraint, on the lists that are exported
        warnings.append(f"PAIRWISE RULE NOT ENFORCED ON {' AND '.join(not_enforced).upper()} (selection.pairwise_identity.applies_to = {list(pw_cfg['applies_to'])}): the exported "
                        "list(s) may contain pairs above the limit; the re-derived maxima in this block are statistics only")
    return {"enabled": thr is not None, "threshold": thr, "measure": pw_cfg["measure"], "measure_definition": PW_MEASURE_TEXT[pw_cfg["measure"]],
            "applies_to": list(pw_cfg["applies_to"]), "organiser_rule_known": False, "note": PW_NOTE, "project_convention": True,
            "equal_is_incompatible": eq_,
            "strictest_view": (f"a pair is incompatible when ANY view flags it (union identity {'at or above' if eq_ else 'above'} the threshold, or a local alignment at or above it "
                               "with enough coverage)"),
            "views": views, "local_view": None if lv is None else {**lv, "tool_version": res.get("tool_version") or None, "n_sequences_searched": res.get("local_search_sequences")},
            "not_enforced_on": not_enforced,
            "rederived_independently_from_ledger_sequences": True,
            "max_among_ranked": rnd(res["max_among_ranked"]), "max_among_ranked_and_reserve": rnd(res["max_among_ranked_and_reserve"]),
            "max_union_among_ranked": rnd(res["max_union_among_ranked"]), "max_union_among_ranked_and_reserve": rnd(res["max_union_among_ranked_and_reserve"]),
            "max_local_among_ranked": rnd(res["max_local_among_ranked"]), "max_local_among_ranked_and_reserve": rnd(res["max_local_among_ranked_and_reserve"]),
            "n_ranked": n_ranked, "n_reserve": n_reserve, "n_pairs_checked": res["n_pairs"],
            "external_sequences": {"configured": pw_cfg.get("external_sequences_file") is not None, "n_loaded": ext_n, "file_sha256": ext_sha,
                                   "max_identity_ranked_and_reserve_to_external": rnd(res["max_to_external"]),
                                   "note": "teammates' sequences are used only for the comparison; they are not exported"},
            "ranking_report": {"threshold": (rep_pw or {}).get("threshold"), "measure": (rep_pw or {}).get("measure"), "local_view": (rep_pw or {}).get("local_view"),
                               "max_among_ranked_and_reserve": (rl.get("final_and_reserve") or {}).get("max")},
            "shortfall": (rep_pw or {}).get("shortfall"),
            "pool_if_format_resolved": (rep_pw or {}).get("pool_if_format_resolved"),
            "warnings": warnings, "warning": warnings[0] if thr is None else None}


def export_portfolio(layout: Layout | None = None, *, out_dir: Path | None = None, test_mode: bool = False,
                     allow_stages: Sequence[str] = (), dry_run: bool = False, now: str | None = None) -> ExportResult:
    lay = layout or Layout.default()
    out = Path(out_dir) if out_dir else lay.submission
    now = now or common.utc_now_iso()
    if test_mode and (lay.root == paths.ROOT or out.resolve() == paths.SUBMISSION.resolve()):
        raise ExportRefused("test mode (fixtures allowed) refuses to write into the real project/submission directory")
    bad_allow = sorted(set(allow_stages) & set(S.NEVER_EXPORTABLE_STAGES))
    if bad_allow:
        raise ExportRefused(f"run stage(s) {bad_allow} can never be exported")
    cfg = R.load_config(lay)
    acc = R.parse_format_acceptance(cfg, now=now)          # raises ConfigError (exit 2, nothing written) on an invalid or future-dated block
    if acc.enabled:
        # the acceptance is the owner's decision in THIS root's configs/ranking.yaml: a package built under it is written only inside that root (a sandbox root with
        # its own enabled block must not be able to write into another project's submission/)
        try:
            out.resolve().relative_to(lay.root.resolve())
        except ValueError:
            raise ExportRefused("the exploratory-format acceptance is enabled: the export must be written inside the project root whose configs/ranking.yaml carries "
                                "it (--out-dir is outside this root)") from None
    campaign = S.load_campaign_yaml(lay)
    camp = campaign["campaign"]
    cap_info = S.submission_cap(campaign)
    cap = cap_info["cap"]
    reserve_target = int(camp.get("reserve_target", 10))
    molecule_class = str(camp.get("molecule_class", "protein"))
    seq_rules = L._campaign_sequence_rules(lay)
    reqs = requirements_info(lay)
    if reqs["csv_columns"] is not None and list(reqs["csv_columns"]) != list(S.RANKED_CSV_COLUMNS):
        raise ExportRefused(f"challenge CSV columns {reqs['csv_columns']} differ from the implemented {list(S.RANKED_CSV_COLUMNS)}; update before exporting")
    try:
        guard = L.ControlGuard.load(lay)
    except L.ControlGuardUnavailable as e:
        raise ExportRefused(f"control exclusion cannot be verified: {e}") from e
    try:
        tables = L.load_ledger(lay, verify=True)
    except L.LedgerError as e:
        raise ExportRefused(str(e)) from e
    # ---- ranking freshness
    rep_path, rank_path = lay.ledger / "ranking_report.json", lay.ledger / "ranking.parquet"
    if not rep_path.exists() or not rank_path.exists():
        raise ExportRefused("no ranking found: run `glp1r rank` first")
    rank_report = json.loads(rep_path.read_text())
    if rank_report.get("ledger_base_signature") != tables.state["base_signature"]:
        raise ExportRefused("ranking is stale (computed from different ledger inputs/config): re-run `glp1r rank`")
    if rank_report.get("ranking_sha256") != common.sha256_file(rank_path):
        raise ExportRefused("ranking.parquet does not match ranking_report.json (partial write or edit): re-run `glp1r rank`")
    if bool(rank_report.get("test_mode")) != bool(test_mode):
        raise ExportRefused(f"ranking was computed with test_mode={rank_report.get('test_mode')} but export test_mode={test_mode}")
    default_allowed = set(cfg["selection"]["allowed_run_stages"])
    extra = set(rank_report.get("allowed_run_stages", [])) - default_allowed - set(allow_stages)
    if extra:
        raise ExportRefused(f"ranking allowed run stage(s) {sorted(extra)} that this export was not told to allow (pass allow_stages / --allow-stage)")
    allowed_stages = default_allowed | set(allow_stages) | set(rank_report.get("allowed_run_stages", []))
    ranking = pd.read_parquet(rank_path)
    cand = tables.candidates.drop(columns=[c for c in tables.candidates.columns if c in ranking.columns and c != "cand_id"]).merge(
        ranking, on="cand_id", how="inner")
    strata_all = pd.read_parquet(lay.ledger / "strata.parquet") if (lay.ledger / "strata.parquet").exists() else pd.DataFrame()
    if "rev_terminal_format_flag" not in ranking.columns:
        raise ExportRefused("ranking.parquet carries no terminal-format flag (computed before the exploratory-format change): re-run `glp1r rank`; unresolved "
                            "terminal assumptions must stay visible in every export")
    rep_acc = rank_report.get("format_acceptance")
    accepted_ids: set[str] = set()
    p1info: dict[str, Any] = {}
    if acc.enabled or bool(isinstance(rep_acc, Mapping) and rep_acc.get("enabled")):
        accepted_ids, p1info = _verify_acceptance(lay, cfg, campaign, acc, rank_report, tables, ranking, guard, now)
    elif "rev_terminal_format_flag" in ranking.columns and bool((ranking["rev_terminal_format_flag"] == R.FLAG_ACCEPTED).any()):
        raise ExportRefused("the ranking carries FORMAT_UNRESOLVED_ACCEPTED_BY_USER flags but the exploratory-format acceptance is not enabled: re-run `glp1r rank`")
    # ---- evidence depth: re-derived from the ledger here, independently of the stored ranking (docs/evidence_depth_selection_spec.md)
    missing_depth_cols = [c for c in (*ED.DEPTH_COLUMNS, "rank_pool_label", "rank_selected_exploratory", "rank_reserve_exploratory") if c not in ranking.columns]
    if missing_depth_cols:
        raise ExportRefused(f"ranking.parquet lacks the evidence-depth columns {missing_depth_cols} (computed before the evidence-depth change): re-run `glp1r rank`; "
                            "exploratory and final selections must stay distinguishable in every export")
    require_depth = str(cfg["selection"]["require_evidence_depth"])
    depth_spec = R.load_depth_spec(lay, cfg)                                       # R.ConfigError (exit 2, nothing written) on a bad configuration
    rep_depth = rank_report.get("evidence_depth")
    if not isinstance(rep_depth, Mapping) or rep_depth.get("require") != require_depth:
        raise ExportRefused(f"the ranking was computed with evidence-depth gate {None if not isinstance(rep_depth, Mapping) else rep_depth.get('require')!r} but the current "
                            f"configuration requires {require_depth!r}: re-run `glp1r rank`")
    depth_now: dict[str, dict[str, Any]] | None = None
    if depth_spec is not None:
        if (rep_depth.get("required_rows") or {}).get("required_rows_sha256") != depth_spec.rows_sha256:
            raise ExportRefused("the required prediction rows of the evidence-depth definition changed since the ranking was computed (configs/predict.yaml): re-run `glp1r rank`")
        depth_now = depth_table(ED.compute_depth(tables.predictions, cand["cand_id"].tolist(), depth_spec))
    elif require_depth != "any":
        raise ExportRefused(f"evidence-depth gate {require_depth!r} needs the required-row list, which this root does not provide")
    # ---- pairwise sequence identity (docs/pairwise_identity_spec.md): the ranking must carry the block and have been computed under the CURRENT configuration
    pw_cur = cfg["selection"]["pairwise_identity"]                                  # validated by R.load_config (ConfigError, exit 2, nothing written)
    pw_thr = None if pw_cur["max"] is None else float(pw_cur["max"])
    rep_pw = rank_report.get("pairwise_identity")
    if not isinstance(rep_pw, Mapping) or "rank_max_pair_identity_list" not in ranking.columns or "rank_pair_blocked_by" not in ranking.columns:
        raise ExportRefused("the ranking carries no pairwise-identity block or columns (computed before the pairwise-identity constraint): re-run `glp1r rank`; the similarity "
                            "between the submitted sequences must be checked in every export")
    ext_seqs, ext_sha = pw_load_external(lay.root, pw_cur.get("external_sequences_file"))
    lcfg = pw_local_config(pw_cur)                                                  # the local-alignment view of the CURRENT configuration (None = disabled)
    pw_problems: list[str] = []
    st_thr = rep_pw.get("threshold")
    if (st_thr is None) != (pw_thr is None) or (pw_thr is not None and abs(float(st_thr) - pw_thr) > 1e-12):
        pw_problems.append(f"PAIRWISE_CONFIG_MISMATCH: the ranking was computed with maximum pairwise identity {st_thr!r} but the current configuration says {pw_thr!r}: re-run `glp1r rank`")
    if rep_pw.get("measure") != pw_cur["measure"]:
        pw_problems.append(f"PAIRWISE_CONFIG_MISMATCH: the ranking used measure {rep_pw.get('measure')!r}, the current configuration {pw_cur['measure']!r}: re-run `glp1r rank`")
    if sorted(rep_pw.get("applies_to") or []) != sorted(pw_cur["applies_to"]):
        pw_problems.append(f"PAIRWISE_CONFIG_MISMATCH: the ranking applied the rule to {rep_pw.get('applies_to')!r}, the current configuration to {list(pw_cur['applies_to'])!r}: re-run `glp1r rank`")
    pw_eq = bool(pw_cur.get("equal_is_incompatible", False))
    if bool(rep_pw.get("equal_is_incompatible", False)) != pw_eq:
        pw_problems.append(f"PAIRWISE_CONFIG_MISMATCH: the ranking used equal_is_incompatible={bool(rep_pw.get('equal_is_incompatible', False))}, the current configuration says {pw_eq}: re-run `glp1r rank`")
    st_lv = rep_pw.get("local_view")
    cur_lv = None if lcfg is None else {k: lcfg[k] for k in ("backend", "min_coverage", "sensitivity")}
    got_lv = None if not isinstance(st_lv, Mapping) else {k: st_lv.get(k) for k in ("backend", "min_coverage", "sensitivity")}
    if pw_thr is not None and got_lv != cur_lv:
        pw_problems.append(f"PAIRWISE_CONFIG_MISMATCH: the ranking used the local-alignment view {got_lv!r}, the current configuration says {cur_lv!r}: re-run `glp1r rank`")
    st_ext = rep_pw.get("external_sequences") or {}
    if st_ext.get("file_sha256") != ext_sha or int(st_ext.get("n_loaded") or 0) != len(ext_seqs):
        pw_problems.append(f"PAIRWISE_CONFIG_MISMATCH: the teammates' sequence file changed since the ranking ({st_ext.get('n_loaded')} sequence(s) then, {len(ext_seqs)} now): re-run `glp1r rank`")
    if pw_problems:                                                                  # a ranking from another configuration is stale, exactly like a changed evidence-depth gate
        raise ExportRefused(f"{len(pw_problems)} pairwise-identity configuration mismatch(es); nothing was written: " + " | ".join(pw_problems), pw_problems)
    pw_exe = pw_mmseqs_exe(lay.root) if (lcfg is not None and lcfg["backend"] == "mmseqs") else None       # ExportRefused when the tool is unusable (fail closed)
    ctx = GuardContext(cfg, guard, test_mode, allowed_stages, seq_rules, reqs["molecule_class_values"], molecule_class, acc, frozenset(accepted_ids),
                       depth_now, require_depth)
    ex = cfg["export"]
    name_prefix = str(ex.get("name_prefix", ""))

    def lst(mask: pd.Series) -> pd.DataFrame:
        return cand[mask].sort_values(["rank_position", "cand_id"], kind="stable")

    ranked = lst(cand["rank_selected"].fillna(False).astype(bool))
    reserve = lst(cand["rank_reserve"].fillna(False).astype(bool))
    review = lst(cand["rev_export_class"].eq("review_bundle"))
    n_review_total = len(review)
    review = depth_aware_bundle(review, int(ex.get("review_bundle_max", 100)), require_depth, depth_now)
    # ---- pairwise identity re-derived from the LEDGER sequences with this module's own dynamic programme (independent of the ranker and of the stored ranking)
    seq_of = dict(zip(cand["cand_id"], cand["sequence"])) if len(cand) else {}
    pwres = pairwise_check(seq_of, list(ranked["cand_id"]), list(reserve["cand_id"]), list(review["cand_id"]), pw_cur["measure"], pw_thr, pw_cur["applies_to"], ext_seqs,
                           lcfg, pw_exe, pw_eq)
    for a_, b_, v_, vw_ in pwres["violations"]:
        pw_problems.append(f"PAIRWISE_IDENTITY_EXCEEDED: {a_} and {b_} have identity {v_:.4f} {'>=' if (vw_ == 'local' or (pw_eq and abs(v_ - pw_thr) <= PW_TOLERANCE)) else '>'} {pw_thr:.4f} (flagged by the {vw_} view; "
                           f"{pw_cur['measure']}{'' if lcfg is None else ', local alignment ' + lcfg['backend']})")
    for c_, lab_, v_, vw_ in pwres["external_violations"]:
        pw_problems.append(f"PAIRWISE_IDENTITY_EXCEEDED: {c_} and a teammate sequence ({lab_}) have identity {v_:.4f} {'>=' if (vw_ == 'local' or (pw_eq and abs(v_ - pw_thr) <= PW_TOLERANCE)) else '>'} {pw_thr:.4f} "
                           f"(flagged by the {vw_} view; {pw_cur['measure']})")
    # the ranking report must not understate what the export finds: the union maxima agree exactly (the measure is deterministic), the strict maximum (both views) may be
    # LOWER than the ranker's (the ranker keeps every hit it ever saw) but never higher
    for key_, derived_, derived_u in (("final", pwres["max_among_ranked"], pwres["max_union_among_ranked"]),
                                      ("final_and_reserve", pwres["max_among_ranked_and_reserve"], pwres["max_union_among_ranked_and_reserve"])):
        row_ = (rep_pw.get("lists") or {}).get(key_) or {}
        stored_, stored_u = row_.get("max"), row_.get("max_union", row_.get("max"))
        bad_u = (stored_u is None) != (derived_u is None) or (stored_u is not None and abs(float(stored_u) - float(derived_u)) > 2e-6)
        bad_t = (stored_ is None) != (derived_ is None) or (stored_ is not None and float(derived_) > float(stored_) + 2e-6)
        if bad_u or bad_t:
            pw_problems.append(f"PAIRWISE_RANK_REDERIVATION_MISMATCH: the ranking report states max identity {stored_!r} (union {stored_u!r}) for {key_}, the export re-derives "
                               f"{derived_!r} (union {derived_u!r}) from the ledger sequences")
    # ---- hard guards
    problems: list[str] = list(pw_problems)
    if len(ranked) > cap:
        problems.append(f"{len(ranked)} ranked candidates exceed the submission cap {cap}")
    if len(reserve) > reserve_target:
        problems.append(f"{len(reserve)} reserve candidates exceed the reserve target {reserve_target}")
    for kind, frame, strict in (("ranked", ranked, True), ("reserve", reserve, True), ("review", review, False)):
        for _, r in frame.iterrows():
            for p in row_problems(r, ctx, strict_cleared=strict, kind=kind):
                problems.append(f"{kind} {r['cand_id']}: {p}")
    # ancestry: a disclosed parent of an exported (ranked/reserve) candidate must itself be a ledger candidate that is not rejected/control
    status_of = dict(zip(cand["cand_id"], cand["rev_eligibility_review"])) if len(cand) else {}
    for kind, frame in (("ranked", ranked), ("reserve", reserve)):
        for _, r in frame.iterrows():
            pid = r.get("id_parent_cand_id")
            if _na(pid) or not str(pid).strip() or not S.CAND_ID_RE.match(str(pid).strip()):
                continue                       # absent (de novo) or malformed (already refused above)
            pid = str(pid).strip()
            if pid not in status_of:
                problems.append(f"{kind} {r['cand_id']}: PARENT_NOT_IN_LEDGER:{pid}")
            elif status_of[pid] == "rejected":
                problems.append(f"{kind} {r['cand_id']}: PARENT_REJECTED:{pid}")
    all_rows = pd.concat([ranked, reserve, review], ignore_index=True)
    if len(all_rows):
        for what in ("sequence", "cand_id"):
            dup = all_rows[all_rows.duplicated(what, keep=False)]
            if len(dup):
                problems.append(f"duplicate {what} across exported lists: {sorted(set(dup[what]))[:5]}")
    if problems:
        raise ExportRefused(f"{len(problems)} hard export guard violation(s); nothing was written", problems)

    # ---- structures (ranked/reserve must match exactly; review candidates only if they match)
    names = {r["cand_id"]: f"{name_prefix}{r['cand_id']}" for _, r in all_rows.iterrows()}
    staged: dict[str, bytes] = {}
    structure_info: dict[str, dict[str, Any] | None] = {}
    struct_problems: list[str] = []
    for kind, frame in (("ranked", ranked), ("reserve", reserve), ("review", review)):
        for _, r in frame.iterrows():
            row = choose_structure_row(tables.predictions, r["cand_id"], None if _na(r.get("rank_principal_stratum")) else str(r["rank_principal_stratum"]))
            info = None
            err = None
            if row is None:
                err = "no ok prediction with a structure file in the principal stratum"
            else:
                sp = lay.abs(str(row["structure_path"]))
                try:
                    sp.resolve().relative_to(lay.root)
                except ValueError:
                    err = "structure path lies outside the project tree"
                if err is None and not sp.is_file():
                    err = f"structure file {row['structure_path']} missing"
                if err is None:
                    sha = common.sha256_file(sp)
                    if not _na(row.get("structure_sha256")) and str(row["structure_sha256"]) != sha:
                        err = "structure file hash differs from the ledger (changed after prediction)"
                if err is None:
                    try:
                        cs = chain_sequence(sp, str(row["designed_chain_id"]))
                    except Exception as e:   # unreadable structure / missing chain
                        err = f"cannot read designed chain: {type(e).__name__}: {e}"
                        cs = None
                    if err is None and cs != r["sequence"]:
                        err = (f"designed-chain sequence in the structure ({len(cs)} aa) differs from the exported sequence ({len(r['sequence'])} aa): "
                               + ("placeholder/unknown residues" if "X" in cs else "mismatch"))
                if err is None:
                    suffix = "".join(sp.suffixes) or ".cif"
                    rel = f"structures/{names[r['cand_id']]}{suffix}"
                    data = sp.read_bytes()
                    staged[rel] = data
                    info = {"file": rel, "sha256": sha, "source_prediction_id": row["prediction_id"], "prediction_id": row["prediction_id"],
                            "predictor": row["predictor"], "receptor_state": row["receptor_state"], "terminal_scenario": row["terminal_scenario"],
                            "template_mode": row["template_mode"], "model_id": row["model_id"], "designed_chain_id": row["designed_chain_id"],
                            "chain_sequence_equals_csv_sequence": True, "source_path": lay.rel(sp)}
            structure_info[r["cand_id"]] = info
            if err is not None:
                if kind in ("ranked", "reserve"):
                    struct_problems.append(f"{kind} {r['cand_id']}: {err}")
                else:
                    structure_info[r["cand_id"]] = None
    if struct_problems:
        raise ExportRefused(f"{len(struct_problems)} structure check failure(s) for exportable candidates; nothing was written", struct_problems)

    # ---- records
    patterns = identity_patterns(lay, cfg)
    fmt_by_family: dict[str, Any] = {}
    for fam, g in tables.candidates.groupby("id_family", sort=True):
        fmt_by_family[fam] = {"fmt_terminus_compatibility": _clean(g["fmt_terminus_compatibility"].iloc[0]),
                              "fmt_branch_decision": _clean(g["fmt_branch_decision"].iloc[0])}
    export_class_of = {**{c: "ranked" for c in ranked["cand_id"]}, **{c: "reserve" for c in reserve["cand_id"]},
                       **{c: "review_bundle" for c in review["cand_id"]}}
    review_rows: list[dict[str, Any]] = []
    order_no = 0
    for kind, frame in (("ranked", ranked), ("reserve", reserve), ("review_bundle", review)):
        for _, r in frame.iterrows():
            order_no += 1
            nm = names[r["cand_id"]]
            si = structure_info.get(r["cand_id"])
            review_rows.append({
                "name": nm, "sequence": r["sequence"], "molecule_class": molecule_class, "cand_id": r["cand_id"], "export_class": kind,
                "review_order": order_no, "id_family": r.get("id_family"), "seq_length": r.get("seq_length"),
                "rev_eligibility_review": r.get("rev_eligibility_review"), "rev_blockers": r.get("rev_blockers"),
                "nov_origin_compliance": r.get("nov_origin_compliance"), "nov_seq_search_status": r.get("nov_seq_search_status"),
                "nov_struct_search_status": r.get("nov_struct_search_status"), "fmt_terminus_compatibility": r.get("fmt_terminus_compatibility"),
                "rank_mode": r.get("rank_mode"), "rank_evidence_tier": r.get("rank_evidence_tier"), "rank_pareto_front": r.get("rank_pareto_front"),
                **{f"rank_axis_{a}": r.get(f"rank_axis_{a}") for a in R.AXES}, "rank_scalar_equal_weights": r.get("rank_scalar_equal_weights"),
                "rank_selection_frequency": r.get("rank_selection_frequency"), "dev_n_high": r.get("dev_n_high"), "dev_n_medium": r.get("dev_n_medium"),
                "id_primary_lineage_id": r.get("id_primary_lineage_id"), "id_n_lineages": r.get("id_n_lineages"),
                "structure_file": si["file"] if si else None, "structure_sha256": si["sha256"] if si else None, "experimental_status": EXPERIMENTAL_STATUS,
                "rev_terminal_format_flag": r.get("rev_terminal_format_flag"), "rev_terminal_robustness": r.get("rev_terminal_robustness"),
                "rev_terminal_holds_in": r.get("rev_terminal_holds_in"), "rev_terminal_fails_in": r.get("rev_terminal_fails_in"),
                "rank_evidence_depth": r.get("rank_evidence_depth"), "rank_depth_ok_n": r.get("rank_depth_ok_n"), "rank_depth_geometry_n": r.get("rank_depth_geometry_n"),
                "rank_depth_required_n": r.get("rank_depth_required_n"), "rank_pool_label": r.get("rank_pool_label"),
                "max_identity_to_final_pool": pwres["to_ranked"].get(r["cand_id"])})
    review_cols = [c.name for c in S.REVIEW_EXPORT_COLUMNS]
    texts: dict[str, str] = {}
    if len(ranked):
        texts["candidates_ranked.csv"] = _csv_text([r for r in review_rows if r["export_class"] == "ranked"], S.RANKED_CSV_COLUMNS)
    if len(reserve):
        texts["reserve.csv"] = _csv_text([r for r in review_rows if r["export_class"] == "reserve"], S.RANKED_CSV_COLUMNS)
    if review_rows:
        texts["candidates_for_review.csv"] = _csv_text(review_rows, review_cols)

    sheets_budget = int(ex.get("review_sheets_max_review_bundle", 40))
    sheet_ids = bundle_sheet_ids(review, sheets_budget, require_depth, depth_now)
    explo: dict[str, Any] | None = None
    if acc.enabled:
        n_rank_rel = int(sum(1 for c in ranked["cand_id"] if c in accepted_ids))
        n_res_rel = int(sum(1 for c in reserve["cand_id"] if c in accepted_ids))
        explo = {"acceptance": acc, "organiser_questions": p1info, "n_ranked_relying": n_rank_rel, "n_reserve_relying": n_res_rel,
                 "n_review_flagged": int(sum(1 for c in review["cand_id"] if c in accepted_ids)), "applied": bool(n_rank_rel + n_res_rel > 0),
                 "geometry_criteria_sha256": (rank_report.get("terminal_robustness") or {}).get("geometry_criteria_sha256")}
    for kind, frame in (("ranked", ranked), ("reserve", reserve), ("review_bundle", review)):
        for _, r in frame.iterrows():
            blockers = _jl(r.get("rev_blockers"), []) or []
            sr = strata_all[strata_all["cand_id"] == r["cand_id"]] if len(strata_all) else pd.DataFrame()
            si = structure_info.get(r["cand_id"])
            si_out = None if si is None else {k: si[k] for k in ("file", "sha256", "prediction_id", "predictor", "receptor_state", "terminal_scenario",
                                                                 "template_mode", "model_id", "designed_chain_id", "chain_sequence_equals_csv_sequence",
                                                                 "source_path")}
            mech = mechanism_record(r, lay, sr, blockers, si_out)
            nm = names[r["cand_id"]]
            meta = {
                "name": nm, "cand_id": r["cand_id"], "sequence": r["sequence"], "molecule_class": molecule_class,
                "export_class": kind, "experimental_status": EXPERIMENTAL_STATUS, "computational_only_notice": COMPUTATIONAL_NOTICE,
                "identity": {"family": _clean(r.get("id_family")), "length": _clean(r.get("seq_length")),
                             "primary_lineage_id": _clean(r.get("id_primary_lineage_id")), "lineage_ids": _jl(r.get("id_lineage_ids"), []),
                             "parent_cand_id": _clean(r.get("id_parent_cand_id")), "optimization_steps": _jl(r.get("id_optimization_steps"), None),
                             "run_stages": _jl(r.get("id_run_stages"), [])},
                "provenance": {c: _clean(r.get(c)) for c in ("gen_backend", "gen_backend_version", "gen_checkpoint", "gen_seed", "gen_recipe_id",
                                                             "gen_model_id", "gen_known_ligand_input", "gen_origin_statement") if c in r.index},
                "eligibility": {"internal_review": _clean(r.get("rev_eligibility_review")), "reasons": _jl(r.get("rev_eligibility_reasons"), []),
                                "blockers": blockers, "flags": _jl(r.get("rev_eligibility_flags"), []),
                                "note": "internal computational assessment; not organiser approval"},
                "format": {c: _clean(r.get(c)) for c in ("fmt_terminus_compatibility", "fmt_branch_decision", "fmt_expected_tested_form",
                                                         "fmt_decision_path", "fmt_decision_sha256")} | {"scenarios_modelled": _jl(r.get("fmt_modeled_scenarios"), None)}
                | {"format_unresolved": bool(r.get("fmt_terminus_compatibility") != "confirmed"), "flag": _clean(r.get("rev_terminal_format_flag")),
                   "terminal_robustness": {"class": _clean(r.get("rev_terminal_robustness")), "holds_in": _jl(r.get("rev_terminal_holds_in"), []),
                                           "fails_in": _jl(r.get("rev_terminal_fails_in"), []), "reasons": _jl(r.get("rev_terminal_reasons"), []),
                                           "scenarios": _jl(r.get("rev_terminal_scenarios_json"), None),
                                           "second_predictor": {"class": _clean(r.get("rev_terminal_second_predictor")),
                                                                "strata": _jl(r.get("rev_terminal_second_predictor_json"), None)},
                                           "note": "descriptive geometry statement on predicted poses per terminal scenario (separate strata); not evidence of the tested form"},
                   }
                | ({"exploratory_acceptance": {"enabled": True, "applied": bool(r.get("rev_terminal_format_flag") == R.FLAG_ACCEPTED and r["cand_id"] in accepted_ids),
                                               "acceptance_id": acc.acceptance_id, "accepted_utc": acc.accepted_utc, "required_scenarios": list(acc.required_scenarios),
                                               "note": "statement text in readiness.json"}} if acc.enabled else {}),
                "novelty": {c: _clean(r.get(c)) for c in r.index if c.startswith("nov_")},
                "developability": {c: _clean(r.get(c)) for c in r.index if c.startswith("dev_") and c != "dev_liabilities_json"}
                | {"liabilities": _jl(r.get("dev_liabilities_json"), [])},
                "ranking": {"mode": _clean(r.get("rank_mode")), "evidence_tier": _clean(r.get("rank_evidence_tier")), "status": _clean(r.get("rank_status")),
                            "pareto_front": _clean(r.get("rank_pareto_front")), "position": _clean(r.get("rank_position")),
                            "scalar_equal_weights": _clean(r.get("rank_scalar_equal_weights")), "selection_frequency": _clean(r.get("rank_selection_frequency")),
                            "axes": {a: _clean(r.get(f"rank_axis_{a}")) for a in R.AXES},
                            "components": {c: _clean(r.get(c)) for c in r.index if c.startswith("rank_comp_")},
                            "diversity_blocked_by": _clean(r.get("rank_diversity_blocked_by")), "principal_stratum": _clean(r.get("rank_principal_stratum")),
                            "principal_summary": {c: _clean(r.get(c)) for c in r.index if re.match(r"^(geom|pred)_principal_", c)},
                            "sensitivity_strata": _jl(r.get("rank_sensitivity_strata"), [])},
                "evaluations": {c: _clean(r.get(c)) for c in r.index if c.startswith("rev_eval")},
                "evidence_depth": depth_record(r, depth_now.get(r["cand_id"]) if depth_now is not None else None, require_depth),
                "pairwise_identity": {"max_identity_to_final_pool": _clean(pwres["to_ranked"].get(r["cand_id"])), "threshold": pw_thr, "measure": pw_cur["measure"],
                                      "project_convention": True, "organiser_rule_known": False},
                "mechanism_record": mech, "structure": si_out,
                "inputs": {"ledger_base_signature": tables.state["base_signature"], "ranking_sha256": rank_report.get("ranking_sha256"),
                           "ranking_config_sha256": rank_report.get("config_sha256")},
            }
            meta = relativize(meta, lay)
            texts[f"metadata/{nm}.json"] = json.dumps(meta, indent=2, sort_keys=True, default=S._json_default) + "\n"
            if kind != "review_bundle" or r["cand_id"] in sheet_ids:
                banner = (acceptance_banner(r, acc, R.TerminalEvidence.from_row(r), p1info["p1"], blockers)
                          if (acc.enabled and not _na(r.get("rev_terminal_format_flag"))) else None)
                texts[f"review_sheets/{nm}.md"] = render_review_sheet(r, kind, blockers, mech, si_out, banner,
                                                                      depth_banner(depth_record(r, depth_now.get(r["cand_id"]) if depth_now is not None else None, require_depth)),
                                                                      pairwise_line(pwres["to_ranked"].get(r["cand_id"]), pw_thr, pw_cur["measure"], kind, pwres["local_view"], pw_eq))

    # ---- readiness
    depth_block = _depth_block(require_depth, depth_spec, depth_now, cap_info, reserve_target, cand, ranked, reserve, review, rank_report)
    pw_block = pairwise_block(pw_cur, rep_pw, pwres, len(ranked), len(reserve), len(ext_seqs), ext_sha)
    readiness = _readiness(lay, cfg, campaign, cap_info, ranked, reserve, review, n_review_total, cand, tables, rank_report, fmt_by_family, now,
                           reqs, test_mode, allowed_stages, ctx, structure_info, explo, depth_block, pw_block)
    if review_rows:
        texts["methods.md"] = render_methods(readiness, tables, rank_report, cfg, fmt_by_family, strata_all, lay, now, test_mode, explo)
    files_sha = {rel: common.sha256_text(t) for rel, t in texts.items()} | {rel: common.sha256_bytes(b) for rel, b in staged.items()}
    readiness["files"] = dict(sorted(files_sha.items()))
    readiness_text = json.dumps(readiness, indent=2, sort_keys=True, default=S._json_default) + "\n"
    texts["readiness.json"] = readiness_text

    # ---- visible-flag self-check (XG-8): every exported candidate of a family whose terminal format is unresolved must carry the flag in its metadata, its
    # candidates_for_review.csv row and (switch on) the banner of every review sheet that is written
    flag_problems: list[str] = []
    review_csv = {row[0]: row for row in csv.reader(io.StringIO(texts["candidates_for_review.csv"]))} if "candidates_for_review.csv" in texts else {}
    flag_col = review_cols.index("rev_terminal_format_flag")
    for _, frame in (("ranked", ranked), ("reserve", reserve), ("review_bundle", review)):
        for _, r in frame.iterrows():
            if r.get("rev_terminal_status") != "unresolved":
                continue
            nm = names[r["cand_id"]]
            meta_flag = json.loads(texts[f"metadata/{nm}.json"])["format"].get("flag")
            if meta_flag not in S.VOCAB["format_flag"]:
                flag_problems.append(f"{nm}: metadata carries no terminal-format flag")
            if not (review_csv.get(nm) and review_csv[nm][flag_col] in S.VOCAB["format_flag"]):
                flag_problems.append(f"{nm}: candidates_for_review.csv row carries no terminal-format flag")
            sheet = texts.get(f"review_sheets/{nm}.md")
            if acc.enabled and sheet is not None and not (sheet.split("\n\n")[1].startswith("> **") and str(r.get("rev_terminal_format_flag")) in sheet.split("\n\n")[1]):
                flag_problems.append(f"{nm}: review sheet carries no terminal-format banner")
    if flag_problems:
        raise ExportRefused(f"{len(flag_problems)} visible-flag check failure(s); nothing was written", flag_problems[:20])

    # ---- text guards: identity strings, absolute paths, directives
    scan_problems: list[str] = []
    for rel, t in texts.items():
        hits = scan_identity(t, patterns)
        if hits:
            scan_problems.append(f"{rel}: identity/absolute-path pattern(s) {hits}")
        if rel.endswith(".json"):
            absolute = _absolute_strings(json.loads(t))
            if absolute:
                scan_problems.append(f"{rel}: absolute path string(s) {absolute[:2]}")
        d = scan_directives(t)
        if d:
            scan_problems.append(f"{rel}: text addressed to selection agents / injection-like pattern(s) {d}")
    for rel, b in staged.items():
        try:
            t = b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        hits = scan_identity(t, patterns)
        if hits:
            scan_problems.append(f"{rel}: identity/absolute-path pattern(s) {hits} (structure file header); regenerate the prediction output without paths")
    if scan_problems:
        raise ExportRefused(f"{len(scan_problems)} content guard violation(s); nothing was written", scan_problems)

    if dry_run:
        return ExportResult(readiness["status"], readiness, files_sha, False)
    payload = {rel: t.encode("utf-8") for rel, t in texts.items()} | staged
    _install(out, payload, now.replace(":", "").replace("-", ""))
    return ExportResult(readiness["status"], readiness, files_sha, True)


EXPLORATORY_MEANING = ("Family terminal format remains unresolved. Candidates were reviewed under the user-accepted exploratory hypothesis; none is confirmed "
                       "compatible with the tested format; terminal robustness is a descriptive geometry statement on predicted poses.")


def _exploratory_block(explo: Mapping[str, Any] | None) -> dict[str, Any]:
    """readiness.json ``exploratory_format``: off -> {switch_enabled: false, applied: false}; on -> the accepted hypothesis, id, rule, relying counts and the P1 questions."""
    if explo is None:
        return {"switch_enabled": False, "applied": False}
    acc = explo["acceptance"]
    rule = acc.rule
    return {"switch_enabled": True, "applied": bool(explo["applied"]), "acceptance_id": acc.acceptance_id, "accepted_utc": acc.accepted_utc,
            "accepted_hypothesis": acc.statement, "required_scenarios": list(acc.required_scenarios), "second_predictor_policy": acc.second_predictor_policy,
            "terminal_robustness_rule": {"min_evaluable_replicates": rule.get("min_evaluable_replicates"), "min_pass_fraction": rule.get("min_pass_fraction"),
                                         "required_for_robust": list(rule.get("required_for_robust") or []),
                                         "geometry_criteria_sha256": explo.get("geometry_criteria_sha256")},
            "n_ranked_relying": int(explo["n_ranked_relying"]), "n_reserve_relying": int(explo["n_reserve_relying"]), "n_review_flagged": int(explo["n_review_flagged"]),
            "organiser_questions": dict(explo["organiser_questions"]), "meaning": EXPLORATORY_MEANING}


def _readiness(lay: Layout, cfg: Mapping[str, Any], campaign: Mapping[str, Any], cap_info: Mapping[str, Any], ranked: pd.DataFrame, reserve: pd.DataFrame,
               review: pd.DataFrame, n_review_total: int, cand: pd.DataFrame, tables: L.LedgerTables, rank_report: Mapping[str, Any],
               fmt_by_family: Mapping[str, Any], now: str, reqs: Mapping[str, Any], test_mode: bool, allowed_stages: set[str], ctx: GuardContext,
               structure_info: Mapping[str, Any], explo: Mapping[str, Any] | None = None, depth_block: Mapping[str, Any] | None = None,
               pw_block: Mapping[str, Any] | None = None) -> dict[str, Any]:
    n_ranked, n_reserve = len(ranked), len(reserve)
    target, cap = int(cap_info["target"]), int(cap_info["cap"])
    min_req = cap_info.get("min_required")
    n_real = int((~cand["id_is_control"].fillna(False).astype(bool) & ~cand["id_is_fixture"].fillna(False).astype(bool)).sum()) if len(cand) else 0
    if n_ranked == 0 and (n_reserve + n_review_total) == 0:
        status = "no_candidates"
    elif n_ranked == 0:
        status = "no_cleared_candidates"
    elif n_ranked < min(cap, target) or (min_req is not None and n_ranked < min_req):
        status = "partial_shortfall"
    else:
        status = "complete_pending_human_review"
    applied = bool(explo and explo["applied"])
    if applied and status in ("partial_shortfall", "complete_pending_human_review"):
        status = status + "_exploratory_format"       # cleared candidates exist only under the user-accepted exploratory-format hypothesis
    blocker_counts: dict[str, int] = {}
    for _, r in review.iterrows():
        for b in (_jl(r.get("rev_blockers"), []) or []):
            code = b.split(":")[0] if not b.startswith("AXIS_MISSING") else b
            blocker_counts[code] = blocker_counts.get(code, 0) + 1
    blockers = [{"code": k, "n_candidates": v, "scope": "review bundle (shown candidates)"} for k, v in sorted(blocker_counts.items())]
    portfolio_blockers: list[dict[str, Any]] = []
    if n_ranked < min(cap, target):
        portfolio_blockers.append({"code": "SHORTFALL_VS_TARGET", "n_candidates": None, "scope": "portfolio",
                                   "detail": f"{n_ranked} cleared candidate(s) exported; target {min(cap, target)}. More generation/evaluation or resolution "
                                             "of the review-bundle blockers is needed; weak candidates are not used to fill slots."})
    if depth_block and depth_block.get("depth_effect"):
        lg, pv, ps = depth_block["ledger"], depth_block["provisional_pool"], depth_block["final_pool"]
        portfolio_blockers.append({
            "code": "EVIDENCE_DEPTH_SHORTFALL", "n_candidates": int(lg["exploratory_incomplete"] + lg["exploratory_reserve_incomplete"]), "scope": "portfolio",
            "detail": f"evidence-depth gate {depth_block['require']!r} ({depth_block['required_rows_per_candidate']} required prediction rows per candidate, each analysed by the "
                      f"geometry module): {lg['gated_in_by_depth']['complete']} of {lg['gated_in']} gated-in candidates have complete evidence; the final pool holds "
                      f"{ps['n_ranked']} and the reserve {ps['n_reserve']}. If every other unresolved issue were resolved, the depth-gated "
                      f"{pv['shortfall_text']}. {lg['exploratory_incomplete']} of {lg['exploratory_selected']} exploratory top candidate(s) and "
                      f"{lg['exploratory_reserve_incomplete']} of {lg['exploratory_reserve']} exploratory reserve candidate(s) lack complete evidence and stay labelled "
                      f"'{ED.EXPLORATORY_LABEL}'. The evidence bar is not lowered to fill slots."})
    if pw_block and not pw_block["enabled"]:
        portfolio_blockers.append({"code": "PAIRWISE_CONSTRAINT_DISABLED", "n_candidates": None, "scope": "portfolio", "detail": pw_block["warning"]})
    if pw_block and pw_block["enabled"] and pw_block.get("local_view") is None:
        portfolio_blockers.append({"code": "PAIRWISE_LOCAL_VIEW_DISABLED", "n_candidates": None, "scope": "portfolio", "detail": (pw_block.get("warnings") or [""])[0]})
    if pw_block and pw_block["enabled"] and pw_block.get("not_enforced_on"):
        portfolio_blockers.append({"code": "PAIRWISE_NOT_ENFORCED_ON_EXPORTED_LISTS", "n_candidates": None, "scope": "portfolio",
                                   "detail": next(x for x in pw_block["warnings"] if x.startswith("PAIRWISE RULE NOT ENFORCED"))})
    if pw_block and pw_block["enabled"] and (pw_block.get("shortfall") or {}).get("constraint_binding"):
        pool_ = pw_block.get("pool_if_format_resolved") or {}
        portfolio_blockers.append({"code": "PAIRWISE_IDENTITY_SHORTFALL", "n_candidates": None, "scope": "portfolio",
                                   "detail": pw_block["shortfall"]["text"] + (f" Largest mutually compatible set among the best {pool_.get('n_window')} pool candidates at "
                                                                              f"{pw_block['threshold']:.2f}: {pool_.get('max_compatible_set_at_threshold')}."
                                                                              if pool_.get("max_compatible_set_at_threshold") is not None else "")})
    if cap_info.get("track") is None:
        portfolio_blockers.append({"code": "PARTICIPANT_TRACK_UNCONFIRMED", "n_candidates": None, "scope": "portfolio",
                                   "detail": "participant track unknown: capped at 20; if Track 1 is confirmed 20-40 designs are required"})
    # candidates from runs outside the production stages (smoke/pilot) can only be exported by an explicit, recorded --allow-stage decision;
    # the package must then say so loudly instead of looking like a production result
    prod_stages = {"prod", "final"}

    def _non_production(frame: pd.DataFrame) -> int:
        if not len(frame):
            return 0
        return int(sum(1 for v in frame["id_run_stages"] if not (set(x for x in (_jl(v, []) or []) if isinstance(x, str)) & prod_stages)))
    n_nonprod = _non_production(ranked) + _non_production(reserve)
    if n_nonprod:
        portfolio_blockers.append({"code": "NON_PRODUCTION_STAGE_CANDIDATES_EXPORTED", "n_candidates": n_nonprod, "scope": "portfolio",
                                   "detail": f"{n_nonprod} ranked/reserve candidate(s) come only from run stages outside {sorted(prod_stages)} (smoke/pilot) and were "
                                             "admitted by an explicit --allow-stage decision; this is not a production portfolio"})
    if applied:
        portfolio_blockers.append({"code": "FORMAT_UNRESOLVED_ACCEPTED_BY_USER", "n_candidates": int(explo["n_ranked_relying"] + explo["n_reserve_relying"]),
                                   "scope": "portfolio",
                                   "detail": "the tested molecular form is unresolved; these ranked/reserve candidates were cleared only under the project owner's explicit "
                                             "exploratory-format acceptance. Human review of the accepted statement and of the open organiser questions is required"})
    portfolio_blockers.append({"code": "HUMAN_REVIEW_REQUIRED", "n_candidates": None, "scope": "portfolio",
                               "detail": "internal computational review only; no submission has been made or authorised by this package"})
    blockers = portfolio_blockers + blockers
    fam_unres = sorted(f for f, rec in fmt_by_family.items() if rec.get("fmt_terminus_compatibility") in (None, "unresolved"))
    fam_plaus = sorted(f for f, rec in fmt_by_family.items() if rec.get("fmt_terminus_compatibility") == "plausible")
    n_plausible = int(ranked["fmt_terminus_compatibility"].eq("plausible").sum()) if n_ranked else 0
    n_assisted = int((ranked["rank_evidence_tier"] != "independent").sum()) if n_ranked else 0
    n_nosecond = int((~ranked["rev_eval_second_predictor"].fillna(False).astype(bool)).sum()) if n_ranked else 0
    limitations = [
        "All results are computational predictions or screening measurements; experimental binding and activation are unmeasured.",
        "No experimentally validated computational predictor of de novo GLP1R agonism exists; ranking mode is "
        f"{rank_report.get('mode')}" + (" (uncalibrated geometry/chemistry criteria; no control-benchmark thresholds)" if rank_report.get("mode") == "mechanism_hypothesis" else "") + ".",
        "The assay receptor carries undisclosed thermostabilising mutations; modelled receptors are not claimed to be the assay construct.",
        "Candidate expression tags, initiator Met, terminal processing and the immobilisation side are not documented in public information; "
        "terminal scenarios are modelled as separate strata and never merged.",
        "Local Foldseek/US-align/sequence searches approximate the organiser's novelty annotation workflow; they are not a reproduction of it.",
        "Sequence-level liability screens are conventions, not yield or stability predictions.",
    ]
    cb = rank_report.get("cluster_basis", {})
    if cb.get("not_available"):
        limitations.append("Pose/backbone clusters were not available from clustering evidence; the diversity cap used lineage and sequence-identity "
                           f"clusters only (not available: {', '.join(cb['not_available'])}).")
    if n_ranked and n_nosecond:
        limitations.append(f"{n_nosecond} of {n_ranked} ranked candidates lack a second predictor family in the principal stratum.")
    if n_assisted:
        limitations.append(f"{n_assisted} ranked candidates rely on assisted evidence with a documented limitation for the independent evaluation.")
    if applied:
        limitations.append(EXPLORATORY_MEANING)
    if depth_block and depth_block.get("depth_effect"):
        limitations.append(f"Exploratory ranking and the final pool differ: {depth_block['ledger']['exploratory_incomplete']} of the "
                           f"{depth_block['ledger']['exploratory_selected']} exploratory top candidates lack the complete finalist evidence "
                           f"({depth_block['required_rows_per_candidate']} prediction rows with geometry) and are not eligible for the final pool; they are labelled "
                           f"'{ED.EXPLORATORY_LABEL}'.")
    if depth_block and depth_block.get("n_ranked_incomplete"):
        limitations.append(f"{depth_block['n_ranked_incomplete']} of {n_ranked} ranked candidates have incomplete finalist evidence (the evidence-depth gate is "
                           f"{depth_block['require']!r}).")
    if pw_block and not pw_block["enabled"]:
        limitations.append(pw_block["warning"] + ".")
    elif pw_block and pw_block.get("local_view") is None:
        limitations.append((pw_block.get("warnings") or [""])[0] + ".")
    guards = {"controls_excluded": True, "control_guard_source": ctx.guard.source, "fixtures_excluded": not test_mode,
              "allowed_run_stages": sorted(allowed_stages - set(S.NEVER_EXPORTABLE_STAGES)), "controls_never_exportable": True,
              "duplicates_refused": True, "alphabet_length_checked": list(ctx.seq_rules), "identity_scan": "pass", "directive_scan": "pass",
              "structure_chain_sequence_equals_csv_sequence": all(v is not None and v.get("chain_sequence_equals_csv_sequence") for k, v in structure_info.items()
                                                                  if k in set(ranked["cand_id"]) | set(reserve["cand_id"])),
              "test_mode": bool(test_mode)}
    if explo is not None:          # only when the acceptance switch is on: existing guard values stay byte-identical when it is off
        guards["exploratory_format_acceptance_verified"] = True
        guards["ranking_recomputed_matches_stored"] = True
    organizer = lay.reports / "organizer_questions.md"
    refs = {"ranking_procedure": "reports/ranking_procedure.md" if (lay.reports / "ranking_procedure.md").exists() else None,
            "organizer_questions": "reports/organizer_questions.md" if organizer.exists() else None,
            "format_decisions": sorted(p for p in {str(x) for x in cand["fmt_decision_path"].dropna().unique()}) if len(cand) else [],
            "requirements": reqs.get("source")}
    exported_not_confirmed = any(bool((fr["fmt_terminus_compatibility"] != "confirmed").any()) for fr in (ranked, reserve, review) if len(fr))
    format_unresolved = bool(fam_unres) or exported_not_confirmed or not fmt_by_family      # no family information at all is not a resolved format
    if status not in S.VOCAB["readiness_status"] or status.startswith("ready"):
        raise ExportRefused(f"internal error: readiness status {status!r} is not in the vocabulary or claims readiness")
    if applied and not format_unresolved:
        raise ExportRefused("internal error: the exploratory-format acceptance is applied but format_unresolved is false")
    return {
        "schema_version": 1, "export_version": EXPORT_VERSION, "generated_utc": now, "status": status,
        "status_meaning": {"no_candidates": "nothing exportable in the ledger", "no_cleared_candidates": "candidates exist only in the review bundle (unresolved issues)",
                           "partial_shortfall": "fewer cleared candidates than the target/track minimum",
                           "complete_pending_human_review": "target count of cleared candidates reached; human review, organiser questions and any "
                                                            "experimental validation remain outstanding (this is NOT a submission-ready claim)",
                           "partial_shortfall_exploratory_format": "fewer cleared candidates than the target/track minimum; the cleared candidates exist only under the "
                                                                   "user-accepted exploratory-format hypothesis and the tested terminal format is unresolved (this is NOT "
                                                                   "a submission-ready claim)",
                           "complete_pending_human_review_exploratory_format": "target count of cleared candidates reached under the user-accepted exploratory-format "
                                                                               "hypothesis; the tested terminal format is unresolved; human review, organiser questions "
                                                                               "and any experimental validation remain outstanding (this is NOT a submission-ready claim)"}[status],
        "format_unresolved": format_unresolved,
        "exploratory_format": _exploratory_block(explo),
        "evidence_depth": dict(depth_block) if depth_block else {"require": None, "rederived_from_ledger": False},
        "pairwise_identity": dict(pw_block) if pw_block else None,
        "experimental_status": EXPERIMENTAL_STATUS, "computational_only_notice": COMPUTATIONAL_NOTICE,
        "submission": {"automatic_external_submission": False, "submitted": False, "human_review_required": True},
        "track": dict(cap_info),
        "counts": {"ranked": n_ranked, "reserve": n_reserve, "review_bundle_total": n_review_total, "review_bundle_exported": len(review),
                   "target": target, "cap": cap, "reserve_target": int(campaign["campaign"].get("reserve_target", 10)),
                   "shortfall_vs_target": max(0, min(target, cap) - n_ranked), "unique_real_candidates_in_ledger": n_real},
        "meets_track_minimum": None if min_req is None else bool(n_ranked >= min_req),
        "rank_mode": {"mode": rank_report.get("mode"), "label": rank_report.get("mode_label"), "reasons": rank_report.get("mode_reasons"),
                      "calibrated_thresholds": rank_report.get("calibrated_thresholds")},
        "unresolved": {"terminal_format": {"families_unresolved_or_without_decision": fam_unres, "families_plausible_not_documented": fam_plaus,
                                           "ranked_candidates_plausible_not_documented": n_plausible},
                       "terminal_format_unresolved_flag": bool(fam_unres) or any(b["code"] == "FORMAT_UNRESOLVED" for b in blockers),
                       "novelty_unresolved_flag": any(b["code"].startswith(("NOVELTY_", "ORIGIN_", "AXIS_MISSING:novelty")) for b in blockers),
                       "independent_evaluation_missing": any(b["code"] == "EVAL_MISSING" for b in blockers)},
        "blockers": blockers, "limitations": limitations, "guards": guards,
        "funnel": {k: tables.state.get("counts", {}).get(k) for k in ("n_candidates", "n_lineages", "n_predictions")}
        | _funnel_compact(lay),
        "inputs": {"ledger_base_signature": tables.state["base_signature"], "ranking_sha256": rank_report.get("ranking_sha256"),
                   "ranking_config_sha256": rank_report.get("config_sha256"), "campaign_config_sha256": rank_report.get("campaign_sha256"),
                   "ledger_output_sha256": {k: v["sha256"] for k, v in tables.state["outputs"].items()}},
        "references": refs,
    }


def _depth_counts(ids: Sequence[str], depth_now: Mapping[str, Mapping[str, Any]] | None) -> dict[str, int]:
    out = {d: 0 for d in ED.DEPTHS} | {"unknown": 0}
    for c in ids:
        d = (depth_now or {}).get(str(c), {}).get("depth")
        out[d if d in ED.DEPTH_RANK else "unknown"] += 1
    return out


def _depth_block(require: str, spec: "ED.DepthSpec | None", depth_now: Mapping[str, Mapping[str, Any]] | None, cap_info: Mapping[str, Any], reserve_target: int,
                 cand: pd.DataFrame, ranked: pd.DataFrame, reserve: pd.DataFrame, review: pd.DataFrame, rank_report: Mapping[str, Any]) -> dict[str, Any]:
    """readiness.json ``evidence_depth``: counts by depth (re-derived from the ledger), the exploratory / provisional / final selections, the exact shortfalls and
    the composition of the exported pool (effective independent root lineages, pose groups, ...). Additive: absent information stays null, never 0."""
    if spec is None or depth_now is None:
        return {"require": require, "rederived_from_ledger": False, "note": "no required-row list in this root: evidence depth was not computed"}
    cap, target = int(cap_info["cap"]), int(cap_info["target"])

    def flag(col: str) -> pd.DataFrame:
        return cand[cand[col].fillna(False).astype(bool)] if len(cand) and col in cand.columns else cand.iloc[0:0]

    gated = cand[cand["rank_position"].notna()] if len(cand) else cand
    expl, expl_res, prov = flag("rank_selected_exploratory"), flag("rank_reserve_exploratory"), flag("rank_selected_provisional")
    inc = lambda frame: int(sum(1 for c in frame["cand_id"] if depth_now.get(str(c), {}).get("depth") != "complete"))   # noqa: E731
    blocked_only = int((rank_report.get("evidence_depth") or {}).get("n_export_eligible_blocked_by_depth_only") or 0)
    n_ranked_inc, n_res_inc = inc(ranked), inc(reserve)
    sf_final = ED.shortfall(len(ranked), len(reserve), cap, target, reserve_target)
    sf_prov = ED.shortfall(len(prov), 0, cap, target, reserve_target)
    prov_text = ED.shortfall_text("provisional pool", sf_prov, with_reserve=False)
    ledger_blk = {"gated_in": int(len(gated)), "gated_in_by_depth": _depth_counts(list(gated["cand_id"]), depth_now),
                  "exploratory_selected": int(len(expl)), "exploratory_selected_by_depth": _depth_counts(list(expl["cand_id"]), depth_now), "exploratory_incomplete": inc(expl),
                  "exploratory_reserve": int(len(expl_res)), "exploratory_reserve_by_depth": _depth_counts(list(expl_res["cand_id"]), depth_now),
                  "exploratory_reserve_incomplete": inc(expl_res),
                  "provisional_depth_gated": int(len(prov)), "export_eligible_blocked_by_depth_only": blocked_only}
    effect = bool(require != "any" and (ledger_blk["exploratory_incomplete"] > 0 or ledger_blk["exploratory_reserve_incomplete"] > 0 or blocked_only > 0))
    return {
        "require": require, "rederived_from_ledger": True, "required_rows_per_candidate": spec.n_required, "required_rows": spec.as_report(), "meaning": R.DEPTH_MEANING,
        "ledger": ledger_blk,
        "final_pool": {"n_ranked": int(len(ranked)), "n_reserve": int(len(reserve)), "ranked_by_depth": _depth_counts(list(ranked["cand_id"]), depth_now),
                       "reserve_by_depth": _depth_counts(list(reserve["cand_id"]), depth_now), "shortfall": sf_final,
                       "shortfall_text": ED.shortfall_text("final pool", sf_final), "composition": ED.pool_summary(ranked), "reserve_composition": ED.pool_summary(reserve)},
        "provisional_pool": {"n": int(len(prov)), "shortfall": sf_prov, "shortfall_text": prov_text, "composition": ED.pool_summary(prov)},
        "review_bundle": {"n_exported": int(len(review)), "by_depth": _depth_counts(list(review["cand_id"]), depth_now),
                          "n_labelled_exploratory": int(sum(1 for v in review["rank_pool_label"] if v == ED.EXPLORATORY_LABEL)) if len(review) else 0},
        "n_ranked_incomplete": n_ranked_inc + n_res_inc, "depth_effect": effect,
    }


def _funnel_compact(lay: Layout) -> dict[str, Any]:
    f = lay.ledger / "funnel.json"
    if not f.exists():
        return {}
    fun = json.loads(f.read_text())
    return {"candidates": fun.get("candidates", []), "lineages": fun.get("lineages", []), "excluded": fun.get("excluded")}


# --------------------------------------------------------------------------------------------- CLI


def _cmd_export(args: argparse.Namespace) -> int:
    lay = Layout(Path(args.root)) if args.root else Layout.default()
    try:
        res = export_portfolio(lay, out_dir=Path(args.out_dir) if args.out_dir else None, test_mode=args.test_mode,
                               allow_stages=args.allow_stage or (), dry_run=args.dry_run)
    except ExportRefused as e:
        print(f"glp1r export REFUSED: {e}")
        for p in e.problems[:40]:
            print("  -", p)
        return 2
    except (R.ConfigError, L.LedgerError, FileNotFoundError, ValueError) as e:
        print(f"glp1r export: {type(e).__name__}: {e}")
        return 2
    c = res.readiness["counts"]
    print(f"export status: {res.status}{' (dry run, nothing written)' if not res.written else ''}")
    print(f"ranked={c['ranked']} reserve={c['reserve']} review_bundle={c['review_bundle_total']} target={c['target']} cap={c['cap']} "
          f"shortfall={c['shortfall_vs_target']}")
    ef = res.readiness.get("exploratory_format") or {}
    if ef.get("switch_enabled"):
        print(f"exploratory-format acceptance: ON id={ef['acceptance_id']} accepted_utc={ef['accepted_utc']} ranked relying on it: {ef['n_ranked_relying']} "
              f"reserve: {ef['n_reserve_relying']} (format_unresolved={res.readiness['format_unresolved']})")
    for b in res.readiness["blockers"][:12]:
        print(f"  blocker {b['code']}: {b['n_candidates']} candidate(s)")
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("export", help="write the ranked CSV, review bundle, metadata, structures, review sheets and readiness for human review")
    p.add_argument("--out-dir", default=None, help="default: <root>/submission")
    p.add_argument("--allow-stage", action="append", choices=[s for s in S.VOCAB["run_stage"] if s not in S.NEVER_EXPORTABLE_STAGES],
                   help="allow candidates from this run stage (smoke/pilot excluded by default; must match the ranking)")
    p.add_argument("--test-mode", action="store_true", help="software-fixture mode (only outside the real project tree)")
    p.add_argument("--dry-run", action="store_true", help="run every guard and build everything, write nothing")
    p.add_argument("--root", default=None, help="project root (default: the installed project)")
    p.set_defaults(func=_cmd_export)

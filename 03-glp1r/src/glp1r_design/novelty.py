"""Novelty screen: provenance, sequence novelty, structural novelty and eligibility review (`glp1r novelty ...`).

Four SEPARATE outputs per candidate (docs/data_contracts.md, prefix `nov_`):
  origin_compliance      pass_documented_de_novo | review_required | hard_fail      (provenance records + sequence cross-check)
  seq_search_status      complete_no_significant_match | complete_review | complete_hard_match | incomplete
  struct_search_status   same vocabulary
  eligibility_review     rejected | review_required | computational_review_cleared  (+ reason codes + review_rationale)

Principles: a missing database, an unsupported length or a failed command is `incomplete`
and can never be a pass. Common helices and approximate blog levels are annotations, not competition cutoffs.
Ambiguous short matches need review; documented known-binder derivation and exact copies fail. Local search results are
APPROXIMATIONS of Adaptyv's annotation. Computational prediction is never experimental evidence.
"""
from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import datetime as _dt
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import novelty_refs as R
from . import novelty_seq as S
from . import novelty_struct as T
from . import paths
from .common import (CANONICAL_AA, atomic_write_json, atomic_write_text, code_fingerprint, get_logger, input_signature, is_done, json_hash,
                     load_yaml, mark_done, mark_failed, read_json, seq_hash, sha256_file, sha256_text, utc_now_iso, validate_sequence, write_manifest)

VERSION = "0.2.0"
POLICY_ID = "glp1r_faq8_2026_10_13"
CONFIG_PATH = paths.CONFIGS / "novelty.yaml"
log = get_logger("glp1r.novelty")

ORIGIN = ("pass_documented_de_novo", "review_required", "hard_fail")
SEQ_STATUS = ("complete_no_significant_match", "complete_informational_matches", "complete_review", "complete_hard_match", "incomplete")
CLEAR_SEARCH_STATUSES = ("complete_no_significant_match", "complete_informational_matches")
ELIGIBILITY = ("rejected", "review_required", "computational_review_cleared")
FAMILY_CODES = {"A_ext_peptide_25_39": "PEP1", "A_ext_peptide_40_50": "PEP2", "B_compact_50_90": "CMP"}


# ================================================================================================== configuration
def deep_merge(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(a))
    for k, v in b.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _expand(p: str, cfg_paths: Mapping[str, str]) -> str:
    for k, v in cfg_paths.items():
        p = p.replace("${" + k + "}", str(v))
    p = os.path.expandvars(p)
    if not os.path.isabs(p):
        p = str(paths.ROOT / p)
    return p


def load_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    path = Path(path) if path else CONFIG_PATH
    cfg = load_yaml(path)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["_config_path"] = str(path)
    cfg["_config_sha256"] = sha256_file(path)
    for grp in ("sequence", "structure"):
        for db in cfg["databases"][grp]:
            if "path" in db:
                db["path_resolved"] = _expand(db["path"], cfg["paths"])
    ka = cfg["databases"]["known_agonist_structures"]
    ka["dir_resolved"] = _expand(ka["dir"], cfg["paths"])
    return cfg


def validate_config(cfg: Mapping[str, Any]) -> list[str]:
    """Structural sanity of a config (used by tests and at run start)."""
    problems: list[str] = []
    for key in ("paths", "tools", "databases", "mmseqs", "diamond", "foldseek", "provenance", "sequence_decision", "structure_decision", "review", "competition_policy"):
        if key not in cfg:
            problems.append(f"missing section {key}")
    if problems:
        return problems
    if cfg["competition_policy"].get("id") != POLICY_ID:
        problems.append("unsupported competition policy; update code and evidence together")
    labels = [d["label"] for g in ("sequence", "structure") for d in cfg["databases"][g]]
    if len(labels) != len(set(labels)):
        problems.append("duplicate database labels")
    for d in cfg["databases"]["sequence"]:
        if d["kind"] not in ("internal_known", "mmseqs", "diamond"):
            problems.append(f"unknown kind for {d['label']}")
        if d["kind"] != "internal_known" and "path" not in d:
            problems.append(f"{d['label']} has no path")
    sd = cfg["sequence_decision"]
    for part in ("hard", "review"):
        for w in sd["known_ligand"][part]["window_identical_min"]:
            if int(w) not in [int(x) for x in sd["windows"]]:
                problems.append(f"window {w} in known_ligand.{part} not in windows")
    for sc in cfg.get("sensitivity", []):
        base = {k: v for k, v in sc.items() if k != "name"}
        merged = deep_merge(cfg, base)
        for k in base:
            if k not in cfg:
                problems.append(f"sensitivity {sc['name']}: unknown section {k}")
        _ = merged
    return problems


# ================================================================================================== candidates
@dataclasses.dataclass
class Candidate:
    cand_id: str
    sequence: str
    family: str = ""
    lineage_id: str = ""
    parent_cand_id: str = ""
    optimization_steps: list[str] = dataclasses.field(default_factory=list)
    struct_path: str = ""
    chain_hint: str = ""
    raw: dict[str, str] = dataclasses.field(default_factory=dict)
    problems: list[str] = dataclasses.field(default_factory=list)

    @property
    def seq_hash(self) -> str:
        return seq_hash(self.sequence)

    @property
    def length(self) -> int:
        return len(self.sequence)


def _first(raw: Mapping[str, str], names: Sequence[str]) -> str:
    for n in names:
        for key in (n, "id_" + n, "gen_" + n, "seq_" + n):
            v = raw.get(key)
            if v is not None and str(v).strip() != "":
                return str(v).strip()
    return ""


def lookup(raw: Mapping[str, str], name: str) -> str:
    """Field lookup tolerant of the ledger's column prefixes (id_/gen_)."""
    base = re.sub(r"^(id_|gen_)", "", name)
    for key in (name, base, "gen_" + base, "id_" + base):
        v = raw.get(key)
        if v is not None and str(v).strip() != "":
            return str(v).strip()
    return ""


def parse_steps(v: str) -> list[str]:
    v = (v or "").strip()
    if not v or v.lower() in ("null", "none", "[]", "nan"):
        return []
    if v.startswith("["):
        try:
            return [json.dumps(x, sort_keys=True) if not isinstance(x, str) else x for x in json.loads(v)]
        except json.JSONDecodeError:
            pass
    return [p.strip() for p in re.split(r"[;|]", v) if p.strip()]


def read_candidates(path: str | Path, cfg: Mapping[str, Any]) -> list[Candidate]:
    path = Path(path)
    prov = cfg["provenance"]
    out: list[Candidate] = []
    if path.suffix.lower() in (".fasta", ".fa", ".faa"):
        name, buf = None, []
        recs = []
        for ln in path.read_text().splitlines():
            if ln.startswith(">"):
                if name is not None:
                    recs.append((name, "".join(buf)))
                name, buf = ln[1:].split()[0] if ln[1:].split() else f"seq{len(recs)+1}", []
            else:
                buf.append(ln.strip())
        if name is not None:
            recs.append((name, "".join(buf)))
        rows = [{"cand_id": n, "sequence": s} for n, s in recs]
    else:
        delim = "," if path.suffix.lower() == ".csv" else "\t"
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = [dict(r) for r in csv.DictReader(fh, delimiter=delim)]
    for i, r in enumerate(rows):
        r = {k.strip(): (v if v is not None else "") for k, v in r.items() if k}
        seq = _first(r, prov["sequence_aliases"]).upper().replace(" ", "")
        cid = _first(r, prov["id_aliases"])
        fam = _first(r, ["family"])
        probs: list[str] = []
        if not seq:
            probs.append("empty sequence")
        if not cid:
            cid = f"G1R-{FAMILY_CODES.get(fam, 'UNK')}-{seq_hash(seq) if seq else f'row{i + 1}'}"
        probs += validate_sequence(seq) if seq else []
        out.append(Candidate(
            cand_id=cid, sequence=seq, family=fam, lineage_id=_first(r, ["lineage_id"]), parent_cand_id=_first(r, ["parent_cand_id"]),
            optimization_steps=parse_steps(_first(r, ["optimization_steps"])),
            struct_path=_first(r, ["struct_path", "structure_path", "pred_structure_path", "structure_file"]),
            chain_hint=_first(r, ["binder_chain", "chain_id", "struct_chain"]), raw=r, problems=probs))
    return out


# ================================================================================================== known-ligand set
@dataclasses.dataclass
class LigandSet:
    ligands: dict[str, R.KnownLigand]
    targets: dict[str, str]                    # target id -> sequence (variants included)
    base_of: dict[str, str]                    # target id -> ligand id
    cls_of: dict[str, str]                     # target id -> 'ligand' | 'relative' | 'antibody'
    agonist_ref: dict[str, bool]
    index_ligand: S.TargetIndex
    index_relative: S.TargetIndex
    seq_to_ids: dict[str, list[str]]
    n_res_ligand: int
    n_res_relative: int

    @classmethod
    def build(cls, ligands: Sequence[R.KnownLigand]) -> "LigandSet":
        targets: dict[str, str] = {}
        base_of: dict[str, str] = {}
        cls_of: dict[str, str] = {}
        agon: dict[str, bool] = {}
        for r in ligands:
            for k, v in r.all_sequences().items():
                tid = r.id + (f"__Aib{k}" if k else "")
                targets[tid] = v
                base_of[tid] = r.id
                c = "antibody" if r.category == "antibody_binder" else ("ligand" if r.is_glp1r_ligand else "relative")
                cls_of[tid] = c
                agon[tid] = c == "ligand" and r.glp1r_role not in ("antagonist", "binder")
        lig = {t: s for t, s in targets.items() if cls_of[t] == "ligand"}
        rel = {t: s for t, s in targets.items() if cls_of[t] == "relative"}
        return cls({r.id: r for r in ligands}, targets, base_of, cls_of, agon, S.TargetIndex.build(lig), S.TargetIndex.build(rel),
                   R.known_sequence_index(ligands), sum(map(len, lig.values())), sum(map(len, rel.values())))


def _priority(tid: str) -> tuple:
    """Prefer curated natural/drug records over PDB sweep records and primary sequences over Aib variants when scores tie."""
    return (("__Aib" in tid), tid.startswith("KL-PDB-"), tid)


def known_ligand_local(seq: str, ls: LigandSet, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Exhaustive local comparison of `seq` with every known sequence. No search heuristics."""
    wins = [int(w) for w in cfg["sequence_decision"]["windows"]]
    out: dict[str, Any] = {"exact": [], "candidate_in_known": [], "known_in_candidate": [], "windows": {}, "longest_exact": {}, "sw": {}}
    rel = S.substring_relations(seq, {t: s for t, s in ls.targets.items()})
    out["exact"] = sorted(rel["identical"], key=_priority)
    out["candidate_in_known"] = sorted(rel["query_in_target"], key=_priority)
    out["known_in_candidate"] = sorted(rel["target_in_query"], key=_priority)
    for name, idx in (("ligand", ls.index_ligand), ("relative", ls.index_relative)):
        w = S.window_scan(seq, idx, wins)
        out["windows"][name] = {int(k): [dataclasses.asdict(h) for h in v[:3]] for k, v in w.items()}
        ln, seg, tid, qp, tp = S.longest_exact_match(seq, idx)
        out["longest_exact"][name] = {"length": ln, "segment": seg, "target": tid, "query_start": qp, "target_start": tp}
        tg = {t: s for t, s in ls.targets.items() if ls.cls_of[t] == name}
        n_res = ls.n_res_ligand if name == "ligand" else ls.n_res_relative
        alns = S.local_align(seq, tg, top=8, total_target_residues=n_res)
        alns.sort(key=lambda a: (-a.score, _priority(a.target_id)))
        out["sw"][name] = alns
    ab = {t: s for t, s in ls.targets.items() if ls.cls_of[t] == "antibody"}
    out["sw"]["antibody"] = S.local_align(seq, ab, top=2) if ab else []
    return out


def _best_agonist(local: Mapping[str, Any], ls: LigandSet) -> S.LocalAlignment | None:
    cands = [a for a in local["sw"]["ligand"] if ls.agonist_ref.get(a.target_id)]
    return cands[0] if cands else None


# ================================================================================================== provenance
@dataclasses.dataclass
class Reason:
    domain: str            # origin | seq | struct | elig
    code: str
    severity: str          # hard | review | incomplete | info
    message: str
    evidence: dict[str, Any] = dataclasses.field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class ProvenanceContext:
    cfg: Mapping[str, Any]
    ligands: LigandSet
    known_hashes: set[str]
    candidates: Mapping[str, Candidate]
    extra_parents: Mapping[str, Candidate]
    _memo: dict[str, tuple[str, list[Reason]]] = dataclasses.field(default_factory=dict)


def apply_competition_policy(reasons: Sequence[Reason], cfg: Mapping[str, Any]) -> list[Reason]:
    """Separate evidence/annotations from FAQ 8 violations without altering measurements.

    The challenge publishes no numerical novelty cutoff. Historical reason codes
    (e.g. GRAFT_WINDOW) identify detectors, not proof that a graft occurred.
    """
    policy = cfg["competition_policy"]
    out = []
    for r in reasons:
        severity = r.severity
        if r.code in policy["informational_codes"]:
            severity = "info"
        elif r.code in policy["review_only_codes"] or any(r.code.startswith(p) for p in policy["review_only_prefixes"]):
            severity = "review"
        out.append(dataclasses.replace(r, severity=severity))
    return out


def _falsy(v: str, cfg: Mapping[str, Any]) -> bool:
    return v.strip().lower() in [x.lower() for x in cfg["provenance"]["falsy"]]


def _truthy(v: str, cfg: Mapping[str, Any]) -> bool:
    return v.strip().lower() in [x.lower() for x in cfg["provenance"]["truthy"]]


def assess_provenance(c: Candidate, ctx: ProvenanceContext, _stack: tuple[str, ...] = ()) -> tuple[str, list[Reason]]:
    """Provenance-only origin status from the candidate's ancestry / generation record."""
    if c.cand_id in ctx._memo:
        return ctx._memo[c.cand_id]
    cfg = ctx.cfg
    pc = cfg["provenance"]
    pats = [re.compile(p, re.I) for p in pc["known_ligand_name_patterns"]]
    reasons: list[Reason] = []

    def hard(code: str, msg: str, **ev: Any) -> None:
        reasons.append(Reason("origin", code, "hard", msg, ev))

    def review(code: str, msg: str, **ev: Any) -> None:
        reasons.append(Reason("origin", code, "review", msg, ev))

    # 1. sequence identical to a known binder (sequence-level evidence of a known origin)
    if c.sequence in ctx.ligands.seq_to_ids:
        hard("ORIG_IDENTICAL_KNOWN_BINDER", "candidate sequence is identical to a known ligand/peptide", ids=ctx.ligands.seq_to_ids[c.sequence][:6])
    # 2. parent
    parent = c.parent_cand_id
    if parent:
        m = re.match(r"^G1R-[A-Z0-9]+-([0-9a-f]{12})$", parent)   # family codes PEP1/PEP2 contain digits
        if parent in ctx.ligands.ligands or parent.startswith(("KL-", "CTRL-")) or (m and m.group(1) in ctx.known_hashes) or any(p.search(parent) for p in pats):
            hard("ORIG_PARENT_KNOWN_BINDER", f"parent {parent} is a known binder/control", parent=parent)
        else:
            if not c.optimization_steps:
                review("ORIG_OPTIMIZATION_STEPS_MISSING", "parent_cand_id is set but optimization_steps are not listed", parent=parent)
            prow = ctx.candidates.get(parent) or ctx.extra_parents.get(parent)
            if prow is None:
                review("ORIG_PARENT_UNVERIFIED", "parent candidate record not available; its own ancestry cannot be checked", parent=parent)
            elif parent in _stack or parent == c.cand_id:
                review("ORIG_PARENT_CYCLE", "ancestry contains a cycle; origin is unresolved", stack=list(_stack))
            else:
                pst, prs = assess_provenance(prow, ctx, _stack + (c.cand_id,))
                if pst == "hard_fail":
                    hard("ORIG_PARENT_ORIGIN_HARD_FAIL", "the parent failed the origin check", parent=parent)
                elif pst == "review_required":
                    review("ORIG_PARENT_ORIGIN_UNRESOLVED", "the parent's origin is unresolved", parent=parent)
    # 3. explicit known-ligand-input flags
    explicit_free = False
    for f in pc["known_ligand_input_false_fields"]:
        v = lookup(c.raw, f)
        if v == "":
            continue
        if _truthy(v, cfg):
            hard("ORIG_KNOWN_LIGAND_INPUT", f"generation record states known-ligand input ({f}={v})", field=f)
        elif _falsy(v, cfg):
            explicit_free = True
    for f in pc["ligand_free_true_fields"]:
        v = lookup(c.raw, f)
        if v and _truthy(v, cfg):
            explicit_free = True
    # 4. a known binder named in a generation-INPUT field
    for f in pc["ligand_input_fields"]:
        v = c.raw.get(f) if f in c.raw else lookup(c.raw, f)
        if f == "optimization_steps":
            v = " ".join(c.optimization_steps)
        if f == "parent_cand_id":
            continue
        if v and any(p.search(v) for p in pats):
            review("ORIG_KNOWN_LIGAND_NAMED_IN_INPUT", f"field {f} names a known GLP1R ligand; inspect actual inputs ({v[:80]})", field=f, value=v[:120])
    seed_seq = lookup(c.raw, "gen_seed_sequence")
    if seed_seq:
        sq = seed_seq.upper()
        if sq in ctx.ligands.seq_to_ids:
            hard("ORIG_SEED_SEQUENCE_KNOWN_BINDER", "generation was seeded with a sequence that matches a known ligand", seed=sq[:60])
        else:
            review("ORIG_SEED_SEQUENCE_PRESENT", "generation record lists a seed sequence; allowed only for within-campaign optimisation (parent must be documented)")
    # 5. recipe/notes text (the target name itself is allowed)
    for f in pc["review_text_fields"]:
        v = lookup(c.raw, f)
        if v and any(p.search(v) for p in pats):
            review("ORIG_KNOWN_LIGAND_TEXT_IN_RECORD", f"field {f} mentions a known ligand name; inspect ({v[:80]})", field=f)
    # 6. completeness of the ancestry record
    missing = [f for f in pc["required_nonempty"] if not (lookup(c.raw, f) or (f == "lineage_id" and c.lineage_id))]
    for f in pc["required_present"]:
        if lookup(c.raw, f) == "" and lookup(c.raw, "seed") == "":
            missing.append(f)
    if missing:
        review("ORIG_ANCESTRY_UNDOCUMENTED", "required ancestry/generation fields are empty: " + ", ".join(missing), missing=missing)
    if pc["require_explicit_ligand_free_flag"] and not explicit_free and not any(r.code == "ORIG_KNOWN_LIGAND_INPUT" for r in reasons):
        review("ORIG_LIGAND_FREE_INPUT_NOT_DOCUMENTED",
               "no explicit statement that generation inputs contained no known-ligand coordinates/sequence (" + "/".join(pc["known_ligand_input_false_fields"]) + "=false)")
    reasons = apply_competition_policy(reasons, cfg)
    status = "hard_fail" if any(r.severity == "hard" for r in reasons) else ("review_required" if any(r.severity == "review" for r in reasons) else "pass_documented_de_novo")
    ctx._memo[c.cand_id] = (status, reasons)
    return status, reasons


# ================================================================================================== sequence decision
@dataclasses.dataclass
class DbStatus:
    label: str
    ok: bool
    note: str = ""
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)


def decide_known_ligand(local: Mapping[str, Any], seq: str, ls: LigandSet, cfg: Mapping[str, Any]) -> list[Reason]:
    kl = cfg["sequence_decision"]["known_ligand"]
    hard, rev = kl["hard"], kl["review"]
    out: list[Reason] = []
    relatives_review_only = kl.get("relatives_review_only", True)

    def add(sev: str, code: str, msg: str, **ev: Any) -> None:
        out.append(Reason("seq", code, sev, msg, ev))

    for tid in local["exact"]:
        cls = ls.cls_of[tid]
        add("hard", "SEQ_IDENTICAL_KNOWN" if cls != "relative" else "SEQ_IDENTICAL_KNOWN_PROTEIN", f"identical to known {cls} sequence {tid}", target=tid)
        break
    if hard.get("candidate_is_fragment_of_known"):
        for tid in local["candidate_in_known"]:
            sev = "hard" if (ls.cls_of[tid] != "relative" or not relatives_review_only) else "review"
            add(sev, "SEQ_FRAGMENT_OF_KNOWN", f"candidate is a contiguous fragment of {tid}", target=tid)
            break
    for tid in local["known_in_candidate"]:
        if len(ls.targets[tid]) >= hard["known_embedded_min_len"]:
            sev = "hard" if (ls.cls_of[tid] != "relative" or not relatives_review_only) else "review"
            add(sev, "SEQ_CONTAINS_KNOWN", f"candidate contains the complete known sequence {tid} ({len(ls.targets[tid])} aa) - padding/dilution", target=tid)
            break
    for cls_name in ("ligand", "relative"):
        review_only = cls_name == "relative" and relatives_review_only
        # windows
        for w_s, k_hard in hard["window_identical_min"].items():
            w = int(w_s)
            hs = local["windows"][cls_name].get(w, [])
            if hs and hs[0]["identical"] >= k_hard:
                h = hs[0]
                add("review" if review_only else "hard", "SEQ_GRAFT_WINDOW" if not review_only else "SEQ_RELATIVE_WINDOW",
                    f"{h['identical']}/{w} identical residues to {h['target_id']} (query {h['query_start']}: {h['query_segment']} vs {h['target_segment']})",
                    window=w, identical=h["identical"], target=h["target_id"], query_start=h["query_start"], query_segment=h["query_segment"], target_segment=h["target_segment"])
        for w_s, k_rev in rev["window_identical_min"].items():
            w = int(w_s)
            hs = local["windows"][cls_name].get(w, [])
            if hs and hs[0]["identical"] >= k_rev and not low_complexity_window(hs[0]["query_segment"]):
                h = hs[0]
                add("review", "SEQ_WINDOW_REVIEW" if cls_name == "ligand" else "SEQ_RELATIVE_WINDOW",
                    f"{h['identical']}/{w} identical residues to {h['target_id']} (query {h['query_start']}: {h['query_segment']} vs {h['target_segment']})",
                    window=w, identical=h["identical"], target=h["target_id"], query_start=h["query_start"], query_segment=h["query_segment"], target_segment=h["target_segment"])
        # alignments (scattered identities in a heavily gapped alignment are chance, not derivation: gap-fraction filter)
        for a in local["sw"][cls_name]:
            if a.gaps > hard.get("max_gap_fraction", 0.15) * max(1, a.alnlen):
                continue
            if a.evalue_approx <= hard.get("alignment_evalue_max", float("inf")) and \
                    ((a.tcov >= hard["alignment_tcov_min"] and a.pident >= hard["alignment_pident_min"]) or a.ident_query >= hard["query_identity_min"]):
                add("review" if review_only else "hard", "SEQ_DERIVATIVE_ALIGNMENT" if not review_only else "SEQ_RELATIVE_ALIGNMENT",
                    f"local alignment to {a.target_id}: pident {a.pident:.0f}% over {a.alnlen}, query identity {a.ident_query:.2f}, target coverage {a.tcov:.2f}",
                    target=a.target_id, pident=a.pident, alnlen=a.alnlen, ident_query=a.ident_query, tcov=a.tcov, qcov=a.qcov)
                break
            if low_complexity_window(a.qaln.replace("-", "")):         # <=3 distinct residues (e.g. an A/E/K helix): chance identity, not family evidence (hard rules above still apply)
                continue
            if a.evalue_approx <= rev.get("alignment_evalue_max", float("inf")) and \
                    ((a.pident >= rev["alignment_pident_min"] and a.alnlen >= rev["alignment_min_alnlen"]) or a.ident_query >= rev["query_identity_min"]):
                add("review", "SEQ_KNOWN_FAMILY_ALIGNMENT",
                    f"local alignment to {a.target_id}: pident {a.pident:.0f}% over {a.alnlen}, query identity {a.ident_query:.2f}",
                    target=a.target_id, pident=a.pident, alnlen=a.alnlen, ident_query=a.ident_query, tcov=a.tcov, qcov=a.qcov)
                break
    for a in local["sw"].get("antibody", []):
        if a.gaps <= hard.get("max_gap_fraction", 0.15) * max(1, a.alnlen) and a.pident >= rev["alignment_pident_min"] and a.alnlen >= rev["alignment_min_alnlen"] \
                and a.evalue_approx <= rev.get("alignment_evalue_max", float("inf")):
            add("review", "SEQ_KNOWN_ANTIBODY_BINDER_SIMILAR", f"similar to GLP1R-binding antibody chain {a.target_id}", target=a.target_id, ident_query=a.ident_query)
            break
    # one reason per (code, domain) is enough for the table; keep the strongest first
    seen: set[tuple[str, str]] = set()
    uniq = []
    for r in sorted(out, key=lambda r: (r.severity != "hard", r.code)):
        key = (r.code, r.severity)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    return dedupe_reasons(apply_competition_policy(uniq, cfg))


def low_complexity_window(seg: str) -> bool:
    return S.low_complexity(seg, max_distinct=3)


def classify_hit(h: S.Hit, category: str, cfg: Mapping[str, Any]) -> list[Reason]:
    """Reason codes (hard / review) triggered by one search hit against a database of the given category."""
    sd = cfg["sequence_decision"]
    ex = sd["external"]
    out: list[Reason] = []
    ev = {"db": h.db, "target": h.target, "pident": round(h.pident, 1), "alnlen": h.alnlen, "ident_query": round(h.ident_query, 3), "qcov": round(h.qcov, 3),
          "tcov": round(h.tcov, 3), "evalue": h.evalue, "desc": h.desc[:80]}
    cat = category.upper()
    if h.nident == h.qlen and h.tlen == h.qlen and h.alnlen == h.qlen:
        code = {"known_ligand": "SEQ_IDENTICAL_KNOWN", "proteinbase": "SEQ_IDENTICAL_PROTEINBASE"}.get(category, "SEQ_IDENTICAL_KNOWN_PROTEIN")
        out.append(Reason("seq", code, "hard", f"identical to {h.db}:{h.target}", ev))
        return apply_competition_policy(out, cfg)
    ni = ex["near_identical"]
    if h.ident_query >= ni["ident_query_min"] and h.qcov >= ni["qcov_min"] and h.alnlen >= ni["min_alnlen"]:
        # copy of a known GLP1R ligand, or of (nearly) a whole known protein = hard; a candidate that merely matches a SEGMENT of a larger natural/patent protein is
        # review (calibration 2026-10-13: simple A/E/K helical repeats matched UniRef90 segments at >90 % identity and were hard-failed by the earlier rule)
        sev = "hard" if (category == "known_ligand" or (category != "proteinbase" and h.tcov >= ni.get("whole_target_tcov_min", 0.0))) else "review"
        out.append(Reason("seq", f"SEQ_NEAR_IDENTICAL_{cat}", sev, f"near-identical ({h.ident_query:.2f} of the candidate) to {h.db}:{h.target}", ev))
        return apply_competition_policy(out, cfg)
    em = ex["embedded"]
    if h.tcov >= em["tcov_min"] and h.pident >= em["pident_min"] and h.tlen >= em["min_target_len"] and h.qlen > h.tlen * 1.15:
        sev = "hard" if category == "known_ligand" else "review"
        out.append(Reason("seq", f"SEQ_EMBEDS_KNOWN_SEGMENT_{cat}", sev, f"candidate embeds the whole known sequence {h.db}:{h.target} ({h.tlen} aa)", ev))
        return apply_competition_policy(out, cfg)
    hm = ex["homolog"]
    if h.evalue <= sd["evalue_significant"] and h.pident >= hm["pident_min"] and (h.alnlen >= hm["min_alnlen"] or h.qcov >= hm["qcov_min"]):
        out.append(Reason("seq", f"SEQ_HOMOLOG_{cat}", "review", f"homolog in {h.db}: {h.pident:.0f}% over {h.alnlen} (E {h.evalue:.1g}) {h.desc[:50]}", ev))
    sl = ex["short_local"]
    w = int(sl["window"])
    if h.win.get(w, 0) >= sl["identical_min"] and h.evalue <= sl["evalue_max"]:
        # locate the window to test low complexity
        qa, ta = h.qaln, h.taln
        if not (sl.get("ignore_low_complexity", True) and _window_low_complexity(qa, ta, w)):
            out.append(Reason("seq", f"SEQ_SHORT_LOCAL_MATCH_{cat}", "review", f"{h.win[w]}/{w} identical residues in an alignment to {h.db}:{h.target} (E {h.evalue:.1g})", ev))
    pb = ex["proteinbase_review"]
    if category == "proteinbase" and h.ident_query >= pb["ident_query_min"] and h.qcov >= pb["qcov_min"]:
        out.append(Reason("seq", "SEQ_PROTEINBASE_SIMILAR", "review", f"close relative of Proteinbase entry {h.target} (identity {h.ident_query:.2f} of the candidate)", ev))
    return apply_competition_policy(out, cfg)


def _window_low_complexity(qaln: str, taln: str, w: int) -> bool:
    import numpy as np
    m = np.fromiter((1 if (a == b and a not in "-X*") else 0 for a, b in zip(qaln, taln)), dtype=np.int32, count=len(qaln))
    if len(m) < w:
        return S.low_complexity(qaln.replace("-", ""), max_distinct=3)
    c = np.convolve(m, np.ones(w, dtype=np.int32), mode="valid")
    i = int(np.argmax(c))
    return S.low_complexity(qaln[i:i + w].replace("-", ""), max_distinct=3)


def adaptyv_level(seq_identity: float | None, struct_level: str | None, cfg: Mapping[str, Any]) -> int | None:
    """Level 1-4 of the Adaptyv novelty blog (general scale), from sequence identity (fraction) and structural level
    ('low'|'moderate'|'high'). None if either input is unknown. Re-implementation of the blog's table (approximate):
      1 essentially known: seq > 0.70 and structure >= moderate
      2 familiar:          seq > 0.70 alone, or structure high, or (seq > 0.30 and structure >= moderate)
      3 partly novel:      seq > 0.30 or structure moderate (only one of them)
      4 de novo:           seq <= 0.30 and structure < moderate"""
    if seq_identity is None or struct_level is None:
        return None
    a = cfg["sequence_decision"]["adaptyv_scale"]
    sl = {"low": 0, "moderate": 1, "high": 2}[struct_level]
    if seq_identity > a["high_seq"] and sl >= 1:
        return 1
    if seq_identity > a["high_seq"] or sl == 2 or (seq_identity > a["moderate_seq"] and sl >= 1):
        return 2
    if seq_identity > a["moderate_seq"] or sl == 1:
        return 3
    return 4


# ---------------------------------------------------------------------------------------------- per-candidate sequence evidence
@dataclasses.dataclass
class SeqEvidence:
    local: dict[str, Any]
    hits: list[S.Hit]
    db_status: dict[str, DbStatus]


def decide_sequence(cand: Candidate, ev: SeqEvidence, ls: LigandSet, cfg: Mapping[str, Any], db_cats: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Sequence-search decision for one candidate -> dict with status, reasons and summary fields."""
    sd = cfg["sequence_decision"]
    reasons: list[Reason] = []
    # completeness first
    incomplete: list[str] = []
    if cand.problems:
        reasons.append(Reason("seq", "SEQ_INVALID_SEQUENCE", "hard", "invalid candidate sequence/format: " + "; ".join(cand.problems)))
    for label, d in db_cats.items():
        st = ev.db_status.get(label)
        if d.get("required", True) and (st is None or not st.ok):
            incomplete.append(label)
            reasons.append(Reason("seq", f"SEQ_DB_{'MISSING' if st is None else 'FAILED'}:{label}", "incomplete",
                                  f"required search '{label}' " + ("was not run" if st is None else f"failed: {st.note[:120]}")))
    reasons += decide_known_ligand(ev.local, cand.sequence, ls, cfg) if not cand.problems else []
    best_by_bits: S.Hit | None = None
    max_pid_blog = 0.0
    max_pid_all = 0.0
    max_iq_blog = 0.0
    max_iq_all = 0.0
    e_sig = sd["adaptyv_scale"]["evalue_max"]
    n_sig = 0
    for h in ev.hits:
        d = db_cats.get(h.db, {})
        cat = d.get("category", "natural")
        reasons += classify_hit(h, cat, cfg)
        if best_by_bits is None or h.bits > best_by_bits.bits:
            best_by_bits = h
        if h.evalue <= e_sig and h.alnlen >= 8:
            n_sig += 1
            max_pid_all = max(max_pid_all, h.pident / 100.0)
            max_iq_all = max(max_iq_all, h.ident_query)
            if d.get("blog_db"):
                max_pid_blog = max(max_pid_blog, h.pident / 100.0)
                max_iq_blog = max(max_iq_blog, h.ident_query)
    # known-ligand local alignments also feed the 'all databases' maximum (not the blog-database one)
    for cls_name in ("ligand", "relative"):
        for a in ev.local["sw"][cls_name][:1]:
            if a.evalue_approx <= e_sig:
                max_pid_all = max(max_pid_all, a.pident / 100.0)
                max_iq_all = max(max_iq_all, a.ident_query)
    hard_r = [r for r in reasons if r.severity == "hard"]
    rev_r = [r for r in reasons if r.severity == "review"]
    if hard_r:
        status = "complete_hard_match"
    elif incomplete:
        status = "incomplete"
    elif rev_r:
        status = "complete_review"
    else:
        status = "complete_no_significant_match"
    nka = _best_agonist(ev.local, ls)
    nkl = ev.local["sw"]["ligand"][0] if ev.local["sw"]["ligand"] else None
    return {"status": status, "reasons": dedupe_reasons(reasons), "incomplete_dbs": incomplete, "best_hit": best_by_bits,
            "max_pident_blog": max_pid_blog, "max_pident_all": max_pid_all, "max_identq_blog": max_iq_blog, "max_identq_all": max_iq_all,
            "n_significant_hits": n_sig, "nearest_known_agonist": nka, "nearest_known_ligand": nkl}


def dedupe_reasons(rs: Iterable[Reason]) -> list[Reason]:
    seen: set[tuple[str, str, str]] = set()
    out = []
    order = {"hard": 0, "incomplete": 1, "review": 2, "info": 3}
    for r in sorted(rs, key=lambda r: (order.get(r.severity, 9), r.code)):
        k = (r.domain, r.code, r.severity)
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


# ================================================================================================== structure decision
def hit_coverage(h: T.StructHit, basis: str, core: tuple[int, int] | None, qlen: int) -> float:
    if basis == "core" and core:
        lo, hi = core
        ov = max(0, min(h.qend, hi) - max(h.qstart, lo) + 1)
        return ov / max(1, hi - lo + 1)
    return (h.qend - h.qstart + 1) / max(1, qlen)


def family_of_target(db_label: str, target: str, glp1r_entries: set[str], class_b_accessions: set[str]) -> str:
    t = target.lower()
    if db_label == "pdb100":
        m = re.match(r"^([0-9a-z]{4})[_-]", t)
        if m and m.group(1).upper() in glp1r_entries:
            return "glp1r_complex"
    m = re.search(r"af-([a-z0-9]+)-f", t)
    if m and m.group(1).upper() in class_b_accessions:
        return "class_b_ligand"
    return ""


def decide_structure(cand: Candidate, inst: Mapping[str, Any] | None, fs_hits: Sequence[T.StructHit], us_rows: Sequence[T.UsalignRow],
                     db_status: Mapping[str, DbStatus], cfg: Mapping[str, Any], glp1r_entries: set[str], class_b_acc: set[str],
                     required_dbs: Sequence[str]) -> dict[str, Any]:
    """Structure-search decision for one candidate structure instance."""
    sd = cfg["structure_decision"]
    reasons: list[Reason] = []
    out: dict[str, Any] = {"status": "incomplete", "reasons": reasons, "level_primary": None, "level_mutual": None, "best": {}}
    if cand.problems:
        reasons.append(Reason("struct", "STRUCT_INVALID_SEQUENCE", "incomplete", "invalid candidate sequence; structure search not attempted"))
        return out
    if inst is None or not inst.get("ok"):
        why = (inst or {}).get("reason", "no structure file found for this candidate")
        kind = (inst or {}).get("kind", "missing")
        code = {"missing": "STRUCT_NO_STRUCTURE", "not_searched": "STRUCT_SEARCH_NOT_RUN"}.get(kind, "STRUCT_CHAIN_NOT_FOUND")
        reasons.append(Reason("struct", code, "incomplete", why))
        return out
    n = int(inst["n_res"])
    if n < sd["min_chain_length"]:
        reasons.append(Reason("struct", "STRUCT_LENGTH_UNSUPPORTED", "incomplete", f"binder chain has {n} residues (< {sd['min_chain_length']})"))
        return out
    for lab in required_dbs:
        st = db_status.get(lab)
        if st is None or not st.ok:
            reasons.append(Reason("struct", f"STRUCT_DB_{'MISSING' if st is None else 'FAILED'}:{lab}", "incomplete",
                                  f"required structure search '{lab}' " + ("was not run" if st is None else f"failed: {st.note[:120]}")))
    core = (int(inst["core_start"]), int(inst["core_end"])) if inst.get("core_start") else None
    basis = sd["coverage_basis"]
    tmn = sd["tm_normalisation"]
    mod, high = sd["moderate"], sd["high"]
    lvl = {"low": 0, "moderate": 1, "high": 2}
    best_level = "low"
    best_level_mut = "low"
    best_primary: T.StructHit | None = None
    for h in fs_hits:
        cov = hit_coverage(h, basis, core, n)
        tm = h.qtm if tmn == "query" else h.mutual_tm
        lv = "high" if (tm >= high["tm_min"] and cov > high["coverage_min"]) else ("moderate" if (tm >= mod["tm_min"] and cov > mod["coverage_min"]) else "low")
        tmm = h.mutual_tm
        lvm = "high" if (tmm >= high["tm_min"] and cov > high["coverage_min"]) else ("moderate" if (tmm >= mod["tm_min"] and cov > mod["coverage_min"]) else "low")
        if lvl[lv] > lvl[best_level] or (lvl[lv] == lvl[best_level] and best_primary is not None and tm > (best_primary.qtm if tmn == "query" else best_primary.mutual_tm)):
            best_level, best_primary = lv, h
        if best_primary is None:
            best_primary = h
        if lvl[lvm] > lvl[best_level_mut]:
            best_level_mut = lvm
        nc = sd["near_copy"]
        if h.fident >= nc["fident_min"] and tm >= nc["tm_min"] and cov >= nc["coverage_min"] and h.alnlen >= nc["min_alnlen"]:
            reasons.append(Reason("struct", "STRUCT_NEAR_COPY_OF_KNOWN_STRUCTURE", "hard",
                                  f"{h.db}:{h.target} aligns with {h.fident:.2f} residue identity, TM {tm:.2f}, coverage {cov:.2f}",
                                  {"db": h.db, "target": h.target, "fident": h.fident, "tm": tm, "coverage": cov}))
        fam = family_of_target(h.db, h.target, glp1r_entries, class_b_acc)
        if fam and tm >= mod["tm_min"] and cov > mod["coverage_min"]:
            reasons.append(Reason("struct", f"STRUCT_SIMILAR_TO_{fam.upper()}", "review", f"moderate/high similarity to {fam} {h.db}:{h.target} (TM {tm:.2f}, coverage {cov:.2f})",
                                  {"db": h.db, "target": h.target, "tm": tm, "coverage": cov}))
    out["level_primary"], out["level_mutual"], out["best"] = best_level, best_level_mut, best_primary
    if best_level != "low":
        code = "STRUCT_HIGH_SIMILARITY" if best_level == "high" else "STRUCT_MODERATE_SIMILARITY"
        bp = best_primary
        reasons.append(Reason("struct", code, "review",
                              f"{best_level} structural similarity (approximate Adaptyv scale): {bp.db}:{bp.target} qTM {bp.qtm:.2f}, coverage "
                              f"{hit_coverage(bp, basis, core, n):.2f}, residue identity {bp.fident:.2f} - {bp.desc[:50]}",
                              {"db": bp.db, "target": bp.target, "qtm": bp.qtm, "ttm": bp.ttm, "fident": bp.fident}))
    ka = sd["known_agonist_similar"]
    best_us = max(us_rows, key=lambda r: r.tm_query, default=None)
    out["best_us"] = best_us
    if best_us is not None and best_us.tm_query >= ka["tm_min"] and best_us.qcov > ka["coverage_min"]:
        reasons.append(Reason("struct", "STRUCT_KNOWN_AGONIST_SIMILAR", "review",
                              f"US-align TM {best_us.tm_query:.2f} (query-normalised), coverage {best_us.qcov:.2f} to known agonist chain {best_us.target} "
                              f"(common for any helix of similar length)", {"target": best_us.target, "tm_query": best_us.tm_query, "qcov": best_us.qcov}))
    ch = sd["common_helix"]
    if inst.get("helix_fraction", 0.0) >= ch["helix_fraction_min"] and inst.get("n_helices", 99) <= ch["max_helices"]:
        reasons.append(Reason("struct", "STRUCT_COMMON_HELIX", "review",
                              f"binder chain is {inst['helix_fraction']:.0%} helix in {inst['n_helices']} helix segment(s): a common fold that can resemble known helical agonists",
                              {"helix_fraction": inst["helix_fraction"], "n_helices": inst["n_helices"]}))
    reasons = apply_competition_policy(reasons, cfg)
    incomplete = any(r.severity == "incomplete" for r in reasons)
    if any(r.severity == "hard" for r in reasons):
        out["status"] = "complete_hard_match"
    elif incomplete:
        out["status"] = "incomplete"
    elif any(r.severity == "review" for r in reasons):
        out["status"] = "complete_review"
    elif any(r.severity == "info" for r in reasons):
        out["status"] = "complete_informational_matches"
    else:
        out["status"] = "complete_no_significant_match"
    out["reasons"] = dedupe_reasons(reasons)
    return out


# ================================================================================================== eligibility
def decide_eligibility(origin: str, seq_status: str, struct_status: str, *, duplicate_of: str | None, invalid: bool, review_override: Mapping[str, Any] | None) -> str:
    if invalid or origin == "hard_fail" or seq_status == "complete_hard_match" or struct_status == "complete_hard_match" or duplicate_of:
        return "rejected"
    # Reject overrides need an explicit rule violation and evidence. Old numeric
    # rubrics may keep a case for review, but cannot manufacture a FAQ 8 failure.
    if review_override and review_override.get("decision") == "reject" and valid_review_override(review_override):
        return "rejected"
    clean = origin == "pass_documented_de_novo" and seq_status in CLEAR_SEARCH_STATUSES and struct_status in CLEAR_SEARCH_STATUSES
    if clean:
        return "computational_review_cleared"
    if review_override and review_override.get("decision") == "clear" and valid_review_override(review_override):
        # an explicit reviewer decision can clear only reviewable cases: documented ancestry and COMPLETED searches
        if origin == "pass_documented_de_novo" and seq_status in (*CLEAR_SEARCH_STATUSES, "complete_review") \
                and struct_status in (*CLEAR_SEARCH_STATUSES, "complete_review"):
            return "computational_review_cleared"
    return "review_required"


def valid_review_override(override: Mapping[str, Any]) -> bool:
    """Explicit qualitative assessment; legacy threshold-only decisions are stale."""
    required = ("reviewer", "rationale", "evidence", "sequence_diversity_assessment", "structural_diversity_assessment")
    if override.get("policy_id") != POLICY_ID or not all(str(override.get(k, "")).strip() for k in required):
        return False
    return override.get("decision") != "reject" or override.get("violated_rule") in (
        "known_binder_starting_point", "insufficient_sequence_diversity", "insufficient_structural_diversity")


def build_rationale(cfg: Mapping[str, Any], status: str, origin: str, seq: Mapping[str, Any], st: Mapping[str, Any], reasons: Sequence[Reason],
                    override: Mapping[str, Any] | None, code_fp: str) -> str:
    who = cfg["review"]["performed_by_template"].format(version=VERSION, config_sha=cfg["_config_sha256"][:12], code_fp=code_fp, utc=utc_now_iso())
    evid = f"origin={origin}; seq={seq['status']}; struct={st['status']}"
    rs = [f"{r.code}" for r in reasons if r.severity in ("hard", "review", "incomplete")]
    txt = f"{status}. Policy: {cfg['competition_policy']['id']} (FAQ 8; no published numeric novelty cutoffs). Performed by: {who}. Evidence: {evid}"
    info = [r.code for r in reasons if r.severity == "info"]
    if info:
        txt += "; non-veto annotations: " + ", ".join(info)
    if rs:
        txt += f"; reason codes: {', '.join(rs[:12])}{' ...' if len(rs) > 12 else ''}"
    if override:
        if not valid_review_override(override):
            txt += ". Override is not a valid assessment under the current competition policy"
        txt += (f". Explicit reviewer decision '{override.get('decision')}' by {override.get('reviewer', 'unknown')} on {override.get('utc', '')}: "
                f"{override.get('rationale', '')[:300]}")
    txt += ". Remaining uncertainty: " + "; ".join(cfg["review"]["standing_uncertainties"])
    return txt


def apply_overrides(cfg: Mapping[str, Any], scenario: Mapping[str, Any]) -> dict[str, Any]:
    return deep_merge(cfg, {k: v for k, v in scenario.items() if k != "name"})


# ================================================================================================== structure inventory
STRUCT_EXT = (".cif", ".mmcif", ".pdb", ".cif.gz", ".pdb.gz", ".ent")


def find_structure_files(cands: Sequence[Candidate], structures: str | Path | None) -> dict[str, list[dict[str, str]]]:
    """cand_id -> list of {path, label, chain} structure instances (kept separate; never pooled)."""
    res: dict[str, list[dict[str, str]]] = {c.cand_id: [] for c in cands}
    for c in cands:
        if c.struct_path and Path(c.struct_path).exists():
            res[c.cand_id].append({"path": c.struct_path, "label": "table", "chain": c.chain_hint})
    if not structures:
        return res
    sp = Path(structures)
    if sp.is_file():                                            # manifest: cand_id, path[, chain][, label]
        delim = "," if sp.suffix == ".csv" else "\t"
        with open(sp, newline="") as fh:
            for r in csv.DictReader(fh, delimiter=delim):
                cid = r.get("cand_id", "")
                if cid in res and r.get("path"):
                    p = Path(r["path"])
                    p = p if p.is_absolute() else sp.parent / p
                    res[cid].append({"path": str(p), "label": r.get("label", "manifest"), "chain": r.get("chain", "")})
        return res
    files = [p for p in sorted(sp.rglob("*")) if p.is_file() and p.name.lower().endswith(STRUCT_EXT)]
    by_stem: dict[str, list[Path]] = defaultdict(list)
    for p in files:
        stem = re.sub(r"\.(cif|mmcif|pdb|ent)(\.gz)?$", "", p.name, flags=re.I)
        by_stem[stem].append(p)
    for c in cands:
        for stem, ps in by_stem.items():
            if stem == c.cand_id or stem.startswith(c.cand_id + "__") or stem.startswith(c.cand_id + "_"):
                for p in ps:
                    res[c.cand_id].append({"path": str(p), "label": stem[len(c.cand_id):].lstrip("_") or "file", "chain": ""})
    return res


def prepare_structure_instance(c: Candidate, item: Mapping[str, str], out_dir: Path) -> dict[str, Any]:
    """Extract the binder chain (by entity/sequence), write a single-chain PDB, summarise secondary structure."""
    rec: dict[str, Any] = {"cand_id": c.cand_id, "label": item["label"], "source_path": item["path"], "ok": False, "kind": "file"}
    try:
        st = T.read_structure(item["path"])
    except Exception as ex:                                      # noqa: BLE001
        rec["reason"] = f"cannot read structure: {ex!r}"[:200]
        return rec
    m = T.locate_binder(st, c.sequence, chain_hint=item.get("chain") or None)
    rec.update({"relation": m.relation, "n_matching_chains": m.n_matching_chains, "chain_name": m.chain_name, "label_asym_id": m.label_asym_id,
                "entity_id": m.entity_id, "hint_mismatch": m.hint_mismatch})
    if not m.ok:
        rec["reason"] = m.reason[:300]
        return rec
    out = out_dir / f"{c.seq_hash}__{re.sub(r'[^A-Za-z0-9.-]+', '_', item['label'])[:40] or 'file'}.pdb"
    n = T.extract_chain_pdb(st, m, out, sequence=c.sequence)
    ss = T.ss_summary(out)
    rec.update({"ok": True, "pdb": str(out), "n_res": n, **{k: v for k, v in ss.items() if k != "n_res"}})
    return rec


# ================================================================================================== run orchestration
class Run:
    """One novelty run directory: out/{run_config.json, candidates.tsv, provenance, seq/, struct/, results}."""

    def __init__(self, out: str | Path, cfg: dict[str, Any]):
        self.out = Path(out)
        self.cfg = cfg
        self.out.mkdir(parents=True, exist_ok=True)

    # ---- paths
    @property
    def cand_tsv(self) -> Path:
        return self.out / "candidates.normalized.tsv"

    def stage_dir(self, stage: str, shard: str = "") -> Path:
        d = self.out / "stages" / (stage + (f"_{shard}" if shard else ""))
        d.mkdir(parents=True, exist_ok=True)
        return d


def _db_list(cfg: Mapping[str, Any], kind: str | tuple[str, ...]) -> list[dict[str, Any]]:
    kinds = (kind,) if isinstance(kind, str) else kind
    return [d for d in cfg["databases"]["sequence"] if d["kind"] in kinds]


def _check_tools(cfg: Mapping[str, Any]) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for name in ("mmseqs", "foldseek", "usalign", "diamond"):
        p = cfg["tools"][name]
        info[name] = {"path": p, "exists": os.path.exists(p),
                      "version": S.tool_version([p, "version"] if name in ("mmseqs", "foldseek", "diamond") else [p, "-h"]) if os.path.exists(p) else "missing"}
    return info


def stage_prepare(run: Run, cands: list[Candidate], structures: str | Path | None, parents: list[Candidate] | None = None) -> dict[str, Any]:
    """Local, cheap: normalise candidates, provenance, exhaustive known-ligand comparison, structure inventory + chain extraction."""
    cfg = run.cfg
    t0 = time.time()
    known = R.load_known_ligands()
    ls = LigandSet.build(known)
    by_id: dict[str, Candidate] = {}
    for c in cands:
        by_id.setdefault(c.cand_id, c)
    known_hashes = {seq_hash(s) for s in ls.seq_to_ids}
    ctx = ProvenanceContext(cfg, ls, known_hashes, by_id, {p.cand_id: p for p in (parents or [])})
    # duplicates (by sequence); the first sorted id is the representative, others are flagged
    groups: dict[str, list[Candidate]] = defaultdict(list)
    for c in cands:
        groups[c.sequence].append(c)
    dup_of: dict[str, str] = {}
    for seq, grp in groups.items():
        ids = sorted({c.cand_id for c in grp})
        rep = ids[0]
        for c in grp:
            if c.cand_id != rep:
                dup_of[c.cand_id] = rep
    # duplicated cand_id rows (same id twice) are collapsed silently; different ids with one sequence are flagged
    prov: dict[str, dict[str, Any]] = {}
    local: dict[str, dict[str, Any]] = {}
    for c in cands:
        st, rs = assess_provenance(c, ctx)
        prov[c.cand_id] = {"status": st, "reasons": [r.as_dict() for r in rs]}
        if c.sequence not in local and not c.problems:
            local[c.sequence] = known_ligand_local(c.sequence, ls, cfg)
    # structures
    inv = find_structure_files(cands, structures)
    sdir = run.out / "struct_inputs"
    sdir.mkdir(exist_ok=True)
    insts: list[dict[str, Any]] = []
    for c in cands:
        if c.problems:
            continue
        items = inv.get(c.cand_id, [])
        if not items:
            insts.append({"cand_id": c.cand_id, "ok": False, "kind": "missing", "reason": "no structure file found for this candidate", "label": ""})
        for it in items:
            insts.append(prepare_structure_instance(c, it, sdir))
    # write
    cols = ["cand_id", "seq_hash", "length", "family", "lineage_id", "parent_cand_id", "n_optimization_steps", "duplicate_of", "problems"]
    lines = ["\t".join(cols)]
    for c in cands:
        lines.append("\t".join([c.cand_id, c.seq_hash if c.sequence else "", str(c.length), c.family, c.lineage_id, c.parent_cand_id,
                                str(len(c.optimization_steps)), dup_of.get(c.cand_id, ""), "; ".join(c.problems)]))
    atomic_write_text(run.cand_tsv, "\n".join(lines) + "\n")
    fasta = {c.seq_hash: c.sequence for c in cands if not c.problems}
    S.write_fasta(run.out / "queries.fasta", fasta)
    atomic_write_json(run.out / "provenance.json", prov)
    atomic_write_json(run.out / "provenance_parents.json", [dataclasses.asdict(p) for p in (parents or [])])
    atomic_write_json(run.out / "known_ligand_local.json", {k: _jsonable_local(v) for k, v in local.items()})
    atomic_write_json(run.out / "struct_instances.json", insts)
    atomic_write_json(run.out / "candidates.json", [{"cand_id": c.cand_id, "sequence": c.sequence, "family": c.family, "lineage_id": c.lineage_id,
                                                    "parent_cand_id": c.parent_cand_id, "problems": c.problems, "seq_hash": c.seq_hash if c.sequence else "",
                                                    "duplicate_of": dup_of.get(c.cand_id, ""), "raw": c.raw, "optimization_steps": c.optimization_steps,
                                                    # calibration fixtures that ARE Proteinbase entries name themselves here so their own entry is excluded from the evidence
                                                    "self_ids": c.raw.get("self_ids", "")} for c in cands])
    run_cfg = {"version": VERSION, "created_utc": utc_now_iso(), "config_path": cfg["_config_path"], "config_sha256": cfg["_config_sha256"],
               "code_fingerprint": code_fingerprint(), "n_candidates": len(cands), "n_unique_sequences": len(fasta), "tools": _check_tools(cfg),
               "known_ligands": {"n_records": len(known), "n_targets": len(ls.targets), "json_sha256": sha256_file(R.KNOWN_JSON)},
               "databases": {"sequence": [{k: v for k, v in d.items()} for d in cfg["databases"]["sequence"]],
                             "structure": [{k: v for k, v in d.items()} for d in cfg["databases"]["structure"]]},
               "provenance_file": str(cfg["paths"]["provenance_file"]),
               "provenance_file_sha256": sha256_file(cfg["paths"]["provenance_file"]) if os.path.exists(cfg["paths"]["provenance_file"]) else None}
    atomic_write_json(run.out / "run_config.json", run_cfg)
    return {"n": len(cands), "unique": len(fasta), "seconds": round(time.time() - t0, 1), "n_struct_instances": len(insts)}


def _jsonable_local(loc: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(loc)
    out["sw"] = {k: [dataclasses.asdict(a) for a in v] for k, v in loc["sw"].items()}
    return out


def _load_local(path: Path) -> dict[str, dict[str, Any]]:
    raw = read_json(path)
    out: dict[str, dict[str, Any]] = {}
    for k, v in raw.items():
        v = dict(v)
        v["sw"] = {n: [S.LocalAlignment(**a) for a in lst] for n, lst in v["sw"].items()}
        v["windows"] = {c: {int(w): hs for w, hs in d.items()} for c, d in v["windows"].items()}
        out[k] = v
    return out


def stage_seq_search(run: Run, *, kinds: tuple[str, ...] = ("mmseqs", "diamond"), only: Sequence[str] | None = None, skip: Sequence[str] = ()) -> dict[str, Any]:
    """Run the external sequence searches (heavy: submit via Slurm). One status file per database; failures are recorded, never hidden."""
    cfg = run.cfg
    queries = {}
    for rec in S_read_fasta(run.out / "queries.fasta"):
        queries[rec[0]] = rec[1]
    sdir = run.out / "seq"
    sdir.mkdir(exist_ok=True)
    wins = [int(w) for w in cfg["sequence_decision"]["windows"]]
    results = {}
    for d in _db_list(cfg, kinds):
        label = d["label"]
        if (only and label not in only) or label in skip:
            continue
        stat_path = sdir / f"{label}.status.json"
        work = sdir / f"work_{label}"
        shutil.rmtree(work, ignore_errors=True)
        try:
            if not queries:
                raise S.SearchFailure("no queries")
            if d["kind"] == "mmseqs":
                if not os.path.exists(d["path_resolved"] + ".dbtype"):
                    raise S.SearchFailure(f"database missing: {d['path_resolved']}")
                hits, meta = S.run_mmseqs_search(cfg["tools"]["mmseqs"], queries, d["path_resolved"], work=work, params=cfg["mmseqs"], db_label=label,
                                                 windows=wins, threads=int(cfg["threads"]["mmseqs"]), log=sdir / f"{label}.log")
            else:
                if not os.path.exists(d["path_resolved"]):
                    raise S.SearchFailure(f"database missing: {d['path_resolved']}")
                hits, meta = S.run_diamond_search(cfg["tools"]["diamond"], queries, d["path_resolved"], work=work, params=cfg["diamond"], db_label=label,
                                                  windows=wins, threads=int(cfg["threads"]["diamond"]), log=sdir / f"{label}.log", tmpdir=run.out / "tmp_diamond")
            n = S.write_hits(sdir / f"{label}.hits.tsv", hits)
            meta.update({"ok": True, "label": label, "n_hits_written": n, "finished_utc": utc_now_iso(), "note": d.get("note", "")})
            atomic_write_json(stat_path, meta)
            shutil.rmtree(work, ignore_errors=True)
            results[label] = "ok"
        except Exception as ex:                                  # noqa: BLE001  (recorded as a failed search, never a pass)
            rc = getattr(ex, "returncode", None)
            atomic_write_json(stat_path, {"ok": False, "label": label, "error": repr(ex)[:400], "returncode": rc,
                                          "stderr_tail": getattr(ex, "stderr_tail", ""), "finished_utc": utc_now_iso()})
            results[label] = f"FAILED: {ex!r}"[:200]
            log.error("sequence search %s failed: %r", label, ex)
    return results


def S_read_fasta(path: Path) -> list[tuple[str, str]]:
    recs, name, buf = [], None, []
    for ln in Path(path).read_text().splitlines():
        if ln.startswith(">"):
            if name is not None:
                recs.append((name, "".join(buf)))
            name, buf = ln[1:].split()[0], []
        else:
            buf.append(ln.strip())
    if name is not None:
        recs.append((name, "".join(buf)))
    return recs


def stage_struct_search(run: Run, shard: str = "0/1", *, skip: Sequence[str] = ()) -> dict[str, Any]:
    """Foldseek (PDB100, AFDB-SwissProt) + US-align against known agonist chains for the structure instances of this shard."""
    cfg = run.cfg
    i, n = (int(x) for x in shard.split("/"))
    insts = [x for x in read_json(run.out / "struct_instances.json") if x.get("ok")]
    insts = sorted(insts, key=lambda x: (x["cand_id"], x.get("label", "")))[i::n]
    sdir = run.out / "struct" / f"shard_{i}_{n}"
    sdir.mkdir(parents=True, exist_ok=True)
    qdir = sdir / "queries"
    qdir.mkdir(exist_ok=True)
    mapping = {}
    for k, x in enumerate(insts):
        uid = f"q{k:05d}"
        dst = qdir / f"{uid}.pdb"
        dst.write_text(Path(x["pdb"]).read_text())
        mapping[uid] = {"cand_id": x["cand_id"], "label": x.get("label", ""), "pdb": x["pdb"]}
    atomic_write_json(sdir / "mapping.json", mapping)
    statuses: dict[str, Any] = {}
    all_hits: list[T.StructHit] = []
    for d in cfg["databases"]["structure"]:
        label = d["label"]
        if label in skip:
            continue
        try:
            if not insts:
                statuses[label] = {"ok": True, "label": label, "n_hits": 0, "note": "no structure instances in this shard"}
                continue
            if not os.path.exists(d["path_resolved"]) and not os.path.exists(d["path_resolved"] + ".dbtype"):
                raise S.SearchFailure(f"database missing: {d['path_resolved']}")
            pc = d.get("positive_control")
            if pc:
                pc = {**pc, "query": _expand(pc["query"], cfg["paths"])}
            hits, meta = T.run_foldseek(cfg["tools"]["foldseek"], qdir, d["path_resolved"], db_label=label, work=sdir, params=cfg["foldseek"],
                                        threads=int(cfg["threads"]["foldseek"]), log=sdir / f"{label}.log", positive_control=pc)
            for h in hits:
                m = re.match(r"(q\d{5})", Path(h.query).name)
                h.query = m.group(1) if m else Path(h.query).stem
            all_hits += hits
            meta.update({"ok": True, "note": d.get("note", ""), "finished_utc": utc_now_iso()})
            statuses[label] = meta
        except Exception as ex:                                  # noqa: BLE001
            statuses[label] = {"ok": False, "label": label, "error": repr(ex)[:400], "returncode": getattr(ex, "returncode", None),
                               "stderr_tail": getattr(ex, "stderr_tail", ""), "finished_utc": utc_now_iso()}
            log.error("foldseek %s failed: %r", label, ex)
    T.write_struct_hits(sdir / "foldseek_hits.tsv", all_hits)
    # US-align against the known agonist chains
    ka = cfg["databases"]["known_agonist_structures"]
    ref_dir = Path(ka["dir_resolved"])
    idx = R.load_structure_index() if ref_dir.exists() else []
    refs = [r["file"] for r in idx if int(r.get("modeled_residues") or 0) >= ka["min_modelled_residues"]]
    us_rows: list[dict[str, Any]] = []
    try:
        if insts and not refs:
            raise S.SearchFailure(f"known-agonist structure set missing or empty: {ref_dir}")
        for uid, x in mapping.items():
            for r in T.run_usalign(cfg["tools"]["usalign"], Path(x["pdb"]), ref_dir, refs, work=sdir / "usalign", log=sdir / "usalign.log"):
                us_rows.append({"uid": uid, "cand_id": x["cand_id"], "label": x["label"], **dataclasses.asdict(r)})
        statuses["usalign_known_agonists"] = {"ok": True, "n_refs": len(refs), "n_rows": len(us_rows), "finished_utc": utc_now_iso(),
                                              "version": S.tool_version([cfg["tools"]["usalign"], "-h"])}
    except Exception as ex:                                      # noqa: BLE001
        statuses["usalign_known_agonists"] = {"ok": False, "error": repr(ex)[:300], "finished_utc": utc_now_iso()}
    atomic_write_json(sdir / "usalign_rows.json", us_rows)
    atomic_write_json(sdir / "status.json", statuses)
    return {k: v.get("ok") for k, v in statuses.items()}


# ================================================================================================== decide stage
def _load_db_status(run: Run) -> dict[str, DbStatus]:
    out: dict[str, DbStatus] = {}
    sdir = run.out / "seq"
    for d in run.cfg["databases"]["sequence"]:
        label = d["label"]
        if d["kind"] == "internal_known":
            out[label] = DbStatus(label, True, "internal exhaustive comparison")
            continue
        p = sdir / f"{label}.status.json"
        if p.exists():
            m = read_json(p)
            out[label] = DbStatus(label, bool(m.get("ok")), m.get("error", ""), m)
    return out


def _load_struct_status(run: Run) -> tuple[dict[str, DbStatus], dict[str, list[T.StructHit]], dict[str, list[T.UsalignRow]], dict[str, dict[str, Any]]]:
    status: dict[str, DbStatus] = {}
    fs_by_uid: dict[str, list[T.StructHit]] = defaultdict(list)
    us_by_uid: dict[str, list[T.UsalignRow]] = defaultdict(list)
    uid_map: dict[str, dict[str, Any]] = {}
    shard_dirs = sorted((run.out / "struct").glob("shard_*")) if (run.out / "struct").exists() else []
    per_db_ok: dict[str, list[bool]] = defaultdict(list)
    for sd in shard_dirs:
        if not (sd / "status.json").exists():
            for lab in [d["label"] for d in run.cfg["databases"]["structure"]] + ["usalign_known_agonists"]:
                per_db_ok[lab].append(False)
            continue
        st = read_json(sd / "status.json")
        for lab, m in st.items():
            per_db_ok[lab].append(bool(m.get("ok")))
            if not m.get("ok"):
                status.setdefault(lab, DbStatus(lab, False, m.get("error", "failed"), m))
        mp = read_json(sd / "mapping.json")
        for uid, x in mp.items():
            uid_map[f"{sd.name}:{uid}"] = x
        if (sd / "foldseek_hits.tsv").exists():
            for h in T.read_struct_hits(sd / "foldseek_hits.tsv"):
                fs_by_uid[f"{sd.name}:{h.query}"].append(h)
        if (sd / "usalign_rows.json").exists():
            for r in read_json(sd / "usalign_rows.json"):
                us_by_uid[f"{sd.name}:{r['uid']}"].append(T.UsalignRow(r["query"], r["target"], r["tm_query"], r["tm_target"], r["rmsd"], r["id_query"],
                                                                        r["id_target"], r["id_aligned"], r["qlen"], r["tlen"], r["lali"]))
    for lab, oks in per_db_ok.items():
        if lab not in status:
            status[lab] = DbStatus(lab, all(oks) and bool(oks), "" if all(oks) else "failed in at least one shard")
    return status, fs_by_uid, us_by_uid, uid_map


def stage_decide(run: Run, *, review_decisions: Mapping[str, Mapping[str, Any]] | None = None, drop_self_proteinbase: Mapping[str, set[str]] | None = None,
                 sensitivity: bool = True) -> dict[str, Any]:
    """Combine all evidence into the nov_ table. Pure function of files in the run directory (+ explicit review decisions)."""
    cfg = run.cfg
    cands = read_json(run.out / "candidates.json")
    auto_self = {c["cand_id"]: {t for t in re.split(r"[;,| ]+", c.get("self_ids", "")) if t} for c in cands if c.get("self_ids")}
    drop_self_proteinbase = {**auto_self, **(drop_self_proteinbase or {})} or None
    prov = read_json(run.out / "provenance.json")
    local = _load_local(run.out / "known_ligand_local.json")
    known = R.load_known_ligands()
    ls = LigandSet.build(known)
    # Reassess ancestry under the active policy, not a cached v1 verdict.
    # Newly prepared runs preserve their exact input records and parent records.
    if all("raw" in c for c in cands):
        records = {c["cand_id"]: Candidate(c["cand_id"], c["sequence"], c["family"], c["lineage_id"], c["parent_cand_id"],
                                          c.get("optimization_steps", []), raw=c["raw"], problems=c["problems"]) for c in cands}
        pp = run.out / "provenance_parents.json"
        parents = {p["cand_id"]: Candidate(**p) for p in read_json(pp)} if pp.exists() else {}
        ctx = ProvenanceContext(cfg, ls, {seq_hash(s) for s in ls.targets.values()}, records, parents)
        prov = {cid: {"status": status, "reasons": [r.as_dict() for r in rs]}
                for cid, c in records.items() for status, rs in [assess_provenance(c, ctx)]}
        atomic_write_json(run.out / "provenance.json", prov)
    else:
        # Old runs without generation records cannot be promoted by rewriting
        # reason severities alone. Migrate from the verified original input TSV.
        for item in prov.values():
            rs = apply_competition_policy([Reason(**r) for r in item["reasons"]], cfg)
            rs.append(Reason("origin", "ORIG_LEGACY_INPUT_RECORD_REQUIRED", "review", "legacy cache lacks raw generation records; re-assess original input under current policy"))
            item["reasons"] = [r.as_dict() for r in rs]
            item["status"] = "hard_fail" if any(r.severity == "hard" for r in rs) else "review_required"
    db_cats = {d["label"]: d for d in cfg["databases"]["sequence"]}
    seq_status = _load_db_status(run)
    hits_by_seq: dict[str, list[S.Hit]] = defaultdict(list)
    for d in cfg["databases"]["sequence"]:
        p = run.out / "seq" / f"{d['label']}.hits.tsv"
        if p.exists() and seq_status.get(d["label"], DbStatus("", False)).ok:
            for h in S.read_hits(p):
                hits_by_seq[h.query].append(h)
    st_status, fs_by_uid, us_by_uid, uid_map = _load_struct_status(run)
    insts = read_json(run.out / "struct_instances.json")
    # map instances to shard uids (stable: sorted order within shard assignment replicates stage_struct_search)
    inst_ok = sorted([x for x in insts if x.get("ok")], key=lambda x: (x["cand_id"], x.get("label", "")))
    # reconstruct the shard layout from mapping files
    key_by_pdb = {(m["cand_id"], m["label"]): k for k, m in uid_map.items()}
    glp1r_entries = {e["rcsb_id"] for e in read_json(R.SOURCES_DIR / "rcsb/entities_P43220.json")["data"]["entries"]} if (R.SOURCES_DIR / "rcsb/entities_P43220.json").exists() else set()
    reg = R.load_registry()
    class_b_acc = {e["accession"] for e in reg["natural_peptides"]} | {"P43220"}
    struct_required = [d["label"] for d in cfg["databases"]["structure"] if d.get("required", True)] + ["usalign_known_agonists"]
    inst_by_cand: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in insts:
        inst_by_cand[x["cand_id"]].append(x)
    code_fp = code_fingerprint()
    rows: list[dict[str, Any]] = []
    reason_rows: list[dict[str, Any]] = []
    inst_rows: list[dict[str, Any]] = []
    scenarios = [{"name": "baseline"}] + (list(cfg.get("sensitivity", [])) if sensitivity else [])
    sens_rows: list[dict[str, Any]] = []
    for c in cands:
        cid = c["cand_id"]
        cand = Candidate(cid, c["sequence"], c["family"], c["lineage_id"], c["parent_cand_id"], problems=c["problems"])
        origin_prov = prov[cid]
        ev_hits = list(hits_by_seq.get(c["seq_hash"], []))
        if drop_self_proteinbase and cid in drop_self_proteinbase:
            ev_hits = [h for h in ev_hits if not (h.db == "proteinbase_union" and any(t in h.desc or t in h.target for t in drop_self_proteinbase[cid]))]
        sev = SeqEvidence(local.get(c["sequence"], {"exact": [], "candidate_in_known": [], "known_in_candidate": [], "windows": {"ligand": {}, "relative": {}},
                                                   "longest_exact": {}, "sw": {"ligand": [], "relative": [], "antibody": []}}), ev_hits, seq_status)
        for si, scn in enumerate(scenarios):
            cfg_s = cfg if scn["name"] == "baseline" else apply_overrides(cfg, scn)
            if cand.problems:
                sq = {"status": "complete_hard_match", "reasons": [Reason("seq", "SEQ_INVALID_SEQUENCE", "hard", "; ".join(cand.problems))], "incomplete_dbs": [],
                      "best_hit": None, "max_pident_blog": 0.0, "max_pident_all": 0.0, "max_identq_blog": 0.0, "max_identq_all": 0.0, "n_significant_hits": 0,
                      "nearest_known_agonist": None, "nearest_known_ligand": None}
            else:
                sq = decide_sequence(cand, sev, ls, cfg_s, db_cats)
            # structure: evaluate every instance, keep the most similar (conservative); instances are never merged into one structure
            best_struct = None
            struct_by_inst = []
            instances = inst_by_cand.get(cid, []) or [None]
            for inst in instances:
                fs, us = [], []
                if inst is not None and inst.get("ok"):
                    key = key_by_pdb.get((cid, inst.get("label", "")))
                    fs = fs_by_uid.get(key, []) if key else []
                    us = us_by_uid.get(key, []) if key else []
                    # instance never reached a shard (e.g. the struct stage did not run): incomplete, never silently low
                    if key is None:
                        inst = dict(inst)
                        inst["ok"] = False
                        inst["kind"] = "not_searched"
                        inst["reason"] = "structure search stage did not run or did not reach this structure"
                sd_ = decide_structure(cand, inst, fs, us, st_status, cfg_s, glp1r_entries, class_b_acc, struct_required)
                struct_by_inst.append((inst, sd_))
            rank = {"complete_hard_match": 4, "complete_review": 3, "complete_informational_matches": 2, "complete_no_significant_match": 1, "incomplete": 0}
            # most conservative = hard > review > no-match > incomplete?  A complete instance with no hit must not hide an incomplete one:
            # if every instance is incomplete -> incomplete; else take the instance with the most severe COMPLETE status.
            complete = [(i, s) for i, s in struct_by_inst if s["status"] != "incomplete"]
            if complete:
                best_struct = max(complete, key=lambda t: rank[t[1]["status"]])
                other_incomplete = [s for i, s in struct_by_inst if s["status"] == "incomplete"]
            else:
                best_struct = struct_by_inst[0]
                other_incomplete = []
            inst, sd_ = best_struct
            override = (review_decisions or {}).get(cid)
            origin = origin_prov["status"]
            origin_reasons = [Reason(**r) for r in origin_prov["reasons"]]
            # sequence evidence of a derivative contradicts / overrides a documented de novo origin (provenance-only status is kept separately)
            seq_hard = [r for r in sq["reasons"] if r.severity == "hard" and r.code in ("SEQ_IDENTICAL_KNOWN", "SEQ_FRAGMENT_OF_KNOWN", "SEQ_CONTAINS_KNOWN",
                                                                                         "SEQ_GRAFT_WINDOW", "SEQ_DERIVATIVE_ALIGNMENT", "SEQ_NEAR_IDENTICAL_KNOWN_LIGAND")]
            origin_final = "hard_fail" if (origin == "hard_fail" or seq_hard) else origin
            if seq_hard and origin != "hard_fail":
                origin_reasons.append(Reason("origin", "ORIG_SEQ_DERIVATIVE_OVERRIDE", "hard", "sequence evidence shows a derivative/graft of a known ligand: " + seq_hard[0].message))
            dup = c.get("duplicate_of") or None
            elig = decide_eligibility(origin_final, sq["status"], sd_["status"], duplicate_of=dup, invalid=bool(cand.problems), review_override=override)
            reasons = dedupe_reasons(origin_reasons + sq["reasons"] + sd_["reasons"])
            if dup:
                reasons.append(Reason("elig", "DUPLICATE_SEQUENCE", "hard", f"identical sequence to {dup}; duplicates cannot occupy two submission slots"))
            if other_incomplete:
                reasons.append(Reason("struct", "STRUCT_OTHER_INSTANCE_INCOMPLETE", "info", f"{len(other_incomplete)} other structure instance(s) of this candidate could not be searched"))
            if scn["name"] != "baseline":
                sens_rows.append({"cand_id": cid, "scenario": scn["name"], "origin_compliance": origin_final, "seq_search_status": sq["status"],
                                  "struct_search_status": sd_["status"], "eligibility_review": elig})
                continue
            # ---- baseline row
            nka, nkl, bh = sq["nearest_known_agonist"], sq["nearest_known_ligand"], sq["best_hit"]
            lvl_blog = _seq_identity(sq, cfg, "blog")
            slevel = sd_["level_primary"]
            scale = adaptyv_level(lvl_blog, slevel, cfg) if (sq["status"] != "incomplete" and slevel is not None) else None
            scale_all = adaptyv_level(_seq_identity(sq, cfg, "all"), slevel, cfg) if (sq["status"] != "incomplete" and slevel is not None) else None
            scale_mut = adaptyv_level(lvl_blog, sd_["level_mutual"], cfg) if (sq["status"] != "incomplete" and slevel is not None) else None
            bw = ev_best_window(sev.local, "ligand", 12)
            row: dict[str, Any] = {
                "nov_policy_id": cfg["competition_policy"]["id"],
                "nov_policy_source": cfg["competition_policy"]["source"],
                "cand_id": cid, "nov_seq_hash12": c["seq_hash"], "nov_length": len(c["sequence"]), "nov_family": c["family"], "nov_lineage_id": c["lineage_id"],
                "nov_origin_provenance_only": origin, "nov_origin_compliance": origin_final,
                "nov_origin_reasons": ";".join(r.code for r in origin_reasons),
                "nov_seq_search_status": sq["status"], "nov_seq_reasons": ";".join(r.code for r in sq["reasons"]),
                "nov_seq_incomplete_dbs": ";".join(sq["incomplete_dbs"]),
                "nov_struct_search_status": sd_["status"], "nov_struct_reasons": ";".join(r.code for r in sd_["reasons"]),
                "nov_struct_instances": len(struct_by_inst), "nov_struct_instance_label": (inst or {}).get("label", ""),
                "nov_struct_chain": (inst or {}).get("chain_name", ""), "nov_struct_entity": (inst or {}).get("entity_id", ""),
                "nov_struct_relation": (inst or {}).get("relation", ""), "nov_struct_n_res": (inst or {}).get("n_res", ""),
                "nov_struct_helix_fraction": _r((inst or {}).get("helix_fraction"), 3), "nov_struct_n_helices": (inst or {}).get("n_helices", ""),
                "nov_struct_core_range": (f"{inst['core_start']}-{inst['core_end']}" if inst and inst.get("core_start") else ""),
                "nov_nearest_known_agonist": f"{ls.base_of.get(nka.target_id, nka.target_id)}" if nka else "",
                "nov_nka_name": ls.ligands[ls.base_of[nka.target_id]].name if nka else "",
                "nov_nka_pident_aln": _r(nka.pident, 1) if nka else "", "nov_nka_ident_query": _r(nka.ident_query, 3) if nka else "",
                "nov_nka_qcov": _r(nka.qcov, 3) if nka else "", "nov_nka_tcov": _r(nka.tcov, 3) if nka else "", "nov_nka_alnlen": nka.alnlen if nka else "",
                "nov_nka_evalue_approx": f"{nka.evalue_approx:.2g}" if nka else "",
                "nov_nka_best_window12": f"{bw['identical']}/12 {bw['target_id']} q{bw['query_start']}:{bw['query_segment']}" if bw else "",
                "nov_known_exact_ids": ";".join(sev.local["exact"][:4]),
                "nov_known_longest_exact_len": (sev.local.get("longest_exact", {}).get("ligand") or {}).get("length", ""),
                "nov_nearest_known_ligand": ls.base_of.get(nkl.target_id, nkl.target_id) if nkl else "",
                "nov_nearest_overall_db": bh.db if bh else "", "nov_nearest_overall_hit": bh.target if bh else "",
                "nov_nearest_overall_pident": _r(bh.pident, 1) if bh else "", "nov_nearest_overall_qcov": _r(bh.qcov, 3) if bh else "",
                "nov_nearest_overall_tcov": _r(bh.tcov, 3) if bh else "", "nov_nearest_overall_alnlen": bh.alnlen if bh else "",
                "nov_nearest_overall_evalue": f"{bh.evalue:.2g}" if bh else "", "nov_nearest_overall_desc": bh.desc[:80] if bh else "",
                "nov_max_pident_blog_dbs": _r(sq["max_pident_blog"] * 100, 1), "nov_max_pident_all_dbs": _r(sq["max_pident_all"] * 100, 1),
                "nov_struct_level": slevel or "", "nov_struct_level_mutual": sd_["level_mutual"] or "",
                "nov_struct_best_db": sd_["best"].db if sd_["best"] else "", "nov_struct_best_target": sd_["best"].target if sd_["best"] else "",
                "nov_struct_best_qtm": _r(sd_["best"].qtm, 3) if sd_["best"] else "", "nov_struct_best_ttm": _r(sd_["best"].ttm, 3) if sd_["best"] else "",
                "nov_struct_best_qcov": _r(sd_["best"].qcov, 3) if sd_["best"] else "", "nov_struct_best_tcov": _r(sd_["best"].tcov, 3) if sd_["best"] else "",
                "nov_struct_best_alnlen": sd_["best"].alnlen if sd_["best"] else "", "nov_struct_best_fident": _r(sd_["best"].fident, 3) if sd_["best"] else "",
                "nov_struct_best_desc": sd_["best"].desc[:70] if sd_["best"] else "",
                "nov_known_agonist_struct_best": sd_["best_us"].target if sd_.get("best_us") else "",
                "nov_known_agonist_struct_tm_query": _r(sd_["best_us"].tm_query, 3) if sd_.get("best_us") else "",
                "nov_known_agonist_struct_tm_target": _r(sd_["best_us"].tm_target, 3) if sd_.get("best_us") else "",
                "nov_known_agonist_struct_lali": sd_["best_us"].lali if sd_.get("best_us") else "",
                "nov_known_agonist_struct_qcov": _r(sd_["best_us"].qcov, 3) if sd_.get("best_us") else "",
                "nov_known_agonist_struct_rmsd": _r(sd_["best_us"].rmsd, 2) if sd_.get("best_us") else "",
                "nov_adaptyv_scale_level": scale if scale is not None else "", "nov_adaptyv_scale_level_all_dbs": scale_all if scale_all is not None else "",
                "nov_adaptyv_scale_level_mutual_tm": scale_mut if scale_mut is not None else "",
                "nov_adaptyv_scale_annotation": _scale_text(scale, scale_all, lvl_blog, slevel, sd_, sq),
                "nov_duplicate_of": dup or "", "nov_eligibility_review": elig,
                "nov_eligibility_reasons": ";".join(r.code for r in reasons if r.severity in ("hard", "review", "incomplete")),
                "nov_review_rationale": build_rationale(cfg, elig, origin_final, sq, sd_, reasons, override, code_fp),
                "nov_review_override": json.dumps(override, sort_keys=True) if override else "",
                "nov_run_config_sha256": cfg["_config_sha256"], "nov_code_fingerprint": code_fp,
            }
            rows.append(row)
            for r in reasons:
                reason_rows.append({"cand_id": cid, "domain": r.domain, "severity": r.severity, "code": r.code, "message": r.message[:300],
                                    "evidence": json.dumps(r.evidence, sort_keys=True, default=str)[:600]})
            for inst2, s2 in struct_by_inst:
                inst_rows.append({"cand_id": cid, "label": (inst2 or {}).get("label", ""), "status": s2["status"], "ok": bool(inst2 and inst2.get("ok")),
                                  "reason": (inst2 or {}).get("reason", ""), "n_res": (inst2 or {}).get("n_res", ""), "relation": (inst2 or {}).get("relation", ""),
                                  "level_primary": s2["level_primary"] or "", "reasons": ";".join(r.code for r in s2["reasons"])})
    return _write_results(run, rows, reason_rows, inst_rows, sens_rows, cfg)


def _r(x: Any, nd: int) -> Any:
    return "" if x is None or x == "" else round(float(x), nd)


def _seq_identity(sq: Mapping[str, Any], cfg: Mapping[str, Any], which: str) -> float | None:
    basis = cfg["sequence_decision"]["adaptyv_scale"]["seq_identity_basis"]
    if which == "blog":
        return sq["max_pident_blog"] if basis == "pident_aligned" else sq["max_identq_blog"]
    return sq["max_pident_all"] if basis == "pident_aligned" else sq["max_identq_all"]


def ev_best_window(local: Mapping[str, Any], cls_name: str, w: int) -> dict[str, Any] | None:
    hs = local.get("windows", {}).get(cls_name, {}).get(w) or local.get("windows", {}).get(cls_name, {}).get(str(w))
    return hs[0] if hs else None


def _scale_text(scale: int | None, scale_all: int | None, ident: float | None, slevel: str | None, st: Mapping[str, Any], sq: Mapping[str, Any]) -> str:
    if scale is None:
        return "APPROXIMATE Adaptyv-scale level not assigned (sequence or structure search incomplete)"
    qtm = f"{st['best'].qtm:.2f}" if st.get("best") else "n/a"
    return (f"APPROXIMATE local re-implementation of the Adaptyv blog scale (not the organiser's pipeline): level {scale} "
            f"(sequence identity {100 * (ident or 0):.0f}% max over blog databases, E<=1e-3; structure '{slevel}', best query-normalised TM {qtm}); "
            f"level over all searched databases {scale_all}")


def _write_results(run: Run, rows: list[dict[str, Any]], reason_rows: list[dict[str, Any]], inst_rows: list[dict[str, Any]],
                   sens_rows: list[dict[str, Any]], cfg: Mapping[str, Any]) -> dict[str, Any]:
    def tsv(path: Path, rs: list[dict[str, Any]], cols: Sequence[str] | None = None) -> None:
        if not rs and not cols:
            atomic_write_text(path, "")
            return
        cols = list(cols or rs[0].keys())
        buf = ["\t".join(cols)]
        for r in rs:
            buf.append("\t".join(str(r.get(c, "")).replace("\t", " ").replace("\n", " ") for c in cols))
        atomic_write_text(path, "\n".join(buf) + "\n")

    tsv(run.out / "novelty_results.tsv", rows)
    tsv(run.out / "novelty_reasons.tsv", reason_rows, ["cand_id", "domain", "severity", "code", "message", "evidence"])
    tsv(run.out / "novelty_struct_instances.tsv", inst_rows, ["cand_id", "label", "status", "ok", "reason", "n_res", "relation", "level_primary", "reasons"])
    if sens_rows:
        tsv(run.out / "novelty_sensitivity.tsv", sens_rows)
    counts = Counter(r["nov_eligibility_review"] for r in rows)
    summary = {"n_candidates": len(rows), "eligibility_review": dict(counts), "origin_compliance": dict(Counter(r["nov_origin_compliance"] for r in rows)),
               "seq_search_status": dict(Counter(r["nov_seq_search_status"] for r in rows)), "struct_search_status": dict(Counter(r["nov_struct_search_status"] for r in rows)),
               "finished_utc": utc_now_iso(), "config_sha256": cfg["_config_sha256"], "policy_id": cfg["competition_policy"]["id"]}
    atomic_write_json(run.out / "novelty_summary.json", summary)
    # content-aware task record: stale inputs (new hits, new config, new reference set) invalidate DONE
    ins = {"candidates": run.out / "candidates.json", "provenance": run.out / "provenance.json", "known_ligand_local": run.out / "known_ligand_local.json",
           "struct_instances": run.out / "struct_instances.json", "seq_searches": run.out / "seq", "struct_searches": run.out / "struct",
           "known_ligands": R.KNOWN_JSON, "config": cfg["_config_path"]}
    if (run.out / "provenance_parents.json").exists():
        ins["provenance_parents"] = run.out / "provenance_parents.json"
    outs = {"results": run.out / "novelty_results.tsv", "reasons": run.out / "novelty_reasons.tsv", "summary": run.out / "novelty_summary.json"}
    write_manifest(run.out, task_id=f"novelty/{run.out.name}", command=["glp1r", "novelty", "exec", "--stage", "decide", "--out", str(run.out)], inputs=ins, outputs=outs,
                   params={"config_sha256": cfg["_config_sha256"], "version": VERSION}, exit_code=0, finished=utc_now_iso(),
                   extra={"note": "failed or missing searches are recorded in seq/*.status.json and struct/*/status.json and make candidates `incomplete`; they do not fail this decide task"})
    mark_done(run.out, input_signature(ins, {"config_sha256": cfg["_config_sha256"]}), 0, note="decide stage")
    return summary


# ================================================================================================== summarize
def summarize_results(results_tsv: str | Path, *, by: str = "nov_family") -> dict[str, Any]:
    """Per-group hard-fail / review-required / cleared rates (+ incomplete counts) for batch decisions."""
    p = Path(results_tsv)
    if p.is_dir():
        p = p / "novelty_results.tsv"
    with open(p, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[r.get(by) or "(none)"].append(r)
    groups["ALL"] = rows
    out: dict[str, Any] = {}
    for g, rs in sorted(groups.items()):
        n = len(rs)
        c = Counter(r["nov_eligibility_review"] for r in rs)
        o = Counter(r["nov_origin_compliance"] for r in rs)
        sc = Counter(r["nov_seq_search_status"] for r in rs)
        tc = Counter(r["nov_struct_search_status"] for r in rs)
        inc = sum(1 for r in rs if r["nov_seq_search_status"] == "incomplete" or r["nov_struct_search_status"] == "incomplete")
        lineages = len({r.get("nov_lineage_id") for r in rs if r.get("nov_lineage_id")})
        codes: Counter = Counter()
        for r in rs:
            for cde in filter(None, r["nov_eligibility_reasons"].split(";")):
                codes[cde] += 1
        out[g] = {"n": n, "n_independent_lineages": lineages or None, "rejected": c.get("rejected", 0), "review_required": c.get("review_required", 0),
                  "computational_review_cleared": c.get("computational_review_cleared", 0),
                  "rate_hard_fail": round(c.get("rejected", 0) / n, 4) if n else None, "rate_review_required": round(c.get("review_required", 0) / n, 4) if n else None,
                  "rate_cleared": round(c.get("computational_review_cleared", 0) / n, 4) if n else None,
                  "n_incomplete_search": inc, "origin": dict(o), "seq_status": dict(sc), "struct_status": dict(tc), "top_reason_codes": codes.most_common(8)}
    return out


def format_summary(summary: Mapping[str, Any]) -> str:
    lines = ["group\tn\tlineages\trejected\treview_required\tcleared\tincomplete_search\trate_hard\trate_review\trate_cleared\ttop_reasons"]
    for g, v in summary.items():
        lines.append("\t".join(str(x) for x in (g, v["n"], v["n_independent_lineages"], v["rejected"], v["review_required"], v["computational_review_cleared"],
                                                  v["n_incomplete_search"], v["rate_hard_fail"], v["rate_review_required"], v["rate_cleared"],
                                                  ",".join(f"{k}:{n}" for k, n in v["top_reason_codes"][:5]))))
    return "\n".join(lines)


# ================================================================================================== explicit review decisions
def read_review_decisions(path: str | Path) -> dict[str, dict[str, Any]]:
    """TSV/CSV: cand_id, decision (clear|reject|keep), reviewer, rationale[, evidence]. Later lines win."""
    p = Path(path)
    delim = "," if p.suffix == ".csv" else "\t"
    out: dict[str, dict[str, Any]] = {}
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh, delimiter=delim):
            d = (r.get("decision") or "").strip().lower()
            if d not in ("clear", "reject", "keep"):
                raise ValueError(f"invalid decision '{d}' for {r.get('cand_id')}")
            if d == "clear" and (not (r.get("rationale") or "").strip() or not (r.get("reviewer") or "").strip()):
                raise ValueError(f"'clear' for {r.get('cand_id')} needs reviewer and rationale")
            out[r["cand_id"]] = {**r, "decision": d, "utc": utc_now_iso()}
    return out


# ================================================================================================== CLI
def _submit_stages(run: Run, args: argparse.Namespace) -> dict[str, str]:
    """Submit seq / struct / decide as Slurm jobs (CPU partition `day`). Returns {stage: job id}."""
    cfg = run.cfg
    sb = str(paths.SLURM / "novelty_cpu.sbatch")
    base = ["sbatch", "--parsable", "-A", args.account, "-p", args.partition]
    jobs: dict[str, str] = {}
    envs = f"ALL,NOV_OUT={run.out},NOV_CONFIG={cfg['_config_path']}"
    n_struct = len([x for x in read_json(run.out / "struct_instances.json") if x.get("ok")])
    shards = max(1, min(args.shards, n_struct)) if n_struct else 0
    skip = ":".join(args.skip_db or [])
    r = subprocess.run(base + ["-J", "glp1r_nov_seqmm", "-c", "8", "--mem", "40G", "-t", "04:00:00", f"--export={envs},NOV_STAGE=seq_mmseqs,NOV_SKIP={skip}", sb],
                       capture_output=True, text=True)
    jobs["seq_mmseqs"] = r.stdout.strip() if r.returncode == 0 else f"FAILED:{r.stderr.strip()[:200]}"
    if any(d["kind"] == "diamond" for d in cfg["databases"]["sequence"]):
        r = subprocess.run(base + ["-J", "glp1r_nov_dmnd", "-c", "16", "--mem", "64G", "-t", "1-00:00:00", f"--export={envs},NOV_STAGE=seq_diamond,NOV_SKIP={skip}", sb],
                           capture_output=True, text=True)
        jobs["seq_diamond"] = r.stdout.strip() if r.returncode == 0 else f"FAILED:{r.stderr.strip()[:200]}"
    if shards:
        r = subprocess.run(base + ["-J", "glp1r_nov_struct", "-c", "8", "--mem", "24G", "-t", "12:00:00", f"--array=0-{shards - 1}",
                                   f"--export={envs},NOV_STAGE=struct,NOV_NSHARDS={shards},NOV_SKIP={skip}", sb], capture_output=True, text=True)
        jobs["struct"] = r.stdout.strip() if r.returncode == 0 else f"FAILED:{r.stderr.strip()[:200]}"
    dep = ",".join(f"afterany:{j.split(';')[0]}" for j in jobs.values() if not j.startswith("FAILED"))
    cmd = base + ["-J", "glp1r_nov_decide", "-c", "2", "--mem", "8G", "-t", "01:00:00"] + ([f"--dependency={dep}"] if dep else []) + \
          [f"--export={envs},NOV_STAGE=decide,NOV_REVIEW={args.review_decisions or ''}", sb]
    r = subprocess.run(cmd, capture_output=True, text=True)
    jobs["decide"] = r.stdout.strip() if r.returncode == 0 else f"FAILED:{r.stderr.strip()[:200]}"
    atomic_write_json(run.out / "submitted_jobs.json", {"submitted_utc": utc_now_iso(), "jobs": jobs, "shards": shards})
    return jobs


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    probs = validate_config(cfg)
    if probs:
        print("invalid config: " + "; ".join(probs), file=sys.stderr)
        return 2
    cands = read_candidates(args.candidates, cfg)
    if not cands:
        print("no candidates read", file=sys.stderr)
        return 2
    if len(cands) > cfg["provenance"]["max_candidates_local_prepare"] and not os.environ.get("SLURM_JOB_ID"):
        print(f"{len(cands)} candidates: prepare inside a Slurm job (limit {cfg['provenance']['max_candidates_local_prepare']} on this host)", file=sys.stderr)
        return 2
    parents = read_candidates(args.parents, cfg) if args.parents else None
    run = Run(args.out, cfg)
    info = stage_prepare(run, cands, args.structures, parents)
    print(f"prepared {info}")
    if args.submit:
        jobs = _submit_stages(run, args)
        print("submitted:", json.dumps(jobs))
        return 0 if all(not j.startswith("FAILED") for j in jobs.values()) else 1
    if not (os.environ.get("SLURM_JOB_ID") or args.local_ok):
        print("searches not run: use --submit (Slurm CPU partition) or pass --local-ok for tiny inputs on this host. "
              "Without searches the decisions would be 'incomplete' (never a pass); run `glp1r novelty exec --stage decide` to see them.", file=sys.stderr)
        return 3
    skip = args.skip_db or []
    stage_seq_search(run, skip=skip)
    stage_struct_search(run, "0/1", skip=skip)
    dec = read_review_decisions(args.review_decisions) if args.review_decisions else None
    summary = stage_decide(run, review_decisions=dec)
    print(json.dumps(summary, indent=1))
    return 0


def cmd_exec(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    run = Run(args.out, cfg)
    skip = [s for s in (args.skip_db or []) if s]
    if args.stage == "seq_mmseqs":
        res = stage_seq_search(run, kinds=("mmseqs",), skip=skip)
    elif args.stage == "seq_diamond":
        res = stage_seq_search(run, kinds=("diamond",), skip=skip)
    elif args.stage == "struct":
        i = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
        n = int(os.environ.get("NOV_NSHARDS", "1")) if not args.shard else int(args.shard.split("/")[1])
        res = stage_struct_search(run, args.shard or f"{i}/{n}", skip=skip)
    elif args.stage == "decide":
        dec = read_review_decisions(args.review_decisions) if args.review_decisions else None
        res = stage_decide(run, review_decisions=dec)
    elif args.stage == "prepare":
        print("prepare is part of `glp1r novelty run`", file=sys.stderr)
        return 2
    else:
        return 2
    print(json.dumps(res, indent=1, default=str))
    failed = [k for k, v in res.items() if isinstance(v, str) and v.startswith("FAILED")] if isinstance(res, dict) else []
    return 1 if failed else 0


def cmd_summarize(args: argparse.Namespace) -> int:
    s = summarize_results(args.results, by=args.by)
    txt = format_summary(s)
    print(txt)
    if args.out:
        atomic_write_json(args.out, s)
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    """Re-run only the decision stage with explicit reviewer decisions (cannot clear incomplete or hard-failed candidates)."""
    cfg = load_config(args.config)
    run = Run(args.results, cfg)
    dec = read_review_decisions(args.decisions)
    summary = stage_decide(run, review_decisions=dec)
    print(json.dumps(summary, indent=1))
    return 0


def cmd_refs(args: argparse.Namespace) -> int:
    if args.refs_cmd == "fetch":
        res = R.fetch_all(refresh=args.refresh)
        print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}, indent=1))
        return 1 if res["errors"] else 0
    if args.refs_cmd == "build":
        rep = R.build_known_ligands()
        print(json.dumps({k: rep[k] for k in ("n_records", "n_expanded_sequences", "problems", "categories")}, indent=1))
        return 1 if rep["problems"] else 0
    if args.refs_cmd == "literature":
        from . import novelty_lit
        doc = novelty_lit.extract()
        print(json.dumps({"n_records": len(doc["records"]), "ids": [r["id"] for r in doc["records"]],
                          "not_retrievable": [(x["source"], x["what"]) for x in doc["not_retrievable"]]}, indent=1))
        return 0
    if args.refs_cmd == "structures":
        res = R.build_known_agonist_structures()
        print(json.dumps({k: (v if k != "failed" else len(v)) for k, v in res.items()}))
        return 0 if not res["failed"] else 1
    if args.refs_cmd == "proteinbase":
        old = Path(args.old_snapshot) if args.old_snapshot else None
        print(json.dumps({k: v for k, v in R.build_proteinbase_union(old_snapshot=old).items() if k != "inputs"}, indent=1))
        return 0
    if args.refs_cmd == "mmdb":
        cfg = load_config(args.config)
        print(json.dumps(R.build_mmseqs_dbs(cfg["tools"]["mmseqs"]), indent=1))
        return 0
    if args.refs_cmd == "stats":
        cfg = load_config(args.config)
        st = compute_db_stats(cfg)
        atomic_write_json(R.NOV_DIR / "db_stats.json", st)
        print(json.dumps(st, indent=1))
        return 0
    return 2


def compute_db_stats(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Residue/sequence counts of the searched databases (used for window E-values) and the composition background."""
    stats: dict[str, Any] = {"computed_utc": utc_now_iso(), "databases": {}}
    for d in cfg["databases"]["sequence"]:
        if d["kind"] == "mmseqs":
            idx = Path(d["path_resolved"] + ".index")
            if idx.exists():
                n = res = 0
                with open(idx) as fh:
                    for ln in fh:
                        n += 1
                        res += int(ln.split("\t")[2]) - 2
                stats["databases"][d["label"]] = {"n_sequences": n, "n_residues": res, "source": "mmseqs .index lengths minus 2 per entry"}
        elif d["kind"] == "diamond" and os.path.exists(d["path_resolved"]):
            cp = subprocess.run([cfg["tools"]["diamond"], "dbinfo", "-d", d["path_resolved"]], capture_output=True, text=True)
            txt = cp.stdout + cp.stderr
            m1, m2 = re.search(r"Sequences\s+(\d+)", txt), re.search(r"Letters\s+(\d+)", txt)
            stats["databases"][d["label"]] = {"n_sequences": int(m1.group(1)) if m1 else None, "n_residues": int(m2.group(1)) if m2 else None,
                                              "source": "diamond dbinfo"}
    return stats


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("novelty", help="provenance, sequence/structure novelty and eligibility review (see reports/novelty_policy.md)")
    nsub = p.add_subparsers(dest="novelty_cmd", metavar="<subcommand>")

    r = nsub.add_parser("run", help="screen candidates; heavy searches go to Slurm with --submit")
    r.add_argument("--candidates", required=True, help="TSV/CSV (columns cand_id, sequence, lineage_id, parent_cand_id, optimization_steps, gen_*) or FASTA")
    r.add_argument("--structures", help="directory of structure files named <cand_id>[__label].{cif,pdb}[.gz] or a manifest TSV (cand_id,path[,chain,label])")
    r.add_argument("--out", required=True)
    r.add_argument("--config", default=None)
    r.add_argument("--parents", help="optional table with the candidate records of parents not present in --candidates")
    r.add_argument("--review-decisions", dest="review_decisions", help="explicit reviewer decisions TSV (cand_id,decision,reviewer,rationale)")
    r.add_argument("--submit", action="store_true", help="submit searches to Slurm (account gerstein, partition day)")
    r.add_argument("--account", default="gerstein")
    r.add_argument("--partition", default="day,scavenge,week", help="Slurm partition list (the scheduler picks the earliest start; `week` alone rejects jobs <24 h, `day` can queue for hours)")
    r.add_argument("--shards", type=int, default=8, help="structure-search array size (max)")
    r.add_argument("--skip-db", nargs="*", help="database labels to skip (their searches become 'incomplete')")
    r.add_argument("--local-ok", action="store_true", help="allow running searches in this process (tiny inputs only)")
    r.set_defaults(func=cmd_run)

    s = nsub.add_parser("summarize", help="per-group hard-fail / review-required / cleared rates")
    s.add_argument("--results", required=True, help="novelty run directory or novelty_results.tsv")
    s.add_argument("--by", default="nov_family")
    s.add_argument("--out")
    s.set_defaults(func=cmd_summarize)

    e = nsub.add_parser("exec", help="(internal) run one stage of a prepared run directory, e.g. inside a Slurm job")
    e.add_argument("--out", required=True)
    e.add_argument("--stage", required=True, choices=["seq_mmseqs", "seq_diamond", "struct", "decide", "prepare"])
    e.add_argument("--shard")
    e.add_argument("--config", default=None)
    e.add_argument("--skip-db", nargs="*")
    e.add_argument("--review-decisions", dest="review_decisions")
    e.set_defaults(func=cmd_exec)

    v = nsub.add_parser("review", help="apply explicit reviewer decisions to an existing run (cannot clear incomplete/hard-failed candidates)")
    v.add_argument("--results", required=True)
    v.add_argument("--decisions", required=True)
    v.add_argument("--config", default=None)
    v.set_defaults(func=cmd_review)

    rf = nsub.add_parser("refs", help="reference data: known GLP1R ligands, Proteinbase union, known-agonist structures, small MMseqs DBs")
    rf.add_argument("refs_cmd", choices=["fetch", "build", "literature", "structures", "proteinbase", "mmdb", "stats"])
    rf.add_argument("--refresh", action="store_true")
    rf.add_argument("--old-snapshot")
    rf.add_argument("--config", default=None)
    rf.set_defaults(func=cmd_refs)

    try:                                                    # calibration helpers live in a separate module; optional import keeps `run` light
        import importlib
        importlib.import_module("glp1r_design.novelty_calibrate").register_calibrate(nsub)
    except ModuleNotFoundError as ex:                       # pragma: no cover
        if ex.name != "glp1r_design.novelty_calibrate":
            raise
    p.set_defaults(func=lambda a: (p.print_help() or 1))


def main(argv: Sequence[str] | None = None) -> int:
    """Stand-alone entry (`python -m glp1r_design.novelty <subcommand> ...`): used by Slurm jobs so they do not depend on the
    state of other modules registered in glp1r_design.cli."""
    parser = argparse.ArgumentParser(prog="glp1r-novelty")
    sub = parser.add_subparsers(dest="command")
    register(sub)
    args = parser.parse_args(["novelty", *(list(argv) if argv is not None else sys.argv[1:])])
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

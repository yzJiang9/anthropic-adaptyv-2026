"""`glp1r prepare [--model-id ID ... | --all]` -- receptor ensemble preparation (task structures_prep).

Per model (stage 1) -> residue map, receptor-only / full-context / reference-only inputs, construct record, membrane frames,
reference-ligand contacts and segmentation, glycan sites (+ hypothetical envelopes), optional wild-type-restored variant.
Across models (stage 2) -> consensus TMD core alignment set and ensemble contact persistence.
Per model again (stage 3) -> regions.json (domains, contact sets with evidence tags, pocket, forbidden surfaces) and the design crop.
Finally -> registry.json and the human-readable reports (structure_audit.md, contact_rationale.md).

Idempotent: every model directory carries manifest.json + DONE.json built with common.input_signature (hashes of the untouched
originals, configs, tables and code); stale inputs invalidate results. Nothing here is experimental evidence.
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import gzip
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import gemmi
import numpy as np

from . import membrane as M
from . import paths
from . import regions as R
from . import structures as S
from .common import (atomic_write_json, atomic_write_text, code_fingerprint, get_logger, input_signature, is_done, load_yaml,
                     mark_done, mark_failed, read_json, sha256_file, sha256_text, utc_now_iso, write_manifest)
from .fetch_structures import (CHALLENGE_END, CHALLENGE_START, challenge_segment, read_fasta_sequence, segment_sha256)

log = get_logger("glp1r.prepare")

CONFIG_PATH = paths.CONFIGS / "structures.yaml"
OUT_ROOT = paths.PROCESSED / "structures"
GLYCAN_COMP_IDS = {"NAG", "NDG", "BMA", "MAN", "FUC", "GAL", "SIA", "BGC", "GLC", "A2G", "FUL", "XYP"}


# ----------------------------------------------------------------------------------------------------- context


@dataclass
class Context:
    cfg: dict
    uniprot_seq: str
    uniprot: dict
    gpcrdb: dict[int, dict]
    natural_variants: dict[int, set[str]]
    panel: dict[str, str]
    measured: dict[int, dict]
    tm_ranges_uniprot: list[tuple[int, int]]
    domain_ranges: dict[str, list[list[int]]]
    pmid_meta: dict[str, dict] = field(default_factory=dict)
    statements: list[dict] = field(default_factory=list)


def load_context() -> Context:
    cfg = load_yaml(CONFIG_PATH)
    up_json = OUT_ROOT / "uniprot_P43220.json"
    if not up_json.exists():
        raise FileNotFoundError("data/processed/structures/uniprot_P43220.json missing: run `glp1r fetch uniprot` first")
    uni = read_json(up_json)
    seq = uni["sequences"]["canonical_full_length"]["sequence"]
    if not uni["verification_vs_challenge"]["all_ok"]:
        raise ValueError("UniProt verification against the challenge reference failed; refusing to prepare structures")
    gp = R.load_gpcrdb_residues(paths.STRUCT_REF / "gpcrdb" / "glp1r_human_residues.json", seq, cfg["numbering"]["signal_peptide_end"])
    nat: dict[int, set[str]] = {}
    for v in uni.get("natural_variants", []):
        for a in v.get("alternatives") or []:
            nat.setdefault(v["start"], set()).add(a)
    panel = S.read_panel()
    measured = R.load_measured_function(paths.STRUCT_REF / "gpcrdb" / "glp1r_human_mutants.json", uni,
                                        paths.STRUCT_REF / "literature", cfg["regions"]["measured_function_thresholds"])
    tm_uni = [(t["start"], t["end"]) for t in uni["topology"] if t["type"] == "Transmembrane"]
    pmid_meta: dict[str, dict] = {}
    for f in (paths.STRUCT_REF / "literature").glob("PMID*_europepmc.json"):
        try:
            r = read_json(f)["resultList"]["result"]
            if r:
                pmid_meta[r[0].get("pmid") or f.name[4:-14]] = {k: r[0].get(k) for k in ("pmid", "pmcid", "doi", "title", "authorString", "pubYear")} | {
                    "journal": (r[0].get("journalInfo", {}).get("journal", {}) or {}).get("title") or r[0].get("journalTitle")}
        except Exception:
            continue
    ctx = Context(cfg, seq, uni, gp, nat, panel, measured, tm_uni, R.domain_ranges(gp), pmid_meta)
    ctx.statements = verify_literature_statements(cfg.get("literature_statements", []))
    return ctx


def verify_original_file(path: Path) -> dict:
    """The untouched original must match its provenance sidecar (never edited)."""
    meta_path = Path(str(path) + ".meta.json")
    if not path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"{path} or its .meta.json is missing: run `glp1r fetch structures`")
    meta = read_json(meta_path)
    sha = sha256_file(path)
    if meta.get("sha256") != sha:
        raise ValueError(f"{path} was modified after download (sha256 mismatch against {meta_path.name})")
    return {"path": str(path), "sha256": sha, "retrieved_utc": meta.get("retrieved_utc"), "source_url": meta.get("source_url")}


# ----------------------------------------------------------------------------------------------------- stage 1 helpers


def one3(aa: str) -> str:
    return S._ONE_TO_THREE[aa]


def _expect_check(model_id: str, spec: Mapping[str, Any], receptor: S.EntityInfo, ligands: Sequence[S.EntityInfo],
                  cls: Mapping[str, Mapping[str, Any]], ents: Sequence[S.EntityInfo], resolution: float | None) -> list[str]:
    """Compare curated expectations with what the file actually contains; return the list of mismatches."""
    exp = spec.get("expect", {})
    bad: list[str] = []
    if exp.get("receptor_auth") and exp["receptor_auth"] not in receptor.auth_asym_ids:
        bad.append(f"receptor auth chain {receptor.auth_asym_ids} != expected {exp['receptor_auth']}")
    if exp.get("receptor_label") and exp["receptor_label"] not in receptor.label_asym_ids:
        bad.append(f"receptor label chain {receptor.label_asym_ids} != expected {exp['receptor_label']}")
    if "ligand_auth" in exp:
        if exp["ligand_auth"] is None:
            if ligands:
                bad.append(f"expected no peptide ligand but found {[l.auth_asym_ids for l in ligands]}")
        else:
            if not ligands:
                bad.append("expected a peptide ligand but none was identified")
            else:
                lig = ligands[0]
                if exp["ligand_auth"] not in lig.auth_asym_ids:
                    bad.append(f"ligand auth chain {lig.auth_asym_ids} != expected {exp['ligand_auth']}")
                if exp.get("ligand_label") and exp["ligand_label"] not in lig.label_asym_ids:
                    bad.append(f"ligand label chain {lig.label_asym_ids} != expected {exp['ligand_label']}")
                if exp.get("ligand_length") and lig.length != exp["ligand_length"]:
                    bad.append(f"ligand length {lig.length} != expected {exp['ligand_length']}")
    has_g = any(c["class"].startswith("g_protein") for c in cls.values())
    has_nb = any(c["class"] in ("nanobody", "scfv") for c in cls.values())
    if "g_protein" in exp and bool(exp["g_protein"]) != has_g:
        bad.append(f"G protein present={has_g}, expected {exp['g_protein']}")
    if "nanobody" in exp and bool(exp["nanobody"]) != has_nb:
        bad.append(f"nanobody/scFv present={has_nb}, expected {exp['nanobody']}")
    return bad


def _motif_annotation(seq: str, motifs: Mapping[str, str]) -> list[dict]:
    out = []
    for name, rx in motifs.items():
        for m in re.finditer(rx, seq):
            out.append({"motif": name, "start": m.start() + 1, "end": m.end(), "sequence": m.group(0),
                        "status": "inferred_by_motif_match_not_deposited"})
    return out


def _runs(flags: Sequence[bool]) -> list[tuple[int, int]]:
    out, start = [], None
    for i, f in enumerate(flags, start=1):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags)))
    return out


def construct_record(model_id: str, spec: Mapping[str, Any], st: gemmi.Structure, block: gemmi.cif.Block, receptor: S.EntityInfo,
                     rmap: S.ResidueMapResult, ctx: Context, organism_ok: bool, restoration_log: list[dict] | None) -> dict:
    rows = rmap.rows
    n = len(rows)
    aligned = [bool(r["uniprot_pos"]) for r in rows]
    runs = _runs([not a for a in aligned])
    tags = []
    for a, b in runs:
        seq = rmap.seqres[a - 1:b]
        kind = "N-terminal non-UniProt run" if a == 1 else ("C-terminal non-UniProt run" if b == n else "internal non-UniProt insertion (fusion partner/linker)")
        deposited = sorted({r["note"].split("deposited:")[1].split(";")[0] for r in rows[a - 1:b] if "deposited:" in r["note"]})
        tags.append({"seqres_start": a, "seqres_end": b, "length": b - a + 1, "sequence": seq, "kind": kind,
                     "n_resolved": sum(1 for r in rows[a - 1:b] if r["has_coords"] == "true"), "deposited_annotation": deposited,
                     "motifs": _motif_annotation(seq, ctx.cfg["tag_motifs"])})
    subs = []
    for r in rows:
        if "substitution:" in r["note"]:
            doc = [x for x in r["note"].split(";") if x.startswith("deposited:")]
            nat = "matches_UniProt_natural_variant" in r["note"]
            subs.append({"uniprot_pos": int(r["uniprot_pos"]), "uniprot_aa": r["uniprot_aa"], "model_aa": r["model_aa"],
                         "label_seq_id": int(r["label_seq_id"]),
                         "class": "natural_variant_polymorphism" if nat else ("documented_engineered" if any("engineered" in d for d in doc) else "undocumented_or_other"),
                         "deposited_annotation": doc[0].split(":", 1)[1] if doc else None,
                         "species_difference": not organism_ok,
                         "has_coords": r["has_coords"] == "true"})
    unres = [[a, b] for a, b in S._ranges(int(r["uniprot_pos"]) for r in rows if r["uniprot_pos"] and r["has_coords"] != "true")]
    res = [[a, b] for a, b in rmap.summary["uniprot_resolved_ranges"]]
    seqres = rmap.seqres
    return {
        "model_id": model_id, "pdb_id": spec["pdb_id"],
        "receptor": {"entity_id": receptor.entity_id, "label_asym_id": rmap.label_asym_id, "auth_asym_id": rmap.auth_asym_id,
                     "description": receptor.description, "organism_deposited": receptor.organism,
                     "uniprot_accession_deposited": [d for d in receptor.db_refs]},
        "sequence_classes": {
            "canonical_full_length": {"uniprot": "P43220-1", "length": len(ctx.uniprot_seq), "sha256": sha256_text(ctx.uniprot_seq)},
            "challenge_target_segment": {"range": [CHALLENGE_START, CHALLENGE_END], "length": CHALLENGE_END - CHALLENGE_START + 1,
                                         "sha256": segment_sha256(challenge_segment(ctx.uniprot_seq))},
            "engineered_structure_construct": {"description": "SEQRES of this structure's receptor entity (one-letter; X = non-standard monomer); "
                                                              "NEVER merged with the two sequences above", "length": len(seqres),
                                               "sequence": seqres, "sha256": sha256_text(seqres)}},
        "aligned_segments_seqres_to_uniprot": rmap.segments,
        "deposited_alignment_ranges": rmap.summary["deposited_alignment_ranges"],
        "non_uniprot_runs": tags,
        "substitutions_vs_canonical": subs,
        "n_substitutions_vs_canonical": len(subs),
        "n_documented_engineered": sum(1 for s in subs if s["class"] == "documented_engineered"),
        "n_natural_variant": sum(1 for s in subs if s["class"] == "natural_variant_polymorphism"),
        "resolved_uniprot_ranges": res,
        "unresolved_uniprot_ranges_within_construct": unres,
        "n_resolved_residues": rmap.summary["n_resolved"],
        "wt_restoration": restoration_log,
        "alignment_diagnostics": {k: rmap.summary[k] for k in ("n_alignment_pairs_outside_deposited_range_dropped",
                                                                "n_alignment_pairs_disagreeing_with_deposited_offset")},
    }


def attached_glycans(st: gemmi.Structure, receptor_label_asym: str, max_dist: float) -> list[dict]:
    """Glycan subchains (NAG/BMA/MAN/...) covalently attached to the receptor (a glycan atom within max_dist of a receptor atom)."""
    from scipy.spatial import cKDTree

    rec = S.residue_atom_table(st, label_asym_id=receptor_label_asym)
    if len(rec["xyz"]) == 0:
        return []
    tree = cKDTree(rec["xyz"])
    found: dict[str, dict] = {}
    for ch in st[0]:
        for res in ch:
            if res.name not in GLYCAN_COMP_IDS or res.subchain == receptor_label_asym:
                continue
            for a in res:
                if a.occ <= 0 or a.element.name == "H":
                    continue
                d, j = tree.query([a.pos.x, a.pos.y, a.pos.z])
                if d <= max_dist:
                    rec_res = int(rec["res"][j])
                    g = found.setdefault(res.subchain, {"label_asym_id": res.subchain, "auth_chain": ch.name, "residues": [], "attached_receptor_label_seq_ids": set(), "entity_id": res.entity_id})
                    g["attached_receptor_label_seq_ids"].add(rec_res)
                    break
    # include every residue of an attached subchain (branched glycans: only the first residue touches the receptor)
    for ch in st[0]:
        for res in ch:
            if res.subchain in found:
                found[res.subchain]["residues"].append({"name": res.name, "auth_seq_id": res.seqid.num})
    out = []
    for g in found.values():
        g["attached_receptor_label_seq_ids"] = sorted(g["attached_receptor_label_seq_ids"])
        out.append(g)
    return out


def glycan_envelope(site_atoms: dict[str, np.ndarray], receptor_xyz: np.ndarray, params: Mapping[str, Any]) -> dict | None:
    """Hypothetical steric envelope for an UNMODELLED N-glycan: a sphere placed along the least-hindered direction near the
    side-chain (CG->ND2) direction. Always labelled hypothetical; never an observed glycan."""
    from scipy.spatial import cKDTree

    nd2, cg = site_atoms.get("ND2"), site_atoms.get("CG")
    if nd2 is None or cg is None:
        return None
    base = nd2 - cg
    base /= np.linalg.norm(base)
    rng = np.random.default_rng(12345)  # fixed seed: reproducible
    dirs = rng.normal(size=(int(params["n_directions"]), 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    dirs = dirs[dirs @ base >= np.cos(np.radians(70.0))]  # cone around the side-chain direction
    dirs = np.vstack([base, dirs])
    tree = cKDTree(receptor_xyz)
    radius, off = float(params["radius_A"]), float(params["offset_A"])
    best = None
    sample = rng.normal(size=(300, 3))
    sample /= np.linalg.norm(sample, axis=1)[:, None]
    sample *= (rng.random(300) ** (1 / 3))[:, None] * radius
    for d in dirs:
        centre = nd2 + d * off
        pts = centre + sample
        dist, _ = tree.query(pts)
        frac = float(np.mean(dist < 2.0))  # fraction of the envelope volume inside receptor atoms
        if best is None or frac < best[0]:
            best = (frac, d, centre)
    frac, d, centre = best
    return {"centre": [float(x) for x in centre], "radius_A": radius, "direction": [float(x) for x in d],
            "receptor_overlap_fraction": round(frac, 3), "exceeds_max_overlap": frac > float(params["max_receptor_overlap_fraction"]),
            "hypothetical": True,
            "note": "conservative steric envelope of an unmodelled N-glycan (hypothesis, not an observed glycan)"}


# ----------------------------------------------------------------------------------------------------- stage 1


def _domain_of(ctx: Context, uniprot_pos: int | None) -> str:
    if uniprot_pos is None:
        return "non_UniProt"
    return ctx.gpcrdb[uniprot_pos]["domain"]


def _ca_by_uniprot(st: gemmi.Structure, rows: Sequence[Mapping[str, str]], label_asym: str) -> dict[int, np.ndarray]:
    lab2up = {int(r["label_seq_id"]): int(r["uniprot_pos"]) for r in rows if r["uniprot_pos"]}
    out: dict[int, np.ndarray] = {}
    for ch in st[0]:
        for res in ch:
            if res.subchain != label_asym or res.label_seq is None or int(res.label_seq) not in lab2up:
                continue
            a = res.find_atom("CA", "*")
            if a is not None and a.occ > 0:
                out[lab2up[int(res.label_seq)]] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def verify_written_input(path: Path, st_orig: gemmi.Structure, label_asym: str, expected_label_ids: set[int],
                         forbid_subchains: set[str]) -> dict:
    """Re-read a written input and prove: only expected residues, original numbering fields, unchanged coordinates, consistent
    _entity_poly_seq numbering, and no atom from a forbidden subchain (e.g. the reference ligand)."""
    st = S.load_structure(path)
    block = gemmi.cif.read(str(path)).sole_block()
    orig = {}
    for ch in st_orig[0]:
        for res in ch:
            if res.subchain == label_asym and res.label_seq is not None:
                orig[int(res.label_seq)] = (ch.name, res.seqid.num, res.seqid.icode.strip(), res.name, {a.name: (a.pos.x, a.pos.y, a.pos.z) for a in res})
    got_ids, max_dev, n_bad_numbering = set(), 0.0, 0
    forbidden_hits = 0
    for ch in st[0]:
        for res in ch:
            if res.subchain in forbid_subchains:
                forbidden_hits += 1
            if res.subchain != label_asym:
                continue
            lid = int(res.label_seq)
            got_ids.add(lid)
            o = orig.get(lid)
            if o is None or (ch.name, res.seqid.num, res.seqid.icode.strip(), res.name) != o[:4]:
                n_bad_numbering += 1
                continue
            for a in res:
                p0 = o[4].get(a.name)
                if p0 is None:
                    n_bad_numbering += 1
                    continue
                max_dev = max(max_dev, float(np.linalg.norm(np.array([a.pos.x, a.pos.y, a.pos.z]) - np.array(p0))))
    t = block.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"])
    nums = [int(gemmi.cif.as_string(r[1])) for r in t]
    rec_entity = None
    for e in st.entities:
        if label_asym in e.subchains:
            rec_entity = e.name
    nums_receptor = [int(gemmi.cif.as_string(r[1])) for r in t if gemmi.cif.as_string(r[0]) == rec_entity]
    res = {"path": str(path), "n_receptor_residues": len(got_ids), "expected_residues": len(expected_label_ids),
           "residue_ids_match_expected": got_ids == expected_label_ids, "numbering_mismatches": n_bad_numbering,
           "max_coordinate_deviation_A": round(max_dev, 6), "entity_poly_seq_nums_match": sorted(nums_receptor) == sorted(expected_label_ids) or
           expected_label_ids <= set(nums_receptor), "forbidden_subchain_residues_found": forbidden_hits}
    res["ok"] = bool(res["residue_ids_match_expected"] and n_bad_numbering == 0 and max_dev < 1e-3 and forbidden_hits == 0)
    return res


def _quote_check(text_by_source: Mapping[str, str], quote: str) -> bool:
    """Whitespace-insensitive containment (PMC/bioRxiv HTML renders subscripts as 'G s', non-breaking spaces etc.); characters are never altered."""
    q = re.sub(r"\s+", "", quote).lower()
    return any(q in re.sub(r"\s+", "", t).lower() for t in text_by_source.values())


_LIT_TEXT_CACHE: dict[str, str] = {}


def literature_text(name_hint: str) -> dict[str, str]:
    """Plain-text versions of the saved literature files whose names contain `name_hint` (XML/HTML tags stripped)."""
    out: dict[str, str] = {}
    for f in sorted((paths.STRUCT_REF / "literature").glob("*")):
        if f.suffix not in (".xml", ".html") or name_hint not in f.name:
            continue
        key = str(f)
        if key not in _LIT_TEXT_CACHE:
            raw = f.read_text(encoding="utf-8", errors="replace")
            raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
            txt = re.sub(r"<[^>]+>", " ", raw)
            import html as _html

            _LIT_TEXT_CACHE[key] = _html.unescape(txt)
        out[f.name] = _LIT_TEXT_CACHE[key]
    return out


def verify_literature_statements(items: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Search every curated verbatim quote in its saved full text (whitespace-insensitive; dashes normalised). Unverified ones stay flagged."""
    out = []
    for it in items:
        e = dict(it)
        texts = literature_text(str(it["file"]))
        norm = {k: v.replace("\u2013", "-").replace("\u2212", "-") for k, v in texts.items()}
        e["quote_verified_in_saved_text"] = bool(norm) and _quote_check(norm, str(it["quote"]).replace("\u2013", "-"))
        e["checked_files"] = sorted(texts)
        out.append(e)
    return out


def verify_state_quotes(spec: Mapping[str, Any]) -> list[dict]:
    """Check every curated `paper_text` quote against the saved full text; unverifiable quotes are flagged, never assumed."""
    out = []
    for ev in spec.get("state_support", []):
        e = dict(ev)
        if e.get("kind") == "paper_text":
            src = e.get("source", "")
            m = re.search(r"(PMC\d+|biorxiv_[0-9._A-Za-z-]+)", src) or re.search(r"file literature/([^\s)]+)", src)
            hint = m.group(1) if m else ""
            texts = literature_text(hint) if hint else {}
            e["quote_verified_in_saved_text"] = bool(texts) and _quote_check(texts, e["quote"])
            e["checked_files"] = sorted(texts)
        out.append(e)
    return out


def stage1_model(ctx: Context, model_id: str, spec: Mapping[str, Any], out_root: Path, restore: bool = False) -> dict:
    cfg = ctx.cfg
    pdb = spec["pdb_id"]
    cif_path = paths.STRUCT_REF / f"{pdb}.cif"
    orig_info = verify_original_file(cif_path)
    mdir = out_root / model_id
    (mdir / "reference_only").mkdir(parents=True, exist_ok=True)
    st = S.load_structure(cif_path)
    st_orig = S.load_structure(cif_path)  # untouched copy for verification and the reference ligand
    block = gemmi.cif.read(str(cif_path)).sole_block()
    ents = S.describe_entities(st, block)
    cls = S.classify_entities(ents, ctx.uniprot_seq, ctx.panel, cfg["entities"])
    recs = [e for e in ents if cls[e.entity_id]["class"] == "receptor"]
    if len(recs) != 1:
        raise ValueError(f"{model_id}: expected exactly one receptor entity by sequence alignment, found {[e.entity_id for e in recs]}")
    receptor = recs[0]
    label_asym = receptor.label_asym_ids[0]
    organism_ok = (receptor.organism or "").lower().startswith("homo sapiens")
    if not organism_ok:
        raise ValueError(f"{model_id}: receptor organism '{receptor.organism}' is not Homo sapiens")
    ligands = [e for e in ents if cls[e.entity_id]["class"] == "peptide_ligand"]
    others = [e for e in ents if e.entity_id != receptor.entity_id and e.kind != "water"]
    contacts = S.entity_contact_counts(st, receptor, others, cfg["entities"]["contact_cutoff_A"], label_asym)
    ligand_method = "sequence_alignment_to_reference_hormone_panel" if ligands else None
    if not ligands:
        cands = [e for e in ents if e.kind == "polymer" and e.entity_id != receptor.entity_id and e.length <= cfg["entities"]["peptide_max_len"]
                 and contacts.get(e.entity_id, {}).get("n_atom_pairs", 0) >= 100 and contacts.get(e.entity_id, {}).get("n_receptor_residues", 0) >= 10]
        if cands:
            lig = max(cands, key=lambda e: contacts[e.entity_id]["n_atom_pairs"])
            ligands = [lig]
            cls[lig.entity_id] = {"class": "peptide_ligand_by_contacts", "evidence": "receptor_contacts_only"}
            ligand_method = "receptor_contacts_only (no sequence match to the hormone panel; non-canonical residues likely)"
    mism = _expect_check(model_id, spec, receptor, ligands, cls, ents, st.resolution)
    if mism:
        raise ValueError(f"{model_id}: file contradicts curated expectations: " + "; ".join(mism))

    # ---- optional wild-type restoration (variant); original file and original-model outputs are untouched
    restoration_log = None
    if restore:
        rm0 = S.build_residue_map(st, block, receptor, ctx.uniprot_seq, ctx.natural_variants)
        subs = [r for r in rm0.rows if "substitution:" in r["note"]]
        if len(subs) > cfg["wt_restoration"]["max_substitutions"]:
            raise ValueError(f"{model_id}: {len(subs)} substitutions exceed wt_restoration.max_substitutions")
        undoc = [r for r in subs if "deposited:undocumented" in r["note"]]
        if undoc:
            raise ValueError(f"{model_id}: refusing to restore undocumented substitutions {[r['note'] for r in undoc]}")
        substitutions = [{"label_seq_id": int(r["label_seq_id"]), "uniprot_pos": int(r["uniprot_pos"]), "canonical_aa": r["uniprot_aa"],
                          "model_aa": r["model_aa"], "documented_as": [x for x in r["note"].split(";") if x.startswith("deposited:")]} for r in subs]
        restoration_log = S.restore_wild_type(st, label_asym, substitutions)
        for e in st.entities:
            if e.name == receptor.entity_id:
                fs = list(e.full_sequence)
                for s in substitutions:
                    fs[s["label_seq_id"] - 1] = one3(s["canonical_aa"])
                e.full_sequence = fs
        for entry, s in zip(restoration_log, substitutions):
            entry["documented_as"] = s["documented_as"]
            entry["uniprot_aa_restored"] = s["canonical_aa"]
            entry["deposited_model_aa"] = s["model_aa"]
        ents = S.describe_entities(st, block)
        receptor = [e for e in ents if e.entity_id == receptor.entity_id][0]

    rmap = S.build_residue_map(st, block, receptor, ctx.uniprot_seq, ctx.natural_variants, label_asym_id=label_asym)
    rows = rmap.rows
    if restore and restoration_log:
        by_label = {r["label_seq_id"]: r for r in rows}
        for e in restoration_log:
            r = by_label[str(e["label_seq_id"])]
            r["note"] = ";".join(filter(None, [r["note"], f"wt_restored_from_{e['deposited_model_aa']}(sidechain_beyond_CB_not_modelled)"]))
    kept = {int(r["label_seq_id"]) for r in rows if r["has_coords"] == "true" and r["uniprot_pos"]}
    for r in rows:
        r["boltzgen_label_seq_id"] = r["label_seq_id"] if int(r["label_seq_id"]) in kept else ""
    S.write_residue_map(rows, mdir / "residue_map.tsv")

    # ---- inputs
    kept_sorted = sorted(kept)
    keep_receptor = lambda ch, res: res.subchain == label_asym and res.label_seq is not None and int(res.label_seq) in kept  # noqa: E731
    ligand_labels = {l for e in ligands for l in e.label_asym_ids}
    title_base = f"{pdb} {model_id}"
    ro = S.write_filtered_cif(st, mdir / "receptor_only.cif", keep=keep_receptor, keep_entity_ids={receptor.entity_id},
                              seqres_nums={receptor.entity_id: kept_sorted}, title=f"{title_base} receptor only (generation input: no peptide ligand, G protein, "
                                                                                 "nanobody/Fab, waters or tags)", drop_hydrogens=True)
    glycans = attached_glycans(st, label_asym, cfg["inputs"]["full_context"]["glycan_attach_dist_A"]) if cfg["inputs"]["full_context"]["include_attached_glycans"] else []
    gl_sub = {g["label_asym_id"] for g in glycans}
    gl_ent = {g["entity_id"] for g in glycans}
    keep_ctx = lambda ch, res: keep_receptor(ch, res) or res.subchain in gl_sub  # noqa: E731
    fc = S.write_filtered_cif(st, mdir / "full_context.cif", keep=keep_ctx, keep_entity_ids={receptor.entity_id} | gl_ent,
                              seqres_nums={receptor.entity_id: kept_sorted},
                              title=f"{title_base} full evaluation context: receptor + resolved attached glycans (no ligand/G protein/nanobody)", drop_hydrogens=True)
    keep_ref = lambda ch, res: keep_receptor(ch, res) or res.subchain in ligand_labels  # noqa: E731
    ref_ent = {receptor.entity_id} | {e.entity_id for e in ligands}
    rc = None
    if ligands:
        rc = S.write_filtered_cif(st, mdir / "reference_only" / "reference_complex.cif", keep=keep_ref, keep_entity_ids=ref_ent,
                                  seqres_nums={receptor.entity_id: kept_sorted},
                                  title=f"{title_base} REFERENCE ONLY (receptor + native peptide ligand): analysis/controls, never a generation input",
                                  drop_hydrogens=True)
    v_ro = verify_written_input(mdir / "receptor_only.cif", st_orig if not restore else st, label_asym, kept, ligand_labels | (set().union(*[set(e.label_asym_ids) for e in others])))
    v_fc = verify_written_input(mdir / "full_context.cif", st_orig if not restore else st, label_asym, kept, ligand_labels)
    if not (v_ro["ok"] and v_fc["ok"]):
        raise RuntimeError(f"{model_id}: written inputs failed verification: {v_ro} {v_fc}")

    # ---- construct record
    construct = construct_record(model_id, spec, st, block, receptor, rmap, ctx, organism_ok, restoration_log)
    other_entities = [{"entity_id": e.entity_id, "class": cls[e.entity_id]["class"], "evidence": cls[e.entity_id].get("evidence"),
                       "description": e.description, "organism": e.organism, "label_asym_ids": e.label_asym_ids, "auth_asym_ids": e.auth_asym_ids,
                       "length": e.length, "n_resolved": e.n_resolved, "comp_ids": e.comp_ids, "receptor_contacts_4p5A": contacts.get(e.entity_id),
                       "db_refs": e.db_refs} for e in ents if e.entity_id != receptor.entity_id and e.kind != "water"]
    construct["other_entities_in_deposition"] = other_entities
    construct["context_non_polymers_excluded_from_full_context"] = sorted({c for e in others if e.kind in ("non-polymer",) for c in e.comp_ids if c not in GLYCAN_COMP_IDS and c != "HOH"})
    construct["attached_glycans_resolved"] = glycans
    construct["resolution_A"] = st.resolution
    construct["experimental_method"] = block.find_value("_exptl.method")
    construct["original_file"] = orig_info
    atomic_write_json(mdir / "construct.json", construct)

    # ---- glycosylation sites (UniProt) and hypothetical envelopes
    rec_tab = S.residue_atom_table(S.load_structure(mdir / "receptor_only.cif"), label_asym_id=label_asym)
    gl_sites = []
    by_up = {int(r["uniprot_pos"]): r for r in rows if r["uniprot_pos"]}
    for f in ctx.uniprot["glycosylation_sites"]:
        pos = f["start"]
        r = by_up.get(pos)
        attached = [g for g in glycans if r is not None and int(r["label_seq_id"]) in g["attached_receptor_label_seq_ids"]]
        site = {"uniprot_pos": pos, "uniprot_aa": ctx.uniprot_seq[pos - 1], "description": f["description"], "pubmed_ids": f["pubmed_ids"],
                "residue_in_construct": r is not None, "residue_resolved": bool(r and r["has_coords"] == "true"),
                "model_aa": r["model_aa"] if r else None,
                "glycan_resolved": bool(attached), "glycan_residues": [x for g in attached for x in g["residues"]]}
        if site["residue_resolved"] and not site["glycan_resolved"] and site["model_aa"] == "N":
            atoms = {}
            for ch in st[0]:
                for res in ch:
                    if res.subchain == label_asym and res.label_seq is not None and int(res.label_seq) == int(r["label_seq_id"]):
                        for a in res:
                            if a.name in ("ND2", "CG"):
                                atoms[a.name] = np.array([a.pos.x, a.pos.y, a.pos.z])
            env = glycan_envelope(atoms, rec_tab["xyz"], cfg["glycan_envelope"])
            site["hypothetical_envelope"] = env
            if env is None:
                site["envelope_unavailable_reason"] = "Asn side-chain atoms CG/ND2 are not modelled in this structure (truncated side chain): no envelope generated, nothing invented"
        gl_sites.append(site)
    atomic_write_json(mdir / "glycans.json", {"model_id": model_id, "sites": gl_sites,
                                              "note": "Envelopes are hypothetical steric allowances at documented UniProt N-glycosylation sites where no glycan is modelled; "
                                                      "they are never observed glycans. Resolved glycans (if any) are kept in full_context.cif."})

    # ---- membrane
    st_ro = S.load_structure(mdir / "receptor_only.cif")
    ca = _ca_by_uniprot(st_ro, rows, label_asym)
    helices = [np.array([ca[p] for p in range(s, e + 1) if p in ca]) for s, e in ctx.tm_ranges_uniprot]
    ecd_ca = np.array([ca[p] for p in ca if ctx.gpcrdb[p]["domain"] == "ECD"])
    cyt_ca = np.array([ca[p] for p in ca if ctx.gpcrdb[p]["domain"] in ("ICL1", "ICL2", "ICL3", "H8")])
    frames: dict[str, M.MembraneFrame] = {}
    avail: dict[str, Any] = {}
    dep_atoms = {}
    for ch in st_orig[0]:
        for res in ch:
            if res.het_flag == "H":
                continue
            for a in res:
                if a.element.name != "H":
                    dep_atoms[(ch.name, res.seqid.num, res.seqid.icode.strip(), a.name)] = (a.pos.x, a.pos.y, a.pos.z)
    opm_p = paths.STRUCT_REF / "membrane" / f"{pdb}_opm.pdb"
    if opm_p.exists():
        try:
            f = M.opm_frame(M.parse_opm_pdb(opm_p), dep_atoms)
            frames["OPM"] = M.orient_frame(f, ecd_ca, cyt_ca)
            avail["OPM"] = {"file": str(opm_p), "sha256": sha256_file(opm_p)}
        except Exception as ex:  # recorded, not fatal
            avail["OPM"] = {"error": f"{type(ex).__name__}: {ex}"}
    else:
        avail["OPM"] = {"error": "no OPM file retrievable for this entry"}
    pt_p = paths.STRUCT_REF / "membrane" / f"{pdb}_pdbtm.json"
    if pt_p.exists():
        try:
            frames["PDBTM"] = M.orient_frame(M.pdbtm_frame(M.parse_pdbtm_json(pt_p)), ecd_ca, cyt_ca)
            avail["PDBTM"] = {"file": str(pt_p), "sha256": sha256_file(pt_p)}
        except Exception as ex:
            avail["PDBTM"] = {"error": f"{type(ex).__name__}: {ex}"}
    else:
        avail["PDBTM"] = {"error": "no PDBTM file retrievable for this entry"}
    frames["ESTIMATE_TM_helices"] = M.orient_frame(M.estimate_frame(helices, [k % 2 == 0 for k in range(7)]), ecd_ca, cyt_ca)
    primary_name = cfg["membrane"]["primary_source"] if cfg["membrane"]["primary_source"] in frames else "ESTIMATE_TM_helices"
    clf_params = cfg["membrane"]["classifier"]
    clf = M.MembraneClassifier(rec_tab["xyz"], helices, frames[primary_name], clf_params)
    membrane_json = {
        "model_id": model_id, "schema": "membrane/v1", "coordinate_frame": "deposited model frame (same as receptor_only.cif)",
        "normal_points_to": "extracellular side", "primary_source": primary_name,
        "primary": frames[primary_name].to_json(), "alternatives": {k: v.to_json() for k, v in frames.items() if k != primary_name},
        "source_availability": avail, "frame_comparison": M.compare_frames(list(frames.values())),
        "classifier": {"classes": list(M.CLASSES), "allowed_classes": list(M.ALLOWED_CLASSES), "parameters": clf.to_json_params(),
                       "definition": M.__doc__.split("Classifier classes")[1].split("Allowed for")[0].strip() if "Classifier classes" in (M.__doc__ or "") else None},
        "uncertainty_note": "OPM, PDBTM and the TM-helix estimate are automated, model-dependent annotations; their disagreement (normal angle, centre offset, "
                            "half-thickness) is listed in frame_comparison and propagated into `validation.sensitivity`.",
    }

    # ---- reference ligand: contacts, segmentation, classifier validation
    lig_info = None
    if ligands:
        lig_e = ligands[0]
        lig_label = lig_e.label_asym_ids[0]
        lig_tab = S.residue_atom_table(st_orig, label_asym_id=lig_label)
        rec_all = S.residue_atom_table(st_orig if not restore else st, label_asym_id=label_asym)
        lab2up = {int(r["label_seq_id"]): (int(r["uniprot_pos"]) if r["uniprot_pos"] else None) for r in rows}
        rec_dom = {k: _domain_of(ctx, v) for k, v in lab2up.items()}
        pairs = S.min_distance_pairs(lig_tab["xyz"], lig_tab["res"], rec_all["xyz"], rec_all["res"], max_dist=cfg["regions"]["pair_store_max_A"])
        n_lig = len(lig_e.mon_ids)
        by_cut = {}
        segs_by_cut = {}
        for c in cfg["regions"]["contact_cutoff_sensitivity_A"]:
            cnt = R.per_residue_domain_counts(pairs, rec_dom, c)
            by_cut[c] = cnt
            segs_by_cut[str(c)] = R.segment_ligand(cnt, n_lig, cfg["regions"]["segment_max_gap"])
        dc = cfg["regions"]["contact_cutoff_A"]
        seg_default = segs_by_cut[str(dc)]
        lig_res = {}
        for ch in st_orig[0]:
            for res in ch:
                if res.subchain == lig_label and res.label_seq is not None:
                    lig_res[int(res.label_seq)] = {"label_seq_id": int(res.label_seq), "auth_seq_id": res.seqid.num, "name": res.name,
                                                   "aa": S.one_letter(res.name), "auth_asym_id": ch.name}

        def seg_of(i: int) -> str:
            if i in seg_default["activation_core"]:
                return "activation_core"
            if i in seg_default["activation_extended"]:
                return "activation_extended_only"
            if i in seg_default["anchor_core"]:
                return "anchor_core"
            return "linker"

        # contacts.tsv with residue-pair minimal distances (cutoff can change later)
        lines = ["\t".join(["ligand_label_seq_id", "ligand_auth_seq_id", "ligand_name", "ligand_segment_default_cutoff", "receptor_uniprot_pos", "receptor_aa",
                            "receptor_label_seq_id", "receptor_domain", "receptor_generic_number", "min_dist_A", "ligand_atom", "receptor_atom", "chemistry"])]
        auth_of = {int(r["label_seq_id"]): r["auth_seq_id"] for r in rows}
        res_atoms_lig = collections.defaultdict(list)
        for i, rid in enumerate(lig_tab["res"]):
            res_atoms_lig[int(rid)].append(i)
        res_atoms_rec = collections.defaultdict(list)
        for i, rid in enumerate(rec_all["res"]):
            res_atoms_rec[int(rid)].append(i)
        pair_rows = []
        for (li, ri), v in sorted(pairs.items(), key=lambda kv: (kv[0][0], kv[1]["min_dist"])):
            up = lab2up.get(ri)
            chem: set[str] = set()
            if v["min_dist"] <= dc:
                A = lig_tab["xyz"][res_atoms_lig[li]]
                B = rec_all["xyz"][res_atoms_rec[ri]]
                dm = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
                for a_i, b_i in zip(*np.where(dm <= dc)):
                    ia, ib = res_atoms_lig[li][a_i], res_atoms_rec[ri][b_i]
                    chem.update(R.contact_chemistry(str(lig_tab["resname"][ia]), str(lig_tab["name"][ia]), str(lig_tab["element"][ia]),
                                                    str(rec_all["resname"][ib]), str(rec_all["name"][ib]), str(rec_all["element"][ib]), float(dm[a_i, b_i])))
            rec = {"ligand_label_seq_id": li, "ligand_auth_seq_id": lig_res[li]["auth_seq_id"], "ligand_name": lig_res[li]["name"],
                   "ligand_segment": seg_of(li), "receptor_uniprot_pos": up, "receptor_aa": rows[ri - 1]["model_aa"], "receptor_label_seq_id": ri,
                   "receptor_domain": rec_dom.get(ri), "generic": ctx.gpcrdb[up]["generic_number"] if up else None, "min_dist_A": round(v["min_dist"], 3),
                   "ligand_atom": str(lig_tab["name"][v["atom_a"]]), "receptor_atom": str(rec_all["name"][v["atom_b"]]), "chemistry": sorted(chem)}
            pair_rows.append(rec)
            lines.append("\t".join("" if x is None else (";".join(x) if isinstance(x, list) else str(x)) for x in rec.values()))
        atomic_write_text(mdir / "contacts.tsv", "\n".join(lines) + "\n")
        lig_info = {
            "entity_id": lig_e.entity_id, "label_asym_id": lig_label, "auth_asym_id": lig_e.auth_asym_ids[0], "description": lig_e.description,
            "identification_method": ligand_method, "identification_evidence": cls[lig_e.entity_id],
            "seqres_one_letter": lig_e.sequence, "monomers": lig_e.mon_ids, "length": n_lig, "residues": [lig_res[i] for i in sorted(lig_res)],
            "contacts_atom_pairs_4p5A": contacts.get(lig_e.entity_id), "segmentation_default_cutoff_A": dc,
            "segmentation": seg_default, "segmentation_by_cutoff": segs_by_cut,
            "per_residue_contact_counts_by_cutoff": {str(c): {str(i): by_cut[c][i] for i in sorted(by_cut[c])} for c in by_cut},
            "numbering_note": "label_seq_id is the 1-based position in the ligand SEQRES; auth_seq_id is the depositors' (natural hormone) numbering",
            "files": {"contacts_tsv": str(mdir / "contacts.tsv"), "reference_complex": str(mdir / "reference_only" / "reference_complex.cif") if rc else None}}
        # classifier validation on the native ligand
        lig_labs = clf.classify(lig_tab["xyz"])
        resarr = lig_tab["res"]

        def class_counts(idx_set):
            sel = np.isin(resarr, list(idx_set))
            return {c: int(sum(1 for x in lig_labs[sel] if x == c)) for c in M.CLASSES}

        validation = {"native_ligand_activation_core_atoms": class_counts(seg_default["activation_core"]),
                      "native_ligand_activation_extended_atoms": class_counts(seg_default["activation_extended"]),
                      "native_ligand_anchor_core_atoms": class_counts(seg_default["anchor_core"])}
        core = validation["native_ligand_activation_core_atoms"]
        n_core = sum(core.values())
        validation["activation_core_fraction_in_allowed_classes"] = round((core["aqueous_orthosteric_cavity"] + core["extracellular"]) / max(1, n_core), 4)
        validation["activation_core_fraction_aqueous_cavity"] = round(core["aqueous_orthosteric_cavity"] / max(1, n_core), 4)
        tm_res_labels = [int(r["label_seq_id"]) for r in rows if r["uniprot_pos"] and any(s <= int(r["uniprot_pos"]) <= e for s, e in ctx.tm_ranges_uniprot) and r["has_coords"] == "true"]
        tm_xyz = rec_tab["xyz"][np.isin(rec_tab["res"], tm_res_labels)]
        probe = M.exterior_probe_point(clf, tm_xyz, 5.0)
        validation["constructed_exterior_probe"] = {"definition": "TM atom farthest from the bundle centre in the mid-plane slab, displaced 5 A radially outward (constructed geometry, not data)",
                                                    "class": str(clf.classify(probe[None, :])[0]), "w_A": round(float(frames[primary_name].w(probe[None, :])[0]), 2)}
        sens = {}
        for fname, fr in frames.items():
            for mg in cfg["membrane"]["sensitivity"]["bundle_margin_A"]:
                p2 = dict(clf_params)
                p2["bundle_margin_A"] = mg
                c2 = M.MembraneClassifier(rec_tab["xyz"], helices, fr, p2)
                lab2 = c2.classify(lig_tab["xyz"])
                sel = np.isin(resarr, seg_default["activation_core"])
                cc = {c: int(sum(1 for x in lab2[sel] if x == c)) for c in M.CLASSES}
                pr = c2.classify(M.exterior_probe_point(c2, tm_xyz, 5.0)[None, :])[0]
                sens[f"{fname}|bundle_margin={mg}"] = {"activation_core_atoms": cc, "constructed_exterior_probe_class": str(pr),
                                                         "fraction_allowed": round((cc["aqueous_orthosteric_cavity"] + cc["extracellular"]) / max(1, sum(cc.values())), 4)}
        validation["sensitivity"] = sens
        membrane_json["validation"] = validation
    atomic_write_json(mdir / "membrane.json", membrane_json)

    construct["_stage1_done"] = True
    result = {"model_id": model_id, "spec": dict(spec), "label_asym": label_asym, "auth_asym": rmap.auth_asym_id, "receptor_entity": receptor.entity_id,
              "n_kept": len(kept), "ligand": lig_info, "files": {"receptor_only": ro, "full_context": fc, "reference_complex": rc},
              "verification": {"receptor_only": v_ro, "full_context": v_fc}, "restoration": restoration_log,
              "classification": {k: v["class"] for k, v in cls.items()}, "primary_membrane": primary_name,
              "state_support_verified": verify_state_quotes(spec), "original_file": orig_info, "construct_summary": {
                  k: construct[k] for k in ("n_substitutions_vs_canonical", "n_documented_engineered", "n_natural_variant", "resolved_uniprot_ranges",
                                            "unresolved_uniprot_ranges_within_construct", "resolution_A", "experimental_method")}}
    atomic_write_json(mdir / "stage1.json", result)
    return result


# ----------------------------------------------------------------------------------------------------- stage 2 (cross-model)


def _load_model_ca(mdir: Path, ctx: Context) -> tuple[dict[int, np.ndarray], list[dict], str]:
    rows = S.read_residue_map(mdir / "residue_map.tsv")
    label = rows[0]["label_asym_id"]
    st = S.load_structure(mdir / "receptor_only.cif")
    return _ca_by_uniprot(st, rows, label), rows, label


def stage2_cross_model(ctx: Context, model_ids: Sequence[str], out_root: Path) -> dict:
    """Consensus TMD-core alignment set (state-agnostic) + ensemble contact persistence + TM6 activation evidence."""
    cfg = ctx.cfg["regions"]
    base_models = [m for m in model_ids if not m.endswith("_wt_restored")]
    ca_by_model = {m: _load_model_ca(out_root / m, ctx)[0] for m in base_models}
    tm_pos = [p for p, d in ctx.gpcrdb.items() if d["domain"].startswith("TM")]
    ref = cfg["tmd_core"]["reference_model"]
    if ref not in ca_by_model:
        ref = base_models[0]
    core = R.consensus_tmd_core(ca_by_model, tm_pos, ref, cfg["tmd_core"]["max_dev_A"], cfg["tmd_core"]["min_residues"])
    by_dom: dict[str, int] = collections.Counter(ctx.gpcrdb[p]["domain"] for p in core["positions"])
    core["n_by_helix"] = dict(by_dom)
    core["generic_numbers"] = {str(p): ctx.gpcrdb[p]["generic_number"] for p in core["positions"]}
    core["definition"] = ("Residues of the GPCRdb TM1-TM7 segments whose C-alpha is resolved in EVERY prepared model (active, inactive and unknown) and deviates "
                          f"<= {cfg['tmd_core']['max_dev_A']} A from the reference model after iterative superposition (pruning loop). State-agnostic by construction; "
                          "use the same set for every alignment. [screening convention: max_dev_A]")
    # TM6 intracellular-end displacement relative to the reference after core superposition (supports state labels with a coordinate measurement)
    pos6 = [p for p, d in ctx.gpcrdb.items() if d["generic_number"] and d["generic_number"].startswith(("6.40x", "6.35x", "6.45x"))]
    P_ref = np.array([ca_by_model[ref][p] for p in core["positions"]])
    tm6: dict[str, Any] = {}
    for m in base_models:
        Q = np.array([ca_by_model[m][p] for p in core["positions"]])
        Rm, t, rm = S.kabsch(Q, P_ref)
        d = {}
        for p in pos6:
            if p in ca_by_model[m] and p in ca_by_model[ref]:
                d[ctx.gpcrdb[p]["generic_number"]] = round(float(np.linalg.norm(Rm @ ca_by_model[m][p] + t - ca_by_model[ref][p])), 2)
        tm6[m] = {"core_rmsd_A": round(rm, 3), "tm6_ca_displacement_vs_reference_A": d}
    core["tm6_intracellular_displacement"] = {"reference": ref, "positions_used": {str(p): ctx.gpcrdb[p]["generic_number"] for p in pos6}, "per_model": tm6,
                                              "interpretation": "outward TM6 movement at the intracellular end is the hallmark of the G-protein-engaged (active) conformation; "
                                                                "this is a coordinate measurement supporting, not replacing, the literature/deposition state labels"}
    atomic_write_json(out_root / "tmd_core_alignment.json", core)

    # ensemble contact persistence across models that have a reference peptide
    ens: dict[str, Any] = {"models_with_reference_ligand": [], "segments": {}}
    sets: dict[str, dict[int, dict[str, Any]]] = {k: {} for k in ("activation_core", "activation_extended", "anchor_core")}
    for m in base_models:
        s1 = read_json(out_root / m / "stage1.json")
        if not s1.get("ligand"):
            continue
        ens["models_with_reference_ligand"].append({"model_id": m, "state": ctx.cfg["models"][m]["state"], "ligand": s1["ligand"]["description"]})
        pairs = _read_contacts(out_root / m / "contacts.tsv")
        seg = s1["ligand"]["segmentation"]
        dc = ctx.cfg["regions"]["contact_cutoff_A"]
        for k in sets:
            lig_idx = set(seg[k])
            for pr in pairs:
                if pr["ligand_label_seq_id"] in lig_idx and pr["receptor_uniprot_pos"] is not None and pr["min_dist_A"] <= dc:
                    e = sets[k].setdefault(pr["receptor_uniprot_pos"], {"models": {}, })
                    cur = e["models"].get(m)
                    if cur is None or pr["min_dist_A"] < cur:
                        e["models"][m] = pr["min_dist_A"]
    n_models = len(ens["models_with_reference_ligand"])
    need = int(np.ceil(0.75 * n_models)) if n_models else 0
    for k, d in sets.items():
        items = []
        for pos in sorted(d):
            ms = d[pos]["models"]
            items.append({"uniprot_pos": pos, "aa": ctx.uniprot_seq[pos - 1], "generic_number": ctx.gpcrdb[pos]["generic_number"], "domain": ctx.gpcrdb[pos]["domain"],
                          "n_models_in_contact": len(ms), "min_dist_by_model_A": ms})
        ens["segments"][k] = {"n_residues_any_model": len(items), "persistent_residues_>=75pct_of_models": [i["uniprot_pos"] for i in items if i["n_models_in_contact"] >= need] if need else [],
                              "min_models_for_persistence": need, "residues": items}
    ens["note"] = ("Persistence counts models (peptide agonists differ in sequence) in which a receptor residue lies within the contact cutoff of the model's own "
                   "activation/anchor segment; it indicates conserved receptor-side hotspots, not obligatory contacts for a new design.")
    atomic_write_json(out_root / "ensemble_contacts.json", ens)
    return {"core": core, "ensemble": ens}


def _read_contacts(path: Path) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            parts += [""] * (len(header) - len(parts))
            d = dict(zip(header, parts))
            out.append({"ligand_label_seq_id": int(d["ligand_label_seq_id"]), "ligand_auth_seq_id": d["ligand_auth_seq_id"], "ligand_name": d["ligand_name"],
                        "ligand_segment": d["ligand_segment_default_cutoff"],
                        "receptor_uniprot_pos": int(d["receptor_uniprot_pos"]) if d["receptor_uniprot_pos"] else None, "receptor_aa": d["receptor_aa"],
                        "receptor_label_seq_id": int(d["receptor_label_seq_id"]), "receptor_domain": d["receptor_domain"], "generic": d["receptor_generic_number"] or None,
                        "min_dist_A": float(d["min_dist_A"]), "ligand_atom": d["ligand_atom"], "receptor_atom": d["receptor_atom"],
                        "chemistry": [x for x in d["chemistry"].split(";") if x]})
    return out


# ----------------------------------------------------------------------------------------------------- stage 3 (regions + crop)


def _resolved_ranges_by_domain(ctx: Context, rows: Sequence[Mapping[str, str]]) -> dict[str, dict]:
    have = {int(r["uniprot_pos"]) for r in rows if r["uniprot_pos"] and r["has_coords"] == "true"}
    in_construct = {int(r["uniprot_pos"]) for r in rows if r["uniprot_pos"]}
    out = {}
    for dom, rngs in ctx.domain_ranges.items():
        pos = [p for a, b in rngs for p in range(a, b + 1)]
        res = [p for p in pos if p in have]
        out[dom] = {"uniprot_ranges": rngs, "n_total": len(pos), "n_in_construct": sum(1 for p in pos if p in in_construct), "n_resolved": len(res),
                    "resolved_ranges": [list(x) for x in S._ranges(res)]}
    return out


_CITE_CACHE: dict[tuple[int, str], dict] = {}


def _residue_mentioned(text: str, aa: str, pos: int) -> bool:
    """True if the saved full text names the residue (one- or three-letter code + position), e.g. 'R190A', 'R190', 'Arg190'."""
    three = S._ONE_TO_THREE[aa].capitalize()
    return re.search(rf"(?<![A-Za-z0-9]){aa}\s?{pos}(?![0-9])|(?<![A-Za-z]){three}\s?{pos}(?![0-9])", text) is not None


def citation_check(ctx: Context, pos: int) -> dict:
    """Verify, per cited PMID of the measured-function records at `pos`: (i) the PMID resolves to a record saved from Europe PMC (title/DOI),
    (ii) whether an open-access full text is saved here, and (iii) whether that full text names the residue. Level:
      fulltext_mention_confirmed            >= 1 saved full text names the residue (the effect itself is not re-extracted by code)
      citation_resolved_database_record_only  PMID/DOI resolve, but no saved full text names the residue (effect rests on the curated database record)
      unresolved_citation                   no PMID resolves -> the residue is NOT tagged measured_function"""
    key = (pos, ctx.uniprot_seq[pos - 1])
    if key in _CITE_CACHE:
        return _CITE_CACHE[key]
    m = ctx.measured.get(pos)
    cites = []
    for pmid in (m["pmids"] if m else []):
        meta = ctx.pmid_meta.get(str(pmid))
        pmcid = meta.get("pmcid") if meta else None
        texts = literature_text(pmcid) if pmcid else {}
        mention = None if not texts else any(_residue_mentioned(t, ctx.uniprot_seq[pos - 1], pos) for t in texts.values())
        cites.append({"pmid": str(pmid), "doi": meta.get("doi") if meta else None, "europepmc_record": bool(meta), "pmcid": pmcid,
                      "fulltext_saved": bool(texts), "residue_mentioned_in_saved_fulltext": mention})
    if any(c["residue_mentioned_in_saved_fulltext"] for c in cites):
        level = "fulltext_mention_confirmed"
    elif any(c["europepmc_record"] for c in cites):
        level = "citation_resolved_database_record_only"
    else:
        level = "unresolved_citation"
    out = {"level": level, "citations": cites}
    _CITE_CACHE[key] = out
    return out


def _evidence_for(ctx: Context, pos: int, observed: bool) -> dict:
    m = ctx.measured.get(pos)
    tags = []
    cc = None
    if m and m["summary_effect_class"] in R.IMPACTFUL:
        cc = citation_check(ctx, pos)
        if cc["level"] != "unresolved_citation":   # downgrade rule: an effect without a resolvable citation is not 'measured_function'
            tags.append("measured_function")
    if observed:
        tags.append("observed_contact")
    if not tags:
        tags.append("geometric_hypothesis")
    rec: dict[str, Any] = {"evidence": tags[0], "evidence_all": tags}
    st = [{"id": x["id"], "kind": x["kind"], "pmid": x["pmid"], "doi": x["doi"], "claim": x["claim"]} for x in ctx.statements
          if pos in (x.get("residues") or []) and x["quote_verified_in_saved_text"]]
    if st:
        rec["literature_statements"] = st
        if cc is not None and any(x["kind"] == "measured_effect" for x in st):
            cc = {**cc, "level": "fulltext_statement_confirmed",
                  "note": "a verbatim effect statement for this residue was found in saved open-access full text (see literature_statements)"}
    if m:
        rec["functional_measurements"] = {"n_records": m["n_records"], "summary_effect_class": m["summary_effect_class"], "summary_basis": m["summary_basis"],
                                          "pmids": m["pmids"], "worst_agonist_cAMP": m["worst_agonist_cAMP"], "worst_binding": m["worst_binding"]}
        if cc is not None:
            rec["functional_measurements"]["citation_verification"] = cc
        if m["summary_effect_class"] not in R.IMPACTFUL:
            rec["functional_measurements"]["note"] = "measured with no or minor effect (or not interpretable): NOT tagged measured_function"
        elif cc is not None and cc["level"] == "unresolved_citation":
            rec["functional_measurements"]["note"] = "effect recorded but no cited PMID resolves to a retrievable record: downgraded, NOT tagged measured_function"
    return rec


def compute_crop(ctx: Context, mdir: Path, rows: Sequence[Mapping[str, str]], frame: M.MembraneFrame, st_ro: gemmi.Structure, label_asym: str,
                 contact_residues: Mapping[str, set[int]] | None, ligand_dist_alt: Sequence[float], rec_tab: Mapping[str, Any],
                 lig_xyz: np.ndarray | None) -> dict:
    cc = ctx.cfg["inputs"]["crop"]
    lab2row = {int(r["label_seq_id"]): r for r in rows}
    # Calpha w per resolved residue
    ca_w: dict[int, float] = {}
    for ch in st_ro[0]:
        for res in ch:
            if res.subchain == label_asym and res.label_seq is not None:
                a = res.find_atom("CA", "*")
                if a is not None and a.occ > 0:
                    ca_w[int(res.label_seq)] = float(frame.w(np.array([[a.pos.x, a.pos.y, a.pos.z]]))[0])
    resolved = sorted(ca_w)

    def midplane_crop(below: float) -> set[int]:
        keep = set()
        for lid in resolved:
            r = lab2row[lid]
            d = ctx.gpcrdb[int(r["uniprot_pos"])]["domain"]
            if d == "ECD" or d.startswith("ECL"):
                keep.add(lid)
            elif ca_w[lid] >= -below:
                keep.add(lid)
        return keep

    def finish(keep: set[int]) -> list[int]:
        kept = set(keep)
        have = set(resolved)
        gap = int(cc["bridge_gap_max"])
        sk = sorted(kept)
        for a, b in zip(sk, sk[1:]):
            if 1 < b - a <= gap + 1 and all((x in have) for x in range(a + 1, b)):
                kept.update(range(a + 1, b))
        # drop short fragments (runs of consecutive label ids)
        out = []
        run: list[int] = []
        for x in sorted(kept):
            if run and x == run[-1] + 1:
                run.append(x)
            else:
                if len(run) >= int(cc["min_fragment_residues"]):
                    out.extend(run)
                run = [x]
        if len(run) >= int(cc["min_fragment_residues"]):
            out.extend(run)
        return out

    chosen = finish(midplane_crop(float(cc["below_midplane_A"])))
    alts: dict[str, int] = {}
    for b in cc["alternatives_for_report"]["below_midplane_A"]:
        alts[f"extracellular_half_below_midplane_{b}A"] = len(finish(midplane_crop(float(b))))
    if lig_xyz is not None and len(lig_xyz):
        from scipy.spatial import cKDTree

        tl = cKDTree(lig_xyz)
        near_by_res: dict[int, float] = {}
        d, _ = tl.query(rec_tab["xyz"])
        for rid, dist in zip(rec_tab["res"], d):
            near_by_res[int(rid)] = min(near_by_res.get(int(rid), 99.0), float(dist))
        for rr in ligand_dist_alt:
            alts[f"within_{rr}A_of_any_native_ligand_atom (native-pose dependent; NOT used)"] = len(finish({k for k, v in near_by_res.items() if v <= rr}))
    alts["full_receptor_only_resolved_residues"] = len(resolved)
    retention = {}
    if contact_residues:
        cs = set(chosen)
        for k, s in contact_residues.items():
            retention[k] = {"n_contact_residues": len(s), "n_retained_in_crop": len(s & cs), "fraction_retained": round(len(s & cs) / max(1, len(s)), 4)}
    return {"label_seq_ids": chosen, "n_tokens": len(chosen), "alternatives_n_tokens": alts, "retention_of_native_contact_residues": retention,
            "ca_w_range_of_kept_A": [round(min(ca_w[i] for i in chosen), 1), round(max(ca_w[i] for i in chosen), 1)] if chosen else None}


def stage3_model(ctx: Context, model_id: str, out_root: Path, stage2: Mapping[str, Any]) -> dict:
    cfg = ctx.cfg
    rc = cfg["regions"]
    mdir = out_root / model_id
    s1 = read_json(mdir / "stage1.json")
    rows = S.read_residue_map(mdir / "residue_map.tsv")
    rm = S.ResidueMap(rows)
    label_asym = s1["label_asym"]
    st_ro = S.load_structure(mdir / "receptor_only.cif")
    rec_tab = S.residue_atom_table(st_ro, label_asym_id=label_asym)
    lab2up = {int(r["label_seq_id"]): (int(r["uniprot_pos"]) if r["uniprot_pos"] else None) for r in rows}
    mem = read_json(mdir / "membrane.json")
    frame = M.MembraneFrame.from_json(mem["primary"])
    ca = _ca_by_uniprot(st_ro, rows, label_asym)
    helices = [np.array([ca[p] for p in range(s, e + 1) if p in ca]) for s, e in ctx.tm_ranges_uniprot]
    clf = M.MembraneClassifier(rec_tab["xyz"], helices, frame, cfg["membrane"]["classifier"])
    dc = rc["contact_cutoff_A"]

    # ---- domains
    domains = _resolved_ranges_by_domain(ctx, rows)
    topo = R.uniprot_topology_ranges(ctx.uniprot)
    # ---- contact sets from the native peptide (if any)
    contact_sets: dict[str, Any] = {}
    contact_res_for_crop: dict[str, set[int]] = {}
    ligand_block = None
    transferred = None
    if s1.get("ligand"):
        lig = s1["ligand"]
        pairs = _read_contacts(mdir / "contacts.tsv")
        seg = lig["segmentation"]
        for seg_name in ("activation_core", "activation_extended", "linker", "anchor_core"):
            idx = set(seg[seg_name])
            best: dict[int, dict] = {}
            for pr in pairs:
                if pr["ligand_label_seq_id"] in idx and pr["receptor_uniprot_pos"] is not None and pr["min_dist_A"] <= dc:
                    cur = best.get(pr["receptor_uniprot_pos"])
                    if cur is None or pr["min_dist_A"] < cur["min_dist_A"]:
                        best[pr["receptor_uniprot_pos"]] = pr
            members = []
            for pos in sorted(best):
                pr = best[pos]
                ev = _evidence_for(ctx, pos, True)
                members.append({"uniprot_pos": pos, "aa": ctx.uniprot_seq[pos - 1], "label_seq_id": pr["receptor_label_seq_id"],
                                "auth_seq_id": rows[pr["receptor_label_seq_id"] - 1]["auth_seq_id"], "domain": ctx.gpcrdb[pos]["domain"],
                                "generic_number": ctx.gpcrdb[pos]["generic_number"], "min_dist_A": pr["min_dist_A"],
                                "nearest_ligand_residue": f"{pr['ligand_name']}{pr['ligand_auth_seq_id']} (label {pr['ligand_label_seq_id']})",
                                "nearest_atoms": f"{pr['ligand_atom']}-{pr['receptor_atom']}", "chemistry": pr["chemistry"], **ev})
            contact_sets[seg_name] = {"ligand_label_seq_ids": sorted(idx), "cutoff_A": dc, "n_receptor_residues": len(members), "receptor_residues": members,
                                      "by_domain": dict(collections.Counter(m["domain"] for m in members)),
                                      "by_evidence": dict(collections.Counter(m["evidence"] for m in members))}
            contact_res_for_crop[seg_name] = {m["label_seq_id"] for m in members}
        # sensitivity of the receptor sets to the cutoff (residue counts)
        sens = {}
        for c in rc["contact_cutoff_sensitivity_A"]:
            row = {}
            for seg_name in ("activation_core", "activation_extended", "anchor_core"):
                sid = set(lig["segmentation_by_cutoff"][str(c)][seg_name])
                row[seg_name] = len({pr["receptor_uniprot_pos"] for pr in pairs if pr["ligand_label_seq_id"] in sid and pr["receptor_uniprot_pos"] is not None and pr["min_dist_A"] <= c})
            sens[str(c)] = row
        contact_sets["sensitivity_n_receptor_residues_by_cutoff"] = sens
        ligand_block = {k: lig[k] for k in ("entity_id", "label_asym_id", "auth_asym_id", "description", "identification_method", "seqres_one_letter", "length",
                                            "segmentation_default_cutoff_A", "segmentation", "segmentation_by_cutoff", "residues", "numbering_note")}
        ligand_block["files"] = lig["files"]
    else:
        base = cfg["regions"]["tmd_core"]["reference_model"]
        transferred = {"from_model": base, "note": "no native peptide in this structure; receptor residue sets of the primary active model are transferred BY UNIPROT POSITION and are NOT observed contacts here"}
        ref_reg = out_root / base / "regions.json"
        if ref_reg.exists():
            rr = read_json(ref_reg)
            have = {int(r["uniprot_pos"]) for r in rows if r["uniprot_pos"] and r["has_coords"] == "true"}
            for k in ("activation_core", "activation_extended", "anchor_core"):
                src = rr["contact_sets"].get(k, {}).get("receptor_residues", [])
                contact_sets[k] = {"transferred_from": base, "receptor_residues": [{"uniprot_pos": m["uniprot_pos"], "aa": m["aa"], "domain": m["domain"],
                                                                                    "generic_number": m["generic_number"], "resolved_in_this_model": m["uniprot_pos"] in have,
                                                                                    "evidence": m["evidence"] if m["evidence"] == "measured_function" else "geometric_hypothesis",
                                                                                    "evidence_note": "contact observed only in the source model"} for m in src]}

    # ---- pocket and forbidden surfaces from the classifier lattice
    pts = clf.lattice_points(accessible_only=True)
    labs = clf.classify(pts)
    from scipy.spatial import cKDTree

    tree_atoms = cKDTree(rec_tab["xyz"])

    def lining(mask: np.ndarray, dist: float, min_pts: int) -> tuple[dict[int, int], np.ndarray]:
        sel = pts[mask]
        if len(sel) == 0:
            return {}, sel
        tp = cKDTree(sel)
        counts: dict[int, set[int]] = collections.defaultdict(set)
        nbrs = tp.query_ball_point(rec_tab["xyz"], dist)
        for ai, nb in enumerate(nbrs):
            if nb:
                counts[int(rec_tab["res"][ai])].update(nb)
        return {k: len(v) for k, v in counts.items() if len(v) >= min_pts}, sel

    cav_mask = labs == "aqueous_orthosteric_cavity"
    pocket_counts, cav_pts = lining(cav_mask, rc["pocket"]["lining_distance_A"], rc["pocket"]["min_cavity_points"])
    ext_counts, ext_pts = lining(labs == "membrane_facing_exterior", rc["forbidden"]["exterior_lining_distance_A"], rc["forbidden"]["min_exterior_points"])
    cyt_counts, _ = lining(labs == "cytoplasmic", rc["forbidden"]["exterior_lining_distance_A"], rc["forbidden"]["min_exterior_points"])

    def res_records(counts: Mapping[int, int], observed_set: set[int] | None = None) -> list[dict]:
        out = []
        for lid in sorted(counts):
            pos = lab2up.get(lid)
            if pos is None:
                continue
            obs = bool(observed_set and lid in observed_set)
            ev = _evidence_for(ctx, pos, obs)
            out.append({"uniprot_pos": pos, "aa": ctx.uniprot_seq[pos - 1], "label_seq_id": lid, "domain": ctx.gpcrdb[pos]["domain"],
                        "generic_number": ctx.gpcrdb[pos]["generic_number"], "n_lattice_points_within_lining_distance": int(counts[lid]), **ev})
        return out

    obs_activation = contact_res_for_crop.get("activation_extended", set())
    pocket_list = res_records(pocket_counts, obs_activation)
    ext_list = [r for r in res_records(ext_counts) if r["domain"].startswith("TM")]
    cyt_list = res_records(cyt_counts)
    depth = None
    if len(cav_pts):
        w = frame.w(cav_pts)
        depth = {"w_min_A": round(float(w.min()), 1), "w_max_A": round(float(w.max()), 1),
                 "volume_A3_descriptive": round(len(cav_pts) * float(cfg["membrane"]["classifier"]["grid_spacing_A"]) ** 3, 0)}

    # ---- TMD core alignment set (consensus) restricted to residues resolved here
    core = stage2["core"]
    have_ca = set(ca)
    core_here = [p for p in core["positions"] if p in have_ca]

    # ---- crop
    lig_xyz = None
    if s1.get("ligand"):
        st_ref = S.load_structure(mdir / "reference_only" / "reference_complex.cif")
        lt = S.residue_atom_table(st_ref, label_asym_id=s1["ligand"]["label_asym_id"])
        lig_xyz = lt["xyz"]
    crop = compute_crop(ctx, mdir, rows, frame, st_ro, label_asym, contact_res_for_crop if contact_res_for_crop else None,
                        cfg["inputs"]["crop"]["alternatives_for_report"]["ligand_distance_A"], rec_tab, lig_xyz)
    keep_ids = set(crop["label_seq_ids"])
    keep_fn = lambda ch, res: res.subchain == label_asym and res.label_seq is not None and int(res.label_seq) in keep_ids  # noqa: E731
    st_full = S.load_structure(mdir / "receptor_only.cif")
    ent_id = None
    for e in st_full.entities:
        if label_asym in e.subchains:
            ent_id = e.name
    src_block = gemmi.cif.read(str(mdir / "receptor_only.cif")).sole_block()
    cinfo = S.write_filtered_cif(st_full, mdir / "design_crop.cif", keep=keep_fn, keep_entity_ids={ent_id}, seqres_nums={ent_id: sorted(keep_ids)},
                                 title=f"{model_id} design crop (extracellular half + ECD + ECLs; ligand-independent; generation input)",
                                 seq_by_num=S.entity_poly_seq_by_num(src_block))
    v_crop = verify_written_input(mdir / "design_crop.cif", st_full, label_asym, keep_ids, set())
    if not v_crop["ok"]:
        raise RuntimeError(f"{model_id}: design crop failed verification: {v_crop}")
    uni_of = {lid: lab2up[lid] for lid in keep_ids}
    dom_count = collections.Counter(ctx.gpcrdb[uni_of[l]]["domain"] for l in keep_ids)
    ranges = [list(x) for x in S._ranges(sorted(keep_ids))]
    crop_json = {
        "model_id": model_id, "schema": "crop/v1", "file": str(mdir / "design_crop.cif"), "sha256": sha256_file(mdir / "design_crop.cif"),
        "source_file": str(mdir / "receptor_only.cif"), "reproducible_from": "configs/structures.yaml:inputs.crop (+ membrane.json primary frame)",
        "parameters": cfg["inputs"]["crop"], "membrane_source": mem["primary_source"],
        "rule": ("keep every resolved residue that is (a) in the ECD or in ECL1-3, or (b) a TM/ICL/H8 residue whose C-alpha lies at or above "
                 f"(membrane mid-plane - {cfg['inputs']['crop']['below_midplane_A']} A); bridge gaps <= {cfg['inputs']['crop']['bridge_gap_max']} resolved residues; drop fragments < "
                 f"{cfg['inputs']['crop']['min_fragment_residues']} residues. The rule uses the membrane frame only; the native ligand does not enter the selection (its pose is "
                 "used only afterwards to check that the crop retains every observed native contact residue)."),
        "n_tokens_residues": crop["n_tokens"], "n_tokens_full_receptor_only": crop["alternatives_n_tokens"]["full_receptor_only_resolved_residues"],
        "token_note": "BoltzGen tokens = residues of the standard-amino-acid target (no glycans/ligands in this file)",
        "alternatives_n_tokens": crop["alternatives_n_tokens"], "n_fragments": len(ranges), "label_seq_id_ranges": ranges,
        "label_seq_ids": sorted(keep_ids), "uniprot_positions": sorted(uni_of.values()), "domain_counts": dict(dom_count),
        "ca_w_range_of_kept_A": crop["ca_w_range_of_kept_A"], "retention_of_native_contact_residues": crop["retention_of_native_contact_residues"],
        "boltzgen_notes": {"chain_id_in_file": label_asym, "residue_index_is": "label_seq_id (original SEQRES position, 1-based)",
                           "unresolved_residues": "not listed in _entity_poly_seq, so BoltzGen creates no unresolved tokens; gaps appear as residue-index jumps (verified with BoltzGen's own parser)"},
        "justification": ("The crop keeps the whole ECD (anchoring region) and the extracellular half of the TM bundle with the ECLs (activation pocket, its rim and "
                          "the membrane-facing outer surface of the upper helices) in their original relative geometry, and removes the intracellular half "
                          "of the bundle, ICLs and C-tail that are irrelevant to the extracellular design problem. Every residue touched by the native peptide at the "
                          "configured cutoff is retained (see retention). Full receptor context is still required for evaluation (full_context.cif)."),
        "verification": v_crop,
    }
    atomic_write_json(mdir / "crop.json", crop_json)

    regions = {
        "model_id": model_id, "schema": "regions/v1", "state": ctx.cfg["models"][model_id.replace("_wt_restored", "")]["state"],
        "numbering": "UniProt P43220-1 canonical positions; structure ids only through residue_map.tsv",
        "definitions": {
            "domains": "GPCRdb class-B protein segments (structure-aware); UniProt topology listed separately as a cross-check",
            "evidence_tags": {"measured_function": "literature-curated mutagenesis/function record(s) with PMID show >= moderate effect (GPCRdb mutation records + UniProt mutagenesis; conventions in configs/structures.yaml)",
                              "observed_contact": f"heavy-atom contact <= {dc} A (configurable; minimal distances stored in contacts.tsv) with the native peptide agonist in this structure",
                              "geometric_hypothesis": "geometry only (cavity lining, loops, membrane-facing surface); no functional or contact observation"},
            "caution": "Not every native contact is obligatory for a new design; sets describe where known agonists touch, not what a new molecule must reproduce."},
        "domains": domains, "uniprot_topology_crosscheck": topo,
        "reference_ligand": ligand_block, "transferred_sets": transferred,
        "contact_sets": contact_sets,
        "tmd_core_alignment_residues": {"uniprot_positions": core_here, "n": len(core_here), "n_consensus_all_models": core["n_selected"], "definition": core["definition"],
                                        "source_file": str(out_root / "tmd_core_alignment.json")},
        "pocket_residues": {"definition": f"receptor residues with >= {rc['pocket']['min_cavity_points']} solvent-accessible lattice points classified 'aqueous_orthosteric_cavity' within "
                                          f"{rc['pocket']['lining_distance_A']} A of a heavy atom (membrane.json classifier); a geometric hypothesis independent of the native ligand",
                            "n": len(pocket_list), "cavity_depth": depth, "residues": pocket_list,
                            "by_domain": dict(collections.Counter(r["domain"] for r in pocket_list))},
        "forbidden_surfaces": {
            "membrane_facing_exterior_tm_residues": {"definition": "TM residues lining accessible lattice points classified 'membrane_facing_exterior' (in the slab, outside the bundle footprint)",
                                                     "n": len(ext_list), "residues": ext_list},
            "cytoplasmic_side_residues": {"definition": "residues lining accessible points reachable only from the cytoplasmic side inside the bundle/below the slab", "n": len(cyt_list),
                                          "residues": cyt_list},
            "intracellular_domains": {d: domains[d]["uniprot_ranges"] for d in ("ICL1", "ICL2", "ICL3", "H8", "C-tail") if d in domains},
            "note": "A binder atom classified in these regions by membrane.MembraneClassifier is a geometry flag (membrane penetration / wrong side), not by itself a proof of non-binding."},
        "class_b_numbering": {"source": "GPCRdb generic residue numbers (class B1 scheme; retrieved with the residue table)", "note": "verified against the numbering used in the 6X18 paper text for Y152 1.47, R190 2.60, K197 2.67, Q234 3.37, Y241 3.44, R310 5.40, R380 7.35, E387 7.42, L388 7.43"},
        "glycosylation": read_json(mdir / "glycans.json")["sites"],
        "crop": {"file": str(mdir / "design_crop.cif"), "summary": str(mdir / "crop.json"), "n_tokens": crop["n_tokens"]},
    }
    atomic_write_json(mdir / "regions.json", regions)
    return {"model_id": model_id, "crop": {k: crop_json[k] for k in ("n_tokens_residues", "n_tokens_full_receptor_only", "domain_counts", "n_fragments", "retention_of_native_contact_residues")},
            "pocket_n": len(pocket_list), "exterior_n": len(ext_list), "cytoplasmic_n": len(cyt_list), "cavity_depth": depth,
            "contact_set_sizes": {k: v.get("n_receptor_residues") for k, v in contact_sets.items() if isinstance(v, dict) and "n_receptor_residues" in v}}


# ----------------------------------------------------------------------------------------------------- registry + reports


def _rcsb_crosscheck(pdb: str, receptor_entity_len: int, label_asym: str, rmap_summary: Mapping[str, Any]) -> dict:
    """Independent cross-checks of the residue mapping: RCSB entity alignment and PDBe SIFTS (both fetched, not computed here)."""
    out: dict[str, Any] = {}
    mdir = paths.STRUCT_REF / "rcsb_metadata" / pdb
    try:
        entry = read_json(mdir / "entry.json")
        out["rcsb_title"] = entry["struct"]["title"]
        out["rcsb_resolution_A"] = (entry["rcsb_entry_info"].get("resolution_combined") or [None])[0]
        out["rcsb_experimental_method"] = entry["rcsb_entry_info"].get("experimental_method")
        out["rcsb_release_date"] = entry["rcsb_accession_info"].get("initial_release_date", "")[:10]
        cit = entry.get("rcsb_primary_citation", {})
        out["rcsb_primary_citation"] = {"pmid": cit.get("pdbx_database_id_PubMed"), "doi": cit.get("pdbx_database_id_DOI"), "title": cit.get("title"), "journal": cit.get("rcsb_journal_abbrev"), "year": cit.get("year")}
        for f in sorted(x for x in mdir.glob("polymer_entity_*.json") if re.fullmatch(r"polymer_entity_\d+\.json", x.name)):
            e = read_json(f)
            if label_asym in e["rcsb_polymer_entity_container_identifiers"].get("asym_ids", []):
                al = [a for a in e.get("rcsb_polymer_entity_align", []) if a["reference_database_accession"] == "P43220"]
                out["rcsb_entity"] = {"description": e["rcsb_polymer_entity"]["pdbx_description"], "sample_sequence_length": e["entity_poly"]["rcsb_sample_sequence_length"],
                                      "length_equals_file_seqres": e["entity_poly"]["rcsb_sample_sequence_length"] == receptor_entity_len,
                                      "uniprot_ids": e["rcsb_polymer_entity_container_identifiers"].get("uniprot_ids"),
                                      "aligned_regions_to_P43220": [[r["entity_beg_seq_id"], r["ref_beg_seq_id"], r["length"]] for a in al for r in a.get("aligned_regions", [])],
                                      "organism": [o.get("ncbi_scientific_name") for o in e.get("rcsb_entity_source_organism", [])],
                                      "mutation_note": e["rcsb_polymer_entity"].get("pdbx_mutation")}
    except Exception as ex:  # recorded
        out["rcsb_error"] = f"{type(ex).__name__}: {ex}"
    try:
        sifts = read_json(paths.STRUCT_REF / "pdbe" / f"{pdb.lower()}_uniprot_mapping.json")[pdb.lower()]["UniProt"].get("P43220", {})
        out["pdbe_sifts_P43220"] = [{"chain_id": m["chain_id"], "struct_asym_id": m["struct_asym_id"], "unp_start": m["unp_start"], "unp_end": m["unp_end"],
                                     "seqres_start": m["start"]["residue_number"], "seqres_end": m["end"]["residue_number"], "identity": m.get("identity"),
                                     "coverage": m.get("coverage")} for m in sifts.get("mappings", []) if m["struct_asym_id"] == label_asym]
    except Exception as ex:
        out["pdbe_error"] = f"{type(ex).__name__}: {ex}"
    dep = rmap_summary.get("deposited_alignment_ranges", [])
    sift = out.get("pdbe_sifts_P43220", [])
    out["mapping_agreement"] = {
        "deposited_struct_ref_seq": [[d["seq_beg"], d["seq_end"], d["db_beg"], d["db_end"]] for d in dep],
        "pdbe_sifts": [[s["seqres_start"], s["seqres_end"], s["unp_start"], s["unp_end"]] for s in sift],
        "agree_deposited_vs_sifts": bool(dep and sift and sorted([[int(d["seq_beg"]), int(d["seq_end"]), int(d["db_beg"]), int(d["db_end"])] for d in dep]) ==
                                          sorted([[s["seqres_start"], s["seqres_end"], s["unp_start"], s["unp_end"]] for s in sift]))}
    return out


def _gpcrdb_state(pdb: str) -> dict | None:
    f = paths.STRUCT_REF / "gpcrdb" / f"{pdb}_structure.json"
    try:
        d = read_json(f)
        if isinstance(d, dict) and d.get("pdb_code"):
            return {"state": d.get("state"), "preferred_chain": d.get("preferred_chain"), "resolution": d.get("resolution"),
                    "ligands": [(l["name"], l.get("function")) for l in d.get("ligands", [])], "signalling_protein": (d.get("signalling_protein") or {}).get("type"),
                    "species": d.get("species"), "publication": d.get("publication")}
    except Exception:
        pass
    return None


def audit_all_structures(ctx: Context) -> list[dict]:
    """Entity-level audit of EVERY fetched candidate (prepared or not): receptor/ligand identification by sequence, construct, coverage."""
    out = []
    ids = [i.upper() for i in ctx.cfg["fetch"]["audit_pdb_ids"]]
    for pdb in ids:
        cif = paths.STRUCT_REF / f"{pdb}.cif"
        rec: dict[str, Any] = {"pdb_id": pdb, "fetched": cif.exists()}
        if not cif.exists():
            out.append(rec)
            continue
        try:
            st = S.load_structure(cif)
            block = gemmi.cif.read(str(cif)).sole_block()
            ents = S.describe_entities(st, block)
            cls = S.classify_entities(ents, ctx.uniprot_seq, ctx.panel, ctx.cfg["entities"])
            recs = [e for e in ents if cls[e.entity_id]["class"] == "receptor"]
            rec["resolution_A"] = st.resolution
            rec["entities"] = [{"entity_id": e.entity_id, "class": cls[e.entity_id]["class"], "description": e.description, "organism": e.organism, "length": e.length,
                                "auth": e.auth_asym_ids, "label": e.label_asym_ids, "n_resolved": e.n_resolved, "comp_ids": e.comp_ids} for e in ents if e.kind != "water"]
            rec["gpcrdb"] = _gpcrdb_state(pdb)
            if recs:
                r = recs[0]
                rm = S.build_residue_map(st, block, r, ctx.uniprot_seq, ctx.natural_variants)
                sm = rm.summary
                have = {int(x["uniprot_pos"]) for x in rm.rows if x["uniprot_pos"] and x["has_coords"] == "true"}
                ecd = [p for p, d in ctx.gpcrdb.items() if d["domain"] == "ECD"]
                tmd = [p for p, d in ctx.gpcrdb.items() if d["domain"].startswith("TM") or d["domain"].startswith("ECL")]
                rec["receptor"] = {"auth": rm.auth_asym_id, "label": rm.label_asym_id, "organism": r.organism, "seqres_length": sm["seqres_length"], "n_resolved": sm["n_resolved"],
                                   "n_not_aligned_tag_or_fusion": sm["n_not_aligned"], "n_substitutions_vs_canonical": sm["n_substitutions_vs_canonical"],
                                   "n_engineered_substitutions": sm["n_engineered_substitutions"], "resolved_uniprot_ranges": sm["uniprot_resolved_ranges"],
                                   "ecd_resolved": f"{sum(1 for p in ecd if p in have)}/{len(ecd)}", "tmd_plus_ecl_resolved": f"{sum(1 for p in tmd if p in have)}/{len(tmd)}"}
                others = [e for e in ents if e.entity_id != r.entity_id and e.kind != "water"]
                cc = S.entity_contact_counts(st, r, others, 4.5, rm.label_asym_id)
                rec["contacts_with_receptor_4p5A"] = cc
        except Exception as ex:
            rec["error"] = f"{type(ex).__name__}: {ex}"
        rec["rcsb"] = None
        try:
            e = read_json(paths.STRUCT_REF / "rcsb_metadata" / pdb / "entry.json")
            cit = e.get("rcsb_primary_citation", {})
            rec["rcsb"] = {"title": e["struct"]["title"], "released": e["rcsb_accession_info"].get("initial_release_date", "")[:10], "method": e["rcsb_entry_info"].get("experimental_method"),
                           "pmid": cit.get("pdbx_database_id_PubMed"), "doi": cit.get("pdbx_database_id_DOI")}
        except Exception:
            pass
        out.append(rec)
    return out


def build_registry(ctx: Context, model_ids: Sequence[str], out_root: Path, stage2: Mapping[str, Any], stage3: Mapping[str, Any]) -> dict:
    models: dict[str, Any] = {}
    for mid in model_ids:
        base = mid.replace("_wt_restored", "")
        spec = ctx.cfg["models"][base]
        mdir = out_root / mid
        s1 = read_json(mdir / "stage1.json")
        con = read_json(mdir / "construct.json")
        mem = read_json(mdir / "membrane.json")
        crop = read_json(mdir / "crop.json")
        pdb = spec["pdb_id"]
        paper = dict(spec["paper"])
        meta = ctx.pmid_meta.get(str(paper.get("pmid")), {})
        paper.update({"authors_europepmc": meta.get("authorString"), "journal_europepmc": meta.get("journal"), "title_europepmc": meta.get("title"), "doi_europepmc": meta.get("doi"),
                      "pmcid": meta.get("pmcid"), "metadata_source": "Europe PMC core record saved in references/structures/literature"})
        files = {}
        for nm in ("receptor_only.cif", "full_context.cif", "design_crop.cif", "residue_map.tsv", "regions.json", "membrane.json", "construct.json", "glycans.json", "crop.json",
                   "contacts.tsv", "reference_only/reference_complex.cif"):
            p = mdir / nm
            if p.exists():
                files[nm] = {"path": str(p), "sha256": sha256_file(p)}
        lig = s1.get("ligand")
        variant = mid.endswith("_wt_restored")
        roles = list(spec["roles"])
        models[mid] = {
            "model_id": mid, "pdb_id": pdb, "state": spec["state"], "roles": roles if not variant else [r for r in roles if r != "design_input"] + ["design_input_variant_wt_restored"],
            "derived_from": base if variant else None,
            "state_support": s1["state_support_verified"], "paper": paper, "note": spec.get("note"),
            "receptor": {"label_asym_id": s1["label_asym"], "auth_asym_id": s1["auth_asym"], "entity_id": s1["receptor_entity"], "organism": "Homo sapiens (verified from the file)",
                         "seqres_length": con["sequence_classes"]["engineered_structure_construct"]["length"],
                         "construct_sequence_sha256": con["sequence_classes"]["engineered_structure_construct"]["sha256"],
                         "n_resolved_residues": con["n_resolved_residues"], "resolved_uniprot_ranges": con["resolved_uniprot_ranges"],
                         "unresolved_uniprot_ranges_within_construct": con["unresolved_uniprot_ranges_within_construct"],
                         "non_uniprot_runs": [{k: r[k] for k in ("seqres_start", "seqres_end", "length", "kind", "sequence", "deposited_annotation")} for r in con["non_uniprot_runs"]],
                         "substitutions_vs_canonical": con["substitutions_vs_canonical"], "fusions_or_internal_insertions": [r["sequence"] for r in con["non_uniprot_runs"] if r["kind"].startswith("internal")],
                         "wt_restoration": con.get("wt_restoration")},
            "reference_ligand": None if not lig else {"label_asym_id": lig["label_asym_id"], "auth_asym_id": lig["auth_asym_id"], "description": lig["description"], "length": lig["length"],
                                                       "identification_method": lig["identification_method"], "monomers": lig["monomers"], "segmentation": lig["segmentation"]["boundaries"]},
            "other_entities": [{k: e[k] for k in ("entity_id", "class", "description", "organism", "length", "auth_asym_ids", "label_asym_ids")} for e in con["other_entities_in_deposition"]],
            "context_non_polymers_excluded_from_full_context": con["context_non_polymers_excluded_from_full_context"],
            "attached_glycans_resolved": [{"label_asym_id": g["label_asym_id"], "residues": g["residues"]} for g in con["attached_glycans_resolved"]],
            "experiment": {"method": con["experimental_method"], "resolution_A": con["resolution_A"]},
            "gpcrdb_annotation": _gpcrdb_state(pdb), "cross_checks": _rcsb_crosscheck(pdb, con["sequence_classes"]["engineered_structure_construct"]["length"], s1["label_asym"], {
                "deposited_alignment_ranges": con["deposited_alignment_ranges"]}),
            "membrane": {"primary_source": mem["primary_source"], "primary": mem["primary"], "alternatives_available": [k for k, v in mem["source_availability"].items() if "error" not in v],
                         "frame_comparison": mem["frame_comparison"]["pairs"], "validation_native_ligand": {k: mem.get("validation", {}).get(k) for k in
                                                                                                     ("activation_core_fraction_in_allowed_classes", "activation_core_fraction_aqueous_cavity", "constructed_exterior_probe")}},
            "design_crop": {"n_tokens": crop["n_tokens_residues"], "n_fragments": crop["n_fragments"], "domain_counts": crop["domain_counts"]},
            "tm6_evidence": stage2["core"]["tm6_intracellular_displacement"]["per_model"].get(base),
            "files": files,
            "generation_input_files": ["receptor_only.cif", "design_crop.cif"] if "design_input" in roles and not variant else (["receptor_only.cif", "design_crop.cif"] if variant else []),
            "reference_only_files": ["reference_only/reference_complex.cif"] if lig else [],
            "boltz2_input_definition": ctx.cfg["numbering"]["boltz2_input_definition"].strip(),
            "boltzgen_definition": ctx.cfg["numbering"]["boltzgen_definition"].strip(),
        }
        models[mid]["stage3_summary"] = stage3.get(mid)
    audit = audit_all_structures(ctx)
    reg = {
        "schema": "registry/v1", "generated_utc": utc_now_iso(), "code_fingerprint": code_fingerprint(),
        "target": {"uniprot": "P43220-1", "canonical_length": len(ctx.uniprot_seq), "challenge_segment": [CHALLENGE_START, CHALLENGE_END],
                   "challenge_segment_sha256": segment_sha256(challenge_segment(ctx.uniprot_seq)), "uniprot_processed": str(OUT_ROOT / "uniprot_P43220.json"),
                   "verification_vs_challenge": ctx.uniprot["verification_vs_challenge"]},
        "state_vocabulary": {"active": "agonist-bound and G-protein-engaged structure (Gs/Gs-chimera + Nb35), TM6 outward at the intracellular end",
                             "inactive": "ligand-free/antagonist-state structure without G protein (never wild-type apo: see construct notes)",
                             "unknown": "state not cleanly active or inactive (e.g. agonist-bound crystal structure without G protein)",
                             "rule": "states are never pooled; aggregation must be per state (see structures.require_single_state)"},
        "models": models,
        "model_order": list(model_ids),
        "tmd_core_alignment": {"file": str(out_root / "tmd_core_alignment.json"), "n_residues": stage2["core"]["n_selected"], "rmsd_to_reference_A": stage2["core"]["rmsd_to_reference_A"]},
        "ensemble_contacts": str(out_root / "ensemble_contacts.json"),
        "assay_representations": ctx.cfg["assay_representations"],
        "audited_not_prepared": ctx.cfg["audited_not_prepared"],
        "audit": audit,
        "sequence_separation": "canonical_full_length / challenge_target_segment / engineered_structure_construct are kept separate in every record; the challenge segment is wild type and NOT claimed to be the assay construct",
    }
    atomic_write_json(out_root / "registry.json", reg)
    return reg


def require_single_state(models: Sequence[Mapping[str, Any]]) -> str:
    """Raise if models of different receptor states are about to be pooled; returns the single state."""
    states = {m["state"] for m in models}
    if len(states) != 1:
        raise ValueError(f"refusing to pool receptor states {sorted(states)}: aggregate within one state only")
    return states.pop()


def select_models(registry: Mapping[str, Any], *, state: str | None = None, role: str | None = None) -> list[dict]:
    out = []
    for m in registry["models"].values():
        if state and m["state"] != state:
            continue
        if role and role not in m["roles"]:
            continue
        out.append(m)
    return out


# ----------------------------------------------------------------------------------------------------- consumer API (geometry / generation / evaluation slices)


def load_registry(out_root: Path = OUT_ROOT) -> dict:
    return read_json(out_root / "registry.json")


def model_paths(model_id: str, out_root: Path = OUT_ROOT) -> dict[str, Path]:
    """Standard file locations of a prepared model (existence is not checked)."""
    d = out_root / model_id
    return {"dir": d, "receptor_only": d / "receptor_only.cif", "full_context": d / "full_context.cif", "design_crop": d / "design_crop.cif",
            "residue_map": d / "residue_map.tsv", "regions": d / "regions.json", "membrane": d / "membrane.json", "crop": d / "crop.json",
            "construct": d / "construct.json", "reference_complex": d / "reference_only" / "reference_complex.cif", "contacts": d / "contacts.tsv"}


def load_model_classifier(model_id: str, out_root: Path = OUT_ROOT, params: Mapping[str, Any] | None = None, frame_source: str | None = None
                          ) -> "M.MembraneClassifier":
    """Rebuild the membrane/pocket point classifier of a prepared model (coordinates in the model's own frame = receptor_only.cif frame).

    frame_source: None = the primary frame recorded in membrane.json, or the name of an alternative ('OPM', 'PDBTM', 'ESTIMATE_TM_helices')."""
    cfg = load_yaml(CONFIG_PATH)
    uni = read_json(OUT_ROOT / "uniprot_P43220.json")
    paths_ = model_paths(model_id, out_root)
    mem = read_json(paths_["membrane"])
    fj = mem["primary"] if frame_source in (None, mem["primary_source"]) else mem["alternatives"][frame_source]
    frame = M.MembraneFrame.from_json(fj)
    rows = S.read_residue_map(paths_["residue_map"])
    st = S.load_structure(paths_["receptor_only"])
    label = rows[0]["label_asym_id"]
    ca = _ca_by_uniprot(st, rows, label)
    tm = [(t["start"], t["end"]) for t in uni["topology"] if t["type"] == "Transmembrane"]
    helices = [np.array([ca[p] for p in range(a, b + 1) if p in ca]) for a, b in tm]
    tab = S.residue_atom_table(st, label_asym_id=label)
    return M.MembraneClassifier(tab["xyz"], helices, frame, {**cfg["membrane"]["classifier"], **(dict(params) if params else {})})


# ----------------------------------------------------------------------------------------------------- driver


def all_model_ids(ctx: Context) -> list[str]:
    ref = ctx.cfg["regions"]["tmd_core"]["reference_model"]
    base = [ref] + [m for m in ctx.cfg["models"] if m != ref]
    variants = [f"{m}_wt_restored" for m in ctx.cfg["wt_restoration"]["apply_to"] if m in ctx.cfg["models"]]
    return base + variants


def _root_inputs(ctx: Context, ids: Sequence[str]) -> dict[str, Path | None]:
    d: dict[str, Path | None] = {"config": CONFIG_PATH, "uniprot_processed": OUT_ROOT / "uniprot_P43220.json",
                                 "gpcrdb_residues": paths.STRUCT_REF / "gpcrdb" / "glp1r_human_residues.json",
                                 "gpcrdb_mutants": paths.STRUCT_REF / "gpcrdb" / "glp1r_human_mutants.json"}
    for mid in ids:
        pdb = ctx.cfg["models"][mid.replace("_wt_restored", "")]["pdb_id"]
        d[f"cif_{pdb}"] = paths.STRUCT_REF / f"{pdb}.cif"
        d[f"opm_{pdb}"] = paths.STRUCT_REF / "membrane" / f"{pdb}_opm.pdb"
        d[f"pdbtm_{pdb}"] = paths.STRUCT_REF / "membrane" / f"{pdb}_pdbtm.json"
    for f in sorted((paths.REFERENCES / "uniprot").glob("*.fasta")):
        d[f"fasta_{f.stem}"] = f
    return d


_OWN_MODULES = ("structures.py", "regions.py", "membrane.py", "prepare.py", "prepare_reports.py", "fetch_structures.py")


def own_code_fingerprint() -> str:
    """Hash of THIS slice's code only (+ configs/structures.yaml). common.input_signature adds a package-wide fingerprint that changes whenever any other
    contributor edits another module; completion records of this slice must go stale only when its own inputs, configuration or code change."""
    h = hashlib.sha256()
    for name in _OWN_MODULES:
        f = Path(__file__).parent / name
        h.update(name.encode())
        h.update(sha256_file(f).encode() if f.exists() else b"missing")
    h.update(sha256_file(CONFIG_PATH).encode())
    return h.hexdigest()[:16]


def prepare_signature(inputs: Mapping[str, Path | None], params: Mapping[str, Any]) -> str:
    from .common import json_hash, path_hash

    sig = {k: path_hash(v) for k, v in sorted(inputs.items())}
    sig["__params__"] = json_hash(params)
    sig["__own_code__"] = own_code_fingerprint()
    return json_hash(sig)


def prepare_models(model_ids: Sequence[str] | None = None, force: bool = False, out_root: Path = OUT_ROOT, write_reports: bool = True) -> int:
    t_start = utc_now_iso()
    ctx = load_context()
    all_ids = all_model_ids(ctx)
    todo = list(model_ids) if model_ids else list(all_ids)
    unknown = [m for m in todo if m not in all_ids]
    if unknown:
        print(f"unknown model ids {unknown}; known: {all_ids}", file=sys.stderr)
        return 2
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "_prepare").mkdir(exist_ok=True)
    sig = prepare_signature(_root_inputs(ctx, all_ids), {"models": all_ids, "regions": ctx.cfg["regions"]})
    if not force and model_ids is None and is_done(out_root / "_prepare", sig) and (out_root / "registry.json").exists():
        print("prepare: up to date (inputs, configs and code unchanged); use --force to rerun")
        return 0
    failures: dict[str, str] = {}
    for mid in all_ids:
        mdir = out_root / mid
        have = (mdir / "stage1.json").exists()
        if mid in todo or not have:
            t0 = utc_now_iso()
            try:
                base = mid.replace("_wt_restored", "")
                res = stage1_model(ctx, mid, ctx.cfg["models"][base], out_root, restore=mid.endswith("_wt_restored"))
                print(f"[stage1] {mid}: kept {res['n_kept']} residues; ligand={'yes' if res['ligand'] else 'none'}; membrane={res['primary_membrane']}")
                if (mdir / "FAILED.json").exists():
                    (mdir / "FAILED.json").unlink()
            except Exception as ex:  # a failed model is a recorded failure, never an empty success
                failures[mid] = f"{type(ex).__name__}: {ex}"
                mdir.mkdir(parents=True, exist_ok=True)
                mark_failed(mdir, sig, 1, failures[mid])
                print(f"[stage1] {mid}: FAILED {failures[mid]}", file=sys.stderr)
    ok_ids = [m for m in all_ids if (out_root / m / "stage1.json").exists() and m not in failures]
    if not ok_ids:
        return 1
    s2 = stage2_cross_model(ctx, ok_ids, out_root)
    print(f"[stage2] consensus TMD core: {s2['core']['n_selected']} residues (of {s2['core']['n_candidates_in_all_models']} candidates); rmsd {s2['core']['rmsd_to_reference_A']}")
    s3: dict[str, Any] = {}
    for mid in ok_ids:
        try:
            s3[mid] = stage3_model(ctx, mid, out_root, s2)
            print(f"[stage3] {mid}: crop {s3[mid]['crop']['n_tokens_residues']}/{s3[mid]['crop']['n_tokens_full_receptor_only']} residues; pocket {s3[mid]['pocket_n']}; contact sets {s3[mid]['contact_set_sizes']}")
        except Exception as ex:
            failures[mid] = f"stage3 {type(ex).__name__}: {ex}"
            mark_failed(out_root / mid, sig, 1, failures[mid])
            print(f"[stage3] {mid}: FAILED {failures[mid]}", file=sys.stderr)
    reg = build_registry(ctx, [m for m in ok_ids if m not in failures], out_root, s2, s3)
    if write_reports:
        write_structure_audit(ctx, reg, s2, s3)
        write_contact_rationale(ctx, reg, out_root)
    for mid in ok_ids:
        if mid in failures:
            continue
        mdir = out_root / mid
        write_manifest(mdir, task_id=f"prepare_{mid}", command=["glp1r", "prepare", "--model-id", mid],
                       inputs={"original_cif": paths.STRUCT_REF / f"{ctx.cfg['models'][mid.replace('_wt_restored', '')]['pdb_id']}.cif", "config": CONFIG_PATH},
                       outputs={n: mdir / n for n in ("receptor_only.cif", "full_context.cif", "design_crop.cif", "residue_map.tsv", "regions.json", "membrane.json")},
                       params={"stage": "1-3"}, exit_code=0, started=t_start, finished=utc_now_iso())
        mark_done(mdir, sig, 0, note="prepare stages 1-3 complete")
    if failures:
        print(f"prepare finished WITH FAILURES: {failures}", file=sys.stderr)
        return 1
    mark_done(out_root / "_prepare", sig, 0, note=f"models: {ok_ids}")
    return 0


def write_structure_audit(ctx: Context, reg: Mapping[str, Any], s2: Mapping[str, Any], s3: Mapping[str, Any]) -> None:  # filled in below
    from .prepare_reports import write_structure_audit as _w  # pragma: no cover
    _w(ctx, reg, s2, s3)


def write_contact_rationale(ctx: Context, reg: Mapping[str, Any], out_root: Path) -> None:  # filled in below
    from .prepare_reports import write_contact_rationale as _w  # pragma: no cover
    _w(ctx, reg, out_root)


# ----------------------------------------------------------------------------------------------------- CLI


def _cmd_prepare(args: argparse.Namespace) -> int:
    ids = args.model_id or None
    if args.all:
        ids = None
    return prepare_models(ids, force=args.force)


def register(subparsers) -> None:
    p = subparsers.add_parser("prepare", help="prepare the receptor ensemble: residue maps, receptor-only/full-context/crop inputs, regions, membrane")
    p.add_argument("--model-id", nargs="+", metavar="ID", help="re-run stage 1 for these models (default: all configured models)")
    p.add_argument("--all", action="store_true", help="all configured models (default)")
    p.add_argument("--force", action="store_true", help="ignore DONE records")
    p.set_defaults(func=_cmd_prepare)

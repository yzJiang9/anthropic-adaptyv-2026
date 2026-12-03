"""Functional regions of GLP1R from structure + literature evidence (no assumptions about chain letters or numbering).

Positions are UniProt P43220-1 canonical numbers; structure identifiers are reached only through the per-model residue map.

Evidence tags (docs/data_contracts.md section 2)
  measured_function     a literature-curated mutagenesis/function record with PMID shows an effect (>= moderate) at this residue
                        (source: GPCRdb mutation records and UniProt mutagenesis features; records are database-curated from
                        the cited primary papers and spot-checked against open-access full text where possible)
  observed_contact      heavy-atom contact (cutoff configurable, default 4.5 A) with the reference peptide agonist in >= 1 structure
  geometric_hypothesis  geometry only (cavity lining, loops near the pocket, helix-core membership)
Segment boundaries of the reference peptide (activation vs anchoring) are *geometric hypotheses derived from contact patterns*,
reported with sensitivity to the contact cutoff; they are not literature facts and not obligatory constraints for new designs.
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import paths
from .structures import ResidueMap, kabsch, min_distance_pairs, residue_atom_table

DOMAIN_ORDER = ["ECD", "TM1", "ICL1", "TM2", "ECL1", "TM3", "ICL2", "TM4", "ECL2", "TM5", "ICL3", "TM6", "ECL3", "TM7", "H8", "C-tail"]
_GPCRDB_SEGMENT_TO_DOMAIN = {"N-term": "ECD", "C-term": "C-tail"}


def domain_class(domain: str) -> str:
    if domain == "ECD" or domain == "signal_peptide":
        return "ECD"
    if domain.startswith("TM"):
        return "TM"
    if domain.startswith("ECL"):
        return "ECL"
    if domain.startswith("ICL"):
        return "ICL"
    return domain


# ----------------------------------------------------------------------------------------------------- GPCRdb / UniProt tables


def load_gpcrdb_residues(path: Path, uniprot_seq: str, signal_peptide_end: int = 23) -> dict[int, dict]:
    """UniProt position -> {aa, segment (GPCRdb), domain, generic_number}. Residues must equal the canonical sequence."""
    rows = json.loads(Path(path).read_text())
    out: dict[int, dict] = {}
    for r in rows:
        pos = int(r["sequence_number"])
        if uniprot_seq[pos - 1] != r["amino_acid"]:
            raise ValueError(f"GPCRdb residue table disagrees with UniProt at {pos}: {r['amino_acid']} vs {uniprot_seq[pos - 1]}")
        seg = r["protein_segment"]
        dom = _GPCRDB_SEGMENT_TO_DOMAIN.get(seg, seg)
        if dom == "ECD" and pos <= signal_peptide_end:
            dom = "signal_peptide"
        out[pos] = {"aa": r["amino_acid"], "segment": seg, "domain": dom, "generic_number": r.get("display_generic_number")}
    if len(out) != len(uniprot_seq):
        raise ValueError(f"GPCRdb residue table has {len(out)} entries, expected {len(uniprot_seq)}")
    return out


def domain_ranges(table: Mapping[int, Mapping[str, Any]]) -> dict[str, list[list[int]]]:
    out: dict[str, list[list[int]]] = {}
    for pos in sorted(table):
        d = table[pos]["domain"]
        rng = out.setdefault(d, [])
        if rng and rng[-1][1] == pos - 1:
            rng[-1][1] = pos
        else:
            rng.append([pos, pos])
    return out


def uniprot_topology_ranges(uniprot_processed: Mapping[str, Any]) -> list[dict]:
    return [{"type": t["type"], "start": t["start"], "end": t["end"], "description": t["description"]} for t in uniprot_processed["topology"]]


def tm_helix_ranges(table: Mapping[int, Mapping[str, Any]]) -> list[tuple[int, int]]:
    rng = domain_ranges(table)
    return [tuple(rng[f"TM{k}"][0]) for k in range(1, 8)]  # type: ignore[misc]


# ----------------------------------------------------------------------------------------------------- measured function


def _assay_kind(exp_func: str) -> str:
    f = (exp_func or "").lower()
    if "camp" in f:
        return "cAMP"
    if "binding" in f:
        return "binding"
    if "erk" in f:
        return "ERK"
    if "ca2" in f:
        return "Ca2+"
    return "other"


def effect_class(fold_change: float | None, abolished: bool, thresholds: Mapping[str, float]) -> str:
    """Screening convention: fold change is signed (negative = loss of potency/affinity vs wild type)."""
    if abolished:
        return "abolished"
    if fold_change is None:
        return "unknown"
    if fold_change <= -thresholds["large_loss_fold"]:
        return "large_loss"
    if fold_change <= -thresholds["moderate_loss_fold"]:
        return "moderate_loss"
    if fold_change >= thresholds["gain_fold"]:
        return "gain"
    return "minor_or_none"


# native agonist forms GLP-1(7-36)NH2 / GLP-1(7-37) as named in GPCRdb mutation records (other ligands are recorded but flagged)
NATIVE_GLP1_LIGAND = re.compile(r"(glucagon-like peptide 1-\(7-3[67]\))|(glp-?1\s*\(7-3[67]\))", re.I)

_IMPACT_RANK = {"abolished": 4, "large_loss": 3, "moderate_loss": 2, "gain": 1, "minor_or_none": 0, "unknown": -1}
IMPACTFUL = {"abolished", "large_loss", "moderate_loss", "gain"}


def load_measured_function(mutants_path: Path, uniprot_processed: Mapping[str, Any], pmid_meta_dir: Path,
                           thresholds: Mapping[str, float]) -> dict[int, dict]:
    """Per UniProt position: literature-curated mutation records (GPCRdb + UniProt) with PMID/DOI and a worst-case summary.

    Summary classes use agonist cAMP-accumulation records first (the function of interest), then binding, then others."""
    recs = json.loads(Path(mutants_path).read_text()) if Path(mutants_path).exists() else []
    doi: dict[str, str | None] = {}
    title: dict[str, str | None] = {}
    for pmid in {str(r.get("reference")) for r in recs if r.get("reference")}:
        f = Path(pmid_meta_dir) / f"PMID{pmid}_europepmc.json"
        try:
            res = json.loads(f.read_text())["resultList"]["result"][0]
            doi[pmid], title[pmid] = res.get("doi"), res.get("title")
        except Exception:
            doi[pmid], title[pmid] = None, None
    by_pos: dict[int, list[dict]] = collections.defaultdict(list)
    for r in recs:
        pos = int(r["mutation_pos"])
        pmid = str(r.get("reference"))
        fc = r.get("exp_fold_change")
        fc = None if fc in (None, "") else float(fc)
        abolished = (r.get("exp_mu_effect_qual") == "Abolished effect")
        agonist = r.get("ligand_class") in ("Full agonist", "Allosteric agonist", "Agonist")
        by_pos[pos].append({
            "source": "GPCRdb mutation records (literature-curated)", "pmid": pmid, "doi": doi.get(pmid),
            "mutation": f"{r['mutation_from']}{pos}{r['mutation_to']}", "ligand": r.get("ligand_name"),
            "ligand_class": r.get("ligand_class"), "assay": _assay_kind(r.get("exp_func", "")), "assay_detail": r.get("exp_func"),
            "exp_type": r.get("exp_type"), "wt_value": r.get("exp_wt_value"), "wt_unit": r.get("exp_wt_unit"),
            "fold_change_signed": fc, "abolished": abolished, "ligand_is_agonist": agonist,
            "effect_class": effect_class(fc, abolished, thresholds)})
    for f in uniprot_processed.get("mutagenesis", []):
        pos = f["start"]
        desc = f.get("description") or ""
        low = desc.lower()
        if "abolish" in low:
            ec = "abolished"
        elif "strongly decreased" in low or "strongly reduced" in low:
            ec = "large_loss"
        elif "decreases" in low or "slightly decreases" in low or "decreased" in low:
            ec = "moderate_loss"
        elif "no effect" in low:
            ec = "minor_or_none"
        else:
            ec = "unknown"
        for pmid in f.get("pubmed_ids", []) or [None]:
            by_pos[pos].append({
                "source": "UniProt P43220 mutagenesis feature", "pmid": pmid, "doi": doi.get(str(pmid)),
                "mutation": f"{f.get('original')}{pos}{','.join(f.get('alternatives') or [])}", "ligand": "GLP-1 (as stated in UniProt text)",
                "ligand_class": None, "assay": "cAMP" if "camp" in low else "other", "assay_detail": desc, "exp_type": None,
                "wt_value": None, "wt_unit": None, "fold_change_signed": None, "abolished": ec == "abolished",
                "ligand_is_agonist": True, "effect_class": ec, "uniprot_text": desc})
    out: dict[int, dict] = {}
    for pos, rs in by_pos.items():
        def worst(sel):
            c = [x for x in sel if x["effect_class"] != "unknown"]
            return max(c, key=lambda x: (_IMPACT_RANK[x["effect_class"]], abs(x["fold_change_signed"] or 0.0)), default=None)
        agonist_camp = [x for x in rs if x["assay"] == "cAMP" and x["ligand_is_agonist"]]
        native_camp = [x for x in agonist_camp if NATIVE_GLP1_LIGAND.search(x.get("ligand") or "")]
        binding = [x for x in rs if x["assay"] == "binding"]
        # basis preference: native GLP-1(7-36/7-37) cAMP records, then any agonist cAMP record, then binding, then anything
        basis = worst(native_camp) or worst(agonist_camp) or worst(binding) or worst(rs)
        out[pos] = {
            "n_records": len(rs), "pmids": sorted({x["pmid"] for x in rs if x["pmid"]}),
            "worst_agonist_cAMP": None if worst(agonist_camp) is None else {k: worst(agonist_camp)[k] for k in ("mutation", "ligand", "fold_change_signed", "effect_class", "pmid", "doi")},
            "worst_binding": None if worst(binding) is None else {k: worst(binding)[k] for k in ("mutation", "ligand", "fold_change_signed", "effect_class", "pmid", "doi")},
            "summary_effect_class": basis["effect_class"] if basis else "unknown",
            "summary_basis": None if basis is None else {"assay": basis["assay"], "mutation": basis["mutation"], "pmid": basis["pmid"],
                                                            "ligand": basis["ligand"], "fold_change_signed": basis["fold_change_signed"],
                                                            "ligand_is_native_GLP1_7_36_or_37": bool(NATIVE_GLP1_LIGAND.search(basis.get("ligand") or ""))},
            "records": rs}
    return out


# ----------------------------------------------------------------------------------------------------- ligand segmentation


def segment_ligand(counts: Mapping[int, Mapping[str, int]], n_res: int, max_gap: int = 2) -> dict:
    """Segment a bound peptide into activation / linker / anchoring blocks from per-residue contact counts.

    counts[i] = {"ECD": e, "ECL": l, "TM": t}: numbers of receptor residues (by domain class) within the cutoff of peptide
    residue i (1-based peptide index = label_seq_id). Rules (geometric hypotheses):
      activation_core      N-terminal run of residues with NO ECD contacts and >= 1 TM/ECL contact
      activation_extended  N-terminal run through the last TM-helix-contacting residue, allowing gaps of <= max_gap residues
                           (always a superset of activation_core)
      anchor_core          C-terminal run of residues with NO TM-helix contacts
      linker               residues between activation_core and anchor_core
      ecd_contacting       residues with >= 1 ECD contact (subset of anchor/linker)"""
    def g(i: int, k: str) -> int:
        return int(counts.get(i, {}).get(k, 0))

    core: list[int] = []
    for i in range(1, n_res + 1):
        if g(i, "ECD") == 0 and (g(i, "TM") + g(i, "ECL")) >= 1:
            core.append(i)
        else:
            break
    tm_res = [i for i in range(1, n_res + 1) if g(i, "TM") >= 1]
    ext_end = 0
    if tm_res and tm_res[0] <= 1 + max_gap:  # the N-terminal run must start at the N terminus (within the allowed gap)
        ext_end = tm_res[0]
        for i in tm_res[1:]:
            if i - ext_end <= max_gap + 1:
                ext_end = i
            else:
                break
    ext_end = max(ext_end, core[-1] if core else 0)  # extended always contains the core (ECL-only contacts can extend the core past the last TM contact)
    ext = list(range(1, ext_end + 1)) if ext_end else []
    anchor_start = n_res + 1
    for i in range(n_res, 0, -1):
        if g(i, "TM") == 0:
            anchor_start = i
        else:
            break
    if ext_end:
        anchor_start = max(anchor_start, ext_end + 1)       # the anchoring block never overlaps the activation block
    anchor = list(range(anchor_start, n_res + 1))
    linker_start = (core[-1] + 1) if core else 1
    linker = [i for i in range(linker_start, anchor_start)]
    ecd_contacting = [i for i in range(1, n_res + 1) if g(i, "ECD") >= 1]
    return {"activation_core": core, "activation_extended": ext, "linker": linker, "anchor_core": anchor,
            "ecd_contacting": ecd_contacting, "n_residues": n_res,
            "tm_contacting": tm_res,
            "boundaries": {"activation_core_last": core[-1] if core else None, "activation_extended_last": ext_end or None,
                           "anchor_core_first": anchor_start if anchor else None}}


def per_residue_domain_counts(pairs: Mapping[tuple[int, int], Mapping[str, float]], rec_label_to_domain: Mapping[int, str],
                              cutoff: float) -> dict[int, dict[str, int]]:
    out: dict[int, dict[str, int]] = collections.defaultdict(lambda: {"ECD": 0, "ECL": 0, "TM": 0, "other": 0})
    for (li, ri), v in pairs.items():
        if v["min_dist"] <= cutoff:
            cls = domain_class(rec_label_to_domain.get(ri, "other"))
            out[li][cls if cls in ("ECD", "ECL", "TM") else "other"] += 1
    return out


# ----------------------------------------------------------------------------------------------------- chemistry of contacts

_POS = {"ARG": ["NE", "NH1", "NH2"], "LYS": ["NZ"], "HIS": ["ND1", "NE2"]}
_NEG = {"ASP": ["OD1", "OD2"], "GLU": ["OE1", "OE2"]}
_AROM = {"PHE": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"], "TYR": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"], "TRP": ["CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
         "HIS": ["CG", "ND1", "CD2", "CE1", "NE2"]}


def contact_chemistry(resname_a: str, atom_a: str, elem_a: str, resname_b: str, atom_b: str, elem_b: str, dist: float,
                      hbond_max: float = 3.5, salt_max: float = 4.0, hydrophobic_max: float = 4.5) -> list[str]:
    """Simple geometric labels for one heavy-atom pair (documented rules; descriptive only)."""
    labs = []
    if elem_a in ("N", "O") and elem_b in ("N", "O") and dist <= hbond_max:
        labs.append("hbond_capable")
    if dist <= salt_max:
        a_pos = atom_a in _POS.get(resname_a, []); b_pos = atom_b in _POS.get(resname_b, [])
        a_neg = atom_a in _NEG.get(resname_a, []); b_neg = atom_b in _NEG.get(resname_b, [])
        if (a_pos and b_neg) or (a_neg and b_pos):
            labs.append("salt_bridge")
    if elem_a == "C" and elem_b == "C" and dist <= hydrophobic_max:
        labs.append("hydrophobic_CC")
    if atom_a in _AROM.get(resname_a, []) and atom_b in _AROM.get(resname_b, []) and dist <= 5.0:
        labs.append("aromatic_ring_ring")
    return labs


# ----------------------------------------------------------------------------------------------------- TMD core consensus


def consensus_tmd_core(ca_by_model: Mapping[str, Mapping[int, np.ndarray]], candidate_positions: Sequence[int], reference_model: str,
                       max_dev_A: float = 2.0, min_residues: int = 40, max_iter: int = 30) -> dict:
    """Iteratively prune candidate residues (TM helix C-alpha) until all models superpose with per-residue deviation <= max_dev_A.

    The surviving set is state-agnostic (computed over every model supplied, including inactive comparators) so the SAME
    residues align every prediction onto any model; per-model RMSD of the final fit is reported."""
    models = list(ca_by_model)
    common = [p for p in candidate_positions if all(p in ca_by_model[m] for m in models)]
    keep = list(common)
    ref = ca_by_model[reference_model]
    history = []
    for it in range(max_iter):
        P_ref = np.array([ref[p] for p in keep])
        dev = np.zeros((len(models), len(keep)))
        rmsd = {}
        for mi, m in enumerate(models):
            Q = np.array([ca_by_model[m][p] for p in keep])
            R, t, rm = kabsch(Q, P_ref)
            dev[mi] = np.linalg.norm(Q @ R.T + t - P_ref, axis=1)
            rmsd[m] = rm
        worst = dev.max(axis=0)
        history.append({"iteration": it, "n_residues": len(keep), "max_rmsd_A": round(max(rmsd.values()), 3)})
        bad = worst > max_dev_A
        if not bad.any() or len(keep) - int(bad.sum()) < min_residues:
            break
        keep = [p for p, b in zip(keep, bad) if not b]
    return {"positions": keep, "n_candidates_in_all_models": len(common), "n_selected": len(keep), "rmsd_to_reference_A": {m: round(float(v), 3) for m, v in rmsd.items()},
            "max_dev_A": max_dev_A, "reference_model": reference_model, "iterations": history, "models": models}

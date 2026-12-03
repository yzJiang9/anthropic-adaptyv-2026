"""Core structure handling for the receptor ensemble (gemmi-based; no network, no GPU).

What lives here
  * mmCIF loading, polymer/non-polymer entity description (entity ids, label/auth chain ids, SEQRES, organism);
  * entity *classification by sequence alignment* (receptor / peptide ligand / G protein / nanobody-antibody / other) --
    never by chain letter; chain letters are only reported;
  * residue maps (UniProt <-> auth <-> label <-> BoltzGen label_seq_id <-> Boltz-2 index), built from the file, with
    missing residues, tags, fusions and substitutions kept explicit;
  * writers for receptor-only / full-context / design-crop mmCIF files (original numbering fields preserved);
  * a wild-type *restoration* procedure that never invents coordinates (side chains beyond C-beta are dropped and flagged);
  * contact / distance functions that ignore placeholder (non-existent) atoms and are invariant to rigid motions.

Numbering conventions (docs/data_contracts.md section 2): canonical numbering = UniProt P43220-1 (463 aa); a structure's
own numbering is never assumed. `label_seq_id` is the 1-based SEQRES (entity_poly_seq) position; `auth_*` are the
depositors' identifiers (a trap: depositors may number expression-tag residues 1..23, colliding with UniProt positions).
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import gemmi
import numpy as np

from . import paths

RESIDUE_MAP_COLUMNS = [
    "uniprot_pos", "uniprot_aa", "model_aa", "auth_asym_id", "auth_seq_id", "auth_ins_code", "label_asym_id",
    "label_seq_id", "has_coords", "is_engineered_substitution", "note", "boltzgen_label_seq_id", "boltz2_index",
]

CHALLENGE_START, CHALLENGE_END = 24, 432

# heavy-atom van der Waals radii (A), Bondi/Mantina style, used only for screening conventions in this module
VDW_RADII = {"H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90, "F": 1.47, "CL": 1.75,
             "BR": 1.85, "ZN": 1.39, "MG": 1.73, "NA": 2.27, "CA": 2.31, "K": 2.75, "FE": 1.40, "CU": 1.40, "MN": 1.40}

# ----------------------------------------------------------------------------------------------------- residues

_NON_STANDARD_PARENT = {"MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C", "HYP": "P", "KCX": "K", "MLY": "K",
                        "AIB": "A"}


def one_letter(res_name: str) -> str:
    """One-letter code of a 3-letter monomer name; 'X' when it has no standard parent (never guessed)."""
    n = res_name.strip().upper()
    info = gemmi.find_tabulated_residue(n)
    if info is not None and info.is_amino_acid():
        code = info.one_letter_code
        if code and code != " ":
            return code.upper()
    return _NON_STANDARD_PARENT.get(n, "X")


def seq_from_names(names: Iterable[str]) -> str:
    return "".join(one_letter(n) for n in names)


def real_atom_mask(occ: np.ndarray, xyz: np.ndarray, min_occupancy: float = 0.0) -> np.ndarray:
    """True for atoms that physically exist: finite coordinates and occupancy strictly above `min_occupancy`.

    Placeholder atoms (occupancy 0, NaN coordinates -- e.g. backbone-only design outputs or padded side chains)
    must never contribute to contacts, clashes or pocket geometry."""
    occ = np.asarray(occ, dtype=float)
    xyz = np.asarray(xyz, dtype=float)
    return np.isfinite(xyz).all(axis=1) & np.isfinite(occ) & (occ > min_occupancy)


# ----------------------------------------------------------------------------------------------------- loading


def load_structure(path: str | Path, remove_hydrogens: bool = False, remove_altlocs: bool = True) -> gemmi.Structure:
    """Read an mmCIF with chain parts merged and entities set up. Model 1 only is used downstream.

    Alternative conformers: the first conformer is kept (documented); occupancy values are untouched."""
    st = gemmi.read_structure(str(path), merge_chain_parts=True)
    st.setup_entities()
    if remove_altlocs:
        st.remove_alternative_conformations()
    if remove_hydrogens:
        st.remove_hydrogens()
    return st


def _cif_str(v: str) -> str:
    return gemmi.cif.as_string(v)


def entity_descriptions(block: gemmi.cif.Block) -> dict[str, str]:
    out: dict[str, str] = {}
    t = block.find("_entity.", ["id", "pdbx_description"])
    for row in t:
        out[_cif_str(row[0])] = _cif_str(row[1])
    return out


def entity_organisms(block: gemmi.cif.Block) -> dict[str, str]:
    out: dict[str, str] = {}
    for cat, id_tag, org_tag in (("_entity_src_gen.", "entity_id", "pdbx_gene_src_scientific_name"),
                                 ("_entity_src_nat.", "entity_id", "pdbx_organism_scientific"),
                                 ("_pdbx_entity_src_syn.", "entity_id", "organism_scientific")):
        t = block.find(cat, [id_tag, org_tag])
        for row in t:
            val = _cif_str(row[1])
            if val and val not in ("?", "."):
                out.setdefault(_cif_str(row[0]), val)
    return out


def struct_ref_accessions(block: gemmi.cif.Block) -> dict[str, list[dict]]:
    """entity_id -> deposited database cross-references (_struct_ref): accession, db, begin."""
    out: dict[str, list[dict]] = {}
    t = block.find("_struct_ref.", ["entity_id", "db_name", "pdbx_db_accession", "pdbx_align_begin"])
    for row in t:
        out.setdefault(_cif_str(row[0]), []).append({"db": _cif_str(row[1]), "accession": _cif_str(row[2]),
                                                       "align_begin": _cif_str(row[3])})
    return out


def struct_ref_seq_ranges(block: gemmi.cif.Block) -> list[dict]:
    """Deposited alignment of each strand to its reference (_struct_ref_seq): SEQRES range <-> database range."""
    t = block.find("_struct_ref_seq.", ["ref_id", "pdbx_strand_id", "seq_align_beg", "seq_align_end", "pdbx_db_accession",
                                         "db_align_beg", "db_align_end"])
    out = []
    for row in t:
        out.append({"ref_id": _cif_str(row[0]), "strand": _cif_str(row[1]), "seq_beg": _cif_str(row[2]),
                    "seq_end": _cif_str(row[3]), "accession": _cif_str(row[4]), "db_beg": _cif_str(row[5]),
                    "db_end": _cif_str(row[6])})
    return out


def struct_ref_seq_dif(block: gemmi.cif.Block) -> list[dict]:
    """Deposited sequence differences vs the database reference (_struct_ref_seq_dif)."""
    t = block.find("_struct_ref_seq_dif.", ["pdbx_pdb_strand_id", "seq_num", "mon_id", "db_mon_id", "pdbx_seq_db_seq_num",
                                             "details", "pdbx_seq_db_accession_code", "pdbx_auth_seq_num"])
    out = []
    for row in t:
        out.append({"strand": _cif_str(row[0]), "seq_num": _cif_str(row[1]), "mon_id": _cif_str(row[2]),
                    "db_mon_id": _cif_str(row[3]), "db_seq_num": _cif_str(row[4]), "details": _cif_str(row[5]),
                    "accession": _cif_str(row[6]), "auth_seq_num": _cif_str(row[7])})
    return out


def unobserved_residues(block: gemmi.cif.Block) -> dict[tuple[str, int], dict]:
    """(label_asym_id, label_seq_id) -> auth identifiers of residues absent from the coordinates."""
    out: dict[tuple[str, int], dict] = {}
    t = block.find("_pdbx_unobs_or_zero_occ_residues.", ["polymer_flag", "occupancy_flag", "auth_asym_id", "auth_comp_id",
                                                           "auth_seq_id", "PDB_ins_code", "label_asym_id", "label_comp_id",
                                                           "label_seq_id"])
    for row in t:
        if _cif_str(row[0]) != "Y":
            continue
        try:
            key = (_cif_str(row[6]), int(_cif_str(row[8])))
        except ValueError:
            continue
        ins = _cif_str(row[5])
        out[key] = {"auth_asym_id": _cif_str(row[2]), "auth_comp_id": _cif_str(row[3]), "auth_seq_id": _cif_str(row[4]),
                    "ins_code": "" if ins in ("?", ".") else ins, "occupancy_flag": _cif_str(row[1]),
                    "label_comp_id": _cif_str(row[7])}
    return out


# ----------------------------------------------------------------------------------------------------- entities


@dataclass
class EntityInfo:
    entity_id: str
    kind: str                       # polymer | non-polymer | branched | water
    label_asym_ids: list[str]
    auth_asym_ids: list[str]
    description: str
    organism: str | None
    mon_ids: list[str]              # SEQRES monomer names (polymers)
    sequence: str                   # one-letter SEQRES ('X' = non-standard monomer)
    n_resolved: int                 # residues with coordinates (summed over label asyms)
    db_refs: list[dict] = field(default_factory=list)
    comp_ids: list[str] = field(default_factory=list)    # non-polymer/branched component names

    @property
    def length(self) -> int:
        return len(self.sequence)


def describe_entities(st: gemmi.Structure, block: gemmi.cif.Block) -> list[EntityInfo]:
    desc = entity_descriptions(block)
    orgs = entity_organisms(block)
    refs = struct_ref_accessions(block)
    model = st[0]
    # label_asym_id -> (auth chain, n residues, comp ids)
    sub_auth: dict[str, str] = {}
    sub_n: dict[str, int] = {}
    sub_comp: dict[str, list[str]] = {}
    for ch in model:
        for res in ch:
            sid = res.subchain
            sub_auth.setdefault(sid, ch.name)
            sub_n[sid] = sub_n.get(sid, 0) + 1
            sub_comp.setdefault(sid, []).append(res.name)
    out: list[EntityInfo] = []
    for e in st.entities:
        kind = {"Polymer": "polymer", "NonPolymer": "non-polymer", "Branched": "branched", "Water": "water"}.get(
            e.entity_type.name, e.entity_type.name.lower())
        subs = list(e.subchains)
        mon = list(e.full_sequence)
        if not mon and kind == "polymer":
            # files written by this module list only resolved residues with their ORIGINAL (non-contiguous) _entity_poly_seq.num; gemmi then
            # reports an empty full_sequence, so read the monomers straight from the category (order = ascending num)
            eps = entity_poly_seq_by_num(block).get(e.name, {})
            mon = [eps[k] for k in sorted(eps)]
        comps: list[str] = []
        for s in subs:
            comps.extend(sub_comp.get(s, []))
        out.append(EntityInfo(
            entity_id=e.name, kind=kind, label_asym_ids=subs, auth_asym_ids=sorted({sub_auth[s] for s in subs if s in sub_auth}),
            description=desc.get(e.name, ""), organism=orgs.get(e.name), mon_ids=mon, sequence=seq_from_names(mon),
            n_resolved=sum(sub_n.get(s, 0) for s in subs), db_refs=refs.get(e.name, []),
            comp_ids=sorted(set(comps)) if kind != "polymer" else []))
    return out


# ----------------------------------------------------------------------------------------------------- alignment


@dataclass
class AlignedSegment:
    query_start: int      # 1-based inclusive positions in the query (entity SEQRES)
    query_end: int
    target_start: int     # 1-based inclusive positions in the target (UniProt)
    target_end: int
    pairs: list[tuple[int, int]]   # (query_pos, target_pos), 1-based
    n_identical: int
    score: float

    @property
    def n_aligned(self) -> int:
        return len(self.pairs)

    @property
    def identity(self) -> float:
        return self.n_identical / max(1, len(self.pairs))


def local_segments(query: str, target: str, *, min_len: int = 8, min_identity: float = 0.6, max_segments: int = 6,
                   min_score: float = 20.0, min_terminal_block: int = 5) -> list[AlignedSegment]:
    """Iterative masked local alignment (BLOSUM62, gap 11/1): finds the main segment and further segments (fusions,
    inserted domains). Segments below `min_len` aligned residues or `min_identity` are discarded."""
    from Bio import Align
    from Bio.Align import substitution_matrices

    aligner = Align.PairwiseAligner(mode="local")
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11.0
    aligner.extend_gap_score = -1.0
    q = list(query.upper())
    t = list(target.upper())
    segs: list[AlignedSegment] = []
    for _ in range(max_segments):
        try:
            aln = aligner.align("".join(q), "".join(t))[0]
        except (IndexError, ValueError, OverflowError):
            break
        if aln.score < min_score:
            break
        pairs: list[tuple[int, int]] = []
        for (qa, qb), (ta, tb) in zip(aln.aligned[0], aln.aligned[1]):
            for k in range(int(qb - qa)):
                pairs.append((int(qa + k) + 1, int(ta + k) + 1))
        for qp, tp in pairs:  # mask so the next round finds a different region
            q[qp - 1] = "X"
            t[tp - 1] = "X"
        if not pairs:
            break
        pairs = trim_terminal_blocks(pairs, min_block=min_terminal_block)
        if not pairs:
            continue
        n_id = sum(1 for qp, tp in pairs if query[qp - 1].upper() == target[tp - 1].upper())
        seg = AlignedSegment(pairs[0][0], pairs[-1][0], pairs[0][1], pairs[-1][1], pairs, n_id, float(aln.score))
        if seg.n_aligned >= min_len and seg.identity >= min_identity:
            segs.append(seg)
    return segs


def trim_terminal_blocks(pairs: list[tuple[int, int]], min_block: int = 5) -> list[tuple[int, int]]:
    """Drop short gapped blocks at either end of a local alignment: a 2-3 residue match separated from the main body by a
    gap is chance similarity (e.g. a 'GP' protease-site fragment aligning to a signal-peptide 'GP'), not a mapped residue."""
    if not pairs:
        return pairs
    blocks: list[list[tuple[int, int]]] = [[pairs[0]]]
    for a, b in zip(pairs, pairs[1:]):
        if b[0] == a[0] + 1 and b[1] == a[1] + 1:
            blocks[-1].append(b)
        else:
            blocks.append([b])
    while len(blocks) > 1 and len(blocks[0]) < min_block:
        blocks.pop(0)
    while len(blocks) > 1 and len(blocks[-1]) < min_block:
        blocks.pop()
    return [p for blk in blocks for p in blk]


def alignment_summary(query: str, target: str, **kw) -> dict:
    segs = local_segments(query, target, **kw)
    n_al = sum(s.n_aligned for s in segs)
    n_id = sum(s.n_identical for s in segs)
    return {"n_segments": len(segs), "n_aligned": n_al, "n_identical": n_id,
            "identity": (n_id / n_al) if n_al else None,
            "query_coverage": n_al / max(1, len(query)), "target_coverage": n_al / max(1, len(target)),
            "segments": [(s.query_start, s.query_end, s.target_start, s.target_end, s.n_aligned, round(s.identity, 3)) for s in segs]}


# ---- panel of reference peptide hormones (precursors from UniProt), used ONLY to recognise ligand entities ----------


def read_panel(panel_dir: Path | None = None, accessions: Sequence[str] = ("P01275", "P26349", "P09681", "P01274")) -> dict[str, str]:
    from .fetch_structures import read_fasta_sequence

    d = panel_dir or (paths.REFERENCES / "uniprot")
    panel: dict[str, str] = {}
    for acc in accessions:
        f = d / f"{acc}.fasta"
        if f.exists():
            panel[acc] = read_fasta_sequence(f)[1]
    return panel


G_PROTEIN_ACCESSIONS = {"P63092": "g_alpha_s", "P62873": "g_beta1", "P59768": "g_gamma2", "P63096": "g_alpha_i1",
                        "P08754": "g_alpha_i3", "P54311": "g_beta1", "P63212": "g_gamma2", "A0A5A9NRD5": "g_alpha_s",
                        "P04899": "g_alpha_i2", "P62874": "g_beta1"}
_KEYWORD_CLASSES = [
    (re.compile(r"guanine nucleotide-binding protein.*alpha|g\(s\) subunit alpha|g\(i\) subunit alpha", re.I), "g_protein_alpha"),
    (re.compile(r"guanine nucleotide-binding protein.*beta", re.I), "g_protein_beta"),
    (re.compile(r"guanine nucleotide-binding protein.*gamma", re.I), "g_protein_gamma"),
    (re.compile(r"nanobody|\bnb\s?-?35\b", re.I), "nanobody"),
    (re.compile(r"scfv|single-chain variable", re.I), "scfv"),
    (re.compile(r"fab\b|heavy chain|light chain|antibody", re.I), "antibody_fab"),
]


def classify_entities(entities: Sequence[EntityInfo], uniprot_seq: str, panel: Mapping[str, str],
                      params: Mapping[str, Any] | None = None) -> dict[str, dict]:
    """Classify polymer entities by SEQUENCE (chain letters are never used).

    receptor        : >= `receptor_min_aligned` residues align to the human GLP1R canonical sequence at >= `receptor_min_identity`
                      (fusion constructs align in several segments; coverage is summed)
    peptide_ligand  : short polymer (<= `peptide_max_len`) aligning to a reference hormone precursor (panel) at
                      >= `peptide_min_identity` over >= `peptide_min_aligned` residues
    g_protein_* / nanobody / scfv / antibody_fab : from deposited db accession or description keywords (secondary evidence)
    other_polymer   : everything else (reported, never used as target)
    A class is never assigned from the chain id."""
    p = {"receptor_min_aligned": 100, "receptor_min_identity": 0.6, "peptide_max_len": 60, "peptide_min_identity": 0.4,
         "peptide_min_aligned": 8}
    if params:
        p.update(params)
    out: dict[str, dict] = {}
    for e in entities:
        if e.kind != "polymer":
            out[e.entity_id] = {"class": "non_polymer" if e.kind != "branched" else "glycan_or_branched", "evidence": e.kind}
            continue
        seq = e.sequence
        rec = alignment_summary(seq, uniprot_seq, min_len=10, min_identity=0.5)
        if rec["n_aligned"] >= p["receptor_min_aligned"] and (rec["identity"] or 0) >= p["receptor_min_identity"]:
            out[e.entity_id] = {"class": "receptor", "evidence": "sequence_alignment_to_P43220", "alignment": rec}
            continue
        best = None
        if len(seq) <= p["peptide_max_len"]:
            for acc, pseq in panel.items():
                a = alignment_summary(seq, pseq, min_len=p["peptide_min_aligned"], min_identity=p["peptide_min_identity"])
                if a["n_aligned"] >= p["peptide_min_aligned"] and (best is None or a["n_aligned"] * (a["identity"] or 0) >
                                                                   best[1]["n_aligned"] * (best[1]["identity"] or 0)):
                    best = (acc, a)
        if best is not None:
            out[e.entity_id] = {"class": "peptide_ligand", "evidence": f"sequence_alignment_to_{best[0]}", "panel_hit": best[0],
                                "alignment": best[1]}
            continue
        cls, ev = "other_polymer", "no_match"
        for ref in e.db_refs:
            if ref.get("accession") in G_PROTEIN_ACCESSIONS:
                cls, ev = G_PROTEIN_ACCESSIONS[ref["accession"]].replace("g_alpha_s", "g_protein_alpha").replace(
                    "g_alpha_i", "g_protein_alpha").replace("g_beta", "g_protein_beta").replace("g_gamma", "g_protein_gamma"), \
                    f"deposited_db_accession_{ref['accession']}"
                break
        else:
            for rx, name in _KEYWORD_CLASSES:
                if rx.search(e.description or ""):
                    cls, ev = name, "description_keyword"
                    break
        out[e.entity_id] = {"class": cls, "evidence": ev}
    return out


# ----------------------------------------------------------------------------------------------------- residue map


@dataclass
class ResidueMapResult:
    rows: list[dict]
    receptor_entity_id: str
    label_asym_id: str
    auth_asym_id: str
    segments: list[dict]                 # aligned segments (SEQRES <-> UniProt)
    seqres: str
    summary: dict


def _residue_index(st: gemmi.Structure, label_asym_id: str) -> dict[int, gemmi.Residue]:
    """label_seq_id -> residue for one polymer label_asym_id (first model)."""
    out: dict[int, gemmi.Residue] = {}
    for ch in st[0]:
        for res in ch:
            if res.subchain == label_asym_id and res.label_seq is not None:
                out[int(res.label_seq)] = res
    return out


def _chain_of(st: gemmi.Structure, label_asym_id: str) -> str:
    for ch in st[0]:
        for res in ch:
            if res.subchain == label_asym_id:
                return ch.name
    return ""


def build_residue_map(st: gemmi.Structure, block: gemmi.cif.Block, receptor: EntityInfo, uniprot_seq: str,
                      natural_variants: Mapping[int, set[str]] | None = None,
                      kept_label_seq_ids: set[int] | None = None,
                      challenge_range: tuple[int, int] = (CHALLENGE_START, CHALLENGE_END),
                      label_asym_id: str | None = None, uniprot_accession: str = "P43220") -> ResidueMapResult:
    """Residue map for ONE receptor chain: one row per SEQRES position (resolved or not).

    `boltzgen_label_seq_id` is filled for rows whose residue is present in the BoltzGen-facing file (kept_label_seq_ids).
    `boltz2_index` is the 1-based position in the Boltz-2 receptor input sequence = the challenge reference segment
    24-432 (409 aa, wild type); it is empty for positions outside that segment and for tag/fusion residues."""
    label_asym_id = label_asym_id or receptor.label_asym_ids[0]
    auth_chain = _chain_of(st, label_asym_id)
    seqres = receptor.sequence
    res_by_label = _residue_index(st, label_asym_id)
    unobs = unobserved_residues(block)
    difs = {(d["strand"], d["seq_num"]): d for d in struct_ref_seq_dif(block)}
    segs = local_segments(seqres, uniprot_seq, min_len=10, min_identity=0.5)
    q2t: dict[int, int] = {}
    for s in segs:
        for qp, tp in s.pairs:
            q2t.setdefault(qp, tp)
    # deposited alignment (_struct_ref_seq) bounds the construct: pairs outside it are NOT mapped (tag residues that happen
    # to resemble UniProt residues must not receive UniProt positions); disagreements are counted and reported
    dep_ranges = [r for r in struct_ref_seq_ranges(block) if r["strand"] in set(receptor.auth_asym_ids) and r["accession"] == uniprot_accession]
    n_outside_deposited = 0
    n_inside_disagree = 0
    if dep_ranges:
        allowed: dict[int, int] = {}
        for r in dep_ranges:
            try:
                sb, se, db = int(r["seq_beg"]), int(r["seq_end"]), int(r["db_beg"])
            except ValueError:
                continue
            for qpos in range(sb, se + 1):
                allowed[qpos] = db + (qpos - sb)
        for qpos in list(q2t):
            if qpos not in allowed:
                n_outside_deposited += 1
                del q2t[qpos]
            elif allowed[qpos] != q2t[qpos]:
                n_inside_disagree += 1  # keep our alignment-derived mapping, but report it
    natural_variants = natural_variants or {}
    strands = set(receptor.auth_asym_ids)
    rows: list[dict] = []
    for idx, mon in enumerate(receptor.mon_ids, start=1):
        model_aa = one_letter(mon)
        up = q2t.get(idx)
        up_aa = uniprot_seq[up - 1] if up else ""
        res = res_by_label.get(idx)
        notes: list[str] = []
        has_coords = False
        if res is not None:
            occ_atoms = [a for a in res if a.occ > 0 and np.isfinite(a.pos.x)]
            has_coords = len(occ_atoms) > 0
            auth_chain_id, auth_num, ins = auth_chain, str(res.seqid.num), (res.seqid.icode.strip() if res.seqid.icode.strip() else "")
            n_heavy = sum(1 for a in occ_atoms if a.element.name != "H")
            exp = _expected_heavy_atoms(mon)
            if exp and has_coords and n_heavy < exp - 0:
                notes.append(f"truncated_sidechain({n_heavy}/{exp}_heavy_atoms)")
            if any(a.occ <= 0 for a in res):
                notes.append("zero_occupancy_atoms")
        else:
            u = unobs.get((label_asym_id, idx))
            if u:
                auth_chain_id, auth_num, ins = u["auth_asym_id"], u["auth_seq_id"], u["ins_code"]
                notes.append("unobserved")
            else:
                auth_chain_id, auth_num, ins = "", "", ""
                notes.append("unobserved_no_author_id")
        is_sub = False
        if up is None:
            notes.append("not_aligned_to_P43220(tag/fusion/linker)")
            for strand in strands:
                d = difs.get((strand, str(idx)))
                if d:
                    notes.append(f"deposited:{d['details'].strip(chr(39))}")
                    break
        else:
            if model_aa != up_aa:
                is_sub = True
                doc = None
                for strand in strands:
                    d = difs.get((strand, str(idx)))
                    if d:
                        doc = f"deposited:{d['details'].strip(chr(39))}"
                        break
                nv = up in natural_variants and model_aa in natural_variants[up]
                notes.append(f"substitution:{up_aa}{up}{model_aa}")
                notes.append(doc if doc else "deposited:undocumented")
                if nv:
                    notes.append("matches_UniProt_natural_variant")
                # engineered = a difference that is not a UniProt natural variant (natural variants are polymorphisms)
                is_sub = not nv
        b2 = ""
        if up is not None and challenge_range[0] <= up <= challenge_range[1]:
            b2 = str(up - challenge_range[0] + 1)
        bg = str(idx) if (kept_label_seq_ids is not None and idx in kept_label_seq_ids) else ""
        rows.append({"uniprot_pos": "" if up is None else str(up), "uniprot_aa": up_aa, "model_aa": model_aa,
                     "auth_asym_id": auth_chain_id, "auth_seq_id": auth_num, "auth_ins_code": ins,
                     "label_asym_id": label_asym_id, "label_seq_id": str(idx), "has_coords": "true" if has_coords else "false",
                     "is_engineered_substitution": "true" if is_sub else "false", "note": ";".join(notes),
                     "boltzgen_label_seq_id": bg, "boltz2_index": b2})
    n_sub = sum(1 for r in rows if r["is_engineered_substitution"] == "true")
    res_pos = [int(r["uniprot_pos"]) for r in rows if r["uniprot_pos"] and r["has_coords"] == "true"]
    summary = {"seqres_length": len(seqres), "n_resolved": sum(1 for r in rows if r["has_coords"] == "true"),
               "deposited_alignment_ranges": dep_ranges,
               "n_alignment_pairs_outside_deposited_range_dropped": n_outside_deposited,
               "n_alignment_pairs_disagreeing_with_deposited_offset": n_inside_disagree,
               "n_aligned_to_uniprot": sum(1 for r in rows if r["uniprot_pos"]),
               "n_not_aligned": sum(1 for r in rows if not r["uniprot_pos"]),
               "n_substitutions_vs_canonical": sum(1 for r in rows if "substitution:" in r["note"]),
               "n_engineered_substitutions": n_sub,
               "uniprot_resolved_ranges": _ranges(res_pos)}
    return ResidueMapResult(rows, receptor.entity_id, label_asym_id, auth_chain, [
        {"seqres_start": s.query_start, "seqres_end": s.query_end, "uniprot_start": s.target_start, "uniprot_end": s.target_end,
         "n_aligned": s.n_aligned, "identity": round(s.identity, 4)} for s in segs], seqres, summary)


_EXPECTED_HEAVY = {"ALA": 5, "ARG": 11, "ASN": 8, "ASP": 8, "CYS": 6, "GLN": 9, "GLU": 9, "GLY": 4, "HIS": 10, "ILE": 8,
                   "LEU": 8, "LYS": 9, "MET": 8, "PHE": 11, "PRO": 7, "SER": 6, "THR": 7, "TRP": 14, "TYR": 12, "VAL": 7}


def _expected_heavy_atoms(resname: str) -> int:
    return _EXPECTED_HEAVY.get(resname.upper(), 0)


def _ranges(values: Iterable[int]) -> list[list[int]]:
    xs = sorted(set(values))
    out: list[list[int]] = []
    for x in xs:
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return out


def write_residue_map(rows: Sequence[Mapping[str, str]], path: Path) -> None:
    from .common import atomic_write_text

    lines = ["\t".join(RESIDUE_MAP_COLUMNS)]
    for r in rows:
        lines.append("\t".join(str(r.get(c, "")) for c in RESIDUE_MAP_COLUMNS))
    atomic_write_text(path, "\n".join(lines) + "\n")


def read_residue_map(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        if header != RESIDUE_MAP_COLUMNS:
            raise ValueError(f"{path}: unexpected residue_map columns {header}")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            parts += [""] * (len(header) - len(parts))
            rows.append(dict(zip(header, parts)))
    return rows


class AmbiguousAuthId(ValueError):
    """An author (chain, seq id, insertion code) maps to more than one residue-map row."""


class ResidueMap:
    """Query helper over residue-map rows: UniProt <-> auth/label <-> BoltzGen <-> Boltz-2 (explicit lookups, no offsets)."""

    def __init__(self, rows: Sequence[Mapping[str, str]]):
        self.rows = [dict(r) for r in rows]
        self._by_up = {int(r["uniprot_pos"]): r for r in self.rows if r["uniprot_pos"]}
        self._by_label = {int(r["label_seq_id"]): r for r in self.rows}
        self._by_auth: dict[tuple[str, str, str], list[dict]] = {}
        for r in self.rows:     # author ids are not guaranteed unique (tags/fusions); duplicates are kept and reported, never overwritten
            if r["auth_seq_id"]:
                self._by_auth.setdefault((r["auth_asym_id"], r["auth_seq_id"], r["auth_ins_code"]), []).append(r)
        self._by_bg = {int(r["boltzgen_label_seq_id"]): r for r in self.rows if r["boltzgen_label_seq_id"]}
        self._by_b2 = {int(r["boltz2_index"]): r for r in self.rows if r["boltz2_index"]}

    @classmethod
    def from_file(cls, path: Path) -> "ResidueMap":
        return cls(read_residue_map(path))

    def by_uniprot(self, pos: int) -> dict | None:
        return self._by_up.get(int(pos))

    def by_label(self, seq_id: int) -> dict | None:
        return self._by_label.get(int(seq_id))

    def by_auth(self, chain: str, seq_id: str | int, ins: str = "") -> dict | None:
        """Row with this author id. Raises AmbiguousAuthId if several rows share it (never silently picks one)."""
        hits = self._by_auth.get((chain, str(seq_id), ins), [])
        if len(hits) > 1:
            raise AmbiguousAuthId(f"author id {chain}:{seq_id}{ins} is shared by label_seq_ids {[h['label_seq_id'] for h in hits]}; use label_seq_id")
        return hits[0] if hits else None

    def duplicate_auth_ids(self) -> dict[tuple[str, str, str], list[str]]:
        return {k: [h["label_seq_id"] for h in v] for k, v in self._by_auth.items() if len(v) > 1}

    def by_boltzgen(self, label_seq_id: int) -> dict | None:
        return self._by_bg.get(int(label_seq_id))

    def by_boltz2(self, index: int) -> dict | None:
        return self._by_b2.get(int(index))

    def uniprot_with_coords(self) -> list[int]:
        return sorted(p for p, r in self._by_up.items() if r["has_coords"] == "true")


# ----------------------------------------------------------------------------------------------------- writers


def _drop_residues(st: gemmi.Structure, keep) -> None:
    """Delete (in place) every residue for which keep(chain, residue) is False."""
    for ch in st[0]:
        for i in reversed(range(len(ch))):
            if not keep(ch, ch[i]):
                del ch[i]
    st.remove_empty_chains()


def _prune_entities(st: gemmi.Structure, keep_entity_ids: set[str]) -> None:
    for i in reversed(range(len(st.entities))):
        if st.entities[i].name not in keep_entity_ids:
            del st.entities[i]


def entity_poly_seq_by_num(block: gemmi.cif.Block) -> dict[str, dict[int, str]]:
    """entity id -> {_entity_poly_seq.num: mon_id}; num values may be non-contiguous in files written by this module."""
    out: dict[str, dict[int, str]] = {}
    for row in block.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"]):
        out.setdefault(_cif_str(row[0]), {})[int(_cif_str(row[1]))] = _cif_str(row[2])
    return out


def write_filtered_cif(st: gemmi.Structure, out_path: Path, *, keep, keep_entity_ids: set[str],
                       seqres_nums: Mapping[str, Sequence[int]] | None = None, title: str | None = None,
                       drop_hydrogens: bool = False, seq_by_num: Mapping[str, Mapping[int, str]] | None = None) -> dict:
    """Write a filtered copy of `st` as mmCIF with ORIGINAL numbering fields preserved.

    keep(chain, residue) -> bool   selects residues (polymers, ligands, glycans ...)
    seqres_nums                    entity_id -> list of original SEQRES positions to list in _entity_poly_seq. When given, the
                                   listed positions keep their ORIGINAL `num` (non-contiguous allowed) so label_seq_id values in
                                   _atom_site stay consistent with _entity_poly_seq.num (BoltzGen reads both)."""
    from .common import atomic_write_text

    s2 = st.clone()
    _drop_residues(s2, keep)
    if drop_hydrogens:
        s2.remove_hydrogens()
    _prune_entities(s2, keep_entity_ids)
    s2.assemblies.clear()
    s2.connections.clear()
    s2.helices.clear()
    s2.sheets.clear()
    if seqres_nums:
        for e in s2.entities:
            if e.name in seqres_nums:
                if seq_by_num is not None and e.name in seq_by_num:
                    mapping = dict(seq_by_num[e.name])
                else:  # source SEQRES is contiguous 1..N
                    full = list(st.entities[[x.name for x in st.entities].index(e.name)].full_sequence)
                    mapping = {i: m for i, m in enumerate(full, start=1)}
                e.full_sequence = [mapping[n] for n in seqres_nums[e.name]]
    doc = s2.make_mmcif_document()
    block = doc[0]
    if seqres_nums:  # restore ORIGINAL numbers (gemmi writes 1..N)
        t = block.find_mmcif_category("_entity_poly_seq.")
        if t:
            tags = list(t.tags)
            i_ent, i_num = tags.index("_entity_poly_seq.entity_id"), tags.index("_entity_poly_seq.num")
            counters: dict[str, int] = {}
            for row in t:
                ent = _cif_str(row[i_ent])
                k = counters.get(ent, 0)
                counters[ent] = k + 1
                if ent in seqres_nums:
                    row[i_num] = str(seqres_nums[ent][k])
    if title:
        block.set_pair("_struct.title", gemmi.cif.quote(title))
    atomic_write_text(out_path, doc.as_string())
    n_atoms = sum(1 for ch in s2[0] for r in ch for _ in r)
    return {"path": str(out_path), "n_residues": sum(len(ch) for ch in s2[0]), "n_atoms": n_atoms,
            "chains": [ch.name for ch in s2[0]]}


# ---- wild-type restoration (never invents coordinates) -----------------------------------------------------------

_ONE_TO_THREE = {v: k for k, v in {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
                                   "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
                                   "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}.items()}
_BACKBONE_PLUS_CB = {"N", "CA", "C", "O", "CB", "OXT"}


def restore_wild_type(st: gemmi.Structure, label_asym_id: str, substitutions: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Restore documented substitutions to the canonical residue IN PLACE on a *copy supplied by the caller*.

    Procedure (logged per residue): rename the residue to the canonical amino acid, keep backbone atoms and C-beta (dropped
    for glycine) and DELETE all other side-chain atoms. Side-chain coordinates of the restored residue are therefore not
    modelled (no rotamer is invented); downstream side-chain contacts must treat it as truncated. substitutions: dicts
    with label_seq_id, model_aa, canonical_aa, uniprot_pos."""
    log: list[dict] = []
    wanted = {int(s["label_seq_id"]): s for s in substitutions}
    for ch in st[0]:
        for res in ch:
            if res.subchain != label_asym_id or res.label_seq is None or int(res.label_seq) not in wanted:
                continue
            s = wanted[int(res.label_seq)]
            old = res.name
            new3 = _ONE_TO_THREE[s["canonical_aa"]]
            keep_names = _BACKBONE_PLUS_CB - ({"CB"} if new3 == "GLY" else set())
            removed = []
            for i in reversed(range(len(res))):
                if res[i].name not in keep_names:
                    removed.append(res[i].name)
                    del res[i]
            res.name = new3
            log.append({"label_seq_id": int(res.label_seq), "uniprot_pos": s.get("uniprot_pos"), "from": old, "to": new3,
                        "atoms_removed": sorted(removed), "sidechain_modelled": False,
                        "note": "restored to canonical residue; side chain beyond C-beta not modelled (no coordinates invented)"})
    return log


# ----------------------------------------------------------------------------------------------------- contacts


def residue_atom_table(st: gemmi.Structure, label_asym_id: str | None = None, chain_name: str | None = None,
                       heavy_only: bool = True) -> dict[str, np.ndarray | list]:
    """Flatten atoms of one polymer (by label_asym_id or auth chain) into arrays. Only REAL atoms are returned
    (finite coordinates, occupancy > 0). Returns xyz, element, atom name, residue key (label_seq_id or auth id), occupancy."""
    xyz, elem, names, rkey, occ, rname = [], [], [], [], [], []
    for ch in st[0]:
        if chain_name is not None and ch.name != chain_name:
            continue
        for res in ch:
            if label_asym_id is not None and res.subchain != label_asym_id:
                continue
            key = int(res.label_seq) if res.label_seq is not None else int(res.seqid.num)
            for a in res:
                if heavy_only and a.element.name == "H":
                    continue
                xyz.append((a.pos.x, a.pos.y, a.pos.z))
                elem.append(a.element.name.upper())
                names.append(a.name)
                rkey.append(key)
                rname.append(res.name)
                occ.append(a.occ)
    xyz_a = np.array(xyz, dtype=float).reshape(-1, 3)
    occ_a = np.array(occ, dtype=float)
    mask = real_atom_mask(occ_a, xyz_a)
    return {"xyz": xyz_a[mask], "element": np.array(elem)[mask], "name": np.array(names)[mask], "res": np.array(rkey, dtype=int)[mask],
            "resname": np.array(rname)[mask], "occ": occ_a[mask]}


def min_distance_pairs(xyz_a: np.ndarray, res_a: np.ndarray, xyz_b: np.ndarray, res_b: np.ndarray, max_dist: float = 8.0,
                       real_a: np.ndarray | None = None, real_b: np.ndarray | None = None) -> dict[tuple[int, int], dict]:
    """Minimal heavy-atom distance for every residue pair (res_a, res_b) with min distance <= max_dist.

    `real_*` are optional boolean masks (False = placeholder atom, excluded). Pure function of coordinates: invariant to
    rigid transformation of the whole system. The full distance is stored so any contact cutoff <= max_dist can be applied later."""
    from scipy.spatial import cKDTree

    xyz_a = np.asarray(xyz_a, dtype=float)
    xyz_b = np.asarray(xyz_b, dtype=float)
    # non-finite coordinates are never real atoms, with or without a mask
    fa, fb = np.isfinite(xyz_a).all(axis=1), np.isfinite(xyz_b).all(axis=1)
    ia = np.flatnonzero(fa if real_a is None else (np.asarray(real_a, bool) & fa))
    ib = np.flatnonzero(fb if real_b is None else (np.asarray(real_b, bool) & fb))
    if len(ia) == 0 or len(ib) == 0:
        return {}
    ta, tb = cKDTree(xyz_a[ia]), cKDTree(xyz_b[ib])
    coo = ta.sparse_distance_matrix(tb, max_dist, output_type="coo_matrix")
    out: dict[tuple[int, int], dict] = {}
    for r, c, d in zip(coo.row, coo.col, coo.data):
        ga, gb = ia[r], ib[c]
        key = (int(res_a[ga]), int(res_b[gb]))
        cur = out.get(key)
        if cur is None or d < cur["min_dist"]:
            out[key] = {"min_dist": float(d), "atom_a": int(ga), "atom_b": int(gb)}
    return out


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Rotation R and translation t minimising |R P + t - Q|; returns (R, t, rmsd). P, Q: (N,3)."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = qc - R @ pc
    rmsd = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1))))
    return R, t, rmsd


def random_rigid_transform(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic proper rotation + translation for invariance tests."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    R = np.array([[a*a + b*b - c*c - d*d, 2*(b*c - a*d), 2*(b*d + a*c)],
                  [2*(b*c + a*d), a*a - b*b + c*c - d*d, 2*(c*d - a*b)],
                  [2*(b*d - a*c), 2*(c*d + a*b), a*a - b*b - c*c + d*d]])
    return R, rng.normal(scale=20.0, size=3)


# ----------------------------------------------------------------------------------------------------- ligand evidence


def entity_contact_counts(st: gemmi.Structure, receptor: EntityInfo, others: Sequence[EntityInfo], cutoff: float = 4.5,
                          receptor_label_asym_id: str | None = None) -> dict[str, dict]:
    """Receptor-contact evidence for every other entity (real atoms only): number of heavy-atom pairs within `cutoff` and
    the number of distinct receptor / partner residues involved. Used as *secondary* evidence for ligand identification
    (e.g. a truncated agonist peptide that does not align to the reference hormone panel)."""
    from scipy.spatial import cKDTree

    rid = receptor_label_asym_id or receptor.label_asym_ids[0]
    rec = residue_atom_table(st, label_asym_id=rid)
    if len(rec["xyz"]) == 0:
        return {}
    tree = cKDTree(rec["xyz"])
    out: dict[str, dict] = {}
    for e in others:
        if e.kind == "water":
            continue
        pts, res = [], []
        for lid in e.label_asym_ids:
            tab = residue_atom_table(st, label_asym_id=lid)
            pts.append(tab["xyz"])
            res.append(tab["res"])
        if not pts:
            continue
        xyz = np.vstack(pts)
        if len(xyz) == 0:
            continue
        rres = np.concatenate(res)
        pairs = tree.query_ball_point(xyz, cutoff)
        n_pairs = sum(len(p) for p in pairs)
        rec_res = {int(rec["res"][j]) for p in pairs for j in p}
        part_res = {int(rres[i]) for i, p in enumerate(pairs) if p}
        out[e.entity_id] = {"n_atom_pairs": int(n_pairs), "n_receptor_residues": len(rec_res), "n_partner_residues": len(part_res),
                            "cutoff_A": cutoff}
    return out

#!/usr/bin/env python
"""Step 2: verify official sequences against UniProt (+ saved page snapshot), write FASTA files, human-vs-mouse global alignment.

Outputs (all in targets/):
  human.fasta, mouse.fasta                    official design sequences (single line each, no tags)
  NOTE_mouse_His_tag.txt                      description of the mouse C-terminal His tag (tag sequence NOT invented)
  sequence_verification.json                  UniProt accession/version/date, offsets derived from sequences, page-snapshot check
  human_mouse_alignment.fasta                 aligned FASTA (headers: accession + mature range + UniProt range)
  human_mouse_alignment_table.tsv             one row per alignment column
  human_mouse_alignment_pretty.txt            3-line block alignment
  human_mouse_alignment_summary.json          identity statistics, page-claim check, gap location, alternative gap placements
  human_mouse_gap_sensitivity.tsv             alignment re-computed on a grid of affine-gap parameters
"""
import itertools
import json
import re
import sys
from pathlib import Path

from Bio import Align
from Bio.Align import substitution_matrices

sys.path.insert(0, str(Path(__file__).parent))
from common import (AA1, META, OFFICIAL, PAGE_SNAPSHOT_TEXT, SPECIES, T, uniprot_json,  # noqa: E402
                    uniprot_offset, uniprot_seq, utc_now, write_tsv)

# primary gap parameters = EMBOSS Needle defaults for BLOSUM62 (gap of length n costs open + (n-1)*extend, Biopython convention)
OPEN, EXTEND = -10.0, -0.5
B62 = substitution_matrices.load("BLOSUM62")


def make_aligner(open_, extend):
    al = Align.PairwiseAligner()
    al.substitution_matrix = B62
    al.mode = "global"
    al.open_gap_score = open_
    al.extend_gap_score = extend
    return al


def gapped_strings(aln, H, M):
    """Explicit column walk over aln.aligned blocks -> two gapped strings."""
    hs, ms = [], []
    hi = mi = 0
    for (h0, h1), (m0, m1) in zip(aln.aligned[0], aln.aligned[1]):
        while hi < h0:
            hs.append(H[hi]); ms.append("-"); hi += 1
        while mi < m0:
            hs.append("-"); ms.append(M[mi]); mi += 1
        for _ in range(h1 - h0):
            hs.append(H[hi]); ms.append(M[mi]); hi += 1; mi += 1
    while hi < len(H):
        hs.append(H[hi]); ms.append("-"); hi += 1
    while mi < len(M):
        hs.append("-"); ms.append(M[mi]); mi += 1
    hal, mal = "".join(hs), "".join(ms)
    assert hal.replace("-", "") == H and mal.replace("-", "") == M
    return hal, mal


def score_gapped(hal, mal, open_, extend):
    """Independent re-computation of the alignment score from the gapped strings (affine, end gaps penalised)."""
    s = 0.0
    in_gap = None
    for a, b in zip(hal, mal):
        if a == "-" or b == "-":
            kind = "h" if a == "-" else "m"
            s += extend if in_gap == kind else open_
            in_gap = kind
        else:
            s += B62[a][b]
            in_gap = None
    return s


def page_snapshot_sequences():
    """Sequences embedded in the saved official-page snapshot (read-only file written by the rules agent)."""
    if not PAGE_SNAPSHOT_TEXT.exists():
        return None
    txt = PAGE_SNAPSHOT_TEXT.read_text()
    out = {}
    for sp, acc in (("human", "P01375"), ("mouse", "P06804")):
        # the payload lists  "accession":"P01375-1" ... "sequence":"...."  (human) and  "accession":"P06804" (mouse)
        m = re.search(r'"accession":"' + acc + r'[^"]*".{0,400}?"sequence":"([A-Z]+)"', txt)
        out[sp] = m.group(1) if m else None
    return out


def main():
    ver = {"computed_utc": utc_now()}
    snap = page_snapshot_sequences()
    for sp, info in SPECIES.items():
        j = uniprot_json(info["uniprot"])
        useq = uniprot_seq(info["uniprot"])
        off = uniprot_offset(sp)  # derived by string search, raises if absent/non-unique
        assert useq[info["u_start"] - 1:info["u_end"]] == OFFICIAL[sp], f"{sp}: official != UniProt slice"
        assert off + 1 == info["u_start"], f"{sp}: derived start {off + 1} != stated {info['u_start']}"
        assert len(OFFICIAL[sp]) == info["n"] and set(OFFICIAL[sp]) <= set(AA1)
        assert j["primaryAccession"] == info["uniprot"]
        ea = j["entryAudit"]
        ver[sp] = dict(
            accession=info["uniprot"], uniprot_entry_name=j["uniProtkbId"], organism=j["organism"]["scientificName"],
            sequence_version=ea["sequenceVersion"], entry_version=ea["entryVersion"], first_public_date=ea["firstPublicDate"],
            last_annotation_update=ea["lastAnnotationUpdateDate"], last_sequence_update=ea["lastSequenceUpdateDate"],
            uniprot_length=len(useq), uniprot_md5=j["sequence"]["md5"], stated_range=f"{info['u_start']}-{info['u_end']}",
            official_length=len(OFFICIAL[sp]), official_equals_uniprot_range=True,
            derived_uniprot_start=off + 1, derived_uniprot_end=off + len(OFFICIAL[sp]),
            offset_uniprot_minus_mature=off,
            official_occurs_once_in_uniprot_sequence=True,
            page_snapshot_sequence_equal=(None if not snap or not snap.get(sp) else snap[sp] == OFFICIAL[sp]),
            page_snapshot_sequence_length=(None if not snap or not snap.get(sp) else len(snap[sp])),
        )
        # sanity: the residue immediately before / after the soluble domain in UniProt (cleavage context)
        ver[sp]["uniprot_residue_before_domain"] = useq[off - 1]
        ver[sp]["uniprot_context_before"] = useq[max(0, off - 6):off]
    ver["metadata_fetch_utc_latest"] = (META / "meta_fetch_time.txt").read_text().strip()
    ver["metadata_fetch_utc_first_attempt"] = (META / "meta_fetch_time_previous_attempt.txt").read_text().split(" at ")[1].split(";")[0] \
        if (META / "meta_fetch_time_previous_attempt.txt").exists() else None
    rel = None
    mv = META / "META_VERIFICATION.tsv"
    if mv.exists():
        for line in mv.read_text().splitlines()[1:]:
            c = line.split("\t")
            if len(c) > 9 and c[8]:
                rel = f"UniProt release {c[8]} ({c[9]})"
                break
    ver["uniprot_release_header"] = rel
    json.dump(ver, open(T / "sequence_verification.json", "w"), indent=2)

    # ---- FASTA of design targets (single-line sequence, no tags)
    for sp, info in SPECIES.items():
        hdr = (f">{sp}_TNFa_soluble_official UniProt:{info['uniprot']}:{info['u_start']}-{info['u_end']} "
               f"mature:1-{len(OFFICIAL[sp])} len={len(OFFICIAL[sp])} no_tag")
        (T / f"{sp}.fasta").write_text(hdr + "\n" + OFFICIAL[sp] + "\n")
    (T / "NOTE_mouse_His_tag.txt").write_text(
        "NOTE on the mouse assay construct (TASK S, written 2026-10-05 America/New_York)\n"
        "\n"
        "Source of the statement: the competition page for the TNF-alpha challenge (snapshot archived under\n"
        "rules/snapshots/20261006T022746Z/, text/challenge_tnf-alpha.*) lists for the MOUSE target 'Assay construct: TNA-M52H3 -\n"
        "C-terminal polyhistidine tag' and states 'The mouse sequence leaves out the C-terminal polyhistidine tag carried by the\n"
        "assay construct'.  The HUMAN target is listed as 'TNA-H4211 - tag-free'.\n"
        "\n"
        "What is NOT known to us (unverified): the exact tag/linker residues and the tag length used by the vendor (Acro Biosystems).\n"
        "One attempt (2026-10-06 ~03:31 UTC, neutral User-Agent, plain GET of the two product URLs linked on the competition page) returned only\n"
        "a JavaScript shell: HTTP 200, but the static HTML contained no product text (no mention of TNA-M52H3 / TNA-H4211), so no tag\n"
        "information could be obtained and the downloaded files were discarded.  For that reason NO tag sequence is written anywhere in targets/.\n"
        "\n"
        "Consequences for the project:\n"
        " * targets/mouse.fasta (156 aa = UniProt P06804 80-235) and targets/prepared/mouse_trimer.* contain NO tag residues.\n"
        " * The tag is C-terminal, i.e. it follows mouse mature residue 156 (the C-terminal Leu of '...GVIAL'; vendor linker residues, if any,\n"
        "   are unknown to us).  Never place a designed binding\n"
        "   site on the tag, and treat the neighbourhood of the mouse C-termini (3 per trimer) as possibly sterically/electrostatically\n"
        "   perturbed in the assay.\n"
        " * A mouse-specific His-tag binder (false positive) cannot be excluded by the design target alone; this has to be handled in\n"
        "   the downstream screening (counter-screen logic), not in these structure files.\n"
        " * The assay's binder-side construct (Twin-Strep tag appended to the DESIGN) is a different tag and is described in\n"
        "   rules/snapshots/.../raw/adaptyv_docs_construct-tag-design.md (not part of this task).\n")

    # ---- global alignment
    H, M = OFFICIAL["human"], OFFICIAL["mouse"]
    al = make_aligner(OPEN, EXTEND)
    alns = al.align(H, M)
    n_opt = len(alns)
    aln = alns[0]
    hal, mal = gapped_strings(aln, H, M)
    recomputed = score_gapped(hal, mal, OPEN, EXTEND)
    assert abs(recomputed - aln.score) < 1e-6, (recomputed, aln.score)

    rows = []
    hp = mp = 0
    ident = sim = diff = 0
    gap_cols = []
    for col, (a, b) in enumerate(zip(hal, mal), 1):
        if a != "-":
            hp += 1
        if b != "-":
            mp += 1
        if a == "-" or b == "-":
            cls, sc = "gap", None
            gap_cols.append(dict(column=col, human_mature=hp if a != "-" else None, human_aa=a,
                                 mouse_mature=mp if b != "-" else None, mouse_aa=b))
        else:
            sc = int(B62[a][b])
            if a == b:
                cls = "identical"; ident += 1
            elif sc > 0:
                cls = "similar"; sim += 1
            else:
                cls = "different"; diff += 1
        ho, mo = uniprot_offset("human"), uniprot_offset("mouse")
        rows.append(dict(column=col, human_mature=hp if a != "-" else None, human_uniprot=(hp + ho) if a != "-" else None,
                         human_aa=a, mouse_mature=mp if b != "-" else None, mouse_uniprot=(mp + mo) if b != "-" else None,
                         mouse_aa=b, blosum62=sc, conserved_class=cls))
    write_tsv(T / "human_mouse_alignment_table.tsv", rows,
              ["column", "human_mature", "human_uniprot", "human_aa", "mouse_mature", "mouse_uniprot", "mouse_aa", "blosum62", "conserved_class"])
    n_aligned = ident + sim + diff
    assert n_aligned + len(gap_cols) == len(hal) and n_aligned == 156

    # ---- alternative placements of the single mouse gap within the S71-T72-H73 / D71-Y72 stretch
    # (a global re-alignment is optimal by construction; we list the scores of the neighbouring gap positions for transparency)
    gcol = gap_cols[0]["human_mature"]  # human residue aligned to the gap
    alts = []
    for g in range(gcol - 3, gcol + 4):  # candidate human residue that has no mouse partner
        if g < 1 or g > len(H):
            continue
        hmap = [i for i in range(1, len(H) + 1) if i != g]  # human positions that are paired
        if len(hmap) != len(M):
            continue
        s = sum(B62[H[i - 1]][M[j]] for j, i in enumerate(hmap)) + OPEN
        nid = sum(H[i - 1] == M[j] for j, i in enumerate(hmap))
        alts.append(dict(unpaired_human_mature=g, unpaired_human_aa=H[g - 1], score=s, identical=nid))
    best = max(a["score"] for a in alts)

    # ---- robustness of the alignment to gap parameters
    sens = []
    for (o, e) in itertools.product([-6, -8, -10, -11, -12, -14], [-0.5, -1.0, -2.0]):
        a2 = make_aligner(o, e).align(H, M)
        hh, mm = gapped_strings(a2[0], H, M)
        gp = [(i + 1) for i, c in enumerate(mm) if c == "-"]
        gh = [(i + 1) for i, c in enumerate(hh) if c == "-"]
        n_id = sum(x == y and x != "-" for x, y in zip(hh, mm))
        sens.append(dict(open_gap_score=o, extend_gap_score=e, n_optimal_alignments=len(a2), score=float(a2.score),
                         gap_columns_in_mouse=",".join(map(str, gp)), gap_columns_in_human=",".join(map(str, gh)),
                         identical=n_id, same_as_primary=(hh == hal and mm == mal)))
    write_tsv(T / "human_mouse_gap_sensitivity.tsv", sens,
              ["open_gap_score", "extend_gap_score", "n_optimal_alignments", "score", "gap_columns_in_mouse", "gap_columns_in_human",
               "identical", "same_as_primary"])

    mid = "".join("|" if a == b and a != "-" else ("." if "-" not in (a, b) and B62[a][b] > 0 else " ") for a, b in zip(hal, mal))
    (T / "human_mouse_alignment.fasta").write_text(
        f">P01375|human|mature:1-157|UniProt:77-233\n{hal}\n>P06804|mouse|mature:1-156|UniProt:80-235\n{mal}\n")
    (T / "human_mouse_alignment_pretty.txt").write_text(
        "human " + hal + "\n      " + mid + "\nmouse " + mal + "\n('|' identical, '.' BLOSUM62>0 not identical, ' ' BLOSUM62<=0 or gap)\n")

    g0 = gap_cols[0]
    c = g0["column"]
    context = dict(
        human_block=hal[c - 7:c + 6], mouse_block=mal[c - 7:c + 6],
        first_alignment_column_of_block=c - 6,
        statement=(f"The single gap is in the mouse sequence opposite human mature T{g0['human_mature']} "
                   f"(UniProt P01375 {g0['human_mature'] + uniprot_offset('human')}); all other 156 human residues pair 1:1 with the 156 mouse residues."))
    summary = dict(
        method=f"Bio.Align.PairwiseAligner {Align.__name__}, mode=global, BLOSUM62, open_gap_score={OPEN} (first gapped residue), "
               f"extend_gap_score={EXTEND}; gap of length n costs open+(n-1)*extend (EMBOSS-Needle-like defaults 10/0.5)",
        biopython_version=__import__("Bio").__version__,
        score=float(aln.score), score_recomputed_independently=recomputed, n_optimal_alignments=n_opt,
        alignment_length=len(hal), aligned_pairs=n_aligned, identical=ident, similar_blosum_gt0=sim, different_blosum_le0=diff,
        gap_columns=len(gap_cols), gaps_in_human=sum(g["human_aa"] == "-" for g in gap_cols),
        gaps_in_mouse=sum(g["mouse_aa"] == "-" for g in gap_cols),
        identity_over_aligned_pairs=ident / n_aligned, identity_over_human_length=ident / len(H),
        identity_over_alignment_length=ident / len(hal), identity_over_mouse_length=ident / len(M),
        similarity_over_aligned_pairs=(ident + sim) / n_aligned,
        page_claim="79% identity (124 of 156 aligned residues)",
        page_claim_confirmed=(ident == 124 and n_aligned == 156 and round(100 * ident / n_aligned) == 79),
        gap=g0, gap_context=context,
        alternative_single_gap_placements_scores=alts, best_alternative_score=best,
        mapping_rule_human_to_mouse=("mouse_mature = human_mature for human 1-71; human T72 has no mouse partner; "
                                     "mouse_mature = human_mature - 1 for human 73-157"),
        mapping_rule_uniprot=("mouse_UniProt = human_UniProt + 3 for human mature 1-71; mouse_UniProt = human_UniProt + 2 for human mature 73-157"),
        sensitivity_grid_all_same_as_primary=all(s["same_as_primary"] for s in sens), n_grid=len(sens),
    )
    json.dump(summary, open(T / "human_mouse_alignment_summary.json", "w"), indent=2, default=str)
    print(json.dumps({k: summary[k] for k in ("score", "n_optimal_alignments", "aligned_pairs", "identical", "similar_blosum_gt0",
                                               "different_blosum_le0", "identity_over_aligned_pairs", "identity_over_human_length",
                                               "page_claim_confirmed", "sensitivity_grid_all_same_as_primary", "gap")}, indent=1, default=str))
    print("alternative gap placements:", json.dumps(alts))
    print("sequence verification:", json.dumps({sp: {k: ver[sp][k] for k in ("sequence_version", "entry_version", "last_sequence_update",
                                                                              "offset_uniprot_minus_mature", "page_snapshot_sequence_equal")}
                                                for sp in SPECIES}))


if __name__ == "__main__":
    main()

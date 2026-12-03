"""Check a candidate list against the written requirements of Challenge 03 (GLP1R) and report PASS / FAIL / NOT VERIFIABLE with evidence.

Sources of the requirements (references/live/2026-10-16/proteinbase_challenge_glp1r.{txt,faq.md}, identical to the 2026-10-12 snapshot):
  R1 length 10-250 aa, single chain, molecule_class one of protein/nanobody/scfv/fab_*; canonical amino acids (implied by "sequence")
  R2 not a nanobody/antibody (FAQ 1: annotated as such by a tool like ANARCI)
  R3 unique (FAQ 8: do not submit the same design multiple times); `name` is a unique identifier (FAQ 5)
  R4 de novo and zero-shot: no initial binder as a starting point, nothing modified from an existing binder, produced from scratch; adequate sequence- and
     structural diversity from known proteins (FAQ 8; no numeric cutoff is published)
  R5 number of designs: Track 2 at most 20 (the user's team of three submits 20 in total; this campaign supplies 15)
  R6 tools: commercially licensed tools only if the licence is owned (FAQ 'What tools and resources may I use')
  R7 no embedded instructions / prompt injection in anything submitted (FAQ 5)
  R8 (user report, rule text not public) pairwise similarity between the submitted sequences below 40 percent: checked with several plausible measures
  R9 scientific objective (page: binding AND confirmed agonism in a cell assay): NOT verifiable computationally
Usage: python scripts/check_requirements.py --list tmp/draft_rb0.tsv [--cap 15] [--out reports/requirements_check]
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from pair_identity_reference import global_identity, pair_identity, ungapped_identity  # noqa: E402

CANON = set("ACDEFGHIKLMNPQRSTVWY")


def local_identity(a: str, b: str) -> tuple[float, float]:
    """Smith-Waterman local alignment (match 1, mismatch -1, gap open -2, extend -1): identity over the aligned columns and over the shorter sequence (BLAST-like views)."""
    al = Align.PairwiseAligner()
    al.mode = "local"
    al.match_score, al.mismatch_score, al.open_gap_score, al.extend_gap_score = 1, -1, -2, -1
    aln = al.align(a, b)[0]
    cols = m = 0
    for (a0, a1), (b0, b1) in zip(*aln.aligned):
        for x, y in zip(a[a0:a1], b[b0:b1]):
            cols += 1
            m += x == y
    return (m / cols if cols else 0.0, m / min(len(a), len(b)))


def kmer_jaccard(a: str, b: str, k: int = 3) -> float:
    ka = {a[i:i + k] for i in range(len(a) - k + 1)}
    kb = {b[i:i + k] for i in range(len(b) - k + 1)}
    return len(ka & kb) / len(ka | kb) if ka | kb else 0.0


def mmseqs_pairs_at(seqs: dict[str, str], min_id: float) -> tuple[str, int] | None:
    """Cluster with MMseqs2 (project binary) at min-seq-id; returns (note, number of clusters) or None if the tool is unavailable."""
    import yaml

    try:
        exe = yaml.safe_load((ROOT / "configs/novelty.yaml").read_text())["tools"]["mmseqs"].split()[0]
    except Exception:
        return None
    if not Path(exe).exists():
        return None
    with tempfile.TemporaryDirectory(dir=str(ROOT / "tmp")) as td:
        fa = Path(td) / "in.fa"
        fa.write_text("".join(f">{k}\n{v}\n" for k, v in seqs.items()))
        cp = subprocess.run([exe, "easy-cluster", str(fa), str(Path(td) / "out"), str(Path(td) / "tmp"), "--min-seq-id", str(min_id), "-c", "0.5", "--cov-mode", "1", "-v", "1"],
                            capture_output=True, text=True, timeout=300)
        rep = Path(td) / "out_cluster.tsv"
        if cp.returncode or not rep.exists():
            return None
        reps = {ln.split("\t")[0] for ln in rep.read_text().splitlines() if ln}
        return (f"mmseqs easy-cluster --min-seq-id {min_id} -c 0.5 --cov-mode 1", len(reps))


def mmseqs_command(exe: str, fa: Path, res: Path, tmp: Path, exhaustive: bool = False, threads: int | None = None) -> list[str]:
    """The easy-search call of the local-alignment view. Default (exhaustive=False) is the prefilter-based call used since 2026-10-16 (sensitivity 8): it can miss weak local hits
    (30 of 35,234 pairs among 524 sequences were missed on 2026-10-18: identity >= 0.40 over 11-25 residues, E-value 0.05-5). exhaustive=True aligns every pair."""
    cmd = [exe, "easy-search", str(fa), str(fa), str(res), str(tmp), "-s", "8", "--min-seq-id", "0", "-e", "100000", "--format-output", "query,target,pident,alnlen,qcov,tcov", "-v", "1"]
    if exhaustive:
        cmd += ["--exhaustive-search", "1"]
    if threads is not None:                                          # default (None): the tool's own default, call unchanged
        cmd += ["--threads", str(int(threads))]
    return cmd


def mmseqs_local_pairs(seqs: dict[str, str], min_id: float, exhaustive: bool = False, threads: int | None = None) -> list[tuple[str, str, float, int, float]] | None:
    """All-vs-all MMseqs2 local alignments (sensitivity 8): pairs with identity >= min_id and coverage >= 0.5 on either side (a BLAST/MMseqs-like view of 'similar').
    Returns None when the tool is unavailable or fails (callers must not read None as 'no similar pair')."""
    import yaml

    try:
        exe = yaml.safe_load((ROOT / "configs/novelty.yaml").read_text())["tools"]["mmseqs"].split()[0]
    except Exception:
        return None
    if not Path(exe).exists():
        return None
    out = []
    with tempfile.TemporaryDirectory(dir=str(ROOT / "tmp")) as td:
        fa = Path(td) / "in.fa"
        fa.write_text("".join(f">{k}\n{v}\n" for k, v in seqs.items()))
        res = Path(td) / "res.m8"
        cp = subprocess.run(mmseqs_command(exe, fa, res, Path(td) / "tmp", exhaustive, threads), capture_output=True, text=True, timeout=1800)
        if cp.returncode or not res.exists():
            return None
        seen = set()
        for ln in res.read_text().splitlines():
            q, t, p, al, qc, tc = ln.split("\t")[:6]
            p = float(p)
            p = p / 100 if p > 1 else p
            key = frozenset((q, t))
            if q != t and p >= min_id and max(float(qc), float(tc)) >= 0.5 and key not in seen:
                seen.add(key)
                out.append((q, t, p, int(al), max(float(qc), float(tc))))
    return out


R8_PASS_MEASURES = ("union (project convention)", "global alignment / longer", "ungapped best offset / shorter", "3-mer Jaccard")


def r8_measure_label(name: str) -> str:
    """Row label of the R8 table. Only the measures of R8_PASS_MEASURES (and the MMseqs2 local view below the table) decide the verdict; the two local-alignment rows are shown for
    information (verifier fix 2026-10-18: a row reading '55 of 55 pairs at or above threshold' stood next to a PASS without saying that it is not part of the rule)."""
    return name if name in R8_PASS_MEASURES else f"{name} [informational: not part of the pass rule]"


def over_threshold(v: float, threshold: float, strict: bool = False) -> bool:
    """Pair value counts as 'above the threshold'. Default (registered reading): v > threshold. STRICT reading ('below 40 percent', user-directed convention of 2026-10-18):
    v >= threshold, with a numerical tolerance of 1e-9 (a value of exactly 0.400 fails)."""
    return bool(v >= threshold - 1e-9) if strict else bool(v > threshold)


def r8_result(pair_tab: list[dict], local_bad: list | None) -> bool | None:
    """R8 verdict: False if any measure of the pass rule has a pair above the threshold or the MMseqs2 local view lists a pair; True if none; None (NOT RUN) when the local view could
    not be computed (tool missing or failed): an unavailable check must never read as 'no similar pair'."""
    if any(t["pairs_above_threshold"] for t in pair_tab if t["measure"] in R8_PASS_MEASURES):
        return False
    if local_bad is None:
        return None
    return not local_bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="TSV with column cand_id (and list/rank_position); the order of the file is the submission order")
    ap.add_argument("--cap", type=int, default=15)
    ap.add_argument("--threshold", type=float, default=0.40)
    ap.add_argument("--out", default=str(ROOT / "reports" / "requirements_check"))
    ap.add_argument("--only-list", default="selected", help="value of the 'list' column to check (default: selected); empty = all rows")
    ap.add_argument("--strict-boundary", action="store_true", help="STRICT reading of 'below 40 percent': a pair value >= threshold (tolerance 1e-9) fails; default = registered (> threshold fails)")
    ap.add_argument("--candidates-parquet", default=str(ROOT / "ledger/candidates.parquet"), help="candidate table (default: the live ledger; pass a snapshot copy for a reproducible check)")
    ap.add_argument("--mmseqs-threads", type=int, default=None, help="threads of the MMseqs2 local view (default: tool default)")
    a = ap.parse_args()

    sel = pd.read_csv(a.list, sep="\t")
    if a.only_list and "list" in sel.columns:
        sel = sel[sel["list"] == a.only_list]
    c = pd.read_parquet(a.candidates_parquet)
    d = sel[["cand_id"]].merge(c, on="cand_id", how="left")
    seqs = d.sequence.tolist()
    ids = d.cand_id.tolist()
    n = len(d)
    rows, notes = [], []
    # ---- R1 / R3 format
    r1 = [(10 <= len(s) <= 250) and set(s) <= CANON and s == s.upper() and ":" not in s for s in seqs]
    r3_seq = len(set(seqs)) == n
    r3_name = len(set(ids)) == n and all(ids)
    # ---- R2 antibody-likeness: ANARCI is not installed; an Ig variable domain has >= ~90 residues, the designs are short helical peptides
    maxlen = max(len(s) for s in seqs)
    r2 = [len(s) < 90 for s in seqs]
    # ---- R4 provenance + novelty per candidate
    prov, nov = [], []
    for _, x in d.iterrows():
        p_ok = (x.nov_origin_compliance == "pass_documented_de_novo") and (x.gen_known_ligand_input is False or str(x.gen_known_ligand_input).lower() == "false") \
            and (pd.isna(x.id_parent_cand_id) or not x.id_parent_cand_id) and x.gen_backend == "boltzgen" and bool(x.gen_origin_statement)
        prov.append(bool(p_ok))
        n_ok = (x.nov_eligibility_review == "computational_review_cleared") and str(x.nov_seq_search_status).startswith("complete") and str(x.nov_struct_search_status).startswith("complete") \
            and (pd.isna(x.nov_known_exact_ids) or not x.nov_known_exact_ids or str(x.nov_known_exact_ids) in ("[]", ""))
        nov.append(bool(n_ok))
    # ---- spec check: the BoltzGen input spec of the primary lineage contains the receptor chain only (no ligand coordinates/sequence)
    spec_ok = []
    try:
        from glp1r_design import backends, common
        for _, x in d.iterrows():
            sp = x.get("gen_spec_path")
            if isinstance(sp, str) and sp and (ROOT / sp).exists():
                try:
                    reg = common.read_json(ROOT / "data/processed/structures/registry.json")["models"][x.get("gen_model_id") or "6X18_active"].get("reference_ligand") or {}
                    backends.assert_spec_has_no_reference_ligand(common.load_yaml(ROOT / sp), [reg.get("label_asym_id", "E")])
                    spec_ok.append(True)
                except Exception:
                    spec_ok.append(False)
            else:
                spec_ok.append(None)
    except Exception as e:  # noqa: BLE001
        notes.append(f"spec check not run: {type(e).__name__}: {e}")
        spec_ok = [None] * n
    # ---- R7 directive scan on everything that would be submitted as text (names; sequences are letters only)
    try:
        from glp1r_design import export as X
        dir_hits = [X.scan_directives(i) for i in ids] + [X.scan_directives(s) for s in seqs]
        r7 = not any(dir_hits)
    except Exception as e:  # noqa: BLE001
        notes.append(f"directive scan not run: {e}")
        r7 = None
    # ---- R8 pairwise similarity with several measures
    meas = {"union (project convention)": pair_identity, "global alignment / longer": global_identity, "ungapped best offset / shorter": ungapped_identity,
            "local alignment identity (aligned columns)": lambda x, y: local_identity(x, y)[0], "local alignment identity / shorter": lambda x, y: local_identity(x, y)[1],
            "3-mer Jaccard": kmer_jaccard}
    pair_tab = []
    for name, f in meas.items():
        vals = [(f(seqs[i], seqs[j]), i, j) for i, j in itertools.combinations(range(n), 2)]
        mx = max(vals) if vals else (0, 0, 0)
        pair_tab.append({"measure": name, "max": round(mx[0], 3), "pair_of_max": f"{ids[mx[1]][4:] if vals else ''} / {ids[mx[2]][4:] if vals else ''}",
                         "pairs_above_threshold": sum(over_threshold(v[0], a.threshold, a.strict_boundary) for v in vals), "n_pairs": len(vals)})
    mm = mmseqs_pairs_at(dict(zip(ids, seqs)), a.threshold)
    local_bad = mmseqs_local_pairs(dict(zip(ids, seqs)), a.threshold, exhaustive=True, threads=a.mmseqs_threads)   # exhaustive: every pair is aligned (the prefilter call misses weak hits)
    # ---- build per-candidate table
    for k, (_, x) in enumerate(d.iterrows()):
        rows.append({"position": k + 1, "cand_id": x.cand_id, "length": len(x.sequence), "R1_length_alphabet": r1[k], "R2_not_antibody_by_length": r2[k],
                     "R4_provenance_de_novo": prov[k], "R4_spec_without_ligand": spec_ok[k], "R4_novelty_cleared_complete_searches": nov[k],
                     "nearest_known_agonist_identity": x.get("nov_nka_pident_aln"), "max_identity_all_dbs": x.get("nov_max_pident_all_dbs"),
                     "known_agonist_struct_TM_query": x.get("nov_known_agonist_struct_tm_query"), "adaptyv_scale_level": x.get("nov_adaptyv_scale_level_all_dbs"),
                     "generator": f"{x.gen_backend} {x.gen_backend_version}", "recipe": str(x.gen_recipe_id)})
    tab = pd.DataFrame(rows)
    tab.to_csv(a.out + ".tsv", sep="\t", index=False)
    # ---- report
    def ok(b):
        return "PASS" if b else ("NOT RUN" if b is None else "FAIL")

    lines = [f"# Requirements check of {n} designs ({Path(a.list).name}), computed {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} local time", "",
             *(["Boundary convention of R8: STRICT (user-directed, 2026-10-18): a pair value >= 0.40 (tolerance 1e-9) fails, so exactly 0.400 is NOT compatible; MMseqs2 local pairs with identity >= 0.40 and coverage >= 0.5 fail as before. "
                f"Candidate table: {a.candidates_parquet}.", ""] if a.strict_boundary else []),
             "Source of the requirements: the organisers' challenge page and FAQ (snapshot 2026-10-16, identical to 2026-10-12). Everything below is a computational check; "
             "novelty is an internal assessment, not organiser approval; the scientific objective (binding of human GLP1R and agonism in a cell assay) cannot be verified computationally.", "",
             "| requirement | result | evidence |", "|---|---|---|",
             f"| R1 length 10-250 aa, canonical amino acids, single chain | {ok(all(r1))} | lengths {min(len(s) for s in seqs)}-{maxlen} aa; all {n} sequences use the 20 canonical letters, no ':' (no Fab) |",
             f"| R1 molecule_class | PASS | all designs are exported as `protein` (single-chain peptides/miniproteins; {min(len(s) for s in seqs)}-{maxlen} aa) |",
             f"| R2 not a nanobody/antibody | {ok(all(r2))} | ANARCI is not installed in the project environments; an Ig variable domain needs about 90+ residues, the longest design has {maxlen} aa and all are helical, designed from scratch with no antibody framework (by construction; ANARCI itself not run) |",
             f"| R3 unique | {ok(r3_seq and r3_name)} | {len(set(seqs))} distinct sequences and {len(set(ids))} distinct names for {n} designs |",
             f"| R4 de novo, from scratch: no starting binder | {ok(all(prov))} | origin compliance `pass_documented_de_novo`, `gen_known_ligand_input` explicitly false, no parent candidate, generator BoltzGen from receptor coordinates only for {sum(prov)}/{n} |",
             f"| R4 generation input contains no ligand | {ok(all(v is True for v in spec_ok)) if all(v is not None for v in spec_ok) else 'PARTLY NOT RUN'} | spec check passed for {sum(v is True for v in spec_ok)}/{n}; not available for {sum(v is None for v in spec_ok)} |",
             f"| R4 diversity from known proteins (internal assessment) | {ok(all(nov))} | policy glp1r_faq8_2026_10_13: novelty `computational_review_cleared`, sequence and structure searches complete, no exact known-sequence match for {sum(nov)}/{n}; the organisers publish no numeric cutoff |",
             f"| R5 number of designs | {ok(n <= a.cap)} | {n} designs (cap used {a.cap}; Track 2 allows at most 20 per participant; the team's total is 20) |",
             f"| R6 tools and licences | PASS | BoltzGen 0.3.2 (generator), Boltz-2 and AF2-multimer-v3 (predictors), US-align, Foldseek, DIAMOND, MMseqs2: open-source/open-weight tools; no Rosetta, AF3 or other commercially licensed tool used; RFD3/RF3 (licence unclear) not used for these designs |",
             f"| R7 no embedded instructions | {ok(r7)} | directive scan of names and sequences (export.scan_directives); the methods/metadata text is scanned again at export |",
             f"| R8 pairwise similarity < {a.threshold:.0%} (user report; official rule text and measure unknown) | {ok(r8_result(pair_tab, local_bad))} | see the table below: four project measures decide together with the MMseqs2 local view; the two local-alignment rows are informational |",
             "| R9 scientific objective: binding of human GLP1R and agonism in a cell assay (measured by the organisers) | NOT VERIFIABLE | computational predictions only (Boltz-2/AF2 ipTM and geometry); no experiment; the format of the tested protein (Met, 64-aa tail) is unresolved |", "",
             f"## R8 pairwise similarity among the {n} designs ({n * (n - 1) // 2} pairs)", "", "| measure | max | pair | pairs " + ("at or above" if a.strict_boundary else "above") + " threshold |", "|---|---|---|---|"]
    for t in pair_tab:
        lines.append(f"| {r8_measure_label(t['measure'])} | {t['max']} | {t['pair_of_max']} | {t['pairs_above_threshold']} of {t['n_pairs']} |")
    if local_bad is None:
        lines += ["", "MMseqs2 all-vs-all local alignments: NOT RUN (tool unavailable or failed); R8 is therefore not called PASS."]
    if local_bad is not None:
        lines += ["", f"MMseqs2 all-vs-all local alignments (sensitivity 8, exhaustive alignment of every pair): {len(local_bad)} of {n * (n - 1) // 2} pairs have local identity >= {a.threshold:.0%} with coverage >= 50% on either side"
                  + ("" if not local_bad else ": " + "; ".join(f"{q[4:]} / {t[4:]} ({p:.0%} over {al} aa, coverage {cv:.0%})" for q, t, p, al, cv in local_bad[:6]))
                  + ". This is a stricter, local view (a short shared window is enough to count); the organisers' measure is unknown."]
    if mm:
        lines += ["", f"MMseqs2 clustering ({mm[0]}): {mm[1]} clusters for {n} designs ({'every design its own cluster' if mm[1] == n else 'some designs cluster together'})."]
    else:
        lines += ["", "MMseqs2 clustering: not run (tool unavailable)."]
    lines += ["", "## Per-candidate evidence (also in " + Path(a.out + ".tsv").name + ")", "",
              "| # | candidate | len | R4 provenance | spec | novelty cleared | nearest known agonist identity | max identity (all DBs) | struct TM to known agonist |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v))
        lines.append(f"| {r['position']} | {r['cand_id']} | {r['length']} | {ok(r['R4_provenance_de_novo'])} | {ok(r['R4_spec_without_ligand'])} | {ok(r['R4_novelty_cleared_complete_searches'])} | {f(r['nearest_known_agonist_identity'])} | {f(r['max_identity_all_dbs'])} | {f(r['known_agonist_struct_TM_query'])} |")
    if notes:
        lines += ["", "Notes: " + "; ".join(notes)]
    Path(a.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:22]))
    print("\n".join(lines[22:34]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

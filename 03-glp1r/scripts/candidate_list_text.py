"""Markdown text of reports/candidate_list_<tag>.md (called by scripts/candidate_list_build.py). Numbers come from the run; the static paragraphs are the project's own wording
(reports/evidence_statement.md, docs/evidence_upgrade_verify.md) with the counts refreshed. No claim about affinity, potency or efficacy of any design is made anywhere."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import cross_model_support as X
from candidate_list import IDENT, TOL

PROJECT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")


def short(c: str) -> str:
    return c[4:] if c.startswith("G1R-") else c


def table(df: pd.DataFrame) -> str:
    return X.md_table(df)


def rng(t: Any, nd: int = 2) -> str:
    return f"{t[0]:.{nd}f}-{t[1]:.{nd}f}" if t else "n/a"


def cls_tag(cset: pd.DataFrame, cid: str) -> str:
    r = cset.loc[cid]
    return f"{short(cid)} (AF2 {r.af2_class[:4]} k={int(r.af2_k)}, B2 {r.b2_class_rederived[:4]})"


NKA_HEADER = "nearest known agonist: local identity (%) over aligned residues (query coverage; E-value)"


def nka_cell(identity, aligned, qcov, evalue) -> str:
    """Nearest-known-agonist cell of the novelty table: the identity of a short local alignment is never shown without its aligned length, query coverage and E-value
    (verifier fix 2026-10-18: '80' for a 5-residue alignment read like an 80 % similarity). Missing identity or length -> empty cell."""
    if identity is None or aligned is None or pd.isna(identity) or pd.isna(aligned):
        return ""
    cov = "" if qcov is None or pd.isna(qcov) else f"cov {float(qcov):.2f}"
    ev = "" if evalue is None or pd.isna(evalue) else f"E {float(evalue):.2g}"
    extra = "; ".join(x for x in (cov, ev) if x)
    return f"{float(identity):.0f}% over {int(aligned)} aa" + (f" ({extra})" if extra else "")


def render(k: dict[str, Any]) -> str:  # noqa: C901
    tag, cand, cset, S, R, order, grid, sym_ids, D, pm = k["tag"], k["cand"], k["cset"], k["S"], k["R"], k["order"], k["grid"], k["cons_ids"], k["D"], k["pm"]
    S_lit, R_cons, asym, lit_bad, pm_lit, Mpools = k["S_lit"], k["R_cons"], k["asym"], k["lit_bad"], k["pm_lit"], k["Mpools"]
    old9, draft15, old_cand, lstats = k["old9"], k["draft15"], k["old_cand"], k["lstats"]
    swap, alt, reserve_ids, ranges, checks = k["swap"], k["alt"], k["reserve_ids"], k["ranges"], k["checks"]
    refs = k["refs"]
    local, Mpool, pos = k["local"], k["Mpool"], k["pos"]                      # Mpool = conservative evaluation (headline)
    nS, nR, nL = len(S), len(R), len(S_lit)
    P = "primary (registered classes)"
    pool_n = len(cand)
    cnt_af2 = cand.af2_class.value_counts().to_dict()
    cnt_b2 = cand.b2_class_rederived.value_counts().to_dict()
    n_el = grid[(P, "cons", "strict")]["n_eligible"]
    gS, gR, gL, gRc = grid[(P, "cons", "strict")], grid[(P, "ref", "registered")], grid[(P, "ref", "strict")], grid[(P, "cons", "registered")]
    sel = cset.loc[S]
    n_sup, n_par = int((sel.af2_class == "supported").sum()), int((sel.af2_class == "partial").sum())
    b2c = sel.b2_class_rederived.value_counts().to_dict()
    k_hist = sel.af2_k.value_counts().sort_index().to_dict()
    weakest = sel.sort_values(["total_support", "rank_position"], ascending=[True, False])
    weak_ids = weakest[weakest.total_support <= 1].index.tolist()
    shortfall = 15 - nS
    sizes = {key: len(g["ids"]) for key, g in grid.items()}
    var_names = list(dict.fromkeys(v for v, _, _ in grid))
    snap_ts = k["snap_time"]
    pose_n = sizes[("pose-only AF2 (criterion 6 dropped)", "cons", "strict")]
    noaf2_n = sizes[("no AF2 filter (all depth-complete)", "cons", "strict")]
    rob_n = sizes[("Boltz-2 robust only (AF2 supported or partial)", "cons", "strict")]
    # members of the primary list that are only AF2 `partial` with k=1 and their Boltz-2 class
    tail = sel[(sel.af2_k == 1)]
    n_new_pool = len(set(cand.cand_id) - set(old_cand.cand_id))
    old9_ids = old9.cand_id.tolist()
    pm_max = {m: float(pm[m].max()) for m in ("union", "union_reverse_order", "global_longer", "ungapped_shorter", "local_shorter", "kmer3_jaccard", "mmseqs_local_identity", "union_cooptimal_max")}
    lit_txt = "; ".join(f"{short(r['a'])} / {short(r['b'])}: union {r['union']:.3f} in list order, {r['union_reverse_order']:.3f} with the arguments swapped, {r['union_cooptimal_max']:.3f} for the highest co-optimal alignment" for r in lit_bad.to_dict("records")) or "none"
    L: list[str] = []
    A = L.append

    A(f"# Candidate list for review, {tag[:4]}-{tag[4:6]}-{tag[6:]} (review draft; not a submission)")
    A("")
    A("Computational support for a binding pose and for an activation-mechanism hypothesis of de novo designs on the active-state GLP1R, from two predictor families. "
      "Nothing here is a measurement of affinity, potency or efficacy, and nothing is experimental evidence. Build: `scripts/candidate_list.py` (rule: `scripts/cross_model_support.py`, "
      "preregistration `reports/cross_model_support.md` P0-P9, unchanged except for the pair boundary of section 1).")
    A("")
    A("## Summary")
    A("")
    A(f"1. **Snapshot** `{k['snap_label']}` taken {snap_ts} (ledger tables ranking.parquet mtime 17:49, candidates.parquet 08:41, predictions.parquet 09:44 EDT; sha256 in `{k['snap_label']}/MANIFEST.txt`). Every number below comes from that snapshot; "
      "wave-P candidates (461, novelty search `runs/20261018_manual_nov001` submitted 18:10 EDT) and the composition arm `prod_ifa_LR` are NOT in it.")
    A(f"2. **Pool** {pool_n} depth-complete, novelty-cleared production candidates (was 162 on 2026-10-16; {n_new_pool} new, 0 dropped): AF2 supported {cnt_af2.get('supported', 0)} / partial {cnt_af2.get('partial', 0)} / divergent {cnt_af2.get('divergent', 0)}; "
      f"Boltz-2 robust {cnt_b2.get('robust', 0)} / partial {cnt_b2.get('partial', 0)} / fragile {cnt_b2.get('fragile', 0)}; {n_el} non-divergent (eligible); MMseqs2 pair list on {lstats['n_novelty_cleared']} novelty-cleared candidates "
      f"({lstats['union']} incompatible local pairs).")
    A(f"3. **Result under the STRICT preregistered rule: {nS} designs** (union identity < 0.40 and MMseqs2 local identity < 0.40 at coverage >= 0.5; exact maximum clique {gS['info'].get('clique_number')}, total support {gS['support']}, "
      f"unique lexicographic optimum: {gS['info'].get('unique')}). The union identity of the reference script depends on the order of its two arguments, so the pair value is evaluated conservatively (highest identity of any co-optimal global alignment, "
      f"which is order-independent); with the reference function in rank order alone the optimum would be {nL} designs, but that list contains {len(lit_bad)} pair(s) that read >= 0.40 when the two sequences are passed in the other order (largest {max(float(lit_bad[['union', 'union_reverse_order']].max().max()), 0):.3f}) and would fail the strict requirements check (section 1). Order: total support, then campaign rank.")
    A(f"4. **15 is {'reached' if nS >= 15 else 'NOT reached'}**: shortfall {max(shortfall, 0)}; the reserve procedure returns {len(reserve_ids)} designs (every other non-divergent candidate conflicts with at least one selected design); "
      f"{len(swap)} {'candidate conflicts' if len(swap) == 1 else 'candidates conflict'} with exactly one selected design (swap options, section 3).")
    A(f"5. **Composition:** AF2 supported {n_sup}, partial {n_par}; AF2 support count k = " + ", ".join(f"{kk}: {vv}" for kk, vv in k_hist.items()) + f"; Boltz-2 robust {b2c.get('robust', 0)}, partial {b2c.get('partial', 0)}, fragile {b2c.get('fragile', 0)}.")
    A("6. **Weakest members:** " + "; ".join(f"{short(c)} (total support {int(cset.loc[c, 'total_support'])}, AF2 k={int(cset.loc[c, 'af2_k'])}, Boltz-2 {cset.loc[c, 'b2_class_rederived']}, ipSAE(min) 6X18 mature {('n/a' if pd.isna(cset.loc[c, 'af2_6X18_mature_ipsae']) else format(cset.loc[c, 'af2_6X18_mature_ipsae'], '.3f'))})" for c in weakest.index[:3]) +
      f". {len(tail)} of {nS} members are supported in only one of four AF2 conditions, and for {int((D.act_af2_tip_contact_fraction == 0).sum())} of {nS} members AF2 does not place the N-terminal segment at the activation-core receptor residues at all (tip contact fraction 0 at 6X18 mature).")
    A(f"7. **Missing for 15:** {max(shortfall, 0)} more mutually dissimilar non-divergent designs. Options: (a) wait for the wave-P / `prod_ifa_LR` candidates and re-run (command in section 8); (b) adopt the pose-only AF2 rule ({pose_n} designs, of which {int(sum(cset.loc[c, 'af2_class'] != 'divergent' for c in grid[('pose-only AF2 (criterion 6 dropped)', 'cons', 'strict')]['ids']))} are non-divergent under the registered classes; section 5; a policy decision, not made here); "
      f"(c) admit divergent designs ({noaf2_n} designs, not recommended); (d) a weaker pair boundary is excluded by the recorded boundary convention. Teammates' sequences can only reduce the list further.")
    A(f"8. **Sensitivity (headline evaluation, strict boundary):** primary {nS}; pose-only {pose_n}; no AF2 filter {noaf2_n}; Boltz-2 robust only {rob_n}. **Rule as registered (reference function in rank order, boundary <= 0.40):** primary {nR}, "
      f"pose-only {sizes[('pose-only AF2 (criterion 6 dropped)', 'ref', 'registered')]}, no AF2 filter {sizes[('no AF2 filter (all depth-complete)', 'ref', 'registered')]}, robust only {sizes[('Boltz-2 robust only (AF2 supported or partial)', 'ref', 'registered')]}. "
      f"The headline list shares {len(set(S) & set(R))} designs with the as-registered list and {len(set(S) & set(old9_ids))} with the 2026-10-16 nine.")
    A(f"9. **Pairs of the headline list** ({k['n_pairs']} pairs), maximum values: union identity {pm_max['union']:.3f} (swapped arguments {pm_max['union_reverse_order']:.3f}; highest co-optimal alignment {pm_max['union_cooptimal_max']:.3f}), global/longer {pm_max['global_longer']:.3f}, "
      f"ungapped/shorter {pm_max['ungapped_shorter']:.3f}, local/shorter {pm_max['local_shorter']:.3f}, 3-mer Jaccard {pm_max['kmer3_jaccard']:.3f}, MMseqs2 local (coverage >= 0.5) {pm_max['mmseqs_local_identity']:.3f}. "
      f"Requirements check with the strict boundary: `reports/requirements_check_candidate_list_{tag}.md`.")
    A("10. **Limits:** all predictions use active-state receptor models with a forced receptor-only template; Boltz-2 shares the model family of the generator; the terminal format of the assay protein is unresolved and the exploratory-format switch stays OFF; "
      "`reports/candidate_list_" + tag + ".csv` is a review draft, not a submission; novelty status is an internal assessment under policy `glp1r_faq8_2026_10_13`, not organiser approval.")
    A("")

    # ---------------------------------------------------------------- 1
    A("## 1. Snapshot, pool and the pair rule")
    A("")
    A(f"* **Snapshot:** `{k['snap_label']}` ({snap_ts}). sha256: " + ", ".join(f"{n.split('.')[0]} `{h[:12]}`" for n, h in k["sums"].items() if n.endswith(".parquet")) + ". "
      + (f"The three tables have the same sha256 as the verifier's copy of 16:50 EDT (`tmp/evup_verify/live/`): {'yes' if k.get('same_as_verifier') else 'no' if k.get('same_as_verifier') is False else 'not compared'}. ")
      + "The configs used (geometry.yaml, predictor_criteria.yaml) are the snapshot copies (hashes in the manifest).")
    A(f"* **Pool** (preregistered, P2): `rank_status == gated_in`, production stage, `rank_evidence_depth == complete`, `nov_eligibility_review == computational_review_cleared` -> {pool_n} candidates; all have the four applicable AF2 rows and all six criteria "
      f"({int(cand.af2_n_missing_values.sum())} missing values). The Boltz-2 part reproduces the ledger's stored scenario counts and classes: {len(k['cross']['scenario_count_mismatches'])} mismatching counts, {len(k['cross']['class_mismatches'])} mismatching classes.")
    A("* **Unchanged from the registered rule:** AF2 support count k (six criteria in four conditions) and class (supported k>=3, partial k=1-2, divergent k=0; divergent excluded); Boltz-2 class from the ranker's scenario rule; total support s = Boltz-2 weight (robust 2, partial 1, fragile 0) + k; "
      "the exact lexicographic maximum of (number of designs up to 15, total support, campaign rank, deterministic tie-break); order of the list = total support, then campaign rank. No threshold or class rule was changed.")
    A("* **Boundary convention adopted on 2026-10-18:** the project uses the strict interpretation of 'below 40 percent'. A pair is therefore INCOMPATIBLE if its union identity "
      "(`scripts/pair_identity_reference.py`: maximum of the global-alignment identity over the longer sequence and the ungapped best-offset identity over the shorter sequence) is >= 0.40, so that exactly 0.400 is NOT compatible (numerical tolerance 1e-9); "
      "or if an MMseqs2 local alignment has identity >= 0.40 and coverage >= 0.5 on either side. The registered rule (P7) treated exactly 0.400 as compatible for the union identity.")
    A(f"* **Evaluation of the union identity (a defect of the reference measure found in this build, not a change of threshold):** the reference function returns one of several co-optimal alignments and the result depends on the order of its two arguments. "
      f"Among the {asym['pairs_eligible']} pairs of the {n_el} eligible candidates {asym['order_dependent_values']} have different values for (a, b) and (b, a), and for {asym['strict_verdict_flips_with_order']} of them the strict verdict flips with the order "
      f"({asym['rank_order_passes_swapped_fails']} pass in rank order and fail when swapped, {asym['rank_order_fails_swapped_passes']} the other way round); the 2026-10-16 pipeline put the sequence with the smaller campaign rank position (the better-ranked one) first, and in {asym['rank_order_lower_than_swapped']} of the pairs that order gives the lower value. "
      f"The literal strict rule with that evaluation gives {nL} designs, and that list contains: {lit_txt}. A list that passes the strict reading in one argument order and fails it in the other is not a list that satisfies 'below 40 percent' under your strictest reading, "
      f"so the headline evaluates every pair conservatively: union identity = max(highest identity of any co-optimal global alignment, ungapped best-offset identity), which is independent of the argument order and of alignment ties and is never lower than the reference value. "
      f"This costs {max(nL - nS, 0)} design(s) against the literal list; both lists are reported (sections 4.3 and 5).")
    A(f"* **MMseqs2 local view:** the registered call (`easy-search -s 8`, prefilter) lists {lstats['registered']} pairs among {lstats['n_novelty_cleared']} novelty-cleared candidates; the exhaustive call (every pair aligned, added by the verifier) lists {lstats['exhaustive']}; "
      f"registered is a subset of exhaustive: {lstats['registered_subset_of_exhaustive']}; the union used here has {lstats['union']} pairs.")
    A(f"* **Reproduction with the machinery of `scripts/cross_model_support.py` in sandbox roots:** `--pair-boundary strict --pair-measure conservative --local-mode union` gives the same {nS} designs as this report's own call of the same functions (equal sets: {checks['headline_equals_sandbox']}); "
      f"`--pair-boundary strict --pair-measure reference` gives {checks['strict_reference_n']} designs (equal: {checks['strict_reference_equals_sandbox']}); the defaults (`--pair-boundary registered`, reference measure) give {checks['registered_n']} designs, the rule as registered (equal: {checks['registered_equals_sandbox']}). "
      "The defaults of the script are unchanged.")
    A("")

    # ---------------------------------------------------------------- 2
    A(f"## 2. Selected designs (strict pair rule): {nS} designs, ordered by total support then campaign rank")
    A("")
    t = pd.DataFrame({"#": D.position, "design": D.cand_id.map(short), "len": D.length, "family": D.family, "campaign rank": D.rank_position,
                      "Boltz-2 ipTM (6X18 mature)": D.b2_iptm_6X18_mature.map(lambda v: f"{v:.3f}"),
                      "Boltz-2 class (scenarios holding of 4; pass counts mature / Met / tag / tag+Met)": [f"{r.b2_class} ({r.b2_B}/4; {r.b2_mature} / {r.b2_met_extended} / {r.b2_tag} / {r.b2_tag_met})" for r in D.itertuples()],
                      "AF2 class (k of 4; pose-only k)": [f"{r.af2_class} (k={r.af2_k}; {r.af2_k_pose_only})" for r in D.itertuples()],
                      "AF2 ipTM / ipSAE(min) (6X18 mature)": [f"{r.af2_6X18_mature_iptm:.3f} / {'n/a' if pd.isna(r.af2_6X18_mature_ipsae_min) else f'{r.af2_6X18_mature_ipsae_min:.3f}'}" for r in D.itertuples()],
                      "total support": D.total_support})
    A(table(t))
    A("")
    A("Classes are agreement of predicted complexes with descriptive pose criteria (`supported`/`robust` do not mean function; control GLP-1(9-36)NH2 also passes them). Boltz-2 pass counts are replicates on the principal receptor construct (3 receptor models x seeds); "
      "AF2 is the independent predictor family (receptor-only template, 4 conditions: 6X18 and 7KI0 x mature and Met-extended).")
    A("")
    A("### 2.1 Sequences (canonical letters, as stored in the ledger; the same sequences are in the CSV)")
    A("")
    A(table(pd.DataFrame({"#": D.position, "name": D.cand_id, "length": D.length, "sequence": D.sequence})))
    A("")
    A("### 2.2 Template dependence (soft arm) and activation-mechanism descriptors")
    A("")
    A("Template-dependence labels come from `reports/template_dependence_candidates.tsv` (Boltz-2, receptor models 6X18_active and 7KI0_active, soft arm; the share of retained poses in the soft arm and in the forced reference arm is given). "
      "**Caveat (reports/template_dependence.md 14.7):** `TEMPLATE_INDEPENDENT_POSE` means independence from the flat-bottom enforcement only; in the soft arm the template is still an input and the receptor stays in the active conformer. "
      "It is not independence from the active-state receptor, not evidence for binding strength and not evidence of activation. That experiment covered only the 15 designs of the old draft; for all other designs the label is 'not evaluated'.")
    A("")
    A(f"Activation descriptors are computed with the functions of `scripts/activation_discrimination.py` on the snapshot (Boltz-2 and AF2, receptor 6X18_active, scenario `mature`; median over the stored structures). Control ranges (structure level, Boltz-2 6X18 mature): "
      f"tip depth of residues 1-3 (A) full agonists {rng(ranges['boltz2']['F1']['F'])}, GLP-1(9-36)NH2 {rng(ranges['boltz2']['F1']['P'])}, exendin(9-39) {rng(ranges['boltz2']['F1']['A'])}; tip contact fraction full {rng(ranges['boltz2']['F2']['F'])}, "
      f"partial {rng(ranges['boltz2']['F2']['P'])}, antagonist {rng(ranges['boltz2']['F2']['A'])}. AF2 saved-structure references (min-max over four conditions): ipSAE(min) full {rng(refs['full_agonist']['ipsae'])}, partial {rng(refs['partial_agonist']['ipsae'])}, antagonist {rng(refs['antagonist']['ipsae'])}; "
      f"depth full {rng(refs['full_agonist']['depth'], 1)}, partial {rng(refs['partial_agonist']['depth'], 1)}, antagonist {rng(refs['antagonist']['depth'], 1)} A. These are descriptive ranges of one to three control sequences; they are not thresholds, and the control full-versus-partial separation is a register effect of the truncated ligand (`reports/activation_discrimination.md`).")
    A("")
    t = pd.DataFrame({"#": D.position, "design": D.cand_id.map(short), "template-dependence soft, 6X18": D.td_soft_6X18, "template-dependence soft, 7KI0": D.td_soft_7KI0,
                      "Boltz-2 tip depth res 1-3 (A) [position]": [f"{r.act_b2_tip_depth_res1to3_A:.2f} [{r.act_b2_tip_depth_label}]" if pd.notna(r.act_b2_tip_depth_res1to3_A) else "" for r in D.itertuples()],
                      "Boltz-2 tip contact fraction [position]": [f"{r.act_b2_tip_contact_fraction:.2f} [{r.act_b2_tip_contact_label}]" if pd.notna(r.act_b2_tip_contact_fraction) else "" for r in D.itertuples()],
                      "AF2 tip depth res 1-3 (A)": [f"{r.act_af2_tip_depth_res1to3_A:.2f}" if pd.notna(r.act_af2_tip_depth_res1to3_A) else "" for r in D.itertuples()],
                      "AF2 tip contact fraction": [f"{r.act_af2_tip_contact_fraction:.2f}" if pd.notna(r.act_af2_tip_contact_fraction) else "" for r in D.itertuples()]})
    A(table(t))
    A("")
    A("An AF2 tip contact fraction of 0 means that AF2 does not place the N-terminal segment at the activation-core receptor residues (a disagreement between the predictor families, flagged; it enters no class beyond the criteria that are part of k).")
    A("")
    A("### 2.3 Novelty (internal assessment) and developability flags")
    A("")
    A(f"Novelty is the internal assessment under policy `{D.novelty_policy.iloc[0]}` (FAQ 8; no published numeric cutoffs), computed by the rule-based screen on 2026-10-14 for these candidates: it is NOT organiser approval. "
      "Developability flags are sequence-level liabilities (non-exempt; N-terminal DPP-4-type motifs are informational for the `mature` scenario) and do not enter any class. "
      "Reading the two identity columns: the first is the identity of the best SIGNIFICANT hit in any database, so 0 means that no significant hit exists (status `complete_no_significant_match`), not 0 % identity; "
      "the second is the identity of the best short local alignment to a known GLP1R agonist, whose aligned length and E-value are given: high percentages from short alignments (5 to 20 residues) with E-values of 0.01 or more can arise by chance between short helical sequences of similar composition; they are listed for transparency, not as a similarity claim in either direction.")
    A("")
    t = pd.DataFrame({"#": D.position, "design": D.cand_id.map(short), "novelty status": D.novelty_status, "origin": D.novelty_origin, "sequence / structure search": [f"{r.novelty_seq_search} / {r.novelty_struct_search}" for r in D.itertuples()],
                      "identity of best significant hit, all DBs (%; 0 = none)": D.novelty_max_identity_all_dbs.map(lambda v: f"{v:.0f}" if pd.notna(v) else ""),
                      NKA_HEADER: [nka_cell(r.novelty_nearest_known_agonist_identity, r.novelty_nearest_known_agonist_aligned_residues, r.novelty_nearest_known_agonist_query_coverage,
                                            r.novelty_nearest_known_agonist_evalue) for r in D.itertuples()],
                      "struct. TM to known agonist": D.novelty_struct_tm_known_agonist.map(lambda v: f"{v:.2f}" if pd.notna(v) else ""),
                      "dev H/M/L": [f"{r.dev_n_high}/{r.dev_n_medium}/{r.dev_n_low}" for r in D.itertuples()], "dev flags": D.dev_summary, "unpaired Cys / N-glyc sites": [f"{r.dev_unpaired_cys} / {r.dev_nglyc_sites}" for r in D.itertuples()]})
    A(table(t))
    A("")
    A("### 2.4 Pairs: maximum value of each design against the other selected designs, under all measures")
    A("")
    cols = ["union", "union_reverse_order", "global_longer", "ungapped_shorter", "local_shorter", "kmer3_jaccard", "mmseqs_local_identity", "union_cooptimal_max"]
    lab = {"union": "union (reference, list order)", "union_reverse_order": "union (swapped arguments)", "global_longer": "global / longer", "ungapped_shorter": "ungapped / shorter", "local_shorter": "local / shorter", "kmer3_jaccard": "3-mer Jaccard",
           "mmseqs_local_identity": "MMseqs2 local id. (cov >= 0.5)", "union_cooptimal_max": "union, highest co-optimal alignment"}
    t = pd.DataFrame({"#": D.position, "design": D.cand_id.map(short), **{lab[m]: D[f"max_{m}_to_other_selected"].map(lambda v: f"{v:.3f}") for m in cols}})
    mx = {"#": "", "design": "**maximum over all pairs**", **{lab[m]: f"**{pm_max[m]:.3f}**" for m in cols}}
    t = pd.concat([t, pd.DataFrame([mx])], ignore_index=True)
    A(table(t))
    A("")
    ab = k["at_or_above"]
    A(f"Pairs at or above 0.40 in the list ({k['n_pairs']} pairs): union {ab['union']} (swapped arguments {ab['union_reverse_order']}), global/longer {ab['global_longer']}, ungapped/shorter {ab['ungapped_shorter']}, local/shorter {ab['local_shorter']}, 3-mer Jaccard {ab['kmer3_jaccard']}, "
      f"MMseqs2 local pairs with coverage >= 0.5 and identity >= 0.40: {k['mm_rule_pairs']}; with the highest co-optimal global alignment in place of the one Biopython returns: {ab['union_cooptimal_max']}. "
      "The 'local' alignment identity over aligned columns is degenerate (short exact windows) and is listed only in the requirements check. "
      "The union identity of the reference script depends on the argument order and on which co-optimal alignment is returned (open item Q3 of `docs/evidence_upgrade_verify.md`); the headline list was selected so that the last column, the conservative evaluation, is below 0.40 for every pair.")
    A("")

    # ---------------------------------------------------------------- 3 reserve
    A("## 3. Reserve and alternatives")
    A("")
    A(f"* **Reserve by the registered procedure** (best compatible set of eligible candidates that conflict with no selected design, up to 10): {len(reserve_ids)} designs" + ("" if reserve_ids else " (empty: every other eligible candidate conflicts with at least one selected design)") + ".")
    A(f"* **Single-swap options** (eligible, non-divergent candidates that conflict with exactly one selected design; they can replace that member, keeping {nS} designs; `delta` = change in total support if swapped): {len(swap)} candidates"
      + (". Top 15 by total support:" if len(swap) else "."))
    A("")
    if len(swap):
        t = swap.head(15).copy()
        t["cand_id"] = t.cand_id.map(short)
        A(table(t[["cand_id", "rank_position", "length", "af2_class", "af2_k", "boltz2_class", "total_support", "replaces", "delta_support_if_swapped", "conflicts_with"]].rename(columns={
            "cand_id": "candidate", "rank_position": "rank", "af2_class": "AF2 class", "af2_k": "AF2 k", "boltz2_class": "Boltz-2 class", "total_support": "total support", "replaces": "replaces",
            "delta_support_if_swapped": "delta", "conflicts_with": "conflict (value)"})))
        A("")
        A("Full table with all dossier columns: `reports/candidate_list_" + tag + "_evidence.tsv` (rows with list = single_swap_option).")
        A("")
    A("* **Best alternatives with the fewest conflicts** (all eligible non-selected candidates, sorted by number of conflicts, then total support):")
    A("")
    t = alt.copy()
    t["cand_id"] = t.cand_id.map(short)
    A(table(t[["cand_id", "rank_position", "af2_class", "af2_k", "boltz2_class", "total_support", "n_conflicts", "conflicts_with"]].rename(columns={
        "cand_id": "candidate", "rank_position": "rank", "af2_class": "AF2 class", "af2_k": "AF2 k", "boltz2_class": "Boltz-2 class", "total_support": "total support", "n_conflicts": "# conflicts", "conflicts_with": "conflicts with (value)"})))
    A("")

    # ---------------------------------------------------------------- 4 comparison
    A("## 4. Comparison with the old draft of 15 and with the revised nine of 2026-10-16")
    A("")
    sS = set(S)

    def conflicts_vs(cid: str, against: list[str]) -> str:
        out = []
        for q in against:
            if q == cid:
                continue
            u = float(Mpool[pos[cid], pos[q]])
            loc = frozenset((cid, q)) in local
            if X.pair_incompatible_by_identity(u, True) or loc:
                rv = float(Mpools["ref"][pos[cid], pos[q]])
                at = f" [reference function {rv:.3f}]" if abs(rv - float(u)) > 1e-9 else ""
                out.append(f"{short(q)} (" + (f"union {u:.3f}" if X.pair_incompatible_by_identity(u, True) else "") + (" + " if X.pair_incompatible_by_identity(u, True) and loc else "") + ("MMseqs2 local" if loc else "") + f"{at})")
        return "; ".join(out) or "none"

    A("### 4.1 Old draft of 15 (`reports/draft_submission_15.csv`)")
    A("")
    rows = []
    for i, cid in enumerate(draft15, 1):
        r = cset.loc[cid] if cid in cset.index else None
        if r is None:
            rows.append({"draft #": i, "design": short(cid), "status now": "not in the pool", "AF2 class (k)": "", "Boltz-2 class": "", "reason": "not in the current pool"})
            continue
        if cid in sS:
            why = "in the strict list"
        elif r.af2_class == "divergent":
            why = f"AF2 divergent (k=0; pose-only k={int(r.af2_k_pose_only)})"
        else:
            why = "outside the maximum compatible set: " + conflicts_vs(cid, S)
        rows.append({"draft #": i, "design": short(cid), "status now": "in" if cid in sS else "out", "AF2 class (k)": f"{r.af2_class} ({int(r.af2_k)})", "Boltz-2 class": r.b2_class_rederived, "reason": why})
    A(table(pd.DataFrame(rows)))
    A("")
    dr_in = [c for c in draft15 if c in sS]
    A(f"{len(dr_in)} of 15 draft designs are in the strict list ({', '.join(short(c) for c in dr_in)}); {sum(cset.loc[c, 'af2_class'] == 'divergent' for c in draft15 if c in cset.index)} of the draft are AF2 divergent.")
    A("")
    A("### 4.2 Revised nine of 2026-10-16 (`reports/revised_draft_selection.tsv`, ledger snapshot 17:08 EDT of 2026-10-16, boundary <= 0.40)")
    A("")
    rows = []
    for cid in old9_ids:
        r = cset.loc[cid]
        if cid in sS:
            why = "stays"
        else:
            why = f"AF2 {r.af2_class} k={int(r.af2_k)}, Boltz-2 {r.b2_class_rederived}; conflicts with strict-list members: " + conflicts_vs(cid, S)
        in_reg = "yes" if cid in R else "no"
        rows.append({"design": short(cid), "in strict list": "yes" if cid in sS else "no", "in as-registered list (reference / <= 0.40)": in_reg, "now (AF2 / Boltz-2)": f"{r.af2_class} k={int(r.af2_k)} / {r.b2_class_rederived}", "reason": why})
    A(table(pd.DataFrame(rows)))
    A("")
    entered = [c for c in S if c not in old9_ids]
    rows = []
    for cid in entered:
        r = cset.loc[cid]
        was = old_cand[old_cand.cand_id == cid]
        was_txt = "new to the pool since 2026-10-16" if was.empty else f"in the 2026-10-16 pool (AF2 {was.iloc[0].af2_class}, k={int(was.iloc[0].af2_k)}; Boltz-2 {was.iloc[0].b2_class_rederived}); not in its nine"
        rows.append({"enters": short(cid), "AF2 / Boltz-2 now": f"{r.af2_class} k={int(r.af2_k)} / {r.b2_class_rederived}", "total support": int(r.total_support), "campaign rank": int(r.rank_position), "before": was_txt})
    A(f"Entered ({len(entered)}), left ({len([c for c in old9_ids if c not in sS])}), stayed ({len([c for c in old9_ids if c in sS])}):")
    A("")
    A(table(pd.DataFrame(rows)))
    A("")
    # boundary effect on the old nine
    old_pairs = []
    for i in range(len(old9_ids)):
        for j in range(i + 1, len(old9_ids)):
            u = float(Mpools["ref"][pos[old9_ids[i]], pos[old9_ids[j]]])
            if abs(u - IDENT) < TOL:
                old_pairs.append((old9_ids[i], old9_ids[j]))
    A(f"Effect of the strict boundary on the old nine: {len(old_pairs)} of its 36 pairs sit at a union identity of exactly 0.400 ({'; '.join(short(a) + ' / ' + short(b) for a, b in old_pairs)}); "
      "they are compatible under the registered rule and incompatible under the strict reading. Effect of the ledger state: the same registered rule on this snapshot gives " + f"{nR} designs (section 5), and the size-first rule prefers a larger set to the old nine.")
    A("")
    only_s = [c for c in S if c not in R]
    only_r = [c for c in R if c not in sS]
    A(f"### 4.3 Headline list versus the literal strict list and versus the rule as registered")
    A("")
    A(f"Rule as registered (reference function in rank order, boundary <= 0.40): {nR} designs, total support {gR['support']}. Only in the headline list ({len(only_s)}): {', '.join(cls_tag(cset, c) for c in only_s) or 'none'}. "
      f"Only in the as-registered list ({len(only_r)}): {', '.join(cls_tag(cset, c) for c in only_r) or 'none'}. Shared: {len(set(S) & set(R))}.")
    A("")
    ol = [c for c in S_lit if c not in S]
    ol2 = [c for c in S if c not in S_lit]
    A(f"Literal strict list (reference function in rank order, boundary < 0.40): {nL} designs, total support {gL['support']}; shared with the headline list: {len(set(S) & set(S_lit))}. Only in the literal list ({len(ol)}): {', '.join(cls_tag(cset, c) for c in ol) or 'none'}. "
      f"Only in the headline list ({len(ol2)}): {', '.join(cls_tag(cset, c) for c in ol2) or 'none'}. Pairs of the literal list that read >= 0.40 in the other argument order or under the highest co-optimal alignment: {lit_txt}.")
    A("")

    # ---------------------------------------------------------------- 5 sensitivity
    A("## 5. Sensitivity analyses (reported, not the headline)")
    A("")
    A("Same lexicographic optimisation with the stated change. Two axes: the evaluation of the union identity (conservative = headline; reference function in rank order = as in the 2026-10-16 pipeline) and the boundary (strict < 0.40 = the recorded convention; <= 0.40 = as registered). "
      "The headline is the first row, first numeric column; the cell 'reference / <= 0.40' is the rule exactly as registered.")
    A("")
    rows = []
    for v in var_names:
        g1, g2, g3, g4 = grid[(v, "cons", "strict")], grid[(v, "cons", "registered")], grid[(v, "ref", "strict")], grid[(v, "ref", "registered")]
        rows.append({"variant": v, "eligible": g1["n_eligible"], "HEADLINE conservative / strict: designs (support)": f"{len(g1['ids'])} ({g1['support']})", "conservative / <= 0.40": f"{len(g2['ids'])} ({g2['support']})",
                     "reference / strict (literal)": f"{len(g3['ids'])} ({g3['support']})", "reference / <= 0.40 (as registered)": f"{len(g4['ids'])} ({g4['support']})",
                     "members also in the headline list": len(set(g1["ids"]) & sS), "members non-divergent (AF2 k >= 1)": int(sum(cset.loc[c, "af2_class"] != "divergent" for c in g1["ids"]))})
    rows.append({"variant": P + ", reference function with the larger of both argument orders", "eligible": n_el, "HEADLINE conservative / strict: designs (support)": "", "conservative / <= 0.40": "",
                 "reference / strict (literal)": f"{len(sym_ids)} ({int(cset.loc[sym_ids, 'total_support'].sum())})", "reference / <= 0.40 (as registered)": "", "members also in the headline list": len(set(sym_ids) & sS),
                 "members non-divergent (AF2 k >= 1)": len(sym_ids)})
    A(table(pd.DataFrame(rows)))
    A("")
    A("Variants: *pose-only AF2* drops the severe-overlap criterion from the AF2 support count (pre-declared P8-1; AF2 candidate structures carry more collisions than matched controls, and the criterion labels two known agonists, oxyntomodulin and exendin-P5, divergent); "
      "*no AF2 filter* admits divergent designs (such a list includes designs whose AF2 pose fails); *Boltz-2 robust only* restricts the eligible set to Boltz-2 class robust. Cells show number of designs (total support). "
      "In the pose-only and no-AF2-filter variants the optimum is capped at 15; the support of the pose-only variant is its own (pose-only AF2 count + Boltz-2 weight), and the member tags below always show the registered AF2 class and k.")
    A("")
    A("Members (short ids; tag = AF2 class and k / Boltz-2 class; `*` = also in the headline list):")
    A("")
    def members(ids_):
        return ", ".join(f"{'*' if c in sS else ''}{short(c)} [{cset.loc[c, 'af2_class'][:4]} {int(cset.loc[c, 'af2_k'])}/{cset.loc[c, 'b2_class_rederived'][:4]}]" for c in sorted(ids_, key=lambda c: (-int(cset.loc[c, 'total_support']), int(cset.loc[c, 'rank_position']))))
    for v in var_names:
        A(f"* **{v}, headline evaluation (conservative / strict)** ({len(grid[(v, 'cons', 'strict')]['ids'])}): " + members(grid[(v, 'cons', 'strict')]['ids']))
        A(f"* **{v}, rule as registered (reference / <= 0.40)** ({len(grid[(v, 'ref', 'registered')]['ids'])}): " + members(grid[(v, 'ref', 'registered')]['ids']))
    A(f"* **{P}, literal strict (reference / strict)** ({nL}): " + members(S_lit))
    A(f"* **{P}, conservative / <= 0.40** ({len(R_cons)}): " + members(R_cons))
    A(f"* **{P}, reference function with the larger of both argument orders / strict** ({len(sym_ids)}): " + members(sym_ids))
    A("")
    A(f"Sandbox cross-check (`scripts/cross_model_support.py select --pair-boundary strict --pair-measure conservative`, pre-declared P8 variants and the two non-preregistered completion options): " + "; ".join(f"{kk}: {vv}" for kk, vv in checks["sandbox_sensitivity_sizes_headline"].items()) + ".")
    A("")

    # ---------------------------------------------------------------- 6 evidence statement
    A("## 6. Evidence statement (wording of `reports/evidence_statement.md`, counts refreshed)")
    A("")
    ev = (PROJECT / "reports/evidence_statement.md").read_text()
    para = ev.split("## 1. Paragraph for the methods text")[1].split("## 2.")[0].strip()
    lim = ev.split("## 2. What the evidence does not support")[1].split("## 3.")[0].strip()
    lim_bul = [ln.replace("a receptor model that is already in the active conformation", "a receptor model that is given to the predictor in the active conformation") for ln in lim.splitlines() if ln.startswith("* ")]
    A("**Paragraph for the methods text (unchanged wording; it is for use only if a list is eventually submitted by the team):**")
    A("")
    A("> " + para.replace("\n", " "))
    A("")
    A("**What the evidence does not support (unchanged):**")
    A("")
    for ln in lim_bul:
        A(ln)
    A("")
    A("**Limits to state alongside (refreshed for this list):**")
    A("")
    A(f"* Control-derived numbers rest on three full-agonist control sequences (two effectively independent), one weak/partial agonist, one antagonist and four shuffled decoys; the native complexes of the controls are in the training data of both predictors and the receptor template is forced, so control agreement is an optimistic reference. The AF2 overlap limits (7, 4, 6, 7) have wide bootstrap intervals and are conventions with provenance, not validated thresholds.")
    A("* The four AF2 conditions are not independent replications (one deterministic run per condition, two receptor models, two scenarios of one sequence), and Boltz-2 belongs to the model family of the BoltzGen generator; a support count of four is a consistency statement, not four confirmations of anything.")
    A("* AF2 candidate structures carry more severe overlaps than matched control structures; the collision criterion is part of the support definition as preregistered, but it labels oxyntomodulin and exendin-P5 divergent on the collision count alone, so the support class is a selection aid and not a classifier of function.")
    A(f"* In this list of {nS} designs: {n_sup} AF2 `supported`, {n_par} AF2 `partial`; Boltz-2 `robust` {b2c.get('robust', 0)}, `partial` {b2c.get('partial', 0)}, `fragile` {b2c.get('fragile', 0)}; {len(tail)} are supported in only one of four AF2 conditions. "
      f"The strict pair rule and the collision criterion allow no more than {nS} non-divergent, mutually dissimilar designs in this snapshot; none of them has experimental support.")
    A("* The template-dependence labels (section 2.2) exist only for designs that were part of the 15-design draft; `TEMPLATE_INDEPENDENT_POSE` is independence from the flat-bottom enforcement only.")
    A("* The pair rule is a user-directed strict reading of a rule whose official measure and threshold are not public; teammates' sequences are not included, so the list is dissimilar among this campaign's sequences only.")
    A("")

    # ---------------------------------------------------------------- 7 policy items
    A("## 7. Open policy items and recommendations (nothing decided or logged here)")
    A("")
    pose_ids = grid[("pose-only AF2 (criterion 6 dropped)", "cons", "strict")]["ids"]
    import itertools as _it
    _sh = []
    for _a, _b in _it.combinations(order, 2):
        _sa, _sb = cset.loc[_a, "sequence"], cset.loc[_b, "sequence"]
        _sh.append(X.cooptimal_max_identity(_sa, _sb) * max(len(_sa), len(_sb)) / min(len(_sa), len(_sb)))
    _SHORTER_NOTE = f"{sum(v >= 0.40 for v in _sh)} of the {len(_sh)} pairs of the headline list would read >= 0.40 (maximum {max(_sh):.2f}); lists of designs with this low-complexity composition cannot avoid that"
    pol = [
        ("Q1 AF2 collision criterion", f"It makes {int(((cand.af2_k == 0) & (cand.af2_k_pose_only == 4)).sum())} of {cnt_af2.get('divergent', 0)} divergent candidates divergent on collisions alone and labels two known agonists divergent; the selection is sensitive to its control-derived limits (3 control sequences). Pose-only gives {pose_n} designs under the strict boundary, of which {int(sum(cset.loc[c, 'af2_class'] != 'divergent' for c in grid[('pose-only AF2 (criterion 6 dropped)', 'cons', 'strict')]['ids']))} are non-divergent under the registered classes.",
         "The registered primary analysis retains the collision criterion. A change to this criterion requires a dated decision before evaluating subsequent candidates."),
        ("Q2 Pair boundary", "Resolved by the recorded convention: strict (< 0.40, exactly 0.400 incompatible). Four of the 36 pairs of the 2026-10-16 nine sat exactly at 0.400.", "The registered-boundary column is retained for sensitivity analysis."),
        ("Q3 Argument-order and alignment-tie dependence of the union identity", f"The reference function gives different values for (a, b) and (b, a) in {asym['order_dependent_values']} of {asym['pairs_eligible']} eligible pairs and flips the strict verdict in {asym['strict_verdict_flips_with_order']} ({asym['rank_order_passes_swapped_fails']} pass in rank order and fail swapped); the 2026-10-16 pipeline put the better-ranked sequence first. The literal strict list ({nL} designs) contains a pair that fails when evaluated the other way round; the headline list passes by construction (largest pair value {pm_max['union_cooptimal_max']:.3f}). For information, not part of the rule: if the organisers' measure were a global alignment identity normalised by the SHORTER sequence, " + _SHORTER_NOTE + " (the project rule normalises by the longer sequence; the ungapped/shorter, local/shorter and MMseqs2 local views of section 2.4 stay below 0.40).",
         "Keep the conservative evaluation as the headline (it is what 'strictest reading' means for an order-dependent measure) and document the tie-breaking rule in `scripts/pair_identity_reference.py` (symmetric, defined tie rule) once the organisers' measure is known."),
        ("Q4 Which ledger state", f"This list is the snapshot of {snap_ts}. It excludes the wave-P candidates (novelty search submitted 18:10 EDT) and `prod_ifa_LR`.", "Re-run the command in section 8 once the novelty results are merged; do not freeze a list before that. The final selection still requires dedicated clustering, merge, rank and a complete novelty result for every member (`docs/FINAL_RUNBOOK.md`)."),
        ("Q5 Weak tail", f"{len(weak_ids)} {'member has' if len(weak_ids) == 1 else 'members have'} total support 1 or lower and {len(tail)} of {nS} are supported in one AF2 condition only; the preregistered rule maximises the number of designs first.", "Do not pad towards 15 with divergent or fragile designs. For the final list consider a support-first rule only as a clearly labelled, pre-declared alternative; for now use the swap table to replace the weakest members if better compatible candidates appear."),
        ("Q6 Teammates' sequences", "Not available; every list is dissimilar among this campaign's sequences only.", "Please provide the teammates' sequences (name, sequence). The pair rule must then be applied between all 20 sequences, which can only shorten this list; the same check is required for external team sequences. `scripts/candidate_list.py` has no input for external sequences yet (it would have to drop every candidate that conflicts with a teammate sequence before the selection); that option is not implemented."),
        ("Q7 Activation descriptors", "Descriptive only; no field is a validated predictor of activation (n = 3 full agonists, 1 partial, 1 antagonist; register effect of the truncated partial agonist).", "Log the proposal to describe them as pocket-engagement and contact-pattern descriptors with no threshold; report an AF2 tip fraction of 0 as a flagged disagreement between predictor families."),
        ("Q8 Template-dependence label", "The soft-arm label `TEMPLATE_INDEPENDENT_POSE` is independence from the flat-bottom enforcement only; it exists for the 15 old-draft designs only.", "Annotate it as in section 2.2; run the soft arm for the new list members only if it is needed as a descriptive column (it needs GPU time, to be requested and approved separately)."),
        ("Format and switch", "The terminal format of the assay protein is unresolved (Met, tag, tail); the exploratory-format switch stays OFF; `submission/candidates_ranked.csv` is structurally empty by design.", "The exploratory setting requires documented researcher acceptance. This CSV is a draft."),
    ]
    A(table(pd.DataFrame(pol, columns=["item", "state (this snapshot)", "recommendation"])))
    A("")

    # ---------------------------------------------------------------- 8 rerun
    A("## 8. Not in tonight's pool, and the exact re-run command")
    A("")
    A("* The novelty search of the 461 wave-P candidates (`runs/20261018_manual_nov001`, submitted 18:10 EDT) and the composition arm `prod_ifa_LR` (activated this evening) have no novelty result, no depth-complete evidence and no AF2 rows in this snapshot; they cannot be in the pool (the pool requires a cleared novelty status, complete evidence depth and AF2 rows).")
    A("* When the autopilot has merged them (depth-complete, novelty-cleared rows appear in `ledger/rank_autopilot/ranking.parquet`), re-run:")
    A("")
    A("```")
    A("cd /gpfs/gibbs/pi/gerstein/yj329/GLP1R && export PYTHONNOUSERSITE=1")
    A("nice envs/analysis/bin/python scripts/candidate_list.py all --tag <YYYYMMDD>            # new snapshot, strict + registered runs, report, requirements check (CPU only; no sbatch)")
    A("nice envs/analysis/bin/python scripts/candidate_list.py build --tag <YYYYMMDD> --snapshot-dir reports/snapshots/ledger_<YYYYMMDD>_<HHMM>   # rebuild from an existing snapshot")
    A("```")
    A("")
    A(f"* The run does not touch Slurm, `submission/`, `configs/`, `ledger/` or the decision ledger; outputs are new files named with the tag. Tonight's files: `reports/candidate_list_{tag}.md/.csv`, `reports/candidate_list_{tag}_evidence.tsv`, `reports/candidate_list_{tag}_sensitivity.tsv`, "
      f"`reports/requirements_check_candidate_list_{tag}.md/.tsv`, snapshot `reports/snapshots/{k['snap_label']}/`, sandboxes `tmp/cl_{tag}/{{strict_conservative,strict_reference,registered_reference}}/`.")
    A("")
    A("## 9. Checks of this build")
    A("")
    A(f"* Headline list equals the output of `cross_model_support.py all --pair-boundary strict --pair-measure conservative`: {checks['headline_equals_sandbox']}; literal strict list equals `--pair-measure reference`: {checks['strict_reference_equals_sandbox']}; the rule as registered equals the script's defaults: {checks['registered_equals_sandbox']} ({checks['registered_n']} designs); sandbox pose-only / no-AF2-filter sizes equal this report's: {checks['sandbox_headline_variant_sizes_match']}.")
    A(f"* Stage optima (size, total support, rank tie-break, last tie-break): headline {gS['info'].get('stage_optima')}, unique {gS['info'].get('unique')}, clique number {gS['info'].get('clique_number')}; literal strict {gL['info'].get('stage_optima')}, unique {gL['info'].get('unique')}; as registered {gR['info'].get('stage_optima')}, unique {gR['info'].get('unique')}, clique number {gR['info'].get('clique_number')}.")
    A(f"* The conservative pair value is never below the reference value (asserted for all {len(cand)}x{len(cand)} pool pairs) and was validated against enumeration of all optimal alignments by Biopython; `tests/test_candidate_list.py` covers the boundary at exactly 0.400, the co-optimal DP, the lexicographic order and the sandbox guard.")
    A("")
    return "\n".join(L) + "\n"

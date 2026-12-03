"""Report assembly of scripts/candidate_list.py (kept in its own module: text and tables only; the rule itself lives in scripts/cross_model_support.py and scripts/candidate_list.py).

Reads only the frozen snapshot (reports/snapshots/ledger_<tag>_<HHMM>/) and the sandbox outputs of scripts/cross_model_support.py (tmp/cl_<tag>/{strict,registered}/).
Writes reports/candidate_list_<tag>.md, reports/candidate_list_<tag>.csv, reports/candidate_list_<tag>_evidence.tsv, reports/candidate_list_<tag>_sensitivity.tsv
and runs scripts/check_requirements.py (strict boundary) -> reports/requirements_check_candidate_list_<tag>.md.
Language: computational support for a binding pose and for an activation-mechanism hypothesis of predicted structures; nothing here measures affinity, potency or efficacy.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import candidate_list as CL  # noqa: E402
import check_requirements as CR  # noqa: E402
import cross_model_support as X  # noqa: E402
from pair_identity_reference import global_identity, pair_identity, ungapped_identity  # noqa: E402

ROOT, PROJECT = CL.ROOT, CL.PROJECT
PRIMARY = "primary (registered classes)"
POLICY_ID = "glp1r_faq8_2026_10_13"


# ------------------------------------------------------------------------------------------------------------------------------ small helpers
def short(cid: str) -> str:
    return cid[4:] if cid.startswith("G1R-") else cid


def f3(v: Any, nd: int = 3) -> str:
    return X.fmt(v, nd)


def md(df: pd.DataFrame) -> str:
    return X.md_table(df)


def conflict_text(u: float, loc: bool, strict: bool, ref: float | None = None) -> str:
    """u = conservative union identity; ref = reference-function value in rank order (shown when it differs)."""
    parts = []
    if X.pair_incompatible_by_identity(u, strict):
        parts.append(f"union {u:.3f}" + (f" [reference function {ref:.3f}]" if ref is not None and abs(ref - u) > 1e-9 else ""))
    if loc:
        parts.append("MMseqs2 local")
    return " + ".join(parts)


def dev_summary(row: pd.Series) -> str:
    """Developability scan (sequence-level, non-exempt liabilities): counts and kinds, no interpretation."""
    try:
        items = json.loads(row.get("dev_liabilities_json") or "[]")
    except Exception:  # noqa: BLE001
        items = []
    by: dict[str, dict[str, list[str]]] = {}
    for it in items:
        if it.get("exempt"):
            continue
        sev = str(it.get("severity", "?"))
        by.setdefault(sev, {}).setdefault(str(it.get("kind", "?")), []).append(f"{it.get('start')}-{it.get('end')}")
    parts = []
    for sev in ("high", "medium", "low", "info"):
        if sev in by:
            parts.append(f"{sev}: " + ", ".join(f"{k} {'/'.join(v)}" for k, v in by[sev].items()))
    return "; ".join(parts) if parts else "none"


# ------------------------------------------------------------------------------------------------------------------------------ per-pair measures
def pair_measures(seqs: dict[str, str], threads: int) -> pd.DataFrame:
    """All pairs of a list under every measure of scripts/check_requirements.py plus the conservative co-optimal union identity and the MMseqs2 exhaustive local identity
    (coverage >= 0.5 on either side, any identity)."""
    ids = list(seqs)
    mm = CR.mmseqs_local_pairs(dict(seqs), 0.0, exhaustive=True, threads=threads)
    mmd = {frozenset((q, t)): (p, cv) for q, t, p, al, cv in (mm or [])}
    rows = []
    for i, j in __import__("itertools").combinations(range(len(ids)), 2):
        a, b = seqs[ids[i]], seqs[ids[j]]
        g, u = global_identity(a, b), ungapped_identity(a, b)
        lo = CR.local_identity(a, b)
        rows.append({"a": ids[i], "b": ids[j], "union": max(g, u), "global_longer": g, "ungapped_shorter": u, "local_columns": lo[0], "local_shorter": lo[1],
                     "kmer3_jaccard": CR.kmer_jaccard(a, b), "mmseqs_local_identity": mmd.get(frozenset((ids[i], ids[j])), (0.0, 0.0))[0], "union_reverse_order": pair_identity(b, a),
                     "union_cooptimal_max": CL.union_identity_max_cooptimal(a, b), "mmseqs_available": mm is not None})
    return pd.DataFrame(rows)


MEASURES = ["union", "global_longer", "ungapped_shorter", "local_shorter", "kmer3_jaccard", "mmseqs_local_identity", "union_cooptimal_max"]
MEASURE_LABEL = {"union": "union (reference)", "global_longer": "global/longer", "ungapped_shorter": "ungapped/shorter", "local_shorter": "local/shorter", "kmer3_jaccard": "3-mer Jaccard",
                 "mmseqs_local_identity": "MMseqs2 local id. (cov>=0.5)", "union_cooptimal_max": "union, highest co-optimal alignment"}


def max_to_others(pm: pd.DataFrame, cid: str, measure: str) -> float:
    s = pm[(pm.a == cid) | (pm.b == cid)][measure]
    return float(s.max()) if len(s) else 0.0


# ------------------------------------------------------------------------------------------------------------------------------ activation descriptors
def activation_descriptors(pred: pd.DataFrame, ids: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tip depth of residues 1-3 (F1) and tip contact fraction (F2) in the primary strata (6X18_active, `mature`) of Boltz-2 and AF2, with the position label relative to the control ranges,
    computed with the functions of scripts/activation_discrimination.py (median over the stored structures, status ok, receptor template only; structure-level control intervals)."""
    import activation_discrimination as AD

    ctrl = AD.load_controls()
    rows: dict[str, dict[str, Any]] = {c: {"cand_id": c} for c in ids}
    ranges: dict[str, Any] = {}
    for p in ("boltz2", "af2"):
        st = AD.stratum_frame(ctrl, p, "6X18_active", "mature")
        iv = AD.reference_intervals(st, p, "structure")
        ranges[p] = {f: iv[f] for f in ("F1", "F2")}
        sub = pred[(pred.predictor == AD.LEDGER_PRED[p]) & (pred.model_id == "6X18_active") & (pred.terminal_scenario == "mature") & pred.status.eq("ok") &
                   pred.template_mode.eq("receptor_template_only") & pred.cand_id.isin(ids)]
        for cid, g in sub.groupby("cand_id"):
            rows[cid][f"{p}_n_structures"] = len(g)
            for fid in ("F1", "F2"):
                x = g[AD.FIELD_COL[fid]].to_numpy(float)
                v = float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan
                rows[cid][f"{p}_{fid}"] = v
                rows[cid][f"{p}_{fid}_label"] = AD.position_label(float(AD.signed([v], AD.FIELD_DIR[fid])[0]) if np.isfinite(v) else None, iv[fid]["F"], iv[fid]["P"], iv[fid]["A"])
    return pd.DataFrame(list(rows.values())), ranges


def label_short(lab: Any) -> str:
    if not isinstance(lab, str):
        return ""
    return (lab.replace("in_or_above_full", "full-range or deeper").replace("+above_full_max", " (> full max)").replace("+also_in_partial_range", " (also partial range)")
            .replace("between_partial_and_full", "between partial and full").replace("in_partial_range", "partial range").replace("below_partial_range", "below partial range")
            .replace("+also_in_antagonist_range", " (also antagonist range)").replace("not_evaluable", "n/e"))


# ------------------------------------------------------------------------------------------------------------------------------ build
MEAS = ("cons", "ref")                       # union-identity evaluation: conservative (headline) / reference function in rank order (as the 2026-10-16 pipeline)
BOUND = (("strict", True), ("registered", False))


def cmd_build(a, sd: Path) -> None:  # noqa: C901 (report assembly)
    tag, threads = a.tag, a.threads
    sbC, sbSR, sbRR = (ROOT / "tmp" / f"cl_{tag}" / n for n, _, _ in CL.SANDBOXES)       # strict_conservative (headline), strict_reference, registered_reference
    out = ROOT / "reports"
    snap_label = sd.name
    man = (sd / "MANIFEST.txt").read_text()
    snap_time = re.search(r"taken (\S+)", man).group(1)
    sums = {ln.split()[1]: ln.split()[0] for ln in (sd / "SHA256SUMS.txt").read_text().splitlines() if ln.strip()}

    ct = lambda sb: pd.read_csv(sb / "reports/cross_model_support_candidates.tsv", sep="\t").sort_values("rank_position").reset_index(drop=True)  # noqa: E731
    cand, cand2, cand3 = ct(sbC), ct(sbSR), ct(sbRR)
    chk = ["cand_id", "rank_position", "af2_k", "af2_class", "af2_k_pose_only", "b2_class_rederived", "b2_B", "total_support", "sequence"]
    assert cand[chk].equals(cand2[chk]) and cand[chk].equals(cand3[chk]), "candidate tables of the sandbox roots differ"
    af2c = pd.read_csv(sbC / "reports/cross_model_support_af2_conditions.tsv", sep="\t")
    pool, pred, cands = X.load_pool(sd)
    cands_i = cands.set_index("cand_id")
    cross = json.load(open(sbC / "tmp/cms/candidates_crosscheck.json"))
    old_cand = pd.read_csv(PROJECT / "reports/cross_model_support_candidates.tsv", sep="\t")                       # frozen 2026-10-16 snapshot (162)
    old9 = pd.read_csv(PROJECT / "reports/revised_draft_selection.tsv", sep="\t")
    old9 = old9[old9["list"] == "selected"]
    draft15 = pd.read_csv(PROJECT / "tmp/cms/snapshot/draft_submission_15.csv")["name"].tolist()

    # ---------------- pair lists: registered (-s 8), exhaustive, union
    nov = X.novelty_cleared_prod(cands)
    seq_nov = dict(zip(nov.cand_id, nov.sequence))
    reg = X.local_pairs_for(sd, seq_nov, "registered", threads)
    exh = X.local_pairs_for(sd, seq_nov, "exhaustive", threads)
    kreg, kexh = {frozenset(x[:2]) for x in reg}, {frozenset(x[:2]) for x in exh}
    local = kreg | kexh
    detail = json.load(open(sbC / "tmp/cms/pairs_current_detail.json"))
    assert {frozenset(x[:2]) for x in detail} == local, "pair list of the sandbox differs from the recomputed union"
    lstats = {"n_novelty_cleared": len(nov), "registered": len(kreg), "exhaustive": len(kexh), "union": len(local), "registered_subset_of_exhaustive": kreg <= kexh}

    # ---------------- pair matrices of the whole pool: reference function (rank-ordered arguments, as scripts/cross_model_support.py) and conservative evaluation; cached
    ids_pool = cand.cand_id.tolist()
    key = CL.hashlib.sha256("|".join(f"{c}:{s}" for c, s in zip(cand.cand_id, cand.sequence)).encode()).hexdigest()

    def pool_matrix(measure: str) -> np.ndarray:
        cache, keyf = sbC / f"tmp/cms/M_pool_{measure}.npy", sbC / f"tmp/cms/M_pool_{measure}.key"
        if cache.exists() and keyf.exists() and keyf.read_text() == key:
            return np.load(cache)
        M_ = X.pair_matrix(cand.sequence.tolist(), measure)
        np.save(cache, M_)
        keyf.write_text(key)
        return M_

    Mpools = {"ref": pool_matrix("reference"), "cons": pool_matrix("conservative")}
    assert (Mpools["cons"] >= Mpools["ref"] - 1e-12).all(), "conservative evaluation must dominate the reference evaluation"
    Mpool = Mpools["cons"]
    pos = {c: i for i, c in enumerate(ids_pool)}

    # ---------------- selection grid: variants x evaluation x boundary
    variants = CL.variant_definitions(cand)
    grid: dict[tuple[str, str, str], dict[str, Any]] = {}
    for vname, (df, wcol) in variants.items():
        df = df.sort_values("rank_position").reset_index(drop=True)
        idx = [pos[c] for c in df.cand_id]
        for meas in MEAS:
            M = Mpools[meas][np.ix_(idx, idx)]
            for bname, strict in BOUND:
                ids, info = CL.lexicographic_pick(df, M, local, strict, wcol)
                grid[(vname, meas, bname)] = {"n_eligible": len(df), "ids": ids, "info": info, "support": int(df.set_index("cand_id").loc[ids, wcol].sum()) if ids else 0}
    P = PRIMARY
    el = variants[P][0].sort_values("rank_position").reset_index(drop=True)
    idx_el = [pos[c] for c in el.cand_id]
    Mel_ref, Mel = Mpools["ref"][np.ix_(idx_el, idx_el)], Mpools["cons"][np.ix_(idx_el, idx_el)]
    # symmetrised reference function: max over both argument orders (shown only for the primary eligible set)
    seq_el = el.sequence.tolist()
    Mrev = Mel_ref.copy()                                           # f(seq_j, seq_i) for i < j (the other argument order), symmetric fill
    for i in range(len(el)):
        for j in range(i + 1, len(el)):
            Mrev[i, j] = Mrev[j, i] = pair_identity(seq_el[j], seq_el[i])
    Msym = np.maximum(Mel_ref, Mrev)
    sym_ids, sym_info = CL.lexicographic_pick(el, Msym, local, True, "total_support")
    od = CL.order_dependence(Mel_ref, Mrev, True)                   # verifier fix 2026-10-18: all pairs that differ between (a, b) and (b, a), both directions of the verdict flip
    n_flip_cons = int(sum((Mel[i, j] >= CL.IDENT - CL.TOL) != (Mel_ref[i, j] >= CL.IDENT - CL.TOL) for i in range(len(el)) for j in range(i + 1, len(el))))
    asym = {"pairs_eligible": od["pairs"], "order_dependent_values": od["differ"], "strict_verdict_flips_with_order": od["verdict_flips"], "rank_order_lower_than_swapped": od["rank_order_lower"],
            "rank_order_passes_swapped_fails": od["rank_order_passes_swapped_fails"], "rank_order_fails_swapped_passes": od["rank_order_fails_swapped_passes"], "strict_verdict_differs_conservative": n_flip_cons}

    S = grid[(P, "cons", "strict")]["ids"]                      # HEADLINE
    S_lit = grid[(P, "ref", "strict")]["ids"]                   # literal strict rule, reference function in rank order
    R = grid[(P, "ref", "registered")]["ids"]                   # the rule as registered on 2026-10-16
    R_cons = grid[(P, "cons", "registered")]["ids"]
    # reproduction against the unmodified machinery of scripts/cross_model_support.py (sandbox roots)
    sel = lambda sb: pd.read_csv(sb / "reports/revised_draft_selection.tsv", sep="\t")  # noqa: E731
    selC, selSR, selRR = sel(sbC), sel(sbSR), sel(sbRR)
    ids_of = lambda d: d[d["list"] == "selected"].cand_id.tolist()  # noqa: E731
    checks = {"headline_equals_sandbox": set(S) == set(ids_of(selC)), "strict_reference_equals_sandbox": set(S_lit) == set(ids_of(selSR)),
              "registered_equals_sandbox": set(R) == set(ids_of(selRR)), "headline_n": len(S), "strict_reference_n": len(S_lit), "registered_n": len(R)}
    sensC = pd.read_csv(sbC / "reports/revised_draft_selection_sensitivities.tsv", sep="\t")
    sens_sizes = {kk: int(v.drop_duplicates("variant").iloc[0]["size"]) for kk, v in sensC.groupby("variant")}
    checks["sandbox_sensitivity_sizes_headline"] = sens_sizes
    checks["sandbox_headline_variant_sizes_match"] = (sens_sizes.get("P8-1 pose-only AF2 (criterion 6 dropped)") == len(grid[("pose-only AF2 (criterion 6 dropped)", "cons", "strict")]["ids"]) and
                                                       sens_sizes.get("no AF2 filter (all depth-complete, for reference)") == len(grid[("no AF2 filter (all depth-complete)", "cons", "strict")]["ids"]))
    order = CL.order_selected(cand, S)
    cset = cand.set_index("cand_id")
    seqs = {c: cset.loc[c, "sequence"] for c in order}

    # ---------------- pair table of the headline list
    pm = pair_measures(seqs, threads)
    n_pairs = len(pm)
    at_or_above = {m: int((pm[m] >= CL.IDENT - CL.TOL).sum()) for m in MEASURES if m != "mmseqs_local_identity"}
    at_or_above["union_reverse_order"] = int((pm["union_reverse_order"] >= CL.IDENT - CL.TOL).sum())
    mm_rule_pairs = int(((pm.mmseqs_local_identity >= CL.IDENT - CL.TOL)).sum())
    # the literal list evaluated in the other direction / conservatively (why it is not the headline)
    pm_lit = pair_measures({c: cset.loc[c, "sequence"] for c in CL.order_selected(cand, S_lit)}, threads)
    lit_bad = pm_lit[(pm_lit.union_cooptimal_max >= CL.IDENT - CL.TOL) | (pm_lit.union_reverse_order >= CL.IDENT - CL.TOL) | (pm_lit.union >= CL.IDENT - CL.TOL)]
    # ---------------- reserve and single-swap options (headline evaluation)
    comp = X.compat_matrix(el.cand_id.tolist(), Mel, local, True)
    ix_el = {c: i for i, c in enumerate(el.cand_id)}
    rows_sw, rows_alt = [], []
    for cid in el.cand_id:
        if cid in S:
            continue
        bad = [q for q in S if not comp[ix_el[cid], ix_el[q]]]
        r = cset.loc[cid]
        info = {"cand_id": cid, "rank_position": int(r.rank_position), "length": int(r.length), "af2_class": r.af2_class, "af2_k": int(r.af2_k), "boltz2_class": r.b2_class_rederived,
                "total_support": int(r.total_support), "n_conflicts": len(bad),
                "conflicts_with": "; ".join(f"{short(q)} ({conflict_text(Mel[ix_el[cid], ix_el[q]], frozenset((cid, q)) in local, True, Mel_ref[ix_el[cid], ix_el[q]])})" for q in bad) or "none"}
        if len(bad) == 1:
            q = bad[0]
            info["replaces"] = short(q)
            info["delta_support_if_swapped"] = int(r.total_support) - int(cset.loc[q, "total_support"])
            rows_sw.append(info)
        rows_alt.append(info)
    swap = pd.DataFrame(rows_sw).sort_values(["total_support", "rank_position"], ascending=[False, True]) if rows_sw else pd.DataFrame()
    alt = pd.DataFrame(rows_alt).sort_values(["n_conflicts", "total_support", "rank_position"], ascending=[True, False, True]).head(12)
    selC_res = selC[selC["list"] == "reserve"].cand_id.tolist()
    reserve_ids = selC_res

    # ---------------- control reference ranges (AF2 saved structures) and comparison with the verifier's copy of the live ledger
    refs = X.control_reference_ranges(X.load_control_tables())
    same_as_verifier = None
    vdir = PROJECT / "tmp/evup_verify/live"
    if all((vdir / f).exists() for f in ("ranking.parquet", "candidates.parquet", "predictions.parquet")):
        same_as_verifier = all(CL.sha256_file(vdir / f) == sums[f] for f in ("ranking.parquet", "candidates.parquet", "predictions.parquet"))
    # ---------------- descriptors, template dependence, novelty, developability
    desc, ranges = activation_descriptors(pred, order + list(dict.fromkeys(([c for c in swap.cand_id.head(10)] if len(swap) else []) + alt.cand_id.tolist())))
    td = pd.read_csv(PROJECT / "reports/template_dependence_candidates.tsv", sep="\t")

    def td_cell(cid: str, model: str) -> str:
        r = td[(td.cand_id == cid) & (td.receptor_model_id == model) & (td.arm == "soft")]
        if r.empty:
            return "not evaluated"
        r = r.iloc[0]
        return f"{r.label} (soft {r.share_used_for_label:.2f}; forced {r.reference_share_forced:.2f})"

    dossier: list[dict[str, Any]] = []
    dsc = desc.set_index("cand_id")
    for k, cid in enumerate(order, 1):
        r = cset.loc[cid]
        c = cands_i.loc[cid]
        ac = af2c[(af2c.cand_id == cid)]
        n_ip = int(ac.pred_ipsae.notna().sum())
        d = dsc.loc[cid]
        rec = {"list": "selected", "position": k, "cand_id": cid, "rank_position": int(r.rank_position), "length": int(r.length), "family": r.id_family, "sequence": r.sequence,
               "total_support": int(r.total_support), "b2_class": r.b2_class_rederived, "b2_B": int(r.b2_B), "b2_iptm_6X18_mature": r.b2_iptm_6X18_mature, "b2_ipsae_6X18_mature": r.b2_ipsae_6X18_mature,
               "b2_mature": r.b2_mature, "b2_met_extended": r.b2_met_extended, "b2_tag": r.b2_tag_adaptyv_cterm, "b2_tag_met": r.b2_tag_adaptyv_cterm_met,
               "af2_class": r.af2_class, "af2_k": int(r.af2_k), "af2_k_pose_only": int(r.af2_k_pose_only), "af2_class_pose_only": r.af2_class_pose_only,
               "af2_6X18_mature_iptm": r.af2_6X18_mature_iptm, "af2_6X18_mature_ipsae_min": r.af2_6X18_mature_ipsae, "af2_median_ipsae_min": r.af2_median_ipsae, "af2_ipsae_n_conditions": n_ip,
               "td_soft_6X18": td_cell(cid, "6X18_active"), "td_soft_7KI0": td_cell(cid, "7KI0_active"),
               "act_b2_tip_depth_res1to3_A": d.get("boltz2_F1"), "act_b2_tip_depth_label": label_short(d.get("boltz2_F1_label")), "act_b2_tip_contact_fraction": d.get("boltz2_F2"),
               "act_b2_tip_contact_label": label_short(d.get("boltz2_F2_label")), "act_af2_tip_depth_res1to3_A": d.get("af2_F1"), "act_af2_tip_depth_label": label_short(d.get("af2_F1_label")),
               "act_af2_tip_contact_fraction": d.get("af2_F2"), "act_af2_tip_contact_label": label_short(d.get("af2_F2_label")),
               "novelty_policy": c.nov_policy_id, "novelty_status": c.nov_eligibility_review, "novelty_origin": c.nov_origin_compliance, "novelty_seq_search": c.nov_seq_search_status,
               "novelty_struct_search": c.nov_struct_search_status, "novelty_max_identity_all_dbs": c.nov_max_pident_all_dbs, "novelty_nearest_known_agonist_identity": c.nov_nka_pident_aln, "novelty_nearest_known_agonist_aligned_residues": c.nov_nka_alnlen, "novelty_nearest_known_agonist_query_coverage": c.nov_nka_qcov,
               "novelty_nearest_known_agonist_evalue": c.nov_nka_evalue_approx, "novelty_nearest_known_agonist_name": c.nov_nka_name,
               "novelty_struct_tm_known_agonist": c.nov_known_agonist_struct_tm_query, "dev_n_high": int(c.dev_n_high), "dev_n_medium": int(c.dev_n_medium), "dev_n_low": int(c.dev_n_low),
               "dev_summary": dev_summary(c), "dev_unpaired_cys": c.dev_unpaired_cys, "dev_nglyc_sites": c.dev_nglyc_sites, "dev_dpp4_nterm_mature": c.dev_dpp4_nterm_mature,
               "dev_net_charge": c.dev_net_charge, "dev_gravy": c.dev_gravy, "gen_recipe_id": r.gen_recipe_id,
               "in_draft15": cid in draft15, "in_revised9_20261016": cid in old9.cand_id.tolist(), "in_pool_20261016": cid in set(old_cand.cand_id),
               "in_literal_strict_list": cid in S_lit, "in_registered_boundary_list": cid in R}
        for m in MEASURES + ["union_reverse_order"]:
            rec[f"max_{m}_to_other_selected"] = max_to_others(pm, cid, m)
        dossier.append(rec)
    D = pd.DataFrame(dossier)

    # ---------------- write CSV (primary list only) and evidence TSV (selected + reserve + single-swap options)
    (out / f"candidate_list_{tag}.csv").write_text("name,sequence,molecule_class\n" + "".join(f"{r.cand_id},{r.sequence},protein\n" for r in D.itertuples()))
    extra = []
    alt_only = [c_ for c_ in alt.cand_id.tolist() if c_ not in (swap.cand_id.tolist() if len(swap) else [])]
    for lst, ids_, src in (("reserve", reserve_ids, None), ("single_swap_option", swap.cand_id.tolist() if len(swap) else [], swap), ("alternative_few_conflicts", alt_only, alt)):
        for k, cid in enumerate(ids_, 1):
            r = cset.loc[cid]
            c = cands_i.loc[cid]
            sw = src[src.cand_id == cid].iloc[0] if (src is not None and len(src)) else None
            rec = {"list": lst, "position": k, "cand_id": cid, "rank_position": int(r.rank_position), "length": int(r.length), "family": r.id_family, "sequence": r.sequence,
                   "total_support": int(r.total_support), "b2_class": r.b2_class_rederived, "b2_B": int(r.b2_B), "b2_iptm_6X18_mature": r.b2_iptm_6X18_mature, "b2_mature": r.b2_mature,
                   "b2_met_extended": r.b2_met_extended, "b2_tag": r.b2_tag_adaptyv_cterm, "b2_tag_met": r.b2_tag_adaptyv_cterm_met, "af2_class": r.af2_class, "af2_k": int(r.af2_k),
                   "af2_k_pose_only": int(r.af2_k_pose_only), "af2_6X18_mature_iptm": r.af2_6X18_mature_iptm, "af2_6X18_mature_ipsae_min": r.af2_6X18_mature_ipsae,
                   "af2_median_ipsae_min": r.af2_median_ipsae, "td_soft_6X18": td_cell(cid, "6X18_active"), "td_soft_7KI0": td_cell(cid, "7KI0_active"),
                   "novelty_status": c.nov_eligibility_review, "dev_n_high": int(c.dev_n_high), "dev_n_medium": int(c.dev_n_medium), "dev_summary": dev_summary(c),
                   "conflicts_with_selected": sw["conflicts_with"] if sw is not None else "", "n_conflicts_with_selected": int(sw["n_conflicts"]) if sw is not None else "",
                   "replaces": sw["replaces"] if (sw is not None and "replaces" in sw.index and isinstance(sw["replaces"], str)) else ""}
            if cid in dsc.index:
                d = dsc.loc[cid]
                rec.update({"act_b2_tip_depth_res1to3_A": d.get("boltz2_F1"), "act_b2_tip_contact_fraction": d.get("boltz2_F2"), "act_af2_tip_depth_res1to3_A": d.get("af2_F1"),
                            "act_af2_tip_contact_fraction": d.get("af2_F2")})
            extra.append(rec)
    E = pd.concat([D, pd.DataFrame(extra)], ignore_index=True) if extra else D
    X.write_tsv(E, out / f"candidate_list_{tag}_evidence.tsv")

    # ---------------- sensitivity table
    srows = []
    for (vname, meas, bname), g in grid.items():
        for k, cid in enumerate(g["ids"], 1):
            srows.append({"variant": vname, "pair_evaluation": {"cons": "conservative (headline)", "ref": "reference function, rank order"}[meas], "boundary": bname, "n_eligible": g["n_eligible"], "size": len(g["ids"]),
                          "total_support": g["support"], "cand_id": cid, "af2_class": cset.loc[cid, "af2_class"], "af2_k": cset.loc[cid, "af2_k"], "af2_k_pose_only": cset.loc[cid, "af2_k_pose_only"],
                          "boltz2_class": cset.loc[cid, "b2_class_rederived"], "in_headline": cid in S, "in_draft15": cid in draft15, "in_revised9_20261016": cid in old9.cand_id.tolist()})
    for cid in sym_ids:
        srows.append({"variant": P, "pair_evaluation": "reference function, max over both argument orders", "boundary": "strict", "n_eligible": len(el), "size": len(sym_ids),
                      "total_support": int(cset.loc[sym_ids, "total_support"].sum()), "cand_id": cid, "af2_class": cset.loc[cid, "af2_class"], "af2_k": cset.loc[cid, "af2_k"],
                      "af2_k_pose_only": cset.loc[cid, "af2_k_pose_only"], "boltz2_class": cset.loc[cid, "b2_class_rederived"], "in_headline": cid in S, "in_draft15": cid in draft15,
                      "in_revised9_20261016": cid in old9.cand_id.tolist()})
    X.write_tsv(pd.DataFrame(srows), out / f"candidate_list_{tag}_sensitivity.tsv")

    # ---------------- markdown
    sens_sizes = checks["sandbox_sensitivity_sizes_headline"]
    cons_ids = sym_ids                                          # (name kept for the renderer: the symmetrised-reference selection)
    text = render_md(**{k: v for k, v in locals().items() if k in RENDER_KEYS})
    (out / f"candidate_list_{tag}.md").write_text(text)
    bad_words = [w for w in ("readiness", "ready", "high-affinity", "confirmed", "will activate") if w in text.lower()] + [w for w in ("Kd", "EC50") if re.search(r"\b" + w + r"\b", text)]
    print(f"wrote {out / f'candidate_list_{tag}.md'} ({len(text)} chars); forbidden words found: {bad_words}")
    json.dump({"checks": checks, "lstats": lstats, "asym": asym, "grid": {f"{v}|{m}|{b}": {kk: x for kk, x in g.items() if kk != 'info'} | {"stage_optima": g["info"].get("stage_optima"), "unique": g["info"].get("unique"),
                                                                                  "clique_number": g["info"].get("clique_number")} for (v, m, b), g in grid.items()},
               "sym_ids": sym_ids, "snapshot": snap_label, "n_pairs": n_pairs, "at_or_above": at_or_above, "mm_rule_pairs": mm_rule_pairs, "S": S, "S_lit": S_lit, "R": R, "R_cons": R_cons,
               "literal_list_failing_pairs": lit_bad.to_dict("records")}, open(sbC / "tmp/cms/candidate_list_build.json", "w"), indent=1, default=str)


RENDER_KEYS = ["tag", "snap_label", "snap_time", "sums", "cand", "cross", "old_cand", "old9", "draft15", "lstats", "grid", "cons_ids", "sym_info", "S", "S_lit", "R", "R_cons", "order", "checks", "cset", "D", "pm",
               "n_pairs", "at_or_above", "mm_rule_pairs", "swap", "alt", "reserve_ids", "ranges", "variants", "local", "Mel", "Mel_ref", "el", "ix_el", "Mpool", "Mpools", "pos", "af2c", "sens_sizes", "refs",
               "same_as_verifier", "asym", "lit_bad", "pm_lit"]


# ------------------------------------------------------------------------------------------------------------------------------ markdown rendering
def render_md(**k: Any) -> str:  # noqa: C901
    from candidate_list_text import render  # noqa: E402 (long static text lives in its own module)

    return render(k)


def cmd_check(a, sd: Path) -> None:
    tag = a.tag
    py = str(PROJECT / "envs/analysis/bin/python")
    ev = ROOT / "reports" / f"candidate_list_{tag}_evidence.tsv"
    out = ROOT / "reports" / f"requirements_check_candidate_list_{tag}"
    rc = CL.run([py, str(SCRIPTS / "check_requirements.py"), "--list", str(ev), "--cap", "15", "--strict-boundary", "--candidates-parquet", str(sd / "candidates.parquet"),
                 "--mmseqs-threads", str(a.threads), "--out", str(out)], None, ROOT / "tmp" / f"cl_{tag}" / "check_requirements.log")
    print(f"check_requirements exit {rc}: {out}.md")
    if rc:
        raise SystemExit("check_requirements.py failed; see tmp/cl_<tag>/check_requirements.log")

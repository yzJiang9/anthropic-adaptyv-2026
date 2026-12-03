#!/usr/bin/env python
"""Selection rules v4 (reports/selection_rules_v4.md, pre-registered 2026-10-10 ~02:10Z) -- gates G1-G8, the two
research lists P / X, the reference list, the side-by-side table against v1/v2/v3 and the ranking sensitivity.

NOTHING here is an experimental conclusion.  Every number is an uncalibrated computational proxy; P is the PROPKA
linkage proxy in kcal/mol, the mouse term is STRUCTURE COMPATIBILITY ONLY (no validated predictive power, AUC
0.39/0.52), and no single total score is used to declare a winner (rules v4 section 0.4).

What v4 changes relative to v3 (rules v4 section 0) and how it is implemented here:
  G1,G2,G4,G5 : unchanged (same thresholds and the same tri-state helper as scripts/campaign/final_select.py).
  G3          : PINNED to the executed configuration (scripts/campaign/g3_audit_v4.py, config 'executed'):
                >= 2 Boltz-2 human seeds present, min ipSAE >= 0.30, median >= 0.50.  tables/g3_verdict.json is
                NEVER read, so the gate no longer drifts with the QC calibration set.
  G6          : the structure used for the main analysis must pass the physical-quality check Q_main
                (tables/coordinate_quality_v3.tsv, written by R1a): the best AF2 human complex itself passes Q_main,
                OR its restrained-relaxed version passes Q_main AND keeps the pose.  'pose kept' alone is NOT quality.
                Missing quality row => 'pending' (never a pass).
  G7          : v2 version (low-complexity run > 22 fails, N-glycosylation sequon advisory only).
  G8          : strict (best sequence identity <= 30 % AND structural similarity not 'high').
  pH          : class from tables/ph_mechanism_v3.tsv (ph_mechanism_rule_v2).  When that table is absent the legacy
                ph_mechanism{,_v2x}.tsv labels are mapped onto the three classes and EVERY row is marked
                'v1-label (v3 not available)'.  A design with no pH row at all is class 2 with pending evidence.
  ordering    : no total score.  List P = pH-mechanism first (class 1 > class 2, then P_off 25 % quantile of the main
                clusters, then human support).  List X = mouse structure compatibility first.  Class 3
                (negative_persistent) never enters P or X; it goes to the reference list.  Family (root) display cap
                of 3 rows per list; NO 0.85 identity cap (that belongs to the submission selection -- the user's
                decision -- and the v1-v3 submission selections are kept unchanged in the side-by-side table).

usage:
  final_select_v4.py [--pool tables/research_set_v2.tsv|all|<ids file>] [--outdir tables] [--build-id ...]
                     [--ph-table tables/ph_mechanism_v3.tsv] [--quality-table tables/coordinate_quality_v3.tsv]
                     [--max-rows-per-family 3] [--quiet]
Outputs (into --outdir): research_list_v4_P.tsv, research_list_v4_X.tsv, research_list_v4_reference.tsv,
  final_selection_v4_sidebyside.tsv, ranking_sensitivity_v4.tsv (the last one is a build artifact of work/publish/).
Importable: build(...) returns a dict of DataFrames so publish_lists.py can build everything from one manifest.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

PROJ = os.environ.get("TNF_PROJ", "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_select as fs            # noqa: E402  imported, never edited (tri / ident / greedy_select)
import g3_audit_v4 as g3a            # noqa: E402
import run_identity as ri            # noqa: E402

RULES_VERSION = "selection_rules_v4"
GATE_COLS = ["G1_sequence", "G2_af2_human", "G3_boltz_human_seeds", "G4_pose_human", "G5_af2_seed_replicate",
             "G6_structure_quality_Qmain", "G7_developability", "G8_novelty"]
CLASS_ORDER = {"positive_multisource": 0, "unstable_or_unresolved": 1, "negative_persistent": 2}
LEGACY_TO_V4 = {"consistent_positive_site_mechanism": "positive_multisource",
                "consistent_negative": "negative_persistent",
                "sign_unstable": "unstable_or_unresolved",
                "unresolved": "unstable_or_unresolved"}
AA = set("ACDEFGHIKLMNPQRSTVWY")
# designs the pre-registered documents name explicitly (reports/selection_rules_v4.md section 4, design_strategy_v4 section 3)
REFERENCE_DESIGNS = {"tnf_6f7731a6dde0": "pre-registered cross-species compatibility reference (design_strategy_v4 section 3); pH priority lowered"}


# ---------------------------------------------------------------------------- inputs

# Shell patterns the input list is expanded from.  publish_lists.py records them in the manifest so that
# verify_publication.py can re-glob and notice input files that APPEARED after the build (finding F07) -- a
# path-by-path re-hash is blind to a brand-new novelty summary or prediction table.
GLOB_PATTERNS = ["novelty/research_set_v*/novelty_summary.tsv"]


def input_paths(proj=PROJ, pool=None, ph_table=None, quality_table=None):
    """every file build() reads -- the manifest publish_lists.py hashes before and after the build.
    Expanded freshly on every call (F07/F11), so a new publish always sees the evidence currently on disk."""
    import glob
    p = ["tables/unified_candidates.tsv", "tables/designs_registry.tsv", "targets/human.fasta", "targets/mouse.fasta",
         "tables/shortlist_developability.tsv", "tables/shortlist_structure_clusters.tsv",
         "tables/ph_mechanism.tsv", "tables/ph_mechanism_v2x.tsv",
         "tables/final_selection.tsv", "tables/final_selection_tierA.tsv",
         "reports/selection_rules_v1.md", "reports/selection_rules_v2.md", "reports/selection_rules_v3.md",
         "reports/selection_rules_v4.md", "reports/redesign_20261010/design_strategy_v4.md",
         "reports/redesign_20261010/input_snapshot.json",
         "reports/independent_review_20261009/ph_rule_sensitivity.tsv",
         ph_table or "tables/ph_mechanism_v3.tsv", quality_table or "tables/coordinate_quality_v3.tsv",
         # the R1a/R1b interface set is hashed as a whole (not every column is read by this build, but a change in any
         # of them means the pH / quality evidence behind the lists has moved on and the published set is stale)
         "tables/ph_clusters_v3.tsv", "tables/ph_sites_v3.tsv",
         # sensitivity / caveat tables actually read by _ph_extra()
         "tables/ph_rule_sensitivity_v3.tsv", "tables/ph_apo_target_sensitivity_v3_designs.tsv",
         "tables/ph_apo_target_sensitivity_v3.tsv", "tables/boltz_rebuild_assignment_sensitivity_v3_rulev2.tsv",
         "tables/redesign_candidates_d36.tsv", "tables/redesign_candidates_indep.tsv"]
    p += [f"tables/final_selection_v{v}_{g}.tsv" for v in ("1", "2", "3") for g in ("strict", "seqonly")]
    p += [ri.rel(f, proj) for f in sorted(glob.glob(f"{proj}/novelty/research_set_v*/novelty_summary.tsv"))]
    p += [f"scripts/campaign/{f}" for f in ("final_select.py", "final_select_v4.py", "g3_audit_v4.py", "run_identity.py",
                                            "publish_lists.py", "write_research_list_v4.py")]
    if pool and pool != "all":
        p.append(ri.rel(pool if os.path.isabs(pool) else os.path.join(proj, pool), proj))
    return sorted(dict.fromkeys(p))


def _read(proj, name, **kw):
    p = os.path.join(proj, name) if not os.path.isabs(name) else name
    return pd.read_csv(p, sep="\t", low_memory=False, **kw) if os.path.exists(p) else pd.DataFrame()


# ---------------------------------------------------------------------------- gates

def _tribool(s, default=None):
    """map a column to True / False / None(unknown).  NaN stays unknown so the caller can return 'pending'
    instead of 'fail' (verification finding F16: a NaN input must never look like a failed check)."""
    def one(x):
        if x is None or (isinstance(x, float) and x != x):
            return default
        t = str(x).strip().lower()
        if t in ("true", "1", "yes", "t"):
            return True
        if t in ("false", "0", "no", "f"):
            return False
        if t in ("", "nan", "none", "<na>"):
            return default
        return default
    return s.map(one)


def _g6(proj, u, ids, quality_table):
    """G6 (v4, rules v4 sections 0.2 / 2): the structure used for the main analysis must pass the physical-quality
    check Q_main -- the BEST AF2 human complex itself, or its restrained-relaxed version passing Q_main AND keeping
    the pose.  Returns (status, reason, summary, pose_kept_source) series.

    Verification wave 1 fixes:
      F01  only the best AF2 human complex (u.sq_best_af2_h_source) is ever evaluated.  If that source is unknown
           (NaN/empty) or has no quality row, the result is 'pending' -- the previous version fell back to the other
           model, the seed-1 rerun (af2_s1_m*) or a *_dup1 copy, which is a different structure than the rule names.
      F13  'pose kept' is read LITERALLY from the restrained-relaxation status (relax_pose_status == 'pose_kept'),
           which is what rules v4 says.  R1a's pose_ok is a different quantity (binder RMSD <= 2.0 A to the group
           medoid) and is used only as an explicitly labelled fallback when relax_pose_status is absent/unknown.
      F16  an unknown Q_main / pose flag yields 'pending', never 'fail'.
    """
    q = _read(proj, quality_table)
    st, why, summ, psrc = {}, {}, {}, {}
    if q.empty or "Q_main" not in q.columns:
        miss = f"{os.path.basename(quality_table)} not available (R1a)"
        return (pd.Series("pending", index=ids), pd.Series(miss, index=ids), pd.Series("", index=ids), pd.Series("", index=ids))
    q = q.copy()
    q["_qmain"] = _tribool(q["Q_main"])
    q["_pose_ok"] = _tribool(q["pose_ok"]) if "pose_ok" in q.columns else pd.Series([None] * len(q), index=q.index)
    q["_relax_kept"] = (q["relax_pose_status"].map(lambda x: None if (x is None or (isinstance(x, float) and x != x) or str(x).strip() in ("", "nan"))
                                                  else (str(x).strip() == "pose_kept"))
                        if "relax_pose_status" in q.columns else pd.Series([None] * len(q), index=q.index))
    q = q[q.get("species", "human").astype(str) == "human"]
    best = u.get("sq_best_af2_h_source", pd.Series(np.nan, index=u.index)).reindex(ids)
    for d in ids:
        b = best.get(d, np.nan)
        b = "" if (b is None or (isinstance(b, float) and b != b)) else str(b).strip()
        if not b:
            st[d], why[d], summ[d], psrc[d] = "pending", "best AF2 human source unknown (sq_best_af2_h_source is NaN): cannot identify the structure rules v4 G6 names", "", ""
            continue
        rows = q[(q.design_id == d) & (q.source.astype(str) == b)]            # EXACT best source only -- no fallback (F01)
        if rows.empty:
            st[d], why[d], summ[d], psrc[d] = "pending", f"no Q_main row for the best AF2 human complex (source={b})", "", ""
            continue
        prep = rows.get("prep", pd.Series("original", index=rows.index)).astype(str)
        orig, relx = rows[prep == "original"], rows[prep == "relaxed"]
        o_ok = bool((orig._qmain == True).any())                              # noqa: E712
        o_unknown = bool(orig._qmain.isna().any()) and not o_ok
        # pose kept: literal relaxation status first, R1a's pose_ok only as a labelled fallback (F13)
        kept = relx._relax_kept
        src = "relax_pose_status"
        if kept.isna().all():
            kept, src = relx._pose_ok, "R1a pose_ok (FALLBACK: relax_pose_status unavailable; different quantity)"
        r_pass = bool(((relx._qmain == True) & (kept == True)).any())          # noqa: E712
        r_unknown = bool((relx._qmain.isna() | kept.isna()).any()) and not r_pass
        psrc[d] = src if len(relx) else ""
        if o_ok:
            st[d], why[d] = "pass", f"original passes Q_main (source={b})"
        elif r_pass:
            st[d], why[d] = "pass", f"relaxed passes Q_main and keeps the pose per {src} (source={b})"
        elif o_unknown or r_unknown:
            st[d], why[d] = "pending", f"Q_main / pose-kept unknown (NaN) for source={b}: " + ("original " if o_unknown else "") + ("relaxed" if r_unknown else "")
        elif len(orig) or len(relx):
            rs = sorted({str(x) for x in list(orig.get("q_fail_reasons", [])) + list(relx.get("q_fail_reasons", [])) if str(x) not in ("", "nan")})
            st[d], why[d] = "fail", f"Q_main failed for source={b}: " + (";".join(rs) if rs else "no reason recorded")
        else:
            st[d], why[d] = "pending", f"no original/relaxed row for source={b}"
        summ[d] = (f"source={b}; orig Q_main={o_ok}; relaxed Q_main&pose_kept={r_pass} (via {src or 'n/a'}); "
                   f"pose_rmsd_to_medoid_A={'' if 'pose_rmsd_to_medoid_A' not in rows.columns else np.round(pd.to_numeric(rows.pose_rmsd_to_medoid_A, errors='coerce').min(), 3)}")
    return (pd.Series(st).reindex(ids), pd.Series(why).reindex(ids), pd.Series(summ).reindex(ids), pd.Series(psrc).reindex(ids))


def _g7_v2(dev, ids):
    st, why = {}, {}
    need = ["has_cys", "his_tag_mimic", "longest_low_complexity_run", "max_kd_window19"]
    for d in ids:
        if dev.empty or d not in dev.index:
            st[d], why[d] = "pending", "no developability row"; continue
        r = dev.loc[d]
        if any(k not in dev.columns or pd.isna(r[k]) for k in need):
            st[d], why[d] = "pending", "missing developability value(s): " + ",".join(k for k in need if k not in dev.columns or pd.isna(r[k])); continue
        bad = []
        for k in ("has_cys", "his_tag_mimic"):
            if str(r[k]).lower() in ("true", "1", "yes"):
                bad.append(k)
        if float(r["longest_low_complexity_run"]) > 22:
            bad.append(f"low_complexity_run={r['longest_low_complexity_run']}>22")
        if float(r["max_kd_window19"]) > 1.6:
            bad.append(f"max_kd_window19={r['max_kd_window19']}>1.6")
        st[d], why[d] = ("fail" if bad else "pass"), ";".join(bad)
    return pd.Series(st).reindex(ids), pd.Series(why).reindex(ids)


def _g8_strict(nsum, ids):
    st, why = {}, {}
    for d in ids:
        # F02: screen_complete may be NaN -> 'pending'.  int(NaN) raised ValueError and killed the whole build.
        sc = nsum.at[d, "screen_complete"] if (not nsum.empty and d in nsum.index and "screen_complete" in nsum.columns) else None
        sc_ok = False
        if sc is not None and not (isinstance(sc, float) and sc != sc):
            try:
                sc_ok = int(float(sc)) == 1
            except (TypeError, ValueError):
                sc_ok = False
        if nsum.empty or d not in nsum.index or not sc_ok:
            st[d], why[d] = "pending", ("novelty screen not complete" if not (not nsum.empty and d in nsum.index) or sc is not None
                                        else "novelty screen_complete missing/NaN"); continue
        r = nsum.loc[d]
        if pd.isna(r["seq_max_pident"]) or str(r["structural_level"]) not in ("high", "moderate", "low"):
            st[d], why[d] = "pending", "seq_max_pident NaN or unknown structural_level"; continue
        seq_ok = float(r["seq_max_pident"]) <= 30.0
        st_ok = str(r["structural_level"]) in ("moderate", "low")
        bad = ([] if seq_ok else [f"seq_max_pident={float(r['seq_max_pident']):.1f}>30"]) + ([] if st_ok else ["structural_level=high"])
        st[d], why[d] = ("pass" if not bad else "fail"), ";".join(bad)
    return pd.Series(st).reindex(ids), pd.Series(why).reindex(ids)


def _ph(proj, ids, ph_table):
    """pH class per design.  Prefers tables/ph_mechanism_v3.tsv (ph_mechanism_rule_v2); otherwise maps the legacy
    v1 labels and marks every row 'v1-label (v3 not available)'.  No pH row at all -> class 2, evidence pending."""
    v3 = _read(proj, ph_table)
    out = pd.DataFrame(index=ids)
    if not v3.empty and "state" in v3.columns:
        v3 = v3.drop_duplicates("design_id", keep="last").set_index("design_id")
        src = "ph_mechanism_rule_v2"
        get = lambda d, c, dflt=np.nan: (v3.at[d, c] if (d in v3.index and c in v3.columns) else dflt)  # noqa: E731
        out["ph_class"] = [str(get(d, "state", "")) or "unstable_or_unresolved" if d in v3.index else "unstable_or_unresolved" for d in ids]
        out["ph_class_reason"] = [str(get(d, "reason", "")) if d in v3.index else "no ph_mechanism_v3 row: pH evidence pending (never counted as positive)" for d in ids]
        for c, newc in (("insufficient_evidence", "ph_insufficient_evidence"), ("leaning", "ph_leaning"), ("n_clusters", "ph_n_clusters"),
                        ("n_main", "ph_n_main"), ("n_families_main", "ph_n_families_main"), ("frac_pos_on", "ph_frac_pos_on"),
                        ("frac_pos_off", "ph_frac_pos_off"), ("frac_neg_on", "ph_frac_neg_on"), ("frac_neg_off", "ph_frac_neg_off"),
                        ("fam_af2_frac_pos", "ph_fam_af2_frac_pos"), ("fam_boltz_frac_pos", "ph_fam_boltz_frac_pos"),
                        ("modal_top_site", "ph_modal_top_site"), ("modal_top_frac", "ph_modal_top_frac"),
                        ("pair_class_agreement", "ph_pair_class_agreement"), ("sensitivity_state", "ph_sensitivity_state"),
                        ("P_off_median_main", "ph_P_off_median_main"), ("P_off_q25_main", "ph_P_off_q25_main"),
                        ("P_on_median_main", "ph_P_on_median_main"), ("rule_version", "ph_rule_version_row")):
            out[newc] = [get(d, c, "") for d in ids]
        out["ph_pending"] = [d not in v3.index for d in ids]
        out["ph_label_source"] = [(src if d in v3.index else "pending (no v3 row)") for d in ids]
    else:
        leg = pd.concat([_read(proj, "tables/ph_mechanism.tsv"), _read(proj, "tables/ph_mechanism_v2x.tsv")], ignore_index=True)
        leg = leg.drop_duplicates("design_id", keep="last").set_index("design_id") if len(leg) else pd.DataFrame()
        note = "v1-label (v3 not available)"
        cls, rsn, pend = [], [], []
        for d in ids:
            if not leg.empty and d in leg.index:
                s = str(leg.at[d, "state"])
                cls.append(LEGACY_TO_V4.get(s, "unstable_or_unresolved"))
                rsn.append(f"{note}: legacy state={s}; {str(leg.at[d, 'evidence'])[:260]}")
                pend.append(False)
            else:
                cls.append("unstable_or_unresolved")
                rsn.append(f"{note}: no legacy pH row either -> pH evidence pending (never counted as positive)")
                pend.append(True)
        out["ph_class"], out["ph_class_reason"], out["ph_pending"] = cls, rsn, pend
        for c in ("ph_insufficient_evidence", "ph_leaning", "ph_n_clusters", "ph_n_main", "ph_n_families_main", "ph_frac_pos_on",
                  "ph_frac_pos_off", "ph_frac_neg_on", "ph_frac_neg_off", "ph_fam_af2_frac_pos", "ph_fam_boltz_frac_pos",
                  "ph_modal_top_site", "ph_modal_top_frac", "ph_pair_class_agreement", "ph_sensitivity_state",
                  "ph_P_off_median_main", "ph_P_off_q25_main", "ph_P_on_median_main", "ph_rule_version_row"):
            out[c] = ""
        out["ph_label_source"] = note
    out.loc[out.ph_pending.astype(bool), "ph_class"] = "unstable_or_unresolved"
    # F15: a state that is not one of the three pre-registered classes must not be ranked silently as class 2.
    raw = out["ph_class"].astype(str)
    bad = ~raw.isin(list(CLASS_ORDER))
    out["ph_class_valid"] = ~bad
    out["ph_class_raw"] = raw
    if bad.any():
        out.loc[bad, "ph_class_reason"] = ("UNKNOWN pH class '" + raw[bad].astype(str) + "' is not one of "
                                           + str(sorted(CLASS_ORDER)) + " -> flagged, not ranked as a class; original reason: "
                                           + out.loc[bad, "ph_class_reason"].astype(str))
        out.loc[bad, "ph_class"] = "unknown"
    return out


def _ph_extra(proj, ids):
    """Caveat columns requested after verification wave 1, read from R1b's / D3's own sensitivity tables.

    14(a) ph_label_requires_rebuilt_prep -- True when the pH class is positive/negative but R1b's pre-registered
          'exclude boltz_target_rebuilt' sensitivity (tables/ph_rule_sensitivity_v3.tsv, state_v2_excl_rebuilt_boltz)
          gives a DIFFERENT class.  R1b currently reports unstable_or_unresolved for every design under that
          sensitivity, so the two class-1 labels (db5, 53fc) hold only if boltz_target_rebuilt structures are accepted
          as main clusters.  That is a structure-preparation choice, not an independent confirmation.
    14(b) ph_sensitivity_block_evaluable + ph_n_sensitivity_not_computed -- how much of the rule-v2 sensitivity block
          actually ran.
    14(c) ph_protocol_sensitive / ph_class_apo_free_target -- D3's apo-free-target sensitivity
          (tables/ph_apo_target_sensitivity_v3.tsv); 'not available' while that table does not exist.
    """
    out = pd.DataFrame(index=ids)
    s = _read(proj, "tables/ph_rule_sensitivity_v3.tsv")
    s = s.drop_duplicates("design_id", keep="last").set_index("design_id") if (not s.empty and "design_id" in s.columns) else pd.DataFrame()
    gets = lambda d, c: (s.at[d, c] if (not s.empty and d in s.index and c in s.columns) else np.nan)   # noqa: E731
    out["ph_state_excl_rebuilt_boltz"] = [gets(d, "state_v2_excl_rebuilt_boltz") for d in ids]
    out["ph_n_main_excl_rebuilt"] = [gets(d, "n_main_excl_rebuilt") for d in ids]
    out["ph_state_af2_only"] = [gets(d, "state_v2_af2_only") for d in ids]
    out["ph_state_boltz_only"] = [gets(d, "state_v2_boltz_only") for d in ids]
    out["ph_sensitivity_block_evaluable"] = [gets(d, "sensitivity_block_evaluable") for d in ids]
    out["ph_n_sensitivity_total"] = [gets(d, "n_sensitivity_total") for d in ids]
    out["ph_n_sensitivity_not_computed"] = [gets(d, "n_sensitivity_not_computed") for d in ids]
    out["ph_sensitivity_not_computed_reason"] = [gets(d, "sensitivity_not_computed_reason") for d in ids]
    # 14(c): D3's per-design apo table is preferred (one row per design x free_target_source); the older
    # cluster-level table is the fallback.
    ad = _read(proj, "tables/ph_apo_target_sensitivity_v3_designs.tsv")
    if not ad.empty and {"design_id", "free_target_source", "state"} <= set(ad.columns):
        cut = ad[ad.free_target_source.astype(str) == "cut"].drop_duplicates("design_id", keep="last").set_index("design_id")
        apo = ad[ad.free_target_source.astype(str) == "apo"].drop_duplicates("design_id", keep="last").set_index("design_id")
        g1 = lambda fr, d, c: (str(fr.at[d, c]) if (d in fr.index and c in fr.columns and str(fr.at[d, c]) not in ("nan", "")) else "not available")  # noqa: E731
        out["ph_class_cut_free_target"] = [g1(cut, d, "state") for d in ids]
        out["ph_class_apo_free_target"] = [g1(apo, d, "state") for d in ids]
        out["ph_protocol_sensitive"] = [g1(apo, d, "protocol_sensitive") if d in apo.index else "not available" for d in ids]
        out["ph_apo_source_table"] = "ph_apo_target_sensitivity_v3_designs.tsv"
    else:
        a = _read(proj, "tables/ph_apo_target_sensitivity_v3.tsv")
        if a.empty or "design_id" not in a.columns or "design_class_apo" not in a.columns:
            out["ph_protocol_sensitive"] = "not available"
            out["ph_class_apo_free_target"] = "not available"
            out["ph_class_cut_free_target"] = "not available"
            out["ph_apo_source_table"] = "not available"
        else:
            ai = a.dropna(subset=["design_class_apo"]).drop_duplicates("design_id", keep="last").set_index("design_id")
            geta = lambda d, c: (str(ai.at[d, c]) if (d in ai.index and c in ai.columns and str(ai.at[d, c]) not in ("nan", "")) else "not available")  # noqa: E731
            out["ph_protocol_sensitive"] = [geta(d, "design_protocol_sensitive") for d in ids]
            out["ph_class_apo_free_target"] = [geta(d, "design_class_apo") for d in ids]
            out["ph_class_cut_free_target"] = [geta(d, "design_class_cut") for d in ids]
            out["ph_apo_source_table"] = "ph_apo_target_sensitivity_v3.tsv (cluster-level fallback)"
    # NEW (coordinator request): R1a's boltz_target_rebuilt CHAIN-ASSIGNMENT sensitivity.  The C3 chain assignment of
    # a rebuilt Boltz target is decided by ~0.01-0.02 A of fit noise (R1a finding F02), so rule v2 is re-run under
    # three assignments: 'identity' (what the Boltz YAML implies: template chain X -> model chain X), 'min_clash'
    # and 'fit' (the published choice, lowest robust RMSD).  A class that holds under only some assignments is not
    # a property of the design.
    asn = _read(proj, "tables/boltz_rebuild_assignment_sensitivity_v3_rulev2.tsv")
    if asn.empty or not {"design_id", "assignment_mode", "state"} <= set(asn.columns):
        out["ph_assignment_sensitive"] = "not tested"
        out["ph_class_by_assignment"] = "not tested"
        out["ph_class_assignment_identity"] = "not tested"
        out["ph_class_assignment_min_clash"] = "not tested"
        out["ph_class_assignment_fit"] = "not tested"
    else:
        piv = {}
        for d_, grp in asn.groupby("design_id"):
            piv[str(d_)] = {str(m): str(s) for m, s in zip(grp.assignment_mode, grp.state)}
        def _one(d, mode):
            return piv.get(d, {}).get(mode, "not tested")
        out["ph_class_assignment_identity"] = [_one(d, "identity") for d in ids]
        out["ph_class_assignment_min_clash"] = [_one(d, "min_clash") for d in ids]
        out["ph_class_assignment_fit"] = [_one(d, "fit") for d in ids]
        sens, summary = [], []
        for d in ids:
            modes = piv.get(d)
            if not modes:
                sens.append("not tested"); summary.append("not tested"); continue
            vals = {m: modes.get(m, "") for m in ("identity", "min_clash", "fit") if modes.get(m)}
            sens.append(str(len(set(vals.values())) > 1))
            summary.append("; ".join(f"{m}={v}" for m, v in vals.items()))
        out["ph_assignment_sensitive"] = sens
        out["ph_class_by_assignment"] = summary
    return out


def gates(proj, u, ids, dev, nsum, ph_table, quality_table, g3tab):
    g = pd.DataFrame(index=pd.Index(ids, name="design_id"))
    seq = u.sequence.reindex(ids).fillna("")
    HUMAN = open(os.path.join(proj, "targets/human.fasta")).read().split("\n", 1)[1].replace("\n", "")
    MOUSE = open(os.path.join(proj, "targets/mouse.fasta")).read().split("\n", 1)[1].replace("\n", "")
    ok1 = seq.map(lambda s: bool(s) and not (set(s) - AA) and 70 <= len(s) <= 100 and "C" not in s and s not in (HUMAN, MOUSE)) & ~seq.duplicated() & ~pd.Index(ids).str.startswith("cal_")
    g["G1_sequence"] = fs.tri(ok1, np.ones(len(ids), bool))
    g["G1_sequence_reason"] = ["" if o else "illegal/duplicate/out-of-range sequence" for o in ok1]
    ur = u.reindex(ids)
    # G2: 'known' requires two models AND both numbers present -- a NaN ipSAE/iPAE is pending, not fail (F16)
    g2_known = (ur.af2_h_n_models == 2) & ur.af2_h_ipsae_min.notna() & ur.af2_h_ipae_mean.notna()
    g["G2_af2_human"] = fs.tri((ur.af2_h_ipsae_min >= 0.65) & (ur.af2_h_ipae_mean <= 7), g2_known)
    g["G2_af2_human_reason"] = [("" if s == "pass" else
                                 (("fewer than 2 AF2 human models" if not (ur.af2_h_n_models.get(d, np.nan) == 2)
                                   else "AF2 human ipSAE/iPAE missing (NaN)") if s == "pending" else
                                  f"worst ipSAE {ur.af2_h_ipsae_min.get(d, np.nan):.3f} (<0.65) / mean iPAE {ur.af2_h_ipae_mean.get(d, np.nan):.2f} (>7)"))
                                for d, s in g.G2_af2_human.items()]
    # G3 comes from the pinned audit config; a NaN table aggregate is already 'pending' there (F16)
    g["G3_boltz_human_seeds"] = g3tab["G3_executed"].reindex(ids)
    g["G3_boltz_human_seeds_reason"] = g3tab["G3_executed_reason"].reindex(ids).fillna("")
    g["g3_seeds_used"] = g3tab["g3_seeds_used_executed"].reindex(ids).fillna("")
    g["g3_seeds_below_0.30"] = g3tab["seeds_below_0p30"].reindex(ids).fillna("")
    g["g3_config"] = f"pinned:{g3a.V4_CONFIG} (g3_verdict.json not read)"
    # G4: a NaN boolean with the RMSD present is pending, not fail (F16)
    g4_bool = _tribool(ur.get("pose_h_consistent_le2A", pd.Series(np.nan, index=ids)))
    g["G4_pose_human"] = fs.tri(g4_bool == True, g4_bool.notna())             # noqa: E712
    g["G4_pose_human_reason"] = [("" if s == "pass" else ("no cross-model pose check / pose flag missing (NaN)" if s == "pending" else
                                  f"worst cross-model binder CA RMSD {ur.pose_h_worst_pair_rmsd_A.get(d, np.nan):.2f} A > 2.0"))
                                 for d, s in g.G4_pose_human.items()]
    g["G5_af2_seed_replicate"] = fs.tri(ur.af2_h_rep_ipsae_min >= 0.50, ur.af2_h_rep_n.notna() & ur.af2_h_rep_ipsae_min.notna())
    g["G5_af2_seed_replicate_reason"] = [("" if s == "pass" else ("no AF2 seed replicate / replicate ipSAE missing (NaN)" if s == "pending" else "replicate worst ipSAE < 0.50")) for d, s in g.G5_af2_seed_replicate.items()]
    st6, why6, sum6, psrc6 = _g6(proj, u, ids, quality_table)
    g["G6_structure_quality_Qmain"], g["G6_structure_quality_Qmain_reason"], g["structure_quality_summary"] = st6, why6, sum6
    g["g6_pose_kept_source"] = psrc6
    g["G7_developability"], g["G7_developability_reason"] = _g7_v2(dev, ids)
    g["G8_novelty"], g["G8_novelty_reason"] = _g8_strict(nsum, ids)
    g["n_pass"] = (g[GATE_COLS] == "pass").sum(axis=1)
    g["n_fail"] = (g[GATE_COLS] == "fail").sum(axis=1)
    g["n_pending"] = (g[GATE_COLS] == "pending").sum(axis=1)
    g["gates_all_pass"] = g.n_pass == len(GATE_COLS)
    g["gates_failed"] = [",".join(c.split("_")[0] for c in GATE_COLS if g.at[d, c] == "fail") for d in ids]
    g["gates_pending"] = [",".join(c.split("_")[0] for c in GATE_COLS if g.at[d, c] == "pending") for d in ids]
    return g


# ---------------------------------------------------------------------------- build

def build(proj=PROJ, pool=f"{PROJ}/tables/research_set_v2.tsv", ph_table="tables/ph_mechanism_v3.tsv",
          quality_table="tables/coordinate_quality_v3.tsv", build_id="", max_rows_per_family=3, defective=(3,)):
    u = pd.read_csv(os.path.join(proj, "tables/unified_candidates.tsv"), sep="\t", index_col=0, low_memory=False)
    ids = g3a.read_pool(pool, u.index) if pool != "all" else list(u.index)
    if not ids:
        raise SystemExit(f"empty pool: {pool}")
    ur = u.reindex(ids)
    dev = _read(proj, "tables/shortlist_developability.tsv")
    dev = dev.set_index("design_id") if not dev.empty else dev
    import glob
    nfr = [pd.read_csv(f, sep="\t", low_memory=False) for f in sorted(glob.glob(f"{proj}/novelty/research_set_v*/novelty_summary.tsv"))]
    nsum = pd.concat(nfr, ignore_index=True).drop_duplicates("design_id", keep="last").set_index("design_id") if nfr else pd.DataFrame()
    g3tab = g3a.audit(u, ids, defective)
    g3tab["pool"] = os.path.basename(str(pool))
    g3tab["v4_pinned_config"] = g3a.V4_CONFIG
    g3tab["v3_text_defective_seeds"] = ",".join(map(str, defective))
    if build_id:
        g3tab["build_id"] = build_id
    t = gates(proj, u, ids, dev, nsum, ph_table, quality_table, g3tab)
    t = t.join(_ph(proj, ids, ph_table))
    t.insert(0, "sequence", ur.sequence.values)
    t["length"] = ur.length.values
    t["family_root_id"] = ur.root_id.values
    t["parent_id"] = ur.parent_id.values
    t["generator"] = ur.generator.values
    t["seq_sha256"] = [ri.seq_sha256(s) for s in t.sequence.fillna("")]
    # ---- evidence axes (reported separately; never summed into one winner score)
    t["human_support_min_af2worst_boltzmedian"] = np.minimum(ur.af2_h_ipsae_min, ur.boltz_h_ipsae_median).values
    t["af2_h_ipsae_min"] = ur.af2_h_ipsae_min.values
    t["af2_h_ipae_mean"] = ur.af2_h_ipae_mean.values
    t["boltz_h_ipsae_median"] = ur.boltz_h_ipsae_median.values
    t["boltz_h_ipsae_min"] = ur.boltz_h_ipsae_min.values
    t["af2_m_ipsae_min"] = ur.af2_m_ipsae_min.values
    t["boltz_m_ipsae_median"] = ur.boltz_m_ipsae_median.values
    pm = ur.get("pose_m_consistent_le2A", pd.Series(False, index=ids)).fillna(False).astype(float)
    t["score_mouse_structure_compat_UNVALIDATED"] = ((pm + (ur.boltz_m_ipsae_median / 0.6).clip(upper=1).fillna(0)
                                                      + (ur.af2_m_ipsae_min / 0.65).clip(upper=1).fillna(0)) / 3).values
    t["mouse_protocol_note"] = "structure compatibility only; protocol NOT validated (AUC 0.39/0.52); not a binding claim"
    t["novelty_level_blog"] = [(int(nsum.at[d, "novelty_level"]) if (not nsum.empty and d in nsum.index and nsum.at[d, "novelty_level"] == nsum.at[d, "novelty_level"]) else np.nan) for d in ids]
    t["novelty_struct_level"] = [(str(nsum.at[d, "structural_level"]) if (not nsum.empty and d in nsum.index) else "") for d in ids]
    t["novelty_seq_max_pident"] = [(float(nsum.at[d, "seq_max_pident"]) if (not nsum.empty and d in nsum.index and nsum.at[d, "seq_max_pident"] == nsum.at[d, "seq_max_pident"]) else np.nan) for d in ids]
    for c in ("his_count", "net_charge_pH7p4", "net_charge_pH6p0", "pI", "longest_low_complexity_run", "max_kd_window19",
              "nglyc_sequon", "his_tag_mimic", "seqflags"):
        t[f"dev_{c}"] = [(dev.at[d, c] if (not dev.empty and d in dev.index and c in dev.columns) else "") for d in ids]
    t["n_binder_his"] = ur.get("n_binder_his", pd.Series(np.nan, index=ids)).values
    t["ph_P_legacy_mc_median_termini_on"] = ur.get("ph_P_mc_median", pd.Series(np.nan, index=ids)).values
    t["ph_legacy_v1_state"] = ur.get("ph_mechanism_state", pd.Series("", index=ids)).values
    # F18: wherever a v3 (rule v2) row exists the legacy v1 label is superseded and must be shown as such, so a
    # stale 'consistent_positive_site_mechanism' can never be read as a current positive label.
    t["ph_legacy_v1_state_status"] = np.where(~t.ph_pending.astype(bool) & (t.ph_legacy_v1_state.astype(str) != ""),
                                              "superseded by rule v2", np.where(t.ph_legacy_v1_state.astype(str) != "", "legacy only (no v3 row)", ""))
    t["ph_legacy_v1_state_display"] = [(f"{s} [superseded by rule v2]" if st == "superseded by rule v2" else str(s))
                                       for s, st in zip(t.ph_legacy_v1_state.astype(str), t.ph_legacy_v1_state_status)]
    # a design named as a reference in the pre-registered documents carries that note wherever it appears
    t["preregistered_note"] = [REFERENCE_DESIGNS.get(d, "") for d in ids]
    t = t.join(_ph_extra(proj, ids))
    # 14(d) family drift: every row of a multi-row family says so, because the members are point-mutation variants
    fam_all = pd.Series(ur.root_id.values, index=ids).astype(str)
    fam_counts = fam_all.value_counts()
    t["family_n_in_pool"] = fam_all.map(fam_counts).astype(int)
    t["family_drift_note"] = [(f"same backbone family as {f}: members are point-mutation variants of one design "
                               f"({int(fam_counts[f])} members in this pool) -- not independent backbone evidence")
                              if fam_counts[f] > 1 else "" for f in fam_all]
    # P_off 25 % quantile of the main clusters (rules v4 section 4).  A design WITHOUT that quantity cannot be ordered
    # by it, so it goes into a second tier inside its class (ph_order_tier 1) and only then uses the legacy
    # multi-conformer median -- a design with no v4 pH analysis can never outrank one that has it.
    q25 = pd.to_numeric(t["ph_P_off_q25_main"], errors="coerce")
    t["ph_order_quantity"] = q25.where(q25.notna(), pd.to_numeric(t["ph_P_legacy_mc_median_termini_on"], errors="coerce"))
    t["ph_order_tier"] = np.where(q25.notna(), 0, 1)
    t["ph_order_quantity_source"] = np.where(q25.notna(), "P_off_q25_main (ph_mechanism_v3)", "legacy P_on median over <=8 conformers (ph_mechanism_rule_v1 input) -- NOT a v4 quantity; ordered after every design that has one")
    # 14(a): does the class survive R1b's 'exclude boltz_target_rebuilt' sensitivity?
    excl = t["ph_state_excl_rebuilt_boltz"].astype(str)
    decisive = t.ph_class.isin(["positive_multisource", "negative_persistent"])
    t["ph_label_requires_rebuilt_prep"] = decisive & excl.isin(list(CLASS_ORDER)) & (excl != t.ph_class.astype(str))
    cav1 = np.where(t.ph_label_requires_rebuilt_prep,
                    "label requires accepting boltz_target_rebuilt structures as main clusters: "
                    "R1b's exclude-rebuilt sensitivity gives '" + excl + "' (n_main_excl_rebuilt="
                    + t.ph_n_main_excl_rebuilt.astype(str) + ")", "")
    # the chain-assignment caveat: name the modes under which the class does NOT hold
    cav2 = np.where(t.ph_assignment_sensitive.astype(str) == "True",
                    "class depends on the rebuilt-target CHAIN ASSIGNMENT (" + t.ph_class_by_assignment.astype(str)
                    + "); the published label uses 'fit', the Boltz YAML implies 'identity'", "")
    cav3 = np.where(t.ph_protocol_sensitive.astype(str).str.lower().isin(["true", "1", "yes"]),
                    "class changes with the free-target protocol (cut=" + t.ph_class_cut_free_target.astype(str)
                    + " vs apo=" + t.ph_class_apo_free_target.astype(str) + ")", "")
    t["ph_label_caveat"] = [" | ".join([x for x in trio if x]) for trio in zip(cav1, cav2, cav3)]
    # ---- missing evidence (F14: a design WITH a v3 row but insufficient evidence must say why here, not only in
    # ph_class_reason; and a non-evaluated sensitivity block is missing evidence too)
    def _ph_missing(d):
        out = []
        if bool(t.at[d, "ph_pending"]):
            return ["ph_mechanism_v3"]
        ins = str(t.at[d, "ph_insufficient_evidence"]).strip().lower() in ("true", "1", "yes")
        nm, nf = pd.to_numeric(pd.Series([t.at[d, "ph_n_main"]]), errors="coerce").iloc[0], pd.to_numeric(pd.Series([t.at[d, "ph_n_families_main"]]), errors="coerce").iloc[0]
        if ins or (nm == nm and nm < 4) or (nf == nf and nf < 2):
            bits = []
            if nm == nm:
                bits.append(f"n_main={int(nm)}" + ("<4" if nm < 4 else ""))
            if nf == nf:
                bits.append(f"n_families_main={int(nf)}" + ("<2" if nf < 2 else ""))
            out.append("ph_insufficient_evidence(" + ",".join(bits) + ")")
        npairs = pd.to_numeric(pd.Series([t.at[d, "ph_pair_class_agreement"]]), errors="coerce").iloc[0]
        if not (npairs == npairs):
            out.append("ph_paired_dP_not_computed")
        ev = str(t.at[d, "ph_sensitivity_block_evaluable"]).strip().lower()
        nnc = pd.to_numeric(pd.Series([t.at[d, "ph_n_sensitivity_not_computed"]]), errors="coerce").iloc[0]
        if ev in ("false", "0", "no") or (nnc == nnc and nnc > 0):
            out.append(f"pH sensitivity block not computed({'' if not (nnc == nnc) else int(nnc)} cluster(s))")
        if bool(t.at[d, "ph_label_requires_rebuilt_prep"]):
            out.append("ph_label_depends_on_boltz_target_rebuilt")
        if str(t.at[d, "ph_protocol_sensitive"]) == "not available":
            out.append("ph_apo_free_target_sensitivity_not_available")
        elif str(t.at[d, "ph_protocol_sensitive"]).strip().lower() in ("true", "1", "yes"):
            out.append("ph_class_changes_with_free_target_protocol")
        asn_ = str(t.at[d, "ph_assignment_sensitive"])
        if asn_ == "not tested":
            out.append("ph_rebuilt_chain_assignment_sensitivity_not_tested")
        elif asn_ == "True":
            out.append("ph_class_depends_on_rebuilt_chain_assignment")
        return out
    t["missing_evidence"] = [";".join([x for x in [
        ("gates_pending:" + t.at[d, "gates_pending"]) if t.at[d, "gates_pending"] else "",
        ";".join(_ph_missing(d)),
        str(ur.at[d, "missing_evidence"]) if ("missing_evidence" in ur.columns and isinstance(ur.at[d, "missing_evidence"], str) and ur.at[d, "missing_evidence"]) else "",
    ] if x]) for d in ids]
    # ---- list assignment
    role, why = [], []
    for d in ids:
        cls = t.at[d, "ph_class"]
        if t.at[d, "n_fail"] > 0:
            role.append("reference"); why.append(f"gate fail: {t.at[d, 'gates_failed']}")
        elif cls == "negative_persistent":
            role.append("reference"); why.append("pH class 3 negative_persistent -> reference_only, not a research candidate"
                                                 + ("; " + REFERENCE_DESIGNS[d] if d in REFERENCE_DESIGNS else ""))
        else:
            role.append("candidate"); why.append("")
    t["v4_role"] = role
    t["v4_role_reason"] = why
    t["ph_class_rank"] = t.ph_class.map(CLASS_ORDER).fillna(1).astype(int)
    # ---- ordering (NO total score; NO identity cap). Family display cap applied afterwards.
    # F03: 'gates complete' tier.  The candidate set is "no gate fails and not class 3", which includes designs whose
    # gates are mostly PENDING (e.g. only G1/G2 evaluated).  Those used to sort level with fully evaluated designs and
    # could head list P purely on a pH label, while fully evaluated designs were hidden by the family cap.  Within the
    # same pH class and ph_order_tier, designs with ALL gates evaluated now come first; the pending gates are printed
    # in the row (gates_pending_display) so a reader cannot miss them.
    t["gates_complete_tier"] = np.where(t.n_pending == 0, 0, 1)
    t["gates_pending_display"] = ["" if not p else "pending: " + p for p in t.gates_pending]
    cand = t[t.v4_role == "candidate"].copy()
    ordP = cand.assign(_id=cand.index).sort_values(
        ["ph_class_rank", "gates_complete_tier", "ph_order_tier", "ph_order_quantity", "human_support_min_af2worst_boltzmedian", "_id"],
        ascending=[True, True, True, False, False, True], kind="mergesort", na_position="last").drop(columns="_id")
    ordX = cand.assign(_id=cand.index).sort_values(
        ["gates_complete_tier", "score_mouse_structure_compat_UNVALIDATED", "human_support_min_af2worst_boltzmedian", "_id"],
        ascending=[True, False, False, True], kind="mergesort", na_position="last").drop(columns="_id")

    def cap(order, name):
        per, rows = {}, []
        for i, d in enumerate(order.index, 1):
            fam = str(order.at[d, "family_root_id"])
            per[fam] = per.get(fam, 0) + 1
            rows.append(dict(design_id=d, list_name=name, list_rank_uncapped=i, family_rank=per[fam],
                             displayed=per[fam] <= max_rows_per_family))
        r = pd.DataFrame(rows).set_index("design_id")
        disp = r[r.displayed].copy()
        disp["list_rank"] = range(1, len(disp) + 1)
        return r, disp

    rP, dispP = cap(ordP, "P")
    rX, dispX = cap(ordX, "X")
    t["P_rank_uncapped"] = rP.list_rank_uncapped.reindex(t.index)
    t["P_family_rank"] = rP.family_rank.reindex(t.index)
    t["P_displayed"] = rP.displayed.reindex(t.index).fillna(False)
    t["X_rank_uncapped"] = rX.list_rank_uncapped.reindex(t.index)
    t["X_family_rank"] = rX.family_rank.reindex(t.index)
    t["X_displayed"] = rX.displayed.reindex(t.index).fillna(False)
    t["v4_status"] = np.where(t.v4_role == "reference", "reference",
                              np.where(t.P_displayed | t.X_displayed, "listed", "eligible_not_displayed_family_cap"))
    fam_n = cand.family_root_id.astype(str).value_counts()
    t["family_n_eligible_candidates"] = t.family_root_id.astype(str).map(fam_n).fillna(0).astype(int)
    t["n_eligible_candidates_pool"] = int(len(cand))
    t["n_families_eligible_pool"] = int(cand.family_root_id.nunique())
    t["rules_version"] = RULES_VERSION
    t["ph_rule_version"] = t["ph_label_source"]
    if build_id:
        t["build_id"] = build_id

    LIST_COLS = (["design_id", "list_name", "list_rank", "family_rank", "v4_status", "gates_complete_tier",
                  "gates_pending_display", "ph_class", "ph_class_valid", "ph_class_raw", "ph_class_reason",
                  "ph_label_source", "ph_insufficient_evidence", "ph_leaning", "ph_n_clusters", "ph_n_main",
                  "ph_n_families_main", "ph_fam_af2_frac_pos", "ph_fam_boltz_frac_pos", "ph_modal_top_site",
                  "ph_pair_class_agreement", "ph_sensitivity_state",
                  "ph_label_requires_rebuilt_prep", "ph_label_caveat", "ph_state_excl_rebuilt_boltz", "ph_n_main_excl_rebuilt",
                  "ph_state_af2_only", "ph_state_boltz_only", "ph_sensitivity_block_evaluable", "ph_n_sensitivity_total",
                  "ph_n_sensitivity_not_computed", "ph_sensitivity_not_computed_reason",
                  "ph_protocol_sensitive", "ph_class_apo_free_target", "ph_class_cut_free_target", "ph_apo_source_table",
                  "ph_assignment_sensitive", "ph_class_by_assignment", "ph_class_assignment_identity",
                  "ph_class_assignment_min_clash", "ph_class_assignment_fit",
                  "ph_P_off_q25_main", "ph_P_off_median_main", "ph_order_quantity", "ph_order_tier", "ph_order_quantity_source", "ph_pending",
                  "ph_legacy_v1_state", "ph_legacy_v1_state_status", "ph_legacy_v1_state_display",
                  "ph_P_legacy_mc_median_termini_on", "preregistered_note", "family_drift_note", "family_n_in_pool",
                  "human_support_min_af2worst_boltzmedian", "af2_h_ipsae_min", "boltz_h_ipsae_median",
                  "score_mouse_structure_compat_UNVALIDATED", "mouse_protocol_note", "af2_m_ipsae_min", "boltz_m_ipsae_median"]
                 + GATE_COLS + [c + "_reason" for c in GATE_COLS]
                 + ["g3_seeds_used", "g3_seeds_below_0.30", "g3_config", "structure_quality_summary", "g6_pose_kept_source",
                    "novelty_level_blog", "novelty_struct_level", "novelty_seq_max_pident",
                    "dev_his_count", "dev_net_charge_pH7p4", "dev_net_charge_pH6p0", "dev_pI",
                    "dev_longest_low_complexity_run", "dev_max_kd_window19", "dev_nglyc_sequon", "dev_his_tag_mimic", "dev_seqflags",
                    "n_binder_his", "missing_evidence", "family_root_id", "family_n_eligible_candidates",
                    "n_eligible_candidates_pool", "n_families_eligible_pool", "parent_id", "length", "sequence", "seq_sha256",
                    "rules_version", "ph_rule_version"] + (["build_id"] if build_id else []))

    def view(disp):
        v = t.reindex(disp.index).copy()
        v["list_name"] = disp.list_name; v["list_rank"] = disp.list_rank; v["family_rank"] = disp.family_rank
        v = v.reset_index().rename(columns={"index": "design_id"})
        return v[[c for c in LIST_COLS if c in v.columns]].sort_values("list_rank")

    listP, listX = view(dispP), view(dispX)
    refi = t[t.v4_role == "reference"].copy()
    refi = refi.assign(_id=refi.index).sort_values(["ph_class_rank", "_id"]).drop(columns="_id")
    refi["list_name"] = "reference"; refi["list_rank"] = range(1, len(refi) + 1); refi["family_rank"] = np.nan
    refi = refi.reset_index().rename(columns={"index": "design_id"})
    refi["reference_reason"] = [t.at[d, "v4_role_reason"] for d in refi.design_id]
    listR = refi[[c for c in LIST_COLS if c in refi.columns] + ["reference_reason"]].copy()
    for d, note in REFERENCE_DESIGNS.items():                                       # pre-registered reference designs always carry their note, also when they only failed a gate
        m = listR.design_id == d
        if m.any():
            cur = listR.loc[m, "reference_reason"].astype(str)
            listR.loc[m, "reference_reason"] = np.where(cur.str.contains(note, regex=False), cur, cur + " | " + note)
    side = sidebyside(proj, t, build_id)
    sens = sensitivity(proj, t, cand, max_rows_per_family, build_id)
    return dict(candidates=t, listP=listP, listX=listX, listR=listR, sidebyside=side, sensitivity=sens,
                g3_audit=g3tab, pool_ids=ids, n_pool=len(ids))


def sidebyside(proj, t, build_id=""):
    """every pool design with its v1 / v2 / v3 (strict + seqonly) SUBMISSION-selection status from the existing,
    unmodified tables, the currently published tables/final_selection.tsv tier, and its v4 status."""
    s = pd.DataFrame(index=t.index)
    for v in ("1", "2", "3"):
        for g8 in ("strict", "seqonly"):
            d = _read(proj, f"tables/final_selection_v{v}_{g8}.tsv")
            sel = d.set_index("design_id") if (not d.empty and "design_id" in d.columns) else pd.DataFrame()
            s[f"v{v}_{g8}_selected"] = [bool(not sel.empty and x in sel.index) for x in t.index]
            s[f"v{v}_{g8}_rank"] = [(float(sel.at[x, "rank"]) if (not sel.empty and x in sel.index and "rank" in sel.columns) else np.nan) for x in t.index]
    pub = _read(proj, "tables/final_selection.tsv")
    pubi = pub.set_index("design_id") if (not pub.empty and "design_id" in pub.columns) else pd.DataFrame()
    s["published_final_selection_tier"] = [(str(pubi.at[x, "tier"]) if (not pubi.empty and x in pubi.index and "tier" in pubi.columns) else "") for x in t.index]
    s["published_final_selection_rank"] = [(float(pubi.at[x, "rank"]) if (not pubi.empty and x in pubi.index) else np.nan) for x in t.index]
    s["published_final_selection_role"] = [(str(pubi.at[x, "role"]) if (not pubi.empty and x in pubi.index and "role" in pubi.columns) else "") for x in t.index]
    keep = ["ph_class", "ph_class_valid", "ph_class_raw", "ph_label_source", "ph_insufficient_evidence", "ph_leaning",
            "ph_n_main", "ph_n_families_main", "ph_P_off_q25_main", "ph_pending",
            "ph_label_requires_rebuilt_prep", "ph_label_caveat", "ph_state_excl_rebuilt_boltz", "ph_n_main_excl_rebuilt",
            "ph_sensitivity_block_evaluable", "ph_n_sensitivity_not_computed", "ph_protocol_sensitive",
            "ph_class_apo_free_target", "ph_class_cut_free_target", "ph_assignment_sensitive", "ph_class_by_assignment", "ph_legacy_v1_state", "ph_legacy_v1_state_status", "ph_legacy_v1_state_display",
            "ph_P_legacy_mc_median_termini_on", "preregistered_note", "family_drift_note", "family_n_in_pool",
            "gates_complete_tier", "gates_pending_display", "g6_pose_kept_source",
            "ph_order_quantity", "ph_order_tier", "ph_order_quantity_source",
            "human_support_min_af2worst_boltzmedian", "score_mouse_structure_compat_UNVALIDATED",
            "v4_role", "v4_role_reason", "v4_status", "P_rank_uncapped", "P_displayed", "X_rank_uncapped", "X_displayed",
            "family_root_id", "family_n_eligible_candidates", "n_eligible_candidates_pool", "n_families_eligible_pool",
            "novelty_level_blog", "novelty_struct_level", "missing_evidence", "rules_version",
            "g3_seeds_used", "g3_config"] + GATE_COLS + ["n_fail", "n_pending", "gates_all_pass", "gates_failed", "gates_pending"]
    out = pd.concat([t[[c for c in keep if c in t.columns]], s], axis=1)
    out["v3_to_v4_status_change"] = [_v3_v4_change(out.loc[d]) for d in out.index]
    if build_id:
        out["build_id"] = build_id
    out.index.name = "design_id"
    return out.reset_index()


def _v3_v4_change(r):
    was = bool(r.get("v3_strict_selected", False))
    now = r.get("v4_status", "")
    if was and now == "reference":
        return "v3-selected -> v4 reference"
    if was and now != "reference":
        return "v3-selected -> v4 listed/eligible"
    if (not was) and now == "listed":
        return "not v3-selected -> v4 listed"
    return "unchanged (not selected in v3 submission list)"


def sensitivity(proj, t, cand, max_rows_per_family=3, build_id=""):
    """SAME gates, different orderings (rules v4 section 0.4 / task R2.2).  Shows where the order changes; the
    'dedup AF2' variants replace the pH label by the one the independent review recomputed after removing the AF2
    seed-replicate near-duplicates (reports/independent_review_20261009/ph_rule_sensitivity.tsv)."""
    sens = _read(proj, "reports/independent_review_20261009/ph_rule_sensitivity.tsv")
    dedup = {}
    if not sens.empty and "mode" in sens.columns:
        s = sens[sens["mode"] == "exclude_af2_seed_replicates"].drop_duplicates("design_id", keep="last").set_index("design_id")
        dedup = {d: LEGACY_TO_V4.get(str(s.at[d, "state"]), "unstable_or_unresolved") for d in s.index}
    c = cand.copy()
    c["cls_dedup_rank"] = [CLASS_ORDER.get(dedup.get(d, c.at[d, "ph_class"]), 1) for d in c.index]
    c["cls_dedup"] = [dedup.get(d, "") for d in c.index]
    c["_id"] = c.index
    hs, ms, pq, pt = "human_support_min_af2worst_boltzmedian", "score_mouse_structure_compat_UNVALIDATED", "ph_order_quantity", "ph_order_tier"
    gt = "gates_complete_tier"
    c["_q25_only"] = pd.to_numeric(c["ph_P_off_q25_main"], errors="coerce")       # F04: the LITERAL v4 quantity, NaN when absent
    orders = {
        "pH-first (list P, v4 labels)": (["ph_class_rank", gt, pt, pq, hs, "_id"], [True, True, True, False, False, True]),
        "pH-first (labels recomputed WITHOUT AF2 near-duplicates)": (["cls_dedup_rank", gt, pt, pq, hs, "_id"], [True, True, True, False, False, True]),
        "human-only (min AF2 worst / Boltz median)": ([hs, "_id"], [False, True]),
        "mouse-only (structure compatibility, UNVALIDATED)": ([ms, "_id"], [False, True]),
        # F04: this row used to be labelled 'P_off q25 only' but actually ranked on ph_order_quantity, which falls back
        # to the legacy v1 P_on median when q25 is absent -- so its top design was one WITHOUT any v4 pH analysis.
        # Both definitions are now reported, truthfully labelled.
        "pH-ordering-quantity only (q25 where present, else legacy v1 P_on median; no class, no tier)": ([pq, hs, "_id"], [False, False, True]),
        "pH quantity only, LITERAL P_off_q25_main (designs without it are unranked/last)": (["_q25_only", hs, "_id"], [False, False, True]),
    }
    rows = []
    for name, (by, asc) in orders.items():
        o = c.sort_values(by, ascending=asc, kind="mergesort", na_position="last")
        per, disp = {}, []
        for d in o.index:
            fam = str(o.at[d, "family_root_id"]); per[fam] = per.get(fam, 0) + 1
            if per[fam] <= max_rows_per_family:
                disp.append(d)
        rows.append(dict(ordering=name, n_candidates=len(o), top1=(disp[0] if disp else ""),
                         top5_family_capped="; ".join(disp[:5]), top10_family_capped="; ".join(disp[:10]),
                         note="same gates G1-G8; no identity cap; family display cap %d" % max_rows_per_family))
    out = pd.DataFrame(rows)
    out["top1_changes_vs_listP"] = out.top1 != (out.top1.iloc[0] if len(out) else "")
    out["dedup_labels_available"] = bool(dedup)
    if build_id:
        out["build_id"] = build_id
    return out


# ---------------------------------------------------------------------------- CLI

def write_outputs(res, outdir, quiet=False):
    os.makedirs(outdir, exist_ok=True)
    files = {}
    for key, name in (("listP", "research_list_v4_P.tsv"), ("listX", "research_list_v4_X.tsv"),
                      ("listR", "research_list_v4_reference.tsv"), ("sidebyside", "final_selection_v4_sidebyside.tsv"),
                      ("sensitivity", "ranking_sensitivity_v4.tsv"), ("g3_audit", "g3_audit_v4.tsv")):
        p = os.path.join(outdir, name)
        d = res[key]
        d.to_csv(p, sep="\t", index=(key == "g3_audit"))
        files[name] = p
    if not quiet:
        t = res["candidates"]
        print(f"pool {res['n_pool']}; gates: " + "; ".join(
            f"{c.split('_')[0]}: pass {int((t[c] == 'pass').sum())} fail {int((t[c] == 'fail').sum())} pending {int((t[c] == 'pending').sum())}" for c in GATE_COLS))
        print("pH classes:", t.ph_class.value_counts().to_dict(), "| label source:", t.ph_label_source.value_counts().to_dict())
        print(f"list P {len(res['listP'])} rows (family-capped), list X {len(res['listX'])}, reference {len(res['listR'])}; "
              f"candidates eligible {int((t.v4_role == 'candidate').sum())} from "
              f"{int(t.n_families_eligible_pool.iloc[0]) if len(t) else 0} family/families, suppressed by family cap "
              f"{int((t.v4_status == 'eligible_not_displayed_family_cap').sum())}")
        print(f"gates all pass (G1-G8, v4): {int(t.gates_all_pass.sum())}; designs with >=1 pending gate: {int((t.n_pending > 0).sum())}")
        print("list P top 5:", list(res["listP"].design_id[:5]))
        print("list X top 5:", list(res["listX"].design_id[:5]))
        print(res["sensitivity"][["ordering", "top1", "top5_family_capped"]].to_string(index=False))
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=f"{PROJ}/tables/research_set_v2.tsv")
    # F06: a bare run used to write straight into PROJ/tables with plain to_csv (no temp file + os.replace), silently
    # replacing the published P/X/reference/sidebyside of the current build.  The default is now a scratch directory;
    # writing into tables/ requires an explicit --outdir AND --allow-tables (publish_lists.py is the only sanctioned
    # writer of the published set, and it does it atomically with a rollback).
    ap.add_argument("--outdir", default=f"{PROJ}/work/publish/_scratch_final_select_v4")
    ap.add_argument("--allow-tables", action="store_true", help="required to let --outdir point at PROJ/tables (not recommended; use publish_lists.py)")
    ap.add_argument("--ph-table", default="tables/ph_mechanism_v3.tsv")
    ap.add_argument("--quality-table", default="tables/coordinate_quality_v3.tsv")
    ap.add_argument("--build-id", default="")
    ap.add_argument("--max-rows-per-family", type=int, default=3)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if os.path.abspath(a.outdir) == os.path.abspath(os.path.join(PROJ, "tables")) and not a.allow_tables:
        raise SystemExit("refusing to write into PROJ/tables without --allow-tables (F06): that would replace the "
                         "published v4 set non-atomically. Use scripts/campaign/publish_lists.py instead.")
    res = build(PROJ, a.pool, a.ph_table, a.quality_table, a.build_id, a.max_rows_per_family)
    write_outputs(res, a.outdir, a.quiet)


if __name__ == "__main__":
    main()

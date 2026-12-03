#!/usr/bin/env python
"""Consistency verifier for the published selection-rules-v4 output set (task R2.4).  Exit code 0 = consistent,
non-zero = at least one inconsistency.  Reads only; never repairs anything.

Checks
  C1 tables/PUBLISHED.json exists and is parseable; it names a build_id, a rules version and the effective G3 config
  C2 every output listed in PUBLISHED.json exists and its sha256 matches the recorded one
  C3 every published .tsv carries the PUBLISHED.json build_id in a build_id column, with no other value
     (this is the mixed-version check: a file from another build is detected even if its sha256 was updated)
  C4 the generated Chinese report carries the same build_id and the same input-manifest hash; when the build
     directory work/publish/<build_id>/ still exists, the report is re-rendered from the staged tables and must be
     byte-identical to the published one
  C5 the lists agree with the candidate table: every list design exists there, list P/X contain no pH class 3 and no
     reference design, the reference list has a non-empty reason per row, family display cap <= 3 per list
  C6 gate columns contain only pass/fail/pending (no NaN) and the required columns are present
  C7 the build's input manifest still verifies, AND no new file matching its glob patterns has appeared since
     (a warning by default, an error with --strict-inputs: the published set is then stale, not inconsistent)
  C8 every design in the candidate table and in the three lists is a member of the published pool
     tables/research_set_v3.tsv

WHAT THIS DOES AND DOES NOT PROVE (verification wave 1, finding F08).  The checks are tamper-EVIDENT against
mistakes and against a single-file edit: a published file is compared both with the sha256 recorded in
PUBLISHED.json and, independently, BYTE FOR BYTE with the staged copy under work/publish/<build_id>/, and its
contents are cross-checked against the candidate table and the pool file.  They are NOT a defence against an
adversary who rewrites the published file, the recorded hash AND the staged copy together: nothing here is signed,
and a consistent rewrite of all three is indistinguishable from a genuine build.

usage: verify_publication.py [--published tables/PUBLISHED.json] [--strict-inputs] [--quiet]
exit code: 0 = consistent, 1 = at least one error.  The reason is always printed (unless --quiet).
"""
import argparse
import json
import os
import sys

import pandas as pd

PROJ = os.environ.get("TNF_PROJ", "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_select_v4 as fsv4   # noqa: E402
import run_identity as ri        # noqa: E402
import write_research_list_v4 as wr  # noqa: E402

REQUIRED_LIST_COLS = ["design_id", "list_name", "list_rank", "ph_class", "ph_class_reason", "ph_label_source",
                      "human_support_min_af2worst_boltzmedian", "score_mouse_structure_compat_UNVALIDATED",
                      "missing_evidence", "family_root_id", "rules_version", "build_id"] + fsv4.GATE_COLS


def _report(errs, warns, checks, bid, quiet):
    """F09(a): ALWAYS print the reason for the exit code, including on the early returns of C1."""
    if quiet:
        return errs, warns, checks
    print(f"verify_publication: build {bid or '<none>'}; {checks} checks; {len(errs)} error(s), {len(warns)} warning(s)")
    for w in warns:
        print("  WARN ", w)
    for e in errs:
        print("  ERROR", e)
    return errs, warns, checks


def verify(proj=PROJ, published="tables/PUBLISHED.json", strict_inputs=False, quiet=False):
    errs, warns, checks = [], [], 0
    pp = os.path.join(proj, published) if not os.path.isabs(published) else published

    def err(c, m):
        errs.append(f"[{c}] {m}")

    # ---- C1
    checks += 1
    if not os.path.exists(pp):
        err("C1", f"{published} does not exist -> nothing is published")
        return _report(errs, warns, checks, "", quiet)
    try:
        pub = json.load(open(pp))
    except Exception as e:                                                      # noqa: BLE001
        err("C1", f"{published} is not valid JSON: {e}")
        return _report(errs, warns, checks, "", quiet)
    bid = str(pub.get("build_id", ""))
    for k in ("build_id", "utc", "rules_version", "input_manifest_sha256", "outputs", "g3_effective"):
        checks += 1
        if not pub.get(k):
            err("C1", f"PUBLISHED.json has no '{k}'")
    man_sha = str(pub.get("input_manifest_sha256", ""))
    if pub.get("g3_effective", {}).get("reads_g3_verdict_json", None) is not False:
        checks += 1
        err("C1", "PUBLISHED.json does not record G3 as pinned (reads_g3_verdict_json must be false in v4)")

    # ---- C2 + C3 + C6
    outs = pub.get("outputs", {})
    for dest, info in sorted(outs.items()):
        p = os.path.join(proj, dest)
        checks += 1
        if not os.path.exists(p):
            err("C2", f"published output missing: {dest}")
            continue
        h = ri.sha256_file(p)
        checks += 1
        if h != info.get("sha256"):
            err("C2", f"{dest}: sha256 {h[:12]} != recorded {str(info.get('sha256'))[:12]}")
        # F08: PUBLISHED.json alone is not independent evidence (an edit that also rewrites the recorded sha256
        # passes C2).  The staged copy under work/publish/<build_id>/ is a second, independent artefact: compare
        # the published file with it BYTE FOR BYTE.
        stage0 = os.path.join(proj, pub.get("stage_dir", f"work/publish/{bid}"))
        staged = os.path.join(stage0, os.path.basename(dest))
        if os.path.exists(staged):
            checks += 1
            if ri.sha256_file(staged) != h:
                err("C2", f"{dest}: differs byte-for-byte from the staged copy {ri.rel(staged, proj)}")
        else:
            warns.append(f"[C2] no staged copy of {dest} to compare against (build directory incomplete)")
        if dest.endswith(".tsv") and not dest.endswith("research_set_v3.tsv"):
            d = pd.read_csv(p, sep="\t", low_memory=False)
            checks += 1
            if "build_id" not in d.columns:
                err("C3", f"{dest}: no build_id column")
            elif len(d) and set(d.build_id.astype(str)) != {bid}:
                err("C3", f"{dest}: build_id values {sorted(set(d.build_id.astype(str)))[:3]} != {bid} (mixed-version output set)")
            if "research_list_v4_" in dest:
                checks += 1
                miss = [c for c in REQUIRED_LIST_COLS if c not in d.columns]
                if miss:
                    err("C6", f"{dest}: missing required columns {miss}")
                for c in fsv4.GATE_COLS:
                    if c in d.columns and len(d):
                        checks += 1
                        # F09(b): under pandas 3 astype(str) keeps NaN, so sorted() over a mixed set raised
                        # TypeError and the verifier died with an uncaught exception instead of reporting [C6].
                        n_nan = int(d[c].isna().sum())
                        vals = sorted({str(x) for x in d[c].dropna()})
                        if n_nan or not set(vals) <= {"pass", "fail", "pending"}:
                            err("C6", f"{dest}: gate column {c} has {n_nan} NaN cell(s) and/or illegal values {vals[:4]}")

    # ---- C4 report
    rep = os.path.join(proj, "reports/redesign_20261010/research_list_v4.md")
    checks += 1
    if not os.path.exists(rep):
        err("C4", "reports/redesign_20261010/research_list_v4.md does not exist")
    else:
        txt = open(rep).read()
        checks += 2
        if bid not in txt:
            err("C4", "the generated report does not carry the PUBLISHED.json build_id")
        if man_sha and man_sha[:16] not in txt:
            err("C4", "the generated report does not carry the published input-manifest hash")
        stage = os.path.join(proj, pub.get("stage_dir", f"work/publish/{bid}"))
        if os.path.isdir(stage) and os.path.exists(os.path.join(stage, "manifest.json")):
            try:
                tmp = os.path.join(stage, "_verify_rerender.md")
                wr.render_from_stage(stage, tmp, proj)
                checks += 1
                if ri.sha256_file(tmp) != ri.sha256_file(rep):
                    err("C4", "re-rendering the report from the staged tables does not reproduce the published report")
                os.remove(tmp)
            except Exception as e:                                              # noqa: BLE001
                warns.append(f"[C4] could not re-render the report from {ri.rel(stage, proj)}: {e}")
        else:
            warns.append(f"[C4] build directory {pub.get('stage_dir', '')} is gone; report checked by build_id/manifest hash only")

    # ---- C5 lists vs candidate table
    sb = os.path.join(proj, "tables/final_selection_v4_sidebyside.tsv")
    checks += 1
    if not os.path.exists(sb):
        err("C5", "tables/final_selection_v4_sidebyside.tsv is missing")
    else:
        s = pd.read_csv(sb, sep="\t", low_memory=False).drop_duplicates("design_id").set_index("design_id")
        for nm, dest in (("P", "tables/research_list_v4_P.tsv"), ("X", "tables/research_list_v4_X.tsv"),
                         ("reference", "tables/research_list_v4_reference.tsv")):
            p = os.path.join(proj, dest)
            checks += 1
            if not os.path.exists(p):
                err("C5", f"{dest} is missing"); continue
            d = pd.read_csv(p, sep="\t", low_memory=False)
            unknown = [x for x in d.design_id if x not in s.index]
            if unknown:
                err("C5", f"list {nm}: {len(unknown)} design(s) absent from the candidate table, e.g. {unknown[:3]}")
            if nm == "reference":
                if "reference_reason" not in d.columns:
                    err("C5", "reference list has no reference_reason column")
                elif len(d) and (d.reference_reason.isna() | (d.reference_reason.astype(str).str.strip() == "")).any():
                    err("C5", "reference list has rows without a reason")
                for x in d.design_id:
                    if x in s.index and str(s.at[x, "v4_status"]) != "reference":
                        err("C5", f"reference list: {x} has v4_status={s.at[x, 'v4_status']}")
            else:
                di = d.drop_duplicates("design_id").set_index("design_id")
                for x in d.design_id:
                    if "ph_class" in d.columns and str(di.at[x, "ph_class"]) == "negative_persistent":
                        err("C5", f"list {nm}: row {x} carries pH class 3 (negative_persistent) and must not be listed")
                    if x in s.index:
                        if str(s.at[x, "ph_class"]) == "negative_persistent":
                            err("C5", f"list {nm}: pH class 3 design {x} must not be listed")
                        if str(s.at[x, "v4_status"]) == "reference":
                            err("C5", f"list {nm}: {x} is a reference design")
                        if "ph_class" in d.columns and str(di.at[x, "ph_class"]) != str(s.at[x, "ph_class"]):
                            err("C5", f"list {nm}: {x} pH class disagrees with the candidate table")
            # F08: compare the GATES and the numeric evidence columns too, not just ph_class / v4_status
            di = d.drop_duplicates("design_id").set_index("design_id")
            shared_cat = [c for c in fsv4.GATE_COLS + ["gates_failed", "gates_pending", "ph_label_source", "family_root_id"]
                          if c in d.columns and c in s.columns]
            shared_num = [c for c in ("human_support_min_af2worst_boltzmedian", "score_mouse_structure_compat_UNVALIDATED",
                                      "ph_P_off_q25_main", "ph_order_quantity", "ph_order_tier", "af2_h_ipsae_min",
                                      "boltz_h_ipsae_median", "novelty_seq_max_pident") if c in d.columns and c in s.columns]
            for x in di.index:
                if x not in s.index:
                    continue
                checks += 1
                for c in shared_cat:
                    a_, b_ = di.at[x, c], s.at[x, c]
                    if (pd.isna(a_) and pd.isna(b_)):
                        continue
                    if str(a_) != str(b_):
                        err("C5", f"list {nm}: {x}.{c} = {a_!r} but the candidate table says {b_!r}")
                for c in shared_num:
                    a_ = pd.to_numeric(pd.Series([di.at[x, c]]), errors="coerce").iloc[0]
                    b_ = pd.to_numeric(pd.Series([s.at[x, c]]), errors="coerce").iloc[0]
                    if (a_ != a_) and (b_ != b_):
                        continue
                    if (a_ != a_) != (b_ != b_) or abs(float(a_) - float(b_)) > 1e-9:
                        err("C5", f"list {nm}: {x}.{c} = {a_} but the candidate table says {b_}")
            # once per list, not per design: the family display cap applies to P and X only (the reference table is
            # the complete record of demoted designs and is deliberately uncapped)
            if nm != "reference" and len(d) and "family_root_id" in d.columns:
                over = d.family_root_id.value_counts(); over = over[over > 3]
                checks += 1
                if len(over):
                    err("C5", f"list {nm}: family display cap violated {over.to_dict()}")
            if len(d) and "list_rank" in d.columns:
                checks += 1
                if list(pd.to_numeric(d.list_rank, errors="coerce")) != list(range(1, len(d) + 1)):
                    err("C5", f"list {nm}: list_rank is not 1..n")

    # ---- C8: every listed design must be in the published pool file research_set_v3.tsv (F08)
    rs3 = os.path.join(proj, "tables/research_set_v3.tsv")
    if os.path.exists(rs3) and os.path.exists(sb):
        pool = set(pd.read_csv(rs3, sep="\t", low_memory=False).design_id.astype(str))
        s2 = pd.read_csv(sb, sep="\t", low_memory=False)
        checks += 1
        outside = sorted(set(s2.design_id.astype(str)) - pool)
        if outside:
            err("C8", f"{len(outside)} candidate-table design(s) are not in tables/research_set_v3.tsv, e.g. {outside[:3]}")
        for nm, dest in (("P", "tables/research_list_v4_P.tsv"), ("X", "tables/research_list_v4_X.tsv"),
                         ("reference", "tables/research_list_v4_reference.tsv")):
            p = os.path.join(proj, dest)
            if os.path.exists(p):
                checks += 1
                bad_ = sorted(set(pd.read_csv(p, sep="\t", low_memory=False).design_id.astype(str)) - pool)
                if bad_:
                    err("C8", f"list {nm}: {len(bad_)} design(s) outside the published pool, e.g. {bad_[:3]}")
    else:
        warns.append("[C8] tables/research_set_v3.tsv or the candidate table is missing; pool membership not checked")

    # ---- C7 inputs
    stage_man = os.path.join(proj, pub.get("stage_dir", f"work/publish/{bid}"), "manifest.json")
    if os.path.exists(stage_man):
        meta = json.load(open(stage_man))
        checks += 1
        if ri.manifest_sha256(meta.get("input_manifest", {})) != man_sha:
            err("C7", "the staged manifest.json does not hash to PUBLISHED.json input_manifest_sha256")
        # F07: also re-glob the patterns the manifest was expanded from, so an input that APPEARED later is seen
        diffs = ri.verify_manifest(meta.get("input_manifest", {}), proj,
                                   meta.get("input_glob_patterns", pub.get("input_glob_patterns", [])))
        if diffs:
            msg = f"[C7] {len(diffs)} input file(s) changed or appeared since the publish (the published set is STALE, not inconsistent): " + "; ".join(diffs[:6]) + (" ..." if len(diffs) > 6 else "")
            (errs if strict_inputs else warns).append(msg)
    else:
        warns.append("[C7] staged manifest.json not found; input freshness not checked")

    return _report(errs, warns, checks, bid, quiet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--published", default="tables/PUBLISHED.json")
    ap.add_argument("--strict-inputs", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    errs, warns, checks = verify(PROJ, a.published, a.strict_inputs, a.quiet)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()

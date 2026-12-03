#!/usr/bin/env python
"""Atomic publication of the selection-rules-v4 output set (reports/selection_rules_v4.md section 5, task R2.4).

Why: the independent review of 2026-10-09 (section 2) found the published list and the published report built from
different snapshots of the evidence tables.  v4 therefore builds everything from ONE input manifest and publishes
only after validation, so a crash can never leave a half-updated tables/ directory.

Procedure
  1. take the input manifest (sha256 of every file final_select_v4.build() reads) and derive build_id
  2. build research_set_v3.tsv (research set v2 rows + the design ids of tables/redesign_candidates_{d36,indep}.tsv
     when those exist), then build the candidate table, the lists, the side-by-side table and the sensitivity table
  3. re-verify the manifest; ABORT if any input changed during the build
  4. write every output into work/publish/<build_id>/, including manifest.json and the generated research list
  5. validate the staged set (same build_id and manifest hash everywhere; required columns present; no NaN gate
     status; lists consistent with the candidate table)
  6. os.replace() each staged file into tables/ and reports/redesign_20261010/
  7. write tables/PUBLISHED.json LAST (build_id, utc, rules version, G3 effective config, manifest hash, outputs+sha256)

Step 7 is the commit point.  Before step 6 the current published files (including PUBLISHED.json) are copied into
work/publish/<build_id>/_rollback/; any exception before the commit restores them, so a crash can never leave a
half-swapped tables/ directory and verify_publication.py keeps exiting 0 for the previous build.
--simulate-crash <step> raises right before the numbered step (5 = before validation, 6 = before the swap,
7 = after the swap but before the commit) and is used by scripts/campaign/test_publish.py.

--pool auto (default) uses the research_set_v3.tsv built in step 2 (= research set v2 while D1/D2 have published
nothing); designs of that pool without predictions in tables/unified_candidates.tsv are reported but cannot be ranked.

usage: publish_lists.py [--pool auto|tables/research_set_v2.tsv|all] [--ph-table tables/ph_mechanism_v3.tsv]
                        [--quality-table tables/coordinate_quality_v3.tsv] [--dry-run] [--simulate-crash 6|7]
                        [--label "..."] [--max-rows-per-family 3]
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

PROJ = os.environ.get("TNF_PROJ", "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_select_v4 as fsv4   # noqa: E402
import g3_audit_v4 as g3a        # noqa: E402
import run_identity as ri        # noqa: E402
import write_research_list_v4 as wr  # noqa: E402

# staged name -> published repo-relative path
PUBLISH_MAP = {
    "research_set_v3.tsv": "tables/research_set_v3.tsv",
    "research_list_v4_P.tsv": "tables/research_list_v4_P.tsv",
    "research_list_v4_X.tsv": "tables/research_list_v4_X.tsv",
    "research_list_v4_reference.tsv": "tables/research_list_v4_reference.tsv",
    "final_selection_v4_sidebyside.tsv": "tables/final_selection_v4_sidebyside.tsv",
    "g3_audit_v4.tsv": "tables/g3_audit_v4.tsv",
    "research_list_v4.md": "reports/redesign_20261010/research_list_v4.md",
}
# files kept only inside work/publish/<build_id>/ (build provenance, not published into tables/)
STAGE_ONLY = ["manifest.json", "ranking_sensitivity_v4.tsv"]
REQUIRED_LIST_COLS = ["design_id", "list_name", "list_rank", "ph_class", "ph_class_reason", "ph_label_source",
                      "human_support_min_af2worst_boltzmedian", "score_mouse_structure_compat_UNVALIDATED",
                      "missing_evidence", "family_root_id", "rules_version", "build_id"] + fsv4.GATE_COLS


class PublishError(RuntimeError):
    pass


def build_research_set_v3(proj=PROJ):
    """research set v2 rows (unchanged) + the redesign candidates of D1/D2 when their tables exist.
    Returns (DataFrame, provenance dict). The frozen research set v2 file is never rewritten."""
    rs2 = pd.read_csv(os.path.join(proj, "tables/research_set_v2.tsv"), sep="\t", low_memory=False)
    idcol = "design_id" if "design_id" in rs2.columns else rs2.columns[0]
    rs2 = rs2.rename(columns={idcol: "design_id"})
    rs2["pool_source"] = "research_set_v2 (frozen)"
    added, prov = [], {"research_set_v2": int(len(rs2))}
    u = pd.read_csv(os.path.join(proj, "tables/unified_candidates.tsv"), sep="\t", index_col=0, low_memory=False)
    reg_p = os.path.join(proj, "tables/designs_registry.tsv")
    reg = pd.read_csv(reg_p, sep="\t", dtype=str, low_memory=False).fillna("").drop_duplicates("design_id", keep="last").set_index("design_id") if os.path.exists(reg_p) else pd.DataFrame()
    for name, tag in (("tables/redesign_candidates_d36.tsv", "redesign_candidates_d36 (D1)"),
                      ("tables/redesign_candidates_indep.tsv", "redesign_candidates_indep (D2)")):
        p = os.path.join(proj, name)
        if not os.path.exists(p):
            prov[os.path.basename(name)] = "absent at build time"
            continue
        d = pd.read_csv(p, sep="\t", low_memory=False)
        ids = [str(x) for x in d.get("design_id", pd.Series(dtype=str)) if str(x).startswith("tnf_")]
        new = [x for x in dict.fromkeys(ids) if x not in set(rs2.design_id)]
        prov[os.path.basename(name)] = dict(rows=int(len(d)), new_ids=int(len(new)))
        for x in new:
            row = {"design_id": x, "pool_source": tag}
            if x in u.index:
                for c in u.columns:
                    row[c] = u.at[x, c]
            elif not reg.empty and x in reg.index:
                row["sequence"] = reg.at[x, "sequence"]; row["length"] = reg.at[x, "length"]; row["parent_id"] = reg.at[x, "parent_id"]
            added.append(row)
    out = pd.concat([rs2, pd.DataFrame(added)], ignore_index=True, sort=False) if added else rs2
    out = out.drop_duplicates("design_id", keep="first")
    prov["total"] = int(len(out))
    return out, prov


def _ph_table_provenance(proj, ph_table):
    """how much of the pool R1b has actually labelled, and under which of ITS build_ids (so a probe build is visible)"""
    p = os.path.join(proj, ph_table)
    if not os.path.exists(p):
        return dict(n_rows=0, source_build_ids=[], states={}, sha256="")
    d = pd.read_csv(p, sep="\t", low_memory=False)
    return dict(n_rows=int(len(d)), sha256=ri.sha256_file(p),
                source_build_ids=sorted({str(x) for x in d.get("build_id", pd.Series(dtype=str)).dropna()}),
                states=(d.state.value_counts().to_dict() if "state" in d.columns else {}),
                rule_versions=sorted({str(x) for x in d.get("rule_version", pd.Series(dtype=str)).dropna()}))


def validate(stage, build_id, man_sha, strict_cols=True):
    """fail loudly on a mixed-version or incomplete output set; returns the list of problems (empty = OK)"""
    bad = []
    for name in list(PUBLISH_MAP) + STAGE_ONLY:
        p = os.path.join(stage, name)
        if not os.path.exists(p):
            bad.append(f"missing staged file {name}"); continue
        if name.endswith(".tsv"):
            d = pd.read_csv(p, sep="\t", low_memory=False)
            if name == "research_set_v3.tsv":
                if "design_id" not in d.columns or d.design_id.duplicated().any():
                    bad.append("research_set_v3.tsv: missing design_id or duplicated ids")
                continue
            if "build_id" not in d.columns:
                bad.append(f"{name}: no build_id column")
            elif len(d) and set(d.build_id.astype(str)) != {build_id}:
                bad.append(f"{name}: build_id mismatch {sorted(set(d.build_id.astype(str)))[:3]} != {build_id}")
            if name.startswith("research_list_v4_") and strict_cols:
                miss = [c for c in REQUIRED_LIST_COLS if c not in d.columns]
                if miss:
                    bad.append(f"{name}: missing required columns {miss}")
                for c in fsv4.GATE_COLS:
                    if c in d.columns and len(d) and (d[c].isna().any() or not set(d[c].dropna().astype(str)) <= {"pass", "fail", "pending"}):
                        bad.append(f"{name}: NaN or illegal value in gate column {c}")
                if name in ("research_list_v4_P.tsv", "research_list_v4_X.tsv") and "ph_class" in d.columns and len(d):
                    n3 = int((d.ph_class.astype(str) == "negative_persistent").sum())
                    if n3:
                        bad.append(f"{name}: {n3} row(s) with pH class 3 (negative_persistent) must not be listed")
        else:
            txt = open(p).read()
            if build_id not in txt:
                bad.append(f"{name}: build_id not in the generated report")
            if man_sha[:16] not in txt:
                bad.append(f"{name}: input manifest hash not in the generated report")
    # lists must agree with the candidate table (side-by-side)
    sp, sx, sr = (os.path.join(stage, f"research_list_v4_{k}.tsv") for k in ("P", "X", "reference"))
    sb = os.path.join(stage, "final_selection_v4_sidebyside.tsv")
    if all(os.path.exists(x) for x in (sp, sx, sr, sb)):
        s = pd.read_csv(sb, sep="\t", low_memory=False).set_index("design_id")
        for p_, nm in ((sp, "P"), (sx, "X"), (sr, "reference")):
            d = pd.read_csv(p_, sep="\t", low_memory=False)
            unknown = [x for x in d.design_id if x not in s.index]
            if unknown:
                bad.append(f"list {nm}: {len(unknown)} design(s) not in the candidate table, e.g. {unknown[:3]}")
            for x in d.design_id:
                if x in s.index:
                    want = "reference" if nm == "reference" else "listed"
                    got = str(s.at[x, "v4_status"])
                    if want == "reference" and got != "reference":
                        bad.append(f"list reference: {x} has v4_status={got}")
                    if want == "listed" and got == "reference":
                        bad.append(f"list {nm}: {x} is a reference design")
                    if nm != "reference" and str(s.at[x, "ph_class"]) == "negative_persistent":
                        bad.append(f"list {nm}: pH class 3 design {x} must not be listed")
                    if "ph_class" in d.columns and str(d.set_index("design_id").at[x, "ph_class"]) != str(s.at[x, "ph_class"]):
                        bad.append(f"list {nm}: {x} pH class disagrees with the candidate table")
        for nm, p_ in (("P", sp), ("X", sx)):
            d = pd.read_csv(p_, sep="\t", low_memory=False)
            if len(d) and "family_root_id" in d.columns:
                over = d.family_root_id.value_counts()
                over = over[over > 3]
                if len(over):
                    bad.append(f"list {nm}: family display cap violated for {over.to_dict()}")
    return bad


def publish(proj=PROJ, pool="auto", ph_table="tables/ph_mechanism_v3.tsv",
            quality_table="tables/coordinate_quality_v3.tsv", max_rows_per_family=3, dry_run=False,
            simulate_crash=0, label="", quiet=False):
    utc0 = ri.utc_now()
    # ---- step 1: manifest + build_id ('auto' = use the research_set_v3 built in step 2; its inputs are already in the manifest)
    auto_pool = (pool == "auto")
    paths = fsv4.input_paths(proj, None if auto_pool else pool, ph_table, quality_table) + ["tables/research_set_v2.tsv"]
    man = ri.input_manifest(paths, proj)
    man_sha = ri.manifest_sha256(man)
    glob_patterns = list(fsv4.GLOB_PATTERNS)
    build_id = ri.new_build_id(man, "v4", utc0)
    stage = os.path.join(proj, "work/publish", build_id)
    os.makedirs(stage, exist_ok=True)
    if not quiet:
        print(f"[1] build_id {build_id}  manifest {len(man)} files sha256 {man_sha[:16]}  stage {ri.rel(stage, proj)}")
    # ---- step 2: build
    rs3, rs3_prov = build_research_set_v3(proj)
    rs3_path = os.path.join(stage, "research_set_v3.tsv")
    rs3.to_csv(rs3_path, sep="\t", index=False)
    pool_used = rs3_path if auto_pool else pool
    res = fsv4.build(proj, pool_used, ph_table, quality_table, build_id, max_rows_per_family)
    pool_label = ("tables/research_set_v3.tsv (staged, auto)" if auto_pool else (ri.rel(pool, proj) if pool != "all" else "all"))
    if not quiet:
        print(f"[2] research_set_v3 {rs3_prov}; pool used for the lists: {res['n_pool']} designs with evidence ({pool_label})")
    # ---- step 3: inputs must not have changed during the build (incl. new files matching the glob patterns, F07)
    diffs = ri.verify_manifest(man, proj, glob_patterns)
    if diffs:
        raise PublishError("inputs changed during the build; nothing published:\n  " + "\n  ".join(diffs))
    if not quiet:
        print("[3] inputs unchanged during the build")
    # ---- step 4: stage every output
    ph_available = os.path.exists(os.path.join(proj, ph_table))
    q_available = os.path.exists(os.path.join(proj, quality_table))
    meta = dict(build_id=build_id, utc=utc0, rules_version=fsv4.RULES_VERSION, label=label,
                rules_document=dict(path="reports/selection_rules_v4.md", sha256=ri.sha256_file(os.path.join(proj, "reports/selection_rules_v4.md"))),
                g3_effective=dict(config=g3a.V4_CONFIG, criterion="n_seeds>=2 AND min ipSAE>=0.30 AND median ipSAE>=0.50 over ALL Boltz-2 human seeds present",
                                  reads_g3_verdict_json=False, pinned_by="reports/selection_rules_v4.md section 0.1",
                                  side_by_side_configs=[c for c in g3a.CONFIGS if c != g3a.V4_CONFIG], adopted=False,
                                  v1_wording_check=g3a.check_v1_wording()),
                ph_table=dict(path=ph_table, available=ph_available, **_ph_table_provenance(proj, ph_table),
                              label_source=("ph_mechanism_rule_v2" if ph_available else "v1-label (v3 not available)")),
                quality_table=dict(path=quality_table, available=q_available,
                                   note=("Q_main from R1a" if q_available else "G6 is 'pending' for every design (coordinate_quality_v3.tsv absent)")),
                pool=dict(path=pool_label, n=res["n_pool"], n_in_research_set_v3=int(len(rs3))),
                research_set_v3=rs3_prov, scoring_identity=ri.scoring_protocol_identity(proj),
                input_manifest_sha256=man_sha, input_manifest=man, input_glob_patterns=glob_patterns,
                freshness_note=("the manifest is expanded freshly on every publish; verify_publication.py re-globs "
                                "input_glob_patterns so an input file that appears later is reported as stale (F07). "
                                "work/publish/watch_inputs.sh only watches the R1a/R1b/D1/D2 INTERFACE tables, not "
                                "unified_candidates.tsv / novelty / developability / registry -- run evidence_table.py "
                                "and then publish again when prediction evidence changes (F11)."))
    json.dump(meta, open(os.path.join(stage, "manifest.json"), "w"), indent=1, default=str)
    fsv4.write_outputs(res, stage, quiet=True)
    wr.render_from_stage(stage, os.path.join(stage, "research_list_v4.md"), proj)   # render from the staged TSVs so verify_publication.py reproduces it byte for byte
    if not quiet:
        print(f"[4] staged {len(PUBLISH_MAP) + len(STAGE_ONLY)} files in {ri.rel(stage, proj)}")
    if simulate_crash == 5:
        raise PublishError("simulated crash before validation")
    # ---- step 5: validate
    bad = validate(stage, build_id, man_sha)
    if bad:
        raise PublishError("staged set failed validation; nothing published:\n  " + "\n  ".join(bad))
    if not quiet:
        print("[5] staged set validated")
    if dry_run:
        print(f"[dry-run] nothing published; staged set in {ri.rel(stage, proj)}")
        return dict(build_id=build_id, stage=stage, published=False, meta=meta, result=res)
    if simulate_crash == 6:
        raise PublishError("simulated crash before os.replace of the outputs")
    # ---- rollback snapshot: ANY failure before the commit point (step 7) restores the previous published set exactly
    bdir = os.path.join(stage, "_rollback")
    os.makedirs(bdir, exist_ok=True)
    rollback = {}
    for dest in list(PUBLISH_MAP.values()) + ["tables/PUBLISHED.json"]:
        p = os.path.join(proj, dest)
        if os.path.exists(p):
            bp = os.path.join(bdir, dest.replace("/", "__"))
            shutil.copy2(p, bp)
            rollback[dest] = bp
        else:
            rollback[dest] = None
    try:
        # ---- step 6: atomic swap into tables/ and reports/
        outs = {}
        for name, dest in PUBLISH_MAP.items():
            src, dp = os.path.join(stage, name), os.path.join(proj, dest)
            os.makedirs(os.path.dirname(dp), exist_ok=True)
            tmp = dp + f".publishing.{build_id}"
            shutil.copy2(src, tmp)
            os.replace(tmp, dp)
            outs[dest] = ri.sha256_file(dp)
        if not quiet:
            print(f"[6] replaced {len(outs)} published files")
        if simulate_crash == 7:
            raise PublishError("simulated crash before writing tables/PUBLISHED.json")
        pub = _commit(proj, stage, build_id, utc0, label, meta, rs3_prov, man_sha, outs, res, quiet)
    except BaseException:
        for dest, bp in rollback.items():
            p = os.path.join(proj, dest)
            if bp is not None:
                shutil.copy2(bp, p + ".rollback")
                os.replace(p + ".rollback", p)
            elif os.path.exists(p):
                os.remove(p)
        if not quiet:
            print(f"[rollback] previous published set restored ({sum(1 for v in rollback.values() if v)} file(s))", file=sys.stderr)
        raise
    return dict(build_id=build_id, stage=stage, published=True, meta=meta, result=res, published_json=pub)


def _commit(proj, stage, build_id, utc0, label, meta, rs3_prov, man_sha, outs, res, quiet):
    """step 7: the commit point.  tables/PUBLISHED.json is replaced LAST and atomically."""
    pub = dict(build_id=build_id, utc=utc0, published_utc=ri.utc_now(), rules_version=fsv4.RULES_VERSION, label=label,
               rules_document=meta["rules_document"], g3_effective=meta["g3_effective"], ph_table=meta["ph_table"],
               quality_table=meta["quality_table"], pool=meta["pool"], research_set_v3=rs3_prov,
               input_manifest_sha256=man_sha, input_glob_patterns=meta["input_glob_patterns"],
               freshness_note=meta["freshness_note"],
               atomicity_note=("each published file is swapped with os.replace and any Python exception before the "
                               "commit point restores the previous set from work/publish/<build_id>/_rollback/; this is "
                               "NOT crash-proof against SIGKILL/OOM/node expiry, which can leave a mixed set (F10). "
                               "After any such event re-run publish_lists.py and verify_publication.py."),
               stage_dir=ri.rel(stage, proj),
               outputs={k: dict(sha256=v) for k, v in outs.items()},
               stage_only={n: ri.sha256_file(os.path.join(stage, n)) for n in STAGE_ONLY},
               counts=dict(pool=res["n_pool"], listP=len(res["listP"]), listX=len(res["listX"]), reference=len(res["listR"]),
                           candidates=int((res["candidates"].v4_role == "candidate").sum()),
                           gates_all_pass=int(res["candidates"].gates_all_pass.sum())),
               disclaimer="all values are uncalibrated computational proxies; no experiment; no submission")
    dest = os.path.join(proj, "tables/PUBLISHED.json")
    tmp = dest + f".publishing.{build_id}"
    json.dump(pub, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, dest)
    if not quiet:
        print(f"[7] tables/PUBLISHED.json written (commit point) -> build {build_id}")
    return pub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="auto", help="auto = the research_set_v3.tsv built in step 2; or a tsv / ids file / 'all'")
    ap.add_argument("--ph-table", default="tables/ph_mechanism_v3.tsv")
    ap.add_argument("--quality-table", default="tables/coordinate_quality_v3.tsv")
    ap.add_argument("--max-rows-per-family", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--simulate-crash", type=int, default=0, choices=[0, 5, 6, 7])
    ap.add_argument("--label", default="")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    try:
        publish(PROJ, a.pool, a.ph_table, a.quality_table, a.max_rows_per_family, a.dry_run, a.simulate_crash, a.label, a.quiet)
    except PublishError as e:
        print("PUBLISH ABORTED:", e, file=sys.stderr); sys.exit(2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Mutation check of the evidence-depth gate tests (verifier 2, 2026-10-15). Re-introduces one defect at a time into a PRIVATE COPY of the package (never the installed tree) and runs
the evidence-depth test files against it; a mutant is KILLED when at least one test fails. A surviving mutant means a test gap.

Usage: PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/evidence_depth_verify_mutations.py --work tmp/ev_verify2/mut --out <json> [--only M01,M02] [--jobs 6]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PY = PROJECT / "envs" / "analysis" / "bin" / "python"
TESTS = ["tests/test_evidence_depth.py", "tests/test_evidence_depth_verify.py"]

# (id, description, [(file, old, new), ...])
M = [
    ("M01", "depth_ok_mask: an unknown depth satisfies a gate above `any`", [("evidence_depth.py", "return np.array([(d in DEPTH_RANK) and DEPTH_RANK[d] >= need for d in depth], dtype=bool)",
                                                                              "return np.array([(d not in DEPTH_RANK) or DEPTH_RANK[d] >= need for d in depth], dtype=bool)")]),
    ("M02", "provisional pool ignores the depth gate", [("rank.py", "prov_sel, prov_blocked = select_with_caps(cand_order, labels, cap, max_per, eligible=depth_ok)",
                                                         "prov_sel, prov_blocked = select_with_caps(cand_order, labels, cap, max_per)")]),
    ("M03", "final pool ignores the depth gate", [("rank.py", "export_eligible = export_eligible_pre & depth_ok", "export_eligible = export_eligible_pre")]),
    ("M04", "geometry result not required for depth", [("evidence_depth.py", "G[ci[gg], ri[gg]] = True", "G[ci, ri] = True")]),
    ("M05", "template mode ignored (assisted rows count)", [("evidence_depth.py", 'ok = pred["status"].eq("ok") & pred["template_mode"].eq(TEMPLATE_MODE)', 'ok = pred["status"].eq("ok")')]),
    ("M06", "screen rows count as deep checks (partial instead of minimal)", [("evidence_depth.py", "deep_ok = (P & ~is_screen[None, :]).sum(axis=1)", "deep_ok = P.sum(axis=1)")]),
    ("M07", "stratum_valid ignored", [("evidence_depth.py", 'ok &= pred["stratum_valid"].fillna(False).astype(bool)', "pass")]),
    ("M08", "AF2 rows: all seeds required instead of the first", [("evidence_depth.py", 'list(prof["af2"]["seeds"])[:1]', 'list(prof["af2"]["seeds"])')]),
    ("M09", "non-integral seeds are truncated into required seeds", [("evidence_depth.py", 'rows = rows[np.isfinite(sd) & (sd == np.floor(sd))].copy()', "rows = rows[np.isfinite(sd)].copy()")]),
    ("M10", "reserve ignores the cap counts of the final pool", [("rank.py", "counts=member_counts(sel),", "counts=None,")]),
    ("M11", "stage eligibility dropped from export eligibility", [("rank.py", 'and bool(ev.at[i, "rev_evaluations_complete"]) and bool(el.at[i, "rev_stage_eligible"]))', 'and bool(ev.at[i, "rev_evaluations_complete"]))')]),
    ("M12", "pool label: an incomplete selected candidate is labelled final_pool", [("evidence_depth.py", 'elif d != "complete":', 'elif d != "complete" and not selected[i]:')]),
    ("M13", "gate key missing defaults to `any`", [("rank.py", "if lvl not in ED.REQUIRE_LEVELS:", "if lvl is not None and lvl not in ED.REQUIRE_LEVELS:"),
                                                  ("rank.py", 'require_depth = str(cfg["selection"]["require_evidence_depth"])', 'require_depth = str(cfg["selection"].get("require_evidence_depth") or "any")')]),
    ("M14", "no EVIDENCE_DEPTH_INCOMPLETE blocker", [("rank.py", 'bl.append(f"EVIDENCE_DEPTH_INCOMPLETE:{depth_vals[i]}")', "pass")]),
    ("M15", "report never shows a shortfall of the final pool", [("rank.py", '"final_pool": ED.shortfall(sel_n["final_pool"], sel_n["final_reserve"], cap, target, reserve_target)',
                                                                  '"final_pool": ED.shortfall(cap, sel_n["final_reserve"], cap, target, reserve_target)')]),
    ("M16", "sensitivity frequency computed over every candidate (not the depth-gated pool)", [("rank.py", 'eligible=None if require_depth == "any" else depth_ok)', "eligible=None)")]),
    ("M17", "export: depth sufficiency guard off", [("export.py", 'if strict_cleared and not bool(ED.depth_ok_mask([d["depth"]], ctx.require_depth)[0]):', "if False:")]),
    ("M18", "export: label consistency guard off", [("export.py", 'if (d["depth"] != "complete") != (lab == ED.EXPLORATORY_LABEL):', "if False:")]),
    ("M19", "export: stored-column guard off", [("export.py", "        if not same:", "        if False:")]),
    ("M20", "export: ranking without depth columns accepted", [("export.py", "if missing_depth_cols:", "if False:")]),
    ("M21", "export: ranking made with another gate level accepted", [("export.py", 'if not isinstance(rep_depth, Mapping) or rep_depth.get("require") != require_depth:', "if False:")]),
    ("M22", "export: changed required-row list accepted", [("export.py", 'if (rep_depth.get("required_rows") or {}).get("required_rows_sha256") != depth_spec.rows_sha256:', "if False:")]),
    ("M23", "export: review bundle drops pool members beyond the cut", [("export.py", 'must = order[~order["cand_id"].isin(head["cand_id"]) & _pool_flags(order)]', "must = order.iloc[0:0]")]),
    ("M24", "export: sheet budget without the exploratory tiers", [("export.py", "order = pd.concat([review[prov], by_rank(review[sel]), by_rank(review[res]), review[~prov & ~sel & ~res]])",
                                                                  "order = pd.concat([review[prov], review[~prov]])")]),
    ("M25", "export: no exploratory banner", [("export.py", 'if rec.get("depth") in (None, "complete"):', "if True:")]),
    ("M26", "export: depth re-derivation uses the stored depth (trusts the ranking)", [("export.py", "depth_now = depth_table(ED.compute_depth(tables.predictions, cand[\"cand_id\"].tolist(), depth_spec))",
                                                                                      "depth_now = {str(c): {'depth': d, 'ok_n': int(o), 'geometry_n': int(g), 'required_n': int(q), 'gaps': x} for c, d, o, g, q, x in zip(cand['cand_id'], cand['rank_evidence_depth'], cand['rank_depth_ok_n'], cand['rank_depth_geometry_n'], cand['rank_depth_required_n'], cand['rank_depth_gaps'])}")]),
    ("M27", "required rows: the profile's seeds are not de-duplicated (repeated row accepted)", [("evidence_depth.py", "if len(set(rows)) != len(rows):", "if False:")]),
    ("M28", "required rows: an empty list is accepted (every candidate complete)", [("evidence_depth.py", "if not rows:", "if False:")]),
    ("M29", "export: pool label of a depth-complete row not checked against its list", [("export.py", "if (None if _na(lab) else str(lab)) not in want:", "if False:")]),
    ("M30", "export: depth guards skipped for review-bundle rows only", [("export.py", 'for kind, frame, strict in (("ranked", ranked, True), ("reserve", reserve, True), ("review", review, False)):\n        for _, r in frame.iterrows():\n            for p in row_problems(r, ctx, strict_cleared=strict, kind=kind):',
                                                                         'for kind, frame, strict in (("ranked", ranked, True), ("reserve", reserve, True), ("review", review.iloc[0:0], False)):\n        for _, r in frame.iterrows():\n            for p in row_problems(r, ctx, strict_cleared=strict, kind=kind):')]),
]


def run_one(mid: str, desc: str, edits: list, work: Path, jobs_env: dict) -> dict:
    d = work / mid
    if d.exists():
        shutil.rmtree(d)
    (d / "src").mkdir(parents=True)
    shutil.copytree(PROJECT / "src" / "glp1r_design", d / "src" / "glp1r_design", ignore=shutil.ignore_patterns("__pycache__"))
    for f, old, new in edits:
        p = d / "src" / "glp1r_design" / f
        s = p.read_text()
        n = s.count(old)
        if n != 1:
            return {"id": mid, "desc": desc, "status": "HARNESS_ERROR", "detail": f"{f}: pattern occurs {n} times: {old[:80]!r}"}
        p.write_text(s.replace(old, new))
    t0 = time.time()
    env = {**jobs_env, "PYTHONPATH": str(d / "src"), "PYTHONNOUSERSITE": "1"}
    cp = subprocess.run([str(PY), "-m", "pytest", *TESTS, "-p", "no:cacheprovider", f"--basetemp={work}/bt_{mid}", "-q", "-x", "--no-header", "-rf"], cwd=str(PROJECT), env=env,
                        capture_output=True, text=True)
    out = cp.stdout + cp.stderr
    m = re.findall(r"^FAILED (\S+)", out, flags=re.M)
    tail = out.strip().splitlines()[-1] if out.strip() else ""
    status = "KILLED" if cp.returncode != 0 and m else ("SURVIVED" if cp.returncode == 0 else f"ERROR_rc{cp.returncode}")
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(work / f"bt_{mid}", ignore_errors=True)
    return {"id": mid, "desc": desc, "status": status, "first_failing_test": m[:1], "seconds": round(time.time() - t0, 1), "tail": tail[:200]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    work = Path(a.work).resolve()
    assert PROJECT / "tmp" in work.parents, "work dir must be under tmp/"
    work.mkdir(parents=True, exist_ok=True)
    import os

    sel = [x for x in M if (a.only is None or x[0] in a.only.split(","))]
    res = []
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(run_one, mid, desc, edits, work, dict(os.environ)): mid for mid, desc, edits in sel}
        for f in cf.as_completed(futs):
            r = f.result()
            res.append(r)
            print(r["id"], r["status"], r.get("first_failing_test"), r.get("detail", ""), flush=True)
    res.sort(key=lambda r: r["id"])
    summary = {"n": len(res), "killed": sum(r["status"] == "KILLED" for r in res), "survived": [r["id"] for r in res if r["status"] == "SURVIVED"],
               "errors": [r["id"] for r in res if r["status"] not in ("KILLED", "SURVIVED")], "results": res}
    Path(a.out).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("n", "killed", "survived", "errors")}))
    return 0 if not summary["survived"] and not summary["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())

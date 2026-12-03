#!/usr/bin/env python
"""Depth-only attacks on the what-if sandbox written by scripts/evidence_depth_verify_real.py (verifier 2, 2026-10-15; sandbox under tmp/ only).

The first attack series forges candidates that ALSO fail other export guards (uncleared novelty, missing evaluations), so the refusal is not proof that the depth guard works.
Here the victims are candidates that are export-eligible apart from their evidence depth (the ranker's own count `n_export_eligible_blocked_by_depth_only`): the ONLY
reason to refuse them is the depth guard. The script also looks at the cap boundary of the what-if pool (exact ties between the last pool member and the next candidates).

Usage: PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/evidence_depth_verify_depthonly.py --sandbox tmp/ev_verify2/real/sbx_whatif --backup tmp/ev_verify2/real/bak_whatif --out <json>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from glp1r_design import export as X, evidence_depth as ED, rank as R  # noqa: E402
from glp1r_design.schemas import Layout  # noqa: E402

FILES = ("ranking.parquet", "strata.parquet", "rank_rejections.tsv", "ranking_report.json")


def rewrite(lay: Layout, table: pd.DataFrame) -> None:
    strata = pd.read_parquet(lay.ledger / "strata.parquet")
    rej = pd.read_csv(lay.ledger / "rank_rejections.tsv", sep="\t")
    rep = json.loads((lay.ledger / "ranking_report.json").read_text())
    R.write_ranking(lay, R.RankResult(table, strata, rej, rep))


def attempt(lay: Layout) -> dict:
    try:
        ex = X.export_portfolio(lay, dry_run=True)
        return {"refused": False, "status": ex.status}
    except X.ExportRefused as e:
        probs = list(e.problems or [])
        codes = sorted({p.split(": ", 1)[-1].split(":")[0] for p in probs})
        return {"refused": True, "message": str(e)[:200], "codes": codes, "problems_first": probs[:4], "n_problems": len(probs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandbox", required=True)
    ap.add_argument("--backup", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sb, bak = Path(a.sandbox).resolve(), Path(a.backup).resolve()
    assert PROJECT / "tmp" in sb.parents, "sandbox must be under tmp/"
    lay = Layout(sb)
    base = pd.read_parquet(bak / "ranking.parquet")
    res: dict = {"attacks": []}
    flag = lambda c: base[c].fillna(False).astype(bool)  # noqa: E731

    # --- victims: export-eligible apart from depth
    def only_depth(s: str) -> bool:
        b = set(json.loads(s)) if isinstance(s, str) else set()
        return bool(b) and all(x.startswith("EVIDENCE_DEPTH_INCOMPLETE") for x in b)

    d_only = base[(base["rank_evidence_depth"] != "complete") & base["rev_blockers"].map(only_depth) & (base["rev_export_class"] == "review_bundle")].sort_values("rank_position")
    res["n_blocked_by_depth_only_in_review_class"] = int(len(d_only))
    res["depth_of_those"] = d_only["rank_evidence_depth"].value_counts().to_dict()
    res["of_which_cleared_and_stage_eligible"] = int(((d_only["rev_eligibility_review"] == "computational_review_cleared") & d_only["rev_stage_eligible"].astype(bool)).sum())
    if d_only.empty:
        res["note"] = "no candidate is blocked by depth only in this world"
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        return 1
    victim = d_only["cand_id"].iloc[0]
    pool = base[flag("rank_selected")].sort_values("rank_position")
    donor = pool["cand_id"].iloc[-1]                                  # the last pool member leaves, so that the cap guard is not what refuses the forgery
    res["victim"] = {"cand_id": victim, "depth": base.loc[base.cand_id == victim, "rank_evidence_depth"].iloc[0], "rank_position": int(base.loc[base.cand_id == victim, "rank_position"].iloc[0]),
                     "blockers": base.loc[base.cand_id == victim, "rev_blockers"].iloc[0]}

    def forged(**victim_cols) -> pd.DataFrame:
        t = base.copy()
        for c in ("rank_selected", "rank_reserve", "rank_status", "rev_export_class", "rank_pool_label", "rank_evidence_depth", "rank_depth_ok_n", "rank_depth_geometry_n"):
            t[c] = t[c].astype(object)
        i_v, i_d = t.index[t["cand_id"] == victim][0], t.index[t["cand_id"] == donor][0]
        t.at[i_d, "rank_selected"], t.at[i_d, "rank_status"], t.at[i_d, "rev_export_class"], t.at[i_d, "rank_pool_label"] = False, "gated_in", "review_bundle", "provisional_complete"
        for k, v in victim_cols.items():
            t.at[i_v, k] = v
        return t

    def run(label: str, table: pd.DataFrame, expect_codes: set[str], forbid_other: bool) -> None:
        rewrite(lay, table)
        out = attempt(lay)
        out["label"] = label
        out["expected_codes"] = sorted(expect_codes)
        out["ok"] = bool(out["refused"] and expect_codes <= set(out.get("codes", [])) and (not forbid_other or set(out.get("codes", [])) <= expect_codes))
        res["attacks"].append(out)
        print(("OK   " if out["ok"] else "FAIL ") + label, out.get("codes"), flush=True)
        for f in FILES:
            shutil.copy2(bak / f, lay.ledger / f)

    sel = dict(rank_selected=True, rank_status="selected", rev_export_class="ranked")
    # the donor swap alone is honest and must export (isolates the forgery from the swap)
    rewrite(lay, forged())
    res["swap_only_exports"] = attempt(lay)
    for f in FILES:
        shutil.copy2(bak / f, lay.ledger / f)
    run("D1 depth-only victim forged into rank_selected, honest depth columns, label final_pool", forged(**sel, rank_pool_label="final_pool"),
        {"EVIDENCE_DEPTH_INSUFFICIENT", "EXPLORATORY_LABEL_MISMATCH"}, True)
    run("D2 ... with label left exploratory (only the sufficiency guard remains)", forged(**sel), {"EVIDENCE_DEPTH_INSUFFICIENT"}, True)
    run("D3 ... with depth columns and label forged to complete / final_pool", forged(**sel, rank_pool_label="final_pool", rank_evidence_depth="complete", rank_depth_ok_n=96, rank_depth_geometry_n=96),
        {"EVIDENCE_DEPTH_COLUMN_MISMATCH"}, False)
    run("D4 forged into rank_reserve instead (reserve swap with the last reserve member omitted: counts checked by guard)", forged(rank_reserve=True, rank_status="reserve", rev_export_class="reserve"),
        {"EVIDENCE_DEPTH_INSUFFICIENT"}, False)

    # --- the cap boundary of the what-if pool: exact ties?
    bt = base.dropna(subset=["rank_position"]).sort_values("rank_position")
    elig = bt[(bt["rev_eligibility_review"] == "computational_review_cleared") & bt["rev_stage_eligible"].astype(bool) & bt["rev_evaluations_complete"].astype(bool) & (bt["rank_evidence_depth"] == "complete")]
    last_pool = pool.iloc[-1]
    after = elig[elig["rank_position"] > last_pool["rank_position"]].head(5)
    cols = ["cand_id", "rank_position", "rank_pareto_front", "rank_scalar_equal_weights", "rank_status", "rank_diversity_blocked_by", "rank_selected", "rank_reserve"]
    res["cap_boundary"] = {"last_pool_member": {k: (None if pd.isna(last_pool[k]) else (float(last_pool[k]) if isinstance(last_pool[k], (float, np.floating)) else str(last_pool[k]))) for k in cols},
                           "next_eligible_candidates": [{k: (None if pd.isna(r[k]) else (float(r[k]) if isinstance(r[k], (float, np.floating)) else str(r[k]))) for k in cols} for _, r in after.iterrows()]}
    tie_front = after[after["rank_pareto_front"] == last_pool["rank_pareto_front"]]
    res["cap_boundary"]["same_front_as_last_pool_member"] = int(len(tie_front))
    res["cap_boundary"]["exact_scalar_ties_with_last_pool_member"] = int((np.isclose(after["rank_scalar_equal_weights"].astype(float), float(last_pool["rank_scalar_equal_weights"]), rtol=0, atol=1e-12)).sum())
    allpos = bt["rank_position"].astype(int)
    res["rank_positions_unique"] = bool(allpos.is_unique)
    # ordering key: (group, tier, front, -scalar, cand_id) is a total order; check that equal (front, scalar) pairs are ordered by cand_id among the whole ranked table
    k = bt[["rank_pareto_front", "rank_scalar_equal_weights", "cand_id", "rank_position"]].copy()
    k["rank_scalar_equal_weights"] = k["rank_scalar_equal_weights"].astype(float).round(12)
    bad = 0
    for _, g in k.groupby(["rank_pareto_front", "rank_scalar_equal_weights"]):
        if len(g) > 1 and list(g.sort_values("rank_position")["cand_id"]) != sorted(g["cand_id"]):
            bad += 1
    res["groups_with_equal_front_and_scalar_not_ordered_by_cand_id"] = bad
    res["attacks_ok"] = all(x["ok"] for x in res["attacks"]) and res["swap_only_exports"].get("refused") is False
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("n_blocked_by_depth_only_in_review_class", "depth_of_those", "of_which_cleared_and_stage_eligible", "swap_only_exports", "attacks_ok", "rank_positions_unique", "groups_with_equal_front_and_scalar_not_ordered_by_cand_id")}, default=str))
    return 0 if res["attacks_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

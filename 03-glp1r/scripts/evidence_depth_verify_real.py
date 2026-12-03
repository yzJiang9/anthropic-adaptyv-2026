#!/usr/bin/env python
"""Real-data verification of the evidence-depth gate in SANDBOX roots (verifier 2, 2026-10-15). Never writes the live ledger, ranking, submission/ or configs.

Steps (each prints a JSON line and the full result goes to --out):
  S1  hard-linked snapshot of the live ledger + the PRODUCTION configs -> rank (gate complete, mechanism_hypothesis) -> invariants of the pools, shortfall of the real final pool.
  S2  the same snapshot with the gate `any` -> every legacy column equals the gate-complete ranking (only the pool flags may differ); exploratory == old provisional.
  S3  export dry run with the production records (switch OFF): status, blockers, never a 'ready' status, no ranked candidate.
  S4  SANDBOX WHAT-IF (family format set to `confirmed` in private copies of two ledger files; NOT an acceptance, the real records stay unresolved): rank + REAL export into the
      sandbox; inspect candidates_ranked.csv / reserve.csv (3 columns, only depth-complete candidates, no stage-ineligible one, no leakage of exploratory/evidence/depth words),
      the review CSV labels, review sheets, readiness status.
  S5  attacks on that what-if package: forged depth columns, forged pool flags (ranked and reserve), dropped columns, stale ranking (ledger signature, gate level, required rows
      after an edit of predict.yaml, ranking.yaml loosened after the ranking) - each must be refused; the pristine ranking must export again.
  S6  the production sandbox (switch OFF): a forged `rank_selected` for a depth-complete candidate is refused (FORMAT_UNRESOLVED), the switch block is still OFF.

Usage: PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/evidence_depth_verify_real.py --work tmp/ev_verify2/real --out reports/... .json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import evidence_depth_dryrun as DR  # noqa: E402  (make_sandbox: hard-linked, hash-consistent ledger snapshot)

from glp1r_design import common, evidence_depth as ED, export as X, rank as R, schemas as S  # noqa: E402
from glp1r_design.schemas import Layout  # noqa: E402

RESULT: dict = {"steps": {}, "attacks": []}


def say(tag: str, obj) -> None:
    print(tag, json.dumps(obj, default=str)[:1500], flush=True)


def flag(t: pd.DataFrame, col: str) -> np.ndarray:
    return t[col].fillna(False).astype(bool).to_numpy()


# ---------------------------------------------------------------------------------------------------------------- helpers
def ranking_files(lay: Layout) -> list[Path]:
    return [lay.ledger / n for n in ("ranking.parquet", "strata.parquet", "rank_rejections.tsv", "ranking_report.json")]


def backup(lay: Layout, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for f in ranking_files(lay):
        shutil.copy2(f, dest / f.name)


def restore(lay: Layout, src: Path) -> None:
    for f in ranking_files(lay):
        shutil.copy2(src / f.name, f)


def rewrite_ranking(lay: Layout, table: pd.DataFrame, report: dict | None = None) -> None:
    """Rewrite ranking.parquet (+ the report hashes) with an edited table, keeping every hash consistent: only the export's own guards stand between the edit and the output."""
    strata = pd.read_parquet(lay.ledger / "strata.parquet")
    rej = pd.read_csv(lay.ledger / "rank_rejections.tsv", sep="\t")
    rep = json.loads((lay.ledger / "ranking_report.json").read_text()) if report is None else report
    R.write_ranking(lay, R.RankResult(table, strata, rej, rep))


def attempt_export(lay: Layout, label: str, expect_refused: bool, expect_codes: tuple[str, ...] = (), **kw) -> dict:
    t0 = time.time()
    try:
        ex = X.export_portfolio(lay, dry_run=kw.pop("dry_run", True), **kw)
        out = {"label": label, "refused": False, "status": ex.status, "seconds": round(time.time() - t0, 1)}
    except X.ExportRefused as e:
        probs = list(e.problems or [])
        out = {"label": label, "refused": True, "message": str(e)[:300], "problems_first": probs[:6], "n_problems": len(probs), "seconds": round(time.time() - t0, 1),
               "codes": sorted({p.split(": ", 1)[-1].split(":")[0] for p in probs})}
    except R.ConfigError as e:
        out = {"label": label, "refused": True, "config_error": str(e)[:300]}
    text = json.dumps(out)
    out["expected_refused"] = expect_refused
    out["ok"] = (out["refused"] == expect_refused) and all(c in text for c in expect_codes)
    RESULT["attacks"].append(out)
    say("ATTACK", {k: out[k] for k in ("label", "refused", "expected_refused", "ok")} | ({"codes": out.get("codes")} if "codes" in out else {}))
    return out


def clone_sandbox(src: Path, dst: Path, ranking_yaml: Path) -> None:
    """A second sandbox from the SAME ledger snapshot as `src` (hard links of the base ledger files; configs copied; ranking files not copied)."""
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "ledger").mkdir(parents=True)
    shutil.copytree(src / "configs", dst / "configs")
    shutil.copy2(ranking_yaml, dst / "configs" / "ranking.yaml")
    for d in ("data", "references", "reports"):
        shutil.copytree(src / d, dst / d, symlinks=True)
    for f in DR.LEDGER_FILES:
        (dst / "ledger" / f).hardlink_to(src / "ledger" / f)


def link_structures(src_pred: pd.DataFrame, table: pd.DataFrame, sb: Path, want_ids: list[str]) -> int:
    n = 0
    t = table.set_index("cand_id")
    for c in want_ids:
        stratum = t.at[c, "rank_principal_stratum"] if c in t.index else None
        r = X.choose_structure_row(src_pred, c, None if pd.isna(stratum) else str(stratum))
        if r is None or pd.isna(r.get("structure_path")):
            continue
        s, d = PROJECT / str(r["structure_path"]), sb / str(r["structure_path"])
        if s.is_file() and not d.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            d.hardlink_to(s)
            n += 1
    return n


def csv_rows(p: Path) -> list[list[str]]:
    import csv

    with open(p, newline="") as fh:
        return list(csv.reader(fh))


# ---------------------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-draws", type=int, default=30)
    a = ap.parse_args()
    work = Path(a.work).resolve()
    if PROJECT / "tmp" not in work.parents:
        raise SystemExit("the work directory must lie under tmp/")
    work.mkdir(parents=True, exist_ok=True)
    prod_yaml = PROJECT / "configs" / "ranking.yaml"
    RESULT["live_ranking_yaml_sha256"] = common.sha256_file(prod_yaml)

    # ---------------------------------------------------------------- S1 production configuration, gate complete
    sb = work / "sbx_prod"
    snap = DR.make_sandbox(sb, prod_yaml)
    RESULT["snapshot"] = snap
    lay = Layout(sb)
    cfg = R.load_config(lay)
    assert cfg["selection"]["require_evidence_depth"] == "complete" and cfg["export"]["accept_exploratory_format"]["enabled"] is False
    t0 = time.time()
    res = R.run_ranking(lay, force_hypothesis=True, merge_first=False, merge_after=False, n_draws=a.n_draws, write=True)
    t = res.table
    cand = pd.read_parquet(sb / "ledger" / "candidates.parquet")
    pred = pd.read_parquet(sb / "ledger" / "predictions.parquet")
    ed = res.report["evidence_depth"]
    complete = (t["rank_evidence_depth"] == "complete").to_numpy()
    chk = {}
    for col in ("rank_selected", "rank_reserve", "rank_selected_provisional"):
        chk[f"{col}_subset_of_complete"] = bool((~flag(t, col) | complete).all())
    chk["rank_selected_none"] = int(flag(t, "rank_selected").sum())
    chk["exploratory_n"], chk["exploratory_reserve_n"] = int(flag(t, "rank_selected_exploratory").sum()), int(flag(t, "rank_reserve_exploratory").sum())
    chk["provisional_n"] = int(flag(t, "rank_selected_provisional").sum())
    chk["exploratory_incomplete"] = int((flag(t, "rank_selected_exploratory") & ~complete).sum())
    chk["labels"] = t["rank_pool_label"].value_counts(dropna=False).to_dict()
    chk["exploratory_label_only_on_incomplete"] = bool((t.loc[t["rank_pool_label"] == ED.EXPLORATORY_LABEL, "rank_evidence_depth"] != "complete").all())
    chk["complete_never_exploratory_label"] = bool((t.loc[complete, "rank_pool_label"] != ED.EXPLORATORY_LABEL).all())
    chk["depth_counts_all"] = ed["depth_all"]
    chk["depth_counts_gated_in"] = ed["depth_gated_in"]
    chk["final_pool_shortfall"] = ed["shortfall"]["final_pool"]
    chk["provisional_shortfall"] = ed["shortfall"]["provisional"]
    chk["n_required"] = ed["required_rows"]["n_required"]
    chk["status_counts"] = {k: int(v) for k, v in t["rank_status"].value_counts().items()}
    # stage / control / fixture: nothing outside prod/final in any pool; no control or fixture ranked at all
    c2 = t.merge(cand[["cand_id", "id_run_stages", "id_is_control", "id_is_fixture"]], on="cand_id")
    pools = {"rank_selected": 0}
    for col in ("rank_selected", "rank_reserve", "rank_selected_provisional", "rank_selected_exploratory", "rank_reserve_exploratory"):
        m = flag(c2, col)
        pools[col] = {"n": int(m.sum()), "not_stage_eligible": int((~c2.loc[m, "rev_stage_eligible"].astype(bool)).sum()),
                      "controls": int(c2.loc[m, "id_is_control"].fillna(False).astype(bool).sum()), "fixtures": int(c2.loc[m, "id_is_fixture"].fillna(False).astype(bool).sum())}
    chk["pools_stage_control_fixture"] = pools
    chk["gated_in_not_stage_eligible"] = int((c2["rank_position"].notna() & ~c2["rev_stage_eligible"].astype(bool)).sum())
    chk["controls_or_fixtures_with_rank_position"] = int((c2["rank_position"].notna() & (c2["id_is_control"].fillna(False).astype(bool) | c2["id_is_fixture"].fillna(False).astype(bool))).sum())
    chk["seconds"] = round(time.time() - t0, 1)
    RESULT["steps"]["S1_rank_gate_complete"] = chk
    say("S1", chk)
    backup(lay, work / "bak_prod")

    # ---------------------------------------------------------------- S2 same snapshot, gate any
    sba = work / "sbx_any"
    any_yaml = work / "ranking_any.yaml"
    any_yaml.write_text(prod_yaml.read_text().replace("require_evidence_depth: complete ", "require_evidence_depth: any ", 1))
    assert "require_evidence_depth: any " in any_yaml.read_text()
    clone_sandbox(sb, sba, any_yaml)
    resa = R.run_ranking(Layout(sba), force_hypothesis=True, merge_first=False, merge_after=False, n_draws=a.n_draws, write=True)
    ta = resa.table.set_index("cand_id")
    tb = t.set_index("cand_id")
    new_cols = set(ED.DEPTH_COLUMNS) | {"rank_pool_label", "rank_selected_exploratory", "rank_reserve_exploratory"}
    gated_cols = {"rank_selected", "rank_reserve", "rank_selected_provisional", "rank_selection_frequency", "rank_diversity_blocked_by", "rev_blockers", "rank_ledger_base_signature",
                  "rank_status", "rev_export_class"}
    same_cols, diff_cols = [], {}
    for c in [c for c in tb.columns if c in ta.columns and c not in new_cols | gated_cols]:
        x = [R._canon(v, True) for v in tb[c]]
        y = [R._canon(v, True) for v in ta[c].reindex(tb.index)]
        if x == y:
            same_cols.append(c)
        else:
            diff_cols[c] = sum(1 for p, q in zip(x, y) if p != q)
    chk2 = {"n_legacy_columns_compared": len(same_cols) + len(diff_cols), "legacy_columns_different": diff_cols,
            "rank_position_equal": bool((tb["rank_position"].fillna(-1).astype(int) == ta["rank_position"].reindex(tb.index).fillna(-1).astype(int)).all()),
            "rank_status_equal": bool((tb["rank_status"] == ta["rank_status"].reindex(tb.index)).all()),
            "exploratory_equals_any_gate_provisional": bool((tb["rank_selected_exploratory"].fillna(False).astype(bool) == ta["rank_selected_provisional"].reindex(tb.index).fillna(False).astype(bool)).all()),
            "any_gate_pool_flags_selected": int(ta["rank_selected"].fillna(False).astype(bool).sum()),
            "depth_columns_identical_across_gates": bool((tb["rank_evidence_depth"].astype(str) == ta["rank_evidence_depth"].reindex(tb.index).astype(str)).all()),
            "strata_equal": bool(pd.read_parquet(sb / "ledger" / "strata.parquet").equals(pd.read_parquet(sba / "ledger" / "strata.parquet")))}
    RESULT["steps"]["S2_gate_any_vs_complete"] = chk2
    say("S2", chk2)

    # ---------------------------------------------------------------- S3 export dry run with the production records
    t3 = time.time()
    ex = X.export_portfolio(lay, out_dir=sb / "submission", dry_run=True)
    rd = ex.readiness
    chk3 = {"status": ex.status, "status_starts_with_ready": str(ex.status).startswith("ready"), "counts": rd["counts"], "format_unresolved": rd["format_unresolved"],
            "exploratory_format": rd["exploratory_format"], "blockers": {b["code"]: b.get("n_candidates") for b in rd["blockers"]},
            "evidence_depth_final_pool_shortfall_text": rd["evidence_depth"]["final_pool"]["shortfall_text"], "rederived_from_ledger": rd["evidence_depth"]["rederived_from_ledger"],
            "human_review_required": rd["submission"]["human_review_required"], "seconds": round(time.time() - t3, 1)}
    RESULT["steps"]["S3_export_dry_run_production"] = chk3
    say("S3", chk3)

    # ---------------------------------------------------------------- S6 (production sandbox, switch OFF): forging a final-pool flag for a depth-complete candidate
    bak = work / "bak_prod"
    tt = pd.read_parquet(sb / "ledger" / "ranking.parquet")
    comp_ids = tt.loc[tt["rank_evidence_depth"] == "complete", "cand_id"].tolist()
    victim = comp_ids[0]
    forged = tt.copy()
    for c in ("rank_selected", "rank_status", "rev_export_class", "rank_pool_label"):
        forged[c] = forged[c].astype(object)
    i = forged.index[forged["cand_id"] == victim][0]
    forged.at[i, "rank_selected"], forged.at[i, "rank_status"], forged.at[i, "rev_export_class"], forged.at[i, "rank_pool_label"] = True, "selected", "ranked", "final_pool"
    rewrite_ranking(lay, forged)
    attempt_export(lay, "S6 production (switch OFF): forged rank_selected on a depth-complete candidate whose format is unresolved", True, ("FORMAT_UNRESOLVED",))
    restore(lay, bak)
    acc_block = yaml.safe_load((sb / "configs" / "ranking.yaml").read_text())["export"]["accept_exploratory_format"]
    RESULT["steps"]["S6_switch"] = {"enabled": acc_block["enabled"], "statement_len": len(acc_block["acceptance_statement"]), "accepted_utc": acc_block["accepted_utc"],
                                   "live_ranking_yaml_unchanged": common.sha256_file(prod_yaml) == RESULT["live_ranking_yaml_sha256"]}

    # ---------------------------------------------------------------- S4 what-if sandbox (family format `confirmed`; NOT an acceptance)
    sw = work / "sbx_whatif"
    clone_sandbox(sb, sw, prod_yaml)
    snap2 = snap
    for f in ("candidates.parquet", "ledger_state.json"):
        p = sw / "ledger" / f
        data = p.read_bytes()
        p.unlink()
        p.write_bytes(data)
    from glp1r_design import ledger as L

    cw = pd.read_parquet(sw / "ledger" / "candidates.parquet")
    cw["fmt_terminus_compatibility"] = "confirmed"
    cw["fmt_branch_decision"] = "documented_compatible"
    (sw / "ledger" / "candidates.parquet").write_bytes(L.parquet_bytes(cw))
    st = json.loads((sw / "ledger" / "ledger_state.json").read_text())
    st["outputs"]["candidates.parquet"]["sha256"] = common.sha256_file(sw / "ledger" / "candidates.parquet")
    if "bytes" in st["outputs"]["candidates.parquet"]:
        st["outputs"]["candidates.parquet"]["bytes"] = (sw / "ledger" / "candidates.parquet").stat().st_size
    (sw / "ledger" / "ledger_state.json").write_text(json.dumps(st, indent=1, sort_keys=True))
    lw = Layout(sw)
    rw = R.run_ranking(lw, force_hypothesis=True, merge_first=False, merge_after=False, n_draws=a.n_draws, write=True)
    tw = rw.table
    want = list(tw.loc[flag(tw, "rank_selected") | flag(tw, "rank_reserve") | flag(tw, "rank_selected_provisional") | flag(tw, "rank_selected_exploratory")
                       | flag(tw, "rank_reserve_exploratory") | (tw["rank_evidence_depth"] == "complete").to_numpy(), "cand_id"])
    want += list(tw[tw["rev_export_class"].eq("review_bundle")].sort_values("rank_position")["cand_id"].head(150))
    want = list(dict.fromkeys(want))
    predw = pd.read_parquet(sw / "ledger" / "predictions.parquet")
    n_linked = link_structures(predw, tw, sw, want)
    out_dir = sw / "submission"
    exw = X.export_portfolio(lw, out_dir=out_dir, dry_run=False)
    rdw = exw.readiness
    dfw = tw.merge(pd.read_parquet(sw / "ledger" / "candidates.parquet")[["cand_id", "id_run_stages", "id_is_control", "id_is_fixture"]], on="cand_id")
    rk = csv_rows(out_dir / "candidates_ranked.csv")
    rs = csv_rows(out_dir / "reserve.csv")
    names = {r[0] for r in rk[1:]} | {r[0] for r in rs[1:]}
    dep = dict(zip(tw["cand_id"], tw["rank_evidence_depth"]))
    stg = dict(zip(dfw["cand_id"], dfw["id_run_stages"]))
    text = (out_dir / "candidates_ranked.csv").read_text() + (out_dir / "reserve.csv").read_text()
    rv = csv_rows(out_dir / "candidates_for_review.csv")
    head = rv[0]
    labs: dict = {}
    for r in rv[1:]:
        labs[r[head.index("rank_pool_label")] or "(empty)"] = labs.get(r[head.index("rank_pool_label")] or "(empty)", 0) + 1
    sheets = sorted((out_dir / "review_sheets").glob("*.md"))
    banner = [p.stem for p in sheets if p.read_text().split("\n\n")[1].startswith(f"> **{ED.EXPLORATORY_LABEL}.**")]
    banner_depth = {dep.get(c): 0 for c in banner}
    for c in banner:
        banner_depth[dep.get(c)] += 1
    complete_with_banner = [p.stem for p in sheets if ED.EXPLORATORY_LABEL in p.read_text() and dep.get(p.stem) == "complete"]
    chk4 = {"snapshot": snap2, "structures_linked": n_linked, "status": exw.status, "status_starts_with_ready": str(exw.status).startswith("ready"), "counts": rdw["counts"],
            "ranked_header": rk[0], "reserve_header": rs[0], "n_ranked": len(rk) - 1, "n_reserve": len(rs) - 1,
            "all_exported_names_depth_complete": all(dep.get(n_) == "complete" for n_ in names), "exported_stages": sorted({stg.get(n_) for n_ in names}),
            "leak_words_in_ranked_reserve_csv": [w for w in ("exploratory", "evidence", "depth", "incomplete", "partial") if w in text.lower()],
            "review_labels": labs, "n_review_sheets": len(sheets), "n_banner_sheets": len(banner), "banner_sheet_depths": banner_depth, "complete_sheets_with_banner": complete_with_banner,
            "format_unresolved": rdw["format_unresolved"], "exploratory_format": rdw["exploratory_format"], "guards": rdw["guards"],
            "final_pool_shortfall_text": rdw["evidence_depth"]["final_pool"]["shortfall_text"], "evidence_depth_blockers": [b for b in rdw["blockers"] if b["code"].startswith("EVIDENCE_DEPTH")],
            "n_export_eligible_before_depth": rw.report["evidence_depth"]["n_export_eligible_before_depth_gate"], "n_export_eligible": rw.report["evidence_depth"]["n_export_eligible"],
            "final_pool_rank_positions": sorted(int(x) for x in tw.loc[flag(tw, "rank_selected"), "rank_position"])}
    RESULT["steps"]["S4_whatif_real_export"] = chk4
    say("S4", chk4)
    backup(lw, work / "bak_whatif")
    bw = work / "bak_whatif"
    base = pd.read_parquet(sw / "ledger" / "ranking.parquet")
    inc = base[(base["rank_evidence_depth"] != "complete") & base["rank_position"].notna() & (base["rev_export_class"] == "review_bundle")].sort_values("rank_position")
    inc_id = inc["cand_id"].iloc[0]
    comp = base[(base["rank_evidence_depth"] == "complete") & flag(base, "rank_selected")]["cand_id"].tolist()
    comp_id = comp[0]

    def edited(**cols_by_cand) -> pd.DataFrame:
        tb_ = base.copy()
        for c in {k for v in cols_by_cand.values() for k in v}:
            tb_[c] = tb_[c].astype(object) if c in tb_.columns else None
        for cid_, cols in cols_by_cand.items():
            i_ = tb_.index[tb_["cand_id"] == cid_][0]
            for k, v in cols.items():
                tb_.at[i_, k] = v
        return tb_

    # 5.1 depth columns forged to complete (review row)
    rewrite_ranking(lw, edited(**{inc_id: {"rank_evidence_depth": "complete", "rank_depth_ok_n": 96, "rank_depth_geometry_n": 96, "rank_pool_label": "provisional_complete"}}))
    attempt_export(lw, "5.1 incomplete review candidate forged to depth complete + provisional label", True, ("EVIDENCE_DEPTH_COLUMN_MISMATCH",))
    restore(lw, bw)
    # 5.2 pool flag forged, honest depth columns
    rewrite_ranking(lw, edited(**{inc_id: {"rank_selected": True, "rank_status": "selected", "rev_export_class": "ranked", "rank_pool_label": "final_pool"}}))
    attempt_export(lw, "5.2 incomplete candidate forged into rank_selected (honest depth columns)", True, ("EVIDENCE_DEPTH_INSUFFICIENT", "EXPLORATORY_LABEL_MISMATCH"))
    restore(lw, bw)
    # 5.3 reserve flag forged
    rewrite_ranking(lw, edited(**{inc_id: {"rank_reserve": True, "rank_status": "reserve", "rev_export_class": "reserve", "rank_pool_label": "final_reserve"}}))
    attempt_export(lw, "5.3 incomplete candidate forged into rank_reserve", True, ("EVIDENCE_DEPTH_INSUFFICIENT",))
    restore(lw, bw)
    # 5.4 everything forged consistently (flag, depth columns, label, status)
    rewrite_ranking(lw, edited(**{inc_id: {"rank_selected": True, "rank_status": "selected", "rev_export_class": "ranked", "rank_pool_label": "final_pool", "rank_evidence_depth": "complete",
                                            "rank_depth_ok_n": 96, "rank_depth_geometry_n": 96}}))
    attempt_export(lw, "5.4 incomplete candidate forged into the pool with consistent depth columns and label", True, ("EVIDENCE_DEPTH_COLUMN_MISMATCH",))
    restore(lw, bw)
    # 5.5 exploratory label removed from an incomplete candidate in the review bundle
    rewrite_ranking(lw, edited(**{inc_id: {"rank_pool_label": None}}))
    attempt_export(lw, "5.5 exploratory label removed from an incomplete review candidate", True, ("EXPLORATORY_LABEL_MISMATCH",))
    restore(lw, bw)
    # 5.6 a depth-complete pool member relabelled exploratory (the label must follow the ledger in both directions)
    rewrite_ranking(lw, edited(**{comp_id: {"rank_pool_label": ED.EXPLORATORY_LABEL}}))
    attempt_export(lw, "5.6 depth-complete final-pool member relabelled exploratory", True, ("EXPLORATORY_LABEL_MISMATCH",))
    restore(lw, bw)
    # 5.7 dropped columns
    for col in ("rank_evidence_depth", "rank_pool_label", "rank_selected_exploratory", "rank_depth_gaps"):
        rewrite_ranking(lw, base.drop(columns=[col]))
        attempt_export(lw, f"5.7 ranking without column {col}", True, ("lacks the evidence-depth columns",))
        restore(lw, bw)
    # 5.8 ranking computed with another gate level
    rep = json.loads((bw / "ranking_report.json").read_text())
    rep["evidence_depth"] = {**rep["evidence_depth"], "require": "any"}
    rewrite_ranking(lw, base, rep)
    attempt_export(lw, "5.8 ranking report says gate `any`, configuration says `complete`", True, ("evidence-depth gate 'any'",))
    restore(lw, bw)
    # 5.9 configuration loosened after the ranking
    yp = sw / "configs" / "ranking.yaml"
    ytxt = yp.read_text()
    yp.write_text(ytxt.replace("require_evidence_depth: complete ", "require_evidence_depth: any ", 1))
    attempt_export(lw, "5.9 ranking.yaml loosened to `any` after the ranking", True)
    yp.write_text(ytxt)
    # 5.10 predict.yaml edited (one seed fewer) after the ranking
    pp = sw / "configs" / "predict.yaml"
    ptxt = pp.read_text()
    pp.write_text(ptxt.replace("seeds: [11, 12, 13, 14, 15]", "seeds: [11, 12, 13, 14]", 1))
    assert pp.read_text() != ptxt
    attempt_export(lw, "5.10 predict.yaml finalist seeds changed after the ranking", True, ("changed since the ranking",))
    pp.write_text(ptxt)
    # 5.11 stale ledger signature
    rep2 = json.loads((bw / "ranking_report.json").read_text())
    rep2["ledger_base_signature"] = "0" * 64
    (lw.ledger / "ranking_report.json").write_text(json.dumps(rep2))
    attempt_export(lw, "5.11 ranking report from other ledger inputs (stale)", True, ("stale",))
    restore(lw, bw)
    # 5.12 edited ranking file without refreshing its hash
    (lw.ledger / "ranking.parquet").write_bytes((bw / "ranking.parquet").read_bytes() + b"\0")
    attempt_export(lw, "5.12 ranking.parquet edited without refreshing the report hash", True, ("does not match",))
    restore(lw, bw)
    # 5.13 depth-complete candidate rows removed from the ledger predictions (a ledger that lost evidence after ranking): the stored ranking must not be trusted
    #       (the ledger hash check refuses an edited predictions table; this documents that the export cannot be fed a ranking for other predictions)
    # 5.14 pristine ranking exports again
    attempt_export(lw, "5.14 pristine ranking still exports (dry run)", False)
    RESULT["attacks_summary"] = {"n": len(RESULT["attacks"]), "n_ok": sum(1 for x in RESULT["attacks"] if x["ok"]), "failed": [x["label"] for x in RESULT["attacks"] if not x["ok"]]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(RESULT, indent=1, default=str))
    say("DONE", RESULT["attacks_summary"])
    return 0 if not RESULT["attacks_summary"]["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())

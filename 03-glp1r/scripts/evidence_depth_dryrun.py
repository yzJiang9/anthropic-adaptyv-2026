#!/usr/bin/env python
"""Real-data dry run of the evidence-depth gate in a SANDBOX root (never the real ledger, ranking or submission).

What it does (docs/evidence_depth_selection_spec.md section 9):
  1. builds a sandbox root from a consistent snapshot of the live ledger (HARD LINKS of the ledger tables; copies of the configs; nothing under the real ledger/ is modified),
  2. runs `rank.run_ranking` (mechanism_hypothesis mode, no merge) and `export.export_portfolio(dry_run=True)` inside the sandbox with the CURRENT installed code and the shipped
     `configs/ranking.yaml` (or --ranking-yaml),
  3. summarises: how many candidates are depth-complete, how many would be in the final / provisional pool, the composition of the pools (family, effective independent root lineages,
     pose groups, novelty status, terminal robustness, Boltz-2 / AF2 ipTM ranges) and the export dry-run status and blockers.
Only computational screening measurements are summarised. With the exploratory-format switch OFF (the shipped state) no candidate is export-eligible (FORMAT_UNRESOLVED), so the "final pool" is
empty by construction; the PROVISIONAL pool (depth-gated; would be selected if every other unresolved issue were resolved) is the number that shows what the pool would hold. The switch is never
enabled here and no acceptance text is written.

Usage: PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/evidence_depth_dryrun.py [--sandbox DIR] [--ranking-yaml FILE] [--n-draws N] [--out-json FILE] [--out-md FILE] [--out-tsv FILE]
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

PROJECT = Path(__file__).resolve().parents[1]
LEDGER_FILES = ("candidates.parquet", "candidates.tsv", "designs.parquet", "funnel.json", "lineages.parquet", "predictions.parquet", "rejections.tsv", "schema.json",
                "task_status.tsv", "ledger_state.json")
CONFIG_FILES = ("campaign.yaml", "geometry.yaml", "predict.yaml", "predictor_criteria.yaml")


def sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_sandbox(sb: Path, ranking_yaml: Path, retries: int = 6) -> dict:
    """Hard-linked, hash-consistent snapshot of the live ledger tables (a merge may be running: retry until ledger_state.json agrees with the files)."""
    if sb.exists():
        shutil.rmtree(sb)
    for d in ("ledger", "configs", "data/processed/controls", "data/processed/structures", "reports", "references"):
        (sb / d).mkdir(parents=True, exist_ok=True)
    shutil.copy2(ranking_yaml, sb / "configs" / "ranking.yaml")
    for f in CONFIG_FILES:
        shutil.copy2(PROJECT / "configs" / f, sb / "configs" / f)
    shutil.copytree(PROJECT / "configs" / "format_decisions", sb / "configs" / "format_decisions")
    shutil.copy2(PROJECT / "data/processed/controls/controls.json", sb / "data/processed/controls/controls.json")
    reg = PROJECT / "data/processed/structures/registry.json"
    if reg.exists():
        shutil.copy2(reg, sb / "data/processed/structures/registry.json")
    shutil.copy2(PROJECT / "reports" / "organizer_questions.md", sb / "reports" / "organizer_questions.md")
    for f in sorted((PROJECT / "references").glob("requirements_live_*.json")):
        shutil.copy2(f, sb / "references" / f.name)
    for k in range(retries):
        for f in (sb / "ledger").glob("*"):
            f.unlink()
        for f in LEDGER_FILES:
            (sb / "ledger" / f).hardlink_to(PROJECT / "ledger" / f)
        st = json.loads((sb / "ledger" / "ledger_state.json").read_text())
        if all(sha256(sb / "ledger" / n) == m["sha256"] for n, m in st["outputs"].items()):
            return {"base_signature": st["base_signature"], "n_candidates": st["counts"]["n_candidates"], "n_predictions": st["counts"]["n_predictions"],
                    "ledger_state_mtime": (PROJECT / "ledger" / "ledger_state.json").stat().st_mtime}
        time.sleep(20)
    raise SystemExit("could not get a consistent ledger snapshot (a merge kept running)")


def rng(v: pd.Series) -> dict:
    v = pd.to_numeric(v, errors="coerce").dropna()
    return {"n": int(len(v)), "min": None if v.empty else round(float(v.min()), 3), "median": None if v.empty else round(float(v.median()), 3),
            "max": None if v.empty else round(float(v.max()), 3)}


def pool_iptm(pool_ids: list[str], pred: pd.DataFrame, ranking: pd.DataFrame) -> dict:
    """ipTM ranges of a pool, per predictor stratum (descriptive; never pooled across predictors): Boltz-2 principal-stratum median (what the ranking uses), Boltz-2 on 6X18_active /
    mature only (median over seeds) and AF2-multimer v3 on 6X18_active / mature (its single row per model; five parameter sets inside)."""
    out: dict = {}
    r = ranking[ranking["cand_id"].isin(pool_ids)]
    if "pred_principal_iptm_median" in r.columns:
        out["boltz2_principal_stratum_median_iptm"] = rng(r["pred_principal_iptm_median"])
    p = pred[pred["cand_id"].isin(pool_ids) & pred["status"].eq("ok") & pred["model_id"].eq("6X18_active") & pred["terminal_scenario"].eq("mature")
             & pred["template_mode"].eq("receptor_template_only")]
    b = p[p["predictor"].eq("boltz2")].groupby("cand_id")["pred_iptm"].median()
    a = p[p["predictor"].eq("af2_multimer_v3")].groupby("cand_id")["pred_iptm"].median()
    out["boltz2_6X18_mature_median_iptm"] = rng(b)
    out["af2_6X18_mature_iptm"] = rng(a)
    out["n_with_both_predictors_6X18_mature"] = int(len(set(b.index) & set(a.index)))
    return out


def whatif_format_confirmed(sb: Path, ranking_yaml: Path, n_draws: int) -> dict:
    """SANDBOX-ONLY what-if (never the live tree): in private copies of the two ledger files that carry the family format status (candidates.parquet and its hash in ledger_state.json) every
    family is set to `confirmed`, to count what ELSE keeps candidates out of the final pool and to run the export guards (structure check, provenance, novelty, depth re-derivation) on real
    candidates. This is NOT an acceptance, NOT a statement about the tested molecular form (the real decision records stay `unresolved`) and the exploratory-format switch is not touched."""
    from glp1r_design import export as X, ledger as L, rank as R
    from glp1r_design.schemas import Layout

    sb2 = Path(str(sb) + "_whatif_format")
    snap = make_sandbox(sb2, Path(ranking_yaml))
    for f in ("candidates.parquet", "ledger_state.json"):                       # break the hard links of the two files that are edited (the live files are never modified)
        p = sb2 / "ledger" / f
        data = p.read_bytes()
        p.unlink()
        p.write_bytes(data)
    cand = pd.read_parquet(sb2 / "ledger" / "candidates.parquet")
    cand["fmt_terminus_compatibility"] = "confirmed"
    cand["fmt_branch_decision"] = "documented_compatible"
    (sb2 / "ledger" / "candidates.parquet").write_bytes(L.parquet_bytes(cand))
    st = json.loads((sb2 / "ledger" / "ledger_state.json").read_text())
    st["outputs"]["candidates.parquet"]["sha256"] = sha256(sb2 / "ledger" / "candidates.parquet")
    if "bytes" in st["outputs"]["candidates.parquet"]:
        st["outputs"]["candidates.parquet"]["bytes"] = (sb2 / "ledger" / "candidates.parquet").stat().st_size
    (sb2 / "ledger" / "ledger_state.json").write_text(json.dumps(st, indent=1, sort_keys=True))
    lay = Layout(sb2)
    res = R.run_ranking(lay, force_hypothesis=True, merge_first=False, merge_after=False, n_draws=n_draws, write=True)
    t = res.table
    pred = pd.read_parquet(sb2 / "ledger" / "predictions.parquet")
    want = t[t["rev_export_class"].isin(["ranked", "reserve"])]["cand_id"].tolist() + t[t["rev_export_class"].eq("review_bundle")].sort_values("rank_position")["cand_id"].head(150).tolist()
    n_linked = 0
    for cid_ in want:                                                              # the export reads the structure files inside the root: hard-link those of the exported candidates
        r = t[t["cand_id"] == cid_].iloc[0]
        sr = X.choose_structure_row(pred, cid_, None if pd.isna(r.get("rank_principal_stratum")) else str(r["rank_principal_stratum"]))
        if sr is None or pd.isna(sr.get("structure_path")):
            continue
        src, dst = PROJECT / str(sr["structure_path"]), sb2 / str(sr["structure_path"])
        if src.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.hardlink_to(src)
            n_linked += 1
    cand_all = pd.read_parquet(sb2 / "ledger" / "candidates.parquet")
    keep = [c for c in ("cand_id", "id_family", "gen_root_lineage_id", "id_primary_lineage_id", "clu_pose_group", "clu_sequence_id", "nov_eligibility_review") if c in cand_all.columns]
    view = t.merge(cand_all[keep], on="cand_id", how="left", suffixes=("", "_c"))
    pools = {}
    for name, col in (("final_pool", "rank_selected"), ("final_reserve", "rank_reserve"), ("provisional_depth_gated", "rank_selected_provisional")):
        m = view[col].fillna(False).astype(bool)
        pools[name] = {"summary": ED_pool_summary(view[m]), "iptm": pool_iptm(list(view.loc[m, "cand_id"]), pred, view)}
    ed = res.report["evidence_depth"]
    try:
        ex = X.export_portfolio(lay, out_dir=sb2 / "submission", dry_run=True)
        export = {"status": ex.status, "counts": ex.readiness["counts"], "blockers": [{"code": b["code"], "n": b.get("n_candidates"), "scope": b.get("scope")} for b in ex.readiness["blockers"]],
                  "final_pool_shortfall_text": ex.readiness["evidence_depth"]["final_pool"]["shortfall_text"] if ex.readiness["evidence_depth"].get("rederived_from_ledger") else None,
                  "exploratory_format": ex.readiness["exploratory_format"], "guards": ex.readiness["guards"], "structures_linked": n_linked}
    except X.ExportRefused as e:
        export = {"status": "REFUSED", "message": str(e), "problems": e.problems[:12], "structures_linked": n_linked}
    return {"note": "sandbox what-if only: family format status set to `confirmed` in private copies of the sandbox ledger files; NOT an acceptance and not a statement about the tested form",
            "snapshot": snap, "n_export_eligible_before_depth_gate": ed["n_export_eligible_before_depth_gate"], "n_export_eligible": ed["n_export_eligible"],
            "selection": ed["selection"], "shortfall": ed["shortfall"], "pools": pools, "export_dry_run": export,
            "final_pool_rank_positions": [int(x) for x in view[view["rank_selected"].fillna(False).astype(bool)].sort_values("rank_position")["rank_position"]]}


def ED_pool_summary(frame: pd.DataFrame) -> dict:
    from glp1r_design import evidence_depth as ED

    return ED.pool_summary(frame)


def _fmt_rng(r: dict | None) -> str:
    return "n/a" if not r or not r.get("n") else f"{r['min']}-{r['max']} (median {r['median']}, n={r['n']})"


def _fmt_pool(name: str, p: dict) -> list[str]:
    s = p["summary"]
    if s.get("n", 0) == 0:
        return [f"| {name} | 0 | - | - | - | - | - | - |"]
    fam = ", ".join(f"{k.replace('A_ext_peptide_', 'PEP ')}: {v}" for k, v in s["families"].items())
    nov = ", ".join(f"{k}: {v}" for k, v in s.get("novelty_review", {}).items())
    ter = ", ".join(f"{k}: {v}" for k, v in s.get("terminal_robustness", {}).items())
    sec = ", ".join(f"{k}: {v}" for k, v in s.get("second_predictor", {}).items())
    return [f"| {name} | {s['n']} | {s['effective_independent_root_lineages']} | {s['pose_groups']} | {fam} | {nov} | {ter} (AF2 stratum: {sec}) | "
            f"Boltz-2 {_fmt_rng(p['iptm'].get('boltz2_6X18_mature_median_iptm'))}; AF2 {_fmt_rng(p['iptm'].get('af2_6X18_mature_iptm'))} |"]


def render_md(sm: dict) -> str:
    d, g, sel = sm["depth_all"], sm["depth_gated_in"], sm["selection"]
    ex, wi = sm["export_dry_run"], sm["what_if"]
    L = [f"# Evidence-depth gate: real-data dry run (sandbox)", "",
         f"Generated {sm['utc']} by `scripts/evidence_depth_dryrun.py` in a sandbox root (`{sm['sandbox']}`: hard-linked snapshot of the live ledger, base signature `{sm['snapshot']['base_signature'][:12]}`, "
         f"{sm['snapshot']['n_candidates']} candidates, {sm['snapshot']['n_predictions']} prediction rows; configs copied; the live ledger, ranking and `submission/` are never written). "
         f"Gate `{sm['gate']}`, {sm['required_rows']['n_required']} required prediction rows per candidate (profile `{sm['required_rows']['profile']}`, rows sha256 `{sm['required_rows']['required_rows_sha256'][:12]}`), "
         f"mode mechanism_hypothesis, {sm['n_draws']} sensitivity draws, ranking {sm['rank_seconds']} s. Everything below is a count of computational screening records; none is evidence of binding or activation, "
         "the exploratory-format switch is OFF and was not touched.", "",
         "## 1. Candidates by evidence depth", "",
         "| population | complete | partial | minimal | total |", "|---|---:|---:|---:|---:|",
         f"| all ledger candidates | {d['complete']} | {d['partial']} | {d['minimal']} | {sm['snapshot']['n_candidates']} |",
         f"| gated in (gates 1-3 passed) | {g['complete']} | {g['partial']} | {g['minimal']} | {sm['n_gated_in']} |", "",
         f"Of the {wi['depth_complete_gated_in']} depth-complete gated-in candidates, {wi['depth_complete_gated_in_with_all_five_axes']} have all five ranking axes (novelty evaluated: the selection walk can take them), "
         f"{wi['depth_complete_gated_in_without_novelty_axis']} lack the novelty axis. {wi['of_which_novelty_module_cleared']} have an internally cleared novelty assessment, "
         f"{wi['of_which_only_format_questions_remain']} have no blocker except the open terminal-format question (FORMAT_UNRESOLVED / missing format decision). "
         f"Blockers of the depth-complete candidates: {json.dumps(wi['blocker_counts_depth_complete'], sort_keys=True)}.", "",
         "## 2. Selections", "",
         "| list | n | complete | partial | minimal |", "|---|---:|---:|---:|---:|",
         f"| exploratory selection (ungated top {sel['exploratory']}) | {sel['exploratory']} | {sel['exploratory_by_depth']['complete']} | {sel['exploratory_by_depth']['partial']} | {sel['exploratory_by_depth']['minimal']} |",
         f"| exploratory reserve | {sel['exploratory_reserve']} | {sel['exploratory_reserve_by_depth']['complete']} | {sel['exploratory_reserve_by_depth']['partial']} | {sel['exploratory_reserve_by_depth']['minimal']} |",
         f"| provisional pool (depth-gated; every other unresolved issue assumed resolved) | {sel['provisional']} | {sel['provisional']} | 0 | 0 |",
         f"| final pool (`rank_selected`) / reserve (`rank_reserve`) | {sel['final_pool']} / {sel['final_reserve']} | - | - | - |", "",
         f"Final pool: {sel['final_pool']} of {sm['shortfall']['final_pool']['cap']} (shortfall {sm['shortfall']['final_pool']['shortfall_pool']}), reserve {sel['final_reserve']} of {sm['shortfall']['final_pool']['reserve_target']}: "
         f"with the exploratory-format switch OFF every candidate is blocked by FORMAT_UNRESOLVED, so the final pool is empty by construction ({sm['n_export_eligible_before_depth_gate']} candidates export-eligible before the depth gate, "
         f"{sm['n_export_eligible']} after). The provisional pool shows what the pool would hold: {sel['provisional']} of {sm['shortfall']['provisional']['cap']} slots filled "
         f"(shortfall {sm['shortfall']['provisional']['shortfall_pool']}); the exploratory top {sel['exploratory']} holds only {sel['exploratory'] - sel['exploratory_incomplete']} depth-complete candidates "
         f"({sel['exploratory_incomplete']} not eligible).", "",
         "## 3. Composition of the lists (counts of ledger/ranking fields)", "",
         "| list | n | effective independent root lineages | pose groups | families | novelty module | terminal robustness (Boltz-2 principal stratum) | ipTM at 6X18_active / mature |",
         "|---|---:|---:|---:|---|---|---|---|"]
    for name, key in (("provisional pool (depth-gated)", "provisional_depth_gated"), ("exploratory selection", "exploratory_selected"), ("exploratory reserve", "exploratory_reserve")):
        L += _fmt_pool(name, sm["pools"][key])
    L += ["", f"Rank positions (exploratory order): provisional pool {sm['provisional_rank_positions']}; exploratory selection {sm['exploratory_rank_positions']}.", "",
          "## 4. Export dry run (`glp1r export --dry-run` equivalent, sandbox)", ""]
    if ex.get("status") == "REFUSED":
        L += [f"REFUSED: {ex['message']}"] + [f"- {p}" for p in ex.get("problems", [])]
    else:
        L += [f"Status `{ex['status']}`; counts {json.dumps(ex['counts'], sort_keys=True)}; format_unresolved {ex['format_unresolved']}.", "", "| blocker | candidates | scope |", "|---|---:|---|"]
        L += [f"| {b['code']} | {b['n']} | {b['scope']} |" for b in ex["blockers"]]
        sh = [b for b in ex["blockers"] if b["code"] == "EVIDENCE_DEPTH_SHORTFALL"]
        if sh:
            L += ["", "EVIDENCE_DEPTH_SHORTFALL detail: " + sh[0]["detail"]]
    w = sm.get("whatif_format_confirmed")
    if w:
        L += ["", "## 5. Sandbox what-if: the family format status set to `confirmed` (NOT an acceptance; the real records stay unresolved)", "",
              w["note"] + ".", "",
              f"Export-eligible candidates (cleared, evaluations complete, stage allowed): {w['n_export_eligible_before_depth_gate']} before the depth gate, {w['n_export_eligible']} after it. "
              f"Final pool {w['selection']['final_pool']} of {w['shortfall']['final_pool']['cap']} (shortfall {w['shortfall']['final_pool']['shortfall_pool']}), reserve {w['selection']['final_reserve']} of "
              f"{w['shortfall']['final_pool']['reserve_target']} (shortfall {w['shortfall']['final_pool']['shortfall_reserve']}); rank positions of the final pool {w['final_pool_rank_positions']}.", "",
              "| list | n | effective independent root lineages | pose groups | families | novelty module | terminal robustness (Boltz-2 principal stratum) | ipTM at 6X18_active / mature |",
              "|---|---:|---:|---:|---|---|---|---|"]
        for name, key in (("final pool", "final_pool"), ("final reserve", "final_reserve")):
            L += _fmt_pool(name, w["pools"][key])
        e2 = w["export_dry_run"]
        L += ["", f"Export dry run in that sandbox: status `{e2['status']}`" + (f", counts {json.dumps(e2['counts'], sort_keys=True)}" if "counts" in e2 else "") + f"; {e2.get('structures_linked')} structure files hard-linked into the sandbox."]
        if e2["status"] == "REFUSED":
            L += [f"REFUSED: {e2['message']}"] + [f"- {p}" for p in e2.get("problems", [])]
        else:
            L += ["", "| blocker | candidates | scope |", "|---|---:|---|"] + [f"| {b['code']} | {b['n']} | {b['scope']} |" for b in e2["blockers"]]
            if e2.get("final_pool_shortfall_text"):
                L += ["", e2["final_pool_shortfall_text"]]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sandbox", default=str(PROJECT / "tmp" / "evdepth" / "dryrun_root"))
    ap.add_argument("--ranking-yaml", default=str(PROJECT / "configs" / "ranking.yaml"))
    ap.add_argument("--n-draws", type=int, default=50)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--out-tsv", default=None)
    ap.add_argument("--whatif-format-confirmed", action="store_true", help="also run the SANDBOX-ONLY what-if in which the family format status is `confirmed` (counts what else blocks; not an acceptance)")
    a = ap.parse_args()
    sb = Path(a.sandbox).resolve()
    if PROJECT in sb.parents and PROJECT / "tmp" not in sb.parents:
        raise SystemExit("the sandbox must lie under tmp/ (never in the live tree)")
    snap = make_sandbox(sb, Path(a.ranking_yaml))
    from glp1r_design import evidence_depth as ED, export as X, rank as R
    from glp1r_design.schemas import Layout

    lay = Layout(sb)
    t0 = time.time()
    res = R.run_ranking(lay, force_hypothesis=True, merge_first=False, merge_after=False, n_draws=a.n_draws, write=True)
    t_rank = time.time() - t0
    t = res.table
    cfg = R.load_config(lay)
    pred = pd.read_parquet(sb / "ledger" / "predictions.parquet")
    cand = pd.read_parquet(sb / "ledger" / "candidates.parquet")
    keep = [c for c in ("cand_id", "id_family", "gen_root_lineage_id", "id_primary_lineage_id", "clu_pose_group", "clu_sequence_id", "nov_eligibility_review", "seq_length") if c in cand.columns]
    view = t.merge(cand[keep], on="cand_id", how="left", suffixes=("", "_c"))
    ed = res.report["evidence_depth"]
    try:
        ex = X.export_portfolio(lay, out_dir=sb / "submission", dry_run=True)
        export = {"status": ex.status, "counts": ex.readiness["counts"], "blockers": [{"code": b["code"], "n": b.get("n_candidates"), "scope": b.get("scope"),
                                                                                   "detail": (b.get("detail") or "")[:700]} for b in ex.readiness["blockers"]],
                  "evidence_depth": ex.readiness["evidence_depth"], "format_unresolved": ex.readiness["format_unresolved"],
                  "exploratory_format": ex.readiness["exploratory_format"]}
    except X.ExportRefused as e:
        export = {"status": "REFUSED", "message": str(e), "problems": e.problems[:10]}
    pools = {}
    for name, col in (("final_pool", "rank_selected"), ("final_reserve", "rank_reserve"), ("provisional_depth_gated", "rank_selected_provisional"),
                      ("exploratory_selected", "rank_selected_exploratory"), ("exploratory_reserve", "rank_reserve_exploratory")):
        m = view[col].fillna(False).astype(bool)
        pools[name] = {"summary": ED.pool_summary(view[m]), "iptm": pool_iptm(list(view.loc[m, "cand_id"]), pred, view),
                       "rank_position": None if not m.any() else {"min": int(view.loc[m, "rank_position"].min()), "median": float(view.loc[m, "rank_position"].median()),
                                                                 "max": int(view.loc[m, "rank_position"].max())}}
    # what-if (descriptive only; no rank logic changes): what keeps the depth-complete candidates out of the export today? FORMAT_UNRESOLVED and the missing format decision are the SAME
    # open question (the terminal format of the tested molecule), reported separately from the candidate-specific blockers
    complete = view["rank_evidence_depth"].eq("complete") & view["rank_position"].notna()
    fmt_codes = {"FORMAT_UNRESOLVED", "EVAL_MISSING:format_decision"}
    blk = {i: set(json.loads(s)) if isinstance(s, str) else set() for i, s in view.loc[complete, "rev_blockers"].items()}
    only_fmt = {i for i, b in blk.items() if b <= fmt_codes}
    prov_mask = view["rank_selected_provisional"].fillna(False).astype(bool)
    prov_idx = set(view.index[prov_mask])
    what_if = {"depth_complete_gated_in": int(complete.sum()),
               "of_which_novelty_module_cleared": int((complete & view["nov_eligibility_review"].eq("computational_review_cleared")).sum()),
               "of_which_only_format_questions_remain": len(only_fmt),
               "provisional_pool_n": int(prov_mask.sum()),
               "provisional_pool_novelty_module_cleared": int((prov_mask & view["nov_eligibility_review"].eq("computational_review_cleared")).sum()),
               "provisional_pool_only_format_questions_remain": len(only_fmt & prov_idx),
               "blocker_counts_depth_complete": {}}
    cnt: dict[str, int] = {}
    for b in blk.values():
        for c in b:
            cnt[c.split(":")[0] if c.startswith(("EVIDENCE", "NOVELTY", "ORIGIN", "STAGE", "DIVERSITY")) else c] = cnt.get(c.split(":")[0] if c.startswith(("EVIDENCE", "NOVELTY", "ORIGIN", "STAGE", "DIVERSITY")) else c, 0) + 1
    what_if["blocker_counts_depth_complete"] = dict(sorted(cnt.items()))
    axes = [c for c in view.columns if c.startswith("rank_axis_")]
    in_walk = view[axes].notna().all(axis=1) & view["rank_position"].notna()        # all five axes available: the candidates the selection walk can take (novelty evaluated)
    what_if["depth_complete_gated_in_with_all_five_axes"] = int((complete & in_walk).sum())
    what_if["gated_in_with_all_five_axes"] = int((view["rank_position"].notna() & in_walk).sum())
    what_if["depth_complete_gated_in_without_novelty_axis"] = int((complete & ~in_walk).sum())
    prov = view[view["rank_selected_provisional"].fillna(False).astype(bool)].sort_values("rank_position")
    expl = view[view["rank_selected_exploratory"].fillna(False).astype(bool)].sort_values("rank_position")
    summary = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sandbox": str(sb.relative_to(PROJECT)) if PROJECT in sb.parents else str(sb), "snapshot": snap,
               "ranking_yaml_sha256": sha256(Path(a.ranking_yaml)), "rank_seconds": round(t_rank, 1), "n_draws": a.n_draws, "gate": cfg["selection"]["require_evidence_depth"],
               "required_rows": ed["required_rows"], "depth_all": ed["depth_all"], "depth_gated_in": ed["depth_gated_in"], "n_gated_in": ed["n_gated_in"],
               "selection": ed["selection"], "shortfall": ed["shortfall"], "n_export_eligible_before_depth_gate": ed["n_export_eligible_before_depth_gate"],
               "n_export_eligible": ed["n_export_eligible"], "report_counts": {k: res.report["counts"][k] for k in ("candidates", "gated_in", "complete_axes", "export_eligible", "ranked",
                                                                                                                            "reserve", "provisional_selected", "review_bundle")},
               "pools": pools, "what_if": what_if, "export_dry_run": export,
               "terminal_robustness_counts_ranking": res.report["terminal_robustness"].get("counts"),
               "provisional_rank_positions": [int(x) for x in prov["rank_position"]], "exploratory_rank_positions": [int(x) for x in expl["rank_position"]],
               "exploratory_depth": expl["rank_evidence_depth"].value_counts().to_dict()}
    if a.whatif_format_confirmed:
        summary["whatif_format_confirmed"] = whatif_format_confirmed(sb, Path(a.ranking_yaml), a.n_draws)
    if a.out_md:
        Path(a.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_md).write_text(render_md(summary))
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(summary, indent=1, sort_keys=True, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if a.out_tsv:
        cols = ["rank_position", "cand_id", "id_family", "rank_pool_label", "rank_evidence_depth", "rank_depth_ok_n", "rank_depth_geometry_n", "rank_selected_provisional",
                "rank_selected_exploratory", "rank_reserve_exploratory", "rev_eligibility_review", "rev_terminal_robustness", "rev_terminal_second_predictor", "nov_eligibility_review",
                "gen_root_lineage_id", "rank_cluster_lineage", "clu_pose_group", "pred_principal_iptm_median"]
        sel = view[view[["rank_selected_provisional", "rank_selected_exploratory", "rank_reserve_exploratory"]].fillna(False).astype(bool).any(axis=1)].sort_values("rank_position")
        Path(a.out_tsv).parent.mkdir(parents=True, exist_ok=True)
        sel[[c for c in cols if c in sel.columns]].to_csv(a.out_tsv, sep="\t", index=False)
    print(json.dumps({k: summary[k] for k in ("gate", "depth_all", "depth_gated_in", "selection", "n_export_eligible", "what_if")}, indent=1, sort_keys=True, default=str))
    print("export dry run:", export.get("status"), [(b["code"], b["n"]) for b in export.get("blockers", [])])
    return 0


if __name__ == "__main__":
    sys.exit(main())

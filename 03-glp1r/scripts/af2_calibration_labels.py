#!/usr/bin/env python
"""Old vs new terminal-robustness labels on a frozen snapshot of the ledger tables (reports/af2_calibration.md).

    run      --snapshot DIR --out DIR [--predictor-criteria FILE] [--subset LIST.tsv]    rank_candidates in memory (n_draws=0, nothing written to the project)
             with the code found on PYTHONPATH (old = the unmodified tree, new = the development/installed tree)
    compare  --old DIR --new DIR [--list LIST.tsv] --out-json FILE --out-tsv FILE       Boltz-2 byte-identity check (every column except the second-predictor ones, the
             boltz2 strata, the report) and the old/new label table of the listed candidates

The snapshot is a directory with copies of ledger/candidates.parquet and ledger/predictions.parquet (hashes recorded). The ranking mode is the autopilot's
(mechanism_hypothesis), the allowed stages are those of configs/ranking.yaml.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONNOUSERSITE", "1")
import pandas as pd

ROOT = Path(os.environ.get("GLP1R_ROOT", Path(__file__).resolve().parents[1]))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cmd_run(a: argparse.Namespace) -> int:
    from glp1r_design import rank as R, schemas as S
    snap, out = Path(a.snapshot), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lay = S.Layout(ROOT)
    cfg = R.load_config(lay)
    campaign = S.load_campaign_yaml(lay)
    cand = pd.read_parquet(snap / "candidates.parquet")
    pred = pd.read_parquet(snap / "predictions.parquet")
    if a.subset:
        ids = set(pd.read_csv(a.subset, sep="\t")["cand_id"])
        cand, pred = cand[cand["cand_id"].isin(ids)], pred[pred["cand_id"].isin(ids)]
    crit, crit_sha, _ = R.load_geometry_criteria(lay, R.terminal_cfg(cfg)["geometry_config"])
    kw = {}
    if hasattr(R, "load_depth_spec"):          # evidence-depth gate (2026-10-14): the required-row list of THIS root; code trees before the gate have no such function
        kw["depth_spec"] = R.load_depth_spec(lay, cfg)
    if a.predictor_criteria:
        if not hasattr(R, "load_predictor_criteria"):
            raise SystemExit("this code tree has no predictor-specific criteria (old code)")
        tmp_root = out / "pc_root"
        (tmp_root / "configs").mkdir(parents=True, exist_ok=True)
        (tmp_root / "configs" / "predictor_criteria.yaml").write_bytes(Path(a.predictor_criteria).read_bytes())
        kw["predictor_criteria"] = R.load_predictor_criteria(S.Layout(tmp_root), "configs/predictor_criteria.yaml")
    mode = R.resolve_mode(cfg, force_hypothesis=True)
    t0 = time.time()
    res = R.rank_candidates(R.cand_for_ranking(cand, None), pred, cfg, campaign, mode=mode, allowed_stages=list(cfg["selection"]["allowed_run_stages"]), test_mode=False,
                            base_signature="snapshot", n_draws=0, geometry_criteria=crit, **kw)
    res.table.to_parquet(out / "ranking.parquet")
    res.strata.to_parquet(out / "strata.parquet")
    rep = dict(res.report)
    rep["_run"] = {"rank_module": R.__file__, "seconds": round(time.time() - t0, 1), "n_candidates": int(len(cand)), "n_prediction_rows": int(len(pred)),
                   "candidates_sha256": sha(snap / "candidates.parquet"), "predictions_sha256": sha(snap / "predictions.parquet"), "geometry_criteria_sha256": crit_sha,
                   "predictor_criteria": str(a.predictor_criteria or "")}
    (out / "report.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    print(f"ranked {len(cand)} candidates / {len(pred)} prediction rows with {R.__file__} in {time.time() - t0:.0f}s -> {out}")
    return 0


def _same(p, q) -> bool:
    """Equal values; two nulls (None, NaN, pd.NA, NaT) are equal (JSON strings, numbers and bools compare by value)."""
    try:
        np_, nq = pd.isna(p), pd.isna(q)
        if not hasattr(np_, "__len__") and not hasattr(nq, "__len__"):
            if bool(np_) and bool(nq):
                return True
            if bool(np_) != bool(nq):
                return False
    except (TypeError, ValueError):
        pass
    return bool(p == q)


def cmd_compare(a: argparse.Namespace) -> int:
    old_t, new_t = pd.read_parquet(Path(a.old) / "ranking.parquet"), pd.read_parquet(Path(a.new) / "ranking.parquet")
    old_s, new_s = pd.read_parquet(Path(a.old) / "strata.parquet"), pd.read_parquet(Path(a.new) / "strata.parquet")
    res: dict = {"n_candidates_old": len(old_t), "n_candidates_new": len(new_t)}
    # 1. candidate table: every column except the second-predictor ones must be identical
    keep = [c for c in old_t.columns if not c.startswith("rev_terminal_second_predictor")]
    assert list(old_t["cand_id"]) == list(new_t["cand_id"]), "candidate order differs"
    diffs = {}
    for c in keep:
        n = int(sum(1 for p, q in zip(old_t[c], new_t[c]) if not _same(p, q)))
        if n:
            diffs[c] = n
    res["table_columns_compared"] = len(keep)
    res["table_columns_with_differences"] = diffs
    res["table_extra_columns_new"] = sorted(set(new_t.columns) - set(old_t.columns))
    res["table_missing_columns_new"] = sorted(set(old_t.columns) - set(new_t.columns))
    # 2. strata: boltz2 rows identical on every shared column
    sk = [c for c in ("cand_id", "receptor_state", "receptor_construct", "terminal_scenario", "template_mode", "predictor")]
    ob = old_s[old_s["predictor"] == "boltz2"].sort_values(sk).reset_index(drop=True)
    nb = new_s[new_s["predictor"] == "boltz2"].sort_values(sk).reset_index(drop=True)
    shared = [c for c in ob.columns if c in nb.columns]
    sd = {}
    for c in shared:
        n = int(sum(1 for p, q in zip(ob[c], nb[c]) if not _same(p, q)))
        if n:
            sd[c] = n
    res["boltz2_strata_rows_old"], res["boltz2_strata_rows_new"] = len(ob), len(nb)
    res["boltz2_strata_columns_compared"] = len(shared)
    res["boltz2_strata_columns_with_differences"] = sd
    res["boltz2_strata_extra_columns_new"] = sorted(set(nb.columns) - set(ob.columns))
    # 3. report blocks except the added ones
    ro, rn = json.loads((Path(a.old) / "report.json").read_text()), json.loads((Path(a.new) / "report.json").read_text())
    for r in (ro, rn):
        r.pop("_run", None)
    tro, trn = ro.pop("terminal_robustness"), rn.pop("terminal_robustness")
    res["report_other_blocks_identical"] = (ro == rn)
    res["report_terminal_robustness_differing_keys"] = sorted(k for k in set(tro) | set(trn) if tro.get(k) != trn.get(k))
    res["report_second_predictor_counts_old"], res["report_second_predictor_counts_new"] = tro.get("second_predictors"), trn.get("second_predictors")
    res["terminal_counts_old"], res["terminal_counts_new"] = tro.get("counts"), trn.get("counts")
    # 4. class changes (all candidates) of the principal class and the second-predictor class
    mo = old_t.set_index("cand_id")
    mn = new_t.set_index("cand_id")
    ch = pd.crosstab(mo["rev_terminal_second_predictor"], mn["rev_terminal_second_predictor"])
    res["second_predictor_class_crosstab_old_rows_new_cols"] = json.loads(ch.to_json())
    res["principal_class_changed_n"] = int((mo["rev_terminal_robustness"] != mn["rev_terminal_robustness"]).sum())
    Path(a.out_json).write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    # 5. label table of the listed candidates
    if a.list:
        lst = pd.read_csv(a.list, sep="\t")
        rows = []
        for _, r in lst.iterrows():
            cid = r["cand_id"]
            if cid not in mo.index:
                rows.append({"cand_id": cid, "note": "not in the ranked snapshot"})
                continue
            so, sn = json.loads(mo.at[cid, "rev_terminal_second_predictor_json"]).get("af2_multimer_v3", {}), json.loads(mn.at[cid, "rev_terminal_second_predictor_json"]).get("af2_multimer_v3", {})
            def scen(d, s):
                x = (d.get("scenarios") or {}).get(s) or {}
                return f"{x.get('state', '-')}[{x.get('n_eval', '-')}/{x.get('n_ok', '-')},pass {x.get('n_pass', '-')}]"
            rows.append({"cand_id": cid, "snapshot_2026-10-14_second_predictor": r.get("rev_terminal_second_predictor"), "old_recomputed_second_predictor": mo.at[cid, "rev_terminal_second_predictor"],
                         "new_second_predictor": mn.at[cid, "rev_terminal_second_predictor"], "principal_class_old": mo.at[cid, "rev_terminal_robustness"],
                         "principal_class_new": mn.at[cid, "rev_terminal_robustness"], "af2_mature_old": scen(so, "mature"), "af2_mature_new": scen(sn, "mature"),
                         "af2_met_extended_old": scen(so, "met_extended"), "af2_met_extended_new": scen(sn, "met_extended"),
                         "new_reasons": ";".join(sn.get("reasons", [])) if sn else "", "af2_tag_scenarios_new": ";".join(f"{s}:{scen(sn, s)}" for s in (sn.get("scenarios") or {}) if s.startswith("tag_"))})
        pd.DataFrame(rows).to_csv(a.out_tsv, sep="\t", index=False)
    print(json.dumps({k: res[k] for k in ("table_columns_with_differences", "boltz2_strata_columns_with_differences", "report_other_blocks_identical", "principal_class_changed_n")}, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--snapshot", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--predictor-criteria", default=None)
    r.add_argument("--subset", default=None)
    c = sub.add_parser("compare")
    c.add_argument("--old", required=True)
    c.add_argument("--new", required=True)
    c.add_argument("--list", default=None)
    c.add_argument("--out-json", required=True)
    c.add_argument("--out-tsv", required=True)
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    raise SystemExit(main())

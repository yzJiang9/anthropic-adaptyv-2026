#!/usr/bin/env python
"""Regression proof of the evidence-depth change on REAL data, in a hard-linked sandbox (nothing under the live ledger/ or submission/ is written).

  evidence_depth_regression.py snapshot --sandbox DIR                      consistent hard-linked snapshot of the live ledger + config copies
  evidence_depth_regression.py run --sandbox DIR --out DIR [--ranking-yaml FILE] [--n-draws N]
                                                                           rank (mechanism_hypothesis, no merge, nothing written to the sandbox ledger) with the CODE THAT THE
                                                                           CURRENT PYTHONPATH PROVIDES and store table, strata, rejections and report
  evidence_depth_regression.py compare --a DIR --b DIR                     column by column, key by key: which legacy outputs differ

Typical use: `run` with the installed (old) code and the original ranking.yaml, `run` with the new code and the gate `any`, `run` with the new code and the gate `complete`; then
`compare` old vs new(any) (must be identical apart from the added columns/keys) and old vs new(complete) (differences only where the gate acts).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def canon(v):
    if v is None or v is pd.NA or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def same(x, y):
    if isinstance(x, float) and isinstance(y, float):
        return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)
    return x == y


def cmd_snapshot(a):
    import evidence_depth_dryrun as D

    snap = D.make_sandbox(Path(a.sandbox).resolve(), Path(a.ranking_yaml or D.PROJECT / "configs" / "ranking.yaml"))
    print(json.dumps(snap))
    return 0


def cmd_run(a):
    from glp1r_design import rank as R
    from glp1r_design.schemas import Layout

    sb, out = Path(a.sandbox).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.ranking_yaml:
        shutil.copy2(a.ranking_yaml, sb / "configs" / "ranking.yaml")
    res = R.run_ranking(Layout(sb), force_hypothesis=True, merge_first=False, merge_after=False, n_draws=a.n_draws, write=False)
    res.table.to_parquet(out / "ranking.parquet")
    res.strata.to_parquet(out / "strata.parquet")
    res.rejections.to_csv(out / "rank_rejections.tsv", sep="\t", index=False)
    (out / "report.json").write_text(json.dumps(res.report, indent=1, sort_keys=True, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (out / "meta.json").write_text(json.dumps({"rank_module": R.__file__, "ranking_yaml": str(sb / "configs" / "ranking.yaml"), "n_candidates": int(len(res.table))}))
    print(f"ranked {len(res.table)} candidates with {R.__file__}")
    return 0


def cmd_compare(a):
    A, B = Path(a.a), Path(a.b)
    out: dict = {"a": json.loads((A / "meta.json").read_text()), "b": json.loads((B / "meta.json").read_text())}
    ta, tb = pd.read_parquet(A / "ranking.parquet").set_index("cand_id"), pd.read_parquet(B / "ranking.parquet").set_index("cand_id")
    out["same_candidates"] = bool(set(ta.index) == set(tb.index))
    ids = sorted(set(ta.index) & set(tb.index))
    only_a = [c for c in ta.columns if c not in tb.columns]
    only_b = [c for c in tb.columns if c not in ta.columns]
    out["columns_only_in_a"], out["columns_only_in_b"] = only_a, only_b
    diff = {}
    for c in ta.columns:
        if c not in tb.columns or c == "rank_ledger_base_signature":
            continue
        va, vb = [canon(v) for v in ta.loc[ids, c].tolist()], [canon(v) for v in tb.loc[ids, c].tolist()]
        bad = [i for i, x, y in zip(ids, va, vb) if not same(x, y)]
        if bad:
            diff[c] = {"n_candidates_differ": len(bad), "example": {"cand_id": bad[0], "a": str(ta.at[bad[0], c])[:120], "b": str(tb.at[bad[0], c])[:120]}}
    out["n_columns_a"], out["n_columns_b"], out["n_common_columns_compared"] = len(ta.columns), len(tb.columns), sum(1 for c in ta.columns if c in tb.columns)
    out["differing_columns"] = diff
    sa, sb_ = pd.read_parquet(A / "strata.parquet"), pd.read_parquet(B / "strata.parquet")
    out["strata_shapes"] = [list(sa.shape), list(sb_.shape)]
    common_cols = [c for c in sa.columns if c in sb_.columns]
    key = ["cand_id", "receptor_state", "receptor_construct", "terminal_scenario", "template_mode", "predictor"]
    ma, mb = sa[common_cols].sort_values(key).reset_index(drop=True), sb_[common_cols].sort_values(key).reset_index(drop=True)
    out["strata_common_columns_identical"] = bool(len(ma) == len(mb) and all(
        all(same(canon(x), canon(y)) for x, y in zip(ma[c].tolist(), mb[c].tolist())) for c in common_cols))
    ra, rb = json.loads((A / "report.json").read_text()), json.loads((B / "report.json").read_text())
    rep_diff = {}
    for k in sorted(set(ra) | set(rb)):
        if k not in ra or k not in rb:
            rep_diff[k] = "only in " + ("a" if k in ra else "b")
        elif json.dumps(ra[k], sort_keys=True) != json.dumps(rb[k], sort_keys=True):
            if isinstance(ra[k], dict) and isinstance(rb[k], dict):
                rep_diff[k] = {kk: "differs" if (kk in ra[k] and kk in rb[k]) else "only in " + ("a" if kk in ra[k] else "b")
                               for kk in sorted(set(ra[k]) | set(rb[k])) if json.dumps(ra[k].get(kk), sort_keys=True) != json.dumps(rb[k].get(kk), sort_keys=True)}
            else:
                rep_diff[k] = "differs"
    out["report_differences"] = rep_diff
    out["rejections_identical"] = (A / "rank_rejections.tsv").read_text() == (B / "rank_rejections.tsv").read_text()
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("snapshot")
    p.add_argument("--sandbox", required=True)
    p.add_argument("--ranking-yaml", default=None)
    p.set_defaults(f=cmd_snapshot)
    p = sub.add_parser("run")
    p.add_argument("--sandbox", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ranking-yaml", default=None)
    p.add_argument("--n-draws", type=int, default=20)
    p.set_defaults(f=cmd_run)
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.set_defaults(f=cmd_compare)
    a = ap.parse_args()
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())

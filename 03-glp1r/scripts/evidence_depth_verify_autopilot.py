#!/usr/bin/env python
"""Autopilot interface check of the evidence-depth change (verifier 2, 2026-10-15). Run with GLP1R_ROOT=<sandbox root under tmp/> and a PATH whose first entry is a shim `sbatch`
that records and REFUSES every submission (the autopilot's merge + rank step, exactly as `step_cluster_rank` calls it, on a private copy of the project).

What it does inside the sandbox root (the live ledger, ranking, submission/ and configs are never written):
  1. `autopilot._merge_ledger()` (ledger.merge_all(include_ranking=False)): the merge step of the cycle, from the symlinked read-only `runs/`,
  2. `autopilot._rank_to(<sandbox>/ledger/rank_autopilot)`: the rank step of the cycle with the INSTALLED rank code (gate complete),
  3. loads the new table and compares the autopilot's views with the live (old-code) autopilot table: rank_priority tier 0, finalist_eligible, shortlist_ids,
  4. one `autopilot.cycle(dry_run=True)` in the sandbox (every step ok? sbatch calls?).
Usage: GLP1R_ROOT=<sandbox> PATH=<shim>:$PATH PYTHONNOUSERSITE=1 python scripts/evidence_depth_verify_autopilot.py --old-table <live ranking.parquet> --out <json>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-table", required=True, help="the live autopilot ranking table (old code, read only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--skip-cycle", action="store_true")
    a = ap.parse_args()
    from glp1r_design import autopilot as AP, paths

    root = Path(paths.ROOT)
    assert root != PROJECT and PROJECT / "tmp" in root.parents, f"GLP1R_ROOT must be a sandbox under tmp/, got {root}"
    res: dict = {"sandbox": str(root), "shim_path_first": os.environ.get("PATH", "").split(":")[0]}
    cfg = AP.load_config()
    out_dir = AP._p(cfg["rank"]["out_dir"])
    assert PROJECT not in out_dir.parents or PROJECT / "tmp" in out_dir.parents, out_dir
    def save() -> None:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))

    if not a.skip_merge:
        t0 = time.time()
        try:
            m = AP._merge_ledger()
            res["merge"] = {"seconds": round(time.time() - t0, 1), "counts": {k: v for k, v in (getattr(m, "counts", None) or {}).items() if k in ("n_candidates", "n_predictions", "n_lineages")}}
        except BaseException as e:  # noqa: BLE001
            res["merge"] = {"ERROR": f"{type(e).__name__}: {e}"[:500]}
        print("MERGE", res["merge"], flush=True)
        save()
    t0 = time.time()
    try:
        rank_counts = AP._rank_to(out_dir)
        res["rank"] = {"seconds": round(time.time() - t0, 1), "counts": rank_counts}
    except BaseException as e:  # noqa: BLE001
        res["rank"] = {"ERROR": f"{type(e).__name__}: {e}"[:500]}
        save()
        print("RANK", res["rank"], flush=True)
        return 1
    print("RANK", res["rank"], flush=True)
    save()
    new = AP.load_rank_table()
    old = pd.read_parquet(a.old_table)
    cols5 = ("rank_selected", "rank_reserve", "rank_selected_provisional", "rank_selected_exploratory", "rank_reserve_exploratory")
    res["columns"] = {"new_has_depth_columns": all(c in new.columns for c in ("rank_evidence_depth", "rank_depth_gaps", "rank_pool_label", *cols5[3:])),
                      "old_has_depth_columns": "rank_evidence_depth" in old.columns, "n_new": int(len(new)), "n_old": int(len(old))}

    def tier0(tbl: pd.DataFrame, cols) -> set[str]:
        return {r["cand_id"] for _, r in tbl.iterrows() if any(AP._truthy(r.get(c)) for c in cols)}

    old_prio, new_prio = AP.rank_priority(old), AP.rank_priority(new)
    t_old = {c for c, (t, _p) in old_prio.items() if t == 0}
    t_new = {c for c, (t, _p) in new_prio.items() if t == 0}
    t_new_patched = tier0(new, cols5)
    depth = dict(zip(new["cand_id"], new["rank_evidence_depth"])) if "rank_evidence_depth" in new.columns else {}
    inc = lambda s: sorted(c for c in s if depth.get(c) not in (None, "complete"))   # noqa: E731
    res["tier0"] = {"old_table_old_code": len(t_old), "new_table_installed_autopilot": len(t_new), "new_table_with_patch": len(t_new_patched),
                    "new_table_installed_incomplete_members": len(inc(t_new)), "new_table_patched_incomplete_members": len(inc(t_new_patched)),
                    "old_tier0_lost_without_patch": len(t_old - t_new), "old_tier0_lost_with_patch": len(t_old - t_new_patched),
                    "installed_autopilot_has_patch": "rank_selected_exploratory" in (Path(AP.__file__).read_text())}
    fe_old, fe_new = set(AP.finalist_eligible(old, cfg)), set(AP.finalist_eligible(new, cfg))
    res["finalist_eligible"] = {"old": len(fe_old), "new": len(fe_new), "equal": fe_old == fe_new}
    st = AP.load_state(cfg)
    try:
        sl_new = AP.shortlist_ids(cfg, st)
        res["shortlist_ids_new_table"] = len(sl_new)
    except Exception as e:  # noqa: BLE001
        res["shortlist_ids_new_table"] = f"ERROR {type(e).__name__}: {e}"
    print("TIER0", res["tier0"], flush=True)
    save()
    if not a.skip_cycle:
        t0 = time.time()
        try:
            rep = AP.cycle(dry_run=True)
        except BaseException as e:  # noqa: BLE001
            res["dry_cycle"] = {"ERROR": f"{type(e).__name__}: {e}"[:500]}
            save()
            return 1
        steps = {k: v.get("status") for k, v in rep.get("steps", {}).items()}
        res["dry_cycle"] = {"seconds": round(time.time() - t0, 1), "aborted": rep.get("aborted"), "locked": rep.get("locked"), "steps": steps, "anomalies": rep.get("anomalies"),
                            "sbatch_calls": rep.get("sbatch_calls"), "cluster_rank": rep.get("steps", {}).get("cluster_rank")}
        print("CYCLE", json.dumps(res["dry_cycle"], default=str)[:1500], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

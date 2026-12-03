#!/usr/bin/env python
"""x1fuse: predeclared sample of accepted sequences per arm for the Boltz-2 receptor-template-only triage (CPU, read-only on the campaign).

    python scripts/x1fuse_triage_sample.py --recipes 'smoke_x1fuse_*' --per-arm 48 --out tmp/x1fuse/triage_sample

Rule (fixed before any triage result exists; no quality information is used):
  * universe = every sequence row of every finished task of the arm (candidates.tsv: only early-filter survivors have rows);
  * one sequence per backbone (lineage): the inverse-folding alternative with the smallest gen_if_alternative;
  * backbones of one parent tip are ordered by sha256(lineage_id); tips are ordered by sha256(root lineage id);
  * round-robin over tips (first backbone of every tip, then the second of every tip, ...) until --per-arm sequences are chosen, so that the sample spreads over as many independent
    parent tips as the arm has.
Writes <out>/candidates.tsv (rows of the original task candidates.tsv files, all columns, ready for `glp1r predict plan --candidates`) and <out>/sample_index.tsv.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R")).resolve()


def hkey(x: str) -> str:
    return hashlib.sha256(x.encode()).hexdigest()


def task_dirs(patterns: list[str]):
    for run in sorted((ROOT / "runs").glob("*")):
        cfg = run / "run_config.yaml"
        if not cfg.exists() or not (run / "tasks").is_dir():
            continue
        rid = (yaml.safe_load(cfg.read_text()).get("recipe") or {}).get("recipe_id") or ""
        if any(fnmatch.fnmatch(rid, p) for p in patterns):
            for td in sorted((run / "tasks").iterdir()):
                if (td / "DONE.json").exists() and (td / "candidates.tsv").exists():
                    yield rid, td


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipes", nargs="+", required=True)
    ap.add_argument("--per-arm", type=int, default=48)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-ids", default=None, help="TSV with a cand_id column of sequences already triaged (not drawn again)")
    ns = ap.parse_args(argv)
    frames = []
    for rid, td in task_dirs(ns.recipes):
        d = pd.read_csv(td / "candidates.tsv", sep="\t", keep_default_na=False, dtype=str)
        d["_arm"] = rid
        d["_task"] = td.name
        frames.append(d)
    if not frames:
        raise SystemExit("no finished task with candidates")
    allc = pd.concat(frames, ignore_index=True)
    skip = set(pd.read_csv(ns.exclude_ids, sep="\t")["cand_id"]) if ns.exclude_ids else set()
    allc = allc[~allc["cand_id"].isin(skip)]
    allc["_alt"] = pd.to_numeric(allc["gen_if_alternative"], errors="coerce").fillna(0)
    chosen = []
    for arm, g in allc.groupby("_arm"):
        bb = g.sort_values(["_alt", "cand_id"]).drop_duplicates("lineage_id")          # one sequence per backbone
        bb = bb.assign(_root=bb["gen_root_lineage_id"].replace("", pd.NA).fillna(bb["lineage_id"]), _hb=bb["lineage_id"].map(hkey))
        bb["_rank_in_tip"] = bb.sort_values("_hb").groupby("_root").cumcount()
        bb["_hroot"] = bb["_root"].map(hkey)
        bb = bb.sort_values(["_rank_in_tip", "_hroot", "_hb"]).head(ns.per_arm)
        bb["_order"] = range(len(bb))
        chosen.append(bb)
    sel = pd.concat(chosen, ignore_index=True)
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = [c for c in frames[0].columns if not c.startswith("_")]
    sel[cols].drop_duplicates("cand_id").to_csv(out / "candidates.tsv", sep="\t", index=False)
    sel[["_arm", "_task", "cand_id", "lineage_id", "gen_root_lineage_id", "gen_if_alternative", "_order"]].rename(columns={"_arm": "arm", "_task": "task_id", "_order": "order_in_arm"}).to_csv(
        out / "sample_index.tsv", sep="\t", index=False)
    print(sel.groupby("_arm").agg(n=("cand_id", "size"), tips=("_root", "nunique")).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

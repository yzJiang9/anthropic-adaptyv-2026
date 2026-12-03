#!/usr/bin/env python
"""x1fuse tools (CPU, read-only on the campaign): predeclared tip selection from a production stage-1 run and frozen "selection views" for stage-2-type recipes.

    python scripts/x1fuse_tools.py select --parent-run 20261013_prod_020 --out reports/genexp_x1fuse_data/tip_selection_prod020.json
    python scripts/x1fuse_tools.py view --selection reports/genexp_x1fuse_data/tip_selection_prod020.json --first 0 --n 12 --view-id x1fuse_tipsA

Selection rule (fixed before any x1fuse generation, documented in reports/genexp_x1fuse.md):
  candidates = accepted tips (generate.accepted_tips) of the parent run whose early-filter geom_tip_containment >= --min-containment (default 0.95, the inventory's post hoc
  predictor of extendable tips); tips already selected by the autopilot (runs/_autopilot_views/*/selection.json of the same parent run) are excluded (disjoint roots);
  tips are clustered with the autopilot's own tip definition (pose RMSD <= 4 A AND sequence identity >= 0.7, sha256(lineage_id) leader order, configs/autopilot.yaml);
  K=1 representative per tip cluster (the first qualified member in sha256 order); the representatives are ordered by sha256(lineage_id).
View: runs/_x1fuse_views/<view_id>/ mirrors the autopilot's frozen selection views (verbatim task.json / DONE.json copies, early_filter.tsv reduced to the selected lineages,
symlinks to the campaign-generated backbones, selection.json). A stage-2-type recipe points params.stage2.parent_run at `_x1fuse_views/<view_id>`; slot k extends the k-th tip
in lineage-id order (generate.accepted_tips). Views are immutable: an existing view with a different selection is an error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R")).resolve()
sys.path.insert(0, str(ROOT / "src"))


def hkey(x: str) -> str:
    return hashlib.sha256(x.encode()).hexdigest()


def select(parent_run: str, min_containment: float, out: Path, feature_caches: list[Path]) -> dict:
    from glp1r_design import autopilot as AP, generate as G
    from glp1r_design.common import load_yaml

    cfg = load_yaml(ROOT / "configs" / "autopilot.yaml")
    tc = cfg["stage2"]["tip_cluster"]
    tips = G.accepted_tips(parent_run)
    cache: dict = {}
    for f in feature_caches + [ROOT / cfg["stage2"]["feature_cache"]]:
        if f.exists():
            cache.update(json.loads(f.read_text()))
    for t in tips:
        if t["lineage_id"] not in cache:
            cache[t["lineage_id"]] = AP._tip_features(t, t["task_json"]["receptor"]["model_id"])
    feats = {t["lineage_id"]: cache[t["lineage_id"]] for t in tips}
    cont: dict[str, float] = {}
    by_task: dict[str, list] = {}
    for t in tips:
        by_task.setdefault(t["task_id"], []).append(t)
    for tid, ts in by_task.items():
        rows = {r["lineage_id"]: r for r in G.read_tsv(ROOT / "runs" / parent_run / "tasks" / tid / G.EARLY_TSV)}
        for t in ts:
            cont[t["lineage_id"]] = float(rows[t["lineage_id"]].get("geom_early_val_geom_tip_containment") or "nan")
    excl: set[str] = set()
    for v in ROOT.glob("runs/_autopilot_views/*/selection.json"):
        sel = json.loads(v.read_text())
        if sel.get("parent_run") == parent_run:
            excl |= set(sel["lineage_ids"])
    qual_ids = {t["lineage_id"] for t in tips if cont[t["lineage_id"]] >= min_containment} - excl
    groups = AP.cluster_tips(feats, tc)
    reps = [next(m for m in groups[ci] if m in qual_ids) for ci in sorted(groups) if any(m in qual_ids for m in groups[ci])]
    reps.sort(key=hkey)
    rows = []
    for k in reps:
        ci = next(ci for ci, m in groups.items() if k in m)
        rows.append({"lineage_id": k, "task_id": k.split("/")[1], "tip_seq": feats[k]["seq"], "tip_len": len(feats[k]["seq"]), "containment": cont[k], "cluster": ci,
                     "cluster_size": len(groups[ci])})
    res = {"rule": __doc__, "parent_run": parent_run, "min_containment": min_containment, "n_accepted": len(tips), "n_qualified": sum(1 for v in cont.values() if v >= min_containment),
           "n_excluded_autopilot_views": len(excl), "n_tip_clusters": len(groups), "n_representatives": len(rows), "representatives_in_hash_order": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return {k: v for k, v in res.items() if k not in ("rule", "representatives_in_hash_order")}


def make_view(parent_run: str, lineage_ids: list[str], view_id: str, meta: dict) -> Path:
    from glp1r_design import generate as G
    from glp1r_design.common import atomic_write_json, read_json, sha256_file, utc_now_iso

    base = ROOT / "runs" / "_x1fuse_views" / view_id
    tips = [t for t in G.accepted_tips(parent_run) if t["lineage_id"] in set(lineage_ids)]
    if sorted(t["lineage_id"] for t in tips) != sorted(lineage_ids):
        missing = sorted(set(lineage_ids) - {t["lineage_id"] for t in tips})
        raise SystemExit(f"tips not accepted tips of {parent_run}: {missing[:5]}")
    if base.exists():
        same = sorted(read_json(base / "selection.json")["lineage_ids"]) == sorted(lineage_ids)
        if same:
            return base
        raise SystemExit(f"view {view_id} exists with a different selection (views are immutable)")
    tmp = base.with_name(base.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    by_task: dict[str, list] = {}
    for t in tips:
        by_task.setdefault(t["task_id"], []).append(t)
    for tid, ts in sorted(by_task.items()):
        src = ROOT / "runs" / parent_run / "tasks" / tid
        dst = tmp / "tasks" / tid
        dst.mkdir(parents=True)
        shutil.copy2(src / G.TASK_JSON, dst / G.TASK_JSON)
        keep = {t["lineage_id"] for t in ts}
        rows = [r for r in G.read_tsv(src / G.EARLY_TSV) if r["lineage_id"] in keep]
        G.write_tsv(dst / G.EARLY_TSV, list(rows[0].keys()), rows)
        done = read_json(src / "DONE.json")
        done["x1fuse_view_of"] = str(src)
        atomic_write_json(dst / "DONE.json", done)
        for sub in (G.BG_OUT, G.REJECT_DIR):
            if (src / sub).exists():
                (dst / sub).symlink_to((src / sub).resolve())
        for extra in (G.REJECT_ARCHIVE, G.REJECT_INDEX):
            if (src / extra).exists():
                if extra.endswith(".tsv"):
                    shutil.copy2(src / extra, dst / extra)
                else:
                    (dst / extra).symlink_to((src / extra).resolve())
    sel = {"schema": "glp1r.x1fuse.view/v1", "view_id": view_id, "parent_run": parent_run, "created_utc": utc_now_iso(), "lineage_ids": sorted(lineage_ids),
           "backbone_sha256": {t["lineage_id"]: sha256_file(t["cif"]) for t in tips}, **meta,
           "note": "frozen selection view of campaign-generated stage-1 tips (same layout as runs/_autopilot_views); backbones are symlinks to the originals; never edit"}
    atomic_write_json(tmp / "selection.json", sel)
    os.replace(tmp, base)
    return base


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("select")
    a.add_argument("--parent-run", required=True)
    a.add_argument("--min-containment", type=float, default=0.95)
    a.add_argument("--out", required=True)
    a.add_argument("--feature-cache", action="append", default=[str(ROOT / "reports/genexp_inventory_data/tip_features_cache.json")])
    b = sub.add_parser("view")
    b.add_argument("--selection", required=True)
    b.add_argument("--first", type=int, default=0)
    b.add_argument("--n", type=int, required=True)
    b.add_argument("--view-id", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "select":
        print(json.dumps(select(ns.parent_run, ns.min_containment, Path(ns.out), [Path(p) for p in ns.feature_cache]), indent=1))
        return 0
    sel = json.loads(Path(ns.selection).read_text())
    reps = sel["representatives_in_hash_order"][ns.first:ns.first + ns.n]
    if len(reps) != ns.n:
        raise SystemExit(f"only {len(reps)} representatives available at offset {ns.first}")
    p = make_view(sel["parent_run"], [r["lineage_id"] for r in reps], ns.view_id,
                  {"selection_file": str(Path(ns.selection).resolve().relative_to(ROOT)), "selection_offset": ns.first, "n_tips": ns.n, "min_containment": sel["min_containment"],
                   "order": "sha256(lineage_id)", "created_by": "x1fuse"})
    print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

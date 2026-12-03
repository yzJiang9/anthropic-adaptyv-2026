#!/usr/bin/env python
"""x1fuse structural diversity of accepted backbones per arm (CPU; run with sbatch -p day for more than ~100 backbones; writes only below --out).

    python scripts/x1fuse_diversity.py --candidates reports/genexp_x1fuse_data/arm_candidates.tsv --out reports/genexp_x1fuse_data/diversity

For the ONE-sequence-per-backbone set of every arm (arm = gen_recipe_id) it reports, with the pipeline definitions of glp1r_design.cluster (configs/cluster.yaml: backbone = CA RMSD <= 3.0 A after
superposition, register +-8, overlap >= 0.8; pose = receptor-frame CA RMSD <= 4.0 A without superposition, overlap >= 0.8):
  * clusters inside the arm (leader clustering, deterministic order) and their effective number (inverse Simpson);
  * the share of backbones that fall outside EVERY representative of the native campaign pool (reports/genexp_inventory_data/clusters_design.tsv: the clustering of the 2,000 accepted
    design backbones of the pool inventory), i.e. would open a new pose / backbone cluster. CAVEAT: the overlap rule compares chain lengths, so a 66-75 aa chain can be 'new' only because
    the pool has no chain that long (the pool's accepted chains are <= 64 aa): the length-matched share (pool representatives with >= 0.8 x the chain length) is reported as well.
Nothing here is evidence of binding or activation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")
sys.path.insert(0, str(ROOT / "src"))
from glp1r_design import cluster as C  # noqa: E402


def eff(sizes) -> float:
    s = np.asarray(sizes, float)
    return float(1.0 / np.sum((s / s.sum()) ** 2)) if s.sum() else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool-clusters", default=str(ROOT / "reports/genexp_inventory_data/clusters_design.tsv"))
    ns = ap.parse_args(argv)
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    cand = pd.read_csv(ns.candidates, sep="\t", keep_default_na=False, dtype=str)
    bb = cand.sort_values(["gen_recipe_id", "gen_if_alternative", "cand_id"]).drop_duplicates("lineage_id")
    cfg = C.load_cluster_config()
    bb_thr, po_thr = cfg["backbone"]["max_rmsd_A"], cfg["pose"]["max_rmsd_A"]
    pf = lambda p, rec="auto", des="rest": C.pose_features(str(p), "6X18_active", rec, des, numbering="auto", backbone_only=True)  # noqa: E731
    cl = pd.read_csv(ns.pool_clusters, sep="\t")
    d = pd.read_parquet(ROOT / "ledger/designs.parquet", columns=["cand_id", "structure_path", "structure_chain"])
    m = cl.merge(d, on="cand_id")
    ref_bb = {r: pf(ROOT / m.loc[m.cand_id == r, "structure_path"].iloc[0]) for r in sorted(set(m.clu_backbone_rep.dropna()))}
    ref_po = {r: pf(ROOT / m.loc[m.cand_id == r, "structure_path"].iloc[0]) for r in sorted(set(m.clu_pose_rep.dropna()))}
    ref_bb = {k: v for k, v in ref_bb.items() if v.ok}
    ref_po = {k: v for k, v in ref_po.items() if v.ok}
    print(f"pool reps: {len(ref_bb)} backbone, {len(ref_po)} pose", flush=True)
    feats, rows = {}, []
    for r in bb.itertuples(index=False):
        des = r.structure_chain or "A"
        p = pf(ROOT / r.structure_path, "B" if des == "A" else "A", des)
        if not p.ok:
            rows.append({"arm": r.gen_recipe_id, "lineage_id": r.lineage_id, "ok": 0, "reason": p.reason})
            continue
        feats[r.lineage_id] = p
        n = p.n_res
        dpo = [C.pose_distance(p.ca, q.ca, min_overlap=cfg["pose"]["min_overlap"]) for q in ref_po.values()]
        dbb = [C.backbone_distance(p.ca, q.ca, min_overlap=cfg["backbone"]["min_overlap"], max_shift=cfg["backbone"]["max_shift"]) for q in ref_bb.values()]
        lm_po = [x for x, q in zip(dpo, ref_po.values()) if q.n_res >= 0.8 * n]
        lm_bb = [x for x, q in zip(dbb, ref_bb.values()) if q.n_res >= 0.8 * n]
        rows.append({"arm": r.gen_recipe_id, "lineage_id": r.lineage_id, "root": r.gen_root_lineage_id, "ok": 1, "n_res": n,
                     "min_pose_rmsd_to_pool_reps_A": min(dpo), "min_backbone_rmsd_to_pool_reps_A": min(dbb),
                     "new_pose_cluster": int(min(dpo) > po_thr), "new_backbone_cluster": int(min(dbb) > bb_thr),
                     "n_length_matched_pool_reps_pose": len(lm_po), "n_length_matched_pool_reps_backbone": len(lm_bb),
                     "new_pose_cluster_length_matched": (int(min(lm_po) > po_thr) if lm_po else None), "new_backbone_cluster_length_matched": (int(min(lm_bb) > bb_thr) if lm_bb else None)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "arm_backbone_vs_pool.tsv", sep="\t", index=False)
    summ = {}
    for arm, x in df[df.ok == 1].groupby("arm"):
        keys = list(x.lineage_id)
        pc = C.leader_cluster(keys, lambda a, b: C.pose_distance(feats[a].ca, feats[b].ca, min_overlap=cfg["pose"]["min_overlap"]), po_thr, order=keys)
        bc = C.leader_cluster(keys, lambda a, b: C.backbone_distance(feats[a].ca, feats[b].ca, min_overlap=cfg["backbone"]["min_overlap"], max_shift=cfg["backbone"]["max_shift"]),
                              bb_thr, order=keys)
        psz = pd.Series(list(pc["cluster_of"].values())).value_counts()
        bsz = pd.Series(list(bc["cluster_of"].values())).value_counts()
        lm = x.dropna(subset=["new_backbone_cluster_length_matched"])
        summ[arm] = {"n_backbones": len(x), "n_roots": int(x.root.nunique()),
                     "pose_clusters_within_arm": int(len(psz)), "pose_effective_number": eff(psz.values),
                     "backbone_clusters_within_arm": int(len(bsz)), "backbone_effective_number": eff(bsz.values),
                     "pose_clusters_per_backbone": len(psz) / len(x), "backbone_clusters_per_backbone": len(bsz) / len(x),
                     "new_pose_cluster_frac_vs_pool": float(x.new_pose_cluster.mean()), "new_backbone_cluster_frac_vs_pool": float(x.new_backbone_cluster.mean()),
                     "n_with_length_matched_pool_reps": int(len(lm)),
                     "new_pose_cluster_frac_length_matched": (float(lm.new_pose_cluster_length_matched.astype(float).mean()) if len(lm) else None),
                     "new_backbone_cluster_frac_length_matched": (float(lm.new_backbone_cluster_length_matched.astype(float).mean()) if len(lm) else None),
                     "median_min_backbone_rmsd_to_pool_A": float(x.min_backbone_rmsd_to_pool_reps_A.replace([np.inf], np.nan).median())}
    (out / "arm_diversity_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

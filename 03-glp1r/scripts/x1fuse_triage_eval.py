#!/usr/bin/env python
"""x1fuse: evaluation of the Boltz-2 receptor-template-only TRIAGE predictions of the sampled x1fuse sequences (CPU, read-only on the campaign; writes only below --out).

    python scripts/x1fuse_triage_eval.py --task-glob 'pred_b2_x1fuseTri*' --sample-index tmp/x1fuse/triage/batch*/sample_index.tsv --out reports/genexp_x1fuse_data/triage

The promotion rule and the geometry criteria are the campaign's own PREDECLARED ones (configs/autopilot.yaml `promotion`, mirrored from configs/geometry.yaml `criteria`); they are applied
unchanged through glp1r_design.autopilot.triage_decision / row_criteria and are NOT tuned here. The principal stratum is boltz2 / 6X18_active / mature / receptor_template_only.
Boltz-2 with a forced receptor template placed every earlier early-pass sequence as `dual` (reports/autopilot_protocol.md): the contact-class criterion is weakly discriminating, so every
criterion is reported separately. Unit of independence = the parent tip (root lineage); Wilson intervals over sequences are optimistic (shown for comparability only), the headline
intervals are tip-cluster bootstrap intervals. Nothing here is evidence of binding or activation.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R")).resolve()
sys.path.insert(0, str(ROOT / "src"))


def wilson(k: int, n: int, z: float = 1.959964):
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def boot(per_root: np.ndarray, n_boot: int = 4000, seed: int = 1):
    if len(per_root) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_root), size=(n_boot, len(per_root)))
    k, n = per_root[:, 0][idx].sum(1), per_root[:, 1][idx].sum(1)
    f = k / np.maximum(n, 1)
    return (float(np.quantile(f, 0.025)), float(np.quantile(f, 0.975)))


def read_tsv(p: Path) -> list[dict]:
    return pd.read_csv(p, sep="\t", keep_default_na=False, dtype=str).to_dict("records")


def load_rows(task_glob: str) -> list[dict]:
    rows = []
    for pf in sorted(glob.glob(str(ROOT / "runs" / "*" / "tasks" / task_glob / "predictions.tsv"))):
        td = Path(pf).parent
        gf = td.parent.parent / "metrics" / f"geom_{td.name}" / "geom_structures.tsv"
        geo = {g["prediction_id"]: g for g in read_tsv(gf)} if gf.exists() else {}
        for r in read_tsv(Path(pf)):
            g = geo.get(r.get("prediction_id"), {})
            row = dict(r)
            for k, v in g.items():
                if k.startswith("geom_"):
                    row.setdefault(k, v)
            row["_task"] = td.name
            row["_geom_measured"] = bool(g)
            rows.append(row)
    return rows


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task-glob", default="pred_b2_x1fuseTri*")
    ap.add_argument("--sample-index", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    from glp1r_design import autopilot as AP
    from glp1r_design.common import load_yaml

    cfg = load_yaml(ROOT / "configs" / "autopilot.yaml")
    bad = AP.mirror_check(cfg)
    if bad:
        raise SystemExit("autopilot promotion thresholds differ from configs/geometry.yaml: " + "; ".join(bad))
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.concat([pd.read_csv(p, sep="\t", dtype=str) for p in sum([glob.glob(x) for x in ns.sample_index], [])], ignore_index=True).drop_duplicates("cand_id")
    rows = load_rows(ns.task_glob)
    seeds = {str(s) for s in AP.profile_seeds("triage")}
    prin = {}
    for r in rows:
        if AP.in_principal(r, cfg["predict"]["principal_stratum"]) and str(r.get("seed")) in seeds:
            prin.setdefault(r["cand_id"], []).append(r)
    seqs = {r["cand_id"]: r.get("sequence") for rs in prin.values() for r in rs}
    recs = []
    for cid, g in idx.groupby("cand_id"):
        rr = prin.get(cid, [])
        d = AP.triage_decision(rr, seqs.get(cid), cfg) if rr else {"promote": False, "n_ok_rows": 0, "reasons": {}, "align_rmsd_median_A": None}
        r0 = next((r for r in rr if r.get("status") == "ok"), (rr[0] if rr else {}))
        arm = g["arm"].iloc[0]
        root = g["gen_root_lineage_id"].iloc[0] or g["lineage_id"].iloc[0]
        rec = {"cand_id": cid, "arm": arm, "root": root, "lineage_id": g["lineage_id"].iloc[0], "n_pred_rows": len(rr), "n_ok_rows": d["n_ok_rows"], "promote_all_criteria": d["promote"],
               "align_rmsd_median_A": d.get("align_rmsd_median_A")}
        for k, v in (d.get("reasons") or {}).items():
            rec[f"crit_{k}"] = v
        for k in ("pred_iptm", "pred_ptm", "pred_ipsae", "pred_designed_plddt_mean", "pred_rmsd_design_vs_refold_A", "pred_rmsd_tip_design_vs_refold_A", "geom_contact_class",
                  "geom_tip_contact_fraction", "geom_tip_containment", "geom_n_severe_overlaps", "geom_mem_atoms_exterior_n", "geom_reverse_orientation", "structure_path", "designed_chain_id"):
            rec[k] = r0.get(k, "")
        recs.append(rec)
    df = pd.DataFrame(recs)
    df.to_csv(out / "triage_rows.tsv", sep="\t", index=False)
    crits = [c for c in df.columns if c.startswith("crit_")]
    summ = []
    for arm, g in df.groupby("arm"):
        evald = g[g["n_ok_rows"] > 0]
        row = {"arm": arm, "n_sampled": len(g), "n_evaluated": len(evald), "n_failed_or_missing": len(g) - len(evald), "n_roots": int(evald["root"].nunique())}
        k = int(evald["promote_all_criteria"].astype(bool).sum())
        lo, hi = wilson(k, len(evald))
        pr = evald.groupby("root")["promote_all_criteria"].agg(lambda x: x.astype(bool).sum()).to_frame("k").join(evald.groupby("root").size().to_frame("n")).to_numpy()
        blo, bhi = boot(pr)
        row.update({"pass_all": k, "pass_all_rate": k / len(evald) if len(evald) else None, "wilson_lo": lo, "wilson_hi": hi, "root_boot_lo": blo, "root_boot_hi": bhi})
        for c in crits:
            v = evald[c]
            row[c.replace("crit_", "pass_")] = int((v == True).sum())  # noqa: E712
            row[c.replace("crit_", "missing_")] = int(v.isna().sum())
        for m in ("pred_iptm", "pred_ipsae", "pred_designed_plddt_mean", "pred_rmsd_design_vs_refold_A", "pred_rmsd_tip_design_vs_refold_A", "geom_tip_contact_fraction", "geom_tip_containment", "align_rmsd_median_A"):
            vals = [x for x in (num(v) for v in evald[m]) if x is not None]
            row[f"median_{m}"] = float(np.median(vals)) if vals else None
        summ.append(row)
    sm = pd.DataFrame(summ)
    sm.to_csv(out / "triage_by_arm.tsv", sep="\t", index=False)
    print(sm.T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

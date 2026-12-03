#!/usr/bin/env python
"""x1fuse analysis (CPU, read-only on the campaign; writes only below --out). Every number is a computational screening descriptor, not evidence of binding or activation.

  tables  --recipes 'smoke_x1fuse_*' ... --out DIR     arm_tasks.tsv (one row per task), arm_backbones.tsv (one row per backbone: filter outcome + raw values),
                                                       arm_candidates.tsv (one row per designed sequence of an accepted backbone; the table pool_inventory.py consumes)
  stats   --out DIR [--ref smoke_x1fuse_ctl]           per-arm acceptance (Wilson over backbones, tip-level bootstrap), per-tip paired differences against --ref, failure reasons

Unit of independence = the parent TIP (one task = one tip x one hotspot draw x N diffusion samples); backbones of one tip are dependent samples, so the headline intervals are
tip-cluster bootstrap intervals; Wilson intervals over backbones are shown for comparability with the campaign tables only (optimistic).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R")).resolve()


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def read_tsv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, sep="\t", keep_default_na=False, dtype=str)


def iter_task_dirs(recipes: list[str]):
    for run in sorted((ROOT / "runs").glob("*")):
        cfg = run / "run_config.yaml"
        if not cfg.exists() or not (run / "tasks").is_dir():
            continue
        import yaml

        rid = (yaml.safe_load(cfg.read_text()).get("recipe") or {}).get("recipe_id") or ""
        if not any(fnmatch.fnmatch(rid, pat) for pat in recipes):
            continue
        for td in sorted((run / "tasks").iterdir()):
            if td.is_dir():
                yield run.name, rid, td


def cmd_tables(recipes: list[str], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tasks, bbs, cands = [], [], []
    for run_id, rid, td in iter_task_dirs(recipes):
        done = (td / "DONE.json").exists()
        failed = (td / "FAILED.json").exists()
        tj = json.loads((td / "task.json").read_text()) if (td / "task.json").exists() else {}
        res = json.loads((td / "task_result.json").read_text()) if (td / "task_result.json").exists() else {}
        rsr = json.loads((td / "resource.json").read_text()) if (td / "resource.json").exists() else {}
        dom = tj.get("domain") or {}
        step = (tj.get("optimization_steps") or [{}])[0]
        row = {"run_id": run_id, "recipe_id": rid, "task_id": td.name, "k": tj.get("task_id", td.name).rsplit("_", 1)[-1], "status": "done" if done else ("failed" if failed else "incomplete"),
               "tip_lineage": step.get("parent_lineage_id"), "tip_sequence": step.get("parent_tip_sequence"), "tip_len": step.get("parent_tip_length"),
               "domain_mode": dom.get("mode"), "pattern_id": dom.get("pattern_id"), "ss_string": dom.get("ss_string"), "n_designed": tj.get("n_designed"), "length": tj.get("length"),
               "extension_ss": step.get("extension_ss"), "hotspot_ids": ",".join(map(str, (tj.get("hotspots") or {}).get("binding_label_ids", []))),
               "n_hotspots": len((tj.get("hotspots") or {}).get("binding_label_ids", [])), "n_backbones": res.get("n_backbones"), "n_early_pass": res.get("n_early_pass"),
               "n_sequences": res.get("n_sequences"), "wall_s": rsr.get("elapsed_s") or rsr.get("wall_s"), "gpu_hours": rsr.get("gpu_hours"), "gpu_model": (res.get("gpu") or {}).get("gpus", [None])[0] if res.get("gpu") else None,
               "family": tj.get("family"), "seed": tj.get("seed")}
        tasks.append(row)
        if (td / "early_filter.tsv").exists():
            ef = read_tsv(td / "early_filter.tsv")
            for r in ef.to_dict("records"):
                r.update({"run_id": run_id, "recipe_id": rid, "task_id": td.name, "tip_lineage": row["tip_lineage"], "length": row["length"], "pattern_id": row["pattern_id"]})
                bbs.append(r)
        if (td / "candidates.tsv").exists():
            cd = read_tsv(td / "candidates.tsv")
            for r in cd.to_dict("records"):
                sg = r.get("structure_path") or ""
                cands.append({"cand_id": r["cand_id"], "lineage_id": r["lineage_id"], "sequence": r["sequence"], "family": r["family"], "structure_path": sg, "structure_chain": r.get("structure_chain") or "A",
                              "gen_recipe_id": rid, "gen_root_lineage_id": r.get("gen_root_lineage_id", ""), "gen_tip_sequence": r.get("gen_tip_sequence", ""), "gen_if_alternative": r.get("gen_if_alternative", ""),
                              "gen_structure_refolded": r.get("gen_structure_refolded", ""), "gen_sequence_note": r.get("gen_sequence_note", ""), "task_id": td.name, "run_id": run_id,
                              "pattern_id": row["pattern_id"], "gen_target_length": r.get("gen_target_length", ""), "pred_bg_design_to_target_iptm": r.get("pred_bg_design_to_target_iptm", ""),
                              "pred_bg_complex_plddt": r.get("pred_bg_complex_plddt", ""), "pred_bg_filter_rmsd": r.get("pred_bg_filter_rmsd", "")})
    pd.DataFrame(tasks).to_csv(out / "arm_tasks.tsv", sep="\t", index=False)
    pd.DataFrame(bbs).to_csv(out / "arm_backbones.tsv", sep="\t", index=False)
    pd.DataFrame(cands).to_csv(out / "arm_candidates.tsv", sep="\t", index=False)
    print(f"tasks {len(tasks)}  backbones {len(bbs)}  candidates {len(cands)}  -> {out}")


def boot_ci(per_tip: np.ndarray, n_boot: int = 4000, seed: int = 1) -> tuple[float, float]:
    """Tip-cluster bootstrap of the pooled pass fraction (tips resampled with replacement; samples of a tip stay together). per_tip: array of (k, n) rows."""
    if len(per_tip) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_tip), size=(n_boot, len(per_tip)))
    k, n = per_tip[:, 0][idx].sum(1), per_tip[:, 1][idx].sum(1)
    f = k / np.maximum(n, 1)
    return (float(np.quantile(f, 0.025)), float(np.quantile(f, 0.975)))


def decisive(df: pd.DataFrame) -> pd.DataFrame:
    """Pass or fail backbones; a backbone whose only failure is alignment_failed (receptor frame not obtainable) is not evaluable (campaign convention)."""
    st = df["geom_early_status"]
    ok = st.isin(["pass", "fail"])
    only_align = (st == "fail") & (df["geom_early_reasons"].str.strip("[]\" ").str.replace("'", "") == "alignment_failed")
    return df[ok & ~only_align]


def cmd_stats(out: Path, ref: str) -> None:
    bb = read_tsv(out / "arm_backbones.tsv")
    tk = read_tsv(out / "arm_tasks.tsv")
    bb = decisive(bb)
    bb["pass"] = bb["geom_early_pass"].str.lower().eq("true")
    rows, per_tip_rows = [], []
    for arm, g in bb.groupby("recipe_id"):
        pt = g.groupby("tip_lineage")["pass"].agg(["sum", "count"]).rename(columns={"sum": "k", "count": "n"})
        k, n = int(pt["k"].sum()), int(pt["n"].sum())
        lo, hi = wilson(k, n)
        blo, bhi = boot_ci(pt[["k", "n"]].to_numpy())
        rows.append({"recipe_id": arm, "tips": len(pt), "tips_with_pass": int((pt["k"] > 0).sum()), "backbones": n, "pass": k, "rate": k / max(n, 1), "wilson_lo": lo, "wilson_hi": hi,
                     "tip_boot_lo": blo, "tip_boot_hi": bhi, "median_tip_rate": float(np.median(pt["k"] / pt["n"]))})
        for tip, r in pt.iterrows():
            per_tip_rows.append({"recipe_id": arm, "tip_lineage": tip, "k": int(r["k"]), "n": int(r["n"]), "rate": r["k"] / r["n"]})
    pd.DataFrame(rows).to_csv(out / "stats_arms.tsv", sep="\t", index=False)
    pt_df = pd.DataFrame(per_tip_rows)
    pt_df.to_csv(out / "stats_per_tip.tsv", sep="\t", index=False)
    # paired differences against the reference arm
    pair = []
    if ref in set(pt_df["recipe_id"]):
        rp = pt_df[pt_df["recipe_id"] == ref].set_index("tip_lineage")["rate"]
        for arm, g in pt_df[pt_df["recipe_id"] != ref].groupby("recipe_id"):
            a = g.set_index("tip_lineage")["rate"]
            common = a.index.intersection(rp.index)
            if len(common) == 0:
                continue
            d = (a[common] - rp[common]).to_numpy()
            from scipy import stats as st

            try:
                w = st.wilcoxon(d) if np.any(d != 0) else None
            except ValueError:
                w = None
            pair.append({"arm": arm, "ref": ref, "tips_paired": len(common), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "tips_arm_higher": int((d > 0).sum()),
                         "tips_ref_higher": int((d < 0).sum()), "wilcoxon_p": (float(w.pvalue) if w is not None else None)})
    pd.DataFrame(pair).to_csv(out / "stats_paired.tsv", sep="\t", index=False)
    # failure reasons per arm (non-exclusive shares among decisive failures)
    rs = []
    for arm, g in bb.groupby("recipe_id"):
        fails = g[~g["pass"]]
        cnt: dict[str, int] = {}
        for r in fails["geom_early_reasons"]:
            for x in json.loads(r) if r.startswith("[") and '"' in r else [t.strip(" '\"") for t in r.strip("[]").split(",") if t.strip()]:
                cnt[x] = cnt.get(x, 0) + 1
        rs.append({"recipe_id": arm, "n_fail": len(fails), **{k: v for k, v in sorted(cnt.items())}})
    pd.DataFrame(rs).fillna(0).to_csv(out / "stats_reasons.tsv", sep="\t", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    if pair:
        print(pd.DataFrame(pair).to_string(index=False))
    print(pd.DataFrame(rs).fillna(0).to_string(index=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("tables")
    a.add_argument("--recipes", nargs="+", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("stats")
    b.add_argument("--out", required=True)
    b.add_argument("--ref", default="smoke_x1fuse_ctl")
    ns = ap.parse_args(argv)
    if ns.cmd == "tables":
        cmd_tables(ns.recipes, Path(ns.out))
    else:
        cmd_stats(Path(ns.out), ns.ref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Descriptive (non-evidence) comparison of the AF2 candidate structures with the matched control limits (reports/af2_calibration.md, written AFTER the plan).

Inputs : the frozen ledger snapshot (predictions.parquet), configs/predictor_criteria.yaml (or a staged copy), the label table of af2_calibration_labels.py
Output : reports/af2_calibration_candidates.tsv (one row per listed candidate: old/new labels + the stored raw AF2 values next to the matched limits) and a JSON
         summary over ALL AF2 candidate structures per (receptor model, scenario).
Nothing here is a label that enters the ranking: the labels are produced by rank.py; this table only shows the raw numbers behind them.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("PYTHONNOUSERSITE", "1")
import numpy as np
import pandas as pd
import yaml

ROOT = Path(os.environ.get("GLP1R_ROOT", Path(__file__).resolve().parents[1]))
MODELS = ("6X18_active", "7KI0_active", "7S1M_active", "7RGP_active")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--criteria", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    geo = yaml.safe_load((ROOT / "configs/geometry.yaml").read_text())["criteria"]
    pc = yaml.safe_load(Path(a.criteria).read_text())["predictors"]["af2_multimer_v3"]
    limit = {k: v.get("max_severe_overlaps") for k, v in pc["conditions"].items()}
    status = {k: v["status"] for k, v in pc["conditions"].items()}
    p = pd.read_parquet(Path(a.snapshot) / "predictions.parquet")
    af = p[(p["predictor"] == "af2_multimer_v3") & (p["status"] == "ok")].copy()
    af["pose_ok"] = ((af["geom_contact_class"] == "dual") & (af["geom_reverse_orientation"].astype("boolean") == False) & (af["geom_mem_atoms_exterior_n"].fillna(0) <= geo["max_exterior_atoms"])  # noqa: E712
                     & (af["geom_tip_contact_fraction"] >= geo["min_tip_contact_fraction"]) & (af["geom_tip_containment"] >= geo["min_tip_containment"]))
    af["key"] = af["model_id"] + "|" + af["terminal_scenario"]
    af["matched_limit"] = af["key"].map(limit)
    af["within_matched_limit"] = af["geom_n_severe_overlaps"] <= af["matched_limit"]
    af["within_shared_limit"] = af["geom_n_severe_overlaps"] <= geo["max_severe_overlaps"]
    summ: dict = {"n_candidates": int(af["cand_id"].nunique()), "n_rows": int(len(af)), "shared_limit": geo["max_severe_overlaps"], "by_condition": {}}
    for (m, s), g in af.groupby(["model_id", "terminal_scenario"]):
        k = f"{m}|{s}"
        cnt = g["geom_n_severe_overlaps"].dropna().astype(float)
        d = {"n": int(len(g)), "status": status.get(k, "no_matched_controls"), "matched_limit": limit.get(k), "median_overlaps": float(cnt.median()) if len(cnt) else None,
             "p90_overlaps": float(np.percentile(cnt, 90)) if len(cnt) else None, "n_pose_ok": int(g["pose_ok"].sum()), "share_within_shared_limit": float(g["within_shared_limit"].mean())}
        if limit.get(k) is not None:
            d["share_within_matched_limit"] = float(g["within_matched_limit"].mean())
            pg = g[g["pose_ok"]]
            d["pose_ok_and_within_matched_limit"] = int(pg["within_matched_limit"].sum())
        summ["by_condition"][k] = d
    Path(a.out_json).write_text(json.dumps(summ, indent=1, default=str))
    lab = pd.read_csv(a.labels, sep="\t")
    rows = []
    for _, r in lab.iterrows():
        g = af[af["cand_id"] == r["cand_id"]]
        row = dict(r)
        for m in ("6X18_active", "7KI0_active", "7S1M_active"):
            for s in ("mature", "met_extended"):
                x = g[(g["model_id"] == m) & (g["terminal_scenario"] == s)]
                if len(x):
                    x = x.iloc[0]
                    lim = limit.get(f"{m}|{s}")
                    row[f"af2_{m}_{s}_severe"] = int(x["geom_n_severe_overlaps"]) if pd.notna(x["geom_n_severe_overlaps"]) else None
                    row[f"af2_{m}_{s}_limit"] = lim if lim is not None else (f"n/c:{status.get(f'{m}|{s}', 'no_matched_controls')}")
                    row[f"af2_{m}_{s}_pose_ok"] = bool(x["pose_ok"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(a.out_tsv, sep="\t", index=False)
    print(f"wrote {a.out_tsv} ({len(rows)} candidates) and {a.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

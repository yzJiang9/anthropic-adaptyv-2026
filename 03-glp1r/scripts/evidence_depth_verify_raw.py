#!/usr/bin/env python
"""Independent re-derivation of the evidence depth of random candidates from the RAW prediction and geometry files (verifier 2, 2026-10-15).

The ranker computes `rank_evidence_depth` from the merged ledger (ledger/predictions.parquet). This script does NOT import glp1r_design: it re-reads the task outputs
(`runs/*/tasks/*/predictions.tsv`, `runs/*/metrics/**/geom_structures*.tsv`), applies the definition of docs/evidence_depth_selection_spec.md section 2 written out again here
in plain pandas (required rows from configs/predict.yaml profiles.finalist; a row is PRESENT when status ok, template mode receptor_template_only, a known scenario and a
known receptor model; EVALUATED when the geometry file of a finished producer has geom_align_ok true and a contact class for that prediction), and compares the result with the
columns of a ranking table produced by the ranker (default: a sandbox ranking.parquet).

Sample: stratified random with a fixed seed (the depth classes are very unequal: 111 complete of 15,326 candidates), so that every class is exercised:
  n_complete complete, n_partial partial, n_minimal minimal candidates that own at least one raw row (a minimal candidate without any row is trivial).
Writes a JSON report; exit code 1 when any sampled candidate differs.

Usage: PYTHONNOUSERSITE=1 envs/analysis/bin/python scripts/evidence_depth_verify_raw.py --ranking <ranking.parquet> --out <report.json> [--seed 20261015]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT = Path(__file__).resolve().parents[1]
SCENARIOS_OK = {"mature", "met_extended", "tag_adaptyv_cterm", "tag_adaptyv_cterm_met"}
PRED_ALIAS = {"boltz2": "boltz2", "af2": "af2_multimer_v3"}


def required_rows(predict_yaml: Path, profile: str = "finalist") -> list[tuple[str, str, str, int]]:
    prof = yaml.safe_load(predict_yaml.read_text())["profiles"][profile]
    rows = []
    for alias in prof["predictors"]:
        seeds = prof["boltz2"]["seeds"] if alias == "boltz2" else prof["af2"]["seeds"][:1]
        for m in prof["receptor_models"]:
            for sc in prof["scenarios"]:
                for sd in seeds:
                    rows.append((PRED_ALIAS[alias], m, sc, int(sd)))
    return rows


def screen_rows(predict_yaml: Path) -> set[tuple[str, str, str, int]]:
    cfg = yaml.safe_load(predict_yaml.read_text())["profiles"]
    out = set()
    for pn in ("triage", "screen"):
        p = cfg[pn]
        if "boltz2" in p["predictors"]:
            for m in p["receptor_models"]:
                for sc in p["scenarios"]:
                    for sd in p["boltz2"]["seeds"]:
                        out.add(("boltz2", m, sc, int(sd)))
    return out


CUTOFF: list[float | None] = [None]       # only producer directories whose DONE.json is not newer than the ledger snapshot count (the ledger is a snapshot in time)


def finished_ok(d: Path) -> bool:
    """A producer directory counts when DONE.json says exit_code 0, no FAILED.json exists and (with a cutoff) DONE.json is not newer than the snapshot."""
    if (d / "FAILED.json").exists():
        return False
    p = d / "DONE.json"
    if not p.exists():
        return False
    if CUTOFF[0] is not None and p.stat().st_mtime > CUTOFF[0]:
        return False
    try:
        return int(json.loads(p.read_text()).get("exit_code", 1)) == 0
    except Exception:  # noqa: BLE001
        return False


def hash12(cand_id: str) -> str:
    m = re.match(r"^G1R-[A-Z0-9]+-([0-9a-f]{12})$", str(cand_id))
    return m.group(1) if m else ""


PID = re.compile(r"^(G1R-[A-Z0-9]+-[0-9a-f]{12})__(.+?)__([^_].*?)__(.+?)__(receptor_template_only|design_initial_guess|none)__s(\d+|NA)$")


def scan_raw(root: Path, wanted: set[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pred_rows = []
    n_files = n_skipped = 0
    for f in sorted(glob.glob(str(root / "runs/*/tasks/*/predictions.tsv"))):
        d = Path(f).parent
        n_files += 1
        if not finished_ok(d):
            n_skipped += 1
            continue
        df = pd.read_csv(f, sep="\t", dtype=str, usecols=lambda c: c in {"cand_id", "predictor", "model_id", "terminal_scenario", "template_mode", "seed", "status", "prediction_id"})
        df["h"] = df["cand_id"].map(hash12)
        df = df[df["h"].isin(wanted)]
        if len(df):
            df["src"] = os.path.relpath(f, root)
            pred_rows.append(df)
    geom_rows = []
    g_files = g_skipped = 0
    for f in sorted(glob.glob(str(root / "runs/*/metrics/**/geom_structures*.tsv"), recursive=True)):
        d = Path(f).parent
        g_files += 1
        if not finished_ok(d):
            g_skipped += 1
            continue
        df = pd.read_csv(f, sep="\t", dtype=str, usecols=lambda c: c in {"cand_id", "prediction_id", "geom_align_ok", "geom_contact_class", "seed", "terminal_scenario", "template_mode"})
        df["h"] = df["cand_id"].map(hash12)
        df = df[df["h"].isin(wanted)]
        if len(df):
            df["src"] = os.path.relpath(f, root)
            geom_rows.append(df)
    pr = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    gr = pd.concat(geom_rows, ignore_index=True) if geom_rows else pd.DataFrame()
    return pr, gr, {"prediction_files": n_files, "prediction_files_not_finished_ok": n_skipped, "geometry_files": g_files, "geometry_files_not_finished_ok": g_skipped}


def key_of(predictor: str, model: str, scenario: str, seed) -> tuple:
    return (str(predictor), str(model), str(scenario), int(seed))


def derive(h: str, pr: pd.DataFrame, gr: pd.DataFrame, req: list, screen: set) -> dict:
    present, evaluated = set(), set()
    p = pr[pr["h"] == h] if len(pr) else pr
    for _, r in p.iterrows():
        if r["status"] != "ok" or r["template_mode"] != "receptor_template_only" or r["terminal_scenario"] not in SCENARIOS_OK:
            continue
        if pd.isna(r["seed"]):
            continue
        present.add(key_of(r["predictor"], r["model_id"], r["terminal_scenario"], r["seed"]))
    g = gr[gr["h"] == h] if len(gr) else gr
    for _, r in g.iterrows():
        m = PID.match(str(r["prediction_id"]))
        if not m or m.group(5) != "receptor_template_only" or m.group(6) == "NA":
            continue
        ok = str(r["geom_align_ok"]).strip().lower() in ("true", "1") and pd.notna(r["geom_contact_class"]) and str(r["geom_contact_class"]).strip() != ""
        if ok:
            evaluated.add(key_of(m.group(2), m.group(3), m.group(4), m.group(6)))
    reqset = set(req)
    pres = present & reqset
    ev = evaluated & pres                       # evaluated counts only rows that are also present (status ok etc.)
    deep = [k for k in pres if k not in screen]
    depth = "complete" if len(ev) == len(req) else ("partial" if deep else "minimal")
    gaps: dict = {}
    if depth != "complete":
        mp, mg = {}, {}
        for k in req:
            lab = f"{k[0]}|{k[1]}"
            if k not in pres:
                mp[lab] = mp.get(lab, 0) + 1
            elif k not in ev:
                mg[lab] = mg.get(lab, 0) + 1
        if mp:
            gaps["missing_prediction"] = mp
        if mg:
            gaps["missing_geometry"] = mg
    return {"depth": depth, "ok_n": len(pres), "geometry_n": len(ev), "gaps": gaps, "n_raw_prediction_rows": int(len(p)), "n_raw_geometry_rows": int(len(g))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ranking", required=True, help="ranking.parquet of the ranker (sandbox) to compare against")
    ap.add_argument("--root", default=str(PROJECT))
    ap.add_argument("--predict-yaml", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261015)
    ap.add_argument("--cutoff-file", default=None, help="a file whose mtime is the time of the ledger snapshot (ledger_state.json): newer producer directories are ignored")
    ap.add_argument("--n-complete", type=int, default=10)
    ap.add_argument("--n-partial", type=int, default=7)
    ap.add_argument("--n-minimal", type=int, default=3)
    a = ap.parse_args()
    root = Path(a.root)
    if a.cutoff_file:
        CUTOFF[0] = Path(a.cutoff_file).stat().st_mtime
    py = Path(a.predict_yaml) if a.predict_yaml else root / "configs" / "predict.yaml"
    req, screen = required_rows(py), screen_rows(py)
    rk = pd.read_parquet(a.ranking, columns=["cand_id", "rank_evidence_depth", "rank_depth_ok_n", "rank_depth_geometry_n", "rank_depth_required_n", "rank_depth_gaps"])
    rk["h"] = rk["cand_id"].map(hash12)
    rng = np.random.default_rng(a.seed)
    pick = []
    for lab, n in (("complete", a.n_complete), ("partial", a.n_partial)):
        pool = sorted(rk.loc[rk["rank_evidence_depth"] == lab, "cand_id"])
        pick += [(lab, c) for c in rng.choice(pool, size=min(n, len(pool)), replace=False)]
    pool = sorted(rk.loc[(rk["rank_evidence_depth"] == "minimal") & (rk["rank_depth_ok_n"] > 0), "cand_id"])
    pick += [("minimal(rows>0)", c) for c in rng.choice(pool, size=min(a.n_minimal, len(pool)), replace=False)]
    wanted = {hash12(c) for _, c in pick}
    pr, gr, scan = scan_raw(root, wanted)
    out_rows, diffs = [], 0
    for stratum, c in pick:
        h = hash12(c)
        mine = derive(h, pr, gr, req, screen)
        led = rk[rk["cand_id"] == c].iloc[0]
        led_gaps = json.loads(led["rank_depth_gaps"]) if isinstance(led["rank_depth_gaps"], str) else None
        same = (mine["depth"] == led["rank_evidence_depth"] and mine["ok_n"] == int(led["rank_depth_ok_n"]) and mine["geometry_n"] == int(led["rank_depth_geometry_n"])
                and mine["gaps"] == led_gaps and int(led["rank_depth_required_n"]) == len(req))
        diffs += 0 if same else 1
        out_rows.append({"cand_id": c, "stratum": stratum, "raw": mine, "ranker": {"depth": led["rank_evidence_depth"], "ok_n": int(led["rank_depth_ok_n"]), "geometry_n": int(led["rank_depth_geometry_n"]),
                                                                                     "gaps": led_gaps}, "same": bool(same)})
    rep = {"seed": a.seed, "cutoff_file": a.cutoff_file, "cutoff_mtime": CUTOFF[0], "n_required_rows": len(req), "required_rows_first_last": [req[0], req[-1]], "n_screen_rows_in_required": int(sum(1 for r in req if r in screen)),
           "scan": scan, "n_sampled": len(pick), "n_differences": diffs, "sample": out_rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: rep[k] for k in ("n_required_rows", "n_screen_rows_in_required", "scan", "n_sampled", "n_differences")}))
    for r in out_rows:
        print(("OK   " if r["same"] else "DIFF ") + r["stratum"], r["cand_id"], r["raw"]["depth"], r["raw"]["ok_n"], r["raw"]["geometry_n"], "| ranker", r["ranker"]["depth"], r["ranker"]["ok_n"], r["ranker"]["geometry_n"])
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())

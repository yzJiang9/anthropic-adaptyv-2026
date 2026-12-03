#!/usr/bin/env python
"""Where do the designed-receptor heavy-atom overlaps of AF2 structures come from? (reports/af2_calibration.md P4)

Re-measures every severe overlap pair (geometry-module definition: heavy atoms, overlap = r_a + r_b - d > 1.0 A, designed vs receptor) from the raw structure files of
  * all 245 AF2 control structures (runs/20261013_controls_001/controls/results_structures.tsv, predictor af2), and
  * the 6X18_active/mature AF2 structure of each candidate of the review list (selection by list membership, not by outcome),
classifies each pair (designed atom backbone/side chain, receptor atom backbone/side chain, designed segment, receptor domain group, residues) and writes
  <out_pairs>   one row per pair
  <out_struct>  one row per structure (counts, check against the stored count)
    envs/analysis/bin/python scripts/af2_calibration_pairs.py --out-pairs reports/af2_calibration_overlap_pairs.tsv --out-struct tmp/af2cal/pairs_structures.tsv
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONNOUSERSITE", "1")
import pandas as pd

ROOT = Path(os.environ.get("GLP1R_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import af2_calibration_lib as L  # noqa: E402
from glp1r_design import geometry as G  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-pairs", required=True)
    ap.add_argument("--out-struct", required=True)
    ap.add_argument("--controls", default=str(ROOT / "runs/20261013_controls_001/controls/results_structures.tsv"))
    ap.add_argument("--candidate-list", default=str(ROOT / "reports/codex_progress_review_2026-10-14/deep_complete_novelty_clear_terminal_robust.tsv"))
    ap.add_argument("--ledger-predictions", default=str(ROOT / "ledger/predictions.parquet"))
    ap.add_argument("--candidate-models", nargs="+", default=["6X18_active"])
    ap.add_argument("--candidate-scenarios", nargs="+", default=["mature"])
    a = ap.parse_args()
    P = G.load_params()
    todo = []
    c = pd.read_csv(a.controls, sep="\t", low_memory=False)
    for _, r in c[c.predictor == "af2"].iterrows():
        todo.append({"set": "control", "object": r.binder_id, "object_class": (r.functional_class if isinstance(r.functional_class, str) else "decoy"), "receptor_model_id": r.receptor_model_id,
                     "terminal_scenario": r.terminal_scenario, "replicate": r.replicate, "structure_path": r.structure_path, "receptor_chain": r.receptor_chain,
                     "designed_chain": r.designed_chain, "first": r.design_first_residue, "last": r.design_last_residue, "stored_severe": int(r.geom_n_severe_overlaps)})
    cl = pd.read_csv(a.candidate_list, sep="\t")
    p = pd.read_parquet(a.ledger_predictions)
    p = p[(p.predictor == "af2_multimer_v3") & (p.status == "ok") & p.cand_id.isin(cl.cand_id) & p.terminal_scenario.isin(a.candidate_scenarios) & p.model_id.isin(a.candidate_models)]
    for _, r in p.sort_values(["cand_id", "model_id", "terminal_scenario"]).iterrows():
        sp = r.structure_path if os.path.isabs(r.structure_path) else str(ROOT / r.structure_path)
        todo.append({"set": "candidate", "object": r.cand_id, "object_class": "candidate", "receptor_model_id": r.model_id, "terminal_scenario": r.terminal_scenario,
                     "replicate": "confidence_selected", "structure_path": sp, "receptor_chain": r.receptor_chain_id, "designed_chain": r.designed_chain_id,
                     "first": r.get("design_first_residue"), "last": r.get("design_last_residue"), "stored_severe": int(r.geom_n_severe_overlaps) if pd.notna(r.geom_n_severe_overlaps) else None})
    prow, srow = [], []
    for t in todo:
        ref, cx = L.load(t["structure_path"], t["receptor_model_id"], t["receptor_chain"], t["designed_chain"], t["first"], t["last"], P)
        pairs = L.overlap_pairs(ref, cx, P)
        design, _ = cx.design_part()
        key = {k: t[k] for k in ("set", "object", "object_class", "receptor_model_id", "terminal_scenario", "replicate")}
        for q in pairs:
            prow.append({**key, **q})
        srow.append({**key, "design_length": design.n_res, "n_severe_recomputed": len(pairs), "n_severe_stored": t["stored_severe"],
                     "stored_equals_recomputed": (t["stored_severe"] == len(pairs)) if t["stored_severe"] is not None else None,
                     "n_distinct_residue_pairs": len({(q["design_index"], q["receptor_uniprot_pos"]) for q in pairs}),
                     "n_distinct_designed_residues": len({q["design_index"] for q in pairs}), "n_distinct_receptor_residues": len({q["receptor_uniprot_pos"] for q in pairs}),
                     "max_overlap_A": max((q["overlap_A"] for q in pairs), default=None), "min_distance_A": min((q["dist_A"] for q in pairs), default=None)})
    pd.DataFrame(prow).round(3).to_csv(a.out_pairs, sep="\t", index=False)
    pd.DataFrame(srow).round(3).to_csv(a.out_struct, sep="\t", index=False)
    print(f"{len(srow)} structures, {len(prow)} severe pairs -> {a.out_pairs}, {a.out_struct}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

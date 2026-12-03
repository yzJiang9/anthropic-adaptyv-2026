#!/usr/bin/env python
"""x1fuse: one results table per arm joining the outputs of the analysis chain (CPU, seconds; reads and writes only below --data).

    python scripts/x1fuse_results_table.py --data reports/genexp_x1fuse_data

Inputs (all written by scripts/x1fuse_final_analysis.sh, x1fuse_summarize.py, x1fuse_triage_eval.py, x1fuse_provenance_audit.py): stats_arms.tsv, arm_summary.tsv, arm_tasks.tsv,
diversity/arm_diversity_summary.json, triage/triage_by_arm.tsv, provenance/provenance_candidates.tsv. Output: results_by_arm.tsv (+ results_by_arm.json). GPU-hours are the summed wall time of every
attempt of every generation task of the arm (1 GPU each, preempted attempts included) from runs/*/tasks/<task>/resource.json. Every number is a computational screening descriptor.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")


def gpu_hours(task_ids: pd.Series, run_ids: pd.Series) -> dict:
    out: dict[str, float] = {}
    for t, r in zip(task_ids, run_ids):
        f = ROOT / "runs" / r / "tasks" / t / "resource.json"
        if f.exists():
            out[t] = sum(a.get("elapsed_s", 0.0) for a in json.loads(f.read_text()).get("attempts", [])) / 3600.0
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="reports/genexp_x1fuse_data")
    ns = ap.parse_args(argv)
    D = ROOT / ns.data
    st = pd.read_csv(D / "stats_arms.tsv", sep="\t").set_index("recipe_id")
    sm = pd.read_csv(D / "arm_summary.tsv", sep="\t").set_index("group")
    tk = pd.read_csv(D / "arm_tasks.tsv", sep="\t")
    dv = json.loads((D / "diversity" / "arm_diversity_summary.json").read_text())
    tr = pd.read_csv(D / "triage" / "triage_by_arm.tsv", sep="\t").set_index("arm")
    pv = pd.read_csv(D / "provenance" / "provenance_candidates.tsv", sep="\t")
    pv["w"] = pd.to_numeric(pv["max_identical_in_12_window"], errors="coerce")
    gh = gpu_hours(tk["task_id"], tk["run_id"])
    tk["gpu_h"] = tk["task_id"].map(gh)
    rows = []
    for rid in st.index:
        arm = rid.replace("smoke_x1fuse_", "")
        g = f"x1fuse_{arm}"
        s = sm.loc[g]
        t = tk[tk.recipe_id == rid]
        p = pv[pv.recipe_id == rid]
        d = dv.get(rid, {})
        row = {"arm": arm, "tips": int(st.loc[rid, "tips"]), "samples": int(st.loc[rid, "backbones"]), "accepted_backbones": int(st.loc[rid, "pass"]),
               "early_pass_rate": st.loc[rid, "rate"], "wilson_lo": st.loc[rid, "wilson_lo"], "wilson_hi": st.loc[rid, "wilson_hi"],
               "tip_boot_lo": st.loc[rid, "tip_boot_lo"], "tip_boot_hi": st.loc[rid, "tip_boot_hi"], "icc_by_tip": s.get("icc_pass_by_tip"), "design_effect": s.get("design_effect"),
               "mean_chain_len": s["mean_n_res"], "frac_ge3_helices": s["ge3_helix_frac"], "frac_two_helices": s["two_helix_frac"], "frac_any_strand": s["any_strand_frac"],
               "frac_single_helix_or_coil": s["single_helix_frac"] + s["helix_plus_coil_frac"], "mean_n_helices": s["mean_n_helices"], "ka_rule_flag_frac": s["ka_rule_flag_frac"],
               "psea_common_helix_frac": s["psea_common_helix_frac"], "tm_q_all_mean": s["tm_q_all_mean"],
               "pose_clusters_per_backbone": d.get("pose_clusters_per_backbone"), "backbone_clusters_per_backbone": d.get("backbone_clusters_per_backbone"),
               "pose_effective_number": d.get("pose_effective_number"), "new_backbone_cluster_frac_vs_pool": d.get("new_backbone_cluster_frac_vs_pool"),
               "frac_A_R_E_ge_0p4": s["frac_A_R_E_ge_0p4"], "mean_net_charge": s["mean_net_charge"], "mean_entropy_bits": s["mean_entropy_bits"],
               "seq_rows": len(p), "window12_ge9": int((p.w >= 9).sum()), "window12_ge10": int((p.w >= 10).sum()),
               "gen_gpu_h": float(t["gpu_h"].sum()), "gen_gpu_h_per_accepted_backbone": float(t["gpu_h"].sum()) / max(int(st.loc[rid, "pass"]), 1),
               "gen_gpu_h_per_tip": float(t["gpu_h"].sum()) / max(int(st.loc[rid, "tips"]), 1)}
        key = f"smoke_x1fuse_{arm}"
        if key in tr.index:
            row.update({"triage_n": int(tr.loc[key, "n_evaluated"]), "triage_roots": int(tr.loc[key, "n_roots"]), "triage_pass_all": int(tr.loc[key, "pass_all"]),
                        "triage_rate": tr.loc[key, "pass_all_rate"], "triage_wilson_lo": tr.loc[key, "wilson_lo"], "triage_wilson_hi": tr.loc[key, "wilson_hi"],
                        "triage_root_boot_lo": tr.loc[key, "root_boot_lo"], "triage_root_boot_hi": tr.loc[key, "root_boot_hi"],
                        "triage_tip_contact_pass_frac": tr.loc[key, "pass_tip_contact_fraction"] / tr.loc[key, "n_evaluated"],
                        "triage_hard_liability_pass_frac": tr.loc[key, "pass_no_hard_liability"] / tr.loc[key, "n_evaluated"],
                        "triage_median_tip_rmsd_design_vs_refold": tr.loc[key, "median_pred_rmsd_tip_design_vs_refold_A"]})
        rows.append(row)
    out = pd.DataFrame(rows)
    # promoted sequences per generation GPU-hour (accepted backbones x 2 sequences x triage pass rate): a descriptive throughput figure, NOT a quality estimate
    out["promoted_seq_per_gen_gpu_h"] = out["accepted_backbones"] * 2 * out["triage_rate"] / out["gen_gpu_h"]
    out.to_csv(D / "results_by_arm.tsv", sep="\t", index=False)
    (D / "results_by_arm.json").write_text(json.dumps(json.loads(out.to_json(orient="records")), indent=1))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 80)
    print(out.set_index("arm").T.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

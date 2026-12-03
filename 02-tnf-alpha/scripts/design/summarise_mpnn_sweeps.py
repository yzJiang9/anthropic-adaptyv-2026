#!/usr/bin/env python
"""Merge the bias dose-response runs (tables/mpnn_sweep_hb{1,2,3,4,6}_comparison.tsv; his_bias = rk_bias = b) and the final-default run
(tables/mpnn_test_comparison.tsv; his 2.0 / rk 3.0) into tables/mpnn_sweep_bias_summary.tsv. Run with $TNF_PY -I."""
import os
import pandas as pd
P = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/tables"
rows = []
for b in (1, 2, 3, 4, 6):
    f = f"{P}/mpnn_sweep_hb{b}_comparison.tsv"
    if os.path.exists(f):
        c = pd.read_csv(f, sep="\t"); c.insert(0, "his_bias", float(b)); c.insert(1, "rk_bias", float(b)); rows.append(c)
c = pd.read_csv(f"{P}/mpnn_test_comparison.tsv", sep="\t"); c.insert(0, "his_bias", 2.0); c.insert(1, "rk_bias", 3.0); c.insert(2, "note", "final defaults (run test2)")
rows.append(c)
a = pd.concat(rows, ignore_index=True)
keep = ["his_bias", "rk_bias", "parent_id", "strategy", "n", "n_design_positions", "his_interface_mean", "his_at_cation_mean", "frac_seq_with_his_at_cation", "rk_at_carboxylate_mean",
        "acid_at_cation_mean", "identity_mean", "mpnn_score_mean", "d_bnp_est_mean"]
a = a[[k for k in keep if k in a.columns] + (["note"] if "note" in a.columns else [])]
a.to_csv(f"{P}/mpnn_sweep_bias_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 250)
print(a[a.strategy.isin(["S0", "S1", "S2", "S3", "S4"])].sort_values(["parent_id", "strategy", "his_bias", "rk_bias"]).to_string(index=False))

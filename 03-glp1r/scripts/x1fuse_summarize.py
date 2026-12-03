#!/usr/bin/env python
"""x1fuse: one per-arm summary table (CPU; reads the outputs of scripts/x1fuse_final_analysis.sh and the pool-inventory baselines; writes only below --data).

    python scripts/x1fuse_summarize.py --data reports/genexp_x1fuse_data

Writes arm_summary.tsv (one row per arm + baseline rows from reports/genexp_inventory_data/backbone_descriptors.tsv: production single-stage and stage-2 chains, and the stage-2 chains of
length >= 50) and topology_by_arm.tsv. Every number is a computational screening descriptor, not evidence of binding or activation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")


def wilson(k: int, n: int, z: float = 1.959964):
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def icc_oneway(df: pd.DataFrame, grp: str, y: str) -> tuple[float, float]:
    g = df.groupby(grp)[y].agg(["sum", "count"])
    g = g[g["count"] > 0]
    k, n_i = len(g), g["count"].to_numpy(float)
    N = n_i.sum()
    if k < 2 or N <= k:
        return (np.nan, np.nan)
    ybar = g["sum"].sum() / N
    ssb = float(np.sum(g["sum"] ** 2 / n_i) - N * ybar ** 2)
    ssw = float(df[y].pow(2).sum() - np.sum(g["sum"] ** 2 / n_i))
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - np.sum(n_i ** 2) / N) / (k - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw) if (msb + (n0 - 1) * msw) > 0 else np.nan
    return (float(icc), float(1 + (N / k - 1) * icc))


def topo_row(d: pd.DataFrame) -> dict:
    n = len(d)
    t = d["topology"]
    return {"n_backbones": n,
            "single_helix_frac": float(t.isin(["single_helix_full"]).mean()), "helix_plus_coil_frac": float(t.isin(["single_helix_plus_coil"]).mean()),
            "two_helix_frac": float(t.isin(["helix_loop_helix"]).mean()), "ge3_helix_frac": float(t.isin(["multi_helix_3plus"]).mean()),
            "any_strand_frac": float(t.isin(["has_strand"]).mean()),                    # topology class 'has_strand' = an E run >= 3 (inventory definition)
            "non_single_helix_frac": float((~t.isin(["single_helix_full", "single_helix_plus_coil"])).mean()),
            "mean_n_res": float(d["n_res"].mean()), "mean_n_helices": float(d["n_helices"].mean()), "mean_n_strands": float(d["n_strands"].mean()),
            "mean_helix_fraction": float(d["helix_fraction"].mean()), "mean_lr_contacts_per_res": float(d["lr_contacts_per_res"].mean()),
            "mean_rg_ratio_ideal_helix": float(d["rg_ratio_ideal_helix"].mean()), "mean_longest_helix": float(d["longest_helix"].mean()),
            "tm_q_all_mean": float(d["tm_q_all"].mean()) if "tm_q_all" in d else np.nan, "qcov_all_mean": float(d["qcov_all"].mean()) if "qcov_all" in d else np.nan,
            "ka_rule_flag_frac": float(d["ka_rule_flag"].mean()) if "ka_rule_flag" in d else np.nan,
            "psea_common_helix_frac": float((d["psea_common_helix_rule"] == True).mean()) if "psea_common_helix_rule" in d else np.nan}  # noqa: E712


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="reports/genexp_x1fuse_data")
    ns = ap.parse_args(argv)
    D = ROOT / ns.data
    bb = pd.read_csv(D / "inv/backbone_descriptors.tsv", sep="\t")
    bb["arm"] = bb["recipe_id"].str.replace("smoke_x1fuse_", "").str.replace("prod_x1fuse_", "p_")
    rows = []
    for arm, g in bb.groupby("arm"):
        rows.append({"group": f"x1fuse_{arm}", **topo_row(g)})
    rows.append({"group": "x1fuse_all_fused_arms", **topo_row(bb[~bb.arm.isin(["ctl"])])})
    base = pd.read_csv(ROOT / "reports/genexp_inventory_data/backbone_descriptors.tsv", sep="\t")
    prod = base[base["stage"].astype(str).str.contains("prod", na=False)] if "stage" in base else base
    for nm, sub in (("pool_production_single_stage", prod[prod.variant == "single_stage"]), ("pool_production_stage2", prod[prod.variant == "staged_stage2"]),
                    ("pool_production_stage2_len_ge50", prod[(prod.variant == "staged_stage2") & (prod.n_res >= 50)]), ("pool_all_len_ge50", prod[prod.n_res >= 50])):
        if len(sub):
            rows.append({"group": nm, **topo_row(sub)})
    out = pd.DataFrame(rows)
    # acceptance / dependence from the arm tables
    st = pd.read_csv(D / "stats_arms.tsv", sep="\t")
    st["group"] = "x1fuse_" + st["recipe_id"].str.replace("smoke_x1fuse_", "").str.replace("prod_x1fuse_", "p_")
    ab = pd.read_csv(D / "arm_backbones.tsv", sep="\t", keep_default_na=False)
    ab = ab[ab.geom_early_status.isin(["pass", "fail"])]
    ab["pass"] = (ab.geom_early_pass.astype(str).str.lower() == "true").astype(int)
    ic = []
    for arm, g in ab.groupby("recipe_id"):
        i, de = icc_oneway(g, "task_id", "pass")
        ic.append({"group": "x1fuse_" + arm.replace("smoke_x1fuse_", "").replace("prod_x1fuse_", "p_"), "icc_pass_by_tip": i, "design_effect": de})
    out = out.merge(st[["group", "tips", "tips_with_pass", "backbones", "pass", "rate", "wilson_lo", "wilson_hi", "tip_boot_lo", "tip_boot_hi"]], on="group", how="left").merge(pd.DataFrame(ic), on="group", how="left")
    # sequence descriptors
    sd = pd.read_csv(D / "inv/seq_descriptors.tsv", sep="\t")
    sd["group"] = "x1fuse_" + sd["recipe_id"].str.replace("smoke_x1fuse_", "").str.replace("prod_x1fuse_", "p_")
    sq = sd.groupby("group").agg(n_sequences=("cand_id", "size"), mean_entropy_bits=("entropy_bits", "mean"), frac_A_R_E_ge_0p4=("A_R_E_frac", lambda x: float((x >= 0.4).mean())),
                                 mean_net_charge=("net_charge", "mean"), mean_hydrophobic_frac=("hydrophobic_frac", "mean")).reset_index()
    out = out.merge(sq, on="group", how="left")
    out.to_csv(D / "arm_summary.tsv", sep="\t", index=False)
    pd.crosstab(bb.arm, bb.topology).to_csv(D / "topology_by_arm.tsv", sep="\t")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(out.set_index("group").T.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

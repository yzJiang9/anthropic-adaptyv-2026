#!/usr/bin/env python
"""D4 probe: per-arm means/SDs, contrasts, effect sizes and the pre-registered 'responds' verdict.

Rules are exactly section 5 of reports/redesign_20261010/D4_preregistration.md
(sha256 d4dcb9cd1e69f37c68757e4abd433c4a968adcde17430df329c4e7153ce24616, frozen 2026-10-10T01:50:15Z):

  contrast    = mean(arm_a) - mean(arm_b)
  pooled SD   = sqrt((SD_a^2 + SD_b^2)/2), sample SD (ddof=1) over the seeds within each arm
  effect size = contrast / pooled SD      (pooled SD == 0 -> 'undefined', never infinity)
  responds    = |ES| >= 2 AND the per-seed paired difference has the same sign in >= 4 of 5 seeds
  confounded_by_channel_artefact = responds AND |ES(HCAT-base)| >= 2 AND |ES(HCAT-base)| > |ES(HNEU-HCAT)|

Readout bias note (reported, never used to strengthen a claim): pose_rmsd_* and h*_bb9_rmsd_* are distances to the
HNEU-arm medoid, so the HNEU arm is favoured by construction. For those readouts the table also carries the
reference-free statistic  mean(between-arm pairwise RMSD) - mean(within-arm pairwise RMSD)  and the within-arm
spreads; if the reference-free statistic does not support the pre-registered 'responds' flag, the report states
'no distinguishable response' (the more conservative conclusion).

A fixed-protonation input is NOT a pH 6.0 prediction.

usage: probe_summarize.py [--runs tables/prot_probe_runs_v1.tsv] [--out tables/prot_probe_summary_v1.tsv]
"""
import argparse
import csv
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
HIS_POS = {"db5": [11], "bf56": [11], "53fc": [11, 38], "6f77": []}
REF_ARM = {"db5": "h11neu", "bf56": "h11neu", "53fc": "h11neu_h38neu", "6f77": "base"}
# (name, arm_a, arm_b, is_main_charge_contrast)
CONTRASTS = {
    "db5": [("HNEU-HCAT", "h11neu", "h11cat", True), ("HCAT-base", "h11cat", "base", False)],
    "bf56": [("HNEU-HCAT", "h11neu", "h11cat", True), ("HCAT-base", "h11cat", "base", False)],
    "53fc": [("HNEU-HCAT", "h11neu_h38neu", "h11cat_h38cat", True),
             ("HCAT-base", "h11cat_h38cat", "base", False),
             ("H11neu_only", "h11neu_h38cat", "h11cat_h38cat", False),
             ("H38neu_only", "h11cat_h38neu", "h11cat_h38cat", False)],
    "6f77": [],
}
CIRCULAR = ("chi1_deg", "chi2_deg")


def readouts(short, kind):
    prim, sec = [], []
    if kind == "complex":
        prim += ["ipsae_binder_to_target", "interface_pae_median", "pose_rmsd_c3_A"]
        sec += ["ipsae_binder_to_target_exclhis",   # added at analysis time, SECONDARY, never used for a verdict
                "ipsae_target_to_binder", "iptm", "ptm", "complex_plddt", "complex_iplddt", "confidence_score",
                "binder_plddt_median", "interface_pae_mean", "interface_pairs", "groove_min_contacts",
                "contacts_A", "contacts_B", "contacts_C"]
    else:
        prim += ["pose_rmsd_mono_A"]
        sec += ["ptm", "complex_plddt", "confidence_score", "binder_plddt_median"]
    for p in HIS_POS[short]:
        prim.append(f"h{p}_bb9_rmsd_local_A")
        sec += [f"h{p}_plddt", f"h{p}_chi1_deg", f"h{p}_chi2_deg", f"h{p}_n_heavy_within_6A",
                f"h{p}_n_polar_partners", f"h{p}_sasa_A2", f"h{p}_rsasa"]
        if kind == "complex":
            sec += [f"h{p}_bb9_rmsd_global_A", f"h{p}_ring_min_dist_target_A", f"h{p}_sc_min_dist_target_A"]
    return prim, sec


def wrap(x):
    return (x + 180.0) % 360.0 - 180.0


def circ_mean_sd(v):
    r = np.deg2rad(np.asarray(v, float))
    C, S = np.mean(np.cos(r)), np.mean(np.sin(r))
    m = math.degrees(math.atan2(S, C))
    R = min(1.0, math.hypot(C, S))
    sd = math.degrees(math.sqrt(-2.0 * math.log(R))) if R > 0 else float("nan")
    if len(v) > 1:                                   # rescale to a sample-SD-like quantity
        sd *= math.sqrt(len(v) / (len(v) - 1.0))
    return m, sd


def stats(vals, circular):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return dict(n=0, mean=None, sd=None)
    if circular:
        m, s = circ_mean_sd(v)
    else:
        m = float(np.mean(v))
        s = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return dict(n=len(v), mean=m, sd=s)


def pairwise_tables():
    out = {}
    for p in glob.glob(f"{PROJ}/work/redesign/probe/pairwise_rmsd_*.tsv"):
        df = pd.read_csv(p, sep="\t")
        out[(df.short.iloc[0], df["kind"].iloc[0])] = df
    return out


def ref_free_pose(pw, arm_a, arm_b):
    """mean(between-arm pairwise binder RMSD) - mean(within-arm pairwise binder RMSD); reference-free."""
    if pw is None:
        return {}
    wa = pw[(pw.arm_a == arm_a) & (pw.arm_b == arm_a)].rmsd_A
    wb = pw[(pw.arm_a == arm_b) & (pw.arm_b == arm_b)].rmsd_A
    bt = pw[((pw.arm_a == arm_a) & (pw.arm_b == arm_b)) | ((pw.arm_a == arm_b) & (pw.arm_b == arm_a))].rmsd_A
    if not len(wa) or not len(wb) or not len(bt):
        return {}
    within = float(np.mean(list(wa) + list(wb)))
    within_sd = float(np.std(list(wa) + list(wb), ddof=1)) if len(wa) + len(wb) > 1 else 0.0
    return dict(pw_within_mean_A=round(within, 4), pw_within_sd_A=round(within_sd, 4),
                pw_between_mean_A=round(float(np.mean(bt)), 4),
                pw_between_minus_within_A=round(float(np.mean(bt)) - within, 4),
                pw_ref_free_es=(round((float(np.mean(bt)) - within) / within_sd, 3) if within_sd > 0 else None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=f"{PROJ}/tables/prot_probe_runs_v1.tsv")
    ap.add_argument("--out", default=f"{PROJ}/tables/prot_probe_summary_v1.tsv")
    a = ap.parse_args()

    r = pd.read_csv(a.runs, sep="\t", low_memory=False)
    ok = r[r.status == "OK"].copy()
    print(f"{len(r)} rows, {len(ok)} OK; per (short,kind,arm) seed counts:")
    print(ok.groupby(["short", "kind", "arm"]).seed.count().to_string())
    pws = pairwise_tables()

    rows = []
    for (short, kind), g in sorted(ok.groupby(["short", "kind"])):
        prim, sec = readouts(short, kind)
        pw = pws.get((short, kind))
        # ---- per-arm block
        for arm, ga in sorted(g.groupby("arm")):
            for ro in prim + sec:
                if ro not in ga.columns:
                    continue
                circ = ro.endswith(CIRCULAR)
                st = stats(list(pd.to_numeric(ga[ro], errors="coerce")), circ)
                rows.append(dict(row_type="arm", short=short, design_id=ga.design_id.iloc[0], kind=kind,
                                 readout=ro, tier="PRIMARY" if ro in prim else "SECONDARY",
                                 arm_a=arm, arm_b="", n_a=st["n"], mean_a=None if st["mean"] is None else round(st["mean"], 5),
                                 sd_a=None if st["sd"] is None else round(st["sd"], 5),
                                 seeds_a=";".join(str(int(s)) for s in sorted(ga.seed)),
                                 is_reference_biased=ro.startswith("pose_rmsd") or "_bb9_rmsd" in ro,
                                 circular=circ))
        # ---- contrast block
        for cname, arm_a, arm_b, is_main in CONTRASTS[short]:
            ga, gb = g[g.arm == arm_a], g[g.arm == arm_b]
            if not len(ga) or not len(gb):
                continue
            for ro in prim + sec:
                if ro not in g.columns:
                    continue
                circ = ro.endswith(CIRCULAR)
                va = pd.to_numeric(ga.set_index("seed")[ro], errors="coerce")
                vb = pd.to_numeric(gb.set_index("seed")[ro], errors="coerce")
                sa, sb = stats(list(va), circ), stats(list(vb), circ)
                rec = dict(row_type="contrast", short=short, design_id=g.design_id.iloc[0], kind=kind,
                           readout=ro, tier="PRIMARY" if ro in prim else "SECONDARY",
                           contrast=cname, arm_a=arm_a, arm_b=arm_b, is_main_charge_contrast=is_main,
                           n_a=sa["n"], mean_a=None if sa["mean"] is None else round(sa["mean"], 5),
                           sd_a=None if sa["sd"] is None else round(sa["sd"], 5),
                           n_b=sb["n"], mean_b=None if sb["mean"] is None else round(sb["mean"], 5),
                           sd_b=None if sb["sd"] is None else round(sb["sd"], 5),
                           is_reference_biased=ro.startswith("pose_rmsd") or "_bb9_rmsd" in ro, circular=circ)
                if sa["mean"] is None or sb["mean"] is None:
                    rec["note"] = "no values"
                    rows.append(rec)
                    continue
                contrast = wrap(sa["mean"] - sb["mean"]) if circ else sa["mean"] - sb["mean"]
                pooled = math.sqrt((sa["sd"] ** 2 + sb["sd"] ** 2) / 2.0)
                seeds = sorted(set(va.dropna().index) & set(vb.dropna().index))
                diffs = [wrap(va[s] - vb[s]) if circ else va[s] - vb[s] for s in seeds]
                npos, nneg = sum(1 for d in diffs if d > 0), sum(1 for d in diffs if d < 0)
                same = max(npos, nneg)
                rec.update(contrast_value=round(contrast, 5), pooled_sd=round(pooled, 5),
                           effect_size=("undefined" if pooled == 0 else round(contrast / pooled, 3)),
                           n_paired_seeds=len(diffs), n_same_sign=same,
                           paired_diffs=";".join(f"{d:+.4g}" for d in diffs),
                           sign_rule_pass=bool(len(diffs) >= 5 and same >= 4))
                rec["responds"] = bool(pooled > 0 and abs(contrast / pooled) >= 2.0 and rec["sign_rule_pass"])
                if rec["is_reference_biased"] and ro.startswith("pose_rmsd"):
                    rec.update(ref_free_pose(pw, arm_a, arm_b))
                rows.append(rec)

    df = pd.DataFrame(rows)
    # confounded flag: needs the HCAT-base ES of the same (short, kind, readout)
    art = {}
    for _, x in df[(df.row_type == "contrast") & (df.contrast == "HCAT-base")].iterrows():
        es = x.get("effect_size")
        art[(x["short"], x["kind"], x["readout"])] = None if es in (None, "undefined") else abs(float(es))
    conf, aes = [], []
    for _, x in df.iterrows():
        if x.get("row_type") != "contrast" or not x.get("is_main_charge_contrast"):
            conf.append(None); aes.append(None); continue
        A = art.get((x["short"], x["kind"], x["readout"]))
        aes.append(A)
        es = x.get("effect_size")
        M = None if es in (None, "undefined") or pd.isna(es) else abs(float(es))
        conf.append(bool(x.get("responds") and A is not None and A >= 2.0 and (M is None or A > M)))
    df["artefact_abs_es"] = aes
    df["confounded_by_channel_artefact"] = conf

    tmp = a.out + ".tmp"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, a.out)
    print(f"\nwrote {len(df)} rows -> {os.path.relpath(a.out, PROJ)}")

    pd.set_option("display.width", 260)
    main_c = df[(df.row_type == "contrast") & (df.is_main_charge_contrast == True) & (df.tier == "PRIMARY")]  # noqa: E712
    print("\n=== PRIMARY readouts, main charge contrast (HNEU - HCAT) ===")
    cols = ["short", "kind", "readout", "mean_a", "sd_a", "mean_b", "sd_b", "contrast_value", "pooled_sd",
            "effect_size", "n_same_sign", "n_paired_seeds", "responds", "confounded_by_channel_artefact",
            "pw_between_minus_within_A", "pw_within_sd_A"]
    print(main_c[[c for c in cols if c in main_c.columns]].to_string(index=False))
    print("\n=== PRIMARY readouts, modification-channel artefact (HCAT - base) ===")
    art_c = df[(df.row_type == "contrast") & (df.contrast == "HCAT-base") & (df.tier == "PRIMARY")]
    print(art_c[[c for c in cols if c in art_c.columns and c not in ("confounded_by_channel_artefact",)]].to_string(index=False))
    print("\n=== seed-noise floor: within-arm SD of every arm, PRIMARY readouts ===")
    arm_b = df[(df.row_type == "arm") & (df.tier == "PRIMARY")]
    print(arm_b[["short", "kind", "arm", "readout", "n_a", "mean_a", "sd_a"]].rename(columns={"arm_a": "arm"}).to_string(index=False)
          if "arm" in arm_b.columns else
          arm_b[["short", "kind", "arm_a", "readout", "n_a", "mean_a", "sd_a"]].to_string(index=False))
    n_resp = int(main_c.responds.fillna(False).sum())
    n_resp_clean = int((main_c.responds.fillna(False) & ~main_c.confounded_by_channel_artefact.fillna(False)).sum())
    print(f"\nVERDICT INPUT: {n_resp}/{len(main_c)} PRIMARY main-contrast judgements flagged 'responds'; "
          f"{n_resp_clean} of them not confounded by the modification-channel artefact.")


if __name__ == "__main__":
    sys.exit(main())

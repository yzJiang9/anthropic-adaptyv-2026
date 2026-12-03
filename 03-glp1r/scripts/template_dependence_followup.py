#!/usr/bin/env python
"""Descriptive follow-up tables F1-F7 of amendment A3 (and its addenda) of reports/template_dependence.md (template_dependence/v1).

Reads ONLY the output of the registered `template_dependence analyze` (per-structure table, candidate table) and, for F5, the read-only review table.
Every threshold is the registered one (flags t_* and retained already stored in the per-structure table); no new threshold, no statistical test, no label.
Re-runnable: `python scripts/template_dependence_followup.py [--out-dir DIR]`; writes reports/template_dependence_followup_F{1..5}*.tsv atomically.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")
ARMS = ["forced", "soft", "none"]
FULL = ["CTRL-GLP1-7-36NH2", "CTRL-GLP1-7-37", "CTRL-EXENDIN4"]
PARTIAL = "CTRL-GLP1-9-36NH2"
CRIT = ["t_dual", "t_forward", "t_no_exterior", "t_tip_contact", "t_tip_contain"]
CONTACT_CLASSES = ["dual", "ecd_only", "tmd_only", "none", "ambiguous"]


def _bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() == "true")


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t", low_memory=False)
    for c in CRIT + ["t_no_overlap", "pose_matched", "frame_valid", "retained", "active_like", "evaluable"]:
        d[c] = _bool(d[c])
    for c in ["pred_iptm", "pred_ptm", "pred_ipsae_min", "geom_tip_contact_fraction", "geom_tip_containment", "geom_tip_depth_res1to3_A", "geom_n_severe_overlaps",
              "rec_tm_rmsd_A", "rec_ecd_shift_A", "rec_ecd_rot_deg", "rec_core_rmsd_A", "rec_all_rmsd_A", "rec_ecd_internal_rmsd_A", "geom_align_rmsd_A"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def qs(x: pd.Series) -> tuple[float, float, float]:
    x = x.dropna()
    if not len(x):
        return (np.nan, np.nan, np.nan)
    return tuple(float(v) for v in np.percentile(x, [25, 50, 75]))  # type: ignore[return-value]


def f1(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for k, g in d.groupby(keys, sort=True):
        k = k if isinstance(k, tuple) else (k,)
        r = dict(zip(keys, k))
        r.update(n_structures=len(g), n_sequences=int(g.binder_id.nunique()))
        for c in CRIT + ["pose_matched", "frame_valid", "retained", "active_like"]:
            r[f"share_{c}"] = float(g[c].mean())
        r["share_retained_with_receptor_state"] = float((g.retained & g.active_like).mean())
        cc = g.geom_contact_class.astype(str)
        for c in CONTACT_CLASSES:
            r[f"share_contact_{c}"] = float((cc == c).mean())
        for name, col in [("tip_contact_fraction", "geom_tip_contact_fraction"), ("tip_containment", "geom_tip_containment"), ("tip_depth_res1to3_A", "geom_tip_depth_res1to3_A"),
                          ("severe_overlaps", "geom_n_severe_overlaps"), ("ipTM", "pred_iptm"), ("ipSAE_min", "pred_ipsae_min")]:
            q = qs(g[col])
            r[f"{name}_q25"], r[f"{name}_med"], r[f"{name}_q75"] = q
        rows.append(r)
    return pd.DataFrame(rows)


def rank0(d: pd.DataFrame) -> pd.DataFrame:
    g = d.copy()
    g["conf"] = 0.8 * g.pred_iptm + 0.2 * g.pred_ptm
    idx = g.dropna(subset=["conf"]).groupby(["receptor_model_id", "arm", "binder_id", "seed"])["conf"].idxmax()
    return g.loc[idx]


def f2(d: pd.DataFrame) -> pd.DataFrame:
    r0 = rank0(d)
    r0m = r0.groupby(["receptor_model_id", "arm", "binder_id"]).pred_iptm.median()
    rows = []
    dec = d[d.cls == "decoy"].groupby(["receptor_model_id", "arm", "binder_id"]).pred_iptm.median().groupby(["receptor_model_id", "arm"]).max()
    des = d[d.cls == "design"]
    base = {}
    for (m, a, b), g in des.groupby(["receptor_model_id", "arm", "binder_id"]):
        base[(m, a, b)] = (g.pred_iptm.median(), g.pred_ipsae_min.median())
    for (m, a, b), g in des.groupby(["receptor_model_id", "arm", "binder_id"]):
        iq, sq = qs(g.pred_iptm), qs(g.pred_ipsae_min)
        fi, fs = base[(m, "forced", b)]
        rows.append({"cand_id": b, "receptor_model_id": m, "arm": a, "n_structures": len(g), "ipTM_q25": iq[0], "ipTM_med": iq[1], "ipTM_q75": iq[2],
                     "ipSAE_min_q25": sq[0], "ipSAE_min_med": sq[1], "ipSAE_min_q75": sq[2], "ipTM_rank0_seed_median": float(r0m.get((m, a, b), np.nan)),
                     "d_ipTM_vs_forced": iq[1] - fi, "d_ipSAE_min_vs_forced": sq[1] - fs, "max_decoy_median_ipTM_same_arm": float(dec.get((m, a), np.nan)),
                     "ipTM_med_exceeds_max_decoy": bool(iq[1] > dec.get((m, a), np.inf))})
    return pd.DataFrame(rows)


def f3(d: pd.DataFrame) -> pd.DataFrame:
    full = d[d.binder_id.isin(FULL)].groupby(["receptor_model_id", "arm"])[["rec_tm_rmsd_A", "rec_ecd_shift_A", "rec_ecd_rot_deg"]].median()
    rows = []
    for (m, a, b), g in d[d.cls == "design"].groupby(["receptor_model_id", "arm", "binder_id"]):
        fa = full.loc[(m, a)]
        rows.append({"cand_id": b, "receptor_model_id": m, "arm": a, "tm_rmsd_med_A": g.rec_tm_rmsd_A.median(), "ecd_shift_med_A": g.rec_ecd_shift_A.median(), "ecd_rot_med_deg": g.rec_ecd_rot_deg.median(),
                     "core_rmsd_med_A": g.rec_core_rmsd_A.median(), "share_active_like": float(g.active_like.mean()), "full_agonist_tm_rmsd_med_A": fa.rec_tm_rmsd_A,
                     "full_agonist_ecd_shift_med_A": fa.rec_ecd_shift_A, "full_agonist_ecd_rot_med_deg": fa.rec_ecd_rot_deg})
    return pd.DataFrame(rows)


def f7(d: pd.DataFrame) -> pd.DataFrame:
    """Arm-level receptor ranges (all binders of a model and arm): min / median / max of the TMD-core and TM1-7 RMSD, share frame-valid, number receptor-active-like."""
    rows = []
    for (m, a), g in d.groupby(["receptor_model_id", "arm"]):
        r = {"receptor_model_id": m, "arm": a, "n_structures": len(g), "share_frame_valid": float(g.frame_valid.mean()), "n_active_like": int(g.active_like.sum())}
        for name, col in [("core_rmsd_A", "rec_core_rmsd_A"), ("tm_rmsd_A", "rec_tm_rmsd_A"), ("ecd_shift_A", "rec_ecd_shift_A"), ("ecd_rot_deg", "rec_ecd_rot_deg")]:
            r[f"{name}_min"], r[f"{name}_med"], r[f"{name}_max"] = float(g[col].min()), float(g[col].median()), float(g[col].max())
        rows.append(r)
    return pd.DataFrame(rows)


def f4(d: pd.DataFrame) -> pd.DataFrame:
    sh = d.groupby(["receptor_model_id", "arm", "binder_id"]).retained.mean()
    rows = []
    for m in sorted(d.receptor_model_id.unique()):
        for b in sorted(d[d.cls == "design"].binder_id.unique()):
            r = {"cand_id": b, "receptor_model_id": m}
            for a in ARMS:
                r[f"retained_{a}"] = float(sh[(m, a, b)])
            for a in ARMS:
                r[f"partial_agonist_retained_{a}"] = float(sh[(m, a, PARTIAL)])
                r[f"full_agonists_retained_{a}_min"] = float(min(sh[(m, a, f)] for f in FULL))
            rows.append(r)
    return pd.DataFrame(rows)


def f5(cand: pd.DataFrame, review: pd.DataFrame) -> pd.DataFrame:
    keep = ["cand_id", "boltz2_terminal_class", "af2_terminal_class", "6X18_mature_boltz2_pred_iptm", "6X18_mature_af2_multimer_v3_pred_iptm", "6X18_mature_af2_multimer_v3_geom_tip_contact_fraction",
            "6X18_mature_af2_multimer_v3_geom_tip_containment", "6X18_mature_af2_multimer_v3_geom_tip_depth_res1to3_A"]
    rv = review[keep].rename(columns={c: "review_" + c for c in keep if c != "cand_id"})
    t = cand[cand.arm != "forced"].pivot_table(index="cand_id", columns=["receptor_model_id", "arm"], values="label", aggfunc="first")
    t.columns = [f"label_{m}_{a}" for m, a in t.columns]
    fs = cand[cand.arm == "forced"].pivot_table(index="cand_id", columns="receptor_model_id", values="share_retained")
    fs.columns = [f"forced_share_{m}" for m in fs.columns]
    ss = cand[cand.arm == "soft"].pivot_table(index="cand_id", columns="receptor_model_id", values="share_retained")
    ss.columns = [f"soft_share_{m}" for m in ss.columns]
    out = t.join(fs).join(ss).reset_index().merge(rv, on="cand_id", how="left")
    soft_cols = [c for c in out.columns if c.startswith("label_") and c.endswith("_soft")]
    out["soft_labels_agree_across_models"] = out[soft_cols[0]] == out[soft_cols[1]]
    return out


def write(df: pd.DataFrame, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".{name}.tmp"
    df.to_csv(tmp, sep="\t", index=False, float_format="%.4f")
    tmp.replace(out / name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", default=str(ROOT / "reports"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    ap.add_argument("--review", default=str(ROOT / "reports/codex_binding_activation_review_2026-10-16/draft15_evidence.tsv"))
    a = ap.parse_args(argv)
    ind, out = Path(a.in_dir), Path(a.out_dir)
    d = load(ind / "template_dependence_per_structure.tsv")
    cand = pd.read_csv(ind / "template_dependence_candidates.tsv", sep="\t")
    assert len(d) == 3750, len(d)
    write(f1(d, ["receptor_model_id", "arm", "cls"]), out, "template_dependence_followup_F1_class.tsv")
    ctrl = d[d.cls != "design"]
    write(f1(ctrl, ["receptor_model_id", "arm", "cls", "binder_id"]), out, "template_dependence_followup_F1_control_sequence.tsv")
    write(f1(d[d.cls == "design"], ["receptor_model_id", "arm", "binder_id"]), out, "template_dependence_followup_F6_design_criteria.tsv")
    write(f7(d), out, "template_dependence_followup_F7_arm_receptor_range.tsv")
    write(f2(d), out, "template_dependence_followup_F2_iptm.tsv")
    write(f3(d), out, "template_dependence_followup_F3_receptor.tsv")
    write(f4(d), out, "template_dependence_followup_F4_soft_vs_controls.tsv")
    write(f5(cand, pd.read_csv(a.review, sep="\t")), out, "template_dependence_followup_F5_other_predictor.tsv")
    print("wrote F1 (class, control sequence), F2, F3, F4, F5, F6, F7 to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

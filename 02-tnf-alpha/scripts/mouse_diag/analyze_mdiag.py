#!/usr/bin/env python
"""Track 'mouse': collect every finished factor run, apply the PRE-REGISTERED endpoints / decision rules of configs/mouse_diag/plan.yaml and write

  tables/mouse_diag_runs.tsv         one row per prediction replicate (protocol x species x design x sample/model) with the campaign metrics
  tables/mouse_diag_designlevel.tsv  one row per protocol x species x design (mean / worst / best over replicates, PASS calls)
  tables/mouse_diag_summary.tsv      one row per protocol: R, FP, AUC, shifts, human control, mirroring, pose agreement, classification
  tables/mouse_diag_matrix_mouse.tsv / _human.tsv   design x protocol matrix of the design-level mean ipSAE (for the report)

Protocol ids:  B0_cal2_orig (campaign run of 2026-10-07, re-parsed) | B0_s1 / B0_s2 / B0_s3 (this track, baseline seeds) | B0_pool3 (the three seeds pooled as 3 replicates) |
               B1_msa ... B6c (factor runs, seed 1) | A0_cal2_orig, A0_s1 | A1_chtpl | A2_tpl | A3_rec12 | A4_msa | A5_models345 and A5_pool5 (= A0 models 1,2 + A5 models 3,4,5)
Everything is computed from the saved prediction files; nothing is typed in.  usage: analyze_mdiag.py [--no-pose]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
import mdiag_lib as L                       # noqa: E402
import parse_boltz_diag as pbd              # noqa: E402

KEEP = ["protocol", "predictor", "factor", "species", "design_id", "replicate", "ipsae_binder_to_target", "ipsae_target_to_binder", "ipsae_binder_to_target_noNterm",
        "interface_pae_median", "iptm", "binder_plddt_median", "groove_pair", "groove_min_contacts", "target_ca_rmsd_vs_campaign_template", "target_ca_rmsd_vs_prepared", "cif"]
FACTOR_OF = {"mdiag_b0": "B0", "mdiag_b1": "B1", "mdiag_b2": "B2", "mdiag_b3": "B3", "mdiag_b4a": "B4a", "mdiag_b4b": "B4b", "mdiag_b5": "B5", "mdiag_b6a": "B6a", "mdiag_b6b": "B6b", "mdiag_b6c": "B6c",
             "mdiag_a0": "A0", "mdiag_a1": "A1", "mdiag_a2": "A2", "mdiag_a3": "A3", "mdiag_a4": "A4", "mdiag_a5": "A5"}


def short(tag):
    """mdiag_b1_msa -> B1_msa ; mdiag_b0_s2 -> B0_s2"""
    t = tag.replace("mdiag_", "")
    m = re.match(r"([ab]\d[a-z]?)_(.*)", t)
    return f"{m.group(1)[0].upper()}{m.group(1)[1:]}_{m.group(2)}" if m else t


def ingest(setids):
    frames = []
    # ---- Boltz-2: campaign baseline (re-parsed from the saved files) and this track's runs
    runs = [("B0_cal2_orig", f"{PROJ}/validation/cal2")] + [(short(os.path.basename(d)), d) for d in sorted(glob.glob(f"{PROJ}/validation/mouse_diag/mdiag_b*"))]
    for proto, d in runs:
        df = pbd.parse_dir(d, proto)
        if len(df) == 0:
            continue
        df = df[df.design_id.isin(setids)].copy()
        df["replicate"] = df["sample"].astype(int)
        df["predictor"] = "boltz2"
        frames.append(df)
    # ---- AF2: campaign baseline and this track's runs
    a0 = pd.read_csv(f"{PROJ}/tables/af2mm_af2_cal2.tsv", sep="\t")
    a0 = a0[(a0["mode"] == "fused_template") & a0.design_id.isin(setids)].copy()
    a0["protocol"], a0["replicate"], a0["predictor"] = "A0_cal2_orig", a0["model"], "af2"
    frames.append(a0)
    for f in sorted(glob.glob(f"{PROJ}/tables/mouse_diag_af2_mdiag_a*.tsv")):
        if f.endswith("_agg.tsv"):
            continue
        t = os.path.basename(f)[len("mouse_diag_af2_"):-4]
        d = pd.read_csv(f, sep="\t")
        d = d[d.design_id.isin(setids)].copy()
        d["protocol"], d["replicate"], d["predictor"] = short(t), d["model"], "af2"
        frames.append(d)
    out = pd.concat([f for f in frames if len(f)], ignore_index=True, sort=False)
    out["factor"] = out.protocol.str.split("_").str[0]
    return out


def task_hosts():
    """protocol -> compute node(s) that ran it, read from the worker logs (WORKER_START host=..., TASK_START tag=...); the GPU type is a property of the node"""
    out = {}
    for lf in sorted(glob.glob(f"{PROJ}/logs/mdiag_worker_*.out")):
        host = "?"
        for line in open(lf, errors="replace"):
            m = re.match(r"WORKER_START host=(\S+)", line)
            if m:
                host = m.group(1).split(".")[0]
            m = re.match(r"TASK_START .*tag=(\S+) ", line)
            if m:
                out.setdefault(short(m.group(1)), set()).add(host)
    gpu = lambda h: "A100" if h.startswith("r813") else ("RTX3090" if h.startswith("r109") else "?")
    return {k: ",".join(sorted({gpu(h) + ":" + h for h in v})) for k, v in out.items()}


def add_pools(long_df):
    """pooled pseudo-protocols: B0_pool3 = baseline seeds 1-3 as three replicates; A5_pool5 = AF2 models 1,2 (campaign baseline) + 3,4,5 (this track)"""
    extra = []
    ncov = long_df[["protocol", "design_id", "species"]].drop_duplicates().groupby("protocol").size()
    done = lambda p_: ncov.get(p_, 0) >= 28                       # a pool is only built from COMPLETE members (14 designs x 2 species)
    b = long_df[long_df.protocol.isin(["B0_s1", "B0_s2", "B0_s3"])]
    if all(done(p_) for p_ in ("B0_s1", "B0_s2", "B0_s3")):
        e = b.copy(); e["replicate"] = e["protocol"] + "_" + e["replicate"].astype(str); e["protocol"] = "B0_pool3"; e["factor"] = "B0"
        extra.append(e)
    for base_p in sorted({p_[:-3] for p_ in set(long_df.protocol) if re.match(r"^B\d[a-z]?_[a-z0-9_]+_s2$", p_) and p_[:-3] != "B0"}):      # confirmation pools: factor seed 1 + its _s2 and _s3 re-runs
        trio = [base_p, base_p + "_s2", base_p + "_s3"]
        g = long_df[long_df.protocol.isin(trio)]
        if all(done(p_) for p_ in trio):
            e = g.copy(); e["replicate"] = e["protocol"] + "_" + e["replicate"].astype(str); e["protocol"] = base_p + "_pool3"; e["factor"] = base_p.split("_")[0]
            extra.append(e)
    a = long_df[long_df.protocol.isin(["A0_cal2_orig", "A5_models345"])]
    if done("A0_cal2_orig") and done("A5_models345"):
        e = a.copy(); e["protocol"] = "A5_pool5"; e["factor"] = "A5"
        extra.append(e)
    return pd.concat([long_df] + extra, ignore_index=True, sort=False) if extra else long_df


def pose_agreement(long_df):
    """binder CA RMSD between the mouse and the human prediction of the same design/protocol/replicate after superposing the target trimers (mouse renumbered to human
    numbering, C3-aware: minimum over the three cyclic chain relabellings); mean over the replicates present for both species."""
    import gemmi
    sys.path.insert(0, f"{PROJ}/scripts/pilot")
    from compare_species import renumbered_mouse_model
    from trimer_metrics import c3_pose_rmsd
    rows = []
    d = long_df[long_df.cif.notna() & (long_df.protocol.str.endswith("pool3") == False) & (long_df.protocol != "A5_pool5")]
    for (proto, did), g in d.groupby(["protocol", "design_id"]):
        h = g[g.species == "human"].set_index("replicate"); m = g[g.species == "mouse"].set_index("replicate")
        vals = []
        for rep in sorted(set(h.index) & set(m.index), key=str):
            try:
                hm = gemmi.read_structure(f"{PROJ}/{h.loc[rep, 'cif']}")[0]
                mm = renumbered_mouse_model(f"{PROJ}/{m.loc[rep, 'cif']}")
                vals.append(c3_pose_rmsd(hm, mm, ref_chains=("A", "B", "C"))["best_rmsd"])
            except Exception as e:                       # a failed pair is reported as missing, never as 0
                print(f"pose pair failed {proto} {did} {rep}: {e}", file=sys.stderr)
        if vals:
            rows.append(dict(protocol=proto, design_id=did, pose_rmsd_mean=float(np.mean(vals)), pose_rmsd_max=float(np.max(vals)), n_pairs=len(vals)))
    return pd.DataFrame(rows)


def classify(ep, base_ep, seed_rng, shifts_, predictor):
    """pre-registered decision rules (plan.yaml). base_ep: endpoints of the same predictor's baseline; seed_rng: dict of (min,max) of R / FP / AUC over baseline seeds (or None)."""
    reasons = []
    R, FP, AUC = ep["R"], ep["FP"], ep["AUC"]
    R0, FP0, AUC0 = base_ep["R"], base_ep["FP"], base_ep["AUC"]
    d_h = shifts_["d_human_ipsae_binders"]
    if ep.get("human_control_collapse"):                       # addendum 4
        return "DEGRADES_PREDICTOR (human control collapses)", (f"human ipSAE of the 12 human binders {d_h:+.2f}, human PASS {ep['human_pass_binders']}/12 "
                                                               f"(baseline {base_ep['human_pass_binders']}/12); mouse R {R0}->{R}, FP {FP0}->{FP} are uninformative")
    infl = (shifts_["d_mouse_ipsae_neg9"] >= 0.10 and shifts_["d_mouse_ipsae_pos"] >= 0.10) or d_h >= 0.10
    out_rec = True if seed_rng is None else R > seed_rng["R"][1]
    out_fp = True if seed_rng is None else FP < seed_rng["FP"][0]
    if R >= R0 + 1 and FP <= FP0 and AUC >= AUC0 and d_h <= 0.10:
        if out_rec:
            return "IMPROVES_RECOVERY (screen; needs confirmation)", f"R {R0}->{R}, FP {FP0}->{FP}, AUC {AUC0:.2f}->{AUC:.2f}, human control shift {d_h:+.2f}"
        reasons.append(f"R {R0}->{R} lies inside the baseline seed range {seed_rng['R']}")
    if FP <= FP0 - 2 and R >= R0 and d_h <= 0.10:
        if out_fp:
            return "IMPROVES_SPECIFICITY (screen; needs confirmation)", f"FP {FP0}->{FP}, R {R0}->{R}, human control shift {d_h:+.2f}"
        reasons.append(f"FP {FP0}->{FP} lies inside the baseline seed range {seed_rng['FP']}")
    if R >= R0 + 1 and FP > FP0 and (R - R0) / 3.0 >= 2.0 * (FP - FP0) / 9.0 and AUC >= AUC0 and d_h <= 0.10 and not infl:       # addendum 2 (descriptive)
        return "MIXED (not an improvement by the pre-registered rule; confirmation candidate)", f"R {R0}->{R}, FP {FP0}->{FP}, AUC {AUC0:.2f}->{AUC:.2f}, human control shift {d_h:+.2f}"
    if infl:
        return "INFLATES_ALL_SCORES", f"shifts: POS {shifts_['d_mouse_ipsae_pos']:+.2f}, NEG9 {shifts_['d_mouse_ipsae_neg9']:+.2f}, human binders {d_h:+.2f}; R {R0}->{R}, FP {FP0}->{FP}"
    if R < R0 or AUC < AUC0 - 0.15:
        return "DEGRADES", f"R {R0}->{R}, FP {FP0}->{FP}, AUC {AUC0:.2f}->{AUC:.2f}"
    return "NO_DETECTABLE_CHANGE", "; ".join(reasons + [f"R {R0}->{R}, FP {FP0}->{FP}, AUC {AUC0:.2f}->{AUC:.2f}, human control shift {d_h:+.2f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pose", action="store_true")
    a = ap.parse_args()
    S = L.load_set()
    long_df = add_pools(ingest(set(S.design_id)))
    long_df = long_df[[c for c in KEEP if c in long_df.columns]].copy()
    long_df["replicate"] = long_df["replicate"].astype(str)
    agg = L.aggregate(long_df)
    protos = list(dict.fromkeys(agg.protocol))
    eps = {p: L.endpoints(agg, p, S) for p in protos}
    # completeness: a protocol is only analysed when both species cover all 14 designs
    cover = agg.groupby(["protocol", "species"]).design_id.nunique().unstack(fill_value=0)
    pose = None if a.no_pose else pose_agreement(long_df)
    rows = []
    hosts = task_hosts()
    full = lambda p_: p_ in eps and cover.loc[p_].min() == 14 and cover.loc[p_].shape[0] == 2
    base = {"boltz2": eps["B0_s1"] if full("B0_s1") else eps.get("B0_cal2_orig"), "af2": eps.get("A0_cal2_orig")}
    seed_rng = None
    if len([p for p in ("B0_s1", "B0_s2", "B0_s3") if p in eps and cover.loc[p].min() == 14]) >= 2:
        sel = [eps[p] for p in ("B0_s1", "B0_s2", "B0_s3") if p in eps and cover.loc[p].min() == 14]
        seed_rng = {k: (min(e[k] for e in sel), max(e[k] for e in sel)) for k in ("R", "FP", "AUC")}
    for p in protos:
        e = dict(eps[p])
        pred = "boltz2" if p.startswith("B") else "af2"
        b = base[pred]
        is_pool = p.endswith("_pool3") and p != "B0_pool3"
        m_seed = re.match(r"^B\d[a-z]?_[a-z0-9_]+_s([23])$", p)
        is_seedrun = bool(m_seed) and not p.startswith("B0_") and not p.endswith("_a100")
        is_multi = p == "B5_ds5"                                                      # 5 samples are averaged inside one run: judged against the pooled 3-seed baseline (also an average), not against single-sample seeds
        if (is_pool or is_multi) and eps.get("B0_pool3") and full("B0_pool3"):
            b = eps["B0_pool3"]                                                        # pooled confirmation is judged against the pooled baseline (3 seeds)
        elif is_seedrun and f"B0_s{m_seed.group(1)}" in eps and full(f"B0_s{m_seed.group(1)}"):
            b = eps[f"B0_s{m_seed.group(1)}"]                                          # a confirmation seed is compared with the baseline of the SAME seed
        e["predictor"], e["factor"] = pred, p.split("_")[0]
        e["gpu_nodes"] = hosts.get(p, "campaign run (RTX3090 nodes)" if p.endswith("_cal2_orig") else "")
        e["n_mouse_covered"], e["n_human_covered"] = int(cover.loc[p].get("mouse", 0)), int(cover.loc[p].get("human", 0))
        e["mean_replicates_per_design"] = float(agg[agg.protocol == p].n_rep.mean())
        sh = L.shifts(e, b) if b else {}
        e.update(sh)
        hp, bp = e.get("human_pass_binders"), (b or {}).get("human_pass_binders")
        e["human_control_collapse"] = bool(b and hp is not None and bp is not None and ((sh["d_human_ipsae_binders"] <= -0.15) or (hp <= bp - 4)))
        if pose is not None:
            pp = pose[pose.protocol == p].merge(S[["design_id", "role"]], on="design_id")
            for role in ("POS", "NEG9", "DECOY"):
                v = pp[pp.role == role].pose_rmsd_mean
                e[f"pose_rmsd_{role}"] = float(v.mean()) if len(v) else float("nan")
            e["pose_rmsd_NEG9_median"] = float(pp[pp.role == "NEG9"].pose_rmsd_mean.median()) if (pp.role == "NEG9").any() else float("nan")
            # fraction of designs whose mouse pose = human pose (binder RMSD <= 4 A after target superposition)
            e["pose_same_fraction"] = float((pp.pose_rmsd_mean <= 4.0).mean()) if len(pp) else float("nan")
        complete = e["n_mouse_covered"] == 14 and e["n_human_covered"] == 14
        if p == "A5_models345":
            e["classification"], e["reason"] = "EXTRA_MODELS", "AF2 models 3-5 instead of 1,2 (extra, not an assigned factor); pooled with A0 as A5_pool5; models 3-5 are weaker on the human binders than models 1,2"
        elif p.endswith("_a100"):
            e["classification"], e["reason"] = "CONTROL_ARCH", "same inputs and seed as the baseline, run on an A100 node: measures GPU-architecture noise"
        elif p in ("B0_cal2_orig", "A0_cal2_orig"):
            e["classification"], e["reason"] = "BASELINE", "campaign run of 2026-10-07 re-parsed from the saved files"
        elif is_seedrun and complete:
            e["classification"], e["reason"] = "CONFIRMATION_SEED", f"extra seed {m_seed.group(1)} of a screened factor; shifts relative to the baseline of the same seed"
        elif is_pool and complete:
            if not (eps.get("B0_pool3") and full("B0_pool3")):
                e["classification"], e["reason"] = "PENDING", "pooled baseline (3 seeds) incomplete"
            else:
                lab, why = classify(e, b, None, sh, pred)
                if lab.startswith("IMPROVES_RECOVERY"):
                    lab = "CONFIRMED_IMPROVES_RECOVERY (pooled 3 seeds)"
                elif lab.startswith("IMPROVES_SPECIFICITY"):
                    lab = "CONFIRMED_IMPROVES_SPECIFICITY (pooled 3 seeds)"
                elif lab.startswith("MIXED"):
                    lab = "CONFIRMATION_MIXED (pooled 3 seeds)"
                else:
                    lab = "NOT_CONFIRMED (" + lab.split(" (")[0] + ", pooled 3 seeds)"
                e["classification"], e["reason"] = lab, why
        elif p in ("B0_s1", "B0_s2", "B0_s3", "B0_pool3", "A0_s1", "A5_pool5") or not complete:
            e["classification"], e["reason"] = ("REFERENCE" if complete else "INCOMPLETE"), (("AF2 seed 1 of the baseline: identical to seed 0 (the AF2 seed is inert)" if p == "A0_s1" else "baseline seed / pooled reference") if complete else f"mouse {e['n_mouse_covered']}/14, human {e['n_human_covered']}/14 designs")
        elif b is not None:
            if pred == "boltz2" and seed_rng is None:
                e["classification"], e["reason"] = "PENDING", "baseline seeds incomplete"
            else:
                e["classification"], e["reason"] = classify(e, b, (seed_rng if pred == "boltz2" and not is_multi else None), sh, pred)
                if is_multi:
                    e["reason"] += "; judged against B0_pool3 (mean of 3 seeds), mean over 5 samples per design"
        rows.append(e)
    summ = pd.DataFrame(rows)
    first = ["protocol", "predictor", "factor", "classification", "reason", "n_mouse_covered", "n_human_covered", "mean_replicates_per_design", "R", "FP", "FP_decoy", "J", "SEP", "AUC", "AUC_p_perm", "AUC_ipae",
             "AUC_withdecoys", "R_all", "FP_all", "R_any", "FP_any", "mouse_ipsae_pos", "mouse_ipsae_neg9", "mouse_ipsae_decoy", "d_mouse_ipsae_pos", "d_mouse_ipsae_neg9", "d_mouse_ipsae_decoy",
             "mouse_ipae_pos", "mouse_ipae_neg9", "mouse_ipsae_pos_worst", "mouse_ipsae_neg9_worst", "human_pass_binders", "human_pass_decoys", "human_ipsae_binders", "human_ipsae_decoys",
             "d_human_ipsae_binders", "d_human_ipsae_decoys", "human_AUC_binders_vs_decoys", "spearman_mouse_vs_human", "n_neg_informative", "AUC_informative_neg", "FP_informative_neg"]
    cols = [c for c in first if c in summ.columns] + [c for c in summ.columns if c not in first]
    summ = summ[cols]
    out = lambda n: f"{PROJ}/tables/{n}"

    def w(df, name):
        tmp = out(name) + f".tmp{os.getpid()}"
        df.to_csv(tmp, sep="\t", index=False, float_format="%.4f")
        os.replace(tmp, out(name))

    w(long_df, "mouse_diag_runs.tsv")
    dl = agg.merge(S[["design_id", "role"]], on="design_id")
    w(dl, "mouse_diag_designlevel.tsv")
    w(summ, "mouse_diag_summary.tsv")
    for sp in ("mouse", "human"):
        mt = dl[dl.species == sp].pivot_table(index="design_id", columns="protocol", values="ipsae_mean")
        mt = S[["design_id", "role"]].merge(mt, left_on="design_id", right_index=True, how="left")
        w(mt, f"mouse_diag_matrix_{sp}.tsv")
    if pose is not None:
        w(pose, "mouse_diag_pose_agreement.tsv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 70)
    print(summ[["protocol", "classification", "n_mouse_covered", "n_human_covered", "R", "FP", "AUC", "d_mouse_ipsae_pos", "d_mouse_ipsae_neg9", "d_human_ipsae_binders", "human_pass_binders"]].to_string(index=False))


if __name__ == "__main__":
    main()

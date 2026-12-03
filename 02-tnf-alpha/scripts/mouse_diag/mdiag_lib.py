#!/usr/bin/env python
"""Track 'mouse': shared analysis helpers (design-level aggregation, pre-registered endpoints). No plotting, no I/O side effects.

Pre-registered rules (configs/mouse_diag/plan.yaml, written before any factor run):
  design-level score  = mean over the replicates of one design/species/protocol (AF2: models; Boltz-2: diffusion samples; single-sample Boltz: the one run)
  PASS (primary)      = mean ipSAE >= 0.50 AND mean interface PAE (median over CB-CB<=8 A pairs, per replicate) <= 8.0 A
  PASS_ALL (robust)   = every replicate has ipSAE >= 0.50 and interface PAE <= 8.0 A
  PASS_ANY (lenient)  = at least one replicate passes   (diagnostic only; 'best run' is not used for any decision)
  recovery R          = POS designs (3) that PASS on MOUSE;  false positives FP = NEG9 designs (9) that PASS on MOUSE
  AUC                 = P(score_pos > score_neg) + 0.5 P(tie), score = design-level mean ipSAE, 3 POS vs 9 NEG9 (anecdotal: n = 3 x 9);
                        exact one-sided permutation p over all C(12,3) = 220 labelings
"""
import itertools
import math

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
IPSAE_MIN = 0.50
IPAE_MAX = 8.0


def load_set():
    return pd.read_csv(f"{PROJ}/tables/mouse_diag_set.tsv", sep="\t")


def aggregate(long_df):
    """long_df columns: protocol, species, design_id, ipsae_binder_to_target, interface_pae_median (+ any replicate id).
    Returns one row per (protocol, species, design_id)."""
    d = long_df.copy()
    d["ipsae"] = pd.to_numeric(d["ipsae_binder_to_target"], errors="coerce")
    d["ipae"] = pd.to_numeric(d["interface_pae_median"], errors="coerce").fillna(np.inf)   # no interface pairs -> fails the PAE criterion
    d = d[d["ipsae"].notna()]
    d["rep_pass"] = (d["ipsae"] >= IPSAE_MIN) & (d["ipae"] <= IPAE_MAX)
    g = d.groupby(["protocol", "species", "design_id"], sort=False)
    out = g.agg(n_rep=("ipsae", "size"), ipsae_mean=("ipsae", "mean"), ipsae_min=("ipsae", "min"), ipsae_max=("ipsae", "max"),
                ipae_mean=("ipae", "mean"), ipae_max=("ipae", "max"), ipae_min=("ipae", "min"),
                rep_pass_n=("rep_pass", "sum")).reset_index()
    out["pass_mean"] = (out.ipsae_mean >= IPSAE_MIN) & (out.ipae_mean <= IPAE_MAX)
    out["pass_all"] = out.rep_pass_n == out.n_rep
    out["pass_any"] = out.rep_pass_n >= 1
    return out


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = 0.0
    for p in pos:
        s += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return s / (len(pos) * len(neg))


def perm_p_auc(pos, neg):
    """exact one-sided permutation p-value of AUC >= observed under random assignment of the 'positive' label to len(pos) of the pooled designs"""
    pos, neg = list(map(float, pos)), list(map(float, neg))
    allv = pos + neg
    n, k = len(allv), len(pos)
    obs = auc(pos, neg)
    cnt = tot = 0
    for idx in itertools.combinations(range(n), k):
        sel = set(idx)
        a = auc([allv[i] for i in idx], [allv[i] for i in range(n) if i not in sel])
        tot += 1
        cnt += int(a >= obs - 1e-12)
    return cnt / tot


def spearman(x, y):
    x, y = pd.Series(x, dtype=float), pd.Series(y, dtype=float)
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return float("nan")
    return float(x.rank().corr(y.rank()))


def endpoints(agg, protocol, set_df, passcol="pass_mean"):
    """pre-registered endpoints of ONE protocol (agg is the output of aggregate for all protocols)"""
    a = agg[agg.protocol == protocol].merge(set_df[["design_id", "role", "mouse_label_informativeness", "family_of_positives"]], on="design_id", how="inner")
    res = dict(protocol=protocol)
    m = a[a.species == "mouse"]
    h = a[a.species == "human"]
    pos, neg, dec = m[m.role == "POS"], m[m.role == "NEG9"], m[m.role == "DECOY"]
    res["n_mouse_designs"] = len(m)
    res["mouse_n_pos"], res["mouse_n_neg9"], res["mouse_n_decoy"] = len(pos), len(neg), len(dec)
    res["R"] = int(pos[passcol].sum()) if len(pos) else None
    res["FP"] = int(neg[passcol].sum()) if len(neg) else None
    res["FP_decoy"] = int(dec[passcol].sum()) if len(dec) else None
    res["J"] = (res["R"] / 3.0 - res["FP"] / 9.0) if (res["R"] is not None and res["FP"] is not None) else float("nan")      # Youden J = recovery rate - false-positive rate
    res["R_all"] = int(pos["pass_all"].sum()) if len(pos) else None
    res["FP_all"] = int(neg["pass_all"].sum()) if len(neg) else None
    res["R_any"] = int(pos["pass_any"].sum()) if len(pos) else None
    res["FP_any"] = int(neg["pass_any"].sum()) if len(neg) else None
    res["AUC"] = auc(pos.ipsae_mean, neg.ipsae_mean) if len(pos) and len(neg) else float("nan")
    res["AUC_p_perm"] = perm_p_auc(pos.ipsae_mean, neg.ipsae_mean) if len(pos) == 3 and len(neg) == 9 else float("nan")
    res["AUC_ipae"] = auc(-pos.ipae_mean.replace(np.inf, 99), -neg.ipae_mean.replace(np.inf, 99)) if len(pos) and len(neg) else float("nan")
    res["AUC_withdecoys"] = auc(pos.ipsae_mean, pd.concat([neg, dec]).ipsae_mean) if len(pos) and len(neg) else float("nan")
    inf = neg[neg.mouse_label_informativeness.isin(["informative", "borderline"])]
    res["n_neg_informative"] = len(inf)
    res["AUC_informative_neg"] = auc(pos.ipsae_mean, inf.ipsae_mean) if len(pos) and len(inf) else float("nan")
    res["FP_informative_neg"] = int(inf[passcol].sum()) if len(inf) else None
    infam, outfam = neg[neg.family_of_positives], neg[~neg.family_of_positives]              # addendum 3 (descriptive)
    res["n_neg_infamily"], res["n_neg_outfamily"] = len(infam), len(outfam)
    res["AUC_infamily"] = auc(pos.ipsae_mean, infam.ipsae_mean) if len(pos) and len(infam) else float("nan")
    res["FP_infamily"] = int(infam[passcol].sum()) if len(infam) else None
    res["FP_outfamily"] = int(outfam[passcol].sum()) if len(outfam) else None
    res["mouse_ipsae_outfamily"] = float(outfam.ipsae_mean.mean()) if len(outfam) else float("nan")
    res["mouse_ipsae_pos"] = float(pos.ipsae_mean.mean()) if len(pos) else float("nan")
    res["mouse_ipsae_neg9"] = float(neg.ipsae_mean.mean()) if len(neg) else float("nan")
    res["mouse_ipsae_decoy"] = float(dec.ipsae_mean.mean()) if len(dec) else float("nan")
    res["mouse_ipae_pos"] = float(pos.ipae_mean.replace(np.inf, np.nan).mean()) if len(pos) else float("nan")
    res["mouse_ipae_neg9"] = float(neg.ipae_mean.replace(np.inf, np.nan).mean()) if len(neg) else float("nan")
    res["SEP"] = res["mouse_ipsae_pos"] - res["mouse_ipsae_neg9"]                      # mean ipSAE POS minus mean ipSAE NEG9: one continuous index of separation (descriptive)
    res["mouse_ipsae_pos_worst"] = float(pos.ipsae_min.mean()) if len(pos) else float("nan")
    res["mouse_ipsae_neg9_worst"] = float(neg.ipsae_min.mean()) if len(neg) else float("nan")
    # human control: all 12 are experimental human binders, the 2 decoys are human non-binders
    hb = h[h.role.isin(["POS", "NEG9"])]
    hd = h[h.role == "DECOY"]
    res["n_human_binders"], res["n_human_decoys"] = len(hb), len(hd)
    res["human_pass_binders"] = int(hb[passcol].sum()) if len(hb) else None
    res["human_pass_decoys"] = int(hd[passcol].sum()) if len(hd) else None
    res["human_ipsae_binders"] = float(hb.ipsae_mean.mean()) if len(hb) else float("nan")
    res["human_ipsae_decoys"] = float(hd.ipsae_mean.mean()) if len(hd) else float("nan")
    res["human_AUC_binders_vs_decoys"] = auc(hb.ipsae_mean, hd.ipsae_mean) if len(hb) and len(hd) else float("nan")
    # species mirroring: how much of the mouse score is just the human score of the same sequence
    j = m.merge(h, on="design_id", suffixes=("_m", "_h"))
    res["spearman_mouse_vs_human"] = spearman(j.ipsae_mean_m, j.ipsae_mean_h) if len(j) >= 6 else float("nan")
    res["n_pairs_mouse_human"] = len(j)
    return res


def shifts(ep, base):
    """score shifts of a protocol relative to the baseline endpoints (both dicts from endpoints())"""
    out = {}
    for k in ("mouse_ipsae_pos", "mouse_ipsae_neg9", "mouse_ipsae_decoy", "human_ipsae_binders", "human_ipsae_decoys"):
        out["d_" + k] = ep[k] - base[k]
    return out

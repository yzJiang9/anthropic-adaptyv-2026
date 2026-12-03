#!/usr/bin/env python
"""Track 'mouse': how much of the public mouse label is explained by HUMAN affinity (a confound of the diagnostic set) versus by any computed score?

All numbers come from saved tables: tables/mouse_diag_set.tsv (experimental human KD from Adaptyv = final_kd_nM, Twist human KD, mouse KD) and the design-level
scores of tables/mouse_diag_designlevel.tsv. Descriptive only (n = 3 positives from ONE family); nothing here decides a protocol.
Writes tables/mouse_diag_label_confound.tsv and prints it.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mdiag_lib as L  # noqa: E402

PROJ = L.PROJ


def main():
    S = L.load_set()
    dl = pd.read_csv(f"{PROJ}/tables/mouse_diag_designlevel.tsv", sep="\t")
    pos, neg = S[S.role == "POS"], S[S.role == "NEG9"]
    nin = neg[neg.family_of_positives]
    rows = []

    def add(name, p, n, note=""):
        rows.append(dict(descriptor=name, n_pos=len(p), n_neg=len(n), AUC=L.auc(p, n), perm_p=L.perm_p_auc(p, n) if len(p) == 3 and len(n) == 9 else float("nan"), note=note))

    # experimental human affinity: lower KD = more likely to be a mouse binder  -> score = -log10(KD)
    sc = lambda d, col: -np.log10(d[col].astype(float))
    add("experimental human KD, Adaptyv (lower = positive)", sc(pos, "final_kd_nM"), sc(neg, "final_kd_nM"), "label-confound reference, not a predictor")
    rows.append(dict(descriptor="  same, POS vs the 5 NEG9 of the positives' own family", n_pos=3, n_neg=len(nin), AUC=L.auc(sc(pos, "final_kd_nM"), sc(nin, "final_kd_nM")), perm_p=float("nan"), note="all 5 are weak human binders (97-1399 nM)"))
    tw = lambda d: d.twist_best_human_kd_nM
    pn = neg[neg.twist_best_human_kd_nM.notna()]
    add("experimental human KD, Twist (the mouse platform; non-hits excluded)", sc(pos, "twist_best_human_kd_nM"), sc(pn, "twist_best_human_kd_nM"), f"{len(neg) - len(pn)} of 9 NEG9 are not Twist human hits and are excluded")
    # computed scores of this track (baselines): same POS vs NEG9 split
    for proto, sp, name in (("B0_cal2_orig", "human", "Boltz-2 human ipSAE (campaign run)"), ("B0_cal2_orig", "mouse", "Boltz-2 mouse ipSAE (campaign run)"),
                            ("A0_cal2_orig", "human", "AF2 human ipSAE (mean of models 1,2)"), ("A0_cal2_orig", "mouse", "AF2 mouse ipSAE (mean of models 1,2)")):
        d = dl[(dl.protocol == proto) & (dl.species == sp)].set_index("design_id")
        add(name, d.loc[pos.design_id].ipsae_mean, d.loc[neg.design_id].ipsae_mean)
    h = dl[(dl.protocol == "B0_cal2_orig") & (dl.species == "human")].set_index("design_id").ipsae_mean
    m = dl[(dl.protocol == "B0_cal2_orig") & (dl.species == "mouse")].set_index("design_id").ipsae_mean
    mn = pd.concat([h, m], axis=1, keys=["h", "m"]).min(axis=1)
    add("Boltz-2 min(human, mouse) ipSAE (campaign cross-species bottleneck)", mn.loc[pos.design_id], mn.loc[neg.design_id])
    # do computed scores track experimental affinity at all?  Spearman over the 12 human binders
    b = S[S.role.isin(["POS", "NEG9"])].set_index("design_id")
    for proto, sp, name in (("B0_cal2_orig", "human", "Boltz-2 human ipSAE"), ("A0_cal2_orig", "human", "AF2 human ipSAE")):
        d = dl[(dl.protocol == proto) & (dl.species == sp)].set_index("design_id").ipsae_mean
        rho = L.spearman(-np.log10(b.final_kd_nM.astype(float)), d.loc[b.index])
        rows.append(dict(descriptor=f"Spearman rho: -log10(human KD, Adaptyv) vs {name} (12 human binders)", n_pos=12, n_neg=0, AUC=float("nan"), perm_p=float("nan"), note=f"rho = {rho:.2f}"))
    out = pd.DataFrame(rows)
    tmp = f"{PROJ}/tables/mouse_diag_label_confound.tsv.tmp{os.getpid()}"
    out.to_csv(tmp, sep="\t", index=False, float_format="%.4f")
    os.replace(tmp, f"{PROJ}/tables/mouse_diag_label_confound.tsv")
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

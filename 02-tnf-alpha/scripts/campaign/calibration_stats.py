#!/usr/bin/env python
"""Calibration statistics of AF2-multimer (fused_template) and Boltz-2 on the public TNF sequences of tables/cal2_designs.tsv (12 experimental binders, 16 expressed non-binders;
3 of the binders also bind mouse TNF, 9 do not). Recomputed from tables/af2mm_af2_cal2.tsv and tables/cal2_predictions.tsv; writes tables/calibration_summary.tsv.
Small n (4 independent sequence clusters among the positives): descriptive only, never a calibrated threshold.
"""
import numpy as np, pandas as pd
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"

def auc(pos, neg):
    pos, neg = np.array(pos, float), np.array(neg, float)
    if len(pos) == 0 or len(neg) == 0: return np.nan
    return sum(1.0 if x > y else (0.5 if x == y else 0.0) for x in pos for y in neg) / (len(pos) * len(neg))

def main():
    c = pd.read_csv(f"{PROJ}/tables/cal2_designs.tsv", sep="\t").set_index("design_id")
    af = pd.read_csv(f"{PROJ}/tables/af2mm_af2_cal2.tsv", sep="\t").drop_duplicates("prediction", keep="last")
    af = af[af["mode"] == "fused_template"]
    bz = pd.read_csv(f"{PROJ}/tables/cal2_predictions.tsv", sep="\t")
    rows = []
    def add(model, species, metric, score_pos, score_neg, label):
        rows.append(dict(model=model, species=species, positives=label[0], negatives=label[1], n_pos=len(score_pos), n_neg=len(score_neg), auc=round(auc(score_pos, score_neg), 3)))
    out = {}
    for sp in ("human", "mouse"):
        a = af[af.species == sp].groupby("design_id").agg(ipsae_max=("ipsae_binder_to_target", "max"), ipsae_min=("ipsae_binder_to_target", "min"), ipae=("interface_pae_median", "mean"))
        b = bz[bz.species == sp].groupby("design_id").agg(ipsae=("ipsae_binder_to_target", "max"), ipae=("interface_pae_median", "min"))
        out[sp] = (a, b)
    lab = c.label; mc = c.mouse_call
    sets = {"human": (lab[lab == "binder"].index, lab[lab == "non_binder"].index, ("human binders (12)", "non-binders (16)")),
            "mouse": (mc[mc == "binder"].index, mc[(lab == "binder") & (mc == "non_binder")].index, ("mouse binders (3)", "human binders that do not bind mouse (9)"))}
    for sp, (pos, neg, labels) in sets.items():
        a, b = out[sp]
        for name, df, col in (("AF2 ipSAE max of 2 models", a, "ipsae_max"), ("AF2 ipSAE worst of 2 models", a, "ipsae_min"), ("Boltz-2 ipSAE", b, "ipsae")):
            p = df.reindex(pos)[col].dropna(); n = df.reindex(neg)[col].dropna()
            add(name, sp, col, p.values, n.values, labels)
            for thr in (0.5, 0.7):
                rows.append(dict(model=name, species=sp, positives=labels[0], negatives=labels[1], n_pos=len(p), n_neg=len(n), rule=f"ipSAE>={thr}", pos_detected=int((p >= thr).sum()), neg_flagged=int((n >= thr).sum())))
        # strict rule with interface PAE
        if sp == "human":
            p = a.reindex(pos).dropna(); n = a.reindex(neg).dropna()
            rows.append(dict(model="AF2 strict rule", species=sp, positives=labels[0], negatives=labels[1], n_pos=len(p), n_neg=len(n), rule="ipSAE max>=0.70 and mean iPAE<=6",
                             pos_detected=int(((p.ipsae_max >= 0.7) & (p.ipae <= 6)).sum()), neg_flagged=int(((n.ipsae_max >= 0.7) & (n.ipae <= 6)).sum())))
    df = pd.DataFrame(rows); df.to_csv(f"{PROJ}/tables/calibration_summary.tsv", sep="\t", index=False)
    pd.set_option("display.width", 220); print(df.fillna("").to_string(index=False))
    # per-sequence table for the report
    keep = []
    for d in c.index:
        r = dict(design_id=d, label=c.at[d, "label"], mouse_call=c.at[d, "mouse_call"], human_kd_nM=c.at[d, "final_kd_nM"], mouse_kd_nM=c.at[d, "mouse_kd_nM"], cluster=str(c.at[d, "cluster_id"])[-6:])
        for sp in ("human", "mouse"):
            a, b = out[sp]
            r[f"af2_{sp[0]}_min"] = a.ipsae_min.get(d, np.nan); r[f"af2_{sp[0]}_max"] = a.ipsae_max.get(d, np.nan); r[f"af2_{sp[0]}_ipae"] = a.ipae.get(d, np.nan); r[f"boltz_{sp[0]}"] = b.ipsae.get(d, np.nan)
        keep.append(r)
    pd.DataFrame(keep).to_csv(f"{PROJ}/tables/calibration_per_sequence.tsv", sep="\t", index=False)

if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Join AF2-multimer (fused_template) aggregates with Boltz-2 results per design and list the designs by consensus (min over models/species).
usage: af2_summary.py [--top 30] [--min-af2 0.25]
"""
import argparse, glob
import pandas as pd
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"

def load():
    fr = [pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_af2_*_agg.tsv")) if "cal1" not in f and "neg1" not in f and "cal2" not in f]
    a = pd.concat(fr, ignore_index=True).drop_duplicates(["design_id", "species", "mode"], keep="last")
    a = a[a.design_id.str.startswith("tnf_")]                       # calibration sequences (cal_*) are never candidates
    h = a[a.species == "human"].set_index("design_id"); m = a[a.species == "mouse"].set_index("design_id")
    t = pd.DataFrame(index=sorted(set(a.design_id)))
    for lab, d in (("h", h), ("m", m)):
        t[f"af2_{lab}_max"] = d.ipsae_binder_to_target_max; t[f"af2_{lab}_mean"] = d.ipsae_binder_to_target_mean
        t[f"af2_{lab}_ipae"] = d.interface_pae_median_mean; t[f"af2_{lab}_iptm"] = d.iptm_mean
    p = pd.concat([pd.read_csv(f, sep="\t") for f in glob.glob(f"{PROJ}/tables/*_predictions.tsv") if "cal1" not in f and "seed" not in f]).drop_duplicates("prediction")
    b = p.pivot_table(index="design_id", columns="species", values="ipsae_binder_to_target", aggfunc="max")
    bp = p.pivot_table(index="design_id", columns="species", values="interface_pae_median", aggfunc="min")
    t["boltz_h"] = b.human.reindex(t.index); t["boltz_m"] = b.mouse.reindex(t.index); t["boltz_ipae_h"] = bp.human.reindex(t.index); t["boltz_ipae_m"] = bp.mouse.reindex(t.index)
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t").set_index("design_id")
    t["gen"] = reg.generator.reindex(t.index).str.slice(0, 6); t["parent"] = reg.parent_id.reindex(t.index).str.slice(4, 10); t["epi"] = reg.epitope_id.reindex(t.index).str.slice(0, 2)
    t["af2_bott"] = t[["af2_h_max", "af2_m_max"]].min(axis=1, skipna=False); t["boltz_bott"] = t[["boltz_h", "boltz_m"]].min(axis=1, skipna=False)
    t["consensus"] = t[["af2_bott", "boltz_bott"]].min(axis=1, skipna=False)
    return t

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--top", type=int, default=30); ap.add_argument("--min-af2", type=float, default=0.25); a = ap.parse_args()
    t = load(); pd.set_option("display.width", 250)
    ok = t[t.af2_bott >= a.min_af2]
    print(f"{len(t)} designs with AF2 results (both species measured: {t.af2_bott.notna().sum()}); AF2 both >= {a.min_af2}: {len(ok)}; AF2 human >= {a.min_af2}: {(t.af2_h_max >= a.min_af2).sum()}; AF2 mouse >= {a.min_af2}: {(t.af2_m_max >= a.min_af2).sum()}")
    print(t.sort_values("consensus", ascending=False).head(a.top).round(2).to_string())

#!/usr/bin/env python
"""D2 step 5(iii): paired comparisons variant vs parent for the independent families (I6).

Writes tables/paired_comparisons_indep.tsv, one row per (variant, parent).

TWO verdict columns, both fixed before the panel pH results were read:

`verdict_prereg` - the PRE-REGISTERED criterion, reports/selection_rules_v4.md section 3, UNCHANGED:
    improvement requires ALL of
      * median dP_off over the matched pairs >= max(0.30, 2 x noise_floor)
        noise_floor = parent's row in tables/ph_noise_floor_v3.tsv
        (= max(SD of P_off over its independent main clusters, largest |dP| between technical duplicates))
      * >= 75 % of the matched pairs positive
      * fold check: free binder monomer (ESMFold) vs complex binder CA RMSD <= 1.5 A
      * neutral binding not decreased: AF2 worst-model ipSAE >= parent - 0.05 and >= 0.65;
        Boltz human median >= parent - 0.10
      * >= 4 matched clusters
    NOTE (coordinator addendum A6, 2026-10-10T03:32:09Z, written before any panel pH result was read):
    the measured noise floors (ce86 0.6638, daad 1.0140 kcal/mol) put this threshold at 1.33 / 2.03
    kcal/mol, ABOVE the physical single-site ceiling of 0.60 kcal/mol at pKa_free 6.3
    (design_strategy_v4.md section 1).  No single-site variant can pass it.  That is ARITHMETIC,
    not a mechanistic conclusion.  The threshold is NOT changed.

`verdict_paired_exploratory` - the exploratory criterion of addendum A6, applied exactly as written there:
    matched pairs M = same predictor family, same model/seed source label, same structure preparation,
    both clusters main-eligible; d_s = P_off(variant,s) - P_off(parent,s).
      gain_exploratory : median(d) >= +0.30 AND >= 75 % of pairs d > 0 AND the 95 % bootstrap interval
                         of median(d) (10000 resamples of the pairs, seed 1) excludes 0 AND each
                         predictor family has median(d) > 0 AND neutral binding not decreased AND fold ok
      loss_exploratory : median(d) <= -0.30 AND >= 75 % of pairs d < 0 AND bootstrap interval excludes 0
      no_distinguishable_change : otherwise
      insufficient_pairs : fewer than 4 matched pairs or fewer than 2 predictor families
    It may ONLY be used descriptively ("a distinguishable change was / was not observed"), never as
    "improvement" or "a switch was designed", and never for list ordering.

Also reported per A6 item 4: the full list of per-pair d values, the per-family medians, and the
original vs relaxed/rebuilt sign-flip rate of the variant (structure-preparation noise).

usage: indep_paired.py [--panel tables/redesign_candidates_indep.tsv] [--out tables/paired_comparisons_indep.tsv]
                       [--tags rd4ind,zseed2rd4ind,...] [--boot 10000] [--boot-seed 1]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/redesign")
sys.path.insert(0, f"{PROJ}/scripts/quality")
import indep_common as ic                                  # noqa: E402
import structure_index as si                               # noqa: E402

PH_CLUSTERS = f"{PROJ}/tables/ph_clusters_v3.tsv"
PH_NOISE = f"{PROJ}/tables/ph_noise_floor_v3.tsv"
PH_PAIRS = f"{PROJ}/tables/ph_multiconf_pairs_v3.tsv"
PH_MECH = f"{PROJ}/tables/ph_mechanism_v3.tsv"
ESM_DIR = f"{PROJ}/work/redesign/indep/esm"
MATCH_KEY = ["family", "primary_source", "prep"]
SINGLE_SITE_CEILING = 0.60          # design_strategy_v4.md section 1, pKa_free 6.3


def boltz_rows(tags):
    """Boltz-2 ipSAE per (design, species, seed); tags restrict to this round's prediction batches."""
    out = []
    for t in tags:
        f = f"{PROJ}/tables/{t}_predictions.tsv"
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, sep="\t", low_memory=False)
        m = re.search(r"zseed(\d+)", t)
        d["seed"] = int(m.group(1)) if m else 1
        d["tag"] = t
        out.append(d[["design_id", "species", "seed", "tag", "ipsae_binder_to_target",
                      "interface_pae_median"]])
    if not out:
        return pd.DataFrame(columns=["design_id", "species", "seed", "tag",
                                     "ipsae_binder_to_target", "interface_pae_median"])
    d = pd.concat(out, ignore_index=True, sort=False)
    return d[d.design_id.astype(str).str.startswith("tnf_")]


def esm_monomer(did):
    p = f"{ESM_DIR}/{did}.pdb"
    if os.path.exists(p):
        return p
    hits = sorted(glob.glob(f"{PROJ}/novelty/*/work/esm/{did}.pdb"))
    return hits[0] if hits else ""


def fold_rmsd(did, species="human"):
    """free binder monomer (ESMFold) vs the complex binder chain: CA RMSD, worst over the AF2 models"""
    mono = esm_monomer(did)
    if not mono:
        return None, None, ""
    m = ic.read_model(mono)
    E = ic.ca_coords(m, [c.name for c in m][0])
    vals = []
    for s in si.af2_for([did], (species,)):
        if not s["canonical"] or not s["exists"]:
            continue
        A = ic.ca_coords(ic.read_model(s["path"]), "Z")
        common = sorted(set(E) & set(A))
        if len(common) >= 20:
            vals.append(ic.kabsch_rmsd(np.array([E[i] for i in common]),
                                       np.array([A[i] for i in common])))
    if not vals:
        return None, None, os.path.relpath(mono, PROJ)
    return round(min(vals), 3), round(max(vals), 3), os.path.relpath(mono, PROJ)


def boot_median_ci(d, n_boot, seed, lo=2.5, hi=97.5):
    """percentile bootstrap CI of the median, resampling the PAIRS (A6: 10000 resamples, seed 1)"""
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    meds = np.median(d[idx], axis=1)
    return float(np.percentile(meds, lo)), float(np.percentile(meds, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=f"{PROJ}/tables/redesign_candidates_indep.tsv")
    ap.add_argument("--out", default=f"{PROJ}/tables/paired_comparisons_indep.tsv")
    ap.add_argument("--tags", default=("rd4ind,zseed2rd4ind,zseed3rd4ind,zseed4rd4ind,zseed5rd4ind,"
                                       "zseed6rd4ind,zseed4rd4ind_p1,zseed5rd4ind_p1,zseed6rd4ind_p1"))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=1)
    a = ap.parse_args()
    tags = [t for t in a.tags.split(",") if t]
    if not os.path.exists(a.panel):
        raise SystemExit(f"panel table {a.panel} missing")
    pan = pd.read_csv(a.panel, sep="\t", dtype=str)
    var = pan[pan.role.astype(str) != "parent"].copy()
    ids = sorted(set(pan.design_id) | set(pan.parent_id.dropna()))

    bz = boltz_rows(tags)
    af = pd.DataFrame(si.af2_for(ids))
    cl = pd.read_csv(PH_CLUSTERS, sep="\t", low_memory=False) if os.path.exists(PH_CLUSTERS) else pd.DataFrame()
    nf = pd.read_csv(PH_NOISE, sep="\t", low_memory=False) if os.path.exists(PH_NOISE) else pd.DataFrame()
    pr = pd.read_csv(PH_PAIRS, sep="\t", low_memory=False) if os.path.exists(PH_PAIRS) else pd.DataFrame()
    mech = pd.read_csv(PH_MECH, sep="\t", low_memory=False) if os.path.exists(PH_MECH) else pd.DataFrame()
    if len(cl):
        for c in ("P_on", "P_off"):
            cl[c] = pd.to_numeric(cl[c], errors="coerce")
        cl["main"] = cl.main_eligible.astype(str).str.lower().isin(["true", "1"])
    build = (cl.build_id.dropna().iloc[0] if len(cl) and "build_id" in cl.columns else "")

    rows = []
    for r in var.itertuples():
        v, p = r.design_id, r.parent_id
        rec = dict(variant_id=v, parent_id=p, family=r.family, panel=r.panel, role=r.role,
                   mutations=r.mutations, prediction_tags=",".join(tags),
                   ph_build_id=build, utc=ic.utc())
        # ---------------- fold check (condition iv of the pre-registered rule)
        f_min, f_max, mono = fold_rmsd(v)
        rec.update(fold_monomer=mono, fold_free_vs_complex_ca_rmsd_min_A=f_min,
                   fold_free_vs_complex_ca_rmsd_max_A=f_max,
                   fold_check_pass=(None if f_max is None else bool(f_max <= 1.5)))
        # ---------------- neutral binding, matched source (condition iii)
        for sp, lab in (("human", "h"), ("mouse", "m")):
            for k in (1, 2):
                gv = af[(af.design_id == v) & (af.species == sp) & (af.source == f"af2_m{k}")]
                gp = af[(af.design_id == p) & (af.species == sp) & (af.source == f"af2_m{k}")]
                if len(gv) and len(gp):
                    rec[f"af2_{lab}_m{k}_variant"] = round(float(gv.iloc[0].ipsae), 4)
                    rec[f"af2_{lab}_m{k}_parent"] = round(float(gp.iloc[0].ipsae), 4)
                    rec[f"af2_{lab}_m{k}_delta"] = round(float(gv.iloc[0].ipsae) - float(gp.iloc[0].ipsae), 4)
            vv = [rec.get(f"af2_{lab}_m{k}_variant") for k in (1, 2)]
            pp = [rec.get(f"af2_{lab}_m{k}_parent") for k in (1, 2)]
            if all(x is not None for x in vv + pp):
                rec[f"af2_{lab}_worst_variant"] = min(vv)
                rec[f"af2_{lab}_worst_parent"] = min(pp)
                rec[f"af2_{lab}_worst_delta"] = round(min(vv) - min(pp), 4)
            bv = bz[(bz.design_id == v) & (bz.species == sp)]
            bp = bz[(bz.design_id == p) & (bz.species == sp)]
            common = sorted(set(bv.seed) & set(bp.seed))
            rec[f"boltz_{lab}_matched_seeds"] = ";".join(str(s) for s in common)
            if common:
                mv = float(bv[bv.seed.isin(common)].groupby("seed").ipsae_binder_to_target.mean().median())
                mp = float(bp[bp.seed.isin(common)].groupby("seed").ipsae_binder_to_target.mean().median())
                rec[f"boltz_{lab}_median_variant"] = round(mv, 4)
                rec[f"boltz_{lab}_median_parent"] = round(mp, 4)
                rec[f"boltz_{lab}_median_delta"] = round(mv - mp, 4)
        wv, wp = rec.get("af2_h_worst_variant"), rec.get("af2_h_worst_parent")
        bd = rec.get("boltz_h_median_delta")
        neutral = None
        if wv is not None and wp is not None:
            neutral = bool(wv >= wp - 0.05 and wv >= 0.65)
            if bd is not None:
                neutral = bool(neutral and bd >= -0.10)
        rec["neutral_support_not_decreased"] = neutral
        # ---------------- matched pH pairs
        if not len(cl):
            rec.update(ph_source="PENDING: tables/ph_clusters_v3.tsv missing",
                       verdict_prereg="pending_ph_v3", verdict_paired_exploratory="pending_ph_v3")
            rows.append(rec)
            continue
        cv = cl[(cl.design_id == v) & cl.main]
        cp = cl[(cl.design_id == p) & cl.main]
        mg = cv.merge(cp, on=MATCH_KEY, suffixes=("_v", "_p"))
        mg = mg.dropna(subset=["P_off_v", "P_off_p"])
        mg["d_off"] = mg.P_off_v - mg.P_off_p
        mg["d_on"] = mg.P_on_v - mg.P_on_p
        mg = mg.sort_values(["family", "primary_source"])
        d = mg.d_off.to_numpy(dtype=float)
        rec.update(
            n_matched_pairs=len(mg),
            n_matched_families=int(mg.family.nunique()) if len(mg) else 0,
            matched_sources=";".join(mg.primary_source),
            d_off_per_pair=";".join(f"{s}:{x:+.4f}" for s, x in zip(mg.primary_source, mg.d_off)),
            d_on_per_pair=";".join(f"{s}:{x:+.4f}" for s, x in zip(mg.primary_source, mg.d_on)),
            P_off_variant_per_pair=";".join(f"{s}:{x:+.4f}" for s, x in zip(mg.primary_source, mg.P_off_v)),
            P_off_parent_per_pair=";".join(f"{s}:{x:+.4f}" for s, x in zip(mg.primary_source, mg.P_off_p)),
            ph_source=f"tables/ph_clusters_v3.tsv ({build})")
        if len(mg):
            rec.update(d_off_median=round(float(np.median(d)), 4),
                       d_off_mean=round(float(np.mean(d)), 4),
                       d_off_min=round(float(np.min(d)), 4), d_off_max=round(float(np.max(d)), 4),
                       d_off_frac_positive=round(float((d > 0).mean()), 4),
                       d_off_frac_negative=round(float((d < 0).mean()), 4),
                       d_on_median=round(float(np.median(mg.d_on.to_numpy(dtype=float))), 4))
            for fam in ("af2", "boltz2"):
                g = mg[mg.family == fam]
                rec[f"d_off_median_{fam}"] = round(float(np.median(g.d_off)), 4) if len(g) else None
                rec[f"n_pairs_{fam}"] = len(g)
            lo, hi = boot_median_ci(d, a.boot, a.boot_seed)
            rec.update(d_off_median_ci95_lo=(round(lo, 4) if lo is not None else None),
                       d_off_median_ci95_hi=(round(hi, 4) if hi is not None else None),
                       bootstrap=f"percentile bootstrap of the median over the {len(d)} matched pairs, "
                                 f"{a.boot} resamples, numpy default_rng(seed={a.boot_seed})")
            rec["d_off_median_ci95_excludes_0"] = bool(lo is not None and (lo > 0 or hi < 0))
        # parent noise floor + pre-registered threshold
        nfr = nf[nf.design_id == p]
        if len(nfr):
            fl = float(nfr.iloc[0].noise_floor)
            rec.update(parent_noise_floor=round(fl, 4),
                       parent_sd_P_off_main=round(float(nfr.iloc[0].sd_P_off_main), 4),
                       parent_n_main_clusters=int(nfr.iloc[0].n_main),
                       prereg_threshold=round(max(0.30, 2 * fl), 4),
                       prereg_threshold_above_single_site_ceiling=bool(max(0.30, 2 * fl) > SINGLE_SITE_CEILING),
                       single_site_ceiling=SINGLE_SITE_CEILING)
        thr = rec.get("prereg_threshold", 0.30)
        # ---------------- verdict_prereg (UNCHANGED pre-registered rule)
        if not len(mg):
            rec["verdict_prereg"] = "insufficient_evidence_no_matched_cluster"
        elif len(mg) < 4:
            rec["verdict_prereg"] = "insufficient_evidence_n_matched_lt_4"
        else:
            ok = (rec["d_off_median"] >= thr and rec["d_off_frac_positive"] >= 0.75
                  and bool(rec.get("fold_check_pass")) and bool(neutral))
            rec["verdict_prereg"] = ("improvement_vs_parent_computational_proxy" if ok
                                     else "no_distinguishable_improvement")
            rec["prereg_fail_reasons"] = ";".join([k for k, c in (
                (f"d_off_median {rec['d_off_median']:+.3f} < threshold {thr:.3f}", rec["d_off_median"] >= thr),
                (f"frac_positive {rec['d_off_frac_positive']:.2f} < 0.75", rec["d_off_frac_positive"] >= 0.75),
                ("fold_check", bool(rec.get("fold_check_pass"))),
                ("neutral_support", bool(neutral))) if not c])
        # ---------------- verdict_paired_exploratory (addendum A6)
        if not len(mg) or len(mg) < 4 or rec["n_matched_families"] < 2:
            rec["verdict_paired_exploratory"] = "insufficient_pairs"
            rec["exploratory_note"] = (f"n_matched_pairs={len(mg)} (need >=4), "
                                       f"n_families={rec['n_matched_families']} (need >=2)")
        else:
            ci_ok = rec["d_off_median_ci95_excludes_0"]
            fam_med = [rec.get(f"d_off_median_{f}") for f in ("af2", "boltz2")]
            fam_pos = all(x is not None and x > 0 for x in fam_med)
            gain = (rec["d_off_median"] >= 0.30 and rec["d_off_frac_positive"] >= 0.75 and ci_ok
                    and fam_pos and bool(neutral) and bool(rec.get("fold_check_pass")))
            loss = (rec["d_off_median"] <= -0.30 and rec["d_off_frac_negative"] >= 0.75 and ci_ok)
            rec["verdict_paired_exploratory"] = ("gain_exploratory" if gain else
                                                 "loss_exploratory" if loss else
                                                 "no_distinguishable_change")
            rec["exploratory_fail_reasons"] = ";".join([k for k, c in (
                (f"median {rec['d_off_median']:+.3f} not >= +0.30", rec["d_off_median"] >= 0.30),
                (f"frac_positive {rec['d_off_frac_positive']:.2f} < 0.75", rec["d_off_frac_positive"] >= 0.75),
                (f"bootstrap CI [{rec.get('d_off_median_ci95_lo')},{rec.get('d_off_median_ci95_hi')}] contains 0", ci_ok),
                (f"family medians af2={fam_med[0]} boltz2={fam_med[1]} not both > 0", fam_pos),
                ("neutral_support", bool(neutral)),
                ("fold_check", bool(rec.get("fold_check_pass")))) if not c])
        # ---------------- structure-preparation noise (A6 item 4)
        if len(pr):
            q = pr[(pr.design_id == v)]
            if len(q):
                flips = q.sign_changed.astype(str).str.lower().isin(["true", "1"])
                rec.update(prep_pairs_n=len(q), prep_sign_flips=int(flips.sum()),
                           prep_sign_flip_rate=round(float(flips.mean()), 4),
                           prep_abs_dP_off_median=round(float(pd.to_numeric(q.dP_off, errors="coerce").abs().median()), 4),
                           prep_abs_dP_off_max=round(float(pd.to_numeric(q.dP_off, errors="coerce").abs().max()), 4))
        # ---------------- R1b per-design state, for context
        if len(mech):
            mv = mech[mech.design_id == v]
            mp = mech[mech.design_id == p]
            if len(mv):
                rec.update(variant_state_v3=mv.iloc[0].state, variant_n_main=int(mv.iloc[0].n_main),
                           variant_modal_top_site=mv.iloc[0].modal_top_site,
                           variant_P_off_median_main=mv.iloc[0].P_off_median_main)
            if len(mp):
                rec.update(parent_state_v3=mp.iloc[0].state,
                           parent_modal_top_site=mp.iloc[0].modal_top_site,
                           parent_P_off_median_main=mp.iloc[0].P_off_median_main)
        rows.append(rec)

    df = pd.DataFrame(rows)
    ic.atomic_write_tsv(df, a.out)
    print(f"wrote {a.out} ({len(df)} rows)")
    pd.set_option("display.width", 300)
    cols = [c for c in ("variant_id", "family", "mutations", "n_matched_pairs", "d_off_median",
                        "d_off_median_ci95_lo", "d_off_median_ci95_hi", "d_off_frac_positive",
                        "prereg_threshold", "verdict_prereg", "verdict_paired_exploratory") if c in df.columns]
    print(df[cols].to_string(index=False))
    if "verdict_paired_exploratory" in df.columns:
        print("\nverdict_paired_exploratory:", df.verdict_paired_exploratory.value_counts().to_dict())
        print("verdict_prereg:", df.verdict_prereg.value_counts().to_dict())


if __name__ == "__main__":
    main()

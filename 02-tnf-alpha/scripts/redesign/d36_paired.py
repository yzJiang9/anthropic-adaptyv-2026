#!/usr/bin/env python
"""D1 step 4: paired comparisons variant vs parent for the d36 panel (interface I6, tables/paired_comparisons_d36.tsv).

A pair is only formed between a variant and its parent from the SAME predictor family, the SAME model/seed label and the
SAME structure preparation, with BOTH clusters main-eligible. Scores from different structure sources are NEVER
subtracted (selection_rules_v4.md section 3).

Two verdict columns, both pre-registered, never adjusted after seeing results:
  verdict_prereg               selection_rules_v4.md section 3: median(dP_off) >= max(0.30, 2 x noise_floor),
                               >= 75% of pairs positive, fold check <= 1.5 A, neutral binding support not decreased.
                               NOTE (coordinator addendum A6, written before any panel pH result was read): the measured
                               noise floors (db5 0.4008, 53fc 0.3802) put this threshold at 0.76-0.80 kcal/mol, ABOVE the
                               single-site physical ceiling of 0.60 at pKa_free 6.3, so a variant that adds or removes ONE
                               site near pKa 6.3 cannot pass it. That is arithmetic, not a mechanism conclusion.
  verdict_paired_exploratory   coordinator addendum A6 item 2, implemented exactly as written there:
                               matched pairs M = same family + same model/seed label + same prep + both main_eligible,
                               need >= 4 pairs AND >= 2 predictor families; d_s = P_off(v,s) - P_off(p,s).
                               gain_exploratory : median(d) >= +0.30 AND >= 75% of pairs d>0 AND the 95% bootstrap CI of
                                                  median(d) (10000 resamples of the pairs, seed 1) excludes 0 AND each
                                                  family's own median(d) > 0 AND neutral binding support not decreased
                                                  AND the fold check passes.
                               loss_exploratory : median(d) <= -0.30 AND >= 75% of pairs d<0 AND the CI excludes 0.
                               no_distinguishable_change : everything else.    insufficient_pairs : fewer pairs than required.
                               It may ONLY be used descriptively ("a distinguishable change was / was not observed"),
                               never as "improved" or "a switch was designed", and never for list ordering.

Row types in the output (column `comparison`):
  pH        one row per matched (source, prep) pair: P_off/P_on of variant and parent, dP_off/dP_on, per-site deltas
  binding   one row per (source, species): ipSAE, interface PAE, contacts, interface pairs
  fold      one row per variant: ESMFold free-binder monomer vs complex binder CA RMSD (Kabsch)
  prep_flip one row per variant: original vs relaxed/rebuilt sign-flip rate of P (structure-preparation noise, A6 item 4)
  VERDICT   one row per variant: both verdicts, the matched-pair d list, per-family medians, bootstrap CI

usage: d36_paired.py [--panel rd4_d36p1] [--out tables/paired_comparisons_d36.tsv]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rd_common as rc

PROJ = rc.PROJ
BOLTZ_TAGS = ["rd4d36p1", "zseed2rd4d36p1", "zseed3rd4d36p1", "zseed4rd4d36p1", "zseed5rd4d36p1", "zseed6rd4d36p1"]
AF2_TAG = "af2_rd4d36p1"
ESM_DIR = f"{PROJ}/work/redesign/d36/esmfold"
# A6 item 2 constants -- pre-registered, must not be changed
EXPL_MIN_PAIRS = 4
EXPL_MIN_FAMILIES = 2
EXPL_EFFECT = 0.30
EXPL_FRAC = 0.75
BOOT_N = 10000
BOOT_SEED = 1
FOLD_MAX_RMSD = 1.5
AF2_IPSAE_FLOOR = 0.65
AF2_IPSAE_DROP = 0.05
BOLTZ_IPSAE_DROP = 0.10
# Species scope of the neutral-binding condition (iv). NOT a threshold change: the thresholds (0.65, -0.05, -0.10) are
# exactly as pre-registered. They are evaluated on the HUMAN complex because AF2-mouse ipSAE is 0 in 93/96 predictions of
# this panel INCLUDING BOTH PARENTS, so an all-species reading makes condition (iv) fail for the parents themselves and
# therefore cannot be its meaning; design_strategy_v4 section 8 also forbids reading mouse as a binding verdict (mouse is
# structure compatibility only, protocol unvalidated, AUC 0.39/0.52). Both readings are reported in every VERDICT row.
BINDING_SPECIES = "human"


# ----------------------------------------------------------------- pH evidence (R1b interfaces I2 / I4)
def load_ph():
    """tables/ph_clusters_v3.tsv has BOTH `primary_prep` and `prep`; renaming one onto the other produced duplicate
    column labels and crashed job 12681029 ('cannot reindex on an axis with duplicate labels'). Use the I2 names as-is."""
    cp = f"{PROJ}/tables/ph_clusters_v3.tsv"
    if not os.path.exists(cp):
        raise SystemExit("tables/ph_clusters_v3.tsv missing: run scripts/quality/run_ph_v3.sh first")
    c = pd.read_csv(cp, sep="\t")
    out = pd.DataFrame(dict(
        design_id=c.design_id.astype(str), cluster_id=c.cluster_id.astype(str), family=c.family.astype(str),
        source_key=c.primary_source.astype(str), prep=c.primary_prep.astype(str),
        main=c.main_eligible.astype(bool), why_not_main=c.why_not_main.astype(str),
        P_on=pd.to_numeric(c.P_on, errors="coerce"), P_off=pd.to_numeric(c.P_off, errors="coerce"),
        class_on=c.class_on, class_off=c.class_off,
        top_site_on=c.top_site_on.astype(str), top_site_off=c.top_site_off.astype(str),
        build_id=c.build_id.astype(str)))
    sp = f"{PROJ}/tables/ph_sites_v3.tsv"
    sites = pd.DataFrame(columns=["design_id", "cluster_id", "termini", "key", "ddg_in_P"])
    if os.path.exists(sp):
        sv = pd.read_csv(sp, sep="\t", usecols=["design_id", "cluster_id", "termini", "key", "ddg_in_P"])
        sites = sv
    build = sorted(set(out.build_id))
    return out, sites, f"ph_clusters_v3 + ph_sites_v3 (R1b, ph_mechanism_rule_v2); build_id={';'.join(build)}"


def load_noise():
    p = f"{PROJ}/tables/ph_noise_floor_v3.tsv"
    if not os.path.exists(p):
        return {}, "MISSING tables/ph_noise_floor_v3.tsv"
    nf = pd.read_csv(p, sep="\t")
    d = {str(r.design_id): float(r.noise_floor) for _, r in nf.iterrows() if pd.notna(r.noise_floor)}
    b = sorted(set(nf.build_id.astype(str)))
    return d, f"ph_noise_floor_v3.tsv:noise_floor (pre-registered: max(SD of parent P_off over main clusters, |dP| of technical re-runs)); build_id={';'.join(b)}"


def prep_flip_rate(design_id):
    """A6 item 4: original vs relaxed/rebuilt sign-flip rate of P for this design."""
    p = f"{PROJ}/tables/ph_multiconf_pairs_v3.tsv"
    if not os.path.exists(p):
        return dict(n_prep_pairs=0, n_sign_changed=0, frac_sign_changed="", median_abs_dP_on="")
    d = pd.read_csv(p, sep="\t")
    g = d[d.design_id == design_id]
    if not len(g):
        return dict(n_prep_pairs=0, n_sign_changed=0, frac_sign_changed="", median_abs_dP_on="")
    sc = g.sign_changed.astype(str).str.lower().isin(["true", "1"])
    return dict(n_prep_pairs=int(len(g)), n_sign_changed=int(sc.sum()),
                frac_sign_changed=round(float(sc.mean()), 3),
                median_abs_dP_on=round(float(pd.to_numeric(g.dP_on, errors="coerce").abs().median()), 4))


# ----------------------------------------------------------------- binding support
def load_binding():
    frames = []
    af2 = f"{PROJ}/tables/af2mm_{AF2_TAG}.tsv"
    if os.path.exists(af2):
        a = pd.read_csv(af2, sep="\t")
        a["source_key"] = "af2_m" + a.model.astype(str).str.extract(r"model_(\d)")[0]
        a["family"] = "af2"
        frames.append(a)
    for tag in BOLTZ_TAGS:
        p = f"{PROJ}/tables/{tag}_predictions.tsv"
        if not os.path.exists(p):
            continue
        b = pd.read_csv(p, sep="\t")
        k = 1 if not tag.startswith("zseed") else int(tag[5])
        b["source_key"] = f"boltz_seed{k}"
        b["family"] = "boltz2"
        frames.append(b)
    if not frames:
        return pd.DataFrame(columns=["design_id", "species", "source_key", "family"])
    keep = ["design_id", "species", "source_key", "family", "ipsae_binder_to_target", "interface_pae_median",
            "interface_pairs", "contacts_A", "contacts_B", "contacts_C", "iptm", "binder_plddt_median"]
    for f in frames:
        for c in keep:
            if c not in f.columns:
                f[c] = np.nan
    d = pd.concat([f[keep] for f in frames], ignore_index=True)
    d["contacts"] = d[["contacts_A", "contacts_B", "contacts_C"]].sum(axis=1, min_count=1)
    return d


# ----------------------------------------------------------------- fold check
def ca_rmsd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) < 4:
        return np.nan
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    r = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def _ca(path, chain=None):
    import gemmi
    st = gemmi.read_structure(path)
    st.setup_entities()
    out = []
    for ch in st[0]:
        if chain is not None and ch.name != chain:
            continue
        out += [[a.pos.x, a.pos.y, a.pos.z] for r in ch for a in r if a.name == "CA"]
    return out


def monomer_ca(design_id):
    for p in (f"{ESM_DIR}/{design_id}.pdb", f"{ESM_DIR}/{design_id}_monomer.pdb"):
        if os.path.exists(p):
            return _ca(p)
    return []


def complex_cifs(design_id, species="human"):
    out = {}
    for m in ("1", "2"):
        g = glob.glob(f"{PROJ}/validation/af2mm/{AF2_TAG}/cif/{design_id}__{species}__fused_template__model_{m}_*.cif")
        if g:
            out[f"af2_m{m}"] = g[0]
    for tag in BOLTZ_TAGS:
        k = 1 if not tag.startswith("zseed") else int(tag[5])
        g = glob.glob(f"{PROJ}/validation/{tag}/boltz_results_*{design_id}__{species}__trimer/predictions/*/*_model_0.cif")
        if g:
            out[f"boltz_seed{k}"] = g[0]
    return out


# ----------------------------------------------------------------- A6 bootstrap
def boot_median_ci(d, n=BOOT_N, seed=BOOT_SEED, lo=2.5, hi=97.5):
    d = np.asarray([x for x in d if x == x], float)
    if len(d) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    meds = np.median(d[idx], axis=1)
    return (float(np.percentile(meds, lo)), float(np.percentile(meds, hi)))


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="rd4_d36p1")
    ap.add_argument("--out", default=f"{PROJ}/tables/paired_comparisons_d36.tsv")
    a = ap.parse_args()

    cand = pd.read_csv(f"{PROJ}/tables/redesign_candidates_d36.tsv", sep="\t")
    cand = cand[cand.panel == a.panel]
    ph, sites, ph_src = load_ph()
    nf, nf_src = load_noise()
    bind = load_binding()

    sidx = {}
    if len(sites):
        for (did, cid, term), g in sites.groupby(["design_id", "cluster_id", "termini"]):
            sidx[(str(did), str(cid), str(term))] = dict(zip(g.key.astype(str),
                                                             pd.to_numeric(g.ddg_in_P, errors="coerce")))

    def site_of(did, cid, key, termini="off"):
        return sidx.get((str(did), str(cid), str(termini)), {}).get(key, np.nan)

    def most_negative(did, cid, termini="off"):
        m = sidx.get((str(did), str(cid), str(termini)), {})
        if not m:
            return ("", np.nan)
        k = min(m, key=lambda x: (m[x] if m[x] == m[x] else 0))
        return (k, m[k]) if m[k] == m[k] and m[k] < 0 else ("", 0.0)

    rows, verd = [], []
    for _, v in cand[cand.role != "parent"].iterrows():
        pid = v.parent_id
        base_nf = nf.get(pid, np.nan)
        thr_prereg = max(0.30, 2 * base_nf) if base_nf == base_nf else np.nan
        pv, pp = ph[ph.design_id == v.design_id], ph[ph.design_id == pid]

        # ---------- matched pH pairs: same family + same model/seed label + same prep + both main_eligible
        pairs = []
        for _, rv in pv.iterrows():
            h = pp[(pp.source_key == rv.source_key) & (pp.prep == rv.prep) & (pp.family == rv.family)]
            if not len(h):
                continue
            rp = h.iloc[0]
            both_main = bool(rv.main) and bool(rp.main)
            d_off = float(rv.P_off - rp.P_off)
            negk_v, negv_v = most_negative(v.design_id, rv.cluster_id)
            negk_p, negv_p = most_negative(pid, rp.cluster_id)
            rows.append(dict(
                panel=a.panel, variant_id=v.design_id, parent_id=pid, mutations=v.mutations, role=v.role,
                comparison="pH", family=rv.family, source_key=rv.source_key, prep=rv.prep, species="human",
                cluster_variant=rv.cluster_id, cluster_parent=rp.cluster_id,
                main_variant=bool(rv.main), main_parent=bool(rp.main), both_main_eligible=both_main,
                P_on_variant=round(float(rv.P_on), 4), P_on_parent=round(float(rp.P_on), 4),
                dP_on=round(float(rv.P_on - rp.P_on), 4),
                P_off_variant=round(float(rv.P_off), 4), P_off_parent=round(float(rp.P_off), 4),
                dP_off=round(d_off, 4),
                class_off_variant=rv.class_off, class_off_parent=rp.class_off,
                top_site_off_variant=rv.top_site_off, top_site_off_parent=rp.top_site_off,
                d_site_H11=round(float(site_of(v.design_id, rv.cluster_id, "binder:H11") -
                                       site_of(pid, rp.cluster_id, "binder:H11")), 4)
                if site_of(pid, rp.cluster_id, "binder:H11") == site_of(pid, rp.cluster_id, "binder:H11") else "",
                site_H11_variant=round(float(site_of(v.design_id, rv.cluster_id, "binder:H11")), 4)
                if site_of(v.design_id, rv.cluster_id, "binder:H11") == site_of(v.design_id, rv.cluster_id, "binder:H11") else "",
                site_H11_parent=round(float(site_of(pid, rp.cluster_id, "binder:H11")), 4)
                if site_of(pid, rp.cluster_id, "binder:H11") == site_of(pid, rp.cluster_id, "binder:H11") else "",
                d_site_E146=round(float(site_of(v.design_id, rv.cluster_id, "target:E146") -
                                        site_of(pid, rp.cluster_id, "target:E146")), 4)
                if site_of(pid, rp.cluster_id, "target:E146") == site_of(pid, rp.cluster_id, "target:E146") else "",
                top_negative_site_variant=negk_v, top_negative_ddg_variant=round(float(negv_v), 4) if negv_v == negv_v else "",
                top_negative_site_parent=negk_p, top_negative_ddg_parent=round(float(negv_p), 4) if negv_p == negv_p else "",
                noise_floor=round(base_nf, 4) if base_nf == base_nf else "",
                improve_threshold_prereg=round(thr_prereg, 4) if thr_prereg == thr_prereg else "",
                ph_source=ph_src, noise_floor_source=nf_src))
            if both_main:
                pairs.append((rv.family, rv.source_key, d_off))

        # ---------- binding support
        bv, bp = bind[bind.design_id == v.design_id], bind[bind.design_id == pid]
        for (src, sp), g in bv.groupby(["source_key", "species"]):
            h = bp[(bp.source_key == src) & (bp.species == sp)]
            if not len(h):
                continue
            rows.append(dict(
                panel=a.panel, variant_id=v.design_id, parent_id=pid, mutations=v.mutations, role=v.role,
                comparison="binding", family=g.family.iloc[0], source_key=src, prep="original", species=sp,
                ipsae_variant=round(float(g.ipsae_binder_to_target.mean()), 4),
                ipsae_parent=round(float(h.ipsae_binder_to_target.mean()), 4),
                d_ipsae=round(float(g.ipsae_binder_to_target.mean() - h.ipsae_binder_to_target.mean()), 4),
                ipae_variant=round(float(g.interface_pae_median.mean()), 4),
                ipae_parent=round(float(h.interface_pae_median.mean()), 4),
                d_ipae=round(float(g.interface_pae_median.mean() - h.interface_pae_median.mean()), 4),
                d_contacts=round(float(g.contacts.mean() - h.contacts.mean()), 2),
                d_interface_pairs=round(float(g.interface_pairs.mean() - h.interface_pairs.mean()), 2),
                iptm_variant=round(float(g.iptm.mean()), 4), iptm_parent=round(float(h.iptm.mean()), 4),
                noise_floor=round(base_nf, 4) if base_nf == base_nf else "",
                improve_threshold_prereg=round(thr_prereg, 4) if thr_prereg == thr_prereg else "",
                ph_source=ph_src, noise_floor_source=nf_src))

        # ---------- fold check (worst over the available complex sources)
        mc = monomer_ca(v.design_id)
        per_src, worst = {}, np.nan
        for src, cif in complex_cifs(v.design_id).items():
            r = ca_rmsd(mc, _ca(cif, rc.BINDER_CHAIN))
            if r == r:
                per_src[src] = round(r, 3)
                worst = r if worst != worst else max(worst, r)
        rows.append(dict(panel=a.panel, variant_id=v.design_id, parent_id=pid, mutations=v.mutations, role=v.role,
                         comparison="fold", source_key="esmfold_vs_complex", prep="original", species="human",
                         fold_rmsd_A=round(worst, 3) if worst == worst else "",
                         fold_rmsd_per_source=json.dumps(per_src),
                         noise_floor=round(base_nf, 4) if base_nf == base_nf else "",
                         improve_threshold_prereg=round(thr_prereg, 4) if thr_prereg == thr_prereg else "",
                         ph_source=ph_src, noise_floor_source=nf_src))

        # ---------- structure-preparation noise (A6 item 4)
        fv, fp = prep_flip_rate(v.design_id), prep_flip_rate(pid)
        rows.append(dict(panel=a.panel, variant_id=v.design_id, parent_id=pid, mutations=v.mutations, role=v.role,
                         comparison="prep_flip", source_key="original_vs_relaxed_or_rebuilt", prep="both",
                         species="human",
                         n_prep_pairs=fv["n_prep_pairs"], n_sign_changed=fv["n_sign_changed"],
                         frac_sign_changed=fv["frac_sign_changed"], median_abs_dP_on=fv["median_abs_dP_on"],
                         n_prep_pairs_parent=fp["n_prep_pairs"], n_sign_changed_parent=fp["n_sign_changed"],
                         frac_sign_changed_parent=fp["frac_sign_changed"],
                         ph_source=ph_src, noise_floor_source=nf_src))

        # ---------- verdicts
        dd = [x[2] for x in pairs]
        fams = sorted({x[0] for x in pairs})
        med = float(np.median(dd)) if dd else np.nan
        fpos = float(np.mean([x > 0 for x in dd])) if dd else np.nan
        fneg = float(np.mean([x < 0 for x in dd])) if dd else np.nan
        ci = boot_median_ci(dd)
        fam_med = {f: round(float(np.median([x[2] for x in pairs if x[0] == f])), 4) for f in fams}

        bg = pd.DataFrame([r for r in rows if r.get("variant_id") == v.design_id and r.get("comparison") == "binding"])
        af2w_v = af2w_p = bz_d = np.nan
        af2w_v_all = af2w_p_all = bz_d_all = np.nan
        af2_mouse_v = af2_mouse_p = bz_mouse_d = np.nan
        if len(bg):
            af2_all = bg[bg.source_key.astype(str).str.startswith("af2")]
            bz_all = bg[bg.source_key.astype(str).str.startswith("boltz")]
            if len(af2_all):
                af2w_v_all, af2w_p_all = float(af2_all.ipsae_variant.min()), float(af2_all.ipsae_parent.min())
                am = af2_all[af2_all.species == "mouse"]
                if len(am):
                    af2_mouse_v, af2_mouse_p = float(am.ipsae_variant.min()), float(am.ipsae_parent.min())
                ah = af2_all[af2_all.species == BINDING_SPECIES]
                if len(ah):
                    af2w_v, af2w_p = float(ah.ipsae_variant.min()), float(ah.ipsae_parent.min())
            if len(bz_all):
                bz_d_all = float(bz_all.d_ipsae.median())
                bm = bz_all[bz_all.species == "mouse"]
                if len(bm):
                    bz_mouse_d = float(bm.d_ipsae.median())
                bh = bz_all[bz_all.species == BINDING_SPECIES]
                if len(bh):
                    bz_d = float(bh.d_ipsae.median())
        fold = worst
        binding_ok = (not (af2w_v == af2w_v and (af2w_v < AF2_IPSAE_FLOOR or
                                                 (af2w_p == af2w_p and af2w_v < af2w_p - AF2_IPSAE_DROP)))
                      and not (bz_d == bz_d and bz_d < -BOLTZ_IPSAE_DROP))
        fold_ok = not (fold == fold and fold > FOLD_MAX_RMSD)
        binding_lost_reason = []
        if af2w_v == af2w_v and af2w_v < AF2_IPSAE_FLOOR:
            binding_lost_reason.append(f"AF2 worst-model ipSAE {af2w_v:.3f} < {AF2_IPSAE_FLOOR}")
        if af2w_v == af2w_v and af2w_p == af2w_p and af2w_v < af2w_p - AF2_IPSAE_DROP:
            binding_lost_reason.append(f"AF2 worst-model ipSAE {af2w_v:.3f} < parent {af2w_p:.3f} - {AF2_IPSAE_DROP}")
        if bz_d == bz_d and bz_d < -BOLTZ_IPSAE_DROP:
            binding_lost_reason.append(f"Boltz median d_ipSAE {bz_d:+.3f} < -{BOLTZ_IPSAE_DROP}")
        if fold == fold and fold > FOLD_MAX_RMSD:
            binding_lost_reason.append(f"free-binder vs complex CA RMSD {fold:.2f} A > {FOLD_MAX_RMSD}")
        all_species_note = ""
        if af2w_v_all == af2w_v_all and af2w_v_all < AF2_IPSAE_FLOOR:
            all_species_note = (f"[all-species reading of (iv): AF2 worst ipSAE over human+mouse is {af2w_v_all:.3f} "
                                f"(parent {af2w_p_all:.3f}) -> would be folding_or_binding_lost for this variant AND "
                                f"for both parents, since AF2-mouse ipSAE is 0 in 93/96 panel predictions]")

        # verdict_prereg (selection_rules_v4 section 3, unchanged)
        if not dd:
            vp, rp_txt = "insufficient_pairs", "no matched main-eligible pH pair"
        elif binding_lost_reason:
            vp, rp_txt = "folding_or_binding_lost", "; ".join(binding_lost_reason)
        elif thr_prereg == thr_prereg and med >= thr_prereg and fpos >= 0.75:
            vp, rp_txt = "improved", f"median dP_off {med:+.3f} >= {thr_prereg:.3f} and {fpos:.0%} positive"
        elif med <= -(thr_prereg if thr_prereg == thr_prereg else 0.30):
            vp, rp_txt = "worse", f"median dP_off {med:+.3f} <= -{thr_prereg:.3f}"
        elif abs(med) < (thr_prereg if thr_prereg == thr_prereg else 0.30):
            vp, rp_txt = ("not_met_no_distinguishable_change",
                          f"median dP_off {med:+.3f} inside the pre-registered threshold {thr_prereg:.3f} "
                          f"(= max(0.30, 2x noise {base_nf:.4f}); A6: above the 0.60 single-site ceiling)")
        else:
            vp, rp_txt = ("not_met_noise_or_protocol_difference",
                          f"median dP_off {med:+.3f}, {fpos:.0%} of pairs positive, threshold {thr_prereg:.3f}")

        # verdict_paired_exploratory (A6 item 2, exactly as written)
        if len(dd) < EXPL_MIN_PAIRS or len(fams) < EXPL_MIN_FAMILIES:
            ve, re_txt = "insufficient_pairs", f"{len(dd)} matched pairs in {len(fams)} families (need >={EXPL_MIN_PAIRS} and >={EXPL_MIN_FAMILIES})"
        elif (med >= EXPL_EFFECT and fpos >= EXPL_FRAC and ci[0] == ci[0] and (ci[0] > 0 or ci[1] < 0)
              and all(fam_med[f] > 0 for f in fams) and binding_ok and fold_ok):
            ve, re_txt = "gain_exploratory", (f"median d {med:+.3f} >= {EXPL_EFFECT}, {fpos:.0%} positive, "
                                              f"95% CI [{ci[0]:+.3f},{ci[1]:+.3f}] excludes 0, family medians "
                                              f"{fam_med}, binding and fold OK")
        elif med <= -EXPL_EFFECT and fneg >= EXPL_FRAC and ci[0] == ci[0] and ci[1] < 0:
            ve, re_txt = "loss_exploratory", (f"median d {med:+.3f} <= -{EXPL_EFFECT}, {fneg:.0%} negative, "
                                              f"95% CI [{ci[0]:+.3f},{ci[1]:+.3f}] excludes 0")
        else:
            bits = [f"median d {med:+.3f}", f"{fpos:.0%} positive"]
            if ci[0] == ci[0]:
                bits.append(f"95% CI [{ci[0]:+.3f},{ci[1]:+.3f}]" + (" includes 0" if ci[0] <= 0 <= ci[1] else ""))
            if not binding_ok:
                bits.append("binding support decreased")
            if not fold_ok:
                bits.append("fold check failed")
            ve, re_txt = "no_distinguishable_change", "; ".join(bits)

        verd.append(dict(
            panel=a.panel, variant_id=v.design_id, parent_id=pid, mutations=v.mutations, role=v.role,
            comparison="VERDICT", species="human",
            n_pairs_matched=len(dd), n_families_matched=len(fams), families_matched=";".join(fams),
            dP_off=round(med, 4) if med == med else "",
            d_values_matched=";".join(f"{s}:{d:+.4f}" for _, s, d in pairs),
            d_median_af2=fam_med.get("af2", ""), d_median_boltz2=fam_med.get("boltz2", ""),
            d_median_ci_lo=round(ci[0], 4) if ci[0] == ci[0] else "",
            d_median_ci_hi=round(ci[1], 4) if ci[1] == ci[1] else "",
            frac_pairs_positive=round(fpos, 3) if fpos == fpos else "",
            frac_pairs_negative=round(fneg, 3) if fneg == fneg else "",
            binding_criterion_species=BINDING_SPECIES,
            af2_worst_ipsae_variant=round(af2w_v, 4) if af2w_v == af2w_v else "",
            af2_worst_ipsae_parent=round(af2w_p, 4) if af2w_p == af2w_p else "",
            boltz_median_d_ipsae=round(bz_d, 4) if bz_d == bz_d else "",
            af2_worst_ipsae_variant_allspecies=round(af2w_v_all, 4) if af2w_v_all == af2w_v_all else "",
            af2_worst_ipsae_parent_allspecies=round(af2w_p_all, 4) if af2w_p_all == af2w_p_all else "",
            af2_worst_ipsae_variant_mouse=round(af2_mouse_v, 4) if af2_mouse_v == af2_mouse_v else "",
            af2_worst_ipsae_parent_mouse=round(af2_mouse_p, 4) if af2_mouse_p == af2_mouse_p else "",
            boltz_median_d_ipsae_mouse=round(bz_mouse_d, 4) if bz_mouse_d == bz_mouse_d else "",
            boltz_median_d_ipsae_allspecies=round(bz_d_all, 4) if bz_d_all == bz_d_all else "",
            binding_support_ok=bool(binding_ok), fold_ok=bool(fold_ok),
            all_species_reading_note=all_species_note,
            fold_rmsd_A=round(fold, 3) if fold == fold else "",
            noise_floor=round(base_nf, 4) if base_nf == base_nf else "",
            improve_threshold_prereg=round(thr_prereg, 4) if thr_prereg == thr_prereg else "",
            frac_sign_changed=fv["frac_sign_changed"],
            verdict_prereg=vp,
            verdict_prereg_reason=(rp_txt + (" | " + all_species_note if all_species_note else "")),
            verdict_paired_exploratory=ve, verdict_paired_exploratory_reason=re_txt,
            bootstrap="median of matched-pair d, 10000 resamples, seed 1, percentile 2.5/97.5",
            ph_source=ph_src, noise_floor_source=nf_src))

    out = pd.concat([pd.DataFrame(rows), pd.DataFrame(verd)], ignore_index=True)
    cols = ["panel", "variant_id", "parent_id", "mutations", "role", "comparison", "family", "source_key", "prep",
            "species", "cluster_variant", "cluster_parent", "main_variant", "main_parent", "both_main_eligible",
            "P_on_variant", "P_on_parent", "dP_on", "P_off_variant", "P_off_parent", "dP_off",
            "class_off_variant", "class_off_parent", "top_site_off_variant", "top_site_off_parent",
            "site_H11_variant", "site_H11_parent", "d_site_H11", "d_site_E146",
            "top_negative_site_variant", "top_negative_ddg_variant", "top_negative_site_parent",
            "top_negative_ddg_parent",
            "ipsae_variant", "ipsae_parent", "d_ipsae", "ipae_variant", "ipae_parent", "d_ipae",
            "iptm_variant", "iptm_parent", "d_contacts", "d_interface_pairs",
            "fold_rmsd_A", "fold_rmsd_per_source",
            "n_prep_pairs", "n_sign_changed", "frac_sign_changed", "median_abs_dP_on",
            "n_prep_pairs_parent", "n_sign_changed_parent", "frac_sign_changed_parent",
            "n_pairs_matched", "n_families_matched", "families_matched", "d_values_matched",
            "d_median_af2", "d_median_boltz2", "d_median_ci_lo", "d_median_ci_hi",
            "frac_pairs_positive", "frac_pairs_negative",
            "binding_criterion_species", "af2_worst_ipsae_variant", "af2_worst_ipsae_parent", "boltz_median_d_ipsae",
            "af2_worst_ipsae_variant_allspecies", "af2_worst_ipsae_parent_allspecies",
            "af2_worst_ipsae_variant_mouse", "af2_worst_ipsae_parent_mouse",
            "boltz_median_d_ipsae_mouse", "boltz_median_d_ipsae_allspecies",
            "binding_support_ok", "fold_ok", "all_species_reading_note",
            "noise_floor", "improve_threshold_prereg",
            "verdict_prereg", "verdict_prereg_reason",
            "verdict_paired_exploratory", "verdict_paired_exploratory_reason",
            "bootstrap", "ph_source", "noise_floor_source"]
    for c in cols:
        if c not in out.columns:
            out[c] = ""
    rc.write_tsv(a.out, out[cols].to_dict("records"), cols)

    vd = pd.DataFrame(verd)
    meta = dict(utc=rc.utc_now(), panel=a.panel, ph_source=ph_src, noise_floor_source=nf_src,
                noise_floor={k: nf.get(k) for k in sorted(set(cand.parent_id))},
                n_rows=len(out), n_variants=len(vd),
                verdict_prereg=vd.verdict_prereg.value_counts().to_dict() if len(vd) else {},
                verdict_paired_exploratory=vd.verdict_paired_exploratory.value_counts().to_dict() if len(vd) else {},
                boltz_tables=[t for t in BOLTZ_TAGS if os.path.exists(f"{PROJ}/tables/{t}_predictions.tsv")],
                af2_table=os.path.exists(f"{PROJ}/tables/af2mm_{AF2_TAG}.tsv"), esmfold=os.path.isdir(ESM_DIR))
    with open(f"{PROJ}/work/redesign/d36/paired_meta.json", "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    print(json.dumps(meta, indent=1, default=str))
    if len(vd):
        pd.set_option("display.width", 300)
        print(vd[["variant_id", "mutations", "role", "n_pairs_matched", "dP_off", "d_median_af2", "d_median_boltz2",
                  "d_median_ci_lo", "d_median_ci_hi", "af2_worst_ipsae_variant", "fold_rmsd_A",
                  "verdict_prereg", "verdict_paired_exploratory"]].to_string(index=False))


if __name__ == "__main__":
    main()

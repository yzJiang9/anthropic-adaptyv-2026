#!/usr/bin/env python
"""nr_mech_tables.py - task NR_mech steps 1, 2, 3, 4.  Builds, from the FROZEN pH build only (no new prediction):

  sites       tables/nr_mechanism_site_evidence.tsv   complete per-site decomposition of P for the 8 focus designs
  sens        tables/nr_sensitivity_matrix.tsv        one row per (focus design x protocol variant)
  prep        tables/nr_prep_sensitivity.tsv          original<->relaxed/rebuilt pair statistics, per design and pool-wide
  edge        tables/nr_threshold_edge.tsv            per-cluster margins + leave-one-out re-runs of the real rule

INPUTS (read-only)
  tables/ph_sites_v3.tsv, ph_clusters_v3.tsv, ph_mechanism_v3.tsv, ph_rule_sensitivity_v3.tsv, ph_multiconf_pairs_v3.tsv,
  ph_noise_floor_v3.tsv   build r1b_all142_20261010T215549Z_d728b3c8
  tables/ph_apo_target_sensitivity_v3_designs.tsv    build d3_apo_sens_20261010T223846Z_d728b3c83470 (corrected apo build)
  tables/nr_free_binder_sensitivity.tsv              written by scripts/next_round/nr_mech_free_binder.py
  structures_relaxed/<design>/{af2_m1,boltz_seed1_rebuilt}_human_relaxed.cif   (contact environment only)
The classification rule is IMPORTED from scripts/quality/ph_multiconf_v3.rule_v2 and called, never re-implemented.

SIGN CONVENTION (whole project): ddg_site > 0 = binding weaker at pH 6.0 = the wanted direction; P = sum of the in-shell terms.

RESIDUE-NUMBER FRAME (verified here, see mechanism_sensitivity.md).  tables/ph_sites_v3.tsv publishes `resnum`/`key` as the
LOCAL number of apbs_linkage.prepare_structure (1..N per chain), not the mature number.  The AF2 complexes model the target
as mature 1..157, so local == mature there.  The boltz_target_rebuilt* complexes model the target as mature 6..157
(auth_seq_id 6..157, label_seq_id 1..152), so in those rows every TARGET key is mature MINUS 5
(target:H68 = mature His73, target:H73 = mature His78, target:E141 = mature Glu146, target:D138 = mature Asp143,
 target:E130 = mature Glu135, target:K60 = mature Lys65, target:K65 = mature Lys70).  Binder keys are unaffected
(binder = 1..80 / 1..73 in both frames).  This file therefore carries BOTH `site_key` (as published) and `site_key_mature`
(normalised) and aggregates on the mature frame.  P values and classes are NOT affected - only the labels are.

NOT AN EXPERIMENTAL STATEMENT.  P is an uncalibrated PROPKA-linkage proxy; nothing here establishes a function.
"""
import argparse
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/quality")
import ph_multiconf_v3 as m3               # noqa: E402  rule_v2, DEAD, FRAC, MIN_MAIN, MIN_FAMILIES (READ-ONLY import)

T = f"{PROJ}/tables"
FOCUS = ["tnf_710d8f6b6048", "tnf_d966d65a9354", "tnf_ce93a0f593a3", "tnf_db5e518eb906",
         "tnf_53fc93d7102e", "tnf_ce86350da214", "tnf_7c24a9f4c502", "tnf_6f7731a6dde0"]
LABEL = {"tnf_710d8f6b6048": "710", "tnf_d966d65a9354": "d966", "tnf_ce93a0f593a3": "ce93", "tnf_db5e518eb906": "db5",
         "tnf_53fc93d7102e": "53fc", "tnf_ce86350da214": "ce86", "tnf_7c24a9f4c502": "7c24", "tnf_6f7731a6dde0": "6f77"}
POSITIVE = ["tnf_710d8f6b6048", "tnf_d966d65a9354", "tnf_7c24a9f4c502", "tnf_db5e518eb906", "tnf_53fc93d7102e"]
REBUILT_OFFSET = 5                         # mature = published + 5 for TARGET sites of boltz_target_rebuilt* rows
NAMED = {"binder:H6", "binder:H10", "binder:H11", "binder:H38", "binder:H62",
         "target:K65", "target:E146", "target:H68", "target:H73", "target:E141", "target:D143", "target:Nterm", "target:Cterm"}
DDG_MIN = 0.05                             # "every other site with |mean ddg| >= 0.05"
CHARGED, POLAR = set("DEKR"), set("STNQYHCW")
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
BUILD_SITES = "r1b_all142_20261010T215549Z_d728b3c8"
CODE_VERSION = "nr_mech_tables/2026-10-10"


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load():
    d = {}
    for n in ("ph_sites_v3", "ph_clusters_v3", "ph_mechanism_v3", "ph_rule_sensitivity_v3", "ph_multiconf_pairs_v3",
              "ph_noise_floor_v3", "ph_apo_target_sensitivity_v3_designs"):
        d[n] = pd.read_csv(f"{T}/{n}.tsv", sep="\t")
    return d


def mature_key(row):
    """published key -> mature-frame key (target sites of rebuilt-prep rows are published 5 low)."""
    if row["side"] != "target" or "rebuilt" not in str(row["prep"]):
        return row["key"], row["resnum"]
    if row["group"] in ("N+", "C-"):
        return row["key"], row["resnum"]
    n = int(row["resnum"]) + REBUILT_OFFSET
    return f"target:{ONE.get(row['resname'], '?')}{n}", n


def add_mature(sites):
    mk = sites.apply(mature_key, axis=1, result_type="expand")
    sites = sites.copy()
    sites["site_key_mature"] = mk[0]
    sites["resnum_mature"] = mk[1]
    sites["frame_shifted"] = (sites.side == "target") & sites.prep.astype(str).str.contains("rebuilt") & (~sites.group.isin(["N+", "C-"]))
    return sites


# ----------------------------------------------------------------------------------------- contact environment
def contact_env(path, chain, resnum, cut=4.0, hb=3.5):
    """residues whose heavy atoms come within `cut` A of the side chain of (chain,resnum) in `path` (mature/auth numbering),
    classified charged/polar/hydrophobic, plus N/O...N/O pairs within `hb` A as candidate H bonds."""
    import gemmi
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    tgt = None
    for ch in model:
        if ch.name != chain:
            continue
        for r in ch:
            if r.seqid.num == int(resnum):
                tgt = (ch.name, r)
    if tgt is None:
        return dict(contact_found=False)
    bb = {"N", "CA", "C", "O", "OXT"}
    sc = [a for a in tgt[1] if a.name not in bb] or [a for a in tgt[1]]
    ns = gemmi.NeighborSearch(st, cut + 1.0, 0).populate()
    seen, hbs = {}, []
    for a in sc:
        for mark in ns.find_atoms(a.pos, "\0", radius=cut):
            cra = mark.to_cra(model)
            if cra.chain.name == tgt[0] and cra.residue.seqid.num == int(resnum):
                continue
            d = a.pos.dist(cra.atom.pos)
            if d > cut:
                continue
            k = (cra.chain.name, cra.residue.seqid.num, cra.residue.name)
            seen[k] = min(seen.get(k, 99.0), d)
            if a.element.name in ("N", "O") and cra.atom.element.name in ("N", "O") and d <= hb:
                hbs.append(f"{ONE.get(cra.residue.name, 'X')}{cra.residue.seqid.num}{cra.chain.name}:{cra.atom.name}@{d:.2f}")
    items = sorted(seen.items(), key=lambda kv: kv[1])
    aa = [ONE.get(k[2], "X") for k, _ in items]
    return dict(contact_found=True,
                contacts=";".join(f"{ONE.get(k[2], 'X')}{k[1]}{k[0]}@{v:.2f}" for k, v in items),
                n_contacts=len(items),
                n_charged=sum(1 for x in aa if x in CHARGED), n_polar=sum(1 for x in aa if x in POLAR),
                n_hydrophobic=sum(1 for x in aa if x not in CHARGED and x not in POLAR),
                hbond_partners=";".join(sorted(set(hbs))), n_hbond=len(set(hbs)))


# ----------------------------------------------------------------------------------------- step 1: site evidence
SCOPES = [("all", None, None), ("fam_af2", "af2", None), ("fam_boltz2", "boltz2", None),
          ("prep_relaxed", None, "relaxed"), ("prep_boltz_target_rebuilt_relaxed", None, "boltz_target_rebuilt_relaxed")]


def cmd_sites(a):
    d = load()
    sites = add_mature(d["ph_sites_v3"][d["ph_sites_v3"].design_id.isin(FOCUS) & (d["ph_sites_v3"].role == "primary")])
    cl = d["ph_clusters_v3"][d["ph_clusters_v3"].design_id.isin(FOCUS) & d["ph_clusters_v3"].main_eligible]
    env_cache = {}
    out = []
    for dz in FOCUS:
        cld = cl[cl.design_id == dz]
        fam_of = dict(zip(cld.cluster_id, cld.family))
        sd = sites[sites.design_id == dz & sites.cluster_id.isin(cld.cluster_id)] if False else \
            sites[(sites.design_id == dz) & (sites.cluster_id.isin(set(cld.cluster_id)))]
        # which sites to report
        inshell = sd[sd.in_shell]
        mean_abs = inshell.groupby(["termini", "site_key_mature"]).ddg_in_P.mean().abs()
        keep = set(k for (_, k), v in mean_abs.items() if v >= DDG_MIN)
        keep |= set(k for k in sd.site_key_mature.unique() if k in NAMED or k in {m3_key for m3_key in NAMED})
        keep |= set(k for k in sd.site_key_mature.unique() if k.startswith("target:Nterm") or k.startswith("target:Cterm")
                    or k.startswith("binder:Nterm") or k.startswith("binder:Cterm"))
        for termini in ("on", "off"):
            st_ = sd[sd.termini == termini]
            for scope, fam, prep in SCOPES:
                cids = [c for c in cld.cluster_id if (fam is None or fam_of[c] == fam)]
                if prep is not None:
                    cids = [c for c in cids if dict(zip(cld.cluster_id, cld.primary_prep))[c] == prep]
                if not cids:
                    continue
                g = st_[st_.cluster_id.isin(cids)]
                n_tot = len(cids)
                # ---- per-site rows
                for key in sorted(keep):
                    sub = g[(g.site_key_mature == key)]
                    if not len(sub):
                        continue
                    per_cl = sub[sub.in_shell].groupby("cluster_id").ddg_in_P.sum()
                    present = list(per_cl.index)
                    zf = [float(per_cl.get(c, 0.0)) for c in cids]
                    dom = (sub[sub.in_shell].loc[sub[sub.in_shell].groupby("cluster_id").ddg_in_P
                                                 .transform(lambda s: s.abs() == s.abs().max())]
                           if len(sub[sub.in_shell]) else sub.iloc[0:0])
                    r0 = sub.iloc[0]
                    row = dict(design_id=dz, design_label=LABEL[dz], termini=termini, scope=scope,
                               site_key_mature=key, site_keys_published=";".join(sorted(set(sub.key))),
                               side=r0.side, group=r0.group, resname=r0.resname,
                               resnum_mature=int(sub.resnum_mature.iloc[0]), chains=";".join(sorted(set(sub.chain))),
                               selection=("named_site" if key in NAMED else "ddg_ge_0.05"),
                               n_clusters_in_scope=n_tot, n_clusters_site_in_shell=len(present),
                               in_shell_frac=round(len(present) / n_tot, 4) if n_tot else float("nan"),
                               ddg_median_zerofill=_r(np.median(zf)), ddg_min_zerofill=_r(np.min(zf)), ddg_max_zerofill=_r(np.max(zf)),
                               ddg_median_present=_r(np.median(per_cl.values)) if len(per_cl) else float("nan"),
                               ddg_min_present=_r(per_cl.min()) if len(per_cl) else float("nan"),
                               ddg_max_present=_r(per_cl.max()) if len(per_cl) else float("nan"),
                               ddg_sign=("positive_wanted" if np.median(zf) > 0 else ("negative_counter" if np.median(zf) < 0 else "zero")),
                               pka_free_median=_r(dom.pka_free.median()) if len(dom) else float("nan"),
                               pka_free_min=_r(dom.pka_free.min()) if len(dom) else float("nan"),
                               pka_free_max=_r(dom.pka_free.max()) if len(dom) else float("nan"),
                               pka_bound_median=_r(dom.pka_bound.median()) if len(dom) else float("nan"),
                               pka_bound_min=_r(dom.pka_bound.min()) if len(dom) else float("nan"),
                               pka_bound_max=_r(dom.pka_bound.max()) if len(dom) else float("nan"),
                               delta_pka_median=_r(dom.delta_pka.median()) if len(dom) else float("nan"),
                               delta_pka_min=_r(dom.delta_pka.min()) if len(dom) else float("nan"),
                               delta_pka_max=_r(dom.delta_pka.max()) if len(dom) else float("nan"),
                               min_dist_A_min=_r(sub.min_dist_A.min()), min_dist_A_median=_r(sub.min_dist_A.median()),
                               frame_shifted_rows=bool(sub.frame_shifted.any()),
                               flags=flags_for(r0.side, key, r0.group, float(np.median(zf)), dz),
                               build_id=BUILD_SITES, code_version=CODE_VERSION)
                    out.append(row)
                # ---- design-level sums per cluster, then median/min/max over clusters in scope
                gs = g[g.in_shell]
                agg = {}
                for cid in cids:
                    cc = gs[gs.cluster_id == cid]
                    agg.setdefault("SUM_binder_positive", []).append(float(cc[(cc.side == "binder") & (cc.ddg_in_P > 0)].ddg_in_P.sum()))
                    agg.setdefault("SUM_binder_negative", []).append(float(cc[(cc.side == "binder") & (cc.ddg_in_P < 0)].ddg_in_P.sum()))
                    agg.setdefault("SUM_target_positive", []).append(float(cc[(cc.side == "target") & (cc.ddg_in_P > 0)].ddg_in_P.sum()))
                    agg.setdefault("SUM_target_negative", []).append(float(cc[(cc.side == "target") & (cc.ddg_in_P < 0)].ddg_in_P.sum()))
                    agg.setdefault("SUM_all_negative", []).append(float(cc[cc.ddg_in_P < 0].ddg_in_P.sum()))
                    agg.setdefault("SUM_all_positive", []).append(float(cc[cc.ddg_in_P > 0].ddg_in_P.sum()))
                    agg.setdefault("NET_P", []).append(float(cc.ddg_in_P.sum()))
                for name, vals in agg.items():
                    out.append(dict(design_id=dz, design_label=LABEL[dz], termini=termini, scope=scope,
                                    site_key_mature="__" + name, site_keys_published="", side="aggregate", group="", resname="",
                                    resnum_mature=-1, chains="", selection="aggregate", n_clusters_in_scope=len(cids),
                                    n_clusters_site_in_shell=len(cids), in_shell_frac=1.0,
                                    ddg_median_zerofill=_r(np.median(vals)), ddg_min_zerofill=_r(np.min(vals)), ddg_max_zerofill=_r(np.max(vals)),
                                    ddg_median_present=_r(np.median(vals)), ddg_min_present=_r(np.min(vals)), ddg_max_present=_r(np.max(vals)),
                                    ddg_sign=("positive_wanted" if np.median(vals) > 0 else ("negative_counter" if np.median(vals) < 0 else "zero")),
                                    min_dist_A_min=float("nan"), min_dist_A_median=float("nan"), frame_shifted_rows=False,
                                    flags="aggregate_over_in_shell_sites_of_each_cluster", build_id=BUILD_SITES, code_version=CODE_VERSION))
        # ---- contact environment of every reported site, in the AF2 reference and in one rebuilt reference
        for refname, relpath in (("af2_m1_relaxed", f"structures_relaxed/{dz}/af2_m1_human_relaxed.cif"),
                                 ("boltz_seed1_rebuilt_relaxed", f"structures_relaxed/{dz}/boltz_seed1_rebuilt_human_relaxed.cif")):
            p = f"{PROJ}/{relpath}"
            if not os.path.exists(p):
                continue
            for key in sorted(keep):
                sub = sites[(sites.design_id == dz) & (sites.site_key_mature == key)]
                if not len(sub) or sub.iloc[0].group in ("N+", "C-"):
                    continue
                side = sub.iloc[0].side
                nm = int(sub.resnum_mature.iloc[0])
                for ch in sorted(set(sub.chain)):
                    num = nm if (side == "binder" or refname.startswith("af2")) else nm - REBUILT_OFFSET
                    num = nm if side == "binder" else nm           # both reference files use auth numbering = mature
                    env_cache[(dz, refname, key, ch)] = contact_env(p, ch, num)
    df = pd.DataFrame(out)
    # attach the contact environment (one chain per row: the chain with the strongest term; for the binder always Z)
    def envcol(row, ref, field):
        if row.side == "aggregate":
            return ""
        chs = [c for c in str(row.chains).split(";") if c]
        for c in chs:
            e = env_cache.get((row.design_id, ref, row.site_key_mature, c))
            if e and e.get("contact_found"):
                return e.get(field, "")
        return ""
    for ref, tag in (("af2_m1_relaxed", "af2ref"), ("boltz_seed1_rebuilt_relaxed", "bzref")):
        for f in ("contacts", "n_contacts", "n_charged", "n_polar", "n_hydrophobic", "hbond_partners", "n_hbond"):
            df[f"{tag}_{f}"] = df.apply(lambda r: envcol(r, ref, f), axis=1)
    df["contact_reference_note"] = ("contact environment measured in structures_relaxed/<design>/af2_m1_human_relaxed.cif (af2ref) "
                                    "and .../boltz_seed1_rebuilt_human_relaxed.cif (bzref), auth/mature numbering, 4.0 A side-chain "
                                    "heavy-atom cutoff, H-bond candidates = N/O...N/O <= 3.5 A")
    df["utc"] = utc()
    out_p = f"{T}/nr_mechanism_site_evidence.tsv"
    df.to_csv(out_p, sep="\t", index=False)
    print(f"{len(df)} rows -> {out_p}")


def flags_for(side, key, group, ddg, design_id):
    f = []
    if key in ("target:K65",):
        f.append("K37R_related_target_Lys65_desolvation:PROPKA_moves_Lys_pKa_2.5-5_units=LARGE_UNCALIBRATED_EXTRAPOLATION")
    if side == "target" and group == "LYS":
        f.append("target_Lys_desolvation_uncalibrated")
    if side == "binder" and group in ("ASP", "GLU"):
        f.append("binder_acid_reverse_term" if ddg < 0 else "binder_acid_forward_term")
    if side == "target" and group in ("ASP", "GLU"):
        f.append("target_carboxylate_counter_term" if ddg < 0 else "target_carboxylate_forward_term")
    if group in ("N+", "C-"):
        f.append("terminus_site_artifact_risk")
    if side == "binder" and group == "HIS":
        f.append("binder_His_wanted_direction" if ddg > 0 else "binder_His_reverse")
    if side == "target" and group == "HIS":
        f.append("target_His_term")
    if key == "target:D143":
        f.append("canonical_Asp143_side_chain_GRAFTED_in_prepared_target_orientation_uncertain")
    return ";".join(f)


def _r(x):
    try:
        v = float(x)
        return round(v, 4) if not math.isnan(v) else float("nan")
    except Exception:
        return float("nan")


# ----------------------------------------------------------------------------------------- rule helpers
def _s(x):
    """TSV round-trip turns the pipeline's empty top-site into NaN; rule_v2 expects a falsy value there."""
    return x if isinstance(x, str) and x.strip() else None


def mk(c):
    return dict(P_on=c["P_on"], P_off=c["P_off"], top_on=_s(c["top_site_on"]), top_off=_s(c["top_site_off"]),
                families=[f for f in str(c["family"]).split(",") if f and f != "nan"])


def mk_norm(c):
    """same, but with the top-site labels mapped to the mature frame (my diagnostic, not the published build)."""
    def nrm(k):
        if not isinstance(k, str) or not k.startswith("target:") or "rebuilt" not in str(c["prep"]):
            return k
        if k in ("target:Nterm", "target:Cterm"):
            return k
        letter, num = k.split(":")[1][0], k.split(":")[1][1:]
        try:
            return f"target:{letter}{int(num) + REBUILT_OFFSET}"
        except ValueError:
            return k
    r = mk(c)
    r["top_on"], r["top_off"] = nrm(_s(c["top_site_on"])), nrm(_s(c["top_site_off"]))
    return r


def design_blocks(d, design_id):
    cl = d["ph_clusters_v3"]
    cd = cl[cl.design_id == design_id]
    main = [r._asdict() if hasattr(r, "_asdict") else dict(r) for _, r in cd[cd.main_eligible].iterrows()]
    sens = [dict(r) for _, r in cd[~cd.main_eligible].iterrows()]
    pr = d["ph_multiconf_pairs_v3"]
    pd_ = pr[pr.design_id == design_id]
    pairs = list(zip(pd_.class_a.astype(int), pd_.class_b.astype(int)))
    mech = d["ph_mechanism_v3"]
    md = mech[mech.design_id == design_id].iloc[0]
    return main, sens, pairs, int(md.n_sensitivity_total), md, dict(zip(pd_.cluster_id, zip(pd_.class_a, pd_.class_b)))


# ----------------------------------------------------------------------------------------- step 2: sensitivity matrix
def cmd_sens(a):
    d = load()
    fb = pd.read_csv(f"{T}/nr_free_binder_sensitivity.tsv", sep="\t") if os.path.exists(f"{T}/nr_free_binder_sensitivity.tsv") else None
    apo = d["ph_apo_target_sensitivity_v3_designs"]
    rs = d["ph_rule_sensitivity_v3"]
    rows = []
    for dz in FOCUS:
        main, sens, pairs, nst, md, _ = design_blocks(d, dz)
        mdf = pd.DataFrame(main)
        apo_cut = apo[(apo.design_id == dz) & (apo.free_target_source == "cut")]
        apo_apo = apo[(apo.design_id == dz) & (apo.free_target_source == "apo")]
        rsd = rs[rs.design_id == dz].iloc[0]

        def add(variant, state, n_main, poff, modal, note, evaluable=True, q25=None, source=""):
            rows.append(dict(design_id=dz, design_label=LABEL[dz], variant=variant, state=state,
                             rule_evaluable=evaluable, n_main=n_main,
                             P_off_median_main=_r(poff) if poff is not None else float("nan"),
                             P_off_q25_main=_r(q25) if q25 is not None else float("nan"),
                             modal_top_site=modal, note=note, source=source, build_id=BUILD_SITES,
                             code_version=CODE_VERSION, utc=utc()))

        add("main_cut_free_target_cut_free_binder", md.state, int(md.n_main), md.P_off_median_main, md.modal_top_site,
            "published main protocol: free target and free binder both cut from the complex", True, md.P_off_q25_main,
            "tables/ph_mechanism_v3.tsv")
        if len(apo_apo):
            r = apo_apo.iloc[0]
            po = mdf.P_off.values
            add("apo_free_target", r.state, int(r.n_main), r.P_off_median_main, r.modal_top_site,
                "free target = targets/prepared/human_trimer.cif (apo, mature 6..157, Asp143 side chain grafted, residues 1-5 "
                "not modelled); corrected build, cut baseline reproduces the main table 142/142", True, None,
                "tables/ph_apo_target_sensitivity_v3_designs.tsv (build d3_apo_sens_20261010T223846Z_d728b3c83470)")
        add("exclude_boltz_target_rebuilt", rsd.state_v2_excl_rebuilt_boltz, int(rsd.n_main_excl_rebuilt),
            _r(np.median([c["P_off"] for c in main if not c["prep_is_rebuilt"]])), "",
            "only the 2 AF2 clusters survive -> n_main=2<4 and 1 predictor family: the rule returns "
            "insufficient_evidence BY CONSTRUCTION, this is evidence quantity, not a refuted mechanism",
            True, _r(np.percentile([c["P_off"] for c in main if not c["prep_is_rebuilt"]], 25)), "tables/ph_rule_sensitivity_v3.tsv")
        add("af2_only", rsd.state_v2_af2_only, int(rsd.n_main_af2),
            _r(np.median([c["P_off"] for c in main if c["family"] == "af2"])), "",
            "single family -> MIN_FAMILIES=2 cannot be met: class 1 is unreachable by construction", True,
            _r(np.percentile([c["P_off"] for c in main if c["family"] == "af2"], 25)), "tables/ph_rule_sensitivity_v3.tsv")
        add("boltz2_only", rsd.state_v2_boltz_only, int(rsd.n_main_boltz),
            _r(np.median([c["P_off"] for c in main if c["family"] == "boltz2"])), "",
            "single family -> MIN_FAMILIES=2 cannot be met: class 1 is unreachable by construction", True,
            _r(np.percentile([c["P_off"] for c in main if c["family"] == "boltz2"], 25)), "tables/ph_rule_sensitivity_v3.tsv")
        if fb is not None and len(fb[fb.design_id == dz]):
            g = fb[(fb.design_id == dz) & (fb.termini == "off")]
            nbz = len([p for p in os.listdir(f"{PROJ}/validation/monomers")
                       if p.startswith(f"boltz_results_{dz}__binder__monomer__s")]) if os.path.isdir(f"{PROJ}/validation/monomers") else 0
            h11 = (f"binder:H11 term {g.ddg_H11_cut.median():+.3f} -> {g.ddg_H11_esmfold.median():+.3f}"
                   if not pd.isna(g.ddg_H11_cut.median()) else "no binder His in this design")
            add("free_binder_esmfold_monomer_af2_clusters_only", "not_evaluable", int(len(g)), g.P_esmfold.median(), "",
                f"free binder = ESMFold monomer instead of cut-from-complex; only the {len(g)} AF2 relaxed main clusters can be "
                f"swapped, so the rule (n_main>=4 and 2 predictor families) is NOT evaluable on this subset alone. "
                f"P_off median cut {g.P_cut.median():+.3f} -> esmfold {g.P_esmfold.median():+.3f} "
                f"(dP {g.dP.median():+.3f}); {h11}. "
                f"NOT TESTABLE: Boltz-2 single-chain monomers for this design: {nbz} "
                f"({'none -> the boltz2 clusters cannot get a non-cut free binder' if nbz == 0 else 'available but not used here'}); "
                f"the rebuilt-Boltz complexes have no matching free-binder source in this build either.",
                False, None, "tables/nr_free_binder_sensitivity.tsv")
            # hybrid: AF2 clusters re-scored with the ESMFold free binder, boltz2 clusters left as published (no monomer swap possible)
            sw = {r.cluster_id: r for _, r in fb[(fb.design_id == dz) & (fb.termini == "off")].iterrows()}
            sw_on = {r.cluster_id: r for _, r in fb[(fb.design_id == dz) & (fb.termini == "on")].iterrows()}
            hyb = []
            for c in main:
                cc = dict(c)
                if c["cluster_id"] in sw:
                    cc["P_off"] = float(sw[c["cluster_id"]].P_esmfold)
                    cc["P_on"] = float(sw_on[c["cluster_id"]].P_esmfold) if c["cluster_id"] in sw_on else cc["P_off"]
                hyb.append(cc)
            st_h, ev_h = m3.rule_v2([mk(c) for c in hyb], [mk(c) for c in sens], pairs, n_sens_total=nst)
            add("free_binder_esmfold_hybrid_af2_swapped_boltz_as_published", st_h, len(hyb),
                ev_h.get("P_off_median_main"), ev_h.get("modal_top_site"),
                "HYBRID, read as a one-sided stress test only: the 2 AF2 clusters are re-scored with the ESMFold-monomer free "
                "binder while the 6 boltz_target_rebuilt clusters keep their published cut-free-binder values (no Boltz monomer "
                "exists for every focus design). Mixing two free-state sources inside one rule run is not a protocol; it answers "
                "one question only - does the label survive if the AF2 half loses the cut-free-state assumption.",
                True, ev_h.get("P_off_q25_main"), "tables/nr_free_binder_sensitivity.tsv + rule_v2 imported")
        st_n, ev_n = m3.rule_v2([mk_norm(c) for c in main], [mk_norm(c) for c in sens], pairs, n_sens_total=nst)
        add("label_frame_normalised_modal_site", st_n, len(main), ev_n.get("P_off_median_main"), ev_n.get("modal_top_site"),
            "NR_mech diagnostic: the published top-site labels of boltz_target_rebuilt* clusters are mature-5; re-running the "
            "SAME rule after mapping them to the mature frame. Changes only the modal-site statistic, never a P value.",
            True, ev_n.get("P_off_q25_main"), "scripts/next_round/nr_mech_tables.py (rule_v2 imported)")
    # ---- pool-wide: does the mature-frame relabelling of the top-site change ANY of the 142 published classes?
    changed, modal_changed, n = [], [], 0
    for dz in sorted(d["ph_mechanism_v3"].design_id.unique()):
        try:
            main, sens, pairs, nst, md, _ = design_blocks(d, dz)
        except Exception:
            continue
        if not main and not sens:
            continue
        n += 1
        st_n, ev_n = m3.rule_v2([mk_norm(c) for c in main], [mk_norm(c) for c in sens], pairs, n_sens_total=nst)
        st_p, ev_p = m3.rule_v2([mk(c) for c in main], [mk(c) for c in sens], pairs, n_sens_total=nst)
        if st_p != md.state:
            changed.append(f"{dz}:REPRODUCTION_MISMATCH {st_p}!={md.state}")
        elif st_n != st_p:
            changed.append(f"{dz}:{st_p}->{st_n}")
        if ev_n.get("modal_top_site") != ev_p.get("modal_top_site") or abs(float(ev_n.get("modal_top_frac") or 0) - float(ev_p.get("modal_top_frac") or 0)) > 1e-9:
            modal_changed.append(f"{dz}:{ev_p.get('modal_top_site')}@{ev_p.get('modal_top_frac')}->{ev_n.get('modal_top_site')}@{ev_n.get('modal_top_frac')}")
    rows.append(dict(design_id="__POOL_142__", design_label="pool", variant="label_frame_normalised_modal_site",
                     state=f"{len(changed)}_class_changes_of_{n}", rule_evaluable=True, n_main=n,
                     P_off_median_main=float("nan"), P_off_q25_main=float("nan"),
                     modal_top_site=f"{len(modal_changed)}_designs_change_modal_site_or_frac",
                     note="pool-wide NR_mech diagnostic on the frozen build: the published rule is re-run after mapping the "
                          "top-site labels of boltz_target_rebuilt* clusters to the mature frame (published = mature-5). "
                          "class changes: " + ("; ".join(changed) if changed else "none") +
                          " || modal-site/frac changes: " + ("; ".join(modal_changed[:40]) if modal_changed else "none") +
                          (f" (+{len(modal_changed) - 40} more)" if len(modal_changed) > 40 else ""),
                     source="scripts/next_round/nr_mech_tables.py (rule_v2 imported)", build_id=BUILD_SITES,
                     code_version=CODE_VERSION, utc=utc()))
    print(f"pool-wide label-frame diagnostic: {n} designs, {len(changed)} class changes, {len(modal_changed)} modal-site/frac changes")
    df = pd.DataFrame(rows)
    out_p = f"{T}/nr_sensitivity_matrix.tsv"
    df.to_csv(out_p, sep="\t", index=False)
    print(f"{len(df)} rows -> {out_p}")
    print(df.pivot_table(index="design_label", columns="variant", values="state", aggfunc="first").to_string())


# ----------------------------------------------------------------------------------------- step 3: prep sensitivity
def cmd_prep(a):
    d = load()
    p = d["ph_multiconf_pairs_v3"]
    rows = []

    def block(scope, g):
        return dict(scope=scope, n_pairs=len(g),
                    n_class_crossing_dead_band=int((g.class_a != g.class_b).sum()),
                    frac_class_crossing=_r((g.class_a != g.class_b).mean()) if len(g) else float("nan"),
                    n_literal_sign_flip_P_off=int((g.P_off_a * g.P_off_b < 0).sum()),
                    frac_literal_sign_flip_P_off=_r((g.P_off_a * g.P_off_b < 0).mean()) if len(g) else float("nan"),
                    n_literal_sign_flip_P_on=int((g.P_on_a * g.P_on_b < 0).sum()),
                    median_abs_dP_off=_r(g.dP_off.abs().median()), median_abs_dP_on=_r(g.dP_on.abs().median()),
                    max_abs_dP_off=_r(g.dP_off.abs().max()),
                    prep_pairs=";".join(sorted(set(f"{a_}<->{b_}" for a_, b_ in zip(g.prep_a, g.prep_b)))),
                    note="class crossing (class_a!=class_b, i.e. the +-0.30 dead band is crossed, computed on P_on as the "
                         "pipeline does) and literal sign change (P_a*P_b<0) are DIFFERENT quantities and are never merged; "
                         "the column `sign_changed` of ph_multiconf_pairs_v3.tsv is the CLASS crossing despite its name",
                    build_id=BUILD_SITES, code_version=CODE_VERSION, utc=utc())

    rows.append(dict(design_id="__POOL_ALL__", design_label="pool_all", **block("pool_all_pairs", p)))
    rows.append(dict(design_id="__POOL_MAIN__", design_label="pool_main_eligible",
                     **block("pool_main_eligible_clusters", p[p.main_eligible])))
    for fam, g in p.groupby(p.prep_a.astype(str) + "<->" + p.prep_b.astype(str)):
        rows.append(dict(design_id="__POOL_" + fam + "__", design_label="pool_" + ("af2" if "original" in fam else "boltz_rebuilt"),
                         **block("pool_" + fam, g)))
    for dz in FOCUS:
        g = p[p.design_id == dz]
        rows.append(dict(design_id=dz, design_label=LABEL[dz], **block("focus_design", g)))
        for fam, gg in g.groupby(g.prep_a.astype(str) + "<->" + g.prep_b.astype(str)):
            rows.append(dict(design_id=dz, design_label=LABEL[dz], **block("focus_design_" + fam, gg)))
    df = pd.DataFrame(rows)
    out_p = f"{T}/nr_prep_sensitivity.tsv"
    df.to_csv(out_p, sep="\t", index=False)
    print(f"{len(df)} rows -> {out_p}")
    print(df[df.scope.isin(["pool_all_pairs", "focus_design"])][
        ["design_label", "scope", "n_pairs", "n_class_crossing_dead_band", "n_literal_sign_flip_P_off", "median_abs_dP_off"]].to_string())


# ----------------------------------------------------------------------------------------- step 4: threshold edge
def cmd_edge(a):
    d = load()
    nf = d["ph_noise_floor_v3"]
    rows = []
    for dz in POSITIVE:
        main, sens, pairs, nst, md, pair_by_cl = design_blocks(d, dz)
        nfd = nf[nf.design_id == dz]
        noise = float(nfd.noise_floor.iloc[0]) if len(nfd) and not pd.isna(nfd.noise_floor.iloc[0]) else float("nan")
        base_state, base_ev = m3.rule_v2([mk(c) for c in main], [mk(c) for c in sens], pairs, n_sens_total=nst)
        assert base_state == md.state, f"{dz}: re-run {base_state} != published {md.state}"
        # ---- per-cluster margins
        for c in main:
            for lab, P in (("on", c["P_on"]), ("off", c["P_off"])):
                rows.append(dict(design_id=dz, design_label=LABEL[dz], level="cluster", cluster_id=c["cluster_id"],
                                 family=c["family"], prep=c["primary_prep"], termini=lab, P=_r(P),
                                 cls=int(m3.cls(P)), margin_to_dead_band=_r(abs(P) - m3.DEAD),
                                 on_edge=bool(abs(abs(P) - m3.DEAD) < 0.10),
                                 noise_floor_kcal=_r(noise),
                                 margin_exceeds_noise_floor=(bool(abs(abs(P) - m3.DEAD) > noise) if not math.isnan(noise) else ""),
                                 statistic="", value=float("nan"), threshold=float("nan"), margin=float("nan"),
                                 n_runs=0, n_runs_class1=0, frac_class1="", detail="",
                                 build_id=BUILD_SITES, code_version=CODE_VERSION, utc=utc()))
        # ---- design-level rule statistics and their margins
        for stat, thr in (("frac_pos_on_and_off", m3.FRAC), ("modal_top_frac", m3.FRAC), ("pair_class_agreement", m3.FRAC),
                          ("fam_af2_frac_pos", m3.FAM_FRAC), ("fam_boltz2_frac_pos", m3.FAM_FRAC),
                          ("n_main", m3.MIN_MAIN), ("n_families_main", m3.MIN_FAMILIES)):
            v = base_ev.get(stat)
            rows.append(dict(design_id=dz, design_label=LABEL[dz], level="rule_statistic", cluster_id="", family="", prep="",
                             termini="", P=float("nan"), cls=0, margin_to_dead_band=float("nan"), on_edge="",
                             noise_floor_kcal=_r(noise), margin_exceeds_noise_floor="",
                             statistic=stat, value=_r(v) if v is not None else float("nan"), threshold=thr,
                             margin=_r((v - thr)) if v is not None else float("nan"), n_runs=0, n_runs_class1=0, frac_class1="",
                             detail=("ON THE THRESHOLD (margin 0)" if v is not None and abs(float(v) - thr) < 1e-9 else ""),
                             build_id=BUILD_SITES, code_version=CODE_VERSION, utc=utc()))
        # ---- leave-one-cluster-out (the real rule, imported)
        keep, det = 0, []
        for i, c in enumerate(main):
            sub = [x for j, x in enumerate(main) if j != i]
            pr = [v for k, v in pair_by_cl.items() if k != c["cluster_id"]]
            st_, ev_ = m3.rule_v2([mk(x) for x in sub], [mk(x) for x in sens], [(int(x[0]), int(x[1])) for x in pr], n_sens_total=nst)
            keep += int(st_ == "positive_multisource")
            det.append(f"drop {c['cluster_id'].split('__')[-1]}({c['family']},P_off={c['P_off']:+.3f},cls={m3.cls(c['P_off'])})->{st_}")
        rows.append(dict(design_id=dz, design_label=LABEL[dz], level="leave_one_cluster_out", cluster_id="", family="", prep="",
                         termini="", P=float("nan"), cls=0, margin_to_dead_band=float("nan"), on_edge="",
                         noise_floor_kcal=_r(noise), margin_exceeds_noise_floor="", statistic="leave_one_cluster_out",
                         value=_r(keep / len(main)), threshold=float("nan"), margin=float("nan"), n_runs=len(main),
                         n_runs_class1=keep, frac_class1=_r(keep / len(main)), detail=" | ".join(det),
                         build_id=BUILD_SITES, code_version=CODE_VERSION, utc=utc()))
        # ---- leave-one-predictor-family-out
        fams = sorted(set(c["family"] for c in main))
        kf, detf = 0, []
        for f in fams:
            sub = [x for x in main if x["family"] != f]
            pr = [v for k, v in pair_by_cl.items() if k in [x["cluster_id"] for x in sub]]
            st_, _ = m3.rule_v2([mk(x) for x in sub], [mk(x) for x in sens], [(int(x[0]), int(x[1])) for x in pr], n_sens_total=nst)
            kf += int(st_ == "positive_multisource")
            detf.append(f"drop family {f} (n_main {len(main)}->{len(sub)}) -> {st_}")
        rows.append(dict(design_id=dz, design_label=LABEL[dz], level="leave_one_family_out", cluster_id="", family="", prep="",
                         termini="", P=float("nan"), cls=0, margin_to_dead_band=float("nan"), on_edge="",
                         noise_floor_kcal=_r(noise), margin_exceeds_noise_floor="", statistic="leave_one_family_out",
                         value=_r(kf / len(fams)), threshold=float("nan"), margin=float("nan"), n_runs=len(fams),
                         n_runs_class1=kf, frac_class1=_r(kf / len(fams)),
                         detail=" | ".join(detf) + "  [rule_v2 needs >=2 families with >=2 main clusters, so dropping either "
                                                   "family can never keep class 1: this is a property of the rule]",
                         build_id=BUILD_SITES, code_version=CODE_VERSION, utc=utc()))
    df = pd.DataFrame(rows)
    out_p = f"{T}/nr_threshold_edge.tsv"
    df.to_csv(out_p, sep="\t", index=False)
    print(f"{len(df)} rows -> {out_p}")
    print(df[df.level.isin(["leave_one_cluster_out", "leave_one_family_out"])][
        ["design_label", "statistic", "n_runs", "n_runs_class1", "frac_class1"]].to_string())
    print(df[(df.level == "rule_statistic")][["design_label", "statistic", "value", "threshold", "margin", "detail"]].to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, fn in (("sites", cmd_sites), ("sens", cmd_sens), ("prep", cmd_prep), ("edge", cmd_edge)):
        s = sub.add_parser(n)
        s.set_defaults(fn=fn)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

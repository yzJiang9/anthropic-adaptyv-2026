#!/usr/bin/env python
"""nr_chain_assignment.py - C3 chain-assignment sensitivity of `boltz_target_rebuilt`, EXTENDED to the focus designs.

Chain assignment sensitivity, 2026-10-10.  This is a FORK of
scripts/quality/rebuild_assignment_sensitivity.py (R1a, pre-registered 2026-10-10 03:50Z).  The protocol is NOT changed:
same three assignments, same OUTLIER_* fit parameters, same Q_main definition, same PROPKA protocol hash, same
ph_mechanism_rule_v2 thresholds.  Only the design list and the output paths are new, plus two additional consistency checks that
can only make a positive label HARDER, never easier:

  * rule v2 is taken from the shared module (`ph_multiconf_v3.rule_v2`) instead of being re-implemented locally, so
    ALL conditions are evaluated, including `pair_class_agreement` and `sensitivity_not_mostly_negative`
    (R1a's local copy could not evaluate those two - see R1a_report.md section 9.4).
  * to make the pair condition evaluable, PROPKA is also run on the UNRELAXED rebuilt sensitivity structure of every
    (design, seed, assignment), which is exactly the `paired_structure` that the published build uses for the `fit`
    assignment (tables/ph_multiconf_pairs_v3.tsv, prep_b = boltz_target_rebuilt).  These structures are REPAIRED
    (0 chain breaks), so hard rule 3 ("never PROPKA an unrepaired Boltz complex") is respected.

DESIGNS (set by the task file, before any number of this script existed):
  tnf_710d8f6b6048, tnf_d966d65a9354, tnf_ce93a0f593a3, tnf_ce86350da214, tnf_7c24a9f4c502
ASSIGNMENTS built here: identity, min_clash.  The `fit` assignment is READ from the published build
(tables/ph_clusters_v3.tsv, build r1b_all142_20261010T215549Z_d728b3c8) - nothing is recomputed for it.

OUTPUTS (NR_chain ownership)
  structures_rebuilt_sens2/<design>/boltz_seed<k>_<assign>_human_rebuilt.cif + .json
  structures_relaxed_sens2/<design>/boltz_seed<k>_<assign>_rebuilt_human_relaxed.cif   (GPU, scripts/quality/relax.sbatch)
  work/next_round/chain/                      own PROPKA cache + scratch (NEVER work/quality/v3/propka_cache)
  tables/nr_assignment_sensitivity.tsv        per design x seed x assignment
  tables/nr_assignment_sensitivity_rulev2.tsv per design x assignment (rule v2 state + every condition)

CLI
  nr_chain_assignment.py build    [--assignments identity,min_clash]
  nr_chain_assignment.py list     [--out work/next_round/chain/sens2_relax_list.tsv]
  nr_chain_assignment.py propka   [--nproc 4]
  nr_chain_assignment.py table    [--out tables/nr_assignment_sensitivity.tsv]
  nr_chain_assignment.py verify                 fork-vs-module coordinate equivalence
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/quality")
sys.path.insert(0, f"{PROJ}/scripts/pilot")
sys.path.insert(0, f"{PROJ}/scripts/ph")
import coordinate_quality as cq                                  # noqa: E402
import structure_index as si                                     # noqa: E402
import structure_quality as sq                                   # noqa: E402
import rebuild_boltz_target as rbt                               # noqa: E402  (imported, never edited)
import rebuild_assignment_sensitivity as ras                      # noqa: E402  (imported, never edited; assembly step reused)

DESIGNS = ["tnf_710d8f6b6048", "tnf_d966d65a9354", "tnf_ce93a0f593a3", "tnf_ce86350da214", "tnf_7c24a9f4c502"]
SEEDS = (1, 2, 3, 4, 5, 6)
TARGETS = ("A", "B", "C")
BINDER = "Z"
ASSIGNMENTS = ("identity", "min_clash", "fit")
OUT_ROOT = f"{PROJ}/structures_rebuilt_sens2"
RELAX_ROOT = f"{PROJ}/structures_relaxed_sens2"
WORKDIR = f"{PROJ}/work/next_round/chain"
CLUSTERS = f"{PROJ}/tables/ph_clusters_v3.tsv"
MECH = f"{PROJ}/tables/ph_mechanism_v3.tsv"
PAIRS = f"{PROJ}/tables/ph_multiconf_pairs_v3.tsv"
BUILD_RECORDS = f"{WORKDIR}/build_records.tsv"


def utc():
    return ras.utc()


def cyclic(shift):
    return ras.cyclic(shift)


def build_one(boltz_cif, out_cif, shift, design_id, source):
    """Reuse R1a's forked assembly step verbatim (same geometry, same OUTLIER_* parameters)."""
    return ras.build_with_assignment(boltz_cif, out_cif, cyclic(shift), design_id=design_id, source=source)


# ------------------------------------------------------------------------------------------------------------ build
def cmd_build(a):
    import pandas as pd
    os.makedirs(f"{WORKDIR}/scratch", exist_ok=True)
    want = tuple(a.assignments.split(","))
    rows = []
    for d in DESIGNS:
        preds = {p["source"]: p for p in si.boltz_for([d], ("human",)) if p["canonical"]}
        for k in SEEDS:
            src = f"boltz_seed{k}"
            if src not in preds:
                print(f"  {d} {src}: no Boltz structure", flush=True)
                continue
            bz = preds[src]["path"]
            per_shift = {}
            for s in range(3):
                r = build_one(bz, f"{WORKDIR}/scratch/{d}__{src}__shift{s}.cif", s, d, src)
                per_shift[s] = dict(n_clash=r.get("n_clash_after"), fit=r.get("fit_rmsd_robust_A"),
                                    min_dist=r.get("min_cross_dist_after_A"), status=r.get("status"))
            ok = {s: v for s, v in per_shift.items() if v["status"] == "ok" and v["n_clash"] is not None}
            best_clash = min(ok, key=lambda s: (ok[s]["n_clash"], s)) if ok else 0
            best_fit = min(ok, key=lambda s: (ok[s]["fit"], s)) if ok else 0
            for mode in want:
                shift = 0 if mode == "identity" else best_clash
                out = f"{OUT_ROOT}/{d}/{src}_{mode}_human_rebuilt.cif"
                rec = build_one(bz, out, shift, d, src)
                rec.update(assignment_mode=mode, cyclic_shift=shift, fit_selected_shift=best_fit, min_clash_shift=best_clash,
                           clash_by_shift=json.dumps({s: v["n_clash"] for s, v in per_shift.items()}),
                           fit_by_shift=json.dumps({s: v["fit"] for s, v in per_shift.items()}),
                           fit_shift_spread_A=(round(max(v["fit"] for v in ok.values()) - min(v["fit"] for v in ok.values()), 4)
                                               if ok else None),
                           clash_shift_spread=(max(v["n_clash"] for v in ok.values()) - min(v["n_clash"] for v in ok.values())
                                               if ok else None),
                           identity_equals_fit=bool(best_fit == 0), min_clash_equals_fit=bool(best_clash == best_fit),
                           min_clash_equals_identity=bool(best_clash == 0))
                rows.append(rec)
                print(f"  {d} {src} {mode}: shift={shift} clash={rec.get('n_clash_after')} fit={rec.get('fit_rmsd_robust_A')} "
                      f"clash_by_shift={rec['clash_by_shift']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(BUILD_RECORDS + ".tmp", sep="\t", index=False)
    os.replace(BUILD_RECORDS + ".tmp", BUILD_RECORDS)
    print(f"\n{len(df)} built -> {BUILD_RECORDS}")
    if len(df):
        print(df.groupby("assignment_mode").agg(n=("status", "size"), clash_median=("n_clash_after", "median"),
                                                breaks0=("n_breaks_target_after", lambda s: int((s == 0).sum()))).to_string())
    return 0


def cmd_list(a):
    rows = []
    for cif in sorted(glob.glob(f"{OUT_ROOT}/*/*_human_rebuilt.cif")):
        d = os.path.basename(os.path.dirname(cif))
        base = os.path.basename(cif)[: -len("_human_rebuilt.cif")]
        rows.append((d, f"{base}_rebuilt", "human", cif))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as fh:
        for r in rows:
            fh.write("\t".join(r) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"{len(rows)} structures -> {a.out}")
    return 0


def _relaxed_path(design, source_label):
    return f"{RELAX_ROOT}/{design}/{source_label}_rebuilt_human_relaxed.cif"


def _rebuilt_path(design, source_label):
    return f"{OUT_ROOT}/{design}/{source_label}_human_rebuilt.cif"


def _pm():
    """ph_multiconf_v3 with the cache redirected to NR_chain's own directory (never the shared R1b cache)."""
    import ph_multiconf_v3 as pm
    pm.CACHE = f"{WORKDIR}/propka_cache"
    pm.WORK = f"{WORKDIR}/scratch_propka"
    os.makedirs(pm.CACHE, exist_ok=True)
    os.makedirs(pm.WORK, exist_ok=True)
    return pm


def cmd_propka(a):
    pm = _pm()
    rows = []
    for d in DESIGNS:
        for k in SEEDS:
            for mode in ("identity", "min_clash"):
                lbl = f"boltz_seed{k}_{mode}"
                for p, prep in ((_relaxed_path(d, lbl), "boltz_target_rebuilt_relaxed"),
                                (_rebuilt_path(d, lbl), "boltz_target_rebuilt")):
                    if not os.path.exists(p):
                        continue
                    rows.append(dict(design_id=d, source=lbl, species="human", prep=prep, tool="boltz2", seed=k, model=0,
                                     structure=os.path.relpath(p, PROJ)))
    print(f"{len(rows)} sensitivity structures; cache {pm.CACHE}; protocol {pm.protocol_hash_short()}")
    n_new, n_done = pm.run_structures(rows, variants=("on", "off"), nproc=a.nproc, log=lambda m: print("   " + str(m), flush=True))
    print(f"PROPKA: {n_new} computed, {n_done} cached")
    return 0


def _p_for(path, pm):
    """P_on / P_off / top site of one structure from NR_chain's own cache; None when not cached."""
    if not os.path.exists(path):
        return None
    sha = pm.sha256_file(path)
    out = {}
    for v in ("on", "off"):
        d = pm.load_cache(sha, v)
        out[v] = pm.summarize_sites(pm.p_table(d)) if d is not None else None
    return out


# ------------------------------------------------------------------------------------------------------------ table
def cmd_table(a):
    import pandas as pd
    pm = _pm()
    cl = pd.read_csv(CLUSTERS, sep="\t", low_memory=False)
    mech = pd.read_csv(MECH, sep="\t", low_memory=False)
    pub_pairs = pd.read_csv(PAIRS, sep="\t", low_memory=False)
    build = pd.read_csv(BUILD_RECORDS, sep="\t", low_memory=False) if os.path.exists(BUILD_RECORDS) else pd.DataFrame()
    rows = []
    for d in DESIGNS:
        pub = cl[cl.design_id == d]
        for k in SEEDS:
            src = f"boltz_seed{k}"
            for mode in ASSIGNMENTS:
                if mode == "fit":
                    r = pub[(pub.primary_source == src) & (pub.family == "boltz2")]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    rec = dict(design_id=d, seed=k, source=src, assignment_mode="fit",
                               relaxed_structure=str(r.primary_structure), rebuilt_structure=str(r.paired_structure),
                               published_cluster=str(r.cluster_id), source_of_P="tables/ph_clusters_v3.tsv",
                               published_build_id=str(r.build_id),
                               P_on=r.P_on, P_off=r.P_off, class_on=r.class_on, class_off=r.class_off,
                               top_site_on=r.top_site_on, top_site_off=r.top_site_off, main_eligible=bool(r.main_eligible),
                               Q_main=None, q_fail_reasons="not_recomputed_published_fit")
                    pp = pub_pairs[(pub_pairs.design_id == d) & (pub_pairs.cluster_id == str(r.cluster_id))]
                    if len(pp):
                        rec.update(P_on_paired=pp.iloc[0].P_on_b, P_off_paired=pp.iloc[0].P_off_b,
                                   class_on_paired=int(pp.iloc[0].class_b), pair_source="tables/ph_multiconf_pairs_v3.tsv")
                    b = build[(build.design_id == d) & (build.source == src) & (build.assignment_mode == "identity")] \
                        if len(build) else build
                    if len(b):
                        rec.update(cyclic_shift=int(b.iloc[0].fit_selected_shift), fit_shift_spread_A=b.iloc[0].fit_shift_spread_A,
                                   clash_by_shift=b.iloc[0].clash_by_shift, fit_by_shift=b.iloc[0].fit_by_shift)
                else:
                    lbl = f"{src}_{mode}"
                    relaxed, rebuilt = _relaxed_path(d, lbl), _rebuilt_path(d, lbl)
                    rec = dict(design_id=d, seed=k, source=src, assignment_mode=mode,
                               relaxed_structure=(os.path.relpath(relaxed, PROJ) if os.path.exists(relaxed) else ""),
                               rebuilt_structure=(os.path.relpath(rebuilt, PROJ) if os.path.exists(rebuilt) else ""),
                               published_cluster="", source_of_P=f"recomputed ({os.path.relpath(pm.CACHE, PROJ)})",
                               propka_protocol_hash_short=pm.protocol_hash_short())
                    b = build[(build.design_id == d) & (build.source == src) & (build.assignment_mode == mode)] \
                        if len(build) else build
                    if len(b):
                        bb = b.iloc[0]
                        rec.update(cyclic_shift=bb.cyclic_shift, chain_assignment=bb.chain_assignment,
                                   fit_rmsd_robust_A=bb.fit_rmsd_robust_A, n_clash_rebuilt=bb.n_clash_after,
                                   min_dist_rebuilt_A=bb.min_cross_dist_after_A, clash_by_shift=bb.clash_by_shift,
                                   fit_by_shift=bb.fit_by_shift, fit_shift_spread_A=bb.fit_shift_spread_A,
                                   clash_shift_spread=bb.clash_shift_spread,
                                   min_clash_equals_fit=bb.min_clash_equals_fit, identity_equals_fit=bb.identity_equals_fit)
                    if os.path.exists(relaxed):
                        q = cq.assess_structure(relaxed, source=src, design_id=d, species="human", prep="relaxed")
                        rec.update(Q_main=bool(q["Q_main"]), q_fail_reasons=q["q_fail_reasons"], n_breaks_total=q["n_breaks_total"],
                                   n_clash_relaxed=q["n_clash_pairs_elementaware"], relax_pose_status=q["relax_pose_status"],
                                   structure_sha256=q["structure_sha256"])
                        cq.clear_model_cache()
                        pp = _p_for(relaxed, pm)
                        for v in ("on", "off"):
                            if pp and pp[v]:
                                rec[f"P_{v}"] = round(pp[v]["P"], 6)
                                rec[f"top_site_{v}"] = pp[v]["top_pos_key"]
                                rec[f"n_in_shell_{v}"] = pp[v]["n_in_shell"]
                                rec[f"class_{v}"] = pm.cls(pp[v]["P"])
                            else:
                                rec[f"P_{v}"] = float("nan")
                                rec[f"class_{v}"] = None
                        rec["main_eligible"] = bool(q["Q_main"] and str(q["relax_pose_status"]) in ("pose_kept", "", "nan", "None"))
                    else:
                        rec.update(Q_main=None, main_eligible=None)
                    qp = _p_for(rebuilt, pm)
                    if qp and qp["on"]:
                        rec["P_on_paired"] = round(qp["on"]["P"], 6)
                        rec["class_on_paired"] = pm.cls(qp["on"]["P"])
                        rec["pair_source"] = "recomputed (unrelaxed rebuilt, this experiment)"
                    if qp and qp["off"]:
                        rec["P_off_paired"] = round(qp["off"]["P"], 6)
                rows.append(rec)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df["build_utc"] = utc()
    df.to_csv(a.out + ".tmp", sep="\t", index=False)
    os.replace(a.out + ".tmp", a.out)
    print(f"{len(df)} rows -> {a.out}")

    # ---------------- rule v2 per (design, assignment), using the SHARED module implementation
    print("\n=== ph_multiconf_v3.rule_v2 per assignment (AF2 clusters unchanged, from tables/ph_clusters_v3.tsv) ===")
    summ = []
    for d in DESIGNS:
        af2 = cl[(cl.design_id == d) & (cl.family == "af2")]
        af2_main = af2[af2.main_eligible.astype(str) == "True"]
        n_sens_pub = int(mech[mech.design_id == d].iloc[0].n_sensitivity_total) if len(mech[mech.design_id == d]) else 0
        af2_cl = [dict(P_on=float(r.P_on), P_off=float(r.P_off), top_on=(None if pd.isna(r.top_site_on) else str(r.top_site_on)),
                       top_off=(None if pd.isna(r.top_site_off) else str(r.top_site_off)), families=["af2"])
                  for _, r in af2_main.iterrows()]
        af2_pairs = [(int(r.class_a), int(r.class_b)) for _, r in
                     pub_pairs[(pub_pairs.design_id == d) & (pub_pairs.prep_a == "relaxed")].iterrows()]
        for mode in ASSIGNMENTS:
            s = df[(df.design_id == d) & (df.assignment_mode == mode)]
            bz_main, bz_sens, pairs, notes = [], [], list(af2_pairs), []
            for _, r in s.iterrows():
                if r.get("P_on") is None or (isinstance(r.get("P_on"), float) and np.isnan(r.get("P_on"))):
                    notes.append(f"seed{int(r.seed)}:no_P")
                    continue
                c = dict(P_on=float(r.P_on), P_off=float(r.P_off),
                         top_on=(None if pd.isna(r.get("top_site_on")) else str(r.get("top_site_on"))),
                         top_off=(None if pd.isna(r.get("top_site_off")) else str(r.get("top_site_off"))), families=["boltz2"])
                (bz_main if bool(r.get("main_eligible")) else bz_sens).append(c)
                if not bool(r.get("main_eligible")):
                    notes.append(f"seed{int(r.seed)}:not_main({r.get('q_fail_reasons')})")
                cop = r.get("class_on_paired")
                if cop is not None and not (isinstance(cop, float) and np.isnan(cop)):
                    pairs.append((int(pm.cls(float(r.P_on))), int(cop)))
                else:
                    notes.append(f"seed{int(r.seed)}:no_pair")
            clusters = af2_cl + bz_main
            n_sens_total = (n_sens_pub if mode == "fit" else n_sens_pub + len(bz_sens))
            state, ev = pm.rule_v2(clusters, bz_sens, pairs, n_sens_total=n_sens_total)
            row = dict(design_id=d, assignment_mode=mode, state=state,
                       published_state=(str(mech[mech.design_id == d].iloc[0].state) if len(mech[mech.design_id == d]) else ""),
                       n_main=ev["n_main"], n_main_af2=len(af2_cl), n_main_boltz=len(bz_main),
                       n_families_main=ev["n_families_main"], families_main=ev["families_main"],
                       frac_pos_on_and_off=round(ev["frac_pos_on_and_off"], 4), frac_neg_on_and_off=round(ev["frac_neg_on_and_off"], 4),
                       fam_af2_frac_pos=ev.get("fam_af2_frac_pos"), fam_boltz_frac_pos=ev.get("fam_boltz2_frac_pos"),
                       fam_af2_frac_neg=ev.get("fam_af2_frac_neg"), fam_boltz_frac_neg=ev.get("fam_boltz2_frac_neg"),
                       modal_top_site=ev["modal_top_site"], modal_top_frac=ev["modal_top_frac"],
                       modal_top_site_is_terminus=ev["modal_top_site_is_terminus"],
                       pair_class_agreement=ev["pair_class_agreement"], n_pairs=ev["n_pairs"],
                       n_sensitivity=ev["n_sensitivity"], n_sensitivity_total=ev["n_sensitivity_total"],
                       sensitivity_block_evaluable=ev["sensitivity_block_evaluable"], frac_sens_neg=ev.get("frac_sens_neg"),
                       insufficient_evidence=ev["insufficient_evidence"], leaning=ev.get("leaning", ""),
                       P_off_median_main=ev["P_off_median_main"], P_off_q25_main=ev["P_off_q25_main"],
                       P_on_median_main=ev["P_on_median_main"],
                       P_off_median_boltz=(round(float(np.median([c["P_off"] for c in bz_main])), 4) if bz_main else None),
                       n_boltz_seeds_with_P=len(bz_main) + len(bz_sens), conditions_not_evaluated="",
                       notes=";".join(notes), reason=ev.get("reason", ""), check_pos=ev.get("check_pos", ""),
                       check_neg=ev.get("check_neg", ""), rule_version=ev["rule_version"],
                       propka_protocol_hash_short=pm.protocol_hash_short(), build_utc=utc())
            if mode == "fit":
                row["conditions_not_evaluated"] = ""
            elif len(pairs) < len(af2_pairs) + len(bz_main) + len(bz_sens):
                row["conditions_not_evaluated"] = "pair_class_agreement incomplete (some seeds have no paired P)"
            summ.append(row)
            print(f"{d} {mode:10s}: n_main={row['n_main']} fam={row['n_families_main']} "
                  f"frac_pos_on_off={row['frac_pos_on_and_off']:.3f} af2_pos={row['fam_af2_frac_pos']} "
                  f"bz_pos={row['fam_boltz_frac_pos']} modal={row['modal_top_site']}@{row['modal_top_frac']:.2f} "
                  f"pair_agree={row['pair_class_agreement']} P_off_med={row['P_off_median_main']} -> {state}"
                  f"   [published: {row['published_state']}]", flush=True)
    sdf = pd.DataFrame(summ)
    sout = a.out.replace(".tsv", "_rulev2.tsv")
    sdf.to_csv(sout + ".tmp", sep="\t", index=False)
    os.replace(sout + ".tmp", sout)
    print(f"\n{len(sdf)} rows -> {sout}")
    # robustness verdict per design
    print("\n=== label robustness per design ===")
    for d in DESIGNS:
        st = {r["assignment_mode"]: r["state"] for r in summ if r["design_id"] == d}
        print(f"{d}: identity={st.get('identity')} min_clash={st.get('min_clash')} fit={st.get('fit')} "
              f"-> {'ROBUST' if len(set(st.values())) == 1 else 'NOT ROBUST'}")
    return 0


def cmd_verify(a):
    """Forcing the module's own chosen assignment must reproduce rebuild_boltz_target.rebuild()'s coordinates."""
    import pandas as pd
    reg = pd.read_csv(f"{PROJ}/tables/boltz_target_rebuild_v3.tsv", sep="\t", low_memory=False)
    sub = reg[reg.design_id.isin(DESIGNS)]
    if not len(sub):
        print("no rebuilt registry rows for these designs; falling back to the published paired_structure files")
        cl = pd.read_csv(CLUSTERS, sep="\t", low_memory=False)
        sub = cl[(cl.design_id.isin(DESIGNS)) & (cl.family == "boltz2")].head(5)
        sub = pd.DataFrame([dict(design_id=r.design_id, source=r.primary_source, rebuilt_structure=r.paired_structure)
                            for _, r in sub.iterrows()])
    n = 0
    for _, r in sub.head(5).iterrows():
        ref = os.path.join(PROJ, r.rebuilt_structure)
        side = ref[:-4] + ".json"
        if not os.path.exists(ref) or not os.path.exists(side):
            print(f"  [skip] {r.design_id} {r.source}: no rebuilt structure/sidecar")
            continue
        sc = json.load(open(side))
        shift = int(sc.get("best_cycle_shift", sc.get("cyclic_shift", 0)))
        bz = os.path.join(PROJ, sc["input_boltz"])
        out = f"{WORKDIR}/verify/{r.design_id}__{r.source}__shift{shift}.cif"
        rec = build_one(bz, out, shift, r.design_id, r.source)
        A, B = sq.load_atoms(ref), sq.load_atoms(out)
        same = len(A["chain"]) == len(B["chain"])
        dmax = float(np.abs(A["xyz"] - B["xyz"]).max()) if same else float("inf")
        ok = same and dmax < 1e-6
        print(f"  [{'ok ' if ok else 'FAIL'}] {r.design_id} {r.source} shift={shift}: atoms {len(A['chain'])} vs {len(B['chain'])}, "
              f"max|dxyz|={dmax:.2e}, fit {sc.get('fit_rmsd_robust_A')} vs {rec.get('fit_rmsd_robust_A')}")
        if not ok:
            return 1
        n += 1
    print(f"fork reproduces the module on {n}/{n} structures")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--assignments", default="identity,min_clash")
    l = sub.add_parser("list")
    l.add_argument("--out", default=f"{WORKDIR}/sens2_relax_list.tsv")
    p = sub.add_parser("propka")
    p.add_argument("--nproc", type=int, default=4)
    t = sub.add_parser("table")
    t.add_argument("--out", default=f"{PROJ}/tables/nr_assignment_sensitivity.tsv")
    sub.add_parser("verify")
    a = ap.parse_args()
    return dict(build=cmd_build, list=cmd_list, propka=cmd_propka, table=cmd_table, verify=cmd_verify)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

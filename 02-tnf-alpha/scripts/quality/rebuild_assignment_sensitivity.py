#!/usr/bin/env python
"""rebuild_assignment_sensitivity.py - C3 chain-assignment sensitivity of the `boltz_target_rebuilt` preparation.

PRE-REGISTERED DESIGN (written 2026-10-10 ~03:50Z by the coordinator, BEFORE any result of this script existed; see
reports/redesign_20261010/R1a_report.md section 9).  Nothing here may be tuned after seeing a number.

WHY.  Verification wave 1 finding F02: in rebuild_boltz_target.py the C3 chain assignment (which prepared protomer is
superposed onto which Boltz target chain) is chosen by the LOWEST robust fit RMSD, but for a C3-symmetric homotrimer the
three cyclic assignments differ by only ~0.01-0.02 A (median spread 0.0156 A, 89/96 below 0.05 A), while the choice changes
the binder-target clash count a lot.  Only 22/96 rebuilt structures picked the identity assignment, although the Boltz YAML
(scripts/pilot/make_boltz_inputs.py: chain_id [A,B,C], template_id [A,B,C], force: true) implies the IDENTITY map
template chain X -> model chain X.  tables/ph_clusters_v3.tsv shows that db5 and 53fc are class 1 (positive_multisource)
only because 6 of their 8 main clusters are rebuilt Boltz clusters, and 53fc sits exactly on the 0.75 boundary, so a single
seed flipping out of 'positive' would change its class.  This script asks whether the class survives the assignment choice.

THREE ASSIGNMENTS (per design x Boltz human seed)
  (i)   identity   : prepared chain A->A, B->B, C->C   (what the forced-template YAML implies)
  (ii)  min_clash  : of the 3 cyclic assignments, the one with the FEWEST binder-target element-aware clash pairs,
                     decided on the UNRELAXED rebuilt structure (ties -> the lower cyclic shift, deterministic)
  (iii) fit        : the existing fit-selected assignment (lowest robust fit RMSD) - already built in structures_rebuilt/
                     by rebuild_boltz_target.py and already relaxed by R1b into
                     structures_relaxed/<design>/boltz_seed<k>_rebuilt_human_relaxed.cif; this script only READS it.

The module rebuild_boltz_target.rebuild() has no assignment parameter, so the assembly step is FORKED here (the coordinator
forbade editing the module while R1b's pipelines import it at run time).  Everything that can be reused is imported and
called: robust_superpose(), _ca_by_chain(), _clash_residues(), PREPARED_HUMAN, the OUTLIER_* parameters, and
coordinate_quality.assess_structure() / pose_rmsd().  No threshold is redefined; the fork is byte-for-byte the same
geometry as the module apart from the fixed assignment (asserted in `verify` below: forcing the module's own chosen
assignment reproduces the module's output coordinates).

OUTPUTS (all new paths, R1a ownership)
  structures_rebuilt_sens/<design>/boltz_seed<k>_<assign>_human_rebuilt.cif + .json sidecar
  work/quality/v3/R1a_sens/            PROPKA cache + scratch for THIS experiment only (never the shared cache)
  work/quality/v3/R1a_sens/sens_relax_list.tsv   relax list (make_relax_list.py 4-column format) for scripts/quality/relax.sbatch
  tables/boltz_rebuild_assignment_sensitivity_v3.tsv

CLI
  rebuild_assignment_sensitivity.py build   [--ids FILE] [--assignments identity,min_clash]
  rebuild_assignment_sensitivity.py list    --out work/quality/v3/R1a_sens/sens_relax_list.tsv
  rebuild_assignment_sensitivity.py propka  [--nproc 4]        PROPKA on the relaxed sensitivity structures (own cache)
  rebuild_assignment_sensitivity.py table   [--out tables/boltz_rebuild_assignment_sensitivity_v3.tsv]
  rebuild_assignment_sensitivity.py verify                     fork-vs-module equivalence check
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, HERE)
sys.path.insert(0, f"{PROJ}/scripts/pilot")
sys.path.insert(0, f"{PROJ}/scripts/ph")
import structure_quality as sq                                  # noqa: E402
import structure_index as si                                    # noqa: E402
import coordinate_quality as cq                                 # noqa: E402
import rebuild_boltz_target as rbt                              # noqa: E402  (imported, never edited)
import relax_restrained as rr                                   # noqa: E402  (set_label_seq_ids)

DESIGNS = ["tnf_db5e518eb906", "tnf_53fc93d7102e", "tnf_6f7731a6dde0", "tnf_bf56a638a2d7"]
SEEDS = (1, 2, 3, 4, 5, 6)
TARGETS = ("A", "B", "C")
BINDER = "Z"
OUT_ROOT = f"{PROJ}/structures_rebuilt_sens"
RELAX_ROOT = f"{PROJ}/structures_relaxed_sens"
SENS = f"{PROJ}/work/quality/v3/R1a_sens"
ASSIGNMENTS = ("identity", "min_clash", "fit")


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cyclic(shift):
    """{prepared_chain: boltz_chain} for cyclic shift k (0 = identity)."""
    return {tc: TARGETS[(i + shift) % 3] for i, tc in enumerate(TARGETS)}


# --------------------------------------------------------------------------------------------- forked assembly step
def build_with_assignment(boltz_cif, out_cif, assignment, target_cif=None, design_id=None, source=None, species="human",
                          write=True):
    """rebuild_boltz_target.rebuild() with the C3 assignment FIXED instead of chosen by fit RMSD.

    assignment: {prepared_chain: boltz_chain}.  The global rigid transform is still a single robust Kabsch fit of the whole
    prepared trimer onto the Boltz target chains under that correspondence, with the module's own OUTLIER_* parameters."""
    import gemmi
    target_cif = target_cif or rbt.PREPARED_HUMAN
    rec = dict(design_id=design_id or "", source=source or "", species=species, prep="boltz_target_rebuilt",
               protocol=rbt.PROTOCOL, assignment_mode="", chain_assignment=",".join(f"{a}->{b}" for a, b in assignment.items()),
               input_boltz=cq._rel(boltz_cif), input_target=cq._rel(target_cif), utc=utc(), status="ok", error="",
               outlier_params=f"OUTLIER_MIN_A={rbt.OUTLIER_MIN_A},OUTLIER_K={rbt.OUTLIER_K},"
                               f"OUTLIER_ITERS={rbt.OUTLIER_ITERS},OUTLIER_MAX_FRAC={rbt.OUTLIER_MAX_FRAC}")
    try:
        rec["input_boltz_sha256"] = sq.sha256(boltz_cif)
        rec["input_target_sha256"] = sq.sha256(target_cif)
        bst, bca = rbt._ca_by_chain(boltz_cif, set(TARGETS) | {BINDER})
        tst, tca = rbt._ca_by_chain(target_cif, set(TARGETS))
        P, Q, lab = [], [], []
        for tc in TARGETS:
            bc = assignment[tc]
            if tc not in tca or bc not in bca:
                rec.update(status="failed", error=f"chain missing {tc}->{bc}")
                return rec
            for rn in sorted(set(tca[tc]) & set(bca[bc])):
                P.append(tca[tc][rn])
                Q.append(bca[bc][rn])
                lab.append(f"{tc}->{bc}:{rn}")
        if len(P) < 10:
            rec.update(status="failed", error="no superposable CA set")
            return rec
        fit = rbt.robust_superpose(P, Q, lab)
        R, t = fit["R"], fit["t"]
        rec.update(fit_rmsd_robust_A=round(fit["rmsd_robust"], 4), fit_rmsd_all_A=round(fit["rmsd_all"], 4),
                   n_ca_used=fit["n_used"], n_ca_rejected=fit["n_rejected"],
                   # F13: record the FULL rejected list, not a 40-label truncation
                   rejected_residues=";".join(fit["rejected"]), n_rejected_listed=len(fit["rejected"]))
        inv = {v: k for k, v in assignment.items()}
        st = gemmi.Structure()
        st.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
        model = gemmi.Model("1")
        for bc in TARGETS:
            src_ch = [c for c in tst[0] if c.name == inv[bc]][0]
            ch = gemmi.Chain(bc)
            for r in src_ch:
                nr = gemmi.Residue()
                nr.name = r.name
                nr.seqid = gemmi.SeqId(r.seqid.num, " ")
                for a in r:
                    if a.element.name.upper() in ("H", "D"):
                        continue
                    na = gemmi.Atom()
                    na.name = a.name
                    na.element = a.element
                    p = np.array([a.pos.x, a.pos.y, a.pos.z]) @ R + t
                    na.pos = gemmi.Position(*p)
                    na.b_iso = a.b_iso
                    na.occ = 1.0
                    nr.add_atom(na)
                if len(nr):
                    ch.add_residue(nr)
            model.add_chain(ch)
        bsrc = [c for c in bst[0] if c.name == BINDER]
        if not bsrc:
            rec.update(status="failed", error="binder chain absent")
            return rec
        ch = gemmi.Chain(BINDER)
        for r in bsrc[0]:                                        # binder coordinates UNCHANGED
            nr = gemmi.Residue()
            nr.name = r.name
            nr.seqid = gemmi.SeqId(r.seqid.num, " ")
            for a in r:
                if a.element.name.upper() in ("H", "D"):
                    continue
                na = gemmi.Atom()
                na.name = a.name
                na.element = a.element
                na.pos = gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
                na.b_iso = a.b_iso
                na.occ = 1.0
                nr.add_atom(na)
            ch.add_residue(nr)
        model.add_chain(ch)
        st.add_model(model)
        rr.set_label_seq_ids(st)
        if not write:
            rec["status"] = "dry_run"
            return rec
        os.makedirs(os.path.dirname(out_cif), exist_ok=True)
        tmp = out_cif + ".tmp"
        st.make_mmcif_document().write_file(tmp)
        os.replace(tmp, out_cif)
        rec.update(rebuilt_structure=cq._rel(out_cif), rebuilt_sha256=sq.sha256(out_cif))
        q = cq.assess_structure(out_cif, binder=BINDER, targets=TARGETS, source=source, design_id=design_id,
                                species=species, prep="boltz_target_rebuilt")
        rec.update(n_breaks_target_after=q["n_breaks_target"], n_breaks_binder_after=q["n_breaks_binder"],
                   n_clash_after=q["n_clash_pairs_elementaware"], min_cross_dist_after_A=q["min_cross_chain_heavy_dist_A"],
                   n_missing_heavy_after=q["n_missing_heavy"],
                   n_missing_heavy_doc_excluded_after=q["n_missing_heavy_doc_excluded"],
                   Q_main_rebuilt=q["Q_main"], q_fail_rebuilt=q["q_fail_reasons"],
                   clash_residues_after=rbt._clash_residues(out_cif) if q["n_clash_pairs_elementaware"] else "")
        pr = cq.pose_rmsd(boltz_cif, out_cif, TARGETS, BINDER)
        rec["pose_rmsd_vs_boltz_A"] = pr["rmsd_A"] if not pr["error"] else float("nan")
        cq.clear_model_cache()
        with open(out_cif[:-4] + ".json", "w") as fh:
            json.dump({k: (v.item() if isinstance(v, (np.floating, np.integer, np.bool_)) else v) for k, v in rec.items()},
                      fh, indent=1, default=str)
        return rec
    except Exception as e:
        import traceback
        rec.update(status="failed", error=f"{type(e).__name__}: {e} | {traceback.format_exc().splitlines()[-1]}"[:300])
        return rec


def clash_of_assignment(boltz_cif, shift, design_id, source):
    """binder-target element-aware clash pairs of the UNRELAXED rebuilt structure under cyclic `shift` (scratch build)."""
    tmp_out = f"{SENS}/scratch/{design_id}__{source}__shift{shift}.cif"
    rec = build_with_assignment(boltz_cif, tmp_out, cyclic(shift), design_id=design_id, source=source, write=True)
    return rec


def cmd_build(a):
    import pandas as pd
    os.makedirs(f"{SENS}/scratch", exist_ok=True)
    rows = []
    want = tuple(a.assignments.split(","))
    for d in a.ids:
        preds = {p["source"]: p for p in si.boltz_for([d], ("human",)) if p["canonical"]}
        for k in SEEDS:
            src = f"boltz_seed{k}"
            if src not in preds:
                print(f"  {d} {src}: no Boltz structure", flush=True)
                continue
            bz = preds[src]["path"]
            # decide min_clash over the 3 cyclic assignments on the unrelaxed rebuilt structure
            per_shift = {}
            for s in range(3):
                r = clash_of_assignment(bz, s, d, src)
                per_shift[s] = dict(n_clash=r.get("n_clash_after"), fit=r.get("fit_rmsd_robust_A"),
                                    min_dist=r.get("min_cross_dist_after_A"), status=r.get("status"))
            ok = {s: v for s, v in per_shift.items() if v["status"] == "ok" and v["n_clash"] is not None}
            best_clash = min(ok, key=lambda s: (ok[s]["n_clash"], s)) if ok else 0
            best_fit = min(ok, key=lambda s: (ok[s]["fit"], s)) if ok else 0
            for mode in want:
                shift = 0 if mode == "identity" else best_clash
                out = f"{OUT_ROOT}/{d}/{src}_{mode}_human_rebuilt.cif"
                rec = build_with_assignment(bz, out, cyclic(shift), design_id=d, source=src)
                rec.update(assignment_mode=mode, cyclic_shift=shift, fit_selected_shift=best_fit,
                           min_clash_shift=best_clash, clash_by_shift=json.dumps({s: v["n_clash"] for s, v in per_shift.items()}),
                           fit_by_shift=json.dumps({s: v["fit"] for s, v in per_shift.items()}),
                           fit_shift_spread_A=(round(max(v["fit"] for v in ok.values()) - min(v["fit"] for v in ok.values()), 4)
                                               if ok else None),
                           identity_equals_fit=bool(best_fit == 0), min_clash_equals_fit=bool(best_clash == best_fit),
                           min_clash_equals_identity=bool(best_clash == 0))
                rows.append(rec)
                print(f"  {d} {src} {mode}: shift={shift} clash={rec.get('n_clash_after')} "
                      f"fit={rec.get('fit_rmsd_robust_A')} clash_by_shift={rec['clash_by_shift']}", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(SENS, exist_ok=True)
    out = f"{SENS}/build_records.tsv"
    df.to_csv(out + ".tmp", sep="\t", index=False)
    os.replace(out + ".tmp", out)
    print(f"\n{len(df)} built -> {out}")
    if len(df):
        print(df.groupby("assignment_mode").agg(n=("status", "size"), clash_median=("n_clash_after", "median"),
                                                breaks0=("n_breaks_target_after", lambda s: int((s == 0).sum()))).to_string())
    return 0


def cmd_list(a):
    """relax list in make_relax_list.py format; source carries the assignment so the relaxed file name is unambiguous."""
    import glob
    rows = []
    for cif in sorted(glob.glob(f"{OUT_ROOT}/*/*_human_rebuilt.cif")):
        d = os.path.basename(os.path.dirname(cif))
        base = os.path.basename(cif)[: -len("_human_rebuilt.cif")]       # boltz_seed3_identity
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


def cmd_propka(a):
    """PROPKA on the relaxed sensitivity structures, in R1a's OWN cache (never the shared one)."""
    import ph_multiconf_v3 as pm
    pm.CACHE = f"{SENS}/propka_cache"                     # redirect: do not touch work/quality/v3/propka_cache
    pm.WORK = f"{SENS}/scratch_propka"
    os.makedirs(pm.CACHE, exist_ok=True)
    os.makedirs(pm.WORK, exist_ok=True)
    rows = []
    for d in DESIGNS:
        for k in SEEDS:
            for mode in ("identity", "min_clash"):
                p = _relaxed_path(d, f"boltz_seed{k}_{mode}")
                if not os.path.exists(p):
                    continue
                rows.append(dict(design_id=d, source=f"boltz_seed{k}_{mode}", species="human",
                                 prep="boltz_target_rebuilt_relaxed", tool="boltz2", seed=k, model=0,
                                 structure=os.path.relpath(p, PROJ)))
    print(f"{len(rows)} relaxed sensitivity structures; cache {pm.CACHE}")
    n_new, n_done = pm.run_structures(rows, variants=("on", "off"), nproc=a.nproc,
                                      log=lambda m: print("   " + str(m), flush=True))
    print(f"PROPKA: {n_new} computed, {n_done} cached")
    return 0


def _p_for(path, pm):
    sha = pm.sha256_file(path)
    out = {}
    for v in ("on", "off"):
        d = pm.load_cache(sha, v)
        if d is None:
            out[v] = None
            continue
        s = pm.summarize_sites(pm.p_table(d))
        out[v] = s
    return out


def cmd_table(a):
    import pandas as pd
    import ph_multiconf_v3 as pm
    pm.CACHE = f"{SENS}/propka_cache"
    cl = pd.read_csv(f"{PROJ}/tables/ph_clusters_v3.tsv", sep="\t", low_memory=False)
    build = pd.read_csv(f"{SENS}/build_records.tsv", sep="\t", low_memory=False)
    rows = []
    for d in DESIGNS:
        pub = cl[(cl.design_id == d)]
        for k in SEEDS:
            src = f"boltz_seed{k}"
            for mode in ASSIGNMENTS:
                if mode == "fit":
                    r = pub[(pub.primary_source == src) & (pub.family == "boltz2")]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    relaxed = os.path.join(PROJ, str(r.primary_structure))
                    rec = dict(design_id=d, seed=k, source=src, assignment_mode="fit",
                               relaxed_structure=str(r.primary_structure), published_cluster=str(r.cluster_id),
                               P_on=r.P_on, P_off=r.P_off, class_on=r.class_on, class_off=r.class_off,
                               top_site_on=r.top_site_on, top_site_off=r.top_site_off,
                               main_eligible=r.main_eligible, source_of_P="tables/ph_clusters_v3.tsv")
                    b = build[(build.design_id == d) & (build.source == src) & (build.assignment_mode == "identity")]
                    if len(b):
                        rec.update(cyclic_shift=int(b.iloc[0].fit_selected_shift),
                                   fit_shift_spread_A=b.iloc[0].fit_shift_spread_A,
                                   clash_by_shift=b.iloc[0].clash_by_shift)
                else:
                    relaxed = _relaxed_path(d, f"{src}_{mode}")
                    b = build[(build.design_id == d) & (build.source == src) & (build.assignment_mode == mode)]
                    rec = dict(design_id=d, seed=k, source=src, assignment_mode=mode,
                               relaxed_structure=os.path.relpath(relaxed, PROJ) if os.path.exists(relaxed) else "",
                               published_cluster="", source_of_P=f"recomputed ({SENS.replace(PROJ + '/', '')}/propka_cache)")
                    if len(b):
                        bb = b.iloc[0]
                        rec.update(cyclic_shift=bb.cyclic_shift, chain_assignment=bb.chain_assignment,
                                   rebuilt_structure=bb.rebuilt_structure, fit_rmsd_robust_A=bb.fit_rmsd_robust_A,
                                   n_clash_rebuilt=bb.n_clash_after, min_dist_rebuilt_A=bb.min_cross_dist_after_A,
                                   clash_by_shift=bb.clash_by_shift, fit_by_shift=bb.fit_by_shift,
                                   fit_shift_spread_A=bb.fit_shift_spread_A, min_clash_equals_fit=bb.min_clash_equals_fit,
                                   identity_equals_fit=bb.identity_equals_fit)
                    if os.path.exists(relaxed):
                        q = cq.assess_structure(relaxed, source=src, design_id=d, species="human", prep="relaxed")
                        rec.update(Q_main=q["Q_main"], q_fail_reasons=q["q_fail_reasons"],
                                   n_breaks_total=q["n_breaks_total"], n_clash_relaxed=q["n_clash_pairs_elementaware"],
                                   relax_pose_status=q["relax_pose_status"], structure_sha256=q["structure_sha256"])
                        pp = _p_for(relaxed, pm)
                        for v in ("on", "off"):
                            if pp[v]:
                                rec[f"P_{v}"] = round(pp[v]["P"], 6)
                                rec[f"top_site_{v}"] = pp[v]["top_pos_key"]
                                rec[f"n_in_shell_{v}"] = pp[v]["n_in_shell"]
                            else:
                                rec[f"P_{v}"] = float("nan")
                        for v in ("on", "off"):
                            p = rec.get(f"P_{v}")
                            rec[f"class_{v}"] = (1 if (p == p and p >= pm.DEAD) else (-1 if (p == p and p <= -pm.DEAD) else 0)) if p == p else None
                    else:
                        rec["Q_main"] = None
                rows.append(rec)
    df = pd.DataFrame(rows)
    out = a.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    df.to_csv(out + ".tmp", sep="\t", index=False)
    os.replace(out + ".tmp", out)
    print(f"{len(df)} rows -> {out}")
    # ---- per design: what rule v2 would give if the Boltz clusters came from (i) or (ii) instead of (iii)
    print("\n=== rule v2 recomputation per assignment (AF2 clusters unchanged, taken from tables/ph_clusters_v3.tsv) ===")
    summary = []
    for d in DESIGNS:
        af2 = cl[(cl.design_id == d) & (cl.family == "af2") & (cl.main_eligible.astype(str) == "True")]
        for mode in ASSIGNMENTS:
            s = df[(df.design_id == d) & (df.assignment_mode == mode)]
            s = s[s.Q_main.astype(str).isin(["True"])] if mode != "fit" else s[s.main_eligible.astype(str) == "True"]
            res = _rule_v2(af2, s, d, mode)
            summary.append(res)
            print(f"{d} {mode:10s}: n_main={res['n_main']} fam={res['n_families_main']} "
                  f"frac_pos_on_off={res['frac_pos_on_and_off']:.3f} af2_pos={res['fam_af2_frac_pos']:.2f} "
                  f"boltz_pos={res['fam_boltz_frac_pos']:.2f} modal={res['modal_top_site']}@{res['modal_top_frac']:.2f} "
                  f"P_off_median={res['P_off_median_main']} -> {res['state']}")
    sdf = pd.DataFrame(summary)
    sout = out.replace(".tsv", "_rulev2.tsv")
    sdf.to_csv(sout + ".tmp", sep="\t", index=False)
    os.replace(sout + ".tmp", sout)
    print(f"\n{len(sdf)} rows -> {sout}")
    return 0


def _rule_v2(af2_rows, boltz_rows, design_id, mode):
    """ph_mechanism_rule_v2 (selection_rules_v4.md section 3) applied EXACTLY as written to AF2 (published) + Boltz (this
    assignment).  No threshold is changed: DEAD 0.30 is already in the class_on/class_off columns, FRAC = 0.75."""
    FRAC = 0.75
    con, coff, tops, poffs, pons, fams = [], [], [], [], [], []
    for _, r in af2_rows.iterrows():
        con.append(int(r.class_on)); coff.append(int(r.class_off)); tops.append(str(r.top_site_off))
        poffs.append(float(r.P_off)); pons.append(float(r.P_on)); fams.append("af2")
    for _, r in boltz_rows.iterrows():
        if r.get("class_on") is None or r.get("class_off") is None:
            continue
        con.append(int(r["class_on"])); coff.append(int(r["class_off"])); tops.append(str(r.get("top_site_off")))
        poffs.append(float(r["P_off"])); pons.append(float(r["P_on"])); fams.append("boltz2")
    n = len(con)
    a, b = np.array(con), np.array(coff)
    fam = np.array(fams)
    pos_both = float(np.mean((a == 1) & (b == 1))) if n else 0.0
    neg_both = float(np.mean((a == -1) & (b == -1))) if n else 0.0
    def famfrac(f, v):
        m = fam == f
        return float(np.mean((a[m] == v) & (b[m] == v))) if m.any() else 0.0
    from collections import Counter
    cnt = Counter([t for t in tops if t and t != "nan"])
    modal, modal_frac = (cnt.most_common(1)[0][0], cnt.most_common(1)[0][1] / n) if (cnt and n) else (None, 0.0)
    not_term = bool(modal and not str(modal).endswith(("Nterm", "Cterm")))
    n_fam = len(set(fams))
    per_fam = Counter(fams)
    insufficient = (n < 4) or not (n_fam >= 2 and all(per_fam[f] >= 2 for f in per_fam))
    cls1 = (pos_both >= FRAC and modal is not None and modal_frac >= FRAC and not_term
            and all(famfrac(f, 1) >= 0.5 for f in per_fam))
    cls3 = (neg_both >= FRAC and all(famfrac(f, -1) >= 0.5 for f in per_fam))
    state = "unstable_or_unresolved"
    if insufficient:
        state = "unstable_or_unresolved"
    elif cls1:
        state = "positive_multisource"
    elif cls3:
        state = "negative_persistent"
    return dict(design_id=design_id, assignment_mode=mode, n_main=n, n_families_main=n_fam,
                n_main_af2=per_fam.get("af2", 0), n_main_boltz=per_fam.get("boltz2", 0),
                frac_pos_on_and_off=pos_both, frac_neg_on_and_off=neg_both,
                fam_af2_frac_pos=famfrac("af2", 1), fam_boltz_frac_pos=famfrac("boltz2", 1),
                fam_af2_frac_neg=famfrac("af2", -1), fam_boltz_frac_neg=famfrac("boltz2", -1),
                modal_top_site=modal, modal_top_frac=modal_frac, not_terminus=not_term,
                insufficient_evidence=bool(insufficient),
                P_off_median_main=(round(float(np.median(poffs)), 4) if poffs else None),
                P_off_q25_main=(round(float(np.percentile(poffs, 25)), 4) if poffs else None),
                P_on_median_main=(round(float(np.median(pons)), 4) if pons else None),
                P_off_median_boltz=(round(float(np.median([p for p, f in zip(poffs, fams) if f == "boltz2"])), 4)
                                    if any(f == "boltz2" for f in fams) else None),
                state=state, rule_version="ph_mechanism_rule_v2", note="class_1 and class_3 conditions as written; "
                "pair_agreement and sensitivity_not_mostly_negative are NOT re-evaluated here (no paired/sensitivity "
                "structures were built for the sensitivity assignments) - see the report")


def cmd_verify(a):
    """Fork equivalence: forcing the module's own chosen assignment must reproduce the module's coordinates."""
    import pandas as pd
    reg = pd.read_csv(f"{PROJ}/tables/boltz_target_rebuild_v3.tsv", sep="\t", low_memory=False)
    nchk = 0
    for _, r in reg[reg.design_id.isin(DESIGNS)].head(4).iterrows():
        shift = int(r.best_cycle_shift)
        bz = os.path.join(PROJ, r.input_boltz)
        out = f"{SENS}/verify/{r.design_id}__{r.source}__shift{shift}.cif"
        rec = build_with_assignment(bz, out, cyclic(shift), design_id=r.design_id, source=r.source)
        ref = os.path.join(PROJ, r.rebuilt_structure)
        A, B = sq.load_atoms(ref), sq.load_atoms(out)
        same_n = len(A["chain"]) == len(B["chain"])
        dmax = float(np.abs(A["xyz"] - B["xyz"]).max()) if same_n else float("inf")
        ok = same_n and dmax < 1e-6
        print(f"  [{'ok ' if ok else 'FAIL'}] {r.design_id} {r.source} shift={shift}: atoms {len(A['chain'])} vs "
              f"{len(B['chain'])}, max|dxyz|={dmax:.2e}, fit {r.fit_rmsd_robust_A} vs {rec.get('fit_rmsd_robust_A')}")
        nchk += 1
        if not ok:
            return 1
    print(f"fork reproduces the module on {nchk}/{nchk} structures")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--ids", nargs="*", default=DESIGNS)
    b.add_argument("--assignments", default="identity,min_clash")
    l = sub.add_parser("list")
    l.add_argument("--out", default=f"{SENS}/sens_relax_list.tsv")
    p = sub.add_parser("propka")
    p.add_argument("--nproc", type=int, default=4)
    t = sub.add_parser("table")
    t.add_argument("--out", default=f"{PROJ}/tables/boltz_rebuild_assignment_sensitivity_v3.tsv")
    sub.add_parser("verify")
    a = ap.parse_args()
    return dict(build=cmd_build, list=cmd_list, propka=cmd_propka, table=cmd_table, verify=cmd_verify)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

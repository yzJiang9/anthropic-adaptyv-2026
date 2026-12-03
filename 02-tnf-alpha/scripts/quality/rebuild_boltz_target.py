#!/usr/bin/env python
"""rebuild_boltz_target.py - structure PREPARATION protocol `boltz_target_rebuilt` v1 for Boltz-2 human TNF complexes.

THIS IS A PREPARATION METHOD, NOT A PREDICTION AND NOT A REPAIR OF THE PREDICTION.  Every table row and every file produced
here carries prep='boltz_target_rebuilt' and protocol='boltz_target_rebuilt_v1'.  Rules v4 section 2 requires a sensitivity
result with rebuilt clusters EXCLUDED next to any main result that uses them.

WHY.  Boltz-2 human trimer outputs have systematic C-N breaks in the TARGET chains at fixed positions (~5-8, 71-73, 103-107,
145-147; 18-24 breaks per structure; see reports/redesign_20261010/R1_boltz_breaks.md).  AF2 fused_template outputs have none.
A broken target backbone makes PROPKA / electrostatics on those coordinates uninterpretable, so an unrepaired Boltz complex
can only enter the sensitivity block.

PROTOCOL v1
 1. Read the Boltz complex: binder = chain Z (Boltz-2 outputs label the designed chain Z, verified in structure_index /
    ph_multiconf; chains A, B, C = TNF protomers, mature numbering 1..157).
 2. Read the prepared apo target targets/prepared/human_trimer.cif: chains A, B, C, residues 6..157 (mature 1-5 have no
    density in 1TNF and are deliberately not modelled), Arg6 side chain incomplete (documented), Asp143 side chain grafted
    (orientation borrowed, uncertain - reports/structure_quality_notes.md).  It has 0 C-N breaks.
 3. Superpose the WHOLE prepared trimer rigidly onto the Boltz target chains by CA atoms, matched by residue number.
    C3-aware: all 3 cyclic chain assignments (A,B,C)->(A,B,C) / (B,C,A) / (C,A,B) are tried and the one with the lowest
    robust fit RMSD is kept; the prepared chain is then written under the Boltz chain name it was fitted to.
    One single rigid transform is used for all three protomers, so the crystallographic trimer geometry is preserved
    (per-chain fits would deform the trimer and could create inter-protomer clashes).  Per-chain residual RMSDs after the
    global fit are reported as a diagnostic.
    ROBUST FIT: iterate the Kabsch fit; after each round reject CA pairs whose deviation exceeds
    max(OUTLIER_MIN_A, median + OUTLIER_K * MAD) (OUTLIER_MIN_A = 1.5 A, OUTLIER_K = 3.0, at most OUTLIER_ITERS = 5 rounds,
    never rejecting more than OUTLIER_MAX_FRAC = 0.20 of the CA pairs).  These are FIT parameters of a preparation method,
    not selection thresholds; they are recorded in every sidecar.  The rejected residues are listed (they are expected to be
    the break neighbourhoods and the disordered N-terminal tail).
 4. The Boltz BINDER coordinates are written unchanged (no transform, no minimisation).  The target is replaced wholesale.
 5. Output structures_rebuilt/<design>/<source>_<species>_rebuilt.cif (chain order A,B,C,Z; label_seq_id set like the project's
    relaxed CIFs via relax_restrained.set_label_seq_ids) + a JSON sidecar with the input sha256s, the protocol version, the
    fit RMSD (robust and all-atom), the rejected residues, the binder-target minimum distance and the clash counts before
    and after the substitution.  Registry: tables/boltz_target_rebuild_v3.tsv.

WHAT THE SUBSTITUTION CHANGES (always reported, never hidden)
  * Target residues 1-5 of each chain (15 residues) are LOST, because the prepared target does not model them.  Boltz does
    predict them.  n_binder_atoms_near_dropped_tail counts binder heavy atoms within 4.5 A of the dropped Boltz residues:
    where this is > 0 the rebuilt complex has a different binder environment, not only an unbroken backbone.
  * Target side chains become the 1TNF ones (plus the grafted Asp143), so Boltz's predicted side-chain rearrangement at the
    interface is discarded.  This can create binder-target clashes; clash_pairs_after - clash_pairs_before is reported per
    structure and per residue (clash_residues_after).
  * Arg6 of each chain keeps its incomplete side chain, i.e. 18 documented missing heavy atoms.  coordinate_quality.py
    excludes exactly those atoms from n_missing_heavy (DOC_UNMODELLED_SIDECHAIN) and reports them in
    n_missing_heavy_doc_excluded.
  * The binder pose relative to the target changes by the fit residual: pose_rmsd_vs_original_A is the C3-aware binder CA
    RMSD between the original Boltz complex and the rebuilt one (the binder coordinates are identical, so this number is
    purely the target-frame change).

API
  rebuild(boltz_cif, out_cif, target_cif=PREPARED_HUMAN, binder='Z', targets=('A','B','C'), design_id=None, source=None,
          species='human', write=True) -> dict (the sidecar record)
  robust_superpose(mobile_xyz, ref_xyz, labels) -> dict(R, t, rmsd_robust, rmsd_all, n_used, n_rejected, rejected)
  CLI:
    rebuild_boltz_target.py one BOLTZ_CIF [--out PATH]                            one structure, JSON to stdout
    rebuild_boltz_target.py run --ids FILE [--out-table tables/boltz_target_rebuild_v3.tsv] [--species human]
                                [--relax-list work/quality/v3/R1a/rebuilt_relax_list.tsv]
         every canonical Boltz structure of the designs; writes structures_rebuilt/ + the registry (atomically) and, with
         --relax-list, the make_relax_list.py-format list (design_id, source, species, path) for R1b's relaxation stage.

Output files: structures_rebuilt/, tables/boltz_target_rebuild_v3.tsv, work/quality/v3/R1a/*.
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
import structure_quality as sq                                     # noqa: E402
import structure_index as si                                       # noqa: E402
import coordinate_quality as cq                                    # noqa: E402
import relax_restrained as rr                                      # noqa: E402  (set_label_seq_ids only; stdlib-only top level)
from trimer_metrics import kabsch                                  # noqa: E402

PROTOCOL = "boltz_target_rebuilt_v1"
PREPARED_HUMAN = f"{PROJ}/targets/prepared/human_trimer.cif"
PREPARED_MOUSE = f"{PROJ}/targets/prepared/mouse_trimer.cif"
OUT_ROOT = f"{PROJ}/structures_rebuilt"
BINDER = "Z"
TARGETS = ("A", "B", "C")
# robust-fit parameters (preparation method, recorded in every sidecar)
OUTLIER_MIN_A = 1.5
OUTLIER_K = 3.0
OUTLIER_ITERS = 5
OUTLIER_MAX_FRAC = 0.20
TAIL_NEAR_A = 4.5            # same radius structure_quality uses to report binder-tail contacts

REG_COLS = ["design_id", "source", "species", "prep", "protocol", "rebuilt_structure", "rebuilt_sha256", "input_boltz",
            "input_boltz_sha256", "input_target", "input_target_sha256", "chain_assignment", "best_cycle_shift",
            "fit_rmsd_robust_A", "fit_rmsd_all_A", "fit_rmsd_by_shift", "fit_rmsd_shift_spread_A", "n_ca_used",
            "n_ca_rejected", "rejected_residues", "per_chain_rmsd_A",
            "n_target_res_dropped", "dropped_target_residues", "n_binder_atoms_near_dropped_tail",
            "min_cross_dist_before_A", "min_cross_dist_after_A", "n_clash_before", "n_clash_after", "clash_residues_after",
            "n_breaks_target_before", "n_breaks_target_after", "n_breaks_binder_after", "n_missing_heavy_after",
            "n_missing_heavy_doc_excluded_after", "Q_main_before", "Q_main_after", "q_fail_before", "q_fail_after",
            "pose_rmsd_vs_original_A", "utc", "status", "error"]


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def robust_superpose(mobile, ref, labels):
    """Iteratively reweighted (hard-rejection) Kabsch fit of mobile onto ref.  See the module docstring for the parameters."""
    mobile, ref = np.asarray(mobile, float), np.asarray(ref, float)
    n = len(mobile)
    keep = np.ones(n, dtype=bool)
    R, t = kabsch(mobile, ref)
    rejected, used_iters = [], 0
    for it in range(OUTLIER_ITERS):
        used_iters = it + 1
        R, t = kabsch(mobile[keep], ref[keep])
        dev = np.linalg.norm((mobile @ R + t) - ref, axis=1)
        med = float(np.median(dev[keep]))
        mad = float(np.median(np.abs(dev[keep] - med)))
        cut = max(OUTLIER_MIN_A, med + OUTLIER_K * mad)
        new = keep & (dev <= cut)
        if new.sum() < n * (1.0 - OUTLIER_MAX_FRAC):
            order = np.argsort(dev)
            allow = int(np.floor(n * (1.0 - OUTLIER_MAX_FRAC)))
            new = np.zeros(n, dtype=bool)
            new[order[:max(allow, 3)]] = True
            keep = new
            R, t = kabsch(mobile[keep], ref[keep])
            break
        if new.sum() == keep.sum():
            keep = new
            break
        keep = new
    dev = np.linalg.norm((mobile @ R + t) - ref, axis=1)
    rejected = [labels[i] for i in np.where(~keep)[0]]
    return dict(R=R, t=t, rmsd_robust=float(np.sqrt(np.mean(dev[keep] ** 2))), rmsd_all=float(np.sqrt(np.mean(dev ** 2))),
                n_used=int(keep.sum()), n_rejected=int((~keep).sum()), rejected=rejected, keep=keep, dev=dev,
                iters=used_iters)


def _ca_by_chain(path, chains):
    import gemmi
    st = gemmi.read_structure(path)
    st.remove_hydrogens()
    out = {}
    for ch in st[0]:
        if ch.name not in chains:
            continue
        d = {}
        for r in ch:
            a = r.find_atom("CA", "*")
            if a is not None:
                d[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
        out[ch.name] = d
    return st, out


def rebuild(boltz_cif, out_cif=None, target_cif=PREPARED_HUMAN, binder=BINDER, targets=TARGETS, design_id=None, source=None,
            species="human", write=True):
    """Build one boltz_target_rebuilt complex.  Returns the sidecar record (also written next to out_cif as .json)."""
    import gemmi
    targets = tuple(targets)
    rec = {c: "" for c in REG_COLS}
    rec.update(design_id=design_id or "", source=source or "", species=species, prep="boltz_target_rebuilt", protocol=PROTOCOL,
               input_boltz=cq._rel(boltz_cif), input_target=cq._rel(target_cif), utc=utc(), status="ok", error="")
    try:
        rec["input_boltz_sha256"] = sq.sha256(boltz_cif)
        rec["input_target_sha256"] = sq.sha256(target_cif)
        q_before = cq.assess_structure(boltz_cif, binder=binder, targets=targets, source=source, design_id=design_id,
                                       species=species, prep="original")
        rec.update(n_breaks_target_before=q_before["n_breaks_target"], min_cross_dist_before_A=q_before["min_cross_chain_heavy_dist_A"],
                   n_clash_before=q_before["n_clash_pairs_elementaware"], Q_main_before=q_before["Q_main"],
                   q_fail_before=q_before["q_fail_reasons"])
        bst, bca = _ca_by_chain(boltz_cif, set(targets) | {binder})
        tst, tca = _ca_by_chain(target_cif, set(targets))
        for c in targets:
            if c not in bca or c not in tca:
                rec.update(status="failed", error=f"chain {c} missing (boltz={c in bca}, target={c in tca})")
                return rec
        # C3-aware global fit: prepared chain X -> boltz chain cycle[(i+k)%3]
        best, by_shift = None, {}
        for k in range(len(targets)):
            P, Q, lab = [], [], []
            for i, tc in enumerate(targets):
                bc = targets[(i + k) % len(targets)]
                for rn in sorted(set(tca[tc]) & set(bca[bc])):
                    P.append(tca[tc][rn])
                    Q.append(bca[bc][rn])
                    lab.append(f"{tc}->{bc}:{rn}")
            if len(P) < 10:
                continue
            fit = robust_superpose(P, Q, lab)
            fit["shift"] = k
            fit["assignment"] = {tc: targets[(i + k) % len(targets)] for i, tc in enumerate(targets)}
            by_shift[k] = round(fit["rmsd_robust"], 4)
            if best is None or fit["rmsd_robust"] < best["rmsd_robust"]:
                best = fit
        if best is None:
            rec.update(status="failed", error="no superposable CA set")
            return rec
        R, t = best["R"], best["t"]
        per_chain = {}
        for i, tc in enumerate(targets):
            bc = best["assignment"][tc]
            common = sorted(set(tca[tc]) & set(bca[bc]))
            d = np.linalg.norm((np.array([tca[tc][r] for r in common]) @ R + t) - np.array([bca[bc][r] for r in common]), axis=1)
            per_chain[f"{tc}->{bc}"] = round(float(np.sqrt(np.mean(d ** 2))), 3)
        rec.update(chain_assignment=",".join(f"{a}->{b}" for a, b in best["assignment"].items()),
                   best_cycle_shift=best["shift"], fit_rmsd_robust_A=round(best["rmsd_robust"], 4),
                   fit_rmsd_all_A=round(best["rmsd_all"], 4), n_ca_used=best["n_used"], n_ca_rejected=best["n_rejected"],
                   rejected_residues=";".join(best["rejected"][:40]) + ("..." if len(best["rejected"]) > 40 else ""),
                   per_chain_rmsd_A=json.dumps(per_chain), fit_rmsd_by_shift=json.dumps(by_shift),
                   fit_rmsd_shift_spread_A=round(max(by_shift.values()) - min(by_shift.values()), 4) if by_shift else None)
        # --- assemble the rebuilt complex
        st = gemmi.Structure()
        st.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
        model = gemmi.Model("1")
        inv_assign = {v: k for k, v in best["assignment"].items()}
        for bc in targets:                                           # write target chains under the BOLTZ chain names
            tc = inv_assign[bc]
            src_ch = [c for c in tst[0] if c.name == tc][0]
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
        bsrc = [c for c in bst[0] if c.name == binder]
        if not bsrc:
            rec.update(status="failed", error="binder chain absent in boltz file")
            return rec
        ch = gemmi.Chain(binder)
        for r in bsrc[0]:                                            # binder coordinates UNCHANGED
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
        # --- what the substitution dropped
        dropped = []
        for bc in targets:
            keep_nums = set(tca[inv_assign[bc]])
            dropped += [f"{bc}:{rn}" for rn in sorted(set(bca[bc]) - keep_nums)]
        rec.update(n_target_res_dropped=len(dropped), dropped_target_residues=";".join(dropped[:30]) + ("..." if len(dropped) > 30 else ""))
        from scipy.spatial import cKDTree
        Ab = sq.load_atoms(boltz_cif)
        dropped_nums = {}
        for bc in targets:
            dropped_nums[bc] = set(bca[bc]) - set(tca[inv_assign[bc]])
        mask_drop = np.array([(c in dropped_nums and rn in dropped_nums[c]) for c, rn in zip(Ab["chain"], Ab["resnum"])])
        mask_bind = Ab["chain"] == binder
        n_near = 0
        if mask_drop.any() and mask_bind.any():
            n_near = int(sum(len(x) > 0 for x in cKDTree(Ab["xyz"][mask_drop]).query_ball_point(Ab["xyz"][mask_bind], TAIL_NEAR_A)))
        rec["n_binder_atoms_near_dropped_tail"] = n_near
        if not write:
            rec["status"] = "dry_run"
            return rec
        out_cif = out_cif or f"{OUT_ROOT}/{design_id or 'unknown'}/{source or 'boltz'}_{species}_rebuilt.cif"
        os.makedirs(os.path.dirname(out_cif), exist_ok=True)
        tmp = out_cif + ".tmp"
        st.make_mmcif_document().write_file(tmp)
        os.replace(tmp, out_cif)
        rec.update(rebuilt_structure=cq._rel(out_cif), rebuilt_sha256=sq.sha256(out_cif))
        # --- quality after the substitution
        q_after = cq.assess_structure(out_cif, binder=binder, targets=targets, source=source, design_id=design_id,
                                      species=species, prep="boltz_target_rebuilt")
        rec.update(min_cross_dist_after_A=q_after["min_cross_chain_heavy_dist_A"], n_clash_after=q_after["n_clash_pairs_elementaware"],
                   n_breaks_target_after=q_after["n_breaks_target"], n_breaks_binder_after=q_after["n_breaks_binder"],
                   n_missing_heavy_after=q_after["n_missing_heavy"],
                   n_missing_heavy_doc_excluded_after=q_after["n_missing_heavy_doc_excluded"], Q_main_after=q_after["Q_main"],
                   q_fail_after=q_after["q_fail_reasons"], clash_residues_after=q_after["worst_pair"])
        if q_after["n_clash_pairs_elementaware"]:
            rec["clash_residues_after"] = _clash_residues(out_cif, binder, targets)
        pr = cq.pose_rmsd(boltz_cif, out_cif, targets, binder)
        rec["pose_rmsd_vs_original_A"] = pr["rmsd_A"] if not pr["error"] else float("nan")
        cq.clear_model_cache()
        with open(out_cif[:-4] + ".json", "w") as fh:
            json.dump({k: (v if not isinstance(v, (np.floating, np.integer, np.bool_)) else v.item()) for k, v in rec.items()},
                      fh, indent=1, default=str)
        return rec
    except Exception as e:
        import traceback
        rec.update(status="failed", error=f"{type(e).__name__}: {e}")
        rec["error"] = (rec["error"] + " | " + traceback.format_exc().splitlines()[-1])[:300]
        return rec


def _clash_residues(path, binder=BINDER, targets=TARGETS):
    """'Z:LYS37:CE|B:GLU146:OE2:2.61;...' for every element-aware binder-target clash pair (max 15)."""
    A = sq.load_atoms(path)
    isb = A["chain"] == binder
    ist = np.isin(A["chain"], list(targets))
    bi, ti = np.where(isb)[0], np.where(ist)[0]
    ii, jj, d, ov = sq.clash_pairs(A["xyz"][bi], A["elem"][bi], A["xyz"][ti], A["elem"][ti])
    out = []
    for a, b, dd in sorted(zip(ii, jj, d), key=lambda x: x[2])[:15]:
        out.append(f"{A['chain'][bi[a]]}:{A['resname'][bi[a]]}{A['resnum'][bi[a]]}:{A['aname'][bi[a]]}|"
                   f"{A['chain'][ti[b]]}:{A['resname'][ti[b]]}{A['resnum'][ti[b]]}:{A['aname'][ti[b]]}:{dd:.2f}")
    return ";".join(out) + ("..." if len(ii) > 15 else "")


def run(ids, species="human", out_table=f"{PROJ}/tables/boltz_target_rebuild_v3.tsv", relax_list=None, log=print):
    import pandas as pd
    target_cif = PREPARED_HUMAN if species == "human" else PREPARED_MOUSE
    rows = []
    preds = si.boltz_for(ids, (species,))
    for n, p in enumerate(preds):
        if not p["canonical"]:
            continue
        out_cif = f"{OUT_ROOT}/{p['design_id']}/{p['source']}_{species}_rebuilt.cif"
        rec = rebuild(p["path"], out_cif, target_cif=target_cif, design_id=p["design_id"], source=p["source"], species=species)
        rows.append(rec)
        if log and n % 10 == 0:
            log(f"  {n}/{len(preds)} {p['design_id']} {p['source']}: {rec['status']} fit {rec.get('fit_rmsd_robust_A')} "
                f"Q_main {rec.get('Q_main_before')}->{rec.get('Q_main_after')}")
    df = pd.DataFrame(rows)
    for c in REG_COLS:
        if c not in df.columns:
            df[c] = ""
    df = df[REG_COLS + [c for c in df.columns if c not in REG_COLS]]
    os.makedirs(os.path.dirname(os.path.abspath(out_table)), exist_ok=True)
    tmp = out_table + ".tmp"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, out_table)
    if relax_list:
        os.makedirs(os.path.dirname(os.path.abspath(relax_list)), exist_ok=True)
        with open(relax_list, "w") as fh:                         # make_relax_list.py format: design_id, source, species, path
            for r in rows:
                if r["status"] == "ok" and r["rebuilt_structure"]:
                    fh.write("\t".join([r["design_id"], f"{r['source']}_rebuilt", species, f"{PROJ}/{r['rebuilt_structure']}"]) + "\n")
    return df


def _read_ids(path):
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("boltz_cif")
    o.add_argument("--out", default=None)
    o.add_argument("--target", default=PREPARED_HUMAN)
    o.add_argument("--design-id", default=None)
    o.add_argument("--source", default=None)
    o.add_argument("--dry-run", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--ids", required=True)
    r.add_argument("--species", default="human")
    r.add_argument("--out-table", default=f"{PROJ}/tables/boltz_target_rebuild_v3.tsv")
    r.add_argument("--relax-list", default=None)
    a = ap.parse_args()
    if a.cmd == "one":
        rec = rebuild(a.boltz_cif, a.out, target_cif=a.target, design_id=a.design_id, source=a.source, write=not a.dry_run)
        print(json.dumps(rec, indent=1, default=str))
        return 0 if rec["status"] in ("ok", "dry_run") else 1
    df = run(_read_ids(a.ids), a.species, a.out_table, a.relax_list)
    print(f"{len(df)} rebuilt -> {a.out_table}")
    if len(df):
        ok = df[df.status == "ok"]
        print(f"status: {df.status.value_counts().to_dict()}")
        if len(ok):
            print(f"Q_main before {int(ok.Q_main_before.astype(str).isin(['True']).sum())}/{len(ok)} -> after "
                  f"{int(ok.Q_main_after.astype(str).isin(['True']).sum())}/{len(ok)}; "
                  f"fit rmsd median {ok.fit_rmsd_robust_A.median():.3f} A; clash {ok.n_clash_before.median()} -> {ok.n_clash_after.median()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

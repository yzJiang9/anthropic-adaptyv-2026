#!/usr/bin/env python
"""nr_chain_relabel.py - chain-relabelling INVARIANCE test of the project pH (P) pipeline.

Chain assignment analysis, 2026-10-10.

WHAT IS TESTED.  A pure permutation of the TARGET chain IDs of a finished complex is not a new structure: the atoms,
their coordinates and their residue numbers are untouched, only the three labels A/B/C are moved around.  The physical
system is identical, so every quantity the P pipeline computes (P_on, P_off, each per-site term, the top site) MUST be
identical up to rounding.  A pure relabelling is therefore NOT new evidence; it is a unit test of the implementation.
If the numbers differ, that is an implementation defect and this experiment must not be used for ranking.

PERMUTATIONS (applied to the target chains only; the binder chain Z is never touched)
  orig    A->A, B->B, C->C   control: the same read / rename / write round trip, so the ONLY difference between
                             variants is the chain labels (not the file round trip)
  cyc1    A->B, B->C, C->A   cyclic
  swapAC  A->C, B->B, C->A   transposition (not a cyclic permutation of the C3 axis)

STRUCTURES.  The `primary_structure` of every main cluster of the 7 designs named in the task file (AF2 relaxed +
Boltz repaired(`boltz_target_rebuilt`)+relaxed), taken from tables/ph_clusters_v3.tsv
(build r1b_all142_20261010T215549Z_d728b3c8).  7 x 8 = 56 structures x 3 labellings = 168 PROPKA runs.

PIPELINE.  The project functions, unchanged: ph_multiconf_v3.run_structures -> propka_structure
(-> apbs_linkage.prepare_structure / run_propka) -> p_table -> summarize_sites, with CACHE redirected to NR_chain's own
directory work/next_round/chain/propka_cache.  The shared cache work/quality/v3/propka_cache is NEVER written.
No threshold is touched.

OUTPUTS
  work/next_round/chain/relabel/<design>/<cluster_id>__<perm>.cif   relabelled copies (+ a geometry assertion)
  tables/nr_chain_relabel_invariance.tsv                            one row per (cluster, permutation)

CLI
  nr_chain_relabel.py prepare                 write the relabelled copies, assert coordinates/numbering unchanged
  nr_chain_relabel.py propka  [--nproc 4]     PROPKA on every copy (own cache)
  nr_chain_relabel.py table   [--out tables/nr_chain_relabel_invariance.tsv]
"""
import argparse
import os
import sys

import numpy as np

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/quality")
sys.path.insert(0, f"{PROJ}/scripts/pilot")
sys.path.insert(0, f"{PROJ}/scripts/ph")
import structure_quality as sq                                   # noqa: E402

DESIGNS = ["tnf_710d8f6b6048", "tnf_d966d65a9354", "tnf_ce93a0f593a3", "tnf_db5e518eb906", "tnf_53fc93d7102e",
           "tnf_ce86350da214", "tnf_7c24a9f4c502"]
TARGETS = ("A", "B", "C")
BINDER = "Z"
PERMS = {"orig": {"A": "A", "B": "B", "C": "C"},
         "cyc1": {"A": "B", "B": "C", "C": "A"},
         "swapAC": {"A": "C", "B": "B", "C": "A"}}
WORKDIR = f"{PROJ}/work/next_round/chain"
RELABEL = f"{WORKDIR}/relabel"
CLUSTERS = f"{PROJ}/tables/ph_clusters_v3.tsv"
TOL = 1e-6                                   # kcal/mol and pKa units: "identical to rounding"


def utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pm():
    import ph_multiconf_v3 as pm
    pm.CACHE = f"{WORKDIR}/propka_cache"
    pm.WORK = f"{WORKDIR}/scratch_propka"
    os.makedirs(pm.CACHE, exist_ok=True)
    os.makedirs(pm.WORK, exist_ok=True)
    return pm


def main_clusters():
    """(design_id, cluster_id, family, primary_source, primary_prep, abs path) of every main-eligible cluster."""
    import pandas as pd
    cl = pd.read_csv(CLUSTERS, sep="\t", low_memory=False)
    out = []
    for _, r in cl[(cl.design_id.isin(DESIGNS)) & (cl.main_eligible.astype(str) == "True")].iterrows():
        out.append(dict(design_id=r.design_id, cluster_id=r.cluster_id, family=r.family, primary_source=r.primary_source,
                        primary_prep=r.primary_prep, structure=str(r.primary_structure),
                        path=os.path.join(PROJ, str(r.primary_structure)), published_build_id=str(r.build_id),
                        P_on_published=float(r.P_on), P_off_published=float(r.P_off),
                        top_site_on_published=("" if pd.isna(r.top_site_on) else str(r.top_site_on)),
                        top_site_off_published=("" if pd.isna(r.top_site_off) else str(r.top_site_off))))
    return out


def write_relabelled(src, dst, perm):
    """Copy `src` renaming ONLY the target chain IDs by `perm`.  Coordinates, residue numbers and atom order untouched."""
    import gemmi
    st = gemmi.read_structure(src)
    st.setup_entities()
    for ch in st[0]:
        if ch.name in perm:
            ch.name = perm[ch.name]
    st.setup_entities()                       # regenerate label_asym_id/subchains for the new auth names
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    st.make_mmcif_document().write_file(dst + ".tmp")
    os.replace(dst + ".tmp", dst)


def check_relabelled(src, dst, perm):
    """Assert that only the labels moved: per physical chain, identical residue numbers / atom names / coordinates."""
    A, B = sq.load_atoms(src), sq.load_atoms(dst)
    rep = dict(n_atoms_src=len(A["chain"]), n_atoms_dst=len(B["chain"]))
    if len(A["chain"]) != len(B["chain"]):
        rep.update(ok=False, why="atom count differs")
        return rep
    inv = {v: k for k, v in perm.items()}
    worst, nmatched = 0.0, 0
    bad = []
    for c_src in sorted(set(A["chain"])):
        c_dst = perm.get(c_src, c_src)
        ia = np.where(A["chain"] == c_src)[0]
        ib = np.where(B["chain"] == c_dst)[0]
        if len(ia) != len(ib):
            bad.append(f"{c_src}->{c_dst}: {len(ia)} vs {len(ib)} atoms")
            continue
        ka = list(zip(A["resnum"][ia].tolist(), A["resname"][ia].tolist(), A["aname"][ia].tolist()))
        kb = list(zip(B["resnum"][ib].tolist(), B["resname"][ib].tolist(), B["aname"][ib].tolist()))
        if ka != kb:
            bad.append(f"{c_src}->{c_dst}: residue/atom identity order differs")
            continue
        d = float(np.abs(A["xyz"][ia] - B["xyz"][ib]).max())
        worst = max(worst, d)
        nmatched += len(ia)
    rep.update(ok=(not bad and worst == 0.0), max_abs_dxyz=worst, n_atoms_matched=nmatched,
               why=("; ".join(bad) if bad else ("" if worst == 0.0 else f"max|dxyz|={worst:.2e}")),
               chains_src=",".join(sorted(set(A["chain"]))), chains_dst=",".join(sorted(set(B["chain"]))),
               inv_check=",".join(f"{k}<-{inv.get(k, k)}" for k in sorted(set(B['chain']))))
    return rep


def cmd_prepare(a):
    import pandas as pd
    rows = []
    for c in main_clusters():
        if not os.path.exists(c["path"]):
            print(f"MISSING {c['structure']}")
            continue
        for pname, perm in PERMS.items():
            dst = f"{RELABEL}/{c['design_id']}/{c['cluster_id']}__{pname}.cif"
            write_relabelled(c["path"], dst, perm)
            rep = check_relabelled(c["path"], dst, perm)
            rows.append(dict(**{k: c[k] for k in ("design_id", "cluster_id", "family", "primary_source", "primary_prep",
                                                  "structure")},
                             perm=pname, perm_map=",".join(f"{k}->{v}" for k, v in perm.items()),
                             relabelled=os.path.relpath(dst, PROJ), relabelled_sha256=sq.sha256(dst), **rep))
            if not rep["ok"]:
                print(f"  RELABEL CHECK FAILED {c['cluster_id']} {pname}: {rep['why']}")
    df = pd.DataFrame(rows)
    out = f"{WORKDIR}/relabel_prepare.tsv"
    df.to_csv(out + ".tmp", sep="\t", index=False)
    os.replace(out + ".tmp", out)
    nok = int(df.ok.sum()) if len(df) else 0
    print(f"{len(df)} relabelled copies, geometry check ok for {nok}/{len(df)} -> {out}")
    print(f"distinct sha256 among the copies: {df.relabelled_sha256.nunique()} of {len(df)} "
          f"(a permutation changes the FILE even though the physical structure is identical)")
    return 0 if nok == len(df) else 1


def cmd_propka(a):
    import pandas as pd
    pm = _pm()
    pre = pd.read_csv(f"{WORKDIR}/relabel_prepare.tsv", sep="\t", low_memory=False)
    rows = [dict(design_id=r.design_id, source=f"{r.primary_source}__{r.perm}", species="human",
                 prep=f"relabel_{r.perm}", tool=("af2" if r.family == "af2" else "boltz2"), seed=0, model=0,
                 structure=r.relabelled) for _, r in pre.iterrows()]
    print(f"{len(rows)} relabelled structures; cache {pm.CACHE}; protocol {pm.protocol_hash_short()}")
    n_new, n_done = pm.run_structures(rows, variants=("on", "off"), nproc=a.nproc, log=lambda m: print("   " + str(m), flush=True))
    print(f"PROPKA: {n_new} computed, {n_done} cached")
    return 0


def _sites(path, pm, variant):
    sha = pm.sha256_file(path)
    d = pm.load_cache(sha, variant)
    if d is None:
        return None
    tbl = pm.p_table(d)
    return dict(summary=pm.summarize_sites(tbl), table=tbl, sha=sha)


def cmd_table(a):
    import pandas as pd
    pm = _pm()
    pre = pd.read_csv(f"{WORKDIR}/relabel_prepare.tsv", sep="\t", low_memory=False)
    pub = {c["cluster_id"]: c for c in main_clusters()}
    rows = []
    for cid, grp in pre.groupby("cluster_id", sort=True):
        base = grp[grp.perm == "orig"]
        if not len(base):
            continue
        ref = {v: _sites(os.path.join(PROJ, base.iloc[0].relabelled), pm, v) for v in ("on", "off")}
        for _, r in grp.iterrows():
            perm = PERMS[r.perm]
            inv = {v: k for k, v in perm.items()}          # relabelled chain -> original chain
            rec = dict(design_id=r.design_id, cluster_id=cid, family=r.family, primary_source=r.primary_source,
                       primary_prep=r.primary_prep, original_structure=r.structure, perm=r.perm, perm_map=r.perm_map,
                       relabelled=r.relabelled, relabelled_sha256=r.relabelled_sha256,
                       geometry_identical=bool(r.ok), max_abs_dxyz=r.max_abs_dxyz,
                       propka_protocol_hash_short=pm.protocol_hash_short(),
                       published_build_id=pub[cid]["published_build_id"],
                       P_on_published=pub[cid]["P_on_published"], P_off_published=pub[cid]["P_off_published"],
                       top_site_on_published=pub[cid]["top_site_on_published"],
                       top_site_off_published=pub[cid]["top_site_off_published"], build_utc=utc())
            for v in ("on", "off"):
                s = _sites(os.path.join(PROJ, r.relabelled), pm, v)
                if s is None:
                    rec[f"P_{v}"] = float("nan")
                    rec[f"cache_{v}"] = "missing"
                    continue
                rec[f"cache_{v}"] = "ok"
                rec[f"P_{v}"] = round(s["summary"]["P"], 9)
                rec[f"top_site_{v}"] = s["summary"]["top_pos_key"]
                rec[f"top_ddg_{v}"] = round(s["summary"]["top_pos_ddg"], 9)
                rec[f"n_in_shell_{v}"] = s["summary"]["n_in_shell"]
                rec[f"n_sites_{v}"] = len(s["table"])
                rec[f"class_{v}"] = pm.cls(s["summary"]["P"])
                if ref[v] is None:
                    continue
                # ---- aggregated per-key terms (key = side + resname + per-chain renumbered position; chain-agnostic)
                ag, ar = s["summary"]["agg"], ref[v]["summary"]["agg"]
                keys = sorted(set(ag) | set(ar))
                dmax_key = max([abs(ag.get(k, 0.0) - ar.get(k, 0.0)) for k in keys] + [0.0])
                rec[f"dP_{v}_vs_orig"] = round(s["summary"]["P"] - ref[v]["summary"]["P"], 9)
                rec[f"max_abs_dagg_{v}"] = round(dmax_key, 9)
                rec[f"n_agg_keys_{v}"] = len(ag)
                rec[f"agg_keyset_identical_{v}"] = bool(set(ag) == set(ar))
                rec[f"top_site_identical_{v}"] = bool(s["summary"]["top_pos_key"] == ref[v]["summary"]["top_pos_key"])
                # ---- chain-resolved per-site comparison: physical site (orig chain, resnum, group)
                kn = {(x["side"], inv.get(x["chain"], x["chain"]), x["resnum"], x["group"]): x for x in s["table"]}
                ko = {(x["side"], x["chain"], x["resnum"], x["group"]): x for x in ref[v]["table"]}
                common = sorted(set(kn) & set(ko))
                rec[f"n_sites_matched_{v}"] = len(common)
                rec[f"n_sites_unmatched_{v}"] = len(set(kn) ^ set(ko))
                rec[f"max_abs_dpka_bound_{v}"] = round(max([abs(kn[k]["pka_bound"] - ko[k]["pka_bound"]) for k in common] + [0.0]), 9)
                rec[f"max_abs_dpka_free_{v}"] = round(max([abs(kn[k]["pka_free"] - ko[k]["pka_free"]) for k in common] + [0.0]), 9)
                rec[f"max_abs_dmindist_{v}"] = round(max([abs((kn[k]["min_dist_A"] or 0) - (ko[k]["min_dist_A"] or 0))
                                                          for k in common] + [0.0]), 9)
                rec[f"max_abs_dddg_site_{v}"] = round(max([abs(kn[k]["ddg_site"] - ko[k]["ddg_site"]) for k in common] + [0.0]), 9)
                rec[f"in_shell_identical_{v}"] = bool(all(kn[k]["in_shell"] == ko[k]["in_shell"] for k in common))
            # per-row verdict
            d = [abs(rec.get(f"dP_{v}_vs_orig", 0.0) or 0.0) for v in ("on", "off")]
            dd = [abs(rec.get(f"max_abs_dagg_{v}", 0.0) or 0.0) for v in ("on", "off")]
            dp = [abs(rec.get(f"max_abs_dpka_bound_{v}", 0.0) or 0.0) for v in ("on", "off")] + \
                 [abs(rec.get(f"max_abs_dpka_free_{v}", 0.0) or 0.0) for v in ("on", "off")]
            rec["worst_abs_difference"] = round(max(d + dd + dp), 9)
            rec["comparable"] = bool(rec.get("cache_on") == "ok" and rec.get("cache_off") == "ok"
                                     and ref["on"] is not None and ref["off"] is not None)
            rec["invariant"] = bool(rec["comparable"]
                                    and rec["worst_abs_difference"] <= TOL
                                    and all(rec.get(f"top_site_identical_{v}", True) for v in ("on", "off"))
                                    and all(rec.get(f"agg_keyset_identical_{v}", True) for v in ("on", "off"))
                                    and all(rec.get(f"in_shell_identical_{v}", True) for v in ("on", "off"))
                                    and rec.get(f"n_sites_unmatched_on", 0) == 0 and rec.get(f"n_sites_unmatched_off", 0) == 0)
            rec["tolerance"] = TOL
            rows.append(rec)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out + ".tmp", sep="\t", index=False)
    os.replace(a.out + ".tmp", a.out)
    print(f"{len(df)} rows -> {a.out}")
    nz = df[df.perm != "orig"]
    print(f"\npermuted rows: {len(nz)}; comparable (both PROPKA variants cached for the row AND for its orig control): "
          f"{int(nz.comparable.sum())}; invariant (all terms, tol {TOL}): {int(nz.invariant.sum())}")
    nz = nz[nz.comparable]
    print(f"worst |dP| over permuted rows: on {nz.dP_on_vs_orig.abs().max():.3e}  off {nz.dP_off_vs_orig.abs().max():.3e}")
    print(f"worst |d per-site pKa|: {max(nz.max_abs_dpka_bound_on.max(), nz.max_abs_dpka_bound_off.max(), nz.max_abs_dpka_free_on.max(), nz.max_abs_dpka_free_off.max()):.3e}")
    print(f"worst |d aggregated site term|: {max(nz.max_abs_dagg_on.max(), nz.max_abs_dagg_off.max()):.3e}")
    print(f"top site identical in every permuted row: on {bool(nz.top_site_identical_on.all())} off {bool(nz.top_site_identical_off.all())}")
    print(f"unmatched sites: {int(nz.n_sites_unmatched_on.sum())} (on) {int(nz.n_sites_unmatched_off.sum())} (off)")
    bad = nz[~nz.invariant]
    if len(bad):
        print("\nNOT INVARIANT:")
        for _, r in bad.iterrows():
            print(f"  {r.cluster_id} {r.perm}: worst={r.worst_abs_difference:.3e} dP_on={r.dP_on_vs_orig:+.3e} "
                  f"dP_off={r.dP_off_vs_orig:+.3e} top_on_same={r.top_site_identical_on} top_off_same={r.top_site_identical_off}")
    # control: the orig round trip vs the PUBLISHED numbers (R1b's shared cache)
    o = df[(df.perm == "orig") & (df.cache_on == "ok") & (df.cache_off == "ok")]
    print(f"\ncontrol (orig round trip vs the PUBLISHED P of tables/ph_clusters_v3.tsv), n={len(o)}: "
          f"max |dP_on| {np.abs(o.P_on - o.P_on_published).max():.3e}, max |dP_off| {np.abs(o.P_off - o.P_off_published).max():.3e}; "
          f"top_site_on equal {int((o.top_site_on.fillna('') == o.top_site_on_published.fillna('')).sum())}/{len(o)}; "
          f"top_site_off equal {int((o.top_site_off.fillna('') == o.top_site_off_published.fillna('')).sum())}/{len(o)}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p = sub.add_parser("propka")
    p.add_argument("--nproc", type=int, default=4)
    t = sub.add_parser("table")
    t.add_argument("--out", default=f"{PROJ}/tables/nr_chain_relabel_invariance.tsv")
    a = ap.parse_args()
    return dict(prepare=cmd_prepare, propka=cmd_propka, table=cmd_table)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

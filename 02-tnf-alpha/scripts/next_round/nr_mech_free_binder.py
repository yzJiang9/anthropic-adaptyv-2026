#!/usr/bin/env python
"""nr_mech_free_binder.py  (task NR_mech step 2, free-BINDER sensitivity)

WHAT.  The project P score takes pKa_free of the binder from the SAME coordinates as the complex ('cut' free state).  This module
recomputes P for the AF2 main clusters of the NR_mech focus designs with pKa_free of the binder taken instead from the ESMFold
monomer of the identical sequence, everything else unchanged:
  * pKa_bound and the 6 A shell / min-distance flags come from the FROZEN R1b build (tables/ph_sites_v3.tsv, build
    r1b_all142_20261010T215549Z_d728b3c8) - read-only, nothing is re-predicted for the complex.  The site table reproduces
    P_on / P_off of every cluster exactly (verified: 128/128 cluster x termini rows of the 8 focus designs, |dP| < 1e-4),
    so swapping one column and re-summing is the same arithmetic the pipeline does.
  * pKa_free of the binder comes from PROPKA 3.5.1 (scripts/quality/propka3_variant) on the ESMFold monomer, run through
    ph_free_state_sources.run_propka_system (imported, not modified), i.e. the identical termini on/off protocol.
  * target-side pKa_free stays 'cut' (this isolates the free-BINDER choice; the free-TARGET choice is the apo column of
    tables/ph_apo_target_sensitivity_v3_designs.tsv).
  * sites whose group the ESMFold monomer does not provide a pKa for are reported (n_binder_sites_missing) and contribute 0.

SIGN CONVENTION of the whole project: ddg_site > 0 = binding weaker at pH 6.0 = the wanted direction.

NOT AN EXPERIMENTAL STATEMENT.  PROPKA is an empirical predictor (~1 pKa unit typical error); the ESMFold monomer is itself a
prediction.  Nothing here establishes a function.

usage
  nr_mech_free_binder.py propka     [--ids FILE]   -> work/next_round/mech/propka_cache/<sha>__<on|off>__free_binder__NR_mech_v1.json
  nr_mech_free_binder.py summarize  [--ids FILE]   -> tables/nr_free_binder_sensitivity.tsv
"""
import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/quality")
sys.path.insert(0, f"{PROJ}/scripts/ph")
import apbs_linkage as al                 # noqa: E402  linkage_term, CONTACT_SHELL
import ph_free_state_sources as fss       # noqa: E402  run_propka_system, pk_by_orig (READ-ONLY import)

MECH = f"{PROJ}/work/next_round/mech"
CACHE = f"{MECH}/propka_cache"
PROTOCOL = "NR_mech_v1"
D3_CACHE = f"{PROJ}/work/quality/v3/D3/propka_cache"      # read-only reuse (D3_freestate_v1, identical protocol)
PH_REF, PH_LOW = 7.4, 6.0
BINDER = "Z"
BUILD_SITES = "r1b_all142_20261010T215549Z_d728b3c8"
FOCUS = ["tnf_710d8f6b6048", "tnf_d966d65a9354", "tnf_ce93a0f593a3", "tnf_db5e518eb906",
         "tnf_53fc93d7102e", "tnf_ce86350da214", "tnf_7c24a9f4c502", "tnf_6f7731a6dde0"]


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def esm_monomer(design_id):
    """ESMFold monomer of this design.  Same preference order as ph_free_state_sources.esm_monomer (novelty/*/work/esm first,
    newest), with the redesign-round ESMFold directories as fallback for designs the novelty pipeline has not re-folded."""
    p = fss.esm_monomer(design_id)
    if p:
        return p
    cands = [c for c in sorted(glob.glob(f"{PROJ}/work/redesign/*/esmfold/{design_id}.pdb"))
             + sorted(glob.glob(f"{PROJ}/work/redesign/*/esm/{design_id}.pdb")) if os.path.getsize(c) > 0]
    return max(cands, key=os.path.getmtime) if cands else None


def cache_file(sha, variant, root=CACHE, protocol=PROTOCOL):
    return os.path.join(root, f"{sha}__{variant}__free_binder__{protocol}.json")


def load_free_binder(sha, variant):
    """our own cache first, then D3's (identical structure sha + identical termini protocol, only the protocol tag differs)."""
    for p, origin in ((cache_file(sha, variant), f"NR_mech_cache/{PROTOCOL}"),
                      (cache_file(sha, variant, D3_CACHE, "D3_freestate_v1"), "D3_cache/D3_freestate_v1")):
        if os.path.exists(p):
            d = json.load(open(p))
            d["_origin"] = origin
            return d
    return None


# --------------------------------------------------------------------------------------------------- PROPKA stage
def cmd_propka(a):
    os.makedirs(CACHE, exist_ok=True)
    ids = [ln.strip() for ln in open(a.ids) if ln.strip()] if a.ids else FOCUS
    for d in ids:
        p = esm_monomer(d)
        if not p:
            print(f"MISSING esmfold monomer: {d}", flush=True)
            continue
        sha = sha256(p)
        need = [v for v in ("on", "off") if load_free_binder(sha, v) is None]
        if not need:
            print(f"skip (cached) {d} {os.path.relpath(p, PROJ)}", flush=True)
            continue
        wd = os.path.join(MECH, "propka_work", d)
        chain = chains_of(p)
        pk, resmap, warns = fss.run_propka_system(p, chain, wd, tuple(need), 1)
        for v in need:
            json.dump(dict(pk=pk[v], resmap=resmap, warnings=warns, path=os.path.relpath(p, PROJ), sha256=sha, variant=v,
                           kind="free_binder", design_id=d, source="esmfold", chains=",".join(chain), protocol=PROTOCOL,
                           propka="3.5.1 via scripts/quality/propka3_variant", utc=utc()), open(cache_file(sha, v), "w"))
        shutil.rmtree(wd, ignore_errors=True)
        print(f"{d} esmfold {need} ok ({len(pk[need[0]])} groups) {os.path.relpath(p, PROJ)}", flush=True)


def _aa(res):
    import gemmi
    return gemmi.find_tabulated_residue(res.name) is not None and gemmi.find_tabulated_residue(res.name).is_amino_acid()


def chains_of(path):
    import gemmi
    st = gemmi.read_structure(path)
    st.setup_entities()
    return [ch.name for ch in st[0] if any(_aa(r) for r in ch)][:1] or ["A"]


def monomer_sequence(path):
    import gemmi
    st = gemmi.read_structure(path)
    st.setup_entities()
    for ch in st[0]:
        aa = [r for r in ch if _aa(r)]
        if aa:
            return gemmi.one_letter_code([r.name for r in aa]).upper()
    return ""


# --------------------------------------------------------------------------------------------------- summarize stage
def cmd_summarize(a):
    ids = [ln.strip() for ln in open(a.ids) if ln.strip()] if a.ids else FOCUS
    sites = pd.read_csv(f"{PROJ}/tables/ph_sites_v3.tsv", sep="\t")
    cl = pd.read_csv(f"{PROJ}/tables/ph_clusters_v3.tsv", sep="\t")
    seqs = {}
    sp = f"{PROJ}/tables/designs_registry.tsv"
    if os.path.exists(sp):
        dm = pd.read_csv(sp, sep="\t")
        if "sequence" in dm.columns:
            seqs = dict(zip(dm.design_id, dm.sequence))
    rows, notes = [], []
    for d in ids:
        mono = esm_monomer(d)
        if not mono:
            notes.append(f"{d}: no ESMFold monomer -> free-binder swap not testable")
            continue
        sha = sha256(mono)
        mseq = monomer_sequence(mono)
        seq_ok = (seqs.get(d, "").upper() == mseq) if seqs.get(d) else None
        cls_d = cl[(cl.design_id == d) & (cl.main_eligible) & (cl.family == "af2")]
        for _, c in cls_d.iterrows():
            for variant in ("on", "off"):
                fb = load_free_binder(sha, variant)
                if fb is None:
                    notes.append(f"{d}/{variant}: no ESMFold PROPKA cache")
                    continue
                frm = {k: [int(v[0]), v[1]] for k, v in fb["resmap"].items()}
                pk_esm = {(g, o): v for (g, ch, o), v in fss.pk_by_orig(fb["pk"], frm).items()}
                g = sites[(sites.design_id == d) & (sites.cluster_id == c.cluster_id) &
                          (sites.role == "primary") & (sites.termini == variant) & (sites.in_shell)]
                P_cut = float(g.ddg_in_P.sum())
                P_esm, miss, mrows, shifts = 0.0, 0, [], []
                for _, r in g.iterrows():
                    if r.side != "binder":
                        P_esm += float(r.ddg_in_P)
                        continue
                    pkf = pk_esm.get((r.group, int(r.resnum)))
                    if pkf is None:
                        miss += 1
                        mrows.append(r.key)
                        continue                                   # contributes 0, counted
                    e = al.linkage_term(float(r.pka_bound), float(pkf), PH_REF, PH_LOW)
                    P_esm += e
                    if abs(e - float(r.ddg_in_P)) >= 0.02:
                        shifts.append((abs(e - float(r.ddg_in_P)), f"{r.key}:cut{float(r.ddg_in_P):+.3f}->esm{e:+.3f}"
                                                                   f"(pka_free {float(r.pka_free):.2f}->{float(pkf):.2f})"))

                def term(key):
                    sub = g[g.key == key]
                    if not len(sub):
                        return float("nan"), float("nan"), float("nan"), float("nan")
                    r = sub.iloc[0]
                    pkf = pk_esm.get((r.group, int(r.resnum)))
                    cutv = float(sub.ddg_in_P.sum())
                    esmv = al.linkage_term(float(r.pka_bound), float(pkf), PH_REF, PH_LOW) if pkf is not None else float("nan")
                    return cutv, esmv, float(r.pka_free), (float(pkf) if pkf is not None else float("nan"))

                h11_cut, h11_esm, h11_pkf_cut, h11_pkf_esm = term("binder:H11")
                h6_cut, h6_esm, h6_pkf_cut, h6_pkf_esm = term("binder:H6")
                rows.append(dict(
                    design_id=d, cluster_id=c.cluster_id, family=c.family, primary_source=c.primary_source, prep=c.primary_prep,
                    termini=variant, free_binder_source="esmfold_monomer", free_target_source="cut",
                    monomer_path=os.path.relpath(mono, PROJ), monomer_sha256=sha[:16], monomer_len=len(mseq),
                    sequence_matches_design=("" if seq_ok is None else bool(seq_ok)),
                    P_cut=round(P_cut, 4), P_esmfold=round(P_esm, 4), dP=round(P_esm - P_cut, 4),
                    class_cut=int(1 if P_cut >= 0.30 else (-1 if P_cut <= -0.30 else 0)),
                    class_esmfold=int(1 if P_esm >= 0.30 else (-1 if P_esm <= -0.30 else 0)),
                    n_binder_shell_sites=int((g.side == "binder").sum()), n_binder_sites_missing=miss,
                    missing_keys=";".join(mrows),
                    binder_site_shifts=";".join(t for _, t in sorted(shifts, reverse=True)),
                    ddg_H11_cut=_r(h11_cut), ddg_H11_esmfold=_r(h11_esm), d_ddg_H11=_r(h11_esm - h11_cut),
                    pka_free_H11_cut=_r(h11_pkf_cut), pka_free_H11_esmfold=_r(h11_pkf_esm),
                    ddg_H6_cut=_r(h6_cut), ddg_H6_esmfold=_r(h6_esm), d_ddg_H6=_r(h6_esm - h6_cut),
                    pka_free_H6_cut=_r(h6_pkf_cut), pka_free_H6_esmfold=_r(h6_pkf_esm),
                    pka_bound_source=f"ph_sites_v3.tsv build {BUILD_SITES} (R1b, read-only)",
                    propka_cache=os.path.relpath(cache_file(sha, variant), PROJ), cache_origin=fb["_origin"],
                    note="free-binder source sensitivity only; target free state = cut; uncalibrated PROPKA proxy, not an experimental statement",
                    utc=utc()))
    df = pd.DataFrame(rows)
    out = f"{PROJ}/tables/nr_free_binder_sensitivity.tsv"
    df.to_csv(out, sep="\t", index=False)
    print(f"{len(df)} rows -> {out}")
    if len(df):
        print(df.groupby(["design_id", "termini"])[["P_cut", "P_esmfold", "dP", "ddg_H11_cut", "ddg_H11_esmfold"]].median().round(3).to_string())
    for n in notes:
        print("NOTE:", n)


def _r(x):
    try:
        return round(float(x), 4)
    except Exception:
        return float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("propka")
    p1.add_argument("--ids")
    p1.set_defaults(fn=cmd_propka)
    p2 = sub.add_parser("summarize")
    p2.add_argument("--ids")
    p2.set_defaults(fn=cmd_summarize)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

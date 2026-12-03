#!/usr/bin/env python
"""ph_free_state_sources.py - task D3 part A: where the FREE-STATE pKa comes from, and how much of P depends on that choice.

WHY.  The project's P estimate (scripts/ph/apbs_linkage.py, scripts/quality/ph_multiconf*.py) takes pKa_free of the binder and of the TNF
trimer from the SAME coordinates as the complex ('cut' free states): no side-chain rearrangement, no conformational change, no alternative
free-state conformer.  This module recomputes P with free states that come from somewhere else, keeping everything else identical
(same PROPKA 3.5.1 via scripts/quality/propka3_variant, same termini on/off variants, same 6 A shell, same linkage formula imported from
apbs_linkage.linkage_term), so that the spread of P is attributable to the free-state source alone.

SOURCES
  free BINDER   cut      binder chain cut out of the complex coordinates (the current protocol)
                esmfold  the ESMFold monomer of the same sequence (novelty/*/work/esm/<design>.pdb, produced by the novelty pipeline)
                boltz<k> the Boltz-2 2.2.1 single-chain prediction, seed k, no template, msa: empty (validation/monomers/, see run_free_state.sbatch)
  free TARGET   cut      chains A,B,C cut out of the complex coordinates (the current protocol)
                apo      targets/prepared/human_trimer.cif (apo prepared trimer; Asp143 side chain GRAFTED - orientation borrowed and
                         uncertain, see targets/prepared/README.md; residues 1-5 are not modelled there, so sites 1-5 have no apo pKa)
  COMPLEX       AF2-multimer fused_template model 1 / model 2, original and restrained-relaxed (structures_relaxed/).  Boltz-2 human
                complexes are NOT used here: they have systematic target-chain breaks (reports/redesign_20261010, R1_boltz_breaks) and
                R1a's coordinate_quality_v3 gate was not available when this ran; the restriction is reported, not hidden.

WHAT IS COMPUTED
  P(complex structure, binder source, target source) = sum over titratable groups whose minimum heavy-atom distance to the partner
  IN THE COMPLEX is <= 6 A of  linkage_term(pKa_bound, pKa_free, 7.4, 6.0),  pKa_bound always from the complex structure,
  pKa_free from the chosen free-state source.  Sign convention of the whole project: P > 0 = binding weaker at pH 6.0 (wanted direction).
  A group that the free-state source does not have (e.g. target residues 1-5 in the apo file, or a terminus that only exists in the
  cut fragment) is reported with ddg_site = NaN and counted in n_sites_missing; it contributes 0 to P and that is stated per row.

RESIDUE NUMBERING.  apbs_linkage.prepare_structure renumbers each chain 1..N; this module always converts back to the SOURCE numbering
(resmap orig_num).  For the AF2/relaxed complexes the source numbering is already binder = design numbering 1..80 and target = mature
numbering 1..157.  The apo trimer is modelled from mature 6..157, so its local numbers are mature-5 and the back-conversion matters.
The chain assignment of the apo trimer vs the complex is VERIFIED by superposition before the pKa are matched (--check-chains).

UNCALIBRATED.  PROPKA is an empirical predictor (~1 pKa unit typical error; the His rank correlation quoted in the project spec is
rho ~ 0.2 and was never independently verified here).  Nothing in this file is an experimental statement.

usage
  ph_free_state_sources.py collect   [--ids FILE]            -> work/quality/v3/D3/free_state_jobs.tsv (free-state structures to run PROPKA on)
  ph_free_state_sources.py propka    [--list FILE] [--nproc 4]   PROPKA stage, cached by sha256+variant+protocol in work/quality/v3/D3/propka_cache
  ph_free_state_sources.py check-chains                      -> work/quality/v3/D3/apo_chain_mapping.json
  ph_free_state_sources.py summarize [--ids FILE]            -> tables/ph_free_state_sources_v3.tsv (+ _summary.tsv)
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, HERE)
sys.path.insert(0, f"{PROJ}/scripts/ph")
import apbs_linkage as al                 # noqa: E402  prepare_structure, run_propka, shell_flags, linkage_term, TITRATABLE_P, CONTACT_SHELL
import ph_multiconf_v2x as pmc            # noqa: E402  add_oxt, parse_complex_model, site_key (read-only import)
import structure_index as si              # noqa: E402

D3 = f"{PROJ}/work/quality/v3/D3"
CACHE = f"{D3}/propka_cache"              # D3's own cache: NEVER write into work/quality/propka_cache
SHARED_CACHE = f"{PROJ}/work/quality/propka_cache"   # read-only reuse of the complex/cut pKa of identical structures
PROPKA_VARIANT = f"{HERE}/propka3_variant"
PROTOCOL = "D3_freestate_v1"              # part of the cache key
PH_REF, PH_LOW = 7.4, 6.0
BINDER, TARGETS = "Z", ("A", "B", "C")
APO_TARGET = f"{PROJ}/targets/prepared/human_trimer.cif"
REF_DESIGNS = ["tnf_db5e518eb906", "tnf_53fc93d7102e", "tnf_6f7731a6dde0", "tnf_bf56a638a2d7"]
COORD_IDS_FILE = f"{PROJ}/work/redesign/d3_ids.txt"
COMPLEX_SOURCES = ("af2_m1", "af2_m2")    # AF2 fused_template model 1 / model 2 (seed 0)
ONE = pmc.ONE


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def design_ids():
    ids = list(REF_DESIGNS)
    if os.path.exists(COORD_IDS_FILE):
        for ln in open(COORD_IDS_FILE):
            d = ln.strip()
            if d and not d.startswith("#") and d not in ids:
                ids.append(d)
    return ids


# ------------------------------------------------------------------------------------------------------------- structure inventory
def esm_monomer(design_id):
    """newest ESMFold monomer of this design produced by the novelty pipeline (novelty/*/work/esm/<id>.pdb)."""
    import glob
    cands = sorted(glob.glob(f"{PROJ}/novelty/*/work/esm/{design_id}.pdb")) + sorted(glob.glob(f"{PROJ}/novelty/*/*/work/esm/{design_id}.pdb"))
    cands = [c for c in cands if os.path.getsize(c) > 0]
    if not cands:
        return None
    return max(cands, key=os.path.getmtime)


def boltz_monomers(design_id):
    """Boltz-2 single-chain predictions written by scripts/quality/run_free_state.sbatch -> {seed: path}"""
    import glob
    out = {}
    for p in sorted(glob.glob(f"{PROJ}/validation/monomers/boltz_results_{design_id}__binder__monomer__s*/predictions/*/*_model_0.cif")):
        stem = p.split("boltz_results_")[1].split("/")[0]
        seed = stem.rsplit("__s", 1)[1]
        out[f"boltz{seed}"] = p
    return out


def complexes(design_id):
    """AF2 fused_template human complexes (model 1 / 2) + their restrained-relaxed versions that the project accepted (pose_kept)."""
    preds = {p["source"]: p for p in si.af2_for([design_id], ("human",), ("fused_template",)) if p["canonical"] and p["exists"]}
    rows = []
    for s in COMPLEX_SOURCES:
        p = preds.get(s)
        if p is None:
            continue
        rows.append(dict(design_id=design_id, complex_source=s, prep="original", path=p["path"], pose_status="", tool="af2"))
        cif = f"{PROJ}/structures_relaxed/{design_id}/{s}_human_relaxed.cif"
        js = f"{PROJ}/structures_relaxed/{design_id}/{s}_human_relaxed.json"
        if os.path.exists(cif) and os.path.exists(js):
            try:
                rj = json.load(open(js))
            except Exception:
                continue
            if rj.get("status") == "ok" and rj.get("input_sha256") == sha256(p["path"]):
                rows.append(dict(design_id=design_id, complex_source=s, prep="relaxed", path=cif,
                                 pose_status=rj.get("pose_status", ""), tool="af2"))
    return rows


# ------------------------------------------------------------------------------------------------------------- PROPKA stage
def cache_path(sha, variant, kind):
    return os.path.join(CACHE, f"{sha}__{variant}__{kind}__{PROTOCOL}.json")


def run_propka_system(path, chains, wd, variants=("on", "off"), nproc=2):
    """PROPKA on ONE system (the given chains cut out of `path`), exactly the protocol of ph_multiconf_v2x:
    'on'  = OXT added geometrically to the last residue of each chain, PROPKA's own N+/C- detection;
    'off' = TNF_PROPKA_TERMINI=off (no N+, no C-, terminal charges act on nothing).
    Returns dict(variant -> {'GROUP|localnum|chain': pKa}), plus resmap local->(orig_num, resname)."""
    os.makedirs(wd, exist_ok=True)
    paths, resmap, warns, uid2key = al.prepare_structure(path, list(chains), [], wd)
    al.PROPKA = PROPKA_VARIANT
    res = {}
    for v in variants:
        src = paths["binder"]                       # prepare_structure writes the 'binder' file = exactly the requested chains
        dst = os.path.join(wd, f"sys_{v}.pdb")
        if v == "on":
            pmc.add_oxt(src, dst)
            os.environ.pop("TNF_PROPKA_TERMINI", None)
        else:
            shutil.copyfile(src, dst)
            os.environ["TNF_PROPKA_TERMINI"] = "off"
        res[v] = {pmc._keystr(k): val for k, val in al.run_propka(dst, wd).items()}
        os.environ.pop("TNF_PROPKA_TERMINI", None)
    return res, {f"{k[0]}|{k[1]}": [v["orig_num"], v["name"]] for k, v in resmap.items()}, warns


def cmd_propka(a):
    os.makedirs(CACHE, exist_ok=True)
    rows = [ln.rstrip("\n").split("\t") for ln in open(a.list) if ln.strip() and not ln.startswith("#")]
    for kind, design_id, src_name, chains, path in rows:
        sha = sha256(path)
        need = [v for v in ("on", "off") if not os.path.exists(cache_path(sha, v, kind))]
        if not need:
            print(f"skip (cached) {design_id} {kind}/{src_name}")
            continue
        t0 = time.time()
        wd = os.path.join(D3, "work", kind, f"{design_id}__{src_name}")
        pk, resmap, warns = run_propka_system(path, chains.split(","), wd, tuple(need), a.nproc)
        for v in need:
            json.dump(dict(pk=pk[v], resmap=resmap, warnings=warns, path=os.path.relpath(path, PROJ), sha256=sha, variant=v,
                           kind=kind, design_id=design_id, source=src_name, chains=chains, protocol=PROTOCOL,
                           propka="3.5.1 via scripts/quality/propka3_variant", utc=utc()), open(cache_path(sha, v, kind), "w"))
        shutil.rmtree(wd, ignore_errors=True)
        print(f"{design_id} {kind}/{src_name}: PROPKA {need} {time.time() - t0:.1f} s  ({len(pk[need[0]])} groups)", flush=True)


def cmd_collect(a):
    os.makedirs(D3, exist_ok=True)
    ids = [ln.strip() for ln in open(a.ids) if ln.strip()] if a.ids else design_ids()
    rows = []
    missing = []
    for d in ids:
        e = esm_monomer(d)
        if e:
            rows.append(("free_binder", d, "esmfold", "A", e))
        else:
            missing.append(f"{d}:esmfold")
        for name, p in boltz_monomers(d).items():
            rows.append(("free_binder", d, name, "Z", p))
        if not boltz_monomers(d):
            missing.append(f"{d}:boltz_monomer")
    rows.append(("free_target", "_shared", "apo", "A,B,C", APO_TARGET))
    out = f"{D3}/free_state_jobs.tsv"
    with open(out, "w") as fh:
        for r in rows:
            fh.write("\t".join(r) + "\n")
    print(f"{len(rows)} free-state structures -> {out}")
    if missing:
        print("MISSING (not produced yet):", ";".join(missing))
    return out


# ------------------------------------------------------------------------------------------------------------- chain-assignment check
def ca_coords(path, chain, numkey="auth"):
    import gemmi
    st = gemmi.read_structure(path)
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    out = {}
    for ch in st[0]:
        if ch.name != chain:
            continue
        for r in ch:
            a = r.find_atom("CA", "*")
            if a is not None:
                out[r.seqid.num] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def kabsch_rmsd(P, Q):
    Pc, Qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt((((P - Pc) @ R - (Q - Qc)) ** 2).sum(1).mean()))


def cmd_check_chains(a):
    """Does complex chain X correspond to apo chain X?  All 6 permutations, trimer-wide superposition RMSD (CA, mature 6-157)."""
    import itertools
    ids = [ln.strip() for ln in open(a.ids) if ln.strip()] if a.ids else design_ids()
    res = {}
    for d in ids:
        for c in complexes(d):
            key = f"{d}/{c['complex_source']}/{c['prep']}"
            apo = {t: ca_coords(APO_TARGET, t) for t in TARGETS}
            cpx = {t: ca_coords(c["path"], t) for t in TARGETS}
            best = {}
            for perm in itertools.permutations(TARGETS):
                P, Q = [], []
                for ct, at in zip(TARGETS, perm):
                    common = sorted(set(cpx[ct]) & set(apo[at]))
                    P += [cpx[ct][n] for n in common]
                    Q += [apo[at][n] for n in common]
                best["".join(perm)] = round(kabsch_rmsd(np.array(P), np.array(Q)), 3)
            ident = best["ABC"]
            bestperm = min(best.items(), key=lambda kv: kv[1])
            res[key] = dict(rmsd_per_permutation_A=best, identity_ABC_A=ident, best_permutation=bestperm[0], best_rmsd_A=bestperm[1],
                            identity_is_best=bool(bestperm[0] == "ABC"))
            print(key, res[key]["identity_ABC_A"], res[key]["best_permutation"], res[key]["best_rmsd_A"])
    out = f"{D3}/apo_chain_mapping.json"
    json.dump(dict(utc=utc(), note="CA RMSD (A) of the complex target trimer onto the apo prepared trimer for all 6 chain permutations; "
                                   "the pKa matching in ph_free_state_sources_v3.tsv uses the identity mapping A->A, B->B, C->C",
                   results=res), open(out, "w"), indent=1)
    print("->", out)


# ------------------------------------------------------------------------------------------------------------- summarize
def load_json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def load_complex_cache(sha, variant):
    """complex / cut-binder / cut-target pKa.  Re-uses the project's existing cache (work/quality/propka_cache, written by
    ph_multiconf*.py with the identical protocol and keyed by the structure sha256) when it exists; otherwise D3's own."""
    for p, origin in ((os.path.join(SHARED_CACHE, f"{sha}__{variant}.json"), "shared_ph_multiconf_cache"),
                      (cache_path(sha, variant, "complex"), "D3_cache")):
        d = load_json(p)
        if d is not None:
            d["_cache_origin"] = origin
            d["_cache_file"] = os.path.relpath(p, PROJ)
            return d
    return None


def pk_by_orig(pk_dict, resmap):
    """{'GROUP|local|chain': pKa}, resmap {'chain|local': [orig_num, resname]} -> {(group, chain, orig_num): pKa}"""
    out = {}
    for k, v in pk_dict.items():
        grp, local, ch = k.split("|")
        rm = resmap.get(f"{ch}|{local}")
        orig = int(rm[0]) if rm else int(local)
        out[(grp, ch, orig)] = v
    return out


def resname_by_orig(resmap):
    return {(k.split("|")[0], int(v[0])): v[1] for k, v in resmap.items()}


def cmd_summarize(a):
    ids = [ln.strip() for ln in open(a.ids) if ln.strip()] if a.ids else design_ids()
    apo_sha = sha256(APO_TARGET)
    rows, prob = [], []
    for d in ids:
        esm = esm_monomer(d)
        bz = boltz_monomers(d)
        binder_sources = {"cut": None}
        if esm:
            binder_sources["esmfold"] = (sha256(esm), "A")
        for name, p in sorted(bz.items()):
            binder_sources[name] = (sha256(p), "Z")
        target_sources = {"cut": None, "apo": (apo_sha, None)}
        for c in complexes(d):
            csha = sha256(c["path"])
            for variant in ("on", "off"):
                cc = load_complex_cache(csha, variant)
                if cc is None:
                    prob.append(f"{d}/{c['complex_source']}/{c['prep']}/{variant}: no complex PROPKA cache")
                    continue
                pk = {k: {tuple(kk.split("|")[:1]) + (kk.split("|")[1], kk.split("|")[2]): vv for kk, vv in v.items()}
                      for k, v in cc["pk"].items()}
                # cache keys: (GROUP, localnum_str, chain); the complexes are numbered 1..N == source numbering (verified: AF2/relaxed
                # target chains are mature 1-157 and the binder is 1-80), but convert through resmap anyway
                cres = {k: [int(v[0]), v[1]] for k, v in cc["resmap"].items()}
                pkc = pk_by_orig({f"{g}|{n}|{ch}": v for (g, n, ch), v in pk["complex"].items()}, cres)
                pkb_cut = pk_by_orig({f"{g}|{n}|{ch}": v for (g, n, ch), v in pk["binder"].items()}, cres)
                pkt_cut = pk_by_orig({f"{g}|{n}|{ch}": v for (g, n, ch), v in pk["target"].items()}, cres)
                rn = resname_by_orig(cres)
                shell = {(k.split("|")[0], int(cres[k][0])): v for k, v in cc["shell"].items()}
                # free-state pKa dictionaries per source
                freeb, freet = {}, {}
                for name, info in binder_sources.items():
                    if name == "cut":
                        freeb[name] = pkb_cut
                        continue
                    fsha, fch = info
                    fd = load_json(cache_path(fsha, variant, "free_binder"))
                    if fd is None:
                        prob.append(f"{d}/{name}/{variant}: no free-binder PROPKA cache")
                        continue
                    frm = {k: [int(v[0]), v[1]] for k, v in fd["resmap"].items()}
                    # free-state chain id may be A (ESMFold) - re-label to the binder chain of the complex
                    freeb[name] = {(g, BINDER, o): v for (g, ch, o), v in pk_by_orig(fd["pk"], frm).items()}
                for name, info in target_sources.items():
                    if name == "cut":
                        freet[name] = pkt_cut
                        continue
                    fd = load_json(cache_path(info[0], variant, "free_target"))
                    if fd is None:
                        prob.append(f"target/{name}/{variant}: no free-target PROPKA cache")
                        continue
                    frm = {k: [int(v[0]), v[1]] for k, v in fd["resmap"].items()}
                    freet[name] = pk_by_orig(fd["pk"], frm)
                # site rows: every titratable group PROPKA found in the complex, in the 6 A shell or not (flag kept)
                for (grp, ch, orig), pkac in sorted(pkc.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
                    if grp not in al.TITRATABLE_P:
                        continue
                    side = "binder" if ch == BINDER else "target"
                    dist = shell.get((ch, orig))
                    in_shell = dist is not None and dist <= al.CONTACT_SHELL
                    resn = rn.get((ch, orig), "?")
                    srcs = freeb if side == "binder" else freet
                    for sname, table in srcs.items():
                        pkaf = table.get((grp, ch, orig)) if table else None
                        ddg = al.linkage_term(pkac, pkaf, PH_REF, PH_LOW) if pkaf is not None else float("nan")
                        rows.append(dict(design_id=d, complex_source=c["complex_source"], prep=c["prep"], complex_structure=os.path.relpath(c["path"], PROJ),
                                         complex_sha256=csha, termini=variant, side=side, free_source_side=side, free_source=sname,
                                         group=grp, chain=ch, resnum=orig, resname=resn,
                                         key=pmc.site_key(side, grp, resn, orig), pka_free=pkaf, pka_bound=round(pkac, 3),
                                         delta_pka=(round(pkac - pkaf, 3) if pkaf is not None else float("nan")),
                                         min_dist_A=(round(dist, 3) if dist is not None else float("nan")), in_shell=in_shell,
                                         ddg_site=(round(ddg, 4) if pkaf is not None else float("nan")),
                                         cache_origin=cc["_cache_origin"]))
    df = pd.DataFrame(rows)
    if len(df) == 0:
        print("no rows (missing caches?):", prob[:10])
        return
    # P per (complex structure, termini, binder source, target source): shell sites only, missing free pKa contribute 0 and are counted
    tot = []
    b_srcs = sorted(set(df[df.side == "binder"].free_source))
    t_srcs = sorted(set(df[df.side == "target"].free_source))
    for (d, cs, prep, cst, variant), g in df.groupby(["design_id", "complex_source", "prep", "complex_structure", "termini"]):
        gs = g[g.in_shell]
        for bs in b_srcs:
            for ts in t_srcs:
                sel = pd.concat([gs[(gs.side == "binder") & (gs.free_source == bs)], gs[(gs.side == "target") & (gs.free_source == ts)]])
                if len(sel) == 0:
                    continue
                miss = int(sel.ddg_site.isna().sum())
                P = float(sel.ddg_site.fillna(0.0).sum())
                h11 = sel[(sel.side == "binder") & (sel.group == "HIS")]
                h11v = {f"ddg_H{int(r.resnum)}": round(float(r.ddg_site), 4) for r in h11.itertuples() if not math.isnan(r.ddg_site)}
                pos = sel[sel.ddg_site.fillna(0) > 0.05].groupby("key").ddg_site.sum()
                neg = sel[sel.ddg_site.fillna(0) < -0.05].groupby("key").ddg_site.sum()
                tot.append(dict(design_id=d, complex_source=cs, prep=prep, complex_structure=cst, termini=variant,
                                free_binder_source=bs, free_target_source=ts, P_total=round(P, 4), n_sites=len(sel),
                                n_sites_missing_free_pka=miss,
                                top_pos_site=(pos.idxmax() if len(pos) else None), top_pos_ddg=(round(float(pos.max()), 4) if len(pos) else 0.0),
                                top_neg_site=(neg.idxmin() if len(neg) else None), top_neg_ddg=(round(float(neg.min()), 4) if len(neg) else 0.0),
                                **h11v))
    tdf = pd.DataFrame(tot)
    os.makedirs(f"{PROJ}/tables", exist_ok=True)
    out_sites = f"{PROJ}/tables/ph_free_state_sources_v3.tsv"
    df["P_total_of_combination"] = ""           # the per-combination totals live in the summary table (one row per combination)
    df.drop(columns=["P_total_of_combination"]).to_csv(out_sites, sep="\t", index=False)
    out_sum = f"{PROJ}/tables/ph_free_state_sources_v3_summary.tsv"
    tdf.to_csv(out_sum, sep="\t", index=False)
    print(f"{len(df)} site rows -> {out_sites}\n{len(tdf)} (structure x termini x binder-source x target-source) rows -> {out_sum}")
    if len(tdf):
        print(tdf.groupby(["design_id", "free_binder_source", "free_target_source"]).P_total.describe()[["count", "mean", "min", "max"]].to_string())
    if prob:
        print("PROBLEMS:", len(prob))
        for p in prob[:12]:
            print("  ", p)



# ------------------------------------------------------------------------------------------------------------- part C: predictor disagreement
GB_ROOT = f"{PROJ}/work/quality/v3/D3/gb"
TAG2DESIGN = {d[4:10]: d for d in REF_DESIGNS}


def _gb_units():
    import glob
    out = {}
    for d in sorted(glob.glob(f"{GB_ROOT}/*/")):
        u = os.path.basename(d.rstrip("/"))
        if not os.path.exists(f"{d}/sites.json"):
            continue
        t = u.split("__")
        if len(t) == 4 and t[0] in TAG2DESIGN and t[1].startswith("af2") and t[2] in ("original", "relaxed"):
            out[u] = dict(design_id=TAG2DESIGN[t[0]], complex_source=t[1], prep=t[2], termini_variant=t[3], dir=d.rstrip("/"))
    return out


def _pb_A():
    """the existing PB-based A/B estimates (scripts/ph/apbs_linkage.py) for the four reference designs, wherever they were computed."""
    import glob
    rows = []
    for d in REF_DESIGNS:
        for p in sorted(glob.glob(f"{PROJ}/work/ph/*/{d}/summary.json")):
            try:
                j = json.load(open(p))
            except Exception:
                continue
            M = j.get("methods", {})
            cif = j.get("cif", "")
            rows.append(dict(design_id=d, A=M.get("A", {}).get("ddg_low_vs_ref_kcal"), B=M.get("B", {}).get("ddg_low_vs_ref_kcal"),
                             P_in_that_run=j.get("method_P_propka_linkage", {}).get("ddg_low_vs_ref_kcal"),
                             pdie=j.get("parameters", {}).get("pdie"), structure=os.path.relpath(cif, PROJ) if cif.startswith(PROJ) else cif,
                             structure_sha256=j.get("cif_sha256"), summary=os.path.relpath(p, PROJ)))
    return rows


def cmd_disagreement(a):
    """tables/ph_predictor_disagreement_v3.tsv - per design and conformer: P(PROPKA, cut), P(PROPKA, alternative free states),
    ddG(GB independent), ddG(GB coupled), and the PB 'A' estimate where one exists."""
    eps = a.eps_in
    fs = pd.read_csv(f"{PROJ}/tables/ph_free_state_sources_v3_summary.tsv", sep="\t")
    pb = pd.DataFrame(_pb_A())
    units = _gb_units()
    rows = []
    for u, meta in sorted(units.items()):
        if meta["termini_variant"] != "tcharged":
            continue
        d, cs, pr = meta["design_id"], meta["complex_source"], meta["prep"]
        sel = fs[(fs.design_id == d) & (fs.complex_source == cs) & (fs.prep == pr) & (fs.termini == "on")]
        def P(bs, ts):
            r = sel[(sel.free_binder_source == bs) & (sel.free_target_source == ts)]
            return float(r.P_total.iloc[0]) if len(r) else None
        gb = {}
        for bs_gb, bs_name in (("binder", "cut"), ("binder_esmfold", "esmfold"), ("binder_boltz1", "boltz1")):
            for ts_gb, ts_name in (("target", "cut"), ("target_apo", "apo")):
                p = f"{meta['dir']}/an_{bs_gb}__{ts_gb}.json"
                if not os.path.exists(p):
                    continue
                try:
                    j = json.load(open(p))[f"eps_{eps:g}"]
                except Exception:
                    continue
                gb[(bs_name, ts_name)] = (j["ddG_coupled"], j["ddG_independent"])
        pbr = pb[pb.design_id == d]
        row = dict(design_id=d, complex_source=cs, prep=pr, gb_unit=u,
                   P_propka_cut_cut=P("cut", "cut"), P_propka_esmfold_cut=P("esmfold", "cut"),
                   P_propka_boltz1_cut=P("boltz1", "cut"), P_propka_cut_apo=P("cut", "apo"), P_propka_esmfold_apo=P("esmfold", "apo"),
                   ddG_gb_coupled_cut_cut=(gb.get(("cut", "cut")) or (None, None))[0],
                   ddG_gb_independent_cut_cut=(gb.get(("cut", "cut")) or (None, None))[1],
                   ddG_gb_coupled_esmfold_cut=(gb.get(("esmfold", "cut")) or (None, None))[0],
                   ddG_gb_coupled_boltz1_cut=(gb.get(("boltz1", "cut")) or (None, None))[0],
                   ddG_gb_coupled_cut_apo=(gb.get(("cut", "apo")) or (None, None))[0],
                   gb_eps_in=eps,
                   A_pb_available=len(pbr) > 0,
                   A_pb=(float(pbr.A.iloc[0]) if len(pbr) and pbr.A.iloc[0] is not None else None),
                   A_pb_structure=(pbr.structure.iloc[0] if len(pbr) else None),
                   A_pb_same_structure_as_this_row=None, A_pb_pdie=(float(pbr.pdie.iloc[0]) if len(pbr) else None))
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df) == 0:
        print("no GB units analysed yet - run the GB stage first")
        return
    # is the PB 'A' structure the same file as the row's complex?
    fsx = pd.read_csv(f"{PROJ}/tables/ph_free_state_sources_v3.tsv", sep="\t")
    struct = {(r.design_id, r.complex_source, r.prep): r.complex_structure for r in fsx.drop_duplicates(["design_id", "complex_source", "prep"]).itertuples()}
    df["complex_structure"] = [struct.get((r.design_id, r.complex_source, r.prep)) for r in df.itertuples()]
    df["A_pb_same_structure_as_this_row"] = [bool(r.A_pb_structure == r.complex_structure) for r in df.itertuples()]
    # sign / rank agreement
    cols = ["P_propka_cut_cut", "P_propka_cut_apo", "ddG_gb_independent_cut_cut", "ddG_gb_coupled_cut_cut", "A_pb"]
    import numpy as np
    from scipy.stats import spearmanr
    stats = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            x, y = df[cols[i]], df[cols[j]]
            m = x.notna() & y.notna()
            if m.sum() < 3:
                stats.append(dict(pair=f"{cols[i]} vs {cols[j]}", n=int(m.sum()), spearman=None, p=None, sign_agreement=None,
                                  note="fewer than 3 paired values (INCONCLUSIVE)"))
                continue
            rho = spearmanr(x[m], y[m])
            sa = float(np.mean(np.sign(np.round(x[m], 3)) == np.sign(np.round(y[m], 3))))
            stats.append(dict(pair=f"{cols[i]} vs {cols[j]}", n=int(m.sum()), spearman=round(float(rho.statistic), 3),
                              p=float(f"{rho.pvalue:.4g}"), sign_agreement=round(sa, 3),
                              note="uncalibrated proxies; a high rho is agreement between models, not accuracy"))
    # design-level comparison: the PB 'A' estimate exists once per design (and on a DIFFERENT structure), so the per-row Spearman
    # above repeats values; this block compares one number per design (median over the design's rows).
    agg = df.groupby("design_id")[["P_propka_cut_cut", "P_propka_cut_apo", "ddG_gb_independent_cut_cut", "ddG_gb_coupled_cut_cut", "A_pb"]].median()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            x, y = agg[cols[i]], agg[cols[j]]
            m = x.notna() & y.notna()
            if m.sum() < 3:
                stats.append(dict(pair=f"[per design] {cols[i]} vs {cols[j]}", n=int(m.sum()), spearman=None, p=None,
                                  sign_agreement=None, note="fewer than 3 designs (INCONCLUSIVE)"))
                continue
            rho = spearmanr(x[m], y[m])
            sa = float(np.mean(np.sign(np.round(x[m], 3)) == np.sign(np.round(y[m], 3))))
            stats.append(dict(pair=f"[per design] {cols[i]} vs {cols[j]}", n=int(m.sum()), spearman=round(float(rho.statistic), 3),
                              p=float(f"{rho.pvalue:.4g}"), sign_agreement=round(sa, 3),
                              note="one value per design (median over its rows); A_pb comes from a DIFFERENT structure than the GB/PROPKA rows"))
    df["sign_flip_propka_vs_gb_coupled"] = [None if (pd.isna(r.P_propka_cut_cut) or pd.isna(r.ddG_gb_coupled_cut_cut))
                                            else bool(np.sign(round(r.P_propka_cut_cut, 3)) != np.sign(round(r.ddG_gb_coupled_cut_cut, 3)))
                                            for r in df.itertuples()]
    out = f"{PROJ}/tables/ph_predictor_disagreement_v3.tsv"
    df.round(4).to_csv(out, sep="\t", index=False)
    sp = f"{PROJ}/tables/ph_predictor_disagreement_v3_stats.tsv"
    pd.DataFrame(stats).to_csv(sp, sep="\t", index=False)
    print(f"{len(df)} rows -> {out}\n{len(stats)} pairwise comparisons -> {sp}")
    print(df[["design_id", "complex_source", "prep", "P_propka_cut_cut", "P_propka_cut_apo", "ddG_gb_independent_cut_cut",
              "ddG_gb_coupled_cut_cut", "A_pb", "A_pb_same_structure_as_this_row", "sign_flip_propka_vs_gb_coupled"]].round(3).to_string(index=False))
    print()
    print(pd.DataFrame(stats).to_string(index=False))



# ------------------------------------------------------------------------------------------------------- apo-target sensitivity (coordinator request)
TARGET_SITES_OF_INTEREST = (146, 73, 143, 127, 23)


def _apo_by_orig(variant):
    """{(group, chain, mature_resnum): pKa} of the apo prepared trimer (one PROPKA run per variant, written by `propka`)."""
    d = load_json(cache_path(sha256(APO_TARGET), variant, "free_target"))
    if d is None:
        return None
    rm = {k: [int(v[0]), v[1]] for k, v in d["resmap"].items()}
    return pk_by_orig(d["pk"], rm)


def _swap_target_free_state(d, apo):
    """R1b cache dict -> same dict with pk['target'] (= free target cut from the complex) replaced by the apo trimer pKa.
    Keys stay in the complex's local numbering; the translation goes through the complex resmap (orig = mature number).
    Returns (new_d, n_target_keys_dropped, n_shell_target_keys_dropped)."""
    out = dict(d)
    newt, drop, drop_shell = {}, 0, 0
    for (grp, num, ch), _ in d["pk"]["target"].items():
        rm = d["resmap"].get((ch, num))
        orig = int(rm[0]) if rm else num
        v = apo.get((grp, ch, orig))
        if v is None:
            drop += 1
            dist = d["shell"].get((ch, num))
            if dist is not None and dist <= al.CONTACT_SHELL:
                drop_shell += 1
            continue
        newt[(grp, num, ch)] = v
    out["pk"] = dict(d["pk"])
    out["pk"]["target"] = newt
    return out, drop, drop_shell


def _parse_families(x):
    """cluster family cell -> list ('af2', 'boltz2', 'af2,boltz2', 'af2+boltz2' ...), same representation as ph_multiconf_v3 families_list"""
    import re
    out = [t for t in re.split(r"[,;+\s]+", str(x or "")) if t]
    return out or ["unknown"]


def classify_designs(cl, df, mech, m3, build_id="", strict_build=True, which_list=("cut", "apo")):
    """ph_mechanism_rule_v2 per design for the cut and the apo free-target protocol, assembled EXACTLY like the main pipeline
    (scripts/quality/ph_multiconf_v3.py summarize):
      * main  = main-eligible clusters, sens = non-main clusters THAT HAVE A SCORE
      * n_sens_total = the number of non-main clusters that EXIST, taken from the same-build mechanism table (n_sensitivity_total);
        'scored' rows are never used to reconstruct it ('no such cluster' and 'cluster exists but was not scored' are different things:
        the second blocks class 1, rule_v2 docstring)
      * pairs = every cluster (main or not) that has both a primary and a paired structure scored, as (class_on primary, class_on paired)
      * top_on from the termini-on variant, top_off from the termini-off variant
    Fix of 2026-10-10 (independent review 20261010, counterexample tnf_30908eb78e01: one existing but unscorable non-main cluster was invisible
    to the old apo path, which then reported class 1 where the main table says unstable_or_unresolved)."""
    mech = mech.set_index("design_id")
    prim = df[(df.row_source == "ph_clusters_v3") & (df.role == "primary")].set_index("cluster_id")
    pair = df[(df.row_source == "ph_clusters_v3") & (df.role == "paired")].set_index("cluster_id")
    verdicts = []
    for d_, g in cl[cl.design_id != ""].groupby("design_id"):
        if d_ not in mech.index:
            raise SystemExit(f"design {d_} is in the cluster table but not in the mechanism table: inconsistent builds")
        mrow = mech.loc[d_]
        if strict_build and "build_id" in mech.columns and "build_id" in cl.columns:
            cb = set(g.build_id.astype(str))
            if str(mrow["build_id"]) not in cb:
                raise SystemExit(f"{d_}: cluster build {sorted(cb)} != mechanism build {mrow['build_id']}")
        n_sens_total = int(mrow["n_sensitivity_total"])
        for which in which_list:
            main, sens, pairs = [], [], []
            for r in g.itertuples():
                if r.cluster_id not in prim.index:
                    continue
                pr = prim.loc[r.cluster_id]
                if f"top_pos_{which}_on" in prim.columns:
                    ton, toff = pr[f"top_pos_{which}_on"], pr[f"top_pos_{which}_off"]
                else:                                                      # tables written before the fix
                    ton = toff = pr[f"top_pos_{which}"]
                c = dict(P_on=float(pr[f"P_on_{which}"]), P_off=float(pr[f"P_off_{which}"]),
                         top_on=(ton if isinstance(ton, str) else None), top_off=(toff if isinstance(toff, str) else None),
                         families=_parse_families(r.family))
                (main if bool(r.main_eligible) else sens).append(c)
                if r.cluster_id in pair.index:                             # all pairable clusters, as in the main pipeline
                    pp = pair.loc[r.cluster_id]
                    pairs.append((m3.cls(float(pr[f"P_on_{which}"])), m3.cls(float(pp[f"P_on_{which}"]))))
            state, ev = m3.rule_v2(main, sens, pairs, n_sens_total=n_sens_total)
            verdicts.append(dict(design_id=d_, free_target_source=which, state=state, n_main=len(main), n_sensitivity=len(sens),
                                 n_sensitivity_total=n_sens_total, n_sensitivity_not_computed=int(ev.get("n_sensitivity_not_computed", 0)),
                                 n_pairs=len(pairs), reason=ev.get("reason", ""), insufficient_evidence=ev.get("insufficient_evidence"),
                                 leaning=ev.get("leaning", ""), P_off_median_main=ev.get("P_off_median_main"),
                                 modal_top_site=ev.get("modal_top_site"), rule_version=m3.RULE_VERSION, build_id=build_id))
    return pd.DataFrame(verdicts)


def cmd_apo_sensitivity(a):
    """tables/ph_apo_target_sensitivity_v3.tsv - every cluster of tables/ph_clusters_v3.tsv re-scored with the free TARGET taken from
    the apo prepared trimer (free binder unchanged = cut from the complex), plus the ph_mechanism_rule_v2 class recomputed from those
    P values.  NO new PROPKA run on any complex: the complex/binder/target pKa come from R1b's cache work/quality/v3/propka_cache
    (read-only, keyed sha256+variant+protocol_hash by ph_multiconf_v3.cache_path) and the apo pKa from D3's own cache.
    The primary protocol (free target cut from the complex) is the pre-registered one and is NOT changed by this table."""
    import numpy as np
    sys.path.insert(0, HERE)
    import ph_multiconf_v3 as m3
    apo = {v: _apo_by_orig(v) for v in ("on", "off")}
    missing = [v for v, x in apo.items() if x is None]
    if missing:
        print(f"ERROR: no apo PROPKA cache for variant(s) {missing}; run `ph_free_state_sources.py propka` first")
        return
    cl = pd.read_csv(a.clusters, sep="\t").fillna("")
    build_id = f"d3_apo_sens_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{m3.protocol_hash_short()}"
    rows, prob = [], []
    cache_of = {}

    def score(struct_rel, role, variant):
        """-> dict(P_cut, P_apo, top sites, per-site breakdown) or None"""
        path = os.path.join(PROJ, struct_rel)
        if not os.path.exists(path):
            return None, f"missing structure {struct_rel}"
        sha = sha256(path)
        key = (sha, variant)
        if key not in cache_of:
            d = m3.load_cache(sha, variant)
            if d is None:
                p2 = os.path.join(SHARED_CACHE, f"{sha}__{variant}.json")
                if os.path.exists(p2):
                    d = m3._decode(json.load(open(p2)))
                    d["_origin"] = "shared_v2x_cache"
                else:
                    d = None
            else:
                d["_origin"] = "r1b_v3_cache"
            cache_of[key] = d
        d = cache_of[key]
        if d is None:
            return None, f"no PROPKA cache for {struct_rel} ({variant})"
        cut = m3.summarize_sites(m3.p_table(d))
        d2, drop, drop_shell = _swap_target_free_state(d, apo[variant])
        ap = m3.summarize_sites(m3.p_table(d2))
        per = {}
        for r in m3.p_table(d2):
            if r["side"] == "target" and int(r["orig_resnum"]) in TARGET_SITES_OF_INTEREST and r["in_shell"]:
                per[f"apo_ddg_target_{int(r['orig_resnum'])}"] = per.get(f"apo_ddg_target_{int(r['orig_resnum'])}", 0.0) + r["ddg_site"]
        for r in m3.p_table(d):
            if r["side"] == "target" and int(r["orig_resnum"]) in TARGET_SITES_OF_INTEREST and r["in_shell"]:
                per[f"cut_ddg_target_{int(r['orig_resnum'])}"] = per.get(f"cut_ddg_target_{int(r['orig_resnum'])}", 0.0) + r["ddg_site"]
        return dict(P_cut=cut["P"], P_apo=ap["P"], top_pos_apo=ap["top_pos_key"], top_pos_ddg_apo=ap["top_pos_ddg"],
                    top_neg_apo=ap["top_neg_key"], top_neg_ddg_apo=ap["top_neg_ddg"], top_pos_cut=cut["top_pos_key"],
                    top_neg_cut=cut["top_neg_key"], n_in_shell=ap["n_in_shell"], n_target_keys_without_apo_pka=drop,
                    n_shell_target_keys_without_apo_pka=drop_shell, cache_origin=d["_origin"], **per), None

    for r in cl.itertuples():
        for role, struct in (("primary", r.primary_structure), ("paired", r.paired_structure)):
            if not isinstance(struct, str) or not struct:
                continue
            rec = {}
            ok = True
            for variant in ("on", "off"):
                sc, err = score(struct, role, variant)
                if sc is None:
                    prob.append(f"{r.cluster_id}/{role}/{variant}: {err}")
                    ok = False
                    break
                for k, v in sc.items():
                    rec[f"{k}_{variant}" if k in ("P_cut", "P_apo", "top_pos_apo", "top_pos_cut") else k] = v
            if not ok:
                continue
            rec["top_pos_apo"] = rec.get("top_pos_apo_off")        # legacy column (= termini-off value, as before the 2026-10-10 fix)
            rec["top_pos_cut"] = rec.get("top_pos_cut_off")
            rows.append(dict(row_source="ph_clusters_v3", design_id=r.design_id, cluster_id=r.cluster_id, family=r.family,
                             primary_source=r.primary_source, role=role, structure=struct, structure_sha256=sha256(os.path.join(PROJ, struct)),
                             prep=(r.primary_prep if role == "primary" else ""), main_eligible=bool(r.main_eligible),
                             P_on_cut=rec["P_cut_on"], P_off_cut=rec["P_cut_off"], P_on_apo=rec["P_apo_on"], P_off_apo=rec["P_apo_off"],
                             delta_P_on_apo_minus_cut=rec["P_apo_on"] - rec["P_cut_on"],
                             delta_P_off_apo_minus_cut=rec["P_apo_off"] - rec["P_cut_off"],
                             class_on_cut=m3.cls(rec["P_cut_on"]), class_on_apo=m3.cls(rec["P_apo_on"]),
                             class_off_cut=m3.cls(rec["P_cut_off"]), class_off_apo=m3.cls(rec["P_apo_off"]),
                             P_on_cut_in_r1b_table=(float(r.P_on) if role == "primary" and r.P_on != "" else float("nan")),
                             **{k: v for k, v in rec.items() if k not in ("P_cut_on", "P_cut_off", "P_apo_on", "P_apo_off")},
                             build_id=build_id))
    # extra designs outside the four reference ones (coordinator item b)
    if a.extra_from and os.path.exists(a.extra_from):
        ex = pd.read_csv(a.extra_from, sep="\t")
        ex = ex[(ex.tool == "af2") & (ex.relaxed == True)] if "tool" in ex and "relaxed" in ex else ex
        seen = {r["design_id"] for r in rows}
        picked = []
        for d_, g in ex.groupby("design_id"):
            if d_ in seen or d_ in REF_DESIGNS:
                continue
            picked.append((d_, g))
            if len(picked) >= a.extra_n:
                break
        for d_, g in picked:
            for st in g.structure.tolist()[:2]:
                rec, ok = {}, True
                for variant in ("on", "off"):
                    sc, err = score(st, "extra", variant)
                    if sc is None:
                        prob.append(f"extra {d_}/{variant}: {err}")
                        ok = False
                        break
                    for k, v in sc.items():
                        rec[f"{k}_{variant}" if k in ("P_cut", "P_apo") else k] = v
                if not ok:
                    continue
                rows.append(dict(row_source="v2x_extra_design", design_id=d_, cluster_id="", family="af2", primary_source="",
                                 role="extra", structure=st, structure_sha256=sha256(os.path.join(PROJ, st)), prep="relaxed",
                                 main_eligible=False, P_on_cut=rec["P_cut_on"], P_off_cut=rec["P_cut_off"],
                                 P_on_apo=rec["P_apo_on"], P_off_apo=rec["P_apo_off"],
                                 delta_P_on_apo_minus_cut=rec["P_apo_on"] - rec["P_cut_on"],
                                 delta_P_off_apo_minus_cut=rec["P_apo_off"] - rec["P_cut_off"],
                                 class_on_cut=m3.cls(rec["P_cut_on"]), class_on_apo=m3.cls(rec["P_apo_on"]),
                                 class_off_cut=m3.cls(rec["P_cut_off"]), class_off_apo=m3.cls(rec["P_apo_off"]),
                                 P_on_cut_in_r1b_table=float("nan"),
                                 **{k: v for k, v in rec.items() if k not in ("P_cut_on", "P_cut_off", "P_apo_on", "P_apo_off")},
                                 build_id=build_id))
    df = pd.DataFrame(rows)
    if len(df) == 0:
        print("no rows; problems:", prob[:10])
        return
    # ---- per design: ph_mechanism_rule_v2 recomputed from the apo-target P (function imported from ph_multiconf_v3)
    mech = pd.read_csv(a.mechanism, sep="\t", low_memory=False)
    vd = classify_designs(cl, df, mech, m3, build_id=build_id, strict_build=True)
    if len(vd):
        piv = vd.pivot_table(index="design_id", columns="free_target_source", values="state", aggfunc="first")
        vd["protocol_sensitive"] = [bool(piv.loc[r.design_id, "cut"] != piv.loc[r.design_id, "apo"]) for r in vd.itertuples()]
        # also attach the per-design class to every structure row
        cmap = {(r.design_id, r.free_target_source): r.state for r in vd.itertuples()}
        df["design_class_cut"] = [cmap.get((r.design_id, "cut"), "") for r in df.itertuples()]
        df["design_class_apo"] = [cmap.get((r.design_id, "apo"), "") for r in df.itertuples()]
        df["design_protocol_sensitive"] = [(cmap.get((r.design_id, "cut"), "") != cmap.get((r.design_id, "apo"), ""))
                                           if cmap.get((r.design_id, "cut"), "") else None for r in df.itertuples()]
    note = ("the primary protocol (free target cut from the complex) is the pre-registered one and is unchanged; apo is a parallel "
            "sensitivity block; neither is claimed more realistic. apo = targets/prepared/human_trimer.cif = the 1TNF crystal "
            "structure with a GRAFTED Asp143 side chain (orientation borrowed, uncertain) and mature 1-5 not modelled. "
            "ph_mechanism_rule_v2 class computed by calling scripts/quality/ph_multiconf_v3.rule_v2 (not re-implemented).")
    df["note"] = note
    out = f"{PROJ}/tables/ph_apo_target_sensitivity_v3.tsv"
    tmp = out + f".tmp.{os.getpid()}"
    df.round(5).to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, out)
    out2 = f"{PROJ}/tables/ph_apo_target_sensitivity_v3_designs.tsv"
    if len(vd):
        tmp2 = out2 + f".tmp.{os.getpid()}"
        vd["note"] = note
        vd.round(5).to_csv(tmp2, sep="\t", index=False)
        os.replace(tmp2, out2)
    print(f"{len(df)} structure rows -> {out}")
    print(f"{len(vd)} design-class rows -> {out2}")
    print(f"build_id={build_id}  clusters_table_rows={len(cl)}  main_eligible={int(cl.main_eligible.sum())}")
    m = df[df.row_source == "ph_clusters_v3"]
    if len(m):
        chk = (m.P_on_cut - m.P_on_cut_in_r1b_table).abs().max()
        print(f"consistency with R1b's P_on (primary rows): max |diff| = {chk:.6f} kcal/mol")
        print(m.groupby(["design_id", "role"])[["P_on_cut", "P_on_apo", "delta_P_on_apo_minus_cut"]].median().round(3).to_string())
    e = df[df.row_source == "v2x_extra_design"]
    if len(e):
        print(f"\nextra designs (outside the four reference designs): n={e.design_id.nunique()} designs, {len(e)} structures")
        print(f"  delta P_on (apo - cut): mean {e.delta_P_on_apo_minus_cut.mean():+.3f} sd {e.delta_P_on_apo_minus_cut.std():.3f} "
              f"min {e.delta_P_on_apo_minus_cut.min():+.3f} max {e.delta_P_on_apo_minus_cut.max():+.3f}")
        print(f"  class changes (on): {int((e.class_on_cut != e.class_on_apo).sum())}/{len(e)}")
    if len(vd):
        print("\nper-design class (cut vs apo):")
        print(vd.pivot_table(index="design_id", columns="free_target_source", values="state", aggfunc="first").to_string())
    if prob:
        print(f"\nPROBLEMS ({len(prob)}):")
        for x in prob[:12]:
            print("  ", x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--ids")
    r = sub.add_parser("propka")
    r.add_argument("--list", default=f"{D3}/free_state_jobs.tsv")
    r.add_argument("--nproc", type=int, default=2)
    k = sub.add_parser("check-chains")
    k.add_argument("--ids")
    s = sub.add_parser("summarize")
    s.add_argument("--ids")
    g = sub.add_parser("disagreement")
    g.add_argument("--eps-in", type=float, default=4.0)
    ap2 = sub.add_parser("apo-sensitivity")
    ap2.add_argument("--clusters", default=f"{PROJ}/tables/ph_clusters_v3.tsv")
    ap2.add_argument("--mechanism", default=f"{PROJ}/tables/ph_mechanism_v3.tsv", help="same-build mechanism table: the source of the true non-main cluster totals (n_sensitivity_total)")
    ap2.add_argument("--extra-from", default=f"{PROJ}/tables/ph_multiconf_v2x.tsv")
    ap2.add_argument("--extra-n", type=int, default=10)
    a = ap.parse_args()
    {"collect": cmd_collect, "propka": cmd_propka, "check-chains": cmd_check_chains, "summarize": cmd_summarize,
     "disagreement": cmd_disagreement, "apo-sensitivity": cmd_apo_sensitivity}[a.cmd](a)


if __name__ == "__main__":
    main()

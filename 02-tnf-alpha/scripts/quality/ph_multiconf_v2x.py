#!/usr/bin/env python
# FORK of ph_multiconf.py (2026-10-08 ~07:45Z) for the designs added to research set v2 after the quality track started: identical code, only the output tables carry the suffix _v2x so that the track's own tables are never overwritten. Use with TNF_RESEARCH_IDS.
"""ph_multiconf.py - multi-conformer pH-mechanism check (PROPKA only; NO Poisson-Boltzmann here) for the research designs
(response to the independent review of 2026-10-08, sections 3-4).  Human complexes, pH 7.4 -> 6.0.  DDG_P > 0 = binding weaker at pH 6.0 (the wanted direction).

WHAT IS COMPUTED, PER CONFORMER
  conformer = one human trimer complex: AF2 model 1 / model 2 (seed 0), AF2 seed-1 replicate when it exists, Boltz-2 seed 1/2/3 when they exist, and the restrained-relaxed
  version (structures_relaxed/, scripts/quality/relax_restrained.py) of each one whose pose stayed (pose_status == pose_kept).  At most 8 conformers per design: predictions are
  taken in the order af2_m1, af2_m2, boltz_seed1, af2_s1_m1, boltz_seed2, af2_s1_m2, boltz_seed3, af2_s2_m1 ... (original first, then its relaxed version) until 8 are reached;
  a prediction is skipped if its binder chain has a peptide break (C-N > 1.8 A), if it has more than 40 breaks in all chains (a failed sample), or if a break lies at the interface (a break residue with a heavy atom within 6 A of the binder); a prediction whose file is byte-identical (sha256) to an earlier conformer of the same design is dropped (AF2 seed-1 replicate = seed 0 in 38/44 human cases).
  The structure is cut exactly like scripts/ph/apbs_linkage.py does (its prepare_structure: protein heavy atoms, first alt-loc, chains Z + A,B,C -> complex.pdb, binder.pdb,
  target.pdb with identical coordinates), PROPKA 3.5.1 is run on the three files, and the P estimate is the code of apbs_linkage.py (its linkage_term, shell_flags and the 6 A
  shell rule are IMPORTED, not re-implemented): P = sum over titratable groups within 6 A of the partner of -RT ln10 [log10(1+10^(pKa_c-6.0)) / (1+10^(pKa_f-6.0)) -
  log10(1+10^(pKa_c-7.4)) / (1+10^(pKa_f-7.4))], pKa_c from the complex, pKa_f from the binder alone / the TNF trimer alone, both cut from the SAME coordinates.
  TERMINI (two variants of the whole calculation, selected with scripts/quality/propka3_variant):
     on      N+ of every chain (PROPKA starts a terminus after each TER) AND C- of every chain (an OXT atom is added geometrically to the last residue; none of the AF2/Boltz
             structures has one) are titratable sites.
     off     no terminus is recognised at all: no N+, no C-, and (PROPKA lets only titratable groups interact) no terminal charge acts on any other group.
     legacy  (original structures only, for the regression test against work/ph/score_af2s1) = the protocol of the earlier P scores: N+ only, no C- (no OXT).
  Site level: for the interface His, TNF E146 / D143 / E127 / E23 (all three protomers) and every binder Asp/Glu: pKa free, pKa bound, delta, 6 A-shell flag, DDG contribution.
  Site keys used to compare conformers are protomer-agnostic: 'binder:E64', 'target:E146' (contributions of the same TNF residue number are summed over protomers), 'binder:Nterm'.

STATE RULE FOR tables/ph_mechanism_v2x.tsv  (frozen BEFORE any research-set conformer was analysed; see work/quality/ph_mechanism_rule_v1.txt for the time stamp, the sha256 of this text and the three conformer-eligibility amendments, all made before the results were looked at)
  A conformer is positive if P >= +0.30 kcal/mol, negative if P <= -0.30, neutral otherwise (0.30 = the dead band used in the project's earlier notes).
  n = number of conformers (originals + relaxed).  Need n >= 4 and >= 2 relaxed conformers, otherwise  unresolved.
  consistent_positive_site_mechanism : (i) >= 75% of the conformers are positive with termini 'on'; (ii) >= 75% of the RELAXED conformers are positive; (iii) the most frequent
        top positive site (largest positive site contribution) is the top site in >= 75% of the conformers and is not a terminus; (iv) with termini 'off' (i)-(iii) hold again
        with the same top site.
  consistent_negative                : >= 75% of the conformers, and >= 75% of the relaxed conformers, are negative with termini 'on' AND with termini 'off'.
  sign_unstable                      : neither of the above and at least one of: both a positive and a negative conformer exist (either variant); the class (positive /
        neutral / negative) differs between termini 'on' and 'off' for >= 25% of the conformers; the class differs between a structure and its relaxed version for >= 25% of the pairs.
  unresolved                         : everything else (too few conformers, mostly neutral P, a positive sign without a consistent site, ...).
  Even 'consistent_positive_site_mechanism' is a computational hypothesis about a rigid, uncalibrated proxy, not evidence of a pH switch.

usage:
  ph_multiconf.py collect [--out work/quality/multiconf_conformers.tsv]
  ph_multiconf.py run --list work/quality/multiconf_conformers.tsv [--task-id N --chunk K] [--nproc 4] [--variants on,off]       PROPKA stage (cached by sha256+variant)
  ph_multiconf.py summarize [--list ...]                                                                                      all tables + tables/ph_mechanism_v2x.tsv
  ph_multiconf.py repro [--designs a,b,c]                                                                                     site-level re-computation of the review's examples
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/scripts/ph")
import structure_index as si                                     # noqa: E402
import structure_quality as sq                                   # noqa: E402
import apbs_linkage as al                                        # noqa: E402  (imported: prepare_structure, run_propka, shell_flags, linkage_term, TITRATABLE_P, CONTACT_SHELL)

PROJ = si.PROJ
WORK = f"{PROJ}/work/quality/multiconf"
CACHE = f"{PROJ}/work/quality/propka_cache"
PROPKA_VARIANT = f"{HERE}/propka3_variant"
PH_REF, PH_LOW = 7.4, 6.0
DEAD = 0.30
FRAC = 0.75
MIN_CONF, MIN_RELAXED, MAX_CONF = 4, 2, 8
BINDER, TARGETS = "Z", ("A", "B", "C")
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M",
       "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
TARGET_CARBOXYLATES = {146: "GLU", 143: "ASP", 127: "GLU", 23: "GLU"}
RULE_VERSION = "ph_mechanism_rule_v1"


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------------------------------------------------------------------ conformer collection
PRED_ORDER = ["af2_m1", "af2_m2", "boltz_seed1", "af2_s1_m1", "boltz_seed2", "af2_s1_m2", "boltz_seed3", "af2_s2_m1", "af2_s2_m2", "boltz_seed4"]


MAX_BREAKS_TOTAL = 40            # a prediction with more peptide breaks (all chains) is a failed sample, not a conformer (Boltz-2 human: 18-24 breaks are typical; one 229)
SHELL_A = 6.0                    # a break is an 'interface break' if either of its two residues has a heavy atom within this distance of the binder (= the P-score shell)


def _breaks(path):
    """(breaks in the binder chain, breaks in all chains, breaks at the interface)"""
    from scipy.spatial import cKDTree
    A = sq.load_atoms(path)
    br = [x for x in sq.peptide_bonds(A) if x[3] > sq.CN_BREAK]
    chain, resnum, xyz = A["chain"], A["resnum"], A["xyz"]
    tree = cKDTree(xyz[chain == BINDER])
    n_if = 0
    for c, a, b, d, g in br:
        if c == BINDER:
            continue
        for rn in (a, b):
            idx = np.where((chain == c) & (resnum == rn))[0]
            if len(idx) and tree.query(xyz[idx])[0].min() <= SHELL_A:
                n_if += 1
                break
    return sum(1 for x in br if x[0] == BINDER), len(br), n_if


def collect(design_ids=None, max_conf=MAX_CONF):
    design_ids = design_ids or si.research_ids()
    preds = si.af2_for(design_ids, ("human",), ("fused_template",)) + si.boltz_for(design_ids, ("human",))
    rows = []
    for d in design_ids:
        mine = {p["source"]: p for p in preds if p["design_id"] == d and p["canonical"] and p["exists"]}
        order = [s for s in PRED_ORDER if s in mine] + sorted(s for s in mine if s not in PRED_ORDER)
        confs = []
        skipped = []
        seen = {}                                                       # sha256 of the structure file -> source (a byte-identical prediction is not a new conformer)
        for s in order:
            p = mine[s]
            if len(confs) >= max_conf:
                skipped.append(f"{s}:cap")
                continue
            sha = sq.sha256(p["path"])
            if sha in seen:
                skipped.append(f"{s}:identical_to_{seen[sha]}")
                continue
            nb, nt, ni = _breaks(p["path"])
            if nb > 0 or nt > MAX_BREAKS_TOTAL or ni > 0:
                skipped.append(f"{s}:binder_break" if nb > 0 else (f"{s}:{nt}_breaks" if nt > MAX_BREAKS_TOTAL else f"{s}:interface_break"))
                continue
            seen[sha] = s
            confs.append(dict(design_id=d, conf_id=s, source=s, relaxed=False, path=p["path"], input_path=p["path"], pose_status="", tool=p["tool"]))
            if len(confs) >= max_conf:
                continue
            js = f"{PROJ}/structures_relaxed/{d}/{s}_human_relaxed.json"
            cif = f"{PROJ}/structures_relaxed/{d}/{s}_human_relaxed.cif"
            if os.path.exists(js) and os.path.exists(cif):
                try:
                    rj = json.load(open(js))
                except Exception:
                    continue
                if rj.get("input_sha256") != sq.sha256(p["path"]):
                    skipped.append(f"{s}+rlx:stale")
                    continue
                if rj.get("status") != "ok":
                    skipped.append(f"{s}+rlx:{rj.get('status')}")
                    continue
                if rj.get("pose_status") == "pose_kept":
                    confs.append(dict(design_id=d, conf_id=f"{s}+rlx", source=s, relaxed=True, path=cif, input_path=p["path"], pose_status="pose_kept", tool=p["tool"]))
                else:
                    skipped.append(f"{s}+rlx:{rj.get('pose_status')}")
        for c in confs:
            c["skipped_in_design"] = ";".join(skipped)
        rows += confs
    return rows


# ------------------------------------------------------------------------------------------------------------------------------ PROPKA stage
def _read_pdb_lines(path):
    return open(path).read().split("\n")


def add_oxt(src_pdb, dst_pdb):
    """Add an OXT atom to the last residue of every chain of a PDB written by gemmi (C-terminal carboxylate: OXT = C + 1.25 A along -(u_CA + u_O), u = unit vectors from C)."""
    lines = _read_pdb_lines(src_pdb)
    out = []
    # find residue blocks per chain
    atoms = [(i, ln) for i, ln in enumerate(lines) if ln.startswith(("ATOM", "HETATM"))]
    last_of_chain = {}
    for i, ln in atoms:
        last_of_chain[ln[21]] = (ln[22:26], ln[17:20])
    insert_after = {}
    for ch, (rn, rname) in last_of_chain.items():
        blk = {ln[12:16].strip(): (i, ln) for i, ln in atoms if ln[21] == ch and ln[22:26] == rn}
        if "OXT" in blk or not all(k in blk for k in ("C", "CA", "O")):
            continue
        xyz = {k: np.array([float(blk[k][1][30:38]), float(blk[k][1][38:46]), float(blk[k][1][46:54])]) for k in ("C", "CA", "O")}
        a = (xyz["CA"] - xyz["C"]) / np.linalg.norm(xyz["CA"] - xyz["C"])
        b = (xyz["O"] - xyz["C"]) / np.linalg.norm(xyz["O"] - xyz["C"])
        c = -(a + b)
        c /= np.linalg.norm(c)
        pos = xyz["C"] + 1.25 * c
        o_line = blk["O"][1]
        new = o_line[:12] + " OXT" + o_line[16:30] + f"{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}" + o_line[54:]
        insert_after[blk["O"][0]] = new
    for i, ln in enumerate(lines):
        out.append(ln)
        if i in insert_after:
            out.append(insert_after[i])
    open(dst_pdb, "w").write("\n".join(out))


def parse_complex_model(complex_pdb):
    """minimal 'model' dict for apbs_linkage.shell_flags from the prepared complex.pdb (heavy atoms)."""
    chain, num, name, xyz = [], [], [], []
    for ln in open(complex_pdb):
        if ln.startswith(("ATOM", "HETATM")):
            chain.append(ln[21])
            num.append(int(ln[22:26]))
            name.append(ln[12:16].strip())
            xyz.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return dict(chain=np.array(chain), num=np.array(num), name=np.array(name), xyz=np.array(xyz))


def _keystr(k):
    return f"{k[0]}|{k[1]}|{k[2]}"


def propka_conformer(path, wd, variants=("on", "off"), nproc=4, legacy=False):
    """Run PROPKA on complex / binder / target cut from `path` for every variant.  Returns dict(variant -> dict(pk_complex, pk_binder, pk_target)), shell (min heavy-atom
    distance to the partner per residue), resmap (chain,num) -> (orig_num, resname), warnings."""
    os.makedirs(wd, exist_ok=True)
    paths, resmap, warns, uid2key = al.prepare_structure(path, [BINDER], list(TARGETS), wd)
    model = parse_complex_model(paths["complex"])
    heavy = np.array([not n.startswith("H") for n in model["name"]])
    isb = np.isin(model["chain"], [BINDER])
    shell = al.shell_flags(model, heavy, isb)
    todo = list(variants) + (["legacy"] if legacy else [])
    res = {}
    al.PROPKA = PROPKA_VARIANT
    for v in todo:
        files = {}
        for k in ("complex", "binder", "target"):
            src = paths[k]
            if v == "on":
                dst = os.path.join(wd, f"{k}_on.pdb")
                add_oxt(src, dst)
            else:
                dst = os.path.join(wd, f"{k}_{v}.pdb")
                shutil.copyfile(src, dst)
            files[k] = dst
        if v == "off":
            os.environ["TNF_PROPKA_TERMINI"] = "off"
        else:
            os.environ.pop("TNF_PROPKA_TERMINI", None)
        with ThreadPoolExecutor(max_workers=max(1, min(nproc, 3))) as ex:
            futs = {k: ex.submit(al.run_propka, files[k], wd) for k in files}
            res[v] = {k: {_keystr(kk): vv for kk, vv in f.result().items()} for k, f in futs.items()}
        os.environ.pop("TNF_PROPKA_TERMINI", None)
    return dict(pk=res, shell={f"{k[0]}|{k[1]}": v for k, v in shell.items()},
                resmap={f"{k[0]}|{k[1]}": [v["orig_num"], v["name"]] for k, v in resmap.items()}, warnings=warns)


def cache_path(sha, variant):
    return os.path.join(CACHE, f"{sha}__{variant}.json")


def run_conformers(rows, variants=("on", "off"), nproc=4, log=print):
    os.makedirs(CACHE, exist_ok=True)
    for r in rows:
        sha = sq.sha256(r["path"])
        need = [v for v in variants if not os.path.exists(cache_path(sha, v))]
        legacy_needed = (not r["relaxed"]) and not os.path.exists(cache_path(sha, "legacy"))
        if not need and not legacy_needed:
            continue
        t0 = time.time()
        wd = os.path.join(WORK, r["design_id"], r["conf_id"].replace("+", "_"))
        out = propka_conformer(r["path"], wd, tuple(need), nproc, legacy=legacy_needed)
        for v in list(need) + (["legacy"] if legacy_needed else []):
            json.dump(dict(pk=out["pk"][v], shell=out["shell"], resmap=out["resmap"], warnings=out["warnings"], path=r["path"], sha256=sha, variant=v, utc=utc()),
                      open(cache_path(sha, v), "w"))
        shutil.rmtree(wd, ignore_errors=True)
        log(f"{r['design_id']} {r['conf_id']}: PROPKA {need}{'+legacy' if legacy_needed else ''} {time.time() - t0:.1f} s")


# ------------------------------------------------------------------------------------------------------------------------------ analysis of cached PROPKA results
def load_cache(sha, variant):
    p = cache_path(sha, variant)
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    d["pk"] = {k: {tuple(kk.split("|")[:1]) + (int(kk.split("|")[1]), kk.split("|")[2]): vv for kk, vv in v.items()} for k, v in d["pk"].items()}
    d["shell"] = {(k.split("|")[0], int(k.split("|")[1])): v for k, v in d["shell"].items()}
    d["resmap"] = {(k.split("|")[0], int(k.split("|")[1])): v for k, v in d["resmap"].items()}
    return d


def site_key(side, group, resname, num):
    if group == "N+":
        return f"{side}:Nterm"
    if group == "C-":
        return f"{side}:Cterm"
    return f"{side}:{ONE.get(resname, '?')}{num}"


def p_table(d, ph_ref=PH_REF, ph_low=PH_LOW):
    """site rows for every titratable group PROPKA found in the complex and in the partner (same definition as apbs_linkage's P)."""
    pk_c, pk_b, pk_t = d["pk"]["complex"], d["pk"]["binder"], d["pk"]["target"]
    rows = []
    for key, c in pk_c.items():
        grp, num, ch = key
        if grp not in al.TITRATABLE_P:
            continue
        side = "binder" if ch == BINDER else "target"
        f = (pk_b if side == "binder" else pk_t).get(key)
        if f is None:
            continue
        dist = d["shell"].get((ch, num))
        in_shell = dist is not None and dist <= al.CONTACT_SHELL
        rn = d["resmap"].get((ch, num), [num, "?"])
        rows.append(dict(side=side, chain=ch, resnum=num, orig_resnum=rn[0], resname=rn[1], group=grp, pka_free=f, pka_bound=c, delta_pka=c - f, min_dist_A=dist,
                         in_shell=in_shell, ddg_site=al.linkage_term(c, f, ph_ref, ph_low), key=site_key(side, grp, rn[1], num)))
    for r in rows:
        r["ddg_in_P"] = r["ddg_site"] if r["in_shell"] else 0.0
        r["label"] = (f"Nterm{r['chain']}" if r["group"] == "N+" else f"Cterm{r['chain']}" if r["group"] == "C-" else f"{ONE.get(r['resname'], '?')}{r['resnum']}{r['chain']}")
    return rows


def required_flag(r):
    if r["group"] == "HIS":
        return "his"
    if r["side"] == "target" and r["resnum"] in TARGET_CARBOXYLATES and r["group"] in ("ASP", "GLU"):
        return "target_carboxylate"
    if r["side"] == "binder" and r["group"] in ("ASP", "GLU") and r["in_shell"]:
        return "binder_acid_in_shell"
    return ""


def summarize_rows(rows):
    """P total and top positive / top negative site keys (sums over protomers)."""
    agg = {}
    for r in rows:
        if r["in_shell"]:
            agg[r["key"]] = agg.get(r["key"], 0.0) + r["ddg_site"]
    P = float(sum(agg.values()))
    pos = {k: v for k, v in agg.items() if v > 0.05}
    neg = {k: v for k, v in agg.items() if v < -0.05}
    top_pos = max(pos.items(), key=lambda kv: kv[1]) if pos else (None, 0.0)
    top_neg = min(neg.items(), key=lambda kv: kv[1]) if neg else (None, 0.0)
    return dict(P=P, top_pos_key=top_pos[0], top_pos_ddg=top_pos[1], top_neg_key=top_neg[0], top_neg_ddg=top_neg[1], n_in_shell=int(sum(1 for r in rows if r["in_shell"])), agg=agg)


def cls(p, dead=None):
    dead = DEAD if dead is None else dead
    return 1 if p >= dead else (-1 if p <= -dead else 0)


def verdict(confs, dead=None):
    """confs: list of dict(relaxed(bool), source, P_on, P_off, top_on, top_off).  Returns (state, evidence dict).  Rule documented in the module docstring."""
    n = len(confs)
    nrel = sum(1 for c in confs if c["relaxed"])
    ev = dict(n=n, n_relaxed=nrel)
    if n < MIN_CONF or nrel < MIN_RELAXED:
        ev["reason"] = f"fewer than {MIN_CONF} conformers or {MIN_RELAXED} relaxed ones"
        return "unresolved", ev
    con = np.array([cls(c["P_on"], dead) for c in confs])
    cof = np.array([cls(c["P_off"], dead) for c in confs])
    rel = np.array([c["relaxed"] for c in confs])

    def frac(a, v, mask=None):
        a = a if mask is None else a[mask]
        return float((a == v).mean()) if len(a) else float("nan")

    ev.update(frac_pos_on=frac(con, 1), frac_pos_off=frac(cof, 1), frac_neg_on=frac(con, -1), frac_neg_off=frac(cof, -1), frac_pos_on_relaxed=frac(con, 1, rel),
              frac_neg_on_relaxed=frac(con, -1, rel), frac_pos_off_relaxed=frac(cof, 1, rel), frac_neg_off_relaxed=frac(cof, -1, rel))

    def modal(key):
        ks = [c[key] for c in confs]
        cnt = {}
        for k in ks:
            if k is not None:
                cnt[k] = cnt.get(k, 0) + 1
        if not cnt:
            return None, 0.0
        k = max(cnt.items(), key=lambda kv: kv[1])
        return k[0], k[1] / n

    mk_on, mf_on = modal("top_on")
    mk_off, mf_off = modal("top_off")
    ev.update(modal_top_on=mk_on, modal_top_on_frac=mf_on, modal_top_off=mk_off, modal_top_off_frac=mf_off)
    terminal = lambda k: k is not None and (k.endswith("Nterm") or k.endswith("Cterm"))
    pos_ok = (ev["frac_pos_on"] >= FRAC and ev["frac_pos_on_relaxed"] >= FRAC and mf_on >= FRAC and not terminal(mk_on)
              and ev["frac_pos_off"] >= FRAC and ev["frac_pos_off_relaxed"] >= FRAC and mf_off >= FRAC and mk_off == mk_on)
    neg_ok = (ev["frac_neg_on"] >= FRAC and ev["frac_neg_on_relaxed"] >= FRAC and ev["frac_neg_off"] >= FRAC and ev["frac_neg_off_relaxed"] >= FRAC)
    if pos_ok:
        return "consistent_positive_site_mechanism", ev
    if neg_ok:
        return "consistent_negative", ev
    # pairs original / relaxed of the same prediction
    by = {}
    for c in confs:
        by.setdefault(c["source"], {})["rel" if c["relaxed"] else "orig"] = c
    pairs = [(v["orig"], v["rel"]) for v in by.values() if "orig" in v and "rel" in v]
    pair_diff = float(np.mean([cls(a["P_on"], dead) != cls(b["P_on"], dead) for a, b in pairs])) if pairs else 0.0
    onoff_diff = float((con != cof).mean())
    has_both = (np.any(con == 1) and np.any(con == -1)) or (np.any(cof == 1) and np.any(cof == -1))
    ev.update(frac_class_differs_on_vs_off=onoff_diff, frac_pairs_class_differs_orig_vs_relaxed=pair_diff, n_pairs=len(pairs), has_pos_and_neg=bool(has_both))
    if has_both or onoff_diff >= 0.25 or pair_diff >= 0.25:
        return "sign_unstable", ev
    ev["reason"] = "no consistent sign / site mechanism and no sign flips (mostly neutral or positive without a consistent site)"
    return "unresolved", ev


# ------------------------------------------------------------------------------------------------------------------------------ His geometry
TIEN_MAX_ASA = {"ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167, "GLN": 225, "GLU": 223, "GLY": 104, "HIS": 224, "ILE": 197, "LEU": 201, "LYS": 236,
                "MET": 224, "PHE": 240, "PRO": 159, "SER": 155, "THR": 172, "TRP": 285, "TYR": 263, "VAL": 174}
CATION_ATOMS = {"LYS": ("NZ",), "ARG": ("NE", "NH1", "NH2")}
ACID_ATOMS = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}


def his_geometry(path, his_num, binder=BINDER, targets=TARGETS):
    """Local geometry of binder residue `his_num` (original numbering) in the structure at `path` (heavy atoms; relaxed structures are read without H)."""
    import gemmi
    from scipy.spatial import cKDTree
    st = gemmi.read_structure(path)
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    m = st[0]
    atoms = []
    for ch in m:
        for r in ch:
            for a in r:
                atoms.append((ch.name, r.seqid.num, r.name, a.name, np.array([a.pos.x, a.pos.y, a.pos.z])))
    X = np.array([a[4] for a in atoms])
    ring = [i for i, a in enumerate(atoms) if a[0] == binder and a[1] == his_num and a[3] in ("ND1", "NE2")]
    side = [i for i, a in enumerate(atoms) if a[0] == binder and a[1] == his_num and a[3] not in ("N", "CA", "C", "O")]
    if len(ring) != 2:
        return None
    tree = cKDTree(X)

    def nearest(pred, centre_idx):
        best = (99.0, "")
        for i in centre_idx:
            for j in tree.query_ball_point(X[i], 12.0):
                a = atoms[j]
                if (a[0], a[1]) == (binder, his_num):
                    continue
                if pred(a):
                    d = float(np.linalg.norm(X[i] - X[j]))
                    if d < best[0]:
                        best = (d, f"{a[0]}:{a[2]}{a[1]}:{a[3]}<-{atoms[i][3]}")
        return best

    is_cat_t = lambda a: a[0] in targets and a[3] in CATION_ATOMS.get(a[2], ())
    is_cat_b = lambda a: a[0] == binder and a[3] in CATION_ATOMS.get(a[2], ())
    is_acid_t = lambda a: a[0] in targets and a[3] in ACID_ATOMS.get(a[2], ())
    is_acid_b = lambda a: a[0] == binder and a[3] in ACID_ATOMS.get(a[2], ())
    out = {}
    out["nearest_target_cation_A"], out["nearest_target_cation"] = nearest(is_cat_t, ring)
    out["nearest_binder_cation_A"], out["nearest_binder_cation"] = nearest(is_cat_b, ring)
    out["nearest_target_carboxylate_A"], out["nearest_target_carboxylate"] = nearest(is_acid_t, ring)
    out["nearest_binder_carboxylate_A"], out["nearest_binder_carboxylate"] = nearest(is_acid_b, ring)
    n_acid_6 = set()
    for i in ring:
        for j in tree.query_ball_point(X[i], 6.0):
            a = atoms[j]
            if (a[0], a[1]) != (binder, his_num) and (is_acid_t(a) or is_acid_b(a)):
                n_acid_6.add((a[0], a[1]))
    out["n_carboxylate_residues_within_6A_of_ring_N"] = len(n_acid_6)
    n_cat_6 = set()
    for i in ring:
        for j in tree.query_ball_point(X[i], 6.0):
            a = atoms[j]
            if (a[0], a[1]) != (binder, his_num) and (is_cat_t(a) or is_cat_b(a)):
                n_cat_6.add((a[0], a[1]))
    out["n_cation_residues_within_6A_of_ring_N"] = len(n_cat_6)
    tt = cKDTree(np.array([a[4] for a in atoms if a[0] in targets]))
    out["sidechain_min_dist_to_target_A"] = float(tt.query(X[side])[0].min())
    # burial: relative SASA of the whole residue in the complex and in the binder alone (Shrake-Rupley, probe 1.4 A, ProtOr radii, biotite)
    try:
        import biotite.structure as bs
        import biotite.structure.io.pdb as bpdb
        import tempfile
        tmp = tempfile.mkdtemp(prefix="sasa_", dir=os.environ.get("TMPDIR"))
        s2 = gemmi.read_structure(path)
        s2.remove_hydrogens()
        s2.remove_alternative_conformations()
        s2.setup_entities()
        p_c = os.path.join(tmp, "c.pdb")
        s2.write_pdb(p_c)
        arr = bpdb.PDBFile.read(p_c).get_structure(model=1)
        arr = arr[bs.filter_amino_acids(arr)]
        sasa = bs.sasa(arr, vdw_radii="ProtOr", point_number=400)
        sel = (arr.chain_id == binder) & (arr.res_id == his_num)
        res_c = float(np.nansum(sasa[sel]))
        arr_b = arr[arr.chain_id == binder]
        sasa_b = bs.sasa(arr_b, vdw_radii="ProtOr", point_number=400)
        sel_b = arr_b.res_id == his_num
        res_b = float(np.nansum(sasa_b[sel_b]))
        out["rSASA_residue_in_complex"] = round(res_c / TIEN_MAX_ASA["HIS"], 3)
        out["rSASA_residue_binder_alone"] = round(res_b / TIEN_MAX_ASA["HIS"], 3)
        shutil.rmtree(tmp, ignore_errors=True)
    except Exception as e:                                                # SASA is a convenience; never abort the geometry table
        out["rSASA_residue_in_complex"] = out["rSASA_residue_binder_alone"] = float("nan")
        out["sasa_error"] = repr(e)[:120]
    for k in list(out):
        if isinstance(out[k], float):
            out[k] = round(out[k], 3)
    return out


# ------------------------------------------------------------------------------------------------------------------------------ driver
def read_list(path):
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    df["relaxed"] = df["relaxed"].map(lambda x: x == "True")
    return df.to_dict("records")


def cmd_collect(a):
    rows = collect()
    df = pd.DataFrame(rows)
    df.to_csv(a.out, sep="\t", index=False)
    print(f"{len(df)} conformers of {df.design_id.nunique()} designs -> {a.out}")
    print(df.groupby(["relaxed"]).size().to_string())
    print(df.groupby("design_id").size().describe().to_string())


def cmd_run(a):
    rows = read_list(a.list)
    if a.chunk:
        # split by design so that all conformers of one design are processed by one task
        designs = sorted({r["design_id"] for r in rows})
        mine = set(designs[a.task_id * a.chunk:(a.task_id + 1) * a.chunk])
        rows = [r for r in rows if r["design_id"] in mine]
    run_conformers(rows, tuple(a.variants.split(",")), a.nproc)


def cmd_summarize(a):
    rows = read_list(a.list)
    qual = pd.read_csv(f"{PROJ}/tables/structure_quality.tsv", sep="\t") if os.path.exists(f"{PROJ}/tables/structure_quality.tsv") else None
    conf_rows, site_rows = [], []
    for r in rows:
        sha = sq.sha256(r["path"])
        don, doff, dleg = load_cache(sha, "on"), load_cache(sha, "off"), load_cache(sha, "legacy")
        if don is None or doff is None:
            continue
        ton, toff = p_table(don), p_table(doff)
        son, soff = summarize_rows(ton), summarize_rows(toff)
        rec = dict(design_id=r["design_id"], conformer=r["conf_id"], source=r["source"], relaxed=r["relaxed"], tool=r["tool"], structure=os.path.relpath(r["path"], PROJ),
                   structure_sha256=sha, pose_status=r["pose_status"], P_on=round(son["P"], 3), P_off=round(soff["P"], 3), n_in_shell_on=son["n_in_shell"],
                   top_pos_site_on=son["top_pos_key"], top_pos_ddg_on=round(son["top_pos_ddg"], 3), top_neg_site_on=son["top_neg_key"], top_neg_ddg_on=round(son["top_neg_ddg"], 3),
                   top_pos_site_off=soff["top_pos_key"], top_pos_ddg_off=round(soff["top_pos_ddg"], 3), top_neg_site_off=soff["top_neg_key"], top_neg_ddg_off=round(soff["top_neg_ddg"], 3),
                   class_on=cls(son["P"]), class_off=cls(soff["P"]))
        if dleg is not None:
            sl = summarize_rows(p_table(dleg))
            rec["P_legacy"] = round(sl["P"], 3)
        if qual is not None:
            q = qual[qual.structure == rec["structure"]]
            if len(q):
                rec.update(quality_severity=q.iloc[0].get("severity"), n_clash_pairs=q.iloc[0].n_clash_pairs, min_cross_dist_A=q.iloc[0].min_cross_chain_heavy_dist_A)
        conf_rows.append(rec)
        for variant, tab in (("on", ton), ("off", toff)):
            for s in tab:
                flag = required_flag(s)
                if flag or (s["in_shell"] and abs(s["ddg_site"]) >= 0.05):
                    site_rows.append(dict(design_id=r["design_id"], conformer=r["conf_id"], termini=variant, required=flag, **{k: s[k] for k in (
                        "label", "side", "chain", "resnum", "resname", "group", "key", "pka_free", "pka_bound", "delta_pka", "min_dist_A", "in_shell", "ddg_site", "ddg_in_P")}))
    cdf = pd.DataFrame(conf_rows)
    sdf = pd.DataFrame(site_rows)
    for c in ("pka_free", "pka_bound", "delta_pka", "min_dist_A", "ddg_site", "ddg_in_P"):
        if c in sdf:
            sdf[c] = sdf[c].astype(float).round(3)
    cdf.to_csv(f"{PROJ}/tables/ph_multiconf_v2x.tsv", sep="\t", index=False)
    sdf.to_csv(f"{PROJ}/tables/ph_multiconf_sites_v2x.tsv", sep="\t", index=False)
    # per-design verdict
    summ, mech, pairs = [], [], []
    for d, g in cdf.groupby("design_id"):
        confs = [dict(relaxed=bool(x.relaxed), source=x.source, P_on=x.P_on, P_off=x.P_off, top_on=x.top_pos_site_on if isinstance(x.top_pos_site_on, str) else None,
                      top_off=x.top_pos_site_off if isinstance(x.top_pos_site_off, str) else None) for x in g.itertuples()]
        state, ev = verdict(confs)
        rel = g[g.relaxed]
        # descriptive (not part of the frozen rule): how far the classes are from the +-0.30 dead band and how large the termini / repair effects are
        pr = []
        for src, gg in g.groupby("source"):
            o, rl = gg[~gg.relaxed], gg[gg.relaxed]
            if len(o) and len(rl):
                pr.append(abs(float(rl.iloc[0].P_on) - float(o.iloc[0].P_on)))
        desc = dict(n_pos_on=int((g.class_on == 1).sum()), n_neg_on=int((g.class_on == -1).sum()), n_neutral_on=int((g.class_on == 0).sum()),
                    max_abs_P_on_minus_off=round(float((g.P_on - g.P_off).abs().max()), 3), max_abs_P_orig_minus_relaxed=round(max(pr), 3) if pr else float("nan"),
                    P_on_relaxed_min=round(float(rel.P_on.min()), 3) if len(rel) else float("nan"), P_on_relaxed_max=round(float(rel.P_on.max()), 3) if len(rel) else float("nan"))
        summ.append(dict(design_id=d, state=state, n_conformers=len(g), n_relaxed=int(g.relaxed.sum()), P_on_median=round(float(g.P_on.median()), 3), P_on_min=g.P_on.min(), P_on_max=g.P_on.max(),
                         P_off_median=round(float(g.P_off.median()), 3), P_on_relaxed_median=round(float(rel.P_on.median()), 3) if len(rel) else float("nan"),
                         **desc, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev.items() if k not in ("n", "n_relaxed")}))
        text = (f"n={ev['n']} ({ev['n'] - ev['n_relaxed']} predicted + {ev['n_relaxed']} relaxed); P_on median {g.P_on.median():+.2f} [{g.P_on.min():+.2f}, {g.P_on.max():+.2f}], "
                f"relaxed only [{desc['P_on_relaxed_min']:+.2f}, {desc['P_on_relaxed_max']:+.2f}], P_off median {g.P_off.median():+.2f}; classes on: {desc['n_pos_on']} pos / {desc['n_neutral_on']} neutral / {desc['n_neg_on']} neg; "
                f"max |P_on-P_off| {desc['max_abs_P_on_minus_off']:.2f}, max |P_orig-P_relaxed| {desc['max_abs_P_orig_minus_relaxed']:.2f}; "
                f"modal top positive site on {ev.get('modal_top_on')} ({ev.get('modal_top_on_frac', 0):.2f}), off {ev.get('modal_top_off')} ({ev.get('modal_top_off_frac', 0):.2f}); "
                f"{ev.get('reason', '')} rule {RULE_VERSION}; PROPKA proxy only, uncalibrated, rigid, no experiment").replace("  ", " ")
        mech.append(dict(design_id=d, state=state, evidence=text))
        for src, gg in g.groupby("source"):
            o, rl = gg[~gg.relaxed], gg[gg.relaxed]
            if len(o) and len(rl):
                pairs.append(dict(design_id=d, source=src, P_on_original=o.iloc[0].P_on, P_on_relaxed=rl.iloc[0].P_on, delta=round(rl.iloc[0].P_on - o.iloc[0].P_on, 3),
                                  P_off_original=o.iloc[0].P_off, P_off_relaxed=rl.iloc[0].P_off, class_original=o.iloc[0].class_on, class_relaxed=rl.iloc[0].class_on,
                                  sign_changed=bool(cls(o.iloc[0].P_on) != cls(rl.iloc[0].P_on)), top_original=o.iloc[0].top_pos_site_on, top_relaxed=rl.iloc[0].top_pos_site_on,
                                  severity_original=o.iloc[0].get("quality_severity"), severity_relaxed=rl.iloc[0].get("quality_severity")))
    pd.DataFrame(summ).to_csv(f"{PROJ}/tables/ph_multiconf_summary_v2x.tsv", sep="\t", index=False)
    # descriptive only (NOT the frozen rule): how the state labels depend on the +-0.30 dead band
    scan = []
    for d, g in cdf.groupby("design_id"):
        confs = [dict(relaxed=bool(x.relaxed), source=x.source, P_on=x.P_on, P_off=x.P_off, top_on=x.top_pos_site_on if isinstance(x.top_pos_site_on, str) else None,
                      top_off=x.top_pos_site_off if isinstance(x.top_pos_site_off, str) else None) for x in g.itertuples()]
        af2c = [c for c, x in zip(confs, g.itertuples()) if x.tool == "af2"]
        scan.append(dict(design_id=d, **{f"state_dead_{dd}": verdict(confs, dd)[0] for dd in (0.1, 0.2, 0.3, 0.5, 1.0)}, state_af2_conformers_only=verdict(af2c)[0] if af2c else "",
                         n_af2_only=len(af2c)))
    pd.DataFrame(scan).to_csv(f"{PROJ}/tables/ph_multiconf_deadband_scan_v2x.tsv", sep="\t", index=False)
    pd.DataFrame(mech).to_csv(f"{PROJ}/tables/ph_mechanism_v2x.tsv", sep="\t", index=False)
    pd.DataFrame(pairs).to_csv(f"{PROJ}/tables/ph_multiconf_original_vs_relaxed_v2x.tsv", sep="\t", index=False)
    # His geometry table: every conformer whose top positive site is a binder His
    geo = []
    for x in cdf.itertuples():
        for variant, key in (("on", x.top_pos_site_on),):
            if isinstance(key, str) and key.startswith("binder:H"):
                num = int(key.split("H")[1])
                gm = his_geometry(os.path.join(PROJ, x.structure), num)
                if gm:
                    geo.append(dict(design_id=x.design_id, conformer=x.conformer, his=key, ddg_site=x.top_pos_ddg_on, **gm))
    pd.DataFrame(geo).to_csv(f"{PROJ}/tables/ph_multiconf_his_geometry_v2x.tsv", sep="\t", index=False)
    print(f"{len(cdf)} conformers, {cdf.design_id.nunique()} designs; states: {pd.DataFrame(mech).state.value_counts().to_dict()}; His-geometry rows: {len(geo)}")


def cmd_repro(a):
    """Re-run PROPKA (legacy protocol = the protocol of the earlier P scores) on the ORIGINAL pH-input structures of the designs used as examples in the independent review and
    compare site by site with (a) the review table reports/independent_review_20261008/ph_switch_site_checks.tsv and (b) the stored work/ph/score_af2s1/<id>/summary.json."""
    ids = a.designs.split(",")
    rv = pd.read_csv(f"{PROJ}/reports/independent_review_20261008/ph_switch_site_checks.tsv", sep="\t")
    ph = {r["design_id"]: r for r in si.ph_inputs()}
    out = []
    for d in ids:
        path = ph[d]["path"]
        wd = os.path.join(WORK, "repro", d)
        res = propka_conformer(path, wd, (), 2, legacy=True)
        shutil.rmtree(wd, ignore_errors=True)
        dd = dict(pk={k: {(kk.split("|")[0], int(kk.split("|")[1]), kk.split("|")[2]): vv for kk, vv in res["pk"]["legacy"][k].items()} for k in res["pk"]["legacy"]},
                  shell={(k.split("|")[0], int(k.split("|")[1])): x for k, x in res["shell"].items()}, resmap={(k.split("|")[0], int(k.split("|")[1])): x for k, x in res["resmap"].items()})
        rows = p_table(dd)
        st = json.load(open(f"{PROJ}/work/ph/score_af2s1/{d}/summary.json"))
        stored = {(g["side"], g["chain"], g["resnum"], g["group"]): g for g in st["method_P_propka_linkage"]["groups"]}
        summ = summarize_rows(rows)
        for r in rows:
            k = (r["side"], r["chain"], r["resnum"], r["group"])
            review = rv[(rv.design_id == d) & (rv.side == r["side"]) & (rv.chain == r["chain"]) & (rv.resnum == r["resnum"]) & (rv.group == r["group"])]
            if len(review) == 0 and not (r["in_shell"] and ((r["side"] == "target" and r["resnum"] in (143, 146)) or (r["side"] == "binder" and r["group"] == "HIS"))):
                continue
            row = dict(design_id=d, structure=os.path.relpath(path, PROJ), site=r["label"], side=r["side"], group=r["group"], in_shell=r["in_shell"], min_dist_A=r["min_dist_A"],
                       pka_free_mine=r["pka_free"], pka_bound_mine=r["pka_bound"], ddg_mine=round(r["ddg_site"], 3))
            if k in stored:
                row.update(pka_free_stored=stored[k]["pka_free"], pka_bound_stored=stored[k]["pka_complex"], ddg_stored=stored[k]["ddg"])
            if len(review):
                rr = review.iloc[0]
                row.update(pka_free_review=rr.pka_free, pka_bound_review=rr.pka_complex, ddg_review=rr.ddg)
            out.append(row)
        out.append(dict(design_id=d, structure=os.path.relpath(path, PROJ), site="P_total", ddg_mine=round(summ["P"], 3), ddg_stored=st["method_P_propka_linkage"]["ddg_low_vs_ref_kcal"]))
    df = pd.DataFrame(out)
    for c in ("pka_free", "pka_bound", "ddg"):
        if f"{c}_review" in df and f"{c}_mine" in df:
            df[f"{c}_diff_vs_review"] = (df[f"{c}_mine"].astype(float) - df[f"{c}_review"].astype(float)).round(3)
    df.to_csv(a.out, sep="\t", index=False)
    print(df.to_string())
    num = [c for c in df.columns if c.endswith("_diff_vs_review")]
    print("max |difference| vs review:", {c: float(df[c].abs().max()) for c in num})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", default=f"{PROJ}/work/quality/multiconf_conformers.tsv")
    r = sub.add_parser("run")
    r.add_argument("--list", default=f"{PROJ}/work/quality/multiconf_conformers.tsv")
    r.add_argument("--task-id", type=int, default=0)
    r.add_argument("--chunk", type=int, default=0, help="designs per task (0 = all)")
    r.add_argument("--nproc", type=int, default=4)
    r.add_argument("--variants", default="on,off")
    s = sub.add_parser("summarize")
    s.add_argument("--list", default=f"{PROJ}/work/quality/multiconf_conformers.tsv")
    rp = sub.add_parser("repro")
    rp.add_argument("--designs", default="tnf_ec794794fed2,tnf_06dac7339ec3,tnf_e3cdaa27275d")
    rp.add_argument("--out", default=f"{PROJ}/tables/ph_multiconf_review_repro_v2x.tsv")
    a = ap.parse_args()
    {"collect": cmd_collect, "run": cmd_run, "summarize": cmd_summarize, "repro": cmd_repro}[a.cmd](a)


if __name__ == "__main__":
    main()

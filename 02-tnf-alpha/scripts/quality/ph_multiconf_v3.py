#!/usr/bin/env python
"""ph_multiconf_v3.py - independence-aware, quality-gated pH-linkage evidence (PROPKA only; NO Poisson-Boltzmann here).

Analysis round redesign_20261010.  Pre-registered rules: reports/selection_rules_v4.md sections 2, 3, 5.  This is a NEW file; ph_multiconf.py and
ph_multiconf_v2x.py and all tables/ph_*_v2x.tsv / tables/ph_mechanism.tsv are left untouched.

WHAT CHANGED RELATIVE TO ph_multiconf_v2x.py
  1. INDEPENDENT CONFORMER CLUSTERS (ICC) replace "one row per file".  A cluster is the unit of evidence (selection_rules_v4.md section 2):
     (a) same predictor + same model, only the seed differs AND the seed is inert under that protocol (AF2-multimer: dropout off) -> ONE cluster;
     (b) binder CA RMSD < 0.15 A and binder all-heavy RMSD < 0.30 A after superposition on the target trimer CA -> same cluster (across predictors too);
     original structure and its restrained-relaxed version are the SAME cluster (paired sensitivity check, no extra cluster).
     Boltz-2 seeds are separate clusters unless (b) merges them.  A different file sha256 is NOT evidence of independence (this is exactly the v2x bug).
  2. No 8-conformer cap.  Every primary and every paired structure is scored; one representative of every non-main (sensitivity) cluster is scored too.
     Nothing is dropped silently: every discovered structure gets a row with role + reason.
  3. Quality gate Q_main (R1a's scripts/quality/coordinate_quality.py) decides which structure of a cluster carries the main analysis; "pose kept after
     restrained relaxation" and "physical quality OK" are reported separately.  Unrepaired Boltz-2 complexes (systematic target-chain breaks) fail Q_main
     and therefore enter the sensitivity block only; repaired ones carry prep=boltz_target_rebuilt.
  4. Cache key = structure sha256 + variant + PROTOCOL HASH (PROPKA version, propka3_variant content, 6 A shell, apbs_linkage source of
     linkage_term/shell_flags/TITRATABLE_P/CONTACT_SHELL, code version of this file).  Every cache entry carries the full run identity.
  5. ph_mechanism_rule_v2 (three computational-evidence classes + insufficient_evidence + leaning), implemented exactly as selection_rules_v4.md section 3.
  6. Site table is the COMPLETE decomposition of P (every in-shell titratable group, including |ddg| < 0.05) plus every interface His and every target
     carboxylate even when out of shell; every row group carries P_sum_check = |sum(site terms in shell) - P| < 1e-6.
  7. All tables are written atomically (temp + os.replace) and carry a build_id; --merge replaces only the rows of the designs in the list.

P IS UNCHANGED and IMPORTED, never re-implemented: apbs_linkage.prepare_structure / run_propka / shell_flags / linkage_term / TITRATABLE_P / CONTACT_SHELL.
P = sum over titratable groups within 6 A of the partner of -RT ln10 [ log10((1+10^(pKa_c-6.0))/(1+10^(pKa_f-6.0))) - log10((1+10^(pKa_c-7.4))/(1+10^(pKa_f-7.4))) ].
P > 0 = binding weaker at pH 6.0 in this rigid, UNCALIBRATED proxy.  It is not a Delta-Delta-G, not a Kd ratio and not an experimental result.

usage
  ph_multiconf_v3.py collect      --ids FILE --out LIST.tsv [--legacy-rule] [--relax-out F --relax-capacity N] [--priority-ids F] [--name NAME]
  ph_multiconf_v3.py run          --list LIST.tsv [--task-id N --chunk K | --stride M] [--nproc 4] [--variants on,off] [--reuse-v2x]
  ph_multiconf_v3.py cache-verify --list LIST.tsv [--n 5]     recompute n cached structures and compare with the v2x cache (migration prerequisite)
  ph_multiconf_v3.py summarize    --list LIST.tsv --name NAME [--merge] [--legacy-list LEGACY_LIST.tsv]
  ph_multiconf_v3.py legacy-check --list LEGACY_LIST.tsv      rule v1 on the legacy collection vs the stored labels, and without the AF2 seed reruns
  ph_multiconf_v3.py rebuild-plan --ids FILE --out IDS.txt    which designs still need R1a's boltz_target_rebuilt (idempotency filter for run_ph_v3.sh)
  ph_multiconf_v3.py selftest                                 module-level checks that need no cluster data

The whole chain (rebuild -> collect -> relax -> collect -> PROPKA -> summarize --merge) is driven by scripts/quality/run_ph_v3.sh, which returns
immediately, prints the job ids, and is safe to call again later: every step skips work whose result already exists for the same run identity.
"""
import argparse
import glob
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import sys
import tempfile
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
import apbs_linkage as al                                        # noqa: E402  (IMPORTED: prepare_structure, run_propka, shell_flags, linkage_term, TITRATABLE_P, CONTACT_SHELL)

PROJ = si.PROJ
V3 = f"{PROJ}/work/quality/v3"
CACHE = f"{V3}/propka_cache"
CACHE_V2X = f"{PROJ}/work/quality/propka_cache"
WORK = f"{V3}/tmp"
PROPKA_VARIANT = f"{HERE}/propka3_variant"

# ---------------------------------------------------------------------------------------------------------------- pre-registered constants (selection_rules_v4.md)
PH_REF, PH_LOW = 7.4, 6.0
DEAD = 0.30                      # kcal/mol dead band: P >= +0.30 positive, P <= -0.30 negative
FRAC = 0.75                      # ">= 75 %" rules
FAM_FRAC = 0.50                  # "each predictor family individually >= 50 %"
MIN_MAIN = 4                     # n_main >= 4
MIN_FAMILIES = 2                 # >= 2 predictor families ...
MIN_CLUSTERS_PER_FAMILY = 2      # ... each with >= 2 main clusters
RMSD_CA_SAME = 0.15              # A, independence criterion (b)
RMSD_HEAVY_SAME = 0.30           # A, independence criterion (b)
POSE_MAX_RMSD = 2.0              # A, pose consistency vs the design's medoid (same threshold as G4)
RULE_VERSION = "ph_mechanism_rule_v2"
CODE_VERSION = "ph_multiconf_v3/2026-10-10"

BINDER, TARGETS = "Z", ("A", "B", "C")
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M",
       "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
TARGET_CARBOXYLATES = {146: "GLU", 143: "ASP", 127: "GLU", 23: "GLU"}
HIS_SHELL_A = 6.0                # an "interface His" is a His with a heavy atom within this distance of the partner

# PERMANENT POLICY (coordinator decision 2026-10-10 ~03:25Z, after the measurement in work/quality/v3/aux/filter_slow_boltz.py):
# PROPKA is never run on an UNREPAIRED Boltz-2 complex that is not already cached.  Its ~20 target-chain breaks are read by PROPKA as real chain
# ends, so it gains dozens of spurious N+/C- groups and the pKa iteration becomes infeasible (6 of 8 array tasks made no progress in 35 min,
# while the two AF2-only tasks did 75 and 67 structures in 3.3 min).  Such a structure is only ever the representative of a cluster that is
# already NON-MAIN, so the main analysis is untouched; the affected clusters are marked sensitivity_not_computed with this reason and rule v2
# then treats the sensitivity block as NOT EVALUABLE (no sensitivity evidence - it must not count as agreement with the main block).
SENS_SKIP_REASON = "unrepaired_boltz_propka_infeasible"


def is_unrepaired_boltz(tool, prep):
    return str(tool) == "boltz2" and str(prep) in ("original", "relaxed")


def already_cached(path, variants=("on", "off")):
    if not path or not os.path.exists(path):
        return False
    sha = sha256_file(path)
    return all(os.path.exists(cache_path(sha, v)) for v in variants)

# legacy (v1 / v2x) collection, only for the regression test
LEGACY_PRED_ORDER = ["af2_m1", "af2_m2", "boltz_seed1", "af2_s1_m1", "boltz_seed2", "af2_s1_m2", "boltz_seed3", "af2_s2_m1", "af2_s2_m2", "boltz_seed4"]
LEGACY_MAX_CONF, LEGACY_MIN_CONF, LEGACY_MIN_RELAXED = 8, 4, 2
LEGACY_MAX_BREAKS_TOTAL = 40


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------- protocol hash / run identity
def _propka_version():
    try:
        import importlib.metadata as md
        return md.version("propka")
    except Exception:
        try:
            import propka
            return getattr(propka, "__version__", "unknown")
        except Exception:
            return "unknown"


_PH = {}


def protocol_blob():
    """The exact text whose sha256 is the scoring protocol hash.  Any change here invalidates every cached score."""
    if "blob" in _PH:
        return _PH["blob"]
    parts = [
        f"code_version={CODE_VERSION}",
        f"rule_version={RULE_VERSION}",
        f"propka_version={_propka_version()}",
        f"propka3_variant_sha256={sha256_file(PROPKA_VARIANT)}",
        f"contact_shell={al.CONTACT_SHELL}",
        f"shell_A_local={HIS_SHELL_A}",
        f"ph_ref={PH_REF} ph_low={PH_LOW} dead={DEAD}",
        f"titratable_P={sorted(al.TITRATABLE_P)}",
        f"RT={al.RT!r} LN10={al.LN10!r}",
        "linkage_term_src=" + sha256_text(inspect.getsource(al.linkage_term)),
        "shell_flags_src=" + sha256_text(inspect.getsource(al.shell_flags)),
        "prepare_structure_src=" + sha256_text(inspect.getsource(al.prepare_structure)),
        "run_propka_src=" + sha256_text(inspect.getsource(al.run_propka)),
        "add_oxt_src=" + sha256_text(inspect.getsource(add_oxt)),
        "propka_structure_src=" + sha256_text(inspect.getsource(propka_structure)),
    ]
    _PH["blob"] = "\n".join(parts)
    return _PH["blob"]


def protocol_hash():
    if "hash" not in _PH:
        _PH["hash"] = sha256_text(protocol_blob())
    return _PH["hash"]


def protocol_hash_short():
    return protocol_hash()[:12]


_REG = {}


def design_seq_sha(design_id):
    """seq_sha256 of a design from tables/designs_registry.tsv (run identity; '' if the design is not registered yet)."""
    if "r" not in _REG:
        p = f"{PROJ}/tables/designs_registry.tsv"
        try:
            d = pd.read_csv(p, sep="\t", usecols=["design_id", "seq_sha256"], dtype=str)
            _REG["r"] = dict(zip(d.design_id, d.seq_sha256))
        except Exception:
            _REG["r"] = {}
    return _REG["r"].get(design_id, "")


_RELAX_CODE = {}


def relax_code_sha():
    if "s" not in _RELAX_CODE:
        p = f"{HERE}/relax_restrained.py"
        _RELAX_CODE["s"] = sha256_file(p)[:12] if os.path.exists(p) else ""
    return _RELAX_CODE["s"]


# ---------------------------------------------------------------------------------------------------------------- R1a interface (with local fallbacks)
_IMPL = {}


def cq_module():
    """R1a's scripts/quality/coordinate_quality.py when it exists; otherwise the local fallback (flagged in every table row)."""
    if "cq" in _IMPL:
        return _IMPL["cq"]
    try:
        import coordinate_quality as cq               # noqa
        if hasattr(cq, "assess_structure"):
            _IMPL["cq"] = ("r1a", cq)
            return _IMPL["cq"]
    except Exception:
        pass
    _IMPL["cq"] = ("fallback", None)
    return _IMPL["cq"]


def ci_module():
    if "ci" in _IMPL:
        return _IMPL["ci"]
    try:
        import conformer_independence as ci           # noqa
        if hasattr(ci, "cluster_design"):
            _IMPL["ci"] = ("r1a", ci)
            return _IMPL["ci"]
    except Exception:
        pass
    _IMPL["ci"] = ("fallback", None)
    return _IMPL["ci"]


Q_COLS = ["structure_sha256", "n_breaks_binder", "n_breaks_target", "n_breaks_interface", "n_missing_heavy", "n_clash_pairs_elementaware",
          "min_cross_chain_heavy_dist_A", "Q_main", "q_fail_reasons"]


def _fallback_breaks(A, xyz_binder_tree):
    """(breaks in binder, breaks in target chains, breaks at the interface) - same definition as v1/v2x (C-N > 1.8 A; interface = heavy atom within 6 A of binder)."""
    br = [x for x in sq.peptide_bonds(A) if x[3] > sq.CN_BREAK]
    chain, resnum, xyz = A["chain"], A["resnum"], A["xyz"]
    n_b = sum(1 for x in br if x[0] == BINDER)
    n_t = sum(1 for x in br if x[0] != BINDER)
    n_if = 0
    for c, a, b, d, g in br:
        if c == BINDER:
            continue
        for rn in (a, b):
            idx = np.where((chain == c) & (resnum == rn))[0]
            if len(idx) and xyz_binder_tree.query(xyz[idx])[0].min() <= HIS_SHELL_A:
                n_if += 1
                break
    return n_b, n_t, n_if


def assess_structure_fallback(path, binder=BINDER, targets=TARGETS, source="", **kw):
    """Local stand-in for R1a's coordinate_quality.assess_structure: the I1 columns computed with the project's own structure_quality criteria
    (element-aware clashes, C-N > 1.8 A breaks, missing heavy atoms).  No new thresholds."""
    from scipy.spatial import cKDTree
    rec = sq.analyze_structure(path, binder=binder, targets=tuple(targets))
    out = {c: None for c in Q_COLS}
    out["structure_sha256"] = rec.get("structure_sha256", "")
    if rec.get("flags") == "NO_BINDER_OR_TARGET_CHAIN":
        out.update(Q_main=False, q_fail_reasons="no_binder_or_target_chain", n_breaks_binder=0, n_breaks_target=0, n_breaks_interface=0,
                   n_missing_heavy=0, n_clash_pairs_elementaware=0, min_cross_chain_heavy_dist_A=float("nan"))
        return out
    A = sq.load_atoms(path)
    tb = cKDTree(A["xyz"][A["chain"] == binder])
    nb, nt, ni = _fallback_breaks(A, tb)
    out.update(n_breaks_binder=int(nb), n_breaks_target=int(nt), n_breaks_interface=int(ni),
               n_missing_heavy=int(rec.get("n_missing_heavy_atoms", 0)) + int(rec.get("n_placeholder_atoms", 0)),
               n_clash_pairs_elementaware=int(rec.get("n_clash_pairs", 0)),
               min_cross_chain_heavy_dist_A=float(rec.get("min_cross_chain_heavy_dist_A", float("nan"))))
    reasons = []
    if nb + nt > 0:
        reasons.append(f"chain_breaks={nb + nt}")
    if out["n_missing_heavy"] > 0:
        reasons.append(f"missing_heavy={out['n_missing_heavy']}")
    if out["n_clash_pairs_elementaware"] > 0:
        reasons.append(f"clash_pairs={out['n_clash_pairs_elementaware']}")
    out["Q_main"] = (len(reasons) == 0)
    out["q_fail_reasons"] = ";".join(reasons)
    return out


_QCACHE = {}


def assess(path, source="", prep="original", species="human", design_id="", quality_map=None):
    """I1 columns for one structure file.  Published R1a rows (tables/coordinate_quality_v3.tsv) are re-used as they are; otherwise
    coordinate_quality.assess_structure is called (results cached per path for the lifetime of the process)."""
    if quality_map:
        r = quality_map.get(path) or quality_map.get(os.path.relpath(path, PROJ) if path else "")
        if r and r.get("structure_sha256") and path and os.path.exists(path) and r["structure_sha256"] != sha256_file(path):
            r = None                                              # the published row describes different bytes at the same path -> recompute
        if r:
            out = {c: r.get(c) for c in Q_COLS}
            out["Q_main"] = str(out.get("Q_main")).strip().lower() in ("true", "1", "yes")
            for c in ("n_breaks_binder", "n_breaks_target", "n_breaks_interface", "n_missing_heavy", "n_clash_pairs_elementaware"):
                try:
                    out[c] = int(float(out[c]))
                except (TypeError, ValueError):
                    pass
            try:
                out["min_cross_chain_heavy_dist_A"] = float(out["min_cross_chain_heavy_dist_A"])
            except (TypeError, ValueError):
                pass
            if not out.get("structure_sha256"):
                out["structure_sha256"] = sha256_file(path)
            out["cq_impl"] = "r1a_table"
            return out
    if path in _QCACHE:
        return _QCACHE[path]
    out = _assess_compute(path, source=source, prep=prep, species=species, design_id=design_id)
    _QCACHE[path] = out
    return out


def _assess_compute(path, source="", prep="original", species="human", design_id=""):
    impl, mod = cq_module()
    if impl == "r1a":
        try:
            r = mod.assess_structure(path, binder=BINDER, targets=TARGETS, source=source, prep=prep, species=species, design_id=design_id)
            out = {c: r.get(c) for c in Q_COLS}
            if out.get("structure_sha256") in (None, ""):
                out["structure_sha256"] = sha256_file(path)
            out["Q_main"] = bool(out["Q_main"])
            out["cq_impl"] = "r1a"
            return out
        except TypeError:
            r = mod.assess_structure(path, binder=BINDER, targets=TARGETS, source=source)
            out = {c: r.get(c) for c in Q_COLS}
            out["Q_main"] = bool(out["Q_main"])
            out["cq_impl"] = "r1a"
            return out
        except Exception as e:
            out = assess_structure_fallback(path, source=source)
            out["cq_impl"] = f"fallback_after_r1a_error:{type(e).__name__}"
            return out
    out = assess_structure_fallback(path, source=source)
    out["cq_impl"] = "fallback"
    return out


# ---------------------------------------------------------------------------------------------------------------- geometry helpers (independence, pose)
def _ca_heavy(path):
    """{(chain,resnum): CA xyz}, {(chain,resnum,atomname): xyz} for heavy atoms."""
    A = sq.load_atoms(path)
    ca, hv = {}, {}
    names = A["name"] if "name" in A else A.get("atom")
    for i in range(len(A["chain"])):
        c, rn, an = A["chain"][i], int(A["resnum"][i]), str(names[i]).strip()
        if A["elem"][i] == "H":
            continue
        hv[(c, rn, an)] = A["xyz"][i]
        if an == "CA":
            ca[(c, rn)] = A["xyz"][i]
    return ca, hv


def _kabsch(P, Q):
    """rotation+translation that superposes P onto Q (both (n,3)); returns function applying it."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return lambda X: (R @ (X - pc).T).T + qc


def binder_rmsd_pair(path_a, path_b, targets=TARGETS, binder=BINDER):
    """(binder CA RMSD, binder all-heavy RMSD, n_ca, n_heavy) after superposing the TARGET trimer CA of a onto b.  (nan, nan, 0, 0) if not comparable."""
    try:
        ca_a, hv_a = _ca_heavy(path_a)
        ca_b, hv_b = _ca_heavy(path_b)
    except Exception:
        return float("nan"), float("nan"), 0, 0
    tk = sorted(k for k in ca_a if k[0] in targets and k in ca_b)
    bk = sorted(k for k in ca_a if k[0] == binder and k in ca_b)
    if len(tk) < 10 or len(bk) < 5:
        return float("nan"), float("nan"), 0, 0
    T = _kabsch(np.array([ca_a[k] for k in tk]), np.array([ca_b[k] for k in tk]))
    A1 = T(np.array([ca_a[k] for k in bk]))
    B1 = np.array([ca_b[k] for k in bk])
    r_ca = float(np.sqrt(((A1 - B1) ** 2).sum(axis=1).mean()))
    hk = sorted(k for k in hv_a if k[0] == binder and k in hv_b)
    if len(hk) >= 10:
        A2 = T(np.array([hv_a[k] for k in hk]))
        B2 = np.array([hv_b[k] for k in hk])
        r_hv = float(np.sqrt(((A2 - B2) ** 2).sum(axis=1).mean()))
    else:
        r_hv = float("nan")
    return r_ca, r_hv, len(bk), len(hk)


def cluster_design_fallback(design_id, preds, **kw):
    """Local stand-in for R1a's conformer_independence.cluster_design.

    preds: list of dicts with source, path, tool, model, seed, mode (ORIGINAL prediction files, one per prediction).
    Returns a list of clusters: dict(cluster_id, members=[source...], families=set, reason, merges=[...]).
    Rule (selection_rules_v4.md section 2): (a) AF2-multimer seeds are inert (dropout off) -> all seeds of the same model are one group; Boltz-2 seeds are
    separate groups; (b) groups whose members have binder CA RMSD < 0.15 A AND binder all-heavy RMSD < 0.30 A (target-CA superposition) are merged.
    """
    groups, why = {}, {}
    for p in preds:
        if p["tool"] == "af2":
            key = f"af2_m{p['model']}_{p.get('mode', 'fused_template')}"
            why[key] = "af2_multimer_seed_inert_dropout_off"
        else:
            key = f"boltz2_seed{p['seed']}"
            why[key] = "boltz2_seed_is_independent_sample"
        groups.setdefault(key, []).append(p)
    keys = sorted(groups)
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merges = []
    for i, ki in enumerate(keys):
        for kj in keys[i + 1:]:
            if find(ki) == find(kj):
                continue
            hit = None
            for a in groups[ki]:
                for b in groups[kj]:
                    r_ca, r_hv, nca, nhv = binder_rmsd_pair(a["path"], b["path"])
                    if not math.isnan(r_ca) and r_ca < RMSD_CA_SAME and (math.isnan(r_hv) or r_hv < RMSD_HEAVY_SAME):
                        hit = (a["source"], b["source"], round(r_ca, 4), round(r_hv, 4) if not math.isnan(r_hv) else None)
                        break
                if hit:
                    break
            if hit:
                parent[find(ki)] = find(kj)
                merges.append(f"{hit[0]}~{hit[1]}:ca{hit[2]}/hv{hit[3]}")
    out = {}
    for k in keys:
        out.setdefault(find(k), []).append(k)
    clusters = []
    for i, (root, gks) in enumerate(sorted(out.items())):
        members = [p["source"] for gk in sorted(gks) for p in groups[gk]]
        fams = sorted({("af2" if p["tool"] == "af2" else "boltz2") for gk in gks for p in groups[gk]})
        reason = "+".join(sorted({why[gk] for gk in gks}))
        if len(gks) > 1:
            reason += "|rmsd_merge:" + ";".join(m for m in merges)
        clusters.append(dict(cluster_id=f"{design_id}__c{i + 1}", members=sorted(members), families=fams, reason=reason, group_keys=sorted(gks)))
    return clusters


def cluster_design(design_id, preds, **kw):
    impl, mod = ci_module()
    if impl == "r1a":
        try:
            cl = mod.cluster_design(design_id, preds, **kw)
            norm = []
            for i, c in enumerate(cl):
                c = dict(c)
                c.setdefault("cluster_id", f"{design_id}__c{i + 1}")
                mem = c.get("members") or []
                c["members"] = sorted(m if isinstance(m, str) else m.get("source", "") for m in mem)
                if not c.get("families"):
                    tools = {p["tool"] for p in preds if p["source"] in c["members"]}
                    c["families"] = sorted("af2" if t == "af2" else "boltz2" for t in tools)
                c.setdefault("reason", "r1a")
                c["ci_impl"] = "r1a"
                norm.append(c)
            if norm:
                return norm
        except Exception as e:
            cl = cluster_design_fallback(design_id, preds, **kw)
            for c in cl:
                c["ci_impl"] = f"fallback_after_r1a_error:{type(e).__name__}"
            return cl
    cl = cluster_design_fallback(design_id, preds, **kw)
    for c in cl:
        c["ci_impl"] = "fallback"
    return cl


# ---------------------------------------------------------------------------------------------------------------- structure discovery
def relaxed_record(design_id, source, species="human", root=None):
    """(cif, record, reason) for structures_relaxed/<design>/<source>_<species>_relaxed.{cif,json}; cif is None when unusable."""
    root = root or f"{PROJ}/structures_relaxed"
    js = f"{root}/{design_id}/{source}_{species}_relaxed.json"
    cif = f"{root}/{design_id}/{source}_{species}_relaxed.cif"
    if not (os.path.exists(js) and os.path.exists(cif)):
        return None, None, "no_relaxed_version"
    try:
        rec = json.load(open(js))
    except Exception as e:
        return None, None, f"relaxed_json_unreadable:{type(e).__name__}"
    if rec.get("status") != "ok":
        return None, rec, f"relax_status:{rec.get('status')}"
    return cif, rec, ""


def rebuilt_candidates(design_id, source, species="human"):
    """Rebuilt-target Boltz structures produced by R1a's rebuild_boltz_target.py.  The exact file name is not fixed yet, so several patterns are tried.
    Returns list of (path, is_relaxed)."""
    pats = [
        f"{PROJ}/structures_rebuilt/{design_id}/{source}_{species}_rebuilt.cif",
        f"{PROJ}/structures_rebuilt/{design_id}/{source}_{species}_rebuilt_relaxed.cif",
        f"{PROJ}/structures_rebuilt/{design_id}/{source}_{species}_boltz_target_rebuilt.cif",
        f"{PROJ}/structures_rebuilt/{design_id}/{source}_{species}_rebuilt*.cif",
        f"{PROJ}/structures_relaxed/{design_id}/{source}_rebuilt_{species}_relaxed.cif",   # rebuilt structure relaxed by step (b) of run_ph_v3.sh
    ]
    out, seen = [], set()
    for p in pats:
        for f in sorted(glob.glob(p)):
            if f in seen or not os.path.exists(f):
                continue
            seen.add(f)
            out.append((f, "relax" in os.path.basename(f)))
    return out


def predictions_for(design_ids, species=("human",)):
    """Every canonical, existing human-trimer prediction: AF2 fused_template (all seeds, models 1 and 2) + Boltz-2 (all seeds present)."""
    af2 = [p for p in si.af2_for(design_ids, species, ("fused_template",)) if p["canonical"] and p["exists"]]
    bz = [p for p in si.boltz_for(design_ids, species) if p["canonical"] and os.path.exists(p["path"])]
    return af2 + bz


LIST_COLS = ["design_id", "cluster_id", "structure", "structure_sha256", "source", "tool", "model", "seed", "prep", "species", "role", "scored", "reason",
             "Q_main", "q_fail_reasons", "n_breaks_binder", "n_breaks_target", "n_breaks_interface", "n_missing_heavy", "n_clash_pairs_elementaware",
             "min_cross_chain_heavy_dist_A", "pose_status", "pose_rmsd_to_medoid_A", "pose_ok", "cluster_members", "cluster_families", "cluster_reason",
             "main_eligible", "why_not_main", "merged_rule_a_only", "n_merged_rule_a_only", "sensitivity_not_computed",
             "sensitivity_not_computed_reason", "is_technical_duplicate_of", "design_seq_sha256", "relax_protocol", "relax_code_sha256", "cq_impl", "ci_impl",
             "protocol_hash", "collect_utc"]


def quality_map_from_table(path=None):
    """tables/coordinate_quality_v3.tsv (I1, written by R1a) keyed by the relative structure path, so that collect re-uses published quality rows
    instead of recomputing them."""
    path = path or f"{PROJ}/tables/coordinate_quality_v3.tsv"
    if not os.path.exists(path):
        return {}
    try:
        d = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    except Exception:
        return {}
    out = {}
    for r in d.to_dict("records"):
        k = r.get("structure", "")
        if k:
            out[k] = r
            out[os.path.join(PROJ, k)] = r
    return out


PREP_RANK = {"boltz_target_rebuilt_relaxed": 0, "boltz_target_rebuilt": 1, "relaxed": 2, "original": 3}


def structure_variants(design_id, pred):
    """Every structure file belonging to one prediction: the original, its restrained-relaxed version and (Boltz-2 only) the rebuilt-target structure
    and that structure's relaxed version.  Unusable files are returned with a reason instead of being dropped."""
    s = pred["source"]
    sha_orig = sha256_file(pred["path"]) if os.path.exists(pred["path"]) else ""
    out = [dict(path=pred["path"], prep="original", pose_status="", relax_protocol="", reason="" if sha_orig else "missing_file")]
    cif, rec, why = relaxed_record(design_id, s)
    if cif:
        stale = rec.get("input_sha256") not in (None, "", sha_orig)
        out.append(dict(path=cif, prep="relaxed", pose_status=rec.get("pose_status", ""), relax_protocol=rec.get("protocol", ""),
                        reason="relaxed_input_sha_mismatch" if stale else ""))
    else:
        out.append(dict(path="", prep="relaxed", pose_status="", relax_protocol="", reason=why))
    if pred["tool"] == "boltz2":
        for rb, is_rel in rebuilt_candidates(design_id, s):
            prep = "boltz_target_rebuilt_relaxed" if is_rel else "boltz_target_rebuilt"
            ps = ""
            if is_rel:
                js = rb[:-4] + ".json"
                if os.path.exists(js):
                    try:
                        ps = json.load(open(js)).get("pose_status", "")
                    except Exception:
                        ps = ""
            out.append(dict(path=rb, prep=prep, pose_status=ps, relax_protocol=("rebuilt+" + relax_code_sha()) if is_rel else "rebuilt", reason=""))
    return out


def clusters_for_design(design_id, preds, variants_by_source, quality_map):
    """Normalised ICC list for one design.  Uses R1a's conformer_independence.cluster_design when available (it already applies the pre-registered ICC
    definition, Q_main-based primary choice and cluster-level pose consistency); otherwise the local fallback grouping + the same primary rule.

    Every cluster dict has: cluster_id, family, families (list), members (list of sources), n_members, primary_path, primary_prep, primary_source,
    paired_path, main_eligible, why_not_main, pose_rmsd, pose_ok, technical_replicates (list of (a,b)), reason, representative_path, ci_impl.
    """
    impl, mod = ci_module()
    pred_arg = [dict(p, prep="original") for p in preds]
    for s, vs in variants_by_source.items():
        for v in vs:
            if v["prep"] != "original" and v["path"]:
                pr = next((p for p in preds if p["source"] == s), None)
                if pr is not None:
                    pred_arg.append(dict(pr, path=v["path"], prep=v["prep"]))
    out = []
    if impl == "r1a":
        try:
            cl = mod.cluster_design(design_id, pred_arg, species="human", quality_map=quality_map or None)
            for c in cl:
                mem = [m for m in str(c.get("member_sources", "")).split(";") if m] or [m for m in str(c.get("members", "")).split(";") if m and not m.endswith("+rlx")]
                fams = sorted({("af2" if t.startswith("af2") else "boltz2") for t in str(c.get("families_in_cluster", "")).split("+") if t} or
                              {("af2" if m.startswith("af2") else "boltz2") for m in mem})
                prim = str(c.get("primary_structure", ""))
                pair = str(c.get("paired_structure", ""))
                tech = [tuple(x.split("~")) for x in str(c.get("technical_replicates", "")).split(";") if "~" in x]
                # pairs merged by ICC rule (a) (inert seed, same predictor+model) that do NOT also satisfy the coordinate rule (b).
                # R1a records every merge of the design in merge_reasons as 'a:<s1>~<s2>:inert_seed' / 'b[(redundant)]:<s1>~<s2>:ca=..,heavy=..'.
                b_pairs = set()
                for ms in str(c.get("merge_reasons", "")).split(";"):
                    if ms.startswith("b:") or ms.startswith("b(redundant):"):
                        body = ms.split(":", 1)[1]
                        if "~" in body:
                            x, y = body.split("~", 1)
                            b_pairs.add(frozenset((x, y.split(":")[0])))
                a_only = [f"{x}~{y}" for x, y in tech if frozenset((x, y)) not in b_pairs]
                out.append(dict(cluster_id=f"{design_id}__{c.get('cluster_id', 'c?')}", family=c.get("family", ""), families=fams, members=mem,
                                n_members=int(c.get("n_members", len(mem)) or len(mem)),
                                primary_path=os.path.join(PROJ, prim) if prim else "", primary_prep=str(c.get("primary_prep", "")),
                                primary_source=str(c.get("primary_source", "")), paired_path=os.path.join(PROJ, pair) if pair else "",
                                main_eligible=bool(str(c.get("main_eligible")).strip().lower() in ("true", "1", "yes")),
                                why_not_main=str(c.get("why_not_main", "")), pose_rmsd=c.get("pose_rmsd_to_cluster_medoid_A"),
                                pose_ok=c.get("pose_ok"), technical_replicates=tech, merged_rule_a_only=";".join(a_only),
                                n_merged_rule_a_only=len(a_only),
                                reason=(str(c.get("merge_reasons", "")) + "|" + str(c.get("thresholds_used", "")))[:400],
                                representative_path=os.path.join(PROJ, str(c.get("representative", ""))) if c.get("representative") else "",
                                ci_impl="r1a"))
        except Exception as e:
            out = []
            fb_err = f"fallback_after_r1a_error:{type(e).__name__}:{e}"
    if out:
        return out
    # ---- local fallback
    fb = cluster_design_fallback(design_id, preds)
    for c in fb:
        mem = c["members"]
        cand = [v for s in mem for v in variants_by_source.get(s, []) if v["path"] and not v["reason"]]
        pick = None
        for want in ("relaxed", "original", "boltz_target_rebuilt_relaxed", "boltz_target_rebuilt"):
            for v in sorted(cand, key=lambda x: x["source_order"] if "source_order" in x else 0):
                if v["prep"] != want:
                    continue
                q = v.get("q") or assess(v["path"], prep=v["prep"], design_id=design_id)
                v["q"] = q
                if q["Q_main"] and (want == "original" or want.endswith("rebuilt") or v["pose_status"] == "pose_kept" or want.endswith("relaxed")):
                    pick = v
                    break
            if pick:
                break
        why = "" if pick else "no_structure_passes_Q_main(fallback)"
        rep = sorted(cand, key=lambda x: PREP_RANK.get(x["prep"], 9))[0]["path"] if cand else ""
        out.append(dict(cluster_id=c["cluster_id"], family=",".join(c["families"]), families=c["families"], members=mem, n_members=len(mem),
                        primary_path=pick["path"] if pick else "", primary_prep=pick["prep"] if pick else "",
                        primary_source=(pick["src"] if pick and "src" in pick else (mem[0] if mem else "")),
                        paired_path="", main_eligible=bool(pick), why_not_main=why, pose_rmsd=None, pose_ok=None,
                        technical_replicates=[], merged_rule_a_only="", n_merged_rule_a_only=0, reason=c["reason"],
                        representative_path=rep, ci_impl=c.get("ci_impl", "fallback")))
    return out


def collect(design_ids, legacy=False, log=print):
    """One row per discovered structure file with cluster_id, role, scored flag and reason.  Nothing is dropped silently and there is no conformer cap."""
    if legacy:
        return collect_legacy(design_ids, log=log)
    qmap = quality_map_from_table()
    preds_all = predictions_for(design_ids)
    rows = []
    for d in design_ids:
        mine = [p for p in preds_all if p["design_id"] == d]
        if not mine:
            rows.append(dict(design_id=d, cluster_id="", structure="", structure_sha256="", source="", tool="", model="", seed="", prep="",
                             species="human", role="excluded", scored=False, reason="no_human_trimer_prediction_found", collect_utc=utc(),
                             design_seq_sha256=design_seq_sha(d), protocol_hash=protocol_hash_short(), cq_impl=cq_module()[0], ci_impl=ci_module()[0]))
            log(f"{d}: no human trimer prediction found")
            continue
        vbs = {}
        for p in mine:
            vs = structure_variants(d, p)
            for v in vs:
                v["src"] = p["source"]
            vbs[p["source"]] = vs
        clusters = clusters_for_design(d, mine, vbs, qmap)
        # quality of every discovered file (cached per path; R1a's published I1 rows are re-used)
        for s, vs in vbs.items():
            for v in vs:
                v["q"] = assess(v["path"], source=s, prep=v["prep"], design_id=d, quality_map=qmap) if (v["path"] and not v["reason"]) else None
        # rebuilt promotion: a cluster with no Q_main structure may be rescued by R1a's rebuilt-target Boltz structure (prep is labelled in the table)
        for c in clusters:
            if c["main_eligible"]:
                continue
            # selection_rules_v4 section 2: a RELAXED structure may carry the main analysis only if it passes Q_main AND kept its pose; an unrelaxed
            # preparation only needs Q_main.  The same applies to the rebuilt-target structures.
            cands = [v for s in c["members"] for v in vbs.get(s, [])
                     if v["path"] and not v["reason"] and v["prep"].startswith("boltz_target_rebuilt") and v["q"] and v["q"]["Q_main"]
                     and (v["prep"] != "boltz_target_rebuilt_relaxed" or str(v["pose_status"]).split(";")[0] == "pose_kept")]
            if not cands:
                continue
            pick = sorted(cands, key=lambda v: (PREP_RANK.get(v["prep"], 9), v["src"]))[0]
            c["reason"] = (c["reason"] + "|primary_from_boltz_target_rebuilt(before_repair:" + (c["why_not_main"] or "?") + ")")[:400]
            c["primary_path"], c["primary_prep"], c["primary_source"] = pick["path"], pick["prep"], pick["src"]
            c["main_eligible"] = True
            c["why_not_main"] = ""
            # paired sensitivity partner: the unrelaxed rebuilt structure when the primary is its relaxed version, otherwise the original Boltz prediction
            sibs = [v for v in vbs.get(pick["src"], []) if v["path"] and not v["reason"] and v["path"] != pick["path"]]
            want = "boltz_target_rebuilt" if pick["prep"] == "boltz_target_rebuilt_relaxed" else "original"
            partner = next((v for v in sibs if v["prep"] == want), None) or next((v for v in sibs if v["prep"] == "original"), None)
            c["paired_path"] = partner["path"] if partner else ""
        # emit
        techmap = {}
        for c in clusters:
            for a, b in c["technical_replicates"]:
                techmap[b] = a
        assigned = set()
        for c in clusters:
            scored_paths = {p for p in (c["primary_path"], c["paired_path"]) if p}
            if c["main_eligible"]:
                # every usable structure of a MAIN cluster is scored: the technical-duplicate part of the noise floor
                # (tables/ph_noise_floor_v3.tsv) is the |dP| between two members of the same cluster, so both members need a P.
                scored_paths |= {v["path"] for s in c["members"] for v in vbs.get(s, []) if v["path"] and not v["reason"]}
            elif not c["primary_path"] and c["representative_path"]:
                scored_paths.add(c["representative_path"])
            # PERMANENT POLICY (SENS_SKIP_REASON): a NON-MAIN cluster whose only candidate is an uncached UNREPAIRED Boltz complex is not scored
            # at all - PROPKA on such a structure is infeasible.  The cluster is kept in the table and flagged, and rule v2 then treats the
            # sensitivity block as not evaluable.  The MAIN analysis is never affected (a main cluster always has a repaired/AF2 structure).
            if not c["main_eligible"]:
                keep = set()
                for sp in scored_paths:
                    vv = next((v for sx in c["members"] for v in vbs.get(sx, []) if v["path"] == sp), None)
                    tl = next((x["tool"] for x in mine if vv is not None and x["source"] == vv["src"]), "")
                    if vv is not None and is_unrepaired_boltz(tl, vv["prep"]) and not already_cached(sp):
                        c["sensitivity_not_computed"] = True
                        c["sensitivity_not_computed_reason"] = SENS_SKIP_REASON
                    else:
                        keep.add(sp)
                scored_paths = keep
            for s in c["members"]:
                for v in vbs.get(s, []):
                    assigned.add((s, v["prep"]))
                    q = v["q"] or {}
                    if not v["path"] or v["reason"]:
                        role, scored, reason = "excluded", False, (v["reason"] or "missing_file")
                    elif v["path"] == c["primary_path"]:
                        role, scored = ("primary", True) if c["main_eligible"] else ("sensitivity", True)
                        reason = "primary_of_cluster" if c["main_eligible"] else "cluster_not_main:" + c["why_not_main"]

                    elif v["path"] == c["paired_path"]:
                        role, scored, reason = "paired", True, f"paired_sensitivity_vs_{c['primary_prep']}"
                    elif v["path"] in scored_paths:
                        role, scored = "sensitivity", True
                        reason = ("other_structure_of_main_cluster_scored_for_noise_floor" if c["main_eligible"]
                                  else "sensitivity_representative:" + (c["why_not_main"] or "no_primary"))

                    else:
                        role, scored = "sensitivity", False
                        if c["main_eligible"]:
                            reason = "other_structure_of_main_cluster"
                        elif c.get("sensitivity_not_computed"):
                            reason = "sensitivity_not_computed:" + SENS_SKIP_REASON
                        else:
                            reason = "sensitivity_not_scored(representative_elsewhere)"
                    p = next((x for x in mine if x["source"] == s), {})
                    rows.append(dict(design_id=d, cluster_id=c["cluster_id"], structure=os.path.relpath(v["path"], PROJ) if v["path"] else "",
                                     structure_sha256=q.get("structure_sha256", ""), source=s, tool=p.get("tool", ""), model=p.get("model", ""),
                                     seed=p.get("seed", ""), prep=v["prep"], species="human", role=role, scored=bool(scored), reason=reason,
                                     Q_main=q.get("Q_main"), q_fail_reasons=q.get("q_fail_reasons", ""), n_breaks_binder=q.get("n_breaks_binder"),
                                     n_breaks_target=q.get("n_breaks_target"), n_breaks_interface=q.get("n_breaks_interface"),
                                     n_missing_heavy=q.get("n_missing_heavy"), n_clash_pairs_elementaware=q.get("n_clash_pairs_elementaware"),
                                     min_cross_chain_heavy_dist_A=q.get("min_cross_chain_heavy_dist_A"), pose_status=v["pose_status"],
                                     pose_rmsd_to_medoid_A=c["pose_rmsd"], pose_ok=c["pose_ok"], cluster_members=";".join(c["members"]),
                                     cluster_families=",".join(c["families"]), cluster_reason=c["reason"], main_eligible=c["main_eligible"],
                                     merged_rule_a_only=c.get("merged_rule_a_only", ""), n_merged_rule_a_only=c.get("n_merged_rule_a_only", 0),
                                     sensitivity_not_computed=bool(c.get("sensitivity_not_computed", False)),
                                     sensitivity_not_computed_reason=c.get("sensitivity_not_computed_reason", ""),
                                     why_not_main=c["why_not_main"], is_technical_duplicate_of=techmap.get(s, ""),
                                     design_seq_sha256=design_seq_sha(d), relax_protocol=v["relax_protocol"],
                                     relax_code_sha256=relax_code_sha() if v["prep"] != "original" else "", cq_impl=q.get("cq_impl", ""),
                                     ci_impl=c["ci_impl"], protocol_hash=protocol_hash_short(), collect_utc=utc()))
        # predictions that no cluster claimed (e.g. a file the clustering module skipped) are recorded, never dropped
        for s, vs in vbs.items():
            for v in vs:
                if (s, v["prep"]) in assigned:
                    continue
                p = next((x for x in mine if x["source"] == s), {})
                q = v.get("q") or {}
                rows.append(dict(design_id=d, cluster_id="", structure=os.path.relpath(v["path"], PROJ) if v["path"] else "",
                                 structure_sha256=q.get("structure_sha256", ""), source=s, tool=p.get("tool", ""), model=p.get("model", ""),
                                 seed=p.get("seed", ""), prep=v["prep"], species="human", role="excluded", scored=False,
                                 reason=(v["reason"] or "not_assigned_to_any_cluster"), Q_main=q.get("Q_main"),
                                 q_fail_reasons=q.get("q_fail_reasons", ""), design_seq_sha256=design_seq_sha(d),
                                 protocol_hash=protocol_hash_short(), collect_utc=utc(), cq_impl=q.get("cq_impl", ""), ci_impl=ci_module()[0]))
        nsc = sum(1 for r in rows if r["design_id"] == d and r["scored"])
        nmain = sum(1 for c in clusters if c["main_eligible"])
        log(f"{d}: {len(clusters)} clusters ({nmain} main), {nsc} structures to score")
    return rows



def collect_legacy(design_ids, log=print):
    """EXACT reproduction of the v1/v2x collection (sha256 dedup, fixed order, cap 8, break eligibility) for the regression test."""
    from scipy.spatial import cKDTree
    preds = predictions_for(design_ids)
    rows = []
    for d in design_ids:
        mine = {p["source"]: p for p in preds if p["design_id"] == d}
        order = [s for s in LEGACY_PRED_ORDER if s in mine] + sorted(s for s in mine if s not in LEGACY_PRED_ORDER)
        confs, skipped, seen = [], [], {}
        for s in order:
            p = mine[s]
            if len(confs) >= LEGACY_MAX_CONF:
                skipped.append(f"{s}:cap")
                continue
            sha = sq.sha256(p["path"])
            if sha in seen:
                skipped.append(f"{s}:identical_to_{seen[sha]}")
                continue
            A = sq.load_atoms(p["path"])
            nb, nt, ni = _fallback_breaks(A, cKDTree(A["xyz"][A["chain"] == BINDER]))
            if nb > 0 or (nb + nt) > LEGACY_MAX_BREAKS_TOTAL or ni > 0:
                skipped.append(f"{s}:binder_break" if nb > 0 else (f"{s}:{nb + nt}_breaks" if (nb + nt) > LEGACY_MAX_BREAKS_TOTAL else f"{s}:interface_break"))
                continue
            seen[sha] = s
            confs.append(dict(design_id=d, cluster_id=f"{d}__legacy_{s}", structure=os.path.relpath(p["path"], PROJ), structure_sha256=sha, source=s,
                              tool=p["tool"], model=p.get("model", ""), seed=p.get("seed", ""), prep="original", species="human", role="primary",
                              scored=True, reason="legacy_conformer", protocol_hash=protocol_hash_short(), collect_utc=utc(),
                              design_seq_sha256=design_seq_sha(d)))
            if len(confs) >= LEGACY_MAX_CONF:
                continue
            cif, rec, why = relaxed_record(d, s)
            if not cif:
                continue
            if rec.get("input_sha256") != sha:
                skipped.append(f"{s}+rlx:stale")
                continue
            if rec.get("pose_status") == "pose_kept":
                confs.append(dict(design_id=d, cluster_id=f"{d}__legacy_{s}", structure=os.path.relpath(cif, PROJ), structure_sha256=sha256_file(cif),
                                  source=s, tool=p["tool"], model=p.get("model", ""), seed=p.get("seed", ""), prep="relaxed", species="human",
                                  role="paired", scored=True, reason="legacy_conformer_relaxed", pose_status="pose_kept",
                                  protocol_hash=protocol_hash_short(), collect_utc=utc(), design_seq_sha256=design_seq_sha(d)))
            else:
                skipped.append(f"{s}+rlx:{rec.get('pose_status')}")
        for c in confs:
            c["cluster_reason"] = ";".join(skipped)
        rows += confs
        log(f"{d}: {len(confs)} legacy conformers")
    return rows


# ---------------------------------------------------------------------------------------------------------------- PROPKA stage
def _read_pdb_lines(path):
    return open(path).read().split("\n")


def add_oxt(src_pdb, dst_pdb):
    """Add an OXT atom to the last residue of every chain (C-terminal carboxylate; OXT = C + 1.25 A along -(u_CA + u_O)).  Same code as ph_multiconf.py."""
    lines = _read_pdb_lines(src_pdb)
    out = []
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


def propka_structure(path, wd, variants=("on", "off"), nproc=4, legacy=False):
    """PROPKA on complex / binder / target cut from `path` (apbs_linkage.prepare_structure) for every termini variant.  Identical computation to
    ph_multiconf.py::propka_conformer; forked only so that v3 can hash its own source into the protocol hash."""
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


def cache_path(sha, variant, phash=None):
    return os.path.join(CACHE, f"{sha}__{variant}__{phash or protocol_hash_short()}.json")


def identity_of(row):
    return dict(design_id=row.get("design_id", ""), design_seq_sha256=row.get("design_seq_sha256", "") or design_seq_sha(row.get("design_id", "")),
                structure=row.get("structure", ""), structure_sha256=row.get("structure_sha256", ""),
                predictor=row.get("tool", ""), model=str(row.get("model", "")), seed=str(row.get("seed", "")), prep=row.get("prep", ""),
                relax_protocol=row.get("relax_protocol", ""), relax_code_sha256=row.get("relax_code_sha256", ""),
                scoring_protocol_hash=protocol_hash(), scoring_protocol_hash_short=protocol_hash_short(), code_version=CODE_VERSION,
                propka_version=_propka_version(), utc=utc())


def run_structures(rows, variants=("on", "off"), nproc=4, log=print, legacy_variant=False):
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    n_done = n_new = 0
    for r in rows:
        path = os.path.join(PROJ, r["structure"])
        if not os.path.exists(path):
            log(f"MISSING {r['structure']}")
            continue
        sha = sha256_file(path)
        want = list(variants) + (["legacy"] if legacy_variant and r.get("prep") == "original" else [])
        need = [v for v in want if not os.path.exists(cache_path(sha, v))]
        if not need:
            n_done += 1
            continue
        t0 = time.time()
        wd = tempfile.mkdtemp(prefix="phv3_", dir=WORK)
        try:
            out = propka_structure(path, wd, tuple(v for v in need if v != "legacy"), nproc, legacy=("legacy" in need))
            ident = identity_of(dict(r, structure_sha256=sha))
            for v in need:
                payload = dict(pk=out["pk"][v], shell=out["shell"], resmap=out["resmap"], warnings=out["warnings"],
                               path=os.path.relpath(path, PROJ), sha256=sha, variant=v, protocol_hash=protocol_hash(),
                               protocol_hash_short=protocol_hash_short(), protocol_blob_sha256=protocol_hash(), identity=ident, utc=utc(),
                               source_of_entry="computed_v3")
                write_json_atomic(cache_path(sha, v), payload)
            n_new += 1
            log(f"{r['design_id']} {r.get('source')}/{r.get('prep')}: PROPKA {need} {time.time() - t0:.1f} s")
        except Exception as e:
            log(f"FAIL {r['design_id']} {r.get('source')}/{r.get('prep')}: {type(e).__name__}: {e}")
        finally:
            shutil.rmtree(wd, ignore_errors=True)
    log(f"PROPKA stage: {n_new} structures computed, {n_done} already cached for protocol {protocol_hash_short()}")
    return n_new, n_done


# ---------------------------------------------------------------------------------------------------------------- v2x cache migration (verified reuse only)
VERIFY_REPORT = f"{V3}/cache_verify.json"


def cmd_cache_verify(a):
    """Recompute PROPKA for n structures that already have a v2x cache entry and compare the derived P and every site pKa.
    The v2x cache may be migrated to v3 keys only if this reports status=PASS with n_checked >= 5."""
    rows = [r for r in read_list(a.list) if r.get("scored") and r.get("structure")]
    cand = []
    for r in rows:
        p = os.path.join(PROJ, r["structure"])
        if not os.path.exists(p):
            continue
        sha = sha256_file(p)
        if os.path.exists(os.path.join(CACHE_V2X, f"{sha}__on.json")) and os.path.exists(os.path.join(CACHE_V2X, f"{sha}__off.json")):
            cand.append((r, p, sha))
        if len(cand) >= a.n:
            break
    checks, worst = [], 0.0
    os.makedirs(WORK, exist_ok=True)
    for r, p, sha in cand:
        wd = tempfile.mkdtemp(prefix="phv3_verify_", dir=WORK)
        try:
            out = propka_structure(p, wd, ("on", "off"), a.nproc)
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        for v in ("on", "off"):
            new = dict(pk=out["pk"][v], shell=out["shell"], resmap=out["resmap"])
            old = json.load(open(os.path.join(CACHE_V2X, f"{sha}__{v}.json")))
            dn, do = _decode(new), _decode(old)
            tn, to = p_table(dn), p_table(do)
            Pn, Po = summarize_sites(tn)["P"], summarize_sites(to)["P"]
            kn = {(x["side"], x["chain"], x["resnum"], x["group"]): x for x in tn}
            ko = {(x["side"], x["chain"], x["resnum"], x["group"]): x for x in to}
            common = sorted(set(kn) & set(ko))
            dmax = max([abs(kn[k]["pka_bound"] - ko[k]["pka_bound"]) for k in common] + [abs(kn[k]["pka_free"] - ko[k]["pka_free"]) for k in common] + [0.0])
            worst = max(worst, abs(Pn - Po), dmax)
            checks.append(dict(structure=r["structure"], sha256=sha, variant=v, P_v3=round(Pn, 6), P_v2x_cache=round(Po, 6), dP=round(Pn - Po, 6),
                               n_sites_v3=len(kn), n_sites_v2x=len(ko), n_sites_common=len(common), max_abs_dpka=round(dmax, 6)))
    rep = dict(utc=utc(), n_checked=len(cand), protocol_hash=protocol_hash(), protocol_hash_short=protocol_hash_short(),
               max_abs_difference=round(worst, 9), tolerance=1e-6, status=("PASS" if (len(cand) >= 5 and worst <= 1e-6) else
                                                                           ("FAIL" if len(cand) and worst > 1e-6 else "INSUFFICIENT")),
               note="recomputed PROPKA vs the stored v2x cache (work/quality/propka_cache/<sha>__<variant>.json); identical numbers are the "
                    "precondition for migrating v2x entries to v3 cache keys", checks=checks)
    write_json_atomic(VERIFY_REPORT, rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "checks"}, indent=1))
    for c in checks:
        print(f"  {c['variant']} dP={c['dP']:+.2e} max|dpKa|={c['max_abs_dpka']:.2e} {c['structure']}")
    return rep


def migrate_v2x(rows, log=print):
    """Copy verified v2x cache entries to v3 keys (new file, identity added).  Old entries are never edited.  Requires a PASS verify report."""
    if not os.path.exists(VERIFY_REPORT):
        log("migrate: no cache_verify.json -> nothing re-used (run `cache-verify --n 5` first)")
        return 0
    rep = json.load(open(VERIFY_REPORT))
    if rep.get("status") != "PASS" or rep.get("n_checked", 0) < 5:
        log(f"migrate: verify status={rep.get('status')} n={rep.get('n_checked')} -> nothing re-used")
        return 0
    n = 0
    os.makedirs(CACHE, exist_ok=True)
    for r in rows:
        p = os.path.join(PROJ, r["structure"]) if r.get("structure") else ""
        if not p or not os.path.exists(p):
            continue
        sha = sha256_file(p)
        for v in ("on", "off", "legacy"):
            dst = cache_path(sha, v)
            src = os.path.join(CACHE_V2X, f"{sha}__{v}.json")
            if os.path.exists(dst) or not os.path.exists(src):
                continue
            d = json.load(open(src))
            d["identity"] = identity_of(dict(r, structure_sha256=sha))
            d["protocol_hash"] = protocol_hash()
            d["protocol_hash_short"] = protocol_hash_short()
            d["source_of_entry"] = "migrated_from_v2x_cache"
            d["migration_verify"] = dict(utc=rep["utc"], n_checked=rep["n_checked"], max_abs_difference=rep["max_abs_difference"], status=rep["status"])
            d["migrated_utc"] = utc()
            write_json_atomic(dst, d)
            n += 1
    log(f"migrate: {n} v2x cache entries copied to v3 keys (protocol {protocol_hash_short()})")
    return n


# ---------------------------------------------------------------------------------------------------------------- P / site decomposition
def _decode(d):
    out = dict(d)
    out["pk"] = {k: {(kk.split("|")[0], int(kk.split("|")[1]), kk.split("|")[2]): vv for kk, vv in v.items()} for k, v in d["pk"].items()}
    out["shell"] = {(k.split("|")[0], int(k.split("|")[1])): v for k, v in d["shell"].items()}
    out["resmap"] = {(k.split("|")[0], int(k.split("|")[1])): v for k, v in d["resmap"].items()}
    return out


def load_cache(sha, variant):
    p = cache_path(sha, variant)
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    if d.get("protocol_hash") not in (protocol_hash(), None):
        return None
    return _decode(d)


def site_key(side, group, resname, num):
    if group == "N+":
        return f"{side}:Nterm"
    if group == "C-":
        return f"{side}:Cterm"
    return f"{side}:{ONE.get(resname, '?')}{num}"


def p_table(d, ph_ref=PH_REF, ph_low=PH_LOW):
    """Every titratable group PROPKA found both in the complex and in the isolated partner.  Identical definition to apbs_linkage's P."""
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
        rows.append(dict(side=side, chain=ch, resnum=num, orig_resnum=rn[0], resname=rn[1], group=grp, pka_free=f, pka_bound=c, delta_pka=c - f,
                         min_dist_A=dist, in_shell=in_shell, ddg_site=al.linkage_term(c, f, ph_ref, ph_low), key=site_key(side, grp, rn[1], num)))
    for r in rows:
        r["ddg_in_P"] = r["ddg_site"] if r["in_shell"] else 0.0
    return rows


def summarize_sites(rows):
    agg = {}
    for r in rows:
        if r["in_shell"]:
            agg[r["key"]] = agg.get(r["key"], 0.0) + r["ddg_site"]
    P = float(sum(agg.values()))
    pos = {k: v for k, v in agg.items() if v > 0.05}
    neg = {k: v for k, v in agg.items() if v < -0.05}
    top_pos = max(pos.items(), key=lambda kv: kv[1]) if pos else (None, 0.0)
    top_neg = min(neg.items(), key=lambda kv: kv[1]) if neg else (None, 0.0)
    return dict(P=P, top_pos_key=top_pos[0], top_pos_ddg=top_pos[1], top_neg_key=top_neg[0], top_neg_ddg=top_neg[1],
                n_in_shell=int(sum(1 for r in rows if r["in_shell"])), agg=agg)


def site_is_required(r):
    """Sites that must appear in tables/ph_sites_v3.tsv even when |ddg| < 0.05 or out of shell (the review noted the omission)."""
    if r["group"] == "HIS" and (r["in_shell"] or (r["min_dist_A"] is not None and r["min_dist_A"] <= HIS_SHELL_A)):
        return "interface_his"
    if r["group"] == "HIS":
        return "his"
    if r["side"] == "target" and r["resnum"] in TARGET_CARBOXYLATES and r["group"] in ("ASP", "GLU"):
        return "target_carboxylate"
    if r["side"] == "target" and r["group"] in ("ASP", "GLU") and r["in_shell"]:
        return "target_acid_in_shell"
    if r["side"] == "binder" and r["group"] in ("ASP", "GLU") and r["in_shell"]:
        return "binder_acid_in_shell"
    if r["in_shell"]:
        return "in_shell"
    return ""


def cls(p, dead=DEAD):
    return 1 if p >= dead else (-1 if p <= -dead else 0)


# ---------------------------------------------------------------------------------------------------------------- ph_mechanism_rule_v2
def _frac(vals, pred):
    vals = list(vals)
    return float(np.mean([bool(pred(v)) for v in vals])) if vals else float("nan")


def rule_v2(clusters, sens_clusters, pairs, n_sens_total=None, log=None):
    """selection_rules_v4.md section 3, implemented literally.

    clusters       main-analysis clusters: dicts with P_on, P_off, top_on, top_off, families (list)
    sens_clusters  sensitivity-block clusters THAT HAVE A SCORE (same keys)
    pairs          list of (class_on_original, class_on_other_prep) for original/relaxed pairs
    n_sens_total   number of non-main clusters that EXIST (scored or not).  When non-main clusters exist but none of them could be scored
                   (PROPKA on an unrepaired Boltz complex is infeasible, SENS_SKIP_REASON), the sensitivity block is NOT EVALUABLE: that counts
                   as NO sensitivity evidence and must not be read as agreement with the main block, so it blocks class 1 (coordinator decision
                   2026-10-10 ~03:25Z; the direction is conservative - it can only make a positive label harder, never easier).

    Returns (state, evidence dict).  state in {positive_multisource, unstable_or_unresolved, negative_persistent}.
    """
    n_sens_total = len(sens_clusters) if n_sens_total is None else int(n_sens_total)
    n_sens_missing = max(0, n_sens_total - len(sens_clusters))
    ev = dict(n_main=len(clusters), n_sensitivity=len(sens_clusters), n_sensitivity_total=n_sens_total,
              n_sensitivity_not_computed=n_sens_missing,
              sensitivity_block_evaluable=bool(n_sens_total == 0 or len(sens_clusters) > 0), rule_version=RULE_VERSION)
    fam_members = {}
    for c in clusters:
        for f in (c.get("families") or ["unknown"]):
            fam_members.setdefault(f, []).append(c)
    ev["n_families_main"] = sum(1 for f, l in fam_members.items() if len(l) >= MIN_CLUSTERS_PER_FAMILY)
    ev["families_main"] = ",".join(f"{f}:{len(l)}" for f, l in sorted(fam_members.items()))
    both_pos = [c for c in clusters if cls(c["P_on"]) == 1 and cls(c["P_off"]) == 1]
    both_neg = [c for c in clusters if cls(c["P_on"]) == -1 and cls(c["P_off"]) == -1]
    ev["frac_pos_on"] = _frac(clusters, lambda c: cls(c["P_on"]) == 1)
    ev["frac_pos_off"] = _frac(clusters, lambda c: cls(c["P_off"]) == 1)
    ev["frac_neg_on"] = _frac(clusters, lambda c: cls(c["P_on"]) == -1)
    ev["frac_neg_off"] = _frac(clusters, lambda c: cls(c["P_off"]) == -1)
    ev["frac_pos_on_and_off"] = (len(both_pos) / len(clusters)) if clusters else float("nan")
    ev["frac_neg_on_and_off"] = (len(both_neg) / len(clusters)) if clusters else float("nan")
    for f, l in fam_members.items():
        ev[f"fam_{f}_frac_pos"] = (sum(1 for c in l if cls(c["P_on"]) == 1 and cls(c["P_off"]) == 1) / len(l)) if l else float("nan")
        ev[f"fam_{f}_frac_neg"] = (sum(1 for c in l if cls(c["P_on"]) == -1 and cls(c["P_off"]) == -1) / len(l)) if l else float("nan")

    def modal(key):
        cnt = {}
        for c in clusters:
            k = c.get(key)
            if k:
                cnt[k] = cnt.get(k, 0) + 1
        if not cnt or not clusters:
            return None, 0.0
        k = max(sorted(cnt.items()), key=lambda kv: kv[1])
        return k[0], k[1] / len(clusters)

    mk_on, mf_on = modal("top_on")
    mk_off, mf_off = modal("top_off")
    ev.update(modal_top_site=mk_on, modal_top_frac=round(mf_on, 4), modal_top_site_off=mk_off, modal_top_frac_off=round(mf_off, 4))
    terminal = mk_on is not None and (mk_on.endswith("Nterm") or mk_on.endswith("Cterm"))
    ev["modal_top_site_is_terminus"] = bool(terminal)
    ev["pair_class_agreement"] = _frac(pairs, lambda t: t[0] == t[1]) if pairs else float("nan")
    ev["n_pairs"] = len(pairs)
    ev["frac_sens_neg"] = _frac(sens_clusters, lambda c: cls(c["P_on"]) == -1) if sens_clusters else float("nan")
    Poff = [c["P_off"] for c in clusters]
    Pon = [c["P_on"] for c in clusters]
    ev["P_off_median_main"] = round(float(np.median(Poff)), 4) if Poff else float("nan")
    ev["P_off_q25_main"] = round(float(np.percentile(Poff, 25)), 4) if Poff else float("nan")
    ev["P_on_median_main"] = round(float(np.median(Pon)), 4) if Pon else float("nan")

    # ---- insufficient evidence (goes into class 2 with a leaning, never a verdict)
    insuff, why = False, []
    if len(clusters) < MIN_MAIN:
        insuff = True
        why.append(f"n_main={len(clusters)}<{MIN_MAIN}")
    if ev["n_families_main"] < MIN_FAMILIES:
        insuff = True
        why.append(f"only {ev['n_families_main']} predictor family/families with >={MIN_CLUSTERS_PER_FAMILY} main clusters ({ev['families_main'] or 'none'})")
    ev["insufficient_evidence"] = bool(insuff)
    base = clusters or sens_clusters
    med = float(np.median([c["P_off"] for c in base])) if base else float("nan")
    if not insuff:
        ev["leaning"] = ""
    elif math.isnan(med):
        ev["leaning"] = "no_data"
    else:
        ev["leaning"] = "positive" if med >= DEAD else ("negative" if med <= -DEAD else "neutral")
    if insuff:
        ev["reason"] = ("insufficient_evidence: " + "; ".join(why) + f"; leaning {ev['leaning']} "
                        + ("(no scored cluster at all)" if math.isnan(med) else f"(median P_off {med:+.3f})"))
        return "unstable_or_unresolved", ev

    # ---- class 1
    fam_pos_ok = all(ev[f"fam_{f}_frac_pos"] >= FAM_FRAC for f in fam_members)
    pair_ok = (math.isnan(ev["pair_class_agreement"]) or ev["pair_class_agreement"] >= FRAC)
    # "the sensitivity block must not be mostly negative": satisfied when there is no sensitivity cluster at all; when sensitivity clusters
    # exist but none has a score, the condition is NOT verifiable -> not satisfied (no sensitivity evidence, see n_sens_total above)
    if n_sens_total == 0:
        sens_ok = True
    elif len(sens_clusters) == 0:
        sens_ok = False
    else:
        sens_ok = (math.isnan(ev["frac_sens_neg"]) or ev["frac_sens_neg"] <= 0.5)
    pos_ok = (ev["frac_pos_on_and_off"] >= FRAC and mf_on >= FRAC and not terminal and fam_pos_ok and pair_ok and sens_ok)
    ev["check_pos"] = (f"frac_pos_on_and_off={ev['frac_pos_on_and_off']:.2f}>={FRAC}:{ev['frac_pos_on_and_off'] >= FRAC}; "
                       f"modal_top={mk_on}@{mf_on:.2f}>={FRAC}:{mf_on >= FRAC}; not_terminus:{not terminal}; "
                       f"each_family>={FAM_FRAC}:{fam_pos_ok}; pair_agreement:{pair_ok}; sensitivity_not_mostly_negative:{sens_ok}"
                       + (f" [sensitivity block NOT EVALUABLE: {n_sens_missing}/{n_sens_total} non-main clusters unscored, {SENS_SKIP_REASON}]"
                          if (n_sens_total and not sens_clusters) else ""))
    if pos_ok:
        ev["reason"] = "all class-1 conditions of ph_mechanism_rule_v2 met: " + ev["check_pos"]
        return "positive_multisource", ev
    # ---- class 3
    fam_neg_ok = all(ev[f"fam_{f}_frac_neg"] >= FAM_FRAC for f in fam_members)
    neg_ok = (ev["frac_neg_on_and_off"] >= FRAC and fam_neg_ok)
    ev["check_neg"] = f"frac_neg_on_and_off={ev['frac_neg_on_and_off']:.2f}>={FRAC}:{ev['frac_neg_on_and_off'] >= FRAC}; each_family>={FAM_FRAC}:{fam_neg_ok}"
    if neg_ok:
        ev["reason"] = "class-3 conditions met: " + ev["check_neg"]
        return "negative_persistent", ev
    ev["reason"] = "neither class 1 nor class 3: " + ev["check_pos"] + " || " + ev["check_neg"]
    return "unstable_or_unresolved", ev


# ---------------------------------------------------------------------------------------------------------------- rule v1 (as executed) for the sensitivity table
def rule_v1(confs, dead=DEAD, frac=FRAC, min_conf=LEGACY_MIN_CONF, min_relaxed=LEGACY_MIN_RELAXED):
    """ph_mechanism_rule_v1 EXACTLY as executed by ph_multiconf.py / ph_multiconf_v2x.py (one row per FILE, sha256 dedup, cap 8).
    confs: dicts with relaxed(bool), source, P_on, P_off, top_on, top_off."""
    n = len(confs)
    nrel = sum(1 for c in confs if c["relaxed"])
    if n < min_conf or nrel < min_relaxed:
        return "unresolved", dict(n=n, n_relaxed=nrel, reason=f"fewer than {min_conf} conformers or {min_relaxed} relaxed ones")
    con = np.array([cls(c["P_on"], dead) for c in confs])
    cof = np.array([cls(c["P_off"], dead) for c in confs])
    rel = np.array([bool(c["relaxed"]) for c in confs])

    def fr(a, v, mask=None):
        a = a if mask is None else a[mask]
        return float((a == v).mean()) if len(a) else float("nan")

    def modal(key):
        cnt = {}
        for c in confs:
            if c.get(key):
                cnt[c[key]] = cnt.get(c[key], 0) + 1
        if not cnt:
            return None, 0.0
        k = max(cnt.items(), key=lambda kv: kv[1])
        return k[0], k[1] / n

    mk_on, mf_on = modal("top_on")
    mk_off, mf_off = modal("top_off")
    ev = dict(n=n, n_relaxed=nrel, frac_pos_on=fr(con, 1), frac_pos_off=fr(cof, 1), frac_neg_on=fr(con, -1), frac_neg_off=fr(cof, -1),
              frac_pos_on_relaxed=fr(con, 1, rel), frac_pos_off_relaxed=fr(cof, 1, rel), frac_neg_on_relaxed=fr(con, -1, rel),
              frac_neg_off_relaxed=fr(cof, -1, rel), modal_top_on=mk_on, modal_top_on_frac=mf_on, modal_top_off=mk_off, modal_top_off_frac=mf_off)
    terminal = lambda k: k is not None and (k.endswith("Nterm") or k.endswith("Cterm"))
    pos_ok = (ev["frac_pos_on"] >= frac and ev["frac_pos_on_relaxed"] >= frac and mf_on >= frac and not terminal(mk_on)
              and ev["frac_pos_off"] >= frac and ev["frac_pos_off_relaxed"] >= frac and mf_off >= frac and mk_off == mk_on)
    neg_ok = (ev["frac_neg_on"] >= frac and ev["frac_neg_on_relaxed"] >= frac and ev["frac_neg_off"] >= frac and ev["frac_neg_off_relaxed"] >= frac)
    if pos_ok:
        return "consistent_positive_site_mechanism", ev
    if neg_ok:
        return "consistent_negative", ev
    by = {}
    for c in confs:
        by.setdefault(c["source"], {})["rel" if c["relaxed"] else "orig"] = c
    prs = [(v["orig"], v["rel"]) for v in by.values() if "orig" in v and "rel" in v]
    pair_diff = float(np.mean([cls(x["P_on"], dead) != cls(y["P_on"], dead) for x, y in prs])) if prs else 0.0
    onoff = float((con != cof).mean())
    both = (np.any(con == 1) and np.any(con == -1)) or (np.any(cof == 1) and np.any(cof == -1))
    ev.update(frac_class_differs_on_vs_off=onoff, frac_pairs_class_differs_orig_vs_relaxed=pair_diff, n_pairs=len(prs), has_pos_and_neg=bool(both))
    if both or onoff >= 0.25 or pair_diff >= 0.25:
        return "sign_unstable", ev
    ev["reason"] = "no consistent sign / site mechanism and no sign flips"
    return "unresolved", ev


# ---------------------------------------------------------------------------------------------------------------- atomic IO
def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_tsv_atomic(path, df, merge_key=None, merge_ids=None, build_id=None, crash_after_temp=False):
    """Write df to `path` with temp + os.replace.  With merge_key/merge_ids, only the rows of those ids are replaced and every other row is kept
    (verified by re-reading).  crash_after_temp simulates a crash between writing the temp file and os.replace (atomic-write test)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = df.copy()
    if build_id is not None:
        df["build_id"] = build_id
    if merge_key and merge_ids is not None and os.path.exists(path):
        old = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        keep = old[~old[merge_key].isin(list(merge_ids))] if merge_key in old.columns else old
        # None / NaN must become "" (as to_csv would write them), never the string "None"
        new_str = df.where(df.notna(), "").astype(str).replace({"None": "", "nan": ""})
        new = pd.concat([keep, new_str], ignore_index=True, sort=False)
        n_kept, n_new = len(keep), len(df)
        df = new
    else:
        n_kept, n_new = 0, len(df)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp_" + os.path.basename(path) + ".", suffix=".tsv")
    with os.fdopen(fd, "w") as fh:
        df.to_csv(fh, sep="\t", index=False)
        fh.flush()
        os.fsync(fh.fileno())
    if crash_after_temp:
        raise RuntimeError(f"simulated crash after writing {tmp} (published table untouched)")
    os.replace(tmp, path)
    if merge_key and merge_ids is not None:
        back = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        if len(back) != len(df):
            raise RuntimeError(f"merge verification failed for {path}: {len(back)} rows read back, {len(df)} written")
    return dict(path=path, n_rows=len(df), n_kept=n_kept, n_new=n_new)


def read_list(path):
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    for c in ("scored", "Q_main", "main_eligible", "pose_ok"):
        if c in df.columns:
            df[c] = df[c].map(lambda x: str(x).strip() in ("True", "true", "1"))
    return df.to_dict("records")


# ---------------------------------------------------------------------------------------------------------------- summarize
def new_build_id(name):
    return f"r1b_{name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{protocol_hash_short()[:8]}"


def score_rows(rows, log=print):
    """Attach P_on/P_off/top sites/site decomposition to every scored row from the v3 cache.  Rows with no cache entry get P=None and a reason."""
    out = []
    for r in rows:
        if not r.get("scored") or not r.get("structure"):
            out.append(dict(r, P_on=None, P_off=None, cache_status="not_scored"))
            continue
        p = os.path.join(PROJ, r["structure"])
        if not os.path.exists(p):
            out.append(dict(r, P_on=None, P_off=None, cache_status="structure_file_missing"))
            continue
        sha = sha256_file(p)                                      # always re-hashed: a stale sha in the list must never silently read a foreign score
        if r.get("structure_sha256") and r["structure_sha256"] != sha:
            r = dict(r, structure_sha256=sha, reason=(r.get("reason", "") + "|sha_changed_since_collect"))
        don, doff = load_cache(sha, "on"), load_cache(sha, "off")
        if don is None or doff is None:
            out.append(dict(r, P_on=None, P_off=None, cache_status=f"missing_cache(on={don is not None},off={doff is not None},protocol={protocol_hash_short()})"))
            continue
        ton, toff = p_table(don), p_table(doff)
        son, soff = summarize_sites(ton), summarize_sites(toff)
        chk_on = abs(sum(x["ddg_in_P"] for x in ton) - son["P"])
        chk_off = abs(sum(x["ddg_in_P"] for x in toff) - soff["P"])
        out.append(dict(r, P_on=round(son["P"], 6), P_off=round(soff["P"], 6), top_on=son["top_pos_key"], top_off=soff["top_pos_key"],
                        top_ddg_on=round(son["top_pos_ddg"], 4), top_ddg_off=round(soff["top_pos_ddg"], 4),
                        top_neg_on=son["top_neg_key"], top_neg_ddg_on=round(son["top_neg_ddg"], 4),
                        class_on=cls(son["P"]), class_off=cls(soff["P"]), n_in_shell_on=son["n_in_shell"],
                        P_sum_check_on=round(chk_on, 9), P_sum_check_off=round(chk_off, 9),
                        P_sum_check=bool(chk_on < 1e-6 and chk_off < 1e-6), cache_status="ok", _sites=dict(on=ton, off=toff)))
    return out


def cmd_summarize(a):
    rows = read_list(a.list)
    build_id = a.build_id or new_build_id(a.name)
    scored = score_rows(rows)
    legacy_scored = score_rows([r for r in read_list(a.legacy_list) if r.get("scored")]) if a.legacy_list else []
    ids = sorted({r["design_id"] for r in rows})
    cl_rows, site_rows, mech_rows, pair_rows, noise_rows, sens_rows = [], [], [], [], [], []
    n_sumfail = 0
    for d in ids:
        mine = [r for r in scored if r["design_id"] == d]
        have = [r for r in mine if r.get("cache_status") == "ok"]
        # every cluster of this design that EXISTS in the list (scored or not) and whether it is main-eligible / was skipped by SENS_SKIP_REASON
        cl_exists, cl_main, cl_skipped = {}, {}, {}
        for r in mine:
            cid = r.get("cluster_id", "")
            if not cid:
                continue
            cl_exists[cid] = True
            cl_main[cid] = cl_main.get(cid, False) or bool(r.get("main_eligible"))
            if str(r.get("sensitivity_not_computed", "")).strip().lower() in ("true", "1", "yes"):
                cl_skipped[cid] = str(r.get("sensitivity_not_computed_reason", "") or SENS_SKIP_REASON)
        n_sens_total_design = sum(1 for cid in cl_exists if not cl_main.get(cid))
        n_sens_skipped_design = len(cl_skipped)
        sens_skip_reasons = ";".join(sorted(set(cl_skipped.values())))
        for r in have:
            if not r["P_sum_check"]:
                n_sumfail += 1
        # ---------- one row per cluster
        clusters, by_cl = [], {}
        for r in have:
            by_cl.setdefault(r.get("cluster_id", ""), []).append(r)
        for cid, lst in sorted(by_cl.items()):
            prim = [x for x in lst if x["role"] == "primary"] or [x for x in lst if x["role"] == "sensitivity"] or lst
            p0 = prim[0]
            paired = [x for x in lst if x["role"] == "paired"]
            pr = paired[0] if paired else None
            fams = [f for f in (p0.get("cluster_families", "") or "").split(",") if f]
            c = dict(design_id=d, cluster_id=cid, family=",".join(fams), members=p0.get("cluster_members", ""),
                     n_members=len([m for m in (p0.get("cluster_members", "") or "").split(";") if m]),
                     primary_source=p0["source"], primary_structure=p0["structure"], primary_prep=p0["prep"], prep=p0["prep"],
                     merged_rule_a_only=p0.get("merged_rule_a_only", ""), n_merged_rule_a_only=p0.get("n_merged_rule_a_only", 0),
                     sensitivity_not_computed=str(p0.get("sensitivity_not_computed", "")).strip().lower() in ("true", "1", "yes"),
                     sensitivity_not_computed_reason=p0.get("sensitivity_not_computed_reason", ""),
                     paired_structure=(pr["structure"] if pr else ""), main_eligible=bool(p0.get("main_eligible")),
                     why_not_main=p0.get("why_not_main", ""), P_on=p0["P_on"], P_off=p0["P_off"],
                     P_on_paired=(pr["P_on"] if pr else None), P_off_paired=(pr["P_off"] if pr else None),
                     class_on=p0["class_on"], class_off=p0["class_off"], top_site_on=p0["top_on"], top_site_off=p0["top_off"],
                     run_identity=f"seq={p0.get('design_seq_sha256','')[:12]};struct={p0.get('structure_sha256','')[:12]};pred={p0['tool']};model={p0.get('model','')};"
                                  f"seed={p0.get('seed','')};prep={p0['prep']};relax={p0.get('relax_protocol','')};protocol={protocol_hash_short()}",
                     build_id=build_id, families_list=fams, P_sum_check=bool(p0["P_sum_check"]), cq_impl=p0.get("cq_impl", ""), ci_impl=p0.get("ci_impl", ""),
                     primary_role=p0["role"], prep_is_rebuilt=p0["prep"].startswith("boltz_target_rebuilt"))
            clusters.append(c)
            cl_rows.append({k: v for k, v in c.items() if k not in ("families_list",)})
            # ---------- complete site decomposition of the primary (and the paired structure)
            for r in ([p0] + ([pr] if pr else [])):
                for variant in ("on", "off"):
                    for s in r["_sites"][variant]:
                        req = site_is_required(s)
                        if not req:
                            continue
                        site_rows.append(dict(design_id=d, cluster_id=cid, termini=variant, key=s["key"], side=s["side"], resname=s["resname"],
                                              resnum=s["resnum"], pka_free=round(s["pka_free"], 4), pka_bound=round(s["pka_bound"], 4),
                                              delta_pka=round(s["delta_pka"], 4), min_dist_A=(round(s["min_dist_A"], 3) if s["min_dist_A"] is not None else None),
                                              in_shell=bool(s["in_shell"]), ddg_site=round(s["ddg_site"], 6), ddg_in_P=round(s["ddg_in_P"], 6),
                                              group=s["group"], chain=s["chain"], required=req, structure=r["structure"], prep=r["prep"], role=r["role"],
                                              P_sum_check=bool(r["P_sum_check"]), build_id=build_id))
        main = [c for c in clusters if c["main_eligible"]]
        sens = [c for c in clusters if not c["main_eligible"]]
        mk = lambda c: dict(P_on=c["P_on"], P_off=c["P_off"], top_on=c["top_site_on"], top_off=c["top_site_off"], families=c["families_list"])
        # ---------- paired sensitivity: the two structure preparations of the SAME prediction inside one cluster (original vs its restrained-relaxed version,
        # or the rebuilt-target structure vs its relaxed version).  One pair per cluster = the cluster's primary vs its paired structure (selection_rules_v4
        # section 2: original and relaxed belong to the same cluster and are a paired sensitivity check, not two conformers).
        pairs = []
        for c in clusters:
            lst = by_cl[c["cluster_id"]]
            pa = next((x for x in lst if x["structure"] == c["primary_structure"]), None)
            pb = next((x for x in lst if x["role"] == "paired"), None)
            if pa is None or pb is None:
                continue
            pairs.append((pa["class_on"], pb["class_on"]))
            pair_rows.append(dict(design_id=d, cluster_id=c["cluster_id"], source=pa["source"], prep_a=pa["prep"], prep_b=pb["prep"],
                                  role_a=pa["role"], role_b=pb["role"],
                                  P_on_a=pa["P_on"], P_on_b=pb["P_on"], dP_on=round(pb["P_on"] - pa["P_on"], 4),
                                  P_off_a=pa["P_off"], P_off_b=pb["P_off"], dP_off=round(pb["P_off"] - pa["P_off"], 4),
                                  class_a=pa["class_on"], class_b=pb["class_on"], sign_changed=bool(pa["class_on"] != pb["class_on"]),
                                  top_a=pa["top_on"], top_b=pb["top_on"], pose_status_a=pa.get("pose_status", ""),
                                  pose_status_b=pb.get("pose_status", ""), Q_main_a=bool(pa.get("Q_main")), Q_main_b=bool(pb.get("Q_main")),
                                  main_eligible=bool(c["main_eligible"]), build_id=build_id))
        state, ev = rule_v2([mk(c) for c in main], [mk(c) for c in sens], pairs, n_sens_total=n_sens_total_design)
        # pre-registered sensitivity result of rules v4 section 2: rule v2 excluding the rebuilt-Boltz clusters
        main_nr = [c for c in main if not c["prep_is_rebuilt"]]
        st_nr, _ = rule_v2([mk(c) for c in main_nr], [mk(c) for c in sens], pairs, n_sens_total=n_sens_total_design)
        mech_rows.append(dict(design_id=d, state=state, reason=ev.get("reason", ""), insufficient_evidence=bool(ev["insufficient_evidence"]),
                              leaning=ev.get("leaning", ""), n_clusters=len(clusters), n_main=len(main), n_families_main=ev["n_families_main"],
                              frac_pos_on=_r(ev.get("frac_pos_on")), frac_pos_off=_r(ev.get("frac_pos_off")), frac_neg_on=_r(ev.get("frac_neg_on")),
                              frac_neg_off=_r(ev.get("frac_neg_off")), fam_af2_frac_pos=_r(ev.get("fam_af2_frac_pos")),
                              fam_boltz_frac_pos=_r(ev.get("fam_boltz2_frac_pos")), modal_top_site=ev.get("modal_top_site"),
                              modal_top_frac=_r(ev.get("modal_top_frac")), pair_class_agreement=_r(ev.get("pair_class_agreement")),
                              sensitivity_state=st_nr, P_off_median_main=ev.get("P_off_median_main"), P_off_q25_main=ev.get("P_off_q25_main"),
                              P_on_median_main=ev.get("P_on_median_main"), rule_version=RULE_VERSION, build_id=build_id,
                              families_main=ev.get("families_main", ""), frac_sens_neg=_r(ev.get("frac_sens_neg")),
                              fam_af2_frac_neg=_r(ev.get("fam_af2_frac_neg")), fam_boltz_frac_neg=_r(ev.get("fam_boltz2_frac_neg")),
                              n_sensitivity=len(sens), n_sensitivity_total=n_sens_total_design,
                              n_sensitivity_not_computed=n_sens_skipped_design,
                              sensitivity_not_computed_reason=sens_skip_reasons,
                              sensitivity_block_evaluable=bool(ev.get("sensitivity_block_evaluable")),
                              n_pairs=ev.get("n_pairs"), P_sum_check_all=bool(all(r["P_sum_check"] for r in have)) if have else False,
                              note="computational evidence class (uncalibrated PROPKA linkage proxy); NOT an experimental pass label"))
        # ---------- noise floor
        sd_off = float(np.std([c["P_off"] for c in main], ddof=1)) if len(main) >= 2 else float("nan")
        sd_on = float(np.std([c["P_on"] for c in main], ddof=1)) if len(main) >= 2 else float("nan")
        # technical duplicates = two members of the SAME cluster that differ only by an inert seed (ICC rule (a)); compared at identical preparation
        td = []
        for cid, lst in by_cl.items():
            for prep in sorted({x["prep"] for x in lst}):
                grp = [x for x in lst if x["prep"] == prep]
                for i in range(len(grp)):
                    for j in range(i + 1, len(grp)):
                        if grp[i].get("is_technical_duplicate_of") == grp[j]["source"] or grp[j].get("is_technical_duplicate_of") == grp[i]["source"]:
                            td.append(dict(a=grp[i]["source"], b=grp[j]["source"], prep=prep, dP_on=abs(grp[i]["P_on"] - grp[j]["P_on"]),
                                           dP_off=abs(grp[i]["P_off"] - grp[j]["P_off"])))
        tdmax = max([max(t["dP_on"], t["dP_off"]) for t in td], default=float("nan"))
        nf = max([x for x in (sd_off, tdmax) if not math.isnan(x)], default=float("nan"))
        noise_rows.append(dict(design_id=d, n_main=len(main), sd_P_off_main=_r(sd_off), sd_P_on_main=_r(sd_on), n_technical_duplicate_pairs=len(td),
                               max_abs_dP_technical_duplicates=_r(tdmax), noise_floor=_r(nf),
                               technical_duplicate_pairs=";".join(f"{t['a']}~{t['b']}[{t['prep']}]:dP_on={t['dP_on']:.3f},dP_off={t['dP_off']:.3f}" for t in td),
                               P_off_main_values=";".join(f"{c['P_off']:+.3f}" for c in main), build_id=build_id,
                               note="noise floor = max(SD of P_off over independent main clusters, largest |dP| between technical duplicates)"))
        # ---------- rule sensitivity
        lrows = [r for r in legacy_scored if r["design_id"] == d and r.get("cache_status") == "ok"] or None
        sens_rows.append(sensitivity_row(d, scored, clusters, main, sens, pairs, mk, build_id, legacy_rows=lrows,
                                         n_sens_total=n_sens_total_design, n_sens_skipped=n_sens_skipped_design,
                                         sens_skip_reason=sens_skip_reasons))
    # ---------------------------------------------------------------- PRE-WRITE GUARD (added 2026-10-10 after the --export bug)
    # A design that HAS scored structures must produce cluster rows.  If it does not, something upstream is broken (e.g. only the termini-on
    # PROPKA variant is cached, so score_rows reports missing_cache and every cluster of that design is silently dropped).  Abort BEFORE any
    # table is written, so the published tables keep their previous, self-consistent content.
    cl_designs = {r["design_id"] for r in cl_rows}
    broken = []
    for d in ids:
        mine = [r for r in scored if r["design_id"] == d]
        n_sc = sum(1 for r in mine if r.get("scored"))
        n_ok = sum(1 for r in mine if r.get("cache_status") == "ok")
        if n_sc and d not in cl_designs:
            st = {}
            for r in mine:
                if r.get("scored"):
                    st[str(r.get("cache_status"))] = st.get(str(r.get("cache_status")), 0) + 1
            broken.append(f"{d}: {n_sc} scored structures, {n_ok} with a usable cache, 0 cluster rows; cache_status={st}")
    if broken:
        raise RuntimeError("summarize aborted, nothing published: %d design(s) have scored structures but produced no cluster row:\n  "
                           % len(broken) + "\n  ".join(broken[:12])
                           + "\n(most likely cause: a PROPKA variant is missing from the cache for these structures - run "
                             "`ph_multiconf_v3.py run --list <list> --variants on,off` and summarize again)")
    outs = []
    kw = dict(merge_key="design_id", merge_ids=ids) if a.merge else {}
    outs.append(write_tsv_atomic(f"{PROJ}/tables/ph_clusters_v3.tsv", pd.DataFrame(cl_rows), build_id=build_id, **kw))
    outs.append(write_tsv_atomic(f"{PROJ}/tables/ph_mechanism_v3.tsv", pd.DataFrame(mech_rows), build_id=build_id, **kw))
    outs.append(write_tsv_atomic(f"{PROJ}/tables/ph_sites_v3.tsv", pd.DataFrame(site_rows), build_id=build_id, **kw))
    outs.append(write_tsv_atomic(f"{PROJ}/tables/ph_multiconf_pairs_v3.tsv", pd.DataFrame(pair_rows), build_id=build_id, **kw))
    outs.append(write_tsv_atomic(f"{PROJ}/tables/ph_noise_floor_v3.tsv", pd.DataFrame(noise_rows), build_id=build_id, **kw))
    outs.append(write_tsv_atomic(f"{PROJ}/tables/ph_rule_sensitivity_v3.tsv", pd.DataFrame(sens_rows), build_id=build_id, **kw))
    # ---------------------------------------------------------------- POST-WRITE VERIFICATION of the six published tables
    # per-design tables must hold exactly the same design set; the per-cluster tables must hold exactly the designs that have >= 1 scored cluster
    per_design = ["ph_mechanism_v3.tsv", "ph_noise_floor_v3.tsv", "ph_rule_sensitivity_v3.tsv"]
    per_cluster = ["ph_clusters_v3.tsv", "ph_sites_v3.tsv", "ph_multiconf_pairs_v3.tsv"]
    sets = {}
    for f in per_design + per_cluster:
        fp = f"{PROJ}/tables/{f}"
        try:
            sets[f] = set(pd.read_csv(fp, sep="\t", dtype=str, keep_default_na=False, usecols=["design_id"]).design_id) if os.path.exists(fp) else set()
        except Exception as e:
            sets[f] = set()
            print(f"WARNING: could not re-read {f} for verification: {e}")
    problems = []
    ref = sets[per_design[0]]
    for f in per_design[1:]:
        if sets[f] != ref:
            problems.append(f"{f} design set differs from {per_design[0]}: "
                            f"+{sorted(sets[f] - ref)[:6]} -{sorted(ref - sets[f])[:6]}")
    for f in per_cluster[1:]:
        if sets[f] != sets[per_cluster[0]]:
            problems.append(f"{f} design set differs from {per_cluster[0]}: "
                            f"+{sorted(sets[f] - sets[per_cluster[0]])[:6]} -{sorted(sets[per_cluster[0]] - sets[f])[:6]}")
    extra = sets[per_cluster[0]] - ref
    if extra:
        problems.append(f"ph_clusters_v3.tsv has designs that the per-design tables do not: {sorted(extra)[:6]}")
    missing_cl = sorted(d for d in ids if d in ref and d not in sets[per_cluster[0]])
    verification = dict(per_design_designs=len(ref), per_cluster_designs=len(sets[per_cluster[0]]),
                        designs_without_cluster_rows=missing_cl,
                        tables={f: len(v) for f, v in sets.items()}, problems=problems,
                        status=("OK" if not problems else "INCONSISTENT"))
    if problems:
        print("TABLE VERIFICATION FAILED:\n  " + "\n  ".join(problems))
    else:
        print(f"table verification OK: {len(ref)} designs in the three per-design tables, "
              f"{len(sets[per_cluster[0]])} in the three per-cluster tables; "
              f"{len(missing_cl)} design(s) legitimately have no scored cluster ({missing_cl[:6]})")
    manifest = dict(build_id=build_id, utc=utc(), name=a.name, list=os.path.relpath(a.list, PROJ), list_sha256=sha256_file(a.list),
                    table_verification=verification,
                    n_designs=len(ids), n_structures=len(rows), n_scored=sum(1 for r in rows if r.get("scored")),
                    n_cache_ok=sum(1 for r in scored if r.get("cache_status") == "ok"),
                    n_cache_missing=sum(1 for r in scored if str(r.get("cache_status", "")).startswith("missing_cache")),
                    n_P_sum_check_failures=n_sumfail, protocol_hash=protocol_hash(), protocol_hash_short=protocol_hash_short(),
                    protocol_blob=protocol_blob(), rule_version=RULE_VERSION, code_version=CODE_VERSION, merge=bool(a.merge),
                    cq_impl=cq_module()[0], ci_impl=ci_module()[0], outputs=outs,
                    legacy_list=(os.path.relpath(a.legacy_list, PROJ) if a.legacy_list else ""),
                    legacy_list_sha256=(sha256_file(a.legacy_list) if a.legacy_list and os.path.exists(a.legacy_list) else ""),
                    states=pd.DataFrame(mech_rows).state.value_counts().to_dict() if mech_rows else {})
    write_json_atomic(f"{V3}/builds/{build_id}.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "protocol_blob"}, indent=1, default=str))
    return manifest


def _r(x, nd=4):
    if x is None:
        return None
    try:
        return None if (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)
    except (TypeError, ValueError):
        return x


def legacy_confs(scored_rows):
    """(all rows, rows without the AF2 seed reruns) in the shape rule_v1 expects."""
    def conv(r):
        return dict(relaxed=(r["prep"] != "original"), source=r["source"], P_on=r["P_on"], P_off=r["P_off"], top_on=r["top_on"], top_off=r["top_off"])
    allc = [conv(r) for r in scored_rows]
    keep = [conv(r) for r in scored_rows if not (r["tool"] == "af2" and str(r.get("seed", "0")) not in ("0", "", "nan"))]
    return allc, keep


def cmd_legacy_check(a):
    """VALIDATION (i) + (ii): run rule v1 on the LEGACY collection (sha256 dedup, fixed order, cap 8) and compare with the stored labels in
    tables/ph_mechanism.tsv (22 designs) and tables/ph_mechanism_v2x.tsv (83 designs); then repeat without the AF2 seed reruns (the review's test)."""
    rows = score_rows([r for r in read_list(a.list) if r.get("scored")])
    stored = {}
    for p, tag in ((f"{PROJ}/tables/ph_mechanism.tsv", "ph_mechanism.tsv"), (f"{PROJ}/tables/ph_mechanism_v2x.tsv", "ph_mechanism_v2x.tsv")):
        if os.path.exists(p):
            for r in pd.read_csv(p, sep="\t", dtype=str).to_dict("records"):
                stored[r["design_id"]] = (r["state"], tag)
    out = []
    for d in sorted({r["design_id"] for r in rows}):
        mine = [r for r in rows if r["design_id"] == d and r.get("cache_status") == "ok"]
        miss = [r for r in rows if r["design_id"] == d and r.get("cache_status") != "ok"]
        allc, keep = legacy_confs(mine)
        st, ev = rule_v1(allc) if allc else ("unresolved", dict(n=0, n_relaxed=0))
        st2, ev2 = rule_v1(keep) if keep else ("unresolved", dict(n=0, n_relaxed=0))
        sv, src = stored.get(d, ("", ""))
        out.append(dict(design_id=d, n_legacy_rows=len(allc), n_relaxed=ev.get("n_relaxed"), n_missing_cache=len(miss),
                        state_recomputed_v1=st, state_stored_v1=sv, stored_table=src, agrees=bool(st == sv),
                        frac_pos_on=_r(ev.get("frac_pos_on")), frac_pos_off=_r(ev.get("frac_pos_off")),
                        modal_top_on=ev.get("modal_top_on"), modal_top_on_frac=_r(ev.get("modal_top_on_frac")),
                        modal_top_off_frac=_r(ev.get("modal_top_off_frac")),
                        state_v1_without_af2_seed_reruns=st2, n_rows_without_af2_reruns=len(keep),
                        frac_pos_on_without=_r(ev2.get("frac_pos_on")), frac_pos_off_without=_r(ev2.get("frac_pos_off")),
                        modal_top_on_frac_without=_r(ev2.get("modal_top_on_frac")),
                        changed_by_removing_af2_reruns=bool(st != st2), rule_version="ph_mechanism_rule_v1", utc=utc()))
    df = pd.DataFrame(out)
    write_tsv_atomic(a.out, df)
    n = len(df)
    agree = int(df.agrees.sum())
    print(f"legacy regression: {agree}/{n} designs reproduce the stored rule-v1 label -> {a.out}")
    if agree < n:
        print(df[~df.agrees][["design_id", "n_legacy_rows", "n_missing_cache", "state_recomputed_v1", "state_stored_v1", "stored_table"]].to_string())
    print("state counts recomputed:", df.state_recomputed_v1.value_counts().to_dict())
    print("state counts stored   :", df.state_stored_v1.value_counts().to_dict())
    print("without AF2 seed reruns:", df.state_v1_without_af2_seed_reruns.value_counts().to_dict())
    ch = df[df.changed_by_removing_af2_reruns]
    print(f"{len(ch)} designs change label when the AF2 seed reruns are removed")
    if len(ch):
        print(ch[["design_id", "state_recomputed_v1", "state_v1_without_af2_seed_reruns", "n_legacy_rows", "n_rows_without_af2_reruns",
                  "modal_top_on_frac", "modal_top_on_frac_without", "frac_pos_off", "frac_pos_off_without"]].to_string())
    return df


def sensitivity_row(d, scored, clusters, main, sens, pairs, mk, build_id, legacy_rows=None, n_sens_total=None, n_sens_skipped=0,
                    sens_skip_reason=""):
    """state of one design under the seven pre-registered variants of the rule."""
    have = [r for r in scored if r["design_id"] == d and r.get("cache_status") == "ok"]
    # (1) rule v1 as executed (legacy collection: one row per FILE, fixed order, cap 8, sha256 dedup) and
    # (2) rule v1 without the AF2 seed reruns and their relaxed versions (the review's test).
    # When a legacy list is supplied (summarize --legacy-list), the true v1 collection is used; otherwise the v3 original/relaxed rows stand in for it.
    src = legacy_rows if legacy_rows else [r for r in have if r["prep"] in ("original", "relaxed")]
    legacy, nodup = legacy_confs(src)
    s_v1 = rule_v1(legacy)[0] if legacy else "unresolved"
    s_v1_nodup = rule_v1(nodup)[0] if nodup else "unresolved"
    # (3)-(7) rule v2 variants
    s_v2 = rule_v2([mk(c) for c in main], [mk(c) for c in sens], pairs, n_sens_total=n_sens_total)[0]
    s_v2_incl = rule_v2([mk(c) for c in clusters], [], pairs, n_sens_total=0)[0]
    s_v2_norb = rule_v2([mk(c) for c in main if not c["prep_is_rebuilt"]], [mk(c) for c in sens], pairs, n_sens_total=n_sens_total)[0]
    af2_main = [c for c in main if "af2" in c["families_list"]]
    bz_main = [c for c in main if "boltz2" in c["families_list"]]
    s_af2 = rule_v2([mk(c) for c in af2_main], [], pairs)[0]
    s_bz = rule_v2([mk(c) for c in bz_main], [], pairs)[0]
    # AF2-only / Boltz-only over ALL clusters: with at most 2 AF2 clusters per design the main-only single-family variants are always
    # insufficient_evidence by construction, so the informative comparison uses every cluster of that family (quality gate off).
    af2_all = [c for c in clusters if "af2" in c["families_list"]]
    bz_all = [c for c in clusters if "boltz2" in c["families_list"]]
    s_af2_all = rule_v2([mk(c) for c in af2_all], [], pairs)[0]
    s_bz_all = rule_v2([mk(c) for c in bz_all], [], pairs)[0]
    return dict(design_id=d, state_v1_legacy_as_executed=s_v1, n_v1_rows=len(legacy),
                state_v1_without_af2_seed_reruns=s_v1_nodup, n_v1_rows_without_af2_reruns=len(nodup),
                state_v2_main=s_v2, n_main=len(main), state_v2_incl_sensitivity_block=s_v2_incl, n_all_clusters=len(clusters),
                state_v2_excl_rebuilt_boltz=s_v2_norb, n_main_excl_rebuilt=len([c for c in main if not c["prep_is_rebuilt"]]),
                state_v2_af2_only=s_af2, n_main_af2=len(af2_main), state_v2_boltz_only=s_bz, n_main_boltz=len(bz_main),
                state_v2_af2_only_all_clusters=s_af2_all, n_af2_all=len(af2_all),
                state_v2_boltz_only_all_clusters=s_bz_all, n_boltz_all=len(bz_all),
                n_sensitivity_total=n_sens_total, n_sensitivity_not_computed=n_sens_skipped,
                sensitivity_not_computed_reason=sens_skip_reason,
                sensitivity_block_evaluable=bool((n_sens_total or 0) == 0 or len(sens) > 0),
                rule_version=RULE_VERSION, build_id=build_id)


# ---------------------------------------------------------------------------------------------------------------- CLI
def cmd_collect(a):
    ids = [l.strip() for l in open(a.ids) if l.strip() and not l.startswith("#")]
    rows = collect(ids, legacy=a.legacy_rule)
    df = pd.DataFrame(rows)
    for c in LIST_COLS:
        if c not in df.columns:
            df[c] = ""
    df = df[LIST_COLS + [c for c in df.columns if c not in LIST_COLS]]
    write_tsv_atomic(a.out, df)
    n_sc = int(df.scored.astype(str).isin(["True", "true"]).sum())
    print(f"{len(df)} structure rows / {df.design_id.nunique()} designs -> {a.out}")
    print(f"roles: {df.role.value_counts().to_dict()}; scored={n_sc}; clusters={df[df.cluster_id != ''].cluster_id.nunique()}; "
          f"cq_impl={cq_module()[0]} ci_impl={ci_module()[0]} protocol={protocol_hash_short()}")
    if a.relax_out:
        need, skip = relax_needed(rows, priority_ids=a.priority_ids or None)
        cap = a.relax_capacity if a.relax_capacity and a.relax_capacity > 0 else len(need)
        with open(a.relax_out, "w") as fh:
            for d, s, sp, p in need[:cap]:
                fh.write(f"{d}\t{s}\t{sp}\t{p}\n")
        with open(a.relax_out + ".overflow", "w") as fh:
            for d, s, sp, p in need[cap:]:
                fh.write(f"{d}\t{s}\t{sp}\t{p}\tover_capacity_{cap}\n")
            for d, s, sp, p, why in skip:
                fh.write(f"{d}\t{s}\t{sp}\t{p}\t{why}\n")
        print(f"{len(need)} structures still to relax; {min(cap, len(need))} written to {a.relax_out}, "
              f"{max(0, len(need) - cap)} over capacity and {len(skip)} unrepaired-Boltz skips -> {a.relax_out}.overflow "
              f"(not relaxed in this chain; their clusters stay in the sensitivity block unless the original passes Q_main)")


def rebuild_needed(design_ids, species="human"):
    """(ids_that_need_a_rebuild, per-structure reasons) for R1a's scripts/quality/rebuild_boltz_target.py.

    A Boltz-2 human prediction needs a rebuild if structures_rebuilt/<design>/<source>_<species>_rebuilt.cif is missing, or its JSON sidecar is missing /
    unreadable, or the sidecar's input_boltz_sha256 does not match the current Boltz file.  The rebuild itself was verified to be BYTE-DETERMINISTIC
    (rebuilding tnf_06dac7339ec3/boltz_seed1 again reproduced sha256 bc50dcb111ab...), so re-running it never invalidates an existing relaxation."""
    need, why = [], []
    for p in si.boltz_for(design_ids, (species,)):
        if not p["canonical"] or not os.path.exists(p["path"]):
            continue
        d, s = p["design_id"], p["source"]
        cif = f"{PROJ}/structures_rebuilt/{d}/{s}_{species}_rebuilt.cif"
        js = cif[:-4] + ".json"
        r = ""
        if not os.path.exists(cif):
            r = "no_rebuilt_cif"
        elif not os.path.exists(js):
            r = "no_rebuilt_json"
        else:
            try:
                rec = json.load(open(js))
                if rec.get("status") != "ok":
                    r = f"rebuild_status:{rec.get('status')}"
                elif rec.get("input_boltz_sha256") and rec["input_boltz_sha256"] != sha256_file(p["path"]):
                    r = "input_boltz_sha_changed"
            except Exception as e:
                r = f"rebuilt_json_unreadable:{type(e).__name__}"
        if r:
            need.append(d)
            why.append((d, s, r))
    return sorted(set(need)), why


def cmd_rebuild_plan(a):
    """Which design ids still need R1a's boltz_target_rebuilt (idempotency filter for step (a2) of run_ph_v3.sh)."""
    ids = [l.strip() for l in open(a.ids) if l.strip() and not l.startswith("#")]
    need, why = rebuild_needed(ids, a.species)
    if a.priority_ids and os.path.exists(a.priority_ids):
        pri = [l.strip() for l in open(a.priority_ids) if l.strip() and not l.startswith("#")]
        need = [x for x in pri if x in need] + [x for x in need if x not in pri]
    with open(a.out, "w") as fh:
        for d in need:
            fh.write(d + "\n")
    with open(a.out + ".reasons", "w") as fh:
        for d, s, r in why:
            fh.write(f"{d}\t{s}\t{r}\n")
    print(f"{len(need)} of {len(ids)} designs need boltz_target_rebuilt ({len(why)} structures) -> {a.out}")
    if why:
        from collections import Counter
        print("reasons:", dict(Counter(r for _, _, r in why)))


def relax_needed(rows, priority_ids=None):
    """(design, source, species, path) of every structure of this list whose restrained-relaxed version is missing or stale: the original predictions and
    the rebuilt-target Boltz structures from R1a (label '<source>_rebuilt' so that the two relaxed files never collide).

    Skipped (second return value, with a reason): an UNREPAIRED Boltz-2 original whose target chains are broken.  Restrained relaxation does not repair
    target-chain breaks (reports/independent_review_20261009/REVIEW_ZH.md section 5: the relaxed Boltz seed-1 structures of db5/53fc still have 17 C-N > 1.8 A),
    so such a structure cannot reach Q_main and relaxing it would not change any cluster's main eligibility.  This is a compute decision, not a rule change:
    the cluster stays in the sensitivity block either way, and its rebuilt version IS relaxed."""
    seen, out, skip = set(), [], []
    for r in rows:
        if not r.get("structure"):
            continue
        d, s, prep = r["design_id"], r["source"], r.get("prep", "")
        if prep == "original":
            label = s
        elif prep == "boltz_target_rebuilt":
            label = f"{s}_rebuilt"
        else:
            continue
        if (d, label) in seen:
            continue
        seen.add((d, label))
        cif, rec, why = relaxed_record(d, label)
        if cif and rec.get("input_sha256") == r.get("structure_sha256"):
            continue
        try:
            nbt = int(float(r.get("n_breaks_target") or 0))
        except (TypeError, ValueError):
            nbt = 0
        if prep == "original" and r.get("tool") == "boltz2" and nbt > 0:
            skip.append((d, label, "human", os.path.join(PROJ, r["structure"]), f"unrepaired_boltz_target_breaks={nbt}_relaxation_cannot_repair"))
            continue
        out.append((d, label, "human", os.path.join(PROJ, r["structure"]), prep, str(r.get("seed", "") or "")))
    # ORDER = what gets relaxed first when the array capacity is smaller than the list (relaxation is ~5.6 min/structure and is the bottleneck):
    #   0  AF2 structures (they are the only ones that can make an AF2 cluster main)
    #   1  rebuilt Boltz seeds 1-2 of every design  (2 Boltz main clusters are what n_main >= 4 and the ">= 2 families with >= 2 main clusters" rule need)
    #   2  rebuilt Boltz seeds 3-6
    # and inside each group the designs of --priority-ids first, in the order of that file.
    pri = {}
    if priority_ids and os.path.exists(priority_ids):
        pri = {l.strip(): i for i, l in enumerate(open(priority_ids)) if l.strip() and not l.startswith("#")}

    def key(t):
        d, label, sp, p, prep, seed = t
        try:
            sk = int(seed)
        except ValueError:
            sk = 9
        grp = 0 if prep == "original" and not label.endswith("_rebuilt") else (1 if sk <= 2 else 2)
        return (grp, pri.get(d, len(pri) + 1), d, label)

    out.sort(key=key)
    return [t[:4] for t in out], skip


def cmd_run(a):
    rows = [r for r in read_list(a.list) if r.get("scored") and r.get("structure")]
    designs = sorted({r["design_id"] for r in rows})
    if a.stride and a.stride > 1:
        mine = {d for i, d in enumerate(designs) if i % a.stride == a.task_id}
        rows = [r for r in rows if r["design_id"] in mine]
    elif a.chunk:
        mine = set(designs[a.task_id * a.chunk:(a.task_id + 1) * a.chunk])
        rows = [r for r in rows if r["design_id"] in mine]
    if a.reuse_v2x:
        migrate_v2x(rows)
    run_structures(rows, tuple(a.variants.split(",")) if a.variants else (), a.nproc, legacy_variant=a.legacy_variant)


def cmd_selftest(a):
    import test_ph_multiconf_v3 as t
    sys.exit(t.main())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--ids", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--legacy-rule", action="store_true")
    c.add_argument("--name", default="v3")
    c.add_argument("--relax-out", default="")
    c.add_argument("--relax-capacity", type=int, default=0, help="max rows written to --relax-out; the rest go to <relax-out>.overflow")
    c.add_argument("--priority-ids", default="", help="file of design ids that are relaxed first inside each priority group")
    r = sub.add_parser("run")
    r.add_argument("--list", required=True)
    r.add_argument("--task-id", type=int, default=0)
    r.add_argument("--chunk", type=int, default=0, help="designs per task (0 = all)")
    r.add_argument("--stride", type=int, default=0, help="round-robin over designs: task i takes designs with index %% stride == i")
    r.add_argument("--nproc", type=int, default=4)
    r.add_argument("--variants", default="on,off")
    r.add_argument("--legacy-variant", action="store_true", help="also compute the 'legacy' termini protocol (N+ only) for original structures")
    r.add_argument("--reuse-v2x", action="store_true", help="migrate verified v2x cache entries to v3 keys before computing")
    v = sub.add_parser("cache-verify")
    v.add_argument("--list", required=True)
    v.add_argument("--n", type=int, default=5)
    v.add_argument("--nproc", type=int, default=4)
    s = sub.add_parser("summarize")
    s.add_argument("--list", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--merge", action="store_true")
    s.add_argument("--build-id", default="")
    s.add_argument("--legacy-list", default="", help="structure list from `collect --legacy-rule`: the v1 columns of ph_rule_sensitivity_v3.tsv are then computed on the true v1 collection")
    rb = sub.add_parser("rebuild-plan")
    rb.add_argument("--ids", required=True)
    rb.add_argument("--out", required=True)
    rb.add_argument("--species", default="human")
    rb.add_argument("--priority-ids", default="")
    lg = sub.add_parser("legacy-check")
    lg.add_argument("--list", required=True)
    lg.add_argument("--out", default=f"{V3}/legacy_regression.tsv")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"collect": cmd_collect, "run": cmd_run, "cache-verify": cmd_cache_verify, "summarize": cmd_summarize,
     "legacy-check": cmd_legacy_check, "rebuild-plan": cmd_rebuild_plan, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()

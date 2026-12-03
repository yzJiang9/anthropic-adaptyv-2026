#!/usr/bin/env python
"""coordinate_quality.py - physical coordinate quality (Q_main) and pose consistency for binder + TNF-trimer complexes.

Written for selection rules v4 section 2 (reports/selection_rules_v4.md) after the independent review of 2026-10-09 found that
'pose kept after restrained relaxation' had been used as if it meant 'physical quality OK'.  This module keeps the two apart:
PHYSICAL QUALITY (Q_main) and POSE CONSISTENCY (pose_ok) are separate columns and are never combined into one score here.

NO NEW THRESHOLDS ARE DEFINED HERE.  Everything is taken from the existing project code:
  * scripts/quality/structure_quality.py : CN_BREAK = 1.80 A, element-aware clash rule (Bondi radii, overlap > 0.40 A for a pair
    with at least one C/S, N/O...N/O pairs tolerated down to 2.50 A, S-S < 2.30 A = disulfide), heavy-atom templates of the 20
    standard residues (OXT deliberately not counted).  analyze_structure() is CALLED, not copied.
  * scripts/quality/ph_multiconf_v2x.py  : SHELL_A = 6.0 A, the P-score contact shell, is the 'interface' radius for breaks.
  * scripts/pilot/trimer_metrics.py      : c3_pose_rmsd(), the C3-aware binder CA RMSD after target superposition used by
    scripts/campaign/pose_consistency.py and by gate G4.
  * G4 threshold 2.0 A (selection_rules_v1.md) = POSE_MAX, re-used by rules v4 section 2 for pose consistency.

DEFINITIONS AS IMPLEMENTED (state them when quoting a number)
  n_breaks_binder    C(i)-N(i+1) > CN_BREAK between consecutive modelled residues of the binder chain.
  n_breaks_target    the same for the target chains (A, B, C), summed.
  n_breaks_interface breaks in a TARGET chain for which at least one of the two residues has a heavy atom within SHELL_A = 6.0 A
                     of any binder heavy atom.  Breaks inside the binder chain are NOT counted here (they are in n_breaks_binder);
                     this is exactly the convention of ph_multiconf_v2x._breaks(), cross-checked in test_coordinate_quality.py.
  n_missing_heavy    heavy atoms of the 20 standard residues that are absent, EXCLUDING the documented unmodelled parts of
                     targets/prepared/human_trimer.cif (see DOC_UNMODELLED below) and excluding OXT (never in the template).
                     n_missing_heavy_doc_excluded reports how many atoms the documented exception removed, so nothing is hidden.
  n_clash_pairs_elementaware   BINDER-TARGET element-aware clash pairs; this is structure_quality.n_clash_pairs, i.e. exactly the
                     quantity the project's gate uses for 'clash'.  Clashes that do not involve the binder (target-target,
                     intra-chain) are reported separately as n_clash_internal and do NOT enter Q_main - the same choice the
                     project gate makes ("the gate uses only the binder-TNF numbers", structure_quality.py docstring).
  Q_main             True iff n_breaks_binder + n_breaks_target == 0  AND  n_missing_heavy == 0  AND
                     n_clash_pairs_elementaware == 0.   These are the three criteria of rules v4 section 2, nothing else.
                     project_gate_pass (structure_quality.gate_pass) is reported next to it for reconciliation: it additionally
                     requires min_cross_chain_heavy_dist_A >= 2.0 and n_placeholder_atoms == 0.
  pose_rmsd_to_medoid_A   C3-aware binder CA RMSD (all binder CA atoms, G4 metric) to the medoid structure of the same
                     (design_id, species); the medoid minimises the mean RMSD to the other structures of that group.
  pose_ok            pose_rmsd_to_medoid_A <= POSE_MAX = 2.0 A (NaN -> pose_ok False, reason recorded).

PUBLIC API (R1b / R2 call these)
  assess_structure(path, binder='Z', targets=('A','B','C'), source=None, design_id=None, species='human', prep=None,
                   relax_json=None) -> dict
      One structure.  Returns all I1 columns except the pose columns and build_id (they are group/run properties):
      structure, structure_sha256, design_id, species, source, tool, prep, n_breaks_binder, n_breaks_target,
      n_breaks_interface, n_missing_heavy, n_clash_pairs_elementaware, min_cross_chain_heavy_dist_A, Q_main,
      q_fail_reasons, plus extra diagnostic columns (n_breaks_total, break_list, n_clash_internal, worst_overlap_A,
      n_placeholder_atoms, n_missing_heavy_doc_excluded, project_gate_pass, severity, min_dist_excl_tail_A, chain_lengths,
      n_binder_res, has_oxt, has_hydrogens, relax_pose_status, relax_status, relax_input_sha256, error).
      prep defaults to 'relaxed' for a path under structures_relaxed/, 'boltz_target_rebuilt' under structures_rebuilt/,
      else 'original'.  tool is inferred from source ('af2'/'boltz2'/'openmm_relax'/'') unless source is None.
      On an unreadable structure the dict has error=<message>, Q_main=False and q_fail_reasons='UNREADABLE'.

  pose_rmsd(path_a, path_b, targets=('A','B','C'), binder='Z') -> dict(rmsd_A, best_shift, rmsd_by_shift, n_target_ca, error)
      C3-aware binder CA RMSD between two complexes (reference = path_a), the pose_consistency.py / G4 metric.

  assess_pose(paths, targets=('A','B','C'), binder='Z', pose_max=POSE_MAX) -> dict
      dict(medoid=<path or None>, n=<n usable>, rmsd={path: rmsd_to_medoid}, pose_ok={path: bool}, mean_rmsd={path: mean to
      others}, pairwise={(a,b): rmsd}, errors={path: msg}).  A single usable structure is its own medoid with rmsd 0.0.

  assess_many(items, ...) -> list of dicts   (items = list of dicts with at least 'path'; adds the pose columns per
      (design_id, species) group and a shared build_id)
  build_id_for(ids) -> str                   UTC timestamp + sha256(id list)[:8]
  enumerate_structures(ids, species=('human',), include_relaxed=True, include_rebuilt=True, include_boltz=True,
      include_af2=True) -> list of dicts (design_id, species, source, tool, prep, path)

CLI
  coordinate_quality.py run --ids FILE --out tables/coordinate_quality_v3.tsv [--species human[,mouse]] [--include-relaxed]
       [--include-rebuilt] [--no-pose] [--shard i --nshards n] [--extra LIST.tsv] [--quiet]
       Writes atomically (temp + os.replace).  With --shard the output path gets .shard<i> appended; merge with `merge`.
  coordinate_quality.py merge --parts 'GLOB' --out tables/coordinate_quality_v3.tsv [--ids FILE] [--pose]
  coordinate_quality.py check STRUCTURE [--binder Z] [--targets A,B,C]        one structure, JSON to stdout
  coordinate_quality.py pose A.cif B.cif [--targets A,B,C] [--binder Z]       one pair, JSON to stdout

Output files: tables/coordinate_quality_v3.tsv (and work/quality/v3/R1a/ shards).
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, HERE)
sys.path.insert(0, f"{PROJ}/scripts/pilot")
import structure_quality as sq                                     # noqa: E402  (CN_BREAK, clash rule, templates, analyze_structure)
import structure_index as si                                       # noqa: E402  (AF2 / Boltz enumeration)
from trimer_metrics import c3_pose_rmsd                            # noqa: E402  (C3-aware binder CA RMSD, G4 metric)

SHELL_A = 6.0            # A, P-score contact shell = ph_multiconf_v2x.SHELL_A (interface radius for breaks); not a new threshold
POSE_MAX = 2.0           # A, G4 threshold (selection_rules_v1.md), re-used by rules v4 section 2; pre-registered, do not tune
BINDER = "Z"
TARGETS = ("A", "B", "C")

# Documented unmodelled coordinates of targets/prepared/human_trimer.cif (reports/structure_quality_notes.md / targets/prepared/README.md):
#   * mature residues 1-5 of every chain have no density in 1TNF -> they are absent as residues, so they cannot show up as
#     missing ATOMS; they are listed here only for the record.
#   * Arg6 side chain is incomplete in 1TNF (CG..NH2 missing) and was deliberately NOT rebuilt.
# Any structure that inherits the prepared target (prep=boltz_target_rebuilt, or the prepared target itself) therefore carries
# 18 missing heavy atoms (3 chains x 6 atoms) that are a property of the crystal structure, not of the prediction.
DOC_UNMODELLED_TARGET_RESIDUES = (1, 2, 3, 4, 5)
DOC_UNMODELLED_SIDECHAIN = {(6, "ARG"): frozenset(("CG", "CD", "NE", "CZ", "NH1", "NH2"))}

I1_COLS = ["structure", "structure_sha256", "design_id", "species", "source", "tool", "prep", "n_breaks_binder", "n_breaks_target",
           "n_breaks_interface", "n_missing_heavy", "n_clash_pairs_elementaware", "min_cross_chain_heavy_dist_A", "Q_main",
           "q_fail_reasons", "pose_rmsd_to_medoid_A", "pose_ok", "build_id"]
EXTRA_COLS = ["n_breaks_total", "break_list", "max_cn_A", "n_clash_internal", "worst_overlap_A", "worst_pair", "n_placeholder_atoms",
              "n_missing_heavy_doc_excluded", "missing_heavy_list", "project_gate_pass", "severity", "flags", "min_dist_excl_tail_A",
              "n_cross_lt2A", "chain_lengths", "n_binder_res", "has_oxt", "has_hydrogens", "seed", "model", "mode",
              "relax_pose_status", "relax_status", "relax_input_sha256", "pose_medoid", "pose_mean_rmsd_A", "pose_n_in_group",
              "pose_note", "error"]
ALL_COLS = I1_COLS + EXTRA_COLS


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def build_id_for(ids):
    """UTC timestamp + sha256 of the (order-preserving) id list, as required by task_R1a deliverable 1."""
    h = sha256_text("\n".join(ids))[:8]
    return f"{utc()}_{h}"


def _rel(path):
    return os.path.relpath(path, PROJ) if str(path).startswith(PROJ) else str(path)


def default_prep(path):
    p = str(path)
    if "/structures_relaxed/" in p:
        return "relaxed"
    if "/structures_rebuilt/" in p:
        return "boltz_target_rebuilt"
    return "original"


def default_tool(source, prep=None):
    s = str(source or "")
    if s.startswith("af2"):
        return "af2"
    if s.startswith("boltz"):
        return "boltz2"
    if prep == "relaxed":
        return "openmm_relax"
    return ""


def _split_breaks(A, binder_chains, target_chains):
    """(n_breaks_binder, n_breaks_target, n_breaks_interface, break_list, max_cn) using sq.peptide_bonds / sq.CN_BREAK.

    n_breaks_interface follows ph_multiconf_v2x._breaks(): only TARGET-chain breaks count, and a break counts once when either
    of its two residues has a heavy atom within SHELL_A of a binder heavy atom."""
    from scipy.spatial import cKDTree
    pb = sq.peptide_bonds(A)
    brk = [x for x in pb if x[3] > sq.CN_BREAK]
    chain, resnum, xyz = A["chain"], A["resnum"], A["xyz"]
    nb = sum(1 for x in brk if x[0] in binder_chains)
    nt = sum(1 for x in brk if x[0] in target_chains)
    n_if = 0
    bmask = np.isin(chain, list(binder_chains))
    if brk and bmask.any():
        tree = cKDTree(xyz[bmask])
        for c, a, b, d, g in brk:
            if c in binder_chains:
                continue
            for rn in (a, b):
                idx = np.where((chain == c) & (resnum == rn))[0]
                if len(idx) and tree.query(xyz[idx])[0].min() <= SHELL_A:
                    n_if += 1
                    break
    cn = [x[3] for x in pb]
    blist = ";".join(f"{c}:{a}-{b}:{d:.2f}" for c, a, b, d, g in brk[:8]) + ("..." if len(brk) > 8 else "")
    return nb, nt, n_if, blist, (max(cn) if cn else float("nan"))


def _missing_heavy(A, target_chains):
    """(n_missing_heavy, n_doc_excluded, list_string).  Documented unmodelled target side chains are subtracted."""
    n, n_doc, items = 0, 0, []
    for ch, rn, nm, names in A["residues"]:
        tmpl = sq.HEAVY_TEMPLATE.get(nm)
        if tmpl is None:
            continue
        miss = tmpl - names
        if not miss:
            continue
        doc = DOC_UNMODELLED_SIDECHAIN.get((rn, nm)) if ch in target_chains else None
        if doc:
            excl = miss & doc
            n_doc += len(excl)
            miss = miss - doc
        if miss:
            n += len(miss)
            items.append(f"{ch}:{nm}{rn}:{'+'.join(sorted(miss))}")
    return n, n_doc, ";".join(items[:8]) + ("..." if len(items) > 8 else "")


def assess_structure(path, binder=BINDER, targets=TARGETS, source=None, design_id=None, species="human", prep=None,
                     relax_json=None):
    """Physical coordinate quality of one complex.  See the module docstring for every definition.  Never raises."""
    binder_chains = tuple(binder.split(",")) if isinstance(binder, str) else tuple(binder)
    target_chains = tuple(targets.split(",")) if isinstance(targets, str) else tuple(targets)
    prep = prep or default_prep(path)
    rec = {c: "" for c in ALL_COLS}
    rec.update(structure=_rel(path), design_id=design_id or "", species=species, source=source or "", prep=prep,
               tool=default_tool(source, prep), Q_main=False, pose_ok=False, pose_rmsd_to_medoid_A=float("nan"),
               q_fail_reasons="", error="")
    try:
        rec["structure_sha256"] = sq.sha256(path)
    except Exception as e:
        rec.update(q_fail_reasons="UNREADABLE", error=f"sha256: {type(e).__name__}: {e}")
        return rec
    try:
        q = sq.analyze_structure(path, binder=",".join(binder_chains), targets=target_chains)
        A = sq.load_atoms(path)
    except Exception as e:
        rec.update(q_fail_reasons="UNREADABLE", error=f"{type(e).__name__}: {e}")
        return rec
    if q.get("flags") == "NO_BINDER_OR_TARGET_CHAIN":
        rec.update(q_fail_reasons="NO_BINDER_OR_TARGET_CHAIN", flags=q.get("flags", ""),
                   chain_lengths=q.get("chain_lengths", ""), error="binder or target chain absent")
        return rec
    nb, nt, n_if, blist, max_cn = _split_breaks(A, binder_chains, target_chains)
    nmiss, ndoc, mlist = _missing_heavy(A, target_chains)
    n_clash = int(q["n_clash_pairs"])
    reasons = []
    if nb:
        reasons.append(f"BREAKS_BINDER:{nb}")
    if nt:
        reasons.append(f"BREAKS_TARGET:{nt}")
    if nmiss:
        reasons.append(f"MISSING_HEAVY:{nmiss}")
    if n_clash:
        reasons.append(f"CLASH:{n_clash}")
    rec.update(n_breaks_binder=nb, n_breaks_target=nt, n_breaks_interface=n_if, n_breaks_total=nb + nt, break_list=blist,
               max_cn_A=round(max_cn, 3) if max_cn == max_cn else float("nan"),
               n_missing_heavy=nmiss, n_missing_heavy_doc_excluded=ndoc, missing_heavy_list=mlist,
               n_clash_pairs_elementaware=n_clash, n_clash_internal=int(q["n_clash_internal"]),
               worst_overlap_A=q["worst_overlap_A"], worst_pair=q.get("worst_pair", ""),
               min_cross_chain_heavy_dist_A=q["min_cross_chain_heavy_dist_A"], min_dist_excl_tail_A=q.get("min_dist_excl_tail_A"),
               n_cross_lt2A=q.get("n_cross_lt2A"), n_placeholder_atoms=int(q["n_placeholder_atoms"]),
               project_gate_pass=bool(q["gate_pass"]), severity=q.get("severity", ""), flags=q.get("flags", ""),
               chain_lengths=q.get("chain_lengths", ""), has_oxt=q.get("has_oxt", ""), has_hydrogens=bool(q.get("has_hydrogens")),
               n_binder_res=sum(1 for r in A["residues"] if r[0] in binder_chains),
               Q_main=bool(nb + nt == 0 and nmiss == 0 and n_clash == 0), q_fail_reasons=";".join(reasons))
    if relax_json is None and prep == "relaxed":
        cand = str(path)[:-4] + ".json" if str(path).endswith(".cif") else None
        relax_json = cand if cand and os.path.exists(cand) else None
    if relax_json and os.path.exists(relax_json):
        try:
            rj = json.load(open(relax_json))
            rec.update(relax_pose_status=rj.get("pose_status", ""), relax_status=rj.get("status", ""),
                       relax_input_sha256=rj.get("input_sha256", ""))
        except Exception as e:
            rec["relax_status"] = f"json_error:{type(e).__name__}"
            rec["error"] = (rec["error"] + f";relax_json:{e}")[:300]
    return rec


# ------------------------------------------------------------------------------------------------------------ pose consistency
_MODEL_CACHE = {}


def _model(path):
    if path not in _MODEL_CACHE:
        import gemmi
        st = gemmi.read_structure(path)
        st.setup_entities()
        _MODEL_CACHE[path] = st[0]
    return _MODEL_CACHE[path]


def clear_model_cache():
    _MODEL_CACHE.clear()


def pose_rmsd(path_a, path_b, targets=TARGETS, binder=BINDER):
    """C3-aware binder CA RMSD between two complexes (reference = path_a); the metric of scripts/campaign/pose_consistency.py
    and gate G4.  Returns dict(rmsd_A, best_shift, rmsd_by_shift, n_target_ca, error)."""
    try:
        r = c3_pose_rmsd(_model(path_a), _model(path_b), tuple(targets), cycle=tuple(targets), ref_binder=binder,
                         mob_binder=binder)
        return dict(rmsd_A=round(float(r["best_rmsd"]), 4), best_shift=int(r["best_shift"]),
                    rmsd_by_shift={int(k): round(float(v), 4) for k, v in r["rmsd_by_shift"].items()},
                    n_target_ca=int(r["n_target_ca"]), error="")
    except Exception as e:
        return dict(rmsd_A=float("nan"), best_shift=-1, rmsd_by_shift={}, n_target_ca=0, error=f"{type(e).__name__}: {e}")


def assess_pose(paths, targets=TARGETS, binder=BINDER, pose_max=POSE_MAX):
    """Medoid of a set of complexes of the SAME design and species + rmsd of each to the medoid (pose_ok <= pose_max).

    Physical quality is NOT consulted here: pose consistency and Q_main are reported separately (rules v4 section 2)."""
    paths = list(dict.fromkeys(str(p) for p in paths))
    out = dict(medoid=None, n=0, rmsd={}, pose_ok={}, mean_rmsd={}, pairwise={}, errors={})
    usable = []
    for p in paths:
        if not os.path.exists(p):
            out["errors"][p] = "missing_file"
            continue
        try:
            _model(p)
            usable.append(p)
        except Exception as e:
            out["errors"][p] = f"{type(e).__name__}: {e}"
    if not usable:
        return out
    if len(usable) == 1:
        p = usable[0]
        out.update(medoid=p, n=1, rmsd={p: 0.0}, pose_ok={p: True}, mean_rmsd={p: 0.0})
        return out
    n = len(usable)
    M = np.full((n, n), np.nan)
    for i in range(n):
        M[i, i] = 0.0
        for j in range(i + 1, n):
            r = pose_rmsd(usable[i], usable[j], targets, binder)
            M[i, j] = M[j, i] = r["rmsd_A"]
            out["pairwise"][(usable[i], usable[j])] = r["rmsd_A"]
            if r["error"]:
                out["errors"][f"{usable[i]}|{usable[j]}"] = r["error"]
    with np.errstate(invalid="ignore"):
        means = np.array([np.nanmean(np.delete(M[i], i)) if np.isfinite(np.delete(M[i], i)).any() else np.nan for i in range(n)])
    if not np.isfinite(means).any():
        out["errors"]["group"] = "no_comparable_pair"
        out.update(n=n, rmsd={p: float("nan") for p in usable}, pose_ok={p: False for p in usable},
                   mean_rmsd={p: float("nan") for p in usable})
        return out
    k = int(np.nanargmin(means))
    med = usable[k]
    out.update(medoid=med, n=n,
               rmsd={p: (0.0 if p == med else float(M[k, i])) for i, p in enumerate(usable)},
               mean_rmsd={p: float(means[i]) for i, p in enumerate(usable)})
    out["pose_ok"] = {p: bool(np.isfinite(v) and v <= pose_max) for p, v in out["rmsd"].items()}
    return out


# -------------------------------------------------------------------------------------------------------------- enumeration
def enumerate_structures(ids, species=("human",), include_relaxed=True, include_rebuilt=True, include_af2=True,
                         include_boltz=True, canonical_only=False):
    """Every structure of the given designs that this module assesses (absolute paths, de-duplicated).

    AF2 fused_template, all seeds and both models (structure_index.af2_for) + Boltz-2 all seeds (structure_index.boltz_for)
    + structures_relaxed/<design>/<source>_<species>_relaxed.cif + structures_rebuilt/<design>/*_rebuilt.cif."""
    ids = list(ids)
    species = tuple(species)
    rows = []
    preds = []
    if include_af2:
        preds += si.af2_for(ids, species, ("fused_template",))
    if include_boltz:
        preds += si.boltz_for(ids, species)
    for r in preds:
        if not r.get("exists"):
            continue
        if canonical_only and not r.get("canonical", True):
            continue
        rows.append(dict(design_id=r["design_id"], species=r["species"], source=r["source"], tool=r["tool"], prep="original",
                         path=r["path"], seed=r.get("seed", ""), model=r.get("model", ""), mode=r.get("mode", "")))
    idset = set(ids)
    if include_relaxed:
        for cif in sorted(glob.glob(f"{PROJ}/structures_relaxed/*/*_relaxed.cif")):
            d = os.path.basename(os.path.dirname(cif))
            if d not in idset:
                continue
            base = os.path.basename(cif)[: -len("_relaxed.cif")]
            sp = base.rsplit("_", 1)[-1] if base.rsplit("_", 1)[-1] in ("human", "mouse") else "human"
            src = base[: -(len(sp) + 1)] if base.endswith("_" + sp) else base
            if sp not in species:
                continue
            rows.append(dict(design_id=d, species=sp, source=src, tool=default_tool(src, "relaxed"), prep="relaxed", path=cif,
                             seed="", model="", mode="openmm_restrained_relax"))
    if include_rebuilt:
        for cif in sorted(glob.glob(f"{PROJ}/structures_rebuilt/*/*_rebuilt.cif")):
            d = os.path.basename(os.path.dirname(cif))
            if d not in idset:
                continue
            base = os.path.basename(cif)[: -len("_rebuilt.cif")]
            sp = "mouse" if "_mouse" in base else "human"
            if sp not in species:
                continue
            src = base.replace(f"_{sp}", "")
            rows.append(dict(design_id=d, species=sp, source=src, tool=default_tool(src, "boltz_target_rebuilt"),
                             prep="boltz_target_rebuilt", path=cif, seed="", model="", mode="boltz_target_rebuilt_v1"))
    seen, out = set(), []
    for r in rows:
        if r["path"] in seen:
            continue
        seen.add(r["path"])
        out.append(r)
    out.sort(key=lambda r: (r["design_id"], r["species"], r["prep"], r["source"], r["path"]))
    return out


def assess_many(items, binder=BINDER, targets=TARGETS, build_id=None, with_pose=True, log=None):
    """Assess a list of enumerate_structures() rows; add pose columns per (design_id, species) and the build_id."""
    recs = []
    for n, it in enumerate(items):
        rec = assess_structure(it["path"], binder=binder, targets=targets, source=it.get("source"),
                               design_id=it.get("design_id"), species=it.get("species", "human"), prep=it.get("prep"))
        for k in ("seed", "model", "mode"):
            if it.get(k) not in (None, ""):
                rec[k] = it[k]
        rec["build_id"] = build_id or ""
        recs.append(rec)
        if log and n % 25 == 0:
            log(f"  quality {n}/{len(items)} {it.get('design_id')} {it.get('source')} {it.get('species')} {it.get('prep')}")
    if with_pose:
        groups = {}
        for i, (rec, it) in enumerate(zip(recs, items)):
            groups.setdefault((rec["design_id"], rec["species"]), []).append((i, it["path"]))
        for n, (key, lst) in enumerate(sorted(groups.items())):
            pr = assess_pose([p for _, p in lst], targets=targets, binder=binder)
            for i, p in lst:
                recs[i]["pose_rmsd_to_medoid_A"] = round(pr["rmsd"].get(p, float("nan")), 4) if p in pr["rmsd"] else float("nan")
                recs[i]["pose_ok"] = bool(pr["pose_ok"].get(p, False))
                recs[i]["pose_medoid"] = _rel(pr["medoid"]) if pr["medoid"] else ""
                mr = pr["mean_rmsd"].get(p, float("nan"))
                recs[i]["pose_mean_rmsd_A"] = round(mr, 4) if mr == mr else float("nan")
                recs[i]["pose_n_in_group"] = pr["n"]
                recs[i]["pose_note"] = pr["errors"].get(p, "") or pr["errors"].get("group", "")
            clear_model_cache()
            if log and n % 25 == 0:
                log(f"  pose {n}/{len(groups)} {key}")
    return recs


def write_table(recs, out):
    import pandas as pd
    df = pd.DataFrame(recs)
    for c in ALL_COLS:
        if c not in df.columns:
            df[c] = ""
    df = df[ALL_COLS + [c for c in df.columns if c not in ALL_COLS]]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, out)
    return df


def _read_ids(path):
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


def cmd_run(a):
    ids = _read_ids(a.ids)
    bid = a.build_id or build_id_for(ids)
    items = enumerate_structures(ids, species=tuple(a.species.split(",")), include_relaxed=a.include_relaxed,
                                 include_rebuilt=a.include_rebuilt)
    if a.extra:
        for ln in open(a.extra):
            t = ln.rstrip("\n").split("\t")
            if len(t) >= 4 and t[3] and os.path.exists(t[3]):
                items.append(dict(design_id=t[0], source=t[1], species=t[2], path=t[3], prep=default_prep(t[3]),
                                  tool=default_tool(t[1]), seed="", model="", mode=""))
    out = a.out
    if a.nshards > 1:
        # shard by design so that a pose group is never split across shards
        dsel = sorted({r["design_id"] for r in items})
        mine = {d for i, d in enumerate(dsel) if i % a.nshards == a.shard}
        items = [r for r in items if r["design_id"] in mine]
        out = f"{out}.shard{a.shard}"
    print(f"build_id {bid}; {len(items)} structures; out {out}", flush=True)
    recs = assess_many(items, build_id=bid, with_pose=not a.no_pose, log=(None if a.quiet else lambda m: print(m, flush=True)))
    df = write_table(recs, out)
    print(f"{len(df)} rows -> {out}")
    if len(df):
        print(df.groupby(["tool", "prep"]).agg(n=("Q_main", "size"), Q_main=("Q_main", "sum")).to_string())
    return 0


def cmd_merge(a):
    import pandas as pd
    parts = sorted(glob.glob(a.parts))
    if not parts:
        print(f"no parts match {a.parts}", file=sys.stderr)
        return 2
    df = pd.concat([pd.read_csv(p, sep="\t") for p in parts], ignore_index=True)
    df = df.drop_duplicates("structure", keep="first").sort_values(["design_id", "species", "prep", "source", "structure"])
    if a.build_id:
        df["build_id"] = a.build_id
    out = a.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, out)
    print(f"{len(parts)} parts, {len(df)} rows -> {out}")
    print(df.groupby(["tool", "prep"]).agg(n=("Q_main", "size"), Q_main=("Q_main", "sum")).to_string())
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ids", default=f"{PROJ}/work/research_set_v2.txt")
    r.add_argument("--out", default=f"{PROJ}/tables/coordinate_quality_v3.tsv")
    r.add_argument("--species", default="human")
    r.add_argument("--include-relaxed", action="store_true")
    r.add_argument("--include-rebuilt", action="store_true")
    r.add_argument("--no-pose", action="store_true")
    r.add_argument("--extra", default=None, help="TSV design_id, source, species, path")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--build-id", default=None)
    r.add_argument("--quiet", action="store_true")
    m = sub.add_parser("merge")
    m.add_argument("--parts", required=True)
    m.add_argument("--out", default=f"{PROJ}/tables/coordinate_quality_v3.tsv")
    m.add_argument("--build-id", default=None)
    c = sub.add_parser("check")
    c.add_argument("structure")
    c.add_argument("--binder", default=BINDER)
    c.add_argument("--targets", default="A,B,C")
    p = sub.add_parser("pose")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--binder", default=BINDER)
    p.add_argument("--targets", default="A,B,C")
    a = ap.parse_args()
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "merge":
        return cmd_merge(a)
    if a.cmd == "check":
        print(json.dumps(assess_structure(a.structure, binder=a.binder, targets=tuple(a.targets.split(","))), indent=1,
                         default=str))
        return 0
    print(json.dumps(pose_rmsd(a.a, a.b, tuple(a.targets.split(",")), a.binder), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

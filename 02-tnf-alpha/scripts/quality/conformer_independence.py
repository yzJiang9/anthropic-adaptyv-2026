#!/usr/bin/env python
"""conformer_independence.py - independent conformer clusters (ICC) of one design, per selection_rules_v4.md section 2.

WHY.  The independent review of 2026-10-09 found that the pH conformer collector (ph_multiconf_v2x.collect) de-duplicated
predictions only by file sha256, so two AF2 runs that differ in nothing but an inert seed (binder CA RMSD 0.010-0.012 A,
binder heavy RMSD 0.036-0.081 A; reports/independent_review_20261009/af2_near_duplicate_coordinates.tsv) were counted as two
independent conformers.  This module replaces sha256 de-duplication by the pre-registered ICC definition.

ICC DEFINITION (reports/selection_rules_v4.md section 2; PRE-REGISTERED - the thresholds here are NOT tuned and must not be
changed to rescue a candidate).  Two predictions of the same design are in the same cluster if ANY of:
  (a) PROTOCOL RULE: same predictor and same model, only the seed differs, and the seed is inert under that protocol.
      Inert = AF2-multimer with dropout off (reports/final_report_zh.md: a different seed reproduces the same coordinates).
      Such members are recorded as technical_replicates and are NOT silently dropped.
      Boltz-2 seeds are NOT inert, so different Boltz seeds are different clusters unless they satisfy (b).
  (b) COORDINATE RULE: after Calpha superposition on the target trimer (C3-aware: the 3 cyclic chain permutations are tried
      and the best is kept), binder CA RMSD < CA_MAX = 0.15 A AND binder heavy-atom RMSD < HEAVY_MAX = 0.30 A.  Applies
      across predictors.  Linkage is SINGLE linkage ("compared with any member of the cluster", rules v4 section 2).
  (c) RELAXED PAIR: the restrained-relaxed version of a prediction belongs to the SAME cluster as its input (it is a paired
      sensitivity check and never increases the cluster count).

PER-CLUSTER OUTPUT (the I2 interface of 00_preamble_redesign.md; this module fills the structural half, R1b adds the P columns)
  design_id, cluster_id, family, members, n_members, primary_source, primary_structure, primary_prep, paired_structure,
  main_eligible, why_not_main  + diagnostics: families_in_cluster, technical_replicates, merge_reasons, member_sources,
  member_paths, pose_rmsd_to_cluster_medoid_A, pose_ok, cluster_medoid, n_main_candidates, q_main_original,
  q_main_relaxed, relax_pose_status, representative.

PRIMARY-STRUCTURE CHOICE (rules v4 section 2, in this order)
  relaxed version if it passes Q_main AND its relaxation record says pose_kept   -> primary_prep='relaxed'
  else the original prediction if it passes Q_main                               -> primary_prep='original'
  else no primary: the cluster does not enter the main analysis (why_not_main='no_Q_main_structure:...'), it stays in the
  table for the sensitivity block.
  The OTHER version of the pair (relaxed when the original is primary, and vice versa) is paired_structure.
  main_eligible additionally requires pose consistency: the cluster representative must be within POSE_MAX = 2.0 A
  (coordinate_quality.POSE_MAX, the G4 threshold) of the medoid CLUSTER of that design.  Pose consistency and physical
  quality stay separate columns; they are only combined in main_eligible, and why_not_main says which one failed.

PUBLIC API
  cluster_design(design_id, preds, relaxed_map=None, thresholds=dict(ca=0.15, heavy=0.30), quality_map=None,
                 species='human', binder='Z', targets=('A','B','C'), pose_max=2.0, with_pose=True) -> list[dict]
      preds: structure_index-style rows (design_id, species, source, path, tool, seed, model, mode, canonical, exists) or
             coordinate_quality.enumerate_structures() rows.  Rows with prep != 'original' are treated as the relaxed /
             rebuilt partner of the matching source rather than as a new node.  Non-canonical and missing files are skipped
             (recorded in skipped).
      relaxed_map: None -> auto-discover structures_relaxed/<design>/<source>_<species>_relaxed.{cif,json};
             or {source: path} / {source: {'path':..,'json':..,'pose_status':..}}.
      quality_map: optional {path or relpath: dict} of pre-computed coordinate_quality rows (e.g. read from
             tables/coordinate_quality_v3.tsv) so that nothing is recomputed; missing entries are computed on demand.
      thresholds: dict(ca=..., heavy=...).  Pre-registered; passing other values is allowed only for the audit of the
             threshold choice and is recorded in the output as thresholds_used.
  binder_rmsd_pair(path_a, path_b, targets=('A','B','C'), binder='Z') -> dict(ca_rmsd_A, heavy_rmsd_A, best_shift,
      n_ca, n_heavy, ca_by_shift, heavy_by_shift, error)
      C3-aware: the target trimer CA atoms are superposed under each of the 3 cyclic relabellings; the shift with the lowest
      binder CA RMSD is kept and the heavy-atom RMSD is reported under that same superposition.  Heavy atoms are matched by
      (residue number, atom name); hydrogens and OXT are ignored, so an original/relaxed pair is comparable.
  pairwise_table(design_id, preds, ...) -> list of all pairwise RMSDs of one design (for the threshold audit)
  clusters_to_rows(clusters) -> list of flat dicts ready for tables/ph_clusters_v3.tsv

CLI
  conformer_independence.py clusters --ids FILE [--out work/.../clusters.tsv] [--species human] [--no-pose]
  conformer_independence.py pairs --ids FILE --out tables/conformer_independence_audit_v3.tsv [--species human]
        every within-design pair of predictions with its CA / heavy RMSD, the rule that would merge it, quantiles and the
        20 closest pairs (printed; the table holds every pair).
  conformer_independence.py show DESIGN_ID [--species human]      clusters of one design, JSON

Output files: tables/conformer_independence_audit_v3.tsv, work/quality/v3/R1a/*.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, HERE)
sys.path.insert(0, f"{PROJ}/scripts/pilot")
import structure_quality as sq                                    # noqa: E402
import structure_index as si                                      # noqa: E402
import coordinate_quality as cq                                   # noqa: E402
from trimer_metrics import kabsch                                 # noqa: E402

CA_MAX = 0.15            # A, pre-registered (rules v4 section 2)
HEAVY_MAX = 0.30         # A, pre-registered (rules v4 section 2)
POSE_MAX = cq.POSE_MAX   # 2.0 A, G4 threshold
BINDER = "Z"
TARGETS = ("A", "B", "C")
# mirrors ph_multiconf_v2x.PRED_ORDER (asserted in test_conformer_independence.py) - used only to order clusters/members
# deterministically, never to drop anything
PRED_ORDER = ["af2_m1", "af2_m2", "boltz_seed1", "af2_s1_m1", "boltz_seed2", "af2_s1_m2", "boltz_seed3", "af2_s2_m1",
              "af2_s2_m2", "boltz_seed4"]
# predictors whose seed is inert (protocol rule (a)).  'af2' = AF2-multimer v3 with dropout off.
INERT_SEED_TOOLS = ("af2",)


def _order_key(source):
    return (PRED_ORDER.index(source) if source in PRED_ORDER else len(PRED_ORDER), str(source))


# ---------------------------------------------------------------------------------------------------- C3-aware binder RMSD
_ATOM_CACHE = {}


def _atoms(path):
    """Heavy atoms of one complex, grouped per chain: dict chain -> dict((resnum, aname) -> xyz) plus CA-only dict."""
    if path in _ATOM_CACHE:
        return _ATOM_CACHE[path]
    A = sq.load_atoms(path)                      # heavy atoms only, first alt-loc; OXT is present in the arrays if the file has one
    per_chain, ca = {}, {}
    for c, rn, an, x in zip(A["chain"], A["resnum"], A["aname"], A["xyz"]):
        if an == "OXT":                          # relaxed CIFs drop OXT, originals never have it; ignore it either way
            continue
        per_chain.setdefault(c, {})[(int(rn), an)] = x
        if an == "CA":
            ca.setdefault(c, {})[int(rn)] = x
    out = dict(per_chain=per_chain, ca=ca)
    _ATOM_CACHE[path] = out
    return out


_SHA_CACHE = {}


def _sha(path):
    if path not in _SHA_CACHE:
        _SHA_CACHE[path] = sq.sha256(path)
    return _SHA_CACHE[path]


def clear_cache():
    _ATOM_CACHE.clear()
    _SHA_CACHE.clear()
    cq.clear_model_cache()


def binder_rmsd_pair(path_a, path_b, targets=TARGETS, binder=BINDER):
    """C3-aware binder CA and heavy-atom RMSD after superposing the target trimer (reference = path_a).  See docstring."""
    res = dict(ca_rmsd_A=float("nan"), heavy_rmsd_A=float("nan"), best_shift=-1, n_ca=0, n_heavy=0, ca_by_shift={},
               heavy_by_shift={}, error="")
    try:
        Aa, Ab = _atoms(path_a), _atoms(path_b)
        targets = tuple(targets)
        for c in targets:
            if c not in Aa["ca"] or c not in Ab["ca"]:
                res["error"] = f"target chain {c} missing"
                return res
        if binder not in Aa["per_chain"] or binder not in Ab["per_chain"]:
            res["error"] = "binder chain missing"
            return res
        ca_keys = sorted(set(k for k in Aa["per_chain"][binder] if k[1] == "CA") & set(k for k in Ab["per_chain"][binder] if k[1] == "CA"))
        hv_keys = sorted(set(Aa["per_chain"][binder]) & set(Ab["per_chain"][binder]))
        if not ca_keys or not hv_keys:
            res["error"] = "no common binder atoms"
            return res
        rb_ca = np.array([Aa["per_chain"][binder][k] for k in ca_keys])
        mb_ca = np.array([Ab["per_chain"][binder][k] for k in ca_keys])
        rb_hv = np.array([Aa["per_chain"][binder][k] for k in hv_keys])
        mb_hv = np.array([Ab["per_chain"][binder][k] for k in hv_keys])
        for k in range(len(targets)):
            P, Q = [], []
            for rc in targets:
                mc = targets[(targets.index(rc) + k) % len(targets)]
                common = sorted(set(Aa["ca"][rc]) & set(Ab["ca"][mc]))
                P += [Ab["ca"][mc][i] for i in common]
                Q += [Aa["ca"][rc][i] for i in common]
            if len(P) < 3:
                continue
            R, t = kabsch(np.array(P), np.array(Q))
            res["ca_by_shift"][k] = float(np.sqrt(np.mean(np.sum(((mb_ca @ R + t) - rb_ca) ** 2, axis=1))))
            res["heavy_by_shift"][k] = float(np.sqrt(np.mean(np.sum(((mb_hv @ R + t) - rb_hv) ** 2, axis=1))))
        if not res["ca_by_shift"]:
            res["error"] = "no superposable target CA set"
            return res
        best = min(res["ca_by_shift"], key=res["ca_by_shift"].get)
        res.update(best_shift=int(best), ca_rmsd_A=round(res["ca_by_shift"][best], 4),
                   heavy_rmsd_A=round(res["heavy_by_shift"][best], 4), n_ca=len(ca_keys), n_heavy=len(hv_keys),
                   ca_by_shift={int(a): round(b, 4) for a, b in res["ca_by_shift"].items()},
                   heavy_by_shift={int(a): round(b, 4) for a, b in res["heavy_by_shift"].items()})
        return res
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        return res


# -------------------------------------------------------------------------------------------------------------- clustering
class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)
            return True
        return False


def _seed_of(node):
    s = node.get("seed", "")
    try:
        return int(s)
    except Exception:
        return None


def _protocol_key(node):
    """(tool, mode, model) - identity of the protocol apart from the seed."""
    return (str(node.get("tool", "")), str(node.get("mode", "")), str(node.get("model", "")))


def _find_relaxed(design_id, source, species):
    cif = f"{PROJ}/structures_relaxed/{design_id}/{source}_{species}_relaxed.cif"
    js = cif[:-4] + ".json"
    if os.path.exists(cif):
        return dict(path=cif, json=js if os.path.exists(js) else None)
    return None


def _relax_record(js, input_path):
    """(pose_status, status, stale) of a relaxation sidecar; stale = the recorded input sha256 is not the current input."""
    if not js or not os.path.exists(js):
        return "", "", False
    try:
        rj = json.load(open(js))
    except Exception as e:
        return "", f"json_error:{type(e).__name__}", False
    stale = False
    try:
        if rj.get("input_sha256") and input_path and os.path.exists(input_path):
            stale = rj["input_sha256"] != sq.sha256(input_path)
    except Exception:
        pass
    return str(rj.get("pose_status", "")), str(rj.get("status", "")), stale


def _quality(path, quality_map, cache, **kw):
    """coordinate_quality record for path; pre-computed rows (quality_map) are used as they are."""
    if quality_map:
        for key in (path, cq._rel(path)):
            if key in quality_map:
                return quality_map[key]
    if path not in cache:
        cache[path] = cq.assess_structure(path, **kw)
    return cache[path]


def _truthy(v):
    return str(v).strip().lower() in ("true", "1", "yes", "t")


def cluster_design(design_id, preds, relaxed_map=None, thresholds=None, quality_map=None, species="human", binder=BINDER,
                   targets=TARGETS, pose_max=POSE_MAX, with_pose=True, canonical_only=True):
    """Independent conformer clusters of one design.  Returns a list of cluster dicts (see the module docstring)."""
    th = dict(ca=CA_MAX, heavy=HEAVY_MAX)
    if thresholds:
        th.update(thresholds)
    qcache = {}
    skipped = []
    nodes, partners = [], {}
    for p in preds:
        if p.get("design_id") and p["design_id"] != design_id:
            continue
        if p.get("species") and p["species"] != species:
            continue
        path = p.get("path")
        prep = p.get("prep") or cq.default_prep(path or "")
        if not path or not os.path.exists(path):
            skipped.append(f"{p.get('source')}:missing_file")
            continue
        if prep != "original":
            partners.setdefault(str(p.get("source")), {})[prep] = path
            continue
        if canonical_only and p.get("canonical") is False:
            skipped.append(f"{p.get('source')}:non_canonical_duplicate_file")
            continue
        nodes.append(dict(source=str(p.get("source")), path=path, tool=p.get("tool") or cq.default_tool(p.get("source")),
                          seed=p.get("seed", ""), model=p.get("model", ""), mode=p.get("mode", "")))
    nodes.sort(key=lambda n: _order_key(n["source"]))
    if not nodes:
        return []
    # relaxed partner per node (rule (c))
    for n in nodes:
        rp = None
        if relaxed_map and n["source"] in relaxed_map:
            v = relaxed_map[n["source"]]
            rp = dict(path=v, json=(str(v)[:-4] + ".json")) if isinstance(v, str) else dict(v)
        elif partners.get(n["source"], {}).get("relaxed"):
            pp = partners[n["source"]]["relaxed"]
            rp = dict(path=pp, json=pp[:-4] + ".json")
        else:
            rp = _find_relaxed(design_id, n["source"], species)
        n["relaxed"] = rp
        n["rebuilt"] = partners.get(n["source"], {}).get("boltz_target_rebuilt")
    # --- rule (a): inert seed, same predictor + model
    uf = _UF(len(nodes))
    merges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = nodes[i], nodes[j]
            if a["tool"] not in INERT_SEED_TOOLS or b["tool"] != a["tool"]:
                continue
            if _protocol_key(a) != _protocol_key(b):
                continue
            if _seed_of(a) is None or _seed_of(b) is None or _seed_of(a) == _seed_of(b):
                continue
            if uf.union(i, j):
                merges.append(f"a:{a['source']}~{b['source']}:inert_seed")
    # --- rule (b): coordinate rule (single linkage)
    pairs = {}
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            r = binder_rmsd_pair(nodes[i]["path"], nodes[j]["path"], targets, binder)
            pairs[(i, j)] = r
            if r["error"]:
                continue
            if r["ca_rmsd_A"] < th["ca"] and r["heavy_rmsd_A"] < th["heavy"]:
                if uf.union(i, j):
                    merges.append(f"b:{nodes[i]['source']}~{nodes[j]['source']}:ca={r['ca_rmsd_A']:.3f},heavy={r['heavy_rmsd_A']:.3f}")
                else:
                    merges.append(f"b(redundant):{nodes[i]['source']}~{nodes[j]['source']}:ca={r['ca_rmsd_A']:.3f},heavy={r['heavy_rmsd_A']:.3f}")
    groups = {}
    for i in range(len(nodes)):
        groups.setdefault(uf.find(i), []).append(i)
    ordered = sorted(groups.values(), key=lambda idx: _order_key(nodes[min(idx)]["source"]))
    clusters = []
    for ci, idx in enumerate(ordered, start=1):
        idx = sorted(idx, key=lambda i: _order_key(nodes[i]["source"]))
        mem = [nodes[i] for i in idx]
        tech = []
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                ka, kb = nodes[idx[a]], nodes[idx[b]]
                if ka["tool"] in INERT_SEED_TOOLS and ka["tool"] == kb["tool"] and _protocol_key(ka) == _protocol_key(kb):
                    tech.append(f"{ka['source']}~{kb['source']}")
        # primary-structure choice
        primary = dict(source="", path="", prep="")
        paired = ""
        reasons = []
        q_orig_flags, q_rlx_flags, rlx_status = [], [], []
        for m in mem:
            qo = _quality(m["path"], quality_map, qcache, source=m["source"], design_id=design_id, species=species,
                          prep="original", binder=binder, targets=targets)
            m["q_main_original"] = _truthy(qo.get("Q_main"))
            m["q_fail_original"] = str(qo.get("q_fail_reasons", ""))
            q_orig_flags.append(f"{m['source']}:{'pass' if m['q_main_original'] else (m['q_fail_original'] or 'fail')}")
            m["q_main_relaxed"], m["relax_pose_status"], m["q_fail_relaxed"] = False, "", ""
            if m["relaxed"] and os.path.exists(m["relaxed"]["path"]):
                ps, st, stale = _relax_record(m["relaxed"].get("json"), m["path"])
                m["relax_pose_status"] = ps + (";stale_input" if stale else "") + (f";status={st}" if st and st != "ok" else "")
                qr = _quality(m["relaxed"]["path"], quality_map, qcache, source=m["source"], design_id=design_id,
                              species=species, prep="relaxed", binder=binder, targets=targets)
                m["q_main_relaxed"] = _truthy(qr.get("Q_main")) and not stale and st in ("ok", "")
                m["q_fail_relaxed"] = str(qr.get("q_fail_reasons", ""))
                q_rlx_flags.append(f"{m['source']}+rlx:{'pass' if m['q_main_relaxed'] else (m['q_fail_relaxed'] or 'fail')}")
                rlx_status.append(f"{m['source']}:{m['relax_pose_status'] or 'no_record'}")
        for m in mem:                                            # relaxed first (rules v4 section 2)
            if m["q_main_relaxed"] and m["relax_pose_status"].split(";")[0] == "pose_kept":
                primary = dict(source=m["source"], path=m["relaxed"]["path"], prep="relaxed")
                paired = m["path"]
                break
        if not primary["path"]:
            for m in mem:
                if m["q_main_original"]:
                    primary = dict(source=m["source"], path=m["path"], prep="original")
                    paired = m["relaxed"]["path"] if (m["relaxed"] and os.path.exists(m["relaxed"]["path"])) else ""
                    break
        if not primary["path"]:
            reasons.append("no_Q_main_structure:" + ",".join(q_orig_flags + q_rlx_flags)[:220])
        rep = primary["path"] or mem[0]["path"]
        clusters.append(dict(design_id=design_id, cluster_id=f"c{ci:02d}", species=species,
                             family=("af2" if (primary["source"] or mem[0]["source"]).startswith("af2") else
                                     ("boltz2" if (primary["source"] or mem[0]["source"]).startswith("boltz") else "")),
                             families_in_cluster="+".join(sorted({m["tool"] for m in mem})),
                             members=";".join(m["source"] for m in mem) +
                                     ("".join(f";{m['source']}+rlx" for m in mem if m["relaxed"] and os.path.exists(m["relaxed"]["path"]))),
                             member_sources=";".join(m["source"] for m in mem), n_members=len(mem),
                             member_paths=";".join(cq._rel(m["path"]) for m in mem),
                             primary_source=primary["source"], primary_structure=cq._rel(primary["path"]) if primary["path"] else "",
                             primary_prep=primary["prep"], paired_structure=cq._rel(paired) if paired else "",
                             technical_replicates=";".join(tech), merge_reasons="", representative=cq._rel(rep),
                             q_main_original=";".join(q_orig_flags), q_main_relaxed=";".join(q_rlx_flags),
                             relax_pose_status=";".join(rlx_status), why_not_main=";".join(reasons),
                             main_eligible=bool(primary["path"]), pose_rmsd_to_cluster_medoid_A=float("nan"), pose_ok=True,
                             cluster_medoid="", n_main_candidates=sum(1 for m in mem if m["q_main_original"] or m["q_main_relaxed"]),
                             thresholds_used=f"ca<{th['ca']},heavy<{th['heavy']}", skipped=";".join(skipped),
                             _rep_path=rep))
    for c in clusters:
        c["merge_reasons"] = ";".join(merges)
    # --- pose consistency at CLUSTER level (independent conformers, not technical duplicates)
    if with_pose and clusters:
        reps = [c["_rep_path"] for c in clusters]
        pr = cq.assess_pose(reps, targets=targets, binder=binder, pose_max=pose_max)
        for c in clusters:
            p = c["_rep_path"]
            v = pr["rmsd"].get(p, float("nan"))
            c["pose_rmsd_to_cluster_medoid_A"] = round(v, 4) if v == v else float("nan")
            c["pose_ok"] = bool(pr["pose_ok"].get(p, False))
            c["cluster_medoid"] = cq._rel(pr["medoid"]) if pr["medoid"] else ""
            if not c["pose_ok"]:
                note = pr["errors"].get(p, "") or pr["errors"].get("group", "")
                c["why_not_main"] = ";".join([x for x in [c["why_not_main"],
                                                          f"pose_inconsistent:{c['pose_rmsd_to_cluster_medoid_A']}" + (f":{note}" if note else "")] if x])
                c["main_eligible"] = False
    for c in clusters:
        c.pop("_rep_path", None)
    clear_cache()
    return clusters


def clusters_to_rows(clusters):
    """Flat rows for tables/ph_clusters_v3.tsv (R1b adds P_on/P_off/class_on/class_off/top_site/run_identity/build_id)."""
    cols = ["design_id", "cluster_id", "family", "members", "n_members", "primary_source", "primary_structure", "primary_prep",
            "paired_structure", "main_eligible", "why_not_main", "families_in_cluster", "technical_replicates",
            "member_sources", "member_paths", "pose_rmsd_to_cluster_medoid_A", "pose_ok", "cluster_medoid",
            "n_main_candidates", "q_main_original", "q_main_relaxed", "relax_pose_status", "merge_reasons",
            "thresholds_used", "species", "skipped"]
    return [{k: c.get(k, "") for k in cols} for c in clusters]


def preds_for(ids, species=("human",), include_relaxed=True, include_rebuilt=False):
    """structure rows for cluster_design, from coordinate_quality.enumerate_structures."""
    return cq.enumerate_structures(ids, species=species, include_relaxed=include_relaxed, include_rebuilt=include_rebuilt,
                                   canonical_only=True)


def load_quality_map(path):
    """{structure (rel path): row dict} from a coordinate_quality_v3.tsv so nothing is recomputed."""
    import pandas as pd
    df = pd.read_csv(path, sep="\t")
    return {r["structure"]: r.to_dict() for _, r in df.iterrows()}


def pairwise_table(design_id, preds, species="human", binder=BINDER, targets=TARGETS, thresholds=None):
    """Every within-design pair of ORIGINAL predictions with its C3-aware CA/heavy RMSD and the rule that merges it."""
    th = dict(ca=CA_MAX, heavy=HEAVY_MAX)
    if thresholds:
        th.update(thresholds)
    nodes = [dict(source=str(p.get("source")), path=p["path"], tool=p.get("tool") or cq.default_tool(p.get("source")),
                  seed=p.get("seed", ""), model=p.get("model", ""), mode=p.get("mode", ""))
             for p in preds
             if (not p.get("design_id") or p["design_id"] == design_id) and (not p.get("species") or p["species"] == species)
             and (p.get("prep") or cq.default_prep(p.get("path", ""))) == "original" and p.get("canonical") is not False
             and p.get("path") and os.path.exists(p["path"])]
    nodes.sort(key=lambda n: _order_key(n["source"]))
    rows = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = nodes[i], nodes[j]
            r = binder_rmsd_pair(a["path"], b["path"], targets, binder)
            same_file = ""
            try:
                same_file = "same_sha256" if _sha(a["path"]) == _sha(b["path"]) else ""
            except Exception:
                pass
            inert = (a["tool"] in INERT_SEED_TOOLS and a["tool"] == b["tool"] and _protocol_key(a) == _protocol_key(b)
                     and _seed_of(a) is not None and _seed_of(b) is not None and _seed_of(a) != _seed_of(b))
            coord = bool(r["ca_rmsd_A"] == r["ca_rmsd_A"] and r["ca_rmsd_A"] < th["ca"] and r["heavy_rmsd_A"] < th["heavy"])
            rows.append(dict(design_id=design_id, species=species, source_a=a["source"], source_b=b["source"],
                             tool_a=a["tool"], tool_b=b["tool"], model_a=a["model"], model_b=b["model"],
                             seed_a=a["seed"], seed_b=b["seed"], ca_rmsd_A=r["ca_rmsd_A"], heavy_rmsd_A=r["heavy_rmsd_A"],
                             best_shift=r["best_shift"], n_ca=r["n_ca"], n_heavy=r["n_heavy"],
                             pair_class=("same_tool_same_model_diff_seed" if inert else
                                         ("same_tool" if a["tool"] == b["tool"] else "cross_tool")),
                             rule_a_inert_seed=inert, rule_b_coordinate=coord,
                             merged=bool(inert or coord), same_file=same_file, error=r["error"],
                             structure_a=cq._rel(a["path"]), structure_b=cq._rel(b["path"])))
    clear_cache()
    return rows


def _read_ids(path):
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


def cmd_clusters(a):
    import pandas as pd
    ids = _read_ids(a.ids)
    bid = cq.build_id_for(ids)
    qm = load_quality_map(a.quality) if a.quality and os.path.exists(a.quality) else None
    preds = preds_for(ids, species=(a.species,), include_relaxed=True, include_rebuilt=a.include_rebuilt)
    rows = []
    for n, d in enumerate(ids):
        cl = cluster_design(d, [p for p in preds if p["design_id"] == d], species=a.species, quality_map=qm,
                            with_pose=not a.no_pose)
        rows += clusters_to_rows(cl)
        if not a.quiet and n % 10 == 0:
            print(f"  {n}/{len(ids)} {d}: {len(cl)} clusters", flush=True)
    df = pd.DataFrame(rows)
    df["build_id"] = bid
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, a.out)
    print(f"{len(df)} clusters for {len(ids)} designs -> {a.out} (build_id {bid})")
    if len(df):
        print(df.groupby(["family", "primary_prep"]).agg(n=("cluster_id", "size"), main=("main_eligible", "sum")).to_string())
    return 0


def cmd_pairs(a):
    import pandas as pd
    ids = _read_ids(a.ids)
    preds = preds_for(ids, species=(a.species,), include_relaxed=False, include_rebuilt=False)
    rows = []
    for n, d in enumerate(ids):
        rows += pairwise_table(d, [p for p in preds if p["design_id"] == d], species=a.species)
        if not a.quiet and n % 10 == 0:
            print(f"  {n}/{len(ids)} {d}", flush=True)
    df = pd.DataFrame(rows)
    df["build_id"] = cq.build_id_for(ids)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, a.out)
    print(f"{len(df)} within-design pairs -> {a.out}")
    ok = df[df.ca_rmsd_A.notna()]
    if len(ok):
        qs = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
        print("\nCA RMSD quantiles (A):")
        print(ok.ca_rmsd_A.quantile(qs).round(4).to_string())
        print("\nheavy RMSD quantiles (A):")
        print(ok.heavy_rmsd_A.quantile(qs).round(4).to_string())
        print("\nby pair_class:")
        print(ok.groupby("pair_class").ca_rmsd_A.describe().round(4).to_string())
        print("\n20 closest pairs by CA RMSD:")
        print(ok.nsmallest(20, "ca_rmsd_A")[["design_id", "source_a", "source_b", "pair_class", "ca_rmsd_A", "heavy_rmsd_A",
                                             "same_file", "merged"]].to_string(index=False))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clusters")
    c.add_argument("--ids", default=f"{PROJ}/work/research_set_v2.txt")
    c.add_argument("--out", default=f"{PROJ}/work/quality/v3/R1a/clusters_v3.tsv")
    c.add_argument("--species", default="human")
    c.add_argument("--quality", default=f"{PROJ}/tables/coordinate_quality_v3.tsv")
    c.add_argument("--include-rebuilt", action="store_true")
    c.add_argument("--no-pose", action="store_true")
    c.add_argument("--quiet", action="store_true")
    p = sub.add_parser("pairs")
    p.add_argument("--ids", default=f"{PROJ}/work/research_set_v2.txt")
    p.add_argument("--out", default=f"{PROJ}/tables/conformer_independence_audit_v3.tsv")
    p.add_argument("--species", default="human")
    p.add_argument("--quiet", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("design_id")
    s.add_argument("--species", default="human")
    s.add_argument("--quality", default=f"{PROJ}/tables/coordinate_quality_v3.tsv")
    a = ap.parse_args()
    if a.cmd == "clusters":
        return cmd_clusters(a)
    if a.cmd == "pairs":
        return cmd_pairs(a)
    qm = load_quality_map(a.quality) if os.path.exists(a.quality) else None
    preds = preds_for([a.design_id], species=(a.species,))
    print(json.dumps(cluster_design(a.design_id, preds, species=a.species, quality_map=qm), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

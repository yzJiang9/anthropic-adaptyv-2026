#!/usr/bin/env python
"""x3scale_select.py -- diversity-aware, DISJOINT selection of accepted stage-1 tips for stage-2 extension, frozen selection views and INACTIVE recipes (x3scale experiment).

CPU-only and light (reads task tables; the heavy tip clustering is done once by reports/genexp_x3scale_data/tip_clusters_global.py under Slurm). Never touches the ledger,
configs other than the recipe files it is asked to write, submission/, the autopilot state or any running job. Every selection is deterministic (sha256 order) and every view is
immutable (a second call with a different selection raises), so a crashed session can simply re-run a command.

Why a separate tool: the autopilot extends each finished stage-1 parent run ONCE (autopilot.step_stage2: `extended_parents`) with at most `max_tips_per_parent_run` tips chosen by
sha256 order, and clones of one frozen view would extend the SAME tips twice. This tool builds new views from the tips that no frozen view, no stage-2 task and no recipe has claimed.

Selection rule (predeclared in reports/genexp_x3scale_data/predeclared_rule.json before any x3scale production task exists):
  pool       accepted stage-1 PRODUCTION tips (campaign-generated; early filter frozen) that are NOT claimed (frozen view of any experiment/autopilot, parent of any stage-2 task
             done or not, parent of any recipe view);
  gate       tip_containment >= 0.95 (prospective check on the 72 hash-chosen autopilot tips: 55/60 productive above, 3/12 below; the earlier post hoc 19/26 vs 2/31 is independent);
  diversity  global tip clusters (autopilot definition: receptor-frame CA RMSD <= 4 A AND sequence identity >= 0.7); a cluster holds at most K tips over the whole campaign
             (claimed tips count); tier 1 = clusters with no tip yet, tier 2 = clusters with one tip; at most `draw_cap` tips per hotspot draw (task);
  order      sha256('<salt>|<lineage_id>') ascending (no further quality choice).
Commands:  select (selection table) | assign (arms x resource classes) | views (frozen views + INACTIVE recipes)   (see --help; runbook: reports/genexp_x3scale_data/RUNBOOK.sh)
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "reports" / "genexp_x3scale_data"
VIEWS = ROOT / "runs" / "_x3scale_views"
RECIPES = ROOT / "configs" / "recipes"
GATE_DEFAULT = 0.95
FAMILY_BINS = {"A_ext_peptide_25_39": (25, 39), "A_ext_peptide_40_50": (40, 50), "B_compact_50_90": (50, 90)}
TIP_LENGTHS = (10, 12, 14)                                # stage-1 tip lengths of the production recipes
BAD_NODES = ["r103u13n01", "r106u37n01"]                  # GPU guard failures recorded in logs/bad_gpu_events.tsv

# --------------------------------------------------------------------------------------------------------------------------------- arms (recipe-level variants)
# extension_len: residues inserted after the tip (chain = tip 10-14 + extension must stay inside the family bin for EVERY tip length: checked by `arm_bin_ok`);
# ss: extension secondary-structure choices drawn per task (generate._prepare_stage2 accepts unspecified | loop | helix); domain: generate.sample_domain pattern (x1fuse code).
ARMS: dict[str, dict[str, Any]] = {
    "pep1": {"family": "A_ext_peptide_25_39", "extension_len": [15, 17, 19, 21, 23, 25], "ss": ["unspecified", "helix"], "what": "autopilot PEP1 spec (25-39 aa)"},
    "pep2": {"family": "A_ext_peptide_40_50", "extension_len": [30, 32, 34, 36], "ss": ["unspecified", "helix"], "what": "autopilot PEP2 spec (40-50 aa)"},
    "pep2h": {"family": "A_ext_peptide_40_50", "extension_len": [30, 32, 34, 36], "ss": ["helix"], "what": "PEP2 bin, helix-specified extension only"},
    "pep2hhh": {"family": "A_ext_peptide_40_50", "ss": None, "what": "PEP2 bin, designed L-H-L-H domain behind the tip (tip helix + 2 designed helices = 3-helix mini-bundle, 40-50 aa)",
                "domain": {"mode": "fuse", "patterns": [{"id": "LHLH", "segments": [{"ss": "L", "len": [2, 4]}, {"ss": "H", "len": [9, 12]}, {"ss": "L", "len": [3, 5]}, {"ss": "H", "len": [9, 12]}]}]}},
    "cmplo": {"family": "B_compact_50_90", "extension_len": [40, 42, 44, 46, 48, 50], "ss": ["unspecified", "helix"], "what": "compact bin low (50-64 aa), plain extension (x1fuse 'ctl' length range)"},
    "cmpmid": {"family": "B_compact_50_90", "extension_len": [55, 58, 61, 64, 66], "ss": ["unspecified", "helix"], "what": "compact bin middle (65-80 aa), plain extension"},
    "cmphi": {"family": "B_compact_50_90", "extension_len": [70, 72, 74, 76], "ss": ["unspecified", "helix"], "what": "compact bin high (80-90 aa), plain extension"},
}


def arm_bin_ok(arm: Mapping[str, Any], tip_lengths: Sequence[int] = TIP_LENGTHS) -> bool:
    """Every (tip length, extension length) pair keeps the chain inside the family bin (generate raises, and the task fails, otherwise). Domain arms are re-sampled by generate."""
    if arm.get("domain") is not None:
        return True
    lo, hi = FAMILY_BINS[arm["family"]]
    return all(lo <= t + m <= hi for t in tip_lengths for m in arm["extension_len"])


# --------------------------------------------------------------------------------------------------------------------------------- pure selection logic
def sha_key(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def select_tips(tips: pd.DataFrame, *, gate: float = GATE_DEFAULT, k_max: int = 2, draw_cap: int = 6, salt: str = "x3scale|w1", n_max: int | None = None) -> pd.DataFrame:
    """Deterministic diversity-aware selection. ``tips`` columns: lineage_id, gcluster, draw_id, tip_containment, claimed (bool), length. Returns the chosen rows with `tier`
    (1 = first tip of its cluster over the whole campaign, 2 = second) and `order` (selection order). Claimed tips are never returned but count towards the cluster's K."""
    need_cols = {"lineage_id", "gcluster", "draw_id", "tip_containment", "claimed"}
    miss = need_cols - set(tips.columns)
    if miss:
        raise ValueError(f"tips table lacks columns {sorted(miss)}")
    in_cluster = Counter(tips.loc[tips.claimed.astype(bool), "gcluster"])
    cand = tips[(~tips.claimed.astype(bool)) & (tips.tip_containment >= gate)].copy()
    cand["sel_key"] = [sha_key(salt, x) for x in cand.lineage_id]            # no leading underscore: itertuples would rename such a column
    cand = cand.sort_values("sel_key", kind="mergesort")
    rows, seen, per_draw = [], set(), Counter()
    for need in range(int(k_max)):
        for r in cand.itertuples(index=False):
            if r.lineage_id in seen or in_cluster[r.gcluster] != need or per_draw[r.draw_id] >= draw_cap:
                continue
            rows.append({**r._asdict(), "tier": need + 1, "order": len(rows)})
            seen.add(r.lineage_id)
            in_cluster[r.gcluster] += 1
            per_draw[r.draw_id] += 1
            if n_max is not None and len(rows) >= n_max:
                break
        if n_max is not None and len(rows) >= n_max:
            break
    out = pd.DataFrame(rows)
    return out.drop(columns=["sel_key"]) if len(out) else cand.iloc[0:0].drop(columns=["sel_key"]).assign(tier=pd.Series(dtype=int), order=pd.Series(dtype=int))


def assign_groups(sel: pd.DataFrame, shares: Mapping[str, float], salt: str, strata: str | None = "length") -> pd.Series:
    """Deterministic stratified assignment of every selected tip to one group (arm or resource) with the given shares: inside every stratum (e.g. tip length) the tips are
    taken in sha256 order and dealt out by a smooth weighted round-robin, so shares hold per stratum and no group is chosen by tip quality."""
    names = [k for k, w in shares.items() if w > 0]
    tot = float(sum(shares[k] for k in names))
    out: dict[Any, str] = {}
    groups = sel.groupby(strata) if strata and strata in sel.columns else [(None, sel)]
    for _, g in groups:
        got = {k: 0 for k in names}
        for i, lid in enumerate(sorted(g.lineage_id, key=lambda x: sha_key(salt, x))):
            k = max(names, key=lambda x: ((i + 1) * shares[x] / tot - got[x], -names.index(x)))
            out[lid] = k
            got[k] += 1
    return sel.lineage_id.map(out)


# --------------------------------------------------------------------------------------------------------------------------------- claims (IO)
def claim_registry(root: Path = ROOT) -> dict[str, list[str]]:
    """Every lineage id that a frozen view, a stage-2 task (done, failed or planned) or a recipe's view already holds. Built from the files only (no state is trusted)."""
    claims: dict[str, list[str]] = {}
    for fn in sorted(glob.glob(str(root / "runs" / "_*_views" / "*" / "selection.json"))):
        p = Path(fn)
        for lid in json.loads(p.read_text())["lineage_ids"]:
            claims.setdefault(lid, []).append(f"view:{p.parent.parent.name}/{p.parent.name}")
    for fn in sorted(glob.glob(str(root / "runs" / "*" / "tasks" / "*" / "task.json"))):
        td = Path(fn).parent
        if td.name.startswith("pred_"):
            continue
        try:
            t = json.loads(Path(fn).read_text())
        except (OSError, ValueError):
            continue
        if t.get("variant") == "staged_stage2":
            pl = ((t.get("stage2") or {}).get("parent") or {}).get("parent_lineage_id")
            if pl:
                claims.setdefault(pl, []).append(f"task:{t.get('recipe_id')}")
    return claims


# --------------------------------------------------------------------------------------------------------------------------------- views
def make_view(root: Path, tips: Sequence[Mapping[str, Any]], view_id: str, meta: Mapping[str, Any]) -> Path:
    """Frozen selection view of campaign-generated stage-1 tips under runs/_x3scale_views/<view_id> (same layout as the autopilot / x2model views: verbatim task.json /
    DONE.json copies, early_filter.tsv reduced to the selected lineages, symlinks to the original backbones, selection.json). ``tips`` are rows of
    generate.accepted_tips (lineage_id, task_id, run_id, cif). Immutable: an existing view with a different selection raises."""
    from glp1r_design import common, generate

    base = root / "runs" / "_x3scale_views" / view_id
    lids = sorted(t["lineage_id"] for t in tips)
    if base.exists():
        try:
            same = sorted(json.loads((base / "selection.json").read_text())["lineage_ids"]) == lids
        except (OSError, ValueError, KeyError):
            same = False
        if same:
            return base
        raise RuntimeError(f"view {view_id} already exists with a different selection (views are immutable)")
    tmp = base.with_name(base.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    by_task: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for t in tips:
        by_task.setdefault((t["run_id"], t["task_id"]), []).append(t)
    for (rid, tid), ts in sorted(by_task.items()):
        src = root / "runs" / rid / "tasks" / tid
        dst = tmp / "tasks" / tid
        dst.mkdir(parents=True)
        shutil.copy2(src / generate.TASK_JSON, dst / generate.TASK_JSON)
        keep = {t["lineage_id"] for t in ts}
        rows = [r for r in generate.read_tsv(src / generate.EARLY_TSV) if r["lineage_id"] in keep]
        generate.write_tsv(dst / generate.EARLY_TSV, list(rows[0].keys()), rows)
        done = json.loads((src / "DONE.json").read_text())
        done["x3scale_view_of"] = str(src)
        common.atomic_write_json(dst / "DONE.json", done)
        for sub in (generate.BG_OUT, generate.REJECT_DIR):
            if (src / sub).exists():
                (dst / sub).symlink_to((src / sub).resolve())
        for extra in (generate.REJECT_ARCHIVE, generate.REJECT_INDEX):
            if (src / extra).exists():
                if str(extra).endswith(".tsv"):
                    shutil.copy2(src / extra, dst / extra)
                else:
                    (dst / extra).symlink_to((src / extra).resolve())
    sel = {"schema": "glp1r.x3scale.view/v1", "view_id": view_id, "created_utc": common.utc_now_iso(), "lineage_ids": lids,
           "backbone_sha256": {t["lineage_id"]: common.sha256_file(t["cif"]) for t in tips}, **dict(meta),
           "note": "frozen selection view of campaign-generated stage-1 tips (x3scale experiment); backbones are symlinks to the originals; never edit"}
    common.atomic_write_json(tmp / "selection.json", sel)
    os.replace(tmp, base)
    return base


# --------------------------------------------------------------------------------------------------------------------------------- recipes
def recipe_dict(*, recipe_id: str, stage: str, arm: str, view_id: str | None, view_dir: str, n_tasks: int, designs_per_task: int, seed_base: int, option: str,
                max_in_flight: int, array_concurrency: int | None, submit_mode: str, active: bool, hotspot_salt: str | None, note: str, meta: Mapping[str, Any],
                parent_recipe: str | None = None, time: str = "02:00:00", mem: str = "24G", cpus: int = 4) -> dict:
    """One stage-2 recipe of an arm on a frozen view (task k = k-th tip of the view in lineage order). Same hotspot/anchor/early-filter parameters as the autopilot's
    production stage-2 recipes (prod_ap_s2_*), so arms differ only by what is named in `x_x3scale`."""
    a = ARMS[arm]
    if not arm_bin_ok(a):
        raise ValueError(f"arm {arm}: extension lengths leave the family bin {FAMILY_BINS[a['family']]} for some tip length")
    st2: dict[str, Any] = {"parent_run": view_dir}
    if parent_recipe:
        st2["parent_recipe"] = parent_recipe
    if hotspot_salt:
        st2["hotspot_draw"] = {"mode": "tip", "salt": hotspot_salt}
    if a.get("domain") is not None:
        st2["domain"] = copy.deepcopy(a["domain"])
    else:
        st2["extension_len"] = {"choices": list(a["extension_len"])}
        st2["extension_ss_choices"] = list(a["ss"])
    params = {"model_id": "6X18_active", "crop": "design_crop", "protocol": "protein-anything", "variant": "staged_stage2", "length": {"choices": [12]},
              "tip": {"k_choices": [8], "ss_choices": ["unspecified"]}, "anchor": {"ss_choices": ["unspecified", "helix"], "len": [8, 12]},
              "hotspots": {"anchor": {"set": "anchor_core", "tiers": ["measured_function", "observed_contact"], "n": [4, 8]}}, "not_binding": {"exterior_membrane": True},
              "inverse_fold_num_sequences": 2, "diffusion_batch_size": 8, "budget": 10, "early_filter": {"overrides": {}}, "on_missing_filter": "stop_after_design", "stage2": st2}
    res: dict[str, Any] = {"job_class": "gpu_standard", "time": time, "mem": mem, "cpus": cpus, "option": option, "exclude_nodes": list(BAD_NODES)}
    sched: dict[str, Any] = {"max_in_flight": int(max_in_flight), "active": bool(active), "submit_mode": submit_mode}
    if submit_mode == "array" and array_concurrency:
        sched["array_concurrency"] = int(array_concurrency)
    raw = {"recipe_id": recipe_id, "stage": stage, "role": "generation", "family": a["family"], "backend": "boltzgen", "n_tasks_target": int(n_tasks),
           "designs_per_task": int(designs_per_task), "seeds": {"policy": "hash", "base": int(seed_base)}, "resources": res,
           "inputs": {"receptor_cif": "data/processed/structures/6X18_active/design_crop.cif", "regions": "data/processed/structures/6X18_active/regions.json",
                      "residue_map": "data/processed/structures/6X18_active/residue_map.tsv", "crop_json": "data/processed/structures/6X18_active/crop.json"},
           "prepare_command": "{{ root }}/envs/analysis/bin/python -m glp1r_design.generate prepare-task --task-dir .",
           "command": "{{ root }}/envs/analysis/bin/python -m glp1r_design.generate run-task --task-dir .\n",
           "expected_outputs": ["candidates.tsv", "lineages.tsv", "early_filter.tsv", "task_result.json"], "scheduling": sched,
           "description": f"x3scale {stage.upper()} stage 2, arm {arm} ({a['what']}): {n_tasks} tips of view {view_id or view_dir}, {designs_per_task} designs per tip, {option}",
           "hypothesis": ("stage-2 extension of many more DISTINCT accepted tips (one per tip cluster, containment-gated) adds independent productive roots; the arm tests whether its "
                          "length bin / extension secondary structure raises structural diversity (non-single-helix, longer chains) without losing acceptance"),
           "measurement": ("early-filter acceptance per diffusion sample and per tip (Wilson / tip bootstrap), roots with >= 1 pass, topology (DSSP), pose/backbone clusters per root, "
                           "known-agonist similarity rule vs length, Boltz-2 receptor-template-only triage of >= 24 sequences per arm; chains of one tip are NOT independent lineages"),
           "params": params, "x_x3scale": {"arm": arm, "view": view_id, "note": note, **dict(meta)}}
    return raw


def recipe_text(raw: Mapping[str, Any]) -> str:
    head = ("# x3scale (experimenter) stage-2 recipe, arm %s. INACTIVE until the integrator activates it (set scheduling.active: true; the controller reads recipes every tick).\n"
            "# Provenance: every task's file input is a BACKBONE GENERATED IN THIS CAMPAIGN (production stage-1 tip, receptor-only conditioning) copied with its sha256; parent lineage and\n"
            "#   tip sequence are recorded in optimization_steps; receptor residues only for hotspots (regions.json); no ligand sequence or coordinates enter any input.\n"
            "# Nothing here is experimental evidence; acceptance = the frozen early filter (configs/geometry.yaml early_filter), a native-relative screening convention.\n") % raw["x_x3scale"]["arm"]
    return head + yaml.safe_dump(dict(raw), sort_keys=False, width=170)


# --------------------------------------------------------------------------------------------------------------------------------- CLI
def load_tip_table(data: Path = DATA) -> pd.DataFrame:
    t = pd.read_csv(data / "tips_state.tsv", sep="\t", low_memory=False)
    c = pd.read_csv(data / "tip_clusters_global.tsv", sep="\t")
    t = t.merge(c, on="lineage_id", how="left", validate="one_to_one")
    t["claimed"] = t.claimed.fillna("").astype(str) != ""
    if t.gcluster.isna().any():
        raise SystemExit("tips without a global cluster: re-run reports/genexp_x3scale_data/tip_clusters_global.py")
    return t


def cmd_select(a: argparse.Namespace) -> int:
    t = load_tip_table(Path(a.data))
    reg = claim_registry(ROOT)                                               # fresh claims: the table may be older than a view built meanwhile
    t["claimed"] = t.claimed | t.lineage_id.isin(list(reg))
    sel = select_tips(t, gate=a.gate, k_max=a.k_max, draw_cap=a.draw_cap, salt=a.salt, n_max=a.n_max)
    sel = sel.sort_values("order")
    out = Path(a.out)
    sel.to_csv(out, sep="\t", index=False)
    print(json.dumps({"selected": int(len(sel)), "tier": sel.tier.value_counts().sort_index().to_dict(), "draws": int(sel.draw_id.nunique()), "by_length": sel.length.value_counts().sort_index().to_dict(),
                      "by_run": sel.run_id.value_counts().to_dict(), "claimed_now": int(len(reg)), "out": str(out)}))
    return 0


def cmd_assign(a: argparse.Namespace) -> int:
    """Deal the selected tips out to arms (plan['arm_shares']) and, inside every arm, to resource classes (plan['resource_shares']); both deterministic, stratified by tip length."""
    sel = pd.read_csv(a.selection, sep="\t")
    plan = json.loads(Path(a.plan).read_text())
    sel = sel[sel.tier.isin(plan.get("tiers", [1, 2]))].copy()
    if plan.get("n_max"):
        sel = sel.sort_values("order").head(int(plan["n_max"]))
    for arm in plan["arm_shares"]:
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm!r} (known: {sorted(ARMS)})")
    sel["arm"] = X_assign(sel, plan["arm_shares"], f"arm|{plan['wave']}")
    sel["res"] = ""
    for arm, g in sel.groupby("arm"):
        sel.loc[g.index, "res"] = X_assign(g, plan["resource_shares"], f"res|{plan['wave']}|{arm}").values
    cols = [c for c in ("lineage_id", "run_id", "task_id", "arm", "res", "tier", "length", "draw_id", "gcluster", "tip_containment", "order") if c in sel.columns]
    sel[cols].sort_values("order").to_csv(a.out, sep="\t", index=False)
    print(json.dumps({"assigned": int(len(sel)), "by_arm_res": {f"{k[0]}/{k[1]}": int(v) for k, v in sel.groupby(["arm", "res"]).size().items()}, "out": a.out}))
    return 0


def X_assign(sel: pd.DataFrame, shares: Mapping[str, float], salt: str) -> pd.Series:
    return assign_groups(sel, shares, salt)


def cmd_views(a: argparse.Namespace) -> int:
    """Build one frozen view per (arm, resource) of an assignment table (columns lineage_id, run_id, task_id, arm, res) and write the matching recipes (INACTIVE)."""
    from glp1r_design import generate

    asg = pd.read_csv(a.assignment, sep="\t")
    plan = json.loads(Path(a.plan).read_text())                              # {arm: {res: {option, max_in_flight, array_concurrency, seed_base}}, wave, designs_per_task, ...}
    reg = claim_registry(ROOT)
    for (arm, res), g in asg.groupby(["arm", "res"]):
        view_id = f"x3s_{plan['wave']}_{arm}_{res}"
        have = [x for x in g.lineage_id if x in reg and not any(c.startswith(f"view:_x3scale_views/{view_id}") for c in reg[x])]
        if have:
            raise SystemExit(f"{view_id}: {len(have)} selected tips are already claimed elsewhere (e.g. {have[0]}: {reg[have[0]]}); re-run `select`")
        tips = []
        for rid in sorted(g.run_id.unique()):
            want = set(g[g.run_id == rid].lineage_id)
            tips += [x for x in generate.accepted_tips(rid) if x["lineage_id"] in want]
        if len(tips) != len(g):
            raise SystemExit(f"{view_id}: {len(tips)} accepted tips found for {len(g)} selected lineages")
        if a.dry_run:
            print(f"would build view {view_id} ({len(g)} tips) and recipe prod_x3scale_{plan['wave']}_{arm}_{res}")
            continue
        make_view(ROOT, tips, view_id, {"arm": arm, "res": res, "wave": plan["wave"], "rule": __doc__.strip().splitlines()[0], "gate": a.gate, "selection_table": a.assignment})
        cfg = plan["arms"][arm][res]
        raw = recipe_dict(recipe_id=f"prod_x3scale_{plan['wave']}_{arm}_{res}", stage="prod", arm=arm, view_id=view_id, view_dir=f"_x3scale_views/{view_id}", n_tasks=len(g),
                          designs_per_task=int(plan["designs_per_task"]), seed_base=int(cfg["seed_base"]), option=cfg["option"], max_in_flight=int(cfg["max_in_flight"]),
                          array_concurrency=cfg.get("array_concurrency"), submit_mode=cfg.get("submit_mode", "array"), active=False, hotspot_salt=None, note=plan.get("note", ""),
                          meta={"wave": plan["wave"], "resource_class": res, "selection_table": a.assignment, "gate_tip_containment": a.gate,
                                "disjoint_from": "every frozen view, stage-2 task parent and recipe view that existed at build time (claim_registry)"})
        f = RECIPES / f"prod_x3scale_{plan['wave']}_{arm}_{res}.yaml"
        f.write_text(recipe_text(raw))
        print("wrote", f.relative_to(ROOT), len(g), "tips; view", view_id)
    return 0


def find_duplicate_claims(root: Path = ROOT) -> tuple[int, dict[str, list[str]]]:
    """(number of x3scale view tips, {lineage: reasons}) for every tip that sits in two x3scale views or is claimed by something that is not an x3scale view / x3scale task."""
    reg = claim_registry(root)
    bad: dict[str, list[str]] = {}
    seen: dict[str, str] = {}
    n = 0
    for fn in sorted(glob.glob(str(root / "runs" / "_x3scale_views" / "*" / "selection.json"))):
        view = Path(fn).parent.name
        for lid in json.loads(Path(fn).read_text())["lineage_ids"]:
            n += 1
            if lid in seen:
                bad.setdefault(lid, []).append(f"also in x3scale view {seen[lid]}")
            seen[lid] = view
            for c in reg.get(lid, []):
                if c != f"view:_x3scale_views/{view}" and not c.startswith(("task:prod_x3scale_", "task:smoke_x3scale_")):
                    bad.setdefault(lid, []).append(c)
    return n, bad


def cmd_check(a: argparse.Namespace) -> int:
    """Duplicate guard to run BEFORE (re)activating any x3scale recipe: a tip must sit in exactly one x3scale view and must not be claimed by anything else (other experiments may have frozen
    views or created stage-2 tasks after our selection). Exit 1 and a JSON list when a lineage is claimed twice."""
    n, bad = find_duplicate_claims(ROOT)
    print(json.dumps({"x3scale_view_tips": n, "claimed_elsewhere": len(bad), "examples": dict(list(bad.items())[:5])}))
    return 1 if bad else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="write the selection table (no view, no recipe)")
    s.add_argument("--data", default=str(DATA))
    s.add_argument("--gate", type=float, default=GATE_DEFAULT)
    s.add_argument("--k-max", type=int, default=2)
    s.add_argument("--draw-cap", type=int, default=6)
    s.add_argument("--salt", default="x3scale|w1")
    s.add_argument("--n-max", type=int, default=None)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_select)
    g = sub.add_parser("assign", help="deal the selected tips out to arms and resource classes (plan json) -> assignment table")
    g.add_argument("--selection", required=True)
    g.add_argument("--plan", required=True)
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_assign)
    c = sub.add_parser("check", help="duplicate guard: every x3scale view tip is in exactly one view and claimed by nothing else (exit 1 otherwise)")
    c.set_defaults(fn=cmd_check)
    v = sub.add_parser("views", help="build frozen views + INACTIVE recipes from an assignment table and a plan json")
    v.add_argument("--assignment", required=True)
    v.add_argument("--plan", required=True)
    v.add_argument("--gate", type=float, default=GATE_DEFAULT)
    v.add_argument("--dry-run", action="store_true")
    v.set_defaults(fn=cmd_views)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

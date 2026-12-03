#!/usr/bin/env python
"""Restrained-relaxation check of the AF2 collision criterion (report: reports/af2_relaxation_check_20261018.md; preregistration block P0-P7 there, hash-locked).

Subcommands (analysis python, PYTHONNOUSERSITE=1; the relaxation itself is scripts/af2_relax_openmm.py, run UNCHANGED under the cluster module OpenMM/7.5.1-foss-2020b):
  prep     structure list + heavy-atom input PDBs by the rules of P3 (calibration controls, core nine, 40 collision-only-divergent pool candidates)
  measure  per structure: unrelaxed / R1 / R2 geometry (geometry module), displacement, energies -> <work>/meas/<id>.json   (--task/--n-tasks slice, --only ids)
  collect  merge meas/*.json -> <work>/results.tsv
  report   derive limits, classes, outcome classes, gates, proposal; write <work>/tables.md + numbers.json and assemble the report file

Everything is a screening statistic of predicted structures. Energies are reported and never used as a score. No registered class is changed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONNOUSERSITE", "1")
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("GLP1R_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

W = ROOT / "tmp" / "relax_20261018"
REPORT = ROOT / "reports" / "af2_relaxation_check_20261018.md"
LOCK = W / "prereg_lock.txt"
SNAP = ROOT / "reports" / "snapshots" / "ledger_20261018_1815"
SANDBOX = ROOT / "tmp" / "cl_20261018" / "strict_conservative"
CORE9_TSV = ROOT / "reports" / "core9_selection_20261018.tsv"
RUN_MATURE = ROOT / "runs" / "20261013_controls_001" / "controls" / "results_structures.tsv"
RUN_EXT = ROOT / "runs" / "20261015_controls_001" / "controls" / "results_structures.tsv"
PB, PE = "<!-- PREREG-BEGIN -->", "<!-- PREREG-END -->"

MODELS = ("6X18_active", "7KI0_active")
SCENARIOS = ("mature", "met_extended")
CONDS = [(m, s) for m in MODELS for s in SCENARIOS]
CTRL_CLASS = {"CTRL-GLP1-7-36NH2": "full_agonist", "CTRL-GLP1-7-37": "full_agonist", "CTRL-EXENDIN4": "full_agonist", "CTRL-GLP1-9-36NH2": "partial_agonist",
              "CTRL-EXENDIN9-39": "antagonist", "CTRL-EXENDIN-P5": "other_agonist", "CTRL-OXM": "other_agonist"}
CLASS_ORDER = ["full_agonist", "other_agonist", "partial_agonist", "antagonist", "decoy"]
GEOM_COLS = ["geom_n_severe_overlaps", "geom_contact_class", "geom_reverse_orientation", "geom_mem_atoms_exterior_n", "geom_tip_contact_fraction", "geom_tip_containment"]
STAGES = ("unrel", "r1", "r2")
RMSD_TOL_A = 1.0


# ------------------------------------------------------------------------------------------------------------------------------ helpers

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def prereg_check() -> str:
    text = REPORT.read_text()
    a, b = text.index(PB), text.index(PE) + len(PE)
    h = hashlib.sha256(text[a:b].encode()).hexdigest()
    locked = next(ln.split()[1] for ln in LOCK.read_text().splitlines() if ln.startswith("sha256 "))
    if h != locked:
        raise SystemExit(f"preregistration block differs from the lock ({h[:12]} != {locked[:12]}); refusing to run")
    return h


def abspath(p: str) -> str:
    return p if os.path.isabs(p) else str(ROOT / p)


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def ckey(model: str, scen: str) -> str:
    return f"{model.split('_')[0]}_{scen}"


# ------------------------------------------------------------------------------------------------------------------------------ prep

def control_structures() -> pd.DataFrame:
    frames = []
    for f, scen in ((RUN_MATURE, "mature"), (RUN_EXT, "met_extended")):
        c = pd.read_csv(f, sep="\t", low_memory=False)
        c = c[(c.predictor == "af2") & c.receptor_model_id.isin(MODELS) & (c.terminal_scenario == scen)]
        c = c[c.binder_id.isin(CTRL_CLASS) | c.binder_id.astype(str).str.startswith("DECOY-SHUF")].copy()
        c["analysis_class"] = [CTRL_CLASS.get(b, "decoy") for b in c.binder_id]
        c["score"] = 0.8 * pd.to_numeric(c.pred_iptm, errors="coerce") + 0.2 * pd.to_numeric(c.pred_ptm, errors="coerce")
        c["saved_model"] = False
        for _, g in c.groupby(["binder_id", "receptor_model_id", "terminal_scenario"]):
            c.loc[g.sort_values(["score", "replicate"], ascending=[False, True]).index[0], "saved_model"] = True
        frames.append(c)
    c = pd.concat(frames, ignore_index=True)
    rows = []
    for _, r in c.iterrows():
        rows.append({"id": f"ctrl__{r.receptor_model_id}__{r.terminal_scenario}__{r.binder_id}__{r.replicate}", "set": "calibration", "object": r.binder_id,
                     "analysis_class": r.analysis_class, "receptor_model_id": r.receptor_model_id, "terminal_scenario": r.terminal_scenario, "replicate": r.replicate,
                     "saved_model": bool(r.saved_model), "rank_position": "", "structure_path": abspath(str(r.structure_path)), "receptor_chain": r.receptor_chain,
                     "designed_chain": r.designed_chain, "design_first_residue": int(r.design_first_residue), "design_last_residue": int(r.design_last_residue),
                     **{f"stored_{k[5:]}": r.get(k) for k in GEOM_COLS}})
    return pd.DataFrame(rows)


def candidate_structures(cand_ids: list[str], ranks: dict[str, int], setname: str, pred: pd.DataFrame, cache: dict) -> tuple[list[dict], list[str]]:
    """Rows for the four applicable AF2 conditions of every candidate (saved model). Returns (rows, candidates without all four structures)."""
    import cross_model_support as CMS
    a = pred[(pred.predictor == "af2_multimer_v3") & (pred.status == "ok") & pred.stratum_valid.astype(bool) & (pred.template_mode == "receptor_template_only") & pred.cand_id.isin(cand_ids)]
    out, missing = [], []
    for cid in cand_ids:
        g = a[a.cand_id == cid]
        rr = []
        for (m, s) in CONDS:
            x = g[(g.model_id == m) & (g.terminal_scenario == s)]
            if len(x) != 1:
                rr = None
                break
            r = x.iloc[0]
            p = abspath(str(r.structure_path))
            td = ROOT / str(r.structure_path).split("/af2/")[0]
            if td not in cache:
                cache[td] = pd.read_csv(td / "predictions.tsv", sep="\t", usecols=["prediction_id", "design_first_residue", "design_last_residue"]).set_index("prediction_id")
            if not os.path.exists(p) or r.prediction_id not in cache[td].index:
                rr = None
                break
            sp = cache[td].loc[r.prediction_id]
            rr.append({"id": f"cand__{m}__{s}__{cid}", "set": setname, "object": cid, "analysis_class": "candidate", "receptor_model_id": m, "terminal_scenario": s,
                       "replicate": str(r.structure_path).split("/")[-1].split("__")[1], "saved_model": True, "rank_position": ranks[cid], "structure_path": p,
                       "receptor_chain": r.receptor_chain_id, "designed_chain": r.designed_chain_id, "design_first_residue": int(sp.design_first_residue),
                       "design_last_residue": int(sp.design_last_residue), **{f"stored_{k[5:]}": r.get(k) for k in GEOM_COLS}})
        if rr is None:
            missing.append(cid)
        else:
            out.extend(rr)
    return out, missing


def cmd_prep(a: argparse.Namespace) -> int:
    import gemmi
    import af2_relax_prep as RP
    h = prereg_check()
    (W / "in").mkdir(parents=True, exist_ok=True)
    core9 = pd.read_csv(CORE9_TSV, sep="\t")
    cand = pd.read_csv(SANDBOX / "reports" / "cross_model_support_candidates.tsv", sep="\t")
    ranks = dict(zip(cand.cand_id, cand.rank_position.astype(int)))
    co = cand[(cand.af2_class == "divergent") & (cand.af2_k_pose_only == 4)].sort_values("rank_position")
    pred = pd.read_parquet(SNAP / "predictions.parquet")
    cache: dict = {}
    nine_ids = list(core9.sort_values("rank_position").cand_id) if "rank_position" in core9.columns else list(core9.cand_id)
    nine_rows, nine_missing = candidate_structures(nine_ids, ranks, "core9", pred, cache)
    pool_ids, pool_rows, skipped = [], [], []
    for cid in co.cand_id:
        if len(pool_ids) >= 40:
            break
        rows, miss = candidate_structures([cid], ranks, "pool40", pred, cache)
        if miss:
            skipped.append(cid)
            continue
        pool_ids.append(cid)
        pool_rows.extend(rows)
    ctrl = control_structures()
    ctrl["_o"] = ctrl.analysis_class.map({c: i for i, c in enumerate(CLASS_ORDER)})
    ctrl = ctrl.sort_values(["_o", "terminal_scenario", "receptor_model_id", "object", "replicate"], ascending=[True, False, True, True, True]).drop(columns="_o")
    df = pd.concat([pd.DataFrame(nine_rows), ctrl, pd.DataFrame(pool_rows)], ignore_index=True)
    assert df.id.is_unique, "duplicate structure ids"
    added = 0
    for _, r in df.iterrows():
        st = gemmi.read_structure(r.structure_path)
        st.setup_entities()
        st.remove_alternative_conformations()
        st.remove_hydrogens()
        names = [ch.name for ch in st[0]]
        if set(names) != {str(r.receptor_chain), str(r.designed_chain)} or str(r.receptor_chain) != "A" or str(r.designed_chain) != "B":
            raise SystemExit(f"{r.id}: unexpected chains {names}")
        added += RP.add_missing_oxt(st)
        st.write_pdb(str(W / "in" / f"{r.id}.pdb"))
    atomic_write(W / "structures.tsv", df.to_csv(sep="\t", index=False))
    sel = {"prereg_sha256": h, "n_structures": int(len(df)), "n_calibration": int((df.set == "calibration").sum()), "n_core9": int((df.set == "core9").sum()), "n_pool40": int((df.set == "pool40").sum()),
           "n_pool_candidates_total": int(len(cand)), "n_collision_only_divergent_in_pool": int(len(co)), "pool40": pool_ids, "skipped_missing_structures": skipped,
           "core9_missing": nine_missing, "all_collision_only_divergent_by_rank": [[c, int(r)] for c, r in zip(co.cand_id, co.rank_position)], "oxt_added": int(added),
           "sha256": {"structures": sha256_file(W / "structures.tsv"), "core9_tsv": sha256_file(CORE9_TSV), "candidates_tsv": sha256_file(SANDBOX / "reports" / "cross_model_support_candidates.tsv"),
                      "predictions_snapshot": sha256_file(SNAP / "predictions.parquet")}}
    atomic_write(W / "selection.json", json.dumps(sel, indent=1))
    print(f"{len(df)} structures: calibration {sel['n_calibration']}, core9 {sel['n_core9']}, pool40 {sel['n_pool40']} ({len(pool_ids)} candidates, skipped {len(skipped)}); OXT added {added}")
    return 0


# ------------------------------------------------------------------------------------------------------------------------------ measure

def read_atoms(path: Path) -> dict:
    import gemmi
    st = gemmi.read_structure(str(path))
    out = {}
    for ch in st[0]:
        for res in ch:
            for at in res:
                if at.element.name == "H":
                    continue
                out[(ch.name, int(res.seqid.num), at.name)] = (at.pos.x, at.pos.y, at.pos.z)
    return out


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and translation t such that P @ R.T + t best matches Q (least squares)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, qc - pc @ R.T


def displacement(inp: dict, rel: dict, first: int) -> dict:
    keys = [k for k in inp if k in rel]
    n_missing = len(inp) - len(keys)
    X0 = np.array([inp[k] for k in keys])
    X1 = np.array([rel[k] for k in keys])
    ch = np.array([k[0] for k in keys])
    res = np.array([k[1] for k in keys])
    nm = np.array([k[2] for k in keys])
    d = np.linalg.norm(X1 - X0, axis=1)
    lig, rec = ch == "B", ch == "A"
    bb = np.isin(nm, ["N", "CA", "C", "O"])
    out = {"n_atoms_unmatched": int(n_missing)}
    out["ligand_heavy_rmsd_A"] = float(np.sqrt((d[lig] ** 2).mean()))
    out["ligand_ca_rmsd_A"] = float(np.sqrt((d[lig & (nm == "CA")] ** 2).mean()))
    tip = lig & (nm == "CA") & (res >= first) & (res < first + 8)
    out["tip_ca_rmsd_A"] = float(np.sqrt((d[tip] ** 2).mean())) if tip.any() else float("nan")
    out["ligand_max_atom_A"] = float(d[lig].max())
    core = rec & bb
    out["receptor_core_rmsd_A"] = float(np.sqrt((d[core] ** 2).mean()))
    out["receptor_core_max_A"] = float(d[core].max())
    ligxyz = X0[lig]
    from scipy.spatial import cKDTree
    t = cKDTree(ligxyz)
    near = t.query_ball_point(X0[rec], r=5.0)
    shell_res = set(res[rec][[i for i, v in enumerate(near) if v]].tolist())
    shell = rec & np.isin(res, list(shell_res))
    out["interface_shell_rmsd_A"] = float(np.sqrt((d[shell] ** 2).mean())) if shell.any() else float("nan")
    out["interface_shell_n_residues"] = len(shell_res)
    R, tr = kabsch(X1[core], X0[core])
    Xs = X1[lig] @ R.T + tr
    out["ligand_heavy_rmsd_superposed_A"] = float(np.sqrt(((Xs - X0[lig]) ** 2).sum(1).mean()))
    return out


def geom(path: str, model: str, rchain: str, dchain: str, first, last, P) -> dict:
    import af2_calibration_lib as L
    from glp1r_design import geometry as G
    ref, cx = L.load(path, model, rchain, dchain, first, last, P)
    c = L.counts_by_threshold(ref, cx, P)
    m = G.measure_structure(cx, ref, P, want_detail=False, chemistry=False, backbone=False)
    r = m.record
    return {"n_severe": c["n_severe"], "n_moderate": c["n_moderate"], "contact_class": r.get("geom_contact_class"), "reverse": r.get("geom_reverse_orientation"),
            "exterior": r.get("geom_mem_atoms_exterior_n"), "tip_fraction": r.get("geom_tip_contact_fraction"), "containment": r.get("geom_tip_containment"),
            "n_severe_record": r.get("geom_n_severe_overlaps")}


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and math.isnan(o):
        return None
    return o


def measure_one(r: pd.Series, P) -> dict:
    rec: dict = {"id": r["id"]}
    try:
        rec["unrel"] = geom(r.structure_path, r.receptor_model_id, str(r.receptor_chain), str(r.designed_chain), r.design_first_residue, r.design_last_residue, P)
    except Exception as e:
        rec["unrel"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    main, ref = W / "logs" / f"{r['id']}.json", W / "logs_ref" / f"{r['id']}.json"
    log, suffix = None, ""
    if main.exists():
        log = json.loads(main.read_text())
    if (log is None or log.get("status") != "ok") and ref.exists():
        lr = json.loads(ref.read_text())
        if lr.get("status") == "ok":
            log, suffix = lr, "_ref"
    rec["relax_status"] = log.get("status") if log else "missing"
    rec["relax_error"] = (log or {}).get("error", "")
    if log is None or log.get("status") != "ok":
        if main.exists() and ref.exists():
            rec["relax_error"] = f"{rec['relax_error']} | reference fallback: {json.loads(ref.read_text()).get('error', json.loads(ref.read_text()).get('status'))}"
        return rec
    rec["relax_platform"] = log.get("platform")
    rec["relax_seconds"] = log.get("total_seconds")
    rec["n_rounds"] = len(log["rounds"])
    rec["E_r1_before_kJ"], rec["E_r1_after_kJ"] = log["rounds"][0]["E_before_kJ"], log["rounds"][0]["E_after_kJ"]
    rec["E_final_after_kJ"] = log["rounds"][-1]["E_after_kJ"]
    inp = read_atoms(W / "in" / f"{r['id']}.pdb")
    for tag in ("r1", "r2"):
        pdb = W / f"{tag}{suffix}" / f"{r['id']}.pdb"
        try:
            rec[tag] = geom(str(pdb), r.receptor_model_id, "A", "B", r.design_first_residue, r.design_last_residue, P)
            rec[tag + "_disp"] = displacement(inp, read_atoms(pdb), int(r.design_first_residue))
        except Exception as e:
            rec[tag] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    return rec


def cmd_measure(a: argparse.Namespace) -> int:
    from glp1r_design import geometry as G
    prereg_check()
    st = pd.read_csv(W / "structures.tsv", sep="\t")
    ids = list(st.id)
    mine = a.only if a.only else ids[a.task::a.n_tasks]
    (W / "meas").mkdir(exist_ok=True)
    P = G.load_params()
    for sid in mine:
        out = W / "meas" / f"{sid}.json"
        if out.exists() and not a.force:
            print(f"skip {sid}", flush=True)
            continue
        t0 = time.time()
        rec = measure_one(st[st.id == sid].iloc[0], P)
        atomic_write(out, json.dumps(rec, default=jsonable, indent=1))
        print(f"measured {sid}: relax {rec['relax_status']} ({time.time() - t0:.1f}s)", flush=True)
    return 0


def cmd_collect(a: argparse.Namespace) -> int:
    st = pd.read_csv(W / "structures.tsv", sep="\t")
    rows = []
    for _, r in st.iterrows():
        f = W / "meas" / f"{r['id']}.json"
        row = r.to_dict()
        if not f.exists():
            row["relax_status"] = "not_measured"
            rows.append(row)
            continue
        m = json.loads(f.read_text())
        for k in ("relax_status", "relax_error", "relax_platform", "relax_seconds", "n_rounds", "E_r1_before_kJ", "E_r1_after_kJ", "E_final_after_kJ"):
            row[k] = m.get(k)
        for s in STAGES:
            for k, v in (m.get(s) or {}).items():
                row[f"{s}_{k}"] = v
        for tag in ("r1", "r2"):
            for k, v in (m.get(tag + "_disp") or {}).items():
                row[f"{tag}_{k}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    atomic_write(W / "results.tsv", df.to_csv(sep="\t", index=False))
    print(f"results.tsv: {len(df)} rows; relax status {df.relax_status.value_counts().to_dict()}")
    return 0


# ------------------------------------------------------------------------------------------------------------------------------ analysis

def thresholds():
    import cross_model_support as CMS
    return CMS, CMS.load_thresholds(SNAP / "configs" / "geometry.yaml", SNAP / "configs" / "predictor_criteria.yaml")


def stage_frame(df: pd.DataFrame, s: str) -> pd.DataFrame:
    return pd.DataFrame({"geom_contact_class": df[f"{s}_contact_class"], "geom_reverse_orientation": df[f"{s}_reverse"], "geom_mem_atoms_exterior_n": df[f"{s}_exterior"],
                         "geom_tip_contact_fraction": df[f"{s}_tip_fraction"], "geom_tip_containment": df[f"{s}_containment"], "geom_n_severe_overlaps": df[f"{s}_n_severe"]}, index=df.index)


def percentile_floor(v: np.ndarray, q: float = 90.0) -> tuple[float, int]:
    p = float(np.percentile(v, q))
    return p, int(math.floor(p + 1e-9))


def auc_low_is_good(count_pos: np.ndarray, count_neg: np.ndarray) -> float:
    if len(count_pos) == 0 or len(count_neg) == 0:
        return float("nan")
    p, n = np.asarray(count_pos, float)[:, None], np.asarray(count_neg, float)[None, :]
    return float(((p < n).sum() + 0.5 * (p == n).sum()) / (p.shape[0] * n.shape[1]))


def md_table(df: pd.DataFrame, cols: list[str], heads: list[str] | None = None) -> str:
    heads = heads or cols
    lines = ["| " + " | ".join(heads) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("n/a" if math.isnan(v) else (f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def f3(x) -> str:
    return "n/a" if not len(pd.to_numeric(pd.Series(x), errors="coerce").dropna()) else f"{med(x):.0f} / {q(x, 90):.0f} / {mx(x):.0f}"


def fmt_list(x) -> str:
    return " ".join(str(int(v)) if pd.notna(v) else "NA" for v in x)


EQUIV_SHARE = 0.95          # preregistered (P6, wording rule for proposal P-A)


def equivalence_statement(equiv_cal: tuple[int, int], equiv_cand: tuple[int, int]) -> str:
    """Wording rule of the preregistration (P6): if the relaxed-supported verdict equals the relaxed pose5 verdict in >= 95% of the calibration structures AND of the candidate
    structures, the report must SAY that the relaxed-collision criterion is equivalent to the pose-only sensitivity and not a separate piece of evidence. The first version of this
    report printed the shares and the threshold but not the sentence (added by the verifier of 2026-10-18)."""
    ok = all(d > 0 and n / d >= EQUIV_SHARE for n, d in (equiv_cal, equiv_cand))
    if ok:
        return (" By the preregistered wording rule (P6) the relaxed-collision criterion is therefore equivalent to the pose-only sensitivity of `reports/cross_model_support.md` (P8-1) "
                "and is not a separate piece of evidence.")
    return " At least one of the two shares is below 95%, so the P6 wording rule for equivalence to the pose-only sensitivity is not triggered."


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "0/0"


def med(x) -> float:
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return float(x.median()) if len(x) else float("nan")


def q(x, qq) -> float:
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return float(np.percentile(x, qq)) if len(x) else float("nan")


def mx(x) -> float:
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return float(x.max()) if len(x) else float("nan")


def derive(df: pd.DataFrame, CMS, thr: dict) -> dict:
    """Per-structure flags and per-stage columns appended in place; returns dictionaries of limits and all numbers needed by the tables."""
    df["cond"] = [ckey(m, s) for m, s in zip(df.receptor_model_id, df.terminal_scenario)]
    df["reg_limit"] = [thr["af2_limits"][(m, s)] for m, s in zip(df.receptor_model_id, df.terminal_scenario)]
    df["ok_r1"] = (df.relax_status == "ok") & df.r1_n_severe.notna() if "r1_n_severe" in df.columns else False
    df["ok_r2"] = (df.relax_status == "ok") & df.r2_n_severe.notna() if "r2_n_severe" in df.columns else False
    df["ok_unrel"] = df.unrel_n_severe.notna()
    for s in STAGES:
        ok = df[f"ok_{s}"] if s != "unrel" else df.ok_unrel
        fl = CMS.criterion_flags(stage_frame(df, s), thr, df.reg_limit.astype("float64"))
        for c in ("dual", "forward", "no_exterior", "tip_fraction", "containment"):
            df[f"{s}_c_{c}"] = fl[c].fillna(False).astype(bool) & ok
        df[f"{s}_pose5"] = CMS.all_true(fl, CMS.POSE5) & ok
        df[f"{s}_reg_overlap_ok"] = (pd.to_numeric(df[f"{s}_n_severe"], errors="coerce") <= df.reg_limit) & ok
        df[f"{s}_supported_reg"] = df[f"{s}_pose5"] & df[f"{s}_reg_overlap_ok"]
    # pose preserved and flips (R1, R2)
    for s in ("r1", "r2"):
        flips = np.zeros(len(df), dtype=int)
        for c in ("dual", "forward", "no_exterior", "tip_fraction", "containment"):
            flips += (df[f"{s}_c_{c}"] != df[f"unrel_c_{c}"]).to_numpy().astype(int)
        df[f"{s}_n_flips"] = np.where(df[f"ok_{s}"], flips, np.nan)
        df[f"{s}_pose_preserved"] = df[f"ok_{s}"] & (pd.to_numeric(df[f"{s}_ligand_heavy_rmsd_A"], errors="coerce") <= RMSD_TOL_A) & (flips == 0)
    # relaxed limits from pose-matched full-agonist structures of calibration set
    limits: dict = {}
    for s in ("r1", "r2"):
        for (m, sc) in CONDS:
            ck = ckey(m, sc)
            g = df[(df.set == "calibration") & (df.analysis_class == "full_agonist") & (df.cond == ck) & df.unrel_pose5 & df[f"ok_{s}"]]
            n, nseq = len(g), g.object.nunique()
            if n >= 10 and nseq >= 3:
                p90, fl_ = percentile_floor(g[f"{s}_n_severe"].to_numpy(float))
                limits[(s, ck)] = {"status": "calibrated", "n": n, "n_seq": nseq, "p90": p90, "limit": fl_, "max": float(g[f"{s}_n_severe"].max())}
            else:
                limits[(s, ck)] = {"status": "not_evaluable", "n": n, "n_seq": nseq, "p90": None, "limit": None, "max": None}
    for s in ("r1", "r2"):
        L = np.array([limits[(s, c)]["limit"] if limits[(s, c)]["limit"] is not None else np.nan for c in df.cond], dtype=float)
        df[f"{s}_L"] = L
        df[f"{s}_col_ok"] = (pd.to_numeric(df[f"{s}_n_severe"], errors="coerce") <= L) & df[f"ok_{s}"] & ~np.isnan(L)
        df[f"{s}_rel_supported"] = df[f"{s}_pose5"] & df[f"{s}_col_ok"]
        # outcome class for structures with unrelaxed pose5 true and registered collision failure; wrong-pose outcomes otherwise
        out = []
        for _, r in df.iterrows():
            if not r.ok_unrel:
                out.append("")
            elif r.unrel_pose5 and not r.unrel_reg_overlap_ok:
                if not r[f"ok_{s}"]:
                    out.append("D")
                elif not r[f"{s}_pose_preserved"]:
                    out.append("C")
                elif not r[f"{s}_col_ok"]:
                    out.append("B")
                else:
                    out.append("A")
            elif not r.unrel_pose5:
                out.append("W_failed" if not r[f"ok_{s}"] else ("W_right" if r[f"{s}_pose5"] else "W_stays"))
            else:
                out.append("-")
        df[f"{s}_outcome"] = out
    return limits


def cmd_report(a: argparse.Namespace) -> int:
    h = prereg_check()
    CMS, thr = thresholds()
    df = pd.read_csv(W / "results.tsv", sep="\t", low_memory=False)
    df["relax_error"] = df["relax_error"].fillna("") if "relax_error" in df.columns else ""
    sel = json.loads((W / "selection.json").read_text())
    limits = derive(df, CMS, thr)
    cal = df[df.set == "calibration"].copy()
    nine = df[df.set == "core9"].copy()
    pool = df[df.set == "pool40"].copy()
    num: dict = {"prereg_sha256": h, "limits": {f"{s}|{c}": v for (s, c), v in limits.items()}}
    T: list[str] = []

    # ---------------------------------------------------------------- R0 run record
    n_tot = len(df)
    stat = df.relax_status.value_counts().to_dict()
    mism = df[df.ok_unrel].copy()
    chk_rows = []
    for _, r in mism.iterrows():
        bad = []
        if pd.notna(r.stored_n_severe_overlaps) and int(r.unrel_n_severe) != int(r.stored_n_severe_overlaps):
            bad.append(f"severe {r.unrel_n_severe} vs stored {r.stored_n_severe_overlaps}")
        if pd.notna(r.stored_contact_class) and str(r.unrel_contact_class) != str(r.stored_contact_class):
            bad.append(f"class {r.unrel_contact_class} vs {r.stored_contact_class}")
        for a_, b_, nm in (("unrel_tip_fraction", "stored_tip_contact_fraction", "tip"), ("unrel_containment", "stored_tip_containment", "containment")):
            if pd.notna(r[b_]) and abs(float(r[a_]) - float(r[b_])) > 5e-4:
                bad.append(f"{nm} {r[a_]} vs {r[b_]}")
        if bad:
            chk_rows.append((r["id"], "; ".join(bad)))
    secs = pd.to_numeric(df.relax_seconds, errors="coerce")
    plat = df.relax_platform.value_counts().to_dict() if "relax_platform" in df.columns else {}
    T.append("## R0. Run record\n")
    T.append(f"* Structures in the list: {n_tot} (calibration {int((df.set == 'calibration').sum())}, core nine {int((df.set == 'core9').sum())}, pool sample {int((df.set == 'pool40').sum())}). Relaxation status: {stat}; platform of the successful runs: {plat}. Wall time per structure on the compute node (8 threads, CPU platform): median {secs.median():.0f} s, p90 {secs.quantile(0.9):.0f} s, max {secs.max():.0f} s.")
    T.append(f"* Unrelaxed re-measurement against the stored values of the same structures (severe-overlap count, contact class, tip fraction, containment): {int(df.ok_unrel.sum()) - len(chk_rows)}/{int(df.ok_unrel.sum())} reproduced; mismatches: {len(chk_rows)}" + ("" if not chk_rows else " (" + "; ".join(f"{i}: {m}" for i, m in chk_rows[:10]) + ")") + ".")
    fails = df[df.relax_status != "ok"]
    if len(fails):
        T.append("* Structures without a relaxed model (never counted as a pass): " + "; ".join(f"{r['id']} [{r.set}] ({str(r.relax_error)[:90]})" for _, r in fails.iterrows()) + ".")
    else:
        T.append("* Structures without a relaxed model: none.")
    dE = pd.to_numeric(df.E_r1_after_kJ, errors="coerce") - pd.to_numeric(df.E_r1_before_kJ, errors="coerce")
    T.append("* Energy change of the first minimisation (OpenMM potential energy of the restrained system, R1 after minus before, kJ/mol; reported only, never used as a score or criterion; the energy is not comparable between CPU and Reference platform runs): median " + ", ".join(f"{nm} {med(dE[df.set == k]):.3g}" for nm, k in (("calibration", "calibration"), ("core nine", "core9"), ("pool sample", "pool40"))) + ".")
    okd = df[df.relax_status == "ok"].copy()
    okd["stalled"] = pd.to_numeric(okd.E_r1_after_kJ, errors="coerce") > 0
    T.append("\n**R0b. Minimiser diagnostics (post hoc: added after the first look at the results; descriptive only, not part of the preregistered gates).** `R1 final energy > 0` marks a first minimisation that stopped before convergence (converged structures end near -2.5e4 to -4.5e4 kJ/mol; the stalled ones start from energies up to 1e19 kJ/mol caused by nearly coincident atoms after hydrogen placement, and in most of them the receptor core does not move at all in R1: core RMSD exactly 0).\n")
    rows = []
    for nm, k in (("calibration", "calibration"), ("core nine", "core9"), ("pool sample", "pool40"), ("all", None)):
        g = okd if k is None else okd[okd.set == k]
        rows.append({"set": nm, "ok": len(g), "stalled": int(g.stalled.sum()), "r1_left": int((g.r1_n_severe > 0).sum()), "r1_left_stalled": int(((g.r1_n_severe > 0) & g.stalled).sum()),
                     "r2_rounds": int((g.n_rounds > 1).sum()), "r2_left": int((g.r2_n_severe > 0).sum())})
    T.append(md_table(pd.DataFrame(rows), ["set", "ok", "stalled", "r1_left", "r1_left_stalled", "r2_rounds", "r2_left"],
                      ["set", "relaxed ok", "R1 final energy > 0 (stalled)", "R1 left >= 1 severe overlap", "of which stalled", "needed R2 rounds", "R2 left >= 1 severe overlap"]))
    rl = okd[okd.r2_n_severe > 0]
    if len(rl):
        T.append("\nStructures with a severe overlap left after R2 (clashes that are not removed by local side-chain motion under this protocol): " + "; ".join(f"{r['id'].replace('G1R-', '')} [{r.set}] {int(r.unrel_n_severe)} -> R1 {int(r.r1_n_severe)} -> R2 {int(r.r2_n_severe)}" for _, r in rl.iterrows()) + ".")
    num["R0b"] = {"rows": rows, "r2_left_ids": rl["id"].tolist()}
    num["R0"] = {"n": n_tot, "status": stat, "mismatches": chk_rows, "sec_median": float(secs.median()), "sec_p90": float(secs.quantile(0.9)), "sec_max": float(secs.max())}

    # ---------------------------------------------------------------- calibration
    T.append("\n## 1. Calibration set: controls (AF2, all five models per control and condition)\n")
    T.append("Registered limit = control-matched unrelaxed limit (6X18 `mature` 7, 6X18 Met-extended 4, 7KI0 `mature` 6, 7KI0 Met-extended 7). Relaxed limit = floor of the 90th percentile of the relaxed severe-overlap count of the pose-matched full-agonist structures of the condition (P5; section 1.2). `pose5` = the five pose criteria. Counts are severe overlaps (> 1.0 A).\n")
    T.append("### 1.1 Severe overlaps before and after relaxation, by class and condition\n")
    rows = []
    for cls in CLASS_ORDER:
        for (m, sc) in CONDS:
            ck = ckey(m, sc)
            g = cal[(cal.analysis_class == cls) & (cal.cond == ck)]
            if not len(g):
                continue
            g1, g2 = g[g.ok_r1], g[g.ok_r2]
            rows.append({"class": cls, "condition": ck, "n": len(g), "n_seq": g.object.nunique(), "relaxed_ok": f"{len(g1)}/{len(g)}", "pose5_unrelaxed": f"{int(g.unrel_pose5.sum())}/{len(g)}",
                         "reg_limit": int(g.reg_limit.iloc[0]), "unrel_med_p90_max": f3(g.unrel_n_severe),
                         "within_reg_unrel": pct(int(g.unrel_reg_overlap_ok.sum()), len(g)), "R1_med_p90_max": f3(g1.r1_n_severe),
                         "R1_zero": pct(int((g1.r1_n_severe == 0).sum()), len(g1)), "R2_med_p90_max": f3(g2.r2_n_severe),
                         "R2_zero": pct(int((g2.r2_n_severe == 0).sum()), len(g2))})
    T.append(md_table(pd.DataFrame(rows), ["class", "condition", "n", "n_seq", "relaxed_ok", "pose5_unrelaxed", "reg_limit", "unrel_med_p90_max", "within_reg_unrel", "R1_med_p90_max", "R1_zero", "R2_med_p90_max", "R2_zero"],
                      ["class", "condition", "n", "sequences", "relaxed ok", "pose5 unrelaxed", "registered limit", "unrelaxed median / p90 / max", "within registered limit (unrelaxed)", "R1 median / p90 / max", "R1 = 0", "R2 median / p90 / max", "R2 = 0"]))
    T.append("\n### 1.2 Relaxed limits derived from the pose-matched full agonists (rule of P5), next to the registered ones\n")
    rows = []
    for (m, sc) in CONDS:
        ck = ckey(m, sc)
        row = {"condition": ck, "reg": str(thr["af2_limits"][(m, sc)])}
        for s_ in ("r1", "r2"):
            e = limits[(s_, ck)]
            row.update({f"{s_}_status": e["status"], f"{s_}_n": str(e["n"]), f"{s_}_n_seq": str(e["n_seq"]), f"{s_}_p90": "n/a" if e["p90"] is None else f"{e['p90']:.1f}",
                        f"{s_}_limit": "n/a" if e["limit"] is None else str(e["limit"]), f"{s_}_max": "n/a" if e["max"] is None else f"{e['max']:.0f}"})
        rows.append(row)
    d = pd.DataFrame(rows)
    T.append(md_table(d, ["condition", "reg", "r1_status", "r1_n", "r1_n_seq", "r1_p90", "r1_limit", "r1_max", "r2_status", "r2_n", "r2_n_seq", "r2_p90", "r2_limit", "r2_max"],
                      ["condition", "registered limit", "R1 status", "R1 n", "R1 seq.", "R1 p90", "R1 relaxed limit", "R1 max", "R2 status", "R2 n", "R2 seq.", "R2 p90", "R2 relaxed limit", "R2 max"]))
    T.append("\n### 1.3 Pose stability (R1; R2 in the last two columns)\n")
    rows = []
    for cls in CLASS_ORDER + ["ALL"]:
        g = cal if cls == "ALL" else cal[cal.analysis_class == cls]
        g1, g2 = g[g.ok_r1], g[g.ok_r2]
        rows.append({"class": cls, "n_ok": f"{len(g1)}/{len(g)}", "lig_med": med(g1.r1_ligand_heavy_rmsd_A), "lig_p90": q(g1.r1_ligand_heavy_rmsd_A, 90), "lig_max": mx(g1.r1_ligand_heavy_rmsd_A), "tip_med": med(g1.r1_tip_ca_rmsd_A),
                     "core_med": med(g1.r1_receptor_core_rmsd_A), "shell_med": med(g1.r1_interface_shell_rmsd_A), "sup_med": med(g1.r1_ligand_heavy_rmsd_superposed_A), "flips": f"{int((g1.r1_n_flips > 0).sum())}/{len(g1)}",
                     "preserved": pct(int(g1.r1_pose_preserved.sum()), len(g1)), "r2_lig_max": mx(g2.r2_ligand_heavy_rmsd_A), "r2_preserved": pct(int(g2.r2_pose_preserved.sum()), len(g2))})
    T.append(md_table(pd.DataFrame(rows), ["class", "n_ok", "lig_med", "lig_p90", "lig_max", "tip_med", "core_med", "shell_med", "sup_med", "flips", "preserved", "r2_lig_max", "r2_preserved"],
                      ["class", "relaxed ok", "ligand heavy RMSD median (A)", "p90", "max", "tip C-alpha RMSD median", "receptor core RMSD median", "interface-shell RMSD median", "ligand RMSD after core superposition median", "structures with a criterion flip", "pose preserved", "R2 ligand RMSD max", "R2 pose preserved"]))
    fl_rows = []
    for c in ("dual", "forward", "no_exterior", "tip_fraction", "containment"):
        g = cal[cal.ok_r1]
        fl_rows.append(f"{c}: {int((g[f'r1_c_{c}'] != g[f'unrel_c_{c}']).sum())} (lost {int((g[f'unrel_c_{c}'] & ~g[f'r1_c_{c}']).sum())}, gained {int((~g[f'unrel_c_{c}'] & g[f'r1_c_{c}']).sum())})")
    T.append("\nCriterion flips R1 over all relaxed calibration structures: " + "; ".join(fl_rows) + ".")
    T.append("\n### 1.4 Wrong poses (control structures whose five pose criteria fail before relaxation)\n")
    rows = []
    for cls in CLASS_ORDER + ["ALL"]:
        g = cal if cls == "ALL" else cal[cal.analysis_class == cls]
        w = g[~g.unrel_pose5 & g.ok_unrel]
        w1, w2 = w[w.ok_r1], w[w.ok_r2]
        rows.append({"class": cls, "n_wrong": len(w), "relaxed": len(w1), "stay": f"{int((~w1.r1_pose5).sum())}/{len(w1)}", "right": int(w1.r1_pose5.sum()), "unrel_ok": pct(int(w.unrel_reg_overlap_ok.sum()), len(w)),
                     "r1_col": pct(int(w1.r1_col_ok.sum()), len(w1)), "r1_sup": int(w1.r1_rel_supported.sum()), "unrel_med": med(w.unrel_n_severe), "r1_med": med(w1.r1_n_severe), "lig_med": med(w1.r1_ligand_heavy_rmsd_A),
                     "r2_stay": f"{int((~w2.r2_pose5).sum())}/{len(w2)}", "r2_col": pct(int(w2.r2_col_ok.sum()), len(w2))})
    T.append(md_table(pd.DataFrame(rows), ["class", "n_wrong", "relaxed", "stay", "right", "unrel_ok", "r1_col", "r1_sup", "unrel_med", "r1_med", "lig_med", "r2_stay", "r2_col"],
                      ["class", "wrong-pose structures", "relaxed ok", "still pose5-false after R1", "became pose5-true", "within registered limit before relaxation", "within relaxed limit after R1", "relaxed-supported after R1", "overlaps median before", "overlaps median R1", "ligand RMSD median", "still pose5-false after R2", "within relaxed limit after R2"]))
    T.append("\n### 1.5 Information content of the collision count (AUC for separating pose5-true from pose5-false control structures by LOW count; 0.5 = none)\n")
    rows = []
    for ck in [ckey(*c) for c in CONDS] + ["ALL"]:
        g = cal if ck == "ALL" else cal[cal.cond == ck]
        g = g[g.ok_r1 & g.ok_r2]
        pos, neg = g[g.unrel_pose5], g[~g.unrel_pose5]
        rows.append({"cond": ck, "n_pos": len(pos), "n_neg": len(neg), "u": auc_low_is_good(pos.unrel_n_severe.to_numpy(float), neg.unrel_n_severe.to_numpy(float)),
                     "r1": auc_low_is_good(pos.r1_n_severe.to_numpy(float), neg.r1_n_severe.to_numpy(float)), "r2": auc_low_is_good(pos.r2_n_severe.to_numpy(float), neg.r2_n_severe.to_numpy(float))})
    T.append(md_table(pd.DataFrame(rows), ["cond", "n_pos", "n_neg", "u", "r1", "r2"], ["condition", "pose5-true n", "pose5-false n", "AUC unrelaxed", "AUC R1", "AUC R2"]))
    num["auc"] = {r["cond"]: [r["u"], r["r1"], r["r2"]] for r in rows}

    # per control sequence, saved model: k registered vs k relaxed
    T.append("\n### 1.6 Per control sequence (saved model of each condition, as for candidates): support count k registered and relaxed\n")
    rows = []
    sv = cal[cal.saved_model]
    for obj in list(CTRL_CLASS) + sorted(o for o in cal.object.unique() if o.startswith("DECOY")):
        g = sv[sv.object == obj]
        if not len(g):
            continue
        rows.append({"control": obj, "class": g.analysis_class.iloc[0], "n_cond": len(g), "k_reg": int(g.unrel_supported_reg.sum()), "k5": int(g.unrel_pose5.sum()), "k_r1": int(g.r1_rel_supported.sum()), "k5_r1": int(g.r1_pose5.sum()),
                     "k_r2": int(g.r2_rel_supported.sum()), "ovl": fmt_list(g.unrel_n_severe), "ovl_r1": fmt_list(g.r1_n_severe)})
    T.append(md_table(pd.DataFrame(rows), ["control", "class", "n_cond", "k_reg", "k5", "k_r1", "k5_r1", "k_r2", "ovl", "ovl_r1"],
                      ["control", "class", "conditions", "k registered", "k pose-only", "k relaxed R1", "k pose-only after R1", "k relaxed R2", "overlaps before (6X18 mature, 6X18 Met, 7KI0 mature, 7KI0 Met order of the table)", "overlaps after R1"]))
    T.append("\n(Order of the overlap lists = order of the saved-model rows in `results.tsv`: decoys have 6X18 only.)")

    # ---------------------------------------------------------------- gates
    def share(mask_num, mask_den):
        return int(mask_num.sum()), int(mask_den.sum())
    gates: dict = {}
    for s in ("r1", "r2"):
        ok = cal[f"ok_{s}"]
        g1 = (int(ok.sum()), len(cal))
        c = cal[ok]
        g2a = med(c[f"{s}_ligand_heavy_rmsd_A"])
        g2b = (int(c[f"{s}_pose_preserved"].sum()), len(c))
        w = c[~c.unrel_pose5]
        g3a = (int((~w[f"{s}_pose5"]).sum()), len(w))
        dec = c[c.analysis_class == "decoy"]
        g3b = int(dec[f"{s}_rel_supported"].sum())
        neg = c[c.analysis_class.isin(["antagonist", "decoy"])]
        g4 = (int(neg[f"{s}_rel_supported"].sum()), int(neg.unrel_supported_reg.sum()), len(neg))
        ag = c[c.analysis_class.isin(["full_agonist", "partial_agonist", "other_agonist"]) & c.unrel_pose5]
        g5 = (int(ag[f"{s}_rel_supported"].sum()), int(ag.unrel_supported_reg.sum()), len(ag))
        gain = (g5[0] - g5[1]) / g5[2] if g5[2] else float("nan")
        eq_cal = (int((c[f"{s}_rel_supported"] == c[f"{s}_pose5"]).sum()), len(c))
        res = {"G1": (g1[0] / g1[1] >= 0.95, g1), "G2": (g2a <= RMSD_TOL_A and g2b[0] / max(g2b[1], 1) >= 0.95, (g2a, g2b)),
               "G3": (g3a[0] / max(g3a[1], 1) >= 0.95 and g3b == 0, (g3a, g3b)), "G4": (g4[0] <= g4[1], g4), "G5": (gain >= 0.10, (g5, gain)), "equiv_cal": eq_cal}
        gates[s] = res
    candidate_all = df[df.set.isin(["core9", "pool40"])]
    eq_cand = {}
    for s in ("r1", "r2"):
        c = candidate_all[candidate_all[f"ok_{s}"]]
        eq_cand[s] = (int((c[f"{s}_rel_supported"] == c[f"{s}_pose5"]).sum()), len(c))

    def proposal(s):
        g = gates[s]
        if not (g["G2"][0] and g["G3"][0] and g["G4"][0]):
            return "P-B (keep the registered unrelaxed matched limit)"
        if not (g["G1"][0] and g["G5"][0]):
            return "P-C (no clear gain or not evaluable)"
        return "P-A (a relaxed-collision criterion is a better AF2 collision criterion on the controls, for consideration by the user)"
    num["gates"] = {s: {k: (v if k == "equiv_cal" else [bool(v[0]), v[1]]) for k, v in gates[s].items()} for s in gates}
    num["proposal"] = {s: proposal(s) for s in gates}
    num["equiv_cand"] = eq_cand

    # ---------------------------------------------------------------- core nine
    T.append("\n## 2. The core nine: the AF2 structure saved by the pipeline in each of the four applicable conditions\n")
    T.append("Outcome of a collision-failing structure (unrelaxed `pose5` true and above the registered limit): A local clash removed and pose kept (relaxed count <= relaxed limit, ligand RMSD <= 1.0 A, no criterion flip); B clash remains; C pose not preserved; D relaxation failed. `-` = no registered collision failure; W = wrong-pose (unrelaxed `pose5` false): W_stays, W_right, W_failed.\n")
    T.append(f"Relaxed limits used (R1): " + ", ".join(f"{ckey(*c)} {limits[('r1', ckey(*c))]['limit']}" for c in CONDS) + "; (R2): " + ", ".join(f"{ckey(*c)} {limits[('r2', ckey(*c))]['limit']}" for c in CONDS) + ".\n")

    def cond_rows(g: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for _, r in g.iterrows():
            rows.append({"design": r.object.replace("G1R-", ""), "cond": r.cond, "reg": int(r.reg_limit), "u": r.unrel_n_severe, "u_pose5": "yes" if r.unrel_pose5 else "NO", "r1": r.r1_n_severe, "L1": r.r1_L, "o1": r.r1_outcome,
                         "lig": r.r1_ligand_heavy_rmsd_A, "core": r.r1_receptor_core_rmsd_A, "shell": r.r1_interface_shell_rmsd_A, "p5r1": ("yes" if r.r1_pose5 else "NO") if r.ok_r1 else "fail",
                         "sup_r1": ("yes" if r.r1_rel_supported else "no") if r.ok_r1 else "fail", "r2": r.r2_n_severe, "L2": r.r2_L, "o2": r.r2_outcome, "lig2": r.r2_ligand_heavy_rmsd_A,
                         "sup_r2": ("yes" if r.r2_rel_supported else "no") if r.ok_r2 else "fail", "reg_sup": "yes" if r.unrel_supported_reg else "no"})
        return pd.DataFrame(rows)

    nr = cond_rows(nine)
    cols = ["design", "cond", "reg", "u", "u_pose5", "reg_sup", "r1", "L1", "o1", "lig", "core", "shell", "p5r1", "sup_r1", "r2", "L2", "o2", "lig2", "sup_r2"]
    heads = ["design", "condition", "registered limit", "overlaps unrelaxed", "pose5 unrelaxed", "supported (registered)", "R1 overlaps", "R1 relaxed limit", "R1 outcome", "ligand RMSD (A)", "receptor core RMSD (A)", "interface-shell RMSD (A)", "pose5 after R1", "relaxed-supported R1", "R2 overlaps", "R2 relaxed limit", "R2 outcome", "R2 ligand RMSD (A)", "relaxed-supported R2"]
    T.append(md_table(nr, cols, heads))
    T.append("\n### 2.1 Per design: registered and relaxed AF2 support count\n")
    rows = []
    for obj, g in nine.groupby("object", sort=False):
        o1, o2 = g.r1_outcome.tolist(), g.r2_outcome.tolist()
        reg_k = int(g.unrel_supported_reg.sum())
        rows.append({"design": obj.replace("G1R-", ""), "k_reg": reg_k, "cls": CMS.af2_class(reg_k), "k5": int(g.unrel_pose5.sum()), "k_r1": int(g.r1_rel_supported.sum()), "cls_r1": CMS.af2_class(int(g.r1_rel_supported.sum())),
                     "k5_r1": int(g.r1_pose5.sum()), "k_r2": int(g.r2_rel_supported.sum()), "cls_r2": CMS.af2_class(int(g.r2_rel_supported.sum())), "A": o1.count("A"), "B": o1.count("B"), "C": o1.count("C"), "D": o1.count("D"),
                     "W": sum(x.startswith("W") for x in o1), "ovl_u": fmt_list(g.unrel_n_severe), "ovl_r1": fmt_list(g.r1_n_severe),
                     "lig_max": mx(g.r1_ligand_heavy_rmsd_A)})
    t9 = pd.DataFrame(rows)
    T.append(md_table(t9, ["design", "k_reg", "cls", "k5", "k_r1", "cls_r1", "k5_r1", "k_r2", "cls_r2", "A", "B", "C", "D", "W", "ovl_u", "ovl_r1", "lig_max"],
                      ["design", "k registered", "registered class", "k pose-only", "k relaxed R1", "class relaxed R1", "k pose-only after R1", "k relaxed R2", "class relaxed R2", "A", "B", "C", "D", "wrong-pose structures", "overlaps unrelaxed (6X18 mature, 6X18 Met, 7KI0 mature, 7KI0 Met)", "overlaps after R1", "max ligand RMSD R1 (A)"]))
    num["core9"] = t9.to_dict("records")
    c9 = pd.read_csv(CORE9_TSV, sep="\t").set_index("cand_id")
    kreg = nine.groupby("object").unrel_supported_reg.sum()
    k5 = nine.groupby("object").unrel_pose5.sum()
    n_k = int(sum(int(kreg[o]) == int(c9.loc[o, "af2_k"]) for o in kreg.index))
    n_k5 = int(sum(int(k5[o]) == int(c9.loc[o, "af2_k_pose_only"]) for o in k5.index))
    T.append(f"\nConsistency with the registered table `reports/core9_selection_20261018.tsv`: the registered AF2 support count k is reproduced from the re-measured unrelaxed structures for {n_k}/{len(kreg)} designs and the pose-only count for {n_k5}/{len(k5)}.")
    n_cf = nine[nine.unrel_pose5 & ~nine.unrel_reg_overlap_ok]
    T.append(f"\nThe nine have {len(nine)} structures; {int(nine.unrel_pose5.sum())} satisfy the five pose criteria before relaxation, {len(n_cf)} of those exceed the registered collision limit. R1 outcomes of these {len(n_cf)}: A {int((n_cf.r1_outcome == 'A').sum())}, B {int((n_cf.r1_outcome == 'B').sum())}, C {int((n_cf.r1_outcome == 'C').sum())}, D {int((n_cf.r1_outcome == 'D').sum())}; R2: A {int((n_cf.r2_outcome == 'A').sum())}, B {int((n_cf.r2_outcome == 'B').sum())}, C {int((n_cf.r2_outcome == 'C').sum())}, D {int((n_cf.r2_outcome == 'D').sum())}.")
    wrong9 = nine[~nine.unrel_pose5]
    w9names = [f"{r.object.replace('G1R-', '')} {r.cond}" for _, r in wrong9.iterrows()]
    T.append(f"Structures of the nine with an unrelaxed pose failure: {len(wrong9)} ({'; '.join(w9names)}); outcome after R1: {wrong9.r1_outcome.value_counts().to_dict()}; after R2: {wrong9.r2_outcome.value_counts().to_dict()}.")

    # ---------------------------------------------------------------- pool sample
    T.append("\n## 3. Pool sample: the first 40 collision-only-divergent candidates by campaign rank\n")
    T.append("Registered AF2 class `divergent` (k = 0) for all, with the five pose criteria holding in all four conditions before relaxation, by construction (rule of P3).\n")
    rows = []
    for obj, g in pool.groupby("object", sort=False):
        o1 = g.r1_outcome.tolist()
        rows.append({"design": obj.replace("G1R-", ""), "rank": int(g.rank_position.iloc[0]), "k_reg": int(g.unrel_supported_reg.sum()), "k_r1": int(g.r1_rel_supported.sum()), "cls_r1": CMS.af2_class(int(g.r1_rel_supported.sum())),
                     "k5_r1": int(g.r1_pose5.sum()), "k_r2": int(g.r2_rel_supported.sum()), "cls_r2": CMS.af2_class(int(g.r2_rel_supported.sum())), "A": o1.count("A"), "B": o1.count("B"), "C": o1.count("C"), "D": o1.count("D"),
                     "ovl_u": fmt_list(g.unrel_n_severe), "ovl_r1": fmt_list(g.r1_n_severe), "lig_max": mx(g.r1_ligand_heavy_rmsd_A)})
    t40 = pd.DataFrame(rows)
    T.append(md_table(t40, ["design", "rank", "k_reg", "k_r1", "cls_r1", "k5_r1", "k_r2", "cls_r2", "A", "B", "C", "D", "ovl_u", "ovl_r1", "lig_max"],
                      ["design", "campaign rank", "k registered", "k relaxed R1", "class relaxed R1", "k pose-only after R1", "k relaxed R2", "class relaxed R2", "A", "B", "C", "D", "overlaps unrelaxed (conditions as in section 2.1)", "overlaps after R1", "max ligand RMSD R1 (A)"]))
    num["pool40"] = t40.to_dict("records")
    kp = pool.groupby("object").agg(k=("unrel_supported_reg", "sum"), k5=("unrel_pose5", "sum"))
    T.append(f"\nConsistency with the selection rule: {int(((kp.k == 0) & (kp.k5 == 4)).sum())}/{len(kp)} candidates re-measure as registered k = 0 with the five pose criteria holding in all four conditions.")
    T.append("\n### 3.1 Aggregate: what the relaxed class would be\n")
    xt = pd.crosstab(pd.Series(["divergent"] * len(t40), name="registered"), t40.cls_r1.rename("relaxed R1"))
    xt2 = pd.crosstab(pd.Series(["divergent"] * len(t40), name="registered"), t40.cls_r2.rename("relaxed R2"))
    T.append(f"Registered class of all {len(t40)} candidates: divergent. Class under the relaxed-collision criterion: R1 {t40.cls_r1.value_counts().to_dict()}; R2 {t40.cls_r2.value_counts().to_dict()}. Pose-only class (registered sensitivity of `reports/cross_model_support.md` P8-1): supported (k = 4) for all {len(t40)} by construction.")

    # ---------------------------------------------------------------- comparison of loss rates
    T.append("\n## 4. Do correct poses and wrong poses lose their collisions at the same rate?\n")
    T.append("Collision-failing = severe-overlap count above the registered unrelaxed limit of the condition. 'Lose' = relaxed count <= relaxed limit L (R1). Pose preserved as defined in P5.\n")
    rows = []

    def grp(name, g):
        for s in ("r1",):
            cf = g[g.ok_unrel & ~g.unrel_reg_overlap_ok]
            ok = cf[cf[f"ok_{s}"]]
            rows.append({"group": name, "structures": len(g), "collision_failing": len(cf), "relaxed_ok": len(ok), "lose": pct(int(ok[f"{s}_col_ok"].sum()), len(ok)), "lose_and_preserved": pct(int((ok[f"{s}_col_ok"] & ok[f"{s}_pose_preserved"]).sum()), len(ok)),
                         "pose_moved": pct(int((~ok[f"{s}_pose_preserved"]).sum()), len(ok)), "still_pose5": pct(int(ok[f"{s}_pose5"].sum()), len(ok)), "unrel_med": med(cf.unrel_n_severe), "r1_med": med(ok.r1_n_severe)})
    ag = cal[cal.analysis_class.isin(["full_agonist", "partial_agonist", "other_agonist"])]
    grp("controls: agonist-class, pose5 true before", ag[ag.unrel_pose5])
    grp("controls: agonist-class, pose5 false before", ag[~ag.unrel_pose5])
    grp("controls: antagonist", cal[cal.analysis_class == "antagonist"])
    grp("controls: decoys", cal[cal.analysis_class == "decoy"])
    grp("core nine, pose5 true before", nine[nine.unrel_pose5])
    grp("core nine, pose5 false before", nine[~nine.unrel_pose5])
    grp("pool sample (all pose5 true before)", pool)
    cmp_df = pd.DataFrame(rows)
    T.append(md_table(cmp_df, ["group", "structures", "collision_failing", "relaxed_ok", "lose", "lose_and_preserved", "pose_moved", "still_pose5", "unrel_med", "r1_med"],
                      ["group", "structures", "collision-failing (registered)", "relaxed ok", "lose collisions (<= relaxed limit)", "lose collisions and pose preserved", "pose not preserved", "pose5 true after R1", "overlaps median before", "overlaps median R1"]))
    num["loss_rates"] = cmp_df.to_dict("records")

    # ---------------------------------------------------------------- post hoc sensitivity: minimiser artefacts excluded
    ee = pd.to_numeric(df.E_r1_after_kJ, errors="coerce")
    ef = pd.to_numeric(df.E_final_after_kJ, errors="coerce")
    df["artefact"] = (df.relax_status == "ok") & ((ee > 0) | (ef < -1e6))
    T.append("\n### 4.1 Sensitivity (post hoc, descriptive): the same rates with minimiser artefacts excluded\n")
    T.append(f"Excluded: R1 stopped before convergence (final R1 energy > 0) or electrostatic collapse of a polar hydrogen (final energy < -1e6 kJ/mol; the heavy atoms of such a structure may be unchanged): {int(df.artefact.sum())} structures ({int((df.artefact & (df.set == 'calibration')).sum())} calibration, {int((df.artefact & (df.set == 'core9')).sum())} nine, {int((df.artefact & (df.set == 'pool40')).sum())} pool sample). Collapsed: " + (", ".join(f"{r['id'].replace('G1R-', '')} (E {r.E_final_after_kJ:.2g}, heavy atoms moved {r.r1_ligand_heavy_rmsd_A:.2f} A)" for _, r in df[(df.relax_status == 'ok') & (ef < -1e6)].iterrows()) or "none") + ".\n")
    rows = []
    for s_ in ("r1", "r2"):
        for lab, excl in (("all relaxed", False), ("artefacts excluded", True)):
            base = df[df[f"ok_{s_}"] & (~df.artefact if excl else True)]
            cf_ctrl = base[(base.set == "calibration") & base.analysis_class.isin(["full_agonist", "partial_agonist", "other_agonist"]) & base.unrel_pose5 & ~base.unrel_reg_overlap_ok]
            cf_cand = base[base.set.isin(["core9", "pool40"]) & base.unrel_pose5 & ~base.unrel_reg_overlap_ok]
            wr = base[(base.set == "calibration") & ~base.unrel_pose5]
            rows.append({"proto": s_.upper(), "subset": lab, "n": int(((base.set == "calibration")).sum()), "ctrl_lose": pct(int(cf_ctrl[f"{s_}_col_ok"].sum()), len(cf_ctrl)),
                         "ctrl_A": pct(int((cf_ctrl[f"{s_}_col_ok"] & cf_ctrl[f"{s_}_pose_preserved"]).sum()), len(cf_ctrl)), "cand_lose": pct(int(cf_cand[f"{s_}_col_ok"].sum()), len(cf_cand)),
                         "cand_A": pct(int((cf_cand[f"{s_}_col_ok"] & cf_cand[f"{s_}_pose_preserved"]).sum()), len(cf_cand)), "wrong_stay": pct(int((~wr[f"{s_}_pose5"]).sum()), len(wr))})
    T.append(md_table(pd.DataFrame(rows), ["proto", "subset", "n", "ctrl_lose", "ctrl_A", "cand_lose", "cand_A", "wrong_stay"],
                      ["protocol", "subset", "calibration structures", "collision-failing correct-pose agonist-class controls: lose collisions", "... and pose preserved (outcome A)", "collision-failing candidate structures (nine and pool sample): lose collisions", "... and pose preserved (outcome A)", "wrong-pose controls still pose5-false"]))
    num["sensitivity"] = rows
    lim_rows = []
    for s_ in ("r1", "r2"):
        for (m, sc) in CONDS:
            ck = ckey(m, sc)
            g = df[(df.set == "calibration") & (df.analysis_class == "full_agonist") & (df.cond == ck) & df.unrel_pose5 & df[f"ok_{s_}"] & ~df.artefact]
            lim_rows.append(f"{s_.upper()} {ck}: " + (f"{percentile_floor(g[f'{s_}_n_severe'].to_numpy(float))[1]} (n {len(g)})" if len(g) >= 10 else "not evaluable"))
    T.append("\nRelaxed limits re-derived with the artefacts excluded (descriptive; the preregistered limits of section 1.2 are the ones used above): " + "; ".join(lim_rows) + ".")
    num["limits_artefact_excluded"] = lim_rows

    # ---------------------------------------------------------------- gates and proposal
    T.append("\n## 5. Proposal gates (P6) evaluated on the calibration set, and the proposal\n")
    rows = []
    for s in ("r1", "r2"):
        g = gates[s]
        rows.append({"gate": f"G1 workable (>= 95% relaxed) {s.upper()}", "value": pct(*g["G1"][1]), "holds": g["G1"][0]})
        rows.append({"gate": f"G2 pose preserved (median ligand RMSD <= 1.0 A and >= 95% preserved) {s.upper()}", "value": f"median {g['G2'][1][0]:.2f} A; preserved {pct(*g['G2'][1][1])}", "holds": g["G2"][0]})
        rows.append({"gate": f"G3 wrong poses stay wrong (>= 95%) and no relaxed-supported decoy {s.upper()}", "value": f"stay {pct(*g['G3'][1][0])}; relaxed-supported decoys {g['G3'][1][1]}", "holds": g["G3"][0]})
        rows.append({"gate": f"G4 false support not increased {s.upper()}", "value": f"negative controls relaxed-supported {g['G4'][1][0]} vs registered-supported {g['G4'][1][1]} of {g['G4'][1][2]}", "holds": g["G4"][0]})
        rows.append({"gate": f"G5 gain >= 10 percentage points on agonist-class structures with pose5 true {s.upper()}", "value": f"relaxed-supported {g['G5'][1][0][0]} vs registered-supported {g['G5'][1][0][1]} of {g['G5'][1][0][2]} (gain {100 * g['G5'][1][1]:.0f} points)", "holds": g["G5"][0]})
    T.append(md_table(pd.DataFrame(rows), ["gate", "value", "holds"], ["gate", "value", "holds"]))
    T.append("")
    for s in ("r1", "r2"):
        T.append(f"* **{s.upper()}: {proposal(s)}.** Relaxed-supported equals the relaxed `pose5` verdict in {pct(*gates[s]['equiv_cal'])} of the relaxed calibration structures and in {pct(*eq_cand[s])} of the relaxed candidate structures (nine and pool sample); the P6 threshold for calling the relaxed-collision criterion equivalent to pose-only support is 95%." + equivalence_statement(tuple(gates[s]['equiv_cal']), tuple(eq_cand[s])))
    atomic_write(W / "tables.md", "\n".join(T) + "\n")
    atomic_write(W / "numbers.json", json.dumps(num, indent=1, default=lambda o: jsonable(o) if not isinstance(o, (set, tuple)) else list(o)))
    # assemble the report
    text = REPORT.read_text()
    a_, b_ = text.index("<!-- TABLES-BEGIN -->") if "<!-- TABLES-BEGIN -->" in text else -1, 0
    block = "<!-- TABLES-BEGIN -->\n" + "\n".join(T) + "\n<!-- TABLES-END -->"
    if "<!-- TABLES-BEGIN -->" in text:
        b_ = text.index("<!-- TABLES-END -->") + len("<!-- TABLES-END -->")
        text = text[:a_] + block + text[b_:]
    elif "<!-- TABLES-PLACEHOLDER -->" in text:
        text = text.replace("<!-- TABLES-PLACEHOLDER -->", block)
    else:
        raise SystemExit("no tables marker in the report")
    # hand-written parts (summary at the top, interpretation and proposal at the bottom) are kept in <work>/summary.md and <work>/interpretation.md and inserted between markers
    for name, fn, where in (("SUMMARY", "summary.md", "top"), ("INTERP", "interpretation.md", "bottom")):
        f = W / fn
        if not f.exists():
            continue
        blk = f"<!-- {name}-BEGIN -->\n" + f.read_text().rstrip("\n") + f"\n<!-- {name}-END -->"
        if f"<!-- {name}-BEGIN -->" in text:
            a2, b2 = text.index(f"<!-- {name}-BEGIN -->"), text.index(f"<!-- {name}-END -->") + len(f"<!-- {name}-END -->")
            text = text[:a2] + blk + text[b2:]
        elif where == "top" and "<!-- SUMMARY-PLACEHOLDER -->" in text:
            text = text.replace("<!-- SUMMARY-PLACEHOLDER -->", blk)
        elif where == "bottom":
            text = text.rstrip("\n") + "\n\n" + blk + "\n"
    atomic_write(REPORT, text)
    print(f"report tables written ({len(T)} blocks); proposals {num['proposal']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep").set_defaults(fn=cmd_prep)
    m = sub.add_parser("measure")
    m.add_argument("--task", type=int, default=0)
    m.add_argument("--n-tasks", type=int, default=1)
    m.add_argument("--only", nargs="*", default=None)
    m.add_argument("--force", action="store_true")
    m.set_defaults(fn=cmd_measure)
    sub.add_parser("collect").set_defaults(fn=cmd_collect)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())

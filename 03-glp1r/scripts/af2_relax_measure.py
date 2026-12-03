#!/usr/bin/env python
"""Re-measure the designed-receptor overlaps of the relaxed AF2 structures (reports/af2_calibration.md P5) with the geometry module's own definition.

Input : <work>/structures.tsv (selection), <work>/logs/*.json (relaxation records), <work>/r1/*.pdb and <work>/r2/*.pdb (relaxed heavy-atom models);
        the unrelaxed severe-overlap counts are re-measured here from the raw AF2 structure file (not copied).
Output: one row per structure (TSV) and a summary JSON with the pre-registered success rule evaluated for R1 and R2.
    envs/analysis/bin/python scripts/af2_relax_measure.py --work tmp/af2cal/relax --out-tsv reports/af2_calibration_relaxation.tsv --out-json tmp/af2cal/relax_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONNOUSERSITE", "1")
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("GLP1R_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import af2_calibration_lib as L  # noqa: E402
from glp1r_design import geometry as G  # noqa: E402


def measure(path: Path, model_id: str, rchain: str, dchain: str, first, last, P) -> dict:
    ref, cx = L.load(path, model_id, rchain, dchain, first, last, P)
    c = L.counts_by_threshold(ref, cx, P)
    m = G.measure_structure(cx, ref, P, want_detail=False, chemistry=False, backbone=False)
    r = m.record
    return {"n_severe": c["n_severe"], "n_moderate": c["n_moderate"], "overlap_max_A": c["overlap_max_A"], "tip_contact_fraction": r.get("geom_tip_contact_fraction"),
            "tip_containment": r.get("geom_tip_containment"), "contact_class": r.get("geom_contact_class"), "n_ecd": r.get("geom_n_ecd_residues_contacted"),
            "n_tmd": r.get("geom_n_tmd_residues_contacted")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    work = Path(a.work)
    P = G.load_params()
    st = pd.read_csv(work / "structures.tsv", sep="\t")
    rows = []
    for _, r in st.iterrows():
        rec = {"id": r["id"], "kind": r["kind"], "object": r["object"], "control_class": r["control_class"] if isinstance(r["control_class"], str) else "", "receptor_model_id": r["receptor_model_id"],
               "replicate": r["replicate"]}
        base = measure(Path(r["structure_path"]), r["receptor_model_id"], r["receptor_chain"], r["designed_chain"], r["design_first_residue"], r["design_last_residue"], P)
        rec.update({f"unrelaxed_{k}": v for k, v in base.items()})
        lg = work / "logs" / f"{r['id']}.json"
        log = json.loads(lg.read_text()) if lg.exists() else {"status": "missing"}
        rec["relax_status"] = log.get("status")
        rec["relax_error"] = log.get("error", "")
        rec["relax_platform"] = log.get("platform", "")
        if log.get("status") == "ok":
            rec["ligand_heavy_rmsd_A"], rec["receptor_heavy_rmsd_A"] = log["ligand_heavy_rmsd_A"], log["receptor_heavy_rmsd_A"]
            rec["n_rounds"] = len(log["rounds"])
            rec["relax_seconds"] = log["total_seconds"]
            for tag in ("r1", "r2"):
                pdb = work / tag / f"{r['id']}.pdb"
                try:
                    m = measure(pdb, r["receptor_model_id"], "A", "B", r["design_first_residue"], r["design_last_residue"], P)
                except Exception as e:
                    m = {"measure_error": f"{type(e).__name__}: {str(e)[:120]}"}
                rec.update({f"{tag}_{k}": v for k, v in m.items()})
        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(a.out_tsv, sep="\t", index=False)

    def stat(x):
        x = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(dtype=float)
        return {"n": int(len(x)), "median": float(np.median(x)) if len(x) else None, "p90": float(np.percentile(x, 90)) if len(x) else None, "max": float(x.max()) if len(x) else None}

    summ: dict = {"n_structures": len(d), "n_relaxed_ok": int((d["relax_status"] == "ok").sum()), "n_failed": d[d["relax_status"] != "ok"]["id"].tolist(), "conditions": {}}
    for model in ("6X18_active", "7KI0_active"):
        g = d[d["receptor_model_id"] == model]
        fa = g[(g["kind"] == "control") & (g["control_class"] == "full_agonist")]
        cd = g[g["kind"] == "candidate"]
        dec = g[(g["kind"] == "control") & (g["control_class"] == "decoy")]
        out: dict = {}
        for tag in ("unrelaxed", "r1", "r2"):
            col = f"{tag}_n_severe"
            out[tag] = {"full_agonist_controls": stat(fa[col]), "candidates": stat(cd[col]), "decoys": stat(dec[col]) if len(dec) else None,
                        "all_controls": stat(g[g["kind"] == "control"][col])}
        for tag in ("r1", "r2"):
            fa_ok, cd_ok = fa[fa["relax_status"] == "ok"], cd[cd["relax_status"] == "ok"]
            p90_fa = stat(fa_ok[f"{tag}_n_severe"])["p90"]
            med_fa, med_cd = stat(fa_ok[f"{tag}_n_severe"])["median"], stat(cd_ok[f"{tag}_n_severe"])["median"]
            med_rmsd = stat(pd.concat([fa_ok, cd_ok])["ligand_heavy_rmsd_A"])["median"]
            out[f"success_rule_{tag}"] = {"(i) relaxed full-agonist median <= 2": (med_fa is not None and med_fa <= 2), "median_full_agonist": med_fa,
                                          "(ii) relaxed candidate median <= relaxed full-agonist p90": (med_cd is not None and p90_fa is not None and med_cd <= p90_fa),
                                          "median_candidates": med_cd, "p90_full_agonist": p90_fa,
                                          "(iii) median ligand heavy-atom displacement <= 1.0 A": (med_rmsd is not None and med_rmsd <= 1.0), "median_ligand_rmsd_A": med_rmsd,
                                          "n_full_agonist_relaxed": int(len(fa_ok)), "n_full_agonist_total": int(len(fa)), "n_candidates_relaxed": int(len(cd_ok)), "n_candidates_total": int(len(cd))}
            out[f"success_rule_{tag}"]["ALL"] = bool(all(v for k, v in out[f"success_rule_{tag}"].items() if k.startswith("(")))
        summ["conditions"][f"{model}|mature"] = out
    Path(a.out_json).write_text(json.dumps(summ, indent=1, default=str))
    print(f"wrote {a.out_tsv} ({len(d)} rows) and {a.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

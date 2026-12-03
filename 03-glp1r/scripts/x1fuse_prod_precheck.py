#!/usr/bin/env python
"""x1fuse: pre-flight of the INACTIVE production recipes prod_x1fuse_*.yaml (CPU; run with sbatch -p day: `boltzgen check` loads the molecule library, ~1 min per spec).

    python scripts/x1fuse_prod_precheck.py --out reports/genexp_x1fuse_data/prod_precheck --slots 0 17 41 --workdir tmp/x1fuse/work/prodcheck

For each recipe and slot k the task directory is built the way the controller does (task_spec.json from the recipe + `generate.prepare_task`; the seed here is a stand-in because the
controller derives it with its own hash policy, which does not influence spec validity), then the spec is checked with `boltzgen check`. Reported per task: parent tip lineage and
sequence, total length (must lie inside the family bin), designed residues, domain pattern, anchor hotspots, `fuse`-order guard, number of designed residues seen by BoltzGen, unresolved
residues. Nothing here is a scientific result; it only shows that the recipes can run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R")).resolve()
sys.path.insert(0, str(ROOT / "src"))
from glp1r_design import backends, common, generate as G  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipes", nargs="+", default=["prod_x1fuse_*"])
    ap.add_argument("--slots", nargs="+", type=int, default=[0, 17, 41])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--no-check", action="store_true", help="skip `boltzgen check`")
    ns = ap.parse_args(argv)
    work, out = Path(ns.workdir), Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    files = sorted({f for pat in ns.recipes for f in (ROOT / "configs" / "recipes").glob(pat + ".yaml")})
    for f in files:
        raw = yaml.safe_load(f.read_text())
        rid = raw["recipe_id"]
        n_target = raw.get("n_tasks_target")
        for k in ns.slots:
            if n_target is not None and k >= n_target:
                continue
            seed = int(hashlib.sha256(f"{rid}|precheck|{k}".encode()).hexdigest()[:8], 16) % (2 ** 31)
            td = work / rid / f"{rid}_s{seed}_{k}"
            if td.exists():
                shutil.rmtree(td)
            td.mkdir(parents=True)
            common.atomic_write_json(td / "task_spec.json", {
                "schema": 1, "task_id": td.name, "run_id": "20261014_prod_precheck", "recipe_id": rid, "family": raw["family"], "backend": raw["backend"], "stage": raw["stage"],
                "k": k, "seed": seed, "designs_per_task": raw["designs_per_task"], "inputs": raw["inputs"], "params": raw["params"]})
            row = {"recipe_id": rid, "k": k, "task_dir": str(td.relative_to(ROOT)) if td.is_relative_to(ROOT) else str(td)}
            try:
                t = G.prepare_task(td)
                spec = common.load_yaml(G._abs(t["spec"]["path"]))
                backends.validate_boltzgen_spec_keys(spec)
                if (t.get("domain") or {}).get("mode") == "fuse":
                    G.assert_fuse_target_is_last(spec)
                lo, hi = G.FAMILY_BINS[raw["family"]]
                step = t["optimization_steps"][0]
                row.update({"status": "prepared", "tip_lineage": step["parent_lineage_id"], "tip_sequence": step["parent_tip_sequence"], "total_length": t["length"],
                            "family_bin_ok": bool(lo <= t["length"] <= hi), "n_designed": t["n_designed"], "pattern": (t.get("domain") or {}).get("pattern_id"),
                            "ss_string": (t.get("domain") or {}).get("ss_string"), "n_anchor_hotspots": len(t["hotspots"]["binding_label_ids"]),
                            "spec": t["spec"]["path"], "chains(receptor,designed)": "".join(G.chains_for(t))})
                G._verify_inputs(td, common.read_json(td / G.TASK_JSON))
                if not ns.no_check:
                    r = backends.run_boltzgen_check(G._abs(t["spec"]["path"]), td / "check")
                    row.update({"check_designed_residues": r["designed_residues"], "check_unresolved_residues": r["unresolved_residues"],
                                "check_designed_matches_n_designed": int(r["designed_residues"]) == int(t["n_designed"])})
                    row["status"] = "checked"
            except Exception as e:  # noqa: BLE001  (a failed pre-flight must be reported, not hidden)
                row.update({"status": "FAILED", "error": f"{type(e).__name__}: {e}"[:600], "trace": traceback.format_exc()[-800:]})
            rows.append(row)
            print(json.dumps({k_: v for k_, v in row.items() if k_ != "trace"}), flush=True)
    import pandas as pd

    pd.DataFrame(rows).to_csv(out / "prod_precheck.tsv", sep="\t", index=False)
    bad = [r for r in rows if r["status"] == "FAILED" or r.get("family_bin_ok") is False]
    (out / "prod_precheck_summary.json").write_text(json.dumps({"n": len(rows), "n_failed": len(bad), "recipes": sorted({r["recipe_id"] for r in rows})}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

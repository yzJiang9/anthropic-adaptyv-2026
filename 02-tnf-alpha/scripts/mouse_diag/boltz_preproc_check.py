#!/usr/bin/env python
"""Track 'mouse': CPU-only check that Boltz-2 accepts a YAML (custom MSA / alternative template / no template): runs boltz.main.process_inputs (the
preprocessing that 'boltz predict' does before the GPU part) and reports the processed MSA depth and the template records. No model is loaded.
Run with the EGFR Boltz venv python:  boltz_venv/bin/python boltz_preproc_check.py OUTDIR yaml1 [yaml2 ...]
"""
import sys
from pathlib import Path

import numpy as np

from boltz.main import process_inputs

CACHE = Path("/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/boltz_cache")


def main():
    out = Path(sys.argv[1])
    ys = [Path(p) for p in sys.argv[2:]]
    process_inputs(data=ys, out_dir=out, ccd_path=CACHE / "ccd.pkl", mol_dir=CACHE / "mols", msa_server_url="", msa_pairing_strategy="greedy", boltz2=True, preprocessing_threads=1)
    for y in ys:
        rec = out / "processed" / "records" / f"{y.stem}.json"
        print("RECORD", y.name, "exists" if rec.exists() else "MISSING")
        if rec.exists():
            import json
            r = json.load(open(rec))
            print("  chains:", [(c["chain_name"], c.get("msa_id"), c.get("num_residues")) for c in r["chains"]])
            print("  templates:", [(t.get("name"), t.get("template_chain"), t.get("force"), t.get("threshold")) for t in r.get("templates", [])][:6])
    for f in sorted((out / "processed" / "msa").glob("*.npz")):
        z = np.load(f)
        print("MSA", f.name, {k: z[k].shape for k in z.files})


if __name__ == "__main__":
    main()

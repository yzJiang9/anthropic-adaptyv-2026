#!/usr/bin/env python
"""Draw the verification cells BEFORE any raw-structure value is computed: one binder per (receptor model, arm) with random.Random(20261018) over the sorted binder list."""
import json, random, sys
from pathlib import Path
import pandas as pd
ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")
OUT = ROOT / "tmp/tdep_verify"
OUT.mkdir(parents=True, exist_ok=True)
r = pd.read_csv(ROOT / "runs/20261016_controls_001/controls/predictions_index.tsv", sep="\t", usecols=["receptor_model_id", "arm", "binder_id"])
binders = sorted(r.binder_id.unique())
rng = random.Random(20261018)
cells = [{"model": m, "arm": a, "binder": rng.choice(binders)} for m in ["6X18_active", "7KI0_active"] for a in ["forced", "soft", "none"]]
target = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "random_cells.json"
target.write_text(json.dumps({"seed": 20261018, "rule": "one binder drawn uniformly (random.Random(20261018), binder list sorted) per (receptor model, arm); drawn BEFORE any raw-structure value was computed", "binders_pool": binders, "cells": cells}, indent=1))
for c in cells:
    print(c)

#!/usr/bin/env python
"""x1fuse: which HARD developability liabilities (the autopilot promotion criterion `no_hard_liability`, severities from configs/autopilot.yaml) occur in the accepted sequences of each arm
(CPU; run with sbatch -p day). Uses glp1r_design.autopilot.dev_hard_liabilities unchanged. Descriptive only."""
import collections
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")
sys.path.insert(0, str(ROOT / "src"))
from glp1r_design import autopilot as AP  # noqa: E402
from glp1r_design.common import load_yaml  # noqa: E402

cfg = load_yaml(ROOT / "configs/autopilot.yaml")
sev = cfg["promotion"]["dev_hard_severities"]
d = pd.read_csv(ROOT / "reports/genexp_x1fuse_data/arm_candidates.tsv", sep="\t", dtype=str, keep_default_na=False).drop_duplicates("cand_id")
rows, kinds = [], collections.defaultdict(collections.Counter)
for _, r in d.iterrows():
    h = AP.dev_hard_liabilities(r["sequence"], sev)
    arm = r["gen_recipe_id"].replace("smoke_x1fuse_", "")
    rows.append({"arm": arm, "cand_id": r["cand_id"], "scan_failed": h is None, "n_hard": 0 if h is None else len(h), "kinds": "" if not h else ";".join(sorted({x["kind"] for x in h}))})
    for k in {x["kind"] for x in (h or [])}:
        kinds[arm][k] += 1
out = pd.DataFrame(rows)
out.to_csv(ROOT / "reports/genexp_x1fuse_data/liability_hard_by_sequence.tsv", sep="\t", index=False)
summ = out.groupby("arm").agg(n=("cand_id", "size"), frac_with_hard=("n_hard", lambda x: float((x > 0).mean())), scan_failed=("scan_failed", "sum")).reset_index()
summ["kinds"] = summ["arm"].map(lambda a: dict(kinds[a]))
summ.to_csv(ROOT / "reports/genexp_x1fuse_data/liability_hard_by_arm.tsv", sep="\t", index=False)
print("severities", sev)
print(summ.to_string())

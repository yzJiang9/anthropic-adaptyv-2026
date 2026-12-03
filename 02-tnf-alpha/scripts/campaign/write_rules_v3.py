#!/usr/bin/env python
"""Write reports/selection_rules_v3.md (or reports/selection_rules_v3_not_adopted.md) from tables/g3_verdict.json + tables/boltz_seed_qc.tsv + tables/g3_seed_calibration*.tsv.
The decision itself was fixed in advance in reports/g3_seed_calibration_plan.md; this script only documents it with the numbers. It refuses to write while the verdict is 'pending'.
usage: write_rules_v3.py
"""
import datetime
import json
import os
import sys

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def main():
    v = json.load(open(f"{PROJ}/tables/g3_verdict.json"))
    if v["mode"] == "pending":
        sys.exit("verdict is pending (calibration runs incomplete): " + v.get("message", ""))
    q = pd.read_csv(f"{PROJ}/tables/boltz_seed_qc.tsv", sep="\t")
    s = pd.read_csv(f"{PROJ}/tables/g3_seed_calibration_summary.tsv", sep="\t")
    cal = pd.read_csv(f"{PROJ}/tables/g3_seed_calibration.tsv", sep="\t", index_col=0)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%MZ")
    qtxt = q.round(3).to_string(index=False)
    stxt = s.to_string(index=False)
    head = f"# Selection rules v3 ({now})\n\nG3 calibration results under the recorded adoption criteria. Other gates follow v2.\n\n"
    body = (f"## Calibration decision\n\nMode: {v['mode']}. Flagged seeds: {v['defective_seeds']}.\n\n"
            f"### Seed quality checks\n\n```\n{qtxt}\n```\n\n"
            f"### Calibration set\n\n```\n{stxt}\n```\n\n"
            f"Decision record: `tables/g3_verdict.json`. Per-sequence results: `tables/g3_seed_calibration.tsv`.\n"
            "The decision concerns repeatability of predictions. It does not establish binding. "
            "Seed quality was investigated after observing the research set. The cause of the seed effect remains uncertain.\n")
    out = f"{PROJ}/reports/selection_rules_v3.md" if v["mode"] in ("qc_strict", "majority") else f"{PROJ}/reports/selection_rules_v3_not_adopted.md"
    open(out, "w").write(head + body)
    print("wrote", out)


if __name__ == "__main__":
    main()

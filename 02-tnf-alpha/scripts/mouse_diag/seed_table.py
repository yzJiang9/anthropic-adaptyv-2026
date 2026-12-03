#!/usr/bin/env python
"""Track 'mouse': per-design replicate-level PASS counts (ipSAE >= 0.50 and interface PAE <= 8 A in that run) across the seeds of one protocol family, for mouse and human.
Families: B0 (baseline seeds 1-3), B1 (target MSA Swiss-Prot+PDB, seeds 1-3), B1b (UniRef90 MSA, seeds 1-3) when available. Reads tables/mouse_diag_runs.tsv.
Writes tables/mouse_diag_seed_passes.tsv and prints it.   usage: seed_table.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mdiag_lib as L  # noqa: E402

PROJ = L.PROJ
FAMILIES = {"B0": ["B0_s1", "B0_s2", "B0_s3"], "B1": ["B1_msa", "B1_msa_s2", "B1_msa_s3"], "B1b": ["B1b_msa_uniref", "B1b_msa_uniref_s2", "B1b_msa_uniref_s3"]}


def main():
    S = L.load_set().set_index("design_id")
    r = pd.read_csv(f"{PROJ}/tables/mouse_diag_runs.tsv", sep="\t")
    r["ok"] = (r.ipsae_binder_to_target >= L.IPSAE_MIN) & (r.interface_pae_median.fillna(np.inf) <= L.IPAE_MAX)
    out = []
    for fam, protos in FAMILIES.items():
        have = [p for p in protos if p in set(r.protocol) and len(r[r.protocol == p]) >= 28]
        if len(have) < 2:
            continue
        for sp in ("mouse", "human"):
            g = r[(r.protocol.isin(have)) & (r.species == sp)].groupby("design_id").agg(n=("ok", "size"), passes=("ok", "sum"), mean_ipsae=("ipsae_binder_to_target", "mean"), min_ipsae=("ipsae_binder_to_target", "min"), max_ipsae=("ipsae_binder_to_target", "max"))
            g["family"], g["species"], g["n_seeds"] = fam, sp, len(have)
            g = g.join(S[["role"]])
            out.append(g.reset_index())
    t = pd.concat(out, ignore_index=True)
    tmp = f"{PROJ}/tables/mouse_diag_seed_passes.tsv.tmp{os.getpid()}"
    t.to_csv(tmp, sep="\t", index=False, float_format="%.4f")
    os.replace(tmp, f"{PROJ}/tables/mouse_diag_seed_passes.tsv")
    for fam in t.family.unique():
        for sp in ("mouse", "human"):
            d = t[(t.family == fam) & (t.species == sp)].sort_values(["role", "design_id"])
            print(f"\n{fam} {sp}: replicate-level PASS count (of {int(d.n.max())} seeds), mean / min / max ipSAE")
            print(d[["design_id", "role", "passes", "mean_ipsae", "min_ipsae", "max_ipsae"]].round(2).to_string(index=False))
            tot = d.groupby("role").passes.sum()
            print("  sum of passes by role:", tot.to_dict(), "; mean PASS probability POS %.2f NEG9 %.2f" % (d[d.role == "POS"].passes.mean() / d.n.max(), d[d.role == "NEG9"].passes.mean() / d.n.max()))


if __name__ == "__main__":
    main()

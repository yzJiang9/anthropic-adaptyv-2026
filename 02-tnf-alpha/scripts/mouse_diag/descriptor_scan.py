#!/usr/bin/env python
"""Track 'mouse', EXPLORATORY and descriptive only: AUC (POS vs NEG9) of simple per-design descriptors of the baseline Boltz-2 predictions (campaign cal2 run, seed 1) for both species.
14 descriptors are scanned on 3 positives of one family, so no result here is evidence; the table exists to show how large the AUC of an arbitrary descriptor can be by chance.
Writes tables/mouse_diag_descriptor_scan.tsv.  usage: descriptor_scan.py
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mdiag_lib as L  # noqa: E402

PROJ = L.PROJ


def main():
    S = L.load_set()
    b = pd.read_csv(f"{PROJ}/tables/cal2_predictions.tsv", sep="\t").merge(S[["design_id", "role"]], on="design_id")
    b["frac_nonconserved"] = b.n_contacts_nonconserved / b.n_contact_residues_total
    pos = S[S.role == "POS"].design_id
    neg = S[S.role == "NEG9"].design_id
    rows = []
    for sp in ("mouse", "human"):
        d = b[b.species == sp].set_index("design_id")
        for col in ("n_contacts_nonconserved", "frac_nonconserved", "n_contact_residues_total", "n_contacts_nterm_tail", "iptm", "binder_plddt_median", "groove_min_contacts"):
            rows.append(dict(species=sp, descriptor=col, AUC_pos_vs_neg9=L.auc(d.loc[pos, col], d.loc[neg, col]), perm_p=L.perm_p_auc(d.loc[pos, col], d.loc[neg, col]), mean_pos=float(d.loc[pos, col].mean()), mean_neg9=float(d.loc[neg, col].mean())))
    out = pd.DataFrame(rows)
    tmp = f"{PROJ}/tables/mouse_diag_descriptor_scan.tsv.tmp{os.getpid()}"
    out.to_csv(tmp, sep="\t", index=False, float_format="%.4f")
    os.replace(tmp, f"{PROJ}/tables/mouse_diag_descriptor_scan.tsv")
    print(out.round(3).to_string(index=False))
    print(f"\n{len(out)} descriptors scanned; Bonferroni threshold for p<0.05: {0.05 / len(out):.4f}; smallest possible exact p with n=3x9: {1/220:.4f}")


if __name__ == "__main__":
    main()

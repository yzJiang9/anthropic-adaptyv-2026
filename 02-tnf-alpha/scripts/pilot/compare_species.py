#!/usr/bin/env python
"""Does the SAME binder sequence sit at the SAME place on the human and the mouse trimer?

For every design with both a human and a mouse Boltz-2 trimer prediction: renumber the mouse target residues to HUMAN mature numbering
(mouse m -> human m for m <= 71, m+1 for m >= 72; the single mouse gap is human T72), superpose the two target trimers (all three cyclic
chain relabellings of the 3-fold axis are tried) and report the binder CA RMSD after the target alignment, plus the target CA RMSD itself.
A binder that docks in an equivalent groove (C3 symmetry) is not penalised; a binder that sits on a different surface is.
usage: compare_species.py --val validation/val1 --out tables/val1_species_pose.tsv
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd
import gemmi

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from trimer_metrics import c3_pose_rmsd, is_placeholder


def mouse_to_human(m):
    return m if m <= 71 else m + 1


def renumbered_mouse_model(path):
    st = gemmi.read_structure(path); st.setup_entities()
    out = gemmi.Structure(); mm = gemmi.Model("1")
    for ch in st[0]:
        c2 = gemmi.Chain(ch.name)
        for r in ch:
            r2 = gemmi.Residue(); r2.name = r.name
            num = mouse_to_human(r.seqid.num) if ch.name in "ABC" else r.seqid.num
            r2.seqid = gemmi.SeqId(num, " ")
            for a in r:
                if not is_placeholder(a): r2.add_atom(a)
            c2.add_residue(r2)
        mm.add_chain(c2)
    out.add_model(mm)
    return out[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--val", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cifs = {}
    for f in glob.glob(f"{a.val}/boltz_results_*/predictions/*/*_model_0.cif"):
        name = os.path.basename(f)[:-len("_model_0.cif")]
        m = re.match(r"(?:r\d+__)?((?:tnf|cal)_[0-9a-f]{12})__(human|mouse)__trimer$", name)
        if m: cifs[(m.group(1), m.group(2))] = f
    rows = []
    for did in sorted({k[0] for k in cifs}):
        if (did, "human") not in cifs or (did, "mouse") not in cifs:
            continue
        hm = gemmi.read_structure(cifs[(did, "human")])[0]
        mm = renumbered_mouse_model(cifs[(did, "mouse")])
        r = c3_pose_rmsd(hm, mm, ref_chains=("A", "B", "C"))
        # target-target CA RMSD under the best relabelling is implicit in the superposition; report the binder deviation and the shift used
        rows.append(dict(design_id=did, species_pose_rmsd_A=round(r["best_rmsd"], 2), species_pose_shift=r["best_shift"], n_target_ca=r["n_target_ca"],
                         rmsd_by_shift=";".join(f"{k}:{v:.1f}" for k, v in r["rmsd_by_shift"].items())))
    pd.DataFrame(rows).to_csv(a.out + ".tmp", sep="\t", index=False); os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}: {len(rows)} designs")


if __name__ == "__main__":
    main()

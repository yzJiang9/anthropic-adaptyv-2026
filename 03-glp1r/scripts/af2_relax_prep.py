#!/usr/bin/env python
"""Build the structure list and the PDB inputs of the AF2 relaxation probe (analysis python; CPU, seconds).

Selection (fixed in reports/af2_calibration.md P5, by list membership, not by outcome):
  controls : all 65 AF2 control structures of 6X18_active/mature (13 binders x 5 models) + the 15 full-agonist AF2 structures of 7KI0_active/mature
  candidates: the 6X18_active/mature and 7KI0_active/mature AF2 structure of each of the 19 candidates of
              reports/codex_progress_review_2026-10-14/deep_complete_novelty_clear_terminal_robust.tsv
Writes <out>/structures.tsv and <out>/in/<id>.pdb (chain A receptor, chain B designed; heavy atoms as in the CIF).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("PYTHONNOUSERSITE", "1")
import gemmi
import pandas as pd

ROOT = Path(os.environ.get("GLP1R_ROOT", Path(__file__).resolve().parents[1]))


def add_missing_oxt(st: "gemmi.Structure") -> int:
    """AF2 writes no OXT on the last residue of a chain; OpenMM needs the C-terminal template. OXT = mirror image of O across the CA-C axis in the
    peptide plane (O-C-OXT = 126 deg). Returns the number of OXT atoms added."""
    import numpy as np
    n = 0
    for ch in st[0]:
        res = ch[len(ch) - 1]
        if any(a.name == "OXT" for a in res):
            continue
        at = {a.name: a for a in res}
        if not {"CA", "C", "O"} <= set(at):
            continue
        ca, c, o = (np.array(at[k].pos.tolist()) for k in ("CA", "C", "O"))
        v = (c - ca) / np.linalg.norm(c - ca)
        w = o - c
        oxt = c + (w @ v) * v - (w - (w @ v) * v)
        a = gemmi.Atom()
        a.name, a.element, a.pos = "OXT", gemmi.Element("O"), gemmi.Position(*oxt)
        a.occ, a.b_iso = 1.0, float(at["O"].b_iso)
        res.add_atom(a)
        n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--controls-table", default=str(ROOT / "runs/20261013_controls_001/controls/results_structures.tsv"))
    ap.add_argument("--candidate-list", default=str(ROOT / "reports/codex_progress_review_2026-10-14/deep_complete_novelty_clear_terminal_robust.tsv"))
    ap.add_argument("--ledger-predictions", default=str(ROOT / "ledger/predictions.parquet"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "in").mkdir(parents=True, exist_ok=True)
    rows = []
    c = pd.read_csv(a.controls_table, sep="\t", low_memory=False)
    c = c[c.predictor == "af2"]
    sel = c[((c.receptor_model_id == "6X18_active")) | ((c.receptor_model_id == "7KI0_active") & (c.functional_class == "full_agonist"))]
    for _, r in sel.iterrows():
        sid = f"ctrl__{r.receptor_model_id}__{r.binder_id}__{r.replicate}"
        rows.append({"id": sid, "kind": "control", "object": r.binder_id, "control_class": r.functional_class if isinstance(r.functional_class, str) else "decoy",
                     "receptor_model_id": r.receptor_model_id, "terminal_scenario": r.terminal_scenario, "replicate": r.replicate,
                     "structure_path": r.structure_path, "receptor_chain": r.receptor_chain, "designed_chain": r.designed_chain,
                     "design_first_residue": r.design_first_residue, "design_last_residue": r.design_last_residue})
    cl = pd.read_csv(a.candidate_list, sep="\t")
    p = pd.read_parquet(a.ledger_predictions)
    p = p[(p.predictor == "af2_multimer_v3") & (p.status == "ok") & p.cand_id.isin(cl.cand_id) & (p.terminal_scenario == "mature") & p.model_id.isin(["6X18_active", "7KI0_active"])]
    for _, r in p.sort_values(["cand_id", "model_id"]).iterrows():
        sid = f"cand__{r.model_id}__{r.cand_id}"
        rows.append({"id": sid, "kind": "candidate", "object": r.cand_id, "control_class": "", "receptor_model_id": r.model_id, "terminal_scenario": r.terminal_scenario,
                     "replicate": re.sub(r".*__(model_\d_multimer_v3)__.*", r"\1", str(r.structure_path)), "structure_path": str(ROOT / r.structure_path) if not os.path.isabs(r.structure_path) else r.structure_path,
                     "receptor_chain": r.receptor_chain_id, "designed_chain": r.designed_chain_id,
                     "design_first_residue": r.get("design_first_residue"), "design_last_residue": r.get("design_last_residue")})
    df = pd.DataFrame(rows)
    added: list[int] = []
    for _, r in df.iterrows():
        st = gemmi.read_structure(str(r.structure_path))
        st.setup_entities()
        st.remove_alternative_conformations()
        st.remove_hydrogens()
        st[0]  # noqa: B018
        # chain names: receptor A, designed B (as in every AF2 output of this project); verified below
        names = [ch.name for ch in st[0]]
        if names != [str(r.receptor_chain), str(r.designed_chain)] and set(names) != {str(r.receptor_chain), str(r.designed_chain)}:
            raise SystemExit(f"{r.id}: unexpected chains {names}")
        n_oxt = add_missing_oxt(st)
        st.write_pdb(str(out / "in" / f"{r.id}.pdb"))
        added.append(n_oxt)
    df.to_csv(out / "structures.tsv", sep="\t", index=False)
    print(f"{len(df)} structures ({(df.kind == 'control').sum()} controls, {(df.kind == 'candidate').sum()} candidates) -> {out}; OXT added to {sum(added)} chain ends")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

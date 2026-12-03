#!/usr/bin/env python
"""TASK I helper: per-residue SASA/rSASA (trimer vs isolated protomer vs dimers) -> targets/ph/residue_sasa_<model>.tsv

SASA: biotite 1.7.1 Shrake-Rupley, probe 1.4 A, 1000 points, 'ProtOr' radii, heavy atoms only, protein only (no water/ligand).
rSASA = SASA / max SASA (Tien et al. 2013 theoretical maxima as tabulated in Biopython Bio.PDB.DSSP.residue_max_acc['Wilke']).
Radii of the reference table and ProtOr differ, so rSASA values are approximate (a few % absolute).
dsasa_oligomer = SASA(isolated protomer) - SASA(in trimer); dsasa_from_X = SASA(isolated protomer) - SASA(protomer + chain X only).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_ph import *   # noqa

for model in MODELS:
    df, _ = residue_sasa_table(model)
    out = os.path.join(PH, f"residue_sasa_{model}.tsv")
    df.round(3).to_csv(out, sep="\t", index=False)
    print(model, len(df), "residues ->", out, " total trimer SASA (sum) %.0f A2" % df.sasa_trimer.sum())

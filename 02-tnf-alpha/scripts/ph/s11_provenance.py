#!/usr/bin/env python
"""Writes targets/ph/provenance.json (tool versions, input checksums, output checksums, UTC time) and targets/ph/table_schema.json (column meaning of the main tables)."""
import os
import sys
import glob
import platform
import subprocess
import importlib.metadata as md
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_ph import *   # noqa


def run(cmd):
    try:
        return (subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout or "").strip().split("\n")[0]
    except Exception as e:
        return f"unavailable: {e}"


def main():
    inputs = [os.path.join(PREPARED, f) for f in ("human_trimer.pdb", "human_trimer_1TNF_asdeposited.pdb", "mouse_trimer.pdb", "prepared_manifest.json", "modifications.tsv")]
    inputs += [os.path.join(RAW, "1TNF-assembly1.cif"), os.path.join(RAW, "2TNF-assembly1.cif"), os.path.join(PROJ, "references", "complexes", "raw", "3ALQ.cif"),
               os.path.join(EPI, "epitope_residues_by_complex.tsv"), os.path.join(PROJ, "targets", "human_mouse_alignment_table.tsv")]
    prov = dict(created_utc=utc_now(), host=platform.node(), python=platform.python_version(),
                versions={k: md.version(k) for k in ("propka", "pdb2pqr", "gemmi", "biotite", "biopython", "numpy", "pandas", "scipy", "tabulate", "matplotlib")},
                apbs=run(["/vast/palmer/apps/avx2/software/APBS/1.4.2.1-1-linux64/bin/apbs", "--version"]) + " (module APBS/1.4.2.1-1-linux64 with libreadline soname shim; see electrostatics/apbs_availability_check.txt)",
                inputs={os.path.relpath(p, PROJ): (sha256(p) if os.path.exists(p) else "missing") for p in inputs}, outputs={})
    for pat in ("*.tsv", "*.json", "figures/*.png", "input/*.pdb", "input/*.tsv", "input/*.json", "propka_raw/*.pka", "propka_raw/coupled/*.pka", "propka_raw/propka_run_manifest.tsv",
                "electrostatics/pqr/*.pqr", "electrostatics/benchmark/benchmark_summary.json", "electrostatics/*.tsv", "electrostatics/*.json", "references_fetched/*"):
        for f in sorted(glob.glob(os.path.join(PH, pat))):
            prov["outputs"][os.path.relpath(f, PROJ)] = sha256(f)
    prov["outputs"]["reports/target_ionization.md"] = sha256(os.path.join(PROJ, "reports", "target_ionization.md")) if os.path.exists(os.path.join(PROJ, "reports", "target_ionization.md")) else "not yet written"
    dump_json(prov, os.path.join(PH, "provenance.json"))
    schema = {
        "numbering": "mature_position = residue number in all analysed structure files (human V=1, mouse L=1); auth_resnum = PDB author number of 1TNF/2TNF (mouse: +1 for mature>=73); uniprot = mature+76 (human) / +79 (mouse)",
        "propka_pkas.tsv": {"species": "human|mouse", "chain": "A|B|C", "mature_position": "int", "auth_resnum": "int", "residue": "ASP/GLU/HIS/LYS/ARG/TYR/CYS or terminal group N+/C-",
                            "pKa_trimer": "PROPKA 3.5.1, trimer run (NA = not titrated)", "pKa_monomer": "same chain run alone", "delta_pKa": "pKa_trimer - pKa_monomer",
                            "buried_pct": "PROPKA BURIED column (trimer run)", "comment": "flags: artificial N-terminus, coupled (*), deeply buried, 5-8 window, groove membership"},
        "propka_pkas_extended_all_variants.tsv": "adds variant, host_residue, model_pKa, desolvation, sidechain_hbond, backbone_hbond, coulomb, coupled_star, alt_state_pKa, top_partners, groove_lining, groove_shell6A",
        "his_inventory.tsv": "one row per His per chain; rSASA (trimer/monomer), imidazole SASA, 5 A neighbours, nearest cation/anion, N/O within 3.5 A of ND1/NE2, PROPKA pKa trimer/monomer, groove membership",
        "net_charge_trimer_vs_pH.tsv": "Henderson-Hasselbalch net charge per variant and charge model (as_modelled | construct), at pH 7.4 and 6.0, total / His only / without His / per group type",
        "net_charge_grooves_vs_pH.tsv": "same for residue sets per groove: lining_union, lining_TNFR1, lining_TNFR2, shell6A_union",
        "electrostatics_groove_summary.tsv": "area-weighted potential statistics (kT/e) per model, N-terminus variant, groove and patch at pH 7.4 and 6.0 and their paired difference",
        "ph_opportunity_*.tsv": "TNF-residue-level pH-switch opportunity map (conserved groove-lining residues; cation-acceptor distances)",
        "groove_residues.tsv": "groove-lining residues per model/groove/chain with face_1/face_2, TNFR1/TNFR2 support, human-mouse identity",
    }
    dump_json(schema, os.path.join(PH, "table_schema.json"))
    print("provenance.json and table_schema.json written;", len(prov["outputs"]), "output checksums")


if __name__ == "__main__":
    main()

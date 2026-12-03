#!/usr/bin/env bash
# TASK I driver: free TNF-alpha trimers, ionization environment and pH-switch opportunity map.
# Light CPU only (no Slurm, no GPU). Expected total run time on the 2-CPU interactive node: ~15 min (APBS: 12 runs x ~20-70 s).
# Requirements: environment/venv_analysis with propka 3.5.1 and pdb2pqr 3.7.1 (pip install pdb2pqr==3.7.1 into that venv only);
#               module APBS/1.4.2.1-1-linux64 (the 3.4.1.Linux module cannot start on this glibc 2.28 node).
set -euo pipefail
PROJ=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
source "$PROJ/environment/env.sh"
cd "$PROJ/scripts/ph"
PY="$TNF_PY"
# soname shim for the APBS 1.4.2.1 binary (libreadline.so.6 -> libreadline.so.7); used only through LD_LIBRARY_PATH of the APBS child process
mkdir -p "$PROJ/targets/ph/electrostatics/apbs_shim"
ln -sf /usr/lib64/libreadline.so.7 "$PROJ/targets/ph/electrostatics/apbs_shim/libreadline.so.6"
$PY s01_prepare_structures.py
bash s02_run_propka.sh
$PY s03_residue_sasa.py
$PY s04_groove_defs.py
$PY s05_parse_propka.py
$PY s06_his_inventory.py
$PY s07_charge_vs_ph.py
$PY s08a_apbs_benchmark.py
$PY s08_electrostatics.py
$PY s08b_check_pdb2pqr_propka.py
$PY s09_opportunity_map.py
$PY s10a_figures.py
if [ -f s10_make_report.py ]; then
  $PY s10_make_report.py
fi
$PY s11_provenance.py

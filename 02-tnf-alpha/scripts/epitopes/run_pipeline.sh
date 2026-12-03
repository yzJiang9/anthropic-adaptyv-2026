#!/bin/bash
# Order of the 'complexes' pipeline (reference complex analysis).  Light CPU only; total ~6 min.  Needs internet only for steps 01-04, 10 (cached outputs are kept).
# usage: bash scripts/epitopes/run_pipeline.sh [--online]
set -e
source /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/environment/env.sh
cd /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
S=scripts/epitopes
CACHE=${TNF_SCRATCH:-/tmp/tnf_lit_cache}      # full-text cache for step 10/11 (kept OUTSIDE the project tree)
if [ "$1" == "--online" ]; then
  $TNF_PY $S/01_search_rcsb.py references/complexes/rcsb_search_results.json
  $TNF_PY $S/01b_seqsearch.py references/complexes/rcsb_seqsearch_results.json
  $TNF_PY $S/01c_textsearch.py references/complexes/rcsb_textsearch_results.json references/complexes/rcsb_search_results.json references/complexes/rcsb_seqsearch_results.json
  $TNF_PY $S/02b_fetch_rich_metadata.py references/complexes/rcsb_rich_metadata.json references/complexes/uniprot_accessions.json --from-json references/complexes/inventory_entry_ids.json
  # 04_download.sh <ids> downloads original mmCIF files with sha256 + UTC log (skips existing files)
  bash $S/04_download.sh 1TNF 2TNF 3ALQ 7KPB 8ZUI 7KP7 1TNR 3WD5 4G3Y 5YOY 5WUX 7TA3 5M2I 5M2J 5M2M 8Z8M 9BN7 9DJW 3L9J 3IT8 4TWT 2AZ5 5MU8 6OOZ 6X82 7JRA 9OJO
  $TNF_PY $S/10_fetch_literature.py --cache $CACHE 8387891 21081755 33495441 33495445 40593711 23943614 23504311 28124979 29575262 28824615 39083975 41318641 20179326 19838188 25614525 35613436 16284179 28300404 31857588 2551905 10089307 8380906 8253759 1849278 2217144 1331108 7538333 20519961 18003610 16547002 3021754 27669117 22168335 30967865
fi
$TNF_PY $S/06_epitope_analysis.py                 # contacts + dSASA + numbering + 1TNF frame  (~80 s)
$TNF_PY $S/05_build_inventory.py                  # inventory (uses 06 output for the protomer-group column)
$TNF_PY $S/06b_tnf_family_reference_1TNR.py       # 1TNR (lymphotoxin-alpha) reference, separate output
$TNF_PY $S/07_matrices_overlaps.py                # matrices, sites, overlaps, groove occupancy (~75 s)
$TNF_PY $S/11_literature_evidence.py --cache $CACHE
$TNF_PY $S/12_functional_epitope_sets.py
$TNF_PY $S/08_figures.py
$TNF_PY $S/09_validate_analysis.py                # needs TNF_SCRATCH for the 4 re-downloads (~80 s)
$TNF_PY $S/13_selection_table.py
if [ -f "$S/14_build_report.py" ]; then
  $TNF_PY $S/14_build_report.py
fi

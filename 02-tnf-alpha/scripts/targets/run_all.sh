#!/usr/bin/env bash
# Driver for TASK S (TNF-alpha target dossier, part 1: structures).  Regenerates every derived file under targets/ from the raw RCSB files.
#
#   scripts/targets/run_all.sh                    offline regeneration from targets/raw (+ BoltzGen CPU check if the EGFR BoltzGen venv exists) + validation
#   scripts/targets/run_all.sh --with-network     additionally re-verify/download the raw files and metadata (needs internet: interactive node only)
#   scripts/targets/run_all.sh --skip-boltzgen    do not run the BoltzGen CPU check (s07); the stored results are then only validated
#
# Needs: the project analysis venv (environment/env.sh -> $TNF_PY: gemmi, biotite, biopython, scipy, pandas, numpy, requests).
# No GPU, no Slurm.  Every step writes targets/logs/<step>.log.  The script stops at the first failing step.
set -euo pipefail

TNF=${TNF:-/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha}
source "$TNF/environment/env.sh"
cd "$TNF"
mkdir -p targets/logs

WITH_NET=0; SKIP_BG=0
for a in "$@"; do
  case "$a" in
    --with-network) WITH_NET=1 ;;
    --skip-boltzgen) SKIP_BG=1 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done

run() {  # run <script.py> [args]
  local s=$1; shift
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ)  $s $*"
  $TNF_PY "scripts/targets/$s" "$@" > "targets/logs/${s%.py}.log" 2>&1 || { echo "FAILED: $s (see targets/logs/${s%.py}.log)"; tail -20 "targets/logs/${s%.py}.log"; exit 1; }
  tail -3 "targets/logs/${s%.py}.log" | cut -c1-220
}

if [ "$WITH_NET" = 1 ]; then
  run s01_verify_raw.py            # originals: fresh re-download vs sha256 in targets/raw; donors (Asp143 graft) downloaded/verified
  run s01b_fetch_metadata.py       # RCSB data API + UniProt REST records (identical-to-existing check)
fi

echo "=== checksum verification of the raw files (offline)"
( cd targets/raw && sha256sum -c CHECKSUMS.sha256 )
( cd targets/raw/donors && sha256sum -c CHECKSUMS.sha256 )

run s02_sequences_alignment.py     # UniProt/page verification, FASTA, human-mouse alignment
run s03_trimer_verification.py     # chain inventory, trimer (C3) evidence, interfaces, assembly check
run s03b_d143_audit.py             # 1TNF Leu143 vs official Asp143: evidence table, donor chains, graft plan
run s04_prepare_trimers.py         # prepared mmCIF/PDB, graft execution, modification log, SASA tables
run s05_structure_alignment.py     # human vs mouse structure-based alignment
run s06_build_residue_mapping.py   # residue_mapping.tsv, interface_residues.tsv
if [ "$SKIP_BG" = 0 ]; then
  run s07_boltzgen_check.py        # CPU-only `boltzgen check` + BoltzGen parser probe (needs the EGFR BoltzGen venv, read-only)
fi
echo "=== validation"
( echo "# validate_targets.py run UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; $TNF_PY scripts/targets/validate_targets.py ) > targets/logs/validate_targets.log 2>&1 \
  && tail -2 targets/logs/validate_targets.log || { tail -30 targets/logs/validate_targets.log; exit 1; }
echo "=== done $(date -u +%Y-%m-%dT%H:%M:%SZ)"

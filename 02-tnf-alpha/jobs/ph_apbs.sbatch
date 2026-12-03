#!/bin/bash
# CPU array job: PROPKA + PDB2PQR + APBS pH-linkage scoring (scripts/ph/apbs_linkage.py) over a list file of complexes.  CPU ONLY (partition day).
# Usage:  sbatch --array=0-<ceil(N/CHUNK)-1>%4 -J ph_apbs jobs/ph_apbs.sbatch LIST OUTROOT [CHUNK] [extra apbs_linkage.py args...]
#   LIST    : TSV, one complex per line:  id<TAB>cif_path<TAB>binder_chains<TAB>target_chains   (defaults: Z and A,B,C; comma lists)
#   OUTROOT : results go to OUTROOT/<id>/{summary.json,record.tsv,sites.tsv,run.log};  existing record.tsv => skipped (restart-safe)
#   CHUNK   : complexes per array task (default 1).  Throttle %4 = at most 4 concurrent tasks x 4 CPUs.
# Collect:  scripts/ph/collect_ph_apbs.py OUTROOT out.tsv
# Measured cost: see reports/ph_scoring_notes.md (seconds per complex with 4 CPUs).  --mem=16G: 4 parallel APBS runs x ~2 GB (161^3 grid).
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH --array=0-0%4
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%A_%a.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%A_%a.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
source "$TNF/environment/env.sh"
LIST=${1:?LIST}; OUTROOT=${2:?OUTROOT}; CHUNK=${3:-1}; shift 3 2>/dev/null || shift $#
mkdir -p "$OUTROOT" "$TNF/logs"
echo "JOB_START host=$(hostname) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-0} utc=$(date -u +%FT%TZ) list=$LIST chunk=$CHUNK"
t0=$(date +%s)
$TNF_PY "$TNF/scripts/ph/apbs_linkage.py" --list "$LIST" --task-id "${SLURM_ARRAY_TASK_ID:-0}" --chunk "$CHUNK" --out-root "$OUTROOT" --nproc "${SLURM_CPUS_PER_TASK:-4}" "$@"
rc=$?
echo "JOB_END rc=$rc wall_s=$(( $(date +%s) - t0 )) utc=$(date -u +%FT%TZ)"
exit $rc

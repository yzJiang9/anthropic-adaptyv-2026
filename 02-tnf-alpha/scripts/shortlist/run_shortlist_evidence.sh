#!/bin/bash
# run_shortlist_evidence.sh -- end-to-end evidence pipeline of the shortlist track for ANY list of designs (intended for the final shortlist, <= 20 designs).
#
#   scripts/shortlist/run_shortlist_evidence.sh submit  --ids FILE --tag NAME [--esm cpu|gpu] [--boltz gpu|cpu|none] [--no-exh-mid] [--novelty-out DIR] [--dry-run]
#   scripts/shortlist/run_shortlist_evidence.sh collect --ids FILE --tag NAME [--novelty-out DIR]
#
# FILE : one design_id per line (the sequences are taken from tables/designs_registry.tsv; the AF2 human complexes from tables/af2mm_af2_*.tsv)
# Layout (nothing outside these paths is written):  work/shortlist/<TAG>/{inputs,esmfold,boltz_monomer,logs,tmp}   novelty/<TAG>_shortlist/   tables/shortlist_<TAG>_*.tsv
# submit  : builds the inputs, submits (a) ESMFold monomers (CPU node by default: 22 designs took 278 s on 8 CPUs; GPU queue waits varied between ~3 and ~22 min in the research-set run),
#           (b) Boltz-2 single-sequence monomers (GPU, 3 diffusion samples, ~50 s per design), (c) the novelty screen (MMseqs2 x7 databases incl. tnf_known / Proteinbase,
#           DIAMOND UniRef90, Foldseek PDB100 + AFDB Swiss-Prot for the AF2-complex binder chain and the ESMFold monomer, merge) with the exhaustive-search sensitivity job.
#           All jobs are appended to logs/campaign_jobs.tsv.  Concurrency of the CPU jobs of the novelty chain is <= 4 (array throttle 2).
# collect : when the jobs have finished: tables of novelty / monomer / developability / diversity / criteria matrix  (tables/shortlist_<TAG>_*.tsv)
# Measured cost for 22 designs (see reports/shortlist_evidence_notes.md): novelty chain ~45-60 min wall (DIAMOND UniRef90 13 min fixed cost, Foldseek exhaustive TM-align the rest),
# ESMFold 5 min, Boltz-2 monomer ~20 min GPU, everything else seconds.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TNF=$(cd "$HERE/../.." && pwd)
source "$TNF/environment/env.sh"
CMD=${1:-}; shift || true
IDS=""; TAG=""; ESM=cpu; BOLTZ=gpu; EXH="--exh-mid"; DRY=0; NOVOUT=""
while [ $# -gt 0 ]; do
  case $1 in
    --ids) IDS=$(realpath "$2"); shift;;
    --tag) TAG=$2; shift;;
    --esm) ESM=$2; shift;;
    --boltz) BOLTZ=$2; shift;;
    --no-exh-mid) EXH="";;
    --novelty-out) NOVOUT=$(realpath -m "$2"); shift;;
    --dry-run) DRY=1;;
    *) echo "unknown option $1"; exit 1;;
  esac; shift
done
[ -n "$CMD" ] && [ -n "$IDS" ] && [ -n "$TAG" ] || { sed -n '2,19p' "$0"; exit 1; }
WORK=$TNF/work/shortlist/$TAG; NOV=${NOVOUT:-$TNF/novelty/${TAG}_shortlist}; TP=$TNF/tables/shortlist_$TAG
LOGJ=$TNF/logs/campaign_jobs.tsv
logjob() { [ $DRY = 1 ] || printf "%s\t%s\t%s\t%s\n" "$1" "$2" "$3" "$(date -u +%FT%TZ)" >> "$LOGJ"; }

case $CMD in
submit)
  mkdir -p "$WORK"/{inputs,esmfold,boltz_monomer,logs,tmp}
  $TNF_PY "$HERE/make_inputs.py" --ids "$IDS" --outdir "$WORK/inputs" | tail -3
  $TNF_PY "$HERE/make_boltz_monomer_yaml.py" --designs "$WORK/inputs/designs.tsv" --outdir "$WORK/boltz_monomer/yaml"
  SB="sbatch --parsable"; [ $DRY = 1 ] && SB="echo DRY-RUN: sbatch"
  # ---- ESMFold monomers
  if [ "$ESM" = gpu ]; then
    JE=$($SB -J sl_esmfold_$TAG --export=ALL,FASTA="$WORK/inputs/queries.fasta",OUT="$WORK/esmfold" "$HERE/esmfold_monomer.sbatch" | tail -1)
  else
    cat > "$WORK/inputs/esmfold_cpu.sh" <<EOF
#!/bin/bash
set -euo pipefail
source $TNF/environment/env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/esm_venv/bin/python $HERE/esmfold_monomer.py $WORK/inputs/queries.fasta $WORK/esmfold cpu
EOF
    chmod +x "$WORK/inputs/esmfold_cpu.sh"
    JE=$($SB -A gerstein -p day -J sl_esmfold_cpu_$TAG -c 8 --mem=32G -t 01:00:00 -o "$WORK/logs/sl_esmfold_cpu.%j.log" "$WORK/inputs/esmfold_cpu.sh" | tail -1)
  fi
  echo "ESMFold job: $JE"; logjob "$JE" "sl_esmfold_$TAG" "shortlist evidence $TAG: ESMFold monomers ($ESM)"
  # ---- Boltz-2 monomers
  if [ "$BOLTZ" = gpu ]; then
    JB=$($SB -J sl_boltzmono_$TAG -t 00:45:00 --export=ALL,INDIR="$WORK/boltz_monomer/yaml",OUT="$WORK/boltz_monomer/out",SEED=1,DIFFUSION_SAMPLES=3 "$HERE/boltz_monomer.sbatch" | tail -1)
    echo "Boltz-2 monomer GPU job: $JB"; logjob "$JB" "sl_boltzmono_$TAG" "shortlist evidence $TAG: Boltz-2 single-sequence monomers (GPU, 3 samples)"
  elif [ "$BOLTZ" = cpu ]; then
    for i in 0 1 2; do
      JB=$($SB -J sl_boltzmono_cpu_$TAG -t 04:00:00 --export=ALL,INDIR="$WORK/boltz_monomer/yaml",OUT="$WORK/boltz_monomer/out",SHARD=$i/3,DIFFUSION_SAMPLES=3 "$HERE/boltz_monomer_cpu.sbatch" | tail -1)
      echo "Boltz-2 monomer CPU shard $i: $JB"; logjob "$JB" "sl_boltzmono_cpu_$TAG" "shortlist evidence $TAG: Boltz-2 monomers on CPU, shard $i/3"
    done
  fi
  # ---- novelty chain (job ids are logged by the script itself)
  "$HERE/run_novelty_shortlist.sh" "$WORK/inputs/designs.tsv" "$NOV" --esm-job "$JE" --esm-dir "$WORK/esmfold" --tag "${TAG}_shortlist" $EXH $([ $DRY = 1 ] && echo --dry-run) | grep -E "^(queries|seq job|uniref|exhaustive|structure|merge job: [0-9]|submitted)" || true
  echo "when everything has finished: $0 collect --ids $IDS --tag $TAG"
  ;;
collect)
  [ -s "$NOV/novelty_summary.tsv" ] || { echo "no merged novelty summary in $NOV yet (merge job not finished?)"; exit 2; }
  $TNF_PY "$HERE/build_novelty_table.py" --run "$NOV" --ids "$IDS" --out "${TP}_novelty.tsv" --hits-out "$NOV/hits_seq_all.tsv" | tail -2
  $TNF_PY "$HERE/monomer_metrics.py" --ids "$IDS" --work "$WORK" --out "${TP}_monomer.tsv" | tail -2
  $TNF_PY "$HERE/developability.py" --ids "$IDS" --designs "$WORK/inputs/designs.tsv" --out "${TP}_developability.tsv" | head -1
  $TNF_PY "$HERE/diversity.py" --ids "$IDS" --outdir "$TNF/tables" --prefix "shortlist_${TAG}_diversity" | head -3
  $TNF_PY "$HERE/criteria_matrix.py" --ids "$IDS" --novelty "${TP}_novelty.tsv" --monomer "${TP}_monomer.tsv" --developability "${TP}_developability.tsv" \
      --diversity "$TNF/tables/shortlist_${TAG}_diversity_clusters.tsv" --out "${TP}_criteria_matrix.tsv" | tail -9
  ;;
*) sed -n '2,19p' "$0"; exit 1;;
esac

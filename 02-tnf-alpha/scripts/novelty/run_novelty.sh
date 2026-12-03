#!/bin/bash
# run_novelty.sh -- TNF-alpha novelty screen driver: submits the CPU jobs to Slurm, waits, merges.
#
#   scripts/novelty/run_novelty.sh <designs.tsv> <outdir> [options]
#
# designs.tsv : tab-separated, columns  design_id  sequence  complex_cif  binder_chain   (binder_chain defaults to A;
#               complex_cif = mmCIF/PDB of the (refolded) complex, only the binder chain is used; empty = sequence-only)
# outdir      : results go here:  novelty_summary.tsv  novelty_full.csv  hits_seq.tsv  hits_struct.tsv  scope.json
#               work/ (intermediates, timing.tsv)  logs/ (Slurm logs)
# options     : --per-shard N   designs per Foldseek shard (default 10)         --shards N   force the number of shards (max 8)
#               --no-uniref90   skip the DIAMOND UniRef90 search                --esm        also fold the SEQUENCE with ESMFold (CPU) and
#                                                                                              screen that structure (the stricter of both counts)
#               --fast          Foldseek prefilter instead of exhaustive TM-align (NOT the calibrated setting)
#               --drop-self     ignore hits of a query to itself in proteinbase/tnf_known    --keep c1,c2   copy extra input columns
#               --dry-run       run prep, write the job scripts and print the sbatch commands, but submit nothing
#               --force         move an existing <outdir>/work aside instead of refusing to run
# Resource rules (task N): account gerstein, partition day, CPU only (no --gres), <= 16 CPUs, <= 128 GB, <= 2 h per job;
# every job is recorded in novelty/slurm_jobs.tsv (id, partition, CPUs, memory, elapsed ...).
# Override per-job sizes with NOV_CPUS_SEQ/NOV_MEM_SEQ, NOV_CPUS_UNIREF/NOV_MEM_UNIREF, NOV_CPUS_STRUCT/NOV_MEM_STRUCT (limits are enforced).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TNF=$(cd "$HERE/../.." && pwd)
source "$TNF/environment/env.sh"                       # TNF_PY (venv with gemmi/pandas) + caches under the project
JOBS_TSV=$TNF/novelty/slurm_jobs.tsv

[ $# -ge 2 ] || { sed -n '2,21p' "$0"; exit 1; }
IN=$(realpath "$1"); OUT=$(realpath -m "$2"); shift 2
PER_SHARD=10; NSH=0; UR=1; ESM=0; FAST=""; DROP=""; KEEP=""; DRY=0; FORCE=0
while [ $# -gt 0 ]; do
  case $1 in
    --per-shard) PER_SHARD=$2; shift;;
    --shards) NSH=$2; shift;;
    --no-uniref90) UR=0;;
    --esm) ESM=1;;
    --fast) FAST="--fast";;
    --drop-self) DROP="--drop-self";;
    --keep) KEEP=$2; shift;;
    --dry-run) DRY=1;;
    --force) FORCE=1;;
    *) echo "unknown option $1"; exit 1;;
  esac; shift
done

# ---- resources (hard limits of the task) ----
ACCOUNT=${NOV_ACCOUNT:-gerstein}; PART=${NOV_PARTITION:-day}
CPU_SEQ=${NOV_CPUS_SEQ:-8};      MEM_SEQ=${NOV_MEM_SEQ:-64};      T_SEQ=01:00:00
CPU_UR=${NOV_CPUS_UNIREF:-16};   MEM_UR=${NOV_MEM_UNIREF:-48};    T_UR=02:00:00
CPU_ST=${NOV_CPUS_STRUCT:-8};    MEM_ST=${NOV_MEM_STRUCT:-32};    T_ST=02:00:00
CPU_ESM=${NOV_CPUS_ESM:-8};      MEM_ESM=${NOV_MEM_ESM:-32};      T_ESM=01:00:00
CPU_MG=2; MEM_MG=8; T_MG=00:30:00
[ "$ACCOUNT" = "gerstein" ] || { echo "account must be gerstein"; exit 1; }
case $PART in day|week) ;; *) echo "partition must be day (or week; week needs >= 24 h limits, so use day)"; exit 1;; esac
for v in $CPU_SEQ $CPU_UR $CPU_ST $CPU_ESM; do [ "$v" -le 16 ] || { echo "max 16 CPUs per job"; exit 1; }; done
for v in $MEM_SEQ $MEM_UR $MEM_ST $MEM_ESM; do [ "$v" -le 128 ] || { echo "max 128 GB per job"; exit 1; }; done
SPLITMEM=$(( MEM_SEQ * 3 / 4 ))G                         # mmseqs --split-memory-limit

W=$OUT/work; LOG=$OUT/logs
if [ -e "$W/queries.fasta" ]; then
  if [ $FORCE = 1 ]; then mv "$W" "$W.old.$(date -u +%Y%m%dT%H%M%SZ)"; rm -rf "$LOG"; else
    echo "ERROR: $W already holds a run (mixing runs would corrupt results). Use a new outdir or --force."; exit 1; fi
fi
mkdir -p "$W/jobs" "$W/tmp" "$LOG" "$TNF/novelty"
export TMPDIR=$W/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
SCREEN="$TNF_PY $HERE/novelty_screen.py"
T0=$(date +%s)
echo "[$(date -u +%FT%TZ)] run_novelty: in=$IN out=$OUT"
$SCREEN prep --in "$IN" --work "$W"
NQ=$(grep -c '^>' "$W/queries.fasta")
NST=$($TNF_PY -c "import csv; print(sum(1 for r in csv.DictReader(open('$W/prep.csv')) if r['pdb_ok']=='1'))")
if [ "$NSH" -le 0 ]; then NSH=$(( (NST + PER_SHARD - 1) / PER_SHARD )); fi
[ "$NSH" -le 8 ] || NSH=8
[ "$NST" -gt 0 ] || NSH=0
NESM=0; if [ $ESM = 1 ]; then NESM=$(( (NQ + 24) / 25 )); [ "$NESM" -le 4 ] || NESM=4; fi
EXPSTRUCT='["cplx"'; if [ $ESM = 1 ]; then EXPSTRUCT="$EXPSTRUCT,\"esm\""; fi; EXPSTRUCT="$EXPSTRUCT]"
EXPSEQ=$($TNF_PY -c "import sys, json; sys.path.insert(0,'$HERE'); import novelty_screen as n; print(json.dumps(n.SEQ_DBS + (['uniref90'] if $UR else [])))")
echo "{\"expected_seq_dbs\": $EXPSEQ, \"expected_struct\": $EXPSTRUCT, \"shards\": $NSH, \"esm_shards\": $NESM, \"uniref90\": $UR, \"queries\": $NQ, \"queries_with_structure\": $NST, \"created_utc\": \"$(date -u +%FT%TZ)\", \"input\": \"$IN\"}" > "$W/run_config.json"
echo "queries=$NQ with_structure=$NST struct_shards=$NSH esm_shards=$NESM uniref90=$UR"

# ---- job scripts (real bash scripts, so that 'module' works inside the jobs) ----
mkhdr() { cat <<EOF
#!/bin/bash
set -euo pipefail
source $TNF/environment/env.sh
export TMPDIR=$W/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p \$TMPDIR
echo host=\$(hostname) start=\$(date -u +%FT%TZ) job=\${SLURM_JOB_ID:-NA} task=\${SLURM_ARRAY_TASK_ID:-NA}
EOF
}
{ mkhdr; echo "$SCREEN seq --work $W --threads $CPU_SEQ --mem $SPLITMEM"; } > "$W/jobs/seq.sh"
{ mkhdr; echo "module load DIAMOND/2.1.24-GCC-13.3.0"; echo "$SCREEN uniref90 --work $W --threads $CPU_UR"; } > "$W/jobs/uniref.sh"
mkstruct() { # src -> array task t = 2*shard + (0: PDB100, 1: AFDB Swiss-Prot)
  { mkhdr; cat <<EOF
T=\${SLURM_ARRAY_TASK_ID:?}
SHARD=\$(( T / 2 ))
if [ \$(( T % 2 )) -eq 0 ]; then DB=pdb; else DB=afsp; fi
$SCREEN struct --work $W --src $1 --shard \$SHARD/$NSH --sdbs \$DB --threads $CPU_ST $FAST
EOF
  } > "$W/jobs/struct_$1.sh"
}
mkstruct cplx; mkstruct esm
{ mkhdr; echo "$SCREEN esm --work $W --shard \${SLURM_ARRAY_TASK_ID:-0}/$NESM"; } > "$W/jobs/esm.sh"
{ mkhdr; echo "$SCREEN merge --in $IN --work $W --outdir $OUT $DROP --keep '$KEEP'"; } > "$W/jobs/merge.sh"
chmod +x "$W"/jobs/*.sh
bash -n "$W/jobs/seq.sh" && bash -n "$W/jobs/uniref.sh" && bash -n "$W/jobs/struct_cplx.sh" && bash -n "$W/jobs/merge.sh"

SB="sbatch --parsable -A $ACCOUNT -p $PART"
[ $DRY = 1 ] && SB="echo DRY-RUN: sbatch -A $ACCOUNT -p $PART"
submit() { # name cpus mem_GB time logpattern script [extra sbatch args...]
  local n=$1 c=$2 m=$3 t=$4 lp=$5 s=$6; shift 6
  $SB -J "$n" -c "$c" --mem="${m}G" -t "$t" -o "$LOG/$n.$lp.log" "$@" "$s" | tail -1
}
IDS=""
J_SEQ=$(submit nov_seq $CPU_SEQ $MEM_SEQ $T_SEQ %j "$W/jobs/seq.sh"); echo "seq job: $J_SEQ"; IDS="$J_SEQ"
if [ $UR = 1 ]; then J_UR=$(submit nov_uniref $CPU_UR $MEM_UR $T_UR %j "$W/jobs/uniref.sh"); echo "uniref90 job: $J_UR"; IDS="$IDS $J_UR"; fi
if [ "$NSH" -gt 0 ]; then
  J_ST=$(submit nov_struct $CPU_ST $MEM_ST $T_ST %A_%a "$W/jobs/struct_cplx.sh" --array=0-$(( 2*NSH - 1 ))); echo "structure array job: $J_ST (tasks 0..$((2*NSH-1)))"; IDS="$IDS $J_ST"
fi
if [ $ESM = 1 ]; then
  J_ESM=$(submit nov_esm $CPU_ESM $MEM_ESM $T_ESM %A_%a "$W/jobs/esm.sh" --array=0-$((NESM-1))); echo "ESMFold array job: $J_ESM"
  J_ESS="DRYRUN"
  if [ "$NSH" -gt 0 ]; then
    J_ESS=$(submit nov_esmfs $CPU_ST $MEM_ST $T_ST %A_%a "$W/jobs/struct_esm.sh" --array=0-$(( 2*NSH - 1 )) --dependency=afterany:$J_ESM)
    echo "ESM structure array job: $J_ESS"
  fi
  IDS="$IDS $J_ESM ${J_ESS/DRYRUN/}"
fi
IDS=$(echo $IDS | xargs)
if [ $DRY = 1 ]; then echo "DRY RUN: nothing submitted; job scripts are in $W/jobs"; exit 0; fi
PURPOSE="novelty screen $(basename "$OUT"): $NQ designs, $NSH struct shard(s)"
if [ $UR = 0 ]; then PURPOSE="$PURPOSE, no UniRef90"; fi
if [ $ESM = 1 ]; then PURPOSE="$PURPOSE, +ESMFold"; fi
$TNF_PY "$HERE/log_slurm_jobs.py" --tsv "$JOBS_TSV" --purpose "$PURPOSE" --outdir "$OUT" --retries 1 $IDS || true
DEP="afterany:$(echo $IDS | tr ' ' ':')"
echo "[$(date -u +%FT%TZ)] submitted ($IDS); waiting for the merge job (dependency $DEP) ..."
set +e
J_MG=$(sbatch --parsable --wait -A $ACCOUNT -p $PART -J nov_merge -c $CPU_MG --mem=${MEM_MG}G -t $T_MG -d "$DEP" -o "$LOG/nov_merge.%j.log" "$W/jobs/merge.sh")
RC=$?
set -e
$TNF_PY "$HERE/log_slurm_jobs.py" --tsv "$JOBS_TSV" --purpose "$PURPOSE" --outdir "$OUT" $IDS $J_MG || true
T1=$(date +%s)
echo "[$(date -u +%FT%TZ)] merge job $J_MG finished (sbatch rc=$RC); wall time $(( T1 - T0 )) s"
if [ ! -s "$OUT/novelty_summary.tsv" ]; then
  echo "FAILED: $OUT/novelty_summary.tsv not written; see $LOG and 'sacct -j ${IDS// /,},$J_MG'"; exit 1
fi
echo "step timings (s):"; cat "$W/timing.tsv" | awk -F'\t' '{printf "  %-34s n=%-4s %8.1f\n", $1, $2, $3}'
$TNF_PY - "$OUT/novelty_summary.tsv" <<'PYEOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]), delimiter='\t'))
ok = sum(1 for r in rows if r['screen_complete'] == '1')
print(f"done: {sys.argv[1]}  designs={len(rows)}  screen_complete={ok}/{len(rows)}")
if ok != len(rows):
    print("WARNING: INCOMPLETE SCREEN (some requested database/search is missing); see screen_complete and logs/"); sys.exit(2)
PYEOF

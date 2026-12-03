#!/bin/bash
# Novelty screen driver: submits everything to Slurm and waits for the merged table.
#   round2/novelty/run.sh <in.csv> <out.csv> [--no-esm] [--uniref90] [--shards N] [--fast] [--drop-self]
# in.csv : columns name,seq,pdb[,chain]  (or backbone,variant,seq as in round2/audit/audit_table.csv)
# out.csv: merged table (+ <out>.hits_seq.tsv, <out>.hits_struct.tsv); intermediates in round2/novelty/work_<out basename>/
# Needs: db/novelty (MMseqs2 + Foldseek DBs), tools/esm_venv (ESMFold, run on CPU).
set -euo pipefail
ROOT=/gpfs/gibbs/pi/gerstein/yj329/EGFR
cd $ROOT
IN=$(realpath "$1"); OUT=$(realpath -m "$2"); shift 2
ESM=1; UR=0; NSH=0; FAST=""; MOPT=""
while [ $# -gt 0 ]; do
  case $1 in
    --no-esm) ESM=0;;
    --uniref90) UR=1;;
    --shards) NSH=$2; shift;;
    --fast) FAST="--fast";;
    --drop-self) MOPT="--drop-self";;  # queries are Proteinbase entries: ignore their own Proteinbase hit
    *) echo "unknown option $1"; exit 1;;
  esac; shift
done
B=$(basename "${OUT%.csv}")
W=$ROOT/round2/novelty/work_$B
LOG=$W/logs
mkdir -p $LOG
export TMPDIR=$ROOT/tools/tmp PYTHONDONTWRITEBYTECODE=1
PY="python3 $ROOT/scripts/r3_novelty.py"
$PY prep --in $IN --work $W
NQ=$(grep -c '^>' $W/queries.fasta)
[ "$NSH" -gt 0 ] || NSH=$(( (NQ + 19) / 20 ))
[ "$NSH" -le 24 ] || NSH=24
echo "queries=$NQ shards=$NSH work=$W"
CPU="-p priority -A prio_gerstein -c 8 --mem=32G -t 04:00:00"
SB="sbatch --parsable"
J_SEQ=$($SB $CPU -J nov_seq -o $LOG/seq.%j.log --wrap "export TMPDIR=$TMPDIR PYTHONDONTWRITEBYTECODE=1; $PY seq --work $W --threads 8 --mem 20G")
OK="$J_SEQ"; ANY=""
J_C=$($SB $CPU -J nov_cplx -a 0-$((NSH-1))%16 -o $LOG/cplx.%A_%a.log --wrap "export TMPDIR=$TMPDIR PYTHONDONTWRITEBYTECODE=1; $PY struct --work $W --src cplx --shard \$SLURM_ARRAY_TASK_ID/$NSH --threads 8 $FAST")
OK="$OK:$J_C"
if [ $ESM = 1 ]; then
  # ESMFold on CPU (the GPU queues are saturated by the design jobs; ~15 s per 100 aa with 8 cores)
  NSE=$NSH; [ "$NSE" -le 16 ] || NSE=16
  J_E=$($SB -p priority -A prio_gerstein -c 8 --mem=32G -t 04:00:00 -J nov_esmfold -a 0-$((NSE-1))%16 -o $LOG/esmfold.%A_%a.log \
        --wrap "cd $ROOT; export PYTHONNOUSERSITE=1; tools/esm_venv/bin/python scripts/r3_novelty_esmfold.py $W/queries.fasta $W/esm cpu \$SLURM_ARRAY_TASK_ID/$NSE")
  J_ES=$($SB $CPU -J nov_esmfs -a 0-$((NSH-1))%16 -d afterok:$J_E --kill-on-invalid-dep=yes -o $LOG/esmfs.%A_%a.log \
        --wrap "export TMPDIR=$TMPDIR PYTHONDONTWRITEBYTECODE=1; $PY struct --work $W --src esm --shard \$SLURM_ARRAY_TASK_ID/$NSH --threads 8 $FAST")
  ANY="$J_E:$J_ES"
fi
if [ $UR = 1 ]; then
  J_U=$($SB -p priority -A prio_gerstein -c 8 --mem=64G -t 12:00:00 -J nov_uref -o $LOG/uniref90.%j.log \
        --wrap "module load DIAMOND/2.1.24-GCC-13.3.0; export TMPDIR=$TMPDIR; $PY uniref90 --work $W --threads 8")
  ANY="${ANY:+$ANY:}$J_U"
fi
DEP="afterok:$OK"
[ -z "$ANY" ] || DEP="$DEP,afterany:$ANY"
echo "submitted: seq=$J_SEQ cplx=$J_C esm=${J_E:-none} uniref90=${J_U:-none}; waiting for merge ..."
$SB --wait $CPU -t 01:00:00 -c 2 --mem=16G -J nov_merge -d $DEP --kill-on-invalid-dep=yes -o $LOG/merge.%j.log \
  --wrap "export TMPDIR=$TMPDIR PYTHONDONTWRITEBYTECODE=1; $PY merge --in $IN --out $OUT --work $W $MOPT" >/dev/null || true
if [ -s "$OUT" ]; then
  echo "done: $OUT"; cat $W/timing.tsv | grep -E 'seq_total|struct_.*_total|merge|esm' || true
else
  echo "FAILED: $OUT not written, see $LOG"; exit 1
fi

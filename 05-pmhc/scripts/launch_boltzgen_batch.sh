#!/bin/bash
# launch_boltzgen_batch.sh <spec_dir> <run_id> <n_designs> <seed> <gpu: a100|rtx3090|scavenge> [walltime HH:MM:SS] [lengths override e.g. 60..100]
# scavenge = partition scavenge_gpu, A5000 24 GB, --requeue (preemptible; BoltzGen --reuse resumes finished steps); use when the lab GPU nodes are memory-blocked (D-035).
# spec_dir holds spec.yaml, target.cif, provenance.json (scripts/make_boltzgen_spec.py).  Submits ONE seeded BoltzGen job (slurm/gpu_task.sbatch).
set -euo pipefail
ROOT=/gpfs/gibbs/pi/gerstein/yj329/pmhc/campaign; cd $ROOT
SPEC=$1; RUN=$2; N=$3; SEED=$4; GPU=${5:-rtx3090}; WALL=${6:-06:00:00}
R=runs/$RUN
# argument guards (a swapped n_designs/seed once submitted 1001-design jobs; cancelled before any output)
[[ "$N" =~ ^[0-9]+$ ]] && [ "$N" -ge 1 ] && [ "$N" -le 400 ] || { echo "n_designs must be an integer in 1..400 (got '$N'); argument order: <spec_dir> <run_id> <n_designs> <seed> <gpu>"; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ ]] && [ "$SEED" -ge 1 ] || { echo "seed must be a positive integer (got '$SEED')"; exit 2; }
[ -f "$SPEC/spec.yaml" ] || { echo "no spec.yaml in $SPEC"; exit 2; }
[ -e $R/job_id.txt ] && { echo "refusing: $R already has a job ($(cat $R/job_id.txt))"; exit 3; }
mkdir -p $R/input && cp $SPEC/* $R/input/
BUDGET=$(( N / 3 )); [ $BUDGET -ge 8 ] || BUDGET=8
( cd $R/input && sha256sum $(ls | grep -v input_sha256.txt) > input_sha256.txt )
PART=""
case $GPU in a100) G="--gres=gpu:a100:1 -c 8 --mem=64G";; rtx3090) G="--gres=gpu:rtx3090:1 -c 4 --mem=24G";; scavenge) G="--gres=gpu:a5000:1 -c 4 --mem=32G"; PART="-p scavenge_gpu --requeue";; *) echo "gpu must be a100|rtx3090|scavenge"; exit 2;; esac
CMD="python \$PMHC/scripts/boltzgen_seeded.py --seed $SEED run input/spec.yaml --output out --protocol ${PROTOCOL:-protein-anything} --num_designs $N --budget $BUDGET --inverse_fold_avoid C --cache \$BOLTZGEN_MODELS --devices 1 --num_workers 2 --reuse --config analysis num_processes=4"
JID=$(sbatch --parsable -J pmhc_$RUN $G $PART -t $WALL --export=ALL,TASK_DIR=$R,TOOL_ENV=use_boltzgen_env,TASK_CMD="$CMD" slurm/gpu_task.sbatch)
echo $JID > $R/job_id.txt
echo "{\"run\":\"$RUN\",\"job\":$JID,\"seed\":$SEED,\"n_designs\":$N,\"budget\":$BUDGET,\"gpu\":\"$GPU\",\"spec\":\"$SPEC\",\"submitted_utc\":\"$(date -u +%FT%TZ)\"}" > $R/launch.json
echo "$RUN -> job $JID ($GPU, seed $SEED, $N designs)"

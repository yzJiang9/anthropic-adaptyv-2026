#!/bin/bash
# Launch BoltzGen generation jobs for wave-2 specs (one job per spec x replicate). usage: launch_gen.sh <wave> <rep> [spec_glob]
# Each job: 60 designs (ndes=60 budget=60 dbs=5, same recipe as pilot1), 1 GPU of any type in pi_gerstein_gpu, --mem=${GEN_MEM:-32G} (2026-10-08: MaxRSS of 76 completed wave2/3 jobs is 9.4 GB median, 9.9 GB max; the earlier 72 GB reservation left GPUs idle on the 163 GB RTX 3090 nodes).
# Track 2 allocation recorded on 2026-10-06 (no campaign GPU quota); self-imposed cap of concurrently held GPUs is enforced by how many jobs are submitted.
set -u
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha; cd $TNF
WAVE=$1; REP=$2; GLOB=${3:-*}
for y in configs/specs/$WAVE/$GLOB.yaml; do
  n=$(basename $y .yaml); tag=${WAVE}_${n}_r${REP}
  jid=$(sbatch --parsable -J g_${n#*_}_r$REP -t 03:00:00 --mem=${GEN_MEM:-32G} --export=ALL,TAG=$tag,SPECS=$y,NDES=${NDES:-60},BUDGET=${NDES:-60},DBS=5 jobs/boltzgen_run.sbatch)
  echo -e "$jid\t$tag\t$y\t$(date -u +%FT%TZ)" | tee -a logs/campaign_jobs.tsv
done

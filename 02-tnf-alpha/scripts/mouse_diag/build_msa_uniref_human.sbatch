#!/bin/bash
# Human-only twin of build_msa_uniref.sbatch (the first job needs ~37 min per species for the 27 UniRef90 reference blocks and would hit its 1 h limit during the human search).
# TNF-alpha sequences, converted to query-anchored A3M (scripts/mouse_diag/diamond_to_a3m.py). Binder: no MSA. CPU job, no internet needed.
#   sbatch scripts/mouse_diag/build_msa_uniref.sbatch
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -J mdiag_msa_uniref_h
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
EGFR=/gpfs/gibbs/pi/gerstein/yj329/EGFR
OUT=$TNF/work/mouse_diag/msa
mkdir -p "$OUT" && cd "$OUT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR=$TNF/environment/cache/tmp
mkdir -p "$TMPDIR" "$OUT/tmp_diamond_h"
echo "JOB_START host=$(hostname) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ)"
module load DIAMOND/2.1.24-GCC-13.3.0
which diamond || { echo "diamond not found"; exit 2; }
diamond version
for sp in human; do
  diamond blastp -q ${sp}_query.fasta -d $EGFR/db/uniref90 -o ${sp}_uniref90_hitsB.tsv \
      --outfmt 6 qseqid sseqid pident length qstart qend sstart send evalue bitscore qseq_gapped sseq_gapped \
      --sensitive -e 1e-3 -k 5000 --threads 4 -b 2.0 -c 1 --tmpdir "$OUT/tmp_diamond_h"
  echo "diamond $sp rc=$? hits=$(wc -l < ${sp}_uniref90_hitsB.tsv)"
  $TNF/environment/venv_analysis/bin/python $TNF/scripts/mouse_diag/diamond_to_a3m.py --query ${sp}_query.fasta --hits ${sp}_uniref90_hitsB.tsv --out ${sp}_uniref90_B.a3m
done
sha256sum human_uniref90_B.a3m | tee msa_uniref90_human_sha256.txt
echo "JOB_END utc=$(date -u +%FT%TZ)"

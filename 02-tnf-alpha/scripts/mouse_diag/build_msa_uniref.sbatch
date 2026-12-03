#!/bin/bash
# Track 'mouse', addendum 1 (factor B1b): DEEPER target-side MSA from UniRef90 (DIAMOND --sensitive, local read-only EGFR/db/uniref90.dmnd) for the mature mouse and human
# TNF-alpha sequences, converted to query-anchored A3M (scripts/mouse_diag/diamond_to_a3m.py). Binder: no MSA. CPU job, no internet needed.
#   sbatch scripts/mouse_diag/build_msa_uniref.sbatch
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J mdiag_msa_uniref
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
EGFR=/gpfs/gibbs/pi/gerstein/yj329/EGFR
OUT=$TNF/work/mouse_diag/msa
mkdir -p "$OUT" && cd "$OUT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR=$TNF/environment/cache/tmp
mkdir -p "$TMPDIR" "$OUT/tmp_diamond"
echo "JOB_START host=$(hostname) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ)"
module load DIAMOND/2.1.24-GCC-13.3.0
which diamond || { echo "diamond not found"; exit 2; }
diamond version
for sp in mouse human; do
  diamond blastp -q ${sp}_query.fasta -d $EGFR/db/uniref90 -o ${sp}_uniref90_hits.tsv \
      --outfmt 6 qseqid sseqid pident length qstart qend sstart send evalue bitscore qseq_gapped sseq_gapped \
      --sensitive -e 1e-3 -k 5000 --threads 4 -b 2.0 -c 1 --tmpdir "$OUT/tmp_diamond"
  echo "diamond $sp rc=$? hits=$(wc -l < ${sp}_uniref90_hits.tsv)"
  $TNF/environment/venv_analysis/bin/python $TNF/scripts/mouse_diag/diamond_to_a3m.py --query ${sp}_query.fasta --hits ${sp}_uniref90_hits.tsv --out ${sp}_uniref90.a3m
done
sha256sum mouse_uniref90.a3m human_uniref90.a3m | tee msa_uniref90_sha256.txt
echo "JOB_END utc=$(date -u +%FT%TZ)"

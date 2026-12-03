#!/bin/bash
# diag_search_modes.sh -- reproducible diagnostics behind fix S1 of scripts/shortlist/novelty_screen.py (MMseqs2 search modes on small targets).  Light (seconds, 2 threads).
#   (1) tnf_known (215 sequences), 3 designs: k-mer prefilter vs --exhaustive-search 1
#   (2) Proteinbase (5252 sequences), design tnf_8cd6d473d515: prefilter / exhaustive / exhaustive with --max-seqs 10000 / exhaustive without composition-bias correction and masking
# Output: work/shortlist/sensitivity_modes/ (one TSV per run + summary.txt).  Common options of the pipeline: -s 7.5 -e 1 --max-seqs 1000 --alignment-mode 3.
set -euo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
MM=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/mmseqs_static/bin/mmseqs
OUT=$TNF/work/shortlist/sensitivity_modes; mkdir -p "$OUT"; cd "$OUT"
FMT=query,target,pident,alnlen,qcov,tcov,evalue,bits
one() { # name qfasta db extra...
  local name=$1 q=$2 db=$3; shift 3
  rm -rf "tmp_$name" "res_$name"*; mkdir "tmp_$name"
  $MM createdb "$q" "qdb_$name" --dbtype 1 -v 1 > /dev/null
  $MM search "qdb_$name" "$db" "res_$name" "tmp_$name" -s 7.5 -e 1 --max-seqs "${MAXSEQ:-1000}" --alignment-mode 3 --threads 2 -v 1 "$@" > /dev/null 2>&1
  $MM convertalis "qdb_$name" "$db" "res_$name" "out_$name.tsv" --format-output $FMT -v 1 > /dev/null 2>&1
  rm -rf "tmp_$name" "res_$name"* "qdb_$name"*
  echo "$name: $(wc -l < out_$name.tsv) hits (e<=1); best: $(sort -k7,7g out_$name.tsv | head -1 | cut -f1-2,3,7)" | tee -a summary.txt
}
: > summary.txt
grep -A1 -E "tnf_f63287798b10|tnf_bd3f38e23520|tnf_9ff188bfa440" "$TNF/work/shortlist/inputs/queries.fasta" | grep -v '^--' > q3.fasta
grep -A1 "tnf_8cd6d473d515" "$TNF/work/shortlist/inputs/queries.fasta" > q1.fasta
echo "# (1) tnf_known, 3 designs" | tee -a summary.txt
one tnfknown_prefilter q3.fasta "$TNF/novelty/db/mmdb/tnf_known"
one tnfknown_exhaustive q3.fasta "$TNF/novelty/db/mmdb/tnf_known" --exhaustive-search 1
echo "# (2) Proteinbase, tnf_8cd6d473d515 (strong prefilter hit: Proteinbase:ivory-moth-willow, E 8.5e-14)" | tee -a summary.txt
one pb_prefilter q1.fasta "$TNF/novelty/db/mmdb/proteinbase"
one pb_exhaustive q1.fasta "$TNF/novelty/db/mmdb/proteinbase" --exhaustive-search 1
MAXSEQ=10000 one pb_exhaustive_maxseq10000 q1.fasta "$TNF/novelty/db/mmdb/proteinbase" --exhaustive-search 1
one pb_exhaustive_nobias q1.fasta "$TNF/novelty/db/mmdb/proteinbase" --exhaustive-search 1 --comp-bias-corr 0 --mask 0
for n in pb_prefilter pb_exhaustive pb_exhaustive_nobias; do echo "ivory-moth-willow in $n: $(grep -c ivory-moth-willow out_$n.tsv)" | tee -a summary.txt; done

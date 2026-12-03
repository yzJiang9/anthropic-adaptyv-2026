#!/bin/bash
module load DIAMOND/2.1.24-GCC-13.3.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
Q=round2/sel/final_seqs.fasta
diamond blastp -q $Q -d db/uniref90 -o round2/sel/hits_final_uniref90.tsv --outfmt 6 qseqid sseqid pident length qcovhsp evalue bitscore --evalue 1 --max-target-seqs 3 --sensitive --threads 8
diamond blastp -q $Q -d db/pdbseqres -o round2/sel/hits_final_pdb.tsv --outfmt 6 qseqid sseqid pident length qcovhsp evalue bitscore --evalue 1 --max-target-seqs 3 --sensitive --threads 8

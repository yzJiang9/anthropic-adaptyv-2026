#!/bin/bash
# Re-do ONLY the sequence axis of a novelty run with the shortlist track's fixed protocol (scripts/shortlist/novelty_screen.py, fix S1: small databases get prefilter AND exhaustive MMseqs2
# searches, Swiss-Prot / PDB / PLAbDab get an extra exhaustive search, hits are merged as a union) and re-merge. The structure and UniRef90 results of the original run are reused unchanged.
# Reason: independent audit 2026-10-08 (finding H3): the original pipeline's prefilter-only search missed a Proteinbase hit (50 % over 48 aa, E = 6.6e-4) for the c24 family.
# usage (as a Slurm job, 8 CPUs, 48 GB): scripts/campaign/novelty_seq_fix.sh <set>     e.g. research_set_v2x   -> novelty/<set>_fix/
set -euo pipefail
SET=${1:?set name, e.g. research_set_v2x}
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha; cd $TNF; source environment/env.sh
SRC=$TNF/novelty/$SET; DST=$TNF/novelty/${SET}_fix; IN=$TNF/novelty/${SET}_in/designs.tsv
[ -d "$SRC/work" ] && [ -f "$IN" ] || { echo "missing $SRC/work or $IN"; exit 2; }
[ -e "$DST" ] && { echo "$DST exists; remove it first"; exit 3; }
cp -r "$SRC" "$DST"
W=$DST/work; rm -rf "$W/seq/tmp"; mkdir -p "$W/tmp"
export TMPDIR=$W/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
NS=$TNF/scripts/shortlist/novelty_screen.py
echo "start $(date -u +%FT%TZ) set=$SET host=$(hostname)"
$TNF_PY $NS seq --work $W --threads 8 --mem 40G --dbs thpdb tnf_known proteinbase            # auto mode: prefilter + exhaustive for small databases
$TNF_PY $NS seq --work $W --threads 8 --mem 40G --mode exhaustive --dbs swissprot pdb plabdab   # extra exhaustive search, merged as a union with the prefilter hits
$TNF_PY $NS merge --in $IN --work $W --outdir $DST --drop-self --keep ''
echo "done $(date -u +%FT%TZ)"

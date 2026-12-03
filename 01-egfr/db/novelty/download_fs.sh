#!/bin/bash
# Download Foldseek structure databases (needs internet).
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR/db/novelty
export TMPDIR=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/tmp
FS=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/foldseek_dist/bin/foldseek
[ -e fs_pdb/pdb.dbtype ] || $FS databases PDB fs_pdb/pdb fs_pdb/tmp --threads 2
[ -e fs_afsp/afsp.dbtype ] || $FS databases Alphafold/Swiss-Prot fs_afsp/afsp fs_afsp/tmp --threads 2
echo FSDONE

#!/bin/bash
# diag_foldseek_rmsd.sh -- evidence for fix S2: the Foldseek `rmsd` column (--alignment-type 1) is not in Angstrom.
# Same pair (ESMFold monomer of tnf_6ad8582b229d vs chain A of RCSB 1x8z, downloaded by verify_foldseek_tm.py): Foldseek and US-align give identical TM-scores but RMSDs that differ ~10x.
# Output: work/shortlist/verify_tm/foldseek_rmsd_unit_check.txt
set -euo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
FS=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/foldseek_dist/bin/foldseek
US=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/USalign
D=$TNF/work/shortlist/verify_tm/rmsd_unit_check; rm -rf "$D"; mkdir -p "$D"/{q,t,out,tmp}
cp "$TNF/work/shortlist/esmfold/tnf_6ad8582b229d.pdb" "$D/q/"
grep "^ATOM" "$TNF/work/shortlist/verify_tm/dl_1x8z/1x8z.pdb" | awk 'substr($0,22,1)=="A"' > "$D/t/1x8z_A.pdb"; echo END >> "$D/t/1x8z_A.pdb"
$FS easy-search "$D/q/tnf_6ad8582b229d.pdb" "$D/t/1x8z_A.pdb" "$D/out/res.tsv" "$D/tmp" --alignment-type 1 --exact-tmscore 1 --exhaustive-search 1 -e 10 --threads 1 \
    --format-output query,target,qtmscore,ttmscore,alntmscore,qcov,tcov,alnlen,fident,rmsd -v 0 > /dev/null 2>&1
{
echo "# Foldseek (query target qtmscore ttmscore alntmscore qcov tcov alnlen fident rmsd):"; cat "$D/out/res.tsv"
echo "# US-align (PDBchain1 PDBchain2 TM1(norm. design) TM2(norm. target) RMSD ID1 ID2 IDali L1 L2 Lali):"; $US "$D/q/tnf_6ad8582b229d.pdb" "$D/t/1x8z_A.pdb" -mol prot -outfmt 2 | tail -1
} | tee "$TNF/work/shortlist/verify_tm/foldseek_rmsd_unit_check.txt"

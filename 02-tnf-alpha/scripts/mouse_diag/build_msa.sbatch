#!/bin/bash
# Track 'mouse', factor B1/A4: build TARGET-SIDE MSAs (A3M) for the mature mouse and human TNF-alpha sequences from the LOCAL databases with MMseqs2.
#   databases (read-only, EGFR/db/novelty/mmdb): swissprot (UniProt Swiss-Prot, 487,277 seqs) and pdb (RCSB pdb_seqres, 185,253 unique seqs).
#   NOT searched: plabdab / thpdb / proteinbase / patents / tnf_known (antibody, therapeutic and binder-design collections; they would put binder-like sequences in a target MSA).
#   The binder never receives an MSA.
# CPU job, no internet needed:   sbatch scripts/mouse_diag/build_msa.sbatch
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J mdiag_msa
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/logs/%x_%j.err
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
EGFR=/gpfs/gibbs/pi/gerstein/yj329/EGFR
MM=$EGFR/tools/mmseqs_static/bin/mmseqs
DB=$EGFR/db/novelty/mmdb
OUT=$TNF/work/mouse_diag/msa
mkdir -p "$OUT" && cd "$OUT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR=$TNF/environment/cache/tmp
mkdir -p "$TMPDIR"
echo "JOB_START host=$(hostname) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ)"
$MM version
for sp in mouse human; do
  python3 - "$sp" <<'EOF'
import sys
sp = sys.argv[1]
seq = open(f"/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/targets/{sp}.fasta").read().split("\n", 1)[1].replace("\n", "")
open(f"{sp}_query.fasta", "w").write(f">{sp}_TNFa_mature\n{seq}\n")
EOF
  rm -rf ${sp}_q ${sp}_q.* tmp_${sp}_*
  $MM createdb ${sp}_query.fasta ${sp}_q -v 1
  for t in swissprot pdb; do
    # sensitive search; -a keeps the alignment backtrace that result2msa needs
    $MM search ${sp}_q $DB/$t ${sp}_res_$t tmp_${sp}_$t -s 7.5 -e 1e-3 --max-seqs 1000 -a --threads 4 -v 1
    $MM result2msa ${sp}_q $DB/$t ${sp}_res_$t ${sp}_msa_$t --msa-format-mode 5 --max-seq-id 0.95 --threads 4 -v 1
    $MM unpackdb ${sp}_msa_$t ${sp}_a3m_$t --unpack-suffix a3m -v 1
    ls ${sp}_a3m_$t | head -3
  done
done
# merge swissprot + pdb hits per species: query first, exact duplicate sequences dropped (the query's own entries are kept once as row 0)
python3 - <<'EOF'
import glob, os, re
for sp in ("mouse", "human"):
    seen, rows = set(), []
    src_counts = {}
    for t in ("swissprot", "pdb"):
        fs = sorted(glob.glob(f"{sp}_a3m_{t}/*"))
        assert len(fs) == 1, (sp, t, fs)
        txt = open(fs[0]).read().replace("\x00", "")
        recs = []
        hdr = None
        for line in txt.splitlines():
            if line.startswith(">"):
                hdr = line.strip(); recs.append([hdr, ""])
            elif recs:
                recs[-1][1] += line.strip()
        n = 0
        for i, (h, s) in enumerate(recs):
            key = s.replace("-", "").upper()
            if i == 0 and t == "swissprot":
                rows.append((">" + sp + "_query_" + "TNFa_mature", s)); seen.add(key); continue
            if key in seen:
                continue
            seen.add(key); rows.append((h + f" src={t}", s)); n += 1
        src_counts[t] = n
    with open(f"{sp}_msa.a3m", "w") as fh:
        for h, s in rows:
            fh.write(h + "\n" + s + "\n")
    print(f"{sp}: {len(rows)} sequences incl. query (swissprot {src_counts['swissprot']}, pdb {src_counts['pdb']} added after de-duplication)")
EOF
sha256sum mouse_msa.a3m human_msa.a3m > msa_sha256.txt
cat msa_sha256.txt
echo "JOB_END utc=$(date -u +%FT%TZ)"

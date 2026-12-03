#!/bin/bash
# run_novelty_shortlist.sh -- SHORTLIST-TRACK COPY of scripts/novelty/run_novelty.sh (original sha256 840aaa21a2d66420de70261eb495696893f85fa29465f261cb0092c0cfc55edc, untouched).
# Submits the CPU jobs of the novelty screen to Slurm (day partition) and returns IMMEDIATELY (no 'sbatch --wait'); the merge job runs by dependency.
#
#   scripts/shortlist/run_novelty_shortlist.sh <designs.tsv> <outdir> [options]
#
# designs.tsv : tab-separated, columns  design_id  sequence  complex_cif  binder_chain   (only the binder chain of complex_cif is used)
# outdir      : novelty_summary.tsv novelty_full.csv hits_seq.tsv hits_struct.tsv scope.json (written by the merge job), work/ (intermediates, timing.tsv), logs/, slurm_jobs.tsv
# options     : --per-shard N     designs per Foldseek shard (default 8; the original used 10)
#               --no-uniref90     skip the DIAMOND UniRef90 search
#               --esm-job JOBID --esm-dir DIR
#                                 the ESMFold monomers are produced by another (GPU) job: structure search of the 'esm' source starts when JOBID has finished OK and reads the PDBs
#                                 from DIR (linked as <outdir>/work/esm).  Without them the 'esm' source is NOT searched (screen_complete stays 1 for what was requested).
#               --esm-cpu         fold the sequences with ESMFold on a CPU node (original behaviour, 8 CPUs / 32 GB) instead of --esm-job
#               --exh-mid         also run the exhaustive (no-prefilter) MMseqs2 search on Swiss-Prot, PDB and PLAbDab (8 CPUs, ~10 min; hits are merged as a union with the
#                                 prefilter hits).  Thpdb / tnf_known / Proteinbase always get both searches (fix S1 of novelty_screen.py).
#               --fast            Foldseek prefilter instead of exhaustive TM-align (NOT the calibrated setting)
#               --drop-self       ignore hits of a query to itself    --keep c1,c2   copy extra input columns
#               --dry-run         write the job scripts and print the sbatch commands, submit nothing
#               --force           move an existing <outdir>/work aside instead of refusing to run
#               --tag NAME        job-name suffix / label in logs/campaign_jobs.tsv (default: basename of outdir)
# Differences from the original (all deliberate; the screening logic itself is in scripts/shortlist/novelty_screen.py, see its header):
#   * job table: <outdir>/slurm_jobs.tsv (the original appends to novelty/slurm_jobs.tsv, which is not a write path of this track) and logs/campaign_jobs.tsv
#   * sizes follow the track rules (CPU jobs <= 4 concurrent): seq 4 CPU/24 GB, structure 8 CPU/16 GB (measured MaxRSS < 1 GB) with the arrays throttled to 2 concurrent tasks, the 'esm' array
#     only after the 'cplx' array; DIAMOND keeps 16 CPUs (its run time is dominated by indexing the 73 GB UniRef90 in 2 G-letter blocks; 4 CPUs would not fit the time limit)
#   * ESMFold is not run here by default (GPU job outside, see --esm-job)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TNF=$(cd "$HERE/../.." && pwd)
source "$TNF/environment/env.sh"                       # TNF_PY (venv with gemmi/pandas) + caches under the project
CAMPAIGN_LOG=$TNF/logs/campaign_jobs.tsv

[ $# -ge 2 ] || { sed -n '2,28p' "$0"; exit 1; }
IN=$(realpath "$1"); OUT=$(realpath -m "$2"); shift 2
PER_SHARD=8; UR=1; EXH=0; ESMJOB=""; ESMDIR=""; ESMCPU=0; FAST=""; DROP=""; KEEP=""; DRY=0; FORCE=0; TAG=$(basename "$OUT")
while [ $# -gt 0 ]; do
  case $1 in
    --per-shard) PER_SHARD=$2; shift;;
    --no-uniref90) UR=0;;
    --exh-mid) EXH=1;;
    --esm-job) ESMJOB=$2; shift;;
    --esm-dir) ESMDIR=$(realpath -m "$2"); shift;;
    --esm-cpu) ESMCPU=1;;
    --fast) FAST="--fast";;
    --drop-self) DROP="--drop-self";;
    --keep) KEEP=$2; shift;;
    --dry-run) DRY=1;;
    --force) FORCE=1;;
    --tag) TAG=$2; shift;;
    *) echo "unknown option $1"; exit 1;;
  esac; shift
done
JOBS_TSV=$OUT/slurm_jobs.tsv

# ---- resources ----
ACCOUNT=gerstein; PART=day
CPU_SEQ=${NOV_CPUS_SEQ:-4};      MEM_SEQ=${NOV_MEM_SEQ:-24};      T_SEQ=01:00:00
CPU_UR=${NOV_CPUS_UNIREF:-16};   MEM_UR=${NOV_MEM_UNIREF:-32};    T_UR=02:00:00
CPU_ST=${NOV_CPUS_STRUCT:-8};    MEM_ST=${NOV_MEM_STRUCT:-16};    T_ST=02:00:00
CPU_ESM=8; MEM_ESM=32; T_ESM=01:00:00
CPU_MG=2; MEM_MG=8; T_MG=00:30:00
for v in $CPU_SEQ $CPU_UR $CPU_ST; do [ "$v" -le 16 ] || { echo "max 16 CPUs per job"; exit 1; }; done
for v in $MEM_SEQ $MEM_UR $MEM_ST; do [ "$v" -le 128 ] || { echo "max 128 GB per job"; exit 1; }; done
SPLITMEM=$(( MEM_SEQ * 3 / 4 ))G                         # mmseqs --split-memory-limit
THROTTLE=${NOV_ARRAY_THROTTLE:-2}                        # concurrent array tasks (seq + uniref + 2 = 4 concurrent CPU jobs)

W=$OUT/work; LOG=$OUT/logs
if [ -e "$W/queries.fasta" ]; then
  if [ $FORCE = 1 ]; then mv "$W" "$W.old.$(date -u +%Y%m%dT%H%M%SZ)"; rm -rf "$LOG"; else
    echo "ERROR: $W already holds a run (mixing runs would corrupt results). Use a new outdir or --force."; exit 1; fi
fi
mkdir -p "$W/jobs" "$W/tmp" "$LOG"
export TMPDIR=$W/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
SCREEN="$TNF_PY $HERE/novelty_screen.py"
T0=$(date +%s)
echo "[$(date -u +%FT%TZ)] run_novelty_shortlist: in=$IN out=$OUT"
$SCREEN prep --in "$IN" --work "$W"
NQ=$(grep -c '^>' "$W/queries.fasta")
NST=$($TNF_PY -c "import csv; print(sum(1 for r in csv.DictReader(open('$W/prep.csv')) if r['pdb_ok']=='1'))")
NSH=$(( (NST + PER_SHARD - 1) / PER_SHARD )); [ "$NSH" -le 8 ] || NSH=8
[ "$NST" -gt 0 ] || NSH=0
USE_ESM=0; if [ -n "$ESMJOB" ] || [ $ESMCPU = 1 ]; then USE_ESM=1; fi
if [ -n "$ESMJOB" ] && [ -z "$ESMDIR" ]; then echo "--esm-job needs --esm-dir"; exit 1; fi
EXPSTRUCT='["cplx"'; if [ $USE_ESM = 1 ]; then EXPSTRUCT="$EXPSTRUCT,\"esm\""; fi; EXPSTRUCT="$EXPSTRUCT]"
EXPSEQ=$($TNF_PY -c "import sys, json; sys.path.insert(0,'$HERE'); import novelty_screen as n; print(json.dumps(n.SEQ_DBS + (['uniref90'] if $UR else [])))")
echo "{\"expected_seq_dbs\": $EXPSEQ, \"expected_struct\": $EXPSTRUCT, \"shards\": $NSH, \"uniref90\": $UR, \"queries\": $NQ, \"queries_with_structure\": $NST, \"created_utc\": \"$(date -u +%FT%TZ)\", \"input\": \"$IN\", \"esm_job\": \"$ESMJOB\", \"esm_dir\": \"$ESMDIR\"}" > "$W/run_config.json"
echo "queries=$NQ with_structure=$NST struct_shards=$NSH esm=$USE_ESM uniref90=$UR"
if [ -n "$ESMDIR" ]; then [ -e "$W/esm" ] || ln -s "$ESMDIR" "$W/esm"; fi

# ---- job scripts (real bash scripts, so that 'module' works inside the jobs) ----
mkhdr() { cat <<EOF
#!/bin/bash
set -euo pipefail
source $TNF/environment/env.sh
export TMPDIR=$W/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p \$TMPDIR
echo host=\$(hostname -s) start=\$(date -u +%FT%TZ) job=\${SLURM_JOB_ID:-NA} task=\${SLURM_ARRAY_TASK_ID:-NA}
EOF
}
{ mkhdr; echo "$SCREEN seq --work $W --threads $CPU_SEQ --mem $SPLITMEM"; } > "$W/jobs/seq.sh"
{ mkhdr; echo "$SCREEN seq --work $W --dbs swissprot pdb plabdab --mode exhaustive --threads 8 --mem 24G"; } > "$W/jobs/seq_exh_mid.sh"
{ mkhdr; echo "module load DIAMOND/2.1.24-GCC-13.3.0"; echo "diamond version"; echo "$SCREEN uniref90 --work $W --threads $CPU_UR"; } > "$W/jobs/uniref.sh"
mkstruct() { # src -> array task t = 2*shard + (0: PDB100, 1: AFDB Swiss-Prot)
  { mkhdr; cat <<EOF
T=\${SLURM_ARRAY_TASK_ID:?}
SHARD=\$(( T / 2 ))
if [ \$(( T % 2 )) -eq 0 ]; then DB=pdb; else DB=afsp; fi
$SCREEN struct --work $W --src $1 --shard \$SHARD/$NSH --sdbs \$DB --threads $CPU_ST $FAST
EOF
  } > "$W/jobs/struct_$1.sh"
}
mkstruct cplx; mkstruct esm
{ mkhdr; echo "ESM_DEVICE=cpu $SCREEN esm --work $W"; } > "$W/jobs/esm_cpu.sh"
{ mkhdr; echo "$SCREEN merge --in $IN --work $W --outdir $OUT $DROP --keep '$KEEP'"; } > "$W/jobs/merge.sh"
chmod +x "$W"/jobs/*.sh
for f in seq seq_exh_mid uniref struct_cplx struct_esm esm_cpu merge; do bash -n "$W/jobs/$f.sh"; done

SB="sbatch --parsable -A $ACCOUNT -p $PART"
[ $DRY = 1 ] && SB="echo DRY-RUN: sbatch -A $ACCOUNT -p $PART"
submit() { # name cpus mem_GB time logpattern script [extra sbatch args...]
  local n=$1 c=$2 m=$3 t=$4 lp=$5 s=$6; shift 6
  $SB -J "$n" -c "$c" --mem="${m}G" -t "$t" -o "$LOG/$n.$lp.log" "$@" "$s" | tail -1
}
declare -A PURP
IDS=""
J_SEQ=$(submit nov_seq $CPU_SEQ $MEM_SEQ $T_SEQ %j "$W/jobs/seq.sh"); echo "seq job: $J_SEQ"; IDS="$J_SEQ"; PURP["$J_SEQ"]="nov_seq:MMseqs2 sequence screen"
if [ $UR = 1 ]; then J_UR=$(submit nov_uniref $CPU_UR $MEM_UR $T_UR %j "$W/jobs/uniref.sh"); echo "uniref90 job: $J_UR"; IDS="$IDS $J_UR"; PURP["$J_UR"]="nov_uniref:DIAMOND UniRef90"; fi
if [ $EXH = 1 ]; then
  J_EX=$(submit nov_seq_exh_mid 8 32 01:30:00 %j "$W/jobs/seq_exh_mid.sh" --dependency=afterany:$J_SEQ); echo "exhaustive-search job (swissprot, pdb, plabdab): $J_EX"; IDS="$IDS $J_EX"; PURP["$J_EX"]="nov_seq_exh_mid:exhaustive MMseqs2 search swissprot/pdb/plabdab"
fi
J_ST=""
if [ "$NSH" -gt 0 ]; then
  J_ST=$(submit nov_struct $CPU_ST $MEM_ST $T_ST %A_%a "$W/jobs/struct_cplx.sh" --array=0-$(( 2*NSH - 1 ))%$THROTTLE); echo "structure array job (complex binder chain): $J_ST (tasks 0..$((2*NSH-1)), max $THROTTLE concurrent)"
  IDS="$IDS $J_ST"; PURP["$J_ST"]="nov_struct:Foldseek exhaustive TM-align, AF2-complex binder chain"
fi
J_ESM=""; J_ESS=""
if [ $ESMCPU = 1 ]; then
  J_ESM=$(submit nov_esm $CPU_ESM $MEM_ESM $T_ESM %j "$W/jobs/esm_cpu.sh"); echo "ESMFold (CPU) job: $J_ESM"; IDS="$IDS $J_ESM"; PURP["$J_ESM"]="nov_esm:ESMFold monomers on CPU"
elif [ -n "$ESMJOB" ]; then
  J_ESM=$ESMJOB
fi
if [ "$USE_ESM" = 1 ] && [ "$NSH" -gt 0 ]; then
  DEPS="afterok:$J_ESM"; if [ -n "$J_ST" ]; then DEPS="$DEPS,afterany:$J_ST"; fi        # after the ESMFold job and after the 'cplx' array (keeps <= 4 concurrent CPU jobs)
  J_ESS=$(submit nov_esmfs $CPU_ST $MEM_ST $T_ST %A_%a "$W/jobs/struct_esm.sh" --array=0-$(( 2*NSH - 1 ))%$THROTTLE --dependency=$DEPS)
  echo "structure array job (ESMFold monomer): $J_ESS (dependency $DEPS)"; IDS="$IDS $J_ESS"; PURP["$J_ESS"]="nov_esmfs:Foldseek exhaustive TM-align, ESMFold monomer"
fi
DEP="afterany:$(echo $IDS | tr ' ' ':')"; if [ -n "$ESMJOB" ]; then DEP="$DEP:$ESMJOB"; fi
J_MG=$($SB -J nov_merge -c $CPU_MG --mem=${MEM_MG}G -t $T_MG -d "$DEP" -o "$LOG/nov_merge.%j.log" "$W/jobs/merge.sh" | tail -1)
echo "merge job: $J_MG (dependency $DEP)"; PURP["$J_MG"]="nov_merge:merge + novelty levels"
if [ $DRY = 1 ]; then echo "DRY RUN: nothing submitted; job scripts are in $W/jobs"; exit 0; fi
NOW=$(date -u +%FT%TZ)
for j in $IDS $J_MG; do
  n=${PURP["$j"]%%:*}; p=${PURP["$j"]#*:}
  printf "%s\t%s_%s\t%s (%s: %s designs)\t%s\n" "$j" "$n" "$TAG" "$p" "$TAG" "$NQ" "$NOW" >> "$CAMPAIGN_LOG"
done
printf '{"submitted_utc":"%s","jobs":{"seq":"%s","uniref":"%s","struct_cplx":"%s","esm_job":"%s","struct_esm":"%s","merge":"%s"}}\n' "$NOW" "$J_SEQ" "${J_UR:-}" "$J_ST" "${J_ESM:-}" "$J_ESS" "$J_MG" > "$OUT/submitted_jobs.json"
$TNF_PY "$HERE/log_slurm_jobs.py" --tsv "$JOBS_TSV" --purpose "novelty screen $TAG: $NQ designs, $NSH struct shard(s)" --outdir "$OUT" --retries 1 $IDS $J_MG || true
echo "[$(date -u +%FT%TZ)] submitted ($IDS $J_MG); returns now. Results appear in $OUT/novelty_summary.tsv when the merge job has finished (sacct -j $J_MG)."

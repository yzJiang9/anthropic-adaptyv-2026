#!/bin/bash
# run_ph_v3.sh - chained sbatch pipeline for the independence-aware, quality-gated pH evidence (ph_multiconf_v3).  Returns IMMEDIATELY and prints the job ids.
#
#   scripts/quality/run_ph_v3.sh --ids FILE --name NAME [--dry-run] [options]
#
# FILE   one design_id per line (they do NOT have to be in the research set; AF2/Boltz outputs are discovered by scripts/quality/structure_index.py).
# NAME   short tag; every artefact of this run is work/quality/v3/{lists,logs}/<NAME>_*  and the published tables carry a build_id with <NAME> in it.
#
# Chain (every step skips work whose result already exists for the same run identity; the whole script is safe to call again later and then only does
# the work that became possible in the meantime - e.g. Boltz seeds that landed after the first call):
#   (a)  one CPU job that does three things in order:
#        (a1) rebuild-plan: which designs still need R1a's boltz_target_rebuilt (missing cif/json, or the Boltz input sha256 changed)
#        (a2) scripts/quality/rebuild_boltz_target.py run on exactly those designs (byte-deterministic, so re-running never invalidates a relaxation;
#             without this step a NEW design id never gets a rebuilt Boltz structure and all its Boltz clusters stay non-main)
#        (a3) collect + coordinate quality -> work/quality/v3/lists/<NAME>_plan_list.tsv and <NAME>_relax_list.tsv (AF2 first, then rebuilt Boltz
#             seeds 1-2, then seeds 3-6; --priority-ids designs first inside each group; the rest -> <NAME>_relax_list.tsv.overflow)
#   (b)  restrained relaxation of every structure that has no valid relaxed version yet, INCLUDING the rebuilt Boltz structures
#        (scripts/quality/relax_cpu.sbatch array; the rebuilt structures are relaxed under the label '<source>_rebuilt')
#   (c)  collect again (the relaxed / rebuilt structures now exist) -> work/quality/v3/lists/<NAME>_list.tsv
#   (d)  PROPKA array (scripts/quality/ph_v3_propka.sbatch, cached by structure sha256 + variant + protocol hash)
#   (e)  summarize --merge -> tables/ph_clusters_v3.tsv, ph_mechanism_v3.tsv, ph_sites_v3.tsv, ph_multiconf_pairs_v3.tsv, ph_noise_floor_v3.tsv,
#        ph_rule_sensitivity_v3.tsv  (atomic; only the rows of the designs in FILE are replaced)
#
# Options: --relax-array N (default 24 tasks)  --relax-chunk K (default 3 structures per task, i.e. capacity 72)  --relax-concurrent C (default 8)
#          --propka-array N (default 8)        --propka-concurrent C (default 8)  --no-relax  --no-propka  --skip-collect  --no-rebuild
#          --priority-ids FILE (designs relaxed first)  --variants on,off  --reuse-v2x (migrate verified v2x PROPKA cache entries)  --dry-run
#          --relax-exclude NODELIST  sbatch --exclude for the relaxation array (e.g. the faulty A100 node)
#          --relax-cpu      force the CPU path;  --auto-gpu-min N  auto-mode threshold (default 24 structures)
# PLATFORM (default = auto): the estimated number of structures that still need relaxation decides.  > --auto-gpu-min (24) -> GPU path
#          (scripts/quality/relax.sbatch, 6 GPUs, bad-GPU guard, one ledger row per array task), otherwise the CPU path.  An explicit
#          --relax-gpu / --relax-cpu / --no-relax / --relax-array / --relax-chunk overrides the auto choice.  The chosen mode and the reason
#          are printed as the first line of output.
# CONCURRENT DRIVERS: two callers with different --name share tables/ph_*_v3.tsv, work/quality/v3/propka_cache/ and structures_rebuilt/.
#          The caches are keyed by structure sha256 and written with temp+os.replace, so they are safe; the rebuild step and
#          `summarize --merge` are additionally serialised with flock on work/quality/v3/{.rebuild.lock,.merge.lock}.
#          --relax-gpu [N]  relax on pi_gerstein_gpu via scripts/quality/relax.sbatch (OpenMM CUDA, 1 GPU per array task, at most N GPUs at a time,
#                           default N=6; includes that script's faulty-GPU requeue guard - MEASURED 26-38 s per structure on an A100 vs 337-426 s on
#                           CPU, but a task scheduled onto the faulty A100 slot on r813u29n03 requeues itself in a loop while the other GPUs are busy;
#                           pass --relax-exclude r813u29n03 if you see that).  Defaults become --relax-array 40 --relax-chunk 8
#                           (capacity 320 structures) and every array task is written to tables/compute_usage.csv by a chained ledger job.
# Compute: CPU only, partition day, 4 CPUs / 16 GB per task; at most --relax-concurrent + --propka-concurrent tasks run at a time and the two arrays are
# chained (never concurrent).  No GPU.
set -uo pipefail
TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
PY="$TNF/environment/venv_analysis/bin/python"
V3="$TNF/work/quality/v3"

IDS=""; NAME=""; DRY=0; RELAX_ARRAY=""; RELAX_CHUNK=""; RELAX_CONC=""; PROPKA_ARRAY=8; PROPKA_CONC=8
DO_RELAX=1; DO_PROPKA=1; SKIP_COLLECT=0; VARIANTS="on,off"; REUSE_V2X=""; DO_REBUILD=1; PRIORITY_IDS=""
RELAX_GPU=-1; GPU_CONC=6; RELAX_EXCLUDE=""   # RELAX_GPU: -1 = auto (decide from the estimated relaxation load), 0 = CPU, 1 = GPU
RELAX_ARRAY_SET=0; RELAX_CHUNK_SET=0; AUTO_GPU_MIN=24
while [ $# -gt 0 ]; do
  case "$1" in
    --ids) IDS=$2; shift 2;;
    --name) NAME=$2; shift 2;;
    --dry-run) DRY=1; shift;;
    --relax-array) RELAX_ARRAY=$2; RELAX_ARRAY_SET=1; shift 2;;
    --relax-chunk) RELAX_CHUNK=$2; RELAX_CHUNK_SET=1; shift 2;;
    --relax-concurrent) RELAX_CONC=$2; shift 2;;
    --relax-gpu) RELAX_GPU=1
                 case "${2:-}" in ''|-*) shift;; *[!0-9]*) shift;; *) GPU_CONC=$2; shift 2;; esac;;
    --propka-array) PROPKA_ARRAY=$2; shift 2;;
    --propka-concurrent) PROPKA_CONC=$2; shift 2;;
    --no-relax) DO_RELAX=0; RELAX_GPU=0; shift;;
    --relax-cpu) RELAX_GPU=0; shift;;
    --auto-gpu-min) AUTO_GPU_MIN=$2; shift 2;;
    --no-propka) DO_PROPKA=0; shift;;
    --no-rebuild) DO_REBUILD=0; shift;;
    --priority-ids) PRIORITY_IDS=$2; shift 2;;
    --relax-exclude) RELAX_EXCLUDE=$2; shift 2;;
    --skip-collect) SKIP_COLLECT=1; shift;;
    --variants) VARIANTS=$2; shift 2;;
    --reuse-v2x) REUSE_V2X="--reuse-v2x"; shift;;
    -h|--help) sed -n '2,30p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done
[ -n "$IDS" ] || { echo "--ids FILE is required" >&2; exit 2; }
[ -n "$NAME" ] || { echo "--name NAME is required" >&2; exit 2; }
if [ "$DRY" -eq 0 ] && [ ! -f "$IDS" ]; then echo "--ids file not found: $IDS" >&2; exit 2; fi
case "$NAME" in *[^A-Za-z0-9_.-]*) echo "--name must be [A-Za-z0-9_.-]+" >&2; exit 2;; esac
# ---------------------------------------------------------------- auto platform choice (coordinator request 2026-10-10 ~03:20Z)
# The exact relaxation list only exists after step (a), but the platform has to be fixed at submit time, so estimate the load cheaply from the
# filesystem: AF2 human fused_template predictions without a relaxed version + Boltz human trimer predictions without a relaxed REBUILT version
# (step (a2) creates the rebuilt structures, so a design whose Boltz predictions exist but are not yet rebuilt still counts).
estimate_relax_load() {
  local ids=$1 n=0 id f b m src d
  [ -f "$ids" ] || { echo 0; return; }
  while read -r id; do
    case "$id" in ''|'#'*) continue;; esac
    for f in "$TNF"/validation/af2mm/*/cif/"${id}"__human__fused_template__model_*_multimer_v3.cif; do
      [ -e "$f" ] || continue
      b=$(basename "$f"); m=${b##*model_}; m=${m%%_*}
      [ -f "$TNF/structures_relaxed/$id/af2_m${m}_human_relaxed.json" ] || n=$((n+1))
    done
    for d in "$TNF"/validation/*/boltz_results_*"${id}"__human__trimer; do
      [ -d "$d" ] || continue
      b=$(basename "$d"); src=$(basename "$(dirname "$d")")
      n=$((n+1))
    done
    for f in "$TNF"/structures_rebuilt/"$id"/*_rebuilt.cif; do
      [ -e "$f" ] || continue
      b=$(basename "$f"); src=${b%_human_rebuilt.cif}
      [ -f "$TNF/structures_relaxed/$id/${src}_rebuilt_human_relaxed.json" ] && n=$((n-1))
    done
  done < "$ids"
  [ "$n" -lt 0 ] && n=0
  echo "$n"
}
AUTO_WHY=""
if [ "$RELAX_GPU" -eq -1 ]; then
  if [ "$RELAX_ARRAY_SET" -eq 1 ] || [ "$RELAX_CHUNK_SET" -eq 1 ]; then
    RELAX_GPU=0
    AUTO_WHY="auto -> CPU because --relax-array/--relax-chunk was given explicitly"
  else
    EST=$(estimate_relax_load "$IDS")
    if [ "${EST:-0}" -gt "$AUTO_GPU_MIN" ]; then
      RELAX_GPU=1
      AUTO_WHY="auto -> GPU: estimated $EST structures need relaxation (> $AUTO_GPU_MIN)"
    else
      RELAX_GPU=0
      AUTO_WHY="auto -> CPU: estimated $EST structures need relaxation (<= $AUTO_GPU_MIN)"
    fi
  fi
else
  AUTO_WHY="platform fixed by an explicit flag"
fi

# defaults depend on the relaxation platform: CPU ~5.6 min/structure, GPU (OpenMM CUDA) 26-38 s/structure, so GPU tasks take more structures each
if [ "$RELAX_GPU" -eq 1 ]; then
  RELAX_SCRIPT="$TNF/scripts/quality/relax.sbatch"; RELAX_PLATFORM="GPU(pi_gerstein_gpu, OpenMM CUDA, 1 GPU/task)"
  : "${RELAX_ARRAY:=40}"; : "${RELAX_CHUNK:=8}"; RELAX_CONC=$GPU_CONC
else
  RELAX_SCRIPT="$TNF/scripts/quality/relax_cpu.sbatch"; RELAX_PLATFORM="CPU(day, OpenMM CPU, 4 threads)"
  : "${RELAX_ARRAY:=24}"; : "${RELAX_CHUNK:=3}"; : "${RELAX_CONC:=8}"
fi

mkdir -p "$V3/lists" "$V3/logs" "$V3/builds" "$V3/propka_cache" "$V3/tmp"
: > /dev/null; [ -e "$V3/.merge.lock" ] || : > "$V3/.merge.lock"; [ -e "$V3/.rebuild.lock" ] || : > "$V3/.rebuild.lock"
PLAN="$V3/lists/${NAME}_plan_list.tsv"
RBIDS="$V3/lists/${NAME}_rebuild_ids.txt"
RBTAB="$V3/lists/${NAME}_boltz_target_rebuild.tsv"
RELAXL="$V3/lists/${NAME}_relax_list.tsv"
FINAL="$V3/lists/${NAME}_list.tsv"
N_IDS=$( [ -f "$IDS" ] && grep -cve '^[[:space:]]*$' -e '^#' "$IDS" || echo "?" )
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
SB=(sbatch -A gerstein -p day -c 4 --mem=16G --open-mode=append)

say() { echo "$@"; }
submit() {   # submit <jobname> <dependency-or-empty> <extra sbatch args...> -- <command string>;  echoes the job id (dry-run: a placeholder)
  local jn=$1; shift
  local dep=$1; shift
  local extra=(); while [ "$1" != "--" ]; do extra+=("$1"); shift; done; shift
  local cmd=$1
  local args=("${SB[@]}" -J "$jn" -o "$V3/logs/${jn}_%A_%a.out" -e "$V3/logs/${jn}_%A_%a.err")
  [ -n "$dep" ] && args+=(--dependency="$dep" --kill-on-invalid-dep=yes)
  args+=("${extra[@]}")
  if [ "$DRY" -eq 1 ]; then
    printf '  %q ' "${args[@]}" >&2; printf -- '--wrap %q\n' "$cmd" >&2
    echo "DRYRUN_${jn}"
  else
    local out; out=$("${args[@]}" --wrap "$cmd")
    local rc=$?
    if [ $rc -ne 0 ]; then echo "SUBMIT_FAILED($jn): $out" >&2; echo "FAILED"; return 1; fi
    echo "$out" | tr -dc '0-9'
  fi
}
submit_script() {  # submit_script <jobname> <dependency> <array-spec-or-empty> <script> <script args...>
  local jn=$1 dep=$2 arr=$3 script=$4; shift 4
  # NOTE: sbatch --export takes a COMMA-SEPARATED list, so --export=ALL,PHV3_VARIANTS=on,off would set PHV3_VARIANTS=on and try to export a
  # variable called "off".  That bug made the PROPKA stage compute only the termini-on variant, so summarize could not score P_off and silently
  # dropped every cluster of the panel designs (found 2026-10-10 ~04:30Z).  The variants are therefore passed as ARGUMENTS, never via --export.
  local args=(sbatch -J "$jn")
  [ -n "$dep" ] && args+=(--dependency="$dep" --kill-on-invalid-dep=yes)
  [ -n "$arr" ] && args+=(--array="$arr")
  [ -n "${SUBMIT_EXCLUDE:-}" ] && args+=(--exclude="$SUBMIT_EXCLUDE")
  args+=("$script" "$@")
  if [ "$DRY" -eq 1 ]; then
    printf '  %q ' "${args[@]}" >&2; echo >&2
    echo "DRYRUN_${jn}"
  else
    local out; out=$("${args[@]}")
    local rc=$?
    if [ $rc -ne 0 ]; then echo "SUBMIT_FAILED($jn): $out" >&2; echo "FAILED"; return 1; fi
    echo "$out" | tr -dc '0-9'
  fi
}

say "relaxation platform: $RELAX_PLATFORM  ($AUTO_WHY)"
say "run_ph_v3.sh  name=$NAME  ids=$IDS ($N_IDS designs)  utc=$(date -u +%FT%TZ)  dry_run=$DRY"
say "  plan list   $PLAN"
say "  relax list  $RELAXL"
say "  final list  $FINAL"
[ "$DRY" -eq 1 ] && say "  (dry run: the exact sbatch command lines are printed on stderr; nothing is submitted)"

J_COLLECT=""; J_RELAX=""; J_COLLECT2=""; J_PROPKA=""; J_SUM=""
PRI_ARG=""; [ -n "$PRIORITY_IDS" ] && PRI_ARG="--priority-ids $PRIORITY_IDS"
CMD_REBUILD=""
if [ "$DO_REBUILD" -eq 1 ]; then
  # flock: two drivers (different --name) may rebuild overlapping designs; structures_rebuilt/<id>/... is shared state
  CMD_REBUILD="$PY $TNF/scripts/quality/ph_multiconf_v3.py rebuild-plan --ids $IDS --out $RBIDS $PRI_ARG; \
if [ -s $RBIDS ]; then flock -w 7200 $V3/.rebuild.lock $PY $TNF/scripts/quality/rebuild_boltz_target.py run --ids $RBIDS --species human --out-table $RBTAB || echo REBUILD_FAILED_CONTINUING; \
else echo 'rebuild: nothing to do'; fi; "
fi
CMD_COLLECT="source $TNF/environment/env.sh; cd $TNF; ${CMD_REBUILD}$PY $TNF/scripts/quality/ph_multiconf_v3.py collect --ids $IDS --out $PLAN --relax-out $RELAXL --relax-capacity $((RELAX_ARRAY*RELAX_CHUNK)) --name $NAME $PRI_ARG"
CMD_COLLECT2="source $TNF/environment/env.sh; cd $TNF; $PY $TNF/scripts/quality/ph_multiconf_v3.py collect --ids $IDS --out $FINAL --name $NAME"
# flock: summarize --merge is a read-modify-write of the shared tables/ph_*_v3.tsv, so concurrent drivers must serialise here
CMD_SUM="source $TNF/environment/env.sh; cd $TNF; flock -w 7200 $V3/.merge.lock $PY $TNF/scripts/quality/ph_multiconf_v3.py summarize --list $FINAL --name $NAME --merge"

if [ "$SKIP_COLLECT" -eq 0 ]; then
  J_COLLECT=$(submit "phv3_collect_${NAME}" "" -t 04:00:00 -- "$CMD_COLLECT")
  say "(a) rebuild + collect + quality : job $J_COLLECT  (rebuild $([ "$DO_REBUILD" -eq 1 ] && echo enabled || echo disabled); priority ids: ${PRIORITY_IDS:-none})"
else
  say "(a) collect skipped (--skip-collect); using the existing $FINAL"
fi

if [ "$DO_RELAX" -eq 1 ]; then
  DEP=""; [ -n "$J_COLLECT" ] && DEP="afterok:$J_COLLECT"
  SUBMIT_EXCLUDE="$RELAX_EXCLUDE"
  J_RELAX=$(submit_script "phv3_relax_${NAME}" "$DEP" "0-$((RELAX_ARRAY-1))%${RELAX_CONC}" "$RELAX_SCRIPT" "$RELAXL" "$RELAX_CHUNK")
  SUBMIT_EXCLUDE=""
  say "(b) restrained relaxation array  : job $J_RELAX  on $RELAX_PLATFORM (array 0-$((RELAX_ARRAY-1))%${RELAX_CONC}, ${RELAX_CHUNK} structures per task, capacity $((RELAX_ARRAY*RELAX_CHUNK)))"
  if [ "$RELAX_GPU" -eq 1 ]; then
    # hard rule 3: every GPU job goes into tables/compute_usage.csv; one ledger row per ARRAY TASK (ledger.py reads sacct, so it must run afterwards)
    LCMD="source $TNF/environment/env.sh; cd $TNF; for t in \$(sacct -j ${J_RELAX} -X -n -P --format=JobID | tr -d ' '); do \$TNF_PY $TNF/scripts/ledger.py add \"\$t\" 'R1b ph_multiconf_v3 restrained relaxation (GPU) for ${NAME}' --note 'run_ph_v3.sh --relax-gpu'; done; \$TNF_PY $TNF/scripts/ledger.py show | tail -3"
    J_LEDGER=$(submit "phv3_ledger_${NAME}" "afterany:$J_RELAX" -t 00:20:00 -- "$LCMD")
    say "    GPU ledger job                : $J_LEDGER (writes one tables/compute_usage.csv row per array task)"
  fi
  say "    tasks with no work exit 0; overflow beyond the capacity is listed in ${RELAXL}.overflow and those clusters stay in the sensitivity block"
else
  say "(b) relaxation skipped (--no-relax)"
fi

DEP=""
if [ -n "$J_RELAX" ]; then DEP="afterany:$J_RELAX"; elif [ -n "$J_COLLECT" ]; then DEP="afterok:$J_COLLECT"; fi
if [ "$SKIP_COLLECT" -eq 0 ]; then
  J_COLLECT2=$(submit "phv3_collect2_${NAME}" "$DEP" -t 02:00:00 -- "$CMD_COLLECT2")
  say "(c) collect again (final list)   : job $J_COLLECT2"
fi

if [ "$DO_PROPKA" -eq 1 ]; then
  DEP=""; [ -n "$J_COLLECT2" ] && DEP="afterok:$J_COLLECT2"
  J_PROPKA=$(submit_script "phv3_propka_${NAME}" "$DEP" "0-$((PROPKA_ARRAY-1))%${PROPKA_CONC}" "$TNF/scripts/quality/ph_v3_propka.sbatch" "$FINAL" "$PROPKA_ARRAY" --variants "$VARIANTS" $REUSE_V2X)
  say "(d) PROPKA array                 : job $J_PROPKA  (array 0-$((PROPKA_ARRAY-1))%${PROPKA_CONC}, round robin over designs, cached by sha256+variant+protocol hash)"
else
  say "(d) PROPKA skipped (--no-propka)"
fi

DEP=""
if [ -n "$J_PROPKA" ]; then DEP="afterany:$J_PROPKA"; elif [ -n "$J_COLLECT2" ]; then DEP="afterok:$J_COLLECT2"; fi
J_SUM=$(submit "phv3_summarize_${NAME}" "$DEP" -t 01:00:00 -- "$CMD_SUM")
say "(e) summarize --merge            : job $J_SUM"

MAN="$V3/logs/${NAME}_chain_${STAMP}.json"
$PY - "$MAN" <<EOF
import json, sys
json.dump(dict(name="$NAME", utc="$(date -u +%FT%TZ)", ids_file="$IDS", n_ids="$N_IDS", dry_run=bool($DRY),
               plan_list="$PLAN", relax_list="$RELAXL", final_list="$FINAL", rebuild_ids="$RBIDS",
               rebuild_table="$RBTAB", rebuild_enabled=bool($DO_REBUILD), priority_ids="$PRIORITY_IDS",
               jobs=dict(collect="$J_COLLECT", relax="$J_RELAX", collect2="$J_COLLECT2", propka="$J_PROPKA", summarize="$J_SUM"),
               relax_array="0-$((RELAX_ARRAY-1))%${RELAX_CONC}", relax_chunk=$RELAX_CHUNK,
               relax_platform="$RELAX_PLATFORM", relax_gpu=bool($RELAX_GPU), ledger_job="${J_LEDGER:-}",
               propka_array="0-$((PROPKA_ARRAY-1))%${PROPKA_CONC}", variants="$VARIANTS"), open(sys.argv[1], "w"), indent=1)
EOF
say "chain manifest: $MAN"
say "job ids: ${J_COLLECT:-none} ${J_RELAX:-none} ${J_COLLECT2:-none} ${J_PROPKA:-none} ${J_SUM:-none}"
exit 0

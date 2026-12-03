#!/usr/bin/env bash
# gpu_guard.sh -- per-GPU health guard for Slurm GPU jobs.
#
# Usage (sourced from a job script, safe under `set -u` / `set -o pipefail`; never calls `exit`, never relies on `set -e`):
#     source /gpfs/gibbs/pi/gerstein/yj329/GLP1R/scripts/gpu_guard.sh
#     glp1r_gpu_guard "$BOLTZGEN_PY" || exit $?          # exit code 75 (EX_TEMPFAIL) = no healthy GPU -> requeue / retry elsewhere
# Standalone:  bash scripts/gpu_guard.sh <python_with_torch>
#
# What it does
#   1. lists the GPUs allocated to the job: the tokens of $CUDA_VISIBLE_DEVICES (Slurm sets them to local ordinals 0..n-1 for a
#      cgroup-constrained job; UUID tokens also work); if unset, the indices reported by `nvidia-smi`;
#   2. runs a REAL CUDA kernel check (matmul with a known result, a reduction, synchronise) on EACH GPU in its own process with
#      CUDA_VISIBLE_DEVICES=<that token> (so a broken device cannot poison the others) and a wall-clock timeout;
#   3. exports CUDA_VISIBLE_DEVICES=<healthy tokens only> (original order) plus
#        GLP1R_GPU_GUARD_HEALTHY / GLP1R_GPU_GUARD_BAD / GLP1R_GPU_GUARD_N_HEALTHY / GLP1R_GPU_GUARD_NAMES;
#   4. appends one line per unhealthy GPU to logs/bad_gpu_events.tsv:  job<TAB>host<TAB>idx<TAB>utc   (4 columns, no header;
#      idx = the token as seen inside the job, i.e. the LOCAL index) and a longer line (+ PCI bus id when nvidia-smi reports it and
#      the reason) to logs/bad_gpu_events_detail.tsv;
#   5. returns 75 when NO allocated GPU is healthy (also when none is visible at all, idx logged as "none"); returns 0 otherwise.
#      A job that asked for 2 GPUs and kept 1 healthy returns 0 and runs on the healthy one (the bad one is still logged).
#
# Tunables (environment): GLP1R_GUARD_MIN_MIB (require at least this much GPU memory, default 0), GLP1R_GUARD_TIMEOUT_S (per GPU,
# default 180), GLP1R_BAD_GPU_EVENTS (events file), GLP1R_GUARD_VERBOSE=1 (print the per-GPU test output).
#
# Requesting a healthy A100 on r813u29n03: the lab node has 4 A100-80G and the slot with PCI 0000:31:00.0 (node GPU index 0) is
# faulty; Slurm tends to hand a 1-GPU job exactly that slot. Request TWO GPUs (`--gres=gpu:a100:2`) when the second one is wanted
# as insurance, run this guard, and let the job continue on the healthy one (the job occupies a second GPU only while it runs);
# alternatively use `--exclude`-free retries: exit 75 -> `scontrol requeue` (the slurm wrapper does this). The guard decides per job
# from a real kernel, never from the index, because which physical slot is bad can change after maintenance.

glp1r_gpu_guard() {
  local py="${1:-}"
  if [ -z "$py" ] || [ ! -x "$py" ]; then
    echo "glp1r_gpu_guard: usage: glp1r_gpu_guard <python_with_torch> (got '${py}')" >&2
    return 2
  fi
  local root="${GLP1R:-/gpfs/gibbs/pi/gerstein/yj329/GLP1R}"
  local events="${GLP1R_BAD_GPU_EVENTS:-$root/logs/bad_gpu_events.tsv}"
  local detail="${events%.tsv}_detail.tsv"
  local min_mib="${GLP1R_GUARD_MIN_MIB:-0}"
  local tmo="${GLP1R_GUARD_TIMEOUT_S:-180}"
  local job="${SLURM_JOB_ID:-nojob}" host utc
  host="$(hostname -s 2>/dev/null || echo unknown)"
  mkdir -p "$(dirname "$events")" 2>/dev/null

  # ---- 1. allocated GPU tokens
  local -a toks=()
  local raw="${CUDA_VISIBLE_DEVICES:-}"
  if [ -n "$raw" ] && [ "$raw" != "NoDevFiles" ] && [ "$raw" != "-1" ]; then
    IFS=',' read -r -a toks <<< "$raw"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    local idx
    while IFS= read -r idx; do idx="${idx//[[:space:]]/}"; [ -n "$idx" ] && toks+=("$idx"); done \
      < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null)
  fi
  # keep only plausible device tokens (ordinals, GPU-/MIG- UUIDs); nvidia-smi prints failures on stdout
  local -a clean=() tk
  for tk in "${toks[@]:-}"; do
    case "$tk" in
      ''|*[!0-9A-Za-z/_.:-]*) ;;
      *[!0-9]*) case "$tk" in GPU-*|MIG-*) clean+=("$tk");; esac ;;
      *) clean+=("$tk") ;;
    esac
  done
  toks=("${clean[@]:-}")
  [ "${#toks[@]}" -eq 1 ] && [ -z "${toks[0]}" ] && toks=()

  # ---- nvidia-smi diagnostics (also catches 'Unable to determine the device handle for GPU0: 0000:31:00.0')
  local smi_out=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    smi_out="$(nvidia-smi -L 2>&1; nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total --format=csv,noheader 2>&1)"
  else
    smi_out="nvidia-smi not found"
  fi
  local smi_bad_pci
  smi_bad_pci="$(printf '%s\n' "$smi_out" | grep -i 'unable to determine the device handle' | grep -o '[0-9A-Fa-f]\{4,8\}:[0-9A-Fa-f]\{2\}:[0-9A-Fa-f]\{2\}\.[0-9]' | head -1)"

  # ---- 2. per-GPU real-kernel test (parallel, isolated processes)
  local tmpd
  tmpd="$(mktemp -d "${TMPDIR:-/tmp}/glp1r_guard.XXXXXX" 2>/dev/null)" || tmpd="$root/tmp/glp1r_guard.$$"
  mkdir -p "$tmpd"
  local code='
import os, sys
try:
    import torch
except ImportError:
    try:                      # JAX-only environments (BindCraft2 venv): same kernel check through XLA
        import jax, jax.numpy as jnp
        if jax.default_backend() != "gpu":
            print("GUARD_FAIL jax_backend_" + jax.default_backend()); sys.exit(2)
        a = jnp.ones((512, 512)); b = (a @ a).block_until_ready(); s = jnp.arange(1 << 20, dtype=jnp.float32).sum().block_until_ready()
        ok = abs(float(b[0, 0]) - 512.0) < 1e-3 and abs(float(s) - (((1 << 20) - 1) * (1 << 20) / 2)) < 2e6
        d = jax.devices()[0]
        mib = int((d.memory_stats() or {}).get("bytes_limit", 0)) // (1 << 20)
        print("GUARD_OK" if ok else "GUARD_FAIL wrong_result", "name=" + str(d.device_kind), "total_mib=%d" % mib, "cap=jax")
        sys.exit(0 if ok else 4)
    except Exception as e:
        print("GUARD_FAIL import_torch_and_jax", type(e).__name__, str(e)[:160]); sys.exit(5)
except Exception as e:
    print("GUARD_FAIL import_torch", type(e).__name__, e); sys.exit(5)
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    print("GUARD_FAIL cuda_unavailable"); sys.exit(2)
try:
    d = torch.device("cuda:0")
    a = torch.ones(512, 512, device=d)
    b = a @ a
    s = torch.arange(1 << 20, device=d, dtype=torch.float32).sum()
    torch.cuda.synchronize()
    ok = abs(float(b[0, 0].item()) - 512.0) < 1e-3 and bool(torch.isfinite(b).all().item()) and abs(float(s.item()) - (((1 << 20) - 1) * (1 << 20) / 2)) < 2e6
    p = torch.cuda.get_device_properties(0)
    mib = int(p.total_memory // (1 << 20))
    print("GUARD_OK" if ok else "GUARD_FAIL wrong_result", "name=" + p.name, "total_mib=%d" % mib, "cap=%d.%d" % (p.major, p.minor))
    if not ok: sys.exit(4)
    need = int(os.environ.get("GLP1R_GUARD_MIN_MIB", "0") or 0)
    if need and mib < need:
        print("GUARD_FAIL too_small need_mib=%d" % need); sys.exit(3)
except Exception as e:
    print("GUARD_FAIL kernel", type(e).__name__, str(e)[:200]); sys.exit(6)
'
  local i t pids=()
  if [ "${#toks[@]}" -gt 0 ]; then
    for i in "${!toks[@]}"; do
      t="${toks[$i]}"
      ( CUDA_VISIBLE_DEVICES="$t" GLP1R_GUARD_MIN_MIB="$min_mib" timeout "$tmo" "$py" -c "$code" >"$tmpd/$i.out" 2>&1; echo $? >"$tmpd/$i.rc" ) &
      pids+=("$!")
    done
    wait "${pids[@]}" 2>/dev/null
  fi

  # ---- 3./4. collect
  local -a good=() bad=() names=()
  local rc line reason
  for i in "${!toks[@]}"; do
    t="${toks[$i]}"
    rc="$(cat "$tmpd/$i.rc" 2>/dev/null || echo 99)"
    line="$(tr '\n' ' ' <"$tmpd/$i.out" 2>/dev/null | head -c 400)"
    [ "${GLP1R_GUARD_VERBOSE:-0}" = "1" ] && echo "glp1r_gpu_guard: token=$t rc=$rc $line" >&2
    if [ "$rc" = "0" ]; then
      good+=("$t")
      names+=("$(printf '%s' "$line" | sed -n 's/.*name=\(.*\) total_mib=.*/\1/p')")
    else
      bad+=("$t")
      reason="rc=$rc ${line:0:200}"
      utc="$(date -u +%FT%TZ)"
      printf '%s\t%s\t%s\t%s\n' "$job" "$host" "$t" "$utc" >>"$events" 2>/dev/null
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$job" "$host" "$t" "$utc" "${smi_bad_pci:-}" "$(printf '%s' "$reason" | tr '\t\n' '  ')" >>"$detail" 2>/dev/null
      echo "glp1r_gpu_guard: BAD GPU token=$t host=$host job=$job ${smi_bad_pci:+pci=$smi_bad_pci }($reason)" >&2
    fi
  done
  rm -rf "$tmpd" 2>/dev/null

  local join_good join_bad
  join_good="$(IFS=','; echo "${good[*]:-}")"
  join_bad="$(IFS=','; echo "${bad[*]:-}")"
  export GLP1R_GPU_GUARD_HEALTHY="$join_good" GLP1R_GPU_GUARD_BAD="$join_bad" GLP1R_GPU_GUARD_N_HEALTHY="${#good[@]}"
  export GLP1R_GPU_GUARD_NAMES="$(IFS='|'; echo "${names[*]:-}")"

  if [ "${#toks[@]}" -eq 0 ]; then
    utc="$(date -u +%FT%TZ)"
    printf '%s\t%s\t%s\t%s\n' "$job" "$host" "none" "$utc" >>"$events" 2>/dev/null
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$job" "$host" "none" "$utc" "" "no allocated GPU visible ($(printf '%s' "$smi_out" | head -c 160 | tr '\t\n' '  '))" >>"$detail" 2>/dev/null
    echo "glp1r_gpu_guard: no GPU visible to this job on $host (CUDA_VISIBLE_DEVICES='${raw}')" >&2
    return 75
  fi
  if [ "${#good[@]}" -eq 0 ]; then
    echo "glp1r_gpu_guard: NO healthy GPU among [${toks[*]}] on $host (job $job); logged to $events; returning 75" >&2
    return 75
  fi
  export CUDA_VISIBLE_DEVICES="$join_good"
  echo "glp1r_gpu_guard: healthy=[$join_good] bad=[${join_bad}] host=$host job=$job names=[${GLP1R_GPU_GUARD_NAMES}] -> CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
  return 0
}

# standalone invocation
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  glp1r_gpu_guard "$@"
  exit $?
fi

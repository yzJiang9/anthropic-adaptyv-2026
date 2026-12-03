#!/bin/bash
# GPU/node health check (about 1-2 min). Usage:
#   sbatch -J glp1r_health_a100   --gres=gpu:a100:1   slurm/health_check.sbatch
#   sbatch -J glp1r_health_3090   --gres=gpu:rtx3090:1 slurm/health_check.sbatch
# Records: GPU identity/driver, torch CUDA visibility and a real matmul on the device, offline status of the node,
# and the versions of the backends that production jobs will use. Does not write into the read-only toolchain.
#SBATCH -A gerstein
#SBATCH -p pi_gerstein_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:10:00
#SBATCH -o /gpfs/gibbs/pi/gerstein/yj329/GLP1R/logs/%x_%j.out
#SBATCH -e /gpfs/gibbs/pi/gerstein/yj329/GLP1R/logs/%x_%j.err
set -uo pipefail
source /gpfs/gibbs/pi/gerstein/yj329/GLP1R/envs/gpu_env.sh
echo "HEALTH_START host=$(hostname -s) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ) cuda_visible=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version,pci.bus_id --format=csv
nvidia-smi -L
nproc; free -g | head -2
echo "--- internet (expected to FAIL on compute nodes)"
if curl -s -o /dev/null -m 8 https://pypi.org/simple/pip/; then echo "INTERNET=reachable"; else echo "INTERNET=unreachable"; fi
echo "--- torch in BoltzGen venv"
"$BOLTZGEN_PY" - <<'PY'
import time, torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available(), "torch.version.cuda", torch.version.cuda)
if torch.cuda.is_available():
    d = torch.device("cuda:0")
    print("device", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0),
          "total_mem_GiB", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
    a = torch.randn(4096, 4096, device=d); b = torch.randn(4096, 4096, device=d)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(20): c = a @ b
    torch.cuda.synchronize(); print("matmul_ok", float(c.abs().mean()) > 0, "sec_for_20", round(time.time() - t, 3))
else:
    raise SystemExit("NO_CUDA")
PY
rc1=$?
echo "--- torch in Boltz-2 venv"
"$BOLTZ2_PY" - <<'PY'
import torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available(), "torch.version.cuda", torch.version.cuda)
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
rc2=$?
echo "--- versions"
"$BOLTZGEN_BIN" --version 2>&1 | tail -2
"$BOLTZ2_PY" -m pip show boltz 2>/dev/null | head -2
echo "--- weights present"
ls -la "$BOLTZGEN_MODELS" 2>&1 | head -8
ls -la "$BOLTZ2_CACHE" 2>&1 | head -8
echo "HEALTH_END rc_boltzgen_torch=$rc1 rc_boltz2_torch=$rc2 utc=$(date -u +%FT%TZ)"
exit $(( rc1 + rc2 ))

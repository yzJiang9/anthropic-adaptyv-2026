#!/bin/bash
# time-boxed ESMFold (HF transformers) install into a project venv
export TMPDIR=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/tmp XDG_CACHE_HOME=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/xdg_cache PIP_CACHE_DIR=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/pip_cache PIP_USER=0 PYTHONNOUSERSITE=1 HF_HOME=/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/hf_cache
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR/tools
python3 -m venv esm_venv
. esm_venv/bin/activate
pip install --no-user -q --upgrade pip
pip install --no-user -q torch --index-url https://download.pytorch.org/whl/cu128
pip install --no-user -q transformers accelerate scipy numpy biopython
python - <<'P'
import torch, transformers
print(torch.__version__, transformers.__version__)
from huggingface_hub import snapshot_download
p = snapshot_download('facebook/esmfold_v1')
print(p)
P
echo ESMSETUPDONE

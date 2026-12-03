#!/bin/bash
# isolated venv for Proton-PottsMPNN (python 3.12, torch cu128 first so pip does not pull a cu130 build); all caches under tools/cache_potts (home file quota!)
set -uo pipefail
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR; cd $E/tools
export PIP_CACHE_DIR=$E/tools/cache_potts/pip TMPDIR=$E/tools/cache_potts/tmp XDG_CACHE_HOME=$E/tools/cache_potts/xdg PYTHONNOUSERSITE=1
PY=/vast/palmer/apps/avx2/software/Python/3.12.3-GCCcore-13.3.0/bin/python3.12
$PY -m venv pottsmpnn_venv && source pottsmpnn_venv/bin/activate
pip install -q --upgrade pip
pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple 2>&1 | tail -n 2
pip install -e ./ProtonPottsMPNN/foundry -r ./ProtonPottsMPNN/requirements-extra.txt 2>&1 | tail -n 8
python -P -c "import mpnn, inspect; print('mpnn ok', inspect.getfile(mpnn)); import torch; print('torch', torch.__version__, torch.version.cuda)"
echo INSTALL_DONE

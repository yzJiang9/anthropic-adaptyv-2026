# Source this to get the TNF-alpha project analysis environment (CPU). No caches go to ~.
export TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
export TNF_CACHE=$TNF/environment/cache
export PIP_CACHE_DIR=$TNF_CACHE/pip
export XDG_CACHE_HOME=$TNF_CACHE/xdg
export HF_HOME=$TNF_CACHE/hf
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TMPDIR=$TNF_CACHE/tmp
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$HF_HOME" "$TMPDIR"
# project analysis python (gemmi, biotite, biopython, pandas, scipy, propka ...)
export TNF_PY=$TNF/environment/venv_analysis/bin/python

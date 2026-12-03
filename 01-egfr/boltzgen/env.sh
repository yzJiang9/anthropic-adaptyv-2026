# source this to get a clean boltzgen environment (no caches in ~)
export EGFR=/gpfs/gibbs/pi/gerstein/yj329/EGFR
export CB=$EGFR/tools/cache_boltzgen
export PIP_CACHE_DIR=$CB/pip
export UV_CACHE_DIR=$CB/uv
export HF_HOME=$CB/hf
export HUGGINGFACE_HUB_CACHE=$CB/hf/hub
export TORCH_HOME=$CB/torch
export XDG_CACHE_HOME=$CB/xdg
export PYTHONNOUSERSITE=1
export TMPDIR=${TMPDIR:-$CB/tmp}
mkdir -p $TMPDIR

# gpu_env.sh -- environment for GLP1R GPU jobs (and CPU checks) that REUSE the earlier validated toolchain READ-ONLY.
# Usage:  source /gpfs/gibbs/pi/gerstein/yj329/GLP1R/envs/gpu_env.sh      (safe under 'set -u')
#
# Rules enforced here
#   * nothing is written into /gpfs/gibbs/pi/gerstein/yj329/EGFR (venvs/weights are read-only references);
#   * every cache / temp file goes under $GLP1R/envs/cache (nothing in ~);
#   * compute nodes have no internet (verified by the earlier audit): HF_HUB_OFFLINE=1, weights are on disk;
#   * PYTHONDONTWRITEBYTECODE=1 so importing read-only venvs does not drop .pyc files into them.
# It only defines variables and functions; it activates no tool environment by itself. Pick ONE tool env per shell:
#   use_boltzgen_env | use_boltz2_env | use_bc2_env | use_esm_env | use_analysis_env | use_bindcraft_module
export GLP1R=/gpfs/gibbs/pi/gerstein/yj329/GLP1R
export EGFR_RO=/gpfs/gibbs/pi/gerstein/yj329/EGFR          # READ-ONLY toolchain reference project
export GLP1R_CACHE=$GLP1R/envs/cache

# --- keep every cache out of ~ and out of EGFR ------------------------------------------------------------------
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$GLP1R_CACHE/xdg
export HF_HOME=$GLP1R_CACHE/hf
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TORCH_HOME=$GLP1R_CACHE/torch
export TRITON_CACHE_DIR=$GLP1R_CACHE/triton
export TORCHINDUCTOR_CACHE_DIR=$GLP1R_CACHE/inductor
export NUMBA_CACHE_DIR=$GLP1R_CACHE/numba
export MPLCONFIGDIR=$GLP1R_CACHE/mpl
export PIP_CACHE_DIR=$GLP1R_CACHE/pip
export UV_CACHE_DIR=$GLP1R_CACHE/uv
export JAX_COMPILATION_CACHE_DIR=$GLP1R_CACHE/jax
export TMPDIR=${GLP1R_TMPDIR:-$GLP1R_CACHE/tmp}
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$NUMBA_CACHE_DIR" \
         "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$TMPDIR" 2>/dev/null

# --- offline: compute nodes have no internet ----------------------------------------------------------------------
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN 2>/dev/null || true    # never let a token leak into logs via '--help' defaults

# --- Slurm facts (verified 2026-10-12: sinfo/scontrol/sacctmgr; see reports/environment_audit.md) -------------------
export GLP1R_SBATCH_ACCOUNT=gerstein
export GLP1R_SBATCH_PARTITION=pi_gerstein_gpu    # lab partition: r813u29n03 (4x A100-80G), r109u24n01 (4x RTX3090), r109u32n01 (8x RTX3090); no per-user GPU cap

# --- BoltzGen 0.3.2 (EGFR venv + weights, read-only) ----------------------------------------------------------------
export BOLTZGEN_VENV=$EGFR_RO/tools/boltzgen_venv
export BOLTZGEN_MODELS=$EGFR_RO/tools/cache_boltzgen/models   # pass as:  boltzgen run ... --cache "$BOLTZGEN_MODELS"
export BOLTZGEN_BIN=$BOLTZGEN_VENV/bin/boltzgen
export BOLTZGEN_PY=$BOLTZGEN_VENV/bin/python

# --- Boltz-2 2.2.1 (EGFR venv + weights) ------------------------------------------------------------------------------
export BOLTZ2_VENV=$EGFR_RO/tools/boltz_venv
export BOLTZ2_BIN=$BOLTZ2_VENV/bin/boltz
export BOLTZ2_PY=$BOLTZ2_VENV/bin/python
export BOLTZ2_CACHE=$EGFR_RO/tools/boltz_cache                # boltz2_conf.ckpt, boltz2_aff.ckpt, mols ; default would be ~/.boltz
export BOLTZ_CACHE=$BOLTZ2_CACHE

# --- AlphaFold2 parameters (cluster shared copy; independent predictor family for finalists) --------------------------
export AF2_DATA_DIR=/gpfs/gibbs/data/alphafold-2.3
export BINDCRAFT_AF2_PARAMS=$AF2_DATA_DIR/params

# --- BindCraft v1 module (ColabDesign + ProteinMPNN; PyRosetta dependency = non-commercial licence -> do NOT use for submission design)
export BINDCRAFT_MODULE=BindCraft/1.5.3-foss-2024a-CUDA-12.8.0

# --- BindCraft2 v1.0.1 (EGFR clone, editable install, source-available licence, no PyRosetta) -------------------------
export BC2_HOME=$EGFR_RO/tools/BindCraft2
export BC2_VENV=$BC2_HOME/.venv
export BC2_BIN=$BC2_VENV/bin/bindcraft

# --- ESMFold v1 (monomer sanity checks) -----------------------------------------------------------------------------
export ESM_VENV=$EGFR_RO/tools/esm_venv
export ESM_HF_HOME=$EGFR_RO/tools/hf_cache

# --- novelty / dedup tools and databases (EGFR/db/novelty/PROVENANCE.txt) ------------------------------------------------
export MMSEQS=$EGFR_RO/tools/mmseqs_static/bin/mmseqs
export FOLDSEEK=$EGFR_RO/tools/foldseek_dist/bin/foldseek
export USALIGN=$EGFR_RO/tools/USalign
export NOVELTY_DB=$EGFR_RO/db/novelty                         # mmdb/ (MMseqs2), fs_pdb/, fs_afsp/ (Foldseek), fasta/
export DIAMOND_MODULE=DIAMOND/2.1.24-GCC-13.3.0               # + $EGFR_RO/db/uniref90.dmnd and pdbseqres.dmnd

# --- project analysis python (CPU; gemmi, biotite, biopython, pandas, scipy, pytest ...) ------------------------------------
export GLP1R_PY=$GLP1R/envs/analysis/bin/python

# --- helpers: activate exactly one tool environment per shell ----------------------------------------------------------------
use_boltzgen_env()   { export PATH="$BOLTZGEN_VENV/bin:$PATH"; }
use_boltz2_env()     { export PATH="$BOLTZ2_VENV/bin:$PATH"; }
use_bc2_env()        { export PATH="$BC2_VENV/bin:$PATH"; }
use_esm_env()        { export PATH="$ESM_VENV/bin:$PATH"; export HF_HOME="$ESM_HF_HOME"; export HUGGINGFACE_HUB_CACHE="$ESM_HF_HOME/hub"; }
use_analysis_env()   { export PATH="$GLP1R/envs/analysis/bin:$PATH"; }
use_bindcraft_module() { module load "$BINDCRAFT_MODULE"; }
# print what this file resolves to and whether each path exists (no GPU needed)
glp1r_env_check() {
  local v ok
  for v in BOLTZGEN_BIN BOLTZGEN_MODELS BOLTZ2_BIN BOLTZ2_CACHE AF2_DATA_DIR BINDCRAFT_AF2_PARAMS BC2_BIN ESM_HF_HOME \
           MMSEQS FOLDSEEK USALIGN NOVELTY_DB GLP1R_PY; do
    if [ -e "${!v}" ]; then ok=ok; else ok=MISSING; fi
    printf '%-22s %-8s %s\n' "$v" "$ok" "${!v}"
  done
}

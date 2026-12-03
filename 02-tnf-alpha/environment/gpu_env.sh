# gpu_env.sh -- environment for GPU (and CPU-check) runs in the TNF-alpha project that REUSE the EGFR toolchain READ-ONLY.
# Usage:  source /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/environment/gpu_env.sh      (safe under 'set -u')
#
# Rules this file enforces
#   * nothing is ever written into /gpfs/gibbs/pi/gerstein/yj329/EGFR (venvs and weights are read-only references);
#   * every cache / temp file goes under $TNF/environment/cache (nothing in ~);
#   * compute nodes have no internet: HF_HUB_OFFLINE=1, all weights are on disk (verified: environment/tool_versions.tsv);
#   * PYTHONDONTWRITEBYTECODE=1 so importing the EGFR venvs does not drop .pyc files into them.
# It only defines variables and functions; it activates no environment by itself. Pick one tool env per shell:
#   use_boltzgen_env | use_boltz2_env | use_bc2_env | use_esm_env | use_potts_env | use_bindcraft_module
# Written 2026-10-06 by agent "tools". Evidence for every path: environment/audit/ and environment/tool_versions.tsv.
export TNF=/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha
export EGFR_RO=/gpfs/gibbs/pi/gerstein/yj329/EGFR          # READ-ONLY reference project
export TNF_CACHE=$TNF/environment/cache

# --- keep every cache out of ~ and out of EGFR -----------------------------------------------------------------------
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$TNF_CACHE/xdg                 # also redirects BindCraft2's compiled-graph cache (~/.cache/bindcraft)
export HF_HOME=$TNF_CACHE/hf
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TORCH_HOME=$TNF_CACHE/torch
export TRITON_CACHE_DIR=$TNF_CACHE/triton
export TORCHINDUCTOR_CACHE_DIR=$TNF_CACHE/inductor
export NUMBA_CACHE_DIR=$TNF_CACHE/numba
export MPLCONFIGDIR=$TNF_CACHE/mpl
export PIP_CACHE_DIR=$TNF_CACHE/pip
export UV_CACHE_DIR=$TNF_CACHE/uv
export JAX_COMPILATION_CACHE_DIR=$TNF_CACHE/jax
export TMPDIR=${TNF_TMPDIR:-$TNF_CACHE/tmp}
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$NUMBA_CACHE_DIR" \
         "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$TMPDIR" 2>/dev/null

# --- offline: compute nodes have no internet ---------------------------------------------------------------------------
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN 2>/dev/null || true    # never let a token leak into logs via '--help' defaults

# --- Slurm facts (environment/audit/20_*.txt .. 22_*.txt) ----------------------------------------------------------------
export TNF_SBATCH_ACCOUNT=gerstein
export TNF_SBATCH_PARTITION=pi_gerstein_gpu               # nodes: r813u29n03 (4x A100 80G), r109u24n01 (4x RTX3090 24G), r109u32n01 (8x RTX3090 24G)

# --- BoltzGen 0.3.2 (EGFR venv + EGFR weights, read-only) ----------------------------------------------------------------
export BOLTZGEN_VENV=$EGFR_RO/tools/boltzgen_venv
export BOLTZGEN_MODELS=$EGFR_RO/tools/cache_boltzgen/models   # pass as:  boltzgen run ... --cache "$BOLTZGEN_MODELS"
export BOLTZGEN_BIN=$BOLTZGEN_VENV/bin/boltzgen
export BOLTZGEN_PY=$BOLTZGEN_VENV/bin/python

# --- Boltz-2 2.2.1 (EGFR venv + EGFR weights) -----------------------------------------------------------------------------
export BOLTZ2_VENV=$EGFR_RO/tools/boltz_venv
export BOLTZ2_BIN=$BOLTZ2_VENV/bin/boltz
export BOLTZ2_CACHE=$EGFR_RO/tools/boltz_cache                # boltz2_conf.ckpt, boltz2_aff.ckpt, mols/ ; default would be ~/.boltz
export BOLTZ_CACHE=$BOLTZ2_CACHE
# flags that ran 66/66 predictions of 680-778 tokens on an RTX 3090 in EGFR (round2/run_boltz_w.sh); inputs use 'msa: empty'
export BOLTZ2_FLAGS="--cache $BOLTZ2_CACHE --model boltz2 --accelerator gpu --devices 1 --diffusion_samples 1 --recycling_steps 3 --output_format pdb --no_kernels --seed 1 --num_workers 1"

# --- AlphaFold2 parameters (cluster shared copy; sha256 of the 7 files BindCraft2 needs match BindCraft2's own records) -------
export AF2_DATA_DIR=/gpfs/gibbs/data/alphafold-2.3            # BindCraft v1 'af_params_dir' (contains params/)
export BINDCRAFT_AF2_PARAMS=$AF2_DATA_DIR/params              # BindCraft2: directory holding params_<model>.npz

# --- BindCraft v1 (cluster module; ColabDesign 1.1.3 + ProteinMPNN incl. soluble weights; needs PyRosetta = non-commercial licence)
export BINDCRAFT_MODULE=BindCraft/1.5.3-foss-2024a-CUDA-12.8.0

# --- BindCraft2 v1.0.1 (EGFR clone, editable install; custom source-available licence, no PyRosetta) ----------------------
export BC2_HOME=$EGFR_RO/tools/BindCraft2
export BC2_VENV=$BC2_HOME/.venv
export BC2_BIN=$BC2_VENV/bin/bindcraft

# --- ESMFold v1 (monomer sanity check; HF weights in EGFR/tools/hf_cache) ----------------------------------------------------
export ESM_VENV=$EGFR_RO/tools/esm_venv
export ESM_HF_HOME=$EGFR_RO/tools/hf_cache

# --- Proton-PottsMPNN (pH-aware inverse folding; design checkpoint v6; RF3 weights NOT present) ------------------------------
export POTTS_HOME=$EGFR_RO/tools/ProtonPottsMPNN
export POTTS_VENV=$EGFR_RO/tools/pottsmpnn_venv
export POTTS_CKPT=$POTTS_HOME/checkpoints/potts_v6_afdb_edge_his0.3_acid0.06/epoch-0125.ckpt
# HBPLUS (academic-use licence in the source header; the binary writes 'hbdebug.dat' into the CURRENT directory:
# always run it from a scratch directory under $TNF, never from EGFR)
export HBPLUS_PATH=$EGFR_RO/tools/hbplus_real

# --- novelty / dedup tools and databases (EGFR/db/novelty/PROVENANCE.txt) ----------------------------------------------------
export MMSEQS=$EGFR_RO/tools/mmseqs_static/bin/mmseqs
export FOLDSEEK=$EGFR_RO/tools/foldseek_dist/bin/foldseek
export USALIGN=$EGFR_RO/tools/USalign
export NOVELTY_DB=$EGFR_RO/db/novelty                         # mmdb/ (MMseqs2), fs_pdb/, fs_afsp/ (Foldseek), fasta/
export DIAMOND_MODULE=DIAMOND/2.1.24-GCC-13.3.0               # + $EGFR_RO/db/uniref90.dmnd and pdbseqres.dmnd

# --- project analysis python (CPU; propka 3.5.1, gemmi, biotite, pandas, ...) -------------------------------------------------
export TNF_PY=$TNF/environment/venv_analysis/bin/python

# --- helpers: activate exactly one tool environment per shell ----------------------------------------------------------------
use_boltzgen_env()   { export PATH="$BOLTZGEN_VENV/bin:$PATH"; }
use_boltz2_env()     { export PATH="$BOLTZ2_VENV/bin:$PATH"; }
use_bc2_env()        { export PATH="$BC2_VENV/bin:$PATH"; }
use_esm_env()        { export PATH="$ESM_VENV/bin:$PATH"; export HF_HOME="$ESM_HF_HOME"; export HUGGINGFACE_HUB_CACHE="$ESM_HF_HOME/hub"; }
use_potts_env()      { export PATH="$POTTS_VENV/bin:$PATH"; }
use_bindcraft_module() { module load "$BINDCRAFT_MODULE"; }
# print what this file resolves to and whether each path exists (no GPU needed)
tnf_env_check() {
  local v ok
  for v in BOLTZGEN_BIN BOLTZGEN_MODELS BOLTZ2_BIN BOLTZ2_CACHE AF2_DATA_DIR BINDCRAFT_AF2_PARAMS BC2_BIN ESM_HF_HOME \
           POTTS_CKPT HBPLUS_PATH MMSEQS FOLDSEEK USALIGN NOVELTY_DB TNF_PY; do
    if [ -e "${!v}" ]; then ok=ok; else ok=MISSING; fi
    printf '%-22s %-8s %s\n' "$v" "$ok" "${!v}"
  done
}

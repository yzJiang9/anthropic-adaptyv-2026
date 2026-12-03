#!/bin/bash
# usage: sbatch <slurm flags> run_bindcraft.sh <settings.json> [advanced.json]
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
SET=$1; ADV=${2:-$E/bindcraft/settings/advanced_round1.json}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u $EBROOTBINDCRAFT/bindcraft.py --settings "$SET" \
  --filters $EBROOTBINDCRAFT/settings_filters/default_filters.json --advanced "$ADV"

#!/bin/bash
# usage: BZD=round2/boltz/<wave> sbatch <flags> run_boltz_w.sh      (array k: $BZD/in_k -> $BZD/out_k)
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR; cd $E; T=${SLURM_ARRAY_TASK_ID}
$E/tools/boltz_venv/bin/boltz predict $BZD/in_$T --cache $E/tools/boltz_cache --out_dir $BZD/out_$T --model boltz2 --accelerator gpu --devices 1 --diffusion_samples 1 --recycling_steps 3 --output_format pdb --no_kernels --seed 1 --num_workers 1

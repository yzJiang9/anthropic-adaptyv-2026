#!/bin/bash
E=/gpfs/gibbs/pi/gerstein/yj329/EGFR; cd $E
$E/tools/boltz_venv/bin/boltz predict round2/v4/mimic/in_0 --cache $E/tools/boltz_cache --out_dir round2/v4/mimic/out_0 --model boltz2 --accelerator gpu --devices 1 --diffusion_samples 1 --recycling_steps 3 --output_format pdb --no_kernels --seed 1 --num_workers 1

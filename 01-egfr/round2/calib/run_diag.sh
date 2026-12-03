#!/bin/bash
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib
IDS=(4N0U_Fc 1I1A_Fc 4N0F_HSAc2 4K71_HSA 5B71_C5 7WN8_BC31M5c2 5B71_Fv 1BRS_barnase 1ACB_chymotrypsin_eglin 3BPS_EGFA)
python -u diag_perhis.py ${IDS[$SLURM_ARRAY_TASK_ID]}

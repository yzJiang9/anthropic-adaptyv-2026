#!/bin/bash
module load BindCraft/1.5.3-foss-2024a-CUDA-12.8.0
cd /gpfs/gibbs/pi/gerstein/yj329/EGFR
NPROC=8 python scripts/r2_audit.py > round2/audit/AUDIT_SUMMARY.txt 2>&1

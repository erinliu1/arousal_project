#!/bin/bash
#SBATCH --job-name=LR_ordered_TR40_nested
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/LR_ordered_TR40_nested_%j.out
#SBATCH --error=logs/LR_ordered_TR40_nested_%j.err

# Submit from the cluster project root with sbatch LR_ordered_nested_LOPO_TR40.sbatch.
set -euo pipefail

PROJECT_DIR=/orcd/data/ldlewis/001/om/erinliu/Arousal_Project
source /orcd/data/ldlewis/001/om/erinliu/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_env
cd "$PROJECT_DIR"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg

exec python -u LR.py \
    --model LR_ordered \
    --length 40 \
    --rois all_rois \
    --mode nested \
    --c-grid 0.0001 0.0003 0.001 0.003 0.01

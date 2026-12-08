#!/bin/bash
#SBATCH --job-name=segment_LR
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --array=0-11
#SBATCH --mail-user=erinliu@mit.edu
#SBATCH --mail-type=FAIL,TIME_LIMIT
#SBATCH --output=logs/segment_LR_%A_%a.out
#SBATCH --error=logs/segment_LR_%A_%a.err

# Nested C selection: sbatch segment_lengths_sweep_LR.sh
# Fixed-C sweep: sbatch segment_lengths_sweep_LR.sh --mode fixed
# Custom grid: sbatch segment_lengths_sweep_LR.sh --c-grid 0.001 0.01 0.1
# Each job covers one of 2 baselines x 6 lengths, with all requested Cs.
set -euo pipefail
PROJECT_DIR=/orcd/data/ldlewis/001/om/erinliu/Arousal_Project
source /orcd/data/ldlewis/001/om/erinliu/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_env
cd "$PROJECT_DIR"
python -u segment_lengths_sweep_LR.py --task-id "${SLURM_ARRAY_TASK_ID:?Submit with sbatch}" "$@"

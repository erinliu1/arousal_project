#!/bin/bash
#SBATCH --job-name=segment_nested
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --array=0-199
#SBATCH --mail-user=erinliu@mit.edu
#SBATCH --mail-type=FAIL,TIME_LIMIT
#SBATCH --output=logs/segment_sweep_%A_%a.out
#SBATCH --error=logs/segment_sweep_%A_%a.err

# Submit: sbatch segment_lengths_sweep_GRU.sh
# Default: run the assigned missing checkpoints from gru_inner_jobs.csv.
# After inner jobs finish, run segment_lengths_sweep_nested.py --audit.
# Submit outer fits: sbatch --array=0-179 segment_lengths_sweep_GRU.sh --stage outer
set -euo pipefail
PROJECT_DIR=/orcd/data/ldlewis/001/om/erinliu/Arousal_Project
source /orcd/data/ldlewis/001/om/erinliu/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_env
cd "$PROJECT_DIR"
if [[ ${1:-} == --stage && ${2:-} == outer ]]; then
    python -u segment_lengths_sweep_nested.py --task-id "${SLURM_ARRAY_TASK_ID:?Submit with sbatch}" "$@"
else
    python -u segment_lengths_sweep_nested.py --inner-job-id "${SLURM_ARRAY_TASK_ID:?Submit with sbatch}" "$@"
fi

#!/bin/bash
#SBATCH --job-name=GRU_sweep_remaining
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
# Default: complete all missing inner scores across GRU variants and segment lengths.
# After inner jobs finish, run segment_lengths_sweep_nested.py --audit.
# After rankings are ready, submit the outer fits for lengths other than the completed 40 TR:
# sbatch --array=0-29,40-89,100-149,160-179 segment_lengths_sweep_GRU.sh --stage outer
set -euo pipefail
PROJECT_DIR=/orcd/data/ldlewis/001/om/erinliu/Arousal_Project
source /orcd/data/ldlewis/001/om/erinliu/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_env
cd "$PROJECT_DIR"
if [[ ${1:-} == --stage && ${2:-} == outer ]]; then
    python -u segment_lengths_sweep_nested.py --task-id "${SLURM_ARRAY_TASK_ID:?Submit with sbatch}" "$@"
else
    manifest=plots/segment_lengths/BP=nearest/nested/gru_inner_jobs.csv
    python -u segment_lengths_sweep_nested.py --inner-job-id "${SLURM_ARRAY_TASK_ID:?Submit with sbatch}" \
        --inner-manifest "$manifest" "$@"
fi

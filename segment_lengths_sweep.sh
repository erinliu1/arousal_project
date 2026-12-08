#!/bin/bash
#SBATCH --job-name=segment_sweep
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --array=0-191
#SBATCH --mail-user=erinliu@mit.edu
#SBATCH --mail-type=FAIL,TIME_LIMIT
#SBATCH --output=logs/segment_sweep_%A_%a.out
#SBATCH --error=logs/segment_sweep_%A_%a.err

# Submit sbatch sbatch_segment_sweep.sh
# after, run segment_lengths_sweep_summarize.py
set -euo pipefail
PROJECT_DIR=/orcd/data/ldlewis/001/om/erinliu/Arousal_Project
source /orcd/data/ldlewis/001/om/erinliu/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_env
cd "$PROJECT_DIR"
python -u segment_lengths_sweep.py --task-id "${SLURM_ARRAY_TASK_ID:?Submit with sbatch}"
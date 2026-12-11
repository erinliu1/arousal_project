#!/bin/bash
#SBATCH --job-name=LR_roi_pruning_TR40
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/LR_roi_pruning_%j.out
#SBATCH --error=logs/LR_roi_pruning_%j.err

# Submit both the array and the dependent aggregation job:
#   bash LR_nested_roi_pruning_TR40.sh
# Run the same workflow without Slurm:
#   bash LR_nested_roi_pruning_TR40.sh --local 8
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
project_dir=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$script_dir}}
cd "$project_dir"
script="$project_dir/LR_nested_roi_pruning_TR40.sh"

if [[ -z ${SLURM_JOB_ID:-} && $# -eq 0 ]]; then
    mkdir -p logs
    array_job=$(sbatch --parsable --array=0-41%12 "$script")
    aggregate_job=$(sbatch --parsable --dependency="afterok:${array_job%%;*}" "$script" --aggregate)
    printf 'ROI array job %s\nAggregation job %s\n' "$array_job" "$aggregate_job"
    exit 0
fi

if [[ -n ${LR_PYTHON:-} ]]; then
    python_command=$LR_PYTHON
elif [[ -x .venv/bin/python ]]; then
    python_command=.venv/bin/python
elif [[ -f /orcd/data/ldlewis/001/om/erinliu/miniconda3/etc/profile.d/conda.sh ]]; then
    source /orcd/data/ldlewis/001/om/erinliu/miniconda3/etc/profile.d/conda.sh
    conda activate pytorch_env
    python_command=python
else
    python_command=python3
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ ${1:-} == --local ]]; then
    workers=${2:-8}
    log_dir=$(mktemp -d "${TMPDIR:-/tmp}/lr-roi-pruning.XXXXXX")
    printf 'Local ROI logs: %s\n' "$log_dir"
    seq 0 41 | xargs -P "$workers" -n 1 bash -c '
        "$1" -u LR_nested_roi_pruning.py --task-id "$3" > "$2/$3.log" 2>&1
    ' _ "$python_command" "$log_dir"
    "$python_command" -u LR_nested_roi_pruning.py --aggregate
elif [[ ${1:-} == --aggregate ]]; then
    "$python_command" -u LR_nested_roi_pruning.py --aggregate
else
    "$python_command" -u LR_nested_roi_pruning.py --task-id "${SLURM_ARRAY_TASK_ID:?Submit with the launcher}"
fi

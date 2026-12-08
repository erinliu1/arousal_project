#!/usr/bin/env python3
"""Refit all seven nested-LOPO LR mean+SD ROI groups and export verified betas.

Run where the original nearest-snapped segment arrays/BOLD data are available:
    python -u refit_LR_mean_sd_all_roi_betas.py

Each group uses its saved outer-fold C values and checks predictions against the
saved evaluation before writing coefficients.csv and coefficient_summary.csv.
"""
from pathlib import Path
import os
import subprocess
import sys

ROI_GROUPS = (
    ("all_rois",),
    ("aan_rois",),
    ("cortical_rois",),
    ("thalamic_rois",),
    ("aan_rois", "cortical_rois"),
    ("aan_rois", "thalamic_rois"),
    ("thalamic_rois", "cortical_rois"),
)


def main():
    project = Path(__file__).resolve().parent
    environment = os.environ.copy()
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[variable] = "1"
    environment["CUDA_VISIBLE_DEVICES"] = ""
    for index, group in enumerate(ROI_GROUPS, 1):
        print(f"\nRefitting ROI group {index}/{len(ROI_GROUPS)}: {'+'.join(group)}", flush=True)
        subprocess.run(
            [sys.executable, "-u", str(project / "LR_mean_std.py"), "--features", "mean_sd",
             "--rois", *group, "--save-betas"],
            cwd=project, env=environment, check=True,
        )
    print("\nCompleted coefficient exports for all seven ROI combinations.", flush=True)


if __name__ == "__main__":
    main()

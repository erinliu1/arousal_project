"""Train one fixed-configuration nearest-TR segment sweep task."""

import argparse
from pathlib import Path

from bootstrap import NESTED_GRU_SEEDS

LENGTHS = tuple(range(10, 61, 10))
ROOT = Path("plots/segment_lengths/BP=nearest")
# Modes of the joint rank-one configurations across the 20 outer participants.
CONFIGS = {
    "GRU": (64, .001),
    "GRU_time_shuffle": (32, .01),
    "GRU_time_shuffle_across_rois": (16, .003),
    "LR_mean_sd": (.01,),
    "LR_motion_only": (.01,),
}
TASKS = [(model, length, seed) for model, config in CONFIGS.items() for length in LENGTHS
         for seed in (NESTED_GRU_SEEDS if len(config) == 2 else (None,))]


def prediction_folder(model, length):
    return ROOT / "fixed" / model / f"TR={length}"


def run_task(model, length, seed):
    import numpy as np
    import pandas as pd
    from all_rois import all_rois
    from GRU import ArousalDataset, get_folds, load_segments, run_fold
    from GRU_config import training_args
    from LR import FEATURE_NAMES, extract_features, load_motion_segments as load_motion, run_fold as run_lr
    from LR_coefficients import describe_features, save_coefficients

    config = CONFIGS[model]
    args = training_args(argparse.Namespace(rois=all_rois, roi_label="all_rois"),
                         *(config if seed is not None else (64, .001)), seed)
    args.segment_length = args.segment_stride = length
    args.max_iter, args.fd_threshold = 5000, .25
    X, y, metadata = (load_motion if model == "LR_motion_only" else load_segments)(args)
    y = y.astype(int)
    participants = metadata.participant.to_numpy()
    if seed is None:
        args.c, = config
        if model == "LR_mean_sd":
            X = extract_features(X, all_rois)
    else:
        if model != "GRU":
            shape = X.shape[:2] + (1,) if model == "GRU_time_shuffle" else X.shape
            permutation = np.random.default_rng(seed).random(shape).argsort(axis=1)
            X = np.take_along_axis(X, permutation, axis=1)
        dataset = ArousalDataset(X, y)

    frames, coefficients = [], []
    for train, test in get_folds(participants):
        print(f"{model} | {length} TR | seed={seed} | held out {participants[test[0]]}", flush=True)
        if seed is None:
            result = run_lr(X, y, participants, train, test, args)
            coefficients.append(result["model"].coef_[0].copy())
        else:
            result, _ = run_fold(dataset, train, test, participants, args, evaluation_split="test")
        frames.append(metadata.iloc[test].assign(label_binary=y[test], prediction=result["predictions"],
                                                 probability_nonresponsive=result["probabilities"]))
    folder = prediction_folder(model, length)
    if seed is not None:
        folder /= f"SEED={seed}"
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / "lopo_predictions.tmp"
    pd.concat(frames).sort_index().to_csv(temporary, index=False)
    temporary.replace(folder / "lopo_predictions.csv")
    if seed is None:
        roi_label = "motion" if model == "LR_motion_only" else "all_rois"
        features = describe_features(model, all_rois, length, motion_features=FEATURE_NAMES)
        save_coefficients(folder / "evaluation" / roi_label, model, roi_label, features, coefficients)
    print(f"Saved {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.task_id < len(TASKS):
        parser.error(f"--task-id must be between 0 and {len(TASKS) - 1}")
    task = TASKS[args.task_id]
    if args.dry_run:
        print(task, CONFIGS[task[0]])
    else:
        run_task(*task)


if __name__ == "__main__":
    main()

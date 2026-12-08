"""Sweep LR segment lengths with fixed-C LOPO or nested LOPO C selection.

One task covers one baseline/length. Fixed mode evaluates each C separately;
nested mode selects C within each outer fold using pooled inner LOPO BA.
"""
import argparse
from pathlib import Path

MODELS = ("LR_mean_sd", "LR_motion_only")
LENGTHS = tuple(range(10, 61, 10))
DEFAULT_C_GRID = (.001, .01, .1, 1., 10.)
TASKS = tuple((model, length) for model in MODELS for length in LENGTHS)
ROOT = Path("plots/segment_lengths/BP=nearest")


def run_task(model, length, mode, c_grid):
    import numpy as np
    import pandas as pd
    from all_rois import all_rois
    from GRU import load_segments
    from gru_config import training_args
    from LR_mean_std import extract_features
    from LR_motion_only import load_segments as load_motion, run_fold
    from LR_nested_LOPO import NestedLOPO, atomic_csv

    args = training_args(argparse.Namespace(rois=all_rois, roi_label="all_rois"), 64, .001, None)
    args.segment_length = args.segment_stride = length
    args.max_iter, args.fd_threshold = 5000, .25
    args.c_grid = tuple(c_grid)
    args.features = "mean_sd" if model == "LR_mean_sd" else "fd_summaries"
    root = ROOT / mode / model / f"TR={length}"
    label = "all_rois" if model == "LR_mean_sd" else "motion"

    def loader(config):
        X, y, metadata = (load_segments if model == "LR_mean_sd" else load_motion)(config)
        if model == "LR_mean_sd":
            X = extract_features(X, all_rois)
        return X, y, metadata

    def runner_for(folder, grid):
        runner = NestedLOPO(folder, label, argparse.Namespace(**{**vars(args), "c_grid": grid}), loader, run_fold)
        # The shared engine defaults to the canonical 40-TR experiment.
        runner.data_args.segment_length = runner.data_args.segment_stride = length
        runner.settings.update(segment_length=length, segment_stride=length)
        return runner

    if mode == "nested":
        runner = runner_for(root, c_grid)
        # Inner folds exclude the outer participant; selection never sees outer predictions.
        from LR_nested_LOPO import PARTICIPANTS
        for outer in PARTICIPANTS:
            runner.run_inner(outer)
        output = runner.evaluate()
        atomic_csv(pd.read_csv(output / "predictions.csv"), root / "lopo_predictions.csv")
    else:
        # A separate folder per C preserves existing legacy fixed-C results.
        runner = runner_for(root, c_grid)
        X, y, metadata, participants = runner.data()
        for c in c_grid:
            rows, folds = [], []
            for outer in sorted(np.unique(participants)):
                train, test = np.flatnonzero(participants != outer), np.flatnonzero(participants == outer)
                print(f"{model} | TR={length} | C={c:g} | held out={outer}", flush=True)
                result = runner.result(X, y, participants, train, test, c)
                rows.append(metadata.iloc[test].assign(segment_index=test, C=c,
                    outer_held_out_participant=outer, label_binary=y[test], prediction=result["predictions"],
                    probability_nonresponsive=result["probabilities"]))
                folds.append(dict(outer_held_out_participant=outer, C=c,
                    n_train_segments=len(train), n_test_segments=len(test),
                    train_accuracy=result["train_accuracy"],
                    **runner.metrics(y[test], np.asarray(result["predictions"]))))
            folder = root / f"C={c:g}"
            frame = pd.concat(rows).sort_values("segment_index")
            if frame.segment_index.tolist() != list(range(len(y))):
                raise ValueError("Outer LOPO prediction coverage mismatch")
            atomic_csv(frame, folder / "lopo_predictions.csv")
            atomic_csv(pd.DataFrame(folds), folder / "fold_results.csv")
            atomic_csv(pd.DataFrame([runner.metrics(frame.label_binary.to_numpy(), frame.prediction.to_numpy())]),
                       folder / "summary.csv")
    print(f"Saved {root}", flush=True)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, required=True, choices=range(len(TASKS)))
    parser.add_argument("--mode", choices=("fixed", "nested"), default="nested")
    parser.add_argument("--c-grid", nargs="+", type=float, default=DEFAULT_C_GRID)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    import math
    if len(set(args.c_grid)) != len(args.c_grid) or not all(math.isfinite(c) and c > 0 for c in args.c_grid):
        parser.error("--c-grid requires unique finite positive values")
    model, length = TASKS[args.task_id]
    if args.dry_run:
        print(f"model={model} length={length} mode={args.mode} C={args.c_grid}")
        print(f"Output: {ROOT / args.mode / model / f'TR={length}'}")
    else:
        run_task(model, length, args.mode, args.c_grid)


if __name__ == "__main__":
    main()

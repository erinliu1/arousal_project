"""Train and evaluate one logistic regression baseline at one segment length. Run from the project root.

--model
    'LR_mean_sd' (uses each selected ROI's temporal mean and population SD)
    'LR_mean_sd_corr' (mean, population SD, and unique pairwise Pearson
    correlations at matching TRs)
    'LR_corr' (unique pairwise Pearson correlations at matching TRs, at least two ROIs)
    'LR_motion_only' (uses framewise displacement features; no ROIs)
    'LR_binned_mean_sd' (four consecutive, near-equal bins; mean and population
    SD per ROI per bin; 336 features at 40 TR with all 42 ROIs)
    'LR_ordered' (uses every TR-by-ROI value in time order, with canonical
    ROI order within each TR; 1,680 features at 40 TR with all 42 ROIs)

--rois
    default is 'all_rois'
    can use group names, individual ROI names, or both.
    see GRU.resolve_rois to determine feature order and the folder label
    not relevant for the --model LR_motion_only configuration

--length/tr
    10, 20, 30, 40, 50, or 60 TRs
    segments use nearest-TR BP alignment and a stride equal to their length.

--mode
    'fixed' (use a single fixed C for every held-out participant, e.g. --mode fixed --c 0.01)
    'nested' (runs nested LOPO with default grid C = 0.001, 0.01, 0.1, 1, 10, or specify a custom c-grid, e.g. --mode nested --c-grid 0.01 0.1 1)


Example: Run four-bin mean + SD LR at 40 TR with the default nested C grid:
    python LR.py --model LR_binned_mean_sd --length 40 --rois all_rois --mode nested

Example: Run mean + SD + pairwise correlation LR at 40 TR with fixed C:
    python LR.py --model LR_mean_sd_corr --length 40 --mode fixed --c 0.01

Example: Run ordered LR at 40 TR with all ROIs and the default five C values:
    python LR.py --model LR_ordered --length 40 --rois all_rois --mode nested

Example: Run ordered LR with fixed C on an ROI combination:
    python LR.py --model LR_ordered --length 40 --rois cortical_rois aan_rois --mode fixed --c 0.01

Example: Run nested LOPO on all ROIs with the default grid (C = 0.001, 0.01, 0.1, 1, 10):
    python LR.py --model LR_mean_sd --length 40 --mode nested

Example: Run nested LOPO with a ROI combination and a custom C grid:
    python LR.py --model LR_mean_sd --length 40 --rois cortical_rois aan_rois --c-grid 0.01 0.1 1

Example: Run outer LOPO with a single fixed C:
    python LR.py --model LR_motion_only --length 20 --mode fixed --c 0.01

Example: Preview the selected options and output path without training or writing files:
    python LR.py --model LR_motion_only --length 20 --mode nested --dry-run

Notes:
- Nested mode uses inner pooled balanced accuracy to select C per outer participant, then runs outer evaluation and participant bootstrap summaries.
- Results are stored under plots/segment_lengths/BP=nearest/nested/<model>/TR=<length>, under which there are inner_LOPO, outer_LOPO, and evaluation folders organized by ROI.
- Fixed runs write outer_LOPO and evaluation under
  plots/segment_lengths/BP=nearest/fixed/<model>/TR=<length>/C=<value>.
- Both modes export coefficients.csv and coefficients.png under evaluation/<roi>.
- Rerunning a nested model/length/ROI with another grid overrides that selection's saved results.
"""
import argparse
import math
from functools import lru_cache, partial
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURES_BY_MODEL = {
    "LR_mean_sd": "mean_sd",
    "LR_mean_sd_corr": "mean_sd_corr",
    "LR_corr": "corr",
    "LR_motion_only": "fd_summaries",
    "LR_ordered": "ordered",
    "LR_binned_mean_sd": "binned_mean_sd",
}
MODELS = tuple(FEATURES_BY_MODEL)
LENGTHS = tuple(range(10, 61, 10))
SEGMENT_LENGTH_ROOT = Path("plots/segment_lengths/BP=nearest")
ROOT = SEGMENT_LENGTH_ROOT / "nested"
FIXED_ROOT = SEGMENT_LENGTH_ROOT / "fixed"


RAW_DATA_DIR = Path("raw_data")
FD_THRESHOLD = 0.25
FEATURE_NAMES = ("mean_fd", "max_fd", "median_fd", "sd_fd", "fraction_fd_above_0.25")


def extract_features(X, rois):
    """Concatenate temporal means and population standard deviations by ROI."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[1] < 2 or X.shape[2] != len(rois) or not np.isfinite(X).all():
        raise ValueError("Expected finite arrays shaped (segments, at least two TRs, ROIs).")
    return np.concatenate([X.mean(axis=1), X.std(axis=1)], axis=1)


def extract_correlation_features(X, rois, *, include_summaries=True):
    """Return within-segment Pearson correlations, optionally with mean and SD."""
    if not include_summaries and len(rois) < 2:
        raise ValueError("LR_corr requires at least two ROIs")
    X = np.asarray(X, dtype=np.float64)
    summaries = extract_features(X, rois)
    means, sds = np.split(summaries, 2, axis=1)
    centered = X - means[:, None, :]
    # Encode undefined correlations from constant ROI signals as zero.
    valid = (sds > 0) & (np.ptp(X, axis=1) > 0)
    standardized = np.divide(centered, sds[:, None, :], out=np.zeros_like(centered),
                             where=valid[:, None, :])
    correlation = (standardized.transpose(0, 2, 1) @ standardized) / X.shape[1]
    rows, cols = np.triu_indices(len(rois), k=1)
    pairs = np.clip(correlation[:, rows, cols], -1.0, 1.0)
    return np.concatenate([summaries, pairs], axis=1) if include_summaries else pairs


def extract_binned_features(X, rois):
    """Concatenate per-ROI means and population SDs across four consecutive bins."""
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1] < 8:
        raise ValueError("Four-bin mean + SD requires at least two TRs per bin.")
    return np.concatenate([extract_features(bin_values, rois)
                           for bin_values in np.array_split(X, 4, axis=1)], axis=1)


def extract_ordered_features(X, rois):
    """Flatten each segment in TR-major order, with canonical ROI order within each TR."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[1] < 1 or X.shape[2] != len(rois) or not np.isfinite(X).all():
        raise ValueError("Expected finite arrays shaped (segments, TRs, ROIs).")
    return X.reshape(X.shape[0], X.shape[1] * X.shape[2])


ROI_FEATURE_EXTRACTORS = {
    "LR_mean_sd": extract_features,
    "LR_mean_sd_corr": extract_correlation_features,
    "LR_corr": partial(extract_correlation_features, include_summaries=False),
    "LR_binned_mean_sd": extract_binned_features,
    "LR_ordered": extract_ordered_features,
}


def participant_class_weights(participants, y):
    """Match expected GRU sampling: equal participants, then available classes.

    Use deterministic weights rather than random resampling. Normalize to a
    mean of one so C retains a comparable scale across training subsets.
    """
    weights = np.empty(len(y), dtype=float)
    for participant in np.unique(participants):
        member = participants == participant
        classes = np.unique(y[member])
        for label in classes:
            mask = member & (y == label)
            weights[mask] = 1.0 / (len(classes) * mask.sum())
    return weights / weights.mean()


def fit_model(X, y, participants, c, args):
    if len(np.unique(y)) != 2:
        raise ValueError("A training fold has only one class; cannot fit binary LR.")
    weights = participant_class_weights(participants, y)
    scaler = StandardScaler().fit(X, sample_weight=weights)
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=args.max_iter)
    # Do not silently report results from a fit that failed to converge.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(scaler.transform(X), y, sample_weight=weights)
    return scaler, model


def calculate_fd_features(segment_fd, threshold=FD_THRESHOLD):
    """Return five FD summaries for a segment of any positive length."""
    values = np.asarray(segment_fd, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("FD segments must be nonempty, finite one-dimensional arrays.")
    return np.array([
        values.mean(), values.max(), np.median(values), values.std(ddof=0),
        np.mean(values > threshold),
    ], dtype=np.float64)


def load_motion_segments(args):
    """Use exactly the GRU metadata, with FD assigned to the arriving TR."""
    from GRU import load_segment_metadata

    metadata = load_segment_metadata(args).reset_index(drop=True)
    lengths = metadata["segment_end_TR_exclusive"] - metadata["segment_start_TR"]
    if metadata.empty or not lengths.eq(args.segment_length).all():
        raise ValueError("Segment metadata is empty or does not match --segment-length.")
    labels = metadata["label"].map({"responsive": 0, "non-responsive": 1})
    if labels.isna().any() or labels.nunique() != 2:
        raise ValueError("Expected both responsive and non-responsive labels.")
    X = np.empty((len(metadata), len(FEATURE_NAMES)), dtype=np.float64)
    for (participant, run), segments in metadata.groupby(["participant", "run"], sort=False):
        fd = np.asarray(np.load(RAW_DATA_DIR / str(participant) / str(run) / "fd.npy"),
                        dtype=np.float64)
        if fd.ndim != 1 or not np.isfinite(fd).all():
            raise ValueError(f"Invalid FD array for {participant} {run}.")
        # fd[i] is motion from TR i to i+1, assigned to TR i+1; TR 0 is zero.
        fd_by_tr = np.concatenate(([0.0], fd))
        for index, segment in segments.iterrows():
            start = int(segment["segment_start_TR"])
            end = int(segment["segment_end_TR_exclusive"])
            if start < 0 or end > len(fd_by_tr) or end - start != args.segment_length:
                raise ValueError(f"FD bounds mismatch for {participant} {run}: [{start}, {end}).")
            X[index] = calculate_fd_features(fd_by_tr[start:end], args.fd_threshold)
    return X, labels.to_numpy(dtype=np.int64), metadata


def run_fold(X, y, participants, train_indices, test_indices, args):
    """Fit train-only scaling and participant/class-weighted fixed-C LR."""
    X_train, y_train = X[train_indices], y[train_indices]
    scaler, model = fit_model(X_train, y_train, participants[train_indices], args.c, args)
    probabilities = model.predict_proba(scaler.transform(X[test_indices]))[:, 1]
    return {
        "predictions": (probabilities >= 0.5).astype(int),
        "probabilities": probabilities,
        "train_accuracy": float((model.predict(scaler.transform(X_train)) == y_train).mean()),
        "scaler": scaler, "model": model,
    }


def run_task(model, length, mode, c_grid, rois=None, *, dry_run=False):
    if model == "LR_motion_only":
        if rois is not None:
            raise ValueError("--rois is only supported for ROI-based models")
        roi_names, label = [], "motion"
    elif rois is None:
        from all_rois import all_rois
        roi_names, label = all_rois, "all_rois"
    else:
        from GRU import resolve_rois
        roi_names, label = resolve_rois(rois)

    root = (FIXED_ROOT if mode == "fixed" else ROOT) / model / f"TR={length}"
    if mode == "fixed":
        root = root / f"C={c_grid[0]!r}"
    if dry_run:
        print(f"model={model} length={length} mode={mode} roi={label} C={c_grid}")
        print(f"Output: {root}")
        return root

    import pandas as pd
    from GRU import load_segments
    from LR_coefficients import describe_features
    from LR_nested_LOPO import NestedLOPO, PARTICIPANTS, atomic_csv

    args = argparse.Namespace(model=model, rois=roi_names, roi_label=label, segment_length=length,
                              max_iter=5000, fd_threshold=FD_THRESHOLD, c_grid=c_grid,
                              features=FEATURES_BY_MODEL[model])

    @lru_cache(maxsize=1)
    def load_features():
        if model == "LR_motion_only":
            return load_motion_segments(runner.data_args)
        X, y, metadata = load_segments(runner.data_args)
        extract = ROI_FEATURE_EXTRACTORS[model]
        return extract(X, roi_names), y, metadata

    runner = NestedLOPO(root, label, args, lambda _: load_features(), run_fold)
    if mode == "nested":
        winners = [runner.run_inner(outer, ranked_only=True).iloc[[0]] for outer in PARTICIPANTS]
        selected = pd.concat(winners, ignore_index=True)
        atomic_csv(selected, root / "evaluation" / label / "best_configurations.csv")
    else:
        selected = pd.DataFrame({"outer_held_out_participant": PARTICIPANTS, "C": c_grid[0]})
    coefficient_features = describe_features(model, roi_names, length, motion_features=FEATURE_NAMES)
    runner.evaluate(selected=selected, coefficient_features=coefficient_features)
    runner.summarize()
    return root


def main(argv=None):
    from LR_nested_LOPO import DEFAULT_C_GRID

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--length", "--tr", type=int, required=True, choices=LENGTHS)
    parser.add_argument("--rois", nargs="+", help="ROI groups or names for ROI-based models (default: all_rois)")
    parser.add_argument("--mode", choices=("fixed", "nested"), default="nested")
    parser.add_argument("--c-grid", nargs="+", type=float, help=f"Nested grid (default: {DEFAULT_C_GRID})")
    parser.add_argument("--c", type=float, help="Single C for fixed mode")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "fixed":
        if args.c is not None and args.c_grid is None:
            grid = (args.c,)
        elif args.c is None and args.c_grid is not None and len(args.c_grid) == 1:
            grid = tuple(args.c_grid)
        else:
            parser.error("Fixed mode requires --c or one value in --c-grid")
    else:
        if args.c is not None:
            parser.error("--c requires --mode fixed")
        grid = tuple(args.c_grid or DEFAULT_C_GRID)
    if len(set(grid)) != len(grid) or not all(math.isfinite(c) and c > 0 for c in grid):
        parser.error("C values must be unique, finite, and positive")
    try:
        run_task(args.model, args.length, args.mode, grid, args.rois, dry_run=args.dry_run)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

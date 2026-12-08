"""Nested LOPO motion-only logistic regression on nearest-TR behavioral segments."""

import argparse
from pathlib import Path

import numpy as np

from GRU import load_segment_metadata
from LR import fit_model
from deterministic_nested_lopo import add_arguments, validate_arguments

RAW_DATA_DIR = Path("raw_data")
CLASSIFIER_DIR = Path("plots/motion_classifier")
FD_THRESHOLD = 0.25
FEATURE_NAMES = (
    "mean_fd", "max_fd", "median_fd", "sd_fd", "fraction_fd_above_0.25",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--fd-threshold", type=float, default=FD_THRESHOLD)
    parser.add_argument("--summarize", action="store_true")
    add_arguments(parser)
    args = parser.parse_args(argv)
    validate_arguments(parser, args)
    if args.max_iter < 1 or not np.isfinite(args.fd_threshold) or args.fd_threshold < 0:
        parser.error("Use positive --max-iter and finite nonnegative --fd-threshold.")
    return args


def calculate_fd_features(segment_fd, threshold=FD_THRESHOLD):
    """Return five FD summaries for a segment of any positive length."""
    values = np.asarray(segment_fd, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("FD segments must be nonempty, finite one-dimensional arrays.")
    return np.array([
        values.mean(), values.max(), np.median(values), values.std(ddof=0),
        np.mean(values > threshold),
    ], dtype=np.float64)


def load_segments(args):
    """Use exactly the GRU metadata, with FD assigned to the arriving TR."""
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


def nested_runner(args):
    from deterministic_nested_lopo import NestedLOPO
    root = CLASSIFIER_DIR / "nested_LOPO,BP=nearest"
    if args.fd_threshold != FD_THRESHOLD:
        root = root / f"FD={args.fd_threshold:g}"
    return NestedLOPO(root, "motion", args, load_segments, run_fold)


def main():
    args = parse_args()
    if args.run_inner or args.eval or args.get_best_starting_config or args.summarize:
        runner = nested_runner(args)
        if args.run_inner: return runner.run_inner(args.outer_held_out_participant)
        if args.summarize: return runner.summarize()
        if args.eval: return runner.evaluate()
        return runner.select()
    return parse_args(["--help"])


if __name__ == "__main__":
    main()

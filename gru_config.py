"""Shared settings and fold metrics for nearest-TR GRU experiments."""

import argparse

from sklearn.metrics import balanced_accuracy_score

from bootstrap import NESTED_GRU_SEEDS as SEEDS, format_rate as scientific


def training_args(args, hidden_size, weight_decay, seed):
    """Build the GRU arguments shared by inner and outer folds."""
    return argparse.Namespace(
        bp_TR_snap="nearest",
        seed=seed,
        hidden_size=hidden_size,
        weight_decay=weight_decay,
        epochs=30,
        batch_size=32,
        learning_rate=1e-3,
        dropout=0.2,
        pooling="final",
        balance="participant_then_class",
        rois=args.rois,
        roi_label=args.roi_label,
        segment_length=40,
        segment_stride=40,
        responsive_window_size=30,
        responsive_window_stride=1,
        responsive_min_bp_trs=8,
        responsive_max_bp_gap=4,
        nonresponsive_min_gap=20,
        rebuild_segment_arrays=False,
    )


def fold_metrics(labels, predictions):
    responsive = labels == 0
    nonresponsive = labels == 1
    return {
        "test_accuracy": float((predictions == labels).mean()),
        "responsive_recall": float((predictions[responsive] == 0).mean()),
        "nonresponsive_recall": float((predictions[nonresponsive] == 1).mean()),
        "balanced_test_accuracy": float(balanced_accuracy_score(labels, predictions)),
    }

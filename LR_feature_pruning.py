"""Evaluate feature and ROI removals for the TR=40 all-ROI mean/SD/correlation LR."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from GRU import load_segments
from LR import ROOT, extract_correlation_features, run_fold
from LR_coefficients import ROI_GROUPS, describe_features
from LR_nested_LOPO import NestedLOPO, PARTICIPANTS, atomic_csv
from all_rois import all_rois


MODEL = "LR_mean_sd_corr"
LENGTH = 40
ROI_LABEL = "all_rois"
BASELINE = ROOT / MODEL / f"TR={LENGTH}" / "evaluation" / ROI_LABEL
PRUNING_ROOT = ROOT / MODEL / f"TR={LENGTH},pruning"
OUTPUT = PRUNING_ROOT / ROI_LABEL / "feature_pruning.csv"
ROI_OUTPUT = PRUNING_ROOT / ROI_LABEL / "roi_pruning.csv"
METRICS = {
    "ba": "segment_weighted_balanced_accuracy",
    "r_recall": "responsive_recall",
    "nr_recall": "nonresponsive_recall",
}


def feature_trials(descriptions, pruned_features):
    feature_names = [":".join((feature["type"], *feature["roi"])) for feature in descriptions]
    indices = {name: index for index, name in enumerate(feature_names)}
    if pruned_features is None:
        pruned_features = feature_names
    unknown = sorted(set(pruned_features) - indices.keys())
    if unknown:
        raise ValueError(f"Unknown features: {', '.join(unknown)}")
    if not pruned_features or len(set(pruned_features)) != len(pruned_features):
        raise ValueError("Specify one or more distinct features")

    groups = (
        pd.read_csv(BASELINE / "coefficients.csv", usecols=["type", "roi", "group"])
        .set_index(["type", "roi"])["group"]
    )
    if not groups.index.is_unique:
        raise ValueError("Expected one group entry per feature in coefficients.csv")

    trials = []
    for pruned_feature in pruned_features:
        index = indices[pruned_feature]
        feature = descriptions[index]
        feature_type, roi = feature["type"], json.dumps(feature["roi"])
        group = groups.get((feature_type, roi))
        if pd.isna(group):
            raise ValueError(f"Missing group in coefficients.csv for {pruned_feature}")
        trials.append(((index,), {"type": feature_type, "roi": roi, "group": group}))
    return trials


def roi_trials(descriptions):
    return [
        (
            tuple(index for index, feature in enumerate(descriptions) if roi in feature["roi"]),
            {"roi": roi, "group": ROI_GROUPS[roi]},
        )
        for roi in all_rois
    ]


def run_pruning(pruned_features=None, *, prune_rois=False, jobs=1):
    if jobs < 1:
        raise ValueError("Specify at least one worker")
    if prune_rois and pruned_features is not None:
        raise ValueError("Choose either feature pruning or ROI pruning")

    descriptions = describe_features(MODEL, all_rois, LENGTH)
    if prune_rois:
        trials = roi_trials(descriptions)
        output, unit = ROI_OUTPUT, "ROI"
    else:
        trials = feature_trials(descriptions, pruned_features)
        output, unit = OUTPUT, "feature"

    selected = pd.read_csv(BASELINE / "best_configurations.csv")
    if (len(selected) != len(PARTICIPANTS)
            or set(selected.outer_held_out_participant) != set(PARTICIPANTS)
            or not selected.roi.eq(ROI_LABEL).all() or not selected["rank"].eq(1).all()
            or not np.isfinite(selected.C).all() or not selected.C.gt(0).all()):
        raise ValueError("Expected one valid rank-1 all_rois configuration per outer participant")

    baseline = pd.read_csv(BASELINE / "model_summary.csv")[list(METRICS.values())]
    if len(baseline) != 1 or not baseline.iloc[0].between(0, 1).all():
        raise ValueError("Expected one baseline row with valid balanced accuracy and recalls")
    baseline = baseline.iloc[0]
    args = argparse.Namespace(
        rois=all_rois, segment_length=LENGTH, max_iter=5000,
        c_grid=tuple(selected.C.unique()), features="mean_sd_corr",
    )

    def load_features(data_args):
        X, y, metadata = load_segments(data_args)
        return extract_correlation_features(X, all_rois), y, metadata

    source = NestedLOPO(PRUNING_ROOT, ROI_LABEL, args, load_features, run_fold)
    X, y, metadata, _ = source.data()

    def evaluate_trial(trial):
        indices, labels = trial

        def load_pruned_features(_):
            return np.delete(X, indices, axis=1), y, metadata

        runner = NestedLOPO(PRUNING_ROOT, ROI_LABEL, args, load_pruned_features, run_fold)
        _, _, summary, _ = runner.outer_results(selected)
        row = labels.copy()
        for name, metric in METRICS.items():
            row[name] = summary[metric]
            row[f"delta_{name}"] = summary[metric] - baseline[metric]
        return row

    total = len(trials)
    rows = []
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=jobs) as executor:
        for row in executor.map(evaluate_trial, trials):
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == total:
                print(f"Completed {len(rows)}/{total} {unit} removals", flush=True)

    results = pd.DataFrame(rows).sort_values("delta_ba", kind="stable")
    atomic_csv(results, output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--prune-feature", nargs="+",
        help="Features to remove in separate trials, e.g. mean:LC sd:LC corr:LC:DR",
    )
    mode.add_argument("--all-features", action="store_true", help="Run one trial per feature")
    mode.add_argument("--prune-rois", action="store_true", help="Run one trial per ROI")
    parser.add_argument("--jobs", type=int, default=1, help="Number of concurrent trials")
    args = parser.parse_args(argv)
    try:
        output = run_pruning(args.prune_feature, prune_rois=args.prune_rois, jobs=args.jobs)
    except ValueError as error:
        parser.error(str(error))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

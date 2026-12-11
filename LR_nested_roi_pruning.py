"""Retune TR=40 logistic regression separately for each whole-ROI ablation."""

import argparse
from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from GRU import load_segments
from LR import ROOT, extract_correlation_features, run_fold
from LR_coefficients import ROI_GROUPS
from LR_feature_pruning import BASELINE, LENGTH, METRICS, MODEL, ROI_LABEL
from LR_nested_LOPO import NestedLOPO, PARTICIPANTS, atomic_csv, rank_configurations
from all_rois import all_rois


PRUNING_ROOT = ROOT / MODEL / f"TR={LENGTH},pruning" / ROI_LABEL
TRIAL_ROOT = PRUNING_ROOT / "feature_pruning"
OUTPUT = PRUNING_ROOT / "roi_pruning" / "roi_pruning.csv"


def baseline_c_grid():
    inner = BASELINE.parents[1] / "inner_LOPO"
    grids = [
        pd.read_csv(inner / participant / ROI_LABEL / "best_configurations.csv")["C"]
        for participant in PARTICIPANTS
    ]
    grid = tuple(sorted(set(grids[0])))
    if (not grid or not all(np.isfinite(c) and c > 0 for c in grid)
            or any(len(values) != len(grid) or set(values) != set(grid) for values in grids)):
        raise ValueError("Expected the same finite, positive C grid in all baseline inner folds")
    return grid


def rank_inner_folds(runner):
    """Reuse each train fit for the two directions of an inner LOPO pair."""
    X, y, _, participants = runner.data()
    held_out = {participant: participants == participant for participant in PARTICIPANTS}
    rows = {participant: [] for participant in PARTICIPANTS}
    for c in runner.args.c_grid:
        pooled = {participant: np.full(len(y), -1, dtype=int) for participant in PARTICIPANTS}
        for first, second in combinations(PARTICIPANTS, 2):
            held_out_pair = held_out[first] | held_out[second]
            train, test = np.flatnonzero(~held_out_pair), np.flatnonzero(held_out_pair)
            result = runner.result(X, y, participants, train, test, c)
            predictions = result["predictions"]
            first_in_test = held_out[first][test]
            # The same training set excludes both participants. Each prediction
            # is used only in the inner fold whose outer participant is the other.
            pooled[first][test[~first_in_test]] = predictions[~first_in_test]
            pooled[second][test[first_in_test]] = predictions[first_in_test]
        for outer, predictions in pooled.items():
            validation = ~held_out[outer]
            if not np.array_equal(predictions >= 0, validation):
                raise ValueError(f"Inner validation coverage mismatch for {outer}")
            rows[outer].append({
                "outer_held_out_participant": outer,
                "roi": runner.label,
                "C": c,
                "n_validation_segments": int(validation.sum()),
                "segment_pooled_balanced_accuracy": balanced_accuracy_score(y[validation], predictions[validation]),
            })
        print(f"{runner.root.name}: completed inner LOPO for C={c:g}", flush=True)

    winners = []
    for outer, results in rows.items():
        ranking = rank_configurations(pd.DataFrame(results))
        atomic_csv(ranking, runner.root / "inner_LOPO" / outer / runner.label / "best_configurations.csv")
        winners.append(ranking.iloc[[0]])
    return pd.concat(winners, ignore_index=True)


def run_nested_roi_pruning(pruned_roi):
    if pruned_roi not in all_rois:
        raise ValueError(f"Unknown ROI: {pruned_roi}")
    root = TRIAL_ROOT / pruned_roi
    rois = [roi for roi in all_rois if roi != pruned_roi]
    args = argparse.Namespace(
        rois=rois, segment_length=LENGTH, max_iter=5000,
        c_grid=baseline_c_grid(), features="mean_sd_corr",
    )

    @lru_cache(maxsize=1)
    def load_features():
        X, y, metadata = load_segments(runner.data_args)
        return extract_correlation_features(X, rois), y, metadata

    runner = NestedLOPO(root, ROI_LABEL, args, lambda _: load_features(), run_fold)
    selected = rank_inner_folds(runner)
    runner.evaluate(selected=selected)
    runner.summarize()
    atomic_csv(selected, root / "evaluation" / ROI_LABEL / "best_configurations.csv")
    return root


def aggregate_roi_pruning():
    metrics = list(METRICS.values())
    baseline = pd.read_csv(BASELINE / "model_summary.csv")[metrics]
    if len(baseline) != 1 or not baseline.iloc[0].between(0, 1).all():
        raise ValueError("Expected one baseline row with valid balanced accuracy and recalls")

    rows, incomplete = [], []
    for roi in all_rois:
        evaluation = TRIAL_ROOT / roi / "evaluation" / ROI_LABEL
        if not all((evaluation / file).is_file()
                   for file in ("best_configurations.csv", "model_summary.csv", "bootstrap_ci.csv")):
            incomplete.append(roi)
            continue
        summary = pd.read_csv(evaluation / "model_summary.csv")[metrics]
        if len(summary) != 1 or not summary.iloc[0].between(0, 1).all():
            raise ValueError(f"Invalid outer metrics for {roi}")
        row = {"roi": roi, "group": ROI_GROUPS[roi]}
        for name, metric in METRICS.items():
            row[name] = summary.at[0, metric]
            row[f"delta_{name}"] = summary.at[0, metric] - baseline.at[0, metric]
        rows.append(row)
    if incomplete:
        raise ValueError(f"Missing evaluations for: {', '.join(incomplete)}")
    atomic_csv(pd.DataFrame(rows).sort_values("delta_ba", kind="stable"), OUTPUT)
    return OUTPUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task-id", type=int, choices=range(len(all_rois)))
    mode.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        print(f"Saved {aggregate_roi_pruning()}")
    else:
        print(f"Finished {run_nested_roi_pruning(all_rois[args.task_id])}")


if __name__ == "__main__":
    main()

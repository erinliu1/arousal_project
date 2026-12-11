"""Compare saved model predictions and visualize nested-LOPO performance.

Default cohort: BP=nearest. No model training or hyperparameter selection.
    python nested_LOPO_model_comparison.py --visualize
    python nested_LOPO_model_comparison.py --visualize --visible-rows 2
    python nested_LOPO_model_comparison.py --paired-contrast
    python nested_LOPO_model_comparison.py --visualize-paired-contrast

The TR=40 metrics PNG and its matching CSV go to plots/nested_LOPO_model_comparison/.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score

MODELS = {
    "GRU": "Ordered GRU",
    "GRU_time_shuffle": "GRU (time shuffled\nROI aligned)",
    "GRU_time_shuffle_across_rois": "GRU (time shuffled\nROI misaligned)",
    "LR_mean_sd": "LR (mean + SD)",
    "motion_classifier": "LR (motion only)",
}
METRIC_PLOT_MODELS = {
    "LR_mean_sd_corr": "LR (mean + SD\n+ correlations)",
    "LR_corr": "LR (correlations)",
    "LR_mean_sd": "LR (mean + SD)",
    "LR_ordered": "LR (ordered)",
    "GRU": "GRU (ordered)",
    "GRU_time_shuffle": "GRU (time-shuffled\nROI aligned)",
    "GRU_time_shuffle_across_rois": "GRU (time-shuffled\nROI misaligned)",
    "LR_motion_only": "LR (motion only)",
}
NESTED_SEGMENT_ROOT = Path("plots/segment_lengths/BP=nearest/nested")
OUTPUT_DIR = Path("plots/nested_LOPO_model_comparison")
PAIRED_CSV = OUTPUT_DIR / "bootstrap_GRU_paired_BA_difference.csv"


def nearest_model_folder(model, kind):
    classifier = "LR" if model in ("LR_mean_sd", "motion_classifier") else model
    root = Path("plots") / classifier / "nested_LOPO,BP=nearest"
    if model == "LR_mean_sd":
        root = root / "features=mean_sd"
    elif model == "motion_classifier":
        root = root / "features=motion_only"
    return root / kind / ("motion" if model == "motion_classifier" else "all_rois")


def visualize_nested_lopo(visible_rows=None):
    metrics = (
        ("segment_weighted_balanced_accuracy", "Balanced Accuracy", "ci_2.5", "ci_97.5"),
        ("responsive_recall", "Responsive Recall", "responsive_recall_ci_2.5", "responsive_recall_ci_97.5"),
        ("nonresponsive_recall", "Non-Responsive Recall", "nonresponsive_recall_ci_2.5", "nonresponsive_recall_ci_97.5"),
    )
    rows = []
    for model, label in METRIC_PLOT_MODELS.items():
        roi = "motion" if model == "LR_motion_only" else "all_rois"
        folder = NESTED_SEGMENT_ROOT / model / "TR=40" / "evaluation" / roi
        if model.startswith("GRU"):
            estimate = pd.read_csv(folder / "seed_mean_std.csv").set_index("statistic").loc["mean"]
        else:
            estimate = pd.read_csv(folder / "model_summary.csv").iloc[0]
        intervals = pd.read_csv(folder / "bootstrap_ci.csv").iloc[0]
        row = {"model": model, "label": label}
        for metric, _, lower_column, upper_column in metrics:
            row[metric] = estimate[metric]
            row[f"{metric}_ci_2.5"] = intervals[lower_column]
            row[f"{metric}_ci_97.5"] = intervals[upper_column]
        rows.append(row)

    results = pd.DataFrame(rows).sort_values(
        "segment_weighted_balanced_accuracy", ascending=False, kind="stable")
    n_models = len(results)
    results.insert(0, "rank", range(1, n_models + 1))
    if visible_rows is not None and not 1 <= visible_rows <= n_models:
        raise ValueError("Invalid number of visible metric rows")
    n_visible = n_models if visible_rows is None else visible_rows
    shown = results.iloc[:n_visible]
    positions = np.arange(n_models)
    visible_positions = positions[:n_visible]
    fig, axes = plt.subplots(1, 3, figsize=(28, max(8, n_models*1.6)), sharex=True,
                             sharey=True, layout="constrained")
    colors = ("tab:blue", "tab:green", "#df65a0")
    label_outline = [path_effects.withStroke(linewidth=2.5, foreground="white")]
    for ax, (metric, title, _, _), color in zip(axes, metrics, colors):
        points = shown[metric]
        lower = shown[f"{metric}_ci_2.5"]
        upper = shown[f"{metric}_ci_97.5"]
        # Draw intervals independently so percentile CIs need not contain the estimate.
        ax.hlines(visible_positions, lower, upper, color=color, linewidth=7)
        ax.plot(lower, visible_positions, "|", color=color, markersize=26, markeredgewidth=5)
        ax.plot(upper, visible_positions, "|", color=color, markersize=26, markeredgewidth=5)
        ax.plot(points, visible_positions, "o", color=color, markersize=21)
        for position, model, point in zip(visible_positions, shown["model"], points):
            label_x = 0.58 if metric == "nonresponsive_recall" and model == "LR_motion_only" else 0.025
            ax.text(label_x, position, f"{point:.2%}", ha="left", va="center", fontsize=30, color=color,
                    path_effects=label_outline, zorder=4)
        if metric == "segment_weighted_balanced_accuracy":
            ax.axvline(0.5, color="0.4", linestyle=":", linewidth=5, zorder=0)
        ax.set_yticks(positions, results["label"].tolist())
        for tick_label in ax.get_yticklabels()[n_visible:]:
            tick_label.set_alpha(0)
        ax.tick_params(axis="y", labelleft=(ax is axes[0]))
        ax.set_ylim(n_models - 0.5, -0.5)
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.set_title(title, fontsize=40, pad=30)
        ax.tick_params(axis="both", labelsize=30, width=3.5, length=13)
        ax.grid(axis="both", alpha=0.3, linewidth=3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for spine in ax.spines.values():
            spine.set_linewidth(3.5)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / ("nested_lopo_metrics.png" if visible_rows is None else
                           f"nested_lopo_metrics_top_{visible_rows}_rows.png")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    csv_output = output.with_suffix(".csv")
    shown.to_csv(csv_output, index=False)
    print(f"Saved nested-LOPO visualization to {output} and metrics to {csv_output}.")

def save_nearest_balanced_accuracy_bootstraps():
    """Paired participant bootstrap on updated nearest all-ROI outer predictions."""
    from bootstrap import load_predictions, load_or_create_samples, bootstrap_metrics
    models = tuple(MODELS)
    scores, estimates, reference = {}, {}, None
    keys = ["participant", "run", "segment_start_TR", "segment_end_TR_exclusive"]
    expected_participants = [f"AAN_{i:02d}" for i in range(1,22) if i != 13]
    samples, _ = load_or_create_samples(expected_participants, 10000, 0)
    for model in models:
        folder = nearest_model_folder(model, "outer_LOPO")
        predictions, participants, paths = load_predictions(folder, "lopo")
        if participants != expected_participants:
            raise ValueError(f"Participant mismatch: {folder}")
        for frame, path in zip(predictions, paths):
            if (frame.duplicated(keys).any()
                    or not frame.participant.eq(frame.outer_held_out_participant).all()
                    or not frame[["label_binary", "prediction"]].isin([0,1]).all().all()):
                raise ValueError(f"Invalid outer predictions: {path}")
            identity = frame.set_index(keys).label_binary.sort_index()
            if reference is None: reference = identity
            elif not identity.equals(reference):
                raise ValueError(f"Segment identities or labels differ: {path}")
        scores[model] = bootstrap_metrics(predictions, participants, samples)["spba"]
        estimates[model] = float(np.mean([balanced_accuracy_score(f.label_binary, f.prediction)
                                         for f in predictions]))
    rows = []
    for model in models[1:]:
        differences = scores["GRU"] - scores[model]
        lower, upper = np.percentile(differences, [2.5,97.5])
        rows.append(dict(comparison_model=model, point_estimate=estimates["GRU"]-estimates[model],
                         ci_2_5=lower, ci_97_5=upper))
    results = pd.DataFrame(rows).rename(columns={"ci_2_5":"ci_2.5", "ci_97_5":"ci_97.5"})
    output = PAIRED_CSV
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output,index=False)
    print(results.to_string(index=False))
    print(f"Saved {output}")
    return output


def visualize_balanced_accuracy_paired_contrast():
    results = pd.read_csv(PAIRED_CSV).set_index("comparison_model")
    models = tuple(MODELS)[1:]
    results = results.loc[list(models)].sort_values("point_estimate")
    labels = [MODELS[model] for model in results.index]
    positions = np.arange(len(models))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    color = "#6baed6"
    fig, ax = plt.subplots(figsize=(16, 8), layout="constrained")
    ax.hlines(positions, results["ci_2.5"], results["ci_97.5"], color=color, linewidth=5)
    ax.plot(results["ci_2.5"], positions, "|", color=color, markersize=20, markeredgewidth=3.5)
    ax.plot(results["ci_97.5"], positions, "|", color=color, markersize=20, markeredgewidth=3.5)
    ax.plot(results["point_estimate"], positions, "o", color=color, markersize=16)
    ax.axvline(0, color="0.4", linewidth=3.5, zorder=0)
    ax.set_yticks(positions, labels)
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.margins(x=0.15)
    ax.set_title("Balanced Accuracy Difference\nOrdered GRU − Other Models", fontsize=32, pad=26)
    ax.set_xlabel("Balanced Accuracy Difference (pp)", fontsize=24, labelpad=18)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:g}"))
    ax.tick_params(axis="both", labelsize=24, width=2.5, length=10)
    ax.grid(axis="both", alpha=0.25, linewidth=2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)
    output = OUTPUT_DIR / "balanced_accuracy_paired_contrast.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved paired balanced-accuracy visualization to {output}.")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--visualize", action="store_true", help="Plot BA and class recalls with bootstrap CIs")
    mode.add_argument("--paired-contrast", action="store_true", help="Compute paired participant-bootstrap BA differences")
    mode.add_argument("--visualize-paired-contrast", action="store_true", help="Plot saved paired BA differences")
    parser.add_argument("--visible-rows", type=int, choices=range(1, len(METRIC_PLOT_MODELS) + 1))
    args = parser.parse_args(argv)
    if args.visible_rows is not None and not args.visualize:
        parser.error("--visible-rows requires --visualize")
    if args.visualize:
        return visualize_nested_lopo(args.visible_rows)
    if args.paired_contrast:
        return save_nearest_balanced_accuracy_bootstraps()
    return visualize_balanced_accuracy_paired_contrast()


if __name__ == "__main__":
    main()

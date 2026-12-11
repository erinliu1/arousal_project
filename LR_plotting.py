"""Plot completed nested LR results from the project root. These commands rely on existing outer_LOPO predictions and evaluation CSVs.

segment-lengths
    plot segment lengths sweep for a given model/ROI configuration; must have completed results at each length

roi-comparison
    plot roi comparison for a given model and segment length
    compares the available ROI groups; motion-only has just one group

--model
    'LR_mean_sd' (defaults to all_rois)
    'LR_motion_only'
    'LR_binned_mean_sd' (accepts the same ROI selections as LR_mean_sd)
    'LR_ordered' (accepts the same ROI selections as LR_mean_sd)

Example: Plot all segment lengths sweep for LR_mean_sd using all rois:
    python LR_plotting.py segment-lengths --model LR_mean_sd --rois all_rois

Example: Plot a specific ROI combination across lengths:
    python LR_plotting.py segment-lengths --model LR_mean_sd --rois cortical_rois aan_rois

Example: Plot the motion-only baseline across lengths:
    python LR_plotting.py segment-lengths --model LR_motion_only

Example: Plot ordered LR across lengths:
    python LR_plotting.py segment-lengths --model LR_ordered --rois all_rois

Example: Compare completed ROI groups for one model and segment length:
    python LR_plotting.py roi-comparison --model LR_mean_sd --length 40
    python LR_plotting.py roi-comparison --model LR_ordered --length 40

Notes:
- Outputs are under plots/segment_lengths/BP=nearest/nested/<model>/.
- The length sweep writes <roi>_segment_lengths.png and .csv in the model folder, e.g. all_rois_segment_lengths, aan_rois+cortical_rois_segment_lengths, and motion_only_segment_lengths.
- The ROI comparison writes roi_comparison.png and roi_comparison.csv under TR=<length>/.
- Both plot types show balanced accuracy and class recalls with 95% participant-bootstrap intervals. The length sweep also shows counts.
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from LR import LENGTHS, MODELS, ROOT
from segment_lengths_sweep_summarize import plot_original_panels

MODEL_LABELS = {
    "LR_mean_sd": "LR (mean + SD)",
    "LR_mean_sd_corr": "LR (mean + SD + correlations)",
    "LR_corr": "LR (correlations only)",
    "LR_motion_only": "LR (motion only)",
    "LR_ordered": "LR (ordered)",
    "LR_binned_mean_sd": "LR (four-bin mean + SD)",
}
MODEL_COLORS = {"LR_mean_sd": "tab:purple", "LR_mean_sd_corr": "tab:pink",
                "LR_corr": "tab:cyan",
                "LR_motion_only": "tab:orange", "LR_ordered": "tab:red",
                "LR_binned_mean_sd": "tab:brown"}


def plot_roi_comparison(model, length):
    """Plot deterministic model estimates and participant-bootstrap intervals for completed ROI selections."""
    root = ROOT / model / f"TR={length}"
    preferred_order = (
        "all_rois",
        "aan_rois",
        "cortical_rois",
        "thalamic_rois",
        "aan_rois+cortical_rois",
        "aan_rois+thalamic_rois",
        "thalamic_rois+cortical_rois",
    )
    display_names = {
        "all_rois": "All ROIs",
        "aan_rois": "AAN",
        "cortical_rois": "Cortical",
        "thalamic_rois": "Thalamic",
        "aan_rois+cortical_rois": "AAN + Cortical",
        "aan_rois+thalamic_rois": "AAN + Thalamic",
        "thalamic_rois+cortical_rois": "Cortical + Thalamic",
    }
    metric_specs = (
        ("segment_weighted_balanced_accuracy", "Balanced Accuracy", "ci_2.5", "ci_97.5"),
        ("responsive_recall", "Responsive Recall",
         "responsive_recall_ci_2.5", "responsive_recall_ci_97.5"),
        ("nonresponsive_recall", "Non-Responsive Recall",
         "nonresponsive_recall_ci_2.5", "nonresponsive_recall_ci_97.5"),
    )
    colors = ("tab:blue", "tab:green", "#df65a0")

    discovered = []
    for roi_folder in (root / "evaluation").iterdir() if (root / "evaluation").exists() else ():
        if not roi_folder.is_dir():
            continue
        evaluation = roi_folder
        mean_std_path = evaluation / "model_summary.csv"
        bootstrap_path = evaluation / "bootstrap_ci.csv"
        if not mean_std_path.exists() or not bootstrap_path.exists():
            continue
        mean_std = pd.read_csv(mean_std_path)
        bootstrap = pd.read_csv(bootstrap_path)
        if len(mean_std) != 1:
            raise ValueError(f"Expected one model summary row in {mean_std_path}")
        if len(bootstrap) != 1:
            raise ValueError(f"Expected one bootstrap row in {bootstrap_path}, found {len(bootstrap)}")
        discovered.append((
            roi_folder.name,
            mean_std.iloc[0],
            bootstrap.iloc[0],
        ))
    if not discovered:
        raise FileNotFoundError(
            f"No completed model_summary.csv/bootstrap_ci.csv pairs found under {root}")

    order = {name: index for index, name in enumerate(preferred_order)}
    discovered.sort(key=lambda item: (
        -float(item[1]["segment_weighted_balanced_accuracy"]),
        order.get(item[0], len(order)),
        item[0],
    ))
    positions = np.arange(len(discovered))
    labels = [display_names.get(name, name.replace("_rois", "").replace("+", " + ").title())
              for name, _, _ in discovered]

    with plt.rc_context({
            "font.size": 26, "axes.labelsize": 30, "axes.titlesize": 32,
            "axes.linewidth": 3, "xtick.labelsize": 26, "ytick.labelsize": 28}):
        fig, axes = plt.subplots(1, 3, figsize=(26, 9), sharex=True, sharey=True,
                                 layout="constrained")
        for ax, (metric, title, lower_column, upper_column), color in zip(
                axes, metric_specs, colors):
            points = np.array([float(mean[metric]) for _, mean, _ in discovered])
            lower = np.array([float(ci[lower_column]) for _, _, ci in discovered])
            upper = np.array([float(ci[upper_column]) for _, _, ci in discovered])
            ax.hlines(positions, lower, upper, color=color, linewidth=7)
            ax.plot(lower, positions, "|", color=color, markersize=24, markeredgewidth=5)
            ax.plot(upper, positions, "|", color=color, markersize=24, markeredgewidth=5)
            ax.plot(points, positions, "o", color=color, markersize=19, zorder=3)
            for position, point in zip(positions, points):
                ax.text(0.025, position, f"{point:.2%}", transform=ax.get_yaxis_transform(),
                        ha="left", va="center", color=color)
            if metric == "segment_weighted_balanced_accuracy":
                ax.axvline(0.5, color="0.4", linestyle=":", linewidth=4.5, zorder=0)
            ax.set_title(title, pad=20)
            ax.set_xlabel(title)
            ax.set_yticks(positions, labels)
            ax.set_ylim(len(discovered) - 0.5, -0.5)
            ax.set_xlim(0, 1)
            ax.set_xticks(np.linspace(0, 1, 6))
            from matplotlib.ticker import FuncFormatter
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.grid(axis="both", alpha=0.25, linewidth=2.5)
            ax.tick_params(axis="both", width=3, length=10)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{MODEL_LABELS[model]} at {length} TR by ROI group", fontsize=32)

    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, summary, intervals in discovered:
        row = {"roi": label}
        for metric, _, lower, upper in metric_specs:
            row.update({metric: summary[metric], f"{metric}_ci_2.5": intervals[lower],
                        f"{metric}_ci_97.5": intervals[upper]})
        rows.append(row)
    pd.DataFrame(rows).to_csv(root / "roi_comparison.csv", index=False)
    output = root / "roi_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}", flush=True)
    return output



def plot_segment_lengths(model, rois):
    if model == "LR_motion_only":
        if rois is not None:
            raise ValueError("--rois is only supported for ROI-based models")
        label = "motion"
    elif rois is None or rois == ["all_rois"]:
        label = "all_rois"
    else:
        from GRU import resolve_rois
        _, label = resolve_rois(rois)
    root = ROOT / model
    rows = []
    for length in LENGTHS:
        folder = root / f"TR={length}"
        evaluation = folder / "evaluation" / label
        predictions = pd.read_csv(folder / "outer_LOPO" / label / "predictions.csv")
        summary = pd.read_csv(evaluation / "model_summary.csv").iloc[0]
        intervals = pd.read_csv(evaluation / "bootstrap_ci.csv").iloc[0]
        selected = predictions[["outer_held_out_participant", "C"]].drop_duplicates()
        selected = selected.set_index("outer_held_out_participant", verify_integrity=True)
        row = dict(BP="nearest", model=model, rois=label, segment_length=length,
                   segment_stride=length, analysis="nested_lopo", status="available",
                   configuration=json.dumps(selected.to_dict(orient="index"), sort_keys=True),
                   n_responsive_segments=predictions.label_binary.eq(0).sum(),
                   n_nonresponsive_segments=predictions.label_binary.eq(1).sum())
        metrics = (("segment_pooled_balanced_accuracy", "segment_weighted_balanced_accuracy", ""),
                   ("responsive_recall", "responsive_recall", "responsive_recall_"),
                   ("nonresponsive_recall", "nonresponsive_recall", "nonresponsive_recall_"))
        for metric, key, prefix in metrics:
            row[metric] = summary[key]
            for bound in ("2.5", "97.5"):
                row[f"{metric}_ci_{bound}"] = intervals[f"{prefix}ci_{bound}"]
        rows.append(row)
    results = pd.DataFrame(rows)
    stem = f"{'motion_only' if label == 'motion' else label}_segment_lengths"
    results.to_csv(root / f"{stem}.csv", index=False)
    fig, axes = plot_original_panels(results, (model,), colors=MODEL_COLORS, labels=MODEL_LABELS)
    if results["segment_pooled_balanced_accuracy_ci_97.5"].max() > axes[0].get_ylim()[1]:
        axes[0].set_ylim(top=1.0)
    if label != "all_rois":
        fig.subplots_adjust(top=0.93)
        fig.suptitle(label.replace("_", " "), x=(fig.subplotpars.left + fig.subplotpars.right) / 2, y=.99)
    output = root / f"{stem}.png"
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="plot", required=True)
    sweep = commands.add_parser("segment-lengths", help="Plot all lengths for one model and ROI selection")
    sweep.add_argument("--model", required=True, choices=MODELS)
    sweep.add_argument("--rois", nargs="+")
    comparison = commands.add_parser("roi-comparison", help="Compare completed ROI groups at one length")
    comparison.add_argument("--model", choices=MODELS, default="LR_mean_sd")
    comparison.add_argument("--length", required=True, type=int, choices=LENGTHS)
    args = parser.parse_args(argv)
    if args.plot == "segment-lengths":
        plot_segment_lengths(args.model, args.rois)
    else:
        plot_roi_comparison(args.model, args.length)


if __name__ == "__main__":
    main()

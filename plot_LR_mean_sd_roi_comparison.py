"""Plot saved BP=nearest nested-LOPO LR mean + SD results across ROI groups."""
from pathlib import Path
import numpy as np
import pandas as pd


def visualize_results():
    """Plot deterministic model estimates and participant-bootstrap intervals for completed ROI selections."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path("plots/LR/nested_LOPO,BP=nearest/features=mean_sd")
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
        fig.suptitle("Nested LOPO LR (mean + SD) Performance by ROI Groups", fontsize=32)

    root.mkdir(parents=True, exist_ok=True)
    output = root / "nested_lopo_roi_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}", flush=True)
    return output



if __name__ == "__main__":
    visualize_results()

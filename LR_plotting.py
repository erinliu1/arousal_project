"""Plot saved nested LOPO LR mean and SD results.

Run one plot family, for example: python LR_plotting.py coefficients
Use the all command to generate all four plot families.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from all_rois import aan_rois, cortical_rois, thalamic_rois


ROOT = Path('plots/LR/nested_LOPO,BP=nearest/features=mean_sd')
LABELS = {
    'all_rois': 'All ROIs', 'aan_rois': 'AAN', 'cortical_rois': 'Cortical',
    'thalamic_rois': 'Thalamic', 'aan_rois+cortical_rois': 'AAN + Cortical',
    'aan_rois+thalamic_rois': 'AAN + Thalamic',
    'thalamic_rois+cortical_rois': 'Cortical + Thalamic',
}


def plot_coefficients(group):
    folder = ROOT / 'outer_LOPO' / group
    data = pd.read_csv(folder / 'coefficient_summary.csv')
    if not data.n_outer_folds.eq(20).all():
        raise ValueError(f'Expected 20 outer folds: {folder}')
    order = data[data.feature_type.eq('sd')].sort_values('mean_beta', ascending=False).roi
    positions = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(max(15, len(order)*.44), 9))
    fig.subplots_adjust(top=.82, bottom=.36, left=.08, right=.98)
    for feature, label, linestyle, color, marker in (
            ('mean', 'Mean BOLD', '-', 'tab:blue', 'o'),
            ('sd', 'BOLD SD', '--', 'tab:orange', 's')):
        values = data[data.feature_type.eq(feature)].set_index('roi').loc[order]
        means = values.mean_beta.to_numpy()
        deviations = values.std_beta.to_numpy()
        ax.fill_between(positions, means-deviations, means+deviations,
                        color=color, alpha=.18, linewidth=0, zorder=2)
        ax.plot(positions, means, label=label, linestyle=linestyle,
                color=color, marker=marker, markersize=7, linewidth=2.5, zorder=3)
    ax.axhline(0, color='.25', linestyle=':', linewidth=2)
    ax.set_ylabel('Standardized coefficient', fontsize=18)
    ax.set_xticks(positions, order, rotation=90, ha='center')
    ax.tick_params(axis='both', labelsize=14, width=1.8, length=6)
    ax.set_xlim(-.6, len(order)-.4)
    ax.grid(axis='both', alpha=.22, linewidth=1.2)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    fig.suptitle(f'LR (mean + SD): {LABELS[group]}', fontsize=26, y=.98)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.5, .94), fontsize=17, frameon=False, ncol=2)
    fig.text(.5, .855, 'Shading: ±1 SD across outer folds', ha='center', fontsize=14)
    output_dir = ROOT / 'coefficients'
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f'{group}.png'
    fig.savefig(output, dpi=250, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {output}')


def coefficients():
    for group in LABELS:
        plot_coefficients(group)


def plot_paired_dots(group, display_label):
    data = pd.read_csv(ROOT/'outer_LOPO'/group/'coefficient_summary.csv')
    order = data[data.feature_type.eq('sd')].sort_values('mean_beta', ascending=False).roi
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(15, max(8, len(order)*.43+2.7)))
    fig.subplots_adjust(left=.34, right=.97, bottom=.07, top=.90)
    for feature, label, offset, color, marker in (
            ('mean', 'Temporal mean', -.15, 'tab:blue', 'o'),
            ('sd', 'Temporal SD', .15, 'tab:orange', 'o')):
        values = data[data.feature_type.eq(feature)].set_index('roi').loc[order]
        ax.errorbar(values.mean_beta.to_numpy(), y+offset,
                    xerr=values.std_beta.to_numpy(), fmt=marker,
                    color=color, label=label, markersize=10,
                    elinewidth=3.5, capsize=5, capthick=2.5)
    ax.axvline(0, color='.3', linestyle='--', linewidth=3)
    ax.set_yticks(y, order)
    roi_colors = {**dict.fromkeys(aan_rois, '#7b3294'),
                  **dict.fromkeys(cortical_rois, '#167044'),
                  **dict.fromkeys(thalamic_rois, '#b44b24')}
    for tick in ax.get_yticklabels():
        tick.set_color(roi_colors[tick.get_text()])
    # Highlight the strongest All-ROIs features discussed in the comparison:
    # top three positive/negative SD and top two positive/negative mean betas,
    # provided the direction holds in all 20 folds of every containing model.
    if group == 'all_rois':
        candidates = []
        for feature, count in (('sd', 3), ('mean', 2)):
            selected = data[data.feature_type.eq(feature)]
            candidates.extend(selected.nlargest(count, 'mean_beta').to_dict('records'))
            candidates.extend(selected.nsmallest(count, 'mean_beta').to_dict('records'))
        tables = [pd.read_csv(path) for path in
                  (ROOT/'outer_LOPO').glob('*/coefficient_summary.csv')]
        highlighted = {}
        for candidate in candidates:
            sign_column = 'n_positive' if candidate['mean_beta'] > 0 else 'n_negative'
            matches = [table[(table.roi == candidate['roi']) &
                             (table.feature_type == candidate['feature_type'])]
                       for table in tables]
            matches = [frame.iloc[0] for frame in matches if not frame.empty]
            if matches and all(row[sign_column] == row.n_outer_folds for row in matches):
                highlighted.setdefault(candidate['roi'], set()).add(candidate['feature_type'])
        for tick in ax.get_yticklabels():
            if tick.get_text() in highlighted:
                features = highlighted[tick.get_text()]
                boundary = '-.' if len(features) == 2 else (':' if 'sd' in features else '-')
                tick.set_bbox(dict(boxstyle='square,pad=.12', facecolor='none',
                                   edgecolor='.2', linewidth=2, linestyle=boundary))
        # Strongest agreement with round-1 inner-CV pruning among the
        # highlighted stable LR features: removal reduces GRU BA by >1 pp.
        for tick in ax.get_yticklabels():
            if tick.get_text() in {'VPL', 'superiorfrontal', 'MD'}:
                tick.set_fontweight('bold')
                tick.get_bbox_patch().set_facecolor('#fff0a6')
                tick.get_bbox_patch().set_linewidth(2.8)
    ax.set_ylim(len(order)-.6, -.6)
    ax.set_xlabel('Standardized coefficient', fontsize=25)
    ax.tick_params(axis='both', labelsize=20, width=2.5, length=8)
    ax.grid(axis='x', alpha=.25, linewidth=1.8)
    ax.set_axisbelow(True)
    for i in range(len(order)):
        if i % 2 == 0:
            ax.axhspan(i-.5, i+.5, color='.95', zorder=0)
    ax.spines[['top','right']].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)
    fig.suptitle(display_label, fontsize=30, x=(ax.get_position().x0 + ax.get_position().x1)/2, ha='center', y=.98)
    error_handle = ax.errorbar([], [], xerr=[], fmt='none', color='.3',
                               elinewidth=3.5, capsize=5, capthick=2.5)
    handles = [Line2D([], [], marker='o', linestyle='none', color='tab:blue', markersize=10),
               Line2D([], [], marker='o', linestyle='none', color='tab:orange', markersize=10),
               error_handle]
    fig.legend(handles, ['Temporal mean', 'Temporal SD', '±1 fold SD'],
               loc='upper center', bbox_to_anchor=(.655,.955), ncol=3,
               fontsize=21, frameon=False, columnspacing=1, handletextpad=.5)
    output=ROOT/'coefficients'/f'{group}_paired_dots.png'
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=220,bbox_inches='tight')
    plt.close(fig)
    print(output)


def paired_dots():
    for group, label in LABELS.items():
        plot_paired_dots(group, label)


def plot_legend():
    fig, ax = plt.subplots(figsize=(5, 2.5))
    ax.set_axis_off()
    error = ax.errorbar([], [], xerr=[], fmt='none', color='.3',
                       elinewidth=3.5, capsize=5, capthick=2.5)
    handles = [Line2D([], [], marker='o', linestyle='none', color='tab:blue', markersize=10),
               Line2D([], [], marker='o', linestyle='none', color='tab:orange', markersize=10), error]
    legend = ax.legend(handles, ['Temporal mean', 'Temporal SD', '±1 fold SD'],
                       loc='center', ncol=1, fontsize=23, frameon=False,
                       labelspacing=.8, handletextpad=.7)
    fig.canvas.draw()
    bounds = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted()).expanded(1.08,1.12)
    output = ROOT / 'coefficients' / 'paired_dots_legend.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, transparent=True, bbox_inches=bounds)
    plt.close(fig)
    print(output)


def plot_roi_comparison():
    """Plot deterministic model estimates and participant-bootstrap intervals for completed ROI selections."""
    root = ROOT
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


def main(argv=None):
    commands = {
        "coefficients": coefficients,
        "paired-dots": paired_dots,
        "legend": plot_legend,
        "roi-comparison": plot_roi_comparison,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plot", choices=(*commands, "all"))
    args = parser.parse_args(argv)
    selected = commands.values() if args.plot == "all" else (commands[args.plot],)
    for plot in selected:
        plot()


if __name__ == "__main__":
    main()

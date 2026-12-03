#!/usr/bin/env python3
"""Plot standardized LR coefficients from saved mean+SD outer-fold refits."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('plots/LR/nested_LOPO,BP=nearest/features=mean_sd')
LABELS = {
    'all_rois': 'All ROIs', 'aan_rois': 'AAN', 'cortical_rois': 'Cortical',
    'thalamic_rois': 'Thalamic', 'aan_rois+cortical_rois': 'AAN + Cortical',
    'aan_rois+thalamic_rois': 'AAN + Thalamic',
    'thalamic_rois+cortical_rois': 'Cortical + Thalamic',
}


def plot_group(group):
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


def main():
    for group in LABELS:
        plot_group(group)


if __name__ == '__main__':
    main()

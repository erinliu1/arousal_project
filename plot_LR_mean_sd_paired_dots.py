"""Paired-dot visualizations of LR mean+SD coefficients for every ROI combination."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from all_rois import aan_rois, cortical_rois, thalamic_rois

ROOT = Path('plots/LR/nested_LOPO,BP=nearest/features=mean_sd')


def plot_group(group, display_label):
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


def main():
    from plot_LR_mean_sd_coefficients import LABELS
    for group, label in LABELS.items():
        plot_group(group, label)


if __name__ == '__main__':
    main()

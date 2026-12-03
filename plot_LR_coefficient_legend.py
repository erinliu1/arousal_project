"""Export the paired-dot coefficient legend with a transparent background."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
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
    output = Path('plots/LR/nested_LOPO,BP=nearest/features=mean_sd/coefficients/paired_dots_legend.png')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, transparent=True, bbox_inches=bounds)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()

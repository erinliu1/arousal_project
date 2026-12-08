"""Summarize fixed all-ROI LOPO GRUs across segment lengths."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from bootstrap import NESTED_GRU_SEEDS, bootstrap_metrics, load_or_create_samples, load_predictions
from segment_lengths_sweep_fixed import CONFIGS, LENGTHS, prediction_folder


ROOT = Path("plots/segment_lengths")
KEYS = ["participant", "run", "segment_start_TR", "segment_end_TR_exclusive"]


def collect_nearest(allow_incomplete=False):
    rows = []
    for length in LENGTHS:
        segment = f"R(W=30,S=1,N_min=8,G_max=4):NR(T_min=20):Segment(TR={length},SW={length},BP=nearest)"
        metadata = pd.read_csv(Path("plots/segments_metadata") / segment / "all_segment_metadata.csv")
        identity = metadata.assign(label_binary=metadata.label.map({"responsive": 0, "non-responsive": 1}))
        identity = identity.set_index(KEYS).label_binary.sort_index()
        for model, config in CONFIGS.items():
            folder = prediction_folder(model, length)
            frames, participants, paths = load_predictions(folder, "lopo")
            expected = {f"SEED={seed}" for seed in NESTED_GRU_SEEDS} if len(config) == 2 else {folder.name}
            found = {p.parent.name for p in paths}
            if len(paths) != len(found) or not found <= expected or (found != expected and not allow_incomplete):
                raise ValueError(f"Unexpected prediction sets in {folder}")
            for frame in frames:
                labels = frame.set_index(KEYS).label_binary.sort_index()
                if not labels.astype(int).equals(identity):
                    raise ValueError(f"Predictions do not match nearest metadata in {folder}")
            samples, _ = load_or_create_samples(participants, 10000, 0)
            metrics = bootstrap_metrics(frames, participants, samples)
            recalls = np.mean([[frame.loc[frame.label_binary.eq(label), "prediction"].eq(label).mean()
                                for label in (0, 1)] for frame in frames], axis=0)
            intervals = {f"{metric}_ci_{bound}": value
                         for metric, key in zip(METRICS, ("spba", "responsive_recall", "nonresponsive_recall"))
                         for bound, value in zip(("2.5", "97.5"), np.percentile(metrics[key], [2.5, 97.5]))}
            rows.append({"BP": "nearest", "model": model, "configuration": (f"H{config[0]}, WD={config[1]:g}, dropout=0.2" if len(config) == 2 else f"C={config[0]:g}"),
                         "analysis": "lopo", "rois": "motion" if model == "LR_motion_only" else "all_rois", "segment_length": length, "segment_stride": length,
                         "n_model_runs": len(frames), "n_expected_runs": len(expected),
                         "n_responsive_segments": identity.eq(0).sum(),
                         "n_nonresponsive_segments": identity.eq(1).sum(),
                         "segment_pooled_balanced_accuracy": recalls.mean(),
                         "responsive_recall": recalls[0], "nonresponsive_recall": recalls[1],
                         **intervals,
                         "n_bootstrap": len(samples), "bootstrap_seed": 0})
    return pd.DataFrame(rows)


COLORS = {"GRU": "tab:green", "GRU_time_shuffle": "tab:blue", "GRU_time_shuffle_across_rois": "tab:cyan",
          "LR_mean_sd": "tab:purple", "LR_motion_only": "tab:orange"}
LABELS = {"GRU": "Ordered GRU", "GRU_time_shuffle": "GRU shuffled\nROI aligned",
          "GRU_time_shuffle_across_rois": "GRU shuffled\nROI misaligned",
          "LR_mean_sd": "LR (mean + SD)", "LR_motion_only": "LR (motion only)"}
GRU_MODELS = tuple(model for model in COLORS if model.startswith("GRU"))
METRICS = {
    "segment_pooled_balanced_accuracy": "Balanced Accuracy",
    "responsive_recall": "Responsive Recall",
    "nonresponsive_recall": "Nonresponsive Recall",
}


def plot_original_panels(results, models):
    """Plot LOPO means and participant-clustered 95% intervals by segment length."""
    available = set(results.loc[results.status.ne("missing"), "model"])
    with plt.rc_context({"font.size": 18, "axes.labelsize": 20, "xtick.labelsize": 16,
                         "ytick.labelsize": 16, "axes.linewidth": 1.4,
                         "xtick.major.width": 1.4, "ytick.major.width": 1.4}):
        fig, axes = plt.subplots(4, 1, figsize=(10.5, 11.2), sharex=True)
        fig.subplots_adjust(left=0.12, right=0.68, bottom=0.08, top=0.96, hspace=0.18)
        for row, (metric, title) in enumerate(METRICS.items()):
            ax = axes[row]
            for model in models:
                if model not in available:
                    continue
                selected = results.loc[results["model"].eq(model)].sort_values("segment_length")
                lengths, means = selected["segment_length"].to_numpy(), selected[metric].to_numpy()
                lower = selected[f"{metric}_ci_2.5"].to_numpy()
                upper = selected[f"{metric}_ci_97.5"].to_numpy()
                ax.plot(lengths, means, color=COLORS[model], linewidth=4,
                        marker="o", markersize=6, label=LABELS[model])
                ax.fill_between(lengths, lower, upper, color=COLORS[model], alpha=0.1, linewidth=0)
            panel_title = "Non-responsive Recall" if metric == "nonresponsive_recall" else title
            ax.set_title(panel_title, fontsize=18, pad=7)
            ax.set_ylabel("Balanced Accuracy" if row == 0 else "Recall")

            if row == 0:
                ax.set_ylabel("Balanced Accuracy")
                ax.set_ylim(0.4, 0.9)
                ax.set_yticks(np.arange(0.4, 0.91, 0.2))
                ax.axhline(0.5, color="0.35", linestyle=":", linewidth=1.8, zorder=0)
            else:
                ax.set_ylabel("Recall")
                if row == 1:
                    ax.set_ylim(0.4, 1)
                    ax.set_yticks(np.arange(0.4, 1.01, 0.2))
                else:
                    ax.set_ylim(0, 1)
                    ax.set_yticks(np.arange(0, 1.01, 0.2))
            ax.grid(which="both", alpha=0.22, linewidth=1)
            ax.spines[["top", "right"]].set_visible(False)

        count_ax = axes[3]
        counts = results.drop_duplicates("segment_length").sort_values("segment_length")
        lengths = counts["segment_length"].to_numpy()
        width = 3.5
        count_ax.bar(lengths - width / 2, counts["n_responsive_segments"], width,
                     color="#9ADF8C", edgecolor="black", linewidth=1, label="Responsive")
        count_ax.bar(lengths + width / 2, counts["n_nonresponsive_segments"], width,
                     color="pink", edgecolor="black", linewidth=1, label="Non-responsive")
        count_ax.set_title("Number of Segments", fontsize=18, pad=7)
        count_ax.set_ylabel("Segments")
        count_ax.grid(axis="y", alpha=0.22, linewidth=1)
        count_ax.spines[["top", "right"]].set_visible(False)
        count_ax.legend(loc="upper right", fontsize=13, frameon=True, edgecolor="0.8")
        axes[-1].set_xticks(list(LENGTHS))
        axes[-1].set_xlabel("Segment length (TRs)")
        for ax in axes[:-1]:
            ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        handles = [Line2D([], [], color=COLORS[model], linewidth=4, marker="o", markersize=6,
                          label=LABELS[model] + ("" if model in available else "\n(no sweep results)"),
                          alpha=1 if model in available else .4) for model in models]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.71, 0.5),
                   fontsize=16, handlelength=1.8, labelspacing=1.0, frameon=True,
                   facecolor="white", edgecolor="0.8", framealpha=1, borderpad=0.8)
    return fig, axes


def complete_table(results):
    """Include the requested model/length grid, leaving unavailable metrics empty."""
    results = results.loc[results.model.isin(COLORS)].copy()
    counts = results.drop_duplicates("segment_length").set_index("segment_length")
    index = pd.MultiIndex.from_product([COLORS, LENGTHS], names=["model", "segment_length"])
    table = results.set_index(["model", "segment_length"]).reindex(index).reset_index()
    table["status"] = np.where(table["segment_pooled_balanced_accuracy"].notna(), "available", "missing")
    if "n_expected_runs" in table:
        table.loc[table.status.eq("available") & table.n_model_runs.lt(table.n_expected_runs), "status"] = "partial"
    for column in ("BP", "analysis", "rois", "segment_stride", "n_responsive_segments", "n_nonresponsive_segments"):
        table[column] = table[column].fillna(table.segment_length.map(counts[column]))
    table["n_model_runs"] = table.n_model_runs.fillna(0).astype(int)
    return table


def save_figures(results, destination):
    alignment, = results.BP.unique()
    partial = results.status.eq("partial").any()
    for models, suffix in ((tuple(COLORS), ""), (GRU_MODELS, "_gru_only")):
        fig, axes = plot_original_panels(results, models)
        title = "Provisional (incomplete seed coverage)" if partial else ""
        fig.suptitle(title, y=.995)
        if suffix:
            for ax in axes[:3]:
                ax.set_ylim(.4, 1)
                ax.set_yticks(np.arange(.4, 1.01, .2))
        path = destination / f"all_rois_segment_sweep{suffix}.png"
        fig.savefig(path, dpi=250)
        plt.close(fig)
        print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--original-views", action="store_true", help="Build the preceding-cohort table and figures")
    mode.add_argument("--plot-only", type=Path, metavar="CSV", help="Regenerate both figures from a saved sweep")
    mode.add_argument("--allow-incomplete", action="store_true", help="Summarize available seeds in a provisional directory")
    args = parser.parse_args()
    if args.original_views:
        source = Path("archive4_Nov/plots/segment_lengths/all_rois_segment_sweep.csv")
        results = pd.read_csv(source).assign(BP="preceding")
        path = Path("plots/segment_lengths/BP=preceding/all_rois_segment_sweep.csv")
    elif args.plot_only:
        path = args.plot_only
        results = pd.read_csv(path)
    else:
        results = collect_nearest(allow_incomplete=args.allow_incomplete)
        destination = ROOT / "BP=nearest"
        if args.allow_incomplete:
            destination /= "provisional"
        path = destination / "all_rois_segment_sweep.csv"
    results = complete_table(results)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        results.to_csv(path, index=False)
    save_figures(results, path.parent)

def read_sweep_results(model):
    # look into plots/segment_lengths/BP=nearest/fixed/{model}
    model_dir = Path(f"plots/segment_lengths/BP=nearest/fixed/{model}")
    for TR_folder in model_dir.iterdir():
        TR = TR_folder.name.split('=')[-1]
        for seed_folder in TR_folder.iterdir():
            seed = seed_folder.name.split('=')[-1]
            predictions = pd.read_csv(seed_folder / 'lopo_predictions.csv')
            actual = predictions['label_binary'].to_numpy()
            pred = predictions['prediction'].to_numpy()
            
            return
    # look into each of the folders, which will be titled "TR=10", "TR=20", etc.
    # extract the numerical portion of the folder name, e.g. 10

if __name__ == "__main__":
    read_sweep_results('GRU')

"""Summarize nested LOPO segment sweeps with participant-bootstrap intervals."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from bootstrap import NESTED_GRU_SEEDS, bootstrap_metrics, load_or_create_samples
from segment_lengths_sweep_nested import LENGTHS


ROOT = Path("plots/segment_lengths/BP=nearest")
NESTED_ROOT = ROOT / "nested"
OUTPUT_DIR = NESTED_ROOT
KEYS = ["participant", "run", "segment_start_TR", "segment_end_TR_exclusive"]


def collect_nearest():
    rows = []
    for length in LENGTHS:
        segment = f"R(W=30,S=1,N_min=8,G_max=4):NR(T_min=20):Segment(TR={length},SW={length},BP=nearest)"
        metadata = pd.read_csv(Path("plots/segments_metadata") / segment / "all_segment_metadata.csv")
        identity = metadata.assign(label_binary=metadata.label.map({"responsive": 0, "non-responsive": 1}))
        identity = identity.set_index(KEYS).label_binary.sort_index()
        for model in COLORS:
            folder = NESTED_ROOT / model / f"TR={length}"
            is_gru = model.startswith("GRU")
            roi = "motion" if model == "LR_motion_only" else "all_rois"
            expected = ([folder / "outer_LOPO" / "all_rois" / f"seed={seed}" / "predictions.csv" for seed in NESTED_GRU_SEEDS]
                        if is_gru else [folder / "outer_LOPO" / roi / "predictions.csv"])
            paths = expected
            missing = [path for path in expected if not path.is_file()]
            if missing:
                raise FileNotFoundError(f"Missing nested LOPO predictions: {missing[0]}")
            if is_gru:
                found = {path.parent.name for path in folder.glob("outer_LOPO/all_rois/seed=*/predictions.csv")}
                if not found <= {path.parent.name for path in expected}:
                    raise ValueError(f"Unexpected nested model seeds in {folder}")
            frames = [pd.read_csv(path) for path in paths]
            participants = sorted(identity.index.get_level_values("participant").astype(str).unique())
            for frame, path in zip(frames, paths):
                required = set(KEYS) | {"label_binary", "prediction", "outer_held_out_participant"}
                if (not required.issubset(frame.columns) or frame.duplicated(KEYS).any()
                        or not frame[["label_binary", "prediction"]].isin([0, 1]).all().all()
                        or not frame.participant.eq(frame.outer_held_out_participant).all()):
                    raise ValueError(f"Invalid nested outer predictions: {path}")
                if is_gru and ("seed" not in frame or not frame.seed.eq(int(path.parent.name.split("=")[1])).all()):
                    raise ValueError(f"Seed mismatch: {path}")
                labels = frame.set_index(KEYS).label_binary.sort_index()
                if not labels.astype(int).equals(identity):
                    raise ValueError(f"Predictions do not match nearest metadata in {path}")
            samples, _ = load_or_create_samples(participants, 10000, 0)
            metrics = bootstrap_metrics(frames, participants, samples)
            config_columns = ["hidden", "WD"] if is_gru else ["C"]
            selected = None
            seed_rows = []
            for frame, path in zip(frames, paths):
                choices = frame[["outer_held_out_participant", *config_columns]].drop_duplicates()
                choices = choices.set_index("outer_held_out_participant").sort_index()
                if not choices.index.is_unique or not np.isfinite(choices.to_numpy()).all():
                    raise ValueError(f"Invalid selected configuration in {path}")
                if selected is None:
                    selected = choices
                elif not selected.equals(choices):
                    raise ValueError(f"Selected configurations differ across seeds in {path}")
                fold_path = path.with_name("fold_results.csv")
                folds = pd.read_csv(fold_path)
                correct = frame.prediction.eq(frame.label_binary)
                responsive = correct[frame.label_binary.eq(0)].mean()
                nonresponsive = correct[frame.label_binary.eq(1)].mean()
                seed_rows.append({
                    "seed": int(frame.seed.iloc[0]) if is_gru else None,
                    "pooled_train_accuracy": np.average(folds.train_accuracy, weights=folds.n_train_segments),
                    "pooled_test_accuracy": correct.mean(),
                    "participant_averaged_accuracy": correct.groupby(frame.participant).mean().mean(),
                    "responsive_recall": responsive,
                    "nonresponsive_recall": nonresponsive,
                    "segment_weighted_balanced_accuracy": (responsive + nonresponsive) / 2,
                })
            seed_summary = pd.DataFrame(seed_rows)
            recalls = seed_summary[["responsive_recall", "nonresponsive_recall"]].mean()
            bootstrap = {"n_bootstrap": len(samples), "bootstrap_seed": 0, "n_participants": len(participants),
                         ("n_model_seeds" if is_gru else "n_prediction_sets"): len(frames)}
            for metric, values in metrics.items():
                lower, upper = np.percentile(values, [2.5, 97.5])
                prefix = "" if metric == "spba" else f"{metric}_"
                bootstrap.update({f"bootstrap_mean_{metric}": values.mean(),
                                  f"{prefix}ci_2.5": lower, f"{prefix}ci_97.5": upper})
            evaluation = folder / "evaluation" / roi
            evaluation.mkdir(parents=True, exist_ok=True)
            model_metrics = seed_summary.drop(columns="seed")
            if is_gru:
                mean_std = model_metrics.agg(["mean", "std"]).rename_axis("statistic").reset_index()
                seed_summary.to_csv(evaluation / "seed_summary.csv", index=False)
                mean_std.to_csv(evaluation / "seed_mean_std.csv", index=False)
            else:
                model_metrics.to_csv(evaluation / "model_summary.csv", index=False)
            pd.DataFrame([bootstrap]).to_csv(evaluation / "bootstrap_ci.csv", index=False)
            intervals = {f"{metric}_ci_{bound}": value
                         for metric, key in zip(METRICS, ("spba", "responsive_recall", "nonresponsive_recall"))
                         for bound, value in zip(("2.5", "97.5"), np.percentile(metrics[key], [2.5, 97.5]))}
            rows.append({"BP": "nearest", "model": model, "configuration": json.dumps(selected.to_dict(orient="index"), sort_keys=True),
                         "analysis": "nested_lopo", "rois": "motion" if model == "LR_motion_only" else "all_rois", "segment_length": length, "segment_stride": length,
                         "n_model_runs": len(frames), "n_expected_runs": len(expected),
                         "n_responsive_segments": identity.eq(0).sum(),
                         "n_nonresponsive_segments": identity.eq(1).sum(),
                         "segment_pooled_balanced_accuracy": recalls.mean(),
                         "responsive_recall": recalls["responsive_recall"], "nonresponsive_recall": recalls["nonresponsive_recall"],
                         **intervals,
                         "n_bootstrap": len(samples), "bootstrap_seed": 0})
    if not rows:
        raise FileNotFoundError(f"No nested LOPO sweep predictions found under {NESTED_ROOT}")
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


def plot_original_panels(results, models, *, colors=COLORS, labels=LABELS):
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
                ax.plot(lengths, means, color=colors[model], linewidth=4,
                        marker="o", markersize=6, label=labels[model])
                ax.fill_between(lengths, lower, upper, color=colors[model], alpha=0.1, linewidth=0)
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
        handles = [Line2D([], [], color=colors[model], linewidth=4, marker="o", markersize=6,
                          label=labels[model] + ("" if model in available else "\n(no sweep results)"),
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
    for models, suffix in ((tuple(COLORS), ""), (GRU_MODELS, "_gru_only")):
        fig, axes = plot_original_panels(results, models)
        if suffix:
            for ax in axes[:3]:
                ax.set_ylim(.4, 1)
                ax.set_yticks(np.arange(.4, 1.01, .2))
        path = destination / f"all_rois_segment_sweep{suffix}.png"
        fig.savefig(path, dpi=250)
        plt.close(fig)
        print(f"Saved {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    results = complete_table(collect_nearest())
    destination = OUTPUT_DIR
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "all_rois_segment_sweep.csv"
    results.to_csv(path, index=False)
    print(f"Saved {path}")
    save_figures(results, destination)


if __name__ == "__main__":
    main()
"""Export summaries of the standardized coefficients from LR outer folds."""

from itertools import combinations, count
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from all_rois import aan_rois, cortical_rois, thalamic_rois


ROI_GROUPS = {
    roi: group
    for group, rois in (("aan", aan_rois), ("thalamus", thalamic_rois), ("cortical", cortical_rois))
    for roi in rois
}
MODEL_LABELS = {
    "LR_mean_sd": "Mean + SD",
    "LR_mean_sd_corr": "Mean + SD + correlations",
    "LR_corr": "Correlations only",
    "LR_binned_mean_sd": "Four-bin mean + SD",
    "LR_ordered": "Ordered",
    "LR_motion_only": "Motion only",
}
FEATURE_STYLES = {
    "mean": ("Mean", "#16546C"),
    "sd": ("SD", "#83541B"),
    "corr": ("Correlation", "#70489A"),
    "value": ("ROI value by TR", "#16546C"),
    "motion": ("Motion", "#16546C"),
}


def describe_features(model, rois, length, *, motion_features=()):
    """Describe each extracted feature in its exact estimator column order."""
    if model == "LR_motion_only":
        return [{"type": "motion", "roi": (), "feature": feature} for feature in motion_features]
    if model == "LR_ordered":
        return [{"type": "value", "roi": (roi,), "tr": tr}
                for tr in range(1, length + 1) for roi in rois]
    if model == "LR_binned_mean_sd":
        return [{"type": kind, "roi": (roi,), "bin": time_bin}
                for time_bin in range(1, 5) for kind in ("mean", "sd") for roi in rois]
    summaries = [{"type": kind, "roi": (roi,)} for kind in ("mean", "sd") for roi in rois]
    if model == "LR_mean_sd":
        return summaries
    pairs = [{"type": "corr", "roi": pair} for pair in combinations(rois, 2)]
    if model == "LR_corr":
        return pairs
    if model == "LR_mean_sd_corr":
        return summaries + pairs
    raise ValueError(f"Unknown LR model: {model}")


def stack_offsets(values, horizontal_gap, vertical_step):
    """Keep the x coordinates exact while separating adjacent marks vertically."""
    offsets = np.zeros(len(values))
    neighbors = []
    for index in np.argsort(values, kind="stable"):
        x = values[index]
        neighbors = [(other_x, level) for other_x, level in neighbors if x - other_x < horizontal_gap]
        occupied = {level for _, level in neighbors}
        for distance in count():
            levels = (0,) if distance == 0 else (distance, -distance)
            level = next((candidate for candidate in levels if candidate not in occupied), None)
            if level is not None:
                break
        neighbors.append((x, level))
        offsets[index] = vertical_step * level
    return offsets


def plot_coefficients(table, path, title, n_folds):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    by_type = {kind: values for kind, values in table.groupby("type", sort=False)}
    groups = [(kind, by_type[kind]) for kind in FEATURE_STYLES if kind in by_type]
    upper_x = 1.12 * table.mean_coeff.abs().max() or 0.1
    centers = 1.15 * np.arange(len(groups) - 1, -1, -1)
    fig = Figure(figsize=(10.4, 2.2 + 0.70 * len(groups)), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    fig.suptitle(title, fontsize=17, weight="bold")
    tick_labels, colors = [], []
    low_y, high_y = 0., float(centers.max())
    for center, (kind, features) in zip(centers, groups):
        label, color = FEATURE_STYLES[kind]
        values = features.mean_coeff.to_numpy()
        dense = len(values) > 100
        offsets = stack_offsets(values, 2 * upper_x * (0.0065 if dense else 0.009),
                                0.038 if dense else 0.064)
        positions = center + offsets
        low_y, high_y = min(low_y, positions.min()), max(high_y, positions.max())
        ax.axhline(center, color="#D7DEE4", lw=0.85, zorder=1)
        ax.scatter(values, positions, marker="x", s=12 if dense else 26, color=color,
                   linewidths=0.65 if dense else 0.9, alpha=0.76 if dense else 0.93, zorder=3)
        tick_labels.append(f"{label} ({len(values)})")
        colors.append(color)

    ax.axvline(0, color="#485661", ls=(0, (4, 3)), lw=1.2, zorder=2)
    ax.set_xlim(-upper_x, upper_x)
    ax.set_ylim(min(-0.5, low_y - 0.18), high_y + 0.57)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, symmetric=True))
    ax.set_yticks(centers, tick_labels)
    for tick, color in zip(ax.get_yticklabels(), colors):
        tick.set_color(color)
    ax.text(-0.48 * upper_x, high_y + 0.42, "Toward responsive", ha="center",
            fontsize=10, color="#485661")
    ax.text(0.48 * upper_x, high_y + 0.42, "Toward non-responsive", ha="center",
            fontsize=10, color="#485661")
    ax.set_xlabel(f"Mean coefficient on standardized features across {n_folds} outer folds", labelpad=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E8EDF1", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#A9B3BA")
    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", color="#A9B3BA", pad=5)
    fig.savefig(path, dpi=260, facecolor="white")


def save_coefficients(output, model, roi_label, features, fold_coefficients):
    coefficients = np.asarray(fold_coefficients, dtype=float)
    if (coefficients.ndim != 2 or not coefficients.shape[0] or not features
            or coefficients.shape[1] != len(features) or not np.isfinite(coefficients).all()):
        raise ValueError("Expected one finite coefficient per feature and outer fold")

    table = pd.DataFrame(features)
    table.insert(2, "group", table.roi.map(lambda rois: json.dumps([ROI_GROUPS[roi] for roi in rois])))
    table["roi"] = table.roi.map(json.dumps)
    table["positive_folds"] = (coefficients > 0).sum(axis=0)
    table["negative_folds"] = (coefficients < 0).sum(axis=0)
    table["mean_coeff"] = coefficients.mean(axis=0)
    table = table.sort_values("mean_coeff", key=np.abs, ascending=False, kind="stable")
    roi_titles = {"all_rois": "All ROIs", "aan_rois": "AAN",
                  "cortical_rois": "Cortical", "thalamic_rois": "Thalamic"}
    roi_title = " + ".join(roi_titles.get(name, name) for name in roi_label.split("+"))
    title = f"LR ({MODEL_LABELS[model]})"
    if model != "LR_motion_only":
        title += f" · {roi_title}"

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".coefficients-", dir=output) as temporary:
        temporary = Path(temporary)
        csv_path, png_path = temporary / "coefficients.csv", temporary / "coefficients.png"
        table.to_csv(csv_path, index=False)
        plot_coefficients(table, png_path, title, coefficients.shape[0])
        csv_path.replace(output / csv_path.name)
        png_path.replace(output / png_path.name)

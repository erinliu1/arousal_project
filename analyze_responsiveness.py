from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from analyze_non_responsiveness import get_participant_bp_intervals

RAW_DATA = Path('raw_data')


def plot_responsive_intervals_pooled(bp_TR_snap="nearest"):
    """Plot canonical merged responsive intervals pooled across each participant's runs."""
    from GRU import save_responsive_windows, save_responsive_intervals
    suffix = ",BP=nearest" if bp_TR_snap == "nearest" else ""
    source = Path("plots/responsiveness") / f"W=30,S=1,N_min=8,G_max=4{suffix}" / "responsive_intervals.csv"
    if not source.exists():
        windows, folder = save_responsive_windows(30, 1, 8, 4, bp_TR_snap)
        save_responsive_intervals(windows, folder)
    intervals = pd.read_csv(source)
    participants = sorted([p.name for p in RAW_DATA.iterdir() if p.is_dir()],
                          key=lambda name: int(name.split("_")[-1]))
    colors = dict(zip(participants, plt.cm.tab20(np.linspace(0, 1, len(participants)))))
    fig, ax = plt.subplots(figsize=(20, 6), layout="constrained")
    rng = np.random.default_rng(0)
    for i, participant in enumerate(participants):
        values = intervals.loc[intervals.participant.eq(participant), "duration_TRs"].to_numpy()
        ax.scatter(i + rng.uniform(-.18, .18, len(values)), values,
                   marker="o", s=110, color=colors[participant], alpha=.65, zorder=3)
    ax.set_xticks(range(len(participants)), [str(int(p.split("_")[-1])) for p in participants])
    ax.set_xlim(-.5, len(participants) - .5)
    for boundary in np.arange(.5, len(participants) - .5):
        ax.axvline(boundary, color=".75", linewidth=2, zorder=0)
    ax.set_xlabel("Participant", fontsize=30, labelpad=15)
    ax.set_ylabel("Interval duration (TRs)", fontsize=30, labelpad=15)
    ax.set_title("Responsive intervals", fontsize=34, pad=18)
    ax.tick_params(axis="both", labelsize=26, width=2.5, length=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.4, linewidth=1.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(2.5)
    destination = Path(f"plots/button_press_analysis,{bp_TR_snap}")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "responsive_intervals_by_participant.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved {output} ({len(intervals)} responsive intervals)")
    return output


def plot_responsive_intervals_by_run(bp_TR_snap="nearest"):
    """Plot canonical responsive intervals separately by run, retaining empty runs."""
    from GRU import get_run_inventory, save_responsive_windows, save_responsive_intervals
    suffix = ",BP=nearest" if bp_TR_snap == "nearest" else ""
    source = Path("plots/responsiveness") / f"W=30,S=1,N_min=8,G_max=4{suffix}" / "responsive_intervals.csv"
    if not source.exists():
        windows, folder = save_responsive_windows(30,1,8,4,bp_TR_snap)
        save_responsive_intervals(windows, folder)
    intervals = pd.read_csv(source)
    inventory = get_run_inventory()[["participant", "run"]].copy()
    inventory["participant_num"] = inventory.participant.str.split("_").str[-1].astype(int)
    inventory["run_num"] = inventory.run.str.extract(r"(\d+)")[0].astype(int)
    inventory = inventory.sort_values(["participant_num", "run_num"]).reset_index(drop=True)
    participants = inventory.participant.drop_duplicates().tolist()
    colors = dict(zip(participants, plt.cm.tab20(np.linspace(0, 1, len(participants)))))
    fig, ax = plt.subplots(figsize=(20, 6), layout="constrained")
    centers, labels = [], []
    for participant, runs in inventory.groupby("participant", sort=False):
        positions = runs.index.to_numpy()
        centers.append(positions.mean())
        labels.append(str(int(participant.split("_")[-1])))
        for position, row in runs.iterrows():
            for frame, marker, size in ((intervals, "o", 110),):
                values = frame.loc[frame.participant.eq(participant) & frame.run.eq(row.run), "duration_TRs"]
                ax.scatter(np.full(len(values), position), values, marker=marker, s=size,
                           color=colors[participant], alpha=.7, linewidths=2, zorder=3)
            if position != positions[-1]:
                ax.axvline(position + .5, color=".85", linewidth=1.3, zorder=0)
        if positions[-1] != len(inventory)-1:
            ax.axvline(positions[-1]+.5, color=".55", linewidth=2.5, zorder=0)
    ax.set_xticks(centers, labels)
    ax.set_xlim(-.5, len(inventory)-.5)
    ax.set_xlabel("Participant", fontsize=30, labelpad=15)
    ax.set_ylabel("Interval duration (TRs)", fontsize=26, labelpad=15)
    ax.set_title("Responsive intervals by participant and run", fontsize=34, pad=18)
    ax.tick_params(axis="both", labelsize=26, width=2.5, length=9)
    ax.tick_params(axis="x", labelsize=22)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.4, linewidth=1.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(2.5)
    destination = Path(f"plots/button_press_analysis,{bp_TR_snap}")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "responsive_intervals_by_participant_and_run.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved {output}: {len(intervals)} responsive intervals, {len(inventory)} run positions")
    return output



def get_interval_frequency_distribution(nonresponsive_threshold=20, bp_TR_snap="nearest"):
    """Within-participant frequency conditional on interval length <= threshold.

    Intervals are computed within runs then pooled; exactly 20 TRs is retained.
    """
    destination = Path(f"plots/button_press_analysis,{bp_TR_snap}")
    source = destination / "bp_intervals.csv"
    if not source.exists():
        from analyze_non_responsiveness import plot_pooled_bp_intervals
        plot_pooled_bp_intervals(bp_TR_snap, output_dir=destination)
    intervals = pd.read_csv(source)
    intervals = intervals.loc[intervals.interval.le(nonresponsive_threshold)]
    rows = []
    for participant, group in intervals.groupby("participant"):
        for k in range(1, nonresponsive_threshold + 1):
            rows.append(dict(participant=participant, interval=k,
                             fraction=float(group.interval.eq(k).mean())))
    result = pd.DataFrame(rows)
    result.to_csv(destination / f"interval_frequency_distribution_le{nonresponsive_threshold}.csv", index=False)
    return result


def plot_interval_frequency_distribution(nonresponsive_threshold=20, bp_TR_snap="nearest"):
    from analyze_non_responsiveness import plot_interval_frequency_distribution as plot_distribution
    # Reuse the same styling and numeric participant legend as the full distribution.
    destination = Path(f"plots/button_press_analysis,{bp_TR_snap}")
    get_interval_frequency_distribution(nonresponsive_threshold, bp_TR_snap)
    intervals = pd.read_csv(destination / "bp_intervals.csv")
    intervals = intervals.loc[intervals.interval.le(nonresponsive_threshold)]
    pooled = get_participant_bp_intervals(intervals)
    # A separate output directory avoids replacing the unfiltered distribution.
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        plot_distribution(pooled, max_interval=nonresponsive_threshold, output_dir=temporary,
                          title=f"Distribution of button press intervals ≤ {nonresponsive_threshold} TRs",
                          show=False)
        output = destination / f"interval_frequency_distribution_le{nonresponsive_threshold}.png"
        output.write_bytes((Path(temporary) / "interval_frequency_distribution.png").read_bytes())
    print(f"Saved {output}")
    return output

def summarize_interval_quantiles(nonresponsive_threshold=20, bp_TR_snap="nearest"):
    """After removing intervals at or above the non-response threshold,
    compute the median and selected upper quantiles.
    """
    destination = Path(f"plots/button_press_analysis,{bp_TR_snap}")
    if not (destination / "bp_intervals.csv").exists():
        from analyze_non_responsiveness import plot_pooled_bp_intervals
        plot_pooled_bp_intervals(bp_TR_snap)
    df = pd.read_csv(destination / "bp_intervals.csv")
    participant_df = get_participant_bp_intervals(df)
    rows = []
    for _, row in participant_df.iterrows():
        participant = row["participant"]
        intervals = np.asarray(row["intervals"])
        intervals = intervals[intervals <= nonresponsive_threshold]
        if len(intervals) == 0:
            continue
        rows.append({
            "participant": participant,
            "n_intervals": len(intervals),
            "median": np.quantile(intervals, 0.50),
            "q75": np.quantile(intervals, 0.75),
            "q90": np.quantile(intervals, 0.90),
            "q95": np.quantile(intervals, 0.95)
        })
    out_df = pd.DataFrame(rows)
    name = f"interval_quantiles_by_participant_le{nonresponsive_threshold}"
    out_df.to_csv(destination / f"{name}.csv", index=False)
    return out_df

def plot_interval_quantiles(nonresponsive_threshold=20, bp_TR_snap="nearest"):
    df = summarize_interval_quantiles(nonresponsive_threshold, bp_TR_snap)
    df['participant_num'] = df.participant.str.split('_').str[-1].astype(int)
    df = df.sort_values('participant_num')
    positions = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(16, 7), layout="constrained")
    ax.bar(positions, df.q90, label="90th percentile", alpha=.6, color="lightblue", zorder=2)
    ax.bar(positions, df['median'], label="Median", color="#2878A5", zorder=3)
    ax.set_xlabel("Participant", fontsize=24, labelpad=12)
    ax.set_ylabel("Button press interval length (TRs)", fontsize=24, labelpad=12)
    ax.set_xticks(positions, df.participant_num.astype(str))
    ax.tick_params(axis="both", labelsize=20, width=1.5, length=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.3, linewidth=1.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=18)
    if bp_TR_snap:
        ax.set_title(f"{bp_TR_snap.capitalize()} TR snapping: interval quantiles (≤{nonresponsive_threshold} TRs)",
                     fontsize=24, pad=16)
    destination = Path(f"plots/button_press_analysis,{bp_TR_snap}")
    name = f"interval_quantiles_by_participant_le{nonresponsive_threshold}"
    output = destination / f"{name}.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved {output}")
    return output

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-responsive-by-run", action="store_true")
    parser.add_argument("--plot-responsive-pooled", action="store_true")
    parser.add_argument("--plot-interval-frequency", action="store_true")
    parser.add_argument("--plot-interval-quantiles", action="store_true")
    parser.add_argument("--bp_TR_snap", choices=("nearest",), default="nearest")
    parser.add_argument("--max-interval", type=int, default=20)
    args = parser.parse_args()
    if not any([args.plot_responsive_by_run, args.plot_responsive_pooled,
                args.plot_interval_frequency, args.plot_interval_quantiles]):
        args.plot_responsive_by_run = args.plot_responsive_pooled = True
    if args.plot_responsive_by_run:
        plot_responsive_intervals_by_run(args.bp_TR_snap)
    if args.plot_responsive_pooled:
        plot_responsive_intervals_pooled(args.bp_TR_snap)
    if args.plot_interval_frequency:
        if args.max_interval < 1:
            parser.error("--max-interval must be positive")
        plot_interval_frequency_distribution(args.max_interval, args.bp_TR_snap)
    if args.plot_interval_quantiles:
        plot_interval_quantiles(args.max_interval, args.bp_TR_snap)

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

SAVE_PATH = Path('plots/button_press_analysis,nearest')
SAVE_PATH.mkdir(parents=True, exist_ok=True)

RAW_DATA = Path('raw_data')

def get_participant_bp_intervals(button_press_intervals_df):
    # pool across all participants, so each row represents one participant and a list of all their button press intervals across all runs in a list (columns = 'participant', 'intervals')
    return button_press_intervals_df.groupby('participant')['interval'].apply(list).reset_index().rename(columns={'interval': 'intervals'})

def get_participant_run_bp_intervals(button_press_intervals_df):
    # pool across all participants, so each row represents one participant and a list of all their button press intervals across all runs in a list (columns = 'participant', 'intervals')
    return button_press_intervals_df.groupby(['participant', 'run'])['interval'].apply(list).reset_index().rename(columns={'interval': 'intervals'})


def plot_nonresponsive_intervals_pooled(bp_TR_snap="nearest", threshold=20):
    """Pool bounded nonresponsive intervals across runs; circles only."""
    from GRU import save_nonresponsive_intervals
    suffix = ",BP=nearest" if bp_TR_snap == "nearest" else ""
    source = Path("plots/non_responsiveness") / f"T_min={threshold}{suffix}" / "non_responsive_intervals.csv"
    if not source.exists():
        save_nonresponsive_intervals(threshold, bp_TR_snap=bp_TR_snap)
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
    ax.set_title(f"Non-responsive intervals = button press intervals ≥ {threshold} TRs", fontsize=34, pad=18)
    ax.tick_params(axis="both", labelsize=26, width=2.5, length=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.4, linewidth=1.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(2.5)
    destination = Path(f"plots/button_press_analysis,{bp_TR_snap}")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "nonresponsive_intervals_by_participant.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved {output} ({len(intervals)} bounded intervals)")
    return output


def plot_nonresponsive_intervals_by_run(bp_TR_snap="nearest", threshold=20):
    """Run-separated counterpart of the pooled figure, including end/whole-run gaps."""
    from GRU import get_run_inventory, save_nonresponsive_intervals
    from matplotlib.lines import Line2D
    suffix = ",BP=nearest" if bp_TR_snap == "nearest" else ""
    source = Path("plots/non_responsiveness") / f"T_min={threshold}{suffix}"
    filenames = ("non_responsive_intervals.csv", "non_responsive_end_intervals.csv",
                 "non_responsive_whole_runs.csv")
    if any(not (source / name).exists() for name in filenames):
        save_nonresponsive_intervals(threshold, bp_TR_snap=bp_TR_snap)
    bounded, ends, whole = [pd.read_csv(source / name) for name in filenames]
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
            for frame, marker, size in ((bounded, "o", 110), (ends, "x", 130), (whole, "*", 260)):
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
    ax.set_title(f"Non-responsive intervals ≥ {threshold} TRs by participant and run", fontsize=34, pad=18)
    ax.tick_params(axis="both", labelsize=26, width=2.5, length=9)
    ax.tick_params(axis="x", labelsize=22)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.4, linewidth=1.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(2.5)
    handles = [Line2D([], [], linestyle="none", marker=m, color=".35", markersize=size,
                      markeredgewidth=2, label=label)
               for m,size,label in (("o",9,"Between button presses"),
                                    ("x",10,"Last press to run end"),
                                    ("*",14,"No presses (whole run)"))]
    ax.legend(handles=handles, fontsize=14, loc="upper left", ncol=1, framealpha=.9)
    destination = Path(f"plots/button_press_analysis,{bp_TR_snap}")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "nonresponsive_intervals_by_participant_and_run.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved {output}: {len(bounded)} bounded, {len(ends)} end intervals, "
          f"{len(whole)} whole runs, {len(inventory)} run positions")
    return output


def plot_hazard_and_persistence(bp_TR_snap="nearest"):
    """Regenerate all four summaries from unfiltered within-run BP intervals."""
    global SAVE_PATH
    destination = Path(f"plots/button_press_analysis,{bp_TR_snap}")
    if not (destination / "bp_intervals.csv").exists():
        plot_pooled_bp_intervals(bp_TR_snap)
    intervals = pd.read_csv(destination / "bp_intervals.csv")
    pooled = get_participant_bp_intervals(intervals)
    previous = SAVE_PATH
    try:
        SAVE_PATH = destination
        plot_all_participant_hazards(pooled, max_interval=50, min_at_risk=20)
        plot_participant_contributions(pooled, max_interval=50, min_at_risk=20)
        plot_hazard_summary(pooled, max_interval=50, min_at_risk=20)
        plot_persistence_summary(pooled, plot_future_TRs=[10], min_at_risk=20)
    finally:
        SAVE_PATH = previous
    print(f"Saved hazard and persistence plots to {destination}")


#### PARTICIPANT-WISE INTERVAL FREQUENCY DISTRIBUTION: COUNT FRACTION OF INTERVALS OF LENGTH 1, 2, ..., K TRs #####

def get_interval_frequency_distribution(participant_bp_intervals, max_interval=15, output_dir=None):
    # for each participant, calculate the fraction of intervals that are equal to 1, 2, ..., max_interval. Return a dataframe with columns = 'participant', 'interval', 'fraction'
    
    interval_lengths = np.arange(1, max_interval + 1)

    rows = []

    for _, row in participant_bp_intervals.iterrows():
        participant = row["participant"]
        intervals = np.asarray(row["intervals"])

        for k in interval_lengths:
            fraction = np.mean(intervals == k)
            rows.append({
                "participant": participant,
                "interval": k,
                "fraction": fraction
            })
    df = pd.DataFrame(rows)
    destination = SAVE_PATH if output_dir is None else Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination / 'interval_frequency_distribution.csv', index=False)
    return df

def plot_interval_frequency_distribution(participant_bp_intervals, max_interval=15, output_dir=None, title=None, show=True):
    df = get_interval_frequency_distribution(participant_bp_intervals, max_interval=max_interval, output_dir=output_dir)

    participants = df['participant'].unique()
    colors = plt.cm.tab20(np.linspace(0, 1, len(participants)))
    participant_colors = dict(zip(participants, colors))

    fig, ax = plt.subplots(figsize=(8, 4))

    for participant, group in df.groupby("participant"):
        ax.plot(
            group["interval"],
            group["fraction"],
            marker="o",
            alpha=0.7,
            color=participant_colors[participant],
            label=str(int(str(participant).removeprefix("AAN_")))
        )

    ax.set_xlabel("Button press interval length (TRs)")
    ax.set_ylabel("Fraction of intervals of this length")
    ax.set_xticks(np.arange(1, max_interval + 1))

    ax.legend(
        loc="upper right",
        ncol=2,
    )
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if title:
        ax.set_title(title, fontsize=10)
        fig.tight_layout()
    destination = SAVE_PATH if output_dir is None else Path(output_dir)
    output = destination / 'interval_frequency_distribution.png'
    plt.savefig(output, dpi=300)
    if show:
        plt.show()
    plt.close()
    return output

def plot_pooled_bp_intervals(bp_TR_snap="nearest", output_dir=None, max_interval=20):
    """Plot within-run inter-press gaps pooled across runs for each participant.

    Match GRU snapping: deduplicate occupied TRs, discard out-of-run indices.
    End-of-run gaps and runs without two presses are not inter-press intervals.
    Neither responsiveness nor motion filters are applied to this distribution.
    """
    from bp_processing import load_bp_TRs

    destination = (Path(f"plots/button_press_analysis,{bp_TR_snap}")
                   if output_dir is None else Path(output_dir))
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_dir in sorted(RAW_DATA.glob("*/run*")):
        if not run_dir.is_dir() or not (run_dir / "time_vector.npy").exists():
            continue
        n_trs = len(np.load(run_dir / "time_vector.npy"))
        presses = np.unique(load_bp_TRs(run_dir, bp_TR_snap))
        presses = presses[(presses >= 0) & (presses < n_trs)]
        for start, end in zip(presses[:-1], presses[1:]):
            rows.append(dict(participant=run_dir.parent.name, run=run_dir.name,
                             start_TR=int(start), end_TR=int(end), interval=int(end - start)))
    intervals = pd.DataFrame(rows)
    if intervals.empty:
        raise ValueError("No inter-press intervals found")
    intervals.to_csv(destination / "bp_intervals.csv", index=False)
    pooled = get_participant_bp_intervals(intervals)
    pooled["order"] = pooled.participant.str.extract(r"(\d+)$", expand=False).astype(int)
    pooled = pooled.sort_values("order").drop(columns="order").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(18, 10), layout="constrained")
    rng = np.random.default_rng(0)
    colors = plt.cm.tab20(np.linspace(0, 1, len(pooled)))
    for i, row in pooled.iterrows():
        values = np.asarray(row.intervals)
        ax.scatter(i + rng.uniform(-.22, .22, len(values)), values,
                   s=18, alpha=.3, color=colors[i], rasterized=True, zorder=2)
    ax.axhline(20, linestyle="--", color=".4", linewidth=2, label="20 TRs", zorder=1)
    ax.set_yscale("log")
    maximum = max(max(values) for values in pooled.intervals)
    ticks = [value for value in (1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
             if value <= maximum]
    ax.set_yticks(ticks, [str(value) for value in ticks])
    ax.tick_params(axis="y", which="minor", labelleft=False)
    participant_numbers = pooled.participant.str.extract(r"(\d+)$", expand=False).astype(int)
    ax.set_xticks(range(len(pooled)), participant_numbers.astype(str))
    ax.set_xlim(-.5, len(pooled) - .5)
    ax.set_xlabel("Participant", fontsize=26, labelpad=16)
    ax.set_ylabel("Button press interval length (TRs)", fontsize=26, labelpad=16)
    ax.set_title(f"Button-press intervals — {bp_TR_snap} TR snapping", fontsize=28, pad=20)
    ax.tick_params(axis="both", which="major", labelsize=22, width=2, length=8)
    ax.tick_params(axis="y", which="minor", width=1.5, length=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=".8", linewidth=1.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(2)
    ax.legend(fontsize=20)
    scatter_path = destination / "bp_intervals_by_participant.png"
    fig.savefig(scatter_path, dpi=200)
    plt.close(fig)
    frequency_path = plot_interval_frequency_distribution(
        pooled, max_interval=max_interval, output_dir=destination,
        title=f"Inter-press interval frequency — {bp_TR_snap} TR snapping", show=False)
    print(f"Saved {scatter_path} and {frequency_path}")
    return intervals, scatter_path, frequency_path


#### HAZARD: PROBABILITY THAT AN INTERVAL ENDS AT EXACTLY k TRs GIVEN THAT IT HAS ALREADY LASTED ≥ k TRs #####

def get_press_hazard(intervals, max_interval=50):
    intervals = np.asarray(intervals)

    rows = []

    for k in range(1, max_interval + 1):

        # Intervals that have lasted at least k TRs
        n_at_risk = np.sum(intervals >= k)

        if n_at_risk == 0:
            break

        # Intervals that end exactly at k TRs
        n_end = np.sum(intervals == k)

        hazard = n_end / n_at_risk

        rows.append({
            "TR": k,
            "n_at_risk": n_at_risk,
            "n_end": n_end,
            "hazard": hazard
        })

    return pd.DataFrame(rows)

def plot_hazard(participant_bp_intervals, participant, max_interval=50):
    row = participant_bp_intervals[
        participant_bp_intervals["participant"] == participant
    ].iloc[0]

    hazard_df = get_press_hazard(row["intervals"], max_interval=max_interval)

    hazard_df = hazard_df[hazard_df["n_at_risk"] >= 20]

    plt.figure(figsize=(8, 5))

    plt.plot(
        hazard_df["TR"],
        hazard_df["hazard"],
        marker="o"
    )
    plt.title(participant)
    plt.xlabel("TRs since previous button press")
    plt.ylabel("Probability of button press at this TR")
    plt.ylim(0, 1)

    plt.tight_layout()
    plt.show()
    plt.savefig(SAVE_PATH / f'hazard_{participant}.png', dpi=300)
    plt.close()

def plot_all_participant_hazards(participant_bp_intervals, max_interval=50, min_at_risk=20):
    fig, ax = plt.subplots(figsize=(8, 4))
    participants = sorted(participant_bp_intervals["participant"].unique())
    participant_colors = dict(zip(participants, plt.cm.tab20(np.linspace(0, 1, len(participants)))))

    for _, row in participant_bp_intervals.iterrows():
        participant = row["participant"]

        hazard_df = get_press_hazard(row["intervals"], max_interval=max_interval)

        hazard_df = hazard_df[hazard_df["n_at_risk"] >= min_at_risk]

        ax.plot(
            hazard_df["TR"],
            hazard_df["hazard"],
            marker=None,
            alpha=0.5,
            label=str(int(str(participant).removeprefix("AAN_"))),
            color=participant_colors[participant],
            linewidth=2
        )

    ax.set_xlabel("k = # of TRs")
    ax.set_ylabel("hazard")
    ax.set_title("hazard = P( length of interval is exactly k TRs | length of interval ≥ k TRs )",
                 fontsize=9)
    ax.set_ylim(0, 1)
    
    ax.legend(
        loc="upper right",
        ncol=2
    )
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
    plt.savefig(SAVE_PATH / 'hazard_all_participants.png', dpi=300)
    plt.close()

def get_all_participant_hazards(participant_bp_intervals, max_interval=50, min_at_risk=20):
    dfs = []

    for _, row in participant_bp_intervals.iterrows():
        hazard_df = get_press_hazard(row["intervals"], max_interval=max_interval)

        hazard_df["participant"] = row["participant"]

        hazard_df = hazard_df[hazard_df["n_at_risk"] >= min_at_risk] # only include TRs where at least min_at_risk intervals are available

        dfs.append(hazard_df)

    return pd.concat(dfs, ignore_index=True)

def summarize_hazards(participant_bp_intervals, max_interval=50, min_at_risk=20):
    hazard_all = get_all_participant_hazards(participant_bp_intervals, max_interval=max_interval, min_at_risk=min_at_risk)
    hazard_summary = (
        hazard_all
        .groupby("TR")["hazard"]
        .agg(
            median="median",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
            n_participants="count"
        )
        .reset_index()
    )
    hazard_summary.to_csv(SAVE_PATH / 'hazard_summary.csv', index=False)
    return hazard_summary

def plot_hazard_summary(participant_bp_intervals, max_interval=50, min_at_risk=20):
    hazard_summary = summarize_hazards(participant_bp_intervals, max_interval=max_interval, min_at_risk=min_at_risk)
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(
        hazard_summary["TR"],
        hazard_summary["median"],
        marker="o",
        label="Median across participants",
        color="red"
    )

    ax.fill_between(
        hazard_summary["TR"],
        hazard_summary["q25"],
        hazard_summary["q75"],
        alpha=0.2,
        label="25th–75th percentile",
        color="red"
    )

    ax.set_xlabel("k = # of TRs")
    ax.set_ylabel("hazard")
    ax.set_title("hazard = P( length of interval is exactly k TRs | length of interval ≥ k TRs )",
                 fontsize=9)
    ax.set_ylim(0, 1)

    ax.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(SAVE_PATH / 'hazard_summary.png', dpi=300)
    plt.close()

def plot_participant_contributions(participant_bp_intervals, max_interval=50, min_at_risk=20):
    hazard_summary = summarize_hazards(participant_bp_intervals, max_interval=max_interval, min_at_risk=min_at_risk)

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(
        hazard_summary["TR"],
        hazard_summary["n_participants"],
        marker="o"
    )

    ax.set_xlabel("k = # of TRs")
    ax.set_ylabel("# of participants with at least\n20 intervals of length ≥ k TRs")
    ax.set_axisbelow(True)
    ax.grid(axis="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(SAVE_PATH / 'hazard_participant_contributions.png', dpi=300)
    plt.close()

#### PERSISTENCE: PROBABILITY THAT AN INTERVAL CONTINUES FOR ≥ L TRs GIVEN THAT IT HAS ALREADY LASTED ≥ k TRs #####
def get_gap_persistence(intervals, future_TRs=5):
    intervals = np.asarray(intervals)
    thresholds=np.arange(1, 41)
    
    rows = []
    for T in thresholds:
        n_at_risk = np.sum(intervals >= T)

        if n_at_risk == 0:
            continue

        n_persist = np.sum(intervals >= T + future_TRs)

        rows.append({
            "threshold": T,
            "n_at_risk": n_at_risk,
            "p_persist": n_persist / n_at_risk
        })

    return pd.DataFrame(rows)

def get_all_participant_persistence(participant_bp_intervals, future_TRs=5, min_at_risk=20):
    dfs = []
    for _, row in participant_bp_intervals.iterrows():
        df = get_gap_persistence(row["intervals"], future_TRs=future_TRs)

        df["participant"] = row["participant"]

        df = df[df["n_at_risk"] >= min_at_risk] # only include thresholds where at least min_at_risk intervals are available

        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def get_participant_balanced_persistence_summary(participant_bp_intervals, future_TRs=5, min_at_risk=20):
    persistence_all = get_all_participant_persistence(participant_bp_intervals, future_TRs=future_TRs, min_at_risk=min_at_risk)
    persistence_summary = (
        persistence_all
        .groupby("threshold")["p_persist"]
        .agg(
            median="median",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
            n_participants="count"
        )
        .reset_index()
    )
    persistence_summary.to_csv(SAVE_PATH / f'persistence_summary_L{future_TRs}.csv', index=False)
    return persistence_summary

def plot_persistence_summary(participant_bp_intervals, plot_future_TRs=(10,), min_at_risk=20):
    colors = ['green', 'orange'] # add more colors here
    fig, ax = plt.subplots(figsize=(8, 4))
    for future_TRs in plot_future_TRs:
        persistence_summary = get_participant_balanced_persistence_summary(participant_bp_intervals, future_TRs=future_TRs, min_at_risk=min_at_risk)
        ax.plot(
            persistence_summary["threshold"],
            persistence_summary["median"],
            marker="o",
            label="Median across participants" if len(plot_future_TRs) == 1 else f"Median across participants (L={future_TRs})",
            color="orange" if future_TRs == 10 else colors[plot_future_TRs.index(future_TRs) % len(colors)]
        )

        ax.fill_between(
            persistence_summary["threshold"],
            persistence_summary["q25"],
            persistence_summary["q75"],
            alpha=0.2,
            label="25th–75th percentile",
            color="orange" if future_TRs == 10 else colors[plot_future_TRs.index(future_TRs) % len(colors)]
        )
    ax.axhline(0.7, linestyle='--', color='grey', linewidth=1, alpha=0.7, label='70% persistence threshold')
    ax.legend(loc='lower right')
    ax.set_xlabel("k = # of TRs")
    ax.set_ylabel("persistence")
    horizon = str(plot_future_TRs[0]) if len(plot_future_TRs) == 1 else "L"
    ax.set_title(f"persistence = P( interval continues for ≥ {horizon} TRs | length of interval ≥ k TRs )",
                 fontsize=9)
    ax.set_ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(SAVE_PATH / f'persistence_summary.png', dpi=300)
    plt.close()

##### THRESHOLD SENSITIVITY: COUNT SURVIVING INTERVALS AND PARTICIPANTS/RUNS WITH ≥1 SURVIVING INTERVAL #####

def get_threshold_sensitivity_summary(participant_run_bp_intervals, thresholds=[15, 20, 25, 30]):
    rows = []

    for threshold in thresholds:

        n_events = 0
        participants_with_events = set()
        runs_with_events = set()

        events_per_run = []
        events_per_participant = {}

        for _, row in participant_run_bp_intervals.iterrows():

            participant = row["participant"]
            run = row["run"]
            intervals = np.asarray(row["intervals"])

            # Number of gaps in this run that meet the threshold
            n_qualifying = np.sum(intervals >= threshold)

            events_per_run.append(n_qualifying)

            if participant not in events_per_participant:
                events_per_participant[participant] = 0

            events_per_participant[participant] += n_qualifying

            if n_qualifying > 0:
                n_events += n_qualifying
                participants_with_events.add(participant)
                runs_with_events.add((participant, run))

        rows.append({
            "threshold": threshold,

            # overall event count
            "n_events": n_events,

            # sample retained
            "n_participants": len(participants_with_events),
            "n_runs": len(runs_with_events),

            # event counts across ALL participants/runs
            "median_events_per_participant": np.median(list(events_per_participant.values())),

            "median_events_per_run": np.median(events_per_run),

            # among only those contributing ≥1 event
            "median_events_per_contributing_participant":
                np.median([
                    n for n in events_per_participant.values()
                    if n > 0
                ]),

            "median_events_per_contributing_run":
                np.median([
                    n for n in events_per_run
                    if n > 0
                ])
        })
    df = pd.DataFrame(rows)
    df.to_csv(SAVE_PATH / 'threshold_sensitivity_summary.csv', index=False)
    return df
    
def get_participant_threshold_counts(participant_run_bp_intervals, thresholds=[15, 20, 25, 30]):
    rows = []
    for participant, group in participant_run_bp_intervals.groupby("participant"):
        all_intervals = np.concatenate(group["intervals"].apply(np.asarray).to_list())
        row = {
            "participant": participant
        }
        for threshold in thresholds:
            row[f"T{threshold}"] = np.sum(all_intervals >= threshold)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(SAVE_PATH / 'threshold_sensitivity_participant_counts.csv', index=False)
    return df

def get_run_threshold_counts(participant_run_bp_intervals, thresholds=[15, 20, 25, 30]):
    rows = []
    for _, row in participant_run_bp_intervals.iterrows():
        intervals = np.asarray(row["intervals"])
        result = {
            "participant": row["participant"],
            "run": row["run"]
        }
        for threshold in thresholds:
            result[f"T{threshold}"] = np.sum(intervals >= threshold)
        rows.append(result)
    df = pd.DataFrame(rows)
    df.to_csv(SAVE_PATH / 'threshold_sensitivity_run_counts.csv', index=False)
    return df

def get_run_threshold_fractions(participant_run_bp_intervals, thresholds=[15, 20, 25, 30]):
    rows = []
    for _, row in participant_run_bp_intervals.iterrows():
        intervals = np.asarray(row["intervals"])
        result = {
            "participant": row["participant"],
            "run": row["run"],
            "n_intervals": len(intervals)
        }
        for threshold in thresholds:
            result[f"T{threshold}_count"] = np.sum(intervals >= threshold)
            result[f"T{threshold}_fraction"] = np.mean(intervals >= threshold)
        rows.append(result)
    df = pd.DataFrame(rows)
    df.to_csv(SAVE_PATH / 'threshold_sensitivity_run_fractions.csv', index=False)
    return df

def plot_total_events_vs_threshold(sensitivity_summary):
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(sensitivity_summary["threshold"], sensitivity_summary["n_events"], marker="o", color="blue")
    for x, y in zip(sensitivity_summary["threshold"], sensitivity_summary["n_events"]):
        ax.annotate(
            f"{y}",
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center"
        )

    ax.set_xlabel("Non-response threshold (TRs)")
    ax.set_ylabel("Number of qualifying intervals")
    ax.set_xticks([15, 20, 25, 30])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    plt.savefig(SAVE_PATH / f'threshold_sensitivity_total_events.png', dpi=300)
    plt.show()

def plot_participant_counts_vs_threshold(sensitivity_summary):
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(sensitivity_summary["threshold"], sensitivity_summary["n_participants"], marker="o", color="orange")
    for x, y in zip(sensitivity_summary["threshold"], sensitivity_summary["n_participants"]):
        ax.annotate(
            f"{y}",
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center"
        )
    ax.set_xlabel("Non-response threshold (TRs)")
    ax.set_ylabel("Participants with ≥1 event")
    ax.set_xticks([15, 20, 25, 30])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    plt.savefig(SAVE_PATH / f'threshold_sensitivity_participant_counts.png', dpi=300)
    plt.show()
    plt.close()

def plot_run_counts_vs_threshold(sensitivity_summary):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(sensitivity_summary["threshold"], sensitivity_summary["n_runs"], marker="o")
    for x, y in zip(sensitivity_summary["threshold"], sensitivity_summary["n_runs"]):
        ax.annotate(
            f"{y}",
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center"
        )
    ax.set_xlabel("Non-response threshold (TRs)")
    ax.set_ylabel("Runs with ≥1 event")
    ax.set_xticks([15, 20, 25, 30])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    plt.savefig(SAVE_PATH / f'threshold_sensitivity_run_counts.png', dpi=300)
    plt.show()
    plt.close()

def get_all_participants():
    return  pd.DataFrame({
        "participant": [
            path.name
            for path in RAW_DATA.iterdir()
            if path.is_dir()
        ]
    })

def get_participant_colors():
    participants = sorted(
        [
            path.name
            for path in RAW_DATA.iterdir()
            if path.is_dir()
        ],
        key=lambda participant: int(participant.split("_")[-1])
    )

    colors = plt.cm.tab20(np.linspace(0, 1, len(participants)))
    return dict(zip(participants, colors))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Participant-pooled button-press interval plots")
    parser.add_argument("--plot-bp-intervals", action="store_true")
    parser.add_argument("--plot-hazard-persistence", action="store_true")
    parser.add_argument("--plot-nonresponsive-by-run", action="store_true")
    parser.add_argument("--plot-nonresponsive-pooled", action="store_true")
    parser.add_argument("--bp_TR_snap", choices=("nearest",), default="nearest")
    parser.add_argument("--threshold-sensitivity", action="store_true")
    parser.add_argument("--max-interval", type=int, default=20)
    args = parser.parse_args()
    if not any([args.plot_bp_intervals, args.plot_hazard_persistence, args.plot_nonresponsive_by_run,
                args.plot_nonresponsive_pooled, args.threshold_sensitivity]):
        args.plot_nonresponsive_by_run = args.plot_nonresponsive_pooled = True
    if args.plot_bp_intervals:
        if args.max_interval < 1:
            parser.error("--max-interval must be positive")
        plot_pooled_bp_intervals(args.bp_TR_snap, max_interval=args.max_interval)

    if args.plot_hazard_persistence:
        plot_hazard_and_persistence(args.bp_TR_snap)

    if args.plot_nonresponsive_by_run:
        plot_nonresponsive_intervals_by_run(args.bp_TR_snap)

    if args.plot_nonresponsive_pooled:
        plot_nonresponsive_intervals_pooled(args.bp_TR_snap)

    if args.threshold_sensitivity:
        source = SAVE_PATH / "bp_intervals.csv"
        if not source.exists():
            plot_pooled_bp_intervals()
        grouped = get_participant_run_bp_intervals(pd.read_csv(source))
        summary = get_threshold_sensitivity_summary(grouped)
        get_participant_threshold_counts(grouped)
        get_run_threshold_counts(grouped)
        get_run_threshold_fractions(grouped)
        plot_total_events_vs_threshold(summary)
        plot_participant_counts_vs_threshold(summary)
        plot_run_counts_vs_threshold(summary)

"""Classify what follows each bounded non-responsive interval in the nearest cohort."""

from pathlib import Path

import numpy as np
import pandas as pd

from bp_processing import load_bp_TRs


def main():
    root = Path("plots")
    responsive = pd.read_csv(root / "responsiveness/W=30,S=1,N_min=8,G_max=4,BP=nearest/responsive_intervals.csv")
    nr_root = root / "non_responsiveness/T_min=20,BP=nearest"
    bounded = pd.read_csv(nr_root / "non_responsive_intervals.csv")
    tails = pd.read_csv(nr_root / "non_responsive_end_intervals.csv")
    keys = ["participant", "run"]
    intervals = pd.concat([responsive.assign(regime="R"), bounded.assign(regime="NR"),
                           tails.assign(regime="NR")]).sort_values([*keys, "start_TR", "regime"],
                                                                   ascending=[True, True, True, False])
    groups = intervals.groupby(keys)
    rows = []
    for (participant, run), source in bounded.groupby(keys):
        run_dir = Path("raw_data") / participant / run
        presses = load_bp_TRs(run_dir)
        run_end = len(np.load(run_dir / "time_vector.npy"))
        candidates = groups.get_group((participant, run))
        for interval in source.itertuples(index=False):
            end = interval.end_TR
            if interval.duration_TRs < 20 or end not in presses:
                raise ValueError(f"Invalid bounded NR interval in {participant} {run}: {end}")
            covering = candidates.loc[candidates.regime.eq("R") & candidates.start_TR.le(end) & candidates.end_TR.gt(end)]
            following = covering if not covering.empty else candidates.loc[candidates.start_TR.ge(end)]
            if following.empty:
                regime, start, stop = "run_end", run_end, run_end
            else:
                next_interval = following.iloc[0]
                regime, start, stop = next_interval.regime, next_interval.start_TR, next_interval.end_TR
            gap = max(0, start - end)
            transition = f"NR_to_unlabeled_to_{regime}" if gap else f"NR_to_{regime}"
            rows.append(dict(participant=participant, run=run, BP="nearest", transition=transition,
                             nonresponsive_start_TR=interval.start_TR, nonresponsive_end_TR_exclusive=end,
                             nonresponsive_duration_TRs=interval.duration_TRs, unlabeled_duration_TRs=gap,
                             next_regime=regime, next_interval_start_TR=start, next_interval_end_TR_exclusive=stop))
    output = Path("plots/arousal_transition_exploration")
    output.mkdir(parents=True, exist_ok=True)
    transitions = pd.DataFrame(rows)
    transitions.to_csv(output / "all_bounded_NR_transitions.csv", index=False)
    counts = transitions.groupby("transition").size().rename("n_intervals")
    counts.to_csv(output / "bounded_NR_transition_counts.csv")
    print(counts.to_string())


if __name__ == "__main__":
    main()

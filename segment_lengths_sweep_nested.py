"""Nested all-ROI LOPO for one model/segment-length/seed combination.

Outer evaluation uses HD/WD selected by mean inner balanced accuracy
across all ten seeds. Ties prefer smaller hidden size, then smaller WD.
Shuffles are seed-matched and fixed across configurations and folds.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from bootstrap import NESTED_GRU_SEEDS, format_rate

MODELS = ("GRU", "GRU_time_shuffle", "GRU_time_shuffle_across_rois")
LENGTHS = tuple(range(10, 61, 10))
HIDDEN_SIZES = (16, 32, 64)
WEIGHT_DECAYS = (.01, .003, .001)
CONFIGS = tuple((hidden, wd) for hidden in HIDDEN_SIZES for wd in WEIGHT_DECAYS)
PARTICIPANTS = tuple(f"AAN_{i:02d}" for i in range(1, 22) if i != 13)
ROOT = Path("plots/segment_lengths/BP=nearest/nested")
TASKS = tuple((model, length, seed) for model in MODELS for length in LENGTHS
              for seed in NESTED_GRU_SEEDS)


def task_root(model, length):
    return ROOT / model / f"TR={length}"


def inner_folder(model, length, outer):
    return task_root(model, length) / "inner_LOPO" / outer / "all_rois"


def checkpoint(model, length, outer, hidden, wd, seed):
    return inner_folder(model, length, outer) / f"hidden={hidden},WD={format_rate(wd)}" / f"seed={seed}.csv"


def prediction_folder(model, length, seed):
    return task_root(model, length) / "outer_LOPO" / "all_rois" / f"seed={seed}"


def read_score(path, identity):
    import pandas as pd

    frame = pd.read_csv(path)
    if len(frame) != 1:
        raise ValueError(f"Expected one row: {path}")
    row = frame.iloc[0]
    if (any(row[key] != value for key, value in identity.items())
            or not 0 <= row.segment_pooled_balanced_accuracy <= 1
            or not row.n_validation_segments > 0):
        raise ValueError(f"Invalid inner result: {path}")
    return row


def audit(migrate=False):
    import pandas as pd

    missing = []
    for model in MODELS:
        for length in LENGTHS:
            if migrate:
                for stage_folder in ("outer_LOPO", "evaluation"):
                    (task_root(model, length) / stage_folder / "all_rois").mkdir(parents=True, exist_ok=True)
            for outer in PARTICIPANTS:
                scores = []
                counts = set()
                for hidden, wd in CONFIGS:
                    for seed in NESTED_GRU_SEEDS:
                        identity = dict(model=model, segment_length=length,
                                        outer_held_out_participant=outer, hidden=hidden, WD=wd, seed=seed)
                        path = checkpoint(model, length, outer, hidden, wd, seed)
                        legacy = task_root(model, length) / f"SEED={seed}" / "inner_LOPO" / outer / f"hidden={hidden},WD={wd:g}.csv"
                        if migrate and legacy.is_file():
                            old = read_score(legacy, identity)
                            if path.exists():
                                if not old.equals(read_score(path, identity)):
                                    raise ValueError(f"Conflicting checkpoints: {path} and {legacy}")
                                legacy.unlink()
                            else:
                                path.parent.mkdir(parents=True, exist_ok=True)
                                legacy.rename(path)
                        if path.is_file():
                            row = read_score(path, identity)
                            scores.append(row)
                            counts.add(row.n_validation_segments)
                        else:
                            missing.append(dict(task_id=TASKS.index((model, length, seed)), **identity))
                if len(counts) > 1:
                    raise ValueError(f"Inconsistent validation counts: {model}, TR={length}, {outer}")
                if len(scores) == len(CONFIGS) * len(NESTED_GRU_SEEDS):
                    ranking = pd.DataFrame(scores).groupby(["hidden", "WD"], as_index=False).agg(
                        n_seeds=("seed", "size"),
                        n_validation_segments=("n_validation_segments", "first"),
                        mean_segment_pooled_balanced_accuracy=("segment_pooled_balanced_accuracy", "mean"),
                    ).sort_values(["mean_segment_pooled_balanced_accuracy", "hidden", "WD"],
                                  ascending=[False, True, True])
                    ranking.insert(0, "rank", range(1, len(ranking) + 1))
                    save_csv(ranking.assign(model=model, segment_length=length,
                                            outer_held_out_participant=outer, roi="all_rois"),
                             inner_folder(model, length, outer) / "best_configurations.csv")
    columns = ["task_id", "model", "segment_length", "outer_held_out_participant", "hidden", "WD", "seed"]
    report = pd.DataFrame(missing, columns=columns).sort_values(["task_id", "outer_held_out_participant", "hidden", "WD"])
    save_csv(report, ROOT / "missing_gru_inner_configurations.csv")
    print(f"{len(report)} missing checkpoints in {report.task_id.nunique()} array tasks")
    print(report.groupby(["segment_length", "model"]).size().unstack(fill_value=0).to_string())


def save_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def run_task(model, length, seed, stage="inner", pending=None):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score
    from all_rois import all_rois
    from GRU import ArousalDataset, load_segments, run_fold
    from GRU_config import training_args, fold_metrics

    if (model, length, seed) not in TASKS:
        raise ValueError("Expected a canonical model, segment length, and seed")
    folder = prediction_folder(model, length, seed)

    if stage == "outer":
        choices = {}
        for outer in PARTICIPANTS:
            ranking = pd.read_csv(inner_folder(model, length, outer) / "best_configurations.csv")
            if len(ranking) != len(CONFIGS) or not ranking.n_seeds.eq(len(NESTED_GRU_SEEDS)).all():
                raise ValueError(f"Incomplete cross-seed ranking for {outer}")
            choices[outer] = ranking.loc[ranking["rank"].eq(1)].iloc[0]

    def make_args(hidden, wd):
        args = training_args(argparse.Namespace(rois=all_rois, roi_label="all_rois"),
                             hidden, wd, seed)
        args.segment_length = args.segment_stride = length
        return args

    X, y, metadata = load_segments(make_args(*CONFIGS[0]))
    y = np.asarray(y, dtype=int)
    metadata = metadata.reset_index(drop=True)
    participants = metadata.participant.astype(str).to_numpy()
    if (len(X) != len(y) or len(y) != len(metadata)
            or X.shape[1:] != (length, len(all_rois))
            or set(participants) != set(PARTICIPANTS)
            or not np.array_equal(y, metadata.label.map({"responsive": 0, "non-responsive": 1}))):
        raise ValueError("Expected aligned all-ROI segments for all 20 canonical participants")
    if model != "GRU":
        shape = X.shape[:2] + (1,) if model == "GRU_time_shuffle" else X.shape
        permutations = np.random.default_rng(seed).random(shape).argsort(axis=1)
        X = np.take_along_axis(X, permutations, axis=1)
    dataset = ArousalDataset(X, y)
    predictions, folds = [], []
    for outer in PARTICIPANTS:
        train_outer = np.flatnonzero(participants != outer)
        test = np.flatnonzero(participants == outer)
        if stage == "inner":
            if set(np.unique(y[train_outer])) != {0, 1}:
                raise ValueError(f"Inner pooled labels lack both classes: {outer}")
            for hidden, wd in CONFIGS:
                if pending is not None and (outer, hidden, wd) not in pending:
                    continue
                path = checkpoint(model, length, outer, hidden, wd, seed)
                identity = dict(model=model, segment_length=length, seed=seed,
                                outer_held_out_participant=outer, hidden=hidden, WD=wd,
                                n_validation_segments=len(train_outer))
                if path.exists():
                    read_score(path, identity)
                else:
                    pooled = np.empty(len(y), dtype=int)
                    covered = np.zeros(len(y), dtype=int)
                    for validation_participant in PARTICIPANTS:
                        if validation_participant == outer:
                            continue
                        train = np.flatnonzero((participants != outer) & (participants != validation_participant))
                        validation = np.flatnonzero(participants == validation_participant)
                        print(f"{model} | TR={length} | seed={seed} | outer={outer} | "
                              f"HD={hidden} WD={wd:g} | validation={validation_participant}", flush=True)
                        result, _ = run_fold(dataset, train, validation, participants,
                                             make_args(hidden, wd), evaluation_split="validation")
                        predicted = np.asarray(result["predictions"])
                        if predicted.shape != y[validation].shape or not np.isin(predicted, [0, 1]).all():
                            raise ValueError("Invalid inner predictions")
                        pooled[validation] = predicted
                        covered[validation] += 1
                    if not (np.all(covered[train_outer] == 1) and np.all(covered[test] == 0)):
                        raise RuntimeError("Inner validation must cover only non-outer segments exactly once")
                    row = {**identity, "segment_pooled_balanced_accuracy":
                           balanced_accuracy_score(y[train_outer], pooled[train_outer])}
                    save_csv(pd.DataFrame([row]), path)
            continue
        choice = choices[outer]
        hidden, wd = int(choice.hidden), float(choice.WD)
        print(f"Outer test: {model} | TR={length} | seed={seed} | outer={outer} | "
              f"HD={hidden} WD={wd:g}", flush=True)
        result, _ = run_fold(dataset, train_outer, test, participants,
                             make_args(hidden, wd), evaluation_split="test")
        predicted, probability = np.asarray(result["predictions"]), np.asarray(result["probabilities"])
        if (predicted.shape != y[test].shape or probability.shape != y[test].shape
                or not np.isin(predicted, [0, 1]).all() or not np.isfinite(probability).all()
                or not ((probability >= 0) & (probability <= 1)).all()):
            raise ValueError("Invalid outer predictions")
        identifiers = dict(model=model, segment_length=length, seed=seed,
                           outer_held_out_participant=outer, hidden=hidden, WD=wd,
                           best_inner_segment_pooled_balanced_accuracy=float(choice.mean_segment_pooled_balanced_accuracy))
        predictions.append(metadata.iloc[test].assign(
            **identifiers, segment_index=test, label_binary=y[test], prediction=predicted,
            probability_nonresponsive=probability))
        folds.append({**identifiers, "n_train_segments": len(train_outer), "n_test_segments": len(test),
                      "train_accuracy": result["train_accuracy"], **fold_metrics(y[test], predicted)})
    if stage == "inner":
        return task_root(model, length)
    frame = pd.concat(predictions).sort_values("segment_index")
    if frame.segment_index.tolist() != list(range(len(y))):
        raise RuntimeError("Outer LOPO must predict every segment exactly once")
    save_csv(pd.DataFrame(folds), folder / "fold_results.csv")
    save_csv(frame, folder / "predictions.csv")
    print(f"Saved {folder}", flush=True)
    return folder


def run_inner_job(job_id, dry_run=False, manifest_path=None):
    groups = defaultdict(set)
    manifest_path = manifest_path or ROOT / "gru_inner_jobs.csv"
    with manifest_path.open(newline="") as manifest:
        for row in csv.DictReader(manifest):
            if int(row["job_id"]) == job_id:
                key = row["model"], int(row["segment_length"]), int(row["seed"])
                groups[key].add((row["outer_held_out_participant"], int(row["hidden"]), float(row["WD"])))
    if not groups:
        raise ValueError(f"No configurations assigned to inner job {job_id}")
    for task, configs in groups.items():
        print(f"{task}: {len(configs)} assigned configurations", flush=True)
        if not dry_run:
            run_task(*task, pending=configs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--task-id", type=int)
    actions.add_argument("--inner-job-id", type=int, choices=range(200), metavar="0..199")
    actions.add_argument("--audit", action="store_true")
    actions.add_argument("--migrate", action="store_true")
    parser.add_argument("--stage", choices=("inner", "outer"), default="inner")
    parser.add_argument("--inner-manifest", type=Path, help="Job assignment CSV for --inner-job-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.inner_manifest is not None and args.inner_job_id is None:
        parser.error("--inner-manifest requires --inner-job-id")
    if args.audit or args.migrate:
        return audit(migrate=args.migrate)
    if args.inner_job_id is not None:
        if args.stage != "inner":
            parser.error("--inner-job-id is only for inner LOPO")
        return run_inner_job(args.inner_job_id, dry_run=args.dry_run, manifest_path=args.inner_manifest)
    if not 0 <= args.task_id < len(TASKS):
        parser.error(f"--task-id must be between 0 and {len(TASKS) - 1}")
    task = TASKS[args.task_id]
    if args.dry_run:
        print(f"model={task[0]} length={task[1]} seed={task[2]} configurations={CONFIGS}")
        output = task_root(*task[:2]) / "inner_LOPO" if args.stage == "inner" else prediction_folder(*task)
        print(f"Output: {output}")
    else:
        run_task(*task, stage=args.stage)


if __name__ == "__main__":
    main()

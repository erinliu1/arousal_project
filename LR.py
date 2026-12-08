"""Nested LOPO logistic regression on per-ROI temporal means and population SDs."""

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from GRU import resolve_rois
from deterministic_nested_lopo import add_arguments, validate_arguments


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rois", nargs="+", default=["all_rois"])
    parser.add_argument("--features", choices=("mean_sd",), default="mean_sd")
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--save-betas", action="store_true", help="Refit saved outer models and verify their predictions")
    add_arguments(parser)
    args = parser.parse_args(argv)
    validate_arguments(parser, args)
    if args.save_betas and (args.run_inner or args.eval or args.get_best_starting_config or args.summarize):
        parser.error("--save-betas is a standalone mode.")
    if args.max_iter < 1:
        parser.error("--max-iter must be positive.")
    try:
        args.rois, args.roi_label = resolve_rois(args.rois)
    except ValueError as error:
        parser.error(str(error))
    return args


def extract_features(X, rois):
    """Concatenate temporal means and population standard deviations by ROI."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[1] < 2 or X.shape[2] != len(rois) or not np.isfinite(X).all():
        raise ValueError("Expected finite arrays shaped (segments, at least two TRs, ROIs).")
    return np.concatenate([X.mean(axis=1), X.std(axis=1)], axis=1)


def participant_class_weights(participants, y):
    """Match expected GRU sampling: equal participants, then available classes.

    Use deterministic weights rather than random resampling. Normalize to a
    mean of one so C retains a comparable scale across training subsets.
    """
    weights = np.empty(len(y), dtype=float)
    for participant in np.unique(participants):
        member = participants == participant
        classes = np.unique(y[member])
        for label in classes:
            mask = member & (y == label)
            weights[mask] = 1.0 / (len(classes) * mask.sum())
    return weights / weights.mean()


def fit_model(X, y, participants, c, args):
    if len(np.unique(y)) != 2:
        raise ValueError("A training fold has only one class; cannot fit binary LR.")
    weights = participant_class_weights(participants, y)
    scaler = StandardScaler().fit(X, sample_weight=weights)
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=args.max_iter)
    # Do not silently report results from a fit that failed to converge.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(scaler.transform(X), y, sample_weight=weights)
    return scaler, model


def nested_runner(args):
    from deterministic_nested_lopo import NestedLOPO
    def loader(config):
        # Shared nearest cache is protected by the same lock as GRU workers.
        from nested_LOPO_GRU_new import load_data
        from all_rois import all_rois
        X, y, metadata = load_data()
        columns = [all_rois.index(roi) for roi in config.rois]
        features = extract_features(X[:, :, columns], config.rois)
        return features, y, metadata
    def fold(X, y, participants, train, test, config):
        scaler, model = fit_model(X[train], y[train], participants[train], config.c, config)
        probabilities = model.predict_proba(scaler.transform(X[test]))[:, 1]
        return dict(predictions=(probabilities >= .5).astype(int), probabilities=probabilities,
                    train_accuracy=float((model.predict(scaler.transform(X[train])) == y[train]).mean()))
    root = Path("plots/LR/nested_LOPO,BP=nearest/features=mean_sd")
    return NestedLOPO(root, args.roi_label, args, loader, fold)


def save_nested_betas(args):
    """Recover outer-fold betas using the saved selected C, verifying original predictions."""
    from deterministic_nested_lopo import PARTICIPANTS
    runner = nested_runner(args)
    folder = runner.root / "outer_LOPO" / runner.label
    folds = pd.read_csv(folder / "fold_results.csv")
    predictions = pd.read_csv(folder / "predictions.csv")
    if (len(folds) != 20 or folds.outer_held_out_participant.duplicated().any()
            or set(folds.outer_held_out_participant) != set(PARTICIPANTS)):
        raise ValueError("Expected exactly 20 saved outer folds")
    X,y,metadata,participants = runner.data()
    names = [f"{roi}__{stat}" for stat in ("mean", "sd") for roi in args.rois]
    if len(names) != X.shape[1]: raise ValueError("Feature-name alignment mismatch")
    rows=[]
    keys=["participant","run","segment_start_TR","segment_end_TR_exclusive"]
    for outer in PARTICIPANTS:
        selected=folds.loc[folds.outer_held_out_participant.eq(outer)].iloc[0]
        train,test=np.flatnonzero(participants != outer),np.flatnonzero(participants == outer)
        scaler,model=fit_model(X[train],y[train],participants[train],float(selected.C),args)
        probability=model.predict_proba(scaler.transform(X[test]))[:,1]
        original=predictions.loc[predictions.outer_held_out_participant.eq(outer)].set_index(keys)
        index=pd.MultiIndex.from_frame(metadata.iloc[test][keys])
        original=original.loc[index]
        if (not np.array_equal(original.label_binary.to_numpy(),y[test])
                or not np.allclose(original.probability_nonresponsive.to_numpy(),probability,atol=1e-9,rtol=1e-7)):
            raise ValueError(f"Refit differs from saved outer predictions for {outer}; coefficients not exported")
        for name,beta,mean,scale in zip(names,model.coef_[0],scaler.mean_,scaler.scale_):
            roi,stat=name.rsplit("__",1)
            rows.append(dict(outer_held_out_participant=outer,roi=roi,feature_type=stat,feature=name,
                             C=float(selected.C),coefficient_standardized=float(beta),
                             scaler_mean=float(mean),scaler_scale=float(scale),intercept=float(model.intercept_[0])))
        print(f"Verified and recovered coefficients: {outer}",flush=True)
    frame=pd.DataFrame(rows)
    summary=frame.groupby(["roi","feature_type","feature"]).coefficient_standardized.agg(
        mean_beta="mean",std_beta="std",n_outer_folds="size",
        n_positive=lambda v:int((v>0).sum()),n_negative=lambda v:int((v<0).sum())).reset_index()
    summary["abs_mean_beta"]=summary.mean_beta.abs()
    summary=summary.sort_values("abs_mean_beta",ascending=False)
    frame.to_csv(folder/"coefficients.csv",index=False)
    summary.to_csv(folder/"coefficient_summary.csv",index=False)
    print(summary.head(20).to_string(index=False))
    print(f"Saved coefficients.csv and coefficient_summary.csv to {folder}")
    return folder


def main(argv=None):
    args = parse_args(argv)
    if args.save_betas:
        return save_nested_betas(args)
    if args.run_inner or args.eval or args.get_best_starting_config or args.summarize:
        runner = nested_runner(args)
        if args.run_inner: return runner.run_inner(args.outer_held_out_participant)
        if args.summarize: return runner.summarize()
        if args.eval: return runner.evaluate()
        return runner.select()
    return parse_args(["--help"])


if __name__ == "__main__":
    main()

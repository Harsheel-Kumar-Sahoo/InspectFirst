"""Job: train the inspection models and compare them with the baselines.
Imports: numpy, pandas, src modules. Exports: nothing (run as a script)."""
import numpy as np
import pandas as pd

from src import config, data_io, inspection_baseline, inspection_model, metrics
from src.inspection_features import FEATURE_COLUMNS, build_features, fit_vocabulary


def load_splits():
    splits = {split: data_io.load_inspections(split) for split in config.SPLITS}
    for split in ("train", "val"):
        df = splits[split]
        df[config.CLASS_TARGET] = inspection_baseline.clean_labels(df[config.CLASS_TARGET])
        df[config.AMOUNT_TARGET] = pd.to_numeric(df[config.AMOUNT_TARGET], errors="coerce")
    return splits


def check_features(splits):
    """Stop if any split does not give exactly FEATURE_COLUMNS."""
    vocabulary = fit_vocabulary(splits["train"])
    for split, df in splits.items():
        x = build_features(df, vocabulary)
        assert list(x.columns) == FEATURE_COLUMNS, f"{split}: wrong feature columns"
        assert len(x) == len(df), f"{split}: row count changed"
        print(f"  {split}: rows {len(x)}, features {x.shape[1]},"
              f" rows in an unseen section {int(x['section_code'].isna().sum())}")


def baseline_predict(fit_data, new_data, target, how):
    model = inspection_baseline.fit(fit_data, target, how)
    return inspection_baseline.predict(model, new_data)


def baseline_out_of_fold(train, folds, target, how):
    parts = [
        baseline_predict(train.iloc[fit_rows], train.iloc[held_rows], target, how)
        for fit_rows, held_rows in folds
    ]
    return pd.concat(parts).sort_index()


def type_scores(df, predicted, classes):
    target = df[config.CLASS_TARGET]
    known = target.notna().to_numpy()
    return metrics.inspection_scores(
        target[known].astype(str).to_numpy(),
        np.asarray(predicted)[known].astype(str),
        classes,
    )


def amount_scores(df, predicted):
    actual = df[config.AMOUNT_TARGET]
    predicted = np.asarray(predicted, dtype=float)
    return {"MAE (INR)": metrics.mae(actual, predicted),
            "WAPE %": metrics.wape(actual, predicted)}


def main():
    if not config.AMOUNT_TARGET:
        raise SystemExit("Set AMOUNT_TARGET in src/config.py first.")
    splits = load_splits()
    train, val = splits["train"], splits["val"]
    target, amount = config.CLASS_TARGET, config.AMOUNT_TARGET

    print("FEATURE CHECK")
    check_features(splits)
    folds = inspection_model.make_folds(train)

    # Irregularity type
    classifier, oof, tried = inspection_model.fit_classifier(train, train[target], folds)
    classes = classifier["classes"]
    print("\nCross-validation macro-F1 by class weight strength:",
          {power: round(float(score), 3) for power, score in tried.items()})
    print(f"Chosen strength {classifier['power']}, trees {classifier['trees']}")

    base_oof = baseline_out_of_fold(train, folds, target, "mode")
    metrics.print_comparison("TYPE, TRAIN cross-validation", {
        "baseline": type_scores(train, base_oof, classes),
        "lightgbm": type_scores(train, oof, classes),
    })
    metrics.print_comparison("TYPE, VAL", {
        "baseline": type_scores(val, baseline_predict(train, val, target, "mode"), classes),
        "lightgbm": type_scores(val, inspection_model.predict_class(classifier, val), classes),
    })

    # Assessment amount
    regressor, amount_oof = inspection_model.fit_amount(train, folds)
    print(f"\nAmount model trees {regressor['trees']}")
    metrics.print_comparison("AMOUNT, TRAIN cross-validation", {
        "area mean": amount_scores(train, baseline_out_of_fold(train, folds, amount, "mean")),
        "area median": amount_scores(train, baseline_out_of_fold(train, folds, amount, "median")),
        "lightgbm": amount_scores(train, amount_oof),
    })
    metrics.print_comparison("AMOUNT, VAL", {
        "area mean": amount_scores(val, baseline_predict(train, val, amount, "mean")),
        "area median": amount_scores(val, baseline_predict(train, val, amount, "median")),
        "lightgbm": amount_scores(val, inspection_model.predict_amount(regressor, val)),
    })

    for title, model in (("type", classifier), ("amount", regressor)):
        print(f"\nMost useful features for {title} (% of gain)")
        for feature, share in inspection_model.importance(model).items():
            print(f"  {feature:<28}{share:6.1f}")


if __name__ == "__main__":
    main()
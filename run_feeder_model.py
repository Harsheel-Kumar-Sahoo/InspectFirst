"""Job: train the LightGBM feeder model and compare it with the baseline.
Imports: pandas, src modules. Exports: nothing (run as a script)."""
import pandas as pd

from src import config, data_io, feeder_baseline, feeder_model, metrics
from src.feeder_features import FEATURE_COLUMNS, build_features, name_keyword_counts


def check_features(splits):
    """Stop if any split does not give exactly FEATURE_COLUMNS."""
    for split, df in splits.items():
        x = build_features(df)
        assert list(x.columns) == FEATURE_COLUMNS, f"{split}: wrong feature columns"
        assert len(x) == len(df), f"{split}: row count changed"
        print(f"  {split}: rows {len(x)}, features {x.shape[1]}")


def baseline_out_of_fold(train, folds):
    """Baseline scored the same fair way as the model."""
    parts = [
        feeder_baseline.predict(
            feeder_baseline.fit(train.iloc[fit_rows]), train.iloc[held_rows]
        )
        for fit_rows, held_rows in folds
    ]
    return pd.concat(parts).sort_index()


def main():
    splits = {split: data_io.load_feeders(split) for split in config.SPLITS}
    train, val = splits["train"], splits["val"]

    print("FEATURE CHECK")
    check_features(splits)
    print("Feeders matching each name keyword (train):", name_keyword_counts(train))

    folds = feeder_model.make_folds(train)
    model, oof = feeder_model.fit(train, folds)
    print("Trees used per ratio:", model["trees"])

    metrics.print_comparison(
        f"TRAIN, {config.CV_FOLDS}-fold by feeder",
        {
            "baseline": metrics.feeder_scores(train, baseline_out_of_fold(train, folds)),
            "lightgbm": metrics.feeder_scores(train, oof),
        },
    )
    base = feeder_baseline.predict(feeder_baseline.fit(train), val)
    metrics.print_comparison(
        "VAL",
        {
            "baseline": metrics.feeder_scores(val, base),
            "lightgbm": metrics.feeder_scores(val, feeder_model.predict(model, val)),
        },
    )
    print(f"\n(A random ranking has a hit rate of about {config.TOP_FRACTION}.)")

    for name in ("billed_per_input", "collected_per_billed"):
        print(f"\nMost useful features for {name} (% of gain)")
        for feature, share in feeder_model.importance(model, name).items():
            print(f"  {feature:<28}{share:6.1f}")


if __name__ == "__main__":
    main()
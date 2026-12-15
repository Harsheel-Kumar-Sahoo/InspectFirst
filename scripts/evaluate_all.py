"""Job: score every baseline and model on val, side by side, fitted on train only.
Prints aggregate numbers and saves them to outputs/metrics/val_metrics.csv.
Imports: pandas, src modules. Exports: nothing (run as a script)."""
import pandas as pd

from src import (
    amount_model, config, data_io, feeder_baseline, feeder_model,
    inspection_baseline, inspection_model, metrics,
)
from src.inspection_features import assert_no_id_leakage, fit_vocabulary
from src.predictors import load_inspection_split

SAVED = []  # rows for the CSV


def show(task, title, results):
    metrics.print_comparison(title, results)
    for method, scores in results.items():
        for metric, value in scores.items():
            SAVED.append({"task": task, "method": method, "metric": metric, "value": value})


def feeders():
    train, val = data_io.load_feeders("train"), data_io.load_feeders("val")
    base = feeder_baseline.predict(feeder_baseline.fit(train), val)
    model, _ = feeder_model.fit(train, feeder_model.make_folds(train))
    show("feeder", "FEEDERS (val)", {
        "baseline": metrics.feeder_scores(val, base),
        "lightgbm": metrics.feeder_scores(val, feeder_model.predict(model, val)),
    })


def inspection_types(train, val):
    target = config.CLASS_TARGET
    folds = inspection_model.make_folds(train)
    model, _, _ = inspection_model.fit_classifier(train, train[target], folds)
    base = inspection_baseline.predict(
        inspection_baseline.fit(train, target, "mode"), val
    )
    known = val[target].notna().to_numpy()
    truth = val[target][known].astype(str).to_numpy()
    results = {}
    for name, predicted in (
        ("baseline", base), ("lightgbm", inspection_model.predict_class(model, val))
    ):
        results[name] = metrics.inspection_scores(
            truth, predicted.to_numpy()[known].astype(str), model["classes"]
        )
    show("irregularity type", f"IRREGULARITY TYPE (val), main: {config.TYPE_MAIN_METRIC}",
         results)
    codes = ", ".join(f"class_{i} = {c}" for i, c in enumerate(model["classes"], 1))
    print(f"  {codes}")


def amounts(train, val):
    for target in config.AMOUNT_TARGETS:
        predictions = amount_model.predict_amounts(
            train, val, target, config.AMOUNT_CANDIDATES
        )
        results = {
            name: metrics.amount_scores(val[target], values, probability)
            for name, (values, probability) in predictions.items()
        }
        show(target, f"AMOUNT {target} (val)", results)
        metric = config.AMOUNT_SELECT_METRIC
        best = min(results, key=lambda name: results[name][metric])
        print(f"  Lowest {metric}: {best}. In config.py now:"
              f" {config.AMOUNT_METHODS[target]}")


def main():
    feeders()
    train, val = load_inspection_split("train"), load_inspection_split("val")
    assert_no_id_leakage(val, fit_vocabulary(train))
    inspection_types(train, val)
    amounts(train, val)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.METRICS_DIR / "val_metrics.csv"
    pd.DataFrame(SAVED).to_csv(path, index=False, float_format="%.4f")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
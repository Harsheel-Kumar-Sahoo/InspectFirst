"""Job: write prediction files for val (learning from train) and for test
(learning from train and val). Test answers are never available or used.
Imports: pandas, src modules. Exports: nothing (run as a script)."""
import pandas as pd

from src import config, data_io, predictors, submission
from src.inspection_features import assert_no_id_leakage, fit_vocabulary

# split to predict -> splits to learn from
RUNS = {"val": ("train",), "test": ("train", "val")}


def run(split, fit_splits):
    folder = config.PREDICTION_DIR / split
    print(f"\n{split.upper()}: learning from {' + '.join(fit_splits)}")

    fit_data = pd.concat(
        [data_io.load_feeders(s) for s in fit_splits], ignore_index=True
    )
    source = data_io.load_feeders(split)
    predicted = predictors.feeder_predictions(fit_data, source[config.FEEDER_INPUTS])
    table = submission.feeder_table(source, predicted)
    submission.save(table, folder, config.FEEDER_PREDICTION_FILE)
    print(f"  {config.FEEDER_PREDICTION_FILE}: {len(table)} rows")

    fit_data = pd.concat(
        [predictors.load_inspection_split(s) for s in fit_splits], ignore_index=True
    )
    source = data_io.load_inspections(split)
    inputs = source[config.INSPECTION_INPUTS]  # answers in val are not passed on
    assert_no_id_leakage(inputs, fit_vocabulary(fit_data))
    types, confidence = predictors.type_predictions(fit_data, inputs)
    amounts = {
        target: predictors.amount_predictions(fit_data, inputs, target)
        for target in config.AMOUNT_TARGETS
    }
    table = submission.inspection_table(source, types, confidence, amounts)
    submission.save(table, folder, config.INSPECTION_PREDICTION_FILE)
    print(f"  {config.INSPECTION_PREDICTION_FILE}: {len(table)} rows")


if __name__ == "__main__":
    for split, fit_splits in RUNS.items():
        run(split, fit_splits)
    print(f"\nSaved under {config.PREDICTION_DIR}. Now run validate_predictions.py")
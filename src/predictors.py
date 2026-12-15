"""Job: one door to whichever method config.py selects for each task.
Imports: numpy, pandas, src modules.
Exports: load_feeder_fit, load_inspection_split, feeder_predictions,
inspection_predictions."""
import numpy as np
import pandas as pd

from src import (
    config, data_io, feeder_baseline, feeder_model,
    inspection_baseline, inspection_model,
)


def load_feeder_fit():
    """Rows with answers that the feeder method is allowed to learn from."""
    parts = [data_io.load_feeders(split) for split in config.FIT_SPLITS]
    return pd.concat(parts, ignore_index=True)


def load_inspection_split(split):
    df = data_io.load_inspections(split)
    if split != "test":
        df[config.CLASS_TARGET] = inspection_baseline.clean_labels(df[config.CLASS_TARGET])
        df[config.AMOUNT_TARGET] = pd.to_numeric(df[config.AMOUNT_TARGET], errors="coerce")
    return df


def feeder_predictions(fit_data, new_data):
    """Returns new_data's inputs plus the three predicted figures."""
    if config.FEEDER_METHOD == "baseline":
        return feeder_baseline.predict(feeder_baseline.fit(fit_data), new_data)
    model, _ = feeder_model.fit(fit_data, feeder_model.make_folds(fit_data))
    return feeder_model.predict(model, new_data)


def inspection_predictions(fit_data, new_data):
    """Returns (predicted type per row, predicted amount per row)."""
    folds = inspection_model.make_folds(fit_data)

    if config.TYPE_METHOD == "baseline":
        model = inspection_baseline.fit(fit_data, config.CLASS_TARGET, "mode")
        types = inspection_baseline.predict(model, new_data)
    else:
        model, _, _ = inspection_model.fit_classifier(
            fit_data, fit_data[config.CLASS_TARGET], folds
        )
        types = inspection_model.predict_class(model, new_data)

    if config.AMOUNT_METHOD == "baseline":
        model = inspection_baseline.fit(fit_data, config.AMOUNT_TARGET, "median")
        amounts = inspection_baseline.predict(model, new_data)
    else:
        model, _ = inspection_model.fit_amount(fit_data, folds)
        amounts = inspection_model.predict_amount(model, new_data)

    return np.asarray(types, dtype=object), np.asarray(amounts, dtype=float)
"""Job: one door to whichever method config.py selects for each task.
Imports: numpy, pandas, src modules.
Exports: load_feeder_fit, load_inspection_split, feeder_predictions,
type_predictions, amount_predictions, inspection_predictions."""
import numpy as np
import pandas as pd

from src import (
    amount_model, config, data_io, feeder_baseline, feeder_model,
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
        for target in config.AMOUNT_TARGETS:
            df[target] = pd.to_numeric(df[target], errors="coerce")
    return df


def feeder_predictions(fit_data, new_data):
    """Returns new_data's inputs plus the three predicted figures."""
    if config.FEEDER_METHOD == "baseline":
        return feeder_baseline.predict(feeder_baseline.fit(fit_data), new_data)
    model, _ = feeder_model.fit(fit_data, feeder_model.make_folds(fit_data))
    return feeder_model.predict(model, new_data)


def _baseline_types(fit_data, new_data):
    """Commonest code per area; confidence is that code's share in the area."""
    target = config.CLASS_TARGET
    model = inspection_baseline.fit(fit_data, target, "mode")
    types = np.asarray(inspection_baseline.predict(model, new_data), dtype=object)
    confidence = np.zeros(len(types))
    labels = fit_data[target]
    for code in set(types):
        hit = (labels == code).astype("Float64").where(labels.notna())
        data = fit_data.assign(hit=hit.astype(float))
        share_model = inspection_baseline.fit(data, "hit", "mean")
        share = np.asarray(inspection_baseline.predict(share_model, new_data), float)
        confidence = np.where(types == code, share, confidence)
    return types, confidence


def type_predictions(fit_data, new_data):
    """Returns (predicted code per row, score of that code from 0 to 1)."""
    if config.TYPE_METHOD == "baseline":
        return _baseline_types(fit_data, new_data)
    model, _, _ = inspection_model.fit_classifier(
        fit_data, fit_data[config.CLASS_TARGET], inspection_model.make_folds(fit_data)
    )
    proba = inspection_model.predict_proba(model, new_data)
    return (np.asarray(proba.idxmax(axis=1), dtype=object),
            proba.max(axis=1).to_numpy(dtype=float))


def amount_predictions(fit_data, new_data, target):
    method = config.AMOUNT_METHODS[target]
    results = amount_model.predict_amounts(fit_data, new_data, target, [method])
    return results[method][0]


def inspection_predictions(fit_data, new_data):
    """Returns (predicted type per row, predicted primary amount per row)."""
    types, _ = type_predictions(fit_data, new_data)
    return types, amount_predictions(fit_data, new_data, config.AMOUNT_TARGET)
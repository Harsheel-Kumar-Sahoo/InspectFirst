"""Job: every way of predicting an assessment amount, for any amount target.
Imports: numpy, lightgbm-based helpers in src.inspection_model, src modules.
Exports: predict_amounts."""
import numpy as np

from src import config, inspection_baseline, inspection_model
from src.inspection_features import build_features, fit_vocabulary


def _area_median(fit_data, new_data, target):
    model = inspection_baseline.fit(fit_data, target, "median")
    return np.asarray(inspection_baseline.predict(model, new_data), dtype=float)


def predict_amounts(fit_data, new_data, target, methods):
    """Learns from fit_data only. Returns {method: (rupees, P(>0) or None)}."""
    unknown = set(methods) - set(config.AMOUNT_CANDIDATES)
    assert not unknown, f"unknown amount method: {unknown}"
    results = {}
    if "area_median" in methods:
        results["area_median"] = (_area_median(fit_data, new_data, target), None)
    if set(methods) == {"area_median"}:
        return results

    amount = fit_data[target].to_numpy(dtype=float)
    usable = np.isfinite(amount)
    rupees = np.clip(np.nan_to_num(amount), 0, None)
    logged = np.log1p(rupees)
    folds = inspection_model.make_folds(fit_data)
    vocabulary = fit_vocabulary(fit_data)
    x = build_features(fit_data, vocabulary)
    x_new = build_features(new_data, vocabulary)

    def train(y, rows, **extra):
        params = {**config.INSPECTION_PARAMS, **extra}
        return inspection_model._train_with_folds(x, y, None, rows, params, folds)

    if "single_l1" in methods:
        booster, _, _ = train(logged, usable, objective="regression_l1")
        results["single_l1"] = (np.expm1(booster.predict(x_new)), None)

    if "tweedie" in methods:
        booster, _, _ = train(
            rupees, usable, objective="tweedie",
            tweedie_variance_power=config.TWEEDIE_VARIANCE_POWER,
        )
        results["tweedie"] = (booster.predict(x_new), None)

    if {"two_part_expected", "two_part_median"} & set(methods):
        nonzero = (rupees > 0).astype(int)
        classifier, _, _ = train(nonzero, usable, objective="binary")
        positive = usable & (rupees > 0)
        regressor, out_of_fold, _ = train(logged, positive, objective="regression")
        probability = classifier.predict(x_new)
        log_pred = regressor.predict(x_new)
        # Smearing: corrects the low bias of turning a log average into rupees
        smear = float(np.mean(np.exp(logged[positive] - out_of_fold[positive])))
        if "two_part_expected" in methods:
            expected = probability * (np.exp(log_pred) * smear - 1)
            results["two_part_expected"] = (expected, probability)
        if "two_part_median" in methods:
            typical = np.where(probability > 0.5, np.expm1(log_pred), 0.0)
            results["two_part_median"] = (typical, probability)

    return {
        name: (np.clip(values, 0, None), prob)
        for name, (values, prob) in results.items()
    }
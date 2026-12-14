"""Job: LightGBM models for irregularity type and assessment amount.
Imports: numpy, pandas, lightgbm, sklearn, src modules.
Exports: make_folds, fit_classifier, predict_proba, predict_class,
fit_amount, predict_amount, importance."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from src import config
from src.inspection_features import (
    AREA_COLUMNS, FEATURE_COLUMNS, area_keys, build_features, fit_vocabulary,
)


def make_folds(train):
    """Inspections from one section on one day stay in the same fold."""
    day = train["inspection_date"].dt.strftime("%Y-%m-%d").fillna("?")
    groups = area_keys(train, len(config.AREA_LEVELS)) + "|" + day
    splitter = GroupKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED
    )
    return list(splitter.split(train, groups=groups))


def _dataset(x, y, weight, rows, reference=None):
    return lgb.Dataset(
        x.iloc[rows], label=y[rows],
        weight=None if weight is None else weight[rows],
        categorical_feature=AREA_COLUMNS, reference=reference,
    )


def _train_with_folds(x, y, weight, usable, params, folds):
    """Returns (final model, out-of-fold predictions, number of trees)."""
    out_of_fold, best = None, []
    for fit_rows, held_rows in folds:
        a = fit_rows[usable[fit_rows]]
        b = held_rows[usable[held_rows]]
        fit_set = _dataset(x, y, weight, a)
        booster = lgb.train(
            params, fit_set,
            num_boost_round=config.INSPECTION_MAX_TREES,
            valid_sets=[_dataset(x, y, weight, b, reference=fit_set)],
            callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        pred = booster.predict(x.iloc[held_rows])
        if out_of_fold is None:
            out_of_fold = np.zeros((len(x),) + pred.shape[1:])
        out_of_fold[held_rows] = pred
        best.append(booster.best_iteration)

    trees = max(1, int(np.median(best)))
    all_rows = np.flatnonzero(usable)
    final = lgb.train(params, _dataset(x, y, weight, all_rows), num_boost_round=trees)
    return final, out_of_fold, trees


def fit_classifier(train, labels, folds):
    """Tries each class weight strength and keeps the best by macro-F1.
    Returns (model, out_of_fold_labels, {strength: macro-F1})."""
    usable = labels.notna().to_numpy()
    classes = sorted(labels[usable].unique())
    lookup = {name: i for i, name in enumerate(classes)}
    y = labels.astype(object).map(lookup).fillna(0).to_numpy().astype(int)
    vocabulary = fit_vocabulary(train)
    x = build_features(train, vocabulary)
    params = {
        **config.INSPECTION_PARAMS,
        "objective": "multiclass",
        "num_class": len(classes),
    }
    counts = np.bincount(y[usable], minlength=len(classes))

    best, tried = None, {}
    for power in config.CLASS_WEIGHT_POWERS:
        per_class = (counts.sum() / (len(classes) * np.maximum(counts, 1))) ** power
        weight = np.minimum(per_class, config.MAX_CLASS_WEIGHT)[y]
        booster, proba, trees = _train_with_folds(x, y, weight, usable, params, folds)
        predicted = np.array(classes, dtype=object)[proba.argmax(axis=1)]
        tried[power] = f1_score(
            y[usable], proba[usable].argmax(axis=1), average="macro", zero_division=0
        )
        if best is None or tried[power] > best["score"]:
            best = {
                "booster": booster, "classes": classes, "vocabulary": vocabulary,
                "trees": trees, "power": power, "score": tried[power],
                "out_of_fold": predicted,
            }
    return best, best.pop("out_of_fold"), tried


def predict_proba(model, df):
    """Takes only test-available columns. One probability column per class."""
    x = build_features(df, model["vocabulary"])
    return pd.DataFrame(
        model["booster"].predict(x), index=df.index, columns=model["classes"]
    )


def predict_class(model, df):
    return predict_proba(model, df).idxmax(axis=1)


def fit_amount(train, folds):
    """Predicts the typical (middle) amount. It learns on log(amount) so that a
    few very large bills do not dominate.
    Returns (model, out_of_fold_amounts)."""
    amount = train[config.AMOUNT_TARGET].to_numpy(dtype=float)
    usable = np.isfinite(amount)
    y = np.log1p(np.clip(np.nan_to_num(amount), 0, None))
    vocabulary = fit_vocabulary(train)
    x = build_features(train, vocabulary)
    params = {**config.INSPECTION_PARAMS, "objective": "regression_l1"}
    booster, out_of_fold, trees = _train_with_folds(x, y, None, usable, params, folds)
    model = {"booster": booster, "vocabulary": vocabulary, "trees": trees}
    return model, np.clip(np.expm1(out_of_fold), 0, None)


def predict_amount(model, df):
    """Takes only test-available columns. Returns rupees, one per row."""
    x = build_features(df, model["vocabulary"])
    return np.clip(np.expm1(model["booster"].predict(x)), 0, None)


def importance(model, top_n=8):
    """Share (%) of the model's total gain for its most useful features."""
    gain = model["booster"].feature_importance(importance_type="gain")
    series = pd.Series(gain, index=FEATURE_COLUMNS, dtype=float)
    if series.sum() > 0:
        series = 100 * series / series.sum()
    return series.sort_values(ascending=False).head(top_n)
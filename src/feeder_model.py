"""Job: LightGBM models that predict the three feeder ratios, then multiply
back to energy and rupees.
Imports: numpy, pandas, lightgbm, sklearn, src modules.
Exports: make_folds, fit, predict, importance."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src import config
from src.feeder_baseline import RATIOS
from src.feeder_features import FEATURE_COLUMNS, build_features


def make_folds(train):
    """Split rows so that one feeder is never on both sides."""
    splitter = GroupKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED
    )
    return list(splitter.split(train, groups=train[config.FEEDER_ID]))


def _ratio_target(train, top, bottom):
    """Ratio, weight and usable rows. Weighting by the bottom number makes the
    model's error equal the error in units or rupees (what WAPE measures)."""
    usable = (train[top].notna() & (train[bottom] > 0)).to_numpy()
    ratio = (train[top] / train[bottom].where(train[bottom] > 0)).to_numpy()
    weight = train[bottom].to_numpy(dtype=float)
    weight = weight / np.nanmean(weight[usable])
    return ratio, weight, usable


def _to_targets(df, ratios):
    out = df[config.FEEDER_INPUTS].copy()
    billed_share = np.clip(ratios["billed_per_input"], 0, 1)
    price = np.clip(ratios["rupees_per_unit"], 0, None)
    collected_share = np.clip(ratios["collected_per_billed"], 0, None)
    out["billed_energy_kwh"] = out["input_energy_kwh"] * billed_share
    out["amount_billed_inr"] = out["billed_energy_kwh"] * price
    out["amount_collected_inr"] = out["amount_billed_inr"] * collected_share
    return out


def fit(train, folds):
    """Returns (model, out_of_fold_predictions).
    Early stopping on each held-out fold picks the number of trees; the final
    model is then trained on all rows with the middle (median) number."""
    x = build_features(train)
    models, trees = {}, {}
    out_of_fold = {name: np.full(len(train), np.nan) for name in RATIOS}

    for name, (top, bottom) in RATIOS.items():
        ratio, weight, usable = _ratio_target(train, top, bottom)
        best = []
        for fit_rows, held_rows in folds:
            a = fit_rows[usable[fit_rows]]
            b = held_rows[usable[held_rows]]
            model = lgb.LGBMRegressor(**config.LGBM_PARAMS)
            model.fit(
                x.iloc[a], ratio[a], sample_weight=weight[a],
                eval_X=x.iloc[b], eval_y=ratio[b], eval_sample_weight=[weight[b]],
                callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)],
            )
            out_of_fold[name][held_rows] = model.predict(x.iloc[held_rows])
            best.append(model.best_iteration_)

        trees[name] = max(1, int(np.median(best)))
        params = {**config.LGBM_PARAMS, "n_estimators": trees[name]}
        final = lgb.LGBMRegressor(**params)
        final.fit(x[usable], ratio[usable], sample_weight=weight[usable])
        models[name] = final

    return {"models": models, "trees": trees}, _to_targets(train, out_of_fold)


def predict(model, df):
    """Takes only test-available columns. Returns a copy with the three targets."""
    x = build_features(df)
    ratios = {name: m.predict(x) for name, m in model["models"].items()}
    return _to_targets(df, ratios)


def importance(model, name, top_n=8):
    """Share (%) of the model's total gain for its most useful features."""
    gain = model["models"][name].booster_.feature_importance(importance_type="gain")
    series = pd.Series(gain, index=FEATURE_COLUMNS, dtype=float)
    if series.sum() > 0:
        series = 100 * series / series.sum()
    return series.sort_values(ascending=False).head(top_n)
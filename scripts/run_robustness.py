"""Job: how much do val scores change when months or feeders are removed?
Imports: numpy, pandas, src modules. Exports: nothing (run as a script)."""
import numpy as np
import pandas as pd

from src import config, data_io, metrics, predictors

REPEATS = 3          # random samples of training feeders
REMOVED_DAYS = 90    # most recent inspections removed from training


def feeder_score(actual, predicted):
    scores = metrics.feeder_scores(actual, predicted)
    wanted = ("billed_energy_kwh WAPE %", "amount_collected_inr WAPE %",
              "atc_loss rank Spearman", "atc_loss MAE per feeder")
    return {name: scores[name] for name in wanted}


def keep_months(df, fraction=None, at_most=None):
    """Keep a random part of each feeder's months (at least one)."""
    rng = np.random.default_rng(config.SEED)
    shuffled = df.iloc[rng.permutation(len(df))]
    position = shuffled.groupby(config.FEEDER_ID).cumcount()
    if at_most is not None:
        keep = position < at_most
    else:
        size = shuffled.groupby(config.FEEDER_ID)[config.FEEDER_ID].transform("size")
        keep = position < np.ceil(size * fraction)
    return df.loc[shuffled.index[keep.to_numpy()]].sort_index()


def run_feeders():
    train = data_io.load_feeders("train")
    val = data_io.load_feeders("val")
    full = predictors.feeder_predictions(train, val)

    # 1. The scored feeders report fewer months
    for title, reduced in (
        ("half of each val feeder's months", keep_months(val, fraction=0.5)),
        ("at most 3 months per val feeder", keep_months(val, at_most=3)),
    ):
        metrics.print_comparison(f"FEEDERS, {title} ({len(reduced)} rows)", {
            "full history": feeder_score(reduced, full.loc[reduced.index]),
            "less history": feeder_score(reduced, predictors.feeder_predictions(train, reduced)),
        })

    # 2. Fewer feeders to learn from (average of a few random halves)
    ids = train[config.FEEDER_ID].unique()
    runs = []
    for i in range(REPEATS):
        rng = np.random.default_rng(config.SEED + i)
        chosen = rng.choice(np.asarray(ids), size=len(ids) // 2, replace=False)
        half = train[train[config.FEEDER_ID].isin(chosen)].reset_index(drop=True)
        runs.append(feeder_score(val, predictors.feeder_predictions(half, val)))
    metrics.print_comparison("FEEDERS, learning from half the train feeders", {
        "all feeders": feeder_score(val, full),
        "half": pd.DataFrame(runs).mean().to_dict(),
    })

    # 3. Whole months missing from training
    removed = sorted(train["month"].unique())[-3:]
    fewer = train[~train["month"].isin(removed)].reset_index(drop=True)
    affected = val[val["month"].isin(removed)]
    metrics.print_comparison("FEEDERS, scoring months that training never saw", {
        "all months": feeder_score(affected, full.loc[affected.index]),
        "3 removed": feeder_score(affected, predictors.feeder_predictions(fewer, affected)),
    })


def inspection_score(val, types, amounts, mask):
    target = val[config.CLASS_TARGET]
    known = target.notna().to_numpy() & mask
    truth = target[known].astype(str).to_numpy()
    classes = sorted(set(truth))
    return {
        "type macro-F1": metrics.inspection_scores(
            truth, types[known].astype(str), classes)["macro-F1"],
        "amount MAE (INR)": metrics.mae(val[config.AMOUNT_TARGET][mask], amounts[mask]),
    }


def run_inspections():
    train = predictors.load_inspection_split("train")
    val = predictors.load_inspection_split("val")
    every = np.ones(len(val), dtype=bool)
    full = predictors.inspection_predictions(train, val)

    rng = np.random.default_rng(config.SEED)
    ids = train[config.INSPECTION_ID].unique()
    chosen = rng.choice(np.asarray(ids), size=len(ids) // 2, replace=False)
    half = train[train[config.INSPECTION_ID].isin(chosen)].reset_index(drop=True)
    metrics.print_comparison("INSPECTIONS, learning from half the train consumers", {
        "all": inspection_score(val, *full, every),
        "half": inspection_score(val, *predictors.inspection_predictions(half, val), every),
    })

    cutoff = train["inspection_date"].max() - pd.Timedelta(days=REMOVED_DAYS)
    older = train[train["inspection_date"] <= cutoff].reset_index(drop=True)
    recent = (val["inspection_date"] > cutoff).to_numpy()
    reduced = predictors.inspection_predictions(older, val)
    metrics.print_comparison(
        f"INSPECTIONS, scoring the last {REMOVED_DAYS} days ({int(recent.sum())} rows)", {
            "all": inspection_score(val, *full, recent),
            "no recent": inspection_score(val, *reduced, recent),
        })


if __name__ == "__main__":
    run_feeders()
    run_inspections()
"""Job: turn test-available feeder columns into model features.
Imports: numpy, pandas, src.config. Exports: FEATURE_COLUMNS, build_features,
name_keyword_counts."""
import numpy as np
import pandas as pd

from src import config

KEYWORD_COLUMNS = [f"name_has_{word.lower()}" for word in config.NAME_KEYWORDS]

# The only columns the feeder model may see
FEATURE_COLUMNS = [
    "month_num",
    "log_input",
    "log_feeder_mean_input",
    "input_vs_feeder_mean",
    "input_vs_last_month",
    "feeder_variation",
    "feeder_min_vs_mean",
    "feeder_max_vs_mean",
    "feeder_months",
    "name_length",
    "name_words",
    "name_has_digit",
] + KEYWORD_COLUMNS


def _clean_names(names):
    return names.astype("string").fillna("").str.upper()


def _input_vs_last_month(data):
    """This month's input / last month's. Empty if last month is not there."""
    ordered = data.sort_values([config.FEEDER_ID, "month"])
    feeder = ordered[config.FEEDER_ID]
    month_index = ordered["month"].dt.year * 12 + ordered["month"].dt.month
    gap = month_index - month_index.groupby(feeder).shift()
    previous = ordered["input_energy_kwh"].groupby(feeder).shift()
    ratio = (ordered["input_energy_kwh"] / previous).where(gap == 1)
    return ratio.reindex(data.index)


def build_features(df):
    """One row of features per input row, in the same order."""
    data = df[config.FEEDER_INPUTS]  # targets cannot get in from here on
    energy = data["input_energy_kwh"].astype(float)
    by_feeder = energy.groupby(data[config.FEEDER_ID])
    mean = by_feeder.transform("mean")

    x = pd.DataFrame(index=data.index)
    x["month_num"] = data["month"].dt.month
    x["log_input"] = np.log(energy)
    x["log_feeder_mean_input"] = np.log(mean)
    x["input_vs_feeder_mean"] = energy / mean
    x["input_vs_last_month"] = _input_vs_last_month(data)
    x["feeder_variation"] = by_feeder.transform("std") / mean
    x["feeder_min_vs_mean"] = by_feeder.transform("min") / mean
    x["feeder_max_vs_mean"] = by_feeder.transform("max") / mean
    x["feeder_months"] = by_feeder.transform("count")

    names = _clean_names(data["feeder_name"])
    x["name_length"] = names.str.len()
    x["name_words"] = names.str.split().str.len()
    x["name_has_digit"] = names.str.contains(r"\d", regex=True)
    for word, column in zip(config.NAME_KEYWORDS, KEYWORD_COLUMNS):
        x[column] = names.str.contains(word, regex=False)

    assert list(x.columns) == FEATURE_COLUMNS, "feature columns differ from the list"
    return x.astype(float)


def name_keyword_counts(df):
    """Number of feeders whose name contains each keyword."""
    names = _clean_names(df.drop_duplicates(config.FEEDER_ID)["feeder_name"])
    return {
        word: int(names.str.contains(word, regex=False).sum())
        for word in config.NAME_KEYWORDS
    }
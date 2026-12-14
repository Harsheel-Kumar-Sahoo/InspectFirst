"""Job: commonest irregularity and typical assessment amount per area,
falling back to a bigger area when the small one is unseen.
Imports: pandas, src.config. Exports: fit, predict, clean_labels."""
import pandas as pd

from src import config


def clean_labels(series):
    """Tidy class labels; blanks become missing."""
    return series.astype("string").str.strip().replace("", pd.NA)


def _area_keys(df, depth):
    """Key made of the first `depth` area levels, so equal names in
    different parents stay separate."""
    parts = [
        df[c].astype("string").str.strip().str.upper().fillna("?")
        for c in config.AREA_LEVELS[:depth]
    ]
    key = parts[0]
    for part in parts[1:]:
        key = key + "|" + part
    return key


def fit(train, target, how):
    """how: 'mode' (commonest), 'mean' or 'median'."""
    rows = train[target].notna()
    data = train.loc[rows]
    values = data[target]

    def summarise(s):
        if how == "mode":
            return s.mode().iloc[0]
        return s.mean() if how == "mean" else s.median()

    levels = []
    for depth in range(len(config.AREA_LEVELS), 0, -1):  # smallest area first
        groups = values.groupby(_area_keys(data, depth))
        table = groups.agg(summarise)
        table = table[groups.size() >= config.MIN_AREA_ROWS]
        levels.append((depth, table.to_dict()))
    return {"levels": levels, "overall": summarise(values)}


def predict(model, df):
    """Takes only test-available columns. Returns one prediction per row."""
    inputs = df[config.INSPECTION_INPUTS]
    result = pd.Series(pd.NA, index=inputs.index, dtype="object")
    for depth, table in model["levels"]:
        found = _area_keys(inputs, depth).map(table).astype("object")
        result = result.where(result.notna(), found)
    return result.where(result.notna(), model["overall"])
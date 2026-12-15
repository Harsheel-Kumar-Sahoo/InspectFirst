"""Job: turn test-available inspection columns (date and area) into features.
Imports: pandas, src modules. Exports: FEATURE_COLUMNS, AREA_COLUMNS,
fit_vocabulary, build_features, area_keys, assert_no_id_leakage."""
import pandas as pd

from src import config
from src.inspection_baseline import _area_keys as area_keys

AREA_COLUMNS = [f"{level}_code" for level in config.AREA_LEVELS]

# The only columns the inspection models may see
FEATURE_COLUMNS = [
    "month",
    "day_of_week",
    "day_of_month",
    "days_since_2025",
] + AREA_COLUMNS + [
    "division_share",
    "sub_division_share",
    "section_share",
    "section_month_share",
    "section_day_share",
]
assert not set(FEATURE_COLUMNS) & set(config.FORBIDDEN_FEATURES), "id used as feature"


def fit_vocabulary(train):
    """Give every training area a number."""
    vocabulary = {}
    for depth, column in enumerate(AREA_COLUMNS, start=1):
        names = sorted(area_keys(train, depth).unique())
        vocabulary[column] = {name: code for code, name in enumerate(names)}
    return vocabulary


def _share(keys):
    """Fraction of this split's inspections that have the same key. A fraction,
    not a count, because train is much bigger than val and test."""
    return keys.map(keys.value_counts()).astype(float) / len(keys)


def build_features(df, vocabulary):
    """One row of features per input row, in the same order."""
    # only date and area: no targets, no ids
    data = df[["inspection_date"] + config.AREA_LEVELS]
    date = data["inspection_date"]

    x = pd.DataFrame(index=data.index)
    x["month"] = date.dt.month
    x["day_of_week"] = date.dt.day_of_week
    x["day_of_month"] = date.dt.day
    x["days_since_2025"] = (date - pd.Timestamp("2025-01-01")).dt.days

    keys = {}
    for depth, column in enumerate(AREA_COLUMNS, start=1):
        keys[column] = area_keys(data, depth)
        x[column] = keys[column].map(vocabulary[column])  # unseen area = empty

    section = keys["section_code"]
    x["division_share"] = _share(keys["division_code"])
    x["sub_division_share"] = _share(keys["sub_division_code"])
    x["section_share"] = _share(section)
    x["section_month_share"] = _share(section + "|" + date.dt.strftime("%Y-%m").fillna("?"))
    x["section_day_share"] = _share(section + "|" + date.dt.strftime("%Y-%m-%d").fillna("?"))

    assert list(x.columns) == FEATURE_COLUMNS, "feature columns differ from the list"
    return x.astype(float)


def assert_no_id_leakage(df, vocabulary):
    """Run-time proof that features ignore consumer ids and row order: shuffle
    the rows, scramble the ids and check nothing changes."""
    assert df.index.is_unique, "row index must be unique"
    changed = df.sample(frac=1, random_state=config.SEED).copy()
    changed[config.INSPECTION_ID] = changed[config.INSPECTION_ID].to_numpy()[::-1]
    original = build_features(df, vocabulary)
    again = build_features(changed, vocabulary).reindex(df.index)
    assert original.equals(again), "features depend on ids or row order"
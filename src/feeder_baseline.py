"""Job: predict feeder figures using average training ratios per calendar month.
Imports: pandas, src.config. Exports: fit, predict."""
import pandas as pd

from src import config

# name of ratio -> (top column, bottom column)
RATIOS = {
    "billed_per_input": ("billed_energy_kwh", "input_energy_kwh"),
    "rupees_per_unit": ("amount_billed_inr", "billed_energy_kwh"),
    "collected_per_billed": ("amount_collected_inr", "amount_billed_inr"),
}


def fit(train):
    """Pooled ratio (sum of top / sum of bottom), per month and overall."""
    model = {}
    month = train["month"].dt.month
    for name, (top, bottom) in RATIOS.items():
        rows = train[[top, bottom]].notna().all(axis=1)
        data = train.loc[rows, [top, bottom]]
        by_month = data.groupby(month[rows]).sum()
        model[name] = {
            "by_month": by_month[top] / by_month[bottom],
            "overall": data[top].sum() / data[bottom].sum(),
        }
    return model


def predict(model, df):
    """Takes only test-available columns. Returns a copy with the three targets."""
    out = df[config.FEEDER_INPUTS].copy()
    month = out["month"].dt.month
    ratio = {
        name: month.map(values["by_month"]).astype(float).fillna(values["overall"])
        for name, values in model.items()
    }
    out["billed_energy_kwh"] = out["input_energy_kwh"] * ratio["billed_per_input"].clip(0, 1)
    out["amount_billed_inr"] = out["billed_energy_kwh"] * ratio["rupees_per_unit"]
    out["amount_collected_inr"] = out["amount_billed_inr"] * ratio["collected_per_billed"]
    return out
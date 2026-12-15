"""Job: the last step. Refit on train+val and write the two test prediction files.
Imports: numpy, pandas, src modules, the feature checks of the model scripts.
Exports: nothing (run as a script)."""
import numpy as np
import pandas as pd

from run_feeder_model import check_features as check_feeder_features
from run_inspection_model import check_features as check_inspection_features
from src import config, data_io, predictors

FINAL_FIT_SPLITS = ("train", "val")  # test is never used for learning
OUT_DIR = config.ROOT / "outputs" / "predictions"


def _save(table, name):
    path = OUT_DIR / name
    table.to_csv(path, index=False, float_format="%.2f")
    print(f"  wrote {path} ({len(table)} rows)")


def predict_feeders():
    splits = {split: data_io.load_feeders(split) for split in config.SPLITS}
    print("FEEDERS: feature check")
    check_feeder_features(splits)
    fit_data = pd.concat([splits[s] for s in FINAL_FIT_SPLITS], ignore_index=True)
    test = splits["test"]
    pred = predictors.feeder_predictions(fit_data, test)

    values = pred[config.FEEDER_TARGETS].to_numpy(dtype=float)
    assert len(pred) == len(test), "row count changed"
    assert (pred[config.FEEDER_ID].to_numpy() == test[config.FEEDER_ID].to_numpy()).all()
    assert np.isfinite(values).all() and (values >= 0).all(), "bad predicted value"
    assert (pred["billed_energy_kwh"] <= pred["input_energy_kwh"] * 1.000001).all()

    billing = pred["billed_energy_kwh"] / pred["input_energy_kwh"]
    collection = (
        pred["amount_collected_inr"] / pred["amount_billed_inr"].replace(0, np.nan)
    ).clip(upper=1.0)
    out = pd.DataFrame({
        "row_id": np.arange(len(test)),
        "month": pred["month"].dt.strftime("%Y-%m-%d"),
        config.FEEDER_ID: pred[config.FEEDER_ID],
    })
    for column in config.FEEDER_TARGETS:
        out[column] = pred[column]
    out["billing_efficiency_pct"] = 100 * billing
    out["collection_efficiency_pct"] = 100 * collection
    out["atc_loss_pct"] = 100 * (1 - billing * collection)
    _save(out, "feeder_energy_monthly_predictions.csv")


def predict_inspections():
    splits = {s: predictors.load_inspection_split(s) for s in config.SPLITS}
    print("\nINSPECTIONS: feature check")
    check_inspection_features(splits)
    fit_data = pd.concat([splits[s] for s in FINAL_FIT_SPLITS], ignore_index=True)
    test = splits["test"]
    types, amounts = predictors.inspection_predictions(fit_data, test)

    assert len(types) == len(test) == len(amounts), "row count changed"
    assert set(types) <= set(fit_data[config.CLASS_TARGET].dropna()), "unknown class"
    assert np.isfinite(amounts).all() and (amounts >= 0).all(), "bad predicted amount"

    out = pd.DataFrame({
        "row_id": np.arange(len(test)),
        config.INSPECTION_ID: test[config.INSPECTION_ID],
        "inspection_date": test["inspection_date"].dt.strftime("%Y-%m-%d"),
        config.CLASS_TARGET: types,
        config.AMOUNT_TARGET: amounts,
    })
    repeated = int(out.duplicated([config.INSPECTION_ID, "inspection_date"]).sum())
    print(f"  rows sharing an id and date with an earlier row: {repeated}")
    _save(out, "enforcement_inspections_predictions.csv")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    predict_feeders()
    predict_inspections()
"""Job: build the two prediction tables, save them and validate saved files.
Imports: numpy, pandas, src.config.
Exports: feeder_table, inspection_table, save, validate_feeders,
validate_inspections."""
import numpy as np
import pandas as pd

from src import config

DATE_FORMAT = "%Y-%m-%d"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def _format_dates(dates):
    """Date only, unless the source holds times of day."""
    has_time = (dates.dropna() != dates.dropna().dt.normalize()).any()
    return dates.dt.strftime(TIME_FORMAT if has_time else DATE_FORMAT)


def feeder_table(source, predicted):
    """source: the split being predicted. predicted: same rows, same order."""
    out = pd.DataFrame({
        config.ROW_ID: np.arange(len(source)),
        config.FEEDER_ID: source[config.FEEDER_ID].to_numpy(),
        "month": _format_dates(source["month"]).to_numpy(),
    })
    for column in config.FEEDER_TARGETS:
        out[column] = np.round(predicted[column].to_numpy(dtype=float), 2)
    energy, billed_inr = out["billed_energy_kwh"], out["amount_billed_inr"]
    billing = energy / source["input_energy_kwh"].to_numpy(dtype=float)
    # nothing billed in rupees = nothing left to collect
    collection = (out["amount_collected_inr"] / billed_inr.replace(0, np.nan)).clip(
        upper=config.COLLECTION_EFF_CAP
    ).fillna(config.COLLECTION_EFF_CAP)
    values = [100 * billing, 100 * collection, 100 * (1 - billing * collection)]
    for column, value in zip(config.DERIVED_FEEDER_COLUMNS, values):
        out[column] = value.round(4)
    return out[config.FEEDER_PREDICTION_COLUMNS]


def inspection_table(source, types, confidence, amounts):
    """amounts: {target column: predicted rupees}."""
    out = pd.DataFrame({
        config.ROW_ID: np.arange(len(source)),
        config.INSPECTION_ID: source[config.INSPECTION_ID].to_numpy(),
        "inspection_date": _format_dates(source["inspection_date"]).to_numpy(),
        config.CLASS_TARGET: types,
    })
    for target in config.AMOUNT_TARGETS:
        out[target] = np.round(amounts[target], config.AMOUNT_DECIMALS[target])
    out[config.CONFIDENCE_COLUMN] = np.round(confidence, 4)
    return out[config.INSPECTION_PREDICTION_COLUMNS]


def save(table, folder, filename):
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / filename, index=False, encoding="utf-8")


def _read(path, id_column, text_columns):
    types = {column: str for column in [id_column] + text_columns}
    return pd.read_csv(path, dtype=types, encoding="utf-8")


def _common_checks(table, source, columns, numeric):
    """Returns a list of problems (empty means the file passed)."""
    if list(table.columns) != columns:
        return [f"columns are {list(table.columns)}, expected {columns}"]
    if len(table) != len(source):
        return [f"{len(table)} rows, expected {len(source)}"]
    problems = []
    if table.isna().any().any():
        problems.append(f"{int(table.isna().sum().sum())} missing values")
    ids = table[config.ROW_ID]
    if not pd.api.types.is_integer_dtype(ids) or not (ids == np.arange(len(table))).all():
        problems.append("row_id is not 0, 1, 2, ... in file order")
    for column in numeric:
        if not pd.api.types.is_numeric_dtype(table[column]):
            problems.append(f"{column} is not numeric")
        elif not np.isfinite(table[column].to_numpy(dtype=float)).all():
            problems.append(f"{column} has NaN or infinity")
    return problems


def _key_check(table, source, id_column, date_column):
    same_id = table[id_column].astype(str).to_numpy() == source[id_column].astype(str).to_numpy()
    dates = pd.to_datetime(table[date_column], errors="coerce", format="ISO8601")
    same_date = dates.to_numpy() == source[date_column].to_numpy()
    wrong = int((~(same_id & same_date)).sum())
    return [f"{wrong} rows whose keys or order differ from the source"] if wrong else []


def validate_feeders(path, source):
    table = _read(path, config.FEEDER_ID, ["month"])
    numeric = config.FEEDER_TARGETS + config.DERIVED_FEEDER_COLUMNS
    problems = _common_checks(table, source, config.FEEDER_PREDICTION_COLUMNS, numeric)
    if problems:
        return problems
    problems = _key_check(table, source, config.FEEDER_ID, "month")
    if (table[config.FEEDER_TARGETS] < 0).any().any():
        problems.append("negative energy or amount")
    over = table["billed_energy_kwh"] > source["input_energy_kwh"].to_numpy() + 0.01
    if over.any():
        problems.append(f"{int(over.sum())} rows bill more energy than was input")
    cap = 100 * config.COLLECTION_EFF_CAP
    if (table["collection_efficiency_pct"] > cap + 1e-6).any():
        problems.append("collection efficiency above the cap")
    return problems


def validate_inspections(path, source, valid_labels):
    table = _read(path, config.INSPECTION_ID, ["inspection_date", config.CLASS_TARGET])
    numeric = config.AMOUNT_TARGETS + [config.CONFIDENCE_COLUMN]
    problems = _common_checks(table, source, config.INSPECTION_PREDICTION_COLUMNS, numeric)
    if problems:
        return problems
    problems = _key_check(table, source, config.INSPECTION_ID, "inspection_date")
    if (table[config.AMOUNT_TARGETS] < 0).any().any():
        problems.append("negative amount")
    bad = ~table[config.CLASS_TARGET].isin(valid_labels)
    if bad.any():
        problems.append(f"{int(bad.sum())} rows with an unknown irregularity code")
    if not table[config.CONFIDENCE_COLUMN].between(0, 1).all():
        problems.append("confidence outside 0 to 1")
    return problems
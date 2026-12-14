"""Job: load one split of one table and check required columns.
Imports: pandas, src.config. Exports: load_feeders, load_inspections."""
import pandas as pd

from src import config


def _load(split, filename, required):
    path = config.DATA_DIR / split / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    df = pd.read_parquet(path)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{split}/{filename} is missing columns: {missing}")
    return df.reset_index(drop=True)


def load_feeders(split):
    required = list(config.FEEDER_INPUTS)
    if split != "test":
        required += config.FEEDER_TARGETS
    df = _load(split, config.FEEDER_FILE, required)
    df["month"] = pd.to_datetime(df["month"])
    return df


def load_inspections(split):
    required = list(config.INSPECTION_INPUTS)
    if split != "test":
        required.append(config.CLASS_TARGET)
        if config.AMOUNT_TARGET:
            required.append(config.AMOUNT_TARGET)
    df = _load(split, config.INSPECTION_FILE, required)
    df["inspection_date"] = pd.to_datetime(df["inspection_date"], errors="coerce")
    return df
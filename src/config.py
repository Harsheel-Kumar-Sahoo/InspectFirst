"""Job: one place for paths, column names and settings.
Imports: pathlib. Exports: constants used by every other file."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "statement_3"
SPLITS = ("train", "val", "test")
SEED = 42

FEEDER_FILE = "feeder_energy_monthly.parquet"
INSPECTION_FILE = "enforcement_inspections.parquet"

# Columns that test provides (the only ones a model may look at)
FEEDER_ID = "feeder_mask_id"
FEEDER_INPUTS = ["month", "feeder_mask_id", "feeder_name", "input_energy_kwh"]
FEEDER_TARGETS = ["billed_energy_kwh", "amount_billed_inr", "amount_collected_inr"]

INSPECTION_ID = "consumer_id"
AREA_LEVELS = ["circle_name", "division", "sub_division", "section"]  # big to small
INSPECTION_INPUTS = ["consumer_id", "inspection_date"] + AREA_LEVELS
CLASS_TARGET = "irregularity_found"
# Set this to the column name from the data dictionary. None = skip the amount baseline.
AMOUNT_TARGET = None

# An area needs at least this many training rows, else we use the level above it
MIN_AREA_ROWS = 1
# "Worst feeders" share used to judge ranking quality
TOP_FRACTION = 0.2
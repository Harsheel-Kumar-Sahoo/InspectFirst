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
# Irregularity codes in the data dictionary (meanings unconfirmed)
CLASS_CODES = ["DT", "DAE", "UUE", "FSMTR", "NOIRR"]
# Assessment targets are our own choice (docs/assumptions.md). Edit here only.
PRIMARY_AMOUNT_TARGET = "final_net_bill_amoun"
SECOND_AMOUNT_TARGET = "amount"
AMOUNT_TARGETS = [PRIMARY_AMOUNT_TARGET, SECOND_AMOUNT_TARGET]
AMOUNT_TARGET = PRIMARY_AMOUNT_TARGET  # the one used to rank areas

# An area needs at least this many training rows, else we use the level above it
MIN_AREA_ROWS = 1
# "Worst feeders" share used to judge ranking quality
TOP_FRACTION = 0.2

# Feeder model
CV_FOLDS = 5
# Words looked for in feeder names. Edit after seeing your names (locally).
NAME_KEYWORDS = [
    "RURAL", "TOWN", "URBAN", "INDUSTR", "AGRI", "IRRIG",
    "WATER", "HOSPITAL", "MARKET", "COLONY",
]
# Small, strongly regularised trees, so the model cannot memorise single feeders
LGBM_PARAMS = {
    "objective": "regression_l1",
    "n_estimators": 1500,  # upper limit; early stopping picks the real number
    "learning_rate": 0.02,
    "num_leaves": 15,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
    "random_state": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 4,
    "verbosity": -1,
}
EARLY_STOPPING_ROUNDS = 100

# Inspection models
INSPECTION_PARAMS = {
    "learning_rate": 0.02,
    "num_leaves": 15,
    "min_data_in_leaf": 100,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "lambda_l2": 5.0,
    # extra smoothing, because there are many small areas
    "cat_smooth": 20.0,
    "cat_l2": 20.0,
    "min_data_per_group": 100,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}
INSPECTION_MAX_TREES = 1500
# Class weight strength to try: 0 = none, 0.5 = gentle, 1 = fully balanced
CLASS_WEIGHT_POWERS = [0.0, 0.5, 1.0]
MAX_CLASS_WEIGHT = 20.0

# Which method to use for each task: "lightgbm" or "baseline" (pick the VAL winner)
FEEDER_METHOD = "lightgbm"
TYPE_METHOD = "lightgbm"
# Amount method per target, chosen from the table printed by evaluate_all.py
AMOUNT_CANDIDATES = [
    "area_median", "single_l1", "tweedie", "two_part_expected", "two_part_median",
]
AMOUNT_METHODS = {PRIMARY_AMOUNT_TARGET: "single_l1", SECOND_AMOUNT_TARGET: "single_l1"}
TWEEDIE_VARIANCE_POWER = 1.5

# Hotspot lists and evidence sheets
OUTPUT_DIR = ROOT / "outputs" / "hotspots"
FIT_SPLITS = ("train",)  # what the hotspot lists learn from
EVIDENCE_TOP_N = 10      # sheets written per list
MIN_FEEDER_MONTHS = 6    # fewer months than this = low confidence
MIN_HISTORY = 30         # fewer past inspections than this = "uncertain" area
MIN_CELL = 10            # hide observed figures for groups smaller than this
SHRINK_STRENGTH = 30     # pulls small areas towards the overall figure
RECENT_DAYS = 180        # window used for an area's expected assessment

# Metrics (reasons in docs/assumptions.md)
FEEDER_METRICS = ["WAPE %", "MAE"]
AMOUNT_METRICS = ["MAE", "WAPE %", "MedAE"]
AMOUNT_SELECT_METRIC = "MAE (INR)"
TYPE_MAIN_METRIC = "macro-F1"
COLLECTION_EFF_CAP = 1.0  # collection efficiency counts as at most 100%
METRICS_DIR = ROOT / "outputs" / "metrics"

# Prediction files
PREDICTION_DIR = ROOT / "outputs" / "predictions"
FEEDER_PREDICTION_FILE = "feeder_energy_monthly_predictions.csv"
INSPECTION_PREDICTION_FILE = "enforcement_inspections_predictions.csv"
ROW_ID = "row_id"
CONFIDENCE_COLUMN = "irregularity_confidence"
DERIVED_FEEDER_COLUMNS = [
    "billing_efficiency_pct", "collection_efficiency_pct", "atc_loss_pct",
]
FEEDER_PREDICTION_COLUMNS = (
    [ROW_ID, FEEDER_ID, "month"] + FEEDER_TARGETS + DERIVED_FEEDER_COLUMNS
)
INSPECTION_PREDICTION_COLUMNS = (
    [ROW_ID, INSPECTION_ID, "inspection_date", CLASS_TARGET]
    + AMOUNT_TARGETS + [CONFIDENCE_COLUMN]
)
AMOUNT_DECIMALS = {PRIMARY_AMOUNT_TARGET: 2, SECOND_AMOUNT_TARGET: 0}

# Never model inputs: ids and row order (old ids were ordered by outcome)
FORBIDDEN_FEATURES = [INSPECTION_ID, ROW_ID, "index"]
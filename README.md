# InspectFirst

An AI "where to inspect first" engine for electricity distribution companies, built
for the Odisha Energy Innovation Hackathon 2027, Problem 3 (AT&C loss reduction and
power theft detection).

It produces ranked, explainable lists of feeders and areas. A human verifies every
lead. It does not decide that theft happened and it never triggers a penalty.

## What it does

1. **Feeder audit.** Predicts billed energy, billed amount and collected amount from a
   feeder's input energy, month and name, then works out billing loss, collection loss
   and AT&C loss.
2. **Inspection outcome.** Predicts the irregularity code and two assessment amounts from
   the inspection date and area only.
3. **Hotspot ranking.** Lists feeders by energy lost beyond a typical feeder, and areas
   by typical assessment per inspection, with a reason and a one-page evidence sheet.

Feeders and areas are ranked separately because inspections cannot be linked to feeders.

## How to reproduce

Written for Windows, Python 3.13, no GPU. Run all commands from the project folder.

### 1. Install

```bat
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
```

### 2. Place the data

The data is **not** in this repository. Get the Statement 3 package from the organisers
and place these six files exactly here:

```
data\statement_3\train\feeder_energy_monthly.parquet
data\statement_3\train\enforcement_inspections.parquet
data\statement_3\val\feeder_energy_monthly.parquet
data\statement_3\val\enforcement_inspections.parquet
data\statement_3\test\feeder_energy_monthly.parquet
data\statement_3\test\enforcement_inspections.parquet
```

### 3. Run the scripts in this order

| Step | Command | What it does | Needed for dashboard |
|---|---|---|---|
| 1 | `.venv\Scripts\python scripts\check_data.py` | Column names, types and counts | no |
| 2 | `.venv\Scripts\python scripts\run_baselines.py` | Simple baselines on val | no |
| 3 | `.venv\Scripts\python scripts\run_feeder_model.py` | Feeder model details | no |
| 4 | `.venv\Scripts\python scripts\run_inspection_model.py` | Inspection model details | no |
| 5 | `.venv\Scripts\python scripts\evaluate_all.py` | All metrics for every method; use it to set `AMOUNT_METHODS` | no |
| 6 | `.venv\Scripts\python scripts\run_robustness.py` | Effect of removing months, feeders or consumers | no |
| 7 | `.venv\Scripts\python scripts\run_predict.py` | Prediction files for val and test | no |
| 8 | `.venv\Scripts\python scripts\validate_predictions.py` | Checks the prediction files | no |
| 9 | `.venv\Scripts\python scripts\run_hotspots.py` | Ranked lists and evidence sheets | yes |
| 10 | `.venv\Scripts\python scripts\export_aggregates.py` | Aggregated files in `outputs\aggregates` | yes |
| 11 | `.venv\Scripts\python scripts\build_dashboard.py` | Dashboard in `outputs\dashboard\index.html` | yes |

All decisions (targets, methods, metrics, file names and columns, ranking settings)
are in `src\config.py`. Random seeds are fixed.

## Dashboard

A single web page with the loss totals, ranked feeder and area lists, the mix of past
irregularity codes and a baseline-versus-model table.

- `export_aggregates.py` saves only aggregated results, with small groups hidden, to
  `outputs\aggregates`.
- `build_dashboard.py` reads only those files, so it runs **without the raw data**.
- `build_dashboard.py --demo` writes `demo.html` with feeder ids and area names hidden,
  for screen recording.
- Open `outputs\dashboard\index.html` in a browser.

## Method

- **Baselines:** average feeder ratios by calendar month; commonest irregularity code and
  median amount per area, falling back to a larger area when one is unseen.
- **Models:** LightGBM. The feeder model predicts three ratios and multiplies back.
  For amounts, a single model, a Tweedie model and a two-part model are compared.
- **No leakage:** models see only columns that test provides. Consumer ids and row order
  are never features, and a run-time check enforces this. Test is never used to fit or tune.

## Irregularity codes

The five codes are known, but their full meanings are unconfirmed by the utility:

| Code | Meaning (likely, unconfirmed) |
|---|---|
| DT | direct tapping or hooking |
| UUE | unauthorised use of electricity |
| FSMTR | faulty or stopped meter |
| NOIRR | no irregularity |
| DAE | unknown |

## Choices made

I asked the organisers about the assessment target, file format and metrics. Their reply
(Dr Sanjay):

> 1. Assessment-amount column: "Please make your assumption. Accordingly, the construct
>    will be defined by you."
> 2. Prediction-file format: "This will be based on domain knowledge that your team has."
> 3. Scoring metrics: "This will be the evaluation of your performance. Hence, you have to
>    decide the metrics that are appropriate for the problem statement."

So these are my own design decisions:

- **Primary amount:** `final_net_bill_amoun`, the final assessed bill.
- **Second amount:** `amount`, predicted separately because its meaning is unconfirmed.
- **Metrics:** WAPE and MAE for feeder figures, macro-F1 for the irregularity code, MAE
  for amounts.

Details: [docs/assumptions.md](docs/assumptions.md) and
[docs/prediction_format.md](docs/prediction_format.md).

## Limitations

- There are no confirmed theft/no-theft labels, so this cannot detect theft.
- Past inspections were probably aimed at suspected places, so areas with little history
  are marked "uncertain" rather than clean.
- Only input energy and name are known for a new feeder, so estimates need checking.
- Only date and area are known before an inspection, so predictions for one consumer are
  weak. Very rare codes are hard to predict.
- Sums of predicted amounts are not forecasts of total recovery.

## Data rules

The data is confidential. `data/`, `outputs/` and data file types are in `.gitignore`.
Only code and documentation are committed.
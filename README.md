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
2. **Inspection outcome.** Predicts the irregularity type and assessment amount from
   the inspection date and area only.
3. **Hotspot ranking.** Lists feeders by energy lost beyond a typical feeder, and areas
   by typical assessment per inspection, with a reason and a one-page evidence sheet.

Feeders and areas are ranked separately because inspections cannot be linked to feeders.

## Setup (Windows, Python 3.13, no GPU)

```bat
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Put the data, which is **not** included, in `data\statement_3\{train,val,test}\`:
`feeder_energy_monthly.parquet` and `enforcement_inspections.parquet`.

## Run order

| Command (`.venv\Scripts\python ...`) | What it does |
|---|---|
| `check_data.py` | Column names, types and counts |
| `run_baselines.py` | Simple baselines, scored on val |
| `run_feeder_model.py` | Feeder model against its baseline |
| `run_inspection_model.py` | Inspection models against their baselines |
| `run_hotspots.py` | Ranked lists and evidence sheets in `outputs\hotspots` |
| `run_robustness.py` | Effect of removing months, feeders or consumers |
| `run_predict.py` | Refit on train+val and write test predictions |

`src\config.py` chooses `lightgbm` or `baseline` for each task.

## Method

- **Baselines:** average feeder ratios by calendar month; commonest irregularity type and
  median assessment per area, falling back to a larger area when one is unseen.
- **Models:** LightGBM. The feeder model predicts three ratios (billed/input, rupees per
  unit, collected/billed) and multiplies back.
- **No leakage:** each table has one `FEATURE_COLUMNS` list built only from columns that
  test provides. Feeder cross-validation is grouped by feeder; inspection
  cross-validation is grouped by section and day. Test is never used to fit or tune.

## Choices we made

The organisers asked teams to define the assessment target, file format and metrics.

**Assessment amount:** `final_net_bill_amoun`, described in the data dictionary as the
final assessed bill amount.

**Metrics**

| Target | Metrics | Why |
|---|---|---|
| Billed energy, billed and collected amount | WAPE (main), MAE | WAPE is a percentage of the total, so it is easy to read across feeder sizes |
| Loss ranking | Spearman, top-20% hit rate, loss MAE per feeder | The product is a ranking |
| Irregularity type | Macro-F1 (main), precision and recall per class | Rare types count as much as common ones |
| Assessment amount | MAE (main), WAPE | MAE is less dominated by very large bills than squared error |

**Prediction files** (UTF-8 CSV in `outputs\predictions`, rows in the same order as the
test files; `row_id` is the row position, starting at 0)

`feeder_energy_monthly_predictions.csv`: `row_id`, `month`, `feeder_mask_id`,
`billed_energy_kwh`, `amount_billed_inr`, `amount_collected_inr`,
`billing_efficiency_pct`, `collection_efficiency_pct`, `atc_loss_pct`

`enforcement_inspections_predictions.csv`: `row_id`, `consumer_id`, `inspection_date`,
`irregularity_found`, `final_net_bill_amoun`

Collection efficiency is capped at 100%.
AT&C loss = (1 - billing efficiency x collection efficiency) x 100.

## Limitations

- There are no confirmed theft/no-theft labels, so this cannot detect theft.
- Past inspections were probably aimed at suspected places, so areas with little history
  are marked "uncertain" rather than clean.
- Only input energy and name are known for a new feeder, so estimates need checking.
- Only date and area are known before an inspection, so predictions for one consumer are
  weak. Very rare irregularity types are hard to predict.
- The amount model predicts a typical bill, so sums of predictions are not forecasts of
  total recovery.
- Meanings of the irregularity codes are not confirmed.

## Data rules

The data is confidential. `data/`, `outputs/` and data file types are in `.gitignore`.
Only code and documentation are committed.
# Prediction file format

Two UTF-8 CSV files per split, with a header row, comma separators and no missing values.
There is one row per row of the source file, **in the same order**.

- `outputs\predictions\test\`: learned from train and val.
- `outputs\predictions\val\`: learned from train only, for checking.

To join, use `row_id` (0-based position in the source file) and confirm with the natural
keys. `consumer_id` alone is not unique.

## feeder_energy_monthly_predictions.csv

| Column | Type | Meaning |
|---|---|---|
| `row_id` | integer | Position in the source file, from 0 |
| `feeder_mask_id` | text | Feeder id, as in the source |
| `month` | date `YYYY-MM-DD` | Month, as in the source |
| `billed_energy_kwh` | number, >= 0 | Predicted billed energy, never above input |
| `amount_billed_inr` | number, >= 0 | Predicted amount billed |
| `amount_collected_inr` | number, >= 0 | Predicted amount collected (may exceed billed: arrears) |
| `billing_efficiency_pct` | number | 100 x billed energy / input energy |
| `collection_efficiency_pct` | number, max 100 | 100 x collected / billed, capped at 100. Set to 100 if nothing is billed |
| `atc_loss_pct` | number | (1 - billing efficiency x collection efficiency) x 100, using fractions |

## enforcement_inspections_predictions.csv

| Column | Type | Meaning |
|---|---|---|
| `row_id` | integer | Position in the source file, from 0 |
| `consumer_id` | text | Hashed consumer id, as in the source |
| `inspection_date` | date (with time only if the source has one) | As in the source |
| `irregularity_found` | text | Predicted code: DT, DAE, UUE, FSMTR or NOIRR |
| `final_net_bill_amoun` | number, >= 0 | Predicted final assessed bill (INR) |
| `amount` | number, >= 0, whole rupees | Predicted `amount` column (INR); meaning unconfirmed |
| `irregularity_confidence` | number, 0 to 1 | Model score for the chosen code |

`irregularity_confidence` is a relative score, not a calibrated probability, because rare
codes may be given extra weight in training.

## Validation

```bat
.venv\Scripts\python scripts\validate_predictions.py
```

It checks columns, row counts, order, keys, numeric types, NaN and infinity,
non-negative amounts, billed energy against input, the collection cap, valid codes and
the confidence range.
# Assumptions and design decisions

## Why these are my choices

I asked the organisers three questions about Problem 3. Their reply (Dr Sanjay):

> 1. Assessment-amount column: "Please make your assumption. Accordingly, the construct
>    will be defined by you."
> 2. Prediction-file format: "This will be based on domain knowledge that your team has."
> 3. Scoring metrics: "This will be the evaluation of your performance. Hence, you have to
>    decide the metrics that are appropriate for the problem statement."

There is no official target column, file format or metric list, so each is defined here.

## 1. Primary amount target: `final_net_bill_amoun`

- **Reason:** it is the final, settled assessment and the closest to what the utility can
  recover.
- **Alternative:** `prov_net_bill_amount`. It is usually equal to the final figure, so it
  is not a different construct, but it is only the first assessment.
- **If told otherwise:** change `PRIMARY_AMOUNT_TARGET` in `src\config.py`.

## 2. Second amount target: `amount`

- **Reason:** my check on train showed it is not a rounded copy of the final amount. They
  often differ, and `amount` is zero far more often. What it represents is unconfirmed, so
  it is predicted separately and never used in place of the final amount.
- **Alternative:** ignore it, or treat it as the same quantity.
- **If told otherwise:** change `SECOND_AMOUNT_TARGET`, or make it the primary.

## 3. Zeros in the amounts

- **Decision:** compare five methods for each amount: area median, a single LightGBM
  model (absolute error on log1p), Tweedie, and a two-part model (chance the amount is
  above zero, plus a model for the size of non-zero amounts). The two-part model is
  combined in two ways: expected value, and typical value (zero unless the chance is above
  one half). The method with the lowest val MAE is set in `AMOUNT_METHODS`.
- **Reason:** amounts have many zeros and are probably skewed. An expected value suits
  totals, while MAE rewards a typical value, so both are tested.
- **Alternative:** always use the two-part expected value.
- **Note:** val is used to choose, so the chosen method's val score is slightly optimistic.
- **If told otherwise:** edit `AMOUNT_METHODS`.

## 4. Prediction files

- **Decision:** one CSV per table, same order as test, with `row_id` and natural keys.
- **Reason:** readable anywhere and joinable even though `consumer_id` repeats.
- **Alternative:** Parquet, or joining on keys only.
- **If told otherwise:** edit the file names and column lists in `src\config.py`; a new
  file type needs a change in `src\submission.py`.

## 5. Metrics

| Target | Metrics | Why it fits the real use |
|---|---|---|
| Feeder energy and amounts | WAPE (main), MAE | The utility cares about how much of the total energy and money is wrong, whatever the feeder size |
| Loss ranking | Spearman, top-20% hit rate, loss MAE per feeder | Officers act on the top of a list, so the order matters most |
| Irregularity code | Macro-F1 (main), precision and recall per code | Rare codes need different action and should not be hidden by the common one |
| Assessment amounts | MAE (main), WAPE, median absolute error, zero/non-zero precision, recall and average precision | MAE is an error in rupees that is less dominated by very large bills than squared error |

- **Alternative:** RMSE for amounts and accuracy for codes; both can look good while
  missing what matters.
- **If told otherwise:** add the function in `src\metrics.py` and name it in the metric
  lists in `src\config.py`.

## 6. AT&C loss formula

- **Decision:** billing efficiency = billed energy / input energy; collection efficiency =
  collected / billed; AT&C loss = (1 - billing x collection) x 100.
- **Reason:** separates unbilled energy from unpaid bills, which need different action.
- **Alternative:** a single loss figure from energy only.
- **If told otherwise:** edit `add_losses` in `src\metrics.py` and `feeder_table` in
  `src\submission.py`.

## 7. Collection efficiency capped at 100%

- **Reason:** collections above billing are arrears from earlier months and should not hide
  this month's billing loss.
- **Alternative:** no cap.
- **If told otherwise:** change `COLLECTION_EFF_CAP`.

## 8. Unseen feeders

- **Decision:** features come only from the feeder's own input series and name. No past
  billing ratio is used, because test feeders have no billing history.
- **Alternative:** borrow figures from neighbouring feeders or other data sets.
- **If told otherwise:** (for example, past billing is provided) add it in
  `src\feeder_features.py` and `FEATURE_COLUMNS`.

## 9. Inspection features

- **Decision:** date parts, the four area levels and area activity shares. `consumer_id`,
  row position and id order are never used.
- **Reason:** only date and area are known before a visit, and the source ids were ordered
  in a way that tracked the outcome, so they were re-hashed.
- **Alternative:** none that is safe.

## 10. Irregularity codes

Meanings are unconfirmed pending the utility: likely DT = direct tapping, UUE =
unauthorised use, FSMTR = faulty or stopped meter, NOIRR = no irregularity; DAE unknown.
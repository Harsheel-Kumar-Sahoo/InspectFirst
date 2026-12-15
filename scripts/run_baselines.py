"""Job: fit both baselines on train and score them on val.
Imports: pandas, src modules. Exports: nothing (run as a script)."""
import pandas as pd

from src import config, data_io, feeder_baseline, inspection_baseline, metrics


def run_feeders():
    train = data_io.load_feeders("train")
    val = data_io.load_feeders("val")
    pred = feeder_baseline.predict(feeder_baseline.fit(train), val)

    print("\nFEEDER BASELINE (val)")
    for col in config.FEEDER_TARGETS:
        print(f"  {col}: WAPE {metrics.wape(val[col], pred[col]):.2f}%"
              f"  MAE {metrics.mae(val[col], pred[col]):.0f}")

    # Score only rows where the actual figures exist
    complete = val[config.FEEDER_TARGETS].notna().all(axis=1)
    actual_month = metrics.add_losses(val[complete])
    pred_month = metrics.add_losses(pred[complete])
    for col in ["billing_loss", "collection_loss", "atc_loss"]:
        print(f"  {col} per feeder-month: MAE "
              f"{metrics.mae(actual_month[col], pred_month[col]):.2f} points")

    quality = metrics.ranking_quality(
        metrics.feeder_losses(val[complete]), metrics.feeder_losses(pred[complete])
    )
    print(f"  ranking: feeders {quality['feeders']}, Spearman {quality['spearman']:.3f},"
          f" top-{quality['top_k']} hit rate {quality['top_k_hit_rate']:.2f}")


def run_inspections():
    train = data_io.load_inspections("train")
    val = data_io.load_inspections("val")

    target = config.CLASS_TARGET
    train[target] = inspection_baseline.clean_labels(train[target])
    val[target] = inspection_baseline.clean_labels(val[target])
    model = inspection_baseline.fit(train, target, "mode")
    scored = val[target].notna()
    pred = inspection_baseline.predict(model, val[scored])

    print("\nINSPECTION TYPE BASELINE (val)")
    metrics.class_report(val.loc[scored, target].astype(str), pred.astype(str))

    amount = config.AMOUNT_TARGET
    if not amount:
        print("\nAmount baseline skipped: set AMOUNT_TARGET in src/config.py")
        return
    for df in (train, val):
        df[amount] = pd.to_numeric(df[amount], errors="coerce")
    print("\nASSESSMENT AMOUNT BASELINE (val)")
    for how in ("mean", "median"):
        model = inspection_baseline.fit(train, amount, how)
        pred = inspection_baseline.predict(model, val).astype(float)
        print(f"  area {how}: MAE {metrics.mae(val[amount], pred):.2f}")


if __name__ == "__main__":
    run_feeders()
    run_inspections()
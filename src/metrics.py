"""Job: scoring functions and the AT&C loss formula.
Imports: numpy, pandas, sklearn, src.config. Exports: wape, mae, add_losses,
feeder_losses, ranking_quality, feeder_scores, print_comparison, inspection_scores,
class_report, median_ae, amount_scores."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_fscore_support,
    precision_score, recall_score,
)

from src import config


def _clean(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    keep = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[keep], y_pred[keep]


def mae(y_true, y_pred):
    y_true, y_pred = _clean(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def wape(y_true, y_pred):
    """Total absolute error as a percentage of the total actual value."""
    y_true, y_pred = _clean(y_true, y_pred)
    return float(100 * np.abs(y_true - y_pred).sum() / np.abs(y_true).sum())


def median_ae(y_true, y_pred):
    y_true, y_pred = _clean(y_true, y_pred)
    return float(np.median(np.abs(y_true - y_pred)))


METRIC_FUNCTIONS = {"MAE": mae, "WAPE %": wape, "MedAE": median_ae}


def amount_scores(actual, predicted, probability=None):
    """Amount metrics in rupees and on log(1 + rupees). If the method gives
    P(amount > 0), also how well it tells zero from non-zero."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    keep = np.isfinite(actual)
    actual, predicted = actual[keep], np.clip(predicted[keep], 0, None)
    scores = {}
    for name in config.AMOUNT_METRICS:
        scores[f"{name} (INR)"] = METRIC_FUNCTIONS[name](actual, predicted)
    log_a, log_p = np.log1p(np.clip(actual, 0, None)), np.log1p(predicted)
    scores["MAE (log)"] = mae(log_a, log_p)
    scores["MedAE (log)"] = median_ae(log_a, log_p)
    precision = recall = average = np.nan
    if probability is not None:
        probability = np.asarray(probability, float)[keep]
        nonzero = actual > 0
        flagged = probability > 0.5
        precision = float(precision_score(nonzero, flagged, zero_division=0))
        recall = float(recall_score(nonzero, flagged, zero_division=0))
        average = float(average_precision_score(nonzero, probability))
    scores["non-zero precision"] = precision
    scores["non-zero recall"] = recall
    scores["non-zero average precision"] = average
    return scores


def add_losses(df):
    """Add billing, collection and AT&C loss (%) from energy and money totals."""
    out = df.copy()
    billing_eff = out["billed_energy_kwh"] / out["input_energy_kwh"].replace(0, np.nan)
    collection_eff = (
        out["amount_collected_inr"] / out["amount_billed_inr"].replace(0, np.nan)
    ).clip(upper=config.COLLECTION_EFF_CAP)
    out["billing_loss"] = 100 * (1 - billing_eff)
    # billing_loss + collection_loss = atc_loss, exactly
    out["collection_loss"] = 100 * billing_eff * (1 - collection_eff)
    out["atc_loss"] = 100 * (1 - billing_eff * collection_eff)
    return out


def feeder_losses(df):
    """One row per feeder: add up its months first, then compute losses."""
    cols = ["input_energy_kwh"] + config.FEEDER_TARGETS
    complete = df.dropna(subset=cols)
    totals = complete.groupby(config.FEEDER_ID)[cols].sum()
    return add_losses(totals)


def ranking_quality(actual, predicted, column="atc_loss"):
    """How well a predicted loss orders the feeders."""
    both = pd.concat(
        [actual[column].rename("a"), predicted[column].rename("p")], axis=1
    ).dropna()
    k = max(1, int(round(config.TOP_FRACTION * len(both))))
    overlap = len(set(both["a"].nlargest(k).index) & set(both["p"].nlargest(k).index))
    return {
        "feeders": len(both),
        # Spearman = correlation of the ranks (this way scipy is not needed)
        "spearman": float(both["a"].rank().corr(both["p"].rank())),
        "top_k": k,
        "top_k_hit_rate": overlap / k,
    }


def feeder_scores(actual, predicted):
    """All feeder metrics for one set of predictions, as {name: value}."""
    scores = {}
    for col in config.FEEDER_TARGETS:
        for name in config.FEEDER_METRICS:
            scores[f"{col} {name}"] = METRIC_FUNCTIONS[name](actual[col], predicted[col])

    complete = actual[config.FEEDER_TARGETS].notna().all(axis=1)
    month_a = add_losses(actual[complete])
    month_p = add_losses(predicted[complete])
    feeder_a = feeder_losses(actual[complete])
    feeder_p = feeder_losses(predicted[complete])
    for col in ["billing_loss", "collection_loss", "atc_loss"]:
        quality = ranking_quality(feeder_a, feeder_p, col)
        scores[f"{col} MAE per feeder-month"] = mae(month_a[col], month_p[col])
        scores[f"{col} MAE per feeder"] = mae(feeder_a[col], feeder_p[col])
        scores[f"{col} rank Spearman"] = quality["spearman"]
        scores[f"{col} top-{quality['top_k']} hit rate"] = quality["top_k_hit_rate"]
    return scores


def print_comparison(title, results):
    """results: {method name: scores dict}. Prints them side by side."""
    print(f"\n{title}")
    print(f"  {'metric':<40}" + "".join(f"{name:>19}" for name in results))
    for metric in next(iter(results.values())):
        cells = "".join(
            f"{'-':>19}" if pd.isna(scores[metric]) else f"{scores[metric]:>19.3f}"
            for scores in results.values()
        )
        print(f"  {metric:<40}{cells}")


def inspection_scores(y_true, y_pred, classes):
    """Macro-F1 and per-class scores as {name: value}. Class names are masked:
    class_1 is the first of `classes`, class_2 the second, and so on."""
    present = [c for c in classes if c in set(y_true)]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average=None, zero_division=0
    )
    scores = {"macro-F1": float(np.mean(f1))}
    for i, name in enumerate(present):
        number = classes.index(name) + 1
        scores[f"class_{number} precision"] = float(precision[i])
        scores[f"class_{number} recall"] = float(recall[i])
        scores[f"class_{number} f1"] = float(f1[i])
    return scores


def class_report(y_true, y_pred):
    """Macro-F1 and per-class scores. Class names are masked (NDA)."""
    labels = sorted(set(y_true))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    print(f"  macro-F1: {macro:.3f}")
    for i in range(len(labels)):
        print(
            f"  class_{i + 1}: precision {precision[i]:.3f}  recall {recall[i]:.3f}"
            f"  f1 {f1[i]:.3f}  rows {int(support[i])}"
        )
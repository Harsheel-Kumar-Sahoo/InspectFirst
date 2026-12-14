"""Job: scoring functions and the AT&C loss formula.
Imports: numpy, pandas, sklearn, src.config. Exports: wape, mae, add_losses,
feeder_losses, ranking_quality, class_report."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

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


def add_losses(df):
    """Add billing, collection and AT&C loss (%) from energy and money totals."""
    out = df.copy()
    billing_eff = out["billed_energy_kwh"] / out["input_energy_kwh"].replace(0, np.nan)
    collection_eff = (
        out["amount_collected_inr"] / out["amount_billed_inr"].replace(0, np.nan)
    ).clip(upper=1.0)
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


def ranking_quality(actual, predicted):
    """How well predicted AT&C loss orders the feeders."""
    both = pd.concat(
        [actual["atc_loss"].rename("a"), predicted["atc_loss"].rename("p")], axis=1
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
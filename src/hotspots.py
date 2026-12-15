"""Job: turn feeder figures and inspection predictions into ranked lists with
plain-language reasons.
Imports: numpy, pandas, src modules.
Exports: typical_losses, rank_feeders, rank_areas, backtest_areas."""
import numpy as np
import pandas as pd

from src import config, metrics
from src.inspection_features import area_keys


def _losses_per_feeder(monthly):
    """One row per feeder from monthly figures (actual or estimated)."""
    cols = ["input_energy_kwh"] + config.FEEDER_TARGETS
    complete = monthly.dropna(subset=cols)
    table = metrics.feeder_losses(complete)
    table["months"] = complete.groupby(config.FEEDER_ID).size()
    # Nothing billed at all: the loss is 100%, even though collection is undefined
    nothing = table["billed_energy_kwh"] == 0
    table.loc[nothing, "atc_loss"] = 100.0
    table.loc[nothing, "collection_loss"] = 0.0
    return table


def typical_losses(measured):
    """The middle feeder among those with real billing data."""
    table = _losses_per_feeder(measured)
    return table[["billing_loss", "collection_loss", "atc_loss"]].median().to_dict()


def _feeder_reason(row, typical):
    if pd.isna(row["atc_loss"]):
        return "none", "Not enough billing data to judge this feeder."
    head = f"AT&C loss {row['atc_loss']:.1f}% against a typical {typical['atc_loss']:.1f}%."
    if row["atc_loss"] <= typical["atc_loss"]:
        return "none", head + " Not above typical, so not a priority."
    billing_gap = row["billing_loss"] - typical["billing_loss"]
    collection_gap = row["collection_loss"] - typical["collection_loss"]
    if billing_gap >= collection_gap:
        return "billing", head + (
            " The main gap is energy supplied but not billed. Check feeder and"
            " consumer meters, billing records and possible unauthorised use."
        )
    return "collection", head + (
        " The main gap is money billed but not collected. Follow up unpaid"
        " bills; this alone does not suggest theft."
    )


def rank_feeders(monthly, typical):
    """Rank by energy lost per month beyond what a typical feeder would lose."""
    table = _losses_per_feeder(monthly)
    table["monthly_input_kwh"] = table["input_energy_kwh"] / table["months"]
    above = (table["atc_loss"] - typical["atc_loss"]).clip(lower=0)
    table["excess_kwh_per_month"] = table["monthly_input_kwh"] * above / 100
    reasons = [_feeder_reason(row, typical) for _, row in table.iterrows()]
    table["main_gap"] = [gap for gap, _ in reasons]
    table["reason"] = [text for _, text in reasons]
    table["confidence"] = np.where(
        table["months"] >= config.MIN_FEEDER_MONTHS, "normal", "low"
    )
    # Above-typical feeders first. Among them, "normal" confidence first, so a
    # single odd month cannot top the list.
    table["above_typical"] = table["excess_kwh_per_month"] > 0
    table = table.sort_values(
        ["above_typical", "confidence", "excess_kwh_per_month", "atc_loss"],
        ascending=False,
    ).drop(columns="above_typical").reset_index()
    table.insert(0, "rank", range(1, len(table) + 1))
    return table


def _area_reason(row, overall):
    text = (
        f"A typical inspection here is assessed at about INR {row['expected_inr']:,.0f}"
        f" ({row['expected_inr'] / overall:.1f} times the overall figure)."
        f" Likely type: {row['likely_type']}."
        f" Past inspections on record: {int(row['past_inspections'])}."
    )
    if row["status"] == "uncertain":
        text += " Too little history: treat this area as unknown, not as clean."
    return text


def rank_areas(rows, types, amounts, depth):
    """rows: inspections from all splits (answers empty where withheld).
    types, amounts: predictions for those rows. depth: 1=circle ... 4=section.
    Returns (ranked table, {area key: observed type shares})."""
    level = config.AREA_LEVELS[depth - 1]
    data = pd.DataFrame({
        "key": area_keys(rows, depth).to_numpy(),
        "date": rows["inspection_date"].to_numpy(),
        "type": types,
        "predicted": amounts,
        "label": rows[config.CLASS_TARGET].astype(object).to_numpy(),
        "actual": rows[config.AMOUNT_TARGET].to_numpy(dtype=float),
    })
    data = data[rows[level].notna().to_numpy()]
    recent_from = data["date"].max() - pd.Timedelta(days=config.RECENT_DAYS)
    overall = data["predicted"].mean()

    records, mixes = [], {}
    for key, group in data.groupby("key"):
        recent = group[group["date"] >= recent_from]
        if recent.empty:
            recent = group
        history = group[group["actual"].notna()]
        n = len(history)
        expected = recent["predicted"].mean()
        shrink = config.SHRINK_STRENGTH
        enough = n >= config.MIN_CELL
        records.append({
            "key": key,
            "area": key.replace("|", " / ").replace("?", "(not recorded)"),
            "past_inspections": n,
            "expected_inr": expected,
            "score": (n * expected + shrink * overall) / (n + shrink),
            "observed_median_inr": history["actual"].median() if enough else np.nan,
            "observed_total_inr": history["actual"].sum() if enough else np.nan,
            "likely_type": recent["type"].astype(str).mode().iloc[0],
            "status": "ok" if n >= config.MIN_HISTORY else "uncertain",
        })
        labels = history["label"].dropna()
        if enough and len(labels):
            mixes[key] = labels.astype(str).value_counts(normalize=True).to_dict()

    table = pd.DataFrame(records)
    # "ok" areas first, then "uncertain" ones, each by score
    table = table.sort_values(["status", "score"], ascending=[True, False])
    table = table.reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    table["reason"] = [_area_reason(row, overall) for _, row in table.iterrows()]
    return table, mixes


def backtest_areas(ranked, val, depth):
    """Does a ranking built without val agree with what val inspections found?"""
    found = pd.DataFrame({
        "key": area_keys(val, depth).to_numpy(),
        "actual": val[config.AMOUNT_TARGET].to_numpy(dtype=float),
    }).groupby("key")["actual"].agg(["median", "count"])
    found = found[found["count"] >= config.MIN_CELL]
    both = ranked.set_index("key").join(found, how="inner")
    both = both[both["status"] == "ok"]
    if len(both) < 5:
        return None
    k = max(1, int(round(config.TOP_FRACTION * len(both))))
    truth = set(both["median"].nlargest(k).index)
    result = {"areas": len(both), "top_k": k}
    for name, column in (("model score", "score"),
                         ("past median only", "observed_median_inr")):
        result[name] = {
            "spearman": float(both[column].rank().corr(both["median"].rank())),
            "hit_rate": len(truth & set(both[column].nlargest(k).index)) / k,
        }
    return result
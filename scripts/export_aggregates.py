"""Job: save everything the dashboard shows as small aggregated files, with
masked ids, in outputs/aggregates. Needs the raw data and run_hotspots.py first.
Imports: json, pandas, src modules, helpers from run_inspection_model.py.
Exports: nothing (run as a script)."""
import json

import pandas as pd

import run_inspection_model as inspection_run
from src import (
    config, data_io, feeder_baseline, feeder_model, inspection_model, metrics,
)

OUT_DIR = config.ROOT / "outputs" / "aggregates"
LEVELS = [("Circle", "circle"), ("Division", "division"),
          ("Sub-division", "sub_division"), ("Section", "section")]


def _read_hotspot(name):
    path = config.OUTPUT_DIR / name
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run run_hotspots.py first.")
    return pd.read_csv(path, dtype={config.FEEDER_ID: str})


def _save(table, name):
    table.to_csv(OUT_DIR / name, index=False, float_format="%.3f")
    print(f"  {name}: {len(table)} rows")


def measured_feeders():
    """Monthly and overall losses, added up over all feeders with billing data."""
    data = pd.concat(
        [data_io.load_feeders(s) for s in ("train", "val")], ignore_index=True
    )
    cols = ["input_energy_kwh"] + config.FEEDER_TARGETS
    data = data.dropna(subset=cols)
    by_month = data.groupby("month")
    monthly = by_month[cols].sum()
    monthly["feeders"] = by_month[config.FEEDER_ID].nunique()
    monthly = metrics.add_losses(monthly[monthly["feeders"] >= config.MIN_CELL])
    monthly = monthly.reset_index()
    monthly["month"] = monthly["month"].dt.strftime("%Y-%m")
    _save(monthly[["month", "feeders", "billing_loss", "collection_loss", "atc_loss"]],
          "monthly_losses.csv")
    total = metrics.add_losses(data[cols].sum().to_frame().T).iloc[0]
    return {name: float(total[name])
            for name in ("billing_loss", "collection_loss", "atc_loss")}


def top_feeders():
    parts, counts = [], {}
    for basis in ("estimated", "measured"):
        table = _read_hotspot(f"feeders_{basis}.csv")
        counts[f"feeders_{basis}"] = len(table)
        counts[f"above_typical_{basis}"] = int((table["excess_kwh_per_month"] > 0).sum())
        # only feeders that lose more than a typical one belong on the list
        above = table[table["excess_kwh_per_month"] > 0]
        top = above.head(config.EVIDENCE_TOP_N).copy()
        top.insert(0, "basis", basis)
        top["sheet"] = [f"feeder_{basis}_{rank:02d}.html" for rank in top["rank"]]
        parts.append(top[[
            "basis", "rank", config.FEEDER_ID, "atc_loss", "billing_loss",
            "collection_loss", "excess_kwh_per_month", "months", "confidence",
            "reason", "sheet",
        ]])
    _save(pd.concat(parts, ignore_index=True), "feeders.csv")
    return counts


def top_areas():
    parts, counts = [], {}
    for level, tag in LEVELS:
        table = _read_hotspot(f"areas_{tag}.csv")
        counts[tag] = {"ranked": len(table),
                       "uncertain": int((table["status"] == "uncertain").sum())}
        top = table.head(config.EVIDENCE_TOP_N).copy()
        top.insert(0, "level", level)
        top["sheet"] = [f"area_{tag}_{rank:02d}.html" for rank in top["rank"]]
        # hide very small counts
        past = top["past_inspections"]
        top["past_inspections"] = past.where(past >= config.MIN_CELL).astype("Int64")
        parts.append(top[[
            "level", "rank", "area", "status", "past_inspections", "expected_inr",
            "observed_median_inr", "likely_type", "sheet",
        ]])
    _save(pd.concat(parts, ignore_index=True), "areas.csv")
    return counts


def type_mix(splits):
    labels = pd.concat(
        [splits[s][config.CLASS_TARGET] for s in ("train", "val")]
    ).dropna().astype(str)
    found = labels.value_counts()
    share = 100 * found / found.sum()
    share = share[found >= config.MIN_CELL].round(1)  # rare codes are left out
    _save(pd.DataFrame({"code": share.index, "share_pct": share.to_numpy()}),
          "type_mix.csv")
    return int(found.sum())


def model_scores(splits):
    """Val scores of baseline and LightGBM, both fitted on train only."""
    rows = []

    def add(task, metric, baseline, model, higher):
        rows.append({"task": task, "metric": metric, "baseline": baseline,
                     "lightgbm": model, "higher_is_better": higher})

    train, val = data_io.load_feeders("train"), data_io.load_feeders("val")
    base = metrics.feeder_scores(
        val, feeder_baseline.predict(feeder_baseline.fit(train), val)
    )
    fitted, _ = feeder_model.fit(train, feeder_model.make_folds(train))
    ours = metrics.feeder_scores(val, feeder_model.predict(fitted, val))
    hit_rate = next(name for name in base if name.startswith("atc_loss top-"))
    for metric, higher in (
        ("billed_energy_kwh WAPE %", False), ("amount_billed_inr WAPE %", False),
        ("amount_collected_inr WAPE %", False), ("atc_loss MAE per feeder", False),
        ("atc_loss rank Spearman", True), (hit_rate, True),
    ):
        add("Feeder", metric, base[metric], ours[metric], higher)

    train, val = splits["train"], splits["val"]
    target, amount = config.CLASS_TARGET, config.AMOUNT_TARGET
    folds = inspection_model.make_folds(train)
    classifier, _, _ = inspection_model.fit_classifier(train, train[target], folds)
    classes = classifier["classes"]
    base = inspection_run.type_scores(
        val, inspection_run.baseline_predict(train, val, target, "mode"), classes
    )
    ours = inspection_run.type_scores(
        val, inspection_model.predict_class(classifier, val), classes
    )
    add("Irregularity type", "macro-F1", base["macro-F1"], ours["macro-F1"], True)

    regressor, _ = inspection_model.fit_amount(train, folds)
    base = inspection_run.amount_scores(
        val, inspection_run.baseline_predict(train, val, amount, "median")
    )
    ours = inspection_run.amount_scores(
        val, inspection_model.predict_amount(regressor, val)
    )
    for metric in base:
        add("Assessment amount", metric, base[metric], ours[metric], False)
    _save(pd.DataFrame(rows), "model_scores.csv")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = inspection_run.load_splits()
    summary = {"measured_losses": measured_feeders()}
    summary.update(top_feeders())
    summary["areas"] = top_areas()
    summary["inspections_with_outcome"] = type_mix(splits)
    model_scores(splits)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
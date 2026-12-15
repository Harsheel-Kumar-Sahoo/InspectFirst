"""Job: build the ranked hotspot lists and evidence sheets in outputs/hotspots.
Imports: html, shutil, pandas, src modules. Exports: nothing (run as a script)."""
import html
import shutil

import pandas as pd

from src import config, data_io, evidence, hotspots, predictors

LEVEL_NAMES = ["Circle", "Division", "Sub-division", "Section"]


def _write(path, text):
    path.write_text(text, encoding="utf-8")


def _link(sheet_name, text):
    return f"<a href='sheets/{sheet_name}'>{html.escape(str(text))}</a>"


def feeder_lists(sheets):
    fit_data = predictors.load_feeder_fit()
    measured = pd.concat(
        [data_io.load_feeders(split) for split in ("train", "val")], ignore_index=True
    )
    estimated = predictors.feeder_predictions(fit_data, data_io.load_feeders("test"))
    typical = hotspots.typical_losses(measured)

    lists = []
    for tag, basis, monthly in (
        ("estimated", "estimated from input energy", estimated),
        ("measured", "measured from billing data", measured),
    ):
        ranked = hotspots.rank_feeders(monthly, typical)
        ranked.to_csv(config.OUTPUT_DIR / f"feeders_{tag}.csv", index=False)
        rows = []
        for _, row in ranked.head(config.EVIDENCE_TOP_N).iterrows():
            name = f"feeder_{tag}_{row['rank']:02d}.html"
            own = monthly[monthly[config.FEEDER_ID] == row[config.FEEDER_ID]]
            _write(sheets / name, evidence.feeder_sheet(row, own, basis, typical))
            rows.append([row["rank"], _link(name, row[config.FEEDER_ID]),
                         html.escape(row["reason"]), row["confidence"]])
        lists.append((f"Feeders, {basis}", ["Rank", "Feeder", "Why", "Confidence"], rows))
        above = int((ranked["excess_kwh_per_month"] > 0).sum())
        low = int((ranked["confidence"] == "low").sum())
        print(f"Feeders ({tag}): {len(ranked)} ranked, {above} above typical loss,"
              f" {low} low confidence")
    return lists


def area_lists(sheets):
    splits = {name: predictors.load_inspection_split(name) for name in config.SPLITS}
    fit_data = pd.concat([splits[s] for s in config.FIT_SPLITS], ignore_index=True)
    rows = pd.concat([splits[s] for s in config.SPLITS], ignore_index=True)
    types, amounts = predictors.inspection_predictions(fit_data, rows)

    # Backtest ranking: history from train only, then compared with val
    is_val = (rows.index >= len(splits["train"])) & (
        rows.index < len(splits["train"]) + len(splits["val"])
    )
    lists = []
    for depth, level in enumerate(LEVEL_NAMES, start=1):
        ranked, mixes = hotspots.rank_areas(rows, types, amounts, depth)
        tag = level.lower().replace("-", "_")
        ranked.drop(columns="key").to_csv(
            config.OUTPUT_DIR / f"areas_{tag}.csv", index=False
        )
        table_rows = []
        for _, row in ranked.head(config.EVIDENCE_TOP_N).iterrows():
            name = f"area_{tag}_{row['rank']:02d}.html"
            _write(sheets / name, evidence.area_sheet(row, level, mixes.get(row["key"])))
            table_rows.append([row["rank"], _link(name, row["area"]),
                               html.escape(row["reason"]), row["status"]])
        lists.append((f"{level}s", ["Rank", "Area", "Why", "Status"], table_rows))
        uncertain = int((ranked["status"] == "uncertain").sum())
        print(f"{level}: {len(ranked)} ranked, {uncertain} uncertain")

        if "val" not in config.FIT_SPLITS:
            earlier, _ = hotspots.rank_areas(
                rows[~is_val], types[~is_val], amounts[~is_val], depth
            )
            result = hotspots.backtest_areas(earlier, splits["val"], depth)
            if result is None:
                print("  backtest: too few areas to judge")
                continue
            for name in ("model score", "past median only"):
                print(f"  backtest {name:<18} areas {result['areas']},"
                      f" Spearman {result[name]['spearman']:.3f},"
                      f" top-{result['top_k']} hit rate {result[name]['hit_rate']:.2f}")
    return lists


def main():
    sheets = config.OUTPUT_DIR / "sheets"
    shutil.rmtree(sheets, ignore_errors=True)  # no stale sheets from earlier runs
    sheets.mkdir(parents=True, exist_ok=True)

    lists = feeder_lists(sheets) + area_lists(sheets)
    _write(config.OUTPUT_DIR / "index.html", evidence.index_page(lists))
    print(f"\nSheets written: {len(list(sheets.glob('*.html')))}")
    print(f"Open: {config.OUTPUT_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
"""Job: build the dashboard web page from outputs/aggregates only (no raw data).
Run with --demo to hide feeder ids and area names for screen recording.
Imports: argparse, html, json, pandas, src.config. Exports: nothing."""
import argparse
import html
import json

import pandas as pd

from src import config

IN_DIR = config.ROOT / "outputs" / "aggregates"
OUT_DIR = config.ROOT / "outputs" / "dashboard"

STYLE = """<style>
:root { --bg:#ffffff; --text:#191919; --soft:#666666; --line:#dddddd;
        --card:#f6f6f6; --one:#257de0; --two:#f47230; --note:#fff4d6; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#191919; --text:#efefef; --soft:#9c9c9c; --line:#383838;
          --card:#242424; --one:#338ced; --two:#e76624; --note:#3a3220; }
}
body { font-family: Segoe UI, Arial, sans-serif; background: var(--bg);
       color: var(--text); max-width: 1000px; margin: 0 auto; padding: 16px;
       font-size: 15px; }
h1 { margin-bottom: 4px; } h2 { margin-top: 32px; font-size: 19px; }
.soft { color: var(--soft); } a { color: var(--one); }
.note { background: var(--note); padding: 10px; border-radius: 6px; }
.tiles { display: flex; flex-wrap: wrap; gap: 10px; }
.tile { background: var(--card); border-radius: 8px; padding: 12px 16px; flex: 1 1 180px; }
.tile b { display: block; font-size: 28px; }
table { border-collapse: collapse; width: 100%; }
td, th { border-bottom: 1px solid var(--line); padding: 6px; text-align: left;
         vertical-align: top; }
.scroll { overflow-x: auto; }
.bars { display: grid; grid-template-columns: 90px 1fr 60px; gap: 6px 10px;
        align-items: center; }
.track { display: flex; gap: 2px; height: 14px; }
.track span { display: block; height: 14px; border-radius: 0 4px 4px 0; }
.one { background: var(--one); } .two { background: var(--two); }
.key { display: inline-block; width: 10px; height: 10px; margin: 0 4px 0 12px; }
summary { cursor: pointer; }
h3 summary { font-size: 16px; }
</style>"""


def _load(name):
    path = IN_DIR / name
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run export_aggregates.py first.")
    return pd.read_csv(path, dtype={config.FEEDER_ID: str, "likely_type": str, "code": str})


def _e(value):
    return html.escape(str(value))


def _fmt(value, pattern="{:,.0f}"):
    return "not shown" if pd.isna(value) else pattern.format(value)


def _table(header, rows):
    """Cells must already be safe HTML."""
    head = "".join(f"<th>{cell}</th>" for cell in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<div class='scroll'><table><tr>{head}</tr>{body}</table></div>"


def _bars(items):
    """items: [(label, [(class, value, tooltip)], text)]. One shared scale."""
    biggest = max((sum(v for _, v, _ in parts) for _, parts, _ in items), default=0)
    out = ["<div class='bars'>"]
    for label, parts, text in items:
        spans = "".join(
            f"<span class='{css}' style='width:{100 * value / (biggest or 1):.1f}%'"
            f" title='{_e(tip)}'></span>"
            for css, value, tip in parts
        )
        out.append(f"<div>{_e(label)}</div><div class='track'>{spans}</div>"
                   f"<div>{_e(text)}</div>")
    return "".join(out) + "</div>"


def tiles(summary):
    losses = summary["measured_losses"]
    cards = [
        ("AT&C loss, measured feeders", f"{losses['atc_loss']:.1f}%"),
        ("of which billing loss", f"{losses['billing_loss']:.1f}%"),
        ("of which collection loss", f"{losses['collection_loss']:.1f}%"),
        ("Held-out feeders estimated above typical",
         f"{summary['above_typical_estimated']} of {summary['feeders_estimated']}"),
    ]
    return "<div class='tiles'>" + "".join(
        f"<div class='tile'>{_e(label)}<b>{_e(value)}</b></div>" for label, value in cards
    ) + "</div>"


def monthly_chart(monthly):
    items = []
    for _, m in monthly.iterrows():
        billing, collection = m["billing_loss"], m["collection_loss"]
        items.append((m["month"], [
            ("one", billing, f"Billing loss {billing:.1f}%"),
            ("two", collection, f"Collection loss {collection:.1f}%"),
        ], f"{m['atc_loss']:.1f}%"))
    key = ("<p class='soft'><span class='key one'></span>Billing loss"
           "<span class='key two'></span>Collection loss. The number is AT&C loss.</p>")
    return key + _bars(items)


def feeder_tables(feeders, demo):
    out = []
    for basis, letter, title in (
        ("estimated", "E", "Held-out feeders (estimated from input energy)"),
        ("measured", "M", "Feeders with billing data (measured)"),
    ):
        rows = []
        for _, row in feeders[feeders["basis"] == basis].iterrows():
            if demo:
                name = f"Feeder {letter}-{row['rank']:02d}"
            else:
                name = (f"<a href='../hotspots/sheets/{_e(row['sheet'])}'>"
                        f"{_e(row[config.FEEDER_ID])}</a>")
            why = (f"<details><summary>Why</summary>{_e(row['reason'])} Months of data:"
                   f" {row['months']}.</details>")
            rows.append([
                row["rank"], name, _fmt(row["atc_loss"], "{:.1f}%"),
                _fmt(row["excess_kwh_per_month"]), _e(row["confidence"]), why,
            ])
        out.append(f"<h2>{title}</h2>" + _table(
            ["Rank", "Feeder", "AT&C loss", "Extra kWh lost per month",
             "Confidence", "Reason"], rows))
    return "".join(out)


def area_tables(areas, demo):
    out = ["<h2>Areas to inspect first</h2><p class='soft'>Ranked by the typical"
           " assessment per inspection. 'Uncertain' means too little history: unknown,"
           " not clean.</p>"]
    for level in areas["level"].unique():
        rows = []
        for _, row in areas[areas["level"] == level].iterrows():
            if demo:
                name = f"{_e(level)} {row['rank']:02d}"
            else:
                name = (f"<a href='../hotspots/sheets/{_e(row['sheet'])}'>"
                        f"{_e(row['area'])}</a>")
            past = ("few" if pd.isna(row["past_inspections"])
                    else f"{row['past_inspections']:,.0f}")
            rows.append([
                row["rank"], name, "INR " + _fmt(row["expected_inr"]),
                _e(row["likely_type"]), past, _e(row["status"]),
            ])
        opened = " open" if level == "Section" else ""
        out.append(f"<details{opened}><summary><b>{_e(level)}</b></summary>" + _table(
            ["Rank", "Area", "Typical assessment", "Likely code",
             "Past inspections", "Status"], rows) + "</details>")
    return "".join(out)


def mix_chart(mix):
    items = [(row["code"], [("one", row["share_pct"], f"{row['share_pct']:.1f}%")],
              f"{row['share_pct']:.1f}%") for _, row in mix.iterrows()]
    return ("<h2>What past inspections recorded</h2><p class='soft'>Share by"
            " irregularity code. Meanings are not confirmed by the utility. Very rare"
            " codes are not shown.</p>" + _bars(items))


def score_table(scores):
    rows = []
    for _, s in scores.iterrows():
        gain = s["lightgbm"] - s["baseline"]
        if not s["higher_is_better"]:
            gain = -gain
        better = "LightGBM" if gain > 0 else ("Baseline" if gain < 0 else "Tie")
        rows.append([_e(s["task"]), _e(s["metric"]), f"{s['baseline']:,.3f}",
                     f"{s['lightgbm']:,.3f}", better])
    return ("<h2>Does the model beat a simple guess?</h2><p class='soft'>Scored on"
            " validation data that the models did not learn from.</p>"
            + _table(["Task", "Metric", "Baseline", "LightGBM", "Better"], rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="hide ids and area names")
    demo = parser.parse_args().demo

    feeders, areas = _load("feeders.csv"), _load("areas.csv")
    monthly, mix = _load("monthly_losses.csv"), _load("type_mix.csv")
    scores = _load("model_scores.csv")
    summary = json.loads((IN_DIR / "summary.json").read_text(encoding="utf-8"))

    hidden = " Feeder ids and area names are hidden." if demo else ""
    body = (
        "<h1>InspectFirst</h1><p class='soft'>Where to inspect first. Aggregated"
        f" results only.{hidden}</p>"
        "<p class='note'>Every entry is a lead for a human to check, not proof of theft."
        " Nothing here triggers a penalty.</p>"
        + tiles(summary)
        + "<h2>Losses by month</h2>" + monthly_chart(monthly)
        + feeder_tables(feeders, demo)
        + area_tables(areas, demo)
        + mix_chart(mix)
        + score_table(scores)
        + "<h2>Limits</h2><ul><li>No confirmed theft or no-theft labels.</li>"
          "<li>Past inspections were probably aimed at suspected places.</li>"
          "<li>Inspections cannot be linked to feeders, so the lists are separate.</li>"
          "<li>Estimates for new feeders and areas need checking on site.</li></ul>"
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("demo.html" if demo else "index.html")
    path.write_text(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>InspectFirst</title>{STYLE}</head><body>{body}</body></html>",
        encoding="utf-8",
    )
    print(f"Open: {path}")


if __name__ == "__main__":
    main()
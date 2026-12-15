"""Job: write one-page HTML evidence sheets and an index page.
Imports: html, pandas, src modules. Exports: feeder_sheet, area_sheet, index_page."""
import html

import pandas as pd

from src import metrics

STYLE = """<style>
@page { size: A4; margin: 14mm; }
body { font-family: Segoe UI, Arial, sans-serif; max-width: 180mm; margin: 16px auto;
       padding: 0 12px; color: #1a1a1a; background: #fff; font-size: 13px; }
h1 { font-size: 19px; margin-bottom: 2px; } h2 { font-size: 14px; margin-top: 16px; }
table { border-collapse: collapse; width: 100%; }
td, th { border: 1px solid #ccc; padding: 3px 6px; text-align: left; }
.note { background: #fff4d6; padding: 8px; border-radius: 4px; }
.bar { background: #3567a8; height: 9px; }
.box { border: 1px solid #888; height: 52px; }
</style>"""

WARNING = (
    "This is a lead for a human to check, not proof of theft or wrongdoing."
    " It does not trigger any penalty."
)

VERIFY = (
    "<h2>Officer verification</h2>"
    "<p>Checked by: ____________ Date: ________<br>"
    "Result: [ ] problem confirmed [ ] no problem found [ ] needs follow-up</p>"
    "<div class='box'></div>"
)


def _page(title, body):
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title>{STYLE}</head><body>{body}</body></html>"
    )


def _table(header, rows):
    """Cells must already be safe HTML."""
    head = "".join(f"<th>{cell}</th>" for cell in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table><tr>{head}</tr>{body}</table>"


def _number(value, pattern="{:,.0f}"):
    return "not shown" if pd.isna(value) else pattern.format(value)


def feeder_sheet(row, monthly, basis, typical):
    """row: one ranked feeder. monthly: that feeder's monthly figures."""
    months = metrics.add_losses(monthly.sort_values("month"))
    rows = []
    for _, m in months.iterrows():
        loss = m["atc_loss"]
        width = 0 if pd.isna(loss) else max(0, min(100, loss))
        rows.append([
            m["month"].strftime("%b %Y"),
            _number(m["input_energy_kwh"]),
            _number(m["billed_energy_kwh"]),
            _number(loss, "{:.1f}%"),
            "<div style='width:130px'>"
            f"<div class='bar' style='width:{width:.0f}%'></div></div>",
        ])
    feeder = html.escape(str(row["feeder_mask_id"]))
    summary = _table(["Measure", "This feeder", "Typical"], [
        ["AT&C loss", _number(row["atc_loss"], "{:.1f}%"), f"{typical['atc_loss']:.1f}%"],
        ["Billing loss", _number(row["billing_loss"], "{:.1f}%"),
         f"{typical['billing_loss']:.1f}%"],
        ["Collection loss", _number(row["collection_loss"], "{:.1f}%"),
         f"{typical['collection_loss']:.1f}%"],
        ["Extra units lost per month", _number(row["excess_kwh_per_month"]) + " kWh", "-"],
        ["Months of data", int(row["months"]), "-"],
    ])
    body = (
        f"<h1>Feeder {feeder} (rank {row['rank']})</h1>"
        f"<p>Basis: <b>{html.escape(basis)}</b>. Confidence: {row['confidence']}.</p>"
        f"<p class='note'>{WARNING}</p>"
        f"<h2>Why it is on the list</h2><p>{html.escape(row['reason'])}</p>"
        f"<h2>Summary</h2>{summary}"
        "<h2>Month by month</h2>"
        + _table(["Month", "Input kWh", "Billed kWh", "AT&C loss", ""], rows)
        + VERIFY
    )
    return _page(f"Feeder {row['feeder_mask_id']}", body)


def area_sheet(row, level, mix):
    """row: one ranked area. mix: observed irregularity shares, or None."""
    summary = _table(["Measure", "Value"], [
        ["Status", row["status"]],
        ["Past inspections on record", int(row["past_inspections"])],
        ["Typical assessment per inspection (model)", "INR " + _number(row["expected_inr"])],
        ["Observed median assessment", "INR " + _number(row["observed_median_inr"])],
        ["Observed total assessed", "INR " + _number(row["observed_total_inr"])],
    ])
    if mix:
        found = _table(["Irregularity code", "Share of past inspections"], [
            [html.escape(code), f"{100 * share:.1f}%"] for code, share in mix.items()
        ])
    else:
        found = "<p>Too few past inspections to show a breakdown.</p>"
    name = html.escape(row["area"])
    body = (
        f"<h1>{html.escape(level)}: {name} (rank {row['rank']})</h1>"
        f"<p class='note'>{WARNING}</p>"
        f"<h2>Why it is on the list</h2><p>{html.escape(row['reason'])}</p>"
        f"<h2>Summary</h2>{summary}<h2>What past inspections recorded</h2>{found}"
        "<p>Code meanings are not yet confirmed by the utility. Past inspections"
        " were probably aimed at suspected places, so these figures do not"
        " describe all consumers in the area.</p>"
        + VERIFY
    )
    return _page(f"{level} {row['area']}", body)


def index_page(lists):
    """lists: [(heading, header, rows)] with cells already safe HTML."""
    body = f"<h1>InspectFirst: where to look first</h1><p class='note'>{WARNING}</p>"
    for heading, header, rows in lists:
        body += f"<h2>{html.escape(heading)}</h2>" + _table(header, rows)
    return _page("InspectFirst", body)
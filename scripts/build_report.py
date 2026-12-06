"""Build the validation report (DOCX + PDF) from the pipeline + scorer outputs.

Run after `python -m freight_rate.pipeline` and `python score.py ...`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / "data", ROOT / "reports"
FIG = REPORTS / "figures"
INK, ACCENT, MUTED = "#1F2A30", "#0B6E79", "#B4462E"
AUTHOR = "Lingraj Malipatil"
LOOM_URL = "https://www.loom.com/share/810daede448543f8bad8c7b415a8b2c9"
REPO_URL = "https://github.com/Lingu17/freight-rate-prediction"
MODEL_NAMES = {
    "lane_rpm_baseline": "Lane $/mile lookup (baseline)",
    "plain_gbm": "LightGBM on raw columns",
    "decomposed_lightgbm": "Decomposed LightGBM",
    "decomposed_ensemble": "Final: LightGBM + XGBoost + CatBoost",
}


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3E8EA", linewidth=0.8)


def save(fig, name):
    path = FIG / name
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def eda_figures(train: pd.DataFrame, valid: pd.DataFrame) -> dict[str, Path]:
    FIG.mkdir(parents=True, exist_ok=True)
    t = train.assign(rpm=train.posted_rate / train.distance)
    t["quote_hit"] = (np.log(t.rpm / t.quote_signal).abs() < 0.01)
    month = t.date.dt.to_period("M").astype(str)
    out = {}

    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    hit = t.groupby(month).quote_hit.mean() * 100
    ax.bar(hit.index, hit.values, color=[ACCENT if v > 30 else MUTED for v in hit.values])
    ax.set_ylabel("% loads where quote ≈ actual $/mi")
    style(ax, "quote_signal is reliable in some months and broken in others")
    out["quote"] = save(fig, "quote_signal_regime.png")

    daily = pd.concat([train, valid]).groupby("date").market_index.mean()
    level = t[(t.rpm > 1.2) & (t.rpm < 4.5)].groupby("date").rpm.median()
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.plot(daily.index, daily.values, color=ACCENT, lw=1.2, label="daily mean market_index")
    ax.set_ylabel("market index")
    ax2 = ax.twinx()
    ax2.plot(level.index, level.values, color=MUTED, lw=1, alpha=0.8, label="daily median $/mile")
    ax2.set_ylabel("$/mile")
    ax.axvline(pd.Timestamp("2025-11-01"), color="#888", ls="--", lw=1)
    ax.text(pd.Timestamp("2025-11-04"), daily.max(), "validation\n(no labels)", fontsize=8, va="top", color="#555")
    style(ax, "Daily market index vs daily rate level")
    fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.86), fontsize=8, frameon=False)
    out["market"] = save(fig, "market_index_vs_rate.png")

    gc = train.distance / _great_circle(train)
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.hist(gc.clip(upper=3), bins=120, color=ACCENT)
    ax.axvline(1.4, color=MUTED, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("reported distance / great-circle distance")
    style(ax, "Distance sanity check: values past 1.4x are rebuilt from coordinates")
    out["distance"] = save(fig, "distance_ratio.png")
    return out


def _great_circle(df):
    from freight_rate.data import great_circle_miles

    return great_circle_miles(df)


def backtest_figure(scores: pd.DataFrame) -> Path:
    piv = scores.pivot(index="fold", columns="model", values="median_ape_pct")
    order = ["lane_rpm_baseline", "plain_gbm", "decomposed_lightgbm", "decomposed_ensemble"]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    width = 0.2
    for i, (name, color) in enumerate(zip(order, ["#D3DADC", "#9FB3B8", "#5E8D94", ACCENT])):
        ax.bar(np.arange(len(piv)) + (i - 1.5) * width, piv[name], width, label=MODEL_NAMES[name], color=color)
    ax.set_xticks(range(len(piv)), piv.index)
    ax.set_ylabel("median abs % error")
    ax.legend(fontsize=8, frameon=False)
    style(ax, "Walk-forward backtest by holdout month")
    return save(fig, "backtest_by_fold.png")


def rgb(hex_colour: str) -> RGBColor:
    return RGBColor.from_string(hex_colour.lstrip("#"))


def shade(cell, hex_colour: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_colour.lstrip("#"))
    tc_pr.append(shd)


def table(doc, df: pd.DataFrame, formats: dict[str, str] | None = None, highlight: int | None = None,
          first_col=2.6):
    """Clean table: shaded header, right-aligned numbers, optional highlighted row."""
    formats = formats or {}
    tbl = doc.add_table(rows=1, cols=len(df.columns))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    widths = [Inches(first_col)] + [Inches((6.6 - first_col) / (len(df.columns) - 1))] * (len(df.columns) - 1)
    for cell, col in zip(tbl.rows[0].cells, df.columns):
        shade(cell, ACCENT)
        run = cell.paragraphs[0].add_run(str(col))
        run.bold, run.font.size, run.font.color.rgb = True, Pt(9), rgb("#FFFFFF")
    for i, (_, row) in enumerate(df.iterrows()):
        cells = tbl.add_row().cells
        for j, (cell, col, v) in enumerate(zip(cells, df.columns, row)):
            numeric = isinstance(v, (int, float, np.integer, np.floating))
            text = formats.get(col, "{:,.2f}").format(v) if numeric else str(v)
            para = cell.paragraphs[0]
            run = para.add_run(text)
            run.font.size = Pt(9)
            if numeric:
                para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if i == highlight:
                run.bold = True
                shade(cell, "#E3F1F2")
            elif i % 2:
                shade(cell, "#F6F8F9")
    for row in tbl.rows:
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        for cell, w in zip(row.cells, widths):
            cell.width = w
    doc.add_paragraph()


def figure(doc, path: Path, caption: str, counter: list[int], width=6.3):
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    counter[0] += 1
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(f"Figure {counter[0]}. {caption}")
    run.italic, run.font.size, run.font.color.rgb = True, Pt(9), rgb("#5B6770")


def page_number_footer(section):
    para = section.footer.paragraphs[0]
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run("Freight Rate Prediction  ·  page ")
    run.font.size, run.font.color.rgb = Pt(8), rgb("#8A969B")
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        r = para.add_run()
        r.font.size, r.font.color.rgb = Pt(8), rgb("#8A969B")
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        r._r.append(el)


def setup_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(10.5)
    normal.font.color.rgb = rgb(INK)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.12
    for name, size in (("Heading 1", 15), ("Heading 2", 12)):
        st = doc.styles[name]
        st.font.name, st.font.size, st.font.bold = "Calibri", Pt(size), True
        st.font.color.rgb = rgb(ACCENT)
        st.paragraph_format.space_before = Pt(16 if name == "Heading 1" else 10)
        st.paragraph_format.space_after = Pt(6)
    page_number_footer(sec)
    return doc


def title_block(doc, summary: dict, best: pd.Series):
    t = doc.add_paragraph()
    run = t.add_run("Freight Rate Prediction")
    run.bold, run.font.size, run.font.color.rgb = True, Pt(26), rgb(INK)
    t.paragraph_format.space_after = Pt(0)
    sub = doc.add_paragraph()
    run = sub.add_run("Machine Learning Engineer Assessment  ·  Validation Report")
    run.font.size, run.font.color.rgb = Pt(13), rgb(ACCENT)
    meta = doc.add_paragraph()
    run = meta.add_run(f"{AUTHOR}\nCode: {REPO_URL}\nVideo walkthrough: {LOOM_URL}")
    run.font.size, run.font.color.rgb = Pt(8.5), rgb("#5B6770")

    kpis = [
        (f"{best.median_ape_pct:.2f}%", "median abs. error"),
        (f"${best.mae:,.0f}", "mean abs. error"),
        (f"{best.within_5pct:.1f}%", "loads within 5%"),
        (f"{summary['market_beta']:.3f}", "market elasticity β"),
    ]
    tbl = doc.add_table(rows=2, cols=len(kpis))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, (value, label) in enumerate(kpis):
        for i, (text, size, colour, bold) in enumerate(((value, 20, ACCENT, True), (label, 8.5, "#5B6770", False))):
            cell = tbl.cell(i, j)
            shade(cell, "#EEF5F6")
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = para.add_run(text)
            r.bold, r.font.size, r.font.color.rgb = bold, Pt(size), rgb(colour)
    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = note.add_run("Walk-forward backtest, mean of four monthly holdout folds (Jul–Oct 2025)")
    r.italic, r.font.size, r.font.color.rgb = True, Pt(8.5), rgb("#5B6770")


def main():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    scores = pd.read_csv(REPORTS / "backtest_by_fold.csv")
    summary = json.loads((REPORTS / "model_summary.json").read_text())
    chart = ROOT / "scorer_results" / "candidate_december.png"
    if not chart.exists():
        raise SystemExit("run score.py first so the December chart exists")

    figs = eda_figures(train, valid)
    figs["backtest"] = backtest_figure(scores)

    mean = scores.groupby("model")[["mae", "mape_pct", "median_ape_pct", "p90_ape_pct", "within_5pct"]].mean()
    best = mean.loc["decomposed_ensemble"]
    fig_no = [0]

    doc = setup_document()
    title_block(doc, summary, best)

    doc.add_heading("1. Summary", 1)
    doc.add_paragraph(
        f"The final model is an ensemble of LightGBM, XGBoost and CatBoost that models lane economics (distance, "
        f"equipment, weight, route geometry) combined with an explicit market term: rate scales with the "
        f"daily market index with elasticity β = {summary['market_beta']:.3f}. In a walk-forward backtest over "
        f"Jul–Oct 2025 it reaches a median absolute error of {best.median_ape_pct:.2f}% "
        f"(MAE ${best.mae:,.0f}), and {best.within_5pct:.1f}% of loads are priced within 5%. A plain GBM "
        f"on the raw columns gets {mean.loc['plain_gbm', 'median_ape_pct']:.2f}%, and a lane $/mile "
        f"lookup gets {mean.loc['lane_rpm_baseline', 'median_ape_pct']:.2f}%."
    )

    doc.add_heading("2. Train / test split and validation approach", 1)
    doc.add_paragraph(
        "The labelled data covers Jan 1 – Oct 31 2025. The loads to predict are Nov 1 – Dec 31, strictly later, "
        "and 8 of their cities never appear in training. A random split would leak information across time: loads "
        "on the same lane and day would be on both sides, and the market level of the test month would already "
        "be in the training data. So I validate the same way the model will be used:"
    )
    for line in [
        "Walk-forward (expanding window) folds: train on every load before month M, test on month M, "
        "for M = Jul, Aug, Sep, Oct. Every fold forecasts a month it has never seen.",
        "Nothing is tuned on a fold's own month: the market elasticity, baseline level and outlier filter are "
        "re-estimated inside each fold from that fold's training data only.",
        "August is the most important fold. The quote_signal diagnostic (section 3) shows that Nov–Dec "
        "behave like August, so a model that only does well in 'clean quote' months would mislead.",
        "Test labels are never cleaned. Metrics include the bad labels, so they reflect real scoring conditions. "
        "That is why RMSE is high compared with MAE.",
        "The final model is refit on all 48,000 labelled loads, and the baseline level comes from the last 3 months (Aug–Oct).",
    ]:
        doc.add_paragraph(line, style="List Bullet")
    doc.add_paragraph("Mean over the four folds (lower error is better):")
    overview = mean.reindex(list(MODEL_NAMES)).reset_index()
    overview["model"] = overview["model"].map(MODEL_NAMES)
    overview.columns = ["Model", "MAE ($)", "MAPE (%)", "Median APE (%)", "P90 APE (%)", "Within 5% (%)"]
    table(doc, overview, {"MAE ($)": "{:,.0f}", "Within 5% (%)": "{:.1f}"}, highlight=len(overview) - 1)
    figure(doc, figs["backtest"], "Median absolute % error per holdout month. The final model (darkest bar) is best in every fold.", fig_no)
    fold = scores[scores.model == "decomposed_ensemble"][["fold", "n", "mae", "mape_pct", "median_ape_pct", "within_5pct"]]
    fold.columns = ["Holdout month", "Loads", "MAE ($)", "MAPE (%)", "Median APE (%)", "Within 5% (%)"]
    doc.add_paragraph("Per-fold results for the final model:")
    table(doc, fold, {"Loads": "{:,.0f}", "MAE ($)": "{:,.0f}", "Within 5% (%)": "{:.1f}"}, first_col=1.1)

    doc.add_heading("3. Key findings and data quality", 1)
    findings = [
        ("quote_signal changes regime by month. ",
         "In Jan, Feb, Mar, Jun and Sep it equals the realised $/mile to within ±1.4% for ~65% of loads. In the other "
         "months it has almost no link to the rate (load-level corr ≈ 0.02). The spread of quote_signal against the "
         "model's prediction, computed per day, separates the regimes cleanly (IQR ≈ 0.03 vs ≥ 0.18). Every day in Nov–Dec "
         "falls in the broken regime (IQR ≈ 0.21, like August). So the feature is left out of the final model: it "
         "would look great in backtests built on clean months and add noise on the real task."),
        ("Market index works at the daily level, not the load level. ",
         "Within a month, the daily mean index correlates 0.88–0.98 with the daily rate level. A load's own deviation "
         "from that mean has no signal (corr 0.015). The relationship between index and price level also drifts across "
         "the year (the same index means lower prices in January than in September). That is why a tree model fed raw "
         "market_index got worse out of time, and why the model separates elasticity from baseline level."),
        ("Inflated distances. ",
         "Road miles average 1.18× great-circle miles. About 1.7% of rows sit far past 1.4× (up to 9.6×). These are "
         "rebuilt as great-circle × 1.18 from the coordinates, which are consistent for every city."),
        ("Weight. ",
         "300 missing values (left as NaN for LightGBM), ~290 negative values that mirror the positive range "
         "(sign flip, so the absolute value is used), and a hard cap at 47,500 lb."),
        ("Bad labels. ",
         f"About 1.4% of posted rates are far off any plausible $/mile (0.3 to 14 $/mi). After a first fit, loads more than "
         f"±0.4 log-points (≈ ±50%) from the fitted price are dropped and the model is refit "
         f"({summary['trimmed_labels']} rows)."),
        ("Unseen cities. ",
         "8 validation cities (e.g. Chicago, Laredo, San Diego) never appear in training. Lanes are modelled with "
         "coordinates rather than city IDs, so these loads get sensible prices instead of an 'unknown' bucket."),
        ("Missing market_index. ",
         "374 train and 249 validation rows have no per-load index. This doesn't matter, because the model uses the "
         "daily mean."),
    ]
    for head, body in findings:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(head).bold = True
        p.add_run(body)
    captions = {
        "quote": "Share of loads where quote_signal matches the realised $/mile, by month. Red months are the broken regime.",
        "market": "Daily mean market index against the daily median $/mile. Nov–Dec (right of the dashed line) has no labels.",
        "distance": "Reported road distance divided by great-circle distance (log scale). Rows past 1.4x are rebuilt.",
    }
    for key in ("quote", "market", "distance"):
        figure(doc, figs[key], captions[key], fig_no)

    doc.add_heading("4. Model", 1)
    formula = doc.add_paragraph()
    formula.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = formula.add_run("log(rate) = f(route, equipment, weight) + β · log(daily market index) + level")
    run.font.name, run.font.size, run.bold = "Consolas", Pt(10.5), True
    run.font.color.rgb = rgb(ACCENT)
    for line in [
        "f is the average, in log space, of LightGBM, XGBoost and CatBoost, all with L1/MAE loss (robust to the "
        "remaining label noise). Features: log road distance, log great-circle distance, circuity (road ÷ straight "
        "line), bearing and lat/lon deltas (headhaul vs backhaul direction), endpoint coordinates, equipment, weight.",
        f"β is estimated from daily median residuals after removing each month's mean, so it captures day-to-day "
        f"market moves and not the seasonal drift. Fitted β = {summary['market_beta']:.3f}: a 10% rise in the index "
        f"means about a {summary['market_beta'] * 10:.1f}% higher rate.",
        "The level is re-estimated per month during training. For prediction it is the mean of the last 3 months, "
        "because the backtest favoured a short recent window over the full-year average.",
        "The three parts are fitted alternately (3 passes). The outlier filter runs after the first pass. The early "
        "passes use LightGBM only, and the full ensemble is trained on the final pass.",
    ]:
        doc.add_paragraph(line, style="List Bullet")

    doc.add_heading("Models and methods compared", 2)
    doc.add_paragraph(
        "All of these use the same decomposition and the same walk-forward folds (mean over Jul–Oct). Only the "
        "tree learner, the features or the level estimate change:"
    )
    tried = pd.DataFrame(
        [
            ("LightGBM, base features (first version)", 100.0, 1.70, 92.4),
            ("LightGBM + route-geometry features", 98.6, 1.66, 93.2),
            ("LightGBM, larger (63 leaves, 2000 trees)", 97.2, 1.58, 93.9),
            ("LightGBM, Huber loss", 100.5, 1.66, 92.1),
            ("XGBoost, MAE loss", 97.0, 1.58, 93.8),
            ("CatBoost, MAE loss", 98.6, 1.64, 93.5),
            ("LightGBM x3 seeds (bagging)", 97.0, 1.58, 93.9),
            ("LightGBM + XGBoost + CatBoost (chosen)", 96.6, 1.56, 94.1),
            ("Level: last month only", 100.9, 1.77, 92.1),
            ("Level: exponentially weighted", 99.4, 1.71, 92.7),
            ("Level: linear trend extrapolation", 99.9, 1.70, 93.0),
            ("Recency-weighted training (90-day half-life)", 97.4, 1.59, 93.8),
        ],
        columns=["Variant", "MAE ($)", "Median APE (%)", "Within 5% (%)"],
    )
    table(doc, tried, {"MAE ($)": "{:.1f}", "Within 5% (%)": "{:.1f}"}, highlight=7)
    doc.add_paragraph(
        "The three boosting libraries score about the same on their own, but their errors differ, so the "
        "equal-weight average is the best on MAE and on loads within 5%. Every way of making the baseline level "
        "follow recent months faster did worse: monthly levels are noisy, and a 3-month mean is the most stable "
        "estimate. Most of the remaining error in Sep and Oct is level bias (1–2%), not lane pricing."
    )

    doc.add_page_break()
    doc.add_heading("5. Fixed December prediction chart", 1)
    doc.add_paragraph(
        "Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb, varying only the date. The movement comes from the daily "
        "market index observed in the November–December loads, which runs on a weekly cycle. Predictions stay in a "
        f"${summary['december_pred_range'][0]:,.0f}–${summary['december_pred_range'][1]:,.0f} band, in line with the "
        "~$790–870 this lane was posted at during training."
    )
    figure(doc, chart, "candidate_december.png, produced by the provided score.py.", fig_no, width=6.5)

    doc.add_heading("6. Limitations and next steps", 1)
    for line in [
        "No labelled data covers Thanksgiving or Christmas, so any holiday premium isn't modelled. With a prior year "
        "of data, a holiday calendar feature would be the first addition.",
        "If quote_signal comes back to its clean regime, a gated model that trusts it on clean days would cut error a "
        "lot (it matches realised $/mile to ±1.4% on those days). The daily regime check is cheap to run in production.",
        "The baseline level is a 3-month average. Using a real forward indicator (e.g. spot-rate index, diesel price) "
        "would be more reliable than extrapolating it.",
    ]:
        doc.add_paragraph(line, style="List Bullet")

    out = REPORTS / "freight_rate_report.docx"
    doc.save(out)
    print(f"Report written to {out}")
    export_pdf(out)


def export_pdf(docx_path: Path):
    """Export a PDF next to the DOCX with Microsoft Word, if it is installed (Windows)."""
    try:
        import win32com.client  # noqa: F401
    except ImportError:
        print("pywin32/Word not available, skipping PDF export (open the DOCX and save as PDF)")
        return
    import win32com.client

    word = win32com.client.Dispatch("Word.Application")
    try:
        d = word.Documents.Open(str(docx_path), ReadOnly=True)
        d.SaveAs(str(docx_path.with_suffix(".pdf")), FileFormat=17)
        d.Close(False)
        print(f"PDF written to {docx_path.with_suffix('.pdf')}")
    finally:
        word.Quit()


if __name__ == "__main__":
    main()

# Freight Rate Prediction

Predicts the posted rate for a truckload from lane, distance, equipment, weight, date and market data.

**Walk-forward backtest (Jul–Oct 2025, mean of 4 monthly folds)**

| model | MAE | median APE | loads within 5% |
|---|---|---|---|
| lane $/mile lookup (baseline) | $155 | 3.22% | 70.7% |
| LightGBM on raw columns | $120 | 2.60% | 82.6% |
| decomposed LightGBM | $97 | 1.58% | 93.9% |
| **final: decomposed LightGBM + XGBoost + CatBoost** | **$96** | **1.56%** | **94.0%** |

- Report (split, validation, December chart): [`reports/freight_rate_report.pdf`](reports/freight_rate_report.pdf) ([DOCX](reports/freight_rate_report.docx))
- Predictions: [`validation_predictions.csv`](validation_predictions.csv)
- December chart: [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png)
- Video walkthrough: https://www.loom.com/share/810daede448543f8bad8c7b415a8b2c9

## About

A pricing model for truckload freight. Given the lane, distance, equipment type, weight, date and market index, it predicts the rate a load will be posted at.

It is validated the way it will be used: trained on earlier months and tested on later ones (walk-forward over July–October). The final ensemble prices **94% of loads within 5%**, with a mean error of **$96 against $155** for a lane-rate lookup. The analysis also shows why one tempting feature (`quote_signal`) was left out: it is only reliable in some months and is noise in the months being predicted. A command-line pricing toolkit gives instant quotes for any pair of cities and answers other everyday pricing-desk questions.

**Who it's for:** freight brokers, pricing analysts and data scientists working on time-based forecasting.

**Deliverables:** predictions, a written report (PDF and DOCX), charts and a video walkthrough.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

python -m freight_rate.pipeline          # backtest + fit + write predictions (~15 min)
python -m freight_rate.pipeline --skip-backtest   # fit + predict only (~3 min)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python scripts/build_report.py           # rebuilds the report (DOCX, plus PDF if Word is installed)
pytest
```

Outputs:

| file | what |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for all 12,000 validation loads |
| `data/december_chart_inputs.csv` | the 31 fixed December rows with `predicted_rate` filled in |
| `scorer_results/candidate_december.png` | chart produced by the provided `score.py` |
| `reports/backtest_by_fold.csv` | per-fold metrics for every candidate model |
| `reports/model_summary.json` | fitted market elasticity, level, trimmed rows |
| `models/freight_rate_model.joblib` | the fitted model |

## Pricing toolkit

Once the model is trained (`python -m freight_rate.pipeline --skip-backtest`), the `freight` command
answers the questions a pricing desk asks every day. `pip install -e .` puts it on your PATH;
`python -m freight_rate.cli` works too.

| # | feature | command |
|---|---|---|
| 1 | **Instant quote** for any pair of known cities, with typo-tolerant city names | `freight quote atlanta dalas --equipment Reefer --weight 38000 --date 2025-12-15` |
| 2 | **Road miles estimated** from coordinates when you don't have them | omit `--distance` |
| 3 | **Likely price range** from the walk-forward backtest (9 in 10 loads land inside) | shown on every quote |
| 4 | **Price breakdown**: lane rate, market adjustment, recent baseline | shown on every quote, `--json` for systems |
| 5 | **Batch quoting** of a CSV (or stdin) | `freight batch loads.csv -o quoted.csv` |
| 6 | **Carrier offer check**: flags offers above or below market | `freight check offers.csv --price-col offer --tolerance 4` |
| 7 | **Lane history**: loads, median rate and $/mile, 10–90% band, monthly trend, equipment split | `freight lane Richmond Baltimore`, `freight lanes --top 15` |
| 8 | **Margin calculator** and sell price for a target margin (no model needed) | `freight margin --cost 1450 --sell 1700`, `freight margin --cost 1450 --target 15` |
| 9 | **Market watch**: recent daily index, 7-day average, and what a market move does to rates | `freight market --days 14 --what-if 5` |
| 10 | **Drift check**: PSI of a new batch against training data, plus unseen cities | `freight drift new_week.csv` |
| 11 | **Quote desk web page** and JSON API (standard library only) | `freight serve --port 8000` |

```
$ freight quote atlanta dalas --equipment Reefer --weight 38000 --date 2025-12-15
Atlanta -> Dallas | Reefer | 2025-12-15
  distance      604.4 mi (estimated from coordinates)
  rate          $1,548.50  ($2.56/mi)
  likely range  $1,487.60 - $1,609.39  (9 in 10 backtest loads fell inside)
  market index  0.8478  [observed]
  breakdown     lane $1,569.89, market -2.14%, baseline +0.79%
```

API: `GET /api/quote?pickup=&delivery=&equipment=&weight=&date=&distance=`, `/api/lane`, `/api/cities?q=`, `/api/market?days=`.
Dates past the end of the market data use the last 7-day average, and the quote says so.

## Layout

```
src/freight_rate/
  data.py       loading, cleaning (distance repair, weight fixes), daily market index
  model.py      FreightRateModel: GBM ensemble + market elasticity + baseline level
  backtest.py   walk-forward folds, baselines, metrics
  pipeline.py   end-to-end CLI
  quote.py      QuoteEngine: quotes, ranges, lane history, offer checks, drift
  cli.py        `freight` command
  web.py        local quote desk + JSON API
scripts/build_report.py
tests/
score.py        provided scorer (unchanged)
```

## Approach in short

**Split.** Training data covers Jan–Oct and the loads to predict are Nov–Dec, so validation is walk-forward:
train on everything before month M, test on M, for M = Jul…Oct. A random split would put the same
lane-days and market conditions on both sides and overstate accuracy.

**What the data showed**

- `quote_signal` alternates between two regimes. In Jan/Feb/Mar/Jun/Sep it matches the realised $/mile to ±1.4%.
  In the other months it is close to noise. A per-day dispersion check puts every day of Nov–Dec in the noisy regime,
  so the feature is left out. A model that leans on it looks great on clean months and fails on the real task.
- `market_index` matters at the **daily** level (corr 0.88–0.98 with the daily price level within a month).
  The per-load deviation from that daily mean carries no signal. The index-to-price mapping also drifts over the year,
  which is why a tree model given the raw index got *worse* out of time.
- Data fixes: ~1.7% inflated distances rebuilt from coordinates, negative weights (sign flips) and the 47,500 lb cap,
  ~1.4% nonsense rates dropped from training, and 8 validation cities that never appear in training (handled by using
  coordinates instead of city IDs).

**Model.**

```
log(rate) = mean(LightGBM, XGBoost, CatBoost)(route geometry, equipment, weight)
          + β · log(daily market index)          β ≈ 0.13, fitted within months
          + level                                 mean of the last 3 months
```

Route geometry = log road distance, log great-circle distance, circuity (road ÷ straight line),
bearing and lat/lon deltas (direction of travel), endpoint coordinates.

**What else was tried** (same folds; the full table is in the report): Huber loss, seed bagging,
recency-weighted training, and three other ways to set the baseline level (last month only, exponentially
weighted, linear trend). None beat the setup above. The three boosting libraries score about the same alone, but
averaging them is the most consistent.

The trees learn stable lane economics. The market moves the price through one interpretable elasticity, and the
slowly drifting baseline is handled explicitly instead of being something the trees have to extrapolate.

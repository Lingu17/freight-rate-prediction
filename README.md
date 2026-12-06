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

## Layout

```
src/freight_rate/
  data.py       loading, cleaning (distance repair, weight fixes), daily market index
  model.py      FreightRateModel: GBM ensemble + market elasticity + baseline level
  backtest.py   walk-forward folds, baselines, metrics
  pipeline.py   end-to-end CLI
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

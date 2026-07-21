# Vietnamese Stock Price Prediction (VN30)

A simplified end-to-end pipeline for predicting 5-day forward log returns on Vietnamese
VN30 constituents. Follows the classic ML pipeline: **crawl → preprocess → store → model
→ evaluate → deploy**.

## Quick start

```bash
pip install -r requirements.txt
python run_all.py                  # crawl → preprocess → eval → backtest → dashboard
python run_all.py --skip-crawl     # once data is fresh
```

## Pipeline

| Step | Script | Output |
|------|--------|--------|
| 1. Crawl | `python -m src.crawl` | `prices_raw` table in `data/vnstock.db` |
| 2. Preprocess + features | `python -m src.preprocess` | `prices_clean`, `features` tables |
| 3. Storage | (SQLite, built in) | `data/vnstock.db` |
| 4. Train & 5. Evaluate | `python -m src.evaluate` | `models/predictions.parquet` |
| 5b. Backtest | `python -m src.backtest` | `models/backtest_results.parquet` |
| 6. Deploy (dashboard) | `streamlit run app/streamlit_app.py` | web app |

## Setup

```bash
pip install -r requirements.txt
```

On Windows, set `PYTHONIOENCODING=utf-8` because `vnstock` prints Vietnamese
diacritics at import time:

```powershell
$env:PYTHONIOENCODING = "utf-8"
```

## Configuration

Edit `src/config.py`:

- `VN30` — universe of tickers to crawl
- `START_DATE` — history start
- `FORECAST_HORIZON_DAYS` — prediction horizon (default 5)
- `TRAIN_YEARS`, `TEST_MONTHS` — walk-forward window sizes

## Data notes

- **Source:** `vnstock` (community/guest tier). Guest is throttled to 20 req/min, so
  the crawler sleeps ~4s between symbols. `--force` refetches.
- **Rate-limit resilience:** crawl is resumable — reruns skip symbols whose latest
  stored date is within 5 days of today.
- **Cleaning:** short-gap forward fill (≤3 days), outliers (|log return| > 0.20) set
  to NaN, log returns computed.
- **Survivorship bias:** we treat the current VN30 as if it were fixed; the proposal
  discusses this limitation.

## Models

Three models are compared, all predicting `target = log(P_{t+5}) - log(P_t)` (target
shifted by one day so the label doesn't leak today's close):

- **ARIMA(1,0,1) baseline** (`src/models/arima_baseline.py`) — per-symbol
  univariate; econometric reference point.
- **LightGBM** (`src/models/lgbm_model.py`) — panel gradient boosting on ~30
  technical features + calendar; the main workhorse.
- **LSTM** (`src/models/lstm_model.py`) — 60-day lookback, 1 layer, 64 hidden units.

Walk-forward validation with 2y train / 3m test, rolling forward.

## Backtest

Long-only, top-N (default N=5) strategy rebalanced every 5 trading days. Round-trip
cost of 0.30% (Vietnamese broker commission + slippage). Benchmark: equal-weight VN30
buy-and-hold over the same test window.

## Repo layout

```
src/
  config.py         # universe, dates, hyperparams
  db.py             # SQLite schema + helpers
  crawl.py          # step 1
  preprocess.py     # step 2 (cleaning + features + target)
  models/
    arima_baseline.py
    lgbm_model.py
    lstm_model.py
  evaluate.py       # step 5 (walk-forward)
  backtest.py       # step 5b (portfolio simulation)
app/
  streamlit_app.py  # step 6
data/               # sqlite (git-ignored)
models/             # parquet outputs (git-ignored)
```

## Results

Walk-forward evaluation over **9 folds**, from **2022-01-01 → 2026-07-01** (~4.5
years, 33,480 out-of-sample predictions per model, 100,440 total).

### Model quality (5-day forward log return)

| Model     | RMSE   | MAE    | Directional acc. | Corr(pred, real) |
|-----------|--------|--------|------------------|------------------|
| ARIMA     | 0.0473 | 0.0331 | 50.7%            | -0.019           |
| LightGBM  | 0.0475 | 0.0331 | 50.2%            | -0.016           |
| LSTM      | 0.0473 | 0.0331 | 49.3%            |  0.009           |

All three models are statistically indistinguishable from noise: directional
accuracy hovers at the 50% coin-flip baseline and correlation with the realized
return is essentially zero. This is the expected outcome for a baseline setup on
VN30 — return prediction is fundamentally hard, which is precisely why the source
proposal reaches for sentiment, ensembles, and hybrid GARCH-LSTM.

### Backtest — long top-5, rebalanced every 5 days, 0.30% round-trip cost

| Strategy         | CAGR   | Sharpe | Max DD  | Final value |
|------------------|--------|--------|---------|-------------|
| ARIMA            |  0.2%  | 0.12   | -48.1%  | 1.01×       |
| LightGBM         |  3.9%  | 0.28   | -38.2%  | 1.19×       |
| LSTM             |  3.1%  | 0.25   | -46.0%  | 1.15×       |
| **VN30 EW buy&hold** | **7.7%** | **0.46** | **-37.6%** | **1.39×** |

**All three ML strategies underperform equal-weight VN30 buy-and-hold** over this
test window. The signal is too weak to overcome turnover costs (0.3% × ~50
rebalances/year ≈ 15% annual drag on top-5). This is a realistic and honest baseline
— see [`models/backtest_results.parquet`](models/) for the daily returns.

Regenerate with `python -m src.evaluate` (LSTM ~10 min on CPU, others <2 min) and
`python -m src.backtest`.

## Not in scope

Deliberately dropped from the source proposal to keep this an MVP:
LLM sentiment (PhoBERT/Vistral), RAG over BCTC, macro data (SBV/GSO),
GARCH-LSTM hybrid, Temporal Fusion Transformer / PatchTST, stacking ensemble,
White's Reality Check / Hansen SPA, statistical significance testing.

## Known gotchas

- **`vnstock` guest tier** is capped at 20 requests/minute. Crawler sleeps 4s between
  symbols and is resumable (skips symbols crawled within the last 5 days).
- **Vietnamese diacritics on Windows**: set `PYTHONIOENCODING=utf-8` before running,
  otherwise `vnstock`'s import-time banner crashes `cp1252` stdout.
- **`lightgbm 4.7` has a Windows crash** in `LGBM_DatasetSetField` (access
  violation) — pinned to `<4.7` in requirements.
- **Survivorship bias**: we crawl the *current* VN30 as if it were fixed since 2018.
  The proposal discusses this limitation.
- **Unadjusted corporate actions**: a handful of pre-2020 rows show extreme
  single-day log returns (>1.0), suggesting `vnstock` did not adjust for a split. The
  preprocessing step drops daily |log-return| > 0.20 from the log-return series, but
  raw OHLC and rolling features can still be contaminated at the edges.

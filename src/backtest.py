"""Step 5b: long-only backtest.

Strategy: each rebalance day, buy the top-N stocks (by predicted 5d return),
equal-weight, hold 5 days, then rebalance. 0.3% round-trip transaction cost.
Benchmark: equal-weight VN30 buy-and-hold.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from src import db
from src.config import FORECAST_HORIZON_DAYS, ROOT
from src.evaluate import PREDICTIONS_FILE

TOP_N = 5
COST_ROUND_TRIP = 0.003  # 0.3%
RESULTS_FILE = ROOT / "models" / "backtest_results.parquet"


def _daily_returns_wide() -> pd.DataFrame:
    """Return a wide DataFrame: index=date, columns=symbol, values=daily simple return."""
    clean = db.load_prices_clean()
    close = clean.pivot(index="date", columns="symbol", values="close").ffill()
    return close.pct_change(fill_method=None).fillna(0.0)


def backtest_model(preds: pd.DataFrame, model_name: str, top_n: int = TOP_N,
                   holding_days: int = FORECAST_HORIZON_DAYS) -> pd.DataFrame:
    """Return daily strategy returns for one model, aligned with trading dates."""
    mp = preds[preds["model"] == model_name].copy()
    if mp.empty:
        raise SystemExit(f"no predictions for model {model_name}")

    daily_ret = _daily_returns_wide()
    all_dates = daily_ret.index
    all_syms = daily_ret.columns

    # Rebalance every `holding_days` days on prediction dates
    pred_dates = pd.DatetimeIndex(sorted(mp["date"].unique()))
    if len(pred_dates) == 0:
        return pd.DataFrame(columns=["date", "ret"])

    rebalance_dates = pred_dates[::holding_days]

    # For each rebalance, pick top-N by y_pred
    weights = pd.DataFrame(0.0, index=all_dates, columns=all_syms)
    for rb_date in rebalance_dates:
        picks = (
            mp[mp["date"] == rb_date]
            .sort_values("y_pred", ascending=False)
            .head(top_n)["symbol"]
            .tolist()
        )
        if not picks:
            continue
        # weights held for holding_days trading sessions AFTER rb_date
        try:
            start_idx = all_dates.get_indexer([rb_date], method="bfill")[0]
        except Exception:
            continue
        if start_idx < 0:
            continue
        end_idx = min(start_idx + holding_days, len(all_dates))
        w = 1.0 / len(picks)
        for sym in picks:
            if sym in weights.columns:
                weights.iloc[start_idx + 1 : end_idx + 1, weights.columns.get_loc(sym)] = w

    # portfolio return = sum(weight_{t-1} * daily_ret_t)
    port_ret = (weights.shift(1).fillna(0.0) * daily_ret).sum(axis=1)

    # cost: 2 * top_n / (portfolio value) fraction of portfolio traded each rebalance
    # simpler proxy: charge COST_ROUND_TRIP each rebalance day
    turnover = (weights.diff().abs().sum(axis=1) / 2).fillna(0.0)  # 0..1
    cost_series = turnover * COST_ROUND_TRIP
    net_ret = port_ret - cost_series

    # Trim to the prediction window (from first rebalance to holding_days after the last)
    active_start = rebalance_dates.min()
    active_end = min(all_dates.max(), rebalance_dates.max() + pd.Timedelta(days=holding_days * 2))
    mask = (all_dates >= active_start) & (all_dates <= active_end)

    return pd.DataFrame({
        "date": all_dates[mask],
        "ret_gross": port_ret.values[mask],
        "cost": cost_series.values[mask],
        "ret": net_ret.values[mask],
    })


def benchmark_returns(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Equal-weight VN30 buy-and-hold (starting from `start`)."""
    daily_ret = _daily_returns_wide()
    window = daily_ret[(daily_ret.index >= start) & (daily_ret.index <= end)]
    return window.mean(axis=1)  # equal-weight cross-sectional mean


def performance_metrics(ret: pd.Series, name: str) -> dict:
    ret = ret.dropna()
    if len(ret) < 5:
        return {"strategy": name, "n_days": len(ret)}
    ann_ret = float((1 + ret).prod() ** (252 / len(ret)) - 1)
    ann_vol = float(ret.std() * np.sqrt(252))
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else float("nan")
    cum = (1 + ret).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return {
        "strategy": name,
        "n_days": len(ret),
        "cagr": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": float(dd),
        "final_value": float(cum.iloc[-1]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=TOP_N)
    ap.add_argument("--holding-days", type=int, default=FORECAST_HORIZON_DAYS)
    args = ap.parse_args(argv)

    if not Path(PREDICTIONS_FILE).exists():
        raise SystemExit(f"{PREDICTIONS_FILE} missing; run `python -m src.evaluate` first.")

    preds = pd.read_parquet(PREDICTIONS_FILE)
    preds["date"] = pd.to_datetime(preds["date"])
    print(f"Loaded {len(preds):,} predictions across models: {sorted(preds['model'].unique())}")

    results = []
    metrics_rows = []
    for model in sorted(preds["model"].unique()):
        r = backtest_model(preds, model, top_n=args.top_n, holding_days=args.holding_days)
        r["model"] = model
        results.append(r)
        m = performance_metrics(r["ret"], model)
        m["top_n"] = args.top_n
        metrics_rows.append(m)

    # benchmark over the same window
    if results:
        combined = pd.concat(results, ignore_index=True)
        window = (combined["date"].min(), combined["date"].max())
        bench = benchmark_returns(*window)
        bench_df = pd.DataFrame({"date": bench.index, "ret": bench.values, "model": "benchmark_ew_vn30"})
        bench_df["ret_gross"] = bench_df["ret"]
        bench_df["cost"] = 0.0
        results.append(bench_df)
        metrics_rows.append(performance_metrics(bench, "benchmark_ew_vn30"))

    combined = pd.concat(results, ignore_index=True)
    combined.to_parquet(RESULTS_FILE)
    print(f"\nSaved backtest series to {RESULTS_FILE}")

    print("\n=== Performance ===")
    print(pd.DataFrame(metrics_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

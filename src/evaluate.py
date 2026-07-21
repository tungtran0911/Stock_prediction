"""Step 5: walk-forward evaluation for the 3 models + write predictions to disk.

Walk-forward config (see config.py): TRAIN_YEARS train / TEST_MONTHS test, rolling forward.
For each fold we compute RMSE and directional accuracy per model. Predictions are saved
to models/predictions.parquet so backtest.py can consume them.

Usage:
    python -m src.evaluate                    # all 3 models
    python -m src.evaluate lgbm arima         # subset
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from src import db
from src.config import FORECAST_HORIZON_DAYS, ROOT, TEST_MONTHS, TRAIN_YEARS, WFV_MIN_TEST_START
from src.preprocess import load_feature_matrix

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
PREDICTIONS_FILE = MODELS_DIR / "predictions.parquet"


def walk_forward_folds(dates: pd.DatetimeIndex, train_years: int = TRAIN_YEARS,
                       test_months: int = TEST_MONTHS,
                       min_test_start: str | None = WFV_MIN_TEST_START,
                       ) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Return list of (train_start, test_start, test_end) tuples. Expanding train window."""
    dates = pd.DatetimeIndex(sorted(dates.unique()))
    d0, d1 = dates.min(), dates.max()
    min_start = pd.Timestamp(min_test_start) if min_test_start else d0 + pd.DateOffset(years=train_years)
    folds = []
    train_start = d0
    test_start = max(train_start + pd.DateOffset(years=train_years), min_start)
    while test_start + pd.DateOffset(months=test_months) <= d1:
        test_end = test_start + pd.DateOffset(months=test_months)
        folds.append((train_start, test_start, test_end))
        test_start = test_end
    return folds


def _feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"symbol", "date", "target"}
    return [c for c in df.columns if c not in exclude]


def _fill_na(X: pd.DataFrame) -> pd.DataFrame:
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def evaluate_lgbm(folds, panel: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    from src.models.lgbm_model import LGBMModel

    rows = []
    for i, (tr_start, te_start, te_end) in enumerate(folds):
        tr = panel[(panel["date"] >= tr_start) & (panel["date"] < te_start)].dropna(subset=["target"])
        te = panel[(panel["date"] >= te_start) & (panel["date"] < te_end)].dropna(subset=["target"])
        if tr.empty or te.empty:
            continue

        # last 10% of train as validation for early stopping
        cutoff = tr["date"].quantile(0.9)
        tr_fit = tr[tr["date"] < cutoff]
        tr_val = tr[tr["date"] >= cutoff]
        model = LGBMModel().fit(
            _fill_na(tr_fit[feature_cols]), tr_fit["target"],
            _fill_na(tr_val[feature_cols]) if len(tr_val) else None,
            tr_val["target"] if len(tr_val) else None,
        )
        pred = model.predict(_fill_na(te[feature_cols]))
        for sym, dt, y, yhat in zip(te["symbol"], te["date"], te["target"], pred):
            rows.append(("lgbm", i, sym, dt, float(y), float(yhat)))
        print(f"  fold {i}: lgbm  train={len(tr_fit):>6} test={len(te):>5} "
              f"rmse={_rmse(te['target'], pred):.5f} dir={_dir_acc(te['target'], pred):.3f}")
    return pd.DataFrame(rows, columns=["model", "fold", "symbol", "date", "y_true", "y_pred"])


def evaluate_arima(folds, panel: pd.DataFrame) -> pd.DataFrame:
    from src.models.arima_baseline import ARIMABaseline

    # need log_ret history
    clean = db.load_prices_clean()

    rows = []
    for i, (tr_start, te_start, te_end) in enumerate(folds):
        tr_returns = clean[(clean["date"] >= tr_start) & (clean["date"] < te_start)]
        te = panel[(panel["date"] >= te_start) & (panel["date"] < te_end)].dropna(subset=["target"])
        if tr_returns.empty or te.empty:
            continue
        model = ARIMABaseline(horizon=FORECAST_HORIZON_DAYS).fit(tr_returns[["symbol", "date", "log_ret"]])
        pred = model.predict(te["symbol"])
        for sym, dt, y, yhat in zip(te["symbol"], te["date"], te["target"], pred):
            rows.append(("arima", i, sym, dt, float(y), float(yhat)))
        print(f"  fold {i}: arima train_syms={tr_returns['symbol'].nunique():>2} "
              f"test={len(te):>5} rmse={_rmse(te['target'], pred):.5f} "
              f"dir={_dir_acc(te['target'], pred):.3f}")
    return pd.DataFrame(rows, columns=["model", "fold", "symbol", "date", "y_true", "y_pred"])


def evaluate_lstm(folds, panel: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    from src.models.lstm_model import LOOKBACK, LSTMModel

    rows = []
    for i, (tr_start, te_start, te_end) in enumerate(folds):
        tr = panel[(panel["date"] >= tr_start) & (panel["date"] < te_start)]
        te = panel[(panel["date"] >= te_start) & (panel["date"] < te_end)].dropna(subset=["target"])
        if tr.empty or te.empty:
            continue

        # LSTM needs contiguous history per symbol; feed the whole train + test window
        tr_ready = tr.dropna(subset=["target"]).copy()
        model = LSTMModel(epochs=5).fit(
            _fill_na_panel(tr_ready), feature_cols, target_col="target"
        )
        # For prediction we need each test date to have LOOKBACK days of history preceding it
        # — feed cleaned tr + te concatenated, then select test rows.
        pred_panel = pd.concat([tr, te], ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
        preds_all = model.predict(_fill_na_panel(pred_panel), feature_cols)
        pred_panel["_pred"] = preds_all
        te_pred = pred_panel[pred_panel["date"] >= te_start].dropna(subset=["target"])

        for sym, dt, y, yhat in zip(te_pred["symbol"], te_pred["date"], te_pred["target"], te_pred["_pred"]):
            rows.append(("lstm", i, sym, dt, float(y), float(yhat)))
        print(f"  fold {i}: lstm  train={len(tr_ready):>6} test={len(te_pred):>5} "
              f"rmse={_rmse(te_pred['target'], te_pred['_pred']):.5f} "
              f"dir={_dir_acc(te_pred['target'], te_pred['_pred']):.3f}")
    return pd.DataFrame(rows, columns=["model", "fold", "symbol", "date", "y_true", "y_pred"])


def _fill_na_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN in feature columns only; keep symbol/date/target intact."""
    out = df.copy()
    for c in out.columns:
        if c not in ("symbol", "date", "target") and out[c].dtype != "O":
            out[c] = out[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def _dir_acc(y_true, y_pred) -> float:
    yt = np.sign(np.asarray(y_true))
    yp = np.sign(np.asarray(y_pred))
    mask = yt != 0
    if not mask.any():
        return float("nan")
    return float((yt[mask] == yp[mask]).mean())


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    out = preds.groupby("model").apply(
        lambda g: pd.Series({
            "n_predictions": len(g),
            "rmse": _rmse(g["y_true"], g["y_pred"]),
            "mae": float(np.mean(np.abs(g["y_true"] - g["y_pred"]))),
            "directional_acc": _dir_acc(g["y_true"], g["y_pred"]),
            "corr": float(np.corrcoef(g["y_true"], g["y_pred"])[0, 1]) if len(g) > 1 else float("nan"),
        }),
        include_groups=False,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=None,
                    help="Models to evaluate (lgbm, arima, lstm). Default: all.")
    args = ap.parse_args(argv)

    which = set(args.models) if args.models else {"lgbm", "arima", "lstm"}
    valid = {"lgbm", "arima", "lstm"}
    invalid = which - valid
    if invalid:
        raise SystemExit(f"Unknown models: {invalid}. Valid: {sorted(valid)}")

    print("Loading feature matrix...")
    panel = load_feature_matrix()
    if panel.empty:
        raise SystemExit("features table empty; run `python -m src.preprocess` first.")
    print(f"  {len(panel):,} rows across {panel['symbol'].nunique()} symbols, "
          f"{panel['date'].min().date()} → {panel['date'].max().date()}")

    feature_cols = _feature_columns(panel)
    print(f"  {len(feature_cols)} feature columns")

    folds = walk_forward_folds(pd.DatetimeIndex(panel["date"].unique()))
    print(f"  {len(folds)} walk-forward folds")
    for i, (a, b, c) in enumerate(folds):
        print(f"    fold {i}: train {a.date()} → {b.date()},  test {b.date()} → {c.date()}")

    all_preds = []
    if "lgbm" in which:
        t = time.time()
        print("\n=== LightGBM ===")
        all_preds.append(evaluate_lgbm(folds, panel, feature_cols))
        print(f"  lgbm eval took {time.time() - t:.1f}s")
    if "arima" in which:
        t = time.time()
        print("\n=== ARIMA baseline ===")
        all_preds.append(evaluate_arima(folds, panel))
        print(f"  arima eval took {time.time() - t:.1f}s")
    if "lstm" in which:
        t = time.time()
        print("\n=== LSTM ===")
        all_preds.append(evaluate_lstm(folds, panel, feature_cols))
        print(f"  lstm eval took {time.time() - t:.1f}s")

    preds = pd.concat(all_preds, ignore_index=True)
    preds.to_parquet(PREDICTIONS_FILE)
    print(f"\nSaved {len(preds):,} predictions to {PREDICTIONS_FILE}")

    print("\n=== Overall summary (across all folds) ===")
    print(summarize(preds).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

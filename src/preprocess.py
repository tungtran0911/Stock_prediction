"""Step 2: clean prices + build features + define target.

Pipeline:
    prices_raw -> prices_clean (log returns, gap-filled)
    prices_clean -> features   (technical indicators + 5-day forward return target)

Usage:
    python -m src.preprocess               # process everything in prices_raw
    python -m src.preprocess VNM FPT       # only listed symbols
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Iterable

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from src import db
from src.config import FORECAST_HORIZON_DAYS


# ---------- cleaning ----------

MAX_ABS_DAILY_RETURN = 0.20  # anything larger looks like a data error
MAX_GAP_FFILL = 3            # forward-fill runs of at most this many missing days


def clean_symbol(df: pd.DataFrame) -> pd.DataFrame:
    """Clean one symbol's OHLCV. Assumes df already sorted by date, dtype-safe."""
    df = df.sort_values("date").reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"])

    # forward-fill short gaps on close/open/high/low
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].ffill(limit=MAX_GAP_FFILL)
    df["volume"] = df["volume"].fillna(0)

    # drop rows where close still missing (long gap at start)
    df = df.dropna(subset=["close"]).reset_index(drop=True)

    # log return + outlier flag
    df["log_ret"] = np.log(df["close"]).diff()
    outlier = df["log_ret"].abs() > MAX_ABS_DAILY_RETURN
    if outlier.any():
        # replace with NaN, then forward-fill price for that row
        df.loc[outlier, "log_ret"] = np.nan
    return df


def clean_all(symbols: Iterable[str] | None = None) -> pd.DataFrame:
    raw = db.load_prices_raw()
    if raw.empty:
        raise SystemExit("prices_raw is empty; run `python -m src.crawl` first.")

    if symbols:
        raw = raw[raw["symbol"].isin(list(symbols))]

    cleaned = []
    for sym, g in tqdm(raw.groupby("symbol"), desc="clean"):
        cleaned.append(clean_symbol(g))
    out = pd.concat(cleaned, ignore_index=True)

    # persist
    with db.connect() as conn:
        cols = ["symbol", "date", "open", "high", "low", "close", "volume", "log_ret"]
        payload = out[cols].copy()
        payload["date"] = payload["date"].dt.strftime("%Y-%m-%d")
        conn.executemany(
            "INSERT OR REPLACE INTO prices_clean "
            "(symbol, date, open, high, low, close, volume, log_ret) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            payload.itertuples(index=False, name=None),
        )
    return out


# ---------- features ----------

def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    roll_up = up.ewm(alpha=1 / n, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / n, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig, macd - sig


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    tr = pd.concat([
        (high - low).abs(),
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def build_features_for_symbol(df: pd.DataFrame) -> pd.DataFrame:
    """Build ~30 features + 5-day forward return target for one symbol."""
    d = df.copy().sort_values("date").reset_index(drop=True)
    c, h, l, v = d["close"], d["high"], d["low"], d["volume"]

    feats = pd.DataFrame(index=d.index)

    # returns
    for k in (1, 5, 10, 20):
        feats[f"ret_{k}d"] = np.log(c).diff(k)

    # SMA / EMA ratios (scale-free)
    for k in (5, 10, 20, 50, 200):
        feats[f"sma_ratio_{k}"] = c / c.rolling(k).mean() - 1
    for k in (12, 26, 50):
        feats[f"ema_ratio_{k}"] = c / c.ewm(span=k, adjust=False).mean() - 1

    # momentum
    feats["rsi_14"] = _rsi(c, 14)
    feats["rsi_21"] = _rsi(c, 21)
    macd, macd_sig, macd_hist = _macd(c)
    # normalize by price to keep features scale-free across stocks
    feats["macd"] = macd / c
    feats["macd_signal"] = macd_sig / c
    feats["macd_hist"] = macd_hist / c

    # volatility
    for k in (5, 20, 60):
        feats[f"realized_vol_{k}"] = d["log_ret"].rolling(k).std() * np.sqrt(252)
    atr14 = _atr(h, l, c, 14)
    feats["atr_ratio_14"] = atr14 / c

    # Bollinger position
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    feats["bb_pct"] = (c - (sma20 - 2 * std20)) / (4 * std20)

    # volume
    feats["vol_ratio_20"] = v / v.rolling(20).mean()
    feats["vol_ratio_50"] = v / v.rolling(50).mean()
    obv = ((np.sign(d["log_ret"]).fillna(0)) * v).cumsum()
    feats["obv_ratio_20"] = obv / obv.rolling(20).mean().replace(0, np.nan) - 1

    # calendar
    dt = pd.to_datetime(d["date"])
    feats["dow"] = dt.dt.dayofweek
    feats["month"] = dt.dt.month

    # target: log return from t+1 close to t+1+H close (executable next-day open→exit)
    fwd = np.log(c).shift(-FORECAST_HORIZON_DAYS) - np.log(c)
    target = fwd.shift(-1)  # avoid using today's close in the label
    feats["_target"] = target

    feats["symbol"] = d["symbol"].values
    feats["date"] = dt.dt.strftime("%Y-%m-%d").values
    return feats


def build_features(symbols: Iterable[str] | None = None) -> pd.DataFrame:
    clean = db.load_prices_clean()
    if clean.empty:
        raise SystemExit("prices_clean is empty; run cleaning first.")

    if symbols:
        clean = clean[clean["symbol"].isin(list(symbols))]

    all_feats = []
    for sym, g in tqdm(clean.groupby("symbol"), desc="features"):
        all_feats.append(build_features_for_symbol(g))
    feats_df = pd.concat(all_feats, ignore_index=True)

    # write rows as JSON payloads (schema-flexible)
    feature_cols = [c for c in feats_df.columns if c not in ("symbol", "date", "_target")]
    with db.connect() as conn:
        rows = []
        for _, r in feats_df.iterrows():
            payload = {k: (None if pd.isna(r[k]) else float(r[k])) for k in feature_cols}
            target = None if pd.isna(r["_target"]) else float(r["_target"])
            rows.append((r["symbol"], r["date"], json.dumps(payload), target))
        conn.executemany(
            "INSERT OR REPLACE INTO features (symbol, date, payload, target) VALUES (?, ?, ?, ?)",
            rows,
        )
    return feats_df


def load_feature_matrix() -> pd.DataFrame:
    """Load features as a wide dataframe: rows = (symbol, date), cols = feature names + target."""
    with db.connect() as conn:
        df = pd.read_sql_query(
            "SELECT symbol, date, payload, target FROM features ORDER BY symbol, date",
            conn,
            parse_dates=["date"],
        )
    if df.empty:
        return df
    feats = pd.json_normalize(df["payload"].map(json.loads))
    out = pd.concat([df[["symbol", "date", "target"]], feats], axis=1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="*", help="Symbols to process (default: all)")
    ap.add_argument("--skip-clean", action="store_true")
    args = ap.parse_args(argv)

    symbols = [s.upper() for s in args.symbols] if args.symbols else None
    if not args.skip_clean:
        cleaned = clean_all(symbols)
        print(f"Cleaned {len(cleaned):,} rows across {cleaned['symbol'].nunique()} symbols")

    feats = build_features(symbols)
    non_null_targets = feats["_target"].notna().sum()
    print(f"Built {len(feats):,} feature rows, {non_null_targets:,} with a valid target")
    return 0


if __name__ == "__main__":
    sys.exit(main())

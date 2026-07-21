"""SQLite storage layer. Small enough to fit the whole VN30 daily history."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from src.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices_raw (
    symbol   TEXT NOT NULL,
    date     TEXT NOT NULL,
    open     REAL,
    high     REAL,
    low      REAL,
    close    REAL,
    volume   REAL,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS prices_clean (
    symbol   TEXT NOT NULL,
    date     TEXT NOT NULL,
    open     REAL,
    high     REAL,
    low      REAL,
    close    REAL,
    volume   REAL,
    log_ret  REAL,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS features (
    symbol   TEXT NOT NULL,
    date     TEXT NOT NULL,
    -- feature columns are stored as a JSON blob to keep schema flexible
    payload  TEXT NOT NULL,
    target   REAL,   -- forward return over FORECAST_HORIZON_DAYS
    PRIMARY KEY (symbol, date)
);

CREATE INDEX IF NOT EXISTS idx_features_date ON features(date);
CREATE INDEX IF NOT EXISTS idx_clean_date ON prices_clean(date);
"""


@contextmanager
def connect(path: Path | str = DB_PATH):
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(path: Path | str = DB_PATH) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)


def upsert_prices_raw(df: pd.DataFrame, path: Path | str = DB_PATH) -> int:
    """df must have columns: symbol, date, open, high, low, close, volume."""
    if df.empty:
        return 0
    cols = ["symbol", "date", "open", "high", "low", "close", "volume"]
    rows = df[cols].itertuples(index=False, name=None)
    with connect(path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO prices_raw "
            "(symbol, date, open, high, low, close, volume) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    return len(df)


def load_prices_raw(symbol: str | None = None, path: Path | str = DB_PATH) -> pd.DataFrame:
    q = "SELECT * FROM prices_raw"
    params: tuple = ()
    if symbol:
        q += " WHERE symbol = ?"
        params = (symbol,)
    q += " ORDER BY symbol, date"
    with connect(path) as conn:
        df = pd.read_sql_query(q, conn, params=params, parse_dates=["date"])
    return df


def load_prices_clean(symbol: str | None = None, path: Path | str = DB_PATH) -> pd.DataFrame:
    q = "SELECT * FROM prices_clean"
    params: tuple = ()
    if symbol:
        q += " WHERE symbol = ?"
        params = (symbol,)
    q += " ORDER BY symbol, date"
    with connect(path) as conn:
        df = pd.read_sql_query(q, conn, params=params, parse_dates=["date"])
    return df

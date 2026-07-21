"""Step 1: crawl VN30 OHLCV via vnstock into SQLite.

Usage:
    python -m src.crawl                # crawl full VN30 from START_DATE to today
    python -m src.crawl VNM FPT        # crawl only listed symbols
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date

# vnstock prints Vietnamese diacritics on import; make sure stdout can handle them
# on Windows (default cp1252 raises UnicodeEncodeError).
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

import pandas as pd
from tqdm import tqdm

from src import db
from src.config import END_DATE, START_DATE, VN30


def _import_vnstock():
    try:
        from vnstock import Vnstock  # type: ignore
    except ImportError as e:
        raise SystemExit(
            "vnstock not installed. Run: pip install -U vnstock"
        ) from e
    return Vnstock


def fetch_symbol(symbol: str, start: str, end: str, source: str = "VCI") -> pd.DataFrame:
    """Fetch daily OHLCV for one symbol. Returns df with the columns db.upsert expects."""
    Vnstock = _import_vnstock()
    stock = Vnstock().stock(symbol=symbol, source=source)
    raw = stock.quote.history(start=start, end=end, interval="1D")
    if raw is None or raw.empty:
        return pd.DataFrame()

    # vnstock 3.x returns columns: time, open, high, low, close, volume
    df = raw.rename(columns={"time": "date"}).copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["symbol"] = symbol
    return df[["symbol", "date", "open", "high", "low", "close", "volume"]]


def _symbols_already_up_to_date(symbols: list[str], end: str, tolerance_days: int = 5) -> set[str]:
    """Skip a symbol if its stored max date is within `tolerance_days` of `end`
    (to handle weekends and holidays)."""
    from datetime import datetime, timedelta

    end_dt = datetime.fromisoformat(end).date()
    cutoff = end_dt - timedelta(days=tolerance_days)
    with db.connect() as conn:
        cur = conn.execute(
            "SELECT symbol, MAX(date) FROM prices_raw GROUP BY symbol"
        )
        latest = {sym: datetime.fromisoformat(mx).date() for sym, mx in cur.fetchall() if mx}
    return {s for s in symbols if latest.get(s) and latest[s] >= cutoff}


def crawl(
    symbols: list[str],
    start: str,
    end: str | None,
    request_delay: float = 4.0,
    skip_existing: bool = True,
) -> None:
    end = end or date.today().isoformat()
    db.init_db()

    if skip_existing:
        done = _symbols_already_up_to_date(symbols, end)
        if done:
            print(f"Skipping {len(done)} symbols already up-to-date: {sorted(done)}")
        symbols = [s for s in symbols if s not in done]

    if not symbols:
        print("Nothing to crawl.")
        return

    print(
        f"Crawling {len(symbols)} symbols from {start} to {end} "
        f"(delay={request_delay}s between symbols)"
    )

    for sym in tqdm(symbols, desc="symbols"):
        for attempt in range(4):
            try:
                df = fetch_symbol(sym, start, end)
                if df.empty:
                    tqdm.write(f"  {sym}: no data")
                    break
                n = db.upsert_prices_raw(df)
                tqdm.write(
                    f"  {sym}: {n} rows ({df['date'].min()} → {df['date'].max()})"
                )
                break
            except Exception as e:
                msg = str(e).lower()
                if "rate limit" in msg or "429" in msg or "quota" in msg:
                    wait = 65
                elif "connection" in msg or "timeout" in msg:
                    wait = 10 * (attempt + 1)
                else:
                    wait = 5 * (attempt + 1)
                tqdm.write(
                    f"  {sym} attempt {attempt + 1} failed ({e.__class__.__name__}: "
                    f"{str(e)[:80]}); sleeping {wait}s"
                )
                time.sleep(wait)
        else:
            tqdm.write(f"  {sym}: gave up after 4 attempts")
        # Guest tier: 20 requests/minute — stay well below.
        time.sleep(request_delay)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="*", help="Symbols to crawl (default: VN30)")
    ap.add_argument("--start", default=START_DATE)
    ap.add_argument("--end", default=END_DATE)
    ap.add_argument("--delay", type=float, default=4.0, help="Seconds between requests (guest tier is 20 req/min)")
    ap.add_argument("--force", action="store_true", help="Refetch symbols already up to date")
    args = ap.parse_args(argv)

    symbols = [s.upper() for s in args.symbols] if args.symbols else VN30
    crawl(symbols, args.start, args.end, request_delay=args.delay, skip_existing=not args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())

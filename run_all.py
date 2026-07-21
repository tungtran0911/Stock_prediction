"""Convenience entry point: run the full pipeline end-to-end.

Usage:
    python run_all.py                    # everything (crawl → dashboard)
    python run_all.py --skip-crawl       # if data already fresh
    python run_all.py --models lgbm      # only train/eval a subset
    python run_all.py --no-dashboard     # skip launching Streamlit
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}


def sh(cmd: list[str], **kwargs):
    print(f"\n$ {' '.join(cmd)}\n" + "-" * 60)
    r = subprocess.run(cmd, cwd=ROOT, env=ENV, **kwargs)
    if r.returncode != 0:
        raise SystemExit(f"Step failed: {' '.join(cmd)} (rc={r.returncode})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-crawl", action="store_true")
    ap.add_argument("--skip-preprocess", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-backtest", action="store_true")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--models", nargs="*", default=["lgbm", "arima", "lstm"],
                    help="Models to train/eval")
    args = ap.parse_args()

    py = sys.executable

    if not args.skip_crawl:
        sh([py, "-m", "src.crawl"])
    if not args.skip_preprocess:
        sh([py, "-m", "src.preprocess"])
    if not args.skip_eval:
        sh([py, "-m", "src.evaluate", *args.models])
    if not args.skip_backtest:
        sh([py, "-m", "src.backtest"])
    if not args.no_dashboard:
        print("\nLaunching Streamlit — Ctrl+C to stop.")
        sh([py, "-m", "streamlit", "run", "app/streamlit_app.py"])


if __name__ == "__main__":
    main()

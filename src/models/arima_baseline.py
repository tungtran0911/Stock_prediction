"""ARIMA baseline: per-symbol univariate forecast of the 5-day cumulative log return.

This is a naive baseline — ARIMA on log returns rarely beats "predict zero", but it's the
econometric reference point the proposal asks for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.arima.model import ARIMA
except ImportError as e:
    raise SystemExit("statsmodels not installed. pip install statsmodels") from e


class ARIMABaseline:
    """Fits one ARIMA(1,0,1) per symbol on log_ret history seen in training.

    Prediction for a test row is the sum of the next FORECAST_HORIZON_DAYS forecasted returns.
    Because we don't refit per test day, this drifts — good enough as a baseline.
    """

    def __init__(self, order: tuple[int, int, int] = (1, 0, 1), horizon: int = 5):
        self.order = order
        self.horizon = horizon
        self._models: dict[str, "ARIMAResultsWrapper"] = {}

    def fit(self, panel: pd.DataFrame) -> "ARIMABaseline":
        """panel: DataFrame with columns [symbol, date, log_ret], sorted by date."""
        self._models.clear()
        for sym, g in panel.groupby("symbol"):
            series = g["log_ret"].dropna()
            if len(series) < 60:
                continue
            try:
                fit = ARIMA(series.values, order=self.order).fit()
                self._models[sym] = fit
            except Exception:
                continue
        return self

    def predict(self, symbols: pd.Series) -> np.ndarray:
        """Return one scalar forecast per test row (constant per symbol)."""
        out = np.zeros(len(symbols))
        # Forecast horizon returns once per symbol and sum them
        cache: dict[str, float] = {}
        for i, sym in enumerate(symbols):
            if sym in cache:
                out[i] = cache[sym]
                continue
            m = self._models.get(sym)
            if m is None:
                cache[sym] = 0.0
            else:
                try:
                    fc = m.forecast(steps=self.horizon)
                    cache[sym] = float(np.sum(fc))
                except Exception:
                    cache[sym] = 0.0
            out[i] = cache[sym]
        return out

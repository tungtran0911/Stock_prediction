"""Step 6: Streamlit dashboard.

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# so `import src.*` works when running via `streamlit run app/...`
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import db
from src.config import VN30
from src.evaluate import PREDICTIONS_FILE
from src.backtest import RESULTS_FILE, performance_metrics

st.set_page_config(page_title="VN Stock Prediction", layout="wide")
st.title("Vietnamese Equity Prediction Dashboard")

tab_data, tab_pred, tab_bt = st.tabs(["📈 Data browser", "🔮 Predictions", "💰 Backtest"])


# ---------------- Data browser ----------------
with tab_data:
    st.header("Prices in database")
    try:
        clean = db.load_prices_clean()
    except Exception as e:
        st.error(f"Cannot load prices_clean: {e}")
        clean = pd.DataFrame()

    if clean.empty:
        st.warning("`prices_clean` is empty. Run `python -m src.preprocess` first.")
    else:
        left, right = st.columns([1, 3])
        with left:
            symbols = sorted(clean["symbol"].unique())
            sym = st.selectbox("Symbol", symbols, index=symbols.index("VNM") if "VNM" in symbols else 0)
        with right:
            g = clean[clean["symbol"] == sym].sort_values("date")
            st.write(f"{len(g):,} rows, {g['date'].min().date()} → {g['date'].max().date()}")
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=g["date"], open=g["open"], high=g["high"], low=g["low"], close=g["close"],
                name=sym,
            ))
            fig.update_layout(xaxis_rangeslider_visible=False, height=450)
            st.plotly_chart(fig, use_container_width=True)


# ---------------- Predictions ----------------
with tab_pred:
    st.header("Model predictions")
    if not Path(PREDICTIONS_FILE).exists():
        st.warning(f"`{PREDICTIONS_FILE}` missing. Run `python -m src.evaluate`.")
    else:
        preds = pd.read_parquet(PREDICTIONS_FILE)
        preds["date"] = pd.to_datetime(preds["date"])

        col1, col2 = st.columns(2)
        with col1:
            model = st.selectbox("Model", sorted(preds["model"].unique()))
        with col2:
            sym = st.selectbox("Symbol", sorted(preds["symbol"].unique()), key="pred_sym")

        mp = preds[(preds["model"] == model) & (preds["symbol"] == sym)].sort_values("date")
        if mp.empty:
            st.info("No predictions for this combination.")
        else:
            st.subheader("Predicted vs realized 5-day forward log return")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=mp["date"], y=mp["y_true"], name="realized", mode="lines"))
            fig.add_trace(go.Scatter(x=mp["date"], y=mp["y_pred"], name="predicted", mode="lines"))
            st.plotly_chart(fig, use_container_width=True)

            rmse = float(np.sqrt(np.mean((mp["y_true"] - mp["y_pred"]) ** 2)))
            corr = float(mp["y_true"].corr(mp["y_pred"]))
            direction = float((np.sign(mp["y_true"]) == np.sign(mp["y_pred"])).mean())
            c1, c2, c3 = st.columns(3)
            c1.metric("RMSE", f"{rmse:.4f}")
            c2.metric("Correlation", f"{corr:.3f}")
            c3.metric("Directional accuracy", f"{direction:.1%}")

        st.divider()
        st.subheader("Latest predictions across all symbols")
        latest_date = preds[preds["model"] == model]["date"].max()
        latest = (
            preds[(preds["model"] == model) & (preds["date"] == latest_date)]
            .sort_values("y_pred", ascending=False)
        )
        st.caption(f"Predictions for {latest_date.date()}")
        st.dataframe(latest[["symbol", "y_pred", "y_true"]], use_container_width=True)


# ---------------- Backtest ----------------
with tab_bt:
    st.header("Backtest: long top-N strategy vs equal-weight VN30")
    if not Path(RESULTS_FILE).exists():
        st.warning(f"`{RESULTS_FILE}` missing. Run `python -m src.backtest`.")
    else:
        res = pd.read_parquet(RESULTS_FILE)
        res["date"] = pd.to_datetime(res["date"])

        fig = go.Figure()
        for m in sorted(res["model"].unique()):
            g = res[res["model"] == m].sort_values("date").copy()
            g["cum"] = (1 + g["ret"].fillna(0)).cumprod()
            fig.add_trace(go.Scatter(x=g["date"], y=g["cum"], name=m, mode="lines"))
        fig.update_layout(height=450, yaxis_title="Cumulative return (=1 at start)")
        st.plotly_chart(fig, use_container_width=True)

        metrics = [performance_metrics(res[res["model"] == m]["ret"], m) for m in sorted(res["model"].unique())]
        st.subheader("Performance summary")
        st.dataframe(pd.DataFrame(metrics), use_container_width=True)

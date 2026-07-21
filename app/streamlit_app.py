"""VN30 Stock Prediction — Streamlit dashboard.

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import db
from src.backtest import RESULTS_FILE, performance_metrics
from src.evaluate import PREDICTIONS_FILE

# ---------------- Page config & global CSS ----------------

st.set_page_config(
    page_title="VN30 Quant Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Compact top spacing */
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px; }

/* KPI card look */
[data-testid="stMetric"] {
    background: #161b22;
    border: 1px solid #262d36;
    border-radius: 10px;
    padding: 14px 18px;
    box-shadow: 0 1px 2px rgba(0,0,0,.25);
}
[data-testid="stMetricLabel"] p {
    font-size: 0.78rem !important;
    color: #8b98a5 !important;
    text-transform: uppercase;
    letter-spacing: .04em;
}
[data-testid="stMetricValue"] {
    font-size: 1.55rem !important;
    font-weight: 600 !important;
}
[data-testid="stMetricDelta"] {
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}

/* Sidebar */
[data-testid="stSidebar"] { background: #0b0e13; border-right: 1px solid #1c2129; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 { color: #00d09c; }

/* Tabs -> pill nav */
[data-testid="stRadio"] > div { gap: 4px; }

/* Section headings */
h2, h3 { border-bottom: 1px solid #1c2129; padding-bottom: 4px; margin-top: 0; }

/* Dataframe */
.stDataFrame { border-radius: 8px; overflow: hidden; }

/* Hide streamlit default footer */
footer { visibility: hidden; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

UP_COLOR = "#22c55e"
DOWN_COLOR = "#ef4444"
NEUTRAL_COLOR = "#94a3b8"

# ---------------- Data loading (cached) ----------------

@st.cache_data(ttl=300, show_spinner=False)
def load_clean() -> pd.DataFrame:
    try:
        return db.load_prices_clean()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def load_predictions() -> pd.DataFrame:
    if not Path(PREDICTIONS_FILE).exists():
        return pd.DataFrame()
    df = pd.read_parquet(PREDICTIONS_FILE)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=300, show_spinner=False)
def load_backtest() -> pd.DataFrame:
    if not Path(RESULTS_FILE).exists():
        return pd.DataFrame()
    df = pd.read_parquet(RESULTS_FILE)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---------------- Sidebar navigation ----------------

with st.sidebar:
    st.markdown("### 📈 VN30 Quant")
    st.caption("Dự đoán giá cổ phiếu Việt Nam")

    page = st.radio(
        "Điều hướng",
        [
            "🏠 Tổng quan",
            "📊 Giá & Chỉ báo",
            "🔮 Dự đoán",
            "💰 Backtest",
            "ℹ️ Về dự án",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("**Nguồn dữ liệu**")
    st.caption("• `vnstock 3.x` (OHLCV VN30)")
    st.caption("• 3 model: ARIMA, LightGBM, LSTM")
    st.caption("• Walk-forward 9 folds, 2022→2026")

    st.divider()
    with st.expander("Data status"):
        clean_df = load_clean()
        if clean_df.empty:
            st.error("Chưa có data. Chạy `python -m src.crawl`")
        else:
            st.success(
                f"{clean_df['symbol'].nunique()} mã, "
                f"{len(clean_df):,} rows\n\n"
                f"Đến {clean_df['date'].max().date()}"
            )


# ---------------- Helpers ----------------

def market_summary(clean: pd.DataFrame) -> dict:
    """Compute top-of-dashboard KPIs from the price panel."""
    if clean.empty:
        return {}
    idx = clean.groupby("symbol")["date"].idxmax()
    last = clean.loc[idx].set_index("symbol")

    prev_idx = (
        clean.sort_values(["symbol", "date"])
        .groupby("symbol")
        .tail(2)
        .groupby("symbol")
        .head(1)
        .set_index("symbol")
    )
    dret = (last["close"] - prev_idx["close"]) / prev_idx["close"]

    lookback = clean[clean["date"] >= last["date"].max() - pd.Timedelta(days=45)]
    first_in_win = lookback.groupby("symbol").head(1).set_index("symbol")
    ret_30d = (last["close"] - first_in_win["close"]) / first_in_win["close"]

    return {
        "as_of": last["date"].max(),
        "n_symbols": int(last.index.nunique()),
        "up": int((dret > 0).sum()),
        "down": int((dret < 0).sum()),
        "flat": int((dret == 0).sum()),
        "mean_dret": float(dret.mean()),
        "mean_ret_30d": float(ret_30d.mean()),
        "vn30_avg_close": float(last["close"].mean()),
        "top_gainers": dret.sort_values(ascending=False).head(3),
        "top_losers": dret.sort_values(ascending=True).head(3),
        "last_table": last.assign(dret=dret, ret_30d=ret_30d).reset_index()
        [["symbol", "close", "dret", "ret_30d", "volume"]]
        .sort_values("dret", ascending=False),
    }


def color_delta_html(val: float, suffix: str = "%") -> str:
    if pd.isna(val):
        return "—"
    color = UP_COLOR if val > 0 else (DOWN_COLOR if val < 0 else NEUTRAL_COLOR)
    arrow = "▲" if val > 0 else ("▼" if val < 0 else "•")
    return f'<span style="color:{color}">{arrow} {val * 100:+.2f}{suffix}</span>'


def style_price_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Giá"] = out["close"].map(lambda x: f"{x:,.2f}")
    out["Thay đổi ngày"] = out["dret"].map(lambda x: color_delta_html(x))
    out["Thay đổi 30d"] = out["ret_30d"].map(lambda x: color_delta_html(x))
    out["KL"] = out["volume"].map(lambda x: f"{x:,.0f}")
    out.rename(columns={"symbol": "Mã"}, inplace=True)
    return out[["Mã", "Giá", "Thay đổi ngày", "Thay đổi 30d", "KL"]]


# =====================================================================
# PAGE: OVERVIEW
# =====================================================================

if page == "🏠 Tổng quan":
    st.markdown("## 🏠 Tổng quan thị trường VN30")

    clean = load_clean()
    if clean.empty:
        st.error("Chưa có dữ liệu. Chạy `python -m src.crawl` trước.")
        st.stop()

    m = market_summary(clean)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Cập nhật đến", m["as_of"].strftime("%d/%m/%Y"), f"{m['n_symbols']} mã")
    c2.metric("Giá TB VN30", f"{m['vn30_avg_close']:,.0f} VND",
              f"{m['mean_dret'] * 100:+.2f}% ngày")
    c3.metric("Tăng", f"{m['up']}", f"{m['up'] / m['n_symbols']:.0%}",
              delta_color="normal")
    c4.metric("Giảm", f"{m['down']}", f"{m['down'] / m['n_symbols']:.0%}",
              delta_color="inverse")
    c5.metric("Lợi nhuận TB 30d", f"{m['mean_ret_30d'] * 100:+.2f}%",
              delta_color="normal")

    st.markdown("")

    left, right = st.columns([1, 1])

    with left:
        st.markdown("### 🚀 Top tăng / giảm")
        g_col, l_col = st.columns(2)
        with g_col:
            st.markdown("**Top gainers**")
            for sym, v in m["top_gainers"].items():
                st.markdown(
                    f"<div style='padding:6px 0;border-bottom:1px solid #1c2129;'>"
                    f"<b>{sym}</b>&nbsp;&nbsp;{color_delta_html(v)}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        with l_col:
            st.markdown("**Top losers**")
            for sym, v in m["top_losers"].items():
                st.markdown(
                    f"<div style='padding:6px 0;border-bottom:1px solid #1c2129;'>"
                    f"<b>{sym}</b>&nbsp;&nbsp;{color_delta_html(v)}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    with right:
        st.markdown("### 📊 Độ rộng thị trường")
        breadth = pd.DataFrame(
            {"trạng thái": ["Tăng", "Giảm", "Đứng"],
             "số mã": [m["up"], m["down"], m["flat"]]}
        )
        fig = go.Figure(
            go.Bar(
                x=breadth["số mã"], y=breadth["trạng thái"], orientation="h",
                marker_color=[UP_COLOR, DOWN_COLOR, NEUTRAL_COLOR],
                text=breadth["số mã"], textposition="outside",
            )
        )
        fig.update_layout(
            height=180, margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(showgrid=False),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 📋 Bảng giá VN30")
    styled = style_price_table(m["last_table"])
    html = styled.to_html(escape=False, index=False, classes="vn30-table")
    st.markdown(
        f"<style>.vn30-table {{width:100%;font-size:0.9rem;}}"
        f".vn30-table th {{background:#161b22;color:#8b98a5;text-align:left;padding:8px;}}"
        f".vn30-table td {{padding:6px 8px;border-bottom:1px solid #1c2129;}}"
        f"</style>{html}",
        unsafe_allow_html=True,
    )


# =====================================================================
# PAGE: PRICES & INDICATORS
# =====================================================================

elif page == "📊 Giá & Chỉ báo":
    st.markdown("## 📊 Biểu đồ giá & chỉ báo kỹ thuật")

    clean = load_clean()
    if clean.empty:
        st.error("Chưa có dữ liệu. Chạy `python -m src.crawl` trước.")
        st.stop()

    symbols = sorted(clean["symbol"].unique())
    default_sym = "VNM" if "VNM" in symbols else symbols[0]

    top = st.columns([1, 1, 1, 3])
    with top[0]:
        sym = st.selectbox("Mã", symbols, index=symbols.index(default_sym))
    with top[1]:
        window = st.selectbox("Cửa sổ", ["3T", "6T", "1N", "3N", "5N", "Toàn bộ"], index=3)
    with top[2]:
        show_volume = st.checkbox("Hiện KL", value=True)

    g = clean[clean["symbol"] == sym].sort_values("date").copy()
    if not g.empty:
        end = g["date"].max()
        deltas = {"3T": 90, "6T": 180, "1N": 365, "3N": 3 * 365, "5N": 5 * 365}
        if window != "Toàn bộ":
            start = end - pd.Timedelta(days=deltas[window])
            g = g[g["date"] >= start]

    if g.empty:
        st.warning(f"Không có dữ liệu cho {sym} trong cửa sổ này.")
        st.stop()

    last_row = g.iloc[-1]
    prev_row = g.iloc[-2] if len(g) >= 2 else last_row
    d_change = (last_row["close"] - prev_row["close"]) / prev_row["close"] if prev_row["close"] else 0
    p_change_1y = (
        (last_row["close"] - g.iloc[max(0, len(g) - 252)]["close"]) / g.iloc[max(0, len(g) - 252)]["close"]
        if len(g) > 5 else 0
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Giá đóng cửa", f"{last_row['close']:,.2f}", f"{d_change * 100:+.2f}%")
    k2.metric("Cao/Thấp phiên", f"{last_row['high']:,.2f} / {last_row['low']:,.2f}")
    k3.metric("Khối lượng", f"{last_row['volume']:,.0f}")
    k4.metric("1 năm", f"{p_change_1y * 100:+.2f}%")

    sma20 = g["close"].rolling(20).mean()
    sma50 = g["close"].rolling(50).mean()

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=g["date"], open=g["open"], high=g["high"], low=g["low"], close=g["close"],
        name=sym, increasing_line_color=UP_COLOR, decreasing_line_color=DOWN_COLOR,
    ))
    fig.add_trace(go.Scatter(x=g["date"], y=sma20, name="SMA20",
                              line=dict(color="#facc15", width=1.2)))
    fig.add_trace(go.Scatter(x=g["date"], y=sma50, name="SMA50",
                              line=dict(color="#60a5fa", width=1.2)))
    fig.update_layout(
        height=520 if not show_volume else 420,
        margin=dict(l=10, r=10, t=20, b=20),
        xaxis_rangeslider_visible=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0e1117",
        legend=dict(orientation="h", yanchor="top", y=1.08, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#1c2129")
    fig.update_yaxes(gridcolor="#1c2129")
    st.plotly_chart(fig, use_container_width=True)

    if show_volume:
        vfig = go.Figure(go.Bar(x=g["date"], y=g["volume"], marker_color="#475569", name="KL"))
        vfig.update_layout(
            height=150, margin=dict(l=10, r=10, t=5, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0e1117",
            yaxis_title="Khối lượng",
        )
        vfig.update_xaxes(gridcolor="#1c2129")
        vfig.update_yaxes(gridcolor="#1c2129")
        st.plotly_chart(vfig, use_container_width=True)


# =====================================================================
# PAGE: PREDICTIONS
# =====================================================================

elif page == "🔮 Dự đoán":
    st.markdown("## 🔮 So sánh dự đoán 5 ngày tới")

    preds = load_predictions()
    if preds.empty:
        st.warning("Chưa có predictions. Chạy `python -m src.evaluate`.")
        st.stop()

    st.markdown("### Chất lượng model (out-of-sample)")
    summary = (
        preds.groupby("model")
        .apply(lambda g: pd.Series({
            "n": len(g),
            "rmse": float(np.sqrt(np.mean((g["y_true"] - g["y_pred"]) ** 2))),
            "dir_acc": float((np.sign(g["y_true"]) == np.sign(g["y_pred"])).mean()),
            "corr": float(g["y_true"].corr(g["y_pred"])),
        }), include_groups=False)
        .reset_index()
    )

    kpi_cols = st.columns(len(summary))
    for i, row in summary.iterrows():
        with kpi_cols[i]:
            st.metric(
                f"{row['model'].upper()}",
                f"RMSE {row['rmse']:.4f}",
                f"{row['dir_acc'] * 100:+.1f}% dir · ρ={row['corr']:+.3f}",
                delta_color="off",
            )

    st.markdown("")

    sel1, sel2, sel3 = st.columns([1, 1, 3])
    with sel1:
        model = st.selectbox("Model", sorted(preds["model"].unique()))
    with sel2:
        syms = sorted(preds["symbol"].unique())
        sym = st.selectbox("Mã", syms, index=syms.index("VNM") if "VNM" in syms else 0)

    mp = preds[(preds["model"] == model) & (preds["symbol"] == sym)].sort_values("date")
    if mp.empty:
        st.info("Không có dự đoán nào.")
    else:
        st.markdown(f"#### {sym} — {model.upper()}: dự đoán vs thực tế")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mp["date"], y=mp["y_true"], name="Thực tế",
                                  line=dict(color="#94a3b8", width=1.5)))
        fig.add_trace(go.Scatter(x=mp["date"], y=mp["y_pred"], name="Dự đoán",
                                  line=dict(color="#00d09c", width=1.5)))
        fig.add_hline(y=0, line=dict(color="#334155", width=1, dash="dash"))
        fig.update_layout(
            height=380, margin=dict(l=10, r=10, t=20, b=20),
            yaxis_title="Log return 5 ngày",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0e1117",
            legend=dict(orientation="h", yanchor="top", y=1.08, xanchor="right", x=1),
        )
        fig.update_xaxes(gridcolor="#1c2129")
        fig.update_yaxes(gridcolor="#1c2129")
        st.plotly_chart(fig, use_container_width=True)

        rmse = float(np.sqrt(np.mean((mp["y_true"] - mp["y_pred"]) ** 2)))
        corr = float(mp["y_true"].corr(mp["y_pred"]))
        dir_acc = float((np.sign(mp["y_true"]) == np.sign(mp["y_pred"])).mean())
        c1, c2, c3 = st.columns(3)
        c1.metric("RMSE", f"{rmse:.4f}")
        c2.metric("Correlation", f"{corr:+.3f}")
        c3.metric("Directional accuracy", f"{dir_acc:.1%}")

    st.markdown("---")
    st.markdown("### 🎯 Dự đoán mới nhất (xếp theo return kỳ vọng)")
    latest_date = preds[preds["model"] == model]["date"].max()
    latest = preds[(preds["model"] == model) & (preds["date"] == latest_date)].copy()
    latest["Kỳ vọng (%)"] = latest["y_pred"] * 100
    latest["Thực tế (%)"] = latest["y_true"] * 100
    latest = latest.sort_values("y_pred", ascending=False).head(15)

    st.caption(f"Model **{model.upper()}** · ngày dự đoán **{latest_date.date()}**")
    st.dataframe(
        latest[["symbol", "Kỳ vọng (%)", "Thực tế (%)"]].rename(columns={"symbol": "Mã"}),
        use_container_width=True, hide_index=True,
        column_config={
            "Kỳ vọng (%)": st.column_config.NumberColumn(format="%+.3f%%"),
            "Thực tế (%)": st.column_config.NumberColumn(format="%+.3f%%"),
        },
    )


# =====================================================================
# PAGE: BACKTEST
# =====================================================================

elif page == "💰 Backtest":
    st.markdown("## 💰 Backtest chiến lược long top-N")

    bt = load_backtest()
    if bt.empty:
        st.warning("Chưa có kết quả backtest. Chạy `python -m src.backtest`.")
        st.stop()

    metrics = [
        performance_metrics(bt[bt["model"] == m]["ret"], m)
        for m in sorted(bt["model"].unique())
    ]
    m_df = pd.DataFrame(metrics)

    bench_row = m_df[m_df["strategy"].str.contains("benchmark")]
    ml_rows = m_df[~m_df["strategy"].str.contains("benchmark")]
    best_row = ml_rows.sort_values("sharpe", ascending=False).iloc[0] if len(ml_rows) else None

    if best_row is not None and len(bench_row):
        b = bench_row.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model tốt nhất", best_row["strategy"].upper(), f"Sharpe {best_row['sharpe']:.2f}")
        c2.metric(f"CAGR ({best_row['strategy']})", f"{best_row['cagr'] * 100:+.2f}%")
        c3.metric("CAGR (VN30 EW)", f"{b['cagr'] * 100:+.2f}%")
        c4.metric("Chênh lệch", f"{(best_row['cagr'] - b['cagr']) * 100:+.2f}%",
                   delta_color="inverse" if best_row['cagr'] < b['cagr'] else "normal")

    st.markdown("")
    st.markdown("### 📈 Đường tích lũy vốn")
    fig = go.Figure()
    palette = {"benchmark_ew_vn30": "#94a3b8", "lgbm": "#00d09c", "lstm": "#a78bfa", "arima": "#f97316"}
    for m in sorted(bt["model"].unique()):
        g = bt[bt["model"] == m].sort_values("date").copy()
        g["cum"] = (1 + g["ret"].fillna(0)).cumprod()
        display_name = "VN30 EW (benchmark)" if m == "benchmark_ew_vn30" else m.upper()
        fig.add_trace(go.Scatter(
            x=g["date"], y=g["cum"], name=display_name, mode="lines",
            line=dict(color=palette.get(m, "#e6edf3"), width=1.8),
        ))
    fig.add_hline(y=1.0, line=dict(color="#334155", width=1, dash="dash"))
    fig.update_layout(
        height=450, margin=dict(l=10, r=10, t=20, b=20),
        yaxis_title="Tài sản (=1 tại điểm bắt đầu)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0e1117",
        legend=dict(orientation="h", yanchor="top", y=1.08, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#1c2129")
    fig.update_yaxes(gridcolor="#1c2129")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 📋 Bảng hiệu suất")
    m_df_display = m_df.copy()
    m_df_display["CAGR"] = m_df_display["cagr"] * 100
    m_df_display["Vol năm"] = m_df_display["ann_vol"] * 100
    m_df_display["Max DD"] = m_df_display["max_drawdown"] * 100
    m_df_display = m_df_display[["strategy", "n_days", "CAGR", "Vol năm", "sharpe", "Max DD", "final_value"]]
    m_df_display.rename(columns={
        "strategy": "Chiến lược", "n_days": "Số ngày",
        "sharpe": "Sharpe", "final_value": "Nhân vốn",
    }, inplace=True)

    st.dataframe(
        m_df_display, use_container_width=True, hide_index=True,
        column_config={
            "CAGR": st.column_config.NumberColumn(format="%+.2f%%"),
            "Vol năm": st.column_config.NumberColumn(format="%.2f%%"),
            "Sharpe": st.column_config.NumberColumn(format="%.2f"),
            "Max DD": st.column_config.NumberColumn(format="%.2f%%"),
            "Nhân vốn": st.column_config.NumberColumn(format="%.2fx"),
        },
    )

    st.caption(
        "**Chiến lược**: mỗi 5 phiên rebalance, mua top-N mã có dự đoán return cao nhất, "
        "equal-weight, hold 5 ngày. Chi phí 0.30% round-trip (commission + slippage VN30). "
        "**Benchmark**: equal-weight VN30 buy-and-hold."
    )


# =====================================================================
# PAGE: ABOUT
# =====================================================================

elif page == "ℹ️ Về dự án":
    st.markdown("## ℹ️ Về dự án")

    st.markdown("""
    **Vietnamese Stock Price Prediction (VN30)** — MVP end-to-end cho bài toán
    dự đoán return 5 ngày tới của 30 cổ phiếu VN30.

    ### Pipeline
    1. **Crawl** — `vnstock 3.x` → SQLite (30 mã, ~65k rows daily OHLCV)
    2. **Preprocess** — clean giá, 27 technical indicators, target = 5d forward log return
    3. **Storage** — SQLite (`data/vnstock.db`)
    4. **Model** — 3 model chạy song song:
        - `ARIMA(1,0,1)` — baseline econometric
        - `LightGBM` — panel gradient boosting (main ML)
        - `LSTM` 60-day lookback — deep learning
    5. **Evaluate** — walk-forward 9 folds (3y train / 6m test)
    6. **Backtest** — long top-5, rebalance 5 ngày, cost 0.3% round-trip
    7. **Deploy** — dashboard này

    ### Kết quả chính
    - Cả 3 model đều **thua** benchmark VN30 EW buy-and-hold.
    - Directional accuracy dao động **49–51%** (~coin flip).
    - Signal quá yếu để bù đắp turnover cost.
    - Kết quả trung thực và phản ánh đúng độ khó của bài toán — proposal gốc
      cần thêm sentiment + ensemble + GARCH-LSTM để đạt Sharpe > 1.2.

    ### Ngoài scope
    LLM sentiment (PhoBERT/Vistral), RAG BCTC, macro data, GARCH-LSTM hybrid,
    TFT/PatchTST, stacking ensemble, White's Reality Check.

    ### Source code
    [github.com/tungtran0911/Stock_prediction](https://github.com/tungtran0911/Stock_prediction)
    """)

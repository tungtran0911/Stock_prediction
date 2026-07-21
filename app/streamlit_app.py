"""VN30 Quant Terminal — Streamlit dashboard.

TCInvest-inspired trading terminal look for the VN30 prediction pipeline.

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import db
from src.backtest import RESULTS_FILE, performance_metrics
from src.evaluate import PREDICTIONS_FILE

# =====================================================================
# Page config, palette, CSS
# =====================================================================

st.set_page_config(
    page_title="VN30 Quant Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "bg":       "#0a0d12",
    "panel":    "#111621",
    "panel2":   "#171d29",
    "border":   "#1f2735",
    "text":     "#e6edf3",
    "muted":    "#8b98a5",
    "primary":  "#e11d48",   # TCInvest red accent
    "up":       "#22c55e",
    "down":     "#ef4444",
    "flat":     "#94a3b8",
    "gold":     "#facc15",
    "cyan":     "#22d3ee",
    "violet":   "#a78bfa",
}

CUSTOM_CSS = f"""
<style>
/* App shell */
.block-container {{
    padding-top: 0.9rem;
    padding-bottom: 2rem;
    max-width: 1560px;
}}
body {{ background: {PALETTE['bg']}; }}

/* Top status strip */
.status-bar {{
    background: linear-gradient(90deg, #17111a 0%, #1a0f14 100%);
    border: 1px solid {PALETTE['border']};
    border-radius: 10px;
    padding: 10px 16px;
    margin-bottom: 12px;
    display: flex; gap: 24px; align-items: center;
    font-size: 0.86rem;
}}
.status-bar .brand {{
    color: {PALETTE['primary']}; font-weight: 700; letter-spacing: .04em;
    font-size: 0.95rem;
}}
.status-bar .idx {{ color: {PALETTE['muted']}; }}
.status-bar .idx b {{ color: {PALETTE['text']}; font-weight: 600; }}
.status-bar .up  {{ color: {PALETTE['up']}; }}
.status-bar .dn  {{ color: {PALETTE['down']}; }}
.status-bar .clock {{ margin-left: auto; color: {PALETTE['muted']}; }}

/* KPI metric card */
[data-testid="stMetric"] {{
    background: {PALETTE['panel']};
    border: 1px solid {PALETTE['border']};
    border-radius: 10px;
    padding: 12px 16px;
}}
[data-testid="stMetricLabel"] p {{
    font-size: 0.72rem !important; color: {PALETTE['muted']} !important;
    text-transform: uppercase; letter-spacing: .06em;
}}
[data-testid="stMetricValue"] {{ font-size: 1.45rem !important; font-weight: 700 !important; }}
[data-testid="stMetricDelta"] {{ font-size: 0.82rem !important; font-weight: 500 !important; }}

/* Sidebar */
[data-testid="stSidebar"] {{
    background: {PALETTE['bg']};
    border-right: 1px solid {PALETTE['border']};
    padding-top: .5rem;
}}
[data-testid="stSidebar"] .brand {{
    background: {PALETTE['primary']};
    color: white;
    padding: 14px 12px;
    border-radius: 8px;
    text-align: center;
    font-weight: 700;
    letter-spacing: .08em;
    margin-bottom: 12px;
}}
[data-testid="stSidebar"] label {{ color: {PALETTE['muted']}; }}
[data-testid="stSidebar"] [data-testid="stRadio"] > div {{ gap: 2px; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    padding: 8px 12px; border-radius: 6px; margin: 1px 0;
    transition: background 0.15s;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
    background: {PALETTE['panel']};
}}

/* Section headings */
.section-title {{
    font-size: 0.82rem; text-transform: uppercase; letter-spacing: .08em;
    color: {PALETTE['muted']}; padding-bottom: 6px; margin: 8px 0;
    border-bottom: 1px solid {PALETTE['border']};
    display: flex; align-items: center; gap: 8px;
}}
.section-title .accent {{
    display: inline-block; width: 3px; height: 14px; background: {PALETTE['primary']};
    border-radius: 2px;
}}

/* Product / promo card */
.promo-card {{
    background: linear-gradient(135deg, #1a0f14 0%, #111621 100%);
    border: 1px solid {PALETTE['border']};
    border-radius: 10px;
    padding: 16px;
    height: 100%;
    transition: transform .15s, border-color .15s;
}}
.promo-card:hover {{
    border-color: {PALETTE['primary']};
    transform: translateY(-2px);
}}
.promo-card .title {{ color: {PALETTE['primary']}; font-weight: 700; font-size: 1.05rem; }}
.promo-card .desc {{ color: {PALETTE['muted']}; font-size: 0.85rem; margin-top: 8px; }}
.promo-card .cta {{ color: {PALETTE['gold']}; font-size: 0.85rem; margin-top: 12px; }}

/* Panels */
.panel {{
    background: {PALETTE['panel']};
    border: 1px solid {PALETTE['border']};
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 12px;
}}

/* Watchlist table (custom HTML) */
.wl-table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; font-variant-numeric: tabular-nums; }}
.wl-table th {{
    background: {PALETTE['panel2']}; color: {PALETTE['muted']};
    text-align: left; padding: 8px 10px; font-weight: 500; font-size: 0.75rem;
    text-transform: uppercase; letter-spacing: .04em;
    border-bottom: 1px solid {PALETTE['border']};
}}
.wl-table td {{ padding: 7px 10px; border-bottom: 1px solid {PALETTE['border']}; }}
.wl-table td.num {{ text-align: right; }}
.wl-table td.sym {{ font-weight: 600; color: {PALETTE['text']}; }}
.wl-table tr:hover td {{ background: {PALETTE['panel2']}; }}

/* Order-book / prediction ladder */
.ladder {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; font-variant-numeric: tabular-nums; }}
.ladder td {{ padding: 5px 10px; border-bottom: 1px solid #1a1f2b; }}
.ladder .buy-row td {{ background: linear-gradient(90deg, rgba(34,197,94,0.10), transparent); }}
.ladder .sell-row td {{ background: linear-gradient(90deg, rgba(239,68,68,0.10), transparent); }}
.ladder .sym {{ font-weight: 600; }}

/* Delta pills */
.pill-up   {{ color: {PALETTE['up']};   font-weight: 500; }}
.pill-down {{ color: {PALETTE['down']}; font-weight: 500; }}
.pill-flat {{ color: {PALETTE['flat']}; font-weight: 500; }}

/* Signal card */
.sig-card {{
    background: {PALETTE['panel']};
    border: 1px solid {PALETTE['border']};
    border-left: 3px solid {PALETTE['primary']};
    border-radius: 6px;
    padding: 10px 12px; margin-bottom: 8px;
    font-size: 0.85rem;
}}
.sig-card.buy  {{ border-left-color: {PALETTE['up']}; }}
.sig-card.sell {{ border-left-color: {PALETTE['down']}; }}
.sig-card .head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
.sig-card .head b {{ font-size: 1.02rem; letter-spacing: .04em; }}
.sig-card .body {{ color: {PALETTE['muted']}; font-size: 0.78rem; }}
.sig-card .tag {{
    background: rgba(225,29,72,0.15); color: {PALETTE['primary']};
    padding: 2px 8px; border-radius: 4px; font-size: 0.72rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: .04em;
}}
.sig-card.buy .tag  {{ background: rgba(34,197,94,0.15); color: {PALETTE['up']}; }}
.sig-card.sell .tag {{ background: rgba(239,68,68,0.15); color: {PALETTE['down']}; }}

/* Hide streamlit chrome */
footer, [data-testid="stDeployButton"] {{ visibility: hidden; }}

h2, h3 {{ margin-top: 0; }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =====================================================================
# Cached loaders
# =====================================================================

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


@st.cache_data(ttl=300, show_spinner=False)
def market_snapshot() -> dict:
    clean = load_clean()
    if clean.empty:
        return {}
    last_by_sym = clean.sort_values(["symbol", "date"]).groupby("symbol").tail(1).set_index("symbol")
    prev_by_sym = (
        clean.sort_values(["symbol", "date"]).groupby("symbol").tail(2)
        .groupby("symbol").head(1).set_index("symbol")
    )
    dret = (last_by_sym["close"] - prev_by_sym["close"]) / prev_by_sym["close"]
    dret = dret.dropna()

    # VN30 aggregate: equal-weight geometric index rebased to 1000 at start
    close_wide = clean.pivot(index="date", columns="symbol", values="close").ffill()
    log_rets = np.log(close_wide / close_wide.shift(1))
    idx_ret = log_rets.mean(axis=1)
    vn30_idx = 1000 * np.exp(idx_ret.fillna(0).cumsum())

    return {
        "as_of":        last_by_sym["date"].max(),
        "n_symbols":    int(last_by_sym.index.nunique()),
        "up":           int((dret > 0).sum()),
        "down":         int((dret < 0).sum()),
        "flat":         int((dret == 0).sum()),
        "mean_dret":    float(dret.mean()),
        "vn30_idx":     vn30_idx,
        "vn30_last":    float(vn30_idx.iloc[-1]),
        "vn30_dchg":    float(vn30_idx.iloc[-1] / vn30_idx.iloc[-2] - 1) if len(vn30_idx) > 1 else 0.0,
        "vn30_prev":    float(vn30_idx.iloc[-2]) if len(vn30_idx) > 1 else float(vn30_idx.iloc[-1]),
        "last_by_sym":  last_by_sym,
        "dret":         dret,
        "top_g":        dret.sort_values(ascending=False).head(3),
        "top_l":        dret.sort_values(ascending=True).head(3),
    }


# =====================================================================
# Small render helpers
# =====================================================================

def render_status_bar(snap: dict):
    if not snap:
        st.markdown('<div class="status-bar"><span class="brand">VN30 QUANT</span>'
                    '<span class="idx">Chưa có dữ liệu</span></div>',
                    unsafe_allow_html=True)
        return
    d = snap["vn30_dchg"] * 100
    dir_cls = "up" if d > 0 else ("dn" if d < 0 else "")
    arrow = "▲" if d > 0 else ("▼" if d < 0 else "•")
    html = f"""
    <div class="status-bar">
      <span class="brand">📈 VN30 QUANT</span>
      <span class="idx">VN30-EW: <b>{snap['vn30_last']:,.2f}</b>
        <span class="{dir_cls}">{arrow} {abs(snap['vn30_prev'] - snap['vn30_last']):.2f}
          ({d:+.2f}%)</span>
      </span>
      <span class="idx"><span class="up">▲ {snap['up']}</span>
        &nbsp;<span class="pill-flat">◆ {snap['flat']}</span>
        &nbsp;<span class="dn">▼ {snap['down']}</span></span>
      <span class="idx">Cập nhật: <b>{snap['as_of'].strftime('%d/%m/%Y')}</b></span>
      <span class="clock">🕐 {datetime.now().strftime('%H:%M:%S')}</span>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def sparkline_svg(values: list[float], color: str, width: int = 80, height: int = 22) -> str:
    if not values or len(values) < 2:
        return ""
    vals = [v for v in values if pd.notna(v)]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    step = width / max(len(vals) - 1, 1)
    pts = " ".join(
        f"{i * step:.1f},{height - 2 - ((v - lo) / rng) * (height - 4):.1f}"
        for i, v in enumerate(vals)
    )
    return (f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'style="vertical-align:middle;"><polyline fill="none" '
            f'stroke="{color}" stroke-width="1.4" points="{pts}"/></svg>')


def delta_html(val: float) -> str:
    if pd.isna(val):
        return '<span class="pill-flat">—</span>'
    if val > 0:
        return f'<span class="pill-up">▲ {val * 100:+.2f}%</span>'
    if val < 0:
        return f'<span class="pill-down">▼ {val * 100:+.2f}%</span>'
    return '<span class="pill-flat">• 0.00%</span>'


def watchlist_table_html(clean: pd.DataFrame, symbols: list[str], lookback: int = 30) -> str:
    """Render a table with columns: Mã | Giá | +/- | Sparkline | KL."""
    rows = []
    for sym in symbols:
        g = clean[clean["symbol"] == sym].sort_values("date").tail(lookback + 1)
        if len(g) < 2:
            continue
        last, prev = g.iloc[-1], g.iloc[-2]
        d = (last["close"] - prev["close"]) / prev["close"] if prev["close"] else 0
        d30 = (last["close"] - g.iloc[0]["close"]) / g.iloc[0]["close"] if g.iloc[0]["close"] else 0
        color = PALETTE["up"] if d30 > 0 else PALETTE["down"]
        sp = sparkline_svg(g["close"].tolist(), color, width=90, height=24)
        rows.append(
            f"<tr>"
            f"<td class='sym'>{sym}</td>"
            f"<td class='num'>{last['close']:,.2f}</td>"
            f"<td class='num'>{delta_html(d)}</td>"
            f"<td class='num'>{sp}</td>"
            f"<td class='num'>{last['volume']:,.0f}</td>"
            f"</tr>"
        )
    return (
        "<table class='wl-table'>"
        "<tr><th>MÃ</th><th style='text-align:right'>GIÁ</th>"
        "<th style='text-align:right'>+/− NGÀY</th>"
        "<th style='text-align:right'>30D</th>"
        "<th style='text-align:right'>KHỐI LƯỢNG</th></tr>"
        + "".join(rows) + "</table>"
    )


def section_header(title: str, icon: str = ""):
    st.markdown(
        f'<div class="section-title"><span class="accent"></span>'
        f'{icon} {title}</div>',
        unsafe_allow_html=True,
    )


# =====================================================================
# Sidebar navigation
# =====================================================================

with st.sidebar:
    st.markdown('<div class="brand">VN30<br>QUANT</div>', unsafe_allow_html=True)

    page = st.radio(
        "nav",
        [
            "🏠  Trang chủ",
            "💹  Terminal",
            "📊  Cổ phiếu",
            "🔮  Dự đoán AI",
            "🎯  Tín hiệu",
            "💼  Portfolio ảo",
            "💰  Backtest",
            "ℹ️  Về dự án",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.caption("**DỮ LIỆU**")
    clean_df = load_clean()
    if clean_df.empty:
        st.error("Chưa có DB\n\n`python -m src.crawl`")
    else:
        st.caption(f"• {clean_df['symbol'].nunique()} mã VN30")
        st.caption(f"• {len(clean_df):,} rows")
        st.caption(f"• Đến {clean_df['date'].max().date()}")

    st.markdown("---")
    st.caption("**MODEL**")
    st.caption("• ARIMA(1,0,1)")
    st.caption("• LightGBM panel")
    st.caption("• LSTM 60d lookback")


# =====================================================================
# Top status bar (shows on all pages)
# =====================================================================

snap = market_snapshot()
render_status_bar(snap)


# =====================================================================
# PAGE 1: HOME (Trang chủ)
# =====================================================================

if page.startswith("🏠"):
    clean = load_clean()
    if clean.empty:
        st.error("Chưa có dữ liệu. Chạy `python -m src.crawl` trước.")
        st.stop()

    # ---- Product cards row ----
    section_header("KHÁM PHÁ DỊCH VỤ", "🚀")
    p1, p2, p3, p4 = st.columns(4)
    cards = [
        ("iQuant", "AI-driven prediction cho VN30 với 3 model song song.", "Xem model →"),
        ("Cổ phiếu", f"Theo dõi {snap.get('n_symbols', 30)} mã VN30 real-time.", "Danh mục →"),
        ("Backtest", "Walk-forward 9 fold, cost 0.3% round-trip.", "Xem hiệu suất →"),
        ("Portfolio ảo", "Mô phỏng long top-5 theo dự đoán ML.", "Bắt đầu →"),
    ]
    for col, (t, d, c) in zip([p1, p2, p3, p4], cards):
        with col:
            st.markdown(
                f'<div class="promo-card">'
                f'<div class="title">{t}</div>'
                f'<div class="desc">{d}</div>'
                f'<div class="cta">{c}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ---- Row 2: VN30 index chart + market breakdown ----
    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([2, 1])

    with left:
        section_header("CHỈ SỐ VN30-EW", "📈")
        idx = snap["vn30_idx"].reset_index()
        idx.columns = ["date", "value"]
        idx = idx.tail(252)  # last year

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=idx["date"], y=idx["value"], name="VN30-EW",
            line=dict(color=PALETTE["primary"], width=1.8),
            fill="tozeroy",
            fillcolor="rgba(225,29,72,0.08)",
        ))
        fig.update_layout(
            height=280, margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor=PALETTE["border"], side="right"),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        section_header("PHÂN BỔ DANH MỤC ẢO", "🥧")
        # Fake portfolio pie based on latest predictions top-5
        preds = load_predictions()
        if not preds.empty:
            best = preds[preds["model"] == "lgbm"].copy()
            latest_d = best["date"].max()
            top5 = (best[best["date"] == latest_d]
                     .sort_values("y_pred", ascending=False).head(5))
            pie = go.Figure(go.Pie(
                labels=top5["symbol"], values=[1] * len(top5), hole=0.6,
                marker=dict(
                    colors=[PALETTE["primary"], PALETTE["cyan"], PALETTE["gold"],
                            PALETTE["violet"], PALETTE["up"]],
                    line=dict(color=PALETTE["bg"], width=2),
                ),
                textinfo="label+percent", textfont=dict(size=11),
            ))
            pie.update_layout(
                height=280, margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                annotations=[dict(
                    text=f"<b style='color:{PALETTE['primary']}'>TOP-5</b><br>"
                         f"<span style='color:{PALETTE['muted']};font-size:11px'>"
                         f"Long picks LGBM</span>",
                    x=0.5, y=0.5, showarrow=False,
                )],
            )
            st.plotly_chart(pie, use_container_width=True)
        else:
            st.info("Chưa có predictions.")

    # ---- Row 3: watchlist (default watchlist) + market movers ----
    left2, right2 = st.columns([2, 1])

    with left2:
        section_header("WATCHLIST MẶC ĐỊNH", "⭐")
        default_wl = ["VNM", "FPT", "HPG", "VCB", "MWG", "VIC", "VHM", "MSN"]
        default_wl = [s for s in default_wl if s in clean["symbol"].unique()]
        html = watchlist_table_html(clean, default_wl)
        st.markdown(html, unsafe_allow_html=True)

    with right2:
        section_header("TOP TĂNG / GIẢM", "🎯")
        for label, series, cls in [("TĂNG MẠNH", snap["top_g"], "buy"),
                                     ("GIẢM MẠNH", snap["top_l"], "sell")]:
            st.markdown(f"<div style='font-size:.75rem;color:{PALETTE['muted']};"
                        f"margin:8px 0 4px;letter-spacing:.06em'>{label}</div>",
                        unsafe_allow_html=True)
            for sym, v in series.items():
                st.markdown(
                    f'<div class="sig-card {cls}">'
                    f'<div class="head"><b>{sym}</b>{delta_html(v)}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


# =====================================================================
# PAGE 2: TERMINAL (chart + watchlist + prediction ladder)
# =====================================================================

elif page.startswith("💹"):
    clean = load_clean()
    if clean.empty:
        st.error("Chưa có dữ liệu.")
        st.stop()

    symbols = sorted(clean["symbol"].unique())
    default_sym = "VNM" if "VNM" in symbols else symbols[0]

    # 3-column: watchlist | chart | order-book style
    col_wl, col_chart, col_book = st.columns([1.3, 3.2, 1.3])

    with col_wl:
        section_header("DANH MỤC QUAN TÂM", "📋")
        sym = st.selectbox("Chọn mã", symbols,
                            index=symbols.index(default_sym),
                            label_visibility="collapsed")
        # Compact watchlist
        wl_syms = symbols[:15]
        wl_html_rows = []
        for s in wl_syms:
            g = clean[clean["symbol"] == s].sort_values("date").tail(2)
            if len(g) < 2:
                continue
            last, prev = g.iloc[-1], g.iloc[-2]
            d = (last["close"] - prev["close"]) / prev["close"]
            c = PALETTE["up"] if d > 0 else PALETTE["down"]
            wl_html_rows.append(
                f'<div style="display:flex;justify-content:space-between;'
                f'padding:6px 8px;border-bottom:1px solid {PALETTE["border"]};'
                f'font-size:.85rem;">'
                f'<span style="font-weight:600">{s}</span>'
                f'<span>{last["close"]:,.2f}</span>'
                f'<span style="color:{c};min-width:60px;text-align:right">'
                f'{d * 100:+.2f}%</span></div>'
            )
        st.markdown(
            f'<div class="panel" style="padding:6px 0;max-height:520px;overflow-y:auto">'
            + "".join(wl_html_rows) + '</div>',
            unsafe_allow_html=True,
        )

    with col_chart:
        section_header(f"{sym} — VINHOMES-STYLE CHART", "📊")
        g = clean[clean["symbol"] == sym].sort_values("date").tail(180).copy()

        if not g.empty:
            last, prev = g.iloc[-1], g.iloc[-2] if len(g) >= 2 else g.iloc[-1]
            d = (last["close"] - prev["close"]) / prev["close"] if prev["close"] else 0
            hi_10 = float(g["high"].max()); lo_10 = float(g["low"].min())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Giá", f"{last['close']:,.2f}", f"{d * 100:+.2f}%")
            k2.metric("Cao/Thấp", f"{last['high']:,.2f} / {last['low']:,.2f}")
            k3.metric("Range 180d", f"{lo_10:,.0f} → {hi_10:,.0f}")
            k4.metric("KL", f"{last['volume']:,.0f}")

            sma9 = g["close"].rolling(9).mean()
            sma50 = g["close"].rolling(50).mean()

            fig = make_subplots(
                rows=2, cols=1, shared_xaxes=True,
                row_heights=[0.75, 0.25], vertical_spacing=0.03,
            )
            fig.add_trace(go.Candlestick(
                x=g["date"], open=g["open"], high=g["high"], low=g["low"], close=g["close"],
                name=sym, increasing=dict(line=dict(color=PALETTE["up"]),
                                            fillcolor=PALETTE["up"]),
                decreasing=dict(line=dict(color=PALETTE["down"]),
                                fillcolor=PALETTE["down"]),
            ), row=1, col=1)
            fig.add_trace(go.Scatter(x=g["date"], y=sma9, name="SMA9",
                                       line=dict(color=PALETTE["gold"], width=1.2)),
                           row=1, col=1)
            fig.add_trace(go.Scatter(x=g["date"], y=sma50, name="SMA50",
                                       line=dict(color=PALETTE["cyan"], width=1.2)),
                           row=1, col=1)
            colors = [PALETTE["up"] if c >= o else PALETTE["down"]
                       for c, o in zip(g["close"], g["open"])]
            fig.add_trace(go.Bar(x=g["date"], y=g["volume"], name="KL",
                                   marker=dict(color=colors, opacity=0.7)),
                           row=2, col=1)
            fig.update_layout(
                height=520, margin=dict(l=10, r=10, t=10, b=10),
                xaxis_rangeslider_visible=False,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PALETTE["bg"],
                showlegend=True,
                legend=dict(orientation="h", yanchor="top", y=1.06, xanchor="right", x=1),
            )
            fig.update_xaxes(gridcolor=PALETTE["border"])
            fig.update_yaxes(gridcolor=PALETTE["border"])
            st.plotly_chart(fig, use_container_width=True)

    with col_book:
        section_header("DỰ ĐOÁN 5D", "🔮")
        preds = load_predictions()
        if preds.empty:
            st.info("Chưa có model output.")
        else:
            # Show latest prediction for this symbol across models
            latest = (preds[preds["symbol"] == sym]
                       .sort_values("date")
                       .groupby("model").tail(1)
                       .sort_values("y_pred", ascending=False))
            if latest.empty:
                st.info(f"Không có dự đoán cho {sym}.")
            else:
                for _, r in latest.iterrows():
                    cls = "buy" if r["y_pred"] > 0 else "sell"
                    label = "BUY" if r["y_pred"] > 0 else "SELL"
                    st.markdown(
                        f'<div class="sig-card {cls}">'
                        f'<div class="head"><b>{r["model"].upper()}</b>'
                        f'<span class="tag">{label}</span></div>'
                        f'<div class="body">Kỳ vọng: {r["y_pred"] * 100:+.3f}% (5d)</div>'
                        f'<div class="body">Thực tế: {r["y_true"] * 100:+.3f}%</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        section_header("BID/ASK MÔ PHỎNG", "📖")
        # Simulate order book based on last close + spread
        if not g.empty:
            mid = float(last["close"])
            spread = max(mid * 0.001, 0.05)
            asks = [(mid + spread * i, np.random.randint(500, 15000))
                    for i in range(5, 0, -1)]
            bids = [(mid - spread * i, np.random.randint(500, 15000))
                    for i in range(1, 6)]
            rows_html = []
            for p, v in asks:
                rows_html.append(
                    f"<tr class='sell-row'><td class='sym' style='color:{PALETTE['down']}'>"
                    f"{p:,.2f}</td><td class='num' style='text-align:right'>{v:,}</td></tr>"
                )
            rows_html.append(
                f"<tr><td colspan='2' style='text-align:center;padding:8px;"
                f"background:{PALETTE['panel2']};font-weight:600'>"
                f"{mid:,.2f} ← LAST</td></tr>"
            )
            for p, v in bids:
                rows_html.append(
                    f"<tr class='buy-row'><td class='sym' style='color:{PALETTE['up']}'>"
                    f"{p:,.2f}</td><td class='num' style='text-align:right'>{v:,}</td></tr>"
                )
            st.markdown(
                f"<table class='ladder'><tr><th style='color:{PALETTE['muted']};"
                f"font-weight:500;padding:6px 10px'>GIÁ</th>"
                f"<th style='text-align:right;color:{PALETTE['muted']};font-weight:500;"
                f"padding:6px 10px'>KL</th></tr>"
                + "".join(rows_html) + "</table>",
                unsafe_allow_html=True,
            )


# =====================================================================
# PAGE 3: STOCK DETAIL
# =====================================================================

elif page.startswith("📊"):
    clean = load_clean()
    if clean.empty:
        st.error("Chưa có dữ liệu.")
        st.stop()

    symbols = sorted(clean["symbol"].unique())
    default_sym = "VNM" if "VNM" in symbols else symbols[0]

    top = st.columns([1, 1, 1, 3])
    with top[0]:
        sym = st.selectbox("Mã", symbols, index=symbols.index(default_sym))
    with top[1]:
        window = st.selectbox("Cửa sổ", ["3T", "6T", "1N", "3N", "5N", "Toàn bộ"], index=3)
    with top[2]:
        show_indicators = st.checkbox("Chỉ báo", value=True)

    g = clean[clean["symbol"] == sym].sort_values("date").copy()
    if window != "Toàn bộ":
        deltas = {"3T": 90, "6T": 180, "1N": 365, "3N": 3 * 365, "5N": 5 * 365}
        g = g[g["date"] >= g["date"].max() - pd.Timedelta(days=deltas[window])]

    if g.empty:
        st.warning(f"Không có dữ liệu cho {sym}.")
        st.stop()

    last_row = g.iloc[-1]
    prev_row = g.iloc[-2] if len(g) >= 2 else last_row
    d_change = (last_row["close"] - prev_row["close"]) / prev_row["close"] if prev_row["close"] else 0
    p_change_1y = (
        (last_row["close"] - g.iloc[max(0, len(g) - 252)]["close"])
        / g.iloc[max(0, len(g) - 252)]["close"] if len(g) > 5 else 0
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Đóng cửa", f"{last_row['close']:,.2f}", f"{d_change * 100:+.2f}%")
    k2.metric("Cao/Thấp", f"{last_row['high']:,.2f} / {last_row['low']:,.2f}")
    k3.metric("Khối lượng", f"{last_row['volume']:,.0f}")
    k4.metric("Return 1 năm", f"{p_change_1y * 100:+.2f}%")
    k5.metric("Số phiên", f"{len(g):,}")

    sma20 = g["close"].rolling(20).mean()
    sma50 = g["close"].rolling(50).mean()

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=g["date"], open=g["open"], high=g["high"], low=g["low"], close=g["close"],
        name=sym, increasing_line_color=PALETTE["up"], decreasing_line_color=PALETTE["down"],
    ))
    if show_indicators:
        fig.add_trace(go.Scatter(x=g["date"], y=sma20, name="SMA20",
                                  line=dict(color=PALETTE["gold"], width=1.2)))
        fig.add_trace(go.Scatter(x=g["date"], y=sma50, name="SMA50",
                                  line=dict(color=PALETTE["cyan"], width=1.2)))
        # Bollinger
        std20 = g["close"].rolling(20).std()
        upper = sma20 + 2 * std20
        lower = sma20 - 2 * std20
        fig.add_trace(go.Scatter(x=g["date"], y=upper, name="BB upper",
                                  line=dict(color=PALETTE["muted"], width=0.8, dash="dot")))
        fig.add_trace(go.Scatter(x=g["date"], y=lower, name="BB lower",
                                  line=dict(color=PALETTE["muted"], width=0.8, dash="dot"),
                                  fill="tonexty", fillcolor="rgba(148,163,184,0.05)"))

    fig.update_layout(
        height=500, margin=dict(l=10, r=10, t=10, b=10),
        xaxis_rangeslider_visible=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PALETTE["bg"],
        legend=dict(orientation="h", yanchor="top", y=1.06, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor=PALETTE["border"])
    fig.update_yaxes(gridcolor=PALETTE["border"])
    st.plotly_chart(fig, use_container_width=True)

    # Volume subplot
    colors = [PALETTE["up"] if c >= o else PALETTE["down"] for c, o in zip(g["close"], g["open"])]
    vfig = go.Figure(go.Bar(x=g["date"], y=g["volume"], marker_color=colors, opacity=0.7))
    vfig.update_layout(
        height=140, margin=dict(l=10, r=10, t=5, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PALETTE["bg"],
        yaxis_title="Khối lượng",
    )
    vfig.update_xaxes(gridcolor=PALETTE["border"])
    vfig.update_yaxes(gridcolor=PALETTE["border"])
    st.plotly_chart(vfig, use_container_width=True)


# =====================================================================
# PAGE 4: AI PREDICTIONS
# =====================================================================

elif page.startswith("🔮"):
    preds = load_predictions()
    if preds.empty:
        st.warning("Chưa có predictions. Chạy `python -m src.evaluate`.")
        st.stop()

    section_header("CHẤT LƯỢNG MODEL — OUT OF SAMPLE", "📊")
    summary = (
        preds.groupby("model")
        .apply(lambda gg: pd.Series({
            "n": len(gg),
            "rmse": float(np.sqrt(np.mean((gg["y_true"] - gg["y_pred"]) ** 2))),
            "dir_acc": float((np.sign(gg["y_true"]) == np.sign(gg["y_pred"])).mean()),
            "corr": float(gg["y_true"].corr(gg["y_pred"])),
        }), include_groups=False)
        .reset_index()
    )

    kpi_cols = st.columns(len(summary))
    for i, row in summary.iterrows():
        with kpi_cols[i]:
            st.metric(
                f"{row['model'].upper()}",
                f"RMSE {row['rmse']:.4f}",
                f"{row['dir_acc'] * 100:+.1f}% dir  ρ={row['corr']:+.3f}",
                delta_color="off",
            )

    st.markdown("<br>", unsafe_allow_html=True)
    sel1, sel2 = st.columns([1, 1])
    with sel1:
        model = st.selectbox("Model", sorted(preds["model"].unique()))
    with sel2:
        syms = sorted(preds["symbol"].unique())
        sym = st.selectbox("Mã", syms, index=syms.index("VNM") if "VNM" in syms else 0)

    mp = preds[(preds["model"] == model) & (preds["symbol"] == sym)].sort_values("date")
    if not mp.empty:
        section_header(f"{sym} — {model.upper()}: Dự đoán vs thực tế", "📈")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mp["date"], y=mp["y_true"], name="Thực tế",
                                  line=dict(color=PALETTE["muted"], width=1.5)))
        fig.add_trace(go.Scatter(x=mp["date"], y=mp["y_pred"], name="Dự đoán",
                                  line=dict(color=PALETTE["primary"], width=1.5)))
        fig.add_hline(y=0, line=dict(color=PALETTE["border"], width=1, dash="dash"))
        fig.update_layout(
            height=340, margin=dict(l=10, r=10, t=10, b=10),
            yaxis_title="Log return 5 ngày",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PALETTE["bg"],
            legend=dict(orientation="h", yanchor="top", y=1.08, xanchor="right", x=1),
        )
        fig.update_xaxes(gridcolor=PALETTE["border"])
        fig.update_yaxes(gridcolor=PALETTE["border"])
        st.plotly_chart(fig, use_container_width=True)


# =====================================================================
# PAGE 5: SIGNALS (order-book style top BUY/SELL)
# =====================================================================

elif page.startswith("🎯"):
    preds = load_predictions()
    if preds.empty:
        st.warning("Chưa có predictions.")
        st.stop()

    section_header("TÍN HIỆU GIAO DỊCH — LATEST FORECAST", "🎯")

    model = st.radio("Model", sorted(preds["model"].unique()), horizontal=True, key="sig_model")
    mp = preds[preds["model"] == model]
    latest_date = mp["date"].max()
    latest = mp[mp["date"] == latest_date].copy()

    st.caption(f"Model **{model.upper()}** · dự đoán cho **{latest_date.date()}** "
                f"· horizon 5 ngày")

    latest_sorted = latest.sort_values("y_pred", ascending=False)
    buys = latest_sorted.head(10)
    sells = latest_sorted.tail(10).sort_values("y_pred")

    col_b, col_s = st.columns(2)
    with col_b:
        section_header("TOP 10 BUY (long)", "🟢")
        for _, r in buys.iterrows():
            confidence = min(abs(r["y_pred"]) * 500, 100)
            st.markdown(
                f'<div class="sig-card buy">'
                f'<div class="head"><b>{r["symbol"]}</b>'
                f'<span class="tag">BUY · {r["y_pred"] * 100:+.2f}%</span></div>'
                f'<div class="body">Realized (nếu đã trade): '
                f'{r["y_true"] * 100:+.2f}% · confidence proxy: {confidence:.0f}%</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    with col_s:
        section_header("TOP 10 AVOID / SHORT", "🔴")
        for _, r in sells.iterrows():
            confidence = min(abs(r["y_pred"]) * 500, 100)
            st.markdown(
                f'<div class="sig-card sell">'
                f'<div class="head"><b>{r["symbol"]}</b>'
                f'<span class="tag">AVOID · {r["y_pred"] * 100:+.2f}%</span></div>'
                f'<div class="body">Realized: {r["y_true"] * 100:+.2f}% · '
                f'confidence proxy: {confidence:.0f}%</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# =====================================================================
# PAGE 6: VIRTUAL PORTFOLIO SIMULATOR
# =====================================================================

elif page.startswith("💼"):
    section_header("PORTFOLIO ẢO — MÔ PHỎNG LONG TOP-N", "💼")

    preds = load_predictions()
    clean = load_clean()
    if preds.empty or clean.empty:
        st.warning("Cần có predictions + prices.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        model = st.selectbox("Model", sorted(preds["model"].unique()))
    with c2:
        top_n = st.slider("Top-N mua", 1, 10, 5)
    with c3:
        cash = st.number_input("Vốn ban đầu (triệu VND)", value=100, step=10)
    with c4:
        cost = st.slider("Cost round-trip (%)", 0.0, 1.0, 0.3, step=0.1)

    # Compute simple strategy: rebalance every 5 days
    mp = preds[preds["model"] == model].sort_values(["date", "y_pred"], ascending=[True, False])
    dates = sorted(mp["date"].unique())
    if len(dates) < 10:
        st.info("Không đủ predictions để backtest.")
        st.stop()

    rebalance_dates = dates[::5]
    daily_ret_wide = (
        clean.pivot(index="date", columns="symbol", values="close")
        .ffill().pct_change(fill_method=None).fillna(0)
    )

    all_dates_idx = daily_ret_wide.index
    weights = pd.DataFrame(0.0, index=all_dates_idx, columns=daily_ret_wide.columns)
    for rb in rebalance_dates:
        picks = (mp[mp["date"] == rb].head(top_n)["symbol"].tolist())
        if not picks:
            continue
        try:
            start_i = all_dates_idx.get_indexer([rb], method="bfill")[0]
        except Exception:
            continue
        if start_i < 0:
            continue
        end_i = min(start_i + 5, len(all_dates_idx))
        w = 1.0 / len(picks)
        for sym in picks:
            if sym in weights.columns:
                weights.iloc[start_i + 1: end_i + 1, weights.columns.get_loc(sym)] = w

    port_ret = (weights.shift(1).fillna(0) * daily_ret_wide).sum(axis=1)
    turnover = (weights.diff().abs().sum(axis=1) / 2).fillna(0)
    net_ret = port_ret - turnover * (cost / 100)

    # trim to active window
    start = pd.Timestamp(min(rebalance_dates))
    active = net_ret[(net_ret.index >= start)]
    bench = daily_ret_wide.loc[active.index].mean(axis=1)

    port_val = cash * (1 + active).cumprod()
    bench_val = cash * (1 + bench).cumprod()

    # KPIs
    n = len(active)
    ann_ret_p = float((1 + active).prod() ** (252 / max(n, 1)) - 1)
    ann_ret_b = float((1 + bench).prod() ** (252 / max(n, 1)) - 1)
    sharpe_p = float(active.mean() / active.std() * np.sqrt(252)) if active.std() > 0 else 0
    sharpe_b = float(bench.mean() / bench.std() * np.sqrt(252)) if bench.std() > 0 else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Vốn cuối", f"{port_val.iloc[-1]:,.1f} tr",
               f"{(port_val.iloc[-1] / cash - 1) * 100:+.1f}%")
    k2.metric("Sharpe Portfolio", f"{sharpe_p:.2f}")
    k3.metric("CAGR Portfolio", f"{ann_ret_p * 100:+.2f}%")
    k4.metric("CAGR Benchmark", f"{ann_ret_b * 100:+.2f}%")
    k5.metric("Chênh lệch", f"{(ann_ret_p - ann_ret_b) * 100:+.2f}%",
               delta_color="normal" if ann_ret_p > ann_ret_b else "inverse")

    st.markdown("<br>", unsafe_allow_html=True)
    section_header("ĐƯỜNG TÍCH LŨY VỐN", "📈")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=port_val.index, y=port_val.values,
                              name=f"Portfolio ({model.upper()} top-{top_n})",
                              line=dict(color=PALETTE["primary"], width=2)))
    fig.add_trace(go.Scatter(x=bench_val.index, y=bench_val.values,
                              name="VN30 EW benchmark",
                              line=dict(color=PALETTE["muted"], width=1.5, dash="dot")))
    fig.add_hline(y=cash, line=dict(color=PALETTE["border"], width=1, dash="dash"))
    fig.update_layout(
        height=420, margin=dict(l=10, r=10, t=10, b=10),
        yaxis_title="Vốn (triệu VND)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PALETTE["bg"],
        legend=dict(orientation="h", yanchor="top", y=1.08, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor=PALETTE["border"])
    fig.update_yaxes(gridcolor=PALETTE["border"])
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"**Chiến lược**: mỗi 5 phiên rebalance vào top-{top_n} mã theo dự đoán {model.upper()}, "
        f"equal-weight, chi phí {cost}% round-trip. **Benchmark**: equal-weight VN30 buy-and-hold."
    )


# =====================================================================
# PAGE 7: BACKTEST (all 3 models)
# =====================================================================

elif page.startswith("💰"):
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
        c1.metric("Model tốt nhất", best_row["strategy"].upper(),
                   f"Sharpe {best_row['sharpe']:.2f}")
        c2.metric(f"CAGR ({best_row['strategy']})",
                   f"{best_row['cagr'] * 100:+.2f}%")
        c3.metric("CAGR (VN30 EW)", f"{b['cagr'] * 100:+.2f}%")
        c4.metric("Chênh lệch", f"{(best_row['cagr'] - b['cagr']) * 100:+.2f}%",
                   delta_color="inverse" if best_row['cagr'] < b['cagr'] else "normal")

    st.markdown("<br>", unsafe_allow_html=True)
    section_header("ĐƯỜNG TÍCH LŨY VỐN — MULTI-MODEL", "📈")
    fig = go.Figure()
    palette = {"benchmark_ew_vn30": PALETTE["muted"], "lgbm": PALETTE["primary"],
                "lstm": PALETTE["violet"], "arima": PALETTE["gold"]}
    for m in sorted(bt["model"].unique()):
        g = bt[bt["model"] == m].sort_values("date").copy()
        g["cum"] = (1 + g["ret"].fillna(0)).cumprod()
        display_name = "VN30 EW (benchmark)" if m == "benchmark_ew_vn30" else m.upper()
        fig.add_trace(go.Scatter(
            x=g["date"], y=g["cum"], name=display_name, mode="lines",
            line=dict(color=palette.get(m, PALETTE["text"]), width=1.8),
        ))
    fig.add_hline(y=1.0, line=dict(color=PALETTE["border"], width=1, dash="dash"))
    fig.update_layout(
        height=450, margin=dict(l=10, r=10, t=10, b=10),
        yaxis_title="Tài sản (=1 tại điểm bắt đầu)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PALETTE["bg"],
        legend=dict(orientation="h", yanchor="top", y=1.08, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor=PALETTE["border"])
    fig.update_yaxes(gridcolor=PALETTE["border"])
    st.plotly_chart(fig, use_container_width=True)

    section_header("BẢNG HIỆU SUẤT", "📋")
    m_df_display = m_df.copy()
    m_df_display["CAGR"] = m_df_display["cagr"] * 100
    m_df_display["Vol năm"] = m_df_display["ann_vol"] * 100
    m_df_display["Max DD"] = m_df_display["max_drawdown"] * 100
    m_df_display = m_df_display[["strategy", "n_days", "CAGR", "Vol năm",
                                    "sharpe", "Max DD", "final_value"]]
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


# =====================================================================
# PAGE 8: ABOUT
# =====================================================================

elif page.startswith("ℹ️"):
    st.markdown("## ℹ️ Về dự án")
    st.markdown(f"""
    **VN30 Quant Terminal** — MVP end-to-end dự đoán return 5 ngày tới cho 30
    cổ phiếu VN30, giao diện lấy cảm hứng từ terminal giao dịch chứng khoán VN.

    ### Pipeline
    1. **Crawl** — `vnstock 3.x` → SQLite (30 mã, ~65k rows daily OHLCV)
    2. **Preprocess** — clean giá, 27 technical indicators, target = 5d fwd log return
    3. **Storage** — SQLite `data/vnstock.db`
    4. **Model** — ARIMA / LightGBM / LSTM (60d lookback)
    5. **Evaluate** — walk-forward 9 folds (3y train / 6m test)
    6. **Backtest** — long top-5, rebalance 5 ngày, cost 0.3% round-trip
    7. **Deploy** — dashboard này

    ### Trang trong terminal
    - **🏠 Trang chủ** — market overview, VN30 index, watchlist, portfolio pie
    - **💹 Terminal** — chart + watchlist + prediction ladder + order book
    - **📊 Cổ phiếu** — chart chuyên sâu 1 mã + Bollinger Bands
    - **🔮 Dự đoán AI** — so sánh chất lượng 3 model
    - **🎯 Tín hiệu** — top 10 BUY / SELL từ predictions
    - **💼 Portfolio ảo** — simulator với vốn tùy chỉnh, cost tùy chỉnh
    - **💰 Backtest** — hiệu suất chính thức so với benchmark

    ### Source code
    [github.com/tungtran0911/Stock_prediction](https://github.com/tungtran0911/Stock_prediction)
    """)

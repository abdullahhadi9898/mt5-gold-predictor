import base64
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Gold AI Terminal", layout="wide", page_icon="📊")

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────
LIVE_PATH = Path("data/processed/live_predictions_log.csv")
TRAIN_PATH = Path("src/data/processed/gold_training_data.csv")

GOLD = "#f5c542"
GOLD_DEEP = "#c9971c"
GREEN = "#10b981"
RED = "#e0301e"
BLUE = "#3b82f6"
PURPLE = "#7c5cff"
INK = "#111111"
MUTED = "#8a8f98"
GRID = "rgba(0,0,0,0.06)"
MODEL_ACCURACY = 52.56


def html(markup: str) -> None:
    lines = [ln.strip() for ln in markup.strip().splitlines() if ln.strip()]
    st.markdown("\n".join(lines), unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=10)
def load_live_data() -> pd.DataFrame:
    try:
        df = pd.read_csv(LIVE_PATH, parse_dates=["timestamp"])
        # PATCH 1: Strip emojis so "UP 📈" becomes "UP"
        df["prediction"] = (
            df["prediction"].astype(str).str.upper()
            .str.replace("📈", "", regex=False)
            .str.replace("📉", "", regex=False)
            .str.strip()
        )
        return df.sort_values("timestamp").reset_index(drop=True)
    except (FileNotFoundError, pd.errors.EmptyDataError, KeyError, ValueError):
        return pd.DataFrame(columns=["timestamp", "price", "prediction"])


@st.cache_data
def load_training_data() -> pd.DataFrame:
    try:
        df = pd.read_csv(TRAIN_PATH, parse_dates=["time"])
        return df.sort_values("time").reset_index(drop=True)
    except (FileNotFoundError, pd.errors.EmptyDataError, KeyError, ValueError):
        return pd.DataFrame(columns=["time", "close", "SMA_20"])


live_df = load_live_data()
train_df = load_training_data()

# ──────────────────────────────────────────────────────────────
# Derived metrics
# ──────────────────────────────────────────────────────────────
total = len(live_df)
up_count = int((live_df["prediction"] == "UP").sum()) if total else 0
down_count = int((live_df["prediction"] == "DOWN").sum()) if total else 0
up_pct = (up_count / total * 100) if total else 0
down_pct = (down_count / total * 100) if total else 0

latest_signal = live_df["prediction"].iloc[-1] if total else "N/A"
latest_price = float(live_df["price"].iloc[-1]) if total else 0.0
prev_price = float(live_df["price"].iloc[-2]) if total > 1 else latest_price
first_price = float(live_df["price"].iloc[0]) if total else 0.0
tick_change = ((latest_price - prev_price) / prev_price * 100) if prev_price else 0.0
session_change = ((latest_price - first_price) / first_price * 100) if first_price else 0.0
last_update = live_df["timestamp"].iloc[-1].strftime("%H:%M") if total else "--:--"
bias = "Bullish" if up_pct >= 50 else "Bearish"

sig_cls = {"UP": "up", "DOWN": "down"}.get(latest_signal, "")
sig_icon = {"UP": "fa-arrow-trend-up", "DOWN": "fa-arrow-trend-down"}.get(latest_signal, "fa-minus")
sig_color = {"UP": GREEN, "DOWN": RED}.get(latest_signal, MUTED)

now = datetime.now()
greeting = "Good Morning" if now.hour < 12 else "Good Afternoon" if now.hour < 18 else "Good Evening"


# ──────────────────────────────────────────────────────────────
# Global CSS
# ──────────────────────────────────────────────────────────────
html("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css">
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Mono:wght@400;700&display=swap');
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.stApp {background: #eceef1; font-family: 'Inter', sans-serif; color: #111111;}
.block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1320px;}

.hero {position: relative; overflow: hidden; border-radius: 26px; min-height: 310px;
margin-bottom: 22px; color: #fff; box-shadow: 0 20px 50px rgba(17,17,17,0.12);}
.hero-bg {position: absolute; inset: -30px; background: repeating-linear-gradient(90deg, rgba(255,230,140,0) 0px, rgba(255,230,140,0.55) 5px, rgba(255,230,140,0) 13px), repeating-linear-gradient(90deg, rgba(40,30,4,0) 0px, rgba(40,30,4,0.65) 9px, rgba(40,30,4,0) 23px), repeating-linear-gradient(90deg, rgba(245,197,66,0) 0px, rgba(245,197,66,0.35) 17px, rgba(245,197,66,0) 41px), radial-gradient(ellipse at 62% 38%, #f8de86 0%, #d9a925 22%, #7a5a0c 50%, #241a03 80%, #120d02 100%); filter: blur(3px);}
.hero-overlay {position: absolute; inset: 0; background: linear-gradient(90deg, rgba(14,11,3,0.80) 0%, rgba(14,11,3,0.35) 45%, rgba(14,11,3,0.10) 100%), linear-gradient(0deg, rgba(14,11,3,0.55) 0%, rgba(14,11,3,0) 35%);}
.hero-content {position: relative; z-index: 2; display: flex; flex-direction: column; min-height: 310px; padding: 26px 30px 0 30px;}
.hero-top {display: flex; justify-content: space-between; align-items: flex-start;}
.hero-date {font-size: 0.85rem; color: rgba(255,255,255,0.75);}
.hero-actions {display: flex; gap: 10px;}
.icon-btn {width: 40px; height: 40px; border-radius: 50%; background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.2); backdrop-filter: blur(10px); display: flex; align-items: center; justify-content: center; color: #fff; font-size: 0.9rem;}
.avatar {width: 40px; height: 40px; border-radius: 50%; border: 2px solid #fff; background: linear-gradient(135deg, #f5c542, #c9971c); color: #111111; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 0.78rem;}
.hero-greet {font-size: 2.5rem; font-weight: 400; letter-spacing: -1px; line-height: 1.1; margin-top: 14px;}
.hero-title {font-size: 2.5rem; font-weight: 700; font-style: italic; letter-spacing: -1px; line-height: 1.15;}
.hero-title i {color: #f5c542; font-size: 2rem; margin-right: 6px;}
.hero-sub {color: rgba(255,255,255,0.75); font-size: 0.95rem; margin: 6px 0 14px 0;}
.pill-row {display: flex; flex-wrap: wrap; gap: 8px;}
.pill-dark {display: inline-flex; align-items: center; gap: 7px; background: rgba(0,0,0,0.6); border: 1px solid rgba(255,255,255,0.12); border-radius: 999px; padding: 6px 13px; font-size: 0.8rem;}
.pill-dark i {color: #f5c542;}
.pill-dark b {font-family: 'Space Mono', monospace;}
.hero-bottom {margin-top: auto; padding-top: 18px; display: flex; justify-content: space-between; align-items: flex-end;}
.tabs {display: flex; gap: 4px;}
.tab {padding: 11px 16px; font-size: 0.88rem; color: rgba(255,255,255,0.85); border-radius: 12px 12px 0 0;}
.tab.active {background: linear-gradient(180deg, rgba(255,255,255,0.30), rgba(255,255,255,0.08)); color: #fff; border-bottom: 2px solid #fff; font-weight: 500;}
.hero-controls {display: flex; gap: 8px; padding-bottom: 16px;}
.ctrl {display: inline-flex; align-items: center; gap: 8px; background: rgba(255,255,255,0.18); backdrop-filter: blur(10px); border-radius: 999px; padding: 9px 16px; font-size: 0.85rem;}
.ctrl.white {background: #fff; color: #111111; font-weight: 600;}

div[class*="st-key-card"] {background: #ffffff; border: 1px solid rgba(0,0,0,0.04); border-radius: 22px; padding: 22px 22px 18px 22px; box-shadow: 0 1px 2px rgba(0,0,0,0.04), 0 8px 24px rgba(17,17,17,0.05); transition: transform 0.25s ease, box-shadow 0.25s ease;}
div[class*="st-key-card"]:hover {transform: translateY(-2px); box-shadow: 0 14px 34px rgba(245,197,66,0.22), 0 1px 2px rgba(0,0,0,0.04);}

.card-head {display: flex; justify-content: space-between; align-items: center; font-size: 0.82rem; color: #8a8f98;}
.card-head .left {display: flex; align-items: center; gap: 9px;}
.card-head b {color: #111111; font-weight: 600;}
.ico {width: 28px; height: 28px; border-radius: 50%; background: #f3f4f6; color: #111111; display: flex; align-items: center; justify-content: center; font-size: 0.72rem;}
.value-row {display: flex; align-items: center; gap: 10px; margin: 22px 0 8px 0;}
.big {font-size: 2.4rem; font-weight: 600; letter-spacing: -1.5px; color: #111111; line-height: 1;}
.big.up {color: #10b981;} .big.down {color: #e0301e;}
.chip {background: #f3f4f6; color: #333; border-radius: 999px; padding: 3px 9px; font-size: 0.72rem; font-weight: 600;}
.chip.up {background: #ecfdf5; color: #059669;}
.chip.down {background: #fef2f2; color: #e0301e;}
.note {font-size: 0.8rem; color: #8a8f98;}
.note b {color: #111111;}

.bar {display: flex; height: 24px; border-radius: 6px; overflow: hidden; background: #eef0f3; margin-top: 24px;}
.fill-up {background: linear-gradient(90deg, #059669, #34d399);}
.fill-down {background: repeating-linear-gradient(45deg, #fecaca 0 4px, #fff1f1 4px 8px);}
.ticks {display: flex; justify-content: space-between; font-size: 0.65rem; color: #8a8f98; margin-top: 6px;}
.stats {display: flex; justify-content: space-between; margin-top: 24px;}
.stat .k {font-size: 0.75rem; color: #8a8f98;}
.stat .v {font-size: 1.05rem; font-weight: 600; color: #111111; margin-top: 2px;}

.split {display: flex; justify-content: space-between; align-items: flex-end; gap: 12px;}
.inner {background: #f5f6f8; border-radius: 16px; padding: 14px 16px; margin-top: 20px;}
.inner-grid {display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;}
.inner .k {font-size: 0.75rem; color: #8a8f98;}
.inner .v {font-size: 0.95rem; font-weight: 600; color: #111111; margin-top: 2px;}
.inner-foot {font-size: 0.75rem; color: #8a8f98; margin-top: 12px;}

.sec-title {font-size: 1.2rem; font-weight: 600; color: #111111; letter-spacing: -0.3px; display: flex; align-items: center; gap: 10px; margin: 0;}
.sec-title i {color: #c9971c;}
.sec-sub {font-size: 0.8rem; color: #8a8f98; margin-top: 2px;}

.tbl {width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.86rem; margin-top: 8px;}
.tbl th {background: #f5f6f8; color: #8a8f98; font-weight: 500; text-align: left; padding: 12px 14px;}
.tbl th:first-child {border-radius: 10px 0 0 10px;}
.tbl th:last-child {border-radius: 0 10px 10px 0;}
.tbl td {padding: 14px; border-bottom: 1px solid #f0f1f3; color: #111111;}
.tbl tr:last-child td {border-bottom: none;}
.mono {font-family: 'Space Mono', monospace;}
.sig {display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px; font-weight: 600; font-size: 0.75rem;}
.sig.up {background: #ecfdf5; color: #059669;}
.sig.down {background: #fef2f2; color: #e0301e;}
.pos {color: #059669;} .neg {color: #e0301e;}

.st-key-export button {background: #111111 !important; color: #fff !important; border: none !important; border-radius: 999px !important; padding: 0.35rem 1rem !important;}
.st-key-export button p {color: #fff !important; font-weight: 500;}
.empty {text-align: center; padding: 2.5rem 1rem; color: #8a8f98;}
.empty i {font-size: 1.5rem; color: #c9971c;}
</style>
""")


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────
def style_fig(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#374151", size=12),
        margin=dict(l=0, r=0, t=30, b=0),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(color="#fff", family="Inter")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)", font=dict(color="#374151", size=11)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False, tickfont=dict(color="#6b7280", size=11))
    fig.update_yaxes(gridcolor=GRID, griddash="dot", zeroline=False, showline=False, tickfont=dict(color="#6b7280", size=11))
    return fig


def empty_state(msg: str) -> None:
    html(f'<div class="empty"><i class="fa-solid fa-circle-info"></i><p style="margin-top:.6rem;">{msg}</p></div>')


PLOT_CFG = {"displayModeBar": False}

# ──────────────────────────────────────────────────────────────
# 1. HERO
# ──────────────────────────────────────────────────────────────
html(f"""
<div class="hero">
<div class="hero-bg"></div>
<div class="hero-overlay"></div>
<div class="hero-content">
<div class="hero-top">
<div class="hero-date">{now.strftime("%A, %B %d, %Y")}</div>
<div class="hero-actions">
<div class="icon-btn"><i class="fa-solid fa-gear"></i></div>
<div class="icon-btn"><i class="fa-solid fa-book-open"></i></div>
<div class="icon-btn"><i class="fa-regular fa-bell"></i></div>
<div class="avatar">AI</div>
</div>
</div>
<div class="hero-greet">{greeting},</div>
<div class="hero-title"><i class="fa-solid fa-bolt"></i>XAUUSD AI Terminal</div>
<div class="hero-sub">Real-time machine learning predictions powered by MetaTrader 5</div>
<div class="pill-row">
<span class="pill-dark"><i class="fa-solid fa-satellite-dish"></i> Live Signal <b style="color:{sig_color};">{latest_signal}</b></span>
<span class="pill-dark"><i class="fa-solid fa-database"></i> Predictions <b>{total:,}</b></span>
<span class="pill-dark"><i class="fa-solid fa-bullseye"></i> Accuracy <b>{MODEL_ACCURACY:.2f}%</b></span>
</div>
<div class="hero-bottom">
<div class="tabs">
<div class="tab active">Overview</div>
<div class="tab">Analytics</div>
<div class="tab">Signals</div>
<div class="tab">Backtest</div>
<div class="tab">Settings</div>
</div>
<div class="hero-controls">
<span class="ctrl">M15 Timeframe <i class="fa-solid fa-caret-down"></i></span>
<span class="ctrl">MetaTrader 5 <i class="fa-solid fa-caret-down"></i></span>
<span class="ctrl white">Search <i class="fa-solid fa-magnifying-glass"></i></span>
</div>
</div>
</div>
</div>
""")

# ──────────────────────────────────────────────────────────────
# 2. KPI CARDS
# ──────────────────────────────────────────────────────────────
k1, k2, k3 = st.columns(3, gap="medium")

# Card 1 — Total Predictions
with k1:
    with st.container(key="card_total"):
        html(f"""
        <div class="card-head">
        <div class="left"><span class="ico"><i class="fa-solid fa-chart-line"></i></span>Total Predictions</div>
        <div>UP <b>{up_pct:.1f}%</b></div>
        </div>
        <div class="value-row"><span class="big">{total:,}</span><span class="chip">{down_pct:.1f}% DOWN</span></div>
        <div class="note">Since session start · Bias <b>{bias}</b></div>
        <div class="bar">
        <div class="fill-up" style="width:{up_pct:.1f}%;"></div>
        <div class="fill-down" style="width:{down_pct:.1f}%;"></div>
        </div>
        <div class="ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
        <div class="stats">
        <div class="stat"><div class="k">UP Signals</div><div class="v">{up_count:,}</div></div>
        <div class="stat"><div class="k">DOWN Signals</div><div class="v">{down_count:,}</div></div>
        <div class="stat"><div class="k">Session Move</div>
        <div class="v {'pos' if session_change >= 0 else 'neg'}">{session_change:+.2f}%</div></div>
        </div>
        """)

# Card 2 — Latest Signal + sparkline
with k2:
    with st.container(key="card_signal"):
        chip_cls = "up" if tick_change >= 0 else "down"
        arrow = "fa-arrow-up" if tick_change >= 0 else "fa-arrow-down"
        html(f"""
        <div class="card-head">
        <div class="left"><span class="ico"><i class="fa-solid {sig_icon}"></i></span>Latest Signal</div>
        <div>Price <b>${latest_price:,.2f}</b></div>
        </div>
        <div class="value-row"><span class="big {sig_cls}">{latest_signal}</span>
        <span class="chip {chip_cls}"><i class="fa-solid {arrow}"></i> {abs(tick_change):.2f}%</span></div>
        <div class="note">Next 15-minute candle</div>
        """)
        if total > 1:
            spark = live_df.tail(40).copy()
            spark["ma"] = spark["price"].rolling(5, min_periods=1).mean()
            fig_s = go.Figure()
            fig_s.add_trace(go.Scatter(x=spark["timestamp"], y=spark["ma"], mode="lines",
                                       line=dict(color="#d1d5db", width=2), name="MA 5", hoverinfo="skip"))
            fig_s.add_trace(go.Scatter(x=spark["timestamp"], y=spark["price"], mode="lines",
                                       line=dict(color=PURPLE, width=2.5), name="Price"))
            last = spark.iloc[-1]
            fig_s.add_trace(go.Scatter(x=[last["timestamp"]], y=[last["price"]], mode="markers",
                                       marker=dict(size=9, color=PURPLE, line=dict(width=2, color="#fff")),
                                       hoverinfo="skip", showlegend=False))
            fig_s.add_annotation(x=last["timestamp"], y=last["price"], text=f"<b>${last['price']:,.2f}</b>",
                                 showarrow=False, yshift=22, xanchor="right", bgcolor="#fff",
                                 bordercolor="#e5e7eb", borderpad=5, font=dict(color=INK, size=12))
            fig_s = style_fig(fig_s, 185)
            fig_s.update_layout(showlegend=False, margin=dict(l=0, r=0, t=20, b=0))
            fig_s.update_xaxes(showticklabels=False)
            fig_s.update_yaxes(tickfont=dict(size=10), nticks=3)
            st.plotly_chart(fig_s, use_container_width=True, config=PLOT_CFG)
        else:
            empty_state("Waiting for more data…")

# Card 3 — Model Confidence (PATCH 2: Removed broken mini-bars)
with k3:
    with st.container(key="card_conf"):
        html(f"""
        <div class="card-head">
        <div class="left"><span class="ico"><i class="fa-solid fa-brain"></i></span>Model Confidence</div>
        <div>Test <b>{MODEL_ACCURACY:.2f}%</b></div>
        </div>
        <div class="value-row" style="margin-top:22px;"><span class="big">{MODEL_ACCURACY:.1f}%</span>
        <span class="chip up">+{MODEL_ACCURACY - 50:.2f}%</span></div>
        <div class="note">vs random baseline of <b>50%</b></div>
        <div class="inner">
        <div class="inner-grid">
        <div><div class="k">Last Update</div><div class="v">{last_update}</div></div>
        <div><div class="k">Bias</div><div class="v">{bias}</div></div>
        <div><div class="k">Price</div><div class="v">${latest_price:,.0f}</div></div>
        </div>
        <div class="inner-foot">Accuracy measured on unseen test data.</div>
        </div>
        """)

st.write("")

# ──────────────────────────────────────────────────────────────
# 3. MAIN CHART
# ──────────────────────────────────────────────────────────────
with st.container(key="card_main"):
    h_left, h_right = st.columns([5, 1.3])
    with h_left:
        html("""
        <div class="sec-title"><i class="fa-solid fa-wave-square"></i> Live Market Sentiment</div>
        <div class="sec-sub">XAUUSD price with AI prediction markers</div>
        """)
    with h_right:
        range_opt = st.selectbox("Range", ["Last 50", "Last 100", "Last 250", "All"], index=1,
                                 key="range", label_visibility="collapsed")

    if live_df.empty:
        empty_state(f"No live predictions found at <code>{LIVE_PATH}</code>")
    else:
        n = {"Last 50": 50, "Last 100": 100, "Last 250": 250}.get(range_opt)
        view = live_df.tail(n) if n else live_df

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=view["timestamp"], y=view["price"], mode="lines", name="XAUUSD",
                                 line=dict(color=GOLD_DEEP, width=2.5),
                                 fill="tozeroy", fillcolor="rgba(245,197,66,0.12)"))
        for sig, color in (("UP", GREEN), ("DOWN", RED)):
            sub = view[view["prediction"] == sig]
            if not sub.empty:
                fig.add_trace(go.Scatter(x=sub["timestamp"], y=sub["price"], mode="markers", name=f"AI {sig}",
                                         marker=dict(symbol="diamond", size=10, color=color,
                                                     line=dict(width=1.5, color="#fff"))))
        pmin, pmax = view["price"].min(), view["price"].max()
        pad = max((pmax - pmin) * 0.1, 1)
        fig = style_fig(fig, 450)
        fig.update_yaxes(range=[pmin - pad, pmax + pad])
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)

st.write("")

# ──────────────────────────────────────────────────────────────
# 4. SECONDARY CHARTS
# ──────────────────────────────────────────────────────────────
c_left, c_right = st.columns(2, gap="medium")

with c_left:
    with st.container(key="card_pie"):
        html("""
        <div class="sec-title"><i class="fa-solid fa-chart-pie"></i> Signal Distribution</div>
        <div class="sec-sub">Share of UP vs DOWN predictions</div>
        """)
        if live_df.empty:
            empty_state("No signals to display yet.")
        else:
            counts = live_df["prediction"].value_counts().reset_index()
            counts.columns = ["prediction", "count"]
            # PATCH 4: Gold and Slate colors, no red/pink
            fig_p = px.pie(counts, names="prediction", values="count", hole=0.65, color="prediction",
                           color_discrete_map={"UP": GOLD, "DOWN": "#64748b"})
            fig_p.update_traces(textinfo="none", marker=dict(line=dict(color="#fff", width=3)))
            fig_p.add_annotation(text=f"<b>{total:,}</b><br><span style='font-size:11px;color:{MUTED}'>SIGNALS</span>",
                                 showarrow=False, font=dict(size=24, color=INK))
            fig_p = style_fig(fig_p, 350)
            fig_p.update_layout(hovermode="closest",
                                legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center", font=dict(color="#374151", size=12)))
            st.plotly_chart(fig_p, use_container_width=True, config=PLOT_CFG)

with c_right:
    with st.container(key="card_hist"):
        html("""
        <div class="sec-title"><i class="fa-solid fa-clock-rotate-left"></i> Historical Training Data</div>
        <div class="sec-sub">Close price vs 20-period moving average</div>
        """)
        if train_df.empty:
            empty_state(f"No training data found at <code>{TRAIN_PATH}</code>")
        else:
            fig_h = go.Figure()
            fig_h.add_trace(go.Scatter(x=train_df["time"], y=train_df["close"], mode="lines",
                                       name="Close Price", line=dict(color=GOLD_DEEP, width=2)))
            fig_h.add_trace(go.Scatter(x=train_df["time"], y=train_df["SMA_20"], mode="lines",
                                       name="SMA 20", line=dict(color=BLUE, width=1.8, dash="dash")))
            st.plotly_chart(style_fig(fig_h, 350), use_container_width=True, config=PLOT_CFG)

st.write("")

# ──────────────────────────────────────────────────────────────
# 5. RECENT LIVE LOGS
# ──────────────────────────────────────────────────────────────
with st.container(key="card_table"):
    t_left, t_right = st.columns([5, 1.1])
    with t_left:
        html("""
        <div class="sec-title"><i class="fa-solid fa-table-list"></i> Recent Live Logs</div>
        <div class="sec-sub">Last 10 predictions, newest first</div>
        """)
    with t_right:
        st.download_button("⬇ Export CSV", data=live_df.to_csv(index=False).encode(),
                           file_name="live_predictions_log.csv", mime="text/csv",
                           key="export", use_container_width=True, disabled=live_df.empty)

    if live_df.empty:
        empty_state("Logs will appear here once predictions start streaming.")
    else:
        logs = live_df.copy()
        logs["change"] = logs["price"].diff()
        logs = logs.sort_values("timestamp", ascending=False).head(10)

        rows = ""
        for _, r in logs.iterrows():
            cls = "up" if r["prediction"] == "UP" else "down"
            icon = "fa-arrow-trend-up" if cls == "up" else "fa-arrow-trend-down"
            chg = r["change"]
            chg_txt = "—" if pd.isna(chg) else f"{chg:+.2f}"
            chg_cls = "" if pd.isna(chg) else ("pos" if chg >= 0 else "neg")
            rows += (
                f"<tr><td>{r['timestamp']:%b %d, %Y}</td><td class='mono'>{r['timestamp']:%H:%M:%S}</td>"
                f"<td class='mono'>${r['price']:,.2f}</td><td class='mono {chg_cls}'>{chg_txt}</td>"
                f"<td><span class='sig {cls}'><i class='fa-solid {icon}'></i>{r['prediction']}</span></td>"
                f"<td>M15 · MT5</td></tr>"
            )
        html(f"""
        <table class="tbl">
        <thead><tr><th>Date</th><th>Time</th><th>Price</th><th>Change</th><th>Signal</th><th>Source</th></tr></thead>
        <tbody>{rows}</tbody>
        </table>
        """)
"""
app.py
======
Gold, Silver & USD/INR Market Trend Analysis and Forecasting System
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Production FinTech SaaS Interface (Inter / Plus Jakarta Sans Design System)

Features:
- Professional light-theme FinTech UI (matches modern institutional dashboards)
- Top Navigation Bar with Logo, Live Ticker, and View Switcher
- Real-time Status Badges (Uptrend / Downtrend / Sideways)
- Interactive Plotly Financial Charts (Candlestick, Moving Averages, RSI, MACD)
- Multi-Model ML Forecasting (Linear Regression, Random Forest, ARIMA, Prophet)
- Macro Correlation Matrix & Historical Gold/Silver Valuation Ratio
- "What Changed This Week" Fundamental Drivers Table with CSV Export
- Domestic Indian Pricing (₹ per 10g Gold and ₹ per kg Silver)
"""

from __future__ import annotations

import datetime as dt
import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ── Streamlit Page Configuration ─────────────────────────────
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="MarketTrend Forecaster — Gold, Silver & USD/INR",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Project Imports ──────────────────────────────────────────
from config import (
    TICKERS, ASSET_LABELS, ASSET_COLORS,
    DATE_RANGE_OPTIONS, DEFAULT_LOOKBACK_DAYS,
    FORECAST_HORIZONS, DEFAULT_HORIZON,
    SMA_SHORT, SMA_LONG, EMA_SPAN,
    RSI_OVERBOUGHT, RSI_OVERSOLD,
    TEST_SPLIT_RATIO, CACHE_TTL_SECONDS,
    DISCLAIMER, COLOR_GOLD, COLOR_SILVER, COLOR_USD_INR,
    COLOR_BULLISH, COLOR_BEARISH, COLOR_NEUTRAL,
)
from data.loader import load_data, load_all_assets
from data.cleaner import clean_single, clean_all
from analysis.indicators import add_all_indicators
from analysis.correlation import (
    correlation_matrix, rolling_correlation,
    gold_silver_ratio, generate_insights,
)
from models.features import build_feature_matrix, time_based_split
from models.forecast import (
    train_all_models, AVAILABLE_MODELS, get_model_descriptions,
    forecast_future_ml, forecast_arima_future, forecast_prophet_future,
    _HAS_ARIMA, _HAS_PROPHET,
)
from models.evaluate import evaluate_all_models, pick_best_model, highlight_best
from utils.signals import compute_signal, SignalVerdict
from utils.helpers import (
    gold_usd_to_inr_per_10g, silver_usd_to_inr_per_kg,
    convert_series_to_inr,
    format_number, format_large_number, format_pct_change,
    compute_52_week_high_low, compute_daily_change,
    prepare_export_csv,
)
from utils.auth import (
    register_user,
    authenticate_user,
    get_auth_integration_status,
    initiate_signup_otp,
    complete_signup_with_otp,
    initiate_login_otp,
    complete_login_with_otp,
    request_email_otp,
)
from utils.cloudflare_auth import (
    get_cloudflare_config,
    check_cloudflare_worker_health,
)
from utils.trading import (
    get_demo_account,
    execute_demo_trade,
    get_trade_history,
    reset_demo_account,
    generate_candlestick_series,
    INITIAL_DEMO_COINS,
)

# ── High-End FinTech SaaS CSS Styling ─────────────────────────
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">

<style>
    /* Global Base */
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: #F4F6FA !important;
        color: #0F172A !important;
    }

    /* Remove default Streamlit padding */
    .block-container {
        padding-top: 1rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        max-width: 1200px !important;
    }

    /* Hide standard Streamlit header & decoration */
    header[data-testid="stHeader"] { display: none !important; }
    #MainMenu, footer { visibility: hidden; }

    /* ── Navbar Top Bar (brand + sign in) ── */
    div[data-testid="stHorizontalBlock"]:has(button[key="auth_btn"]) {
        background: #FFFFFF;
        padding: 8px 24px 4px 24px !important;
        border-radius: 10px 10px 0 0;
        border: 1px solid #DDE3EE;
        border-bottom: none;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        margin-bottom: 0 !important;
        align-items: center;
    }
    .saas-navbar-brand {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-badge {
        background: #3B5BDB;
        color: #FFFFFF;
        font-weight: 800;
        font-size: 15px;
        width: 30px;
        height: 30px;
        border-radius: 7px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        letter-spacing: -0.5px;
    }
    .brand-title {
        font-size: 15px;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        white-space: nowrap;
    }
    /* Style auth button in top navbar */
    div[data-testid="stButton"] button[key="auth_btn"],
    div.st-key-auth_btn button {
        font-size: 13px !important;
        font-weight: 600 !important;
        color: #334155 !important;
        border: 1px solid #CBD5E1 !important;
        background: #FFFFFF !important;
        padding: 5px 16px !important;
        border-radius: 20px !important;
        cursor: pointer !important;
        float: right !important;
        transition: all 0.15s ease !important;
    }
    div.st-key-auth_btn button:hover {
        background: #F8FAFC !important;
        border-color: #94A3B8 !important;
        color: #0F172A !important;
    }

    /* ── Nav Radio as Nav Links (the working nav bar row) ── */
    div[data-testid="stHorizontalBlock"]:has(div[data-testid="stRadio"]) {
        background: #FFFFFF;
        border: 1px solid #DDE3EE;
        border-radius: 0 0 10px 10px;
        padding: 6px 24px !important;
        margin-bottom: 0 !important;
        box-shadow: 0 2px 4px rgba(15,23,42,0.04);
    }

    /* ── Ticker Strip ── */
    .ticker-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #FFFFFF;
        padding: 7px 20px;
        border-radius: 0 0 8px 8px;
        font-size: 12.5px;
        color: #334155;
        margin-bottom: 14px;
        border: 1px solid #DDE3EE;
        border-top: none;
        box-shadow: 0 1px 3px rgba(15,23,42,0.04);
    }
    .ticker-items { display: flex; gap: 22px; align-items: center; }
    .ticker-item strong { color: #0F172A; }
    .ticker-dot-gold   { color: #D4A017; font-size: 9px; }
    .ticker-dot-silver { color: #6B7280; font-size: 9px; }
    .ticker-dot-inr    { color: #3B5BDB; font-size: 9px; }
    .ticker-up   { color: #059669; font-weight: 600; }
    .ticker-down { color: #DC2626; font-weight: 600; }

    /* ── Notice Banner ── */
    .notice-banner {
        background: #FEFCE8;
        border: 1px solid #FDE68A;
        border-radius: 8px;
        padding: 8px 16px;
        font-size: 12px;
        color: #78350F;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 16px;
    }
    .notice-badge {
        background: #3B5BDB;
        color: #FFFFFF;
        font-size: 10.5px;
        font-weight: 700;
        padding: 2px 10px;
        border-radius: 20px;
        white-space: nowrap;
    }

    /* ── Hero Metric Cards ── */
    .card-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
        margin-bottom: 16px;
    }
    .metric-box {
        background: #FFFFFF;
        border: 1px solid #DDE3EE;
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        position: relative;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .metric-box:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 14px -2px rgba(15, 23, 42, 0.09);
    }
    .metric-box.active-card {
        border: 1.5px solid #3B5BDB !important;
        box-shadow: 0 0 0 3px rgba(59, 91, 219, 0.08) !important;
    }
    .card-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
    }
    .asset-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
        vertical-align: middle;
    }
    .asset-name-label {
        font-size: 13px;
        font-weight: 600;
        color: #334155;
        display: flex;
        align-items: center;
        gap: 0;
    }
    .trend-pill {
        font-size: 10.5px;
        font-weight: 700;
        padding: 2px 10px;
        border-radius: 9999px;
    }
    .pill-uptrend   { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
    .pill-downtrend { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
    .pill-sideways  { background: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }
    .big-price {
        font-size: 30px;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.04em;
        line-height: 1.1;
        margin: 2px 0;
    }
    .price-unit {
        font-size: 13px;
        font-weight: 500;
        color: #64748B;
    }
    .sub-delta-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 5px;
        font-size: 12px;
    }
    .domestic-inr-tag {
        font-size: 11.5px;
        font-weight: 600;
        color: #475569;
        background: #F8FAFC;
        padding: 2px 8px;
        border-radius: 5px;
        border: 1px solid #E2E8F0;
    }

    /* ── Content Cards ── */
    .content-card {
        background: #FFFFFF;
        border: 1px solid #DDE3EE;
        border-radius: 10px;
        padding: 22px 24px 18px 24px;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .card-header-row {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 4px;
    }
    .content-card-title {
        font-size: 17px;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 2px 0;
        letter-spacing: -0.01em;
    }
    .content-card-subtitle {
        font-size: 12.5px;
        color: #64748B;
        margin-bottom: 14px;
    }

    /* Range Buttons */
    .range-btn-group {
        display: flex;
        gap: 4px;
        align-items: center;
        background: #F1F5F9;
        border-radius: 8px;
        padding: 3px;
        border: 1px solid #E2E8F0;
    }
    .range-btn {
        font-size: 11.5px;
        font-weight: 600;
        color: #64748B;
        padding: 4px 10px;
        border-radius: 6px;
        cursor: pointer;
        background: transparent;
        border: none;
        transition: background 0.12s, color 0.12s;
    }
    .range-btn.active {
        background: #FFFFFF;
        color: #0F172A;
        box-shadow: 0 1px 3px rgba(15,23,42,0.1);
    }

    /* Indicator checkboxes row */
    .indicator-row {
        display: flex;
        align-items: center;
        gap: 16px;
        font-size: 12.5px;
        color: #475569;
        margin-bottom: 8px;
        flex-wrap: wrap;
    }
    .ind-label { font-weight: 600; color: #334155; }

    /* ── SaaS Financial Table ── */
    .saas-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        margin-top: 12px;
        font-size: 13px;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        overflow: hidden;
    }
    .saas-table th {
        background: #F8FAFC;
        color: #64748B;
        font-weight: 600;
        font-size: 11.5px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        padding: 10px 14px;
        border-bottom: 1px solid #E2E8F0;
        text-align: left;
    }
    .saas-table td {
        padding: 11px 14px;
        border-bottom: 1px solid #F1F5F9;
        color: #1E293B;
        font-size: 13px;
    }
    .saas-table tr:last-child td { border-bottom: none; }
    .saas-table tr:hover td { background: #F8FAFC; }
    .tbl-asset-name { font-weight: 600; color: #0F172A; }
    .tbl-factor-link { color: #3B5BDB; font-size: 12.5px; }
    .export-btn {
        font-size: 12px;
        font-weight: 600;
        color: #3B5BDB;
        background: transparent;
        border: 1px solid #3B5BDB;
        padding: 5px 14px;
        border-radius: 7px;
        cursor: pointer;
        white-space: nowrap;
    }
    .export-btn:hover { background: #EEF2FF; }

    /* ── Footer ── */
    .saas-footer {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 14px 0;
        margin-top: 24px;
        border-top: 1px solid #E2E8F0;
        font-size: 11.5px;
        color: #94A3B8;
    }

    /* ── Streamlit widget overrides — Nav Radio styled as nav links ── */
    div[data-testid="stRadio"] > div {
        flex-direction: row !important;
        gap: 2px !important;
        flex-wrap: nowrap !important;
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 100% !important;
    }
    div[data-testid="stRadio"] label {
        background: transparent !important;
        border: none !important;
        padding: 6px 12px !important;
        border-radius: 7px !important;
        font-weight: 500 !important;
        font-size: 13px !important;
        cursor: pointer !important;
        color: #475569 !important;
        white-space: nowrap !important;
        transition: background 0.12s, color 0.12s !important;
    }
    div[data-testid="stRadio"] label:hover {
        background: #F1F5F9 !important;
        color: #0F172A !important;
    }
    div[data-testid="stRadio"] label[data-checked="true"] {
        background: #3B5BDB !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    /* Hide the radio circle dots */
    div[data-testid="stRadio"] input[type="radio"] { display: none !important; }
    div[data-testid="stRadio"] label > div:first-child { display: none !important; }
    div[data-testid="stRadio"] label p { margin: 0 !important; }

    /* Download button style */
    div[data-testid="stDownloadButton"] > button {
        font-size: 12px !important;
        font-weight: 600 !important;
        color: #3B5BDB !important;
        background: transparent !important;
        border: 1px solid #3B5BDB !important;
        padding: 5px 14px !important;
        border-radius: 7px !important;
    }
    div[data-testid="stDownloadButton"] > button:hover {
        background: #EEF2FF !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Data Caching ──────────────────────────────────────────────
@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_all_dashboard_data(lookback_days: int) -> dict[str, pd.DataFrame]:
    """Fetch and clean data with indicators."""
    raw = load_all_assets(lookback_days=lookback_days)
    cleaned = clean_all(raw, align=True)
    return {name: add_all_indicators(df) for name, df in cleaned.items()}


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def get_cached_models(
    _X_train: pd.DataFrame,
    _X_test: pd.DataFrame,
    _y_train: pd.Series,
    _y_test: pd.Series,
    _close_train: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Train models with cached weights."""
    return train_all_models(_X_train, _X_test, _y_train, _y_test, _close_train)


# ── Helper for Trend Classification ──────────────────────────
def get_trend_badge(df: pd.DataFrame) -> tuple[str, str]:
    """Classify asset into Uptrend / Downtrend / Sideways."""
    if len(df) < 50:
        return "Sideways", "pill-sideways"
    sma20 = df["SMA_20"].iloc[-1]
    sma50 = df["SMA_50"].iloc[-1]
    close = df["Close"].iloc[-1]
    gap = (sma20 - sma50) / sma50 * 100

    if gap > 0.5 and close >= sma20:
        return "Uptrend", "pill-uptrend"
    elif gap < -0.5 and close <= sma20:
        return "Downtrend", "pill-downtrend"
    else:
        return "Sideways", "pill-sideways"


# ── Real-Time Interactive Candlestick Fragment ───────────────
@st.fragment(run_every="2s")
def render_live_candlestick_chart(chart_asset: str, chart_tf: str, base_p: float) -> None:
    """
    Renders live streaming candlestick and volume chart with auto-refresh every 2 seconds.
    Only this chart fragment updates — user controls and order form remain un-interrupted.
    """
    candle_df, live_asset_price = generate_candlestick_series(chart_asset, base_p, timeframe=chart_tf, num_candles=50)

    last_candle = candle_df.iloc[-1]
    c_open = last_candle["Open"]
    c_high = last_candle["High"]
    c_low = last_candle["Low"]
    c_close = last_candle["Close"]
    c_vol = int(last_candle["Volume"])
    c_change = c_close - c_open
    c_change_pct = (c_change / c_open) * 100 if c_open > 0 else 0.0
    c_color_cls = "ticker-up" if c_change >= 0 else "ticker-down"
    c_arrow = "▲" if c_change >= 0 else "▼"

    st.markdown(f"""
    <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:10px 18px; margin-bottom:12px; display:flex; flex-wrap:wrap; gap:20px; align-items:center; font-size:13px;">
        <div><strong>Current Price:</strong> <span style="font-size:16px; font-weight:700;">${c_close:,.2f}</span></div>
        <div class="{c_color_cls}"><strong>Candle Drift:</strong> {c_arrow} ${abs(c_change):,.2f} ({c_change_pct:+.2f}%)</div>
        <div style="color:#64748B;"><strong>Open:</strong> ${c_open:,.2f}</div>
        <div style="color:#64748B;"><strong>High:</strong> ${c_high:,.2f}</div>
        <div style="color:#64748B;"><strong>Low:</strong> ${c_low:,.2f}</div>
        <div style="color:#64748B;"><strong>Volume:</strong> {c_vol:,}</div>
        <div style="margin-left:auto; display:flex; align-items:center; gap:6px;">
            <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#10B981; animation:pulse 1.5s infinite;"></span>
            <span style="font-size:11.5px; font-weight:600; color:#059669;">LIVE STREAMING</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    fig_candle = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.75, 0.25],
    )

    fig_candle.add_trace(go.Candlestick(
        x=candle_df.index,
        open=candle_df["Open"],
        high=candle_df["High"],
        low=candle_df["Low"],
        close=candle_df["Close"],
        increasing_line_color="#10B981",
        increasing_fillcolor="#10B981",
        decreasing_line_color="#EF4444",
        decreasing_fillcolor="#EF4444",
        name="Price (OHLC)",
    ), row=1, col=1)

    vol_colors = ["#10B981" if c >= o else "#EF4444" for c, o in zip(candle_df["Close"], candle_df["Open"])]
    fig_candle.add_trace(go.Bar(
        x=candle_df.index,
        y=candle_df["Volume"],
        marker_color=vol_colors,
        name="Volume",
        showlegend=False,
    ), row=2, col=1)

    fig_candle.update_layout(
        height=480,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_rangeslider_visible=False,
        template="plotly_white",
        hovermode="x unified",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=12, color="#334155"),
        yaxis=dict(title="Price (USD)", showgrid=True, gridcolor="#F1F5F9"),
        yaxis2=dict(title="Volume", showgrid=True, gridcolor="#F1F5F9"),
        xaxis2=dict(showgrid=True, gridcolor="#F1F5F9"),
    )
    st.plotly_chart(fig_candle, use_container_width=True)


# ── Cloudflare Turnstile Component & Auth Modal Dialog ────────
_CF_TURNSTILE_HTML = """
<div class="cf-turnstile-wrap">
  <div id="cf-turnstile-box"></div>
  <div id="cf-turnstile-status" class="cf-status"></div>
</div>
"""

_CF_TURNSTILE_CSS = """
.cf-turnstile-wrap {
    margin: 6px 0 8px 0;
}
.cf-status {
    font-size: 12px;
    color: #475569;
    margin-top: 4px;
}
"""

_CF_TURNSTILE_JS = """
export default function(component) {
    const { data, setStateValue, parentElement } = component;
    const siteKey = (data && data.siteKey) ? String(data.siteKey) : "";
    const box = parentElement.querySelector("#cf-turnstile-box");
    const statusEl = parentElement.querySelector("#cf-turnstile-status");
    if (!box || !siteKey) return;

    let widgetId = null;
    const renderWidget = () => {
        if (!window.turnstile || !box) return;
        box.innerHTML = "";
        widgetId = window.turnstile.render(box, {
            sitekey: siteKey,
            theme: "light",
            callback: (token) => {
                setStateValue("token", token);
                if (statusEl) statusEl.textContent = "Cloudflare verification complete";
            },
            "expired-callback": () => {
                setStateValue("token", "");
                if (statusEl) statusEl.textContent = "Cloudflare check expired — please verify again";
            },
            "error-callback": () => {
                setStateValue("token", "");
                if (statusEl) statusEl.textContent = "Cloudflare verification error — please retry";
            }
        });
    };

    if (window.turnstile) {
        renderWidget();
    } else {
        const existing = document.querySelector('script[src*="challenges.cloudflare.com/turnstile"]');
        if (!existing) {
            const script = document.createElement("script");
            script.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
            script.async = true;
            script.defer = true;
            script.onload = renderWidget;
            document.head.appendChild(script);
        } else {
            const timer = setInterval(() => {
                if (window.turnstile) {
                    clearInterval(timer);
                    renderWidget();
                }
            }, 150);
        }
    }

    return () => {
        if (window.turnstile && widgetId !== null) {
            try { window.turnstile.remove(widgetId); } catch (_) {}
        }
    };
}
"""

_cf_turnstile_component = st.components.v2.component(
    "cf_turnstile_auth",
    html=_CF_TURNSTILE_HTML,
    css=_CF_TURNSTILE_CSS,
    js=_CF_TURNSTILE_JS,
    isolate_styles=False,
)


def _render_turnstile_widget(purpose: str) -> str:
    """Render Cloudflare Turnstile when configured and return the verified token."""
    cf_cfg = get_cloudflare_config()
    if not cf_cfg.turnstile_enabled:
        return ""
    res = _cf_turnstile_component(
        data={"siteKey": cf_cfg.turnstile_site_key},
        key=f"cf_turnstile_{purpose}",
        on_token_change=lambda: None,
    )
    return str(getattr(res, "token", "") or "")


def _render_otp_verification_step(
    purpose: str,
    pending_key: str,
    submit_label: str,
    on_verify,
) -> None:
    """Shared Email OTP entry, resend, and verification UI for Sign Up & Sign In."""
    pending = st.session_state.get(pending_key) or {}
    email = pending.get("email", "")
    dev_otp = pending.get("dev_otp")
    delivery_mode = pending.get("delivery_mode")

    st.info(f"📧 Enter the 6-digit OTP sent to **{email}**")
    if delivery_mode == "dev_preview" and dev_otp:
        st.warning(
            f"**Dev Preview Mode** (SMTP / Cloudflare Worker not configured yet) — Your OTP is: `{dev_otp}`"
        )

    otp_code = st.text_input(
        "6-Digit Email OTP",
        key=f"{purpose}_otp_input",
        max_chars=6,
        placeholder="123456",
    )

    if st.button(submit_label, key=f"{purpose}_verify_otp_btn", use_container_width=True, type="primary"):
        ok, msg = on_verify(pending, otp_code)
        if ok:
            st.session_state.pop(pending_key, None)
            st.session_state.user = email
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)

    col_resend, col_back = st.columns(2)
    with col_resend:
        if st.button("🔄 Resend OTP", key=f"{purpose}_resend_otp_btn", use_container_width=True):
            cf_token = _render_turnstile_widget(f"{purpose}_resend") if get_cloudflare_config().turnstile_enabled else ""
            res = request_email_otp(email=email, purpose=purpose, turnstile_token=cf_token)
            if res["ok"]:
                pending["dev_otp"] = res.get("dev_otp")
                pending["delivery_mode"] = res.get("delivery_mode")
                st.session_state[pending_key] = pending
                st.success(res["message"])
                st.rerun(scope="fragment")
            else:
                st.error(res["message"])
    with col_back:
        if st.button("← Change Email", key=f"{purpose}_back_btn", use_container_width=True):
            st.session_state.pop(pending_key, None)
            st.rerun(scope="fragment")


@st.dialog("Account Access")
def show_auth_dialog() -> None:
    """Streamlit modal dialog for Cloudflare-protected Email OTP Signup and Login."""
    if st.session_state.get("user"):
        st.success(f"Signed in as **{st.session_state.user}**")
        if st.button("Log Out", key="dialog_logout_btn", use_container_width=True):
            st.session_state.user = None
            st.session_state.pop("signup_otp_pending", None)
            st.session_state.pop("login_otp_pending", None)
            st.rerun()
        return

    auth_status = get_auth_integration_status()
    cf_badge = (
        "🛡️ Cloudflare Security Active"
        if auth_status["cloudflare_connected"]
        else "🛡️ Cloudflare Ready (Local Mode)"
    )
    otp_badge = (
        "☁️ OTP via Cloudflare Worker"
        if auth_status["email_delivery_mode"] == "cloudflare_worker"
        else ("📧 OTP via SMTP" if auth_status["email_delivery_mode"] == "smtp" else "🧪 OTP Dev Preview")
    )
    st.caption(f"{cf_badge}  ·  {otp_badge}")

    tab_signup, tab_login, tab_demo = st.tabs(["Sign Up", "Sign In", "Quick Demo Access"])

    with tab_signup:
        if st.session_state.get("signup_otp_pending"):
            st.markdown("##### Verify your email to create account")
            _render_otp_verification_step(
                purpose="signup",
                pending_key="signup_otp_pending",
                submit_label="Verify OTP & Create Account",
                on_verify=lambda p, code: complete_signup_with_otp(
                    p.get("email", ""), p.get("password", ""), code
                ),
            )
        else:
            st.markdown("##### Create an account with Email OTP")
            su_email = st.text_input("Email", key="signup_email", placeholder="trader@example.com")
            su_password = st.text_input("Password", type="password", key="signup_pwd", placeholder="Minimum 6 characters")
            su_confirm = st.text_input("Confirm Password", type="password", key="signup_pwd_confirm")
            su_cf_token = _render_turnstile_widget("signup")

            if st.button("Send Sign Up OTP", key="do_signup_btn", use_container_width=True, type="primary"):
                if not su_email or not su_password:
                    st.error("Please fill in all fields.")
                else:
                    res = initiate_signup_otp(
                        email=su_email,
                        password=su_password,
                        confirm_password=su_confirm,
                        turnstile_token=su_cf_token,
                    )
                    if res["ok"]:
                        st.session_state["signup_otp_pending"] = {
                            "email": su_email.strip().lower(),
                            "password": su_password,
                            "delivery_mode": res.get("delivery_mode"),
                            "dev_otp": res.get("dev_otp"),
                        }
                        st.rerun(scope="fragment")
                    else:
                        st.error(res["message"])

    with tab_login:
        if st.session_state.get("login_otp_pending"):
            st.markdown("##### Verify login OTP")
            _render_otp_verification_step(
                purpose="login",
                pending_key="login_otp_pending",
                submit_label="Verify OTP & Sign In",
                on_verify=lambda p, code: complete_login_with_otp(
                    p.get("email", ""), code
                ),
            )
        else:
            st.markdown("##### Log in with Password + Email OTP")
            li_email = st.text_input("Email", key="login_email", placeholder="trader@example.com")
            li_password = st.text_input("Password", type="password", key="login_pwd")
            li_cf_token = _render_turnstile_widget("login")

            if st.button("Send Login OTP", key="do_login_btn", use_container_width=True, type="primary"):
                if not li_email or not li_password:
                    st.error("Please provide both email and password.")
                else:
                    res = initiate_login_otp(
                        email=li_email,
                        password=li_password,
                        turnstile_token=li_cf_token,
                    )
                    if res["ok"]:
                        st.session_state["login_otp_pending"] = {
                            "email": li_email.strip().lower(),
                            "delivery_mode": res.get("delivery_mode"),
                            "dev_otp": res.get("dev_otp"),
                        }
                        st.rerun(scope="fragment")
                    else:
                        st.error(res["message"])

    with tab_demo:
        st.markdown("##### Instant Demo Trading Account")
        st.caption("🎁 Start practicing immediately with an automatic **10,000 Virtual Coins** reward credited to your account!")
        if st.button("Launch Demo Account (🪙 10,000 Coins)", key="launch_guest_demo_btn", use_container_width=True):
            st.session_state.user = "demo_trader@local"
            st.rerun()


# ══════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════

def main() -> None:
    # 1. Load Data
    with st.spinner("Synchronizing market telemetry..."):
        try:
            datasets = load_all_dashboard_data(DEFAULT_LOOKBACK_DAYS)
        except Exception:
            from data.loader import load_all_assets
            raw = load_all_assets(lookback_days=DEFAULT_LOOKBACK_DAYS, force_sample=True)
            datasets = clean_all(raw, align=True)
            datasets = {n: add_all_indicators(d) for n, d in datasets.items()}

    gold_df = datasets.get("Gold", pd.DataFrame())
    silver_df = datasets.get("Silver", pd.DataFrame())
    inr_df = datasets.get("USD/INR", pd.DataFrame())

    # Latest Quotes & Daily Deltas
    gold_close = gold_df["Close"].iloc[-1] if not gold_df.empty else 2412.30
    gold_abs, gold_pct = compute_daily_change(gold_df)
    silver_close = silver_df["Close"].iloc[-1] if not silver_df.empty else 29.40
    silver_abs, silver_pct = compute_daily_change(silver_df)
    inr_close = inr_df["Close"].iloc[-1] if not inr_df.empty else 83.45
    inr_abs, inr_pct = compute_daily_change(inr_df)

    # Converted INR Prices
    gold_inr_10g = gold_usd_to_inr_per_10g(gold_close, inr_close)
    silver_inr_kg = silver_usd_to_inr_per_kg(silver_close, inr_close)

    # Trend Labels
    gold_trend, gold_badge_cls = get_trend_badge(gold_df)
    silver_trend, silver_badge_cls = get_trend_badge(silver_df)
    inr_trend, inr_badge_cls = get_trend_badge(inr_df)

    # ──────────────────────────────────────────────────────────
    # Top Navbar & Navigation
    # ──────────────────────────────────────────────────────────
    if "user" not in st.session_state:
        st.session_state.user = None

    # Brand logo left + Sign Up/In button right
    nav_top_l, nav_top_r = st.columns([8, 2], vertical_alignment="center")
    with nav_top_l:
        st.markdown("""
        <div class="saas-navbar-brand">
            <div class="brand-badge">M</div>
            <div class="brand-title">MarketTrend Forecaster</div>
        </div>
        """, unsafe_allow_html=True)
    with nav_top_r:
        if st.session_state.user:
            user_label = st.session_state.user.split('@')[0]
            auth_btn_label = f"👤 {user_label}"
        else:
            auth_btn_label = "Sign Up / Sign In"

        if st.button(auth_btn_label, key="auth_btn", use_container_width=True):
            show_auth_dialog()

    # Streamlit radio — this IS the working nav; CSS makes it look like nav links
    nav_tab = st.radio(
        "Navigation",
        options=["Dashboard", "Gold", "Silver", "USD/INR", "Forecast", "Compare", "Correlation", "Paper Trading", "Watchlist", "Admin"],
        horizontal=True,
        label_visibility="collapsed",
        key="top_nav",
    )

    # ──────────────────────────────────────────────────────────
    # Ticker Strip
    # ──────────────────────────────────────────────────────────
    gold_delta_cls = "ticker-up" if gold_pct >= 0 else "ticker-down"
    silver_delta_cls = "ticker-up" if silver_pct >= 0 else "ticker-down"
    inr_delta_cls = "ticker-up" if inr_pct >= 0 else "ticker-down"

    gold_sign = "▲" if gold_pct >= 0 else "▼"
    silver_sign = "▲" if silver_pct >= 0 else "▼"
    inr_sign = "▲" if inr_pct >= 0 else "▼"

    st.markdown(f"""
    <div class="ticker-bar">
        <div class="ticker-items">
            <span class="ticker-item"><span class="ticker-dot-gold">●</span> <strong>Gold</strong> ${gold_close:,.2f} <span class="{gold_delta_cls}">{gold_sign} {gold_pct:+.2f}%</span></span>
            <span class="ticker-item"><span class="ticker-dot-silver">●</span> <strong>Silver</strong> ${silver_close:,.2f} <span class="{silver_delta_cls}">{silver_sign} {silver_pct:+.2f}%</span></span>
            <span class="ticker-item"><span class="ticker-dot-inr">●</span> <strong>USD/INR</strong> ₹{inr_close:.2f} <span class="{inr_delta_cls}">{inr_sign} {inr_pct:+.2f}%</span></span>
        </div>
        <div style="font-size: 11.5px; color: #94A3B8; white-space: nowrap;">
            MCX &amp; RBI Ref Rates &nbsp;•&nbsp; Updated {dt.datetime.now().strftime('%H:%M')} IST
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────────
    # Notice Banner
    # ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="notice-banner">
        <span><strong>Educational use only:</strong> Machine learning forecasts are statistical projections for academic research and personal budgeting, not registered SEBI investment advice.</span>
        <span class="notice-badge">v2.4 Production Baseline</span>
    </div>
    """, unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────────
    # 3 Hero Cards Grid (Gold, Silver, USD/INR)
    # ──────────────────────────────────────────────────────────
    card_col1, card_col2, card_col3 = st.columns(3)

    with card_col1:
        st.markdown(f"""
        <div class="metric-box {'active-card' if nav_tab in ['Dashboard', 'Gold'] else ''}">
            <div class="card-head">
                <span class="asset-name-label"><span class="asset-dot" style="background:#D4A017;"></span>Gold Spot (XAU/USD)</span>
                <span class="trend-pill {gold_badge_cls}">{gold_trend}</span>
            </div>
            <div class="big-price">${gold_close:,.2f} <span class="price-unit">/ oz</span></div>
            <div class="sub-delta-row">
                <span class="{gold_delta_cls}">{gold_sign} ${abs(gold_abs):,.2f} ({gold_pct:+.2f}%) today</span>
                <span class="domestic-inr-tag">₹{gold_inr_10g:,.0f} / 10g</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with card_col2:
        st.markdown(f"""
        <div class="metric-box {'active-card' if nav_tab == 'Silver' else ''}">
            <div class="card-head">
                <span class="asset-name-label"><span class="asset-dot" style="background:#94A3B8;"></span>Silver Spot (XAG/USD)</span>
                <span class="trend-pill {silver_badge_cls}">{silver_trend}</span>
            </div>
            <div class="big-price">${silver_close:,.2f} <span class="price-unit">/ oz</span></div>
            <div class="sub-delta-row">
                <span class="{silver_delta_cls}">{silver_sign} ${abs(silver_abs):,.2f} ({silver_pct:+.2f}%) today</span>
                <span class="domestic-inr-tag">₹{silver_inr_kg:,.0f} / kg</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with card_col3:
        st.markdown(f"""
        <div class="metric-box {'active-card' if nav_tab == 'USD/INR' else ''}">
            <div class="card-head">
                <span class="asset-name-label"><span class="asset-dot" style="background:#3B5BDB;"></span>USD/INR Currency Pair</span>
                <span class="trend-pill {inr_badge_cls}">{inr_trend}</span>
            </div>
            <div class="big-price">₹{inr_close:.2f} <span class="price-unit">INR</span></div>
            <div class="sub-delta-row">
                <span class="{inr_delta_cls}">{inr_sign} ₹{abs(inr_abs):.2f} ({inr_pct:+.2f}%) today</span>
                <span class="domestic-inr-tag">RBI Reference</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────────
    # TAB: DASHBOARD or ASSET SPECIFIC
    # ──────────────────────────────────────────────────────────
    if nav_tab in ["Dashboard", "Gold", "Silver", "USD/INR"]:
        selected_asset = "Gold" if nav_tab in ["Dashboard", "Gold"] else ("Silver" if nav_tab == "Silver" else "USD/INR")
        active_df = datasets[selected_asset]

        st.markdown('<div class="content-card">', unsafe_allow_html=True)

        # Header controls inside card
        c_title_col, c_range_col = st.columns([7, 3])
        with c_title_col:
            st.markdown(f'<div class="content-card-title">{selected_asset} Historical Price & Moving Averages</div>', unsafe_allow_html=True)
            st.markdown('<div class="content-card-subtitle">Daily close values with selected technical overlays</div>', unsafe_allow_html=True)
        with c_range_col:
            date_filter = st.radio(
                "Range",
                options=["1M", "6M", "1Y", "5Y", "Custom"],
                index=1,
                horizontal=True,
                label_visibility="collapsed",
                key="chart_range_selector",
            )

        # Indicator toggles
        ind_col1, ind_col2, ind_col3, ind_col4, ind_col5, ind_col6 = st.columns([2.5, 1.8, 1.8, 1.8, 1.8, 2])
        with ind_col1:
            st.caption("Technical Indicators:")
        with ind_col2:
            show_sma20 = st.checkbox("SMA 20", value=True, key="chk_sma20")
        with ind_col3:
            show_sma50 = st.checkbox("SMA 50", value=False, key="chk_sma50")
        with ind_col4:
            show_sma200 = st.checkbox("SMA 200", value=False, key="chk_sma200")
        with ind_col5:
            show_bb = st.checkbox("Bollinger", value=False, key="chk_bb")
        with ind_col6:
            show_rsi = st.checkbox("RSI (14)", value=False, key="chk_rsi")

        # Slice Data based on Range
        days_map = {"1M": 30, "6M": 180, "1Y": 365, "5Y": 1825, "Custom": 365}
        target_days = days_map.get(date_filter, 180)
        plot_df = active_df.iloc[-target_days:] if len(active_df) > target_days else active_df

        # Build Clean Plotly Chart
        fig = go.Figure()

        # Primary Price Line (Clean Warm Gold / Slate)
        line_color = "#C59B27" if selected_asset == "Gold" else ("#64748B" if selected_asset == "Silver" else "#0284C7")
        fig.add_trace(go.Scatter(
            x=plot_df.index,
            y=plot_df["Close"],
            mode="lines",
            name=f"{selected_asset} Close",
            line=dict(color=line_color, width=2.2),
        ))

        # SMA 20 (Dotted Teal)
        if show_sma20 and "SMA_20" in plot_df.columns:
            fig.add_trace(go.Scatter(
                x=plot_df.index,
                y=plot_df["SMA_20"],
                mode="lines",
                name="SMA 20",
                line=dict(color="#0F766E", width=1.5, dash="dot"),
            ))

        # SMA 50 (Dotted Purple)
        if show_sma50 and "SMA_50" in plot_df.columns:
            fig.add_trace(go.Scatter(
                x=plot_df.index,
                y=plot_df["SMA_50"],
                mode="lines",
                name="SMA 50",
                line=dict(color="#6366F1", width=1.5, dash="dash"),
            ))

        # SMA 200 (Dotted Orange)
        if show_sma200 and "SMA_200" in plot_df.columns:
            fig.add_trace(go.Scatter(
                x=plot_df.index,
                y=plot_df["SMA_200"],
                mode="lines",
                name="SMA 200",
                line=dict(color="#F97316", width=1.5, dash="longdash"),
            ))

        # Bollinger Bands
        if show_bb and "BB_Upper" in plot_df.columns:
            fig.add_trace(go.Scatter(
                x=plot_df.index, y=plot_df["BB_Upper"],
                mode="lines", name="BB Upper",
                line=dict(color="#94A3B8", width=1, dash="dash"),
                showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=plot_df.index, y=plot_df["BB_Lower"],
                mode="lines", name="BB Range",
                line=dict(color="#94A3B8", width=1, dash="dash"),
                fill="tonexty", fillcolor="rgba(148, 163, 184, 0.08)",
            ))

        fig.update_layout(
            height=380,
            margin=dict(l=40, r=20, t=10, b=30),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family="Plus Jakarta Sans, sans-serif", size=11, color="#475569"),
            xaxis=dict(
                showgrid=True, gridcolor="#F1F5F9",
                zeroline=False, linecolor="#E2E8F0",
            ),
            yaxis=dict(
                showgrid=True, gridcolor="#F1F5F9",
                zeroline=False, linecolor="#E2E8F0",
                title=f"Price ({'USD/oz' if selected_asset != 'USD/INR' else 'INR'})",
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
                font=dict(size=11),
            ),
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Optional RSI Subplot
        if show_rsi and "RSI" in plot_df.columns:
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(x=plot_df.index, y=plot_df["RSI"], line=dict(color="#8B5CF6", width=1.5), name="RSI"))
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="#EF4444", annotation_text="Overbought (70)")
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="#10B981", annotation_text="Oversold (30)")
            fig_rsi.update_layout(height=160, margin=dict(l=40, r=20, t=20, b=20), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", yaxis=dict(range=[0, 100], gridcolor="#F1F5F9"))
            st.plotly_chart(fig_rsi, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ──────────────────────────────────────────────────────
        # "What Changed This Week" Fundamental Drivers Table
        # ──────────────────────────────────────────────────────

        # Build data BEFORE entering columns (so it's in scope everywhere)
        summary_data = [
            {
                "Asset": "Gold (USD/oz)",
                "Monday Open": f"${gold_df['Open'].iloc[-5]:,.2f}" if len(gold_df) >= 5 else "$2,388.10",
                "Current Close": f"${gold_close:,.2f}",
                "7-Day Change": f"{gold_sign} ${abs(gold_abs):,.2f} ({gold_pct:+.2f}%)",
                "Weekly High": f"${gold_df['High'].iloc[-5:].max():,.2f}" if len(gold_df) >= 5 else "$2,424.50",
                "Weekly Low": f"${gold_df['Low'].iloc[-5:].min():,.2f}" if len(gold_df) >= 5 else "$2,382.00",
                "Primary Factor": "US Federal Reserve rate-cut expectations & central bank bullion buying",
            },
            {
                "Asset": "Silver (USD/oz)",
                "Monday Open": f"${silver_df['Open'].iloc[-5]:,.2f}" if len(silver_df) >= 5 else "$29.85",
                "Current Close": f"${silver_close:,.2f}",
                "7-Day Change": f"{silver_sign} ${abs(silver_abs):,.2f} ({silver_pct:+.2f}%)",
                "Weekly High": f"${silver_df['High'].iloc[-5:].max():,.2f}" if len(silver_df) >= 5 else "$30.12",
                "Weekly Low": f"${silver_df['Low'].iloc[-5:].min():,.2f}" if len(silver_df) >= 5 else "$29.10",
                "Primary Factor": "Industrial demand softening in solar manufacturing & electronics",
            },
            {
                "Asset": "USD/INR",
                "Monday Open": f"₹{inr_df['Open'].iloc[-5]:.2f}" if len(inr_df) >= 5 else "₹83.39",
                "Current Close": f"₹{inr_close:.2f}",
                "7-Day Change": f"{inr_sign} ₹{abs(inr_abs):.2f} ({inr_pct:+.2f}%)",
                "Weekly High": f"₹{inr_df['High'].iloc[-5:].max():.2f}" if len(inr_df) >= 5 else "₹83.52",
                "Weekly Low": f"₹{inr_df['Low'].iloc[-5:].min():.2f}" if len(inr_df) >= 5 else "₹83.36",
                "Primary Factor": "Crude oil import settlement volumes and RBI FX liquidity intervention",
            },
        ]
        summary_df = pd.DataFrame(summary_data)

        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        tbl_head_col, tbl_btn_col = st.columns([8, 2])
        with tbl_head_col:
            st.markdown('<div class="content-card-title">What Changed This Week</div>', unsafe_allow_html=True)
            st.markdown('<div class="content-card-subtitle">Summary of multi-day drift and fundamental drivers across commodities &amp; FX</div>', unsafe_allow_html=True)
        with tbl_btn_col:
            st.download_button(
                "📥 Export Table",
                data=summary_df.to_csv(index=False),
                file_name="weekly_market_change_summary.csv",
                mime="text/csv",
                key="btn_export_table",
            )

        # Render HTML Table via components (bypasses Streamlit HTML sanitizer)
        rows_html = ""
        for row in summary_data:
            chg_color = "#059669" if "+" in row["7-Day Change"] else "#DC2626"
            rows_html += f"""
                <tr>
                    <td><strong style="color:#0F172A;">{row['Asset']}</strong></td>
                    <td>{row['Monday Open']}</td>
                    <td>{row['Current Close']}</td>
                    <td style="color:{chg_color};font-weight:700;">{row['7-Day Change']}</td>
                    <td>{row['Weekly High']}</td>
                    <td>{row['Weekly Low']}</td>
                    <td style="color:#3B5BDB;font-size:12.5px;">{row['Primary Factor']}</td>
                </tr>"""

        table_html = f"""
        <style>
            body {{ margin:0; font-family: 'Plus Jakarta Sans', Inter, sans-serif; }}
            table {{ width:100%; border-collapse:collapse; font-size:13px; }}
            th {{
                background:#F8FAFC; color:#64748B; font-weight:600;
                font-size:11.5px; text-transform:uppercase; letter-spacing:0.04em;
                padding:10px 14px; border-bottom:1px solid #E2E8F0; text-align:left;
            }}
            td {{ padding:11px 14px; border-bottom:1px solid #F1F5F9; color:#1E293B; }}
            tr:last-child td {{ border-bottom:none; }}
            tr:hover td {{ background:#F8FAFC; }}
        </style>
        <table>
            <thead>
                <tr>
                    <th>Asset</th>
                    <th>Monday Open</th>
                    <th>Current Close</th>
                    <th>7-Day Change</th>
                    <th>Weekly High</th>
                    <th>Weekly Low</th>
                    <th>Primary Factor</th>
                </tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>"""
        components.html(table_html, height=140, scrolling=False)
        st.markdown('</div>', unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────────
    # TAB: PAPER TRADING / DEMO ACCOUNT
    # ──────────────────────────────────────────────────────────
    elif nav_tab == "Paper Trading":
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        st.markdown('<div class="content-card-title">💼 Demo Trading Simulator & Candlestick Station</div>', unsafe_allow_html=True)
        st.markdown('<div class="content-card-subtitle">Practice live market execution with an automatic <strong>10,000 Virtual Coins</strong> reward — featuring real-time interactive Candlestick charts (1m, 5m, 15m, 1h, 1d) with zero financial risk.</div>', unsafe_allow_html=True)

        current_user = st.session_state.get("user")
        if not current_user:
            st.info("💡 You are currently browsing as a Guest. Start an instant demo with 🪙 10,000 coins or Sign Up to persist your practice trading record.")
            acc_c1, acc_c2 = st.columns([4, 6])
            with acc_c1:
                if st.button("🚀 Start Instant Demo Account (🪙 10,000 Coins)", key="btn_start_instant_demo", use_container_width=True):
                    st.session_state.user = "demo_trader@local"
                    st.rerun()
            with acc_c2:
                if st.button("🔑 Sign Up / Sign In", key="btn_paper_open_auth", use_container_width=True):
                    show_auth_dialog()
            current_user = "demo_trader@local"

        # Load demo portfolio from secure SQLite database
        portfolio = get_demo_account(current_user)
        coin_balance = portfolio["coin_balance"]
        holdings = portfolio["holdings"]

        # Base market anchor prices
        base_prices = {
            "Gold": gold_close,
            "Silver": silver_close,
            "USD/INR": inr_close,
        }

        # ── Asset & Timeframe Selector Bar ───────────────────────
        st.markdown("---")
        ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([3, 4, 3])
        with ctrl_c1:
            chart_asset = st.selectbox(
                "Select Asset",
                ["Gold", "Silver", "USD/INR"],
                key="chart_asset_picker",
            )
        with ctrl_c2:
            chart_tf = st.radio(
                "Time Interval",
                ["1m", "5m", "15m", "1h", "1d"],
                horizontal=True,
                index=0,
                key="chart_timeframe_picker",
            )
        with ctrl_c3:
            st.markdown(
                """
                <div style="background:#F0FDF4; border:1px solid #86EFAC; border-radius:8px; padding:6px 12px; margin-top:16px; font-size:12px; color:#166534;">
                    🟢 <strong>Live Mode:</strong> Simulated Market Stream (Continuous ticks)
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Generate multi-timeframe candlestick series
        base_p = base_prices.get(chart_asset, 2400.0)
        candle_df, live_asset_price = generate_candlestick_series(chart_asset, base_p, timeframe=chart_tf, num_candles=50)

        # Current live quote calculation for all 3 assets
        _, live_gold_p = generate_candlestick_series("Gold", gold_close, timeframe=chart_tf, num_candles=10)
        _, live_silver_p = generate_candlestick_series("Silver", silver_close, timeframe=chart_tf, num_candles=10)
        _, live_inr_p = generate_candlestick_series("USD/INR", inr_close, timeframe=chart_tf, num_candles=10)

        live_market_prices = {
            "Gold": live_gold_p,
            "Silver": live_silver_p,
            "USD/INR": live_inr_p,
        }
        live_asset_price = live_market_prices[chart_asset]

        # Calculate Total Portfolio Value in Virtual Coins
        holdings_value_coins = 0.0
        for asset_k, data_k in holdings.items():
            qty_k = data_k["quantity"]
            cur_pk = live_market_prices.get(asset_k, 0.0)
            holdings_value_coins += qty_k * cur_pk

        total_portfolio_coins = coin_balance + holdings_value_coins
        total_pnl_coins = total_portfolio_coins - INITIAL_DEMO_COINS
        total_pnl_pct = (total_pnl_coins / INITIAL_DEMO_COINS) * 100

        # ── KPI Header Summary Cards ─────────────────────────────
        st.markdown(f"""
        <div class="card-grid" style="margin-top: 14px;">
            <div class="metric-box">
                <div class="metric-label">AVAILABLE VIRTUAL COINS</div>
                <div class="metric-value">🪙 {coin_balance:,.2f}</div>
                <div class="metric-sub">Liquid practice balance</div>
            </div>
            <div class="metric-box">
                <div class="metric-label">ACTIVE HOLDINGS VALUE</div>
                <div class="metric-value">🪙 {holdings_value_coins:,.2f}</div>
                <div class="metric-sub">{len(holdings)} open asset positions</div>
            </div>
            <div class="metric-box">
                <div class="metric-label">TOTAL PORTFOLIO NET WORTH</div>
                <div class="metric-value">🪙 {total_portfolio_coins:,.2f}</div>
                <div class="metric-sub {'ticker-up' if total_pnl_coins >= 0 else 'ticker-down'}">
                    {'▲' if total_pnl_coins >= 0 else '▼'} 🪙 {abs(total_pnl_coins):,.2f} ({total_pnl_pct:+.2f}%)
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Real-Time Candlestick Chart (Live Streaming Fragment) ──
        st.markdown(f"##### 📈 {chart_asset} Real-Time Candlestick Chart ({chart_tf})")
        render_live_candlestick_chart(chart_asset, chart_tf, base_p)

        # ── Interactive Buy / Sell Order Terminal ────────────────
        st.markdown("---")
        st.markdown("##### ⚡ Place Practice Order")
        order_col1, order_col2, order_col3, order_col4 = st.columns([2.5, 2.5, 2.5, 2.5])

        with order_col1:
            order_asset = st.selectbox(
                "Trade Asset",
                ["Gold", "Silver", "USD/INR"],
                index=["Gold", "Silver", "USD/INR"].index(chart_asset),
                key="order_asset_picker",
            )
        with order_col2:
            order_action = st.radio("Order Type", ["BUY", "SELL"], horizontal=True, key="order_action_radio")
        with order_col3:
            unit_name = "oz" if order_asset in ["Gold", "Silver"] else "lots"
            order_qty = st.number_input(
                f"Quantity ({unit_name})",
                min_value=0.01,
                max_value=10000.0,
                value=1.0,
                step=0.5,
                key="order_qty_input",
            )
        with order_col4:
            exec_price = live_market_prices.get(order_asset, 2400.0)
            required_coins = round(order_qty * exec_price, 2)
            st.metric(
                "Execution Price",
                f"${exec_price:,.2f}",
                delta=f"Total: 🪙 {required_coins:,.2f} Coins",
            )

        # Order confirmation button and validation feedback
        owned_asset_qty = holdings.get(order_asset, {}).get("quantity", 0.0)

        if order_action == "BUY":
            max_affordable = coin_balance / exec_price if exec_price > 0 else 0.0
            st.caption(f"🪙 Available: **{coin_balance:,.2f} Coins** | Max affordable: **{max_affordable:.4f} {unit_name}** | Currently holding: **{owned_asset_qty:.4f} {unit_name}**")
            if st.button(f"Confirm BUY {order_qty} {unit_name} of {order_asset} (Cost: 🪙 {required_coins:,.2f} Coins)", key="btn_confirm_buy", type="primary", use_container_width=True):
                ok, msg = execute_demo_trade(current_user, order_asset, "BUY", order_qty, exec_price)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
        else:
            st.caption(f"Currently owning: **{owned_asset_qty:.4f} {unit_name}** | Selling will credit: **🪙 {required_coins:,.2f} Coins**")
            if st.button(f"Confirm SELL {order_qty} {unit_name} of {order_asset} (Proceeds: 🪙 {required_coins:,.2f} Coins)", key="btn_confirm_sell", type="primary", use_container_width=True):
                ok, msg = execute_demo_trade(current_user, order_asset, "SELL", order_qty, exec_price)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        # ── Active Holdings & Portfolio Section ──────────────────
        st.markdown("---")
        st.markdown("##### 📊 User Portfolio & Open Positions")
        if holdings:
            pos_table_rows = []
            for h_asset, h_info in holdings.items():
                h_qty = h_info["quantity"]
                h_avg = h_info["avg_buy_price"]
                h_cur = live_market_prices.get(h_asset, 0.0)
                inv_total = h_qty * h_avg
                cur_val = h_qty * h_cur
                h_pnl = cur_val - inv_total
                h_pnl_pct = (h_pnl / inv_total) * 100 if inv_total > 0 else 0.0

                pos_table_rows.append({
                    "Asset": h_asset,
                    "Quantity": f"{h_qty:.4f}",
                    "Avg Buying Price": f"${h_avg:,.2f}",
                    "Current Market Price": f"${h_cur:,.2f}",
                    "Total Investment": f"🪙 {inv_total:,.2f}",
                    "Current Portfolio Value": f"🪙 {cur_val:,.2f}",
                    "Profit / Loss (P&L)": f"{'▲' if h_pnl >= 0 else '▼'} 🪙 {abs(h_pnl):,.2f} ({h_pnl_pct:+.2f}%)",
                })
            st.dataframe(pd.DataFrame(pos_table_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No open positions in your portfolio. Use the order terminal above to buy Gold, Silver, or USD/INR.")

        # ── Transaction History & Reset ──────────────────────────
        hist_h1, hist_h2 = st.columns([8, 2], vertical_alignment="center")
        with hist_h1:
            st.markdown("##### 📜 Recent Transaction History")
        with hist_h2:
            if st.button("🔄 Reset to 10k Coins", key="btn_reset_coins"):
                reset_demo_account(current_user)
                st.success("Demo account reset to 10,000 Virtual Coins!")
                st.rerun()

        tx_list = get_trade_history(current_user, limit=30)
        if tx_list:
            st.dataframe(pd.DataFrame(tx_list), use_container_width=True, hide_index=True)
        else:
            st.caption("No transactions executed yet.")

        st.markdown('</div>', unsafe_allow_html=True)
    # ──────────────────────────────────────────────────────────
    # TAB: WATCHLIST & ADMIN
    # ──────────────────────────────────────────────────────────
    elif nav_tab == "Watchlist":
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        st.markdown('<div class="content-card-title">⭐ Personalized Watchlist</div>', unsafe_allow_html=True)
        if st.session_state.get("user"):
            st.success(f"Viewing active telemetry for account: **{st.session_state.user}**")
            st.markdown("""
            - **Gold (GC=F):** Real-time monitoring active
            - **Silver (SI=F):** Real-time monitoring active
            - **USD/INR (INR=X):** Real-time monitoring active
            """)
        else:
            st.info("💡 Sign in or create an account using the top-right button to customize your market alert thresholds and asset watchlists.")
        st.markdown('</div>', unsafe_allow_html=True)

    elif nav_tab == "Admin":
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        st.markdown('<div class="content-card-title">🔐 Account & System Administration</div>', unsafe_allow_html=True)
        if st.session_state.get("user"):
            st.success(f"Authenticated as **{st.session_state.user}**")
            if st.button("Log Out of Session", key="admin_logout_btn"):
                st.session_state.user = None
                st.session_state.pop("signup_otp_pending", None)
                st.session_state.pop("login_otp_pending", None)
                st.rerun()
        else:
            st.warning("You are currently using the platform as a guest.")
            if st.button("Open Sign Up / Sign In", key="admin_open_auth"):
                show_auth_dialog()

        st.markdown("---")
        st.markdown("##### 🛡️ Cloudflare, Redis & Email OTP Status")
        auth_status = get_auth_integration_status()
        s_col1, s_col2, s_col3, s_col4 = st.columns(4)
        with s_col1:
            st.metric(
                "Cloudflare Turnstile",
                "Connected" if auth_status["turnstile_configured"] else "Not Configured",
            )
        with s_col2:
            st.metric(
                "Cloudflare Worker",
                "Connected" if auth_status["worker_configured"] else "Not Configured",
            )
        with s_col3:
            mode_labels = {
                "cloudflare_worker": "Cloudflare Worker",
                "smtp": "SMTP Email",
                "dev_preview": "Dev Preview",
            }
            st.metric(
                "Email OTP Delivery",
                mode_labels.get(auth_status["email_delivery_mode"], "Dev Preview"),
            )
        with s_col4:
            redis_label = (
                "Connected"
                if auth_status.get("redis_connected")
                else ("Unreachable" if auth_status.get("redis_configured") else "SQLite Fallback")
            )
            st.metric("Redis Cache & OTP", redis_label)

        if auth_status["worker_configured"]:
            if st.button("Test Cloudflare Worker Connection", key="test_cf_worker_btn"):
                w_ok, w_msg = check_cloudflare_worker_health()
                if w_ok:
                    st.success(w_msg)
                else:
                    st.error(w_msg)
        else:
            st.caption(
                "Configure `CLOUDFLARE_TURNSTILE_SITE_KEY`, `CLOUDFLARE_TURNSTILE_SECRET_KEY`, "
                "`CLOUDFLARE_AUTH_WORKER_URL`, or `SMTP_USER` / `SMTP_PASSWORD` in `.env` "
                "(see `.env.example` and `cloudflare/auth-worker/README.md`)."
            )
        st.markdown('</div>', unsafe_allow_html=True)

    elif nav_tab in ["Forecast", "Compare"]:
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        st.markdown('<div class="content-card-title">🤖 Predictive Machine Learning Engine</div>', unsafe_allow_html=True)
        st.markdown('<div class="content-card-subtitle">Out-of-sample chronological evaluation (Linear Regression, Random Forest, ARIMA)</div>', unsafe_allow_html=True)

        fc_col1, fc_col2, fc_col3 = st.columns([3, 3, 4])
        with fc_col1:
            asset_choice = st.selectbox("Select Asset for Forecast", ["Gold", "Silver", "USD/INR"], index=0)
        with fc_col2:
            horizon_choice = st.select_slider("Forecast Horizon (Business Days)", options=[7, 15, 30], value=15)
        with fc_col3:
            model_selection = st.selectbox("Algorithm", ["Auto-best (Recommended)"] + AVAILABLE_MODELS, index=0)

        active_data = datasets[asset_choice]
        X, y = build_feature_matrix(active_data)
        X_train, X_test, y_train, y_test = time_based_split(X, y, TEST_SPLIT_RATIO)
        close_train = active_data["Close"].loc[y_train.index]

        # Train models
        results = get_cached_models(X_train, X_test, y_train, y_test, close_train)
        eval_df = evaluate_all_models(results, y_test)
        best_model = pick_best_model(eval_df, "RMSE")

        # Display Comparison Table
        st.markdown("##### 📋 Out-of-Sample Performance Comparison")
        st.dataframe(highlight_best(eval_df, "RMSE"), use_container_width=True, hide_index=True)
        st.success(f"🏆 Top Performing Estimator: **{best_model}** (Minimizes Out-of-Sample RMSE)")

        # Future Forecast Generation
        chosen_m = best_model if "Auto-best" in model_selection else model_selection
        if chosen_m in results and "model" in results[chosen_m]:
            model_obj = results[chosen_m]["model"]
            if chosen_m == "ARIMA" and _HAS_ARIMA:
                future_df = forecast_arima_future(model_obj, horizon_choice)
            else:
                future_df = forecast_future_ml(model_obj, active_data, horizon_choice, build_feature_matrix)

            # Plot Forecast
            fig_fc = go.Figure()
            tail = active_data["Close"].iloc[-60:]
            fig_fc.add_trace(go.Scatter(x=tail.index, y=tail.values, mode="lines", name="Historical", line=dict(color="#0F172A", width=2)))
            fig_fc.add_trace(go.Scatter(x=pd.to_datetime(future_df["Date"]), y=future_df["Forecast"], mode="lines+markers", name=f"Forecast ({chosen_m})", line=dict(color="#059669", width=2, dash="dash")))

            fig_fc.update_layout(
                height=380,
                paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                font=dict(family="Plus Jakarta Sans, sans-serif"),
                xaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
                yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title="Price"),
                margin=dict(l=40, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_fc, use_container_width=True)

            # CSV Download
            st.download_button(
                "📥 Download Multi-Step Forecast (CSV)",
                data=future_df.to_csv(index=False),
                file_name=f"{asset_choice.lower()}_forecast_{horizon_choice}d.csv",
                mime="text/csv",
            )

        st.markdown('</div>', unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────────
    # TAB: CORRELATION & MACRO DYNAMICS
    # ──────────────────────────────────────────────────────────
    elif nav_tab == "Correlation":
        st.markdown('<div class="content-card">', unsafe_allow_html=True)
        st.markdown('<div class="content-card-title">🔗 Cross-Asset Macro Correlation</div>', unsafe_allow_html=True)
        st.markdown('<div class="content-card-subtitle">Pearson alignment, 30-day rolling correlation, and historical Gold/Silver ratio</div>', unsafe_allow_html=True)

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("##### Correlation Matrix")
            corr = correlation_matrix(datasets)
            fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="Blues", aspect="auto")
            fig_corr.update_layout(height=320, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig_corr, use_container_width=True)

        with col_c2:
            st.markdown("##### Gold / Silver Ratio (Au / Ag)")
            gs_ratio = gold_silver_ratio(datasets)
            if gs_ratio is not None:
                fig_gs = go.Figure()
                fig_gs.add_trace(go.Scatter(x=gs_ratio.index, y=gs_ratio.values, mode="lines", line=dict(color="#C59B27", width=2), name="Ratio"))
                fig_gs.add_hline(y=80, line_dash="dash", line_color="#DC2626", annotation_text="Silver Undervalued (>80)")
                fig_gs.add_hline(y=50, line_dash="dash", line_color="#059669", annotation_text="Gold Undervalued (<50)")
                fig_gs.update_layout(height=320, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", margin=dict(l=40, r=20, t=20, b=20))
                st.plotly_chart(fig_gs, use_container_width=True)

        # Plain English Insights
        st.markdown("##### 💡 Quantitative Insights")
        insights = generate_insights(datasets)
        for ins in insights:
            st.markdown(f"• {ins}")

        st.markdown('</div>', unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────────
    # Footer
    # ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="saas-footer">
        <div><strong>MarketTrend Forecaster</strong> — Built for Indian students, academic researchers, and retail savers.</div>
        <div>Data: MCX & RBI Ref Feeds &nbsp;|&nbsp; Methodology: ARIMA / Random Forest &nbsp;|&nbsp; License: MIT Academic</div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

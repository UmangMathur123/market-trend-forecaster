"""
utils/signals.py
================
Rule-based signal engine that produces a **Bullish / Bearish / Neutral**
verdict for any asset.

How it works
------------
1. Each *rule* examines one technical indicator and returns a score
   between −1 (strongly bearish) and +1 (strongly bullish).
2. Each rule has a configurable weight (defined in ``config.SIGNAL_WEIGHTS``).
3. The **final score** is the weighted average of all individual scores.
4. The final score is compared against thresholds to produce the verdict:
   - score ≥ +0.25  →  🟢 **Bullish**
   - score ≤ −0.25  →  🔴 **Bearish**
   - otherwise       →  🟡 **Neutral**

Every rule also returns a plain-English *reason* string so the student
can explain the signal in a viva.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# ── project imports ──────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    SMA_SHORT,
    SMA_LONG,
    RSI_OVERBOUGHT,
    RSI_OVERSOLD,
    SIGNAL_WEIGHTS,
    BULLISH_THRESHOLD,
    BEARISH_THRESHOLD,
)


# ──────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────

@dataclass
class RuleResult:
    """Result of a single signal rule."""
    name: str           # e.g. "SMA Crossover"
    score: float        # −1 to +1
    weight: float       # from config
    reason: str         # plain-English explanation
    emoji: str = ""     # visual indicator


@dataclass
class SignalVerdict:
    """Aggregated signal across all rules."""
    signal: str                           # "Bullish", "Bearish", or "Neutral"
    final_score: float                    # weighted average (−1 to +1)
    color: str                            # hex colour for the UI badge
    emoji: str                            # 🟢 / 🔴 / 🟡
    rules: list[RuleResult] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────
# Individual Rules
# ──────────────────────────────────────────────────────────────

def _rule_sma_crossover(df: pd.DataFrame) -> RuleResult:
    """
    SMA Crossover Rule
    ------------------
    - SMA_20 > SMA_50  →  Bullish (short-term trend above long-term).
    - SMA_20 < SMA_50  →  Bearish (short-term trend below long-term).
    - Close proximity  →  Neutral (within 0.5 %).

    This is one of the most widely-used trend-following signals.
    """
    sma_short_col = f"SMA_{SMA_SHORT}"
    sma_long_col = f"SMA_{SMA_LONG}"

    if sma_short_col not in df.columns or sma_long_col not in df.columns:
        return RuleResult("SMA Crossover", 0.0, SIGNAL_WEIGHTS["sma_crossover"],
                          "SMA data not available.", "⚪")

    sma_short = df[sma_short_col].iloc[-1]
    sma_long = df[sma_long_col].iloc[-1]

    # Percentage gap
    gap_pct = (sma_short - sma_long) / sma_long * 100 if sma_long != 0 else 0

    if gap_pct > 0.5:
        score = min(gap_pct / 5, 1.0)   # scale: 0.5 %→0.1,  5 %→1.0
        reason = (
            f"SMA-{SMA_SHORT} ({sma_short:.2f}) is **above** SMA-{SMA_LONG} "
            f"({sma_long:.2f}) by {gap_pct:.1f}% — bullish crossover."
        )
        emoji = "🟢"
    elif gap_pct < -0.5:
        score = max(gap_pct / 5, -1.0)
        reason = (
            f"SMA-{SMA_SHORT} ({sma_short:.2f}) is **below** SMA-{SMA_LONG} "
            f"({sma_long:.2f}) by {abs(gap_pct):.1f}% — bearish crossover."
        )
        emoji = "🔴"
    else:
        score = 0.0
        reason = (
            f"SMA-{SMA_SHORT} and SMA-{SMA_LONG} are very close "
            f"(gap {gap_pct:+.2f}%) — no clear trend."
        )
        emoji = "🟡"

    return RuleResult("SMA Crossover", score, SIGNAL_WEIGHTS["sma_crossover"],
                      reason, emoji)


def _rule_rsi(df: pd.DataFrame) -> RuleResult:
    """
    RSI Rule
    --------
    - RSI > 70  →  Overbought (potential reversal down).
    - RSI < 30  →  Oversold   (potential reversal up).
    - 30–70     →  Neutral.
    """
    if "RSI" not in df.columns:
        return RuleResult("RSI", 0.0, SIGNAL_WEIGHTS["rsi"],
                          "RSI data not available.", "⚪")

    rsi = df["RSI"].iloc[-1]

    if rsi >= RSI_OVERBOUGHT:
        # Overbought → bearish (price may fall)
        score = -min((rsi - RSI_OVERBOUGHT) / 30, 1.0)
        reason = f"RSI is **{rsi:.1f}** (overbought > {RSI_OVERBOUGHT}) — price may pull back."
        emoji = "🔴"
    elif rsi <= RSI_OVERSOLD:
        # Oversold → bullish (price may rise)
        score = min((RSI_OVERSOLD - rsi) / 30, 1.0)
        reason = f"RSI is **{rsi:.1f}** (oversold < {RSI_OVERSOLD}) — price may bounce up."
        emoji = "🟢"
    else:
        # Neutral — slight bias towards the direction
        score = (rsi - 50) / 100  # range: −0.2 to +0.2
        reason = f"RSI is **{rsi:.1f}** — in the neutral zone ({RSI_OVERSOLD}–{RSI_OVERBOUGHT})."
        emoji = "🟡"

    return RuleResult("RSI", score, SIGNAL_WEIGHTS["rsi"], reason, emoji)


def _rule_macd(df: pd.DataFrame) -> RuleResult:
    """
    MACD Histogram Rule
    --------------------
    - Histogram > 0  →  Bullish momentum.
    - Histogram < 0  →  Bearish momentum.
    - Histogram crossing zero is especially significant.
    """
    if "MACD_Hist" not in df.columns:
        return RuleResult("MACD", 0.0, SIGNAL_WEIGHTS["macd"],
                          "MACD data not available.", "⚪")

    hist = df["MACD_Hist"].iloc[-1]
    macd_val = df["MACD"].iloc[-1] if "MACD" in df.columns else 0
    signal_val = df["MACD_Signal"].iloc[-1] if "MACD_Signal" in df.columns else 0

    # Check for recent crossover (last 3 bars)
    recent_hist = df["MACD_Hist"].iloc[-3:]
    crossed_up = (recent_hist.iloc[0] < 0) and (recent_hist.iloc[-1] > 0)
    crossed_down = (recent_hist.iloc[0] > 0) and (recent_hist.iloc[-1] < 0)

    if hist > 0:
        score = min(hist / (abs(macd_val) + 1e-8), 1.0)
        score = min(score, 1.0)
        cross_note = " **Recent bullish crossover!**" if crossed_up else ""
        reason = (
            f"MACD histogram is **positive** ({hist:.4f}) — "
            f"bullish momentum.{cross_note}"
        )
        emoji = "🟢"
    elif hist < 0:
        score = max(hist / (abs(macd_val) + 1e-8), -1.0)
        score = max(score, -1.0)
        cross_note = " **Recent bearish crossover!**" if crossed_down else ""
        reason = (
            f"MACD histogram is **negative** ({hist:.4f}) — "
            f"bearish momentum.{cross_note}"
        )
        emoji = "🔴"
    else:
        score = 0.0
        reason = "MACD histogram is at zero — no clear momentum."
        emoji = "🟡"

    return RuleResult("MACD", score, SIGNAL_WEIGHTS["macd"], reason, emoji)


def _rule_bollinger(df: pd.DataFrame) -> RuleResult:
    """
    Bollinger Band Rule
    --------------------
    - Price near/above upper band → overbought.
    - Price near/below lower band → oversold.
    - Price near middle band → neutral.
    """
    for col in ("Close", "BB_Upper", "BB_Lower", "BB_Mid"):
        if col not in df.columns:
            return RuleResult("Bollinger Bands", 0.0, SIGNAL_WEIGHTS["bollinger"],
                              "Bollinger Band data not available.", "⚪")

    close = df["Close"].iloc[-1]
    upper = df["BB_Upper"].iloc[-1]
    lower = df["BB_Lower"].iloc[-1]
    mid = df["BB_Mid"].iloc[-1]
    band_width = upper - lower if upper != lower else 1

    # Position within the band: 0 = lower, 1 = upper
    position = (close - lower) / band_width

    if position >= 0.9:
        score = -min((position - 0.5) * 2, 1.0)
        reason = (
            f"Price ({close:.2f}) is near the **upper** Bollinger Band "
            f"({upper:.2f}) — potentially overbought."
        )
        emoji = "🔴"
    elif position <= 0.1:
        score = min((0.5 - position) * 2, 1.0)
        reason = (
            f"Price ({close:.2f}) is near the **lower** Bollinger Band "
            f"({lower:.2f}) — potentially oversold."
        )
        emoji = "🟢"
    else:
        score = (position - 0.5) * 0.4  # mild directional bias
        reason = (
            f"Price ({close:.2f}) is within the Bollinger Bands "
            f"({lower:.2f}–{upper:.2f}) — normal range."
        )
        emoji = "🟡"

    return RuleResult("Bollinger Bands", score, SIGNAL_WEIGHTS["bollinger"],
                      reason, emoji)


def _rule_forecast_direction(
    forecast_df: Optional[pd.DataFrame],
    current_price: float,
) -> RuleResult:
    """
    Forecast Direction Rule
    -----------------------
    If the ML forecast for the chosen horizon predicts a price *higher*
    than today → bullish.  *Lower* → bearish.
    """
    if forecast_df is None or forecast_df.empty or "Forecast" not in forecast_df.columns:
        return RuleResult("Forecast Direction", 0.0, SIGNAL_WEIGHTS["forecast_dir"],
                          "No forecast data available.", "⚪")

    future_price = forecast_df["Forecast"].iloc[-1]
    change_pct = (future_price - current_price) / current_price * 100

    if change_pct > 0.5:
        score = min(change_pct / 10, 1.0)
        reason = (
            f"Model forecasts price at **{future_price:.2f}** "
            f"({change_pct:+.1f}% from current {current_price:.2f}) — bullish outlook."
        )
        emoji = "🟢"
    elif change_pct < -0.5:
        score = max(change_pct / 10, -1.0)
        reason = (
            f"Model forecasts price at **{future_price:.2f}** "
            f"({change_pct:+.1f}% from current {current_price:.2f}) — bearish outlook."
        )
        emoji = "🔴"
    else:
        score = 0.0
        reason = (
            f"Model forecasts price at **{future_price:.2f}** "
            f"({change_pct:+.1f}%) — roughly flat, neutral outlook."
        )
        emoji = "🟡"

    return RuleResult("Forecast Direction", score, SIGNAL_WEIGHTS["forecast_dir"],
                      reason, emoji)


# ──────────────────────────────────────────────────────────────
# Aggregator
# ──────────────────────────────────────────────────────────────

def compute_signal(
    df: pd.DataFrame,
    forecast_df: Optional[pd.DataFrame] = None,
) -> SignalVerdict:
    """
    Run all signal rules and produce a final Bullish / Bearish / Neutral verdict.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned OHLCV DataFrame **with indicators already added**.
    forecast_df : pd.DataFrame, optional
        Future forecast DataFrame (must have a ``"Forecast"`` column).

    Returns
    -------
    SignalVerdict
        Contains the signal label, score, colour, and per-rule explanations.
    """
    if df.empty:
        return SignalVerdict(
            signal="Neutral",
            final_score=0.0,
            color="#FFC107",
            emoji="🟡",
            rules=[],
        )

    current_price = df["Close"].iloc[-1]

    # Collect individual rule results
    rules: list[RuleResult] = [
        _rule_sma_crossover(df),
        _rule_rsi(df),
        _rule_macd(df),
        _rule_bollinger(df),
        _rule_forecast_direction(forecast_df, current_price),
    ]

    # Weighted average score
    total_weight = sum(r.weight for r in rules)
    if total_weight == 0:
        final_score = 0.0
    else:
        final_score = sum(r.score * r.weight for r in rules) / total_weight

    # Clamp to [−1, +1]
    final_score = max(-1.0, min(1.0, final_score))

    # Determine verdict
    if final_score >= BULLISH_THRESHOLD:
        signal = "Bullish"
        color = "#00C853"
        emoji = "🟢"
    elif final_score <= BEARISH_THRESHOLD:
        signal = "Bearish"
        color = "#FF1744"
        emoji = "🔴"
    else:
        signal = "Neutral"
        color = "#FFC107"
        emoji = "🟡"

    return SignalVerdict(
        signal=signal,
        final_score=round(final_score, 4),
        color=color,
        emoji=emoji,
        rules=rules,
    )

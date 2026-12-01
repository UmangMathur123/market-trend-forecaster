"""
trading.py
==========
Paper / Demo Trading Simulation Engine for Market Trend Forecaster.
Features:
- Demo account registration with an automatic 10,000 Virtual Coins reward.
- Robust SQLite storage for coin balance, asset holdings, and trade history.
- Concurrency and transaction-safe Buy & Sell order execution.
- Real-time / simulated dynamic Candlestick data generator (OHLCV) with multi-timeframe support
  (1m, 5m, 15m, 1h, 1d) and continuous tick movements.
"""

from __future__ import annotations

import datetime as dt
import math
import random
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import DATA_DIR
from utils.auth import DB_PATH

INITIAL_DEMO_COINS = 10_000.0  # Exactly 10,000 Virtual Coins reward for practice trading


def init_trading_db() -> None:
    """Initialize portfolio and transaction tables in the SQLite database."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    with conn:
        # User portfolio balance with coin tracking & reward flag
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS demo_portfolios (
                email TEXT PRIMARY KEY,
                coin_balance REAL NOT NULL,
                initial_reward_credited INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # Check if legacy table had cash_balance column; migrate if needed
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(demo_portfolios);")
        columns = [col[1] for col in cursor.fetchall()]
        if "coin_balance" not in columns and "cash_balance" in columns:
            cursor.execute("ALTER TABLE demo_portfolios ADD COLUMN coin_balance REAL NOT NULL DEFAULT 10000.0")
        if "initial_reward_credited" not in columns:
            cursor.execute("ALTER TABLE demo_portfolios ADD COLUMN initial_reward_credited INTEGER NOT NULL DEFAULT 1")

        # Current holdings
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS demo_holdings (
                email TEXT NOT NULL,
                asset TEXT NOT NULL,
                quantity REAL NOT NULL,
                avg_buy_price REAL NOT NULL,
                PRIMARY KEY (email, asset)
            )
            """
        )
        # Order history
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS demo_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL,
                asset TEXT NOT NULL,
                trade_type TEXT NOT NULL, -- 'BUY' or 'SELL'
                quantity REAL NOT NULL,
                execution_price REAL NOT NULL,
                total_amount REAL NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
    conn.close()


def get_demo_account(email: str) -> Dict[str, Any]:
    """
    Retrieve demo portfolio details or initialize a new demo account with
    an automatic initial credit of 10,000 virtual coins (credited once).
    """
    init_trading_db()
    email = email.strip().lower()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT coin_balance, initial_reward_credited FROM demo_portfolios WHERE email = ?",
        (email,),
    )
    row = cursor.fetchone()

    if not row:
        # Create new demo account with 10,000 Coins reward
        coin_balance = INITIAL_DEMO_COINS
        cursor.execute(
            """
            INSERT INTO demo_portfolios (email, coin_balance, initial_reward_credited)
            VALUES (?, ?, 1)
            """,
            (email, coin_balance),
        )
        conn.commit()
    else:
        coin_balance = float(row[0]) if row[0] is not None else INITIAL_DEMO_COINS

    # Fetch holdings
    cursor.execute(
        "SELECT asset, quantity, avg_buy_price FROM demo_holdings WHERE email = ? AND quantity > 0.000001",
        (email,),
    )
    holdings = {
        row[0]: {"quantity": float(row[1]), "avg_buy_price": float(row[2])}
        for row in cursor.fetchall()
    }

    conn.close()
    return {
        "email": email,
        "coin_balance": coin_balance,
        "holdings": holdings,
    }


def reset_demo_account(email: str) -> Tuple[bool, str]:
    """Reset a demo account back to the default 10,000 Virtual Coins balance."""
    init_trading_db()
    email = email.strip().lower()
    conn = sqlite3.connect(DB_PATH)
    with conn:
        conn.execute(
            "UPDATE demo_portfolios SET coin_balance = ? WHERE email = ?",
            (INITIAL_DEMO_COINS, email),
        )
        conn.execute("DELETE FROM demo_holdings WHERE email = ?", (email,))
        conn.execute("DELETE FROM demo_trades WHERE email = ?", (email,))
    conn.close()
    return True, "Demo account reset to 10,000 Virtual Coins."


def execute_demo_trade(
    email: str,
    asset: str,
    trade_type: str,
    quantity: float,
    current_price: float,
) -> Tuple[bool, str]:
    """
    Execute a Buy or Sell order in the demo practice account using Virtual Coins.
    Uses atomic SQLite database transactions to ensure consistency and prevent race conditions.
    Returns (success, message).
    """
    init_trading_db()
    email = email.strip().lower()
    trade_type = trade_type.upper()
    quantity = float(quantity)
    current_price = float(current_price)

    if quantity <= 0:
        return False, "Quantity must be greater than zero."
    if current_price <= 0:
        return False, "Current market price is invalid."
    if trade_type not in ["BUY", "SELL"]:
        return False, "Trade type must be BUY or SELL."

    total_coins_required = round(quantity * current_price, 2)

    conn = sqlite3.connect(DB_PATH, isolation_level="EXCLUSIVE")
    cursor = conn.cursor()

    try:
        # Lock and read user record
        cursor.execute(
            "SELECT coin_balance FROM demo_portfolios WHERE email = ?",
            (email,),
        )
        row = cursor.fetchone()
        if not row:
            # Initialize with 10,000 coins if not present
            cursor.execute(
                "INSERT INTO demo_portfolios (email, coin_balance, initial_reward_credited) VALUES (?, ?, 1)",
                (email, INITIAL_DEMO_COINS),
            )
            coin_balance = INITIAL_DEMO_COINS
        else:
            coin_balance = float(row[0])

        # Fetch current holding for this asset
        cursor.execute(
            "SELECT quantity, avg_buy_price FROM demo_holdings WHERE email = ? AND asset = ?",
            (email, asset),
        )
        holding_row = cursor.fetchone()
        current_holding_qty = float(holding_row[0]) if holding_row else 0.0
        current_avg_price = float(holding_row[1]) if holding_row else 0.0

        if trade_type == "BUY":
            if total_coins_required > coin_balance:
                conn.rollback()
                conn.close()
                return (
                    False,
                    f"Insufficient Virtual Coins! Required: 🪙 {total_coins_required:,.2f} Coins, Available: 🪙 {coin_balance:,.2f} Coins",
                )

            # Deduct coins
            new_balance = coin_balance - total_coins_required
            cursor.execute(
                "UPDATE demo_portfolios SET coin_balance = ? WHERE email = ?",
                (new_balance, email),
            )

            # Update holding quantity and weighted average purchase price
            new_qty = current_holding_qty + quantity
            if current_holding_qty > 0:
                new_avg_price = ((current_holding_qty * current_avg_price) + total_coins_required) / new_qty
            else:
                new_avg_price = current_price

            if holding_row:
                cursor.execute(
                    "UPDATE demo_holdings SET quantity = ?, avg_buy_price = ? WHERE email = ? AND asset = ?",
                    (new_qty, new_avg_price, email, asset),
                )
            else:
                cursor.execute(
                    "INSERT INTO demo_holdings (email, asset, quantity, avg_buy_price) VALUES (?, ?, ?, ?)",
                    (email, asset, new_qty, new_avg_price),
                )

            # Log transaction
            cursor.execute(
                """
                INSERT INTO demo_trades (email, asset, trade_type, quantity, execution_price, total_amount)
                VALUES (?, ?, 'BUY', ?, ?, ?)
                """,
                (email, asset, quantity, current_price, total_coins_required),
            )
            conn.commit()
            conn.close()
            return (
                True,
                f"Successfully bought {quantity:.4f} units of {asset} at ${current_price:,.2f} (Total: 🪙 {total_coins_required:,.2f} Coins).",
            )

        elif trade_type == "SELL":
            if quantity > current_holding_qty:
                conn.rollback()
                conn.close()
                return (
                    False,
                    f"Insufficient holdings! You currently own {current_holding_qty:.4f} units of {asset}.",
                )

            # Credit coins
            new_balance = coin_balance + total_coins_required
            cursor.execute(
                "UPDATE demo_portfolios SET coin_balance = ? WHERE email = ?",
                (new_balance, email),
            )

            remaining_qty = current_holding_qty - quantity
            if remaining_qty <= 0.000001:
                cursor.execute(
                    "DELETE FROM demo_holdings WHERE email = ? AND asset = ?",
                    (email, asset),
                )
            else:
                cursor.execute(
                    "UPDATE demo_holdings SET quantity = ? WHERE email = ? AND asset = ?",
                    (remaining_qty, email, asset),
                )

            # Log transaction
            cursor.execute(
                """
                INSERT INTO demo_trades (email, asset, trade_type, quantity, execution_price, total_amount)
                VALUES (?, ?, 'SELL', ?, ?, ?)
                """,
                (email, asset, quantity, current_price, total_coins_required),
            )
            conn.commit()
            conn.close()
            return (
                True,
                f"Successfully sold {quantity:.4f} units of {asset} at ${current_price:,.2f} (Credited: 🪙 {total_coins_required:,.2f} Coins).",
            )

    except Exception as exc:
        conn.rollback()
        conn.close()
        return False, f"Trade execution failed: {exc}"

    conn.close()
    return False, "Unknown trade execution condition."


def get_trade_history(email: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieve past demo trades for the user."""
    init_trading_db()
    email = email.strip().lower()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT asset, trade_type, quantity, execution_price, total_amount, timestamp
        FROM demo_trades
        WHERE email = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (email, limit),
    )
    rows = cursor.fetchall()
    conn.close()

    return [
        {
            "Asset": r[0],
            "Type": r[1],
            "Quantity": f"{r[2]:.4f}",
            "Execution Price": f"${r[3]:,.2f}",
            "Total Value": f"🪙 {r[4]:,.2f} Coins",
            "Date/Time": r[5],
        }
        for r in rows
    ]


# ══════════════════════════════════════════════════════════════
# REAL-TIME CANDLESTICK SIMULATOR & GENERATOR ENGINE
# ══════════════════════════════════════════════════════════════

def generate_candlestick_series(
    asset: str,
    base_close: float,
    timeframe: str = "1m",
    num_candles: int = 60,
    seed_offset: int = 0,
) -> Tuple[pd.DataFrame, float]:
    """
    Generate realistic, continuously evolving multi-timeframe OHLCV candles
    anchored to the asset's real baseline close price.
    Supports intervals: 1m, 5m, 15m, 1h, 1d.
    Returns: (DataFrame with DatetimeIndex, Open, High, Low, Close, Volume), current_live_price
    """
    timeframe_deltas = {
        "1m": dt.timedelta(minutes=1),
        "5m": dt.timedelta(minutes=5),
        "15m": dt.timedelta(minutes=15),
        "1h": dt.timedelta(hours=1),
        "1d": dt.timedelta(days=1),
    }
    interval_delta = timeframe_deltas.get(timeframe, dt.timedelta(minutes=1))

    # Volatility tuned per asset
    volatility = {
        "Gold": 0.0012,     # ~0.12% per candle
        "Silver": 0.0025,   # ~0.25% per candle
        "USD/INR": 0.0006,  # ~0.06% per candle
    }.get(asset, 0.001)

    # Scale volatility by timeframe
    tf_multiplier = {
        "1m": 1.0,
        "5m": 1.8,
        "15m": 2.8,
        "1h": 4.5,
        "1d": 9.0,
    }.get(timeframe, 1.0)
    vol = volatility * tf_multiplier

    now = dt.datetime.now()
    timestamps = [now - interval_delta * (num_candles - 1 - i) for i in range(num_candles)]

    # Generate smooth random walk anchored to base_close
    # We use a deterministic sequence plus a dynamic live tick offset based on current wall clock seconds
    wall_seconds = int(time.time()) + seed_offset
    random_state = np.random.RandomState(abs(hash(asset) % 100000) + (wall_seconds // 60))

    # Generate log returns
    returns = random_state.normal(0.00005, vol, num_candles)
    # The last candle has a live micro-tick based on current second
    micro_tick = math.sin((wall_seconds % 60) * (2 * math.pi / 60)) * (vol * 0.4)
    returns[-1] += micro_tick

    # Cumulative price walk ending near base_close * (1 + micro_tick)
    cum_returns = np.cumprod(1 + returns)
    price_series = base_close * (cum_returns / cum_returns[-1])

    opens = []
    highs = []
    lows = []
    closes = []
    volumes = []

    for i in range(num_candles):
        c = float(price_series[i])
        o = float(price_series[i - 1]) if i > 0 else c * (1 - random_state.uniform(-vol / 2, vol / 2))
        h = max(o, c) * (1 + abs(random_state.normal(0, vol * 0.6)))
        l = min(o, c) * (1 - abs(random_state.normal(0, vol * 0.6)))
        base_vol = 500.0 if asset == "Gold" else (2500.0 if asset == "Silver" else 15000.0)
        v = float(abs(random_state.normal(base_vol, base_vol * 0.4)))

        opens.append(round(o, 2 if asset != "USD/INR" else 4))
        highs.append(round(h, 2 if asset != "USD/INR" else 4))
        lows.append(round(l, 2 if asset != "USD/INR" else 4))
        closes.append(round(c, 2 if asset != "USD/INR" else 4))
        volumes.append(int(v))

    df = pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": volumes,
        },
        index=pd.DatetimeIndex(timestamps),
    )

    current_price = closes[-1]
    return df, current_price

"""
test_trading.py
===============
Unit tests for utils/trading.py paper trading simulation engine with 10,000 Coins reward,
holdings, order transactions, and candlestick generation.
"""

import os
import pytest
from utils.trading import (
    get_demo_account,
    execute_demo_trade,
    get_trade_history,
    reset_demo_account,
    generate_candlestick_series,
    INITIAL_DEMO_COINS,
)
from utils.auth import DB_PATH


@pytest.fixture(autouse=True)
def clean_db():
    if DB_PATH.exists():
        try:
            os.remove(DB_PATH)
        except Exception:
            pass
    yield
    if DB_PATH.exists():
        try:
            os.remove(DB_PATH)
        except Exception:
            pass


def test_demo_account_initialization_with_10000_coins():
    acc = get_demo_account("newtrader@test.com")
    assert acc["email"] == "newtrader@test.com"
    # User gets 10,000 virtual coins upon creation
    assert acc["coin_balance"] == INITIAL_DEMO_COINS
    assert acc["holdings"] == {}


def test_buy_and_sell_with_coins():
    email = "trader@test.com"
    # Initial balance is 10,000 coins
    acc = get_demo_account(email)
    assert acc["coin_balance"] == 10_000.0

    # Buy 2 units of Gold at $2,000 each = 4,000 coins
    ok, msg = execute_demo_trade(email, "Gold", "BUY", 2.0, 2000.0)
    assert ok is True
    assert "bought" in msg.lower()

    acc = get_demo_account(email)
    assert acc["coin_balance"] == 6000.0
    assert "Gold" in acc["holdings"]
    assert acc["holdings"]["Gold"]["quantity"] == 2.0
    assert acc["holdings"]["Gold"]["avg_buy_price"] == 2000.0

    # Attempt to buy more than remaining coins (6,000 coins left, trying to buy 4 units @ $2,000 = 8,000 coins)
    bad_ok, bad_msg = execute_demo_trade(email, "Gold", "BUY", 4.0, 2000.0)
    assert bad_ok is False
    assert "Insufficient Virtual Coins" in bad_msg

    # Sell 1 unit of Gold at $2,200 = credits 2,200 coins
    sell_ok, sell_msg = execute_demo_trade(email, "Gold", "SELL", 1.0, 2200.0)
    assert sell_ok is True
    assert "sold" in sell_msg.lower()

    acc2 = get_demo_account(email)
    assert acc2["coin_balance"] == 6000.0 + 2200.0
    assert acc2["holdings"]["Gold"]["quantity"] == 1.0

    # Oversell check
    oversell_ok, oversell_msg = execute_demo_trade(email, "Gold", "SELL", 5.0, 2200.0)
    assert oversell_ok is False
    assert "Insufficient holdings" in oversell_msg

    # Verify transaction history
    history = get_trade_history(email)
    assert len(history) == 2
    assert history[0]["Type"] == "SELL"
    assert history[1]["Type"] == "BUY"

    # Reset account back to 10,000 Coins
    reset_demo_account(email)
    acc_reset = get_demo_account(email)
    assert acc_reset["coin_balance"] == 10_000.0
    assert acc_reset["holdings"] == {}


def test_candlestick_generation():
    df, cur_p = generate_candlestick_series("Gold", 2400.0, timeframe="5m", num_candles=30)
    assert len(df) == 30
    assert all(col in df.columns for col in ["Open", "High", "Low", "Close", "Volume"])
    assert cur_p > 0
    assert df["High"].max() >= df["Low"].min()

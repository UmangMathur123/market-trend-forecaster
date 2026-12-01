"""
test_redis.py
=============
Unit tests for utils/redis_client.py, Redis-backed Email OTP flows,
and Redis OHLCV market data caching in data/loader.py.
Uses an in-memory fake Redis client so tests run 100% offline.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
from unittest.mock import patch

import pandas as pd
import pytest

from data import loader
from utils import cloudflare_auth, redis_client
from utils.auth import (
    OTP_MAX_ATTEMPTS,
    complete_signup_with_otp,
    get_auth_integration_status,
    initiate_signup_otp,
    request_email_otp,
    verify_email_otp,
)


class _FakePipeline:
    def __init__(self, store: "_FakeRedis"):
        self._store = store
        self._ops: list = []

    def setex(self, key: str, ttl: int, value: str):
        self._ops.append(("setex", key, ttl, value))
        return self

    def execute(self):
        results = []
        for op in self._ops:
            if op[0] == "setex":
                results.append(self._store.setex(op[1], op[2], op[3]))
        return results


class _FakeRedis:
    """Minimal in-memory Redis stub supporting ping, get, setex, ttl, delete, pipeline."""

    def __init__(self):
        self.data: Dict[str, str] = {}
        self.ttls: Dict[str, int] = {}

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> Optional[str]:
        return self.data.get(key)

    def setex(self, key: str, ttl: int, value: str) -> bool:
        self.data[key] = value
        self.ttls[key] = int(ttl)
        return True

    def ttl(self, key: str) -> int:
        if key not in self.data:
            return -2
        return self.ttls.get(key, -1)

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self.data:
                del self.data[key]
                self.ttls.pop(key, None)
                removed += 1
        return removed

    def pipeline(self) -> _FakePipeline:
        return _FakePipeline(self)


@pytest.fixture
def fake_redis(monkeypatch, tmp_path):
    fake = _FakeRedis()
    monkeypatch.setenv("REDIS_URL", "redis://secretpass@localhost:6379/0")
    monkeypatch.setattr(cloudflare_auth, "_load_dotenv_cache", lambda: {})
    monkeypatch.setattr(redis_client, "get_redis_client", lambda: fake)
    # Isolate SQLite users.db to tmp_path for clean user registration tests
    from utils import auth

    test_db = tmp_path / "users_redis_test.db"
    monkeypatch.setattr(auth, "DB_PATH", test_db)
    monkeypatch.setattr(auth, "DATA_DIR", tmp_path)
    return fake


def test_redis_status_masks_password(fake_redis, monkeypatch):
    status = redis_client.get_redis_status()
    assert status["configured"] is True
    assert status["connected"] is True
    assert "secretpass" not in status["url"]
    assert "***@" in status["url"]

    monkeypatch.setenv("REDIS_URL", "redis://default:secretpass@localhost:6379/0")
    status2 = redis_client.get_redis_status()
    assert "secretpass" not in status2["url"]
    assert "default:***@" in status2["url"]

    integration = get_auth_integration_status()
    assert integration["redis_configured"] is True
    assert integration["redis_connected"] is True


def test_redis_otp_signup_cooldown_and_max_attempts(fake_redis):
    res = initiate_signup_otp("redisuser@fintech.com", "pass1234", "pass1234")
    assert res["ok"] is True
    otp_code = res["dev_otp"]
    assert otp_code and len(otp_code) == 6

    # Verify key was written to Redis
    assert "markettrend:otp:signup:redisuser@fintech.com" in fake_redis.data
    assert "markettrend:otp_cooldown:signup:redisuser@fintech.com" in fake_redis.data

    # Cooldown blocks immediate second OTP request
    cd = request_email_otp("redisuser@fintech.com", "signup")
    assert cd["ok"] is False
    assert "wait" in cd["message"].lower()

    # Complete signup with valid OTP deletes OTP key from Redis
    ok, msg = complete_signup_with_otp("redisuser@fintech.com", "pass1234", otp_code)
    assert ok is True
    assert "successfully" in msg
    assert "markettrend:otp:signup:redisuser@fintech.com" not in fake_redis.data

    # Test max attempts lockout in Redis
    res2 = initiate_signup_otp("lockout@fintech.com", "pass1234", "pass1234")
    assert res2["ok"] is True
    wrong = "000000" if res2["dev_otp"] != "000000" else "111111"
    for _ in range(OTP_MAX_ATTEMPTS):
        v_ok, v_msg = verify_email_otp("lockout@fintech.com", "signup", wrong)
        assert v_ok is False
    assert "maximum attempts" in v_msg.lower()
    assert "markettrend:otp:signup:lockout@fintech.com" not in fake_redis.data


def test_redis_market_dataframe_cache_roundtrip(fake_redis, sample_ohlcv_df):
    ok = redis_client.set_cached_market_df("Gold", 365, sample_ohlcv_df, ttl_seconds=120)
    assert ok is True

    cached = redis_client.get_cached_market_df("Gold", 365)
    assert cached is not None
    assert isinstance(cached.index, pd.DatetimeIndex)
    assert list(cached.columns) == list(sample_ohlcv_df.columns)
    assert len(cached) == len(sample_ohlcv_df)

    # load_data should hit Redis cache without calling _fetch_yfinance
    with patch.object(loader, "_fetch_yfinance") as mock_yf:
        loaded = loader.load_data("Gold", lookback_days=365, force_sample=False)
    mock_yf.assert_not_called()
    assert loaded.attrs["from_redis_cache"] is True
    assert loaded.attrs["used_fallback"] is False

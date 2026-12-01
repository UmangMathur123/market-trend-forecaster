"""
redis_client.py
===============
Optional Redis client for MarketTrend Forecaster.

Provides:
- Connection management via REDIS_URL (with graceful fallback if Redis is down/unconfigured)
- Auto-expiring OTP storage and resend cooldown tracking
- Shared OHLCV DataFrame caching across Streamlit sessions and container restarts
"""

from __future__ import annotations

import io
import json
from typing import Any, Dict, Optional
from urllib.parse import urlparse, urlunparse

import pandas as pd

from config import CACHE_TTL_SECONDS
from utils.cloudflare_auth import get_setting

try:
    import redis  # type: ignore

    _HAS_REDIS = True
except ImportError:
    redis = None  # type: ignore
    _HAS_REDIS = False


def _mask_redis_url(url: str) -> str:
    """Mask credentials in REDIS_URL for safe UI display."""
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        if parsed.password or parsed.username:
            netloc = parsed.hostname or ""
            if parsed.port:
                netloc = f"{netloc}:{parsed.port}"
            if parsed.password:
                user_part = f"{parsed.username}:***@" if parsed.username else ":***@"
            else:
                user_part = "***@"
            return urlunparse(parsed._replace(netloc=f"{user_part}{netloc}"))
        return url
    except Exception:
        return "redis://***"


def get_redis_url() -> str:
    """Return configured REDIS_URL or empty string if not set."""
    return get_setting("REDIS_URL")


def get_redis_client() -> Optional[Any]:
    """
    Create and ping a Redis client from REDIS_URL.
    Returns None if Redis is not configured, library is missing, or server is unreachable.
    """
    redis_url = get_redis_url()
    if not redis_url or not _HAS_REDIS:
        return None
    try:
        client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()
        return client
    except Exception:
        return None


def get_redis_status() -> Dict[str, Any]:
    """Return current Redis configuration and connectivity status."""
    redis_url = get_redis_url()
    configured = bool(redis_url)
    if not configured:
        return {
            "configured": False,
            "connected": False,
            "url": "",
            "message": "REDIS_URL not configured (using SQLite & in-memory cache).",
        }
    if not _HAS_REDIS:
        return {
            "configured": True,
            "connected": False,
            "url": _mask_redis_url(redis_url),
            "message": "Python 'redis' package is not installed.",
        }
    client = get_redis_client()
    if client is None:
        return {
            "configured": True,
            "connected": False,
            "url": _mask_redis_url(redis_url),
            "message": "Redis configured but unreachable (using SQLite fallback).",
        }
    return {
        "configured": True,
        "connected": True,
        "url": _mask_redis_url(redis_url),
        "message": "Redis connected and healthy.",
    }


# ── OTP Storage Helpers ───────────────────────────────────────

def _otp_key(purpose: str, email: str) -> str:
    return f"markettrend:otp:{purpose}:{email}"


def _cooldown_key(purpose: str, email: str) -> str:
    return f"markettrend:otp_cooldown:{purpose}:{email}"


def check_otp_cooldown_in_redis(email: str, purpose: str) -> Optional[int]:
    """Return remaining cooldown seconds if active in Redis, else None."""
    client = get_redis_client()
    if client is None:
        return None
    try:
        ttl = client.ttl(_cooldown_key(purpose, email))
        if isinstance(ttl, int) and ttl > 0:
            return ttl
        return None
    except Exception:
        return None


def store_otp_in_redis(
    email: str,
    purpose: str,
    otp_hash: str,
    salt: str,
    ttl_seconds: int,
    cooldown_seconds: int,
    created_at: float,
) -> bool:
    """Store hashed OTP and cooldown marker in Redis with TTL."""
    client = get_redis_client()
    if client is None:
        return False
    payload = json.dumps(
        {
            "otp_hash": otp_hash,
            "salt": salt,
            "attempts": 0,
            "created_at": created_at,
        }
    )
    try:
        pipe = client.pipeline()
        pipe.setex(_otp_key(purpose, email), ttl_seconds, payload)
        pipe.setex(_cooldown_key(purpose, email), cooldown_seconds, "1")
        pipe.execute()
        return True
    except Exception:
        return False


def get_otp_from_redis(email: str, purpose: str) -> Optional[Dict[str, Any]]:
    """Fetch active OTP payload from Redis, or None if missing/unavailable."""
    client = get_redis_client()
    if client is None:
        return None
    try:
        raw = client.get(_otp_key(purpose, email))
        if not raw:
            return None
        return json.loads(raw)
    except Exception:
        return None


def update_otp_attempts_in_redis(email: str, purpose: str, attempts: int) -> bool:
    """Update attempt counter on an active Redis OTP while preserving its TTL."""
    client = get_redis_client()
    if client is None:
        return False
    key = _otp_key(purpose, email)
    try:
        raw = client.get(key)
        if not raw:
            return False
        data = json.loads(raw)
        data["attempts"] = attempts
        ttl = client.ttl(key)
        if isinstance(ttl, int) and ttl > 0:
            client.setex(key, ttl, json.dumps(data))
            return True
        return False
    except Exception:
        return False


def delete_otp_in_redis(email: str, purpose: str) -> bool:
    """Delete an OTP entry from Redis."""
    client = get_redis_client()
    if client is None:
        return False
    try:
        client.delete(_otp_key(purpose, email))
        return True
    except Exception:
        return False


# ── Market Data Cache Helpers ─────────────────────────────────

def _market_key(asset_name: str, lookback_days: int) -> str:
    safe_asset = asset_name.lower().replace("/", "_").replace(" ", "_")
    return f"markettrend:ohlcv:{safe_asset}:{lookback_days}"


def get_cached_market_df(asset_name: str, lookback_days: int) -> Optional[pd.DataFrame]:
    """Retrieve a cached OHLCV DataFrame from Redis if available."""
    client = get_redis_client()
    if client is None:
        return None
    try:
        raw = client.get(_market_key(asset_name, lookback_days))
        if not raw:
            return None
        df = pd.read_json(io.StringIO(raw), orient="split")
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df.index.name = "Date"
        return df.sort_index()
    except Exception:
        return None


def set_cached_market_df(
    asset_name: str,
    lookback_days: int,
    df: pd.DataFrame,
    ttl_seconds: int = CACHE_TTL_SECONDS,
) -> bool:
    """Cache an OHLCV DataFrame in Redis as JSON."""
    if df is None or df.empty:
        return False
    client = get_redis_client()
    if client is None:
        return False
    try:
        payload = df.to_json(orient="split", date_format="iso")
        client.setex(_market_key(asset_name, lookback_days), ttl_seconds, payload)
        return True
    except Exception:
        return False

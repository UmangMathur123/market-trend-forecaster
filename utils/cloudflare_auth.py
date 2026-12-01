"""
cloudflare_auth.py
==================
Cloudflare Turnstile verification and Cloudflare Worker auth/email relay
integration for MarketTrend Forecaster.

Supports loading configuration from:
1. Environment variables (os.environ)
2. Local .env file (gold_silver_inr_forecast/.env or repo root .env)
3. Streamlit secrets (.streamlit/secrets.toml)
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from config import PROJECT_ROOT

TURNSTILE_VERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"


def _parse_dotenv_file(path: Path) -> Dict[str, str]:
    """Parse key=value pairs from a .env file without external dependencies."""
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            if key:
                values[key] = val
    except OSError:
        return values
    return values


def _load_dotenv_cache() -> Dict[str, str]:
    """Load merged .env values from repo root and app directory."""
    merged: Dict[str, str] = {}
    for candidate in (PROJECT_ROOT.parent / ".env", PROJECT_ROOT / ".env"):
        merged.update(_parse_dotenv_file(candidate))
    return merged


def get_setting(key: str, default: str = "") -> str:
    """
    Read a configuration setting from environment variables, .env files,
    or Streamlit secrets (in that priority order).
    """
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()

    dotenv_vals = _load_dotenv_cache()
    if key in dotenv_vals and dotenv_vals[key].strip() != "":
        return dotenv_vals[key].strip()

    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is not None and key in secrets:
            secret_val = str(secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass

    return default


@dataclass(frozen=True)
class CloudflareAuthConfig:
    """Resolved Cloudflare authentication configuration."""

    turnstile_site_key: str
    turnstile_secret_key: str
    worker_url: str
    worker_api_key: str

    @property
    def turnstile_enabled(self) -> bool:
        return bool(
            self.turnstile_site_key
            and (self.turnstile_secret_key or self.worker_url)
        )

    @property
    def worker_enabled(self) -> bool:
        return bool(self.worker_url)

    @property
    def is_connected(self) -> bool:
        return self.turnstile_enabled or self.worker_enabled


def get_cloudflare_config() -> CloudflareAuthConfig:
    """Load current Cloudflare Turnstile and Worker settings."""
    return CloudflareAuthConfig(
        turnstile_site_key=get_setting("CLOUDFLARE_TURNSTILE_SITE_KEY"),
        turnstile_secret_key=get_setting("CLOUDFLARE_TURNSTILE_SECRET_KEY"),
        worker_url=get_setting("CLOUDFLARE_AUTH_WORKER_URL").rstrip("/"),
        worker_api_key=get_setting("CLOUDFLARE_AUTH_API_KEY"),
    )


def _post_json(
    url: str,
    payload: dict,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 10,
) -> Tuple[int, dict]:
    """Send an HTTP POST request with a JSON body and parse the JSON response."""
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "MarketTrendForecaster/1.0",
    }
    if headers:
        req_headers.update(headers)

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return resp.status, json.loads(body) if body else {}


def verify_turnstile_token(
    token: str,
    remote_ip: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Verify a Cloudflare Turnstile response token server-side.

    If Turnstile keys are not configured, returns (True, ...) so local
    development continues seamlessly without blocking authentication.
    """
    cfg = get_cloudflare_config()
    if not cfg.turnstile_enabled:
        return True, "Cloudflare Turnstile is not configured; skipped."

    clean_token = (token or "").strip()
    if not clean_token:
        return False, "Please complete the Cloudflare security check first."

    # Prefer direct Cloudflare Siteverify if secret key is present locally;
    # otherwise delegate verification to configured Cloudflare Auth Worker.
    if cfg.turnstile_secret_key:
        form_data = {
            "secret": cfg.turnstile_secret_key,
            "response": clean_token,
        }
        if remote_ip:
            form_data["remoteip"] = remote_ip

        encoded = urllib.parse.urlencode(form_data).encode("utf-8")
        req = urllib.request.Request(
            TURNSTILE_VERIFY_URL,
            data=encoded,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "MarketTrendForecaster/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            return False, f"Cloudflare verification request failed: {exc.reason}"
        except Exception as exc:
            return False, f"Cloudflare verification error: {exc}"
    else:
        headers = {}
        if cfg.worker_api_key:
            headers["Authorization"] = f"Bearer {cfg.worker_api_key}"
        try:
            _, result = _post_json(
                f"{cfg.worker_url}/turnstile/verify",
                {"token": clean_token, "remoteip": remote_ip},
                headers=headers,
            )
        except urllib.error.HTTPError as exc:
            return False, f"Cloudflare Worker rejected verification (HTTP {exc.code})."
        except Exception as exc:
            return False, f"Cloudflare Worker verification error: {exc}"

    if result.get("success"):
        return True, "Cloudflare verification passed."

    err_codes = result.get("error-codes") or result.get("error_codes") or []
    detail = f" ({', '.join(err_codes)})" if err_codes else ""
    return False, f"Cloudflare verification failed{detail}. Please retry."


def send_otp_via_cloudflare_worker(
    email: str,
    otp_code: str,
    purpose: str,
    expires_minutes: int = 10,
) -> Tuple[bool, str]:
    """
    Dispatch an OTP email through the configured Cloudflare Auth Worker.
    """
    cfg = get_cloudflare_config()
    if not cfg.worker_enabled:
        return False, "Cloudflare Auth Worker URL is not configured."

    headers: Dict[str, str] = {}
    if cfg.worker_api_key:
        headers["Authorization"] = f"Bearer {cfg.worker_api_key}"

    payload = {
        "email": email,
        "otp": otp_code,
        "purpose": purpose,
        "expires_minutes": expires_minutes,
        "app_name": "MarketTrend Forecaster",
    }

    try:
        status, body = _post_json(
            f"{cfg.worker_url}/otp/send",
            payload,
            headers=headers,
            timeout=12,
        )
        if 200 <= status < 300 and body.get("ok", True):
            return True, "OTP sent via Cloudflare Auth Worker."
        err_msg = body.get("error") or body.get("message") or f"HTTP {status}"
        return False, f"Cloudflare Worker email failed: {err_msg}"
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8")
        except Exception:
            err_body = str(exc)
        return False, f"Cloudflare Worker error (HTTP {exc.code}): {err_body}"
    except Exception as exc:
        return False, f"Could not reach Cloudflare Worker: {exc}"


def check_cloudflare_worker_health() -> Tuple[bool, str]:
    """Ping the configured Cloudflare Auth Worker /health endpoint."""
    cfg = get_cloudflare_config()
    if not cfg.worker_enabled:
        return False, "Worker URL not configured."

    headers = {"User-Agent": "MarketTrendForecaster/1.0"}
    if cfg.worker_api_key:
        headers["Authorization"] = f"Bearer {cfg.worker_api_key}"

    req = urllib.request.Request(f"{cfg.worker_url}/health", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8") or "{}")
            if resp.status == 200 and data.get("ok", True):
                return True, "Cloudflare Auth Worker is online and reachable."
            return False, f"Unexpected worker response: {data}"
    except Exception as exc:
        return False, f"Worker unreachable: {exc}"

"""
test_auth.py
============
Unit tests for utils/auth.py and utils/cloudflare_auth.py:
- Local registration & password authentication
- Sign Up & Sign In 6-digit Email OTP flows
- OTP expiry, attempt limits, and resend cooldown
- Mocked SMTP delivery, Cloudflare Turnstile verification, and Cloudflare Worker OTP relay
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from utils import auth, cloudflare_auth
from utils.auth import (
    DB_PATH,
    OTP_MAX_ATTEMPTS,
    authenticate_user,
    complete_login_with_otp,
    complete_signup_with_otp,
    get_auth_integration_status,
    initiate_login_otp,
    initiate_signup_otp,
    register_user,
    request_email_otp,
    verify_email_otp,
)


@pytest.fixture(autouse=True)
def clean_test_db(monkeypatch):
    # Ensure tests don't pick up host .env secrets unexpectedly
    for var in (
        "CLOUDFLARE_TURNSTILE_SITE_KEY",
        "CLOUDFLARE_TURNSTILE_SECRET_KEY",
        "CLOUDFLARE_AUTH_WORKER_URL",
        "CLOUDFLARE_AUTH_API_KEY",
        "SMTP_HOST",
        "SMTP_PORT",
        "SMTP_USER",
        "SMTP_PASSWORD",
        "SMTP_FROM",
        "EMAIL_DELIVERY_PROVIDER",
        "REDIS_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(cloudflare_auth, "_load_dotenv_cache", lambda: {})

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


def test_register_and_authenticate():
    ok, msg = register_user("trader@fintech.com", "securePass123")
    assert ok is True
    assert "successfully" in msg

    # Duplicate registration should fail
    dup_ok, dup_msg = register_user("trader@fintech.com", "securePass123")
    assert dup_ok is False
    assert "already exists" in dup_msg

    # Successful login
    auth_ok, auth_msg = authenticate_user("trader@fintech.com", "securePass123")
    assert auth_ok is True
    assert "successful" in auth_msg

    # Incorrect password
    bad_ok, bad_msg = authenticate_user("trader@fintech.com", "wrongPass")
    assert bad_ok is False
    assert "Incorrect password" in bad_msg

    # Non-existent email
    non_ok, non_msg = authenticate_user("nobody@fintech.com", "securePass123")
    assert non_ok is False
    assert "No account found" in non_msg


def test_invalid_input_validation():
    ok, msg = register_user("invalid-email", "securePass123")
    assert ok is False
    assert "valid email" in msg

    ok2, msg2 = register_user("valid@domain.com", "123")
    assert ok2 is False
    assert "at least 6 characters" in msg2


def test_signup_and_login_email_otp_flow():
    # Step 1: Initiate signup OTP (Dev Preview mode when SMTP/Worker unconfigured)
    res = initiate_signup_otp("otpuser@fintech.com", "pass1234", "pass1234")
    assert res["ok"] is True
    assert res["delivery_mode"] == "dev_preview"
    signup_otp = res["dev_otp"]
    assert signup_otp and len(signup_otp) == 6 and signup_otp.isdigit()

    # Wrong OTP should fail
    bad_ok, bad_msg = complete_signup_with_otp("otpuser@fintech.com", "pass1234", "000000" if signup_otp != "000000" else "111111")
    assert bad_ok is False
    assert "Invalid OTP" in bad_msg

    # Correct OTP completes signup and verifies email
    ok, msg = complete_signup_with_otp("otpuser@fintech.com", "pass1234", signup_otp)
    assert ok is True
    assert "successfully" in msg

    # Step 2: Login with wrong password should fail before issuing OTP
    bad_login = initiate_login_otp("otpuser@fintech.com", "wrongpass")
    assert bad_login["ok"] is False
    assert "Incorrect password" in bad_login["message"]

    # Valid credentials issue login OTP
    login_res = initiate_login_otp("otpuser@fintech.com", "pass1234")
    assert login_res["ok"] is True
    login_otp = login_res["dev_otp"]
    assert login_otp and len(login_otp) == 6

    # Complete login with OTP
    verify_ok, verify_msg = complete_login_with_otp("otpuser@fintech.com", login_otp)
    assert verify_ok is True
    assert "verified" in verify_msg.lower()

    # Reusing the same OTP must fail
    reuse_ok, _ = complete_login_with_otp("otpuser@fintech.com", login_otp)
    assert reuse_ok is False


def test_otp_expiry_attempts_and_cooldown():
    res = initiate_signup_otp("limits@fintech.com", "pass1234", "pass1234")
    assert res["ok"] is True

    # Cooldown prevents immediate resend without bypass
    cd_res = request_email_otp("limits@fintech.com", "signup", bypass_cooldown=False)
    assert cd_res["ok"] is False
    assert "wait" in cd_res["message"].lower()

    # Exceed max attempts
    wrong_code = "999999" if res["dev_otp"] != "999999" else "888888"
    for idx in range(OTP_MAX_ATTEMPTS):
        ok, msg = verify_email_otp("limits@fintech.com", "signup", wrong_code)
        assert ok is False
    assert "maximum attempts" in msg.lower()

    # Request fresh OTP (bypass cooldown) and force expiry in SQLite
    res2 = request_email_otp("limits@fintech.com", "signup", bypass_cooldown=True)
    assert res2["ok"] is True
    conn = sqlite3.connect(DB_PATH)
    with conn:
        conn.execute("UPDATE otp_codes SET expires_at = 1.0 WHERE email = ?", ("limits@fintech.com",))
    conn.close()

    exp_ok, exp_msg = verify_email_otp("limits@fintech.com", "signup", res2["dev_otp"])
    assert exp_ok is False
    assert "expired" in exp_msg.lower()


def test_smtp_email_otp_delivery(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "noreply@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "app-secret")

    status = get_auth_integration_status()
    assert status["smtp_configured"] is True
    assert status["email_delivery_mode"] == "smtp"

    mock_smtp_instance = MagicMock()
    mock_smtp_cls = MagicMock()
    mock_smtp_cls.return_value.__enter__.return_value = mock_smtp_instance

    with patch("utils.auth.smtplib.SMTP", mock_smtp_cls):
        res = initiate_signup_otp("smtpuser@fintech.com", "pass1234", "pass1234")

    assert res["ok"] is True
    assert res["delivery_mode"] == "smtp"
    assert res["dev_otp"] is None
    mock_smtp_instance.starttls.assert_called_once()
    mock_smtp_instance.login.assert_called_once_with("noreply@example.com", "app-secret")
    mock_smtp_instance.send_message.assert_called_once()


def test_cloudflare_turnstile_and_worker_integration(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_TURNSTILE_SITE_KEY", "1x00000000000000000000AA")
    monkeypatch.setenv("CLOUDFLARE_TURNSTILE_SECRET_KEY", "1x0000000000000000000000000000000AA")
    monkeypatch.setenv("CLOUDFLARE_AUTH_WORKER_URL", "https://auth.example.workers.dev")
    monkeypatch.setenv("CLOUDFLARE_AUTH_API_KEY", "cf-secret-token")

    status = get_auth_integration_status()
    assert status["turnstile_configured"] is True
    assert status["worker_configured"] is True
    assert status["cloudflare_connected"] is True
    assert status["email_delivery_mode"] == "cloudflare_worker"

    # Missing Turnstile token should block signup OTP
    no_tok = initiate_signup_otp("cfuser@fintech.com", "pass1234", "pass1234", turnstile_token="")
    assert no_tok["ok"] is False
    assert "cloudflare" in no_tok["message"].lower()

    captured_requests = []

    def fake_urlopen(req, timeout=10):
        captured_requests.append((req.full_url, dict(req.header_items()), req.data))
        resp = MagicMock()
        if "challenges.cloudflare.com" in req.full_url:
            resp.status = 200
            resp.read.return_value = json.dumps({"success": True}).encode("utf-8")
        else:
            resp.status = 200
            resp.read.return_value = json.dumps({"ok": True, "id": "msg_123"}).encode("utf-8")
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        return resp

    with patch("utils.cloudflare_auth.urllib.request.urlopen", side_effect=fake_urlopen):
        res = initiate_signup_otp(
            "cfuser@fintech.com",
            "pass1234",
            "pass1234",
            turnstile_token="valid-cf-token",
        )

    assert res["ok"] is True
    assert res["delivery_mode"] == "cloudflare_worker"
    assert res["dev_otp"] is None
    assert len(captured_requests) == 2
    assert "challenges.cloudflare.com/turnstile/v0/siteverify" in captured_requests[0][0]
    assert captured_requests[1][0] == "https://auth.example.workers.dev/otp/send"
    assert captured_requests[1][1].get("Authorization") == "Bearer cf-secret-token"

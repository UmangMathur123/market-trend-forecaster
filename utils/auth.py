"""
auth.py
=======
User authentication, Email OTP verification, and Cloudflare-secured auth flows
for MarketTrend Forecaster.

Supports:
- Local SQLite user storage with salted SHA-256 password hashing
- 6-digit Email OTP verification for both Sign Up and Sign In
- Cloudflare Turnstile verification & Cloudflare Auth Worker email relay
- SMTP email delivery (e.g. Gmail App Password / custom SMTP)
- Safe Dev Preview fallback when neither SMTP nor Cloudflare Worker is configured
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import smtplib
import sqlite3
import time
from email.message import EmailMessage
from typing import Any, Dict, Optional, Tuple

from config import DATA_DIR
from utils.cloudflare_auth import (
    get_cloudflare_config,
    get_setting,
    send_otp_via_cloudflare_worker,
    verify_turnstile_token,
)
from utils.redis_client import (
    check_otp_cooldown_in_redis,
    delete_otp_in_redis,
    get_otp_from_redis,
    get_redis_status,
    store_otp_in_redis,
    update_otp_attempts_in_redis,
)

DB_PATH = DATA_DIR / "users.db"

OTP_LENGTH = 6
OTP_TTL_SECONDS = 600          # 10 minutes
OTP_MAX_ATTEMPTS = 5
OTP_RESEND_COOLDOWN_SECONDS = 30
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _get_connection() -> sqlite3.Connection:
    """Open SQLite connection and ensure auth & OTP tables are initialized."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                email_verified INTEGER NOT NULL DEFAULT 0,
                auth_provider TEXT NOT NULL DEFAULT 'local',
                last_login_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # Safely migrate legacy users table if columns are missing
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(users);")
        existing_cols = {row[1] for row in cursor.fetchall()}
        if "email_verified" not in existing_cols:
            conn.execute(
                "ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0"
            )
        if "auth_provider" not in existing_cols:
            conn.execute(
                "ALTER TABLE users ADD COLUMN auth_provider TEXT NOT NULL DEFAULT 'local'"
            )
        if "last_login_at" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN last_login_at TIMESTAMP")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS otp_codes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL,
                purpose TEXT NOT NULL,
                otp_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                expires_at REAL NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                used INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_otp_email_purpose
            ON otp_codes (email, purpose, used, id DESC)
            """
        )
    return conn


def validate_email_format(email: str) -> bool:
    """Return True if the email address matches basic RFC-like structure."""
    return bool(_EMAIL_RE.match((email or "").strip().lower()))


def hash_password(password: str, salt: Optional[str] = None) -> Tuple[str, str]:
    """Hash a password using SHA-256 with a random or provided salt."""
    if salt is None:
        salt = secrets.token_hex(16)
    salted = f"{password}{salt}".encode("utf-8")
    pwd_hash = hashlib.sha256(salted).hexdigest()
    return pwd_hash, salt


def _hash_otp(otp_code: str, salt: Optional[str] = None) -> Tuple[str, str]:
    """Hash a 6-digit OTP with a random salt."""
    if salt is None:
        salt = secrets.token_hex(16)
    salted = f"{otp_code}:{salt}".encode("utf-8")
    otp_hash = hashlib.sha256(salted).hexdigest()
    return otp_hash, salt


def email_exists(email: str) -> bool:
    """Return True if an account already exists for this email."""
    normalized = (email or "").strip().lower()
    if not normalized:
        return False
    conn = _get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT 1 FROM users WHERE email = ?", (normalized,))
        return cur.fetchone() is not None
    finally:
        conn.close()


def register_user(
    email: str,
    password: str,
    email_verified: bool = False,
    auth_provider: str = "local",
) -> Tuple[bool, str]:
    """
    Register a new user with email and password.
    Returns (success, message).
    """
    email = (email or "").strip().lower()
    if not validate_email_format(email):
        return False, "Please enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    pwd_hash, salt = hash_password(password)
    try:
        conn = _get_connection()
        with conn:
            conn.execute(
                """
                INSERT INTO users (email, password_hash, salt, email_verified, auth_provider)
                VALUES (?, ?, ?, ?, ?)
                """,
                (email, pwd_hash, salt, 1 if email_verified else 0, auth_provider),
            )
        conn.close()
        return True, "Account created successfully!"
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."
    except Exception as exc:
        return False, f"Registration failed: {exc}"


def authenticate_user(email: str, password: str) -> Tuple[bool, str]:
    """
    Verify credentials for an existing user.
    Returns (success, message).
    """
    email = (email or "").strip().lower()
    if not email or not password:
        return False, "Please provide both email and password."

    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT password_hash, salt FROM users WHERE email = ?",
        (email,),
    )
    row = cursor.fetchone()
    conn.close()

    if not row:
        return False, "No account found with this email."

    stored_hash, salt = row[0], row[1]
    computed_hash, _ = hash_password(password, salt=salt)
    if hmac.compare_digest(computed_hash, stored_hash):
        return True, "Login successful!"
    return False, "Incorrect password."


def get_smtp_config() -> Dict[str, Any]:
    """Load SMTP settings from environment, .env, or Streamlit secrets."""
    host = get_setting("SMTP_HOST", "smtp.gmail.com")
    port_raw = get_setting("SMTP_PORT", "587")
    try:
        port = int(port_raw)
    except ValueError:
        port = 587
    user = get_setting("SMTP_USER")
    password = get_setting("SMTP_PASSWORD")
    sender = get_setting("SMTP_FROM") or user
    use_tls = get_setting("SMTP_USE_TLS", "true").lower() in ("1", "true", "yes", "on")

    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "from_email": sender,
        "use_tls": use_tls,
        "configured": bool(host and user and password),
    }


def get_auth_integration_status() -> Dict[str, Any]:
    """Summarize Cloudflare, Redis, and Email OTP integration configuration status."""
    cf_cfg = get_cloudflare_config()
    smtp_cfg = get_smtp_config()
    redis_status = get_redis_status()
    preferred_provider = get_setting("EMAIL_DELIVERY_PROVIDER", "").lower()

    if preferred_provider == "smtp" and smtp_cfg["configured"]:
        delivery_mode = "smtp"
    elif preferred_provider == "cloudflare" and cf_cfg.worker_enabled:
        delivery_mode = "cloudflare_worker"
    elif cf_cfg.worker_enabled:
        delivery_mode = "cloudflare_worker"
    elif smtp_cfg["configured"]:
        delivery_mode = "smtp"
    else:
        delivery_mode = "dev_preview"

    return {
        "turnstile_configured": cf_cfg.turnstile_enabled,
        "worker_configured": cf_cfg.worker_enabled,
        "cloudflare_connected": cf_cfg.is_connected,
        "smtp_configured": smtp_cfg["configured"],
        "email_delivery_mode": delivery_mode,
        "redis_configured": redis_status["configured"],
        "redis_connected": redis_status["connected"],
    }


def _send_otp_via_smtp(
    recipient: str,
    otp_code: str,
    purpose: str,
    expires_minutes: int,
    smtp_cfg: Dict[str, Any],
) -> Tuple[bool, str]:
    """Send an HTML + plain-text OTP email using Python smtplib."""
    action_label = "Sign Up" if purpose == "signup" else "Sign In"
    msg = EmailMessage()
    msg["Subject"] = f"{otp_code} is your MarketTrend Forecaster {action_label} OTP"
    msg["From"] = smtp_cfg["from_email"]
    msg["To"] = recipient

    plain_body = (
        f"Hello,\n\n"
        f"Your one-time verification code (OTP) for MarketTrend Forecaster {action_label} is:\n\n"
        f"    {otp_code}\n\n"
        f"This code expires in {expires_minutes} minutes. "
        f"If you did not request this, please ignore this email.\n"
    )
    html_body = f"""
    <div style="font-family: 'Inter', Arial, sans-serif; max-width: 480px; margin: 0 auto; padding: 24px; border: 1px solid #E2E8F0; border-radius: 12px; background: #FFFFFF;">
      <h2 style="margin: 0 0 8px; color: #0F172A; font-size: 20px;">MarketTrend Forecaster</h2>
      <p style="margin: 0 0 18px; color: #475569; font-size: 14px;">{action_label} Email Verification</p>
      <div style="background: #F8FAFC; border: 1px dashed #94A3B8; border-radius: 8px; padding: 16px; text-align: center; margin-bottom: 18px;">
        <span style="font-size: 30px; font-weight: 800; letter-spacing: 6px; color: #1E293B;">{otp_code}</span>
      </div>
      <p style="margin: 0 0 8px; color: #334155; font-size: 13px;">
        Enter this 6-digit OTP to complete your {action_label.lower()}. The code is valid for <strong>{expires_minutes} minutes</strong>.
      </p>
      <p style="margin: 0; color: #64748B; font-size: 12px;">
        If you didn't request this verification code, you can safely ignore this email.
      </p>
    </div>
    """
    msg.set_content(plain_body)
    msg.add_alternative(html_body, subtype="html")

    try:
        if smtp_cfg["port"] == 465:
            with smtplib.SMTP_SSL(smtp_cfg["host"], smtp_cfg["port"], timeout=15) as server:
                server.login(smtp_cfg["user"], smtp_cfg["password"])
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_cfg["host"], smtp_cfg["port"], timeout=15) as server:
                server.ehlo()
                if smtp_cfg["use_tls"]:
                    server.starttls()
                    server.ehlo()
                server.login(smtp_cfg["user"], smtp_cfg["password"])
                server.send_message(msg)
        return True, f"OTP sent to {recipient} via SMTP."
    except Exception as exc:
        return False, f"Failed to send OTP email via SMTP: {exc}"


def send_otp_email(
    email: str,
    otp_code: str,
    purpose: str,
    expires_minutes: int = OTP_TTL_SECONDS // 60,
) -> Tuple[bool, str, str]:
    """
    Deliver OTP via configured provider (Cloudflare Worker, SMTP, or Dev Preview).
    Returns (success, delivery_mode, detail_message).
    """
    status = get_auth_integration_status()
    mode = status["email_delivery_mode"]

    if mode == "cloudflare_worker":
        ok, detail = send_otp_via_cloudflare_worker(
            email=email,
            otp_code=otp_code,
            purpose=purpose,
            expires_minutes=expires_minutes,
        )
        return ok, mode, detail

    if mode == "smtp":
        smtp_cfg = get_smtp_config()
        ok, detail = _send_otp_via_smtp(
            recipient=email,
            otp_code=otp_code,
            purpose=purpose,
            expires_minutes=expires_minutes,
            smtp_cfg=smtp_cfg,
        )
        return ok, mode, detail

    return (
        True,
        "dev_preview",
        "Email provider not configured; OTP generated in Dev Preview mode.",
    )


def request_email_otp(
    email: str,
    purpose: str,
    turnstile_token: str = "",
    bypass_cooldown: bool = False,
) -> Dict[str, Any]:
    """
    Generate, store, and dispatch a 6-digit Email OTP for 'signup' or 'login'.
    """
    normalized = (email or "").strip().lower()
    if purpose not in ("signup", "login"):
        return {
            "ok": False,
            "message": "Invalid OTP verification purpose.",
            "delivery_mode": None,
            "dev_otp": None,
        }

    if not validate_email_format(normalized):
        return {
            "ok": False,
            "message": "Please enter a valid email address.",
            "delivery_mode": None,
            "dev_otp": None,
        }

    if purpose == "signup" and email_exists(normalized):
        return {
            "ok": False,
            "message": "An account with this email already exists.",
            "delivery_mode": None,
            "dev_otp": None,
        }
    if purpose == "login" and not email_exists(normalized):
        return {
            "ok": False,
            "message": "No account found with this email.",
            "delivery_mode": None,
            "dev_otp": None,
        }

    cf_ok, cf_msg = verify_turnstile_token(turnstile_token)
    if not cf_ok:
        return {
            "ok": False,
            "message": cf_msg,
            "delivery_mode": None,
            "dev_otp": None,
        }

    now = time.time()
    if not bypass_cooldown:
        redis_wait = check_otp_cooldown_in_redis(normalized, purpose)
        if redis_wait is not None:
            return {
                "ok": False,
                "message": f"Please wait {redis_wait}s before requesting a new OTP.",
                "delivery_mode": None,
                "dev_otp": None,
            }

    otp_code = f"{secrets.randbelow(10 ** OTP_LENGTH):0{OTP_LENGTH}d}"
    otp_hash, salt = _hash_otp(otp_code)
    stored_in_redis = store_otp_in_redis(
        email=normalized,
        purpose=purpose,
        otp_hash=otp_hash,
        salt=salt,
        ttl_seconds=OTP_TTL_SECONDS,
        cooldown_seconds=OTP_RESEND_COOLDOWN_SECONDS,
        created_at=now,
    )

    otp_row_id: Optional[int] = None
    if not stored_in_redis:
        conn = _get_connection()
        try:
            cur = conn.cursor()
            if not bypass_cooldown:
                cur.execute(
                    """
                    SELECT created_at FROM otp_codes
                    WHERE email = ? AND purpose = ? AND used = 0
                    ORDER BY id DESC LIMIT 1
                    """,
                    (normalized, purpose),
                )
                latest = cur.fetchone()
                if latest:
                    elapsed = now - float(latest[0])
                    if elapsed < OTP_RESEND_COOLDOWN_SECONDS:
                        wait_sec = int(OTP_RESEND_COOLDOWN_SECONDS - elapsed) + 1
                        return {
                            "ok": False,
                            "message": f"Please wait {wait_sec}s before requesting a new OTP.",
                            "delivery_mode": None,
                            "dev_otp": None,
                        }

            expires_at = now + OTP_TTL_SECONDS
            with conn:
                conn.execute(
                    """
                    UPDATE otp_codes SET used = 1
                    WHERE email = ? AND purpose = ? AND used = 0
                    """,
                    (normalized, purpose),
                )
                cur = conn.execute(
                    """
                    INSERT INTO otp_codes (email, purpose, otp_hash, salt, expires_at, attempts, used, created_at)
                    VALUES (?, ?, ?, ?, ?, 0, 0, ?)
                    """,
                    (normalized, purpose, otp_hash, salt, expires_at, now),
                )
                otp_row_id = cur.lastrowid
        finally:
            conn.close()

    sent_ok, delivery_mode, detail = send_otp_email(
        email=normalized,
        otp_code=otp_code,
        purpose=purpose,
        expires_minutes=OTP_TTL_SECONDS // 60,
    )

    if not sent_ok:
        if stored_in_redis:
            delete_otp_in_redis(normalized, purpose)
        elif otp_row_id is not None:
            conn = _get_connection()
            with conn:
                conn.execute("UPDATE otp_codes SET used = 1 WHERE id = ?", (otp_row_id,))
            conn.close()
        return {
            "ok": False,
            "message": detail,
            "delivery_mode": delivery_mode,
            "dev_otp": None,
        }

    return {
        "ok": True,
        "message": (
            f"6-digit OTP sent to {normalized}. Please check your inbox."
            if delivery_mode != "dev_preview"
            else f"OTP generated for {normalized} (Dev Preview mode — configure SMTP or Cloudflare Worker for live inbox delivery)."
        ),
        "delivery_mode": delivery_mode,
        "dev_otp": otp_code if delivery_mode == "dev_preview" else None,
        "expires_in_seconds": OTP_TTL_SECONDS,
    }


def verify_email_otp(email: str, purpose: str, otp_code: str) -> Tuple[bool, str]:
    """
    Verify a 6-digit OTP for the given email and purpose ('signup' or 'login').
    Enforces expiry and maximum attempt limits.
    """
    normalized = (email or "").strip().lower()
    clean_otp = re.sub(r"\s+", "", otp_code or "")

    if not clean_otp.isdigit() or len(clean_otp) != OTP_LENGTH:
        return False, f"Please enter the {OTP_LENGTH}-digit OTP code."

    redis_otp = get_otp_from_redis(normalized, purpose)
    if redis_otp is not None:
        stored_hash = str(redis_otp.get("otp_hash", ""))
        salt = str(redis_otp.get("salt", ""))
        attempts = int(redis_otp.get("attempts", 0))

        if attempts >= OTP_MAX_ATTEMPTS:
            delete_otp_in_redis(normalized, purpose)
            return False, "Maximum OTP attempts exceeded. Please request a new code."

        computed_hash, _ = _hash_otp(clean_otp, salt=salt)
        if hmac.compare_digest(computed_hash, stored_hash):
            delete_otp_in_redis(normalized, purpose)
            return True, "Email OTP verified!"

        new_attempts = attempts + 1
        if new_attempts >= OTP_MAX_ATTEMPTS:
            delete_otp_in_redis(normalized, purpose)
            return False, "Invalid OTP. Maximum attempts reached; please request a new code."

        update_otp_attempts_in_redis(normalized, purpose, new_attempts)
        remaining = OTP_MAX_ATTEMPTS - new_attempts
        return False, f"Invalid OTP code. {remaining} attempt(s) remaining."

    conn = _get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, otp_hash, salt, expires_at, attempts
            FROM otp_codes
            WHERE email = ? AND purpose = ? AND used = 0
            ORDER BY id DESC LIMIT 1
            """,
            (normalized, purpose),
        )
        row = cur.fetchone()
        if not row:
            return False, "No active OTP found. Please request a new OTP."

        otp_id, stored_hash, salt, expires_at, attempts = row
        now = time.time()

        if now > float(expires_at):
            with conn:
                conn.execute("UPDATE otp_codes SET used = 1 WHERE id = ?", (otp_id,))
            return False, "OTP has expired. Please request a new code."

        if attempts >= OTP_MAX_ATTEMPTS:
            with conn:
                conn.execute("UPDATE otp_codes SET used = 1 WHERE id = ?", (otp_id,))
            return False, "Maximum OTP attempts exceeded. Please request a new code."

        computed_hash, _ = _hash_otp(clean_otp, salt=salt)
        if hmac.compare_digest(computed_hash, stored_hash):
            with conn:
                conn.execute("UPDATE otp_codes SET used = 1 WHERE id = ?", (otp_id,))
            return True, "Email OTP verified!"

        new_attempts = attempts + 1
        mark_used = 1 if new_attempts >= OTP_MAX_ATTEMPTS else 0
        with conn:
            conn.execute(
                "UPDATE otp_codes SET attempts = ?, used = ? WHERE id = ?",
                (new_attempts, mark_used, otp_id),
            )
        remaining = OTP_MAX_ATTEMPTS - new_attempts
        if remaining <= 0:
            return False, "Invalid OTP. Maximum attempts reached; please request a new code."
        return False, f"Invalid OTP code. {remaining} attempt(s) remaining."
    finally:
        conn.close()


def initiate_signup_otp(
    email: str,
    password: str,
    confirm_password: str,
    turnstile_token: str = "",
    bypass_cooldown: bool = False,
) -> Dict[str, Any]:
    """Validate signup fields + Cloudflare check and dispatch signup Email OTP."""
    normalized = (email or "").strip().lower()
    if not validate_email_format(normalized):
        return {"ok": False, "message": "Please enter a valid email address.", "delivery_mode": None, "dev_otp": None}
    if len(password or "") < 6:
        return {"ok": False, "message": "Password must be at least 6 characters long.", "delivery_mode": None, "dev_otp": None}
    if password != confirm_password:
        return {"ok": False, "message": "Passwords do not match.", "delivery_mode": None, "dev_otp": None}

    return request_email_otp(
        email=normalized,
        purpose="signup",
        turnstile_token=turnstile_token,
        bypass_cooldown=bypass_cooldown,
    )


def complete_signup_with_otp(
    email: str,
    password: str,
    otp_code: str,
) -> Tuple[bool, str]:
    """Verify signup OTP and create the verified user account."""
    otp_ok, otp_msg = verify_email_otp(email, "signup", otp_code)
    if not otp_ok:
        return False, otp_msg

    status = get_auth_integration_status()
    provider = "cloudflare" if status["cloudflare_connected"] else "local"
    return register_user(
        email=email,
        password=password,
        email_verified=True,
        auth_provider=provider,
    )


def initiate_login_otp(
    email: str,
    password: str,
    turnstile_token: str = "",
    bypass_cooldown: bool = False,
) -> Dict[str, Any]:
    """Verify Cloudflare check + password credentials, then dispatch login Email OTP."""
    cf_ok, cf_msg = verify_turnstile_token(turnstile_token)
    if not cf_ok:
        return {"ok": False, "message": cf_msg, "delivery_mode": None, "dev_otp": None}

    auth_ok, auth_msg = authenticate_user(email, password)
    if not auth_ok:
        return {"ok": False, "message": auth_msg, "delivery_mode": None, "dev_otp": None}

    # Turnstile already verified above; pass through request_email_otp
    return request_email_otp(
        email=email,
        purpose="login",
        turnstile_token=turnstile_token,
        bypass_cooldown=bypass_cooldown,
    )


def complete_login_with_otp(email: str, otp_code: str) -> Tuple[bool, str]:
    """Verify login OTP and record login verification timestamp."""
    normalized = (email or "").strip().lower()
    otp_ok, otp_msg = verify_email_otp(normalized, "login", otp_code)
    if not otp_ok:
        return False, otp_msg

    conn = _get_connection()
    try:
        with conn:
            conn.execute(
                """
                UPDATE users
                SET email_verified = 1, last_login_at = CURRENT_TIMESTAMP
                WHERE email = ?
                """,
                (normalized,),
            )
    finally:
        conn.close()
    return True, "Login verified and successful!"

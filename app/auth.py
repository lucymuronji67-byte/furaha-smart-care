"""Authentication, sessions and roles.

Deliberately dependency-free: PBKDF2 from the standard library and an HMAC-signed
session cookie. A clinic deployment should not need a password-hashing wheel to
build on a machine with no compiler.

The same first-run posture as API keys: with no users configured the app is open
and says so in red on every page. Create the first user and enforcement begins
immediately. That lets someone evaluate the system on a laptop this morning and
lock it down this afternoon, without a migration or a restart.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.clock import stamp
from app.paths import db_path
from app.live import LIVE_DB, connect, log

SECRET_FILE = db_path(".session_secret")
COOKIE_NAME = "ot_session"
SESSION_HOURS = 12
PBKDF2_ITERATIONS = 240_000

ROLES = {
    "admin": "Full access, including settings, users, export and erasure.",
    "therapist": "Clinical use: intake, assessment, triage, monitoring.",
    "viewer": "Read-only. Cannot create or change records.",
}

# Paths reachable without a session. Caregiver check-in is token-authenticated,
# and the API is key-authenticated, so neither goes through the login wall.
PUBLIC_PREFIXES = (
    "/login", "/static", "/health", "/checkin/", "/api/checkin/", "/favicon",
)

WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_user (
    username      TEXT PRIMARY KEY,
    display_name  TEXT,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'therapist',
    created_at    TEXT NOT NULL,
    last_login_at TEXT,
    active        INTEGER NOT NULL DEFAULT 1
);
"""


def init_db(path: Path = LIVE_DB) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------

def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt,
                                 PBKDF2_ITERATIONS)
    return "$".join([
        "pbkdf2_sha256", str(PBKDF2_ITERATIONS),
        base64.b64encode(salt).decode(), base64.b64encode(digest).decode(),
    ])


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt_b64, digest_b64 = stored.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        expected = base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"),
            base64.b64decode(salt_b64), int(iterations))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(expected, actual)


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------

def create_user(username: str, password: str, role: str = "therapist",
                display_name: str = "", actor: str = "",
                path: Path = LIVE_DB) -> None:
    if role not in ROLES:
        raise ValueError(f"unknown role '{role}'. valid: {sorted(ROLES)}")
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    init_db(path)
    with connect(path) as conn:
        conn.execute(
            "INSERT INTO app_user (username, display_name, password_hash, role,"
            " created_at) VALUES (?,?,?,?,?)",
            (username.strip().lower(), display_name or username,
             hash_password(password), role,
             stamp()))
    log(actor, "user.create", username, f"role={role}", path=path)


def get_user(username: str, path: Path = LIVE_DB) -> dict[str, Any] | None:
    init_db(path)
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM app_user WHERE username = ? AND active = 1",
            (username.strip().lower(),)).fetchone()
    return dict(row) if row else None


def list_users(path: Path = LIVE_DB) -> list[dict[str, Any]]:
    init_db(path)
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT username, display_name, role, created_at, last_login_at, active"
            " FROM app_user ORDER BY created_at")]


def set_password(username: str, password: str, actor: str = "",
                 path: Path = LIVE_DB) -> None:
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    with connect(path) as conn:
        conn.execute("UPDATE app_user SET password_hash = ? WHERE username = ?",
                     (hash_password(password), username.strip().lower()))
    log(actor, "user.password_change", username, path=path)


def deactivate_user(username: str, actor: str = "", path: Path = LIVE_DB) -> None:
    with connect(path) as conn:
        conn.execute("UPDATE app_user SET active = 0 WHERE username = ?",
                     (username.strip().lower(),))
    log(actor, "user.deactivate", username, path=path)


def users_configured(path: Path = LIVE_DB) -> bool:
    init_db(path)
    with connect(path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM app_user WHERE active = 1").fetchone()
    return int(row["n"] or 0) > 0


def user_count(path: Path = LIVE_DB) -> int:
    init_db(path)
    with connect(path) as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM app_user").fetchone()
    return int(row["n"] or 0)


def bootstrap_admin(path: Path = LIVE_DB) -> bool:
    """Create the first Vercel administrator from deployment variables."""
    if user_count(path):
        return False

    username = os.getenv("OTSUPPORT_INITIAL_ADMIN_USERNAME", "").strip()
    password = os.getenv("OTSUPPORT_INITIAL_ADMIN_PASSWORD", "")
    if not username or not password:
        raise RuntimeError(
            "No accounts exist. Set OTSUPPORT_INITIAL_ADMIN_USERNAME and "
            "OTSUPPORT_INITIAL_ADMIN_PASSWORD for the first deployment.")

    try:
        create_user(username, password, role="admin",
                    display_name=os.getenv("OTSUPPORT_INITIAL_ADMIN_NAME", ""),
                    actor="deployment-bootstrap", path=path)
    except Exception:
        if user_count(path):
            return False
        raise
    return True


def authenticate(username: str, password: str,
                 path: Path = LIVE_DB) -> dict[str, Any] | None:
    user = get_user(username, path)
    if not user or not verify_password(password, user["password_hash"]):
        # Log the attempt, never the password or whether the account exists.
        log(username, "auth.fail", "", "", path=path)
        return None
    with connect(path) as conn:
        conn.execute("UPDATE app_user SET last_login_at = ? WHERE username = ?",
                     (stamp(), user["username"]))
    log(user["username"], "auth.login", "", f"role={user['role']}", path=path)
    return user


# ---------------------------------------------------------------------------
# Sessions - HMAC-signed cookie, no server-side state
# ---------------------------------------------------------------------------

def _secret(path: Path = SECRET_FILE) -> bytes:
    configured = os.getenv("OTSUPPORT_SESSION_SECRET", "").strip()
    if configured:
        return configured.encode("utf-8")
    if os.getenv("VERCEL") == "1":
        raise RuntimeError(
            "Set OTSUPPORT_SESSION_SECRET in the Vercel project environment.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path.read_bytes()
    secret = secrets.token_bytes(48)
    path.write_bytes(secret)
    return secret


def validate_session_secret() -> None:
    secret = _secret()
    if os.getenv("VERCEL") == "1" and len(secret) < 32:
        raise RuntimeError("OTSUPPORT_SESSION_SECRET must be at least 32 bytes.")


def _sign(payload: bytes) -> str:
    signature = hmac.new(_secret(), payload, hashlib.sha256).digest()
    return (base64.urlsafe_b64encode(payload).decode().rstrip("=") + "."
            + base64.urlsafe_b64encode(signature).decode().rstrip("="))


def _unsign(token: str) -> dict | None:
    try:
        payload_b64, signature_b64 = token.split(".", 1)
        payload = base64.urlsafe_b64decode(payload_b64 + "=" * (-len(payload_b64) % 4))
        signature = base64.urlsafe_b64decode(
            signature_b64 + "=" * (-len(signature_b64) % 4))
    except (ValueError, TypeError):
        return None
    expected = hmac.new(_secret(), payload, hashlib.sha256).digest()
    if not hmac.compare_digest(expected, signature):
        return None
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    if float(data.get("exp", 0)) < time.time():
        return None
    return data


def issue_session(user: dict[str, Any]) -> str:
    payload = json.dumps({
        "u": user["username"],
        "r": user["role"],
        "n": user.get("display_name") or user["username"],
        "exp": time.time() + SESSION_HOURS * 3600,
    }, separators=(",", ":")).encode("utf-8")
    return _sign(payload)


@dataclass
class Principal:
    username: str
    role: str
    display_name: str
    authenticated: bool = True

    @property
    def can_write(self) -> bool:
        return self.role in {"admin", "therapist"}

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


ANONYMOUS = Principal(username="anonymous", role="admin",
                      display_name="Unauthenticated", authenticated=False)


def principal_from_request(request, path: Path = LIVE_DB) -> Principal:
    """Who is making this request.

    With no users configured everyone is an unauthenticated admin - the open
    first-run mode. The banner and the settings page both say so loudly.
    """
    if not users_configured(path):
        return ANONYMOUS
    token = request.cookies.get(COOKIE_NAME, "")
    data = _unsign(token) if token else None
    if not data:
        return Principal(username="", role="", display_name="", authenticated=False)
    return Principal(username=data["u"], role=data["r"],
                     display_name=data.get("n", data["u"]))


def is_public(path_str: str) -> bool:
    return any(path_str.startswith(prefix) for prefix in PUBLIC_PREFIXES)
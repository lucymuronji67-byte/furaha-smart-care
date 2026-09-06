"""One-shot feedback messages after an action.

Every write in this application ends in a redirect, which by default tells the
user nothing: you press "Record consent", the page reloads, and you are left to
infer from the form state whether it worked. In a clinical tool that ambiguity
gets resolved by clicking again, which is how duplicate records happen.

A flash is a short message carried in a signed cookie across exactly one
redirect, then deleted. Signed because it is rendered into the page: an
unsigned cookie would let anyone hand a user a link that displays an arbitrary
"success" banner inside the clinic's own interface.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Literal

from starlette.responses import Response

from app.auth import _secret

COOKIE_NAME = "ot_flash"
MAX_AGE_SECONDS = 30          # long enough for one redirect, short enough to expire

Level = Literal["success", "info", "warning", "error"]

ICONS: dict[str, str] = {
    "success": "✓",      # check
    "info": "ℹ",
    "warning": "⚠",
    "error": "✗",
}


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
    if not hmac.compare_digest(
            hmac.new(_secret(), payload, hashlib.sha256).digest(), signature):
        return None
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    if float(data.get("exp", 0)) < time.time():
        return None
    return data


def set_flash(response: Response, message: str, level: Level = "success",
              detail: str = "") -> Response:
    payload = json.dumps({
        "m": message[:400], "l": level, "d": detail[:400],
        "exp": time.time() + MAX_AGE_SECONDS,
    }, separators=(",", ":")).encode("utf-8")
    response.set_cookie(
        COOKIE_NAME, _sign(payload), max_age=MAX_AGE_SECONDS,
        httponly=True, samesite="lax", path="/",
    )
    return response


def pop_flash(request) -> dict | None:
    token = request.cookies.get(COOKIE_NAME, "")
    if not token:
        return None
    data = _unsign(token)
    if not data:
        return None
    return {"message": data.get("m", ""), "level": data.get("l", "info"),
            "detail": data.get("d", ""), "icon": ICONS.get(data.get("l", "info"), "")}


def redirect(url: str, message: str, level: Level = "success", detail: str = "",
             status_code: int = 303) -> Response:
    """Redirect that says what just happened."""
    from starlette.responses import RedirectResponse

    return set_flash(RedirectResponse(url, status_code=status_code),
                     message, level, detail)

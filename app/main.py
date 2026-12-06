"""OT Support - web application.

Two halves that feed each other:

  Assessment side  - canonical clinical data, quality gate, fitted models, and
                     per-child explanations a therapist can argue with.
 Monitoring side - therapy-session tracking, reassessment, home-programme
prescription, and longitudinal child monitoring.
Run:  python -m uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations
import shutil
import os
import json
import html
import hmac
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request as URLRequest, urlopen
import time
import numpy as np
import pandas as pd
import io
from fastapi.responses import StreamingResponse
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import (HTMLResponse, JSONResponse, RedirectResponse,
                               Response)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import (auth, case_management, care_coordination, charts, clinical_ops, clock, db, drift, flash, i18n, interpret, jobs,  # noqa: E402
                 live, service_delivery, storage, triage, workforce, communications, outcome_measures, quality_assurance, safeguarding, data_governance, reporting, analytics, report_scheduler)
from otsupport import features as featmod  # noqa: E402
from otsupport import pipeline, schema, targets as targets_mod  # noqa: E402
from otsupport.adapter import list_adapters, suggest_mapping  # noqa: E402
from otsupport.cards import write_card  # noqa: E402
from otsupport.normalizers import REGISTRY as normalizer_registry  # noqa: E402
from otsupport.serving import Scorer, blank_assessment  # noqa: E402

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SOURCE = "furaha_v1"

# Permanent master dataset.
# The dataset is only changed when the administrator intentionally uploads
# and accepts a new version.
MASTER_DIR = ROOT / "data" / "master"
MASTER_DATASET = MASTER_DIR / f"{SOURCE}_master.csv"
PRIVATE_ASSET_LIMIT_BYTES = 32 * 1024 * 1024


def _private_asset_bytes(setting: str) -> bytes | None:
    url = os.getenv(setting, "").strip()
    if not url:
        return None
    if not url.startswith("https://"):
        raise ValueError(f"{setting} must use HTTPS")

    headers = {}
    token = os.getenv("OTSUPPORT_DATA_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = URLRequest(url, None, headers)
    with urlopen(request, timeout=15) as response:
        content = response.read(PRIVATE_ASSET_LIMIT_BYTES + 1)
    if len(content) > PRIVATE_ASSET_LIMIT_BYTES:
        raise ValueError(f"{setting} exceeds the 32 MiB asset limit")
    return content
# FastAPI serves Swagger at /docs by default, which would shadow the
# documentation tab. The OpenAPI UI is still available, just moved aside.
app = FastAPI(title="OT Support", docs_url="/api-docs", redoc_url=None)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class State:
    def __init__(self):
        # Do not load/recalculate the large dataset when the app starts.
        self.canonical = pd.DataFrame()
        self.analysis = pd.DataFrame()
        self.quality = {}
        self.scorer = Scorer()

    def load(self, source: str = SOURCE) -> None:
        """Load the permanent master dataset and the ML analysis dataset.

        The master dataset contains all canonical records.
        The analysis dataset contains only records approved for ML.
        """
        master_path = ROOT / "data" / "master" / f"{source}_master.csv"
        analysis_path = ROOT / "data" / "processed" / f"{source}_analysis.parquet"

        try:
            master_bytes = _private_asset_bytes("OTSUPPORT_MASTER_DATA_URL")
            if master_bytes is not None:
                self.canonical = pd.read_csv(
                    io.BytesIO(master_bytes),
                    low_memory=False,
                )
            elif master_path.exists():
                self.canonical = pd.read_csv(
                    master_path,
                    low_memory=False,
                )
            else:
                self.canonical = pd.DataFrame()
        except Exception as exc:
            if os.getenv("OTSUPPORT_MASTER_DATA_URL"):
                print(
                    f"Master dataset load failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
)
            self.canonical = pd.DataFrame()

        try:
            analysis_bytes = _private_asset_bytes("OTSUPPORT_ANALYSIS_DATA_URL")
            if analysis_bytes is not None:
                self.analysis = pd.read_parquet(io.BytesIO(analysis_bytes))
            elif analysis_path.exists():
                self.analysis = pd.read_parquet(analysis_path)
            else:
                self.analysis = pd.DataFrame()
        except Exception:
            self.analysis = pd.DataFrame()

        quality_path = ROOT / "reports" / f"quality_{source}.json"
        try:
            quality_bytes = _private_asset_bytes("OTSUPPORT_QUALITY_REPORT_URL")
            if quality_bytes is not None:
                self.quality = json.loads(quality_bytes.decode("utf-8"))
            else:
                self.quality = json.loads(
                    quality_path.read_text(encoding="utf-8")
                )
        except (OSError, json.JSONDecodeError):
            self.quality = {}

        self.scorer.reload()

    @property
    def ready(self):
        return True


state = State()

VERCEL_MODE = os.getenv("VERCEL") == "1" or storage.using_postgres()
VERCEL_SETUP_ERRORS: list[str] = []
if VERCEL_MODE:
    if not storage.database_url():
        VERCEL_SETUP_ERRORS.append(
            "Set DATABASE_URL or POSTGRES_URL to a managed PostgreSQL database.")
    try:
        auth.validate_session_secret()
    except RuntimeError as exc:
        VERCEL_SETUP_ERRORS.append(str(exc))
    if not os.getenv("OTSUPPORT_MASTER_DATA_URL"):
        VERCEL_SETUP_ERRORS.append(
            "Set OTSUPPORT_MASTER_DATA_URL to a private HTTPS master CSV asset.")
    if not os.getenv("OTSUPPORT_ANALYSIS_DATA_URL"):
        VERCEL_SETUP_ERRORS.append(
            "Set OTSUPPORT_ANALYSIS_DATA_URL to the private training parquet asset.")

# Load the last accepted master dataset when the application starts.
# Nothing is uploaded or recalculated just because the app was restarted.
if not VERCEL_SETUP_ERRORS:
    startup_stage = "monitoring database initialization"
    try:
        db.init_db()
        startup_stage = "live database initialization"
        live.init_db()
        startup_stage = "clinical operations database initialization"
        clinical_ops.init_db()
        startup_stage = "case management database initialization"
        case_management.init_db()
        startup_stage = "care coordination database initialization"
        care_coordination.init_db()
        startup_stage = "service delivery database initialization"
        service_delivery.init_db()
        startup_stage = "workforce database initialization"
        workforce.init_db()
        startup_stage = "communications database initialization"
        communications.init_db()
        startup_stage = "outcome measure database initialization"
        outcome_measures.init_db()
        startup_stage = "quality assurance database initialization"
        quality_assurance.init_db()
        startup_stage = "safeguarding database initialization"
        safeguarding.init_db()
        startup_stage = "data governance database initialization"
        data_governance.init_db()
        startup_stage = "clinical reporting database initialization"
        reporting  # reporting uses the shared live database; no separate schema
        startup_stage = "analytics export audit database initialization"
        analytics.init_db()
        startup_stage = "scheduled reporting database initialization"
        report_scheduler.init_db()
        startup_stage = "authentication database initialization"
        auth.init_db()
        if VERCEL_MODE:
            startup_stage = "initial admin setup"
            try:
                auth.bootstrap_admin()
            except RuntimeError as exc:
                VERCEL_SETUP_ERRORS.append(str(exc))

        startup_stage = "dataset loading"
        if MASTER_DATASET.exists() or os.getenv("OTSUPPORT_MASTER_DATA_URL"):
            state.load(SOURCE)
        if VERCEL_MODE and state.canonical.empty:
            VERCEL_SETUP_ERRORS.append(
                "Check OTSUPPORT_MASTER_DATA_URL and private asset access.")
        if VERCEL_MODE and state.analysis.empty:
            VERCEL_SETUP_ERRORS.append(
                "Check OTSUPPORT_ANALYSIS_DATA_URL and private asset access.")
    except Exception as exc:
        if not VERCEL_MODE:
            raise
        print(
            f"Vercel startup failed during {startup_stage} "
            f"({type(exc).__name__})",
            file=sys.stderr,
        )
        VERCEL_SETUP_ERRORS.append(
            "Database initialization failed. Verify its connection URL and availability.")


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

@app.middleware("http")
async def carry_flash(request: Request, call_next):
    """Surface a pending flash, then clear it so it shows exactly once."""
    pending = flash.pop_flash(request)
    request.state.flash = pending
    response = await call_next(request)
    if pending is not None:
        response.delete_cookie(flash.COOKIE_NAME, path="/")
    return response


@app.middleware("http")
async def require_login(request: Request, call_next):
    """Every page needs a session once any user exists.

    The API authenticates with a key instead, and the caregiver check-in with a
    token, so both are exempt here and enforce their own rule.
    """
    path = request.url.path
    if (os.getenv("OTSUPPORT_DEMO_READ_ONLY") == "1"
            and request.method in auth.WRITE_METHODS):
        return JSONResponse(
            {"error": "This public demo is read-only."},
            status_code=403,
        )

    if auth.is_public(path) or path.startswith("/api/"):
        return await call_next(request)

    principal = auth.principal_from_request(request)
    if not principal.authenticated and auth.users_configured():
        if request.method in auth.WRITE_METHODS:
            return JSONResponse({"error": "not signed in"}, status_code=401)
        return RedirectResponse(f"/login?next={path}", status_code=303)

    # Read-only accounts may look at everything and change nothing.
    if request.method in auth.WRITE_METHODS and not principal.can_write:
        return JSONResponse(
            {"error": f"role '{principal.role}' is read-only"}, status_code=403)

    request.state.principal = principal
    return await call_next(request)


@app.middleware("http")
async def deployment_setup_required(request: Request, call_next):
    if VERCEL_SETUP_ERRORS:
        issues = "".join(
            f"<li>{html.escape(message)}</li>"
            for message in VERCEL_SETUP_ERRORS
        )
        return HTMLResponse(
            "<!doctype html><html lang='en'><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            "<title>Deployment setup required</title>"
            "<main style='max-width:680px;margin:12vh auto;padding:32px;"
            "font:16px/1.6 system-ui;color:#172b2d'>"
            "<h1>Deployment setup required</h1>"
            "<p>The app is online, but production storage or private data is "
            "not configured. No clinical records will be written to temporary storage.</p>"
            f"<ul>{issues}</ul>"
            "<p>Set these values in the Vercel project settings, then redeploy.</p>"
            "</main></html>",
            status_code=503,
        )
    return await call_next(request)


def actor_of(request: Request) -> str:
    principal = getattr(request.state, "principal", None)
    if principal and principal.username:
        return principal.username
    return request.headers.get("x-actor", "anonymous")


@app.get("/login", response_class=HTMLResponse)
def login_form(request: Request, next: str = "/", error: str = ""):
    context = base_context(request)
    context.update({"next": next, "error": error,
                    "users_configured": auth.users_configured()})
    return templates.TemplateResponse(request, "login.html", context)


def safe_next(target: str) -> str:
    """Only ever redirect to a path on this site.

    An unvalidated `next` is an open redirect: a crafted login link would send
    someone to an attacker's page immediately after they typed their password,
    which is exactly the moment a convincing fake is most effective.
    """
    if not target or not target.startswith("/") or target.startswith("//"):
        return "/"
    return target


def _cohort_row_has_required_values(row: pd.Series) -> bool:
    """Keep only rows that can actually be shown in the cohort."""
    child_id = row.get("child.id")
    if pd.isna(child_id):
        return False
    if isinstance(child_id, str) and not child_id.strip():
        return False

    for column in ("child.age_months", "ChildsName_First", "ChildsName_Last"):
        if column not in row.index:
            continue
        value = row.get(column)
        if pd.isna(value) or (isinstance(value, str) and not value.strip()):
            return False

    return True


@app.post("/login")
def login_submit(request: Request, username: str = Form(...),
                 password: str = Form(...), next: str = Form("/")):
    destination = safe_next(next)
    user = auth.authenticate(username, password)
    if not user:
        return RedirectResponse(
            f"/login?next={destination}&error=Incorrect+username+or+password",
            status_code=303)
    response = flash.set_flash(
        RedirectResponse(destination, status_code=303),
        f"Signed in as {user.get('display_name') or user['username']}.")
    response.set_cookie(
        auth.COOKIE_NAME, auth.issue_session(user),
        max_age=auth.SESSION_HOURS * 3600, httponly=True, samesite="lax",
        secure=request.url.scheme == "https",
    )
    return response


@app.post("/logout")
def logout(request: Request):
    live.log(actor_of(request), "auth.logout")
    response = flash.redirect("/login", "You have been signed out.", "info")
    response.delete_cookie(auth.COOKIE_NAME)
    return response


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean(value):
    """NaN-safe scalar for templates."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def child_row(child_id: str) -> pd.DataFrame | None:
    # A clean installation may not have a master dataset yet.
    if (state.canonical is None or state.canonical.empty
            or "child.id" not in state.canonical.columns):
        return None
    match = state.canonical.loc[state.canonical["child.id"] == child_id]
    return match.head(1) if len(match) else None


def profile_bars(row: pd.Series) -> list[dict]:
    bars = []
    for domain, items in schema.PERFORMANCE_DOMAINS.items():
        for item in items:
            col = schema.perf_col(domain, item)
            if col not in row.index:
                continue
            value = _clean(row[col])
            raw = _clean(row.get(f"raw.{col}"))
            bars.append({
                "domain": domain.replace("_", " "),
                "item": item.replace("_", " "),
                "severity": value,
                "raw": raw,
                "pct": 0 if value is None else int(round(value * 100)),
            })
    return bars


def markdown_to_html(text: str) -> str:
    """Small renderer for the generated model cards - headings, tables, lists."""
    html: list[str] = []
    in_table = False
    in_list = False

    def close_blocks():
        nonlocal in_table, in_list
        if in_table:
            html.append("</tbody></table>")
            in_table = False
        if in_list:
            html.append("</ul>")
            in_list = False

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            close_blocks()
            continue
        if stripped.startswith("#"):
            close_blocks()
            level = len(stripped) - len(stripped.lstrip("#"))
            html.append(f"<h{min(level + 1, 6)}>{_inline(stripped.lstrip('# '))}</h{min(level + 1, 6)}>")
        elif stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            if not in_table:
                close_blocks()
                html.append("<table><thead><tr>"
                            + "".join(f"<th>{_inline(c)}</th>" for c in cells)
                            + "</tr></thead><tbody>")
                in_table = True
            else:
                html.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
        elif stripped.startswith("- "):
            if not in_list:
                close_blocks()
                html.append("<ul>")
                in_list = True
            html.append(f"<li>{_inline(stripped[2:])}</li>")
        else:
            close_blocks()
            html.append(f"<p>{_inline(stripped)}</p>")
    close_blocks()
    return "\n".join(html)


def _inline(text: str) -> str:
    text = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return text


def base_context(request: Request) -> dict:
    monitoring = db.stats()
    live_stats = live.stats()
    keys_configured = live.api_keys_configured()
    users_configured = auth.users_configured()

    return {
        "request": request,
        "ready": state.ready,
        "source": SOURCE,
        "today": clock.today().isoformat(),
        "timezone": clock.describe(),
        "monitoring": monitoring,
        "live_stats": live_stats,
        "keys_configured": keys_configured,
        "principal": getattr(request.state, "principal", auth.ANONYMOUS),
        "users_configured": users_configured,
        "demo_read_only": os.getenv("OTSUPPORT_DEMO_READ_ONLY") == "1",
        "languages": i18n.LANGUAGES,
        "flash": getattr(request.state, "flash", None),
    }


def _normalise_phone_number(value: str) -> str:
    digits = re.sub(r"\D+", "", str(value or ""))
    if not digits:
        return ""
    if digits.startswith("00"):
        digits = digits[2:]
    return digits.lstrip("0") if len(digits) > 10 else digits


def _monitoring_alert(child_id: str, snapshot: dict | None = None) -> dict:
    """
    Build therapist-facing monitoring flags for a live child.

    These are monitoring rules, not diagnoses:
      - repeated missed sessions
      - cancelled sessions
      - long gap since attended therapy
      - ADL decline
      - high fine-motor impairment
      - multiple impairment/attendance signals
    """
    if snapshot is None:
        child = live.get_child(child_id)
        history = live.assessment_history(child_id)
    else:
        child = snapshot["child"]
        history = snapshot["history"]

    call_status = str((child or {}).get("call_status") or "needs_call").strip().lower()
    latest = history[-1] if history else {}
    previous = history[-2] if len(history) > 1 else {}

    latest_payload = latest.get("payload") or {}
    previous_payload = previous.get("payload") or {}

    # ---------------------------------------------------------
    # Therapy attendance
    # ---------------------------------------------------------
    summary = {
        "attended": 0,
        "missed": 0,
        "cancelled": 0,
        "planned": 0,
    }

    if snapshot is not None:
        summary.update(snapshot["summary"])
    elif hasattr(live, "session_summary"):
        try:
            summary.update(live.session_summary(child_id))
        except Exception:
            pass
    else:
        # Compatibility with the older visit_summary implementation.
        try:
            old = live.visit_summary(child_id)
            summary["attended"] = int(old.get("attended", 0) or 0)
        except Exception:
            pass

    # ---------------------------------------------------------
    # Last attended therapy date
    # ---------------------------------------------------------
    last_attended = None
    recent_sessions = []

    if snapshot is not None:
        last_attended = snapshot.get("last_attended")
    elif hasattr(live, "recent_sessions"):
        try:
            recent_sessions = live.recent_sessions(child_id, limit=100)
        except Exception:
            recent_sessions = []

    for session in recent_sessions:
        if session.get("status") == "attended":
            last_attended = session.get("visited_on")
            break

    if last_attended is None:
        try:
            old = live.visit_summary(child_id)
            last_attended = old.get("last_visit")
        except Exception:
            last_attended = None

    days_since_last_attended = None

    if last_attended:
        try:
            attended_date = date.fromisoformat(str(last_attended))
            days_since_last_attended = (clock.today() - attended_date).days
        except (ValueError, TypeError):
            pass

    # ---------------------------------------------------------
    # Domain means
    # ---------------------------------------------------------
    def domain_mean(payload: dict, domain: str):
        values = []

        for item in schema.PERFORMANCE_DOMAINS.get(domain, []):
            column = schema.perf_col(domain, item)
            value = _clean(payload.get(column))

            if value is not None:
                values.append(float(value))

        if not values:
            return None

        return sum(values) / len(values)

    gross_motor = domain_mean(latest_payload, "gross_motor")
    fine_motor = domain_mean(latest_payload, "fine_motor")
    sensory = domain_mean(latest_payload, "sensory")

    # ---------------------------------------------------------
    # ADL mean
    # 0 = independent
    # 2 = dependent
    # Higher value = greater dependence
    # ---------------------------------------------------------
    def adl_mean(payload: dict):
        values = []

        for domain in schema.ADL_DOMAINS:
            column = schema.adl_col(domain)
            value = _clean(payload.get(column))

            if value is not None:
                values.append(float(value))

        if not values:
            return None

        return sum(values) / len(values)

    latest_adl = adl_mean(latest_payload)
    previous_adl = adl_mean(previous_payload)

    adl_declined = (
        latest_adl is not None
        and previous_adl is not None
        and latest_adl > previous_adl
    )

    # Latest saved ML disengagement prediction.  It is one transparent signal
    # alongside attendance and function, never the only clinical decision.
    disengagement_score = None
    disengagement_band = None
    for prediction in latest.get("predictions") or []:
        if prediction.get("target") == "disengagement":
            disengagement_score = prediction.get("score")
            disengagement_band = prediction.get("band")
            break
    try:
        predicted_risk = float(disengagement_score) if disengagement_score is not None else None
    except (TypeError, ValueError):
        predicted_risk = None

    # ---------------------------------------------------------
    # Call-needed rules
    # ---------------------------------------------------------
    call_reasons = []

    missed = int(summary.get("missed", 0) or 0)
    cancelled = int(summary.get("cancelled", 0) or 0)

    if missed >= 2:
        call_reasons.append(f"{missed} missed therapy sessions")

    if cancelled >= 1:
        call_reasons.append(
            f"{cancelled} cancelled therapy session"
            + ("s" if cancelled != 1 else "")
        )

    if (
        days_since_last_attended is not None
        and days_since_last_attended >= 30
    ):
        call_reasons.append(
            f"{days_since_last_attended} days since last attended therapy"
        )

    if adl_declined:
        call_reasons.append("ADL function has declined")

    fine_motor_high = (
        fine_motor is not None
        and fine_motor >= 0.70
    )

    if fine_motor_high:
        call_reasons.append("Fine-motor impairment remains high")

    if predicted_risk is not None and predicted_risk >= 0.75:
        call_reasons.append("High predicted disengagement risk")

    call_status = str((child or {}).get("call_status") or "needs_call").strip().lower()
    manual_call_needed = bool((child or {}).get("call_needed")) and call_status != "done"
    if call_status == "done":
        call_reasons = []
    elif manual_call_needed:
        call_reasons = [
            "Clinician flagged this child for a call",
            *call_reasons,
        ]

    # A completed manual call clears only the manual flag. New or continuing
    # clinical/attendance signals must still put the child back on the list.
    call_needed = manual_call_needed or bool(call_reasons)

    # ---------------------------------------------------------
    # Disengagement risk signals
    # ---------------------------------------------------------
    risk_signals = []

    if missed >= 2:
        risk_signals.append("repeated missed sessions")

    if cancelled >= 1:
        risk_signals.append("cancelled session")

    if (
        days_since_last_attended is not None
        and days_since_last_attended >= 30
    ):
        risk_signals.append("long gap since attendance")

    if adl_declined:
        risk_signals.append("ADL decline")

    if gross_motor is not None and gross_motor >= 0.70:
        risk_signals.append("high gross-motor impairment")

    if fine_motor is not None and fine_motor >= 0.70:
        risk_signals.append("high fine-motor impairment")

    if sensory is not None and sensory >= 0.70:
        risk_signals.append("high sensory impairment")

    if predicted_risk is not None and predicted_risk >= 0.75:
        risk_signals.append("high predicted disengagement risk")
    elif predicted_risk is not None and predicted_risk >= 0.45:
        risk_signals.append("moderate predicted disengagement risk")

    if len(risk_signals) >= 3:
        disengagement_level = "HIGH"
    elif len(risk_signals) >= 1:
        disengagement_level = "WATCH"
    else:
        disengagement_level = "LOW"

    support_reasons = []
    if adl_declined:
        support_reasons.append("Daily-living independence has declined")
    for label, value in (("Gross-motor", gross_motor), ("Fine-motor", fine_motor), ("Sensory", sensory)):
        if value is not None and value >= 0.70:
            support_reasons.append(f"{label} support need remains high")

    return {
        "child_id": child_id,
        "child_name": (child or {}).get("child_name") or "Unnamed child",
        "display_ref": (child or {}).get("display_ref") or child_id,

        "call_needed": call_needed,
        "call_reasons": call_reasons,

        "disengagement_level": disengagement_level,
        "risk_signals": risk_signals,
        "support_needed": bool(support_reasons),
        "support_reasons": support_reasons,

        "disengagement_score": disengagement_score,
        "disengagement_band": disengagement_band,

        "sessions_attended": int(summary.get("attended", 0) or 0),
        "sessions_missed": missed,
        "sessions_cancelled": cancelled,
        "sessions_planned": int(summary.get("planned", 0) or 0),

        "last_attended": last_attended,
        "days_since_last_attended": days_since_last_attended,

        "gross_motor": gross_motor,
        "fine_motor": fine_motor,
        "sensory": sensory,

        "adl_latest": latest_adl,
        "adl_previous": previous_adl,
        "adl_declined": adl_declined,
    }


_MONITORING_CACHE_SECONDS = 60
_monitoring_cache: tuple[float, list[dict]] | None = None


def _invalidate_monitoring_cache() -> None:
    global _monitoring_cache
    _monitoring_cache = None


def _monitoring_worklist() -> list[dict]:
    """Return all live children needing attention.

    This powers both the dashboard and triage page.  Building it requires
    several clinical-history lookups per child, so reuse a short-lived
    snapshot rather than recomputing it for every page navigation.
    """
    global _monitoring_cache
    now = time.monotonic()
    if _monitoring_cache and now - _monitoring_cache[0] < _MONITORING_CACHE_SECONDS:
        return _monitoring_cache[1]

    results = []

    for child_id, child_snapshot in live.monitoring_snapshot().items():

        if not child_id:
            continue

        try:
            alert = _monitoring_alert(child_id, child_snapshot)
        except Exception:
            continue

        if (
            alert["call_needed"]
            or alert["disengagement_level"] in {"HIGH", "WATCH"}
        ):
            results.append(alert)

    # Call-needed children first, then HIGH, then WATCH.
    results.sort(
        key=lambda x: (
            not x["call_needed"],
            {"HIGH": 0, "WATCH": 1, "LOW": 2}
            .get(x["disengagement_level"], 3),
            -(x["days_since_last_attended"] or 0),
        )
    )

    _monitoring_cache = (now, results)
    return results
# ---------------------------------------------------------------------------
# Routes - overview
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    context = base_context(request)
    if not state.ready:
        return templates.TemplateResponse(request, "setup.html", context)

    canonical, analysis = state.canonical, state.analysis
    quarantined = len(canonical) - len(analysis)

    # The app can start before an assessment export has been loaded.  Treat
    # that state as an empty cohort rather than failing the landing page.
    age = pd.to_numeric(
        analysis.get("child.age_months", pd.Series(dtype="float64")),
        errors="coerce",
    )
    dx_counts = {
        c.split(".")[-1].replace("_", " ").title(): int(analysis[c].sum())
        for c in schema.all_dx_columns() if c in analysis.columns
    }
    dx_counts = dict(sorted(dx_counts.items(), key=lambda kv: -kv[1])[:8])

    models = []
    for name in targets_mod.available():
        meta_path = ROOT / "models" / f"{name}.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        spec = targets_mod.get(name)
        if spec.kind == "survival":
            headline, label = f"{meta.get('c_index', 0):.2f}", "c-index"
            null = None
        else:
            key = "pr_auc" if spec.kind == "binary" else "spearman"
            headline = f"{meta.get('metrics', {}).get(key, 0):.2f}"
            label = key.replace("_", "-")
            null = meta.get("permutation", {}).get("mean")
        default_point = (meta.get("operating_points") or {}).get("default") or {}
        models.append({
            "f1": f"{default_point['f1']:.3f}" if default_point.get("f1") is not None else None,
            "precision": f"{default_point['precision']:.3f}" if default_point.get("precision") is not None else None,
            "recall": f"{default_point['recall']:.3f}" if default_point.get("recall") is not None else None,
            "name": name, "kind": spec.kind, "headline": headline,
            "metric": label, "n": meta.get("n_rows", 0),
            "null": f"{null:.2f}" if null is not None else None,
            "description": spec.description,
        })

    alerts = []

    monitoring_alerts = _monitoring_worklist()
    call_children = [
        x for x in monitoring_alerts
        if x["call_needed"]
    ]
    disengagement_children = [
        x for x in monitoring_alerts
        if x["disengagement_level"] in {"HIGH", "WATCH"}
    ]
    support_children = [x for x in monitoring_alerts if x["support_needed"]]
    support_children = [x for x in monitoring_alerts if x["support_needed"]]

    context.update({
        "n_total": len(canonical),
        "n_analysis": len(analysis),
        "n_quarantined": quarantined,
        "quarantine_pct": round(quarantined / max(len(canonical), 1) * 100, 1),
        "age_median": round(float(age.median()), 1) if age.notna().any() else None,
        "dx_counts": dx_counts,
        "dx_max": max(dx_counts.values()) if dx_counts else 1,
        "models": models,
        "quality": state.quality,
        "monitoring_alerts": monitoring_alerts,
        "call_children": call_children,
        "disengagement_children": disengagement_children,
        "support_children": support_children,
        "support_children": support_children,
    })
    return templates.TemplateResponse(request, "dashboard.html", context)


@app.get("/quality", response_class=HTMLResponse)
def quality_view(request: Request):
    context = base_context(request)
    context["quality"] = state.quality
    return templates.TemplateResponse(request, "quality.html", context)

def _cohort_monitoring(child_id: str) -> dict:
    """
    Build a transparent monitoring summary for one live child.

    This is a therapist-facing monitoring aid, not a diagnosis.
    It combines:
      - therapy attendance
      - days since last attended session
      - change in ADL dependence
      - gross-motor severity
      - fine-motor severity
      - sensory severity
      - latest disengagement model output
    """

    summary = live.session_summary(child_id)

    recent_sessions = live.recent_sessions(child_id, limit=100)

    last_attended_date = None

    for session in recent_sessions:
        if session.get("status") == "attended":
            last_attended_date = session.get("visited_on")
            break

    days_since_last_attended = None

    if last_attended_date:
        try:
            attended_date = date.fromisoformat(str(last_attended_date))
            days_since_last_attended = (
                clock.today() - attended_date
            ).days
        except ValueError:
            days_since_last_attended = None

    history = live.assessment_history(child_id)

    latest_payload = {}
    previous_payload = {}

    if history:
        latest_payload = history[0].get("payload") or {}

        if len(history) > 1:
            previous_payload = history[1].get("payload") or {}

    def domain_mean(payload: dict, domain: str):
        values = []

        for item in schema.PERFORMANCE_DOMAINS.get(domain, []):
            column = schema.perf_col(domain, item)
            value = _clean(payload.get(column))

            if value is not None:
                values.append(float(value))

        if not values:
            return None

        return sum(values) / len(values)

    gross_motor = domain_mean(latest_payload, "gross_motor")
    fine_motor = domain_mean(latest_payload, "fine_motor")
    sensory = domain_mean(latest_payload, "sensory")

    def adl_mean(payload: dict):
        values = []

        for domain in schema.ADL_DOMAINS:
            column = schema.adl_col(domain)
            value = _clean(payload.get(column))

            if value is not None:
                values.append(float(value))

        if not values:
            return None

        return sum(values) / len(values)

    latest_adl = adl_mean(latest_payload)
    previous_adl = adl_mean(previous_payload)

    adl_declined = False

    if latest_adl is not None and previous_adl is not None:
        # ADL is coded 0 = independent, 2 = dependent.
        # Therefore a higher value means more dependence.
        adl_declined = latest_adl > previous_adl

    # Fine-motor severity threshold.
    fine_motor_high = (
        fine_motor is not None
        and fine_motor >= 0.70
    )

    # Identify attendance concerns.
    missed_sessions = summary.get("missed", 0)
    cancelled_sessions = summary.get("cancelled", 0)

    call_reasons = []

    if missed_sessions >= 2:
        call_reasons.append(
            f"{missed_sessions} missed sessions"
        )

    if cancelled_sessions >= 1:
        call_reasons.append(
            f"{cancelled_sessions} cancelled session"
            + ("s" if cancelled_sessions != 1 else "")
        )

    if (
        days_since_last_attended is not None
        and days_since_last_attended >= 30
    ):
        call_reasons.append(
            f"{days_since_last_attended} days since last attended therapy"
        )

    if adl_declined:
        call_reasons.append("ADL function declined")

    if fine_motor_high:
        call_reasons.append(
            "Fine motor impairment remains high"
        )

    manual_call_needed = bool((live.get_child(child_id) or {}).get("call_needed"))
    if manual_call_needed:
        call_reasons = [
            "Clinician flagged this child for a call",
            *call_reasons,
        ]

    call_needed = manual_call_needed or (len(call_reasons) > 0)

    # ---------------------------------------------------------
    # Clinical disengagement-monitoring signals
    # ---------------------------------------------------------

    risk_signals = []

    if missed_sessions >= 2:
        risk_signals.append("repeated missed sessions")

    if cancelled_sessions >= 1:
        risk_signals.append("cancelled session")

    if (
        days_since_last_attended is not None
        and days_since_last_attended >= 30
    ):
        risk_signals.append("long gap since attendance")

    if adl_declined:
        risk_signals.append("ADL decline")

    if gross_motor is not None and gross_motor >= 0.70:
        risk_signals.append("high gross-motor impairment")

    if fine_motor is not None and fine_motor >= 0.70:
        risk_signals.append("high fine-motor impairment")

    if sensory is not None and sensory >= 0.70:
        risk_signals.append("high sensory impairment")

    # Latest saved ML disengagement prediction.
    disengagement_score = None
    disengagement_band = None

    latest_predictions = (
        live.latest_assessment(child_id) or {}
    ).get("predictions", [])

    for prediction in latest_predictions:
        if prediction.get("target") == "disengagement":
            disengagement_score = prediction.get("score")
            disengagement_band = prediction.get("band")
            break

    # Transparent monitoring level.
    if len(risk_signals) >= 3:
        disengagement_level = "HIGH"
    elif len(risk_signals) >= 1:
        disengagement_level = "WATCH"
    else:
        disengagement_level = "LOW"

    return {
        "sessions_attended": summary.get("attended", 0),
        "sessions_missed": missed_sessions,
        "sessions_planned": summary.get("planned", 0),
        "sessions_cancelled": cancelled_sessions,

        "last_attended": last_attended_date,
        "days_since_last_attended": days_since_last_attended,

        "gross_motor": gross_motor,
        "fine_motor": fine_motor,
        "sensory": sensory,

        "adl_latest": latest_adl,
        "adl_previous": previous_adl,
        "adl_declined": adl_declined,

        "fine_motor_high": fine_motor_high,

        "call_needed": call_needed,
        "call_reasons": call_reasons,

        "risk_signals": risk_signals,
        "disengagement_level": disengagement_level,
        "disengagement_score": disengagement_score,
        "disengagement_band": disengagement_band,
    }
# ---------------------------------------------------------------------------
# Routes - cohort and child
# ---------------------------------------------------------------------------

@app.get("/cohort", response_class=HTMLResponse)
def cohort(
    request: Request,
    q: str = "",
    include_quarantined: bool = False,
    dx: str = "",
    home_programme: str = "",
    page: int = 1,
):
    context = base_context(request)

    if not state.ready:
        return templates.TemplateResponse(request, "setup.html", context)

    frame = state.canonical if include_quarantined else state.analysis
    frame = frame.copy()

    if frame is not None:
        frame = frame[frame.apply(_cohort_row_has_required_values, axis=1)]
        if "ChildsName_First" in frame.columns or "ChildsName_Last" in frame.columns:
            first = frame.get("ChildsName_First", pd.Series("", index=frame.index))
            last = frame.get("ChildsName_Last", pd.Series("", index=frame.index))
            full_name = (
                first.fillna("").astype(str).str.strip()
                + " "
                + last.fillna("").astype(str).str.strip()
            ).str.strip()
            frame = frame[full_name.astype(bool)]

    # ---------------------------------------------------------
    # Search by child ID, admission/reference number, or name
    # ---------------------------------------------------------
    if q:
        search_value = q.strip().lower()

        search_columns = [
            column
            for column in [
                "child.id",
                "FurahaAdmissionsAllClinics_Id",
                "AdmissionNumber",
                "ChildsName_First",
                "ChildsName_Last",
            ]
            if column in frame.columns
        ]

        if search_columns:
            mask = pd.Series(False, index=frame.index)

            for column in search_columns:
                mask = mask | (
                    frame[column]
                    .astype(str)
                    .str.contains(search_value, case=False, na=False)
                )

            frame = frame[mask]

    if dx and f"dx.{dx}" in frame.columns:
        frame = frame[frame[f"dx.{dx}"].astype(bool)]

    if "summary_severity" in frame.columns:
        frame = frame.sort_values(
            "summary_severity",
            ascending=False,
        )

    perf = [
        c
        for c in schema.all_performance_columns()
        if c in frame.columns
    ]

    frame["_severity"] = (
        frame[perf].mean(axis=1)
        if perf
        else np.nan
    )

    frame = frame.sort_values(
        "_severity",
        ascending=False,
    )

    rows = []
    for _, record in frame.iterrows():
        first = str(record.get("ChildsName_First") or "").strip()
        last = str(record.get("ChildsName_Last") or "").strip()
        name = f"{first} {last}".strip()
        child_id = str(record.get("child.id") or "").strip()
        if not child_id or not name:
            continue
        diagnoses = [
            column.split(".")[-1].replace("_", " ").title()
            for column in schema.all_dx_columns()
            if column in record.index and bool(record[column])
        ]
        age_months = _clean(record.get("child.age_months"))
        severity = _clean(record.get("_severity"))
        rows.append({
            "id": child_id,
            "name": name,
            "age": (round(float(age_months) / 12, 1)
                    if age_months is not None else None),
            "age_months": age_months,
            "severity": severity,
            "dx": diagnoses,
            "quarantined": False,
            "referral": None,
            "url": f"/live/{child_id}",
            "_live": True,
            "sessions_attended": 0, "sessions_missed": 0,
            "sessions_planned": 0, "sessions_cancelled": 0,
            "last_attended": None, "days_since_last_attended": None,
            "gross_motor": None, "fine_motor": None, "sensory": None,
            "adl_latest": None, "adl_previous": None, "adl_declined": False,
            "call_needed": False, "call_reasons": [],
            "disengagement_level": "LOW", "disengagement_score": None,
            "disengagement_band": None, "has_home_programme": False,
            "home_programmes": [],
        })

    # Include children created through Intake.  Do not load monitoring data
    # yet: that is several database reads per child and only the current page
    # needs it.
    existing_ids = {row["id"] for row in rows}
    search_value = q.strip().lower()
    for child in live.list_children():
        child_id = str(child.get("child_id") or "").strip()
        name = str(child.get("child_name") or "").strip()
        reference = str(child.get("display_ref") or "").strip()
        if not child_id or not name or child_id in existing_ids:
            continue
        if search_value and search_value not in " ".join((name, child_id, reference)).lower():
            continue
        # The programme filter is the only case that requires looking up all
        # children before pagination.
        if home_programme:
            programmes = db.get_programmes(child_id)
            if home_programme == "yes" and not programmes:
                continue
            if home_programme == "no" and programmes:
                continue
        rows.append({    
            "id": child_id,
            "name": name,
            "age": child.get("age"),
            "severity_label": child.get("severity"),
            "diagnosis": child.get("diagnosis"),
            "age_months": None,
            "severity": None,
            "dx": [],
            "quarantined": False,
            "referral": None,
            "url": f"/live/{child_id}",
            "_live": True,
})

    per_page = 25
    total = len(rows)
    pages = max(1, (total + per_page - 1) // per_page)
    page = max(1, min(page, pages))
    rows = rows[(page - 1) * per_page: page * per_page]
    for row in rows:
        if not row.pop("_live", False):
            continue
        child_id = row["id"]
        programmes = db.get_programmes(child_id)
        row.update(_cohort_monitoring(child_id))
        row["has_home_programme"] = bool(programmes)
        row["home_programmes"] = programmes
    context.update({
        "rows": rows, "total": total, "page": page, "pages": pages,
        "q": q, "dx": dx, "include_quarantined": include_quarantined,
        "home_programme": home_programme,
        "dx_options": [column.split(".")[-1] for column in schema.all_dx_columns()],
    })
    return templates.TemplateResponse(request, "cohort.html", context)

@app.get("/child/{child_id}", response_class=HTMLResponse)
def child_detail(request: Request, child_id: str):
    context = base_context(request)
    row = child_row(child_id)
    if row is None:
        context["message"] = f"No child with id {child_id}"
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)

    series = row.iloc[0]
    predictions = state.scorer.score(row) if state.scorer.available else []

    adl_now = []
    for domain in schema.ADL_DOMAINS:
        col = schema.adl_col(domain)
        if col in series.index:
            value = _clean(series[col])
            adl_now.append({
                "domain": domain.replace("_", " "),
                "value": value,
                "label": (
                    db.DEPENDENCE_LABELS.get(int(value), "-")
                    if value is not None
                    else "not recorded"
                ),
            })

    context.update({
        "child_id": child_id,
        "quarantined": bool(series.get("qa.is_default_vector", False)),
        "age_months": _clean(series.get("child.age_months")),
        "dx": [c.split(".")[-1].replace("_", " ").title()
               for c in schema.all_dx_columns() if c in series.index and bool(series[c])],
        "flags": [c.split(".")[-1].title()
                  for c in schema.all_flag_columns() if c in series.index and series[c] is True],
        "bars": profile_bars(series),
        "adl_now": adl_now,
        "predictions": predictions,
        "narrative": {
            "chief_complaint": _clean(series.get("text.chief_complaint")),
            "ot_problems": _clean(series.get("text.ot_problems")),
            "intervention_plan": _clean(series.get("text.intervention_plan")),
            "home_programme": _clean(series.get("text.home_programme")),
            "diagnosis": _clean(series.get("text.diagnosis_raw")),
        },
        "programmes": db.get_programmes(child_id),
        "logs": db.recent_logs(child_id),
        "engagement": db.engagement(child_id),
        "session_summary": live.session_summary(child_id),
        "upcoming_sessions": live.upcoming_sessions(child_id),
        "recent_sessions": live.recent_sessions(child_id),
        "adl_trend": db.adl_trend(child_id),
        "adl_domains": db.ADL_DOMAINS,
        "programme_domains": db.PROGRAMME_DOMAINS,
        "dependence_labels": db.DEPENDENCE_LABELS,
    })
    return templates.TemplateResponse(request, "child.html", context)


@app.get("/child/{child_id}/download")
def download_child_excel(request: Request, child_id: str):
    child = live.get_child(child_id)

    if not child:
        return flash.redirect(
            "/cohort",
            f"Child {child_id} was not found.",
        )

    output = io.BytesIO()

    live.export_child_excel(
        child_id=child_id,
        destination=output,
    )

    output.seek(0)

    filename = f"{child_id}_child_record.xlsx"

    return StreamingResponse(
        output,
        media_type=(
            "application/vnd.openxmlformats-officedocument"
            ".spreadsheetml.sheet"
        ),
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        },
    )


# ---------------------------------------------------------------------------
# Routes - reassessment of existing children
# ---------------------------------------------------------------------------
@app.get("/assess", response_class=HTMLResponse)
def assess_form(request: Request, q: str = ""):
    context = base_context(request)

    children = live.list_children()

    search = q.strip().lower()

    if search:
        children = [
            child
            for child in children
            if search in " ".join([
                str(child.get("child_name") or ""),
                str(child.get("child_id") or ""),
                str(child.get("display_ref") or ""),
            ]).lower()
        ]

    context.update({
        "children": children,
        "q": q,
    })

    return templates.TemplateResponse(
        request,
        "assess.html",
        context,
    )


@app.get("/reassessment/{child_id}", response_class=HTMLResponse)
def reassessment_form(
    request: Request,
    child_id: str,
):
    """
    Opens the reassessment form on a separate page
    for an existing child.
    """
    context = base_context(request)

    child = live.get_child(child_id)

    if child is None:
        context["message"] = f"Child {child_id} was not found."
        return templates.TemplateResponse(
            request,
            "notfound.html",
            context,
            status_code=404,
        )

    latest = live.latest_assessment(child_id)
    history = live.assessment_history(child_id)

    session_summary = {
        "total": 0,
        "attended": 0,
        "missed": 0,
        "planned": 0,
        "cancelled": 0,
    }

    session_summary = live.session_summary(child_id)
    upcoming_sessions = live.upcoming_sessions(child_id)
    recent_sessions = live.recent_sessions(child_id)

    latest_payload = (latest or {}).get("payload", {})

    dx_selected = {
        c.split(".")[-1]
        for c in schema.all_dx_columns()
        if latest_payload.get(c)
    }

    flag_selected = {
        name
        for name in schema.PROBLEM_FLAGS
        if latest_payload.get(schema.flag_col(name))
    }

    age_years = None

    if child.get("date_of_birth"):
        age_months = _age_months_from_dob(
            child.get("date_of_birth")
        )

        if age_months is not None:
            age_years = round(age_months / 12, 1)

    context.update({
        "children": [],
        "q": "",

        "selected_child": child,
        "child": child,
        "child_id": child_id,

        "latest": latest,
        "history": history,
        "latest_payload": latest_payload,

        "dx_selected": dx_selected,
        "flag_selected": flag_selected,

        "age_years": age_years,

        "session_summary": session_summary,
        "upcoming_sessions": upcoming_sessions,
        "recent_sessions": recent_sessions,

        "domains": schema.PERFORMANCE_DOMAINS,

        "dx_options": [
            c.split(".")[-1]
            for c in schema.all_dx_columns()
        ],

        "flags": schema.PROBLEM_FLAGS,

        # Keeps the form blank for the new reassessment,
        # while previous information remains available above.
        "submitted": {},
    })

    return templates.TemplateResponse(
        request,
        "assess.html",
        context,
    )


@app.post("/assess")
async def assess_submit(request: Request):
    """
    Save a reassessment for an EXISTING child.

    No new child is created here.
    """
    form = await request.form()

    child_id = str(form.get("child_id", "")).strip()

    if not child_id:
        return flash.redirect(
            "/assess",
            "Please select a child first.",
            "warning",
        )

    child = live.get_child(child_id)

    if child is None:
        return flash.redirect(
            "/assess",
            f"Child {child_id} was not found.",
            "error",
        )

    actor = actor_of(request)

    try:
        payload = _validated_payload_from_form(form)
    except ValueError as exc:
        return flash.redirect(
            f"/reassessment/{child_id}",
            str(exc),
            "error",
        )

    # Validate submitted clinical values before changing the child record,
    # scoring the assessment, or persisting any part of the submission.
    issues = clinical_ops.validate_assessment_payload(payload)
    if issues:
        detail = "; ".join(
            f"{issue['field']}: {issue['message']}" for issue in issues[:5]
        )
        return flash.redirect(
            f"/reassessment/{child_id}",
            f"Assessment was not saved because {len(issues)} field(s) need correction.",
            "warning",
            detail=detail,
        )

    # Update the existing child's Date of Birth only after payload validation.
    date_of_birth = str(form.get("date_of_birth", "")).strip() or None

    if date_of_birth:
        live.update_child_date_of_birth(
            child_id=child_id,
            date_of_birth=date_of_birth,
            actor=actor,
        )
        child = live.get_child(child_id)

    # Always calculate the current age from the child's stored DOB.
    derived_age = _age_months_from_dob(child.get("date_of_birth"))
    if derived_age is not None:
        payload["child.age_months"] = derived_age

    predictions = _score_payload(payload)

    assessment_id_raw = str(form.get("assessment_id", "")).strip()

    if assessment_id_raw:
        try:
            assessment_id = int(assessment_id_raw)
        except ValueError:
            return flash.redirect(
                f"/reassessment/{child_id}",
                "Invalid assessment ID.",
                "error",
            )

        updated = live.update_assessment(
            assessment_id=assessment_id,
            child_id=child_id,
            payload=payload,
            predictions=_predictions_as_dicts(predictions),
            assessed_on=str(form.get("assessed_on", "")).strip() or None,
            assessed_by=actor,
            notes=str(form.get("notes", "")).strip(),
        )

        if not updated:
            return flash.redirect(
                f"/reassessment/{child_id}",
                f"Assessment {assessment_id} was not found for this child.",
                "error",
            )

        save_message = f"Assessment {assessment_id} updated successfully."
        save_detail = (
            "The existing assessment was updated. "
            "No duplicate assessment was created."
        )
    else:
        assessment_id = live.save_assessment(
            child_id=child_id,
            payload=payload,
            predictions=_predictions_as_dicts(predictions),
            assessed_on=str(form.get("assessed_on", "")).strip() or None,
            assessed_by=actor,
            notes=str(form.get("notes", "")).strip(),
        )

        save_message = f"Reassessment {assessment_id} saved successfully."
        save_detail = (
            "The reassessment was added to the existing child's history. "
            "No new child record was created."
        )

    # Optional: schedule the child's next therapy session.
    next_session_date = str(
        form.get("next_session_date", "")
    ).strip()

    if next_session_date:
        live.record_visit(
            child_id=child_id,
            visited_on=next_session_date,
            kind="therapy",
            attended=False,
            status="planned",
            note=str(
                form.get("next_session_note", "")
            ).strip(),
            actor=actor,
        )

    # Refresh application state.
    state.load()

    return flash.redirect(
        f"/live/{child_id}",
        save_message,
        detail=save_detail,
    )

# ---------------------------------------------------------------------------
# Routes - model cards
# ---------------------------------------------------------------------------

@app.get("/models", response_class=HTMLResponse)
def models_index(request: Request):
    context = base_context(request)
    cards = []
    for name in targets_mod.available():
        path = ROOT / "reports" / f"model_card_{name}.md"
        spec = targets_mod.get(name)
        cards.append({"name": name, "kind": spec.kind,
                      "description": spec.description, "exists": path.exists()})
    context["cards"] = cards
    return templates.TemplateResponse(request, "models.html", context)


@app.get("/models/{target}", response_class=HTMLResponse)
def model_card(request: Request, target: str):
    context = base_context(request)
    path = ROOT / "reports" / f"model_card_{target}.md"
    if not path.exists():
        context["message"] = f"No model card for {target}. Run: otsupport train"
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)
    context.update({"target": target,
                    "card_html": markdown_to_html(path.read_text(encoding="utf-8"))})
    return templates.TemplateResponse(request, "card.html", context)


# ---------------------------------------------------------------------------
# Routes - live clinical use
# ---------------------------------------------------------------------------

def _payload_from_form(form) -> dict:
    """Turn an assessment form submission into canonical fields."""
    row = blank_assessment()
    age_years = form.get("age_years", "")
    if age_years:
        try:
            age_months = float(age_years) * 12.0
        except (TypeError, ValueError):
            raise ValueError("age_years must be numeric.") from None
        if not np.isfinite(age_months):
            raise ValueError("age_years must be a finite number.")
        row["child.age_months"] = age_months
    for domain, items in schema.PERFORMANCE_DOMAINS.items():
        for item in items:
            key = f"perf.{domain}.{item}"
            value = form.get(key, "")
            if value != "":
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"{key} must be numeric.") from None
                if not np.isfinite(number):
                    raise ValueError(f"{key} must be a finite number.")
                row[key] = number
    for domain in schema.ADL_DOMAINS:
        value = form.get(f"adl.{domain}", "")
        if value != "":
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"adl.{domain} must be numeric.") from None
            if not np.isfinite(number):
                raise ValueError(f"adl.{domain} must be a finite number.")
            row[schema.adl_col(domain)] = number
    for code in schema.DX_CODES:
        row[schema.dx_col(code)] = form.get(f"dx.{code}") == "on"
    for name in schema.PROBLEM_FLAGS:
        row[schema.flag_col(name)] = form.get(f"flag.{name}") == "on"
    for key in ["child.delivery_mode", "child.payment_status"]:
        if form.get(key):
            row[key] = form.get(key)
    return row


def _validated_payload_from_form(form) -> dict:
    """Parse and validate before any child or assessment data is written."""
    payload = _payload_from_form(form)
    issues = clinical_ops.validate_assessment_payload(payload)
    if issues:
        summary = "; ".join(
            f"{issue['field']}: {issue['message']}" for issue in issues[:3]
        )
        if len(issues) > 3:
            summary += f"; and {len(issues) - 3} more issue(s)"
        raise ValueError(summary)
    return payload


def _score_payload(payload: dict) -> list:
    frame = pd.DataFrame([payload])
    return state.scorer.score(frame) if state.scorer.available else []


def _stored_as_predictions(rows: list[dict]):
    """Rebuild Prediction-shaped objects from what was saved at assessment time."""
    from otsupport.serving import Contribution, Prediction

    out = []
    for row in rows or []:
        out.append(Prediction(
            target=row.get("target", ""),
            kind=row.get("kind", "binary"),
            headline=row.get("headline", ""),
            score=float(row.get("score") or 0.0),
            band=row.get("band", "low"),
            contributions=[
                Contribution(c.get("label", ""), 0.0, float(c.get("effect") or 0.0))
                for c in row.get("contributions", [])
            ],
            caveat=row.get("caveat", ""),
        ))
    return out


def _predictions_as_dicts(predictions) -> list[dict]:
    return [{
        "target": p.target, "kind": p.kind, "headline": p.headline,
        "score": round(p.score, 4), "band": p.band, "caveat": p.caveat,
        "contributions": [{"label": c.label, "effect": round(c.effect, 4)}
                          for c in p.contributions],
    } for p in predictions]


def _age_months_from_dob(dob: str | None) -> float | None:
    if not dob:
        return None
    try:
        born = date.fromisoformat(dob)
    except ValueError:
        return None
    return round((clock.today() - born).days / 30.437, 1)


def _disengagement_risk_lookup() -> dict[str, float]:
    """Latest predicted disengagement score per live child, for the worklist."""
    lookup: dict[str, float] = {}
    for entry in live.all_assessments():
        child_id = entry["child_id"]
        if child_id in lookup:
            continue
        for prediction in entry.get("predictions") or []:
            if prediction.get("target") == "disengagement":
                lookup[child_id] = float(prediction.get("score") or 0.0)
    return lookup


@app.get("/intake", response_class=HTMLResponse)
def intake_form(request: Request):
    context = base_context(request)
    context.update({
        "domains": schema.PERFORMANCE_DOMAINS,
        "dx_options": [c.split(".")[-1] for c in schema.all_dx_columns()],
        "adl_domains": schema.ADL_DOMAINS,
        "flags": schema.PROBLEM_FLAGS,
        "dependence_labels": db.DEPENDENCE_LABELS,
        "recent": live.list_children()[:10],
    })
    return templates.TemplateResponse(request, "intake.html", context)


@app.post("/intake")
async def intake_submit(request: Request):
    form = await request.form()
    actor = actor_of(request)

    try:
        payload = _validated_payload_from_form(form)
    except ValueError as exc:
        return flash.redirect("/intake", str(exc), "error")

    child_id = live.register_child(
        display_ref=str(form.get("display_ref", "")).strip(),
        child_name=str(form.get("child_name", "")).strip(),
        age=str(form.get("age", "")).strip(),
        severity=str(form.get("severity", "")).strip(),
        diagnosis=str(form.get("diagnosis", "")).strip(),
        date_of_birth=str(form.get("date_of_birth", "")) or None,
        sex=str(form.get("sex", "")) or None,
        guardian_relationship=str(
            form.get("child.guardian_relationship", "")
        ),
        guardian_phone=str(
            form.get("child.guardian_phone", "")
        ).strip(),
        delivery_mode=str(form.get("child.delivery_mode", "")),
        payment_status=str(form.get("child.payment_status", "")),
        actor=actor,
    )

    derived_age = _age_months_from_dob(
        str(form.get("date_of_birth", ""))
    )

    if derived_age is not None:
        payload["child.age_months"] = derived_age

    predictions = _score_payload(payload)

    live.save_assessment(
        child_id,
        payload,
        _predictions_as_dicts(predictions),
        assessed_on=str(form.get("assessed_on", "")) or None,
        assessed_by=actor,
        notes=str(form.get("notes", "")).strip(),
    )

    live.record_consent(
        child_id,
        str(form.get("consent_data_use", "")) == "on",
        str(form.get("consent_decision_support", "")) == "on",
        actor=actor,
    )

    # Live children are read directly by cohort and triage.
    # Do not reload the historical data export here.
    _invalidate_monitoring_cache()

    return flash.redirect(
        f"/live/{child_id}",
        f"Registered {child_id} and scored the assessment.",
        detail="The child is now in the cohort and the triage worklist.",
    )

@app.get("/live/{child_id}/assessment/{assessment_id:int}", response_class=HTMLResponse)
def assessment_detail(request: Request, child_id: str, assessment_id: int):
    context = base_context(request)
    child = live.get_child(child_id)
    if child is None:
        context["message"] = f"No live record for {child_id}"
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)

    entry = None
    for item in live.assessment_history(child_id):
        if int(item.get("id") or -1) == assessment_id:
            entry = item
            break

    if entry is None:
        context["message"] = f"Assessment {assessment_id} was not found for {child_id}."
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)

    payload = entry.get("payload", {})
    bars = []
    for domain, items in schema.PERFORMANCE_DOMAINS.items():
        for item in items:
            column = schema.perf_col(domain, item)
            value = _clean(payload.get(column))
            bars.append({
                "domain": domain.replace("_", " "),
                "item": item.replace("_", " "),
                "severity": value,
                "raw": None,
                "pct": 0 if value is None else int(round(float(value) * 100)),
            })

    context.update({
        "child": child,
        "child_id": child_id,
        "assessment": entry,
        "bars": bars,
        "age_months": _clean(payload.get("child.age_months")),
        "dx": [c.split(".")[-1].replace("_", " ").title()
               for c in schema.all_dx_columns() if payload.get(c)],
        "readings": interpret.read_all(_stored_as_predictions(entry.get("predictions", []))) if entry.get("predictions") else [],
        "overall": interpret.overall(interpret.read_all(_stored_as_predictions(entry.get("predictions", [])))) if entry.get("predictions") else None,
        "assessment_id": assessment_id,
        "show_feedback": False,
    })
    return templates.TemplateResponse(request, "assessment_detail.html", context)


@app.get("/live/{child_id}", response_class=HTMLResponse)
def live_child(
    request: Request, child_id: str,
    from_date: str = "", to_date: str = "",
):
    context = base_context(request)
    child = live.get_child(child_id)
    if child is None:
        context["message"] = f"No live record for {child_id}"
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)

    live.log(actor_of(request), "child.view", child_id)
    clinical_report_error = None
    try:
        clinical_report = clinical_ops.longitudinal_progress_report(
            child_id, from_date=from_date or None, to_date=to_date or None,
        )
    except ValueError as exc:
        clinical_report_error = str(exc)
        clinical_report = clinical_ops.longitudinal_progress_report(child_id)

    latest = live.latest_assessment(child_id)
    history = live.assessment_history(child_id)
    payload = (latest or {}).get("payload", {})

    bars = []
    for domain, items in schema.PERFORMANCE_DOMAINS.items():
        for item in items:
            column = schema.perf_col(domain, item)
            # Unassessed items arrive as NaN, not None - int(nan) raises.
            value = _clean(payload.get(column))
            bars.append({
                "domain": domain.replace("_", " "),
                "item": item.replace("_", " "),
                "severity": value,
                "raw": None,
                "pct": 0 if value is None else int(round(float(value) * 100)),
            })

    risk = next((p["score"] for p in (latest or {}).get("predictions", [])
                 if p.get("target") == "disengagement"), None)

    # Stored predictions are plain dicts; the interpreter works on prediction
    # objects, so restore the shape rather than duplicating the wording here.
    stored = _stored_as_predictions((latest or {}).get("predictions", []))
    readings = interpret.read_all(stored) if stored else []

    context.update({
        "child": child,
        "child_id": child_id,
        "latest": latest,
        "history": history,
        "bars": bars,
        "age_months": _clean(payload.get("child.age_months")),
        "dx": [c.split(".")[-1].replace("_", " ").title()
               for c in schema.all_dx_columns() if payload.get(c)],
        "triage": triage.assess_child(child_id, risk=risk,
                                      display_ref=child.get("display_ref", "")),
        "programmes": db.get_programmes(child_id),
        "tokens": live.child_tokens(child_id),
        "logs": db.recent_logs(child_id),
        "engagement": db.engagement(child_id),
        "visits": live.visit_summary(child_id),
        "session_summary": live.session_summary(child_id),
        "upcoming_sessions": live.upcoming_sessions(child_id),
        "recent_sessions": live.recent_sessions(child_id),
        "adl_domains": db.ADL_DOMAINS,
        "programme_domains": db.PROGRAMME_DOMAINS,
        "dependence_labels": db.DEPENDENCE_LABELS,
        "readings": readings,
        "overall": interpret.overall(readings) if readings else None,
        "assessment_id": latest["id"] if latest else None,
        "show_feedback": True,
        "feedback": live.feedback_for_assessment(latest["id"]) if latest else {},
        "outcomes": live.outcomes_for_child(child_id),
        "clinical_plans": [clinical_ops.get_therapy_plan(p["id"]) for p in clinical_ops.list_therapy_plans(child_id)],
        "clinical_practice_report": clinical_ops.activity_practice_report(child_id),
        "clinical_domains": sorted(clinical_ops.DOMAINS),
        "clinical_observations": clinical_ops.outcome_timeline(child_id),
        "clinical_progress": clinical_ops.child_progress_summary(child_id),
        "clinical_report": clinical_report,
        "clinical_report_error": clinical_report_error,
        "clinical_appointments": clinical_ops.list_appointments(
            datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).isoformat(),
            "2100-01-01T00:00:00", child_id=child_id,
        ),
        "erase_error": request.query_params.get("erase_error"),
        "targets": targets_mod.available(),
        "call_needed": str((child or {}).get("call_status") or "needs_call").lower() == "needs_call",
        "call_status": str((child or {}).get("call_status") or "needs_call").lower(),
    })
    return templates.TemplateResponse(request, "live_child.html", context)


@app.post("/live/{child_id}/clinical-plan")
def add_clinical_plan(
    request: Request,
    child_id: str,
    title: str = Form(...),
    goal: str = Form(...),
    start_on: str = Form(...),
    review_on: str = Form(""),
    activity: str = Form(...),
    domain: str = Form("gross_motor"),
    frequency_per_week: int = Form(3),
    duration_minutes: int = Form(15),
    success_criteria: str = Form(...),
):
    if live.get_child(child_id) is None:
        return flash.redirect("/cohort", f"Child {child_id} was not found.", "error")
    try:
        clinical_ops.create_therapy_plan(
            child_id=child_id,
            title=title,
            goal=goal,
            start_on=start_on,
            review_on=review_on or None,
            created_by=actor_of(request),
            activities=[{
                "activity": activity,
                "domain": domain,
                "frequency_per_week": frequency_per_week,
                "duration_minutes": duration_minutes,
                "success_criteria": success_criteria,
            }],
        )
    except (TypeError, ValueError) as exc:
        return flash.redirect(f"/live/{child_id}", f"Therapy plan not saved: {exc}", "warning")
    return flash.redirect(f"/live/{child_id}", "Therapy plan saved as a draft.")


@app.post("/live/{child_id}/clinical-plan/{plan_id}/status")
def set_clinical_plan_status(
    request: Request, child_id: str, plan_id: int, status: str = Form(...)
):
    plan = clinical_ops.get_therapy_plan(plan_id)
    if plan is None or plan["child_id"] != child_id:
        return flash.redirect(f"/live/{child_id}", "Therapy plan was not found for this child.", "error")
    try:
        clinical_ops.change_plan_status(plan_id, status, actor_of(request))
    except (TypeError, ValueError) as exc:
        return flash.redirect(f"/live/{child_id}", f"Plan status not changed: {exc}", "warning")
    return flash.redirect(f"/live/{child_id}", f"Therapy plan status changed to {status}.")


@app.post("/live/{child_id}/clinical-plan/{plan_id}/activity/{activity_id}/practice")
def record_clinical_activity_practice(
    request: Request, child_id: str, plan_id: int, activity_id: int,
    performed_on: str = Form(...), status: str = Form(...),
    repetitions: str = Form(""), duration_minutes: str = Form(""),
    assistance_level: str = Form(""), note: str = Form(""),
):
    if live.get_child(child_id) is None:
        return flash.redirect("/cohort", f"Child {child_id} was not found.", "error")
    plan = clinical_ops.get_therapy_plan(plan_id)
    if plan is None or plan["child_id"] != child_id:
        return flash.redirect(f"/live/{child_id}", "Therapy plan was not found for this child.", "error")
    try:
        clinical_ops.record_activity_practice(
            plan_id=plan_id, activity_id=activity_id,
            performed_on=performed_on, status=status,
            repetitions=repetitions or None,
            duration_minutes=duration_minutes or None,
            assistance_level=assistance_level, note=note,
            recorded_by=actor_of(request),
        )
    except (TypeError, ValueError) as exc:
        return flash.redirect(f"/live/{child_id}", f"Practice entry not saved: {exc}", "warning")
    return flash.redirect(f"/live/{child_id}", "Home programme practice recorded.")


@app.post("/live/{child_id}/clinical-observation")
def add_clinical_observation(
    request: Request,
    child_id: str,
    domain: str = Form(...),
    measure: str = Form(...),
    value: float = Form(...),
    unit: str = Form(""),
    observed_on: str = Form(...),
    note: str = Form(""),
):
    if live.get_child(child_id) is None:
        return flash.redirect("/cohort", f"Child {child_id} was not found.", "error")
    try:
        clinical_ops.record_observation(
            child_id=child_id, domain=domain, measure=measure, value=value,
            unit=unit, observed_on=observed_on, note=note,
            recorded_by=actor_of(request),
        )
    except (TypeError, ValueError) as exc:
        return flash.redirect(f"/live/{child_id}", f"Observation not saved: {exc}", "warning")
    return flash.redirect(f"/live/{child_id}", "Outcome observation recorded.")


@app.post("/live/{child_id}/appointment")
def add_clinical_appointment(
    request: Request,
    child_id: str,
    therapist: str = Form(...),
    starts_at: str = Form(...),
    ends_at: str = Form(...),
    appointment_type: str = Form("therapy"),
    notes: str = Form(""),
):
    if live.get_child(child_id) is None:
        return flash.redirect("/cohort", f"Child {child_id} was not found.", "error")
    try:
        clinical_ops.schedule_appointment(
            child_id=child_id, therapist=therapist, starts_at=starts_at,
            ends_at=ends_at, appointment_type=appointment_type,
            notes=notes, created_by=actor_of(request),
        )
    except (TypeError, ValueError) as exc:
        return flash.redirect(f"/live/{child_id}", f"Appointment not booked: {exc}", "warning")
    return flash.redirect(f"/live/{child_id}", "Therapy appointment scheduled.")


@app.post("/live/{child_id}/appointment/{appointment_id}/status")
def set_clinical_appointment_status(
    request: Request, child_id: str, appointment_id: int,
    status: str = Form(...),
):
    appointment = clinical_ops.get_appointment(appointment_id)
    if appointment is None or appointment["child_id"] != child_id:
        return flash.redirect(f"/live/{child_id}", "Appointment was not found for this child.", "error")
    try:
        clinical_ops.update_appointment_status(
            appointment_id, status, actor_of(request)
        )
    except (TypeError, ValueError) as exc:
        return flash.redirect(f"/live/{child_id}", f"Appointment status not changed: {exc}", "warning")
    return flash.redirect(f"/live/{child_id}", f"Appointment status changed to {status}.")


@app.get("/clinical-schedule", response_class=HTMLResponse)
def clinical_schedule(request: Request, therapist: str = ""):
    """Therapist-facing schedule for the next 30 days."""
    start = datetime.now().replace(second=0, microsecond=0)
    end = start + timedelta(days=30)
    appointments = clinical_ops.list_appointments(
        start.isoformat(), end.isoformat(),
        therapist=therapist.strip() or None,
    )
    context = base_context(request)
    context.update({
        "appointments": appointments,
        "caseload": clinical_ops.caseload_summary(),
        "therapist_filter": therapist.strip(),
        "window_start": start.date().isoformat(),
        "window_end": end.date().isoformat(),
    })
    return templates.TemplateResponse(request, "clinical_schedule.html", context)


@app.get("/checkin/{token}", response_class=HTMLResponse)
def caregiver_checkin(request: Request, token: str):
    """Caregiver-only page for a child-specific check-in token."""
    child_id = live.resolve_checkin_token(token)
    if child_id is None:
        context = base_context(request)
        context["message"] = "This check-in link is invalid or has been revoked."
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)

    child = live.get_child(child_id)
    if child is None:
        context = base_context(request)
        context["message"] = f"No live record for {child_id}"
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)

    lang = i18n.normalise(request.query_params.get("lang"))
    context = base_context(request)
    context.update({
        "token": token,
        "child": child,
        "child_id": child_id,
        "programmes": db.get_programmes(child_id),
        "adl_domains": db.ADL_DOMAINS,
        "dependence_options": [
            (0, i18n.translator(lang)("independent")),
            (1, i18n.translator(lang)("with_help")),
            (2, i18n.translator(lang)("fully_dependent")),
        ],
        "lang": lang,
        "languages": i18n.LANGUAGES,
        "t": lambda key: i18n.translator(lang)(key),
        "domain_label": lambda domain: i18n.domain_label(domain, lang),
    })
    return templates.TemplateResponse(request, "checkin.html", context)


@app.post("/child/{child_id}/programme")
def add_child_programme(
    request: Request,
    child_id: str,
    activity: str = Form(...),
    domain: str = Form(...),
    target_per_week: int = Form(5),
    prescribed_by: str = Form(""),
):
    child = live.get_child(child_id)
    if child is None:
        return flash.redirect("/cohort", f"Child {child_id} was not found.", "error")

    db.add_programme(
        child_id=child_id,
        activity=activity.strip(),
        domain=domain.strip(),
        target_per_week=int(target_per_week),
        prescribed_by=prescribed_by.strip() or actor_of(request),
    )

    return flash.redirect(
        f"/live/{child_id}",
        f"Programme added for {child_id}.",
    )


@app.post("/child/{child_id}/programme/{programme_id}/stop")
def stop_child_programme(request: Request, child_id: str, programme_id: int):
    child = live.get_child(child_id)
    if child is None:
        return flash.redirect("/cohort", f"Child {child_id} was not found.", "error")

    db.deactivate_programme(programme_id)
    return flash.redirect(f"/live/{child_id}", "Home programme stopped.")


@app.post("/child/{child_id}/log")
def add_child_log(
    request: Request,
    child_id: str,
    programme_id: str = Form(""),
    logged_on: str = Form(...),
    completed: str = Form("1"),
    note: str = Form(""),
):
    child = live.get_child(child_id)
    if child is None:
        return flash.redirect("/cohort", f"Child {child_id} was not found.", "error")

    db.log_activity(
        child_id=child_id,
        programme_id=int(programme_id) if programme_id else None,
        logged_on=logged_on,
        completed=str(completed).strip() == "1",
        note=note.strip(),
        client_ref="",
    )
    return flash.redirect(f"/live/{child_id}", "Activity logged.")


@app.post("/api/checkin/{token}")
async def api_checkin(request: Request, token: str):
    """Accept queued caregiver check-in entries for one child."""
    child_id = live.resolve_checkin_token(token)
    if child_id is None:
        return JSONResponse({"ok": False, "error": "invalid token"}, status_code=404)

    body = await request.json() or {}
    entries = body.get("entries") or []
    saved = 0
    today_iso = date.today().isoformat()

    for entry in entries:
        if not isinstance(entry, dict):
            continue

        kind = entry.get("kind")
        if kind == "activity":
            programme_id = entry.get("programme_id")
            if programme_id in (None, ""):
                continue
            db.log_activity(
                child_id,
                int(programme_id),
                str(entry.get("logged_on") or today_iso),
                completed=bool(entry.get("completed", True)),
                note=str(entry.get("note") or "").strip(),
                client_ref=str(entry.get("client_id") or entry.get("client_ref") or ""),
            )
            saved += 1
        elif kind == "adl":
            domain = str(entry.get("domain") or "").strip()
            if not domain:
                continue
            db.log_adl_checkin(
                child_id,
                str(entry.get("logged_on") or today_iso),
                domain,
                int(entry.get("dependence", 0)),
                client_ref=str(entry.get("client_id") or entry.get("client_ref") or ""),
            )
            saved += 1

    return JSONResponse({"ok": True, "saved": saved, "child_id": child_id})


@app.post("/live/{child_id}/token")
def create_live_token(
    request: Request,
    child_id: str,
    label: str = Form(""),
    phone_number: str = Form(""),
    send_method: str = Form("whatsapp"),
):
    token = live.create_checkin_token(
        child_id,
        label=label.strip(),
        actor=actor_of(request),
    )
    link_url = str(request.base_url).rstrip("/") + f"/checkin/{token}"
    phone = _normalise_phone_number(phone_number)
    channel = (send_method or "whatsapp").lower()
    if phone:
        message = (
            "Hello! Please use this link to send us your check-in updates: "
            f"{link_url}"
        )
        if channel == "sms":
            sms_url = f"sms:{phone}?body={quote(message)}"
            return RedirectResponse(sms_url, status_code=303)
        wa_url = f"https://wa.me/{phone}?text={quote(message)}"
        return RedirectResponse(wa_url, status_code=303)

    return flash.redirect(
        f"/live/{child_id}",
        "Caregiver check-in link created.",
        detail=(
            f"Share this link with the caregiver: {link_url}"
        ),
    )


@app.post("/live/token/{token}/revoke")
def revoke_live_token(request: Request, token: str, child_id: str = Form("")):
    target_child = str(child_id or live.resolve_checkin_token(token) or "")
    live.revoke_token(token, actor=actor_of(request))
    if target_child:
        return flash.redirect(f"/live/{target_child}", "Check-in link revoked.")
    return flash.redirect("/", "Check-in link revoked.")


@app.get("/favicon")
@app.get("/favicon.ico")
def favicon(request: Request):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="12" fill="#0d6efd"/>'
        '<path d="M18 18h28v8H18zm0 15h28v8H18zm0 15h20v8H18z" fill="white"/>'
        '</svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.post("/live/{child_id}/call-needed")
def toggle_call_needed(
    request: Request,
    child_id: str,
    call_status: str = Form("done"),
):
    child = live.get_child(child_id)
    if child is None:
        return flash.redirect("/cohort", f"Child {child_id} was not found.", "error")

    raw = str(call_status or "done").strip().lower()
    status = "done" if raw in {"done", "completed", "resolved", "therapy_provided", "call_done"} else "done"
    live.set_call_status(child_id, status, actor=actor_of(request))
    _invalidate_monitoring_cache()

    message = "Call completed and therapy provided. Removed from the call list."
    return flash.redirect(f"/live/{child_id}", message)


@app.post("/live/{child_id}/visit")
def add_visit(
    request: Request,
    child_id: str,
    visited_on: str = Form(...),
    attended: str = Form("1"),
    status: str = Form("attended"),
    note: str = Form(""),
):
    allowed_statuses = {
        "planned",
        "attended",
        "missed",
        "cancelled",
    }

    attended_value = str(attended).strip()
    if attended_value in {"0", "1"}:
        status = "attended" if attended_value == "1" else "missed"
    elif status not in allowed_statuses:
        return flash.redirect(
            f"/live/{child_id}",
            "Invalid therapy session status.",
            "error",
        )

    live.record_visit(
        child_id=child_id,
        visited_on=visited_on,
        kind="therapy",
        attended=(status == "attended"),
        status=status,
        note=note.strip(),
        actor=actor_of(request),
    )
    _invalidate_monitoring_cache()

    return flash.redirect(
        f"/live/{child_id}",
        f"Visit recorded: therapy session on {visited_on} marked {status}.",
    )


@app.get("/triage", response_class=HTMLResponse)
def triage_view(request: Request, band: str = "", page: int = 1):
    context = base_context(request)

    # Use the same automatic monitoring worklist as the dashboard.
    monitoring_alerts = _monitoring_worklist()

    call_children = [
        x for x in monitoring_alerts
        if x["call_needed"]
    ]

    disengagement_children = [
        x for x in monitoring_alerts
        if x["disengagement_level"] in {"HIGH", "WATCH"}
    ]

    support_children = [
        x for x in monitoring_alerts
        if x["support_needed"]
    ]

    # Convert monitoring alerts to the structure expected by triage.html.
    items = []

    for alert in monitoring_alerts:
        reasons = list(alert.get("call_reasons") or [])
        actions = []

        if alert.get("support_needed"):
            actions.append("Review occupational therapy support needs.")

        if alert.get("disengagement_level") in {"HIGH", "WATCH"}:
            actions.append("Review attendance and caregiver engagement.")

        if not actions and alert.get("call_needed"):
            actions.append("Contact the caregiver and review the child's current needs.")

        # Map monitoring priority to the existing triage bands.
        level = alert.get("disengagement_level", "LOW")
        if level == "HIGH":
            band_name = "high"
        elif level == "WATCH":
            band_name = "moderate"
        else:
            band_name = "low"

        # Give call-needed children a visible reason even when the
        # disengagement monitor itself has no risk signal.
        if alert.get("call_needed") and not reasons:
            reasons.append("Child requires follow-up.")

        # Preserve the fields expected by the existing template.
        items.append({
            "child_id": alert["child_id"],
            "score": (
                100 if level == "HIGH"
                else 50 if level == "WATCH"
                else 10
            ),
            "band": band_name,
            "reasons": reasons,
            "actions": actions,
            "engagement": {
                "status": "",
                "adherence": None,
            },
            "visits": {
                "days_since_visit": alert.get("days_since_last_attended"),
            },
            "risk": alert.get("disengagement_score"),
            "display_ref": alert.get("display_ref") or "",
        })

    # Keep the most urgent children first.
    items.sort(
        key=lambda x: (
            x["band"] != "high",
            x["band"] != "moderate",
            -x["score"],
            x["child_id"],
        )
    )

    # Filter using the existing triage URL buttons.
    if band:
        items = [item for item in items if item["band"] == band]

    per_page = 25
    pages = max(1, (len(items) + per_page - 1) // per_page)
    page = max(1, min(page, pages))

    window = items[
        (page - 1) * per_page : page * per_page
    ]

    summary = {
        "total": len(monitoring_alerts),
        "call_needed": len(call_children),
        "disengagement": len(disengagement_children),
        "support_needed": len(support_children),
        "high": sum(
            1 for x in monitoring_alerts
            if x["disengagement_level"] == "HIGH"
        ),
        "moderate": sum(
            1 for x in monitoring_alerts
            if x["disengagement_level"] == "WATCH"
        ),
        "low": sum(
            1 for x in monitoring_alerts
            if x["disengagement_level"] == "LOW"
        ),
    }

    context.update({
        "items": window,
        "summary": summary,
        "band": band,
        "live_children": {
            x["child_id"] for x in monitoring_alerts
        },
        "monitoring_alerts": monitoring_alerts,
        "call_children": call_children,
        "disengagement_children": disengagement_children,
        "support_children": support_children,
        "page": page,
        "pages": pages,
        "total_items": len(items),
    })

    return templates.TemplateResponse(
        request,
        "triage.html",
        context,
    )

# ---------------------------------------------------------------------------
# Routes - JSON API for integration
# ---------------------------------------------------------------------------

def _require_api_key(request: Request) -> tuple[bool, str]:
    """Open when no keys exist, enforced the moment one is created.

    This lets a clinic run the system today and lock it down the same afternoon,
    without a migration - but the interface says loudly which mode it is in.
    """
    if not live.api_keys_configured():
        return True, "unauthenticated (no API keys configured)"
    raw = request.headers.get("x-api-key", "")
    record = live.verify_api_key(raw)
    if record:
        return True, record["label"]
    return False, ""


@app.post("/api/score")
async def api_score(request: Request):
    """Score an assessment without storing it. Real-time integration entry point."""
    allowed, actor = _require_api_key(request)
    if not allowed:
        return JSONResponse({"error": "invalid or missing X-API-Key"}, status_code=401)

    body = await request.json()
    payload = blank_assessment()
    for key, value in (body or {}).items():
        if key in payload or key.startswith(("perf.", "adl.", "dx.", "flag.", "child.")):
            payload[key] = value

    predictions = _score_payload(payload)
    live.log(actor, "api.score", "", f"targets={len(predictions)}")
    return {
        "predictions": _predictions_as_dicts(predictions),
        "disclaimer": ("Decision support for a qualified occupational therapist. "
                       "Not a diagnosis, and not a decision."),
        "scored_at": clock.stamp(),
    }


@app.post("/api/children")
async def api_create_child(request: Request):
    allowed, actor = _require_api_key(request)
    if not allowed:
        return JSONResponse({"error": "invalid or missing X-API-Key"}, status_code=401)

    body = await request.json()
    child_id = live.register_child(
        display_ref=str(body.get("display_ref", "")),
        date_of_birth=body.get("date_of_birth"),
        sex=body.get("sex"),
        guardian_relationship=str(body.get("guardian_relationship", "")),
        actor=actor,
    )

    assessment = body.get("assessment")
    predictions: list = []
    if assessment:
        payload = blank_assessment()
        payload.update({k: v for k, v in assessment.items()})
        derived = _age_months_from_dob(body.get("date_of_birth"))
        if derived is not None:
            payload["child.age_months"] = derived
        predictions = _score_payload(payload)
        live.save_assessment(child_id, payload, _predictions_as_dicts(predictions),
                             assessed_by=actor)

    return {"child_id": child_id,
            "predictions": _predictions_as_dicts(predictions)}


@app.get("/api/children/{child_id}")
def api_get_child(request: Request, child_id: str):
    allowed, actor = _require_api_key(request)
    if not allowed:
        return JSONResponse({"error": "invalid or missing X-API-Key"}, status_code=401)

    child = live.get_child(child_id)
    if child is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    live.log(actor, "api.child.read", child_id)
    return {
        "child": child,
        "latest_assessment": live.latest_assessment(child_id),
        "engagement": db.engagement(child_id),
        "visits": live.visit_summary(child_id),
        "triage": triage.assess_child(child_id).to_dict(),
    }


@app.get("/api/triage")
def api_triage(request: Request, band: str = ""):
    allowed, actor = _require_api_key(request)
    if not allowed:
        return JSONResponse({"error": "invalid or missing X-API-Key"}, status_code=401)
    refs = {c["child_id"]: c.get("display_ref") or "" for c in live.list_children()}
    items = triage.worklist(risk_lookup=_disengagement_risk_lookup(), refs=refs)
    if band:
        items = [i for i in items if i.band == band]
    live.log(actor, "api.triage", "", f"n={len(items)}")
    return {"generated_at": clock.stamp(),
            "items": [i.to_dict() for i in items]}


# ---------------------------------------------------------------------------
# Routes - authenticated aggregate analytics
# ---------------------------------------------------------------------------

def _analytics_principal(request: Request):
    """Require an active signed-in clinic account for analytics endpoints."""
    if not auth.users_configured():
        return None, JSONResponse(
            {"error": "analytics requires configured user accounts"}, status_code=503)
    principal = auth.principal_from_request(request)
    if not principal.authenticated:
        return None, JSONResponse({"error": "not signed in"}, status_code=401)
    if principal.role not in {"admin", "therapist"}:
        return None, JSONResponse({"error": "role is not permitted"}, status_code=403)
    return principal, None


@app.get("/api/governance/data-requests/overdue")
def api_governance_overdue_requests(request: Request, as_of: str = ""):
    """Expose overdue privacy/data requests to administrators only."""
    if not auth.users_configured():
        return JSONResponse(
            {"error": "governance requires configured user accounts"}, status_code=503)
    principal = auth.principal_from_request(request)
    if not principal.authenticated:
        return JSONResponse({"error": "not signed in"}, status_code=401)
    if principal.role != "admin":
        return JSONResponse({"error": "administrator role required"}, status_code=403)
    try:
        items = data_governance.overdue_data_requests(as_of or None)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    live.log(principal.username, "governance.data_requests.overdue.read", "",
             f"count={len(items)} as_of={as_of or date.today().isoformat()}")
    return {"items": items, "count": len(items), "as_of": as_of or date.today().isoformat()}


@app.get("/api/care-coordination/actions")
def api_care_coordination_actions(
    request: Request,
    child_id: str = "",
    assigned_to: str = "",
    status: str = "",
):
    """List operational coordination actions for authorised clinical staff."""
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        items = care_coordination.list_actions(
            child_id=child_id or None,
            assigned_to=assigned_to or None,
            status=status or None,
            path=live.LIVE_DB,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    live.log(principal.username, "care_coordination.actions.read", child_id,
             f"count={len(items)}")
    return {"items": items, "count": len(items)}


@app.post("/api/care-coordination/actions", status_code=201)
async def api_create_care_coordination_action(request: Request):
    """Create a coordination action; the authenticated user is its creator."""
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("request body must be an object")
        action_id = care_coordination.create_action(
            child_id=payload.get("child_id", ""),
            title=payload.get("title", ""),
            category=payload.get("category", ""),
            assigned_to=payload.get("assigned_to", ""),
            created_by=principal.username,
            due_on=payload.get("due_on"),
            description=payload.get("description", ""),
            priority=payload.get("priority", "routine"),
            source_type=payload.get("source_type", "case_review"),
            source_id=payload.get("source_id", ""),
            depends_on=payload.get("depends_on", ()),
            path=live.LIVE_DB,
        )
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    live.log(principal.username, "care_coordination.action.create", str(action_id),
             "coordination action created")
    return {"item": care_coordination.get_action(action_id, path=live.LIVE_DB)}


@app.patch("/api/care-coordination/actions/{action_id}")
async def api_update_care_coordination_action(action_id: int, request: Request):
    """Update an action's workflow state and record the authenticated actor."""
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        payload = await request.json()
        if not isinstance(payload, dict) or "status" not in payload:
            raise ValueError("request body must contain a status")
        updated = care_coordination.update_action(
            action_id=action_id,
            status=payload["status"],
            actor=principal.username,
            assigned_to=payload.get("assigned_to"),
            due_on=payload.get("due_on"),
            completion_note=payload.get("completion_note"),
            path=live.LIVE_DB,
        )
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    if not updated:
        return JSONResponse({"error": "action not found"}, status_code=404)
    live.log(principal.username, "care_coordination.action.update", str(action_id),
             f"status={payload['status']}")
    return {"item": care_coordination.get_action(action_id, path=live.LIVE_DB)}


@app.get("/api/care-coordination/summary")
def api_care_coordination_summary(request: Request, as_of: str = ""):
    """Return aggregate care-coordination workload metrics."""
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        result = care_coordination.action_summary(as_of or None, path=live.LIVE_DB)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    live.log(principal.username, "care_coordination.summary.read", "",
             f"as_of={result['as_of']}")
    return result


@app.get("/api/care-coordination/templates")
def api_care_coordination_templates(request: Request, status: str = "published"):
    """List reusable coordination sequences for clinical staff."""
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        items = care_coordination.list_templates(status=status, path=live.LIVE_DB)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    live.log(principal.username, "care_coordination.templates.read", "",
             f"status={status}; count={len(items)}")
    return {"items": items, "count": len(items)}


@app.post("/api/care-coordination/templates", status_code=201)
async def api_create_care_coordination_template(request: Request):
    """Create a draft reusable action sequence."""
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("request body must be an object")
        template_id = care_coordination.create_template(
            payload.get("name", ""), payload.get("description", ""),
            payload.get("steps", ()), principal.username, path=live.LIVE_DB,
        )
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    return {"item": care_coordination.get_template(template_id, path=live.LIVE_DB)}


@app.post("/api/care-coordination/templates/{template_id}/publish")
def api_publish_care_coordination_template(template_id: int, request: Request):
    """Publish a validated draft template for use in child workflows."""
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        published = care_coordination.publish_template(
            template_id, principal.username, path=live.LIVE_DB
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    if not published:
        return JSONResponse({"error": "template not found"}, status_code=404)
    return {"item": care_coordination.get_template(template_id, path=live.LIVE_DB)}


@app.post("/api/care-coordination/templates/{template_id}/instantiate", status_code=201)
async def api_instantiate_care_coordination_template(
    template_id: int, request: Request
):
    """Create a child-specific action sequence from a published template."""
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("request body must be an object")
        ids = care_coordination.instantiate_template(
            template_id=template_id,
            child_id=payload.get("child_id", ""),
            assigned_to=payload.get("assigned_to", ""),
            actor=principal.username,
            start_on=payload.get("start_on"),
            path=live.LIVE_DB,
        )
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    return {"items": [care_coordination.get_action(i, path=live.LIVE_DB) for i in ids],
            "count": len(ids)}


@app.get("/api/analytics/quality")
def api_analytics_quality(request: Request):
    principal, error = _analytics_principal(request)
    if error:
        return error
    result = analytics.data_quality_summary()
    live.log(principal.username, "analytics.quality.read", "",
             "aggregate quality counts")
    return result


@app.get("/api/analytics/reports/{report_key}")
def api_analytics_report(request: Request, report_key: str,
                         start_on: str, end_on: str):
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        if report_key == "clinical_activity":
            result = reporting.clinical_activity_report(start_on, end_on)
        elif report_key == "quality_safeguarding":
            result = reporting.quality_safeguarding_report(start_on, end_on)
        else:
            return JSONResponse({"error": "unsupported report"}, status_code=404)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    live.log(principal.username, "analytics.report.read", report_key,
             f"{start_on} to {end_on}")
    return result


@app.get("/api/analytics/exports/{report_key}")
def api_analytics_export(request: Request, report_key: str,
                         start_on: str, end_on: str):
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        result = analytics.export_aggregate_report(
            report_key, start_on, end_on, principal.username, principal.role)
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    return StreamingResponse(
        iter([result["content"]]), media_type=result["content_type"],
        headers={"Content-Disposition": f'attachment; filename="{result["filename"]}"',
                 "X-Export-ID": str(result["export_id"]),
                 "X-Content-SHA256": result["sha256"]})


@app.get("/api/analytics/exports")
def api_analytics_export_audit(request: Request, limit: int = 50):
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        rows = analytics.list_export_audit(
            principal.username, principal.role, limit=limit)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    return {"items": rows, "count": len(rows)}


@app.get("/api/analytics/exports/{report_key}/pdf")
def api_analytics_export_pdf(request: Request, report_key: str,
                             start_on: str, end_on: str):
    principal, error = _analytics_principal(request)
    if error:
        return error
    try:
        result = analytics.export_aggregate_report_pdf(
            report_key, start_on, end_on, principal.username, principal.role)
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    return StreamingResponse(
        iter([result["content"]]), media_type=result["content_type"],
        headers={"Content-Disposition": f'attachment; filename="{result["filename"]}"',
                 "X-Export-ID": str(result["export_id"]),
                 "X-Content-SHA256": result["sha256"]})


@app.get("/api/analytics/schedules")
def api_analytics_schedules(request: Request):
    principal, error = _analytics_principal(request)
    if error:
        return error
    if principal.role != "admin":
        return JSONResponse({"error": "administrator role required"}, status_code=403)
    return {"items": report_scheduler.list_schedules(principal.username, principal.role)}


@app.post("/api/analytics/schedules")
async def api_analytics_create_schedule(request: Request):
    principal, error = _analytics_principal(request)
    if error:
        return error
    if principal.role != "admin":
        return JSONResponse({"error": "administrator role required"}, status_code=403)
    try:
        payload = await request.json()
        result = report_scheduler.create_schedule(
            payload.get("report_key", ""), payload.get("cadence", ""),
            principal.username, principal.role, payload.get("first_run_at"))
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    return result


@app.post("/api/analytics/schedules/run-due")
def api_analytics_run_due_schedules(request: Request):
    principal, error = _analytics_principal(request)
    if error:
        return error
    if principal.role != "admin":
        return JSONResponse({"error": "administrator role required"}, status_code=403)
    return report_scheduler.run_due_schedules()


@app.get("/api/analytics/quality/history")
def api_analytics_quality_history(request: Request, limit: int = 30):
    principal, error = _analytics_principal(request)
    if error:
        return error
    if principal.role != "admin":
        return JSONResponse({"error": "administrator role required"}, status_code=403)
    try:
        items = report_scheduler.quality_history(limit)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    return {"items": items, "count": len(items)}


@app.get("/api/cron/analytics")
def api_cron_analytics(request: Request):
    """Vercel Cron entry point; requires CRON_SECRET and never accepts user data."""
    configured_secret = os.getenv("CRON_SECRET", "").strip()
    supplied = request.headers.get("authorization", "")
    expected = f"Bearer {configured_secret}"
    if not configured_secret:
        return JSONResponse({"error": "scheduled task secret is not configured"}, status_code=503)
    if not hmac.compare_digest(supplied, expected):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    try:
        result = report_scheduler.run_due_schedules()
    except Exception:
        # Avoid returning database or clinical implementation details to the caller.
        live.log("system", "analytics.cron.failed", "", "scheduled analytics run failed")
        return JSONResponse({"error": "scheduled analytics run failed"}, status_code=500)
    return {"status": "completed", "generated_count": len(result["generated"]),
            "quality_issue_count": result["quality_issue_count"]}


# ---------------------------------------------------------------------------
# Routes - settings and audit
# ---------------------------------------------------------------------------

@app.get("/settings", response_class=HTMLResponse)
def settings(request: Request, new_key: str = "", audit_page: int = 1,
             backup: str = "", user_created: str = "", user_error: str = ""):
    context = base_context(request)
    per_page = 50
    all_audit = live.recent_audit(2000)
    pages = max(1, (len(all_audit) + per_page - 1) // per_page)
    audit_page = max(1, min(audit_page, pages))
    backups_dir = ROOT / "data" / "backups"
    context.update({
        "api_keys": live.list_api_keys(),
        "keys_configured": live.api_keys_configured(),
        "new_key": new_key,
        "audit": all_audit[(audit_page - 1) * per_page: audit_page * per_page],
        "audit_page": audit_page,
        "audit_pages": pages,
        "live_stats": live.stats(),
        "users": auth.list_users(),
        "roles": auth.ROLES,
        "backup_supported": not storage.using_postgres(),
        "backup_ok": backup == "ok",
        "user_created": user_created,
        "user_error": user_error,
        "backups": sorted((f.name for f in backups_dir.glob("*.sqlite3")),
                          reverse=True)[:10] if backups_dir.exists() else [],
    })
    return templates.TemplateResponse(request, "settings.html", context)


@app.post("/settings/api-key")
def create_key(request: Request, label: str = Form(...)):
    raw = live.create_api_key(label.strip() or "unnamed",
                              actor=actor_of(request))
    first = len([k for k in live.list_api_keys() if k["active"]]) == 1
    return flash.redirect(
        f"/settings?new_key={raw}#api", "API key created - copy it now.",
        "warning" if first else "success",
        detail=("The API now requires a key on every request."
                if first else "Only a hash is stored; it cannot be shown again."))


@app.post("/settings/api-key/{key_id}/revoke")
def revoke_key(request: Request, key_id: int):
    live.revoke_api_key(key_id, actor=actor_of(request))
    return flash.redirect("/settings#api", "API key revoked.", "warning",
                          detail="Anything using it will start failing immediately.")


@app.post("/live/{child_id}/consent")
def set_consent(request: Request, child_id: str, data_use: str = Form(""),
                decision_support: str = Form("")):
    live.record_consent(child_id, data_use == "on", decision_support == "on",
                        actor=actor_of(request))
    if decision_support == "on":
        return flash.redirect(f"/live/{child_id}", "Consent recorded.")
    return flash.redirect(
        f"/live/{child_id}", "Consent recorded as NOT given for decision support.",
        "warning",
        detail="Model output should not be used for this child while that stands.")


@app.post("/live/{child_id}/feedback")
def submit_feedback(request: Request, child_id: str, assessment_id: int = Form(...),
                    target: str = Form(...), agreed: str = Form(""),
                    predicted: str = Form(""), clinician_value: str = Form(""),
                    note: str = Form("")):
    # Tolerated rather than required: a clinician should never be shown a raw
    # validation payload because a field did not arrive.
    if agreed not in {"yes", "no"}:
        return flash.redirect(
            f"/live/{child_id}#predictions",
            "Could not record that - no agree or disagree was received.",
            "warning", detail="Please try again.")
    live.record_feedback(
        assessment_id, child_id, target,
        float(predicted) if predicted else None,
        None if agreed == "" else agreed == "yes",
        clinician_value.strip(), note.strip(), actor=actor_of(request))
    verdict = "agreement" if agreed == "yes" else "disagreement"
    return flash.redirect(
        f"/live/{child_id}#predictions",
        f"Thank you - your {verdict} with the {target.replace('_', ' ')} "
        f"prediction is recorded.",
        detail="This is how the system measures itself in the field. "
               "See the Drift tab.")


@app.post("/live/{child_id}/outcome")
def submit_outcome(request: Request, child_id: str, target: str = Form(...),
                   value: str = Form(...), observed_on: str = Form(...),
                   note: str = Form("")):
    live.record_outcome(child_id, target, value.strip(), observed_on,
                        note.strip(), actor=actor_of(request))
    return flash.redirect(
        f"/live/{child_id}#predictions",
        f"Outcome recorded for {target.replace('_', ' ')}.")


@app.post("/live/{child_id}/erase")
def erase(request: Request, child_id: str, confirm: str = Form("")):
    principal = getattr(request.state, "principal", None)
    if principal is not None and not principal.is_admin:
        return flash.redirect(f"/live/{child_id}",
                              "Erasure requires an admin account.", "error")
    if confirm.strip() != child_id:
        return flash.redirect(
            f"/live/{child_id}", "Erasure cancelled - the confirmation did not match.",
            "warning", detail="Type the child id exactly to confirm.")
    removed = live.erase_child(child_id, actor=actor_of(request),
                               monitoring_path=db.DB_PATH)
    state.load()
    total = sum(removed.values())
    return flash.redirect(
        "/intake", f"{child_id} erased permanently.", "warning",
        detail=f"{total} record(s) deleted across "
               f"{len([k for k, v in removed.items() if v])} table(s). "
               f"This cannot be undone.")


@app.get("/drift", response_class=HTMLResponse)
def drift_view(request: Request):
    context = base_context(request)
    training = state.analysis
    live_frame = None
    if training is not None:
        try:
            live_frame = live.export_canonical()
            if len(live_frame):
                live_frame = featmod.add_domain_summaries(
                    featmod.add_milestone_features(live_frame))
        except Exception:
            live_frame = None
    context.update({
        "report": drift.report(training, live_frame),
        "agreement": live.agreement_summary(),
        "feedback": live.recent_feedback(40),
        "consent_gaps": live.consent_gaps(),
    })
    return templates.TemplateResponse(request, "drift.html", context)


@app.get("/export")
def export_data(request: Request, fmt: str = "json"):
    """Everything the clinic owns, on their way out if they want it."""
    live.log(actor_of(request), "data.export", "", f"format={fmt}")
    payload = live.export_clinic_data()
    if fmt == "csv":
        import csv
        import io
        import zipfile

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for table, rows in payload.items():
                text = io.StringIO()
                if rows:
                    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                archive.writestr(f"{table}.csv", text.getvalue())
        return Response(
            buffer.getvalue(), media_type="application/zip",
            headers={"Content-Disposition":
                     f'attachment; filename="otsupport_export_{clock.today()}.zip"'})
    return JSONResponse(
        payload,
        headers={"Content-Disposition":
                 f'attachment; filename="otsupport_export_{clock.today()}.json"'})
@app.get("/children/download")
def download_all_children_excel(request: Request):
    output = io.BytesIO()

    live.export_all_children_excel(
        destination=output,
    )

    output.seek(0)

    filename = f"OT_Support_All_Children_{clock.today()}.xlsx"

    return StreamingResponse(
        output,
        media_type=(
            "application/vnd.openxmlformats-officedocument"
            ".spreadsheetml.sheet"
        ),
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        },
    )

@app.post("/settings/backup")
def make_backup(request: Request):
    principal = getattr(request.state, "principal", None)
    if principal is not None and not principal.is_admin:
        return flash.redirect("/settings", "Backup requires an admin account.",
                              "error")
    if storage.using_postgres():
        return flash.redirect(
            "/settings",
            "Use your PostgreSQL provider's backup controls for database backups.",
            "warning")
    stamp = clock.now().strftime("%Y%m%d-%H%M%S")
    destination = ROOT / "data" / "backups" / f"live-{stamp}.sqlite3"
    live.backup(destination, actor=actor_of(request))
    size_kb = destination.stat().st_size / 1024
    return flash.redirect(
        "/settings", f"Backup written ({size_kb:.0f} KB).",
        detail=f"data/backups/{destination.name}")


@app.post("/settings/users")
def create_user_route(request: Request, username: str = Form(...),
                      password: str = Form(...), role: str = Form("therapist"),
                      display_name: str = Form("")):
    principal = getattr(request.state, "principal", None)
    # The first user can always be created; after that it takes an admin.
    if auth.users_configured() and principal is not None and not principal.is_admin:
        return flash.redirect("/settings", "Creating accounts requires an admin.",
                              "error")
    was_open = not auth.users_configured()
    try:
        auth.create_user(username, password, role, display_name.strip(),
                         actor=actor_of(request))
    except ValueError as exc:
        return flash.redirect("/settings#users", str(exc).capitalize(), "error")
    except Exception:
        return flash.redirect(
            "/settings#users", f"Could not create '{username}'.", "error",
            detail="That username may already exist.")
    return flash.redirect(
        "/settings#users", f"Account '{username}' created with role '{role}'.",
        "warning" if was_open else "success",
        detail=("Sign-in is now mandatory for everyone, including you on your "
                "next visit." if was_open else ""))


@app.post("/settings/users/{username}/deactivate")
def deactivate_user_route(request: Request, username: str):
    principal = getattr(request.state, "principal", None)
    if principal is not None and not principal.is_admin:
        return flash.redirect("/settings", "Disabling accounts requires an admin.",
                              "error")
    auth.deactivate_user(username, actor=actor_of(request))
    return flash.redirect("/settings#users", f"Account '{username}' disabled.",
                          "warning", detail="They can no longer sign in.")


@app.get("/models/{target}/performance", response_class=HTMLResponse)
def model_performance(request: Request, target: str, threshold: float = 0.5):
    context = base_context(request)
    meta_path = ROOT / "models" / f"{target}.json"
    if not meta_path.exists():
        context["message"] = f"No trained model '{target}'. Run training first."
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    spec = targets_mod.get(target)
    curves = meta.get("curves") or {}
    sweep = curves.get("sweep") or []

    if spec.kind != "binary" or not sweep:
        context.update({
            "target": target, "spec": spec, "meta": meta, "binary": False,
            "curves": curves,
        })
        return templates.TemplateResponse(request, "performance.html", context)

    # Snap to the nearest evaluated threshold; the sweep carries the counts.
    point = min(sweep, key=lambda row: abs(row["threshold"] - threshold))

    roc_svg = charts.line_chart(
        [{"label": "Model", "points": curves["roc"]}],
        x_title="False positive rate (1 - specificity)",
        y_title="True positive rate (recall)",
        reference="diagonal",
        aria=f"ROC curve for {target}")

    pr_svg = charts.line_chart(
        [{"label": "Model", "points": curves["pr"]}],
        x_title="Recall", y_title="Precision",
        reference=f"y={curves.get('prevalence', 0)}",
        aria=f"Precision-recall curve for {target}")

    sweep_svg = charts.line_chart(
        [
            {"label": "Precision", "points": [{"x": r["threshold"], "y": r["precision"]} for r in sweep]},
            {"label": "Recall", "points": [{"x": r["threshold"], "y": r["recall"]} for r in sweep]},
            {"label": "F1", "points": [{"x": r["threshold"], "y": r["f1"]} for r in sweep]},
        ],
        x_title="Decision threshold", y_title="Score",
        aria=f"Precision, recall and F1 across thresholds for {target}")

    context.update({
        "target": target, "spec": spec, "meta": meta, "binary": True,
        "point": point, "sweep": sweep, "curves": curves,
        "operating_points": meta.get("operating_points", {}),
        "roc_svg": roc_svg, "pr_svg": pr_svg, "sweep_svg": sweep_svg,
        "confusion_svg": charts.confusion_matrix(
            point["tp"], point["fp"], point["fn"], point["tn"]),
        "sweep_legend": charts.legend([
            ("Precision", charts.series_colour(0)),
            ("Recall", charts.series_colour(1)),
            ("F1", charts.series_colour(2)),
        ]),
    })
    return templates.TemplateResponse(request, "performance.html", context)


# ---------------------------------------------------------------------------
# Routes - explore (chart builder) and drafts
# ---------------------------------------------------------------------------

CHART_FORMS = [
    ("bar", "Bar - compare a measure across categories"),
    ("histogram", "Histogram - distribution of one measure"),
    ("scatter", "Scatter - relationship between two measures"),
    ("line", "Line - a measure ordered along another"),
]

AGGREGATIONS = [("mean", "mean"), ("count", "count"), ("sum", "sum"), ("median", "median")]


def _explorable_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split canonical columns into measures and categories for the builder."""
    numeric, categorical = [], []
    for column in frame.columns:
        if column.startswith(("text.", "raw.", "qa.source")) or column == "child.id":
            continue
        series = frame[column]
        if pd.api.types.is_bool_dtype(series):
            categorical.append(column)
        elif pd.api.types.is_numeric_dtype(series):
            numeric.append(column)
        elif series.nunique(dropna=True) <= 25:
            categorical.append(column)
    return sorted(numeric), sorted(categorical)


def _build_chart(frame: pd.DataFrame, form: str, x: str, y: str, agg: str,
                 group: str, bins: int) -> tuple[str, list[dict], str]:
    """Return (svg, table_rows, title). The table is the relief for every chart."""
    if form == "histogram" and x:
        values = pd.to_numeric(frame[x], errors="coerce").dropna().tolist()
        svg = charts.histogram(values, bins=bins, x_title=featmod.pretty_name(x))
        described = pd.Series(values).describe()
        rows = [{"label": k, "value": round(float(v), 3)} for k, v in described.items()]
        return svg, rows, f"Distribution of {featmod.pretty_name(x)}"

    if form == "scatter" and x and y:
        working = frame[[x, y] + ([group] if group and group in frame.columns else [])].copy()
        working[x] = pd.to_numeric(working[x], errors="coerce")
        working[y] = pd.to_numeric(working[y], errors="coerce")
        working = working.dropna(subset=[x, y])
        groups: list[str] = []
        if group and group in working.columns:
            # Three-series cap: all-pairs colour gates do not clear beyond it.
            groups = [str(g) for g in working[group].astype(str).value_counts().head(3).index]
            working["_group"] = working[group].astype(str).where(
                working[group].astype(str).isin(groups), "Other")
            groups = groups + (["Other"] if (working["_group"] == "Other").any() else [])
        points = [{"x": float(r[x]), "y": float(r[y]),
                   "group": str(r["_group"]) if "_group" in working.columns else ""}
                  for _, r in working.head(1200).iterrows()]
        svg = charts.scatter_chart(points, x_title=featmod.pretty_name(x),
                                   y_title=featmod.pretty_name(y), groups=groups)
        corr = working[[x, y]].corr().iloc[0, 1]
        rows = [{"label": "n", "value": len(working)},
                {"label": "Pearson r", "value": round(float(corr), 3)}]
        return svg, rows, f"{featmod.pretty_name(y)} against {featmod.pretty_name(x)}"

    if form in {"bar", "line"} and x:
        working = frame.copy()
        if pd.api.types.is_bool_dtype(working[x]):
            working[x] = working[x].map({True: "Yes", False: "No"})
        keys = working[x].astype(str).fillna("unknown")

        if agg == "count" or not y:
            grouped = keys.value_counts().sort_values(ascending=False).head(20)
            label_y = "children"
        else:
            values = pd.to_numeric(working[y], errors="coerce")
            grouped = values.groupby(keys).agg(agg).dropna().sort_values(ascending=False).head(20)
            label_y = f"{agg} of {featmod.pretty_name(y)}"

        labels = [str(i) for i in grouped.index]
        values_list = [float(v) for v in grouped.values]
        if form == "line":
            order = sorted(range(len(labels)), key=lambda i: labels[i])
            labels = [labels[i] for i in order]
            values_list = [values_list[i] for i in order]
            svg = charts.line_chart(
                [{"label": label_y,
                  "points": [{"x": i, "y": v} for i, v in enumerate(values_list)]}],
                x_title=featmod.pretty_name(x), y_title=label_y,
                x_fmt=lambda i: labels[int(i)] if 0 <= int(i) < len(labels) else "")
        else:
            svg = charts.bar_chart(labels, values_list,
                                   x_title=featmod.pretty_name(x), y_title=label_y,
                                   horizontal=len(labels) > 7)
        rows = [{"label": l, "value": round(v, 3)} for l, v in zip(labels, values_list)]
        return svg, rows, f"{label_y} by {featmod.pretty_name(x)}"

    return "", [], ""


@app.get("/explore", response_class=HTMLResponse)
def explore(request: Request, form: str = "bar", x: str = "", y: str = "",
            agg: str = "count", group: str = "", bins: int = 14,
            include_quarantined: bool = False, draft: str = ""):
    context = base_context(request)
    if not state.ready:
        return templates.TemplateResponse(request, "setup.html", context)

    frame = state.canonical if include_quarantined else state.analysis
    frame = featmod.add_domain_summaries(featmod.add_milestone_features(frame))
    numeric, categorical = _explorable_columns(frame)

    svg, rows, title = "", [], ""
    error = ""
    if x:
        try:
            svg, rows, title = _build_chart(frame, form, x, y, agg, group, bins)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

    context.update({
        "forms": CHART_FORMS, "aggregations": AGGREGATIONS,
        "numeric": numeric, "categorical": categorical,
        "all_columns": sorted(set(numeric + categorical)),
        "form": form, "x": x, "y": y, "agg": agg, "group": group, "bins": bins,
        "include_quarantined": include_quarantined,
        "svg": svg, "rows": rows, "chart_title": title, "error": error,
        "drafts": db.list_drafts(),
        "pretty": featmod.pretty_name,
        "n_rows": len(frame),
    })
    return templates.TemplateResponse(request, "explore.html", context)


@app.post("/explore/save")
def explore_save(title: str = Form(...), form: str = Form(...), x: str = Form(""),
                 y: str = Form(""), agg: str = Form("count"), group: str = Form(""),
                 bins: int = Form(14), include_quarantined: str = Form("false"),
                 note: str = Form("")):
    db.save_draft(title.strip() or "Untitled chart", {
        "form": form, "x": x, "y": y, "agg": agg, "group": group, "bins": bins,
        "include_quarantined": include_quarantined,
    }, note.strip())
    return flash.redirect("/drafts", f"Saved \"{title.strip() or 'Untitled chart'}\" to drafts.",
                          detail="Drafts store the definition, so this re-renders "
                                 "against current data every time.")


@app.get("/drafts", response_class=HTMLResponse)
def drafts(request: Request):
    context = base_context(request)
    if not state.ready:
        return templates.TemplateResponse(request, "setup.html", context)

    frame_all = featmod.add_domain_summaries(featmod.add_milestone_features(state.canonical))
    frame_clean = featmod.add_domain_summaries(featmod.add_milestone_features(state.analysis))

    rendered = []
    for entry in db.list_drafts():
        spec = entry["spec"]
        frame = (frame_all if str(spec.get("include_quarantined")).lower() == "true"
                 else frame_clean)
        try:
            svg, rows, title = _build_chart(
                frame, spec.get("form", "bar"), spec.get("x", ""), spec.get("y", ""),
                spec.get("agg", "count"), spec.get("group", ""),
                int(spec.get("bins", 14)))
        except Exception as exc:
            svg, rows, title = "", [], f"could not render: {exc}"
        rendered.append({**entry, "svg": svg, "rows": rows, "auto_title": title})

    context["drafts"] = rendered
    return templates.TemplateResponse(request, "drafts.html", context)


@app.post("/drafts/{draft_id}/delete")
def delete_draft(draft_id: int):
    db.delete_draft(draft_id)
    return flash.redirect("/drafts", "Draft deleted.", "info")


# ---------------------------------------------------------------------------
# Routes - documentation
# ---------------------------------------------------------------------------

DOCS_DIR = ROOT / "docs"


def doc_pages() -> list[dict]:
    pages = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        first_heading = ""
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                first_heading = line[2:].strip()
                break
        pages.append({"slug": path.stem, "title": first_heading or path.stem,
                      "path": path})
    return pages


def data_dictionary() -> list[dict]:
    """Generated from the schema, so it cannot drift out of date."""
    rows: list[dict] = []
    for domain, items in schema.PERFORMANCE_DOMAINS.items():
        for item in items:
            norm = schema.MILESTONE_NORMS.get(item)
            rows.append({
                "column": schema.perf_col(domain, item),
                "group": f"performance / {domain.replace('_', ' ')}",
                "type": "severity 0.0-1.0",
                "note": (f"typical by {int(norm)} months" if norm
                         else "age-independent"),
            })
    for domain in schema.ADL_DOMAINS:
        rows.append({"column": schema.adl_col(domain), "group": "ADL",
                     "type": "ordinal 0/1/2",
                     "note": "0 independent, 1 partial, 2 dependent"})
    for code in schema.DX_CODES:
        rows.append({"column": schema.dx_col(code), "group": "diagnosis",
                     "type": "boolean", "note": "multi-label; clustered from free text"})
    for flag in schema.PROBLEM_FLAGS:
        rows.append({"column": schema.flag_col(flag), "group": "problem flag",
                     "type": "boolean", "note": "reported comorbidity"})
    for column in schema.CHILD_COLUMNS + schema.OUTCOME_COLUMNS + schema.QA_COLUMNS:
        group = ("child" if column.startswith("child.")
                 else "outcome" if column.startswith("outcome.") else "quality")
        rows.append({"column": column, "group": group, "type": "-", "note": ""})
    return rows


@app.get("/docs", response_class=HTMLResponse)
def docs_index(request: Request):
    context = base_context(request)
    context.update({
        "pages": [{"slug": p["slug"], "title": p["title"]} for p in doc_pages()],
        "dictionary": data_dictionary(),
        "targets": [{"name": n, "kind": targets_mod.get(n).kind,
                     "description": targets_mod.get(n).description}
                    for n in targets_mod.available()],
        "normalizers": sorted(normalizer_registry),
        "adapters": list_adapters(),
    })
    return templates.TemplateResponse(request, "docs.html", context)


@app.get("/docs/{slug}", response_class=HTMLResponse)
def docs_page(request: Request, slug: str):
    context = base_context(request)
    path = DOCS_DIR / f"{slug}.md"
    if not path.exists() or path.parent != DOCS_DIR:
        context["message"] = f"No documentation page '{slug}'."
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)
    pages = doc_pages()
    context.update({
        "slug": slug,
        "title": next((p["title"] for p in pages if p["slug"] == slug), slug),
        "pages": [{"slug": p["slug"], "title": p["title"]} for p in pages],
        "body_html": markdown_to_html(path.read_text(encoding="utf-8")),
    })
    return templates.TemplateResponse(request, "doc_page.html", context)


# ---------------------------------------------------------------------------
# Routes - data and training
# ---------------------------------------------------------------------------

UPLOAD_DIR = ROOT / "data" / "uploads"


def _uploaded_files() -> list[dict]:
    if not UPLOAD_DIR.exists():
        return []
    files = []
    for path in sorted(UPLOAD_DIR.glob("*.csv"), key=lambda p: -p.stat().st_mtime):
        files.append({
            "name": path.name,
            "size_kb": round(path.stat().st_size / 1024, 1),
            "modified": date.fromtimestamp(path.stat().st_mtime).isoformat(),
        })
    return files


@app.get("/data", response_class=HTMLResponse)
def data_index(request: Request):
    context = base_context(request)
    summary_path = ROOT / "reports" / "training_summary.json"
    context.update({
        "adapters": list_adapters(),
        "uploads": _uploaded_files(),
        "jobs": [j.to_dict() for j in jobs.registry.recent()],
        "targets": targets_mod.available(),
        "quality": state.quality,
        "training_summary": (json.loads(summary_path.read_text(encoding="utf-8"))
                             if summary_path.exists() else {}),
        "default_source": SOURCE,
    })
    return templates.TemplateResponse(request, "data.html", context)


@app.post("/data/upload")
async def data_upload(request: Request, file: UploadFile = File(...)):
    """Upload a dataset as a staging file.

    The uploaded file is NOT made the active dataset yet.
    It must pass the normal ingest/quality process first.
    """
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    safe = re.sub(
        r"[^A-Za-z0-9_.-]",
        "_",
        Path(file.filename or "upload.csv").name,
    )

    if not safe.lower().endswith(".csv"):
        safe += ".csv"

    target = UPLOAD_DIR / safe
    payload = await file.read()

    if not payload:
        return flash.redirect(
            "/data",
            "Upload failed: the file is empty.",
            "error",
        )

    target.write_bytes(payload)

    return flash.redirect(
        "/data",
        f"Uploaded {safe} ({len(payload) / 1024:.0f} KB).",
        detail=(
            "The file is stored as a staging upload. "
            "Run ingest to quality-check it before it can become "
            "the permanent master dataset."
        ),
    )


@app.post("/data/suggest", response_class=HTMLResponse)
def data_suggest(request: Request, filename: str = Form(...)):
    context = base_context(request)
    path = UPLOAD_DIR / Path(filename).name
    if not path.exists():
        context["message"] = f"No uploaded file '{filename}'."
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)

    frame = pd.read_csv(path, low_memory=False, nrows=500)
    suggestions = suggest_mapping(frame)
    rows = [{"canonical": canonical,
             "options": [{"column": c, "score": round(s, 2)} for c, s in options]}
            for canonical, options in suggestions.items() if options]

    summary_path = ROOT / "reports" / "training_summary.json"
    context.update({
        "adapters": list_adapters(),
        "uploads": _uploaded_files(),
        "jobs": [j.to_dict() for j in jobs.registry.recent()],
        "targets": targets_mod.available(),
        "quality": state.quality,
        "training_summary": (json.loads(summary_path.read_text(encoding="utf-8"))
                             if summary_path.exists() else {}),
        "default_source": SOURCE,
        "suggestions": rows,
        "suggest_file": filename,
        "suggest_columns": len(frame.columns),
    })
    return templates.TemplateResponse(request, "data.html", context)


@app.post("/data/ingest")
def data_ingest(source: str = Form(...), filename: str = Form(...),
                deidentify: str = Form("1")):
    path = UPLOAD_DIR / Path(filename).name
    if not path.exists():
        candidate = ROOT / Path(filename).name
        path = candidate if candidate.exists() else path

    job = jobs.registry.create("ingest", f"ingest {Path(filename).name} via {source}")

    def _run(job_ref) -> dict:
        job_ref.log(f"reading {path}")
        job_ref.log("de-identifying" if deidentify == "1" else "SKIPPING de-identification")
        result = pipeline.ingest(
            path,
            source,
            deidentify_first=(deidentify == "1"),
        )

        for check in result.report.checks:
            job_ref.log(
                f"{check.level.upper():5s} {check.id}: {check.message}"
            )

        job_ref.log(
            f"canonical {len(result.canonical)} rows, "
            f"analysis {len(result.analysis)}, "
            f"quarantined {result.n_quarantined}"
        )

        # Only an accepted dataset becomes the permanent master dataset.
        if result.report.ok():
            MASTER_DIR.mkdir(parents=True, exist_ok=True)

            # Store the de-identified version as the permanent master.
            deidentified_path = (
                ROOT / "data" / "processed"
                / f"{source}_deidentified.csv"
            )

            if deidentified_path.exists():
                import shutil
                shutil.copy2(deidentified_path, MASTER_DATASET)

                job_ref.log(
                    f"ACCEPTED: permanent master dataset saved to "
                    f"{MASTER_DATASET}"
                )
            else:
                job_ref.log(
                    "WARNING: quality passed, but the de-identified "
                    "master file was not found."
                )

            state.load(source)
        else:
            job_ref.log(
                "REJECTED: quality gate failed. "
                "The previous master dataset was kept."
            )

        return {
            "rows": len(result.canonical),
            "analysis": len(result.analysis),
            "quarantined": result.n_quarantined,
            "passed": result.report.ok(),
        }

    jobs.registry.run(job, _run)
    return flash.redirect(
        "/data", "Ingest started.", "info",
        detail="It runs in the background - the job log below updates every "
               "few seconds.")


@app.post("/data/train")
def data_train(source: str = Form(...), target: str = Form("")):
    label = f"train {target or 'all targets'} on {source}"
    job = jobs.registry.create("train", label)

    def _run(job_ref) -> dict:
        canonical, analysis = pipeline.load_processed(source)
        job_ref.log(f"loaded {len(analysis)} analysis rows")
        names = [target] if target else targets_mod.available()
        summary: dict = {}
        for name in names:
            job_ref.log(f"training {name} ...")
            try:
                model = pipeline.train_target(analysis, canonical, name)
            except Exception as exc:
                job_ref.log(f"  skipped: {exc}")
                summary[name] = {"error": str(exc)[:160]}
                continue
            if hasattr(model, "c_index"):
                job_ref.log(f"  n={model.n_rows} events={model.n_events} "
                            f"c-index={model.c_index:.3f}")
                summary[name] = {"kind": "survival", "n": model.n_rows,
                                 "c_index": round(model.c_index, 4)}
            else:
                metric = "pr_auc" if model.kind == "binary" else "spearman"
                value = model.metrics.get(metric, 0.0)
                job_ref.log(f"  {model.algorithm} n={model.n_rows} "
                            f"{metric}={value:.3f} "
                            f"(shuffled null {model.permutation['mean']:.3f})")
                summary[name] = {"kind": model.kind, "algorithm": model.algorithm,
                                 "n": model.n_rows, "headline_metric": metric,
                                 "headline": round(value, 4),
                                 "shuffled_null": round(model.permutation["mean"], 4)}
            write_card(model, site=source)
            job_ref.log(f"  model card written")

        summary_path = ROOT / "reports" / "training_summary.json"
        existing = {}
        if summary_path.exists():
            try:
                existing = json.loads(summary_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing = {}
        existing.update(summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        state.load()
        return summary

    jobs.registry.run(job, _run)
    return flash.redirect(
        "/data", f"Training started for {target or 'all targets'}.", "info",
        detail="This takes a few minutes. The job log below updates as it runs.")


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.registry.get(job_id)
    if job is None:
        return {"error": "unknown job"}
    return job.to_dict()


@app.post("/reload")
def reload_state():
    state.load()
    return flash.redirect("/", "Application state reloaded.", "info")


@app.get("/health")
def health():
    return {"status": "ok", "data_loaded": state.ready,
            "models": state.scorer.available, "monitoring": db.stats()}






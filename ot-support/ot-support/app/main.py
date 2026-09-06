"""OT Support - web application.

Two halves that feed each other:

  Assessment side  - canonical clinical data, quality gate, fitted models, and
                     per-child explanations a therapist can argue with.
  Monitoring side  - home-programme prescription and caregiver check-ins, which
                     produce the longitudinal data the historical export lacks.

Run:  python -m uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import (HTMLResponse, JSONResponse, RedirectResponse,
                               Response)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import (auth, charts, clock, db, drift, flash, i18n, interpret, jobs,  # noqa: E402
                 live, triage)
from otsupport import features as featmod  # noqa: E402
from otsupport import pipeline, schema, targets as targets_mod  # noqa: E402
from otsupport.adapter import list_adapters, suggest_mapping  # noqa: E402
from otsupport.cards import write_card  # noqa: E402
from otsupport.normalizers import REGISTRY as normalizer_registry  # noqa: E402
from otsupport.serving import Scorer, blank_assessment  # noqa: E402

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SOURCE = "furaha_v1"

# FastAPI serves Swagger at /docs by default, which would shadow the
# documentation tab. The OpenAPI UI is still available, just moved aside.
app = FastAPI(title="OT Support", docs_url="/api-docs", redoc_url=None)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class State:
    def __init__(self) -> None:
        self.canonical: pd.DataFrame | None = None
        self.analysis: pd.DataFrame | None = None
        self.quality: dict | None = None
        self.scorer = Scorer()
        self.load()

    def load(self) -> None:
        try:
            self.canonical, self.analysis = pipeline.load_processed(SOURCE)
        except Exception:
            self.canonical = self.analysis = None
        path = ROOT / "reports" / f"quality_{SOURCE}.json"
        self.quality = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        self.scorer.reload()

    @property
    def ready(self) -> bool:
        return self.canonical is not None


state = State()
db.init_db()
live.init_db()
auth.init_db()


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
    if state.canonical is None:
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
    return {
        "request": request,
        "ready": state.ready,
        "source": SOURCE,
        "today": clock.today().isoformat(),
        "timezone": clock.describe(),
        "monitoring": db.stats(),
        "live_stats": live.stats(),
        "keys_configured": live.api_keys_configured(),
        "principal": getattr(request.state, "principal", auth.ANONYMOUS),
        "users_configured": auth.users_configured(),
        "languages": i18n.LANGUAGES,
        "flash": getattr(request.state, "flash", None),
    }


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

    age = pd.to_numeric(analysis["child.age_months"], errors="coerce")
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

    alerts = sorted(
        db.cohort_engagement(),
        key=lambda e: (e["status"] not in {"silent", "struggling"},
                       -(e["days_since_log"] or 0)),
    )[:8]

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
        "alerts": alerts,
    })
    return templates.TemplateResponse(request, "dashboard.html", context)


@app.get("/quality", response_class=HTMLResponse)
def quality_view(request: Request):
    context = base_context(request)
    context["quality"] = state.quality
    return templates.TemplateResponse(request, "quality.html", context)


# ---------------------------------------------------------------------------
# Routes - cohort and child
# ---------------------------------------------------------------------------

@app.get("/cohort", response_class=HTMLResponse)
def cohort(request: Request, q: str = "", include_quarantined: bool = False,
           dx: str = "", page: int = 1):
    context = base_context(request)
    if not state.ready:
        return templates.TemplateResponse(request, "setup.html", context)

    frame = state.canonical if include_quarantined else state.analysis
    frame = frame.copy()

    if q:
        frame = frame[frame["child.id"].str.contains(q, case=False, na=False)]
    if dx and f"dx.{dx}" in frame.columns:
        frame = frame[frame[f"dx.{dx}"].astype(bool)]

    frame = frame.sort_values("summary_severity", ascending=False) \
        if "summary_severity" in frame.columns else frame

    perf = [c for c in schema.all_performance_columns() if c in frame.columns]
    frame["_severity"] = frame[perf].mean(axis=1) if perf else np.nan
    frame = frame.sort_values("_severity", ascending=False)

    per_page = 25
    total = len(frame)
    pages = max(1, (total + per_page - 1) // per_page)
    page = max(1, min(page, pages))
    window = frame.iloc[(page - 1) * per_page: page * per_page]

    rows = []
    for _, r in window.iterrows():
        dx_labels = [c.split(".")[-1].replace("_", " ").title()
                     for c in schema.all_dx_columns()
                     if c in r.index and bool(r[c])]
        rows.append({
            "id": r["child.id"],
            "age_months": _clean(r.get("child.age_months")),
            "severity": _clean(r.get("_severity")),
            "dx": dx_labels[:3],
            "quarantined": bool(r.get("qa.is_default_vector", False)),
            "referral": _clean(r.get("outcome.referral")),
        })

    context.update({
        "rows": rows, "total": total, "page": page, "pages": pages,
        "q": q, "dx": dx, "include_quarantined": include_quarantined,
        "dx_options": [c.split(".")[-1] for c in schema.all_dx_columns()],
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
                "label": db.DEPENDENCE_LABELS.get(int(value), "-") if value is not None else "not recorded",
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
        "adl_trend": db.adl_trend(child_id),
        "adl_domains": db.ADL_DOMAINS,
        "programme_domains": db.PROGRAMME_DOMAINS,
        "dependence_labels": db.DEPENDENCE_LABELS,
    })
    return templates.TemplateResponse(request, "child.html", context)


# ---------------------------------------------------------------------------
# Routes - monitoring actions
# ---------------------------------------------------------------------------

@app.post("/child/{child_id}/programme")
def add_programme(child_id: str, activity: str = Form(...), domain: str = Form(...),
                  target_per_week: int = Form(5), prescribed_by: str = Form("")):
    db.add_programme(child_id, activity.strip(), domain, target_per_week,
                     prescribed_by.strip())
    return flash.redirect(
        f"/child/{child_id}#monitoring", "Home programme added.",
        detail=f"Target {target_per_week} times a week. Create a caregiver "
               f"check-in link so it can be logged.")


@app.post("/child/{child_id}/programme/{programme_id}/stop")
def stop_programme(child_id: str, programme_id: int):
    db.deactivate_programme(programme_id)
    return flash.redirect(f"/child/{child_id}#monitoring",
                          "Activity stopped.", "info",
                          detail="Past logs are kept; it is no longer prescribed.")


@app.post("/child/{child_id}/log")
def add_log(child_id: str, programme_id: str = Form(""), logged_on: str = Form(...),
            completed: str = Form("1"), difficulty: str = Form(""),
            minutes: str = Form(""), note: str = Form("")):
    db.log_activity(
        child_id,
        int(programme_id) if programme_id else None,
        logged_on,
        completed == "1",
        int(difficulty) if difficulty else None,
        int(minutes) if minutes else None,
        note.strip(),
    )
    return flash.redirect(
        f"/child/{child_id}#monitoring",
        "Activity logged." if completed == "1" else "Recorded as not done today.")


@app.post("/child/{child_id}/checkin")
def add_checkin(child_id: str, logged_on: str = Form(...), domain: str = Form(...),
                dependence: int = Form(...), note: str = Form("")):
    db.log_adl_checkin(child_id, logged_on, domain, dependence, note.strip())
    return flash.redirect(
        f"/child/{child_id}#monitoring",
        f"{domain.replace('_', ' ').capitalize()} check-in recorded.",
        detail="Repeating this monthly is what turns one assessment into a trajectory.")


# ---------------------------------------------------------------------------
# Routes - manual assessment
# ---------------------------------------------------------------------------

@app.get("/assess", response_class=HTMLResponse)
def assess_form(request: Request):
    context = base_context(request)
    context.update({
        "domains": schema.PERFORMANCE_DOMAINS,
        "dx_options": [c.split(".")[-1] for c in schema.all_dx_columns()],
        "predictions": None,
    })
    return templates.TemplateResponse(request, "assess.html", context)


@app.post("/assess", response_class=HTMLResponse)
async def assess_submit(request: Request):
    form = await request.form()
    row = blank_assessment()

    age_years = form.get("age_years", "")
    if age_years:
        try:
            row["child.age_months"] = float(age_years) * 12.0
        except ValueError:
            pass

    for domain, items in schema.PERFORMANCE_DOMAINS.items():
        for item in items:
            key = f"perf.{domain}.{item}"
            value = form.get(key, "")
            if value != "":
                row[key] = float(value)

    for code in schema.DX_CODES:
        row[schema.dx_col(code)] = form.get(f"dx.{code}") == "on"

    for name in ["hearing", "speaking", "physical", "psychological"]:
        row[schema.flag_col(name)] = form.get(f"flag.{name}") == "on"

    for key in ["child.guardian_relationship", "child.delivery_mode", "child.payment_status"]:
        if form.get(key):
            row[key] = form.get(key)

    frame = pd.DataFrame([row])
    predictions = state.scorer.score(frame) if state.scorer.available else []

    readings = interpret.read_all(predictions) if predictions else []
    context = base_context(request)
    context.update({
        "domains": schema.PERFORMANCE_DOMAINS,
        "dx_options": [c.split(".")[-1] for c in schema.all_dx_columns()],
        "predictions": predictions,
        "readings": readings,
        "overall": interpret.overall(readings) if readings else None,
        "show_feedback": False,
        "submitted": dict(form),
    })
    return templates.TemplateResponse(request, "assess.html", context)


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
            row["child.age_months"] = float(age_years) * 12.0
        except ValueError:
            pass
    for domain, items in schema.PERFORMANCE_DOMAINS.items():
        for item in items:
            key = f"perf.{domain}.{item}"
            value = form.get(key, "")
            if value != "":
                row[key] = float(value)
    for domain in schema.ADL_DOMAINS:
        value = form.get(f"adl.{domain}", "")
        if value != "":
            row[schema.adl_col(domain)] = float(value)
    for code in schema.DX_CODES:
        row[schema.dx_col(code)] = form.get(f"dx.{code}") == "on"
    for name in schema.PROBLEM_FLAGS:
        row[schema.flag_col(name)] = form.get(f"flag.{name}") == "on"
    for key in ["child.guardian_relationship", "child.delivery_mode",
                "child.payment_status"]:
        if form.get(key):
            row[key] = form.get(key)
    return row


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

    child_id = live.register_child(
        display_ref=str(form.get("display_ref", "")).strip(),
        date_of_birth=str(form.get("date_of_birth", "")) or None,
        sex=str(form.get("sex", "")) or None,
        guardian_relationship=str(form.get("child.guardian_relationship", "")),
        delivery_mode=str(form.get("child.delivery_mode", "")),
        payment_status=str(form.get("child.payment_status", "")),
        actor=actor,
    )

    payload = _payload_from_form(form)
    derived_age = _age_months_from_dob(str(form.get("date_of_birth", "")))
    if derived_age is not None:
        payload["child.age_months"] = derived_age

    predictions = _score_payload(payload)
    live.save_assessment(child_id, payload, _predictions_as_dicts(predictions),
                         assessed_on=str(form.get("assessed_on", "")) or None,
                         assessed_by=actor,
                         notes=str(form.get("notes", "")).strip())

    live.record_consent(child_id,
                        str(form.get("consent_data_use", "")) == "on",
                        str(form.get("consent_decision_support", "")) == "on",
                        actor=actor)

    # Without this the new child is invisible on /cohort until someone hits
    # /reload, while /triage and /live show them immediately - the same child
    # present in one view and absent from another in the same session.
    state.load()
    return flash.redirect(
        f"/live/{child_id}",
        f"Registered {child_id} and scored the assessment.",
        detail="The child is now in the cohort and the triage worklist.")


@app.get("/live/{child_id}", response_class=HTMLResponse)
def live_child(request: Request, child_id: str):
    context = base_context(request)
    child = live.get_child(child_id)
    if child is None:
        context["message"] = f"No live record for {child_id}"
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)

    live.log(actor_of(request), "child.view", child_id)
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
        "logs": db.recent_logs(child_id),
        "engagement": db.engagement(child_id),
        "visits": live.visit_summary(child_id),
        "tokens": live.child_tokens(child_id),
        "adl_domains": db.ADL_DOMAINS,
        "programme_domains": db.PROGRAMME_DOMAINS,
        "dependence_labels": db.DEPENDENCE_LABELS,
        "readings": readings,
        "overall": interpret.overall(readings) if readings else None,
        "assessment_id": latest["id"] if latest else None,
        "show_feedback": True,
        "feedback": live.feedback_for_assessment(latest["id"]) if latest else {},
        "outcomes": live.outcomes_for_child(child_id),
        "erase_error": request.query_params.get("erase_error"),
        "targets": targets_mod.available(),
    })
    return templates.TemplateResponse(request, "live_child.html", context)


@app.post("/live/{child_id}/visit")
def add_visit(request: Request, child_id: str, visited_on: str = Form(...),
              attended: str = Form("1"), note: str = Form("")):
    live.record_visit(child_id, visited_on, attended=(attended == "1"),
                      note=note.strip(),
                      actor=actor_of(request))
    return flash.redirect(
        f"/live/{child_id}",
        f"Visit on {visited_on} recorded"
        + ("." if attended == "1" else " as not attended."))


@app.post("/live/{child_id}/token")
def add_token(request: Request, child_id: str, label: str = Form("")):
    live.create_checkin_token(child_id, label.strip(),
                              actor=actor_of(request))
    return flash.redirect(
        f"/live/{child_id}", "Caregiver check-in link created.",
        detail="Share the link below. It needs no account and works offline.")


@app.post("/live/token/{token}/revoke")
def revoke_token_route(request: Request, token: str, child_id: str = Form(...)):
    live.revoke_token(token, actor=actor_of(request))
    return flash.redirect(f"/live/{child_id}",
                          "Check-in link revoked.", "warning",
                          detail="That link no longer works for anyone holding it.")


@app.get("/triage", response_class=HTMLResponse)
def triage_view(request: Request, band: str = "", page: int = 1):
    context = base_context(request)
    refs = {c["child_id"]: c.get("display_ref") or "" for c in live.list_children()}
    items = triage.worklist(risk_lookup=_disengagement_risk_lookup(), refs=refs)
    summary = triage.summarise(items)
    if band:
        items = [i for i in items if i.band == band]

    per_page = 25
    pages = max(1, (len(items) + per_page - 1) // per_page)
    page = max(1, min(page, pages))
    window = items[(page - 1) * per_page: page * per_page]
    context.update({"items": window, "summary": summary, "band": band,
                    "live_children": set(refs), "page": page, "pages": pages,
                    "total_items": len(items)})
    return templates.TemplateResponse(request, "triage.html", context)


# ---------------------------------------------------------------------------
# Routes - caregiver check-in (works offline)
# ---------------------------------------------------------------------------

@app.get("/checkin/{token}", response_class=HTMLResponse)
def checkin_page(request: Request, token: str, lang: str = ""):
    child_id = live.resolve_checkin_token(token)
    context = base_context(request)
    if child_id is None:
        context["message"] = "This check-in link is not valid or has been revoked."
        return templates.TemplateResponse(request, "notfound.html", context, status_code=404)

    # Fall back to the phone's own language before English.
    language = i18n.normalise(lang or request.headers.get("accept-language", ""))
    context.update({
        "token": token,
        "child_id": child_id,
        "programmes": db.get_programmes(child_id),
        "adl_domains": db.ADL_DOMAINS,
        "lang": language,
        "t": i18n.translator(language),
        "domain_label": lambda d: i18n.domain_label(d, language),
        "dependence_options": [
            (level, i18n.dependence_label(level, language))
            for level in sorted(db.DEPENDENCE_LABELS)
        ],
    })
    return templates.TemplateResponse(request, "checkin.html", context)


@app.post("/api/checkin/{token}")
async def checkin_sync(token: str, request: Request):
    """Accept a batch of queued check-ins from a caregiver's phone.

    The page queues entries locally when there is no signal and posts them all
    when there is. Entries carry a client id so a retried batch cannot create
    duplicates.
    """
    child_id = live.resolve_checkin_token(token)
    if child_id is None:
        return {"ok": False, "error": "invalid token"}

    body = await request.json()
    entries = body.get("entries", [])
    accepted, skipped = 0, 0

    for entry in entries:
        kind = entry.get("kind")
        logged_on = entry.get("logged_on") or clock.today().isoformat()
        client_id = str(entry.get("client_id") or "")
        try:
            if kind == "activity":
                programme_id = entry.get("programme_id")
                db.log_activity(
                    child_id,
                    int(programme_id) if programme_id else None,
                    logged_on,
                    completed=bool(entry.get("completed", True)),
                    difficulty=entry.get("difficulty") or None,
                    minutes=entry.get("minutes") or None,
                    note=(entry.get("note") or "")[:500],
                    client_ref=client_id,
                )
            elif kind == "adl":
                db.log_adl_checkin(child_id, logged_on, str(entry.get("domain", "")),
                                   int(entry.get("dependence", 0)),
                                   (entry.get("note") or "")[:500],
                                   client_ref=client_id)
            else:
                skipped += 1
                continue
            accepted += 1
        except Exception:
            skipped += 1

    live.log("caregiver", "checkin.sync", child_id,
             f"accepted={accepted} skipped={skipped}")
    return {"ok": True, "accepted": accepted, "skipped": skipped,
            "server_time": clock.stamp()}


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


@app.post("/settings/backup")
def make_backup(request: Request):
    principal = getattr(request.state, "principal", None)
    if principal is not None and not principal.is_admin:
        return flash.redirect("/settings", "Backup requires an admin account.",
                              "error")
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
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(file.filename or "upload.csv").name)
    if not safe.lower().endswith(".csv"):
        safe += ".csv"
    target = UPLOAD_DIR / safe
    payload = await file.read()
    target.write_bytes(payload)
    return flash.redirect(
        "/data", f"Uploaded {safe} ({len(payload) / 1024:.0f} KB).",
        detail="Run \"Suggest mapping\" to see how it lines up with the "
               "canonical schema.")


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
        result = pipeline.ingest(path, source, deidentify_first=(deidentify == "1"))
        for check in result.report.checks:
            job_ref.log(f"{check.level.upper():5s} {check.id}: {check.message}")
        job_ref.log(f"canonical {len(result.canonical)} rows, "
                    f"analysis {len(result.analysis)}, "
                    f"quarantined {result.n_quarantined}")
        state.load()
        return {"rows": len(result.canonical), "analysis": len(result.analysis),
                "quarantined": result.n_quarantined, "passed": result.report.ok()}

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

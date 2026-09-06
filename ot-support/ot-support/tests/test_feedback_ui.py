"""Tests for action feedback: flash messages, toasts, busy states, confirmations.

The failure these guard against is quiet: an action succeeds, says nothing, and
the user clicks again. In a clinical tool that produces duplicate records.
"""
from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import flash, live  # noqa: E402

TEMPLATES = Path("app/templates")


# ---------------------------------------------------------------------------
# The signed flash cookie
# ---------------------------------------------------------------------------

class _FakeRequest:
    def __init__(self, cookies: dict):
        self.cookies = cookies


def _carry(message: str, level: str = "success", detail: str = "") -> dict | None:
    """Round-trip a flash the way a redirect does."""
    from starlette.responses import Response

    response = Response()
    flash.set_flash(response, message, level, detail)
    raw = response.headers["set-cookie"]
    value = raw.split("=", 1)[1].split(";", 1)[0]
    return flash.pop_flash(_FakeRequest({flash.COOKIE_NAME: value}))


def test_flash_survives_one_redirect():
    result = _carry("Visit recorded.", "success", "detail here")
    assert result["message"] == "Visit recorded."
    assert result["level"] == "success"
    assert result["detail"] == "detail here"
    assert result["icon"]


def test_flash_is_signed_against_tampering():
    """Unsigned, anyone could hand a user a link showing a fake success banner."""
    forged = _FakeRequest({flash.COOKIE_NAME: "eyJtIjoiaGFja2VkIn0.badsignature"})
    assert flash.pop_flash(forged) is None


def test_flash_rejects_garbage_without_raising():
    assert flash.pop_flash(_FakeRequest({flash.COOKIE_NAME: "nonsense"})) is None
    assert flash.pop_flash(_FakeRequest({})) is None


def test_flash_expires():
    from starlette.responses import Response

    original = flash.MAX_AGE_SECONDS
    try:
        flash.MAX_AGE_SECONDS = -1
        response = Response()
        flash.set_flash(response, "stale")
        value = response.headers["set-cookie"].split("=", 1)[1].split(";", 1)[0]
        assert flash.pop_flash(_FakeRequest({flash.COOKIE_NAME: value})) is None
    finally:
        flash.MAX_AGE_SECONDS = original


def test_flash_cookie_is_httponly():
    from starlette.responses import Response

    response = Response()
    flash.set_flash(response, "hello")
    assert "httponly" in response.headers["set-cookie"].lower()


def test_every_level_has_an_icon():
    for level in ("success", "info", "warning", "error"):
        assert flash.ICONS[level]


def test_long_messages_are_truncated_not_rejected():
    result = _carry("x" * 5000)
    assert len(result["message"]) <= 400


# ---------------------------------------------------------------------------
# Templates: the visible half
# ---------------------------------------------------------------------------

def test_base_renders_a_live_region_for_screen_readers():
    html = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    assert 'role="status"' in html
    assert 'aria-live="assertive"' in html
    assert "data-toast" in html


def test_toasts_are_dismissible():
    html = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    assert "toast-close" in html
    assert 'aria-label="Dismiss"' in html


def test_errors_and_warnings_do_not_auto_dismiss():
    """They usually require an action, so they must not vanish unread."""
    html = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    assert "toast-(error|warning)" in html


def test_submit_buttons_show_a_busy_state():
    html = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    assert "is-busy" in html
    assert "button.disabled = true" in html
    # A page restored from the back/forward cache must not show a dead button.
    assert "pageshow" in html


def test_busy_state_waits_for_browser_validation():
    """Disabling on an invalid form would strand the user with a dead button."""
    html = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    assert "checkValidity" in html


@pytest.mark.parametrize("template,needle", [
    ("live_child.html", "Erase permanently"),
    ("live_child.html", "Revoke"),
    ("child.html", "Stop"),
    ("settings.html", "Disable"),
    ("drafts.html", "Delete"),
])
def test_destructive_actions_ask_first(template, needle):
    html = (TEMPLATES / template).read_text(encoding="utf-8")
    block = html[max(0, html.find(needle) - 400): html.find(needle) + 80]
    assert "data-confirm" in block, f"{needle} in {template} has no confirmation"


def test_no_leftover_inline_onsubmit_confirms():
    """Confirmations are declarative now; a stray inline one would double-prompt."""
    for path in TEMPLATES.glob("*.html"):
        text = path.read_text(encoding="utf-8")
        assert "onsubmit=\"return confirm" not in text, f"{path.name} still inline"


def test_slow_actions_say_what_they_are_doing():
    html = (TEMPLATES / "intake.html").read_text(encoding="utf-8")
    assert "data-busy-label" in html


def test_caregiver_page_confirms_taps_locally():
    """No redirect happens offline, so the confirmation must be produced locally."""
    html = (TEMPLATES / "checkin.html").read_text(encoding="utf-8")
    assert "markTapped" in html
    assert "offline-banner" in html
    assert 'aria-live="assertive"' in html


# ---------------------------------------------------------------------------
# End to end through HTTP
# ---------------------------------------------------------------------------

def _flash_from(client, response) -> str:
    """Follow a redirect and return the rendered toast text."""
    assert response.status_code == 303
    page = client.get(response.headers["location"])
    match = re.search(r'class="toast-message">([^<]*)<', page.text)
    return match.group(1).strip() if match else ""


def test_write_actions_report_their_result(client):
    child_id = live.register_child(display_ref="FLASH-TEST", actor="pytest")
    response = client.post(f"/live/{child_id}/visit", data={
        "visited_on": date.today().isoformat(), "attended": "1", "note": ""},
        follow_redirects=False)
    assert "Visit" in _flash_from(client, response)
    live.erase_child(child_id, actor="pytest")


def test_consent_refused_warns_rather_than_congratulates(client):
    child_id = live.register_child(display_ref="FLASH-CONSENT", actor="pytest")
    response = client.post(f"/live/{child_id}/consent", data={},
                           follow_redirects=False)
    page = client.get(response.headers["location"])
    assert "toast-warning" in page.text
    assert "NOT given" in page.text
    live.erase_child(child_id, actor="pytest")


def test_feedback_thanks_the_clinician(client):
    child_id = live.register_child(display_ref="FLASH-FB", actor="pytest")
    assessment_id = live.save_assessment(child_id, {}, [], assessed_by="pytest")
    response = client.post(f"/live/{child_id}/feedback", data={
        "assessment_id": assessment_id, "target": "referral",
        "agreed": "yes", "predicted": "0.6"}, follow_redirects=False)
    message = _flash_from(client, response)
    assert "agreement" in message.lower()
    live.erase_child(child_id, actor="pytest")


def test_failed_confirmation_warns_and_does_not_delete(client):
    child_id = live.register_child(display_ref="FLASH-ERASE", actor="pytest")
    response = client.post(f"/live/{child_id}/erase", data={"confirm": "WRONG"},
                           follow_redirects=False)
    page = client.get(response.headers["location"])
    assert "toast-warning" in page.text
    assert live.get_child(child_id) is not None
    live.erase_child(child_id, actor="pytest")


def test_a_flash_shows_only_once(client):
    """Second view must be clean, or the user thinks it happened twice."""
    child_id = live.register_child(display_ref="FLASH-ONCE", actor="pytest")
    response = client.post(f"/live/{child_id}/visit", data={
        "visited_on": date.today().isoformat(), "attended": "1"},
        follow_redirects=False)
    first = client.get(response.headers["location"])
    assert "toast-message" in first.text
    second = client.get(f"/live/{child_id}")
    assert "toast-message" not in second.text
    live.erase_child(child_id, actor="pytest")


def test_draft_save_and_delete_both_speak(client):
    response = client.post("/explore/save", data={
        "title": "Flash test chart", "form": "bar", "x": "dx.adhd",
        "agg": "count", "bins": "14", "include_quarantined": "false"},
        follow_redirects=False)
    assert "drafts" in _flash_from(client, response).lower()

    from app import db
    draft = next(d for d in db.list_drafts() if d["title"] == "Flash test chart")
    response = client.post(f"/drafts/{draft['id']}/delete", follow_redirects=False)
    assert "deleted" in _flash_from(client, response).lower()


# ---------------------------------------------------------------------------
# Named submit buttons (the Agree / Disagree regression)
# ---------------------------------------------------------------------------

def test_busy_handler_uses_the_clicked_button():
    """A form with Agree and Disagree has two submitters.

    Taking the first one disables the wrong button and, because a disabled
    button contributes nothing to the submission, drops the value entirely.
    """
    html = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    assert "event.submitter" in html


def test_named_button_value_survives_being_disabled():
    html = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    assert "carried.name = button.name" in html
    assert "carried.value = button.value" in html
    # The hidden input must be added before the button is disabled.
    assert html.index("form.appendChild(carried)") < html.index("button.disabled = true")


def test_agree_and_disagree_are_named_submitters():
    html = (TEMPLATES / "_results.html").read_text(encoding="utf-8")
    assert 'name="agreed" value="yes"' in html
    assert 'name="agreed" value="no"' in html


def test_feedback_records_agreement_through_http(client):
    child_id = live.register_child(display_ref="BTN-TEST", actor="pytest")
    assessment_id = live.save_assessment(child_id, {}, [], assessed_by="pytest")
    response = client.post(f"/live/{child_id}/feedback", data={
        "assessment_id": assessment_id, "target": "referral",
        "agreed": "no", "predicted": "57"}, follow_redirects=False)
    assert response.status_code == 303
    stored = live.feedback_for_assessment(assessment_id)
    assert stored["referral"]["agreed"] == 0
    live.erase_child(child_id, actor="pytest")


def test_missing_agreed_warns_instead_of_dumping_json(client):
    """The old failure showed a clinician a raw FastAPI validation payload."""
    child_id = live.register_child(display_ref="BTN-MISSING", actor="pytest")
    assessment_id = live.save_assessment(child_id, {}, [], assessed_by="pytest")
    response = client.post(f"/live/{child_id}/feedback", data={
        "assessment_id": assessment_id, "target": "referral"},
        follow_redirects=False)
    assert response.status_code == 303, "must redirect, not return a 422 body"
    page = client.get(response.headers["location"])
    assert "toast-warning" in page.text
    assert "detail" not in page.text[:200].lower()
    live.erase_child(child_id, actor="pytest")

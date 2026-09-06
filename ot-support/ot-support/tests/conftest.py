"""Shared fixtures.

The first thing this file does is redirect the runtime databases into a
temporary directory, *before* any application module is imported. Module-level
path constants are resolved at import time, so this has to happen at the very
top or it happens too late.

This is not tidiness. The test suite previously wrote its admin accounts into the
real `data/live.sqlite3`, which silently locked a fresh install behind a login
whose password only the test file knew. A clean checkout, `pytest`, then
`uvicorn` produced an application nobody could sign in to.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# --- must precede every app import ------------------------------------------
_TEST_DB_DIR = Path(tempfile.mkdtemp(prefix="otsupport-tests-"))
os.environ["OTSUPPORT_DB_DIR"] = str(_TEST_DB_DIR)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from app import auth, paths  # noqa: E402

TEST_USER = "pytest-admin"
TEST_PASSWORD = "pytest-password-1"


def pytest_report_header(config):
    return f"runtime databases redirected to {_TEST_DB_DIR}"


@pytest.fixture(scope="session", autouse=True)
def isolated_databases():
    """Fail loudly rather than quietly writing to a real clinic database."""
    assert paths.is_redirected(), "OTSUPPORT_DB_DIR was not set before app import"
    assert str(paths.db_dir()) == str(_TEST_DB_DIR)
    assert paths.db_dir() != Path("data"), "tests must not use the real data directory"
    yield


@pytest.fixture(scope="session")
def test_admin() -> str:
    if auth.get_user(TEST_USER) is None:
        auth.create_user(TEST_USER, TEST_PASSWORD, role="admin",
                         display_name="Pytest Admin", actor="pytest")
    return TEST_USER


@pytest.fixture(scope="module")
def client(request):
    """Signed-in client against the temporary database."""
    testclient = pytest.importorskip("fastapi.testclient")
    from app.main import app

    if auth.get_user(TEST_USER) is None:
        auth.create_user(TEST_USER, TEST_PASSWORD, role="admin",
                         display_name="Pytest Admin", actor="pytest")

    instance = testclient.TestClient(app)
    instance.post("/login", data={"username": TEST_USER,
                                  "password": TEST_PASSWORD, "next": "/"},
                  follow_redirects=False)
    return instance


@pytest.fixture()
def anonymous_client():
    """A client with no session, for testing the login wall itself."""
    testclient = pytest.importorskip("fastapi.testclient")
    from app.main import app
    return testclient.TestClient(app)

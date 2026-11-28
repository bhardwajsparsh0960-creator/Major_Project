import os
import pytest
from unittest.mock import patch, MagicMock
from fastapi import HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from core.security import (
    validate_jwt_secret,
    get_jwt_secret_key,
    is_production,
    is_demo_mode,
    get_current_user,
    create_access_token,
    DemoPrincipal,
    Role,
    get_password_hash
)
from main import should_seed_demo_accounts
from routes.auth import login_for_access_token
from models.domain import User


# ============================================================================
# 1. JWT Secret Production Safeguards & Fail-Closed Behavior
# ============================================================================

def test_jwt_secret_missing_in_production_fails_closed(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)

    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY must be explicitly configured in production"):
        validate_jwt_secret(None, enforce_production=True)


def test_jwt_secret_too_short_in_production_fails_closed(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    short_secret = "weak_secret_under_32_chars"

    with pytest.raises(RuntimeError, match="too short for production"):
        validate_jwt_secret(short_secret, enforce_production=True)


@pytest.mark.parametrize("placeholder", [
    "super_secret_fallback_key_do_not_use_in_prod",
    "replace_with_a_long_random_string",
    "test_jwt_secret_key_for_testing_purposes_only",
    "your_secret_key_here_placeholder_long_string",
])
def test_jwt_secret_placeholder_in_production_fails_closed(monkeypatch, placeholder):
    monkeypatch.setenv("ENVIRONMENT", "production")

    with pytest.raises(RuntimeError, match="insecure placeholder value"):
        validate_jwt_secret(placeholder, enforce_production=True)


def test_jwt_secret_valid_strong_in_production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    valid_key = "x" * 48

    result = validate_jwt_secret(valid_key, enforce_production=True)
    assert result == valid_key


def test_jwt_secret_development_fallback_allowed(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)

    fallback = validate_jwt_secret(None, enforce_production=False)
    assert len(fallback) >= 32
    assert "dev_insecure_fallback" in fallback


# ============================================================================
# 2. Environment & Demo Mode Boundary Enforcement
# ============================================================================

def test_demo_mode_strictly_forbidden_in_production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DEMO_MODE", "true")

    assert is_production() is True
    # Demo mode must ALWAYS be False in production
    assert is_demo_mode() is False


def test_demo_mode_allowed_in_development(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("DEMO_MODE", "true")

    assert is_production() is False
    assert is_demo_mode() is True


def test_demo_mode_default_off(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("DEMO_MODE", raising=False)

    assert is_demo_mode() is False


# ============================================================================
# 3. Demo Account Seeding Restrictions
# ============================================================================

def test_demo_seeding_disabled_in_production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("SEED_DEMO_ACCOUNTS", "true")

    assert should_seed_demo_accounts() is False


def test_demo_seeding_disabled_in_development_by_default(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("DEMO_MODE", raising=False)
    monkeypatch.delenv("SEED_DEMO_ACCOUNTS", raising=False)

    assert should_seed_demo_accounts() is False


def test_demo_seeding_enabled_in_development_when_configured(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("DEMO_MODE", "true")

    assert should_seed_demo_accounts() is True


# ============================================================================
# 4. Authentication Safeguards in Production
# ============================================================================

def test_unauthenticated_request_rejected_in_production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DEMO_MODE", "true")
    db = MagicMock(spec=Session)

    with pytest.raises(HTTPException) as exc_info:
        get_current_user(token=None, db=db)

    assert exc_info.value.status_code == 401
    assert "Not authenticated" in exc_info.value.detail


def test_unauthenticated_request_allowed_in_dev_demo_mode(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("DEMO_MODE", "true")
    db = MagicMock(spec=Session)

    user = get_current_user(token=None, db=db)
    assert isinstance(user, DemoPrincipal)
    assert user.role == Role.ADMIN
    assert user.username == "demo-operator"


@pytest.mark.parametrize("demo_user,demo_pwd", [
    ("admin", "admin123"),
    ("analyst", "analyst123"),
    ("operator", "operator123"),
    ("decision_maker", "decision123"),
    ("viewer", "viewer123"),
])
def test_login_blocks_demo_credentials_in_production(monkeypatch, demo_user, demo_pwd):
    monkeypatch.setenv("ENVIRONMENT", "production")
    form_data = OAuth2PasswordRequestForm(
        grant_type="password",
        username=demo_user,
        password=demo_pwd,
        scope="",
        client_id=None,
        client_secret=None
    )
    db = MagicMock(spec=Session)

    with pytest.raises(HTTPException) as exc_info:
        login_for_access_token(form_data=form_data, db=db)

    assert exc_info.value.status_code == 401
    assert "Demo credentials are not permitted in production" in exc_info.value.detail


def test_login_allows_valid_user_in_development(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    form_data = OAuth2PasswordRequestForm(
        grant_type="password",
        username="admin",
        password="admin123",
        scope="",
        client_id=None,
        client_secret=None
    )
    db = MagicMock(spec=Session)
    mock_user = User(
        username="admin",
        hashed_password=get_password_hash("admin123"),
        role=Role.ADMIN,
        is_active=True
    )
    db.query.return_value.filter.return_value.first.return_value = mock_user

    res = login_for_access_token(form_data=form_data, db=db)
    assert "access_token" in res
    assert res["token_type"] == "bearer"

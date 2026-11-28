import os
from datetime import datetime, timedelta, timezone
from typing import Optional, List
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
import jwt
from jwt.exceptions import InvalidTokenError as JWTError
from passlib.context import CryptContext
from sqlalchemy.orm import Session
import logging

from core.database import get_db
from models.domain import User, Role, SecurityAudit
from core.logging import get_logger, log_event, user_id_ctx, request_id_ctx, correlation_id_ctx

logger = get_logger(__name__)

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

INSECURE_SECRET_PATTERNS = {
    "super_secret_fallback_key_do_not_use_in_prod",
    "replace_with_a_long_random_string",
    "test_jwt_secret_key_for_testing_purposes_only",
    "your_secret_key_here",
    "changeme",
    "secret",
    "password",
    "admin",
}

def get_environment() -> str:
    """Return normalized environment name (e.g. 'production', 'development', 'test')."""
    return os.getenv("ENVIRONMENT", os.getenv("GEAR_ENV", os.getenv("ENV", "development"))).strip().lower()

def is_production() -> bool:
    """Check if running in a production environment."""
    return get_environment() in ("production", "prod")

def is_demo_mode() -> bool:
    """
    Demo mode is strictly forbidden in production.
    In development/testing, it requires DEMO_MODE=true.
    """
    if is_production():
        return False
    return os.getenv("DEMO_MODE", "false").strip().lower() == "true"

def validate_jwt_secret(secret: Optional[str], enforce_production: Optional[bool] = None) -> str:
    """
    Validates the JWT secret key.
    In production (or when enforce_production=True):
      - Must be explicitly provided (cannot be None or empty).
      - Must be at least 32 characters long.
      - Must not be a known insecure or placeholder value.
      Fails closed by raising RuntimeError.
    In non-production:
      - If provided, returns it; otherwise uses a development-only fallback key.
    """
    is_prod = is_production() if enforce_production is None else enforce_production
    if is_prod:
        if not secret or not secret.strip():
            raise RuntimeError(
                "CRITICAL SECURITY CONFIGURATION ERROR: JWT_SECRET_KEY must be explicitly configured in production. "
                "System failed closed."
            )
        cleaned = secret.strip()
        if len(cleaned) < 32:
            raise RuntimeError(
                f"CRITICAL SECURITY CONFIGURATION ERROR: Configured JWT_SECRET_KEY is too short for production "
                f"({len(cleaned)} chars; minimum 32 characters required for HS256). System failed closed."
            )
        lowered = cleaned.lower()
        if lowered in INSECURE_SECRET_PATTERNS or "placeholder" in lowered or "replace_with" in lowered:
            raise RuntimeError(
                "CRITICAL SECURITY CONFIGURATION ERROR: Configured JWT_SECRET_KEY is an insecure placeholder value. "
                "System failed closed."
            )
        return cleaned

    # Non-production environments
    if secret and secret.strip():
        return secret.strip()
    return "dev_insecure_fallback_jwt_secret_key_local_only_min_32_chars"

def get_jwt_secret_key() -> str:
    """Get the active JWT secret key, enforcing production safeguards."""
    return validate_jwt_secret(os.getenv("JWT_SECRET_KEY"))

# Backward-compatibility alias for modules reading SECRET_KEY
def _get_module_secret_key() -> str:
    try:
        return get_jwt_secret_key()
    except RuntimeError:
        return ""

SECRET_KEY = _get_module_secret_key()

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token", auto_error=False)

class DemoPrincipal:
    """Explicit principal context for demonstration mode when DEMO_MODE=true."""
    def __init__(self, username: str = "demo-operator", role: Role = Role.ADMIN):
        self.id = "principal-demo-operator"
        self.username = username
        self.role = role
        self.is_active = True
        self.is_demo = True

    def __repr__(self):
        return f"<DemoPrincipal username={self.username} role={self.role}>"

# ---------------------------------------------------------
# CENTRALIZED RBAC MATRIX
# ---------------------------------------------------------
ROLE_PERMISSIONS = {
    Role.ADMIN: ["*"], # Full access
    Role.ANALYST: [
        "scenario:read", "scenario:create", "scenario:execute",
        "optimization:read", "recommendation:read", "intelligence:read",
        "world:read", "risk:read", "graph:read"
    ],
    Role.OPERATOR: [
        "scenario:read", "scenario:create", "scenario:execute",
        "optimization:read", "optimization:execute", "recommendation:read",
        "intelligence:read", "world:read", "risk:read", "graph:read"
    ],
    Role.DECISION_MAKER: [
        "scenario:read", "optimization:read", "recommendation:read",
        "decision:read", "decision:approve", "decision:reject", "decision:review",
        "intelligence:read", "world:read", "risk:read", "graph:read"
    ],
    Role.VIEWER: [
        "scenario:read", "optimization:read", "recommendation:read",
        "decision:read", "intelligence:read", "world:read", "risk:read", "graph:read"
    ]
}

def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    active_secret = get_jwt_secret_key()
    encoded_jwt = jwt.encode(to_encode, active_secret, algorithm=ALGORITHM)
    return encoded_jwt

def log_security_event(db: Session, event_type: str, actor_id: str = None, 
                       resource_type: str = None, resource_id: str = None,
                       action: str = None, outcome: str = None, reason: str = None, metadata: dict = None):
    audit = SecurityAudit(
        event_type=event_type,
        actor_id=actor_id,
        resource_type=resource_type,
        resource_id=resource_id,
        action=action,
        outcome=outcome,
        reason=reason,
        request_id=request_id_ctx.get(),
        correlation_id=correlation_id_ctx.get(),
        metadata_payload=metadata or {}
    )
    db.add(audit)
    try:
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to write security audit: {e}")
        
    log_event(logger, logging.INFO if outcome == "SUCCESS" else logging.WARNING, 
              event_type, actor_id=actor_id, outcome=outcome, resource_id=resource_id)

def get_current_user(token: Optional[str] = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    """
    Standard JWT Bearer authentication dependency.
    If no token is provided:
      - When DEMO_MODE=true: returns an explicit DemoPrincipal.
      - When DEMO_MODE=false: raises HTTP 401 Unauthorized.
    """
    if token:
        try:
            active_secret = get_jwt_secret_key()
            payload = jwt.decode(token, active_secret, algorithms=[ALGORITHM])
            username: str = payload.get("sub")
            if not username:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid authentication token claims",
                    headers={"WWW-Authenticate": "Bearer"}
                )
        except JWTError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired authentication token",
                headers={"WWW-Authenticate": "Bearer"}
            )

        user = db.query(User).filter(User.username == username).first()
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authenticated user no longer exists",
                headers={"WWW-Authenticate": "Bearer"}
            )
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is deactivated"
            )
        user_id_ctx.set(user.id)
        return user

    # No bearer token supplied in Authorization header
    if is_demo_mode():
        principal = DemoPrincipal(username="demo-operator", role=Role.ADMIN)
        user_id_ctx.set(principal.id)
        log_event(logger, logging.INFO, "DEMO_MODE_ACCESS", actor_id=principal.id, role=principal.role.value)
        return principal

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"}
    )

class RequirePermissions:
    def __init__(self, required_permission: str):
        self.required_permission = required_permission

    def __call__(self, user = Depends(get_current_user), db: Session = Depends(get_db)):
        perms = ROLE_PERMISSIONS.get(user.role, [])
        if "*" not in perms and self.required_permission not in perms:
            log_security_event(
                db=db,
                event_type="ACCESS_DENIED",
                actor_id=user.id,
                action=self.required_permission,
                outcome="FAILURE",
                reason="Lacks permission"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not enough permissions"
            )
        return user

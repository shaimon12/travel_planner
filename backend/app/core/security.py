import hashlib
import hmac
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Union

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.user import User

MIN_SECRET_KEY_LENGTH = 32
DEV_FALLBACK_SECRET_KEY = "dev-only-insecure-secret-key-do-not-use-in-production"


def _get_secret_key() -> str:
    """Returns a validated JWT signing key; fails fast in non-debug mode if missing or too short."""
    secret_key = (settings.SECRET_KEY or os.getenv("SECRET_KEY", "")).strip()
    if len(secret_key) >= MIN_SECRET_KEY_LENGTH:
        return secret_key
    if settings.DEBUG:
        return DEV_FALLBACK_SECRET_KEY
    raise RuntimeError(
        f"SECRET_KEY must be set and at least {MIN_SECRET_KEY_LENGTH} characters long when DEBUG is False."
    )


# Fail fast on startup/import if SECRET_KEY is invalid in production mode
_get_secret_key()

# HTTP Bearer scheme for token extraction
security_bearer = HTTPBearer(auto_error=False)

# Password hashing with fallback between passlib and direct bcrypt
try:
    from passlib.context import CryptContext

    pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

    def verify_password(plain_password: str, hashed_password: str) -> bool:
        return pwd_context.verify(plain_password, hashed_password)

    def get_password_hash(password: str) -> str:
        return pwd_context.hash(password)
except Exception:
    import bcrypt

    def verify_password(plain_password: str, hashed_password: str) -> bool:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"), hashed_password.encode("utf-8")
        )

    def get_password_hash(password: str) -> str:
        salt = bcrypt.gensalt()
        return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def parse_uuid(value: Optional[Union[str, uuid.UUID]]) -> Optional[uuid.UUID]:
    """Safely converts a string or UUID into a uuid.UUID, returning None if invalid."""
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


def hash_user_id(user_id: Union[uuid.UUID, str]) -> str:
    """
    Produces a deterministic 64-character hex HMAC-SHA256 audit hash keyed by the
    active application secret so compliance/moderation records survive deletion
    without retaining PII or raw user IDs.
    """
    secret_bytes = _get_secret_key().encode("utf-8")
    normalized = str(user_id).strip().lower().encode("utf-8")
    return hmac.new(secret_bytes, normalized, hashlib.sha256).hexdigest()


def create_access_token(
    subject: Union[str, Any], expires_delta: Optional[timedelta] = None
) -> str:
    """Creates a signed JWT access token."""
    now = datetime.now(timezone.utc)
    if expires_delta:
        expire = now + expires_delta
    else:
        expire = now + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)

    to_encode = {
        "exp": expire,
        "sub": str(subject),
        "iat": now,
    }
    secret_key = _get_secret_key()
    return jwt.encode(to_encode, secret_key, algorithm=settings.ALGORITHM)


def decode_access_token(token: str) -> Optional[dict]:
    """Decodes and validates a JWT token."""
    try:
        secret_key = _get_secret_key()
        return jwt.decode(token, secret_key, algorithms=[settings.ALGORITHM])
    except (jwt.PyJWTError, Exception):
        return None


def get_current_user(
    auth: Optional[HTTPAuthorizationCredentials] = Depends(security_bearer),
    db: Session = Depends(get_db),
) -> User:
    """
    FastAPI dependency to authenticate requests using JWT Bearer token.
    Enforces active user existence and session validity.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials or token expired.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if not auth or not auth.credentials:
        raise credentials_exception

    payload = decode_access_token(auth.credentials)
    if payload is None:
        raise credentials_exception

    user_uuid = parse_uuid(payload.get("sub"))
    if user_uuid is None:
        raise credentials_exception

    user = (
        db.query(User)
        .filter(User.id == user_uuid, User.status == "active")
        .first()
    )
    if user is None:
        raise credentials_exception

    return user


def get_current_user_optional(
    auth: Optional[HTTPAuthorizationCredentials] = Depends(security_bearer),
    db: Session = Depends(get_db),
) -> Optional[User]:
    """
    Optional authentication dependency. Returns active User if a valid Bearer token
    is provided, or None if unauthenticated / token is missing or invalid.
    """
    if not auth or not auth.credentials:
        return None

    payload = decode_access_token(auth.credentials)
    if payload is None:
        return None

    user_uuid = parse_uuid(payload.get("sub"))
    if user_uuid is None:
        return None

    return (
        db.query(User)
        .filter(User.id == user_uuid, User.status == "active")
        .first()
    )

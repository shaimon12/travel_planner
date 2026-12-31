"""Public account compliance router (external web deletion requests)."""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.limiter import limiter
from app.core.security import hash_user_id
from app.models.user import AccountDeletionRequest, User
from app.schemas.user import (
    PublicDeletionRequestCreate,
    PublicDeletionRequestResponse,
)

router = APIRouter(prefix="/account", tags=["Account Compliance"])

NEUTRAL_DELETION_CONFIRMATION = (
    "If an account matches that email address, we have logged your deletion request "
    "and will follow up with verification steps."
)


@router.post(
    "/deletion-request",
    response_model=PublicDeletionRequestResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("5/hour")
def create_public_deletion_request(
    request: Request,
    payload: PublicDeletionRequestCreate,
    db: Session = Depends(get_db),
):
    """
    Public web form endpoint for requesting account deletion without signing in
    (satisfies Google Play external deletion URL requirement). Always returns a
    neutral response so account existence is never leaked.
    """
    normalized_email = payload.email.strip().lower()
    user = (
        db.query(User)
        .filter(func.lower(User.email) == normalized_email)
        .first()
    )

    if user is not None:
        user_id = user.id
        user_hash = hash_user_id(user.id)
    else:
        user_id = None
        user_hash = hash_user_id(f"email:{normalized_email}")

    req = AccountDeletionRequest(
        user_id=user_id,
        user_hash=user_hash,
        requested_via="web_form",
        status="pending_reauth",
        requested_at=datetime.now(timezone.utc),
    )
    db.add(req)
    db.commit()

    return PublicDeletionRequestResponse(
        status="received",
        message=NEUTRAL_DELETION_CONFIRMATION,
    )

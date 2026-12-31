"""Viral public read-only share & deterministic remix router."""
from datetime import timedelta
from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.limiter import limiter
from app.core.security import get_current_user_optional
from app.models.trip import Trip
from app.models.user import User
from app.schemas.trip import (
    PublicSharedTripResponse,
    TripDetailResponse,
    TripRemixRequest,
)
from app.services.solver import MAX_TRIP_DAYS
from app.services.trip_builder import (
    create_and_persist_trip,
    sanitize_public_preferences,
    serialize_public_shared_trip,
    serialize_trip_detail,
)

router = APIRouter(prefix="/share", tags=["Share & Remix"])


def _find_public_trip(db: Session, share_slug: str) -> Optional[Trip]:
    return (
        db.query(Trip)
        .filter(
            Trip.share_slug == share_slug.strip(),
            Trip.is_public_share.is_(True),
            Trip.deleted_at.is_(None),
        )
        .first()
    )


@router.get("/{share_slug}", response_model=PublicSharedTripResponse)
def get_public_shared_trip(share_slug: str, db: Session = Depends(get_db)):
    """
    Public read-only view for an opted-in shared trip (`is_public_share=True`).
    Strictly excludes all user PII, account metadata, and private notes.
    """
    trip = _find_public_trip(db, share_slug)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Shared trip not found.",
        )
    return serialize_public_shared_trip(trip)


@router.post(
    "/{share_slug}/remix",
    response_model=TripDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
@limiter.limit("10/minute")
def remix_shared_trip(
    request: Request,
    share_slug: str,
    remix_in: Optional[TripRemixRequest] = Body(default=None),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Clones destination, pace, transport, and public preferences from a shared trip,
    re-runs weather + deterministic solver fresh for the caller's dates, records
    `forked_from_trip_id`, and increments the source trip's `fork_count`.
    Guest access is allowed.
    """
    source = _find_public_trip(db, share_slug)
    if not source:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Shared trip not found.",
        )

    payload = remix_in or TripRemixRequest()
    orig_days = max(1, (source.end_date - source.start_date).days + 1)

    if payload.start_date and payload.end_date:
        start_d, end_d = payload.start_date, payload.end_date
    elif payload.start_date:
        start_d = payload.start_date
        end_d = start_d + timedelta(days=orig_days - 1)
    elif payload.end_date:
        end_d = payload.end_date
        start_d = end_d - timedelta(days=orig_days - 1)
    else:
        start_d, end_d = source.start_date, source.end_date

    if end_d < start_d or ((end_d - start_d).days + 1) > MAX_TRIP_DAYS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Remix date range must be between 1 and {MAX_TRIP_DAYS} days.",
        )

    cloned_prefs = sanitize_public_preferences(source.preferences)
    pace = payload.pace or source.pace
    transport_mode = payload.transport_mode or source.transport_mode
    title = payload.title or f"{source.title} (Remix)"

    try:
        new_trip, swap_diff, metrics = create_and_persist_trip(
            db,
            destination=source.destination,
            start_date=start_d,
            end_date=end_d,
            pace=pace,
            transport_mode=transport_mode,
            title=title,
            preferences=cloned_prefs,
            current_user=current_user,
            apply_weather_swaps=True,
            seed=payload.seed,
            forked_from_trip_id=source.id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    # Increment fork_count on source trip cleanly
    source.fork_count = (source.fork_count or 0) + 1
    db.commit()
    db.refresh(new_trip)

    return serialize_trip_detail(
        new_trip,
        weather_swap_preview=swap_diff,
        override_metrics=metrics,
    )

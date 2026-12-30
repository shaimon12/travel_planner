from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.limiter import limiter
from app.core.security import get_current_user_optional, parse_uuid
from app.models.spatial import Destination  # noqa: F401
from app.models.trip import Trip, TripChecklistItem, TripDay, TripItem  # noqa: F401
from app.models.user import User
from app.schemas.trip import (
    TripChatStubRequest,
    TripCreate,
    TripDetailResponse,
    TripResponse,
)

router = APIRouter(prefix="/trips", tags=["Trips"])

PLANNER_UPGRADE_DETAIL = (
    "Itinerary engine upgrade in progress. Deterministic planner coming next."
)


def _find_accessible_trip(
    db: Session,
    trip_id: str,
    current_user: Optional[User],
) -> Optional[Trip]:
    """Fetches a non-deleted trip only if owned by the authenticated user or an unclaimed guest trip."""
    trip_uuid = parse_uuid(trip_id)
    if trip_uuid is None:
        return None

    base_query = db.query(Trip).filter(
        Trip.id == trip_uuid,
        Trip.deleted_at.is_(None),
    )
    if current_user:
        return base_query.filter(
            (Trip.user_id == current_user.id)
            | (Trip.is_guest.is_(True) & Trip.user_id.is_(None))
        ).first()

    return base_query.filter(
        Trip.is_guest.is_(True),
        Trip.user_id.is_(None),
    ).first()


@router.post("", response_model=TripDetailResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("10/minute")
def create_trip(
    request: Request,
    trip_in: TripCreate,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Temporary stub while the deterministic itinerary planner is being built."""
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=PLANNER_UPGRADE_DETAIL,
    )


@router.get("", response_model=List[TripResponse])
def list_trips(
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Lists all active trips belonging exclusively to the authenticated user.
    If unauthenticated, returns an empty list.
    """
    if not current_user:
        return []

    return (
        db.query(Trip)
        .filter(
            Trip.user_id == current_user.id,
            Trip.deleted_at.is_(None),
        )
        .order_by(Trip.created_at.desc())
        .all()
    )


@router.get("/{trip_id}", response_model=TripDetailResponse)
def get_trip(
    trip_id: str,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Fetches full trip details including days, items, and checklist items.
    Allows access if the trip is an unclaimed guest trip, or belongs to the authenticated user.
    """
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )
    return trip


@router.post("/{trip_id}/chat")
@limiter.limit("10/minute")
def chat_with_trip(
    request: Request,
    trip_id: str,
    chat_in: TripChatStubRequest,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Temporary stub enforcing guest isolation while the deterministic itinerary planner is being built."""
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )

    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=PLANNER_UPGRADE_DETAIL,
    )


@router.delete("/{trip_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_trip(
    trip_id: str,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Deletes a trip, cascading removal of associated days, items, and checklist items.
    Enforces user ownership or unclaimed guest ownership.
    """
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )
    db.delete(trip)
    db.commit()
    return None

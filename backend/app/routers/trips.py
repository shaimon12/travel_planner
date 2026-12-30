from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import get_current_user_optional
from app.core.limiter import limiter
from app.models.user import User
from app.models.trip import TripSession
from app.schemas.trip import (
    TripCreate,
    TripSessionResponse,
    TripSessionDetailResponse,
)
from app.schemas.message import ChatRequest, ChatResponse
from app.schemas.analytics import DestinationAnalyticsResponse

router = APIRouter(prefix="/trips", tags=["Trips"])

PLANNER_UPGRADE_DETAIL = "Itinerary engine upgrade in progress. Deterministic planner coming next."


def _find_accessible_trip(
    db: Session,
    trip_id: str,
    current_user: Optional[User],
) -> Optional[TripSession]:
    """Fetches a trip only if owned by the authenticated user or an unclaimed guest trip."""
    if current_user:
        return (
            db.query(TripSession)
            .filter(
                TripSession.id == trip_id,
                (TripSession.user_id == current_user.id)
                | ((TripSession.is_guest == True) & (TripSession.user_id.is_(None))),
            )
            .first()
        )
    return (
        db.query(TripSession)
        .filter(
            TripSession.id == trip_id,
            TripSession.is_guest == True,
            TripSession.user_id.is_(None),
        )
        .first()
    )


@router.post("", response_model=TripSessionDetailResponse, status_code=status.HTTP_201_CREATED)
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


@router.get("", response_model=List[TripSessionResponse])
def list_trips(
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Lists all trip sessions belonging exclusively to the authenticated user.
    If unauthenticated, returns an empty list (guests track their single trip session via localStorage).
    """
    if not current_user:
        return []

    return (
        db.query(TripSession)
        .filter(TripSession.user_id == current_user.id)
        .order_by(TripSession.created_at.desc())
        .all()
    )


@router.get("/{trip_id}", response_model=TripSessionDetailResponse)
def get_trip(
    trip_id: str,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Fetches full trip session details including history and destination overview.
    Allows access if the trip is an unclaimed guest trip, or if it belongs to the authenticated user.
    """
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip session '{trip_id}' not found.",
        )
    return trip


@router.post("/{trip_id}/chat", response_model=ChatResponse)
@limiter.limit("10/minute")
def chat_with_trip(
    request: Request,
    trip_id: str,
    chat_in: ChatRequest,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Temporary stub enforcing guest isolation while the deterministic itinerary planner is being built."""
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip session '{trip_id}' not found.",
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
    Deletes a trip session, cascading removal of associated messages and analytics.
    Enforces user ownership or unclaimed guest ownership.
    """
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip session '{trip_id}' not found.",
        )
    db.delete(trip)
    db.commit()
    return None


@router.get("/{trip_id}/analytics", response_model=DestinationAnalyticsResponse)
def get_trip_analytics(
    trip_id: str,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Fetches destination analytics metrics for a specific trip session."""
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip session '{trip_id}' not found.",
        )
    if not trip.analytics:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No analytics data generated for trip '{trip_id}'.",
        )
    return trip.analytics

"""Trips API: deterministic planning, weather sync, item lock/reorder, checklist CRUD, and .ics export."""
from datetime import datetime, timezone
from decimal import Decimal
from typing import List, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.limiter import limiter
from app.core.security import get_current_user_optional, parse_uuid
from app.models.spatial import Destination
from app.models.trip import Trip, TripChecklistItem, TripDay, TripItem
from app.models.user import User
from app.schemas.trip import (
    ChecklistItemCreate,
    ChecklistItemUpdate,
    TripChecklistItemResponse,
    TripCreate,
    TripDetailResponse,
    TripItemResponse,
    TripItemUpdate,
    TripResponse,
    TripUpdate,
    WeatherSwapDiffItem,
    WeatherSyncRequest,
    WeatherSyncResponse,
)
from app.services import weather as weather_service
from app.services.calendar_export import build_trip_ics
from app.services.solver import (
    compute_indoor_ratio,
    compute_weather_swap_plan,
    recompute_day_items_legs_and_times,
)
from app.services.trip_builder import (
    create_and_persist_trip,
    generate_unique_share_slug,
    serialize_trip_detail,
)

router = APIRouter(prefix="/trips", tags=["Trips"])


def _find_accessible_trip(
    db: Session,
    trip_id: str,
    current_user: Optional[User],
) -> Optional[Trip]:
    """
    Enforces strict tenant ownership:
    - Authenticated users can access ONLY trips where `Trip.user_id == current_user.id`.
    - Guests can access ONLY unclaimed guest trips (`Trip.is_guest == True AND Trip.user_id IS NULL`).
    - Soft-deleted trips (`deleted_at IS NOT NULL`) are always invisible.
    """
    trip_uuid = parse_uuid(trip_id)
    if trip_uuid is None:
        return None

    base_query = db.query(Trip).filter(
        Trip.id == trip_uuid,
        Trip.deleted_at.is_(None),
    )
    if current_user is not None:
        return base_query.filter(Trip.user_id == current_user.id).first()

    return base_query.filter(
        Trip.is_guest.is_(True),
        Trip.user_id.is_(None),
    ).first()


def _resolve_destination(db: Session, trip_in: TripCreate) -> Destination:
    query = db.query(Destination).filter(Destination.is_active.is_(True))
    destination: Optional[Destination] = None
    if trip_in.destination_slug:
        destination = query.filter(
            Destination.slug == trip_in.destination_slug.strip().lower()
        ).first()
    elif trip_in.destination_id:
        destination = query.filter(Destination.id == trip_in.destination_id).first()

    if destination is None:
        ident = trip_in.destination_slug or str(trip_in.destination_id)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Destination '{ident}' not found.",
        )
    return destination


@router.post("", response_model=TripDetailResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("10/minute")
def create_trip(
    request: Request,
    trip_in: TripCreate,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Creates a deterministically solved itinerary for a destination and date range.
    Guest access is allowed; `is_public_share` defaults strictly to False.
    """
    destination = _resolve_destination(db, trip_in)
    try:
        trip, swap_diff, metrics = create_and_persist_trip(
            db,
            destination=destination,
            start_date=trip_in.start_date,
            end_date=trip_in.end_date,
            pace=trip_in.pace,
            transport_mode=trip_in.transport_mode,
            title=trip_in.title,
            preferences=trip_in.preferences,
            current_user=current_user,
            apply_weather_swaps=trip_in.apply_weather_swaps,
            seed=trip_in.seed,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return serialize_trip_detail(
        trip,
        weather_swap_preview=swap_diff,
        override_metrics=metrics,
    )


@router.get("", response_model=List[TripResponse])
def list_trips(
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Lists all non-deleted trips belonging exclusively to the authenticated user.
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
    Fetches full trip details including days, ordered items, weather summary,
    metrics, and packing checklist.
    """
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )
    return serialize_trip_detail(trip)


@router.patch("/{trip_id}", response_model=TripDetailResponse)
def update_trip(
    trip_id: str,
    patch: TripUpdate,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Updates trip title, public share toggle, or private notes.
    Supports optimistic concurrency control via `client_rev` (returns 409 on stale revision).
    """
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )

    if patch.client_rev is not None and patch.client_rev != trip.client_rev:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Stale client_rev {patch.client_rev}; current revision is {trip.client_rev}."
            ),
        )

    if patch.title is not None:
        trip.title = patch.title.strip()

    if patch.is_public_share is not None:
        trip.is_public_share = patch.is_public_share
        if trip.is_public_share and not trip.share_slug:
            dest_slug = trip.destination.slug if trip.destination else "trip"
            trip.share_slug = generate_unique_share_slug(db, dest_slug)

    if patch.notes is not None:
        updated_prefs = dict(trip.preferences or {})
        updated_prefs["notes"] = patch.notes
        trip.preferences = updated_prefs

    trip.client_rev = (trip.client_rev or 1) + 1
    db.commit()
    db.refresh(trip)
    return serialize_trip_detail(trip)


@router.delete("/{trip_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_trip(
    trip_id: str,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Soft-deletes a trip (tombstone via `deleted_at`) and disables public sharing.
    Enforces user ownership or unclaimed guest ownership.
    """
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )

    trip.deleted_at = datetime.now(timezone.utc)
    trip.is_public_share = False
    trip.client_rev = (trip.client_rev or 1) + 1
    db.commit()
    return None


@router.post("/{trip_id}/weather-sync", response_model=WeatherSyncResponse)
def sync_trip_weather(
    trip_id: str,
    apply: bool = Query(default=False),
    sync_in: Optional[WeatherSyncRequest] = Body(default=None),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Re-fetches destination weather snapshots for the trip dates and computes optimal
    indoor/outdoor day swaps respecting locked stops (`is_locked == True`).
    Returns a dry-run preview when `apply=False`, or executes the swaps when `apply=True`.
    """
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )

    do_apply = bool(apply or (sync_in.apply if sync_in is not None else False))
    destination = trip.destination

    weather_by_date = weather_service.get_destination_weather(
        db,
        destination,
        trip.start_date,
        trip.end_date,
    )

    sorted_days = sorted(trip.days or [], key=lambda d: d.day_index)
    for day in sorted_days:
        w = weather_by_date.get(day.trip_date)
        if w is not None:
            day.weather_summary_json = w.to_summary_dict()

    _, swap_diff = compute_weather_swap_plan(sorted_days, weather_by_date)
    applied_changes = False

    if do_apply and swap_diff:
        day_by_index = {d.day_index: d for d in sorted_days}
        for diff in swap_diff:
            from_idx = diff["from_day_index"]
            to_idx = diff["to_day_index"]
            note = diff["note"]
            day_from = day_by_index.get(from_idx)
            day_to = day_by_index.get(to_idx)
            if day_from is None or day_to is None:
                continue

            # Swap items between the two days cleanly
            from_items = list(day_from.items or [])
            to_items = list(day_to.items or [])
            for item in from_items:
                item.trip_day_id = day_to.id
            for item in to_items:
                item.trip_day_id = day_from.id

            # Swap spatial cluster metadata & indoor ratios while preserving each day's date/weather
            day_from.cluster_lat, day_to.cluster_lat = day_to.cluster_lat, day_from.cluster_lat
            day_from.cluster_lon, day_to.cluster_lon = day_to.cluster_lon, day_from.cluster_lon
            day_from.area_label, day_to.area_label = day_to.area_label, day_from.area_label
            day_from.indoor_ratio, day_to.indoor_ratio = day_to.indoor_ratio, day_from.indoor_ratio

            day_to.swapped_from_day_index = from_idx
            day_to.weather_swap_note = note
            day_from.swapped_from_day_index = to_idx
            day_from.weather_swap_note = note
            applied_changes = True

        trip.client_rev = (trip.client_rev or 1) + 1

    trip.last_weather_sync_at = datetime.now(timezone.utc)
    db.commit()
    db.expire_all()

    refreshed_trip = (
        db.query(Trip).filter(Trip.id == trip.id, Trip.deleted_at.is_(None)).first()
    )
    return WeatherSyncResponse(
        trip_id=refreshed_trip.id,
        applied=applied_changes,
        client_rev=refreshed_trip.client_rev,
        swap_diff=[WeatherSwapDiffItem(**d) for d in swap_diff],
        trip=serialize_trip_detail(refreshed_trip, weather_swap_preview=swap_diff),
    )


@router.patch("/{trip_id}/items/{item_id}", response_model=TripItemResponse)
def update_trip_item(
    trip_id: str,
    item_id: str,
    patch: TripItemUpdate,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Toggles item lock, updates status (planned|visited|skipped), edits user_note,
    or reorders position within the day (recomputing travel legs & times).
    """
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )

    item_uuid = parse_uuid(item_id)
    if item_uuid is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip item '{item_id}' not found.",
        )

    item = (
        db.query(TripItem)
        .join(TripDay, TripItem.trip_day_id == TripDay.id)
        .filter(TripItem.id == item_uuid, TripDay.trip_id == trip.id)
        .first()
    )
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip item '{item_id}' not found.",
        )

    if patch.is_locked is not None:
        item.is_locked = patch.is_locked
    if patch.status is not None:
        item.status = patch.status
    if patch.user_note is not None:
        item.user_note = patch.user_note

    day = db.query(TripDay).filter(TripDay.id == item.trip_day_id).first()
    day_items = (
        db.query(TripItem)
        .filter(TripItem.trip_day_id == day.id)
        .order_by(TripItem.position.asc(), TripItem.id.asc())
        .all()
    )

    if patch.position is not None and len(day_items) > 1:
        remaining = [it for it in day_items if it.id != item.id]
        target_pos = max(0, min(patch.position, len(remaining)))
        remaining.insert(target_pos, item)
        day_items = remaining
        prefs = trip.preferences if isinstance(trip.preferences, dict) else {}
        recompute_day_items_legs_and_times(
            day_items,
            transport_mode=trip.transport_mode,
            pace=trip.pace,
            start_hour=prefs.get("start_hour"),
        )

    if day is not None:
        day.indoor_ratio = Decimal(f"{compute_indoor_ratio(day_items):.3f}")

    trip.client_rev = (trip.client_rev or 1) + 1
    db.commit()
    db.refresh(item)
    return TripItemResponse.model_validate(item)


@router.post(
    "/{trip_id}/checklist",
    response_model=TripChecklistItemResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_checklist_item(
    trip_id: str,
    item_in: ChecklistItemCreate,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Adds a user packing/preparation checklist item to a trip."""
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )

    checklist_item = TripChecklistItem(
        trip_id=trip.id,
        label=item_in.label.strip(),
        source="user",
        is_done=item_in.is_done,
    )
    db.add(checklist_item)
    trip.client_rev = (trip.client_rev or 1) + 1
    db.commit()
    db.refresh(checklist_item)
    return TripChecklistItemResponse.model_validate(checklist_item)


@router.patch("/{trip_id}/checklist/{item_id}", response_model=TripChecklistItemResponse)
def update_checklist_item(
    trip_id: str,
    item_id: str,
    patch: ChecklistItemUpdate,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Updates label or completion status of a trip checklist item."""
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )

    item_uuid = parse_uuid(item_id)
    if item_uuid is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Checklist item '{item_id}' not found.",
        )

    checklist_item = (
        db.query(TripChecklistItem)
        .filter(
            TripChecklistItem.id == item_uuid,
            TripChecklistItem.trip_id == trip.id,
        )
        .first()
    )
    if not checklist_item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Checklist item '{item_id}' not found.",
        )

    if patch.label is not None:
        checklist_item.label = patch.label.strip()
    if patch.is_done is not None:
        checklist_item.is_done = patch.is_done

    trip.client_rev = (trip.client_rev or 1) + 1
    db.commit()
    db.refresh(checklist_item)
    return TripChecklistItemResponse.model_validate(checklist_item)


@router.delete("/{trip_id}/checklist/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_checklist_item(
    trip_id: str,
    item_id: str,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Deletes a checklist item from a trip."""
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )

    item_uuid = parse_uuid(item_id)
    if item_uuid is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Checklist item '{item_id}' not found.",
        )

    checklist_item = (
        db.query(TripChecklistItem)
        .filter(
            TripChecklistItem.id == item_uuid,
            TripChecklistItem.trip_id == trip.id,
        )
        .first()
    )
    if not checklist_item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Checklist item '{item_id}' not found.",
        )

    db.delete(checklist_item)
    trip.client_rev = (trip.client_rev or 1) + 1
    db.commit()
    return None


@router.get("/{trip_id}/export.ics")
def export_trip_ics(
    trip_id: str,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Exports all planned stops of a trip as an RFC 5545 .ics calendar file."""
    trip = _find_accessible_trip(db, trip_id, current_user)
    if not trip:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trip '{trip_id}' not found.",
        )

    ics_payload = build_trip_ics(trip, trip.destination)
    safe_slug = (trip.share_slug or str(trip.id)[:8]).replace('"', "")
    return Response(
        content=ics_payload,
        media_type="text/calendar; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="dayfold-{safe_slug}.ics"'
        },
    )

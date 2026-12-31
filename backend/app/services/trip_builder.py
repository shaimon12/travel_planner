"""Shared trip creation, persistence, and serialization helpers for Trips & Share routers."""
from __future__ import annotations

import secrets
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from app.models.spatial import Destination, POI
from app.models.trip import Trip, TripChecklistItem, TripDay, TripItem
from app.models.user import User
from app.schemas.trip import (
    DayMetricsResponse,
    PublicDestinationSummary,
    PublicSharedTripResponse,
    PublicTripDayResponse,
    PublicTripItemResponse,
    TripChecklistItemResponse,
    TripDayResponse,
    TripDetailResponse,
    TripItemResponse,
    TripMetricsResponse,
    WeatherSwapDiffItem,
)
from app.services import weather as weather_service
from app.services.solver import (
    compute_day_metrics_from_orm,
    compute_trip_metrics_from_orm,
    solve_itinerary,
)


def generate_unique_share_slug(db: Session, destination_slug: str) -> str:
    """Generates a short, URL-safe, collision-checked share slug."""
    prefix = (destination_slug or "trip").split("-")[0].lower()
    prefix = "".join(ch for ch in prefix if ch.isalnum())[:16] or "trip"

    for _ in range(12):
        token = secrets.token_urlsafe(6).replace("-", "").replace("_", "").lower()[:8]
        candidate = f"{prefix}-{token}"
        exists = db.query(Trip.id).filter(Trip.share_slug == candidate).first()
        if exists is None:
            return candidate
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def sanitize_public_preferences(raw_prefs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Strips private notes and internal solver metadata keys before cloning/displaying."""
    if not isinstance(raw_prefs, dict):
        return {}
    return {
        k: v
        for k, v in raw_prefs.items()
        if k != "notes" and not str(k).startswith("_")
    }


def create_and_persist_trip(
    db: Session,
    *,
    destination: Destination,
    start_date: date,
    end_date: date,
    pace: str,
    transport_mode: str,
    title: Optional[str],
    preferences: Optional[Dict[str, Any]],
    current_user: Optional[User],
    apply_weather_swaps: bool = True,
    seed: Optional[int] = None,
    forked_from_trip_id: Optional[uuid.UUID] = None,
) -> Tuple[Trip, List[Dict[str, Any]], Dict[str, Any]]:
    """
    Loads active POIs, fetches/caches destination weather, runs the deterministic solver,
    and persists Trip, TripDay, TripItem, and weather_auto TripChecklistItem rows.
    Always creates trips with `is_public_share = False`.
    """
    pois = (
        db.query(POI)
        .filter(POI.destination_id == destination.id, POI.is_active.is_(True))
        .all()
    )
    if not pois:
        raise ValueError(f"No active POIs seeded for destination '{destination.slug}'.")

    weather_by_date = weather_service.get_destination_weather(
        db, destination, start_date, end_date
    )

    solved = solve_itinerary(
        destination=destination,
        pois=pois,
        start_date=start_date,
        end_date=end_date,
        pace=pace,
        transport_mode=transport_mode,
        preferences=preferences or {},
        weather_by_date=weather_by_date,
        seed=seed,
        apply_weather_swaps=apply_weather_swaps,
    )

    num_days = (end_date - start_date).days + 1
    resolved_title = (
        title.strip()
        if title and title.strip()
        else f"{destination.name} {num_days}-Day Itinerary"
    )

    stored_prefs = dict(preferences or {})
    stored_prefs["_route_efficiency_score"] = solved.metrics["route_efficiency_score"]

    now_utc = datetime.now(timezone.utc)
    share_slug = generate_unique_share_slug(db, destination.slug)

    trip = Trip(
        user_id=current_user.id if current_user else None,
        is_guest=current_user is None,
        destination_id=destination.id,
        title=resolved_title,
        start_date=start_date,
        end_date=end_date,
        pace=pace,
        transport_mode=transport_mode,
        preferences=stored_prefs,
        solver_version=solved.solver_version,
        share_slug=share_slug,
        is_public_share=False,
        forked_from_trip_id=forked_from_trip_id,
        fork_count=0,
        last_weather_sync_at=now_utc,
        client_rev=1,
    )
    db.add(trip)
    db.flush()

    for solved_day in solved.days:
        trip_day = TripDay(
            trip_id=trip.id,
            day_index=solved_day.day_index,
            trip_date=solved_day.trip_date,
            cluster_lat=solved_day.cluster_lat,
            cluster_lon=solved_day.cluster_lon,
            area_label=solved_day.area_label,
            indoor_ratio=Decimal(f"{solved_day.indoor_ratio:.3f}"),
            weather_summary_json=solved_day.weather_summary_json,
            swapped_from_day_index=solved_day.swapped_from_day_index,
            weather_swap_note=solved_day.weather_swap_note,
        )
        db.add(trip_day)
        db.flush()

        for stop in solved_day.items:
            db.add(
                TripItem(
                    trip_day_id=trip_day.id,
                    poi_id=stop.poi_id,
                    poi_name_snapshot=stop.poi_name_snapshot,
                    category_snapshot=stop.category_snapshot,
                    indoor_outdoor_snap=stop.indoor_outdoor_snap,
                    lat_snapshot=stop.lat_snapshot,
                    lon_snapshot=stop.lon_snapshot,
                    position=stop.position,
                    start_time_local=stop.start_time_local,
                    end_time_local=stop.end_time_local,
                    travel_from_prev_sec=stop.travel_from_prev_sec,
                    travel_mode_from_prev=stop.travel_mode_from_prev,
                    is_locked=False,
                    status="planned",
                )
            )

    for label in solved.packing_checklist:
        db.add(
            TripChecklistItem(
                trip_id=trip.id,
                label=label,
                source="weather_auto",
                is_done=False,
            )
        )

    db.commit()
    db.refresh(trip)
    return trip, solved.swap_diff, solved.metrics


def serialize_trip_detail(
    trip: Trip,
    *,
    weather_swap_preview: Optional[List[Dict[str, Any]]] = None,
    override_metrics: Optional[Dict[str, Any]] = None,
) -> TripDetailResponse:
    """Serializes a Trip ORM object with computed per-day and trip-level metrics."""
    transport_mode = trip.transport_mode or "mixed"
    sorted_days = sorted(trip.days or [], key=lambda d: d.day_index)

    day_responses: List[TripDayResponse] = []
    for day in sorted_days:
        sorted_items = sorted(day.items or [], key=lambda it: it.position)
        day_metrics = DayMetricsResponse(**compute_day_metrics_from_orm(day, transport_mode))
        day_responses.append(
            TripDayResponse(
                id=day.id,
                trip_id=day.trip_id,
                day_index=day.day_index,
                trip_date=day.trip_date,
                cluster_lat=day.cluster_lat,
                cluster_lon=day.cluster_lon,
                area_label=day.area_label,
                indoor_ratio=day.indoor_ratio,
                weather_summary_json=day.weather_summary_json,
                swapped_from_day_index=day.swapped_from_day_index,
                weather_swap_note=day.weather_swap_note,
                notes=day.notes,
                updated_at=day.updated_at,
                metrics=day_metrics,
                items=[TripItemResponse.model_validate(it) for it in sorted_items],
            )
        )

    raw_prefs = trip.preferences if isinstance(trip.preferences, dict) else {}
    trip_notes = raw_prefs.get("notes")
    clean_prefs = {k: v for k, v in raw_prefs.items() if not str(k).startswith("_")}

    metrics_dict = override_metrics or compute_trip_metrics_from_orm(trip)
    checklist_responses = [
        TripChecklistItemResponse.model_validate(ci)
        for ci in (trip.checklist_items or [])
    ]

    swap_preview_models = [
        WeatherSwapDiffItem(**entry) for entry in (weather_swap_preview or [])
    ]

    return TripDetailResponse(
        id=trip.id,
        user_id=trip.user_id,
        is_guest=trip.is_guest,
        destination_id=trip.destination_id,
        destination_slug=trip.destination.slug if trip.destination else None,
        destination_name=trip.destination.name if trip.destination else None,
        title=trip.title,
        start_date=trip.start_date,
        end_date=trip.end_date,
        pace=trip.pace,
        transport_mode=trip.transport_mode,
        preferences=clean_prefs,
        notes=trip_notes,
        solver_version=trip.solver_version,
        share_slug=trip.share_slug,
        is_public_share=trip.is_public_share,
        forked_from_trip_id=trip.forked_from_trip_id,
        fork_count=trip.fork_count,
        last_weather_sync_at=trip.last_weather_sync_at,
        client_rev=trip.client_rev,
        created_at=trip.created_at,
        updated_at=trip.updated_at,
        metrics=TripMetricsResponse(**metrics_dict),
        weather_swap_preview=swap_preview_models,
        days=day_responses,
        checklist_items=checklist_responses,
    )


def serialize_public_shared_trip(trip: Trip) -> PublicSharedTripResponse:
    """
    Serializes a publicly shared trip strictly stripping all user PII,
    private trip/day notes, and private item user_note fields.
    """
    transport_mode = trip.transport_mode or "mixed"
    sorted_days = sorted(trip.days or [], key=lambda d: d.day_index)

    public_days: List[PublicTripDayResponse] = []
    for day in sorted_days:
        sorted_items = sorted(day.items or [], key=lambda it: it.position)
        day_metrics = DayMetricsResponse(**compute_day_metrics_from_orm(day, transport_mode))
        public_items = [
            PublicTripItemResponse(
                position=it.position,
                poi_name_snapshot=it.poi_name_snapshot,
                category_snapshot=it.category_snapshot,
                indoor_outdoor_snap=it.indoor_outdoor_snap,
                lat_snapshot=it.lat_snapshot,
                lon_snapshot=it.lon_snapshot,
                start_time_local=it.start_time_local,
                end_time_local=it.end_time_local,
                travel_from_prev_sec=it.travel_from_prev_sec,
                travel_mode_from_prev=it.travel_mode_from_prev,
                status=it.status,
            )
            for it in sorted_items
        ]
        public_days.append(
            PublicTripDayResponse(
                day_index=day.day_index,
                trip_date=day.trip_date,
                cluster_lat=day.cluster_lat,
                cluster_lon=day.cluster_lon,
                area_label=day.area_label,
                indoor_ratio=(
                    float(day.indoor_ratio) if day.indoor_ratio is not None else day_metrics.indoor_ratio
                ),
                weather_summary_json=day.weather_summary_json,
                swapped_from_day_index=day.swapped_from_day_index,
                weather_swap_note=day.weather_swap_note,
                metrics=day_metrics,
                items=public_items,
            )
        )

    metrics_dict = compute_trip_metrics_from_orm(trip)
    return PublicSharedTripResponse(
        share_slug=trip.share_slug or "",
        title=trip.title,
        destination=PublicDestinationSummary.model_validate(trip.destination),
        start_date=trip.start_date,
        end_date=trip.end_date,
        pace=trip.pace,
        transport_mode=trip.transport_mode,
        solver_version=trip.solver_version,
        fork_count=trip.fork_count,
        metrics=TripMetricsResponse(**metrics_dict),
        days=public_days,
    )

"""Public destinations catalog and weather preview endpoints."""
from datetime import datetime, timedelta, timezone
from typing import Dict, List
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.spatial import Destination, POI
from app.schemas.destination import DestinationDetailResponse, DestinationListItem
from app.services import weather as weather_service

router = APIRouter(prefix="/destinations", tags=["Destinations"])


@router.get("", response_model=List[DestinationListItem])
def list_destinations(db: Session = Depends(get_db)):
    """Public list of active destinations with seeded active POI counts."""
    destinations = (
        db.query(Destination)
        .filter(Destination.is_active.is_(True))
        .order_by(Destination.name.asc())
        .all()
    )

    counts_rows = (
        db.query(POI.destination_id, func.count(POI.id))
        .filter(POI.is_active.is_(True))
        .group_by(POI.destination_id)
        .all()
    )
    poi_counts = {dest_id: int(count) for dest_id, count in counts_rows}

    return [
        DestinationListItem(
            slug=dest.slug,
            name=dest.name,
            country_code=dest.country_code,
            admin_region=dest.admin_region,
            timezone=dest.timezone,
            center_lat=dest.center_lat,
            center_lon=dest.center_lon,
            poi_count=poi_counts.get(dest.id, 0),
            is_solo_enabled=dest.is_solo_enabled,
        )
        for dest in destinations
    ]


@router.get("/{slug}", response_model=DestinationDetailResponse)
def get_destination(slug: str, db: Session = Depends(get_db)):
    """Returns destination metadata, active POI category counts, and cached 7-day weather preview."""
    normalized = slug.strip().lower()
    destination = (
        db.query(Destination)
        .filter(Destination.slug == normalized, Destination.is_active.is_(True))
        .first()
    )
    if not destination:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Destination '{slug}' not found.",
        )

    cat_rows = (
        db.query(POI.category, func.count(POI.id))
        .filter(POI.destination_id == destination.id, POI.is_active.is_(True))
        .group_by(POI.category)
        .all()
    )
    category_counts: Dict[str, int] = {
        str(cat): int(cnt) for cat, cnt in sorted(cat_rows, key=lambda r: str(r[0]))
    }
    poi_count = sum(category_counts.values())

    now_utc = datetime.now(timezone.utc)
    try:
        dest_today = now_utc.astimezone(ZoneInfo(destination.timezone)).date()
    except Exception:
        dest_today = now_utc.date()

    weather_map = weather_service.get_destination_weather(
        db,
        destination,
        dest_today,
        dest_today + timedelta(days=6),
    )
    db.commit()

    weather_preview = [
        weather_map[d].to_summary_dict() for d in sorted(weather_map.keys())
    ]

    return DestinationDetailResponse(
        slug=destination.slug,
        name=destination.name,
        country_code=destination.country_code,
        admin_region=destination.admin_region,
        timezone=destination.timezone,
        center_lat=destination.center_lat,
        center_lon=destination.center_lon,
        poi_count=poi_count,
        is_solo_enabled=destination.is_solo_enabled,
        default_radius_m=destination.default_radius_m,
        category_counts=category_counts,
        weather_preview=weather_preview,
    )

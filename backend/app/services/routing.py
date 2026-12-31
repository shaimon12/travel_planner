"""Deterministic travel-time & distance estimation with pluggable provider interface."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, Protocol, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from app.models.spatial import POI, TravelTimeMatrix

EARTH_RADIUS_KM = 6371.0088

# Realistic urban detour multipliers and average door-to-door speeds
WALKING_DETOUR = 1.30
TRANSIT_DETOUR = 1.30
DRIVING_DETOUR = 1.25

WALKING_SPEED_KPH = 4.8
TRANSIT_SPEED_KPH = 18.0
DRIVING_SPEED_KPH = 28.0

TRANSIT_OVERHEAD_SEC = 6 * 60  # 6 min base wait / transfer overhead
DRIVING_OVERHEAD_SEC = 5 * 60  # 5 min pickup / parking overhead

MIXED_WALKING_THRESHOLD_KM = 2.0
MATRIX_CACHE_TTL = timedelta(days=30)

TravelLeg = Tuple[int, int, str, str]  # (duration_sec, distance_m, effective_mode, provider)
MemoryMatrixCache = Dict[Tuple[UUID, UUID, str], TravelLeg]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Returns great-circle distance in kilometers between two WGS84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_KM * c


class RoutingProvider(Protocol):
    """Thin provider interface so Geoapify / OpenRouteService can plug in later."""

    provider_name: str

    def estimate_leg(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        mode: str,
    ) -> TravelLeg:
        ...


class HaversineRoutingProvider:
    """Fast, zero-cost deterministic urban travel-time estimator."""

    provider_name: str = "haversine_est"

    def estimate_leg(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        mode: str = "mixed",
    ) -> TravelLeg:
        normalized_mode = (mode or "mixed").strip().lower()
        if normalized_mode not in {"walking", "transit", "driving", "mixed"}:
            normalized_mode = "mixed"

        straight_km = haversine_km(lat1, lon1, lat2, lon2)
        if straight_km < 1e-5:
            eff = "walking" if normalized_mode == "mixed" else normalized_mode
            return (0, 0, eff, self.provider_name)

        if normalized_mode == "mixed":
            effective_mode = (
                "walking" if straight_km <= MIXED_WALKING_THRESHOLD_KM else "transit"
            )
        else:
            effective_mode = normalized_mode

        if effective_mode == "walking":
            routed_km = straight_km * WALKING_DETOUR
            duration_sec = max(60, int(round((routed_km / WALKING_SPEED_KPH) * 3600.0)))
        elif effective_mode == "transit":
            routed_km = straight_km * TRANSIT_DETOUR
            duration_sec = int(
                round((routed_km / TRANSIT_SPEED_KPH) * 3600.0 + TRANSIT_OVERHEAD_SEC)
            )
        else:  # driving
            routed_km = straight_km * DRIVING_DETOUR
            duration_sec = int(
                round((routed_km / DRIVING_SPEED_KPH) * 3600.0 + DRIVING_OVERHEAD_SEC)
            )

        distance_m = max(1, int(round(routed_km * 1000.0)))
        return (duration_sec, distance_m, effective_mode, self.provider_name)


DEFAULT_ROUTING_PROVIDER = HaversineRoutingProvider()


def estimate_travel(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    mode: str = "mixed",
    *,
    provider: Optional[RoutingProvider] = None,
) -> TravelLeg:
    """
    Estimates travel between two coordinates.
    Returns (duration_sec, distance_m, effective_mode, provider).
    """
    active_provider = provider or DEFAULT_ROUTING_PROVIDER
    return active_provider.estimate_leg(lat1, lon1, lat2, lon2, mode)


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_or_cache_matrix_leg(
    db: Optional[Session],
    origin_poi: POI,
    dest_poi: POI,
    profile: str,
    *,
    memory_cache: Optional[MemoryMatrixCache] = None,
    persist_to_db: bool = False,
    provider: Optional[RoutingProvider] = None,
) -> TravelLeg:
    """
    Resolves a pairwise travel leg using:
    1. In-memory dict cache during a single solve (O(1), millisecond solves across 180 POIs)
    2. Optional DB lookup/write in `travel_time_matrices` when `persist_to_db=True`
    3. Deterministic provider estimation (`haversine_est` by default).
    """
    norm_profile = (profile or "mixed").strip().lower()
    cache_key = (origin_poi.id, dest_poi.id, norm_profile)

    if memory_cache is not None and cache_key in memory_cache:
        return memory_cache[cache_key]

    now_utc = datetime.now(timezone.utc)
    if db is not None and persist_to_db and origin_poi.id and dest_poi.id:
        row = (
            db.query(TravelTimeMatrix)
            .filter(
                TravelTimeMatrix.origin_poi_id == origin_poi.id,
                TravelTimeMatrix.dest_poi_id == dest_poi.id,
                TravelTimeMatrix.profile == norm_profile,
            )
            .first()
        )
        if row is not None:
            exp = _to_utc(row.expires_at)
            if exp is None or exp > now_utc:
                eff_mode = norm_profile
                if norm_profile == "mixed":
                    eff_mode = (
                        "walking"
                        if (row.distance_m / 1000.0) <= (MIXED_WALKING_THRESHOLD_KM * WALKING_DETOUR)
                        else "transit"
                    )
                leg: TravelLeg = (row.duration_sec, row.distance_m, eff_mode, row.provider)
                if memory_cache is not None:
                    memory_cache[cache_key] = leg
                return leg

    leg = estimate_travel(
        origin_poi.lat,
        origin_poi.lon,
        dest_poi.lat,
        dest_poi.lon,
        norm_profile,
        provider=provider,
    )

    if memory_cache is not None:
        memory_cache[cache_key] = leg

    if db is not None and persist_to_db and origin_poi.id and dest_poi.id:
        duration_sec, distance_m, _, provider_name = leg
        existing = (
            db.query(TravelTimeMatrix)
            .filter(
                TravelTimeMatrix.origin_poi_id == origin_poi.id,
                TravelTimeMatrix.dest_poi_id == dest_poi.id,
                TravelTimeMatrix.profile == norm_profile,
            )
            .first()
        )
        if existing is None:
            db.add(
                TravelTimeMatrix(
                    origin_poi_id=origin_poi.id,
                    dest_poi_id=dest_poi.id,
                    profile=norm_profile,
                    duration_sec=duration_sec,
                    distance_m=distance_m,
                    provider=provider_name,
                    fetched_at=now_utc,
                    expires_at=now_utc + MATRIX_CACHE_TTL,
                )
            )
        else:
            existing.duration_sec = duration_sec
            existing.distance_m = distance_m
            existing.provider = provider_name
            existing.fetched_at = now_utc
            existing.expires_at = now_utc + MATRIX_CACHE_TTL

    return leg

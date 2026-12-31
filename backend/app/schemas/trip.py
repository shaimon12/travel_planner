"""Pydantic schemas for trips, items, checklists, weather sync, and public share/remix."""
import uuid
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

PaceLiteral = Literal["relaxed", "balanced", "packed"]
TransportModeLiteral = Literal["walking", "transit", "driving", "mixed"]
ItemStatusLiteral = Literal["planned", "visited", "skipped"]


class TripCreate(BaseModel):
    destination_slug: Optional[str] = None
    destination_id: Optional[uuid.UUID] = None
    start_date: date
    end_date: date
    pace: PaceLiteral = "balanced"
    transport_mode: TransportModeLiteral = "mixed"
    title: Optional[str] = Field(default=None, max_length=200)
    preferences: Dict[str, Any] = Field(default_factory=dict)
    apply_weather_swaps: bool = True
    seed: Optional[int] = None

    @model_validator(mode="after")
    def validate_trip_inputs(self) -> "TripCreate":
        if not self.destination_slug and not self.destination_id:
            raise ValueError("Either destination_slug or destination_id is required.")
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date.")
        num_days = (self.end_date - self.start_date).days + 1
        if num_days > 14:
            raise ValueError("Trips may be at most 14 days long in V1.")
        return self


class TripUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    is_public_share: Optional[bool] = None
    notes: Optional[str] = None
    client_rev: Optional[int] = Field(default=None, ge=1)


class TripItemUpdate(BaseModel):
    is_locked: Optional[bool] = None
    status: Optional[ItemStatusLiteral] = None
    user_note: Optional[str] = None
    position: Optional[int] = Field(default=None, ge=0)


class ChecklistItemCreate(BaseModel):
    label: str = Field(..., min_length=1, max_length=255)
    is_done: bool = False


class ChecklistItemUpdate(BaseModel):
    label: Optional[str] = Field(default=None, min_length=1, max_length=255)
    is_done: Optional[bool] = None


class WeatherSyncRequest(BaseModel):
    apply: bool = False


class WeatherSwapDiffItem(BaseModel):
    from_day_index: int
    to_day_index: int
    from_date: str
    to_date: str
    reason: str
    before_indoor_ratios: Dict[str, float]
    after_indoor_ratios: Dict[str, float]
    note: str


class DayMetricsResponse(BaseModel):
    total_travel_min: float = 0.0
    total_distance_km: float = 0.0
    indoor_ratio: float = 0.5
    stop_count: int = 0
    area_label: str = ""
    weather_badge: str = ""


class TripMetricsResponse(BaseModel):
    route_efficiency_score: int = 0
    total_distance_km: float = 0.0
    total_travel_min: float = 0.0
    outdoor_days: int = 0
    indoor_days: int = 0
    total_stops: int = 0
    packing_checklist: List[str] = Field(default_factory=list)


class TripItemResponse(BaseModel):
    id: uuid.UUID
    trip_day_id: uuid.UUID
    poi_id: Optional[uuid.UUID] = None
    poi_name_snapshot: str
    category_snapshot: str
    indoor_outdoor_snap: str
    lat_snapshot: float
    lon_snapshot: float
    position: int
    start_time_local: Optional[time] = None
    end_time_local: Optional[time] = None
    travel_from_prev_sec: Optional[int] = None
    travel_mode_from_prev: Optional[str] = None
    is_locked: bool = False
    status: str = "planned"
    user_note: Optional[str] = None
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TripDayResponse(BaseModel):
    id: uuid.UUID
    trip_id: uuid.UUID
    day_index: int
    trip_date: date
    cluster_lat: Optional[float] = None
    cluster_lon: Optional[float] = None
    area_label: Optional[str] = None
    indoor_ratio: Optional[Decimal] = None
    weather_summary_json: Optional[Dict[str, Any]] = None
    swapped_from_day_index: Optional[int] = None
    weather_swap_note: Optional[str] = None
    notes: Optional[str] = None
    updated_at: datetime
    metrics: Optional[DayMetricsResponse] = None
    items: List[TripItemResponse] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class TripChecklistItemResponse(BaseModel):
    id: uuid.UUID
    trip_id: uuid.UUID
    label: str
    source: str
    is_done: bool
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TripResponse(BaseModel):
    id: uuid.UUID
    user_id: Optional[uuid.UUID] = None
    is_guest: bool = False
    destination_id: uuid.UUID
    title: str
    start_date: date
    end_date: date
    pace: str
    transport_mode: str
    preferences: Dict[str, Any] = Field(default_factory=dict)
    solver_version: str
    share_slug: Optional[str] = None
    is_public_share: bool = False
    forked_from_trip_id: Optional[uuid.UUID] = None
    fork_count: int = 0
    last_weather_sync_at: Optional[datetime] = None
    client_rev: int = 1
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TripDetailResponse(TripResponse):
    destination_slug: Optional[str] = None
    destination_name: Optional[str] = None
    notes: Optional[str] = None
    metrics: Optional[TripMetricsResponse] = None
    weather_swap_preview: List[WeatherSwapDiffItem] = Field(default_factory=list)
    days: List[TripDayResponse] = Field(default_factory=list)
    checklist_items: List[TripChecklistItemResponse] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class WeatherSyncResponse(BaseModel):
    trip_id: uuid.UUID
    applied: bool
    client_rev: int
    swap_diff: List[WeatherSwapDiffItem] = Field(default_factory=list)
    trip: TripDetailResponse


# --- Public read-only Share & Remix schemas (strictly zero PII / zero private notes) ---


class PublicDestinationSummary(BaseModel):
    slug: str
    name: str
    country_code: str
    timezone: str
    center_lat: float
    center_lon: float

    model_config = ConfigDict(from_attributes=True)


class PublicTripItemResponse(BaseModel):
    position: int
    poi_name_snapshot: str
    category_snapshot: str
    indoor_outdoor_snap: str
    lat_snapshot: float
    lon_snapshot: float
    start_time_local: Optional[time] = None
    end_time_local: Optional[time] = None
    travel_from_prev_sec: Optional[int] = None
    travel_mode_from_prev: Optional[str] = None
    status: str = "planned"


class PublicTripDayResponse(BaseModel):
    day_index: int
    trip_date: date
    cluster_lat: Optional[float] = None
    cluster_lon: Optional[float] = None
    area_label: Optional[str] = None
    indoor_ratio: Optional[float] = None
    weather_summary_json: Optional[Dict[str, Any]] = None
    swapped_from_day_index: Optional[int] = None
    weather_swap_note: Optional[str] = None
    metrics: DayMetricsResponse
    items: List[PublicTripItemResponse] = Field(default_factory=list)


class PublicSharedTripResponse(BaseModel):
    share_slug: str
    title: str
    destination: PublicDestinationSummary
    start_date: date
    end_date: date
    pace: str
    transport_mode: str
    solver_version: str
    fork_count: int = 0
    metrics: TripMetricsResponse
    days: List[PublicTripDayResponse] = Field(default_factory=list)
    attribution: str = (
        "Planned with Dayfold · Map data © OpenStreetMap contributors · Weather © Open-Meteo"
    )


class TripRemixRequest(BaseModel):
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    pace: Optional[PaceLiteral] = None
    transport_mode: Optional[TransportModeLiteral] = None
    title: Optional[str] = Field(default=None, max_length=200)
    seed: Optional[int] = None

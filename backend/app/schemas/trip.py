import uuid
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class TripCreate(BaseModel):
    destination_slug: Optional[str] = None
    destination_id: Optional[uuid.UUID] = None
    title: Optional[str] = None
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    pace: str = Field(default="balanced")
    transport_mode: str = Field(default="mixed")
    preferences: dict[str, Any] = Field(default_factory=dict)


class TripUpdate(BaseModel):
    title: Optional[str] = None
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    pace: Optional[str] = None
    transport_mode: Optional[str] = None
    preferences: Optional[dict[str, Any]] = None
    is_public_share: Optional[bool] = None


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
    weather_summary_json: Optional[dict[str, Any]] = None
    swapped_from_day_index: Optional[int] = None
    weather_swap_note: Optional[str] = None
    notes: Optional[str] = None
    updated_at: datetime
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
    preferences: dict[str, Any] = Field(default_factory=dict)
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
    days: List[TripDayResponse] = Field(default_factory=list)
    checklist_items: List[TripChecklistItemResponse] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class TripChatStubRequest(BaseModel):
    content: str = Field(..., min_length=1)

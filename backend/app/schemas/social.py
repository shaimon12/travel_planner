"""Pydantic schemas for Solo Waitlist, Double-Blind Overlap, and Public Hangouts."""
import uuid
from datetime import date, datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.user import DEFAULT_POLICY_VERSION, SourcePlatformLiteral

DMPreferenceLiteral = Literal["after_shared_hangout", "mutual_opt_in", "disabled"]
VisibilityStatusUpdateLiteral = Literal["active", "paused"]
HangoutCategoryLiteral = Literal[
    "coffee", "walk", "museum", "food", "daytrip", "other"
]
OverlapStateLiteral = Literal["below_threshold", "threshold_met"]


def _clean_tag_list(values: Optional[List[str]], max_items: int = 8) -> Optional[List[str]]:
    if values is None:
        return None
    cleaned: List[str] = []
    seen: set[str] = set()
    for raw in values:
        item = str(raw).strip()
        if not item:
            continue
        if len(item) > 40:
            item = item[:40]
        key = item.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    if len(cleaned) > max_items:
        raise ValueError(f"At most {max_items} items are allowed.")
    return cleaned


class SoloProfileResponse(BaseModel):
    user_id: uuid.UUID
    is_18_plus: bool
    age_verification_method: Optional[str] = None
    age_verified_at: Optional[datetime] = None
    is_enabled: bool = False
    bio_short: Optional[str] = None
    languages: List[str] = Field(default_factory=list)
    travel_style_tags: List[str] = Field(default_factory=list)
    dm_preference: str = "after_shared_hangout"
    visibility_status: str = "paused"
    updated_at: Optional[datetime] = None


class SoloOnboardingRequest(BaseModel):
    confirm_18_plus: bool
    accept_community_guidelines: bool
    policy_version: str = Field(
        default=DEFAULT_POLICY_VERSION, min_length=1, max_length=32
    )
    source_platform: SourcePlatformLiteral = "web"
    bio_short: Optional[str] = Field(default=None, max_length=240)
    languages: Optional[List[str]] = None
    travel_style_tags: Optional[List[str]] = None
    dm_preference: Optional[DMPreferenceLiteral] = None

    @field_validator("languages")
    @classmethod
    def validate_languages(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        return _clean_tag_list(v, max_items=8)

    @field_validator("travel_style_tags")
    @classmethod
    def validate_travel_style_tags(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        return _clean_tag_list(v, max_items=8)


class SoloProfileUpdate(BaseModel):
    is_enabled: Optional[bool] = None
    bio_short: Optional[str] = Field(default=None, max_length=240)
    languages: Optional[List[str]] = None
    travel_style_tags: Optional[List[str]] = None
    dm_preference: Optional[DMPreferenceLiteral] = None
    visibility_status: Optional[VisibilityStatusUpdateLiteral] = None

    @field_validator("languages")
    @classmethod
    def validate_languages(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        return _clean_tag_list(v, max_items=8)

    @field_validator("travel_style_tags")
    @classmethod
    def validate_travel_style_tags(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        return _clean_tag_list(v, max_items=8)


class OverlapStatusResponse(BaseModel):
    overlap_state: OverlapStateLiteral
    anonymized_count: Optional[int] = None
    threshold: int = 3
    display_label: str


class TravelIntentWindowCreate(BaseModel):
    """Intentionally accepts ONLY city slug + date range — never hotel, street address, or GPS."""

    model_config = ConfigDict(extra="forbid")

    destination_slug: str = Field(..., min_length=1, max_length=100)
    start_date: date
    end_date: date
    trip_id: Optional[uuid.UUID] = None
    notify_on_threshold: bool = True

    @model_validator(mode="after")
    def validate_date_span(self) -> "TravelIntentWindowCreate":
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date.")
        if (self.end_date - self.start_date).days > 60:
            raise ValueError("Travel window span cannot exceed 60 days.")
        return self


class TravelIntentWindowResponse(BaseModel):
    id: uuid.UUID
    destination_id: uuid.UUID
    destination_slug: str
    destination_name: str
    is_solo_enabled: bool
    trip_id: Optional[uuid.UUID] = None
    start_date: date
    end_date: date
    opt_in_matching: bool
    notify_on_threshold: bool
    status: str
    created_at: datetime
    overlap_state: OverlapStateLiteral
    anonymized_count: Optional[int] = None
    threshold: int = 3
    display_label: str


class HangoutCreate(BaseModel):
    destination_slug: str = Field(..., min_length=1, max_length=100)
    title: str = Field(..., min_length=3, max_length=100)
    description: Optional[str] = Field(default=None, max_length=500)
    category: HangoutCategoryLiteral = "coffee"
    public_venue_name: str = Field(..., min_length=2, max_length=200)
    meeting_area_label: str = Field(..., min_length=2, max_length=200)
    venue_lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    venue_lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    starts_at: datetime
    ends_at: datetime
    max_attendees: int = Field(default=6, ge=2, le=10)

    @model_validator(mode="after")
    def validate_time_range(self) -> "HangoutCreate":
        if self.ends_at <= self.starts_at:
            raise ValueError("ends_at must be after starts_at.")
        return self


class HangoutResponse(BaseModel):
    id: uuid.UUID
    destination_id: uuid.UUID
    destination_slug: str
    destination_name: str
    creator_user_id: Optional[uuid.UUID] = None
    host_display_name: str = "Dayfold Traveler"
    title: str
    description: Optional[str] = None
    category: str
    public_venue_name: str
    meeting_area_label: str
    venue_lat: Optional[float] = None
    venue_lon: Optional[float] = None
    starts_at: datetime
    ends_at: datetime
    max_attendees: int
    attendee_count: int
    is_joined: bool = False
    is_host: bool = False
    status: str
    created_at: datetime


class HangoutListResponse(BaseModel):
    destination_slug: str
    destination_name: str
    destination_solo_enabled: bool
    hangouts: List[HangoutResponse] = Field(default_factory=list)

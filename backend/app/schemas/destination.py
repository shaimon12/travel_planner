"""Pydantic schemas for public destination endpoints."""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class DestinationListItem(BaseModel):
    slug: str
    name: str
    country_code: str
    admin_region: Optional[str] = None
    timezone: str
    center_lat: float
    center_lon: float
    poi_count: int = 0
    is_solo_enabled: bool = False

    model_config = ConfigDict(from_attributes=True)


class DestinationDetailResponse(DestinationListItem):
    default_radius_m: int = 12000
    category_counts: Dict[str, int] = Field(default_factory=dict)
    weather_preview: List[Dict[str, Any]] = Field(default_factory=list)

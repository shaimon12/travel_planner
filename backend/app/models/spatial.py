import uuid
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    func,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Destination(Base):
    """Supported destination city metadata for deterministic planning."""

    __tablename__ = "destinations"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    slug: Mapped[str] = mapped_column(
        String(100), nullable=False, unique=True, index=True
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    country_code: Mapped[str] = mapped_column(String(2), nullable=False)
    admin_region: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    center_lat: Mapped[float] = mapped_column(Float, nullable=False)
    center_lon: Mapped[float] = mapped_column(Float, nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), nullable=False)
    default_radius_m: Mapped[int] = mapped_column(
        Integer, nullable=False, default=12000, server_default="12000"
    )
    is_solo_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    solo_min_overlap_threshold: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, default=3, server_default="3"
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    pois = relationship(
        "POI", back_populates="destination", cascade="all, delete-orphan"
    )
    weather_snapshots = relationship(
        "WeatherSnapshot", back_populates="destination", cascade="all, delete-orphan"
    )
    trips = relationship("Trip", back_populates="destination")

    def __repr__(self) -> str:
        return f"<Destination slug={self.slug} name={self.name}>"


class POI(Base):
    """Point of interest associated with a destination."""

    __tablename__ = "pois"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    destination_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("destinations.id", ondelete="CASCADE"),
        nullable=False,
    )
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    source_id: Mapped[str] = mapped_column(String(128), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    indoor_outdoor: Mapped[str] = mapped_column(String(16), nullable=False)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    avg_duration_min: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, default=60, server_default="60"
    )
    opening_hours_raw: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    opening_hours_json: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSON, nullable=True
    )
    popularity_score: Mapped[Decimal] = mapped_column(
        Numeric(5, 2), nullable=False, default=Decimal("0.00"), server_default="0"
    )
    price_tier: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    wikidata_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    website: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    accessibility_tags: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    raw_tags: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    last_fetched_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )

    __table_args__ = (
        UniqueConstraint("source", "source_id", name="uq_pois_source_source_id"),
        Index(
            "ix_pois_dest_category_indoor",
            "destination_id",
            "category",
            "indoor_outdoor",
        ),
        Index("ix_pois_dest_lat_lon", "destination_id", "lat", "lon"),
        CheckConstraint(
            "source IN ('osm_overpass', 'geoapify', 'curated')",
            name="ck_pois_source",
        ),
        CheckConstraint(
            "indoor_outdoor IN ('indoor', 'outdoor', 'mixed')",
            name="ck_pois_indoor_outdoor",
        ),
    )

    destination = relationship("Destination", back_populates="pois")


class TravelTimeMatrix(Base):
    """Cached pairwise travel time and distance between POIs."""

    __tablename__ = "travel_time_matrices"

    origin_poi_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("pois.id", ondelete="CASCADE"),
        primary_key=True,
    )
    dest_poi_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("pois.id", ondelete="CASCADE"),
        primary_key=True,
    )
    profile: Mapped[str] = mapped_column(String(32), primary_key=True)
    duration_sec: Mapped[int] = mapped_column(Integer, nullable=False)
    distance_m: Mapped[int] = mapped_column(Integer, nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        CheckConstraint(
            "provider IN ('haversine_est', 'ors', 'geoapify')",
            name="ck_travel_time_matrices_provider",
        ),
    )


class WeatherSnapshot(Base):
    """Daily weather forecast or seasonal baseline snapshot per destination."""

    __tablename__ = "weather_snapshots"

    destination_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("destinations.id", ondelete="CASCADE"),
        primary_key=True,
    )
    forecast_date: Mapped[date] = mapped_column(Date, primary_key=True)
    temp_max_c: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    temp_min_c: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    precip_mm: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    precip_prob_pct: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    weather_code: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    wind_max_kph: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_rain_heavy: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    is_extreme_heat: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    is_seasonal_baseline: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    destination = relationship("Destination", back_populates="weather_snapshots")

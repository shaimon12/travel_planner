import uuid
from datetime import date, datetime, time, timezone
from decimal import Decimal
from typing import Any, Optional

from sqlalchemy import (
    BigInteger,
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
    Time,
    UniqueConstraint,
    Uuid,
    false,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Trip(Base):
    """User or guest trip itinerary header with share/remix metadata."""

    __tablename__ = "trips"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    is_guest: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    destination_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("destinations.id"),
        nullable=False,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    end_date: Mapped[date] = mapped_column(Date, nullable=False)
    pace: Mapped[str] = mapped_column(
        String(16), nullable=False, default="balanced", server_default="balanced"
    )
    transport_mode: Mapped[str] = mapped_column(
        String(16), nullable=False, default="mixed", server_default="mixed"
    )
    preferences: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    solver_version: Mapped[str] = mapped_column(
        String(32), nullable=False, default="v1.0.0", server_default="v1.0.0"
    )
    share_slug: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, unique=True, index=True
    )
    is_public_share: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    forked_from_trip_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("trips.id", ondelete="SET NULL"),
        nullable=True,
    )
    fork_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    last_weather_sync_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    client_rev: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=1, server_default="1"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )
    deleted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        CheckConstraint("end_date >= start_date", name="ck_trips_date_range"),
        CheckConstraint(
            "pace IN ('relaxed', 'balanced', 'packed')",
            name="ck_trips_pace",
        ),
        CheckConstraint(
            "transport_mode IN ('walking', 'transit', 'driving', 'mixed')",
            name="ck_trips_transport_mode",
        ),
    )

    user = relationship("User", back_populates="trips")
    destination = relationship("Destination", back_populates="trips")
    days = relationship(
        "TripDay",
        back_populates="trip",
        cascade="all, delete-orphan",
        order_by="TripDay.day_index.asc()",
    )
    checklist_items = relationship(
        "TripChecklistItem",
        back_populates="trip",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Trip id={self.id} title={self.title}>"


class TripDay(Base):
    """Single clustered itinerary day within a trip."""

    __tablename__ = "trip_days"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    trip_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("trips.id", ondelete="CASCADE"),
        nullable=False,
    )
    day_index: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    trip_date: Mapped[date] = mapped_column(Date, nullable=False)
    cluster_lat: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    cluster_lon: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    area_label: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    indoor_ratio: Mapped[Optional[Decimal]] = mapped_column(
        Numeric(4, 3), nullable=True
    )
    weather_summary_json: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSON, nullable=True
    )
    swapped_from_day_index: Mapped[Optional[int]] = mapped_column(
        SmallInteger, nullable=True
    )
    weather_swap_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )

    __table_args__ = (
        UniqueConstraint("trip_id", "day_index", name="uq_trip_days_trip_day_index"),
    )

    trip = relationship("Trip", back_populates="days")
    items = relationship(
        "TripItem",
        back_populates="trip_day",
        cascade="all, delete-orphan",
        order_by="TripItem.position.asc()",
    )


class TripItem(Base):
    """Ordered stop within a trip day, storing immutable POI snapshots."""

    __tablename__ = "trip_items"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    trip_day_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("trip_days.id", ondelete="CASCADE"),
        nullable=False,
    )
    poi_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("pois.id", ondelete="SET NULL"),
        nullable=True,
    )
    poi_name_snapshot: Mapped[str] = mapped_column(String(255), nullable=False)
    category_snapshot: Mapped[str] = mapped_column(String(64), nullable=False)
    indoor_outdoor_snap: Mapped[str] = mapped_column(String(16), nullable=False)
    lat_snapshot: Mapped[float] = mapped_column(Float, nullable=False)
    lon_snapshot: Mapped[float] = mapped_column(Float, nullable=False)
    position: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    start_time_local: Mapped[Optional[time]] = mapped_column(Time, nullable=True)
    end_time_local: Mapped[Optional[time]] = mapped_column(Time, nullable=True)
    travel_from_prev_sec: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    travel_mode_from_prev: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_locked: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="planned", server_default="planned"
    )
    user_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )

    __table_args__ = (
        Index("ix_trip_items_day_position", "trip_day_id", "position"),
        CheckConstraint(
            "status IN ('planned', 'visited', 'skipped')",
            name="ck_trip_items_status",
        ),
    )

    trip_day = relationship("TripDay", back_populates="items")
    poi = relationship("POI")


class TripChecklistItem(Base):
    """Packing / preparation checklist item attached to a trip."""

    __tablename__ = "trip_checklist_items"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    trip_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("trips.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    label: Mapped[str] = mapped_column(String(255), nullable=False)
    source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="user", server_default="user"
    )
    is_done: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "source IN ('weather_auto', 'user')",
            name="ck_trip_checklist_items_source",
        ),
    )

    trip = relationship("Trip", back_populates="checklist_items")

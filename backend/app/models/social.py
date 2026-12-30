import uuid
from datetime import date, datetime, timezone
from typing import Optional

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
    SmallInteger,
    String,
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


class SoloProfile(Base):
    """Opt-in solo traveler matching profile."""

    __tablename__ = "solo_profiles"

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    is_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    bio_short: Mapped[Optional[str]] = mapped_column(String(240), nullable=True)
    languages: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    travel_style_tags: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )
    dm_preference: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="after_shared_hangout",
        server_default="after_shared_hangout",
    )
    visibility_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="active",
        server_default="active",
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
            "dm_preference IN ('after_shared_hangout', 'mutual_opt_in', 'disabled')",
            name="ck_solo_profiles_dm_preference",
        ),
        CheckConstraint(
            "visibility_status IN ('active', 'paused', 'shadow_hidden')",
            name="ck_solo_profiles_visibility_status",
        ),
    )

    user = relationship("User", back_populates="solo_profile")


class TravelIntentWindow(Base):
    """Date range window expressing a user's travel overlap intent for a destination."""

    __tablename__ = "travel_intent_windows"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    destination_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("destinations.id"),
        nullable=False,
    )
    trip_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("trips.id", ondelete="SET NULL"),
        nullable=True,
    )
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    end_date: Mapped[date] = mapped_column(Date, nullable=False)
    opt_in_matching: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    notify_on_threshold: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="waitlist", server_default="waitlist"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    __table_args__ = (
        Index(
            "ix_travel_intent_windows_dest_dates",
            "destination_id",
            "start_date",
            "end_date",
        ),
        CheckConstraint(
            "end_date >= start_date", name="ck_travel_intent_windows_date_range"
        ),
        CheckConstraint(
            "status IN ('waitlist', 'active', 'paused', 'expired')",
            name="ck_travel_intent_windows_status",
        ),
    )


class SoloWaitlistNotification(Base):
    """Deduplication log of solo threshold notifications sent for a travel window."""

    __tablename__ = "solo_waitlist_notifications"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    window_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("travel_intent_windows.id", ondelete="CASCADE"),
        nullable=False,
    )
    notified_threshold: Mapped[int] = mapped_column(Integer, nullable=False)
    sent_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    __table_args__ = (
        UniqueConstraint(
            "window_id",
            "notified_threshold",
            name="uq_solo_waitlist_notifications_window_threshold",
        ),
    )


class Hangout(Base):
    """Small-group public meetup in a destination."""

    __tablename__ = "hangouts"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    destination_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("destinations.id"),
        nullable=False,
        index=True,
    )
    creator_user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    title: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    public_venue_name: Mapped[str] = mapped_column(String(200), nullable=False)
    meeting_area_label: Mapped[str] = mapped_column(String(200), nullable=False)
    venue_lat: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    venue_lon: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    starts_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    ends_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    max_attendees: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, default=6, server_default="6"
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="scheduled", server_default="scheduled"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "category IN ('coffee', 'walk', 'museum', 'food', 'daytrip', 'other')",
            name="ck_hangouts_category",
        ),
        CheckConstraint(
            "max_attendees >= 2 AND max_attendees <= 10",
            name="ck_hangouts_max_attendees",
        ),
        CheckConstraint(
            "status IN ('scheduled', 'cancelled', 'completed', 'removed_by_mod')",
            name="ck_hangouts_status",
        ),
        CheckConstraint("ends_at > starts_at", name="ck_hangouts_time_range"),
    )


class HangoutMember(Base):
    """Membership record linking users to hangouts."""

    __tablename__ = "hangout_members"

    hangout_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("hangouts.id", ondelete="CASCADE"),
        primary_key=True,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    role: Mapped[str] = mapped_column(
        String(16), nullable=False, default="member", server_default="member"
    )
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="joined", server_default="joined"
    )
    joined_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "role IN ('host', 'member')", name="ck_hangout_members_role"
        ),
        CheckConstraint(
            "status IN ('joined', 'left', 'removed', 'checked_in')",
            name="ck_hangout_members_status",
        ),
    )


class DMThread(Base):
    """Mutual opt-in direct message thread unlocked via a shared hangout."""

    __tablename__ = "dm_threads"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_a_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_b_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    unlocked_via_hangout_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("hangouts.id"),
        nullable=False,
    )
    user_a_opted_in: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    user_b_opted_in: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pending_mutual",
        server_default="pending_mutual",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        CheckConstraint("user_a_id < user_b_id", name="ck_dm_threads_user_order"),
        UniqueConstraint("user_a_id", "user_b_id", name="uq_dm_threads_user_pair"),
        CheckConstraint(
            "status IN ('pending_mutual', 'active', 'locked_by_block', 'closed')",
            name="ck_dm_threads_status",
        ),
    )


class Message(Base):
    """Message belonging to either a hangout room or a DM thread (mutually exclusive)."""

    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    hangout_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("hangouts.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    dm_thread_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("dm_threads.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    sender_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    body: Mapped[str] = mapped_column(String(2000), nullable=False)
    is_hidden: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    deleted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        CheckConstraint(
            "(hangout_id IS NOT NULL AND dm_thread_id IS NULL) OR (hangout_id IS NULL AND dm_thread_id IS NOT NULL)",
            name="ck_messages_single_target",
        ),
    )

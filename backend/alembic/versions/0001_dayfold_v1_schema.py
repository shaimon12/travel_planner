"""Dayfold V1 extension-free schema.

Revision ID: 0001_dayfold_v1_schema
Revises:
Create Date: 2026-04-16 00:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0001_dayfold_v1_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. users
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("email", sa.String(length=320), nullable=True),
        sa.Column("hashed_password", sa.Text(), nullable=True),
        sa.Column("display_name", sa.String(length=120), nullable=False),
        sa.Column("handle", sa.String(length=64), nullable=True),
        sa.Column("role", sa.String(length=32), nullable=False, server_default="user"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="active"),
        sa.Column("is_18_plus", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("age_verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("age_verification_method", sa.String(length=32), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "role IN ('user', 'moderator', 'admin')", name="ck_users_role"
        ),
        sa.CheckConstraint(
            "status IN ('active', 'suspended', 'pending_deletion', 'deleted')",
            name="ck_users_status",
        ),
        sa.CheckConstraint(
            "age_verification_method IS NULL OR age_verification_method IN ('self_attest', 'third_party_id', 'app_store_signal')",
            name="ck_users_age_verification_method",
        ),
    )
    op.create_index(
        "ix_users_email_lower", "users", [sa.text("lower(email)")], unique=True
    )
    op.create_index(
        "ix_users_handle_lower", "users", [sa.text("lower(handle)")], unique=True
    )

    # 2. destinations
    op.create_table(
        "destinations",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("slug", sa.String(length=100), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("country_code", sa.String(length=2), nullable=False),
        sa.Column("admin_region", sa.String(length=120), nullable=True),
        sa.Column("center_lat", sa.Float(), nullable=False),
        sa.Column("center_lon", sa.Float(), nullable=False),
        sa.Column("timezone", sa.String(length=64), nullable=False),
        sa.Column(
            "default_radius_m", sa.Integer(), nullable=False, server_default="12000"
        ),
        sa.Column(
            "is_solo_enabled", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column(
            "solo_min_overlap_threshold",
            sa.SmallInteger(),
            nullable=False,
            server_default="3",
        ),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("ix_destinations_slug", "destinations", ["slug"], unique=True)

    # 3. auth_identities
    op.create_table(
        "auth_identities",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("provider_subject", sa.String(length=255), nullable=False),
        sa.Column("provider_email", sa.String(length=320), nullable=True),
        sa.Column(
            "is_private_relay", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column("apple_refresh_token_enc", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "provider", "provider_subject", name="uq_auth_identities_provider_subject"
        ),
        sa.CheckConstraint(
            "provider IN ('email', 'apple', 'google')",
            name="ck_auth_identities_provider",
        ),
    )
    op.create_index("ix_auth_identities_user_id", "auth_identities", ["user_id"])

    # 4. user_consents
    op.create_table(
        "user_consents",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("user_hash", sa.String(length=64), nullable=False),
        sa.Column("consent_type", sa.String(length=48), nullable=False),
        sa.Column("policy_version", sa.String(length=32), nullable=False),
        sa.Column("source_platform", sa.String(length=16), nullable=False),
        sa.Column(
            "accepted_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "consent_type IN ('tos', 'privacy_policy', 'community_guidelines', 'age_18_plus_attestation', 'solo_matching_opt_in', 'push_notifications')",
            name="ck_user_consents_type",
        ),
        sa.CheckConstraint(
            "source_platform IN ('web', 'ios', 'android')",
            name="ck_user_consents_platform",
        ),
    )
    op.create_index("ix_user_consents_user_id", "user_consents", ["user_id"])
    op.create_index("ix_user_consents_user_hash", "user_consents", ["user_hash"])

    # 5. account_deletion_requests
    op.create_table(
        "account_deletion_requests",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("user_hash", sa.String(length=64), nullable=False),
        sa.Column("requested_via", sa.String(length=32), nullable=False),
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default="pending_reauth",
        ),
        sa.Column(
            "apple_token_revoked",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column(
            "requested_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "requested_via IN ('in_app_ios', 'in_app_android', 'web_form')",
            name="ck_account_deletion_requested_via",
        ),
        sa.CheckConstraint(
            "status IN ('pending_reauth', 'queued', 'processing', 'completed', 'failed')",
            name="ck_account_deletion_status",
        ),
    )
    op.create_index(
        "ix_account_deletion_requests_user_id", "account_deletion_requests", ["user_id"]
    )
    op.create_index(
        "ix_account_deletion_requests_user_hash",
        "account_deletion_requests",
        ["user_hash"],
    )

    # 6. device_push_tokens
    op.create_table(
        "device_push_tokens",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("platform", sa.String(length=16), nullable=False),
        sa.Column("token", sa.String(length=512), nullable=False, unique=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "platform IN ('ios', 'android', 'web')",
            name="ck_device_push_tokens_platform",
        ),
    )
    op.create_index("ix_device_push_tokens_user_id", "device_push_tokens", ["user_id"])

    # 7. pois
    op.create_table(
        "pois",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "destination_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("destinations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("source_id", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("indoor_outdoor", sa.String(length=16), nullable=False),
        sa.Column("lat", sa.Float(), nullable=False),
        sa.Column("lon", sa.Float(), nullable=False),
        sa.Column(
            "avg_duration_min", sa.SmallInteger(), nullable=False, server_default="60"
        ),
        sa.Column("opening_hours_raw", sa.Text(), nullable=True),
        sa.Column("opening_hours_json", sa.JSON(), nullable=True),
        sa.Column(
            "popularity_score", sa.Numeric(5, 2), nullable=False, server_default="0"
        ),
        sa.Column("price_tier", sa.SmallInteger(), nullable=True),
        sa.Column("wikidata_id", sa.Text(), nullable=True),
        sa.Column("website", sa.Text(), nullable=True),
        sa.Column("accessibility_tags", sa.JSON(), nullable=False),
        sa.Column("raw_tags", sa.JSON(), nullable=False),
        sa.Column("last_fetched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.UniqueConstraint("source", "source_id", name="uq_pois_source_source_id"),
        sa.CheckConstraint(
            "source IN ('osm_overpass', 'geoapify', 'curated')", name="ck_pois_source"
        ),
        sa.CheckConstraint(
            "indoor_outdoor IN ('indoor', 'outdoor', 'mixed')",
            name="ck_pois_indoor_outdoor",
        ),
    )
    op.create_index(
        "ix_pois_dest_category_indoor",
        "pois",
        ["destination_id", "category", "indoor_outdoor"],
    )
    op.create_index("ix_pois_dest_lat_lon", "pois", ["destination_id", "lat", "lon"])

    # 8. travel_time_matrices
    op.create_table(
        "travel_time_matrices",
        sa.Column(
            "origin_poi_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("pois.id", ondelete="CASCADE"),
            primary_key=True,
            nullable=False,
        ),
        sa.Column(
            "dest_poi_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("pois.id", ondelete="CASCADE"),
            primary_key=True,
            nullable=False,
        ),
        sa.Column("profile", sa.String(length=32), primary_key=True, nullable=False),
        sa.Column("duration_sec", sa.Integer(), nullable=False),
        sa.Column("distance_m", sa.Integer(), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column(
            "fetched_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "provider IN ('haversine_est', 'ors', 'geoapify')",
            name="ck_travel_time_matrices_provider",
        ),
    )

    # 9. weather_snapshots
    op.create_table(
        "weather_snapshots",
        sa.Column(
            "destination_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("destinations.id", ondelete="CASCADE"),
            primary_key=True,
            nullable=False,
        ),
        sa.Column("forecast_date", sa.Date(), primary_key=True, nullable=False),
        sa.Column("temp_max_c", sa.Float(), nullable=True),
        sa.Column("temp_min_c", sa.Float(), nullable=True),
        sa.Column("precip_mm", sa.Float(), nullable=True),
        sa.Column("precip_prob_pct", sa.SmallInteger(), nullable=True),
        sa.Column("weather_code", sa.SmallInteger(), nullable=True),
        sa.Column("wind_max_kph", sa.Float(), nullable=True),
        sa.Column(
            "is_rain_heavy", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column(
            "is_extreme_heat", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column(
            "is_seasonal_baseline",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column(
            "fetched_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )

    # 10. trips
    op.create_table(
        "trips",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("is_guest", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column(
            "destination_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("destinations.id"),
            nullable=False,
        ),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("start_date", sa.Date(), nullable=False),
        sa.Column("end_date", sa.Date(), nullable=False),
        sa.Column(
            "pace", sa.String(length=16), nullable=False, server_default="balanced"
        ),
        sa.Column(
            "transport_mode",
            sa.String(length=16),
            nullable=False,
            server_default="mixed",
        ),
        sa.Column("preferences", sa.JSON(), nullable=False),
        sa.Column(
            "solver_version",
            sa.String(length=32),
            nullable=False,
            server_default="v1.0.0",
        ),
        sa.Column("share_slug", sa.String(length=64), nullable=True),
        sa.Column(
            "is_public_share", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column(
            "forked_from_trip_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("trips.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("fork_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_weather_sync_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("client_rev", sa.BigInteger(), nullable=False, server_default="1"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("end_date >= start_date", name="ck_trips_date_range"),
        sa.CheckConstraint(
            "pace IN ('relaxed', 'balanced', 'packed')", name="ck_trips_pace"
        ),
        sa.CheckConstraint(
            "transport_mode IN ('walking', 'transit', 'driving', 'mixed')",
            name="ck_trips_transport_mode",
        ),
    )
    op.create_index("ix_trips_user_id", "trips", ["user_id"])
    op.create_index("ix_trips_destination_id", "trips", ["destination_id"])
    op.create_index("ix_trips_share_slug", "trips", ["share_slug"], unique=True)

    # 11. trip_days
    op.create_table(
        "trip_days",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "trip_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("trips.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("day_index", sa.SmallInteger(), nullable=False),
        sa.Column("trip_date", sa.Date(), nullable=False),
        sa.Column("cluster_lat", sa.Float(), nullable=True),
        sa.Column("cluster_lon", sa.Float(), nullable=True),
        sa.Column("area_label", sa.Text(), nullable=True),
        sa.Column("indoor_ratio", sa.Numeric(4, 3), nullable=True),
        sa.Column("weather_summary_json", sa.JSON(), nullable=True),
        sa.Column("swapped_from_day_index", sa.SmallInteger(), nullable=True),
        sa.Column("weather_swap_note", sa.Text(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("trip_id", "day_index", name="uq_trip_days_trip_day_index"),
    )

    # 12. trip_items
    op.create_table(
        "trip_items",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "trip_day_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("trip_days.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "poi_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("pois.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("poi_name_snapshot", sa.String(length=255), nullable=False),
        sa.Column("category_snapshot", sa.String(length=64), nullable=False),
        sa.Column("indoor_outdoor_snap", sa.String(length=16), nullable=False),
        sa.Column("lat_snapshot", sa.Float(), nullable=False),
        sa.Column("lon_snapshot", sa.Float(), nullable=False),
        sa.Column("position", sa.SmallInteger(), nullable=False),
        sa.Column("start_time_local", sa.Time(), nullable=True),
        sa.Column("end_time_local", sa.Time(), nullable=True),
        sa.Column("travel_from_prev_sec", sa.Integer(), nullable=True),
        sa.Column("travel_mode_from_prev", sa.Text(), nullable=True),
        sa.Column("is_locked", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column(
            "status", sa.String(length=16), nullable=False, server_default="planned"
        ),
        sa.Column("user_note", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "status IN ('planned', 'visited', 'skipped')", name="ck_trip_items_status"
        ),
    )
    op.create_index(
        "ix_trip_items_day_position", "trip_items", ["trip_day_id", "position"]
    )

    # 13. trip_checklist_items
    op.create_table(
        "trip_checklist_items",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "trip_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("trips.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("label", sa.String(length=255), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False, server_default="user"),
        sa.Column("is_done", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "source IN ('weather_auto', 'user')", name="ck_trip_checklist_items_source"
        ),
    )
    op.create_index(
        "ix_trip_checklist_items_trip_id", "trip_checklist_items", ["trip_id"]
    )

    # 14. solo_profiles
    op.create_table(
        "solo_profiles",
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            primary_key=True,
            nullable=False,
        ),
        sa.Column(
            "is_enabled", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column("bio_short", sa.String(length=240), nullable=True),
        sa.Column("languages", sa.JSON(), nullable=False),
        sa.Column("travel_style_tags", sa.JSON(), nullable=False),
        sa.Column(
            "dm_preference",
            sa.String(length=32),
            nullable=False,
            server_default="after_shared_hangout",
        ),
        sa.Column(
            "visibility_status",
            sa.String(length=32),
            nullable=False,
            server_default="active",
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "dm_preference IN ('after_shared_hangout', 'mutual_opt_in', 'disabled')",
            name="ck_solo_profiles_dm_preference",
        ),
        sa.CheckConstraint(
            "visibility_status IN ('active', 'paused', 'shadow_hidden')",
            name="ck_solo_profiles_visibility_status",
        ),
    )

    # 15. travel_intent_windows
    op.create_table(
        "travel_intent_windows",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "destination_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("destinations.id"),
            nullable=False,
        ),
        sa.Column(
            "trip_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("trips.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("start_date", sa.Date(), nullable=False),
        sa.Column("end_date", sa.Date(), nullable=False),
        sa.Column(
            "opt_in_matching", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column(
            "notify_on_threshold",
            sa.Boolean(),
            nullable=False,
            server_default=sa.true(),
        ),
        sa.Column(
            "status", sa.String(length=16), nullable=False, server_default="waitlist"
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "end_date >= start_date", name="ck_travel_intent_windows_date_range"
        ),
        sa.CheckConstraint(
            "status IN ('waitlist', 'active', 'paused', 'expired')",
            name="ck_travel_intent_windows_status",
        ),
    )
    op.create_index(
        "ix_travel_intent_windows_user_id", "travel_intent_windows", ["user_id"]
    )
    op.create_index(
        "ix_travel_intent_windows_dest_dates",
        "travel_intent_windows",
        ["destination_id", "start_date", "end_date"],
    )

    # 16. solo_waitlist_notifications
    op.create_table(
        "solo_waitlist_notifications",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "window_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("travel_intent_windows.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("notified_threshold", sa.Integer(), nullable=False),
        sa.Column(
            "sent_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "window_id",
            "notified_threshold",
            name="uq_solo_waitlist_notifications_window_threshold",
        ),
    )

    # 17. hangouts
    op.create_table(
        "hangouts",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "destination_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("destinations.id"),
            nullable=False,
        ),
        sa.Column(
            "creator_user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("title", sa.String(length=100), nullable=False),
        sa.Column("description", sa.String(length=500), nullable=True),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("public_venue_name", sa.String(length=200), nullable=False),
        sa.Column("meeting_area_label", sa.String(length=200), nullable=False),
        sa.Column("venue_lat", sa.Float(), nullable=True),
        sa.Column("venue_lon", sa.Float(), nullable=True),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ends_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "max_attendees", sa.SmallInteger(), nullable=False, server_default="6"
        ),
        sa.Column(
            "status", sa.String(length=32), nullable=False, server_default="scheduled"
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "category IN ('coffee', 'walk', 'museum', 'food', 'daytrip', 'other')",
            name="ck_hangouts_category",
        ),
        sa.CheckConstraint(
            "max_attendees >= 2 AND max_attendees <= 10",
            name="ck_hangouts_max_attendees",
        ),
        sa.CheckConstraint(
            "status IN ('scheduled', 'cancelled', 'completed', 'removed_by_mod')",
            name="ck_hangouts_status",
        ),
        sa.CheckConstraint("ends_at > starts_at", name="ck_hangouts_time_range"),
    )
    op.create_index("ix_hangouts_destination_id", "hangouts", ["destination_id"])

    # 18. hangout_members
    op.create_table(
        "hangout_members",
        sa.Column(
            "hangout_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("hangouts.id", ondelete="CASCADE"),
            primary_key=True,
            nullable=False,
        ),
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            primary_key=True,
            nullable=False,
        ),
        sa.Column("role", sa.String(length=16), nullable=False, server_default="member"),
        sa.Column(
            "status", sa.String(length=16), nullable=False, server_default="joined"
        ),
        sa.Column(
            "joined_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "role IN ('host', 'member')", name="ck_hangout_members_role"
        ),
        sa.CheckConstraint(
            "status IN ('joined', 'left', 'removed', 'checked_in')",
            name="ck_hangout_members_status",
        ),
    )

    # 19. dm_threads
    op.create_table(
        "dm_threads",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "user_a_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_b_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "unlocked_via_hangout_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("hangouts.id"),
            nullable=False,
        ),
        sa.Column(
            "user_a_opted_in", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column(
            "user_b_opted_in", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default="pending_mutual",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("user_a_id < user_b_id", name="ck_dm_threads_user_order"),
        sa.UniqueConstraint("user_a_id", "user_b_id", name="uq_dm_threads_user_pair"),
        sa.CheckConstraint(
            "status IN ('pending_mutual', 'active', 'locked_by_block', 'closed')",
            name="ck_dm_threads_status",
        ),
    )

    # 20. messages
    op.create_table(
        "messages",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "hangout_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("hangouts.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "dm_thread_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("dm_threads.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "sender_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("body", sa.String(length=2000), nullable=False),
        sa.Column("is_hidden", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "(hangout_id IS NOT NULL AND dm_thread_id IS NULL) OR (hangout_id IS NULL AND dm_thread_id IS NOT NULL)",
            name="ck_messages_single_target",
        ),
    )
    op.create_index("ix_messages_hangout_id", "messages", ["hangout_id"])
    op.create_index("ix_messages_dm_thread_id", "messages", ["dm_thread_id"])

    # 21. user_blocks
    op.create_table(
        "user_blocks",
        sa.Column(
            "blocker_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            primary_key=True,
            nullable=False,
        ),
        sa.Column(
            "blocked_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            primary_key=True,
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint("blocker_id != blocked_id", name="ck_user_blocks_not_self"),
    )

    # 22. user_keyword_filters
    op.create_table(
        "user_keyword_filters",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("keyword", sa.String(length=40), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "user_id", "keyword", name="uq_user_keyword_filters_user_keyword"
        ),
        sa.CheckConstraint(
            "length(keyword) >= 2 AND length(keyword) <= 40",
            name="ck_user_keyword_filters_length",
        ),
    )

    # 23. safety_reports
    op.create_table(
        "safety_reports",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "reporter_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "reported_user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("target_type", sa.String(length=32), nullable=False),
        sa.Column("target_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("reason", sa.String(length=32), nullable=False),
        sa.Column(
            "severity", sa.String(length=32), nullable=False, server_default="normal"
        ),
        sa.Column("evidence_snapshot", sa.JSON(), nullable=False),
        sa.Column("reporter_notes", sa.Text(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="open"),
        sa.Column("sla_due_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "target_type IN ('user', 'hangout', 'message', 'solo_profile')",
            name="ck_safety_reports_target_type",
        ),
        sa.CheckConstraint(
            "reason IN ('csae_suspected', 'underage_user', 'harassment', 'hate_or_explicit', 'unsafe_meetup', 'spam_scam', 'impersonation', 'other')",
            name="ck_safety_reports_reason",
        ),
        sa.CheckConstraint(
            "severity IN ('normal', 'high', 'critical_csae')",
            name="ck_safety_reports_severity",
        ),
        sa.CheckConstraint(
            "status IN ('open', 'in_review', 'escalated_authority', 'resolved_action', 'resolved_no_action')",
            name="ck_safety_reports_status",
        ),
    )
    op.create_index("ix_safety_reports_reporter_id", "safety_reports", ["reporter_id"])
    op.create_index(
        "ix_safety_reports_reported_user_id", "safety_reports", ["reported_user_id"]
    )

    # 24. moderation_actions
    op.create_table(
        "moderation_actions",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "report_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("safety_reports.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "moderator_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "target_user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("target_user_hash", sa.Text(), nullable=True),
        sa.Column("action_type", sa.String(length=32), nullable=False),
        sa.Column("reason_code", sa.String(length=64), nullable=False),
        sa.Column("internal_notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "action_type IN ('warn', 'content_hide', 'hangout_cancel', 'solo_suspend', 'account_ban', 'escalate_authority')",
            name="ck_moderation_actions_action_type",
        ),
    )
    op.create_index(
        "ix_moderation_actions_report_id", "moderation_actions", ["report_id"]
    )
    op.create_index(
        "ix_moderation_actions_target_user_id", "moderation_actions", ["target_user_id"]
    )


def downgrade() -> None:
    op.drop_table("moderation_actions")
    op.drop_table("safety_reports")
    op.drop_table("user_keyword_filters")
    op.drop_table("user_blocks")
    op.drop_table("messages")
    op.drop_table("dm_threads")
    op.drop_table("hangout_members")
    op.drop_table("hangouts")
    op.drop_table("solo_waitlist_notifications")
    op.drop_table("travel_intent_windows")
    op.drop_table("solo_profiles")
    op.drop_table("trip_checklist_items")
    op.drop_table("trip_items")
    op.drop_table("trip_days")
    op.drop_table("trips")
    op.drop_table("weather_snapshots")
    op.drop_table("travel_time_matrices")
    op.drop_table("pois")
    op.drop_table("device_push_tokens")
    op.drop_table("account_deletion_requests")
    op.drop_table("user_consents")
    op.drop_table("auth_identities")
    op.drop_table("destinations")
    op.drop_table("users")

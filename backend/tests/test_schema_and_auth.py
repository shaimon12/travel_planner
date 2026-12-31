import uuid
from datetime import date, datetime, time, timezone
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.core.database import Base, create_db_engine, get_db
from app.main import app as fastapi_app
from app.models import (
    AuthIdentity,
    Destination,
    Message,
    Trip,
    TripChecklistItem,
    TripDay,
    TripItem,
    User,
    UserBlock,
)


@pytest.fixture()
def temp_db_session(tmp_path):
    """Provides an isolated temporary SQLite database session and overrides FastAPI get_db."""
    db_file = tmp_path / "dayfold_test.db"
    engine = create_db_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    fastapi_app.dependency_overrides[get_db] = _override_get_db
    db = TestingSessionLocal()
    try:
        yield db, engine
    finally:
        db.close()
        fastapi_app.dependency_overrides.clear()
        engine.dispose()


@pytest.fixture()
def client(temp_db_session):
    with TestClient(fastapi_app) as test_client:
        yield test_client


def _create_destination(db, slug: str = "tokyo-jp") -> Destination:
    dest = Destination(
        slug=slug,
        name="Tokyo",
        country_code="JP",
        admin_region="Tokyo",
        center_lat=35.6762,
        center_lon=139.6503,
        timezone="Asia/Tokyo",
        default_radius_m=12000,
    )
    db.add(dest)
    db.commit()
    db.refresh(dest)
    return dest


def test_schema_creates_all_v1_tables(temp_db_session):
    _, engine = temp_db_session
    expected_tables = {
        "users",
        "auth_identities",
        "user_consents",
        "account_deletion_requests",
        "device_push_tokens",
        "destinations",
        "pois",
        "travel_time_matrices",
        "weather_snapshots",
        "trips",
        "trip_days",
        "trip_items",
        "trip_checklist_items",
        "solo_profiles",
        "travel_intent_windows",
        "solo_waitlist_notifications",
        "hangouts",
        "hangout_members",
        "dm_threads",
        "messages",
        "user_blocks",
        "user_keyword_filters",
        "safety_reports",
        "moderation_actions",
    }
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))
    assert len(Base.metadata.tables) == 24


def test_health_endpoint_zero_db():
    # Remove any DB dependency override and verify /health works with zero DB dependency
    fastapi_app.dependency_overrides.clear()
    with TestClient(fastapi_app) as test_client:
        resp = test_client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_register_login_and_auth_identity(client, temp_db_session):
    db, _ = temp_db_session

    reg_resp = client.post(
        "/api/auth/register",
        json={
            "email": "Alice@Example.COM",
            "password": "securepassword123",
            "display_name": "Alice Walker",
        },
    )
    assert reg_resp.status_code == 201, reg_resp.text
    body = reg_resp.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "alice@example.com"
    assert body["user"]["display_name"] == "Alice Walker"
    assert body["user"]["status"] == "active"

    user_uuid = uuid.UUID(body["user"]["id"])
    identity = (
        db.query(AuthIdentity)
        .filter(AuthIdentity.user_id == user_uuid, AuthIdentity.provider == "email")
        .first()
    )
    assert identity is not None
    assert identity.provider_subject == "alice@example.com"
    assert identity.provider_email == "alice@example.com"

    # Duplicate registration (case-insensitive) rejected
    dup_resp = client.post(
        "/api/auth/register",
        json={
            "email": "ALICE@example.com",
            "password": "anotherpassword",
            "name": "Duplicate",
        },
    )
    assert dup_resp.status_code == 400

    # Login works and /me returns current user
    login_resp = client.post(
        "/api/auth/login",
        json={"email": "ALICE@example.com", "password": "securepassword123"},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]

    me_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 200
    assert me_resp.json()["display_name"] == "Alice Walker"

    # Wrong password rejected
    bad_login = client.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "wrongpassword"},
    )
    assert bad_login.status_code == 401

    # Suspended user cannot log in or authenticate
    db_user = db.query(User).filter(User.id == user_uuid).first()
    db_user.status = "suspended"
    db.commit()

    suspended_me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert suspended_me.status_code == 401
    suspended_login = client.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "securepassword123"},
    )
    assert suspended_login.status_code == 401


def test_guest_trip_claiming_and_isolation(client, temp_db_session):
    db, _ = temp_db_session
    dest = _create_destination(db, slug="paris-fr")

    # Seed an unclaimed guest trip
    guest_trip = Trip(
        user_id=None,
        is_guest=True,
        destination_id=dest.id,
        title="Guest Paris Escape",
        start_date=date(2026, 6, 1),
        end_date=date(2026, 6, 3),
        pace="balanced",
        transport_mode="mixed",
    )
    db.add(guest_trip)
    db.commit()
    db.refresh(guest_trip)

    # Unauthenticated caller can read unclaimed guest trip
    guest_get = client.get(f"/api/trips/{guest_trip.id}")
    assert guest_get.status_code == 200
    assert guest_get.json()["title"] == "Guest Paris Escape"

    # User A registers and claims guest_trip
    reg_a = client.post(
        "/api/auth/register",
        json={
            "email": "usera@example.com",
            "password": "password123",
            "name": "User A",
            "guest_trip_id": str(guest_trip.id),
        },
    )
    assert reg_a.status_code == 201
    token_a = reg_a.json()["access_token"]
    user_a_id = reg_a.json()["user"]["id"]

    db.expire_all()
    claimed = db.query(Trip).filter(Trip.id == guest_trip.id).first()
    assert str(claimed.user_id) == user_a_id
    assert claimed.is_guest is False

    # Unauthenticated caller can NO LONGER access the claimed trip
    assert client.get(f"/api/trips/{guest_trip.id}").status_code == 404

    # User B registers passing User A's trip ID as guest_trip_id -> must NOT steal ownership
    reg_b = client.post(
        "/api/auth/register",
        json={
            "email": "userb@example.com",
            "password": "password123",
            "display_name": "User B",
            "guest_trip_id": str(guest_trip.id),
        },
    )
    assert reg_b.status_code == 201
    token_b = reg_b.json()["access_token"]

    db.expire_all()
    still_a = db.query(Trip).filter(Trip.id == guest_trip.id).first()
    assert str(still_a.user_id) == user_a_id

    # User B cannot view, patch, or delete User A's trip
    headers_b = {"Authorization": f"Bearer {token_b}"}
    assert client.get(f"/api/trips/{guest_trip.id}", headers=headers_b).status_code == 404
    assert (
        client.patch(
            f"/api/trips/{guest_trip.id}",
            json={"title": "Hijacked Title"},
            headers=headers_b,
        ).status_code
        == 404
    )
    assert client.delete(f"/api/trips/{guest_trip.id}", headers=headers_b).status_code == 404

    # User A sees the trip in GET /api/trips; obsolete /chat endpoint is removed (404)
    headers_a = {"Authorization": f"Bearer {token_a}"}
    list_a = client.get("/api/trips", headers=headers_a)
    assert list_a.status_code == 200
    assert len(list_a.json()) == 1
    assert list_a.json()[0]["id"] == str(guest_trip.id)

    removed_chat = client.post(
        f"/api/trips/{guest_trip.id}/chat",
        json={"content": "swap day 2"},
        headers=headers_a,
    )
    assert removed_chat.status_code == 404

    # POST /api/trips with an unseeded destination (0 POIs) returns 400 cleanly
    no_pois_resp = client.post(
        "/api/trips",
        json={
            "destination_slug": "paris-fr",
            "start_date": "2026-07-01",
            "end_date": "2026-07-03",
            "title": "New Trip",
        },
        headers=headers_a,
    )
    assert no_pois_resp.status_code == 400

    # Malformed UUID returns 404 cleanly
    assert client.get("/api/trips/not-a-uuid", headers=headers_a).status_code == 404


def test_trip_share_remix_and_nested_persistence(client, temp_db_session):
    db, _ = temp_db_session
    dest = _create_destination(db, slug="rome-it")

    reg = client.post(
        "/api/auth/register",
        json={
            "email": "sharer@example.com",
            "password": "password123",
            "display_name": "Sharer",
        },
    )
    token = reg.json()["access_token"]
    user_id = uuid.UUID(reg.json()["user"]["id"])

    original = Trip(
        user_id=user_id,
        is_guest=False,
        destination_id=dest.id,
        title="Classic Rome 3 Days",
        start_date=date(2026, 9, 10),
        end_date=date(2026, 9, 12),
        pace="relaxed",
        transport_mode="walking",
        preferences={"interests": ["museum", "landmark"]},
        share_slug="rome-classic-abc123",
        is_public_share=True,
        fork_count=4,
        client_rev=3,
    )
    db.add(original)
    db.flush()

    day1 = TripDay(
        trip_id=original.id,
        day_index=0,
        trip_date=date(2026, 9, 10),
        cluster_lat=41.8902,
        cluster_lon=12.4922,
        area_label="Ancient Rome",
        indoor_ratio=Decimal("0.250"),
        weather_summary_json={"temp_max_c": 26.0, "is_rain_heavy": False},
    )
    db.add(day1)
    db.flush()

    item1 = TripItem(
        trip_day_id=day1.id,
        poi_name_snapshot="Colosseum",
        category_snapshot="landmark",
        indoor_outdoor_snap="outdoor",
        lat_snapshot=41.8902,
        lon_snapshot=12.4922,
        position=0,
        start_time_local=time(9, 0),
        end_time_local=time(10, 30),
        travel_from_prev_sec=0,
        travel_mode_from_prev="walking",
    )
    check1 = TripChecklistItem(
        trip_id=original.id,
        label="Pack sunscreen & hat",
        source="weather_auto",
        is_done=False,
    )
    db.add_all([item1, check1])
    db.flush()

    remixed = Trip(
        user_id=user_id,
        is_guest=False,
        destination_id=dest.id,
        title="My Remix of Classic Rome",
        start_date=date(2026, 10, 1),
        end_date=date(2026, 10, 3),
        forked_from_trip_id=original.id,
        share_slug="rome-remix-xyz789",
        is_public_share=False,
    )
    db.add(remixed)
    db.commit()

    resp = client.get(
        f"/api/trips/{original.id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["share_slug"] == "rome-classic-abc123"
    assert data["is_public_share"] is True
    assert data["fork_count"] == 4
    assert data["client_rev"] == 3
    assert len(data["days"]) == 1
    assert data["days"][0]["area_label"] == "Ancient Rome"
    assert len(data["days"][0]["items"]) == 1
    assert data["days"][0]["items"][0]["poi_name_snapshot"] == "Colosseum"
    assert len(data["checklist_items"]) == 1
    assert data["checklist_items"][0]["source"] == "weather_auto"

    remix_resp = client.get(
        f"/api/trips/{remixed.id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert remix_resp.status_code == 200
    assert remix_resp.json()["forked_from_trip_id"] == str(original.id)


def test_v1_check_constraints_enforced(temp_db_session):
    db, _ = temp_db_session
    u = User(email="checker@example.com", display_name="Checker")
    db.add(u)
    db.commit()

    # Self-block must fail check constraint
    db.add(UserBlock(blocker_id=u.id, blocked_id=u.id))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()

    # Message with both hangout_id and dm_thread_id null must fail check constraint
    db.add(Message(hangout_id=None, dm_thread_id=None, sender_id=u.id, body="orphan"))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()

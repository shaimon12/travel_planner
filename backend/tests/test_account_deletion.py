"""Tests for consent logging, account deletion cascade/audit-hash retention, and public deletion requests."""
import uuid
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.core.database import Base, create_db_engine, get_db
from app.core.security import hash_user_id
from app.main import app as fastapi_app
from app.models import (
    AccountDeletionRequest,
    AuthIdentity,
    Destination,
    DevicePushToken,
    Hangout,
    Message,
    ModerationAction,
    SoloProfile,
    TravelIntentWindow,
    Trip,
    User,
    UserBlock,
    UserConsent,
    UserKeywordFilter,
)


@pytest.fixture()
def temp_db_session(tmp_path):
    db_file = tmp_path / "dayfold_account_test.db"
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


def _seed_destination(db) -> Destination:
    dest = Destination(
        slug="kyoto-jp",
        name="Kyoto",
        country_code="JP",
        admin_region="Kyoto",
        center_lat=35.0116,
        center_lon=135.7681,
        timezone="Asia/Tokyo",
        default_radius_m=12000,
    )
    db.add(dest)
    db.commit()
    db.refresh(dest)
    return dest


def test_register_and_explicit_consent_logging(client, temp_db_session):
    db, _ = temp_db_session

    reg = client.post(
        "/api/auth/register",
        json={
            "email": "consent@example.com",
            "password": "password123",
            "display_name": "Consent Tester",
            "accepted_policies": True,
            "policy_version": "2026-04",
            "source_platform": "web",
        },
    )
    assert reg.status_code == 201, reg.text
    token = reg.json()["access_token"]
    user_id = uuid.UUID(reg.json()["user"]["id"])

    # Signup recorded both tos and privacy_policy consents with salted user_hash
    consents = db.query(UserConsent).filter(UserConsent.user_id == user_id).all()
    assert {c.consent_type for c in consents} == {"tos", "privacy_policy"}
    expected_hash = hash_user_id(user_id)
    assert all(c.user_hash == expected_hash and len(c.user_hash) == 64 for c in consents)

    # Explicit POST /api/auth/consent works for authenticated user
    extra = client.post(
        "/api/auth/consent",
        json={
            "consent_type": "push_notifications",
            "policy_version": "2026-04",
            "source_platform": "ios",
        },
        headers={"Authorization": f"Bearer {token}"},
    )
    assert extra.status_code == 201, extra.text
    assert extra.json()["consent_type"] == "push_notifications"
    assert extra.json()["source_platform"] == "ios"

    # Unauthenticated consent call rejected
    unauth = client.post(
        "/api/auth/consent",
        json={"consent_type": "tos", "policy_version": "2026-04"},
    )
    assert unauth.status_code == 401


def test_delete_account_validation_and_full_cleanup(client, temp_db_session):
    db, _ = temp_db_session
    dest = _seed_destination(db)

    reg = client.post(
        "/api/auth/register",
        json={
            "email": "delete.me@example.com",
            "password": "my-secret-password",
            "display_name": "Delete Me",
            "accepted_policies": True,
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    user_id = uuid.UUID(reg.json()["user"]["id"])
    headers = {"Authorization": f"Bearer {token}"}

    # Seed another user for block & hangout fixtures
    other = User(email="other@example.com", display_name="Other User")
    db.add(other)
    db.flush()

    trip = Trip(
        user_id=user_id,
        is_guest=False,
        destination_id=dest.id,
        title="Kyoto Autumn",
        start_date=date(2026, 11, 1),
        end_date=date(2026, 11, 3),
    )
    push_tok = DevicePushToken(
        user_id=user_id,
        platform="web",
        token="push-token-abc-123",
    )
    solo = SoloProfile(user_id=user_id, is_enabled=True, bio_short="Coffee lover")
    intent = TravelIntentWindow(
        user_id=user_id,
        destination_id=dest.id,
        start_date=date(2026, 11, 1),
        end_date=date(2026, 11, 3),
    )
    block = UserBlock(blocker_id=user_id, blocked_id=other.id)
    kw = UserKeywordFilter(user_id=user_id, keyword="spamword")
    now = datetime.now(timezone.utc)
    hangout = Hangout(
        destination_id=dest.id,
        creator_user_id=user_id,
        title="Morning Matcha",
        category="coffee",
        public_venue_name="Kamo Cafe",
        meeting_area_label="Gion",
        starts_at=now + timedelta(days=5),
        ends_at=now + timedelta(days=5, hours=2),
    )
    db.add_all([trip, push_tok, solo, intent, block, kw, hangout])
    db.flush()

    msg = Message(
        hangout_id=hangout.id,
        sender_id=user_id,
        body="See you all at 9am!",
    )
    mod_action = ModerationAction(
        target_user_id=user_id,
        action_type="warn",
        reason_code="minor_spam",
    )
    db.add_all([msg, mod_action])
    db.commit()

    # 1. Wrong confirm_text rejected
    bad_confirm = client.request(
        "DELETE",
        "/api/auth/account",
        json={"password": "my-secret-password", "confirm_text": "delete"},
        headers=headers,
    )
    assert bad_confirm.status_code == 400

    # 2. Wrong password rejected
    bad_pw = client.request(
        "DELETE",
        "/api/auth/account",
        json={"password": "wrong-password", "confirm_text": "DELETE"},
        headers=headers,
    )
    assert bad_pw.status_code == 400
    assert db.query(User).filter(User.id == user_id).first() is not None

    # 3. Successful deletion
    ok_del = client.request(
        "DELETE",
        "/api/auth/account",
        json={
            "password": "my-secret-password",
            "confirm_text": "DELETE",
            "requested_via": "web_form",
        },
        headers=headers,
    )
    assert ok_del.status_code == 200, ok_del.text
    assert ok_del.json()["status"] == "deleted"

    db.expire_all()
    expected_hash = hash_user_id(user_id)

    # Personal rows removed
    assert db.query(User).filter(User.id == user_id).first() is None
    assert db.query(AuthIdentity).filter(AuthIdentity.user_id == user_id).count() == 0
    assert db.query(Trip).filter(Trip.user_id == user_id).count() == 0
    assert db.query(DevicePushToken).filter(DevicePushToken.user_id == user_id).count() == 0
    assert db.query(SoloProfile).filter(SoloProfile.user_id == user_id).count() == 0
    assert db.query(TravelIntentWindow).filter(TravelIntentWindow.user_id == user_id).count() == 0
    assert db.query(UserBlock).filter(UserBlock.blocker_id == user_id).count() == 0
    assert db.query(UserKeywordFilter).filter(UserKeywordFilter.user_id == user_id).count() == 0

    # Audit trails preserved with user_id=None and non-empty salted hash
    consents = db.query(UserConsent).filter(UserConsent.user_hash == expected_hash).all()
    assert len(consents) == 2
    assert all(c.user_id is None for c in consents)

    del_reqs = (
        db.query(AccountDeletionRequest)
        .filter(AccountDeletionRequest.user_hash == expected_hash)
        .all()
    )
    assert len(del_reqs) == 1
    assert del_reqs[0].user_id is None
    assert del_reqs[0].status == "completed"
    assert del_reqs[0].completed_at is not None

    mod_after = db.query(ModerationAction).filter(ModerationAction.id == mod_action.id).first()
    assert mod_after is not None
    assert mod_after.target_user_id is None
    assert mod_after.target_user_hash == expected_hash

    # Message scrubbed
    msg_after = db.query(Message).filter(Message.id == msg.id).first()
    assert msg_after is not None
    assert msg_after.body == "[deleted]"
    assert msg_after.sender_id is None
    assert msg_after.deleted_at is not None

    # Token no longer valid
    assert client.get("/api/auth/me", headers=headers).status_code == 401


def test_public_deletion_request_neutral_response(client, temp_db_session):
    db, _ = temp_db_session

    reg = client.post(
        "/api/auth/register",
        json={
            "email": "existing@example.com",
            "password": "password123",
            "display_name": "Existing User",
        },
    )
    assert reg.status_code == 201
    existing_uid = uuid.UUID(reg.json()["user"]["id"])

    resp_known = client.post(
        "/api/account/deletion-request",
        json={"email": "EXISTING@example.com", "notes": "Lost access to device"},
    )
    resp_unknown = client.post(
        "/api/account/deletion-request",
        json={"email": "nobody@example.com"},
    )

    assert resp_known.status_code == 202
    assert resp_unknown.status_code == 202
    # Strictly identical neutral payload so account existence is never leaked
    assert resp_known.json() == resp_unknown.json()

    rows = db.query(AccountDeletionRequest).all()
    assert len(rows) == 2
    assert all(r.status == "pending_reauth" and r.requested_via == "web_form" for r in rows)
    hashes = {r.user_hash for r in rows}
    assert hash_user_id(existing_uid) in hashes
    assert hash_user_id("email:nobody@example.com") in hashes

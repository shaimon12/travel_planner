"""Tests for Solo Waitlist, Double-Blind Overlap Privacy, Public Hangouts, and Trust & Safety / CSAE controls."""
import uuid
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.core.database import Base, create_db_engine, get_db
from app.core.limiter import limiter
from app.core.security import hash_user_id
from app.main import app as fastapi_app
from app.models import (
    DMThread,
    Destination,
    Hangout,
    SafetyReport,
    User,
    UserConsent,
)


@pytest.fixture()
def temp_db_session(tmp_path):
    db_file = tmp_path / "dayfold_solo_safety_test.db"
    engine = create_db_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    # Reset in-memory SlowAPI counters between isolated test cases
    limiter._storage.reset()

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


def _register_user(
    client: TestClient,
    email: str,
    display_name: str,
    db=None,
    handle: str | None = None,
) -> tuple[str, dict]:
    res = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "password": "password123",
            "display_name": display_name,
            "accepted_policies": True,
        },
    )
    assert res.status_code == 201, res.text
    body = res.json()
    token = body["access_token"]
    user = body["user"]
    if db is not None and handle is not None:
        db_user = db.query(User).filter(User.id == uuid.UUID(user["id"])).first()
        db_user.handle = handle
        db.commit()
    return token, user


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _onboard_solo(client: TestClient, token: str) -> dict:
    res = client.post(
        "/api/solo/onboarding",
        headers=_auth(token),
        json={
            "confirm_18_plus": True,
            "accept_community_guidelines": True,
            "policy_version": "2026-04",
            "source_platform": "web",
        },
    )
    assert res.status_code == 200, res.text
    return res.json()


def _seed_destination(
    db,
    *,
    slug: str = "kyoto-jp",
    name: str = "Kyoto",
    is_solo_enabled: bool = False,
    threshold: int = 3,
) -> Destination:
    dest = Destination(
        slug=slug,
        name=name,
        country_code="JP",
        admin_region=name,
        center_lat=35.0116,
        center_lon=135.7681,
        timezone="Asia/Tokyo",
        default_radius_m=12000,
        is_solo_enabled=is_solo_enabled,
        solo_min_overlap_threshold=threshold,
    )
    db.add(dest)
    db.commit()
    db.refresh(dest)
    return dest


def test_18_plus_gate_onboarding_consents_and_profile_revocation(client, temp_db_session):
    db, _ = temp_db_session
    _seed_destination(db, slug="kyoto-jp", name="Kyoto", is_solo_enabled=True)
    token, user = _register_user(client, "gate@example.com", "Gate Tester")

    # Safe defaults before onboarding
    prof = client.get("/api/solo/profile", headers=_auth(token))
    assert prof.status_code == 200
    assert prof.json()["is_18_plus"] is False
    assert prof.json()["is_enabled"] is False

    # Cannot enable via PATCH before 18+ attestation
    patch_fail = client.patch(
        "/api/solo/profile",
        headers=_auth(token),
        json={"is_enabled": True},
    )
    assert patch_fail.status_code == 403

    # Non-18+ user blocked from creating windows or hangouts
    win_fail = client.post(
        "/api/solo/windows",
        headers=_auth(token),
        json={
            "destination_slug": "kyoto-jp",
            "start_date": "2027-04-10",
            "end_date": "2027-04-15",
        },
    )
    assert win_fail.status_code == 403

    starts = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    ends = (datetime.now(timezone.utc) + timedelta(days=2, hours=2)).isoformat()
    hangout_fail = client.post(
        "/api/solo/hangouts",
        headers=_auth(token),
        json={
            "destination_slug": "kyoto-jp",
            "title": "Morning Matcha Walk",
            "category": "coffee",
            "public_venue_name": "Kurasu Coffee",
            "meeting_area_label": "Shimogyo Ward",
            "starts_at": starts,
            "ends_at": ends,
            "max_attendees": 5,
        },
    )
    assert hangout_fail.status_code == 403

    # Onboarding fails if 18+ or community guidelines unchecked
    bad_onboard = client.post(
        "/api/solo/onboarding",
        headers=_auth(token),
        json={
            "confirm_18_plus": False,
            "accept_community_guidelines": True,
            "policy_version": "2026-04",
        },
    )
    assert bad_onboard.status_code == 400

    # Complete onboarding
    onboarded = _onboard_solo(client, token)
    assert onboarded["is_18_plus"] is True
    assert onboarded["age_verification_method"] == "self_attest"
    assert onboarded["is_enabled"] is True
    assert onboarded["visibility_status"] == "active"

    # Verify salted consents logged
    uid = uuid.UUID(user["id"])
    expected_hash = hash_user_id(uid)
    consents = (
        db.query(UserConsent)
        .filter(UserConsent.user_id == uid)
        .all()
    )
    consent_types = {c.consent_type for c in consents}
    assert {
        "age_18_plus_attestation",
        "community_guidelines",
        "solo_matching_opt_in",
    }.issubset(consent_types)
    assert all(c.user_hash == expected_hash for c in consents)

    # Update bio/languages/tags/dm_preference
    updated = client.patch(
        "/api/solo/profile",
        headers=_auth(token),
        json={
            "bio_short": "Architecture & pour-over coffee fan.",
            "languages": ["English", "Japanese"],
            "travel_style_tags": ["museums", "coffee", "walking"],
            "dm_preference": "mutual_opt_in",
        },
    )
    assert updated.status_code == 200
    assert updated.json()["bio_short"] == "Architecture & pour-over coffee fan."
    assert updated.json()["dm_preference"] == "mutual_opt_in"

    # Toggling is_enabled=False pauses profile and revokes solo_matching_opt_in consent
    revoked = client.patch(
        "/api/solo/profile",
        headers=_auth(token),
        json={"is_enabled": False},
    )
    assert revoked.status_code == 200
    assert revoked.json()["is_enabled"] is False
    assert revoked.json()["visibility_status"] == "paused"

    db.expire_all()
    opt_in_rows = (
        db.query(UserConsent)
        .filter(
            UserConsent.user_id == uid,
            UserConsent.consent_type == "solo_matching_opt_in",
        )
        .all()
    )
    assert len(opt_in_rows) == 1
    assert opt_in_rows[0].revoked_at is not None


def test_double_blind_overlap_threshold_privacy_and_blocks(client, temp_db_session):
    db, _ = temp_db_session
    _seed_destination(
        db, slug="kyoto-jp", name="Kyoto", is_solo_enabled=False, threshold=3
    )

    # Create viewer + 4 other travelers
    viewer_tok, viewer = _register_user(client, "viewer@example.com", "Viewer Alpha")
    t1_tok, t1 = _register_user(client, "trav1@example.com", "Secret Name One")
    t2_tok, t2 = _register_user(client, "trav2@example.com", "Secret Name Two")
    t3_tok, t3 = _register_user(client, "trav3@example.com", "Secret Name Three")
    t4_tok, t4 = _register_user(client, "trav4@example.com", "Paused Traveler")

    for tok in (viewer_tok, t1_tok, t2_tok, t3_tok, t4_tok):
        _onboard_solo(client, tok)

    # Extra hotel/GPS fields are strictly rejected
    bad_payload = client.post(
        "/api/solo/windows",
        headers=_auth(viewer_tok),
        json={
            "destination_slug": "kyoto-jp",
            "start_date": "2027-05-10",
            "end_date": "2027-05-15",
            "hotel_name": "Should Not Be Accepted",
        },
    )
    assert bad_payload.status_code == 422

    # Span > 60 days rejected
    long_span = client.post(
        "/api/solo/windows",
        headers=_auth(viewer_tok),
        json={
            "destination_slug": "kyoto-jp",
            "start_date": "2027-05-01",
            "end_date": "2027-08-01",
        },
    )
    assert long_span.status_code == 422

    # Viewer creates window
    w_viewer = client.post(
        "/api/solo/windows",
        headers=_auth(viewer_tok),
        json={
            "destination_slug": "kyoto-jp",
            "start_date": "2027-05-10",
            "end_date": "2027-05-15",
        },
    )
    assert w_viewer.status_code == 201, w_viewer.text
    assert w_viewer.json()["status"] == "waitlist"
    assert w_viewer.json()["overlap_state"] == "below_threshold"
    assert w_viewer.json()["anonymized_count"] is None

    # Duplicate exact window rejected
    dup = client.post(
        "/api/solo/windows",
        headers=_auth(viewer_tok),
        json={
            "destination_slug": "kyoto-jp",
            "start_date": "2027-05-10",
            "end_date": "2027-05-15",
        },
    )
    assert dup.status_code == 409

    # 1 overlapping traveler (below threshold 3) -> below_threshold & anonymized_count None
    assert (
        client.post(
            "/api/solo/windows",
            headers=_auth(t1_tok),
            json={
                "destination_slug": "kyoto-jp",
                "start_date": "2027-05-12",
                "end_date": "2027-05-18",
            },
        ).status_code
        == 201
    )

    # Non-overlapping traveler (June) must not be counted
    assert (
        client.post(
            "/api/solo/windows",
            headers=_auth(t2_tok),
            json={
                "destination_slug": "kyoto-jp",
                "start_date": "2027-06-01",
                "end_date": "2027-06-05",
            },
        ).status_code
        == 201
    )

    # Paused profile overlapping traveler must not be counted
    assert (
        client.post(
            "/api/solo/windows",
            headers=_auth(t4_tok),
            json={
                "destination_slug": "kyoto-jp",
                "start_date": "2027-05-11",
                "end_date": "2027-05-13",
            },
        ).status_code
        == 201
    )
    assert (
        client.patch(
            "/api/solo/profile",
            headers=_auth(t4_tok),
            json={"visibility_status": "paused"},
        ).status_code
        == 200
    )

    list_below = client.get("/api/solo/windows", headers=_auth(viewer_tok))
    assert list_below.status_code == 200
    raw_below = list_below.text
    win_below = list_below.json()[0]
    assert win_below["overlap_state"] == "below_threshold"
    assert win_below["anonymized_count"] is None
    assert "Early waitlist" in win_below["display_label"]
    # Zero PII of overlapping travelers leaked
    for pii in (t1["id"], "Secret Name One", "trav1@example.com", "2027-05-18"):
        assert pii not in raw_below

    # Add 2 more overlapping active travelers -> total 3 overlapping -> threshold_met
    assert (
        client.post(
            "/api/solo/windows",
            headers=_auth(t2_tok),
            json={
                "destination_slug": "kyoto-jp",
                "start_date": "2027-05-08",
                "end_date": "2027-05-10",
            },
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/api/solo/windows",
            headers=_auth(t3_tok),
            json={
                "destination_slug": "kyoto-jp",
                "start_date": "2027-05-15",
                "end_date": "2027-05-20",
            },
        ).status_code
        == 201
    )

    list_met = client.get("/api/solo/windows", headers=_auth(viewer_tok))
    assert list_met.status_code == 200
    win_met = list_met.json()[0]
    assert win_met["overlap_state"] == "threshold_met"
    assert win_met["anonymized_count"] == 3
    assert win_met["display_label"] == "3 solo travelers overlap your dates"
    for pii in (t1["id"], t2["id"], t3["id"], "Secret Name Two", "Secret Name Three"):
        assert pii not in list_met.text

    # Bidirectional block immediately reduces count from 3 -> 2 (back to below_threshold)
    blk = client.post(
        "/api/safety/blocks",
        headers=_auth(t3_tok),  # t3 blocks viewer -> bidirectional exclusion!
        json={"blocked_user_id": viewer["id"]},
    )
    assert blk.status_code == 201

    list_after_block = client.get("/api/solo/windows", headers=_auth(viewer_tok))
    assert list_after_block.status_code == 200
    win_after_block = list_after_block.json()[0]
    assert win_after_block["overlap_state"] == "below_threshold"
    assert win_after_block["anonymized_count"] is None

    # Delete window owned by viewer
    del_res = client.delete(
        f"/api/solo/windows/{win_after_block['id']}",
        headers=_auth(viewer_tok),
    )
    assert del_res.status_code == 204
    assert client.get("/api/solo/windows", headers=_auth(viewer_tok)).json() == []


def test_hangouts_feature_flag_join_leave_keyword_filter_and_block(client, temp_db_session):
    db, _ = temp_db_session
    _seed_destination(db, slug="kyoto-jp", name="Kyoto", is_solo_enabled=False)
    _seed_destination(db, slug="tokyo-jp", name="Tokyo", is_solo_enabled=True)

    host_tok, host = _register_user(client, "host@example.com", "Host Aki")
    guest_tok, guest = _register_user(client, "guest@example.com", "Guest Bea")
    third_tok, third = _register_user(client, "third@example.com", "Third Cam")
    for tok in (host_tok, guest_tok, third_tok):
        _onboard_solo(client, tok)

    starts = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    ends = (datetime.now(timezone.utc) + timedelta(days=1, hours=2)).isoformat()

    # Waitlist-mode city returns empty list cleanly and rejects POST with 403
    wl_list = client.get(
        "/api/solo/hangouts",
        params={"destination_slug": "kyoto-jp"},
        headers=_auth(host_tok),
    )
    assert wl_list.status_code == 200
    assert wl_list.json()["destination_solo_enabled"] is False
    assert wl_list.json()["hangouts"] == []

    wl_create = client.post(
        "/api/solo/hangouts",
        headers=_auth(host_tok),
        json={
            "destination_slug": "kyoto-jp",
            "title": "Blocked in waitlist",
            "category": "coffee",
            "public_venue_name": "Arabica",
            "meeting_area_label": "Higashiyama",
            "starts_at": starts,
            "ends_at": ends,
            "max_attendees": 4,
        },
    )
    assert wl_create.status_code == 403

    # Enabled city allows hangout creation (max_attendees=2 to test capacity)
    created = client.post(
        "/api/solo/hangouts",
        headers=_auth(host_tok),
        json={
            "destination_slug": "tokyo-jp",
            "title": "Specialty Espresso & Gallery Walk",
            "description": "Casual morning walk in Shibuya.",
            "category": "coffee",
            "public_venue_name": "Fuglen Tokyo",
            "meeting_area_label": "Tomigaya, Shibuya",
            "starts_at": starts,
            "ends_at": ends,
            "max_attendees": 2,
        },
    )
    assert created.status_code == 201, created.text
    h_data = created.json()
    h_id = h_data["id"]
    assert h_data["attendee_count"] == 1
    assert h_data["is_host"] is True
    assert h_data["is_joined"] is True

    # Guest adds muted keyword 'espresso' -> hangout filtered out of listing
    kw = client.post(
        "/api/safety/keywords",
        headers=_auth(guest_tok),
        json={"keyword": "  ESPRESSO  "},
    )
    assert kw.status_code == 201
    assert kw.json()["keyword"] == "espresso"

    filtered_list = client.get(
        "/api/solo/hangouts",
        params={"destination_slug": "tokyo-jp"},
        headers=_auth(guest_tok),
    )
    assert filtered_list.status_code == 200
    assert filtered_list.json()["destination_solo_enabled"] is True
    assert filtered_list.json()["hangouts"] == []

    # Remove keyword -> hangout visible again
    assert (
        client.delete(
            f"/api/safety/keywords/{kw.json()['id']}",
            headers=_auth(guest_tok),
        ).status_code
        == 204
    )
    visible_list = client.get(
        "/api/solo/hangouts",
        params={"destination_slug": "tokyo-jp"},
        headers=_auth(guest_tok),
    )
    assert len(visible_list.json()["hangouts"]) == 1

    # Guest joins (fills capacity 2/2)
    joined = client.post(
        f"/api/solo/hangouts/{h_id}/join",
        headers=_auth(guest_tok),
    )
    assert joined.status_code == 200
    assert joined.json()["attendee_count"] == 2
    assert joined.json()["is_joined"] is True

    # Third user cannot join when full (409)
    full_res = client.post(
        f"/api/solo/hangouts/{h_id}/join",
        headers=_auth(third_tok),
    )
    assert full_res.status_code == 409

    # Guest leaves -> capacity drops back to 1
    left = client.post(
        f"/api/solo/hangouts/{h_id}/leave",
        headers=_auth(guest_tok),
    )
    assert left.status_code == 200
    assert left.json()["attendee_count"] == 1
    assert left.json()["is_joined"] is False

    # Host blocks third user -> hangout hidden from third user & join blocked with 403
    assert (
        client.post(
            "/api/safety/blocks",
            headers=_auth(host_tok),
            json={"blocked_user_id": third["id"]},
        ).status_code
        == 201
    )
    hidden_for_third = client.get(
        "/api/solo/hangouts",
        params={"destination_slug": "tokyo-jp"},
        headers=_auth(third_tok),
    )
    assert hidden_for_third.status_code == 200
    assert hidden_for_third.json()["hangouts"] == []

    blocked_join = client.post(
        f"/api/solo/hangouts/{h_id}/join",
        headers=_auth(third_tok),
    )
    assert blocked_join.status_code == 403


def test_safety_reports_csae_sla_evidence_snapshot_and_block_locks_dm(
    client, temp_db_session
):
    db, _ = temp_db_session
    dest = _seed_destination(db, slug="paris-fr", name="Paris", is_solo_enabled=True)

    rep_tok, reporter = _register_user(
        client, "reporter@example.com", "Reporter", db=db, handle="reporter_one"
    )
    bad_tok, offender = _register_user(
        client, "offender@example.com", "Offender", db=db, handle="offender_handle"
    )
    _onboard_solo(client, rep_tok)
    _onboard_solo(client, bad_tok)

    # Create a hangout + shared DMThread between reporter and offender
    starts = datetime.now(timezone.utc) + timedelta(days=3)
    hangout = Hangout(
        destination_id=dest.id,
        creator_user_id=uuid.UUID(offender["id"]),
        title="Suspicious Listing",
        description="Original description to freeze",
        category="other",
        public_venue_name="Cafe Central",
        meeting_area_label="Marais",
        starts_at=starts,
        ends_at=starts + timedelta(hours=2),
        max_attendees=4,
    )
    db.add(hangout)
    db.flush()

    u_a, u_b = sorted([uuid.UUID(reporter["id"]), uuid.UUID(offender["id"])])
    dm_thread = DMThread(
        user_a_id=u_a,
        user_b_id=u_b,
        unlocked_via_hangout_id=hangout.id,
        user_a_opted_in=True,
        user_b_opted_in=True,
        status="active",
    )
    db.add(dm_thread)
    db.commit()

    # Submit CSAE report targeting the hangout
    csae_res = client.post(
        "/api/safety/reports",
        headers=_auth(rep_tok),
        json={
            "target_type": "hangout",
            "target_id": str(hangout.id),
            "reason": "csae_suspected",
            "reporter_notes": "Immediate child safety concern.",
        },
    )
    assert csae_res.status_code == 201, csae_res.text
    report_body = csae_res.json()
    assert report_body["severity"] == "critical_csae"

    created_dt = datetime.fromisoformat(report_body["created_at"].replace("Z", "+00:00"))
    sla_dt = datetime.fromisoformat(report_body["sla_due_at"].replace("Z", "+00:00"))
    assert sla_dt <= created_dt + timedelta(minutes=65)
    assert sla_dt >= created_dt + timedelta(minutes=55)

    # Verify frozen evidence_snapshot persists in DB even after hangout is deleted
    db_report = (
        db.query(SafetyReport)
        .filter(SafetyReport.id == uuid.UUID(report_body["id"]))
        .first()
    )
    assert db_report is not None
    assert db_report.evidence_snapshot["target_snapshot"]["title"] == "Suspicious Listing"
    assert db_report.reported_user_id == uuid.UUID(offender["id"])

    # Submit normal & high severity reports too
    high_res = client.post(
        "/api/safety/reports",
        headers=_auth(rep_tok),
        json={
            "target_type": "user",
            "target_id": offender["id"],
            "reason": "harassment",
        },
    )
    assert high_res.status_code == 201
    assert high_res.json()["severity"] == "high"

    normal_res = client.post(
        "/api/safety/reports",
        headers=_auth(rep_tok),
        json={
            "target_type": "user",
            "target_id": offender["id"],
            "reason": "spam_scam",
        },
    )
    assert normal_res.status_code == 201
    assert normal_res.json()["severity"] == "normal"

    # GET /api/safety/reports/mine returns reporter's reports without internal notes
    mine = client.get("/api/safety/reports/mine", headers=_auth(rep_tok))
    assert mine.status_code == 200
    assert len(mine.json()) == 3
    assert "evidence_snapshot" not in mine.json()[0]
    assert "internal_notes" not in mine.json()[0]

    # Self-block rejected
    self_blk = client.post(
        "/api/safety/blocks",
        headers=_auth(rep_tok),
        json={"blocked_user_id": reporter["id"]},
    )
    assert self_blk.status_code == 400

    # Block offender by handle -> locks shared DM thread immediately
    blk = client.post(
        "/api/safety/blocks",
        headers=_auth(rep_tok),
        json={"handle": "@OFFENDER_HANDLE"},
    )
    assert blk.status_code == 201, blk.text
    assert blk.json()["blocked_user_id"] == offender["id"]
    assert blk.json()["locked_dm_threads"] == 1

    db.expire_all()
    refreshed_dm = db.query(DMThread).filter(DMThread.id == dm_thread.id).first()
    assert refreshed_dm.status == "locked_by_block"

    # List & unblock
    blocks_list = client.get("/api/safety/blocks", headers=_auth(rep_tok))
    assert blocks_list.status_code == 200
    assert len(blocks_list.json()) == 1

    unblk = client.delete(
        f"/api/safety/blocks/{offender['id']}",
        headers=_auth(rep_tok),
    )
    assert unblk.status_code == 204
    assert client.get("/api/safety/blocks", headers=_auth(rep_tok)).json() == []

    # Keyword filter CRUD (duplicate rejected, lowercase trim, list, delete)
    k1 = client.post(
        "/api/safety/keywords",
        headers=_auth(rep_tok),
        json={"keyword": "  Crypto Scam  "},
    )
    assert k1.status_code == 201
    assert k1.json()["keyword"] == "crypto scam"

    k_dup = client.post(
        "/api/safety/keywords",
        headers=_auth(rep_tok),
        json={"keyword": "crypto scam"},
    )
    assert k_dup.status_code == 409

    k_list = client.get("/api/safety/keywords", headers=_auth(rep_tok))
    assert k_list.status_code == 200
    assert len(k_list.json()) == 1

    k_del = client.delete(
        f"/api/safety/keywords/{k1.json()['id']}",
        headers=_auth(rep_tok),
    )
    assert k_del.status_code == 204
    assert client.get("/api/safety/keywords", headers=_auth(rep_tok)).json() == []

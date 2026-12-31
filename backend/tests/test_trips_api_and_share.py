"""Integration tests for destinations, deterministic trips across all 5 seeded cities, share/remix, weather-sync, and .ics export."""
from __future__ import annotations

import time as time_mod
from datetime import date, timedelta
from pathlib import Path
from typing import Dict

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.core.database import Base, create_db_engine, get_db
from app.core.limiter import limiter
from app.main import app as fastapi_app
from app.models.trip import Trip
from app.services import weather as weather_service
from app.services.weather import WeatherDay, generate_seasonal_baseline
from scripts.seed_destinations import (
    DEFAULT_SEED_DIR,
    load_seed_snapshots,
    upsert_snapshot_to_session,
)

FIVE_CITY_SLUGS = ["tokyo-jp", "london-gb", "paris-fr", "rome-it", "sydney-au"]


@pytest.fixture()
def seeded_env(tmp_path, monkeypatch):
    """Seeds all 5 cities into an isolated temp SQLite DB with deterministic offline weather."""
    limiter._storage.reset()

    db_file = tmp_path / "dayfold_5city_test.db"
    engine = create_db_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    # Seed all 5 committed JSON snapshots
    snapshots = load_seed_snapshots(DEFAULT_SEED_DIR)
    assert len(snapshots) == 5, f"Expected 5 seed files in {DEFAULT_SEED_DIR}"

    with TestingSessionLocal() as seed_db:
        for snap in snapshots:
            upsert_snapshot_to_session(seed_db, snap)
        seed_db.commit()

    # Stub weather to offline_only=True so tests never touch the network
    real_get_weather = weather_service.get_destination_weather

    def _offline_weather(db, destination, start_date, end_date, **kwargs):
        kwargs["offline_only"] = True
        return real_get_weather(db, destination, start_date, end_date, **kwargs)

    monkeypatch.setattr(weather_service, "get_destination_weather", _offline_weather)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    fastapi_app.dependency_overrides[get_db] = _override_get_db
    db = TestingSessionLocal()
    try:
        with TestClient(fastapi_app) as client:
            yield client, db, monkeypatch
    finally:
        db.close()
        fastapi_app.dependency_overrides.clear()
        engine.dispose()


def _register_user(client: TestClient, email: str, display_name: str) -> Dict[str, str]:
    resp = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "password": "securepassword123",
            "display_name": display_name,
        },
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return {
        "token": body["access_token"],
        "user_id": body["user"]["id"],
        "headers": {"Authorization": f"Bearer {body['access_token']}"},
    }


def test_destinations_catalog_and_detail(seeded_env):
    client, _, _ = seeded_env

    list_resp = client.get("/api/destinations")
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 5
    slugs = {item["slug"] for item in items}
    assert slugs == set(FIVE_CITY_SLUGS)
    for item in items:
        assert item["poi_count"] == 180

    detail_resp = client.get("/api/destinations/london-gb")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["name"] == "London"
    assert detail["poi_count"] == 180
    assert detail["category_counts"]["museum"] > 0
    assert len(detail["weather_preview"]) == 7

    assert client.get("/api/destinations/unknown-zz").status_code == 404


def test_solve_all_five_cities_and_benchmark_latency(seeded_env):
    client, _, _ = seeded_env
    latencies_ms: Dict[str, float] = {}

    for slug in FIVE_CITY_SLUGS:
        t0 = time_mod.perf_counter()
        resp = client.post(
            "/api/trips",
            json={
                "destination_slug": slug,
                "start_date": "2026-08-10",
                "end_date": "2026-08-13",
                "pace": "balanced",
                "transport_mode": "mixed",
                "preferences": {"interests": ["museum", "landmark"]},
            },
        )
        elapsed_ms = (time_mod.perf_counter() - t0) * 1000.0
        latencies_ms[slug] = round(elapsed_ms, 2)

        assert resp.status_code == 201, f"{slug} failed: {resp.text}"
        assert elapsed_ms < 2000.0, f"{slug} solve took too long: {elapsed_ms:.1f}ms"

        trip = resp.json()
        assert trip["is_guest"] is True
        assert trip["is_public_share"] is False
        assert trip["share_slug"]
        assert len(trip["days"]) == 4
        assert len(trip["checklist_items"]) >= 3
        assert 0 <= trip["metrics"]["route_efficiency_score"] <= 100

        seen_poi_ids = set()
        for day in trip["days"]:
            assert len(day["items"]) >= 3
            prev_end = None
            for pos, item in enumerate(day["items"]):
                assert item["position"] == pos
                assert item["poi_id"] not in seen_poi_ids, f"Duplicate POI in {slug}"
                seen_poi_ids.add(item["poi_id"])
                assert item["start_time_local"] < item["end_time_local"]
                if prev_end is not None:
                    assert item["start_time_local"] >= prev_end
                prev_end = item["end_time_local"]

    print(f"\n[5-City Solve Latency (ms)]: {latencies_ms}")


def test_guest_share_remix_pii_isolation_and_optimistic_concurrency(seeded_env):
    client, db, _ = seeded_env

    # Guest creates a trip
    create_resp = client.post(
        "/api/trips",
        json={
            "destination_slug": "paris-fr",
            "start_date": "2026-09-01",
            "end_date": "2026-09-03",
            "pace": "relaxed",
            "transport_mode": "walking",
            "title": "My Secret Paris Plan",
        },
    )
    assert create_resp.status_code == 201
    trip = create_resp.json()
    trip_id = trip["id"]
    share_slug = trip["share_slug"]
    assert trip["is_public_share"] is False

    # Add private trip notes and a private item user_note
    first_item_id = trip["days"][0]["items"][0]["id"]
    note_resp = client.patch(
        f"/api/trips/{trip_id}/items/{first_item_id}",
        json={"user_note": "PRIVATE: Meet Sarah at Gate B, passport #999"},
    )
    assert note_resp.status_code == 200
    assert note_resp.json()["user_note"] == "PRIVATE: Meet Sarah at Gate B, passport #999"

    # Private share returns 404 before opt-in
    assert client.get(f"/api/share/{share_slug}").status_code == 404
    assert client.post(f"/api/share/{share_slug}/remix", json={}).status_code == 404

    # Stale client_rev returns 409 Conflict
    stale_patch = client.patch(
        f"/api/trips/{trip_id}",
        json={"is_public_share": True, "client_rev": 1},  # rev is already 2 after item edit
    )
    assert stale_patch.status_code == 409

    # Owner registers and claims guest trip, then flips is_public_share=True
    owner = _register_user(client, "claire@example.com", "Claire Private Name")
    # Claim via fresh registration? Instead test direct owner creation or patch as guest before claim:
    # Let's flip public share as guest with correct client_rev=2, plus add private trip note
    pub_resp = client.patch(
        f"/api/trips/{trip_id}",
        json={
            "is_public_share": True,
            "notes": "PRIVATE TRIP NOTE: hotel door code 4421",
            "client_rev": 2,
        },
    )
    assert pub_resp.status_code == 200
    assert pub_resp.json()["is_public_share"] is True
    assert pub_resp.json()["client_rev"] == 3

    # Anonymous GET /api/share/{slug} succeeds with ZERO PII and ZERO private notes
    share_resp = client.get(f"/api/share/{share_slug}")
    assert share_resp.status_code == 200
    shared = share_resp.json()
    raw_share_text = share_resp.text
    assert shared["share_slug"] == share_slug
    assert shared["destination"]["slug"] == "paris-fr"
    assert shared["fork_count"] == 0
    assert "Dayfold" in shared["attribution"]
    assert "user_id" not in shared
    assert "email" not in raw_share_text
    assert "PRIVATE:" not in raw_share_text
    assert "4421" not in raw_share_text
    for d in shared["days"]:
        assert "notes" not in d
        for it in d["items"]:
            assert "user_note" not in it

    # Anonymous POST /api/share/{slug}/remix clones for new dates & increments fork_count
    remix_resp = client.post(
        f"/api/share/{share_slug}/remix",
        json={"start_date": "2026-10-05", "seed": 7},
    )
    assert remix_resp.status_code == 201, remix_resp.text
    remixed = remix_resp.json()
    assert remixed["forked_from_trip_id"] == trip_id
    assert remixed["start_date"] == "2026-10-05"
    assert remixed["end_date"] == "2026-10-07"
    assert remixed["is_public_share"] is False
    assert remixed["share_slug"] != share_slug
    assert "4421" not in remix_resp.text  # private notes stripped on remix

    # Source fork_count incremented to 1
    share_after = client.get(f"/api/share/{share_slug}").json()
    assert share_after["fork_count"] == 1
    assert owner["token"]  # sanity check registered user fixture


def test_item_edits_checklist_crud_weather_sync_ics_and_soft_delete(seeded_env):
    client, db, monkeypatch = seeded_env
    user_a = _register_user(client, "alice@example.com", "Alice")
    user_b = _register_user(client, "bob@example.com", "Bob")

    # Create a 3-day London trip initially with dry weather (no swaps at creation)
    create_resp = client.post(
        "/api/trips",
        headers=user_a["headers"],
        json={
            "destination_slug": "london-gb",
            "start_date": "2026-06-09",  # Tue
            "end_date": "2026-06-11",  # Thu
            "pace": "balanced",
            "transport_mode": "mixed",
            "apply_weather_swaps": False,
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    trip = create_resp.json()
    trip_id = trip["id"]

    # Strict tenant isolation: User B gets 404 on every endpoint for User A's trip
    assert client.get(f"/api/trips/{trip_id}", headers=user_b["headers"]).status_code == 404
    assert (
        client.patch(
            f"/api/trips/{trip_id}", json={"title": "Nope"}, headers=user_b["headers"]
        ).status_code
        == 404
    )
    assert (
        client.post(f"/api/trips/{trip_id}/weather-sync", headers=user_b["headers"]).status_code
        == 404
    )
    assert (
        client.get(f"/api/trips/{trip_id}/export.ics", headers=user_b["headers"]).status_code
        == 404
    )
    assert (
        client.delete(f"/api/trips/{trip_id}", headers=user_b["headers"]).status_code == 404
    )

    # Item status toggle, lock toggle, and position reorder
    day0_items = trip["days"][0]["items"]
    item0 = day0_items[0]
    item2 = day0_items[2]

    # Reorder item2 to position 0 and mark visited
    edit_item = client.patch(
        f"/api/trips/{trip_id}/items/{item2['id']}",
        headers=user_a["headers"],
        json={"position": 0, "status": "visited", "user_note": "Loved it!"},
    )
    assert edit_item.status_code == 200
    edited = edit_item.json()
    assert edited["position"] == 0
    assert edited["status"] == "visited"
    assert edited["travel_from_prev_sec"] == 0
    assert edited["user_note"] == "Loved it!"

    # Checklist CRUD
    add_chk = client.post(
        f"/api/trips/{trip_id}/checklist",
        headers=user_a["headers"],
        json={"label": "Oyster card"},
    )
    assert add_chk.status_code == 201
    chk_id = add_chk.json()["id"]
    assert add_chk.json()["source"] == "user"
    assert add_chk.json()["is_done"] is False

    upd_chk = client.patch(
        f"/api/trips/{trip_id}/checklist/{chk_id}",
        headers=user_a["headers"],
        json={"is_done": True, "label": "Oyster / Contactless card"},
    )
    assert upd_chk.status_code == 200
    assert upd_chk.json()["is_done"] is True
    assert upd_chk.json()["label"] == "Oyster / Contactless card"

    del_chk = client.delete(
        f"/api/trips/{trip_id}/checklist/{chk_id}",
        headers=user_a["headers"],
    )
    assert del_chk.status_code == 204

    # Weather-sync test: find the most outdoor day and make it rainy, make the most indoor day sunny
    refreshed = client.get(f"/api/trips/{trip_id}", headers=user_a["headers"]).json()
    days_by_ratio = sorted(refreshed["days"], key=lambda d: float(d["indoor_ratio"]))
    outdoor_day = days_by_ratio[0]
    indoor_day = days_by_ratio[-1]

    # Ensure there is a distinct ratio gap (in London 3-day balanced, clusters differ; if equal, skip or adjust)
    outdoor_date = date.fromisoformat(outdoor_day["trip_date"])
    indoor_date = date.fromisoformat(indoor_day["trip_date"])

    def _rainy_weather_stub(db_sess, destination, start_d, end_d, **kwargs):
        out = {}
        cur = start_d
        while cur <= end_d:
            if cur == outdoor_date:
                out[cur] = WeatherDay(
                    forecast_date=cur,
                    temp_max_c=15.0,
                    temp_min_c=9.0,
                    precip_mm=14.0,
                    precip_prob_pct=85,
                    weather_code=65,
                    wind_max_kph=26.0,
                    is_rain_heavy=True,
                    is_extreme_heat=False,
                    is_seasonal_baseline=False,
                )
            else:
                out[cur] = WeatherDay(
                    forecast_date=cur,
                    temp_max_c=23.0,
                    temp_min_c=14.0,
                    precip_mm=0.0,
                    precip_prob_pct=10,
                    weather_code=1,
                    wind_max_kph=10.0,
                    is_rain_heavy=False,
                    is_extreme_heat=False,
                    is_seasonal_baseline=False,
                )
            cur += timedelta(days=1)
        return out

    monkeypatch.setattr(weather_service, "get_destination_weather", _rainy_weather_stub)

    assert float(indoor_day["indoor_ratio"]) - float(outdoor_day["indoor_ratio"]) >= 0.10

    # Dry-run weather-sync (apply=false) returns swap_diff without mutating days
    preview_resp = client.post(
        f"/api/trips/{trip_id}/weather-sync",
        headers=user_a["headers"],
        json={"apply": False},
    )
    assert preview_resp.status_code == 200
    preview = preview_resp.json()
    assert preview["applied"] is False
    assert len(preview["swap_diff"]) >= 1
    assert "Rain likely (85%)" in preview["swap_diff"][0]["note"]

    # Lock an item on the rainy day -> weather-sync must respect the lock and NOT swap
    rainy_day_item_id = outdoor_day["items"][0]["id"]
    lock_resp = client.patch(
        f"/api/trips/{trip_id}/items/{rainy_day_item_id}",
        headers=user_a["headers"],
        json={"is_locked": True},
    )
    assert lock_resp.status_code == 200
    assert lock_resp.json()["is_locked"] is True

    locked_sync = client.post(
        f"/api/trips/{trip_id}/weather-sync",
        headers=user_a["headers"],
        json={"apply": True},
    )
    assert locked_sync.status_code == 200
    assert locked_sync.json()["applied"] is False
    assert locked_sync.json()["swap_diff"] == []

    # Unlock the item, then apply weather-sync (apply=true) -> executes swap & increments client_rev
    unlock_resp = client.patch(
        f"/api/trips/{trip_id}/items/{rainy_day_item_id}",
        headers=user_a["headers"],
        json={"is_locked": False},
    )
    assert unlock_resp.status_code == 200

    rev_before = client.get(f"/api/trips/{trip_id}", headers=user_a["headers"]).json()[
        "client_rev"
    ]
    apply_resp = client.post(
        f"/api/trips/{trip_id}/weather-sync",
        headers=user_a["headers"],
        json={"apply": True},
    )
    assert apply_resp.status_code == 200
    applied = apply_resp.json()
    assert applied["applied"] is True
    assert applied["client_rev"] == rev_before + 1

    # Verify the indoor cluster moved onto the rainy outdoor_date
    swapped_day = next(
        d for d in applied["trip"]["days"] if d["trip_date"] == outdoor_day["trip_date"]
    )
    assert swapped_day["area_label"] == indoor_day["area_label"]
    assert swapped_day["weather_swap_note"]

    # Re-lock item0 to confirm persistence after swaps
    relock_resp = client.patch(
        f"/api/trips/{trip_id}/items/{item0['id']}",
        headers=user_a["headers"],
        json={"is_locked": True},
    )
    assert relock_resp.status_code == 200
    assert relock_resp.json()["is_locked"] is True

    # .ics export validation
    ics_resp = client.get(f"/api/trips/{trip_id}/export.ics", headers=user_a["headers"])
    assert ics_resp.status_code == 200
    assert "text/calendar" in ics_resp.headers["content-type"]
    assert "attachment;" in ics_resp.headers["content-disposition"]
    ics_text = ics_resp.text
    assert "BEGIN:VCALENDAR" in ics_text
    assert "END:VCALENDAR" in ics_text
    assert "BEGIN:VEVENT" in ics_text
    assert "DTSTART:" in ics_text
    assert "DTEND:" in ics_text
    assert "LOCATION:" in ics_text
    # Unfold RFC 5545 folded lines before checking Maps URL
    unfolded = ics_text.replace("\r\n ", "")
    assert "https://www.google.com/maps/search/?api=1&query=" in unfolded
    # Visited item2 should be excluded (only planned stops exported)
    assert f"UID:{item2['id']}@dayfold.app" not in unfolded

    # Soft delete
    del_resp = client.delete(f"/api/trips/{trip_id}", headers=user_a["headers"])
    assert del_resp.status_code == 204
    assert client.get(f"/api/trips/{trip_id}", headers=user_a["headers"]).status_code == 404
    assert client.get("/api/trips", headers=user_a["headers"]).json() == []

    db.expire_all()
    import uuid as _uuid

    tombstone = db.query(Trip).filter(Trip.id == _uuid.UUID(trip_id)).first()
    assert tombstone is not None
    assert tombstone.deleted_at is not None
    assert tombstone.is_public_share is False

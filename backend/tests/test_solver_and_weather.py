"""Unit tests for deterministic solver, opening_hours parser, routing, and weather service."""
from __future__ import annotations

import json
import uuid
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List

import pytest
from sqlalchemy.orm import sessionmaker

from app.core.database import Base, create_db_engine
import app.models  # noqa: F401
from app.models.spatial import Destination, POI, TravelTimeMatrix, WeatherSnapshot
from app.services.opening_hours import is_poi_open_on, parse_opening_hours
from app.services.routing import estimate_travel, get_or_cache_matrix_leg, haversine_km
from app.services.solver import (
    SolvedDay,
    SolvedStop,
    compute_weather_swap_plan,
    solve_itinerary,
)
from app.services.weather import (
    WeatherDay,
    generate_seasonal_baseline,
    get_destination_weather,
)

SEED_DIR = Path(__file__).resolve().parents[1] / "data" / "seed"


def _make_memory_db():
    engine = create_db_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, Session()


def _load_london_dest_and_pois() -> tuple[Destination, List[POI]]:
    raw = json.loads((SEED_DIR / "london-gb.json").read_text(encoding="utf-8"))
    d_meta = raw["destination"]
    dest = Destination(
        id=uuid.uuid4(),
        slug=d_meta["slug"],
        name=d_meta["name"],
        country_code=d_meta["country_code"],
        admin_region=d_meta.get("admin_region"),
        center_lat=d_meta["center_lat"],
        center_lon=d_meta["center_lon"],
        timezone=d_meta["timezone"],
        default_radius_m=d_meta.get("default_radius_m", 12000),
        is_active=True,
    )
    pois: List[POI] = []
    for p in raw["pois"]:
        pois.append(
            POI(
                id=uuid.uuid5(uuid.NAMESPACE_URL, f"{p['source']}:{p['source_id']}"),
                destination_id=dest.id,
                source=p["source"],
                source_id=p["source_id"],
                name=p["name"],
                category=p["category"],
                indoor_outdoor=p["indoor_outdoor"],
                lat=p["lat"],
                lon=p["lon"],
                avg_duration_min=p["avg_duration_min"],
                opening_hours_raw=p.get("opening_hours_raw"),
                popularity_score=Decimal(str(p["popularity_score"])),
                raw_tags=p.get("raw_tags") or {},
                is_active=p.get("is_active", True),
            )
        )
    return dest, pois


def test_opening_hours_parser_common_and_fallback():
    # 24/7
    assert is_poi_open_on("24/7", 0, 10 * 60, 11 * 60) == (True, "high")
    assert is_poi_open_on("24/7", 6, 22 * 60, 23 * 60) == (True, "high")

    # Mo-Fr 09:00-18:00
    assert is_poi_open_on("Mo-Fr 09:00-18:00", 0, 9 * 60 + 30, 11 * 60) == (True, "high")
    assert is_poi_open_on("Mo-Fr 09:00-18:00", 5, 10 * 60, 12 * 60) == (False, "high")
    assert is_poi_open_on("Mo-Fr 09:00-18:00", 2, 17 * 60 + 30, 19 * 60) == (False, "high")

    # Tu-Su 10:00-17:30 (closed Monday)
    assert is_poi_open_on("Tu-Su 10:00-17:30", 0, 11 * 60, 12 * 60) == (False, "high")
    assert is_poi_open_on("Tu-Su 10:00-17:30", 1, 10 * 60, 12 * 60) == (True, "high")

    # Explicit "Mo off" override after daily clause
    rule = "Mo-Su 09:30-18:00; Mo off"
    assert is_poi_open_on(rule, 0, 10 * 60, 11 * 60) == (False, "high")
    assert is_poi_open_on(rule, 3, 10 * 60, 11 * 60) == (True, "high")

    # Wrap-around weekday range + late Friday clause
    wrap_rule = "Sa-Th 10:00-17:00; Fr 10:00-20:30"
    assert is_poi_open_on(wrap_rule, 6, 11 * 60, 12 * 60) == (True, "high")
    assert is_poi_open_on(wrap_rule, 4, 18 * 60, 20 * 60) == (True, "high")
    assert is_poi_open_on(wrap_rule, 2, 18 * 60, 20 * 60) == (False, "high")

    # Exotic / invalid strings must never crash and must fall back to (True, "unknown")
    for exotic in [
        None,
        "",
        "sunset-sunrise",
        "by appointment only",
        "Mo[1] 10:00-12:00 ???",
        "totally invalid gibberish string",
    ]:
        is_open, conf = is_poi_open_on(exotic, 2, 10 * 60, 11 * 60)
        assert is_open is True
        assert conf == "unknown"

    sched, conf = parse_opening_hours("invalid!!!")
    assert sched is None and conf == "unknown"


def test_routing_estimates_and_matrix_cache():
    # ~1.0 km straight-line walk in London
    dur_w, dist_w, mode_w, prov_w = estimate_travel(
        51.5074, -0.1278, 51.5164, -0.1278, mode="mixed"
    )
    assert mode_w == "walking"
    assert prov_w == "haversine_est"
    assert 1200 <= dist_w <= 1400  # ~1.0 km * 1.3 detour
    assert 800 <= dur_w <= 1100  # ~1.3 km at 4.8 km/h ~= 975s

    # ~4.0 km straight-line -> mixed auto-switches to transit
    dur_t, dist_t, mode_t, prov_t = estimate_travel(
        51.5074, -0.1278, 51.5434, -0.1278, mode="mixed"
    )
    assert mode_t == "transit"
    assert prov_t == "haversine_est"
    assert dist_t > 4500
    assert dur_t >= 360 + 900  # 6 min overhead + transit travel time

    # Driving mode
    dur_d, dist_d, mode_d, _ = estimate_travel(
        51.5074, -0.1278, 51.5434, -0.1278, mode="driving"
    )
    assert mode_d == "driving"
    assert dur_d >= 300

    # Memory + DB matrix cache
    engine, db = _make_memory_db()
    try:
        dest = Destination(
            slug="london-gb",
            name="London",
            country_code="GB",
            center_lat=51.5074,
            center_lon=-0.1278,
            timezone="Europe/London",
        )
        db.add(dest)
        db.flush()
        p1 = POI(
            destination_id=dest.id,
            source="curated",
            source_id="p1",
            name="Stop A",
            category="museum",
            indoor_outdoor="indoor",
            lat=51.5074,
            lon=-0.1278,
        )
        p2 = POI(
            destination_id=dest.id,
            source="curated",
            source_id="p2",
            name="Stop B",
            category="park",
            indoor_outdoor="outdoor",
            lat=51.5150,
            lon=-0.1400,
        )
        db.add_all([p1, p2])
        db.commit()

        mem: dict = {}
        leg1 = get_or_cache_matrix_leg(
            db, p1, p2, "mixed", memory_cache=mem, persist_to_db=True
        )
        db.commit()
        assert db.query(TravelTimeMatrix).count() == 1
        assert (p1.id, p2.id, "mixed") in mem

        # Second lookup hits memory cache and matches DB leg
        leg2 = get_or_cache_matrix_leg(
            db, p1, p2, "mixed", memory_cache=mem, persist_to_db=True
        )
        assert leg1 == leg2
    finally:
        db.close()
        engine.dispose()


def test_solver_determinism_and_efficiency():
    dest, pois = _load_london_dest_and_pois()
    start_d = date(2026, 7, 10)
    end_d = date(2026, 7, 12)
    weather_map = {
        start_d + timedelta(days=i): generate_seasonal_baseline(
            dest.center_lat, dest.center_lon, start_d + timedelta(days=i)
        )
        for i in range(3)
    }

    run1 = solve_itinerary(
        destination=dest,
        pois=pois,
        start_date=start_d,
        end_date=end_d,
        pace="balanced",
        transport_mode="mixed",
        preferences={"interests": ["museum", "park"]},
        weather_by_date=weather_map,
        seed=None,
    )
    run2 = solve_itinerary(
        destination=dest,
        pois=pois,
        start_date=start_d,
        end_date=end_d,
        pace="balanced",
        transport_mode="mixed",
        preferences={"interests": ["museum", "park"]},
        weather_by_date=weather_map,
        seed=None,
    )

    def _fingerprint(solved) -> str:
        return json.dumps(
            [
                {
                    "day_index": d.day_index,
                    "area_label": d.area_label,
                    "indoor_ratio": d.indoor_ratio,
                    "stops": [
                        (
                            s.poi_name_snapshot,
                            s.start_time_local.isoformat(),
                            s.end_time_local.isoformat(),
                            s.travel_from_prev_sec,
                            s.travel_mode_from_prev,
                        )
                        for s in d.items
                    ],
                }
                for d in solved.days
            ],
            sort_keys=True,
        )

    # Identical inputs -> byte-identical output
    assert _fingerprint(run1) == _fingerprint(run2)
    assert len(run1.days) == 3
    assert 0 <= run1.metrics["route_efficiency_score"] <= 100
    assert run1.metrics["route_efficiency_score"] >= 55
    assert run1.metrics["total_distance_km"] > 0

    # Zero duplicate POIs across all days
    all_ids = [s.poi_id for d in run1.days for s in d.items]
    assert len(all_ids) == len(set(all_ids))

    # Different explicit seed produces a valid deterministic remix
    remix = solve_itinerary(
        destination=dest,
        pois=pois,
        start_date=start_d,
        end_date=end_d,
        pace="balanced",
        transport_mode="mixed",
        preferences={"interests": ["museum", "park"]},
        weather_by_date=weather_map,
        seed=42,
    )
    remix_again = solve_itinerary(
        destination=dest,
        pois=pois,
        start_date=start_d,
        end_date=end_d,
        pace="balanced",
        transport_mode="mixed",
        preferences={"interests": ["museum", "park"]},
        weather_by_date=weather_map,
        seed=42,
    )
    assert _fingerprint(remix) == _fingerprint(remix_again)
    assert _fingerprint(remix) != _fingerprint(run1)


def test_weather_swap_diff_and_lock_protection():
    # Tue = outdoor-heavy + heavy rain; Wed = indoor-heavy (museums) + sunny
    tue = date(2026, 6, 9)  # Tuesday
    wed = date(2026, 6, 10)  # Wednesday

    outdoor_day = SolvedDay(
        day_index=0,
        trip_date=tue,
        cluster_lat=51.507,
        cluster_lon=-0.165,
        area_label="Hyde Park",
        indoor_ratio=0.0,
        weather_summary_json={},
        items=[
            SolvedStop(
                poi_id=uuid.uuid4(),
                poi_name_snapshot="Hyde Park",
                category_snapshot="park",
                indoor_outdoor_snap="outdoor",
                lat_snapshot=51.507,
                lon_snapshot=-0.165,
                position=0,
                start_time_local=time(9, 30),
                end_time_local=time(11, 0),
                travel_from_prev_sec=0,
                travel_mode_from_prev="walking",
                is_locked=False,
            ),
            SolvedStop(
                poi_id=uuid.uuid4(),
                poi_name_snapshot="Kensington Gardens",
                category_snapshot="park",
                indoor_outdoor_snap="outdoor",
                lat_snapshot=51.506,
                lon_snapshot=-0.179,
                position=1,
                start_time_local=time(11, 15),
                end_time_local=time(12, 30),
                travel_from_prev_sec=600,
                travel_mode_from_prev="walking",
                is_locked=False,
            ),
        ],
    )
    indoor_day = SolvedDay(
        day_index=1,
        trip_date=wed,
        cluster_lat=51.496,
        cluster_lon=-0.176,
        area_label="South Kensington",
        indoor_ratio=1.0,
        weather_summary_json={},
        items=[
            SolvedStop(
                poi_id=uuid.uuid4(),
                poi_name_snapshot="Natural History Museum",
                category_snapshot="museum",
                indoor_outdoor_snap="indoor",
                lat_snapshot=51.4967,
                lon_snapshot=-0.1764,
                position=0,
                start_time_local=time(9, 30),
                end_time_local=time(11, 30),
                travel_from_prev_sec=0,
                travel_mode_from_prev="walking",
                is_locked=False,
            ),
            SolvedStop(
                poi_id=uuid.uuid4(),
                poi_name_snapshot="Victoria and Albert Museum",
                category_snapshot="museum",
                indoor_outdoor_snap="indoor",
                lat_snapshot=51.4966,
                lon_snapshot=-0.1722,
                position=1,
                start_time_local=time(11, 40),
                end_time_local=time(13, 40),
                travel_from_prev_sec=300,
                travel_mode_from_prev="walking",
                is_locked=False,
            ),
        ],
    )

    weather_map = {
        tue: WeatherDay(
            forecast_date=tue,
            temp_max_c=16.0,
            temp_min_c=10.0,
            precip_mm=11.2,
            precip_prob_pct=75,
            weather_code=63,
            wind_max_kph=24.0,
            is_rain_heavy=True,
            is_extreme_heat=False,
            is_seasonal_baseline=False,
        ),
        wed: WeatherDay(
            forecast_date=wed,
            temp_max_c=22.0,
            temp_min_c=13.0,
            precip_mm=0.0,
            precip_prob_pct=10,
            weather_code=1,
            wind_max_kph=11.0,
            is_rain_heavy=False,
            is_extreme_heat=False,
            is_seasonal_baseline=False,
        ),
    }

    swapped, diff = compute_weather_swap_plan([outdoor_day, indoor_day], weather_map)
    assert len(diff) == 1
    entry = diff[0]
    assert entry["from_day_index"] == 1
    assert entry["to_day_index"] == 0
    assert entry["reason"] == "rain_heavy"
    assert entry["before_indoor_ratios"] == {"0": 0.0, "1": 1.0}
    assert entry["after_indoor_ratios"] == {"0": 1.0, "1": 0.0}
    assert "Rain likely (75%) on Tue" in entry["note"]
    assert "moved museum cluster from Wed to Tue" in entry["note"]

    # Indoor cluster moved to rainy Tuesday; outdoor cluster moved to sunny Wednesday
    assert swapped[0].trip_date == tue
    assert swapped[0].area_label == "South Kensington"
    assert swapped[0].indoor_ratio == 1.0
    assert swapped[0].swapped_from_day_index == 1
    assert swapped[1].trip_date == wed
    assert swapped[1].area_label == "Hyde Park"
    assert swapped[1].indoor_ratio == 0.0

    # Now lock one item on the outdoor day -> swap must NOT happen
    outdoor_day.items[0].is_locked = True
    locked_swapped, locked_diff = compute_weather_swap_plan(
        [outdoor_day, indoor_day], weather_map
    )
    assert locked_diff == []
    assert locked_swapped[0].area_label == "Hyde Park"
    assert locked_swapped[1].area_label == "South Kensington"


def test_weather_service_cache_seasonal_baseline_and_offline_fallback():
    engine, db = _make_memory_db()
    try:
        london = Destination(
            slug="london-gb",
            name="London",
            country_code="GB",
            center_lat=51.5074,
            center_lon=-0.1278,
            timezone="Europe/London",
        )
        sydney = Destination(
            slug="sydney-au",
            name="Sydney",
            country_code="AU",
            center_lat=-33.8688,
            center_lon=151.2093,
            timezone="Australia/Sydney",
        )
        db.add_all([london, sydney])
        db.commit()

        ref_today = date(2026, 6, 1)
        ref_now = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)

        # 1. Live forecast via injected fetcher + 6h DB cache hit
        call_count = {"n": 0}

        def fake_fetcher(url: str, params: Dict[str, Any], timeout: int) -> Dict[str, Any]:
            call_count["n"] += 1
            assert "open-meteo.com" in url
            assert params["forecast_days"] == 16
            assert params["timezone"] == "Europe/London"
            assert timeout == 8
            return {
                "daily": {
                    "time": ["2026-06-01", "2026-06-02", "2026-06-03"],
                    "temperature_2m_max": [18.0, 35.2, 21.0],
                    "temperature_2m_min": [11.0, 22.0, 13.0],
                    "precipitation_sum": [8.4, 0.0, 0.5],
                    "precipitation_probability_max": [80, 10, 20],
                    "weather_code": [63, 0, 2],
                    "wind_speed_10m_max": [22.0, 14.0, 12.0],
                }
            }

        w1 = get_destination_weather(
            db,
            london,
            date(2026, 6, 1),
            date(2026, 6, 3),
            fetcher=fake_fetcher,
            today=ref_today,
            now=ref_now,
        )
        db.commit()
        assert call_count["n"] == 1
        assert w1[date(2026, 6, 1)].is_rain_heavy is True
        assert w1[date(2026, 6, 1)].is_extreme_heat is False
        assert w1[date(2026, 6, 1)].is_seasonal_baseline is False
        assert w1[date(2026, 6, 2)].is_extreme_heat is True
        assert w1[date(2026, 6, 2)].is_rain_heavy is False

        # Second call 2 hours later hits DB cache (no HTTP call)
        w2 = get_destination_weather(
            db,
            london,
            date(2026, 6, 1),
            date(2026, 6, 3),
            fetcher=fake_fetcher,
            today=ref_today,
            now=ref_now + timedelta(hours=2),
        )
        assert call_count["n"] == 1
        assert w2[date(2026, 6, 1)].precip_prob_pct == 80

        # 2. Dates beyond 16-day horizon -> seasonal baseline (weather_code=None)
        far_start = ref_today + timedelta(days=45)
        far_end = far_start + timedelta(days=2)
        w_far = get_destination_weather(
            db,
            london,
            far_start,
            far_end,
            fetcher=fake_fetcher,
            today=ref_today,
            now=ref_now,
        )
        db.commit()
        assert call_count["n"] == 1  # did not call live API for >16 days out
        for d, wd in w_far.items():
            assert wd.is_seasonal_baseline is True
            assert wd.weather_code is None

        # Hemisphere check: July is warmer in London (North) than January; opposite in Sydney (South)
        lon_jul = generate_seasonal_baseline(51.5074, -0.1278, date(2026, 7, 15))
        lon_jan = generate_seasonal_baseline(51.5074, -0.1278, date(2026, 1, 15))
        syd_jul = generate_seasonal_baseline(-33.8688, 151.2093, date(2026, 7, 15))
        syd_jan = generate_seasonal_baseline(-33.8688, 151.2093, date(2026, 1, 15))
        assert lon_jul.temp_max_c > lon_jan.temp_max_c
        assert syd_jan.temp_max_c > syd_jul.temp_max_c

        # 3. Failing HTTP fetcher falls back gracefully to seasonal baseline without crashing
        def failing_fetcher(url, params, timeout):
            raise RuntimeError("Open-Meteo unreachable")

        w_fallback = get_destination_weather(
            db,
            sydney,
            date(2026, 6, 1),
            date(2026, 6, 2),
            fetcher=failing_fetcher,
            today=ref_today,
            now=ref_now,
        )
        db.commit()
        assert len(w_fallback) == 2
        assert all(wd.is_seasonal_baseline for wd in w_fallback.values())
        assert db.query(WeatherSnapshot).filter(WeatherSnapshot.destination_id == sydney.id).count() == 2
    finally:
        db.close()
        engine.dispose()

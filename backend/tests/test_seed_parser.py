from pathlib import Path

from sqlalchemy.orm import sessionmaker

from app.core.database import Base, create_db_engine
import app.models  # noqa: F401
from app.models.spatial import Destination, POI
from scripts.seed_destinations import (
    DEFAULT_SEED_DIR,
    SEED_CITIES,
    classify_category,
    classify_indoor_outdoor,
    compute_popularity_score,
    deduplicate_and_cap_pois,
    default_duration_min,
    load_seed_snapshots,
    parse_overpass_element,
    upsert_snapshot_to_session,
)


def test_category_mapping():
    assert classify_category({"tourism": "museum"}) == "museum"
    assert classify_category({"tourism": "gallery"}) == "gallery"
    assert classify_category({"amenity": "arts_centre"}) == "gallery"
    assert classify_category({"tourism": "viewpoint"}) == "viewpoint"
    assert classify_category({"amenity": "marketplace"}) == "market"
    assert classify_category({"amenity": "food_court"}) == "food_district"
    assert classify_category({"leisure": "park"}) == "park"
    assert classify_category({"tourism": "aquarium"}) == "activity"
    assert classify_category({"historic": "castle"}) == "landmark"
    assert classify_category({"tourism": "attraction"}) == "landmark"
    assert classify_category({"highway": "residential"}) is None


def test_indoor_outdoor_classification():
    assert classify_indoor_outdoor({"indoor": "yes", "leisure": "park"}, "park") == "indoor"
    assert classify_indoor_outdoor({"indoor": "no", "tourism": "museum"}, "museum") == "outdoor"
    assert classify_indoor_outdoor({"tourism": "museum"}, "museum") == "indoor"
    assert classify_indoor_outdoor({"leisure": "garden"}, "park") == "outdoor"
    assert classify_indoor_outdoor({"tourism": "viewpoint"}, "viewpoint") == "outdoor"
    assert classify_indoor_outdoor({"amenity": "marketplace"}, "market") == "mixed"
    assert (
        classify_indoor_outdoor({"amenity": "marketplace", "covered": "yes"}, "market")
        == "indoor"
    )
    assert classify_indoor_outdoor({"historic": "ruins"}, "landmark") == "outdoor"
    assert classify_indoor_outdoor({"historic": "palace"}, "landmark") == "mixed"


def test_duration_defaults():
    assert default_duration_min("viewpoint", {}) == 30
    assert default_duration_min("museum", {"wikidata": "Q1", "wikipedia": "en:X"}) == 120
    assert default_duration_min("museum", {}) == 90
    assert default_duration_min("park", {"wikidata": "Q2"}) == 90
    assert default_duration_min("market", {}) == 60
    assert default_duration_min("activity", {"tourism": "zoo"}) == 150


def test_popularity_scoring_grounded_and_deterministic():
    bare_score = compute_popularity_score({"name": "Small Statue"})
    rich_score = compute_popularity_score(
        {
            "name": "British Museum",
            "name:en": "British Museum",
            "tourism": "museum",
            "wikidata": "Q6373",
            "wikipedia": "en:British Museum",
            "heritage": "1",
            "opening_hours": "Mo-Su 10:00-17:00",
            "website": "https://www.britishmuseum.org/",
            "addr:street": "Great Russell Street",
            "wheelchair": "yes",
        }
    )
    assert 0.0 <= bare_score < rich_score <= 100.0
    assert rich_score == compute_popularity_score(
        {
            "name": "British Museum",
            "name:en": "British Museum",
            "tourism": "museum",
            "wikidata": "Q6373",
            "wikipedia": "en:British Museum",
            "heritage": "1",
            "opening_hours": "Mo-Su 10:00-17:00",
            "website": "https://www.britishmuseum.org/",
            "addr:street": "Great Russell Street",
            "wheelchair": "yes",
        }
    )


def test_parse_and_deduplicate_pois():
    elements = [
        # Way and node for same museum (same wikidata_id); way has richer tags
        {
            "type": "node",
            "id": 100,
            "lat": 48.8606,
            "lon": 2.3376,
            "tags": {
                "name": "Louvre Museum",
                "tourism": "museum",
                "wikidata": "Q19675",
            },
        },
        {
            "type": "way",
            "id": 200,
            "center": {"lat": 48.8606, "lon": 2.3376},
            "tags": {
                "name": "Musée du Louvre",
                "name:en": "Louvre Museum",
                "tourism": "museum",
                "wikidata": "Q19675",
                "wikipedia": "en:Louvre",
                "opening_hours": "Mo,We-Su 09:00-18:00",
                "website": "https://www.louvre.fr",
                "wheelchair": "yes",
            },
        },
        # Exact duplicate source_id
        {
            "type": "way",
            "id": 200,
            "center": {"lat": 48.8606, "lon": 2.3376},
            "tags": {
                "name": "Musée du Louvre",
                "tourism": "museum",
            },
        },
        # Unnamed element should be dropped
        {
            "type": "node",
            "id": 300,
            "lat": 48.85,
            "lon": 2.35,
            "tags": {"tourism": "viewpoint"},
        },
        # Distinct park
        {
            "type": "relation",
            "id": 400,
            "center": {"lat": 48.8462, "lon": 2.3372},
            "tags": {
                "name": "Jardin du Luxembourg",
                "leisure": "park",
                "wikidata": "Q309458",
            },
        },
    ]

    parsed = [p for el in elements if (p := parse_overpass_element(el)) is not None]
    assert len(parsed) == 4  # unnamed dropped

    deduped = deduplicate_and_cap_pois(parsed, max_pois=10)
    assert len(deduped) == 2
    assert deduped[0]["source_id"] == "way/200"
    assert deduped[0]["name"] == "Louvre Museum"
    assert deduped[0]["accessibility_tags"] == {"wheelchair": "yes"}
    assert deduped[1]["source_id"] == "relation/400"
    assert deduped[1]["indoor_outdoor"] == "outdoor"


def test_json_upsert_idempotency(tmp_path):
    db_file = tmp_path / "seed_test.db"
    engine = create_db_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    snapshot = {
        "destination": {
            "slug": "sydney-au",
            "name": "Sydney",
            "country_code": "AU",
            "admin_region": "New South Wales",
            "center_lat": -33.8688,
            "center_lon": 151.2093,
            "timezone": "Australia/Sydney",
            "default_radius_m": 12000,
        },
        "fetched_at": "2026-04-16T00:00:00+00:00",
        "source": "osm_overpass",
        "pois": [
            {
                "source": "osm_overpass",
                "source_id": "way/111",
                "name": "Sydney Opera House",
                "category": "landmark",
                "indoor_outdoor": "mixed",
                "lat": -33.8568,
                "lon": 151.2153,
                "avg_duration_min": 60,
                "popularity_score": 95.0,
                "wikidata_id": "Q45178",
                "accessibility_tags": {"wheelchair": "yes"},
                "raw_tags": {"name": "Sydney Opera House", "wikidata": "Q45178"},
            },
            {
                "source": "osm_overpass",
                "source_id": "way/222",
                "name": "Art Gallery of New South Wales",
                "category": "gallery",
                "indoor_outdoor": "indoor",
                "lat": -33.8688,
                "lon": 151.2174,
                "avg_duration_min": 75,
                "popularity_score": 82.0,
                "wikidata_id": "Q705551",
                "accessibility_tags": {},
                "raw_tags": {"tourism": "gallery"},
            },
        ],
    }

    with Session() as db:
        slug, ins1, upd1 = upsert_snapshot_to_session(db, snapshot)
        db.commit()
        assert slug == "sydney-au"
        assert ins1 == 2
        assert upd1 == 0
        assert db.query(Destination).count() == 1
        assert db.query(POI).count() == 2

        # Second upsert with updated name must update in-place with zero duplicates
        snapshot["pois"][0]["name"] = "Sydney Opera House (Updated)"
        slug2, ins2, upd2 = upsert_snapshot_to_session(db, snapshot)
        db.commit()
        assert slug2 == "sydney-au"
        assert ins2 == 0
        assert upd2 == 2
        assert db.query(Destination).count() == 1
        assert db.query(POI).count() == 2
        opera = db.query(POI).filter(POI.source_id == "way/111").first()
        assert opera.name == "Sydney Opera House (Updated)"

    engine.dispose()


def test_committed_seed_snapshots_valid_if_present():
    snapshots = load_seed_snapshots(DEFAULT_SEED_DIR)
    if not snapshots:
        return
    slugs = {s["destination"]["slug"] for s in snapshots}
    expected_slugs = {c.slug for c in SEED_CITIES}
    assert slugs.issubset(expected_slugs)
    for snap in snapshots:
        assert snap["poi_count"] == len(snap["pois"])
        assert snap["poi_count"] > 0
        seen_ids = set()
        for poi in snap["pois"]:
            key = (poi["source"], poi["source_id"])
            assert key not in seen_ids
            seen_ids.add(key)
            assert poi["indoor_outdoor"] in {"indoor", "outdoor", "mixed"}
            assert 0 <= float(poi["popularity_score"]) <= 100

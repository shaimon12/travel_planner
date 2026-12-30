#!/usr/bin/env python3
"""
Dayfold 5-city deterministic destination & POI seed pipeline.

Usage:
    # Fetch normalized POI snapshots from Overpass API into backend/data/seed/<slug>.json
    python scripts/seed_destinations.py --fetch-overpass

    # Idempotently seed destinations & POIs into DATABASE_URL from committed JSON snapshots
    python scripts/seed_destinations.py --from-json

    # Parse JSON snapshots and report counts without writing to any database
    python scripts/seed_destinations.py --from-json --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Optional

import httpx

# Ensure backend/ is on sys.path when invoked directly as `python scripts/seed_destinations.py`
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

logger = logging.getLogger("dayfold.seed")

USER_AGENT = "DayfoldBot/1.0 (+https://travel-planner-ai.com; support@travel-planner-ai.com)"
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
DEFAULT_SEED_DIR = BACKEND_DIR / "data" / "seed"
POI_TTL_DAYS = 30
DEFAULT_MAX_POIS_PER_CITY = 180
DEFAULT_MAX_PER_CATEGORY = 60

VALID_CATEGORIES = (
    "museum",
    "gallery",
    "landmark",
    "park",
    "market",
    "viewpoint",
    "food_district",
    "activity",
)

CATEGORY_DEFAULT_DURATION_MIN: dict[str, int] = {
    "museum": 105,
    "gallery": 75,
    "landmark": 50,
    "park": 75,
    "market": 60,
    "viewpoint": 30,
    "food_district": 75,
    "activity": 90,
}

ACCESSIBILITY_TAG_KEYS = (
    "wheelchair",
    "wheelchair:description",
    "toilets:wheelchair",
    "tactile_paving",
    "hearing_loop",
    "blind",
)


@dataclass(frozen=True)
class SeedCityConfig:
    slug: str
    name: str
    country_code: str
    admin_region: str
    center_lat: float
    center_lon: float
    timezone: str
    default_radius_m: int = 12000


SEED_CITIES: tuple[SeedCityConfig, ...] = (
    SeedCityConfig(
        slug="tokyo-jp",
        name="Tokyo",
        country_code="JP",
        admin_region="Tokyo",
        center_lat=35.6762,
        center_lon=139.6503,
        timezone="Asia/Tokyo",
        default_radius_m=12000,
    ),
    SeedCityConfig(
        slug="london-gb",
        name="London",
        country_code="GB",
        admin_region="Greater London",
        center_lat=51.5074,
        center_lon=-0.1278,
        timezone="Europe/London",
        default_radius_m=12000,
    ),
    SeedCityConfig(
        slug="paris-fr",
        name="Paris",
        country_code="FR",
        admin_region="Île-de-France",
        center_lat=48.8566,
        center_lon=2.3522,
        timezone="Europe/Paris",
        default_radius_m=10000,
    ),
    SeedCityConfig(
        slug="rome-it",
        name="Rome",
        country_code="IT",
        admin_region="Lazio",
        center_lat=41.9028,
        center_lon=12.4964,
        timezone="Europe/Rome",
        default_radius_m=10000,
    ),
    SeedCityConfig(
        slug="sydney-au",
        name="Sydney",
        country_code="AU",
        admin_region="New South Wales",
        center_lat=-33.8688,
        center_lon=151.2093,
        timezone="Australia/Sydney",
        default_radius_m=12000,
    ),
)

SEED_CITIES_BY_SLUG: dict[str, SeedCityConfig] = {c.slug: c for c in SEED_CITIES}


def classify_category(tags: dict[str, Any]) -> Optional[str]:
    """Deterministically maps OSM tags to a Dayfold POI category."""
    tourism = str(tags.get("tourism", "")).strip().lower()
    amenity = str(tags.get("amenity", "")).strip().lower()
    leisure = str(tags.get("leisure", "")).strip().lower()
    historic = str(tags.get("historic", "")).strip().lower()
    shop = str(tags.get("shop", "")).strip().lower()
    building = str(tags.get("building", "")).strip().lower()

    if tourism == "museum" or amenity == "museum":
        return "museum"
    if tourism == "gallery" or amenity == "arts_centre":
        return "gallery"
    if tourism == "viewpoint":
        return "viewpoint"
    if amenity == "food_court":
        return "food_district"
    if amenity == "marketplace" or shop == "market":
        return "market"
    if leisure in {"park", "garden", "nature_reserve"}:
        return "park"
    if tourism in {"zoo", "aquarium", "theme_park"} or amenity in {
        "theatre",
        "planetarium",
        "cinema",
    }:
        return "activity"
    if historic in {
        "monument",
        "memorial",
        "castle",
        "ruins",
        "archaeological_site",
        "palace",
        "fort",
        "building",
        "tower",
        "city_gate",
    }:
        return "landmark"
    if tourism == "attraction":
        if building in {"cathedral", "church", "temple", "shrine", "palace", "castle"}:
            return "landmark"
        return "landmark"
    return None


def classify_indoor_outdoor(tags: dict[str, Any], category: str) -> str:
    """Deterministically infers indoor/outdoor/mixed classification from OSM tags and category."""
    indoor_tag = str(tags.get("indoor", "")).strip().lower()
    if indoor_tag in {"yes", "room", "area", "level"}:
        return "indoor"
    if indoor_tag == "no":
        return "outdoor"

    covered = str(tags.get("covered", "")).strip().lower()
    tourism = str(tags.get("tourism", "")).strip().lower()
    amenity = str(tags.get("amenity", "")).strip().lower()
    leisure = str(tags.get("leisure", "")).strip().lower()
    historic = str(tags.get("historic", "")).strip().lower()
    building = str(tags.get("building", "")).strip().lower()

    if tourism in {"museum", "gallery", "aquarium"} or amenity in {
        "arts_centre",
        "theatre",
        "planetarium",
        "food_court",
    }:
        return "indoor"
    if tourism == "viewpoint" or leisure in {"park", "garden", "nature_reserve"}:
        return "outdoor"
    if tourism in {"zoo", "theme_park"}:
        return "outdoor"
    if amenity == "marketplace":
        if covered == "yes" or building not in {"", "no"}:
            return "indoor"
        return "mixed"
    if historic in {"ruins", "archaeological_site", "monument", "memorial"}:
        return "outdoor"
    if historic in {"castle", "palace", "building"} or building not in {"", "no"}:
        return "mixed"

    if category in {"museum", "gallery", "food_district"}:
        return "indoor"
    if category in {"park", "viewpoint"}:
        return "outdoor"
    if category in {"market", "activity"}:
        return "mixed"
    return "mixed"


def default_duration_min(category: str, tags: dict[str, Any]) -> int:
    """Returns deterministic average visit duration in minutes for a POI category."""
    tourism = str(tags.get("tourism", "")).strip().lower()
    if tourism in {"zoo", "theme_park"}:
        return 150
    if tourism == "aquarium":
        return 105
    if category == "museum":
        if tags.get("wikidata") and tags.get("wikipedia"):
            return 120
        return 90
    if category == "park" and tags.get("wikidata"):
        return 90
    return CATEGORY_DEFAULT_DURATION_MIN.get(category, 60)


def compute_popularity_score(tags: dict[str, Any]) -> float:
    """
    Computes a deterministic popularity score (0.00 - 100.00) strictly grounded
    in OpenStreetMap metadata completeness and notability tags.
    """
    score = 15.0

    if tags.get("wikidata"):
        score += 28.0
    if tags.get("wikipedia"):
        score += 20.0
    if tags.get("heritage") or tags.get("heritage:operator"):
        score += 12.0
    if tags.get("opening_hours"):
        score += 8.0
    if tags.get("website") or tags.get("contact:website"):
        score += 7.0
    if tags.get("addr:street") or tags.get("addr:full"):
        score += 4.0
    if tags.get("name:en"):
        score += 3.0
    if tags.get("wheelchair"):
        score += 2.0
    if str(tags.get("tourism", "")).strip().lower() in {
        "museum",
        "attraction",
        "gallery",
    }:
        score += 4.0

    return round(min(100.0, max(0.0, score)), 2)


def extract_accessibility_tags(tags: dict[str, Any]) -> dict[str, Any]:
    return {
        key: tags[key]
        for key in ACCESSIBILITY_TAG_KEYS
        if key in tags and tags[key] not in (None, "")
    }


def parse_overpass_element(element: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Normalizes a single Overpass API element into a Dayfold POI dict."""
    tags = element.get("tags") or {}
    if not isinstance(tags, dict):
        return None

    name = (tags.get("name:en") or tags.get("name") or "").strip()
    if not name:
        return None

    category = classify_category(tags)
    if not category:
        return None

    el_type = str(element.get("type", "")).strip().lower()
    el_id = element.get("id")
    if not el_type or el_id is None:
        return None

    lat = element.get("lat")
    lon = element.get("lon")
    if lat is None or lon is None:
        center = element.get("center") or {}
        lat = center.get("lat")
        lon = center.get("lon")
    if lat is None or lon is None:
        return None

    try:
        lat_f = round(float(lat), 6)
        lon_f = round(float(lon), 6)
    except (TypeError, ValueError):
        return None

    indoor_outdoor = classify_indoor_outdoor(tags, category)
    popularity_score = compute_popularity_score(tags)
    avg_duration = default_duration_min(category, tags)
    website = (tags.get("website") or tags.get("contact:website") or None)
    wikidata_id = tags.get("wikidata") or None
    opening_hours_raw = tags.get("opening_hours") or None

    return {
        "source": "osm_overpass",
        "source_id": f"{el_type}/{el_id}",
        "name": name[:255],
        "category": category,
        "indoor_outdoor": indoor_outdoor,
        "lat": lat_f,
        "lon": lon_f,
        "avg_duration_min": avg_duration,
        "opening_hours_raw": opening_hours_raw,
        "opening_hours_json": None,
        "popularity_score": popularity_score,
        "price_tier": None,
        "wikidata_id": wikidata_id,
        "website": website,
        "accessibility_tags": extract_accessibility_tags(tags),
        "raw_tags": tags,
        "is_active": True,
    }


def deduplicate_and_cap_pois(
    pois: Iterable[dict[str, Any]],
    *,
    max_pois: int = DEFAULT_MAX_POIS_PER_CITY,
    max_per_category: int = DEFAULT_MAX_PER_CATEGORY,
) -> list[dict[str, Any]]:
    """
    Deterministically deduplicates POIs by (source, source_id) and then by
    wikidata_id (keeping the highest-scoring record), and caps the result to
    top `max_pois` with balanced category representation.
    """
    by_source_key: dict[tuple[str, str], dict[str, Any]] = {}
    for poi in pois:
        key = (poi["source"], poi["source_id"])
        existing = by_source_key.get(key)
        if existing is None or (
            poi["popularity_score"],
            poi["source_id"],
        ) > (existing["popularity_score"], existing["source_id"]):
            by_source_key[key] = poi

    # Sort deterministically by highest popularity, then name, then source_id
    ranked = sorted(
        by_source_key.values(),
        key=lambda p: (-float(p["popularity_score"]), p["name"].lower(), p["source_id"]),
    )

    # Deduplicate same wikidata_id (e.g. OSM node + way for the same landmark)
    seen_wikidata: set[str] = set()
    unique_pois: list[dict[str, Any]] = []
    for poi in ranked:
        wk = poi.get("wikidata_id")
        if wk:
            if wk in seen_wikidata:
                continue
            seen_wikidata.add(wk)
        unique_pois.append(poi)

    # Apply balanced category cap while preserving popularity rank
    category_counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    for poi in unique_pois:
        cat = poi["category"]
        if category_counts.get(cat, 0) < max_per_category:
            selected.append(poi)
            category_counts[cat] = category_counts.get(cat, 0) + 1
            if len(selected) >= max_pois:
                break
        else:
            overflow.append(poi)

    if len(selected) < max_pois and overflow:
        selected.extend(overflow[: max_pois - len(selected)])

    return selected


def build_overpass_query(city: SeedCityConfig) -> str:
    """Builds a polite Overpass QL query for notable named POIs around a city."""
    r = city.default_radius_m
    lat = city.center_lat
    lon = city.center_lon
    return f"""
[out:json][timeout:60];
(
  nwr["tourism"~"^(museum|gallery|viewpoint|zoo|aquarium|theme_park)$"]["name"](around:{r},{lat},{lon});
  nwr["tourism"="attraction"]["name"]["wikidata"](around:{r},{lat},{lon});
  nwr["historic"~"^(monument|memorial|castle|ruins|archaeological_site|palace|fort|building)$"]["name"]["wikidata"](around:{r},{lat},{lon});
  nwr["leisure"~"^(park|garden|nature_reserve)$"]["name"]["wikidata"](around:{r},{lat},{lon});
  nwr["amenity"~"^(marketplace|food_court)$"]["name"](around:{r},{lat},{lon});
  nwr["amenity"~"^(arts_centre|theatre|planetarium)$"]["name"]["wikidata"](around:{r},{lat},{lon});
);
out center tags;
""".strip()


def fetch_city_from_overpass(
    city: SeedCityConfig,
    *,
    max_pois: int = DEFAULT_MAX_POIS_PER_CITY,
    timeout_sec: float = 75.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Queries Overpass API with polite retries/backoff and returns normalized snapshot dict."""
    query = build_overpass_query(city)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }

    last_error: Optional[Exception] = None
    data: Optional[dict[str, Any]] = None

    with httpx.Client(headers=headers, timeout=timeout_sec) as client:
        for attempt in range(max_retries):
            endpoint = OVERPASS_ENDPOINTS[attempt % len(OVERPASS_ENDPOINTS)]
            try:
                logger.info(
                    "Fetching %s from %s (attempt %d/%d)...",
                    city.slug,
                    endpoint,
                    attempt + 1,
                    max_retries,
                )
                resp = client.post(endpoint, data={"data": query})
                if resp.status_code in {429, 502, 503, 504}:
                    wait_s = 4 * (attempt + 1)
                    logger.warning(
                        "Overpass HTTP %d for %s; backing off %ds...",
                        resp.status_code,
                        city.slug,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as exc:
                last_error = exc
                wait_s = 4 * (attempt + 1)
                logger.warning(
                    "Overpass error for %s on %s: %s; retrying in %ds...",
                    city.slug,
                    endpoint,
                    exc,
                    wait_s,
                )
                time.sleep(wait_s)

    if data is None:
        raise RuntimeError(
            f"Failed to fetch Overpass data for {city.slug} after {max_retries} attempts: {last_error}"
        )

    raw_elements = data.get("elements", [])
    parsed = [
        p for el in raw_elements if (p := parse_overpass_element(el)) is not None
    ]
    capped = deduplicate_and_cap_pois(parsed, max_pois=max_pois)

    fetched_at = datetime.now(timezone.utc).isoformat()
    return {
        "destination": {
            "slug": city.slug,
            "name": city.name,
            "country_code": city.country_code,
            "admin_region": city.admin_region,
            "center_lat": city.center_lat,
            "center_lon": city.center_lon,
            "timezone": city.timezone,
            "default_radius_m": city.default_radius_m,
            "is_solo_enabled": False,
            "solo_min_overlap_threshold": 3,
            "is_active": True,
        },
        "fetched_at": fetched_at,
        "source": "osm_overpass",
        "raw_element_count": len(raw_elements),
        "poi_count": len(capped),
        "pois": capped,
    }


def write_seed_snapshot(snapshot: dict[str, Any], seed_dir: Path = DEFAULT_SEED_DIR) -> Path:
    seed_dir.mkdir(parents=True, exist_ok=True)
    slug = snapshot["destination"]["slug"]
    out_path = seed_dir / f"{slug}.json"
    out_path.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_seed_snapshots(
    seed_dir: Path = DEFAULT_SEED_DIR,
    city_slugs: Optional[set[str]] = None,
) -> list[dict[str, Any]]:
    """Loads committed JSON seed snapshots from disk."""
    if not seed_dir.exists():
        return []
    snapshots: list[dict[str, Any]] = []
    for json_file in sorted(seed_dir.glob("*.json")):
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        slug = payload.get("destination", {}).get("slug")
        if city_slugs and slug not in city_slugs:
            continue
        snapshots.append(payload)
    return snapshots


def upsert_snapshot_to_session(db_session, snapshot: dict[str, Any]) -> tuple[str, int, int]:
    """
    Idempotently upserts one destination snapshot and its POIs into a SQLAlchemy session.
    Returns (destination_slug, inserted_pois_count, updated_pois_count).
    """
    from app.models.spatial import Destination, POI

    dest_data = snapshot["destination"]
    slug = dest_data["slug"]

    dest = db_session.query(Destination).filter(Destination.slug == slug).first()
    if dest is None:
        dest = Destination(
            slug=slug,
            name=dest_data["name"],
            country_code=dest_data["country_code"],
            admin_region=dest_data.get("admin_region"),
            center_lat=float(dest_data["center_lat"]),
            center_lon=float(dest_data["center_lon"]),
            timezone=dest_data["timezone"],
            default_radius_m=int(dest_data.get("default_radius_m", 12000)),
            is_solo_enabled=bool(dest_data.get("is_solo_enabled", False)),
            solo_min_overlap_threshold=int(
                dest_data.get("solo_min_overlap_threshold", 3)
            ),
            is_active=bool(dest_data.get("is_active", True)),
        )
        db_session.add(dest)
        db_session.flush()
    else:
        dest.name = dest_data["name"]
        dest.country_code = dest_data["country_code"]
        dest.admin_region = dest_data.get("admin_region")
        dest.center_lat = float(dest_data["center_lat"])
        dest.center_lon = float(dest_data["center_lon"])
        dest.timezone = dest_data["timezone"]
        dest.default_radius_m = int(dest_data.get("default_radius_m", 12000))
        dest.is_active = bool(dest_data.get("is_active", True))

    fetched_raw = snapshot.get("fetched_at")
    try:
        fetched_at = (
            datetime.fromisoformat(fetched_raw)
            if fetched_raw
            else datetime.now(timezone.utc)
        )
    except ValueError:
        fetched_at = datetime.now(timezone.utc)
    expires_at = fetched_at + timedelta(days=POI_TTL_DAYS)

    inserted = 0
    updated = 0
    for poi_data in snapshot.get("pois", []):
        source = poi_data["source"]
        source_id = poi_data["source_id"]
        existing = (
            db_session.query(POI)
            .filter(POI.source == source, POI.source_id == source_id)
            .first()
        )
        pop_decimal = Decimal(str(round(float(poi_data.get("popularity_score", 0)), 2)))

        if existing is None:
            db_session.add(
                POI(
                    destination_id=dest.id,
                    source=source,
                    source_id=source_id,
                    name=poi_data["name"],
                    category=poi_data["category"],
                    indoor_outdoor=poi_data["indoor_outdoor"],
                    lat=float(poi_data["lat"]),
                    lon=float(poi_data["lon"]),
                    avg_duration_min=int(poi_data.get("avg_duration_min", 60)),
                    opening_hours_raw=poi_data.get("opening_hours_raw"),
                    opening_hours_json=poi_data.get("opening_hours_json"),
                    popularity_score=pop_decimal,
                    price_tier=poi_data.get("price_tier"),
                    wikidata_id=poi_data.get("wikidata_id"),
                    website=poi_data.get("website"),
                    accessibility_tags=poi_data.get("accessibility_tags") or {},
                    raw_tags=poi_data.get("raw_tags") or {},
                    last_fetched_at=fetched_at,
                    expires_at=expires_at,
                    is_active=bool(poi_data.get("is_active", True)),
                )
            )
            inserted += 1
        else:
            existing.destination_id = dest.id
            existing.name = poi_data["name"]
            existing.category = poi_data["category"]
            existing.indoor_outdoor = poi_data["indoor_outdoor"]
            existing.lat = float(poi_data["lat"])
            existing.lon = float(poi_data["lon"])
            existing.avg_duration_min = int(poi_data.get("avg_duration_min", 60))
            existing.opening_hours_raw = poi_data.get("opening_hours_raw")
            existing.opening_hours_json = poi_data.get("opening_hours_json")
            existing.popularity_score = pop_decimal
            existing.price_tier = poi_data.get("price_tier")
            existing.wikidata_id = poi_data.get("wikidata_id")
            existing.website = poi_data.get("website")
            existing.accessibility_tags = poi_data.get("accessibility_tags") or {}
            existing.raw_tags = poi_data.get("raw_tags") or {}
            existing.last_fetched_at = fetched_at
            existing.expires_at = expires_at
            existing.is_active = bool(poi_data.get("is_active", True))
            updated += 1

    return slug, inserted, updated


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dayfold 5-city destination & POI seed pipeline."
    )
    parser.add_argument(
        "--fetch-overpass",
        action="store_true",
        help="Query Overpass API and save normalized JSON snapshots to backend/data/seed/.",
    )
    parser.add_argument(
        "--from-json",
        action="store_true",
        help="Upsert destinations and POIs into DATABASE_URL from JSON snapshots.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and print summary counts without writing to the database.",
    )
    parser.add_argument(
        "--cities",
        type=str,
        default="",
        help="Optional comma-separated city slugs (default: all 5 seed cities).",
    )
    parser.add_argument(
        "--seed-dir",
        type=Path,
        default=DEFAULT_SEED_DIR,
        help="Directory for seed JSON snapshots (default: backend/data/seed).",
    )
    parser.add_argument(
        "--max-pois",
        type=int,
        default=DEFAULT_MAX_POIS_PER_CITY,
        help="Max POIs per city snapshot (default: 180).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)

    if not args.fetch_overpass and not args.from_json:
        logger.error("Specify at least one of --fetch-overpass or --from-json.")
        return 2

    city_slugs = {
        s.strip().lower() for s in args.cities.split(",") if s.strip()
    } or None

    if args.fetch_overpass:
        target_cities = [
            c for c in SEED_CITIES if city_slugs is None or c.slug in city_slugs
        ]
        failed: list[str] = []
        for idx, city in enumerate(target_cities):
            if idx > 0:
                time.sleep(3)
            try:
                snapshot = fetch_city_from_overpass(city, max_pois=args.max_pois)
                if args.dry_run:
                    logger.info(
                        "[DRY-RUN] %s: %d POIs (from %d raw elements)",
                        city.slug,
                        snapshot["poi_count"],
                        snapshot["raw_element_count"],
                    )
                else:
                    out_path = write_seed_snapshot(snapshot, args.seed_dir)
                    logger.info(
                        "Saved %s: %d POIs -> %s",
                        city.slug,
                        snapshot["poi_count"],
                        out_path,
                    )
            except Exception as exc:
                logger.error("Failed to fetch %s: %s", city.slug, exc)
                failed.append(city.slug)
        if failed:
            logger.error("Cities that failed Overpass fetch: %s", ", ".join(failed))
            return 1

    if args.from_json:
        snapshots = load_seed_snapshots(args.seed_dir, city_slugs=city_slugs)
        if not snapshots:
            logger.warning("No JSON seed snapshots found in %s.", args.seed_dir)
            return 0

        if args.dry_run:
            for snap in snapshots:
                dest = snap["destination"]
                pois = snap.get("pois", [])
                by_cat: dict[str, int] = {}
                for p in pois:
                    by_cat[p["category"]] = by_cat.get(p["category"], 0) + 1
                logger.info(
                    "[DRY-RUN] %s (%s): %d POIs | categories=%s",
                    dest["slug"],
                    dest["name"],
                    len(pois),
                    dict(sorted(by_cat.items())),
                )
            return 0

        from app.core.database import SessionLocal

        db = SessionLocal()
        try:
            for snap in snapshots:
                slug, inserted, updated = upsert_snapshot_to_session(db, snap)
                logger.info(
                    "Upserted %s: inserted=%d updated=%d", slug, inserted, updated
                )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

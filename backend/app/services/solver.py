"""100% deterministic itinerary solver, spatial clusterer, and weather-swap diff engine."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import UUID

from app.models.spatial import Destination, POI
from app.services.opening_hours import is_poi_open_on
from app.services.routing import (
    MemoryMatrixCache,
    RoutingProvider,
    estimate_travel,
    haversine_km,
)
from app.services.weather import WeatherDay

SOLVER_VERSION = "v1.0.0"

MAX_TRIP_DAYS = 14
DEDUP_RADIUS_M = 60.0
MIDDAY_BREAK_MIN = 45
MIDDAY_TRIGGER_MIN = 12 * 60 + 15  # 12:15
MIN_SWAP_INDOOR_DELTA = 0.10

PACE_CONFIG: Dict[str, Dict[str, int]] = {
    "relaxed": {
        "stops_per_day": 3,
        "window_start_min": 10 * 60,  # 10:00
        "window_end_min": 17 * 60,  # 17:00
    },
    "balanced": {
        "stops_per_day": 5,  # 4-5 stops/day cleanly within 09:30-18:30
        "min_stops_per_day": 4,
        "window_start_min": 9 * 60 + 30,  # 09:30
        "window_end_min": 18 * 60 + 30,  # 18:30
    },
    "packed": {
        "stops_per_day": 6,
        "window_start_min": 9 * 60,  # 09:00
        "window_end_min": 20 * 60,  # 20:00
    },
}

AREA_TAG_KEYS = (
    "addr:suburb",
    "suburb",
    "neighbourhood",
    "neighborhood",
    "addr:district",
    "district",
    "quarter",
    "city_district",
    "borough",
)

INDOOR_WEIGHTS: Dict[str, float] = {
    "indoor": 1.0,
    "mixed": 0.5,
    "outdoor": 0.0,
}

NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class SolvedStop:
    poi_id: Optional[UUID]
    poi_name_snapshot: str
    category_snapshot: str
    indoor_outdoor_snap: str
    lat_snapshot: float
    lon_snapshot: float
    position: int
    start_time_local: time
    end_time_local: time
    travel_from_prev_sec: int
    travel_mode_from_prev: str
    distance_from_prev_m: int = 0
    avg_duration_min: int = 60
    is_locked: bool = False
    status: str = "planned"
    opening_hours_raw: Optional[str] = None
    raw_tags: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


@dataclass
class SolvedDay:
    day_index: int
    trip_date: date
    cluster_lat: Optional[float]
    cluster_lon: Optional[float]
    area_label: str
    indoor_ratio: float
    weather_summary_json: Dict[str, Any]
    items: List[SolvedStop]
    total_travel_min: float = 0.0
    total_distance_km: float = 0.0
    weather_badge: str = ""
    swapped_from_day_index: Optional[int] = None
    weather_swap_note: Optional[str] = None

    def metrics_dict(self) -> Dict[str, Any]:
        return {
            "total_travel_min": round(self.total_travel_min, 1),
            "total_distance_km": round(self.total_distance_km, 2),
            "indoor_ratio": round(self.indoor_ratio, 3),
            "stop_count": len(self.items),
            "area_label": self.area_label,
            "weather_badge": self.weather_badge,
        }


@dataclass
class SolvedTrip:
    solver_version: str
    days: List[SolvedDay]
    swap_diff: List[Dict[str, Any]]
    metrics: Dict[str, Any]
    packing_checklist: List[str]


def _normalize_name(name: str) -> str:
    return NON_ALNUM_RE.sub("", (name or "").strip().lower())


def _deterministic_hash_unit(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(2**64 - 1)


def _minutes_to_time(total_min: int) -> time:
    clamped = max(0, min(23 * 60 + 59, int(total_min)))
    return time(hour=clamped // 60, minute=clamped % 60)


def _time_to_minutes(t: Optional[time], default_min: int = 9 * 60 + 30) -> int:
    if t is None:
        return default_min
    return t.hour * 60 + t.minute


def compute_indoor_ratio(items: Sequence[Any]) -> float:
    """Computes average indoor weight across non-skipped items (indoor=1.0, mixed=0.5, outdoor=0.0)."""
    weights: List[float] = []
    for item in items:
        status = getattr(item, "status", "planned")
        if status == "skipped":
            continue
        io = getattr(item, "indoor_outdoor_snap", None) or getattr(
            item, "indoor_outdoor", "mixed"
        )
        weights.append(INDOOR_WEIGHTS.get(str(io).lower(), 0.5))
    if not weights:
        return 0.5
    return round(sum(weights) / len(weights), 3)


def _score_poi(
    poi: POI,
    interests: set[str],
    indoor_bias: str,
    seed: Optional[int],
) -> float:
    base = float(poi.popularity_score or 0.0)
    interest_boost = 25.0 if poi.category in interests else 0.0

    io = (poi.indoor_outdoor or "mixed").lower()
    if indoor_bias == "more_indoor":
        io_boost = 12.0 if io == "indoor" else (4.0 if io == "mixed" else -6.0)
    elif indoor_bias == "more_outdoor":
        io_boost = 12.0 if io == "outdoor" else (4.0 if io == "mixed" else -6.0)
    else:
        io_boost = 0.0

    seed_tag = "default" if seed is None else f"seed:{seed}"
    hash_unit = _deterministic_hash_unit(f"{seed_tag}:{poi.source}:{poi.source_id}:{poi.name}")
    # Tiny tie-break when seed is None; larger deterministic shuffle when remixing with a variant seed
    tie_break = hash_unit * (0.49 if seed is None else 14.0)
    return base + interest_boost + io_boost + tie_break


def _filter_dedup_and_score_pois(
    pois: Sequence[POI],
    preferences: Dict[str, Any],
    seed: Optional[int],
) -> List[Tuple[POI, float]]:
    avoid_categories = {
        str(c).strip().lower() for c in (preferences.get("avoid_categories") or []) if c
    }
    interests = {
        str(c).strip().lower() for c in (preferences.get("interests") or []) if c
    }
    indoor_bias = str(preferences.get("indoor_bias") or "auto").strip().lower()

    scored: List[Tuple[POI, float]] = []
    for poi in pois:
        if not getattr(poi, "is_active", True):
            continue
        if (poi.category or "").lower() in avoid_categories:
            continue
        score = _score_poi(poi, interests, indoor_bias, seed)
        scored.append((poi, score))

    # Deterministic descending sort by score, then source_id for total ordering
    scored.sort(key=lambda pair: (-pair[1], str(pair[0].source_id), str(pair[0].name)))

    # Deduplicate near-identical names or coordinates within 60 m
    deduped: List[Tuple[POI, float]] = []
    seen_names: set[str] = set()
    for poi, score in scored:
        norm_name = _normalize_name(poi.name)
        if norm_name and norm_name in seen_names:
            continue
        too_close = False
        for kept_poi, _ in deduped:
            if haversine_km(poi.lat, poi.lon, kept_poi.lat, kept_poi.lon) * 1000.0 <= DEDUP_RADIUS_M:
                too_close = True
                break
        if too_close:
            continue
        if norm_name:
            seen_names.add(norm_name)
        deduped.append((poi, score))

    return deduped


def _select_diverse_pool(
    scored_pois: List[Tuple[POI, float]],
    target_count: int,
    buffer_count: int,
    interests: set[str],
) -> Tuple[List[Tuple[POI, float]], List[Tuple[POI, float]]]:
    """
    Selects `target_count` primary POIs with soft category diversity plus `buffer_count` standbys.
    """
    if len(scored_pois) <= target_count:
        return list(scored_pois), []

    remaining = list(scored_pois)
    selected: List[Tuple[POI, float]] = []
    cat_counts: Counter[str] = Counter()
    soft_cap = max(2, math.ceil(target_count * 0.35))

    while len(selected) < target_count and remaining:
        best_idx = 0
        best_adj = -1e9
        # Inspect top window for speed and quality
        scan_limit = min(len(remaining), 45)
        for idx in range(scan_limit):
            poi, base_score = remaining[idx]
            cat = (poi.category or "other").lower()
            count = cat_counts[cat]
            penalty = 0.0
            if count >= soft_cap and cat not in interests:
                penalty = 18.0 + 6.0 * (count - soft_cap)
            elif count >= soft_cap + 2:
                penalty = 14.0 * (count - soft_cap)
            adj = base_score - penalty
            if adj > best_adj:
                best_adj = adj
                best_idx = idx
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        cat_counts[(chosen[0].category or "other").lower()] += 1

    standby = remaining[:buffer_count]
    return selected, standby


def _cluster_pois_into_days(
    selected: List[Tuple[POI, float]],
    num_days: int,
    destination: Destination,
) -> List[List[Tuple[POI, float]]]:
    """
    Balanced spatial clustering using deterministic farthest-first medoids +
    regret-ordered capacity-constrained assignment with 3 refinement passes.
    """
    if num_days <= 1 or len(selected) <= 1:
        return [list(selected)]

    k = min(num_days, len(selected))
    # 1. Deterministic farthest-first medoid initialization from highest-scoring POI
    medoid_indices: List[int] = [0]
    while len(medoid_indices) < k:
        best_idx = -1
        best_min_dist = -1.0
        for idx, (poi, score) in enumerate(selected):
            if idx in medoid_indices:
                continue
            min_d = min(
                haversine_km(poi.lat, poi.lon, selected[m][0].lat, selected[m][0].lon)
                for m in medoid_indices
            )
            if min_d > best_min_dist + 1e-9 or (
                abs(min_d - best_min_dist) <= 1e-9
                and best_idx >= 0
                and score > selected[best_idx][1]
            ):
                best_min_dist = min_d
                best_idx = idx
        if best_idx < 0:
            break
        medoid_indices.append(best_idx)

    centroids: List[Tuple[float, float]] = [
        (selected[m][0].lat, selected[m][0].lon) for m in medoid_indices
    ]

    # Balanced capacities across k clusters
    base_cap = len(selected) // k
    extra = len(selected) % k
    capacities = [base_cap + (1 if c < extra else 0) for c in range(k)]

    clusters: List[List[Tuple[POI, float]]] = [[] for _ in range(k)]

    for _ in range(4):
        clusters = [[] for _ in range(k)]
        cluster_cats: List[Counter[str]] = [Counter() for _ in range(k)]

        # Precompute distances from every POI to every centroid
        poi_dists: List[Tuple[int, List[Tuple[float, int]]]] = []
        for idx, (poi, _) in enumerate(selected):
            dists = sorted(
                (haversine_km(poi.lat, poi.lon, centroids[c][0], centroids[c][1]), c)
                for c in range(k)
            )
            poi_dists.append((idx, dists))

        # Regret-first ordering: POIs with strongest preference for their nearest cluster go first
        poi_dists.sort(
            key=lambda entry: (
                -(entry[1][1][0] - entry[1][0][0]) if len(entry[1]) > 1 else 0.0,
                -selected[entry[0]][1],
                str(selected[entry[0]][0].source_id),
            )
        )

        for idx, dists in poi_dists:
            poi, score = selected[idx]
            cat = (poi.category or "other").lower()
            best_c = -1
            best_cost = 1e12
            for dist_km, c in dists:
                if len(clusters[c]) >= capacities[c]:
                    continue
                # Mild soft penalty to avoid 4+ of the exact same category in one day
                same_cat_pen = 0.35 * max(0, cluster_cats[c][cat] - 1)
                cost = dist_km + same_cat_pen
                if cost < best_cost:
                    best_cost = cost
                    best_c = c
            if best_c >= 0:
                clusters[best_c].append((poi, score))
                cluster_cats[best_c][cat] += 1

        # Recompute centroids
        new_centroids: List[Tuple[float, float]] = []
        for c in range(k):
            if clusters[c]:
                avg_lat = sum(p.lat for p, _ in clusters[c]) / len(clusters[c])
                avg_lon = sum(p.lon for p, _ in clusters[c]) / len(clusters[c])
                new_centroids.append((avg_lat, avg_lon))
            else:
                new_centroids.append(centroids[c])
        centroids = new_centroids

    # Order clusters deterministically: start near city center / highest total score
    def _cluster_sort_key(cluster: List[Tuple[POI, float]]) -> Tuple[float, float]:
        if not cluster:
            return (1e9, 0.0)
        clat = sum(p.lat for p, _ in cluster) / len(cluster)
        clon = sum(p.lon for p, _ in cluster) / len(cluster)
        dist_center = haversine_km(
            clat, clon, destination.center_lat, destination.center_lon
        )
        top_score = max(s for _, s in cluster)
        return (round(dist_center, 3), -round(top_score, 3))

    clusters.sort(key=_cluster_sort_key)

    # Pad empty days if fewer POIs than num_days
    while len(clusters) < num_days:
        clusters.append([])
    return clusters


def _compute_area_label(cluster: Sequence[Tuple[POI, float]], day_number: int) -> str:
    if not cluster:
        return f"Day {day_number} · Free exploration"

    tag_counter: Counter[str] = Counter()
    for poi, _ in cluster:
        raw = poi.raw_tags if isinstance(poi.raw_tags, dict) else {}
        for key in AREA_TAG_KEYS:
            val = raw.get(key)
            if isinstance(val, str) and val.strip():
                tag_counter[val.strip()] += 1
                break

    if tag_counter:
        # Highest count, tie-break alphabetically for determinism
        best_label = sorted(tag_counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        return best_label

    top_poi = max(cluster, key=lambda pair: (pair[1], str(pair[0].source_id)))[0]
    return f"Day {day_number} · {top_poi.name} area"


def _leg_lookup(
    p1: POI,
    p2: POI,
    transport_mode: str,
    mem_cache: MemoryMatrixCache,
    provider: Optional[RoutingProvider] = None,
) -> Tuple[int, int, str, str]:
    key = (p1.id, p2.id, transport_mode)
    if key in mem_cache:
        return mem_cache[key]
    leg = estimate_travel(p1.lat, p1.lon, p2.lat, p2.lon, transport_mode, provider=provider)
    mem_cache[key] = leg
    return leg


def _tour_travel_sec(
    order: Sequence[Tuple[POI, float]],
    transport_mode: str,
    mem_cache: MemoryMatrixCache,
    provider: Optional[RoutingProvider] = None,
) -> int:
    total = 0
    for i in range(1, len(order)):
        sec, _, _, _ = _leg_lookup(
            order[i - 1][0], order[i][0], transport_mode, mem_cache, provider
        )
        total += sec
    return total


def _optimize_day_route(
    cluster: List[Tuple[POI, float]],
    transport_mode: str,
    mem_cache: MemoryMatrixCache,
    provider: Optional[RoutingProvider] = None,
) -> List[Tuple[POI, float]]:
    """
    Deterministic multi-start nearest-neighbor + 2-opt swap refinement.
    Fast (<0.2ms for <= 8 stops) and avoids backtracking within each day cluster.
    """
    n = len(cluster)
    if n <= 2:
        return list(cluster)

    # Sort deterministically before running multi-start NN
    base = sorted(cluster, key=lambda pair: (-pair[1], str(pair[0].source_id)))
    best_order: List[Tuple[POI, float]] = list(base)
    best_sec = _tour_travel_sec(best_order, transport_mode, mem_cache, provider)

    for start_idx in range(n):
        unvisited = list(range(n))
        route_idx = [unvisited.pop(start_idx)]
        while unvisited:
            last_poi = base[route_idx[-1]][0]
            next_pos = min(
                range(len(unvisited)),
                key=lambda pos: (
                    _leg_lookup(
                        last_poi,
                        base[unvisited[pos]][0],
                        transport_mode,
                        mem_cache,
                        provider,
                    )[0],
                    str(base[unvisited[pos]][0].source_id),
                ),
            )
            route_idx.append(unvisited.pop(next_pos))

        candidate = [base[i] for i in route_idx]

        # 2-opt open-path refinement
        improved = True
        while improved:
            improved = False
            cand_sec = _tour_travel_sec(candidate, transport_mode, mem_cache, provider)
            for i in range(n - 1):
                for j in range(i + 2, n + 1):
                    trial = candidate[:i] + list(reversed(candidate[i:j])) + candidate[j:]
                    trial_sec = _tour_travel_sec(trial, transport_mode, mem_cache, provider)
                    if trial_sec < cand_sec:
                        candidate = trial
                        cand_sec = trial_sec
                        improved = True
                        break
                if improved:
                    break

        cand_sec = _tour_travel_sec(candidate, transport_mode, mem_cache, provider)
        if cand_sec < best_sec:
            best_sec = cand_sec
            best_order = candidate

    return best_order


def _schedule_day_stops(
    ordered_pois: List[Tuple[POI, float]],
    trip_date: date,
    pace: str,
    transport_mode: str,
    window_start_min: int,
    window_end_min: int,
    standby_pool: List[Tuple[POI, float]],
    used_poi_ids: set[UUID],
    mem_cache: MemoryMatrixCache,
    provider: Optional[RoutingProvider] = None,
) -> Tuple[List[SolvedStop], float, float]:
    """
    Schedules start/end times for ordered POIs respecting opening_hours, transit legs,
    and an automatic 45-minute midday break after ~12:15.
    """
    if not ordered_pois:
        return [], 0.0, 0.0

    working = list(ordered_pois)
    weekday = trip_date.weekday()
    allow_midday_break = (pace != "packed") or (
        window_start_min < 12 * 60 and window_end_min > 14 * 60
    )

    # First pass: try intra-day swap or standby replacement for stops closed at their slot
    cursor = window_start_min
    lunch_taken = False
    for idx in range(len(working)):
        poi, score = working[idx]
        if idx > 0:
            prev_poi = working[idx - 1][0]
            travel_sec, _, _, _ = _leg_lookup(
                prev_poi, poi, transport_mode, mem_cache, provider
            )
            cursor += math.ceil(travel_sec / 60.0)

        if allow_midday_break and not lunch_taken and idx > 0 and cursor >= MIDDAY_TRIGGER_MIN:
            cursor += MIDDAY_BREAK_MIN
            lunch_taken = True

        dur = max(25, min(150, int(poi.avg_duration_min or 60)))
        is_open, conf = is_poi_open_on(
            poi, weekday, cursor, cursor + dur, target_date=trip_date
        )

        if not is_open and conf != "unknown":
            # Try swapping with a later stop in the same day that IS open at `cursor`
            swapped = False
            for j in range(idx + 1, len(working)):
                alt_poi, _ = working[j]
                alt_dur = max(25, min(150, int(alt_poi.avg_duration_min or 60)))
                alt_open, _ = is_poi_open_on(
                    alt_poi, weekday, cursor, cursor + alt_dur, target_date=trip_date
                )
                if alt_open:
                    working[idx], working[j] = working[j], working[idx]
                    poi, score = working[idx]
                    dur = alt_dur
                    swapped = True
                    break

            # If still closed (e.g. closed all day Monday), try a nearby open standby POI
            if not swapped and standby_pool:
                best_standby_i = -1
                best_standby_dist = 1e9
                for s_idx, (s_poi, _) in enumerate(standby_pool):
                    if s_poi.id in used_poi_ids:
                        continue
                    s_dur = max(25, min(150, int(s_poi.avg_duration_min or 60)))
                    s_open, _ = is_poi_open_on(
                        s_poi, weekday, cursor, cursor + s_dur, target_date=trip_date
                    )
                    if not s_open:
                        continue
                    d_km = haversine_km(poi.lat, poi.lon, s_poi.lat, s_poi.lon)
                    if d_km < best_standby_dist:
                        best_standby_dist = d_km
                        best_standby_i = s_idx
                if best_standby_i >= 0 and best_standby_dist <= 6.0:
                    old_poi = working[idx][0]
                    replacement = standby_pool.pop(best_standby_i)
                    used_poi_ids.discard(old_poi.id)
                    used_poi_ids.add(replacement[0].id)
                    working[idx] = replacement
                    poi, score = replacement
                    dur = max(25, min(150, int(poi.avg_duration_min or 60)))

        cursor += dur

    # Final pass: assign exact sequential timestamps and travel legs
    # For balanced pace (4-5 stops/day), trim 5th stop only if it runs well past window_end_min
    min_stops = PACE_CONFIG.get(pace, {}).get("min_stops_per_day", len(working))
    stops: List[SolvedStop] = []
    cursor = window_start_min
    lunch_taken = False
    total_travel_sec = 0
    total_distance_m = 0

    for pos, (poi, score) in enumerate(working):
        if pos == 0:
            travel_sec = 0
            distance_m = 0
            eff_mode = "walking" if transport_mode == "mixed" else transport_mode
        else:
            prev_poi = working[pos - 1][0]
            travel_sec, distance_m, eff_mode, _ = _leg_lookup(
                prev_poi, poi, transport_mode, mem_cache, provider
            )
            cursor += math.ceil(travel_sec / 60.0)

        if allow_midday_break and not lunch_taken and pos > 0 and cursor >= MIDDAY_TRIGGER_MIN:
            cursor += MIDDAY_BREAK_MIN
            lunch_taken = True

        dur = max(25, min(150, int(poi.avg_duration_min or 60)))
        if pace == "balanced" and len(stops) >= min_stops and (cursor + dur) > (window_end_min + 45):
            used_poi_ids.discard(poi.id)
            break

        start_t = _minutes_to_time(cursor)
        end_t = _minutes_to_time(cursor + dur)
        cursor += dur

        total_travel_sec += travel_sec
        total_distance_m += distance_m

        stops.append(
            SolvedStop(
                poi_id=poi.id,
                poi_name_snapshot=poi.name,
                category_snapshot=poi.category,
                indoor_outdoor_snap=poi.indoor_outdoor,
                lat_snapshot=poi.lat,
                lon_snapshot=poi.lon,
                position=len(stops),
                start_time_local=start_t,
                end_time_local=end_t,
                travel_from_prev_sec=travel_sec,
                travel_mode_from_prev=eff_mode,
                distance_from_prev_m=distance_m,
                avg_duration_min=dur,
                is_locked=False,
                status="planned",
                opening_hours_raw=poi.opening_hours_raw,
                raw_tags=poi.raw_tags if isinstance(poi.raw_tags, dict) else {},
                score=score,
            )
        )

    return stops, round(total_travel_sec / 60.0, 1), round(total_distance_m / 1000.0, 2)


def recompute_day_items_legs_and_times(
    items: Sequence[Any],
    transport_mode: str,
    pace: str = "balanced",
    start_hour: Optional[int] = None,
    provider: Optional[RoutingProvider] = None,
) -> Tuple[float, float]:
    """
    Recomputes travel_from_prev_sec, travel_mode_from_prev, start_time_local, and end_time_local
    in-place for an ordered list of TripItem ORM objects (used after manual reordering).
    Returns (total_travel_min, total_distance_km).
    """
    if not items:
        return 0.0, 0.0

    cfg = PACE_CONFIG.get(pace, PACE_CONFIG["balanced"])
    window_start = (
        start_hour * 60
        if isinstance(start_hour, int) and 6 <= start_hour <= 14
        else cfg["window_start_min"]
    )
    window_end = cfg["window_end_min"]
    allow_midday_break = (pace != "packed") or (
        window_start < 12 * 60 and window_end > 14 * 60
    )

    cursor = window_start
    lunch_taken = False
    total_sec = 0
    total_dist_m = 0

    for idx, item in enumerate(items):
        item.position = idx
        if idx == 0:
            travel_sec = 0
            dist_m = 0
            eff_mode = "walking" if transport_mode == "mixed" else transport_mode
        else:
            prev = items[idx - 1]
            travel_sec, dist_m, eff_mode, _ = estimate_travel(
                prev.lat_snapshot,
                prev.lon_snapshot,
                item.lat_snapshot,
                item.lon_snapshot,
                transport_mode,
                provider=provider,
            )
            cursor += math.ceil(travel_sec / 60.0)

        if allow_midday_break and not lunch_taken and idx > 0 and cursor >= MIDDAY_TRIGGER_MIN:
            cursor += MIDDAY_BREAK_MIN
            lunch_taken = True

        # Preserve existing visit duration if available, else default 60 min
        if item.start_time_local and item.end_time_local:
            dur = max(
                25,
                min(
                    180,
                    _time_to_minutes(item.end_time_local)
                    - _time_to_minutes(item.start_time_local),
                ),
            )
        else:
            dur = 60

        item.travel_from_prev_sec = travel_sec
        item.travel_mode_from_prev = eff_mode
        item.start_time_local = _minutes_to_time(cursor)
        item.end_time_local = _minutes_to_time(cursor + dur)
        cursor += dur
        total_sec += travel_sec
        total_dist_m += dist_m

    return round(total_sec / 60.0, 1), round(total_dist_m / 1000.0, 2)


def _day_has_locked_items(day: Any) -> bool:
    return any(bool(getattr(it, "is_locked", False)) for it in (getattr(day, "items", None) or []))


def _day_top_indoor_cluster_label(day: Any) -> str:
    items = getattr(day, "items", None) or []
    indoor_cats: Counter[str] = Counter()
    for it in items:
        io = getattr(it, "indoor_outdoor_snap", None) or getattr(it, "indoor_outdoor", "mixed")
        if str(io).lower() == "indoor":
            cat = str(getattr(it, "category_snapshot", None) or getattr(it, "category", "indoor")).lower()
            indoor_cats[cat] += 1
    if indoor_cats:
        top_cat = sorted(indoor_cats.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        pretty = top_cat.replace("_", " ")
        return f"{pretty} cluster"
    return "indoor cluster"


def _format_swap_note(
    adverse_weather: WeatherDay,
    adverse_date: date,
    fair_date: date,
    cluster_desc: str,
) -> str:
    adverse_day_str = adverse_date.strftime("%a")
    fair_day_str = fair_date.strftime("%a")
    if adverse_weather.is_rain_heavy:
        if adverse_weather.precip_prob_pct >= 60:
            prefix = f"Rain likely ({adverse_weather.precip_prob_pct}%) on {adverse_day_str}"
        else:
            prefix = f"Heavy rain ({adverse_weather.precip_mm:.0f}mm) on {adverse_day_str}"
    else:
        prefix = f"Extreme heat ({adverse_weather.temp_max_c:.0f}°C) on {adverse_day_str}"
    return f"{prefix} — moved {cluster_desc} from {fair_day_str} to {adverse_day_str}"


def compute_weather_swap_plan(
    days: Sequence[Any],
    weather_by_date: Dict[date, WeatherDay],
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """
    Aligns indoor-heavier days with adverse weather days (rain_heavy / extreme_heat)
    via optimal pairwise swaps while strictly skipping any day with `is_locked == True` items.

    Works on both `SolvedDay` objects and SQLAlchemy `TripDay` models.
    Returns `(swapped_days_copy_or_mapping, swap_diff_list)`.
    For `SolvedDay` inputs, returns new `SolvedDay` list with day contents swapped across dates.
    For generic/ORM inputs, returns the reordered day-content pairing alongside `swap_diff`.
    """
    n = len(days)
    if n < 2:
        return list(days), []

    # Work on slot descriptors indexed 0..n-1
    ratios = [compute_indoor_ratio(getattr(d, "items", None) or []) for d in days]
    locked = [_day_has_locked_items(d) for d in days]
    dates = [d.trip_date for d in days]
    day_indices = [int(d.day_index) for d in days]

    adverse_positions: List[int] = []
    fair_positions: List[int] = []
    for pos in range(n):
        if locked[pos]:
            continue
        w = weather_by_date.get(dates[pos])
        if w is None:
            continue
        if w.is_rain_heavy or w.is_extreme_heat:
            adverse_positions.append(pos)
        else:
            fair_positions.append(pos)

    swap_diff: List[Dict[str, Any]] = []
    # Track which original content position lands on each date slot
    content_at_slot = list(range(n))
    swap_notes_by_slot: Dict[int, str] = {}
    swapped_from_by_slot: Dict[int, int] = {}

    used_adverse: set[int] = set()
    used_fair: set[int] = set()

    while True:
        best_pair: Optional[Tuple[int, int]] = None
        best_gain = MIN_SWAP_INDOOR_DELTA - 1e-9

        for a_pos in adverse_positions:
            if a_pos in used_adverse:
                continue
            a_ratio = ratios[content_at_slot[a_pos]]
            for f_pos in fair_positions:
                if f_pos in used_fair:
                    continue
                f_ratio = ratios[content_at_slot[f_pos]]
                gain = f_ratio - a_ratio
                if gain > best_gain + 1e-9:
                    best_gain = gain
                    best_pair = (a_pos, f_pos)

        if best_pair is None:
            break

        a_pos, f_pos = best_pair
        used_adverse.add(a_pos)
        used_fair.add(f_pos)

        a_content_orig = content_at_slot[a_pos]
        f_content_orig = content_at_slot[f_pos]
        a_before = ratios[a_content_orig]
        f_before = ratios[f_content_orig]

        # Swap content between adverse slot a_pos and fair slot f_pos
        content_at_slot[a_pos], content_at_slot[f_pos] = f_content_orig, a_content_orig

        adverse_weather = weather_by_date[dates[a_pos]]
        reason = "rain_heavy" if adverse_weather.is_rain_heavy else "extreme_heat"
        cluster_desc = _day_top_indoor_cluster_label(days[f_content_orig])
        note = _format_swap_note(adverse_weather, dates[a_pos], dates[f_pos], cluster_desc)

        a_day_idx = day_indices[a_pos]
        f_day_idx = day_indices[f_pos]

        swap_notes_by_slot[a_pos] = note
        swap_notes_by_slot[f_pos] = note
        swapped_from_by_slot[a_pos] = f_day_idx
        swapped_from_by_slot[f_pos] = a_day_idx

        swap_diff.append(
            {
                "from_day_index": f_day_idx,
                "to_day_index": a_day_idx,
                "from_date": dates[f_pos].isoformat(),
                "to_date": dates[a_pos].isoformat(),
                "reason": reason,
                "before_indoor_ratios": {
                    str(a_day_idx): round(a_before, 3),
                    str(f_day_idx): round(f_before, 3),
                },
                "after_indoor_ratios": {
                    str(a_day_idx): round(f_before, 3),
                    str(f_day_idx): round(a_before, 3),
                },
                "note": note,
            }
        )

    # Build output swapped list for SolvedDay objects cleanly
    swapped_days: List[Any] = []
    for slot_pos in range(n):
        src_pos = content_at_slot[slot_pos]
        target_slot_day = days[slot_pos]
        src_content_day = days[src_pos]

        if isinstance(target_slot_day, SolvedDay) and isinstance(src_content_day, SolvedDay):
            w = weather_by_date.get(target_slot_day.trip_date)
            swapped_days.append(
                SolvedDay(
                    day_index=target_slot_day.day_index,
                    trip_date=target_slot_day.trip_date,
                    cluster_lat=src_content_day.cluster_lat,
                    cluster_lon=src_content_day.cluster_lon,
                    area_label=src_content_day.area_label,
                    indoor_ratio=src_content_day.indoor_ratio,
                    weather_summary_json=(
                        w.to_summary_dict() if w is not None else target_slot_day.weather_summary_json
                    ),
                    items=list(src_content_day.items),
                    total_travel_min=src_content_day.total_travel_min,
                    total_distance_km=src_content_day.total_distance_km,
                    weather_badge=w.weather_badge if w is not None else target_slot_day.weather_badge,
                    swapped_from_day_index=swapped_from_by_slot.get(slot_pos),
                    weather_swap_note=swap_notes_by_slot.get(slot_pos),
                )
            )
        else:
            swapped_days.append(src_content_day)

    return swapped_days, swap_diff


def generate_packing_checklist(
    weather_days: Sequence[WeatherDay],
    outdoor_days: int,
    transport_mode: str,
) -> List[str]:
    """Deterministically builds weather- and mode-aware packing checklist items."""
    items: List[str] = []

    has_rain = any(w.is_rain_heavy or w.precip_prob_pct >= 45 for w in weather_days)
    has_heat = any(w.is_extreme_heat or w.temp_max_c >= 27.0 for w in weather_days)
    has_cold = any(w.temp_min_c <= 10.0 for w in weather_days)
    has_wind = any(w.wind_max_kph >= 30.0 for w in weather_days)

    if has_rain:
        items.append("Compact umbrella & waterproof rain shell")
    if has_heat or outdoor_days > 0:
        items.append("Sunscreen, sunglasses & refillable water bottle")
    if has_cold:
        items.append("Warm layered jacket for cool mornings & evenings")
    if has_wind:
        items.append("Lightweight windbreaker layer")

    norm_mode = (transport_mode or "mixed").lower()
    if norm_mode in {"walking", "mixed"}:
        items.append("Comfortable walking shoes")
    if norm_mode in {"transit", "mixed"}:
        items.append("Local transit pass or contactless payment card")
    if norm_mode == "driving":
        items.append("Driver's license, phone mount & parking app")

    items.append("Offline city map downloaded & portable power bank")
    items.append("Universal travel power adapter")
    return items


def _compute_unoptimized_baseline_km(
    all_stops: Sequence[SolvedStop],
    day_sizes: Sequence[int],
    transport_mode: str,
) -> float:
    """
    Baseline distance if visiting the same selected stops in pure score order
    chunked sequentially into days (no spatial clustering and no TSP ordering).
    """
    ordered = sorted(
        all_stops, key=lambda stop: (-stop.score, stop.poi_name_snapshot)
    )
    total_m = 0
    idx = 0
    for size in day_sizes:
        chunk = ordered[idx : idx + size]
        idx += size
        for i in range(1, len(chunk)):
            _, dist_m, _, _ = estimate_travel(
                chunk[i - 1].lat_snapshot,
                chunk[i - 1].lon_snapshot,
                chunk[i].lat_snapshot,
                chunk[i].lon_snapshot,
                transport_mode,
            )
            total_m += dist_m
    return total_m / 1000.0


def compute_route_efficiency_score(
    optimized_km: float,
    baseline_km: float,
    stop_count: int,
) -> int:
    """Computes a grounded 0-100 route efficiency score vs unoptimized baseline."""
    if stop_count <= 1 or baseline_km <= 0.05:
        return 96
    if optimized_km <= 0.01:
        return 99
    savings_ratio = max(0.0, (baseline_km - optimized_km) / baseline_km)
    # 0% savings -> 55, 50% savings -> 85, >=75% savings -> 98-99
    score = int(round(55.0 + savings_ratio * 60.0))
    return max(0, min(99, score))


def compute_day_metrics_from_orm(day: Any, transport_mode: str) -> Dict[str, Any]:
    """Computes per-day metrics dictionary from a persisted TripDay ORM instance."""
    items = list(getattr(day, "items", None) or [])
    total_sec = 0
    total_dist_m = 0
    for idx, item in enumerate(items):
        if idx > 0:
            prev = items[idx - 1]
            sec, dist_m, _, _ = estimate_travel(
                prev.lat_snapshot,
                prev.lon_snapshot,
                item.lat_snapshot,
                item.lon_snapshot,
                transport_mode,
            )
            total_sec += item.travel_from_prev_sec if item.travel_from_prev_sec is not None else sec
            total_dist_m += dist_m

    w_json = getattr(day, "weather_summary_json", None) or {}
    badge = w_json.get("weather_badge") or ""
    if not badge and w_json:
        if w_json.get("is_rain_heavy"):
            badge = f"Rain likely ({w_json.get('precip_prob_pct', 70)}%)"
        elif w_json.get("is_extreme_heat"):
            badge = f"Extreme heat ({w_json.get('temp_max_c', 35)}°C)"
        elif w_json.get("temp_max_c") is not None:
            badge = f"{w_json.get('condition_label', 'Fair')} ({w_json.get('temp_max_c')}°C)"

    ratio = (
        float(day.indoor_ratio)
        if getattr(day, "indoor_ratio", None) is not None
        else compute_indoor_ratio(items)
    )

    return {
        "total_travel_min": round(total_sec / 60.0, 1),
        "total_distance_km": round(total_dist_m / 1000.0, 2),
        "indoor_ratio": round(ratio, 3),
        "stop_count": len(items),
        "area_label": day.area_label or f"Day {day.day_index + 1}",
        "weather_badge": badge,
    }


def compute_trip_metrics_from_orm(trip: Any) -> Dict[str, Any]:
    """Computes trip-level summary metrics deterministically from a persisted Trip ORM instance."""
    days = list(getattr(trip, "days", None) or [])
    transport_mode = getattr(trip, "transport_mode", "mixed") or "mixed"
    total_dist_km = 0.0
    total_travel_min = 0.0
    outdoor_days = 0
    indoor_days = 0
    total_stops = 0

    all_items: List[Any] = []
    day_sizes: List[int] = []

    for d in days:
        dm = compute_day_metrics_from_orm(d, transport_mode)
        total_dist_km += dm["total_distance_km"]
        total_travel_min += dm["total_travel_min"]
        total_stops += dm["stop_count"]
        if dm["indoor_ratio"] >= 0.5:
            indoor_days += 1
        else:
            outdoor_days += 1
        d_items = list(getattr(d, "items", None) or [])
        all_items.extend(d_items)
        day_sizes.append(len(d_items))

    # Compare against alphabetical/unclustered baseline order if not stored in preferences
    prefs = getattr(trip, "preferences", None) or {}
    stored_eff = prefs.get("_route_efficiency_score")
    if isinstance(stored_eff, int) and 0 <= stored_eff <= 100:
        eff_score = stored_eff
    else:
        # Compute deterministic baseline by sorting stops by name (proxy for unclustered order)
        baseline_sorted = sorted(all_items, key=lambda it: (it.poi_name_snapshot, str(it.id)))
        baseline_m = 0
        idx = 0
        for sz in day_sizes:
            chunk = baseline_sorted[idx : idx + sz]
            idx += sz
            for i in range(1, len(chunk)):
                _, dm, _, _ = estimate_travel(
                    chunk[i - 1].lat_snapshot,
                    chunk[i - 1].lon_snapshot,
                    chunk[i].lat_snapshot,
                    chunk[i].lon_snapshot,
                    transport_mode,
                )
                baseline_m += dm
        eff_score = compute_route_efficiency_score(
            total_dist_km, baseline_m / 1000.0, total_stops
        )

    packing_labels = [
        c.label
        for c in (getattr(trip, "checklist_items", None) or [])
        if getattr(c, "source", "") == "weather_auto"
    ]

    return {
        "route_efficiency_score": eff_score,
        "total_distance_km": round(total_dist_km, 2),
        "total_travel_min": round(total_travel_min, 1),
        "outdoor_days": outdoor_days,
        "indoor_days": indoor_days,
        "total_stops": total_stops,
        "packing_checklist": packing_labels,
    }


def solve_itinerary(
    destination: Destination,
    pois: Sequence[POI],
    start_date: date,
    end_date: date,
    pace: str = "balanced",
    transport_mode: str = "mixed",
    preferences: Optional[Dict[str, Any]] = None,
    weather_by_date: Optional[Dict[date, WeatherDay]] = None,
    seed: Optional[int] = None,
    apply_weather_swaps: bool = True,
    routing_provider: Optional[RoutingProvider] = None,
) -> SolvedTrip:
    """
    Runs the full deterministic Dayfold solver pipeline (zero LLM calls).
    Identical inputs produce byte-identical stop ordering, timestamps, and metrics.
    """
    if end_date < start_date:
        raise ValueError("end_date must be >= start_date")

    num_days = (end_date - start_date).days + 1
    if num_days < 1 or num_days > MAX_TRIP_DAYS:
        raise ValueError(f"Trip duration must be between 1 and {MAX_TRIP_DAYS} days.")

    norm_pace = (pace or "balanced").strip().lower()
    if norm_pace not in PACE_CONFIG:
        raise ValueError(f"Unsupported pace '{pace}'. Must be relaxed, balanced, or packed.")

    norm_mode = (transport_mode or "mixed").strip().lower()
    if norm_mode not in {"walking", "transit", "driving", "mixed"}:
        raise ValueError(f"Unsupported transport_mode '{transport_mode}'.")

    prefs = dict(preferences or {})
    weather_map = dict(weather_by_date or {})

    cfg = PACE_CONFIG[norm_pace]
    stops_per_day = cfg["stops_per_day"]
    window_start_min = cfg["window_start_min"]
    window_end_min = cfg["window_end_min"]

    custom_start_hour = prefs.get("start_hour")
    if isinstance(custom_start_hour, int) and 6 <= custom_start_hour <= 14:
        shift = custom_start_hour * 60 - window_start_min
        window_start_min = custom_start_hour * 60
        window_end_min = min(22 * 60, max(window_start_min + 240, window_end_min + shift))

    # 1. Filter, deduplicate (<= 60m or identical name), and score POIs
    scored_pois = _filter_dedup_and_score_pois(pois, prefs, seed)
    if not scored_pois:
        raise ValueError(f"No active POIs available for destination '{destination.slug}'.")

    interests = {str(c).strip().lower() for c in (prefs.get("interests") or []) if c}
    target_total = num_days * stops_per_day
    buffer_count = min(max(6, num_days * 2), 20)
    selected, standby_pool = _select_diverse_pool(
        scored_pois, target_total, buffer_count, interests
    )

    # 2. Spatial day clustering (balanced k-medoids / regret assignment)
    clusters = _cluster_pois_into_days(selected, num_days, destination)

    mem_cache: MemoryMatrixCache = {}
    used_poi_ids: set[UUID] = {poi.id for cluster in clusters for poi, _ in cluster}

    # 3. Intra-day routing + time-window scheduling
    pre_swap_days: List[SolvedDay] = []
    day_sizes: List[int] = []
    all_solved_stops: List[SolvedStop] = []

    for day_idx in range(num_days):
        trip_d = start_date + timedelta(days=day_idx)
        cluster = clusters[day_idx]
        area_label = _compute_area_label(cluster, day_idx + 1)
        ordered = _optimize_day_route(cluster, norm_mode, mem_cache, routing_provider)

        stops, total_travel_min, total_dist_km = _schedule_day_stops(
            ordered_pois=ordered,
            trip_date=trip_d,
            pace=norm_pace,
            transport_mode=norm_mode,
            window_start_min=window_start_min,
            window_end_min=window_end_min,
            standby_pool=standby_pool,
            used_poi_ids=used_poi_ids,
            mem_cache=mem_cache,
            provider=routing_provider,
        )

        all_solved_stops.extend(stops)
        day_sizes.append(len(stops))

        if stops:
            cluster_lat = round(sum(s.lat_snapshot for s in stops) / len(stops), 6)
            cluster_lon = round(sum(s.lon_snapshot for s in stops) / len(stops), 6)
        else:
            cluster_lat = destination.center_lat
            cluster_lon = destination.center_lon

        indoor_ratio = compute_indoor_ratio(stops)
        w = weather_map.get(trip_d)
        weather_summary = w.to_summary_dict() if w is not None else {}
        weather_badge = w.weather_badge if w is not None else ""

        pre_swap_days.append(
            SolvedDay(
                day_index=day_idx,
                trip_date=trip_d,
                cluster_lat=cluster_lat,
                cluster_lon=cluster_lon,
                area_label=area_label,
                indoor_ratio=indoor_ratio,
                weather_summary_json=weather_summary,
                items=stops,
                total_travel_min=total_travel_min,
                total_distance_km=total_dist_km,
                weather_badge=weather_badge,
            )
        )

    # 4. Weather-aware day alignment & swap diff
    swapped_days, swap_diff = compute_weather_swap_plan(pre_swap_days, weather_map)
    active_days = swapped_days if apply_weather_swaps else pre_swap_days

    # 5. Trip-level metrics & deterministic packing checklist
    optimized_km = round(sum(d.total_distance_km for d in active_days), 2)
    total_travel_min = round(sum(d.total_travel_min for d in active_days), 1)
    baseline_km = _compute_unoptimized_baseline_km(
        all_solved_stops, day_sizes, norm_mode
    )
    total_stops = sum(len(d.items) for d in active_days)
    route_efficiency_score = compute_route_efficiency_score(
        optimized_km, baseline_km, total_stops
    )

    outdoor_days = sum(1 for d in active_days if d.indoor_ratio < 0.5)
    indoor_days = sum(1 for d in active_days if d.indoor_ratio >= 0.5)

    weather_list = [weather_map[d.trip_date] for d in active_days if d.trip_date in weather_map]
    packing_checklist = generate_packing_checklist(
        weather_list, outdoor_days, norm_mode
    )

    metrics = {
        "route_efficiency_score": route_efficiency_score,
        "total_distance_km": optimized_km,
        "total_travel_min": total_travel_min,
        "outdoor_days": outdoor_days,
        "indoor_days": indoor_days,
        "total_stops": total_stops,
        "packing_checklist": packing_checklist,
    }

    return SolvedTrip(
        solver_version=SOLVER_VERSION,
        days=active_days,
        swap_diff=swap_diff,
        metrics=metrics,
        packing_checklist=packing_checklist,
    )

"""Weather service with Open-Meteo 16-day forecast, DB caching, and seasonal baselines."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional
from zoneinfo import ZoneInfo

import requests
from sqlalchemy.orm import Session

from app.models.spatial import Destination, WeatherSnapshot

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT = 8

LIVE_FORECAST_HORIZON_DAYS = 15  # today .. today + 15 inclusive (16 days total)
LIVE_CACHE_TTL = timedelta(hours=6)
BASELINE_CACHE_TTL = timedelta(days=30)

OPEN_METEO_DAILY_FIELDS = (
    "temperature_2m_max,"
    "temperature_2m_min,"
    "precipitation_sum,"
    "precipitation_probability_max,"
    "weather_code,"
    "wind_speed_10m_max"
)

WeatherFetcher = Callable[[str, Dict[str, Any], int], Dict[str, Any]]

# WMO weather interpretation codes -> short human-readable condition label
WMO_CODE_LABELS: Dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Light rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Freezing rain",
    67: "Heavy freezing rain",
    71: "Light snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Light showers",
    81: "Moderate showers",
    82: "Violent showers",
    85: "Light snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Severe thunderstorm",
}


def compute_weather_flags(
    temp_max_c: Optional[float],
    precip_mm: Optional[float],
    precip_prob_pct: Optional[int],
) -> tuple[bool, bool]:
    """Deterministically computes (is_rain_heavy, is_extreme_heat) flags."""
    prob = int(precip_prob_pct) if precip_prob_pct is not None else 0
    mm = float(precip_mm) if precip_mm is not None else 0.0
    tmax = float(temp_max_c) if temp_max_c is not None else 0.0

    is_rain_heavy = (prob >= 60) or (mm >= 5.0)
    is_extreme_heat = tmax >= 34.0
    return is_rain_heavy, is_extreme_heat


@dataclass(frozen=True)
class WeatherDay:
    """Normalized daily weather record used by the solver and API."""

    forecast_date: date
    temp_max_c: float
    temp_min_c: float
    precip_mm: float
    precip_prob_pct: int
    weather_code: Optional[int]
    wind_max_kph: float
    is_rain_heavy: bool
    is_extreme_heat: bool
    is_seasonal_baseline: bool

    @property
    def condition_label(self) -> str:
        if self.is_seasonal_baseline:
            return "Seasonal baseline"
        if self.weather_code is not None and self.weather_code in WMO_CODE_LABELS:
            return WMO_CODE_LABELS[self.weather_code]
        if self.is_rain_heavy:
            return "Rain likely"
        if self.is_extreme_heat:
            return "Extreme heat"
        return "Fair"

    @property
    def weather_badge(self) -> str:
        if self.is_rain_heavy:
            if self.precip_prob_pct >= 60:
                return f"Rain likely ({self.precip_prob_pct}%)"
            return f"Heavy rain ({self.precip_mm:.0f}mm)"
        if self.is_extreme_heat:
            return f"Extreme heat ({self.temp_max_c:.0f}°C)"
        if self.is_seasonal_baseline:
            return f"Seasonal est. ({self.temp_max_c:.0f}°C)"
        return f"{self.condition_label} ({self.temp_max_c:.0f}°C)"

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "forecast_date": self.forecast_date.isoformat(),
            "temp_max_c": round(self.temp_max_c, 1),
            "temp_min_c": round(self.temp_min_c, 1),
            "precip_mm": round(self.precip_mm, 1),
            "precip_prob_pct": int(self.precip_prob_pct),
            "weather_code": self.weather_code,
            "wind_max_kph": round(self.wind_max_kph, 1),
            "is_rain_heavy": self.is_rain_heavy,
            "is_extreme_heat": self.is_extreme_heat,
            "is_seasonal_baseline": self.is_seasonal_baseline,
            "condition_label": self.condition_label,
            "weather_badge": self.weather_badge,
        }


def _to_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _destination_today(tz_name: str, now_utc: datetime) -> date:
    try:
        return now_utc.astimezone(ZoneInfo(tz_name)).date()
    except Exception:
        return now_utc.date()


def generate_seasonal_baseline(
    lat: float,
    lon: float,
    target_date: date,
) -> WeatherDay:
    """
    Deterministic hemisphere- and latitude-aware monthly seasonal weather baseline.
    Never makes network calls; guarantees trip creation works offline or far in advance.
    """
    abs_lat = min(abs(lat), 70.0)
    # Peak warmth in July for Northern Hemisphere, January for Southern Hemisphere
    peak_month = 7 if lat >= 0 else 1
    month = target_date.month
    # Seasonal cosine wave in [-1, +1]: +1 at peak summer, -1 at deep winter
    seasonal_phase = math.cos(2.0 * math.pi * (month - peak_month) / 12.0)

    # Mean annual temperature declines smoothly with latitude
    annual_mean_c = 28.5 - 0.37 * abs_lat
    # Seasonal swing grows with latitude (minimal near equator, larger in temperate zones)
    seasonal_amp_c = min(13.5, 1.8 + 0.21 * abs_lat)
    # Slight day-of-month smoothing (deterministic, tiny)
    diurnal_spread_c = 7.0 if abs_lat < 30.0 else 8.0

    mean_temp_c = annual_mean_c + seasonal_amp_c * seasonal_phase
    temp_max_c = round(mean_temp_c + diurnal_spread_c / 2.0, 1)
    temp_min_c = round(mean_temp_c - diurnal_spread_c / 2.0, 1)

    # Latitude-aware precipitation profile (temperate oceanic winters / tropical summers wetter)
    if abs_lat < 20.0:
        # Tropical: wetter in warm season
        precip_prob = int(round(35 + 15 * max(0.0, seasonal_phase)))
        precip_mm = round(2.4 + 1.8 * max(0.0, seasonal_phase), 1)
    elif abs_lat < 45.0:
        # Subtropical / Mediterranean / warm temperate
        precip_prob = int(round(28 - 8 * seasonal_phase))
        precip_mm = round(max(0.4, 1.6 - 0.7 * seasonal_phase), 1)
    else:
        # Cool temperate / oceanic (e.g., London, Paris)
        precip_prob = int(round(42 - 10 * seasonal_phase))
        precip_mm = round(max(0.8, 2.5 - 0.9 * seasonal_phase), 1)

    # Mild deterministic longitude modulation (coastal vs continental, bounded small)
    lon_mod = math.sin(math.radians(lon)) * 1.5
    wind_max_kph = round(max(8.0, 14.0 + 0.12 * abs_lat + lon_mod), 1)

    is_rain_heavy, is_extreme_heat = compute_weather_flags(
        temp_max_c, precip_mm, precip_prob
    )

    return WeatherDay(
        forecast_date=target_date,
        temp_max_c=temp_max_c,
        temp_min_c=temp_min_c,
        precip_mm=precip_mm,
        precip_prob_pct=precip_prob,
        weather_code=None,
        wind_max_kph=wind_max_kph,
        is_rain_heavy=is_rain_heavy,
        is_extreme_heat=is_extreme_heat,
        is_seasonal_baseline=True,
    )


def _snapshot_to_weather_day(snap: WeatherSnapshot) -> WeatherDay:
    tmax = float(snap.temp_max_c) if snap.temp_max_c is not None else 20.0
    tmin = float(snap.temp_min_c) if snap.temp_min_c is not None else 12.0
    pmm = float(snap.precip_mm) if snap.precip_mm is not None else 0.0
    pprob = int(snap.precip_prob_pct) if snap.precip_prob_pct is not None else 0
    wind = float(snap.wind_max_kph) if snap.wind_max_kph is not None else 12.0
    is_rain_heavy, is_extreme_heat = compute_weather_flags(tmax, pmm, pprob)
    return WeatherDay(
        forecast_date=snap.forecast_date,
        temp_max_c=tmax,
        temp_min_c=tmin,
        precip_mm=pmm,
        precip_prob_pct=pprob,
        weather_code=snap.weather_code,
        wind_max_kph=wind,
        is_rain_heavy=bool(snap.is_rain_heavy or is_rain_heavy),
        is_extreme_heat=bool(snap.is_extreme_heat or is_extreme_heat),
        is_seasonal_baseline=bool(snap.is_seasonal_baseline),
    )


def _default_http_fetcher(url: str, params: Dict[str, Any], timeout: int) -> Dict[str, Any]:
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _parse_open_meteo_daily(payload: Dict[str, Any]) -> Dict[date, WeatherDay]:
    daily = payload.get("daily") or {}
    times = daily.get("time") or []
    tmax_list = daily.get("temperature_2m_max") or []
    tmin_list = daily.get("temperature_2m_min") or []
    pmm_list = daily.get("precipitation_sum") or []
    pprob_list = daily.get("precipitation_probability_max") or []
    wcode_list = daily.get("weather_code") or []
    wind_list = daily.get("wind_speed_10m_max") or []

    parsed: Dict[date, WeatherDay] = {}
    for idx, raw_day in enumerate(times):
        try:
            d = date.fromisoformat(str(raw_day)[:10])
        except ValueError:
            continue

        def _at(seq: list, default: Any) -> Any:
            if idx < len(seq) and seq[idx] is not None:
                return seq[idx]
            return default

        tmax = float(_at(tmax_list, 20.0))
        tmin = float(_at(tmin_list, tmax - 7.0))
        pmm = float(_at(pmm_list, 0.0))
        pprob = int(round(float(_at(pprob_list, 0))))
        raw_code = _at(wcode_list, None)
        wcode = int(raw_code) if raw_code is not None else None
        wind = float(_at(wind_list, 12.0))

        is_rain_heavy, is_extreme_heat = compute_weather_flags(tmax, pmm, pprob)
        parsed[d] = WeatherDay(
            forecast_date=d,
            temp_max_c=round(tmax, 1),
            temp_min_c=round(tmin, 1),
            precip_mm=round(pmm, 1),
            precip_prob_pct=pprob,
            weather_code=wcode,
            wind_max_kph=round(wind, 1),
            is_rain_heavy=is_rain_heavy,
            is_extreme_heat=is_extreme_heat,
            is_seasonal_baseline=False,
        )
    return parsed


def _upsert_weather_snapshot(
    db: Session,
    destination: Destination,
    day: WeatherDay,
    now_utc: datetime,
) -> None:
    ttl = BASELINE_CACHE_TTL if day.is_seasonal_baseline else LIVE_CACHE_TTL
    expires_at = now_utc + ttl

    existing = (
        db.query(WeatherSnapshot)
        .filter(
            WeatherSnapshot.destination_id == destination.id,
            WeatherSnapshot.forecast_date == day.forecast_date,
        )
        .first()
    )
    if existing is None:
        snap = WeatherSnapshot(
            destination_id=destination.id,
            forecast_date=day.forecast_date,
            temp_max_c=day.temp_max_c,
            temp_min_c=day.temp_min_c,
            precip_mm=day.precip_mm,
            precip_prob_pct=day.precip_prob_pct,
            weather_code=day.weather_code,
            wind_max_kph=day.wind_max_kph,
            is_rain_heavy=day.is_rain_heavy,
            is_extreme_heat=day.is_extreme_heat,
            is_seasonal_baseline=day.is_seasonal_baseline,
            fetched_at=now_utc,
            expires_at=expires_at,
        )
        db.add(snap)
    else:
        existing.temp_max_c = day.temp_max_c
        existing.temp_min_c = day.temp_min_c
        existing.precip_mm = day.precip_mm
        existing.precip_prob_pct = day.precip_prob_pct
        existing.weather_code = day.weather_code
        existing.wind_max_kph = day.wind_max_kph
        existing.is_rain_heavy = day.is_rain_heavy
        existing.is_extreme_heat = day.is_extreme_heat
        existing.is_seasonal_baseline = day.is_seasonal_baseline
        existing.fetched_at = now_utc
        existing.expires_at = expires_at


def get_destination_weather(
    db: Session,
    destination: Destination,
    start_date: date,
    end_date: date,
    *,
    fetcher: Optional[WeatherFetcher] = None,
    offline_only: bool = False,
    today: Optional[date] = None,
    now: Optional[datetime] = None,
    force_refresh: bool = False,
) -> Dict[date, WeatherDay]:
    """
    Returns DB-cached daily weather for [start_date, end_date] inclusive.

    - Live forecast dates (<= today + 15 days) are fetched from Open-Meteo and cached for 6h.
    - Dates beyond the 16-day horizon (or when Open-Meteo is unreachable / offline_only=True)
      fall back to a deterministic hemisphere- and latitude-aware seasonal baseline cached for 30d.
    """
    if end_date < start_date:
        raise ValueError("end_date must be >= start_date")

    now_utc = _to_utc(now) or datetime.now(timezone.utc)
    ref_today = today or _destination_today(destination.timezone, now_utc)
    live_cutoff = ref_today + timedelta(days=LIVE_FORECAST_HORIZON_DAYS)

    requested_dates = [
        start_date + timedelta(days=offset)
        for offset in range((end_date - start_date).days + 1)
    ]

    cached_rows = (
        db.query(WeatherSnapshot)
        .filter(
            WeatherSnapshot.destination_id == destination.id,
            WeatherSnapshot.forecast_date >= start_date,
            WeatherSnapshot.forecast_date <= end_date,
        )
        .all()
    )
    cached_by_date: Dict[date, WeatherSnapshot] = {
        row.forecast_date: row for row in cached_rows
    }

    result: Dict[date, WeatherDay] = {}
    dates_needing_live: list[date] = []
    dates_needing_baseline: list[date] = []

    for target_d in requested_dates:
        snap = cached_by_date.get(target_d)
        in_live_window = ref_today <= target_d <= live_cutoff
        is_fresh = False

        if snap is not None and not force_refresh:
            exp = _to_utc(snap.expires_at)
            if exp is not None and exp > now_utc:
                # If a baseline snapshot is now inside the live window and we're online,
                # try upgrading it to a live forecast unless fetched within live TTL.
                if snap.is_seasonal_baseline and in_live_window and not offline_only:
                    fetched = _to_utc(snap.fetched_at)
                    is_fresh = fetched is not None and (fetched + LIVE_CACHE_TTL) > now_utc
                else:
                    is_fresh = True

        if is_fresh and snap is not None:
            result[target_d] = _snapshot_to_weather_day(snap)
        elif in_live_window and not offline_only:
            dates_needing_live.append(target_d)
        else:
            dates_needing_baseline.append(target_d)

    live_data: Dict[date, WeatherDay] = {}
    if dates_needing_live:
        http_fetch = fetcher or _default_http_fetcher
        params = {
            "latitude": destination.center_lat,
            "longitude": destination.center_lon,
            "daily": OPEN_METEO_DAILY_FIELDS,
            "timezone": destination.timezone,
            "forecast_days": 16,
        }
        try:
            payload = http_fetch(FORECAST_URL, params, REQUEST_TIMEOUT)
            live_data = _parse_open_meteo_daily(payload)
        except Exception:
            live_data = {}

    did_write = False
    for target_d in dates_needing_live:
        if target_d in live_data:
            day_weather = live_data[target_d]
        else:
            day_weather = generate_seasonal_baseline(
                destination.center_lat, destination.center_lon, target_d
            )
        _upsert_weather_snapshot(db, destination, day_weather, now_utc)
        result[target_d] = day_weather
        did_write = True

    for target_d in dates_needing_baseline:
        day_weather = generate_seasonal_baseline(
            destination.center_lat, destination.center_lon, target_d
        )
        _upsert_weather_snapshot(db, destination, day_weather, now_utc)
        result[target_d] = day_weather
        did_write = True

    if did_write:
        db.flush()

    return {d: result[d] for d in requested_dates}


# --- Backwards-compatible legacy helpers ---

def _format_weather_summary(city: str, avg_temp: float, avg_rain: float) -> str:
    summary = f"Typical weather for {city} currently:\n"
    summary += f"- Average High Temp: {avg_temp:.1f}°C\n"
    summary += f"- Rain Probability: {avg_rain:.1f}%\n"

    if avg_rain > 40:
        summary += "Warning: High chance of rain. Suggest indoor activities and packing waterproof gear."
    else:
        summary += "Conditions: Likely dry and good for outdoor sightseeing."

    return summary


def get_structured_weather(city: str) -> Dict[str, Any]:
    """Fetches real-time weather averages and 3-day forecast from Open-Meteo API."""
    try:
        geo_response = requests.get(
            GEOCODING_URL,
            params={
                "name": city,
                "count": 1,
                "language": "en",
                "format": "json",
            },
            timeout=REQUEST_TIMEOUT,
        )
        geo_response.raise_for_status()
        geo_res = geo_response.json()

        results = geo_res.get("results")
        if not results:
            return {"available": False, "summary": "Weather data unavailable for this location."}

        first_match = results[0]
        lat = first_match["latitude"]
        lon = first_match["longitude"]
        resolved_name = f"{first_match.get('name', city)}, {first_match.get('country', '')}".strip(", ")

        weather_response = requests.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "temperature_2m_max,precipitation_probability_max",
                "forecast_days": 3,
            },
            timeout=REQUEST_TIMEOUT,
        )
        weather_response.raise_for_status()
        weather_res = weather_response.json()
        daily = weather_res.get("daily", {})

        temps = daily.get("temperature_2m_max")
        rain_probs = daily.get("precipitation_probability_max")

        if not daily or not temps or not rain_probs:
            return {"available": False, "summary": "Weather forecast data currently unavailable."}

        avg_temp = sum(temps) / len(temps)
        avg_rain = sum(rain_probs) / len(rain_probs)
        summary = _format_weather_summary(city, avg_temp, avg_rain)

        return {
            "available": True,
            "resolved_name": resolved_name,
            "latitude": lat,
            "longitude": lon,
            "avg_temp": round(avg_temp, 1),
            "rain_probability": round(avg_rain, 1),
            "summary": summary,
        }
    except Exception as e:
        return {"available": False, "summary": f"Weather service unavailable: {str(e)}"}


def get_weather_data(city: str) -> str:
    """Returns a formatted 3-day weather summary for the given city."""
    return get_structured_weather(city)["summary"]

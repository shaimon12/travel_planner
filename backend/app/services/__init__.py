"""Services package for deterministic planning, weather, routing, and export utilities."""
from app.services.calendar_export import build_trip_ics
from app.services.flight_search import search_flights
from app.services.opening_hours import is_poi_open_on, parse_opening_hours
from app.services.routing import estimate_travel, get_or_cache_matrix_leg, haversine_km
from app.services.solver import (
    SOLVER_VERSION,
    compute_weather_swap_plan,
    solve_itinerary,
)
from app.services.weather import (
    WeatherDay,
    generate_seasonal_baseline,
    get_destination_weather,
    get_structured_weather,
    get_weather_data,
)

__all__ = [
    "SOLVER_VERSION",
    "WeatherDay",
    "build_trip_ics",
    "compute_weather_swap_plan",
    "estimate_travel",
    "generate_seasonal_baseline",
    "get_destination_weather",
    "get_or_cache_matrix_leg",
    "get_structured_weather",
    "get_weather_data",
    "haversine_km",
    "is_poi_open_on",
    "parse_opening_hours",
    "search_flights",
    "solve_itinerary",
]

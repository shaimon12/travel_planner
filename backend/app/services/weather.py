import requests
from typing import Dict, Any

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT = 8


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

"""Time of the order and Beirut weather (Open-Meteo, free, no API key).

Only the restaurant's coordinates are sent to the weather service, never any guest data.
When the service cannot be reached, the monthly average temperature is used instead.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

LAT, LON = 33.89, 35.50  # Beirut
TZ = "Asia/Beirut"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEOUT = 5.0
CACHE_SECONDS = 15 * 60

# Average daytime temperature in Beirut per month, used when the weather service is offline
MONTHLY_TEMP = {1: 15, 2: 15, 3: 17, 4: 20, 5: 23, 6: 26, 7: 28, 8: 29, 9: 28, 10: 25, 11: 21, 12: 17}
CONDITIONS = ["clear", "cloudy", "rain"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ICONS = {"clear": "☀️", "cloudy": "⛅", "rain": "🌧️"}


def daypart_for(hour: int) -> str:
    if hour < 11:
        return "breakfast"
    if hour < 17:
        return "lunch"
    return "dinner"


def temp_band_for(temp_c: float) -> str:
    if temp_c >= 28:
        return "hot"
    if temp_c >= 22:
        return "warm"
    if temp_c >= 16:
        return "mild"
    return "cold"


def condition_for(weather_code: int | float | None, precipitation: float | None = 0.0) -> str:
    """Map a WMO weather code (and rainfall in mm) to clear, cloudy or rain."""
    code = int(weather_code or 0)
    if (precipitation or 0) >= 0.2 or 51 <= code <= 67 or 80 <= code <= 82 or code >= 95:
        return "rain"
    if code in (2, 3, 45, 48):
        return "cloudy"
    return "clear"


@dataclass(frozen=True)
class Context:
    """When the order happens and in what weather."""

    timestamp: datetime
    temp_c: float
    condition: str  # clear | cloudy | rain
    source: str = "live"  # live | simulated | fallback

    @property
    def hour(self) -> int:
        return self.timestamp.hour

    @property
    def daypart(self) -> str:
        return daypart_for(self.hour)

    @property
    def weekday(self) -> str:
        return WEEKDAYS[self.timestamp.weekday()]

    @property
    def is_weekend(self) -> bool:
        """Friday evening, Saturday and Sunday."""
        day = self.timestamp.weekday()
        return day >= 5 or (day == 4 and self.hour >= 17)

    @property
    def temp_band(self) -> str:
        return temp_band_for(self.temp_c)

    @property
    def is_rain(self) -> bool:
        return self.condition == "rain"

    @property
    def label(self) -> str:
        weekend = " · weekend" if self.is_weekend else ""
        return (
            f"{ICONS.get(self.condition, '')} {self.temp_c:.0f}°C {self.temp_band}, {self.condition} · "
            f"{self.weekday[:3]} {self.timestamp:%H:%M} · {self.daypart}{weekend}"
        )


def _get_json(url: str, params: dict, timeout: float = TIMEOUT) -> dict:
    full = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(full, headers={"User-Agent": "restaurant-food-recommender/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fallback_context(now: datetime | None = None) -> Context:
    now = now or datetime.now()
    return Context(timestamp=now, temp_c=float(MONTHLY_TEMP[now.month]), condition="clear", source="fallback")


def simulated_context(hour: int, temp_c: float, condition: str, weekday: str | None = None, minute: int = 0) -> Context:
    """A chosen scenario for demos and tests, for example a rainy Friday evening."""
    now = datetime.now()
    day = now.date()
    if weekday:
        day = day + timedelta(days=(WEEKDAYS.index(weekday) - now.weekday()) % 7)
    timestamp = datetime(day.year, day.month, day.day, hour, minute)
    return Context(timestamp=timestamp, temp_c=float(temp_c), condition=condition, source="simulated")


_cache: dict[str, tuple[float, Context]] = {}


def _fetch_current() -> Context | None:
    try:
        data = _get_json(
            FORECAST_URL,
            {"latitude": LAT, "longitude": LON, "current": "temperature_2m,precipitation,weather_code", "timezone": TZ},
        )
    except Exception:  # network errors, timeouts, unexpected answers: use the fallback
        return None
    current = data["current"]
    return Context(
        timestamp=datetime.now(),
        temp_c=float(current["temperature_2m"]),
        condition=condition_for(current.get("weather_code"), current.get("precipitation")),
    )


def live_context() -> Context:
    """Real clock and current Beirut weather (cached for 15 minutes)."""
    hit = _cache.get("current")
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        weather = hit[1]
    else:
        weather = _fetch_current()
        if weather is None:
            return fallback_context()
        _cache["current"] = (time.time(), weather)
    return replace(weather, timestamp=datetime.now())


def fetch_history(start: str, end: str, chunk_days: int = 60) -> list[dict] | None:
    """Hourly weather history for Beirut, downloaded in chunks (used by data/generate.py)."""
    rows: list[dict] = []
    day = datetime.fromisoformat(start).date()
    last = datetime.fromisoformat(end).date()
    try:
        while day <= last:
            stop = min(day + timedelta(days=chunk_days - 1), last)
            hourly = _get_json(
                ARCHIVE_URL,
                {
                    "latitude": LAT,
                    "longitude": LON,
                    "start_date": day.isoformat(),
                    "end_date": stop.isoformat(),
                    "hourly": "temperature_2m,precipitation,weather_code",
                    "timezone": TZ,
                },
                timeout=60,
            )["hourly"]
            rows += [
                {"time": t, "temp_c": hourly["temperature_2m"][i], "precipitation": hourly["precipitation"][i],
                 "weather_code": hourly["weather_code"][i]}
                for i, t in enumerate(hourly["time"])
                if hourly["temperature_2m"][i] is not None
            ]
            day = stop + timedelta(days=1)
    except Exception:  # generate.py then uses its seasonal model
        return None
    return rows

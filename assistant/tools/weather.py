"""Погода через Open-Meteo: бесплатно, без ключа, есть русский геокодинг."""
from __future__ import annotations

import datetime as dt

import requests

from ..textutil import plural, signed

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
UA = {"User-Agent": "RP4SMART voice assistant"}

_ALIASES = {
    "минске": "Минск",
    "питер": "Санкт-Петербург", "питере": "Санкт-Петербург", "спб": "Санкт-Петербург",
    "петербург": "Санкт-Петербург", "петербурге": "Санкт-Петербург",
    "мск": "Москва", "екб": "Екатеринбург", "нижний": "Нижний Новгород", "нижнем": "Нижний Новгород",
    "нижнем новгороде": "Нижний Новгород", "новгороде": "Великий Новгород", "ростове": "Ростов-на-Дону",
}

WMO = {
    0: "ясно", 1: "преимущественно ясно", 2: "переменная облачность", 3: "пасмурно",
    45: "туман", 48: "туман с изморозью", 51: "лёгкая морось", 53: "морось", 55: "сильная морось",
    56: "ледяная морось", 57: "сильная ледяная морось", 61: "небольшой дождь", 63: "дождь",
    65: "сильный дождь", 66: "ледяной дождь", 67: "сильный ледяной дождь", 71: "небольшой снег",
    73: "снег", 75: "сильный снегопад", 77: "снежная крупа", 80: "кратковременный дождь",
    81: "ливень", 82: "сильный ливень", 85: "снегопад", 86: "сильный снегопад",
    95: "гроза", 96: "гроза с градом", 99: "сильная гроза с градом",
}
_RAINY = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}
_SNOWY = {71, 73, 75, 77, 85, 86}


def _name_candidates(city: str) -> list[str]:
    """Город приходит в предложном падеже («в казани»): пробуем вернуть именительный."""
    c = city.strip().lower()
    if c in _ALIASES:
        return [_ALIASES[c]]
    cands = [c]
    for suffix, repl in (("ске", "ск"), ("ве", "ва"), ("не", "на"), ("ле", "ль"), ("е", "а"), ("е", ""),
                         ("и", "ь"), ("и", "а"), ("и", "я"), ("ах", "ы"), ("ях", "и"), ("у", "а")):
        if c.endswith(suffix):
            cands.append(c[: -len(suffix)] + repl)
    seen, out = set(), []
    for x in cands:
        if x not in seen:
            seen.add(x)
            out.append(x.title() if "-" not in x else "-".join(p.capitalize() for p in x.split("-")))
    return out


def geocode(city: str, store) -> dict | None:
    key = f"geo:{city.lower()}"
    cached = store.kv_get(key)
    if cached is not None:
        return cached or None
    for name in _name_candidates(city):
        r = requests.get(GEO_URL, params={"name": name, "count": 1, "language": "ru"}, headers=UA, timeout=8)
        r.raise_for_status()
        results = r.json().get("results") or []
        if results:
            g = results[0]
            place = {"name": g["name"], "lat": g["latitude"], "lon": g["longitude"], "tz": g.get("timezone", "auto")}
            store.kv_put(key, place)  # координаты не меняются — храним вечно
            return place
    store.kv_put(key, {}, ttl_seconds=86400)
    return None


def forecast(place: dict, store, ttl_seconds: float) -> dict:
    key = f"weather:{place['lat']:.2f},{place['lon']:.2f}"
    cached = store.kv_get(key)
    if cached:
        return cached
    r = requests.get(
        FORECAST_URL,
        params={
            "latitude": place["lat"], "longitude": place["lon"], "timezone": "auto", "forecast_days": 3,
            "wind_speed_unit": "ms",
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,relative_humidity_2m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        },
        headers=UA,
        timeout=8,
    )
    r.raise_for_status()
    data = r.json()
    store.kv_put(key, data, ttl_seconds)
    return data


_DAY_NAMES = {0: "сегодня", 1: "завтра", 2: "послезавтра"}


def describe(place: dict, data: dict, day: int = 0) -> str:
    """Готовая фраза для озвучки — без LLM."""
    city = place["name"]
    if day == 0:
        cur = data["current"]
        t, feels = cur["temperature_2m"], cur["apparent_temperature"]
        wind = round(cur["wind_speed_10m"])
        text = f"Сейчас в городе {city} {signed(t)}, {WMO.get(cur['weather_code'], 'без осадков')}"
        if abs(round(feels) - round(t)) >= 2:
            text += f", ощущается как {signed(feels)}"
        if wind >= 1:
            text += f", ветер {wind} {plural(wind, ('метр', 'метра', 'метров'))} в секунду"
        daily = data["daily"]
        text += f". Днём до {signed(daily['temperature_2m_max'][0])}"
        rain = daily["precipitation_probability_max"][0]
        if rain is not None and rain >= 40:
            text += f", вероятность осадков {rain} {plural(rain, ('процент', 'процента', 'процентов'))}"
        return text + "."
    daily = data["daily"]
    code = daily["weather_code"][day]
    tmin, tmax = daily["temperature_2m_min"][day], daily["temperature_2m_max"][day]
    when = _DAY_NAMES.get(day) or dt.date.fromisoformat(daily["time"][day]).strftime("%d.%m")
    text = f"{when.capitalize()} в городе {city} от {signed(tmin) if round(tmin) else 'нуля'} до {signed(tmax)}, {WMO.get(code, 'без осадков')}"
    rain = daily["precipitation_probability_max"][day]
    if rain is not None and rain >= 30:
        text += f", вероятность осадков {rain} {plural(rain, ('процент', 'процента', 'процентов'))}"
    return text + "."


def will_precipitate(data: dict, day: int) -> tuple[bool, bool, int]:
    code = data["daily"]["weather_code"][day]
    prob = data["daily"]["precipitation_probability_max"][day] or 0
    return code in _RAINY or prob >= 50, code in _SNOWY, prob

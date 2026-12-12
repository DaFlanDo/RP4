"""Локальный REST API Home Assistant."""
from __future__ import annotations

import colorsys
import math
import os
import re
import time
from collections import Counter

import requests

from .result import ToolFailure
from ..cancellation import check_cancelled
from ..textutil import normalize


_LIGHT = re.compile(r"light\.[a-z0-9_]+")
_SENSOR = re.compile(r"sensor\.[a-z0-9_]+")
_COLOR_MODES = {"hs", "xy", "rgb", "rgbw", "rgbww"}
_DIMMABLE_MODES = _COLOR_MODES | {"brightness", "color_temp", "white"}


def _light_matches(light: dict, state: str, settings: dict) -> bool:
    if light["state"] != state:
        return False
    attributes = light["attributes"]
    if "brightness_pct" in settings:
        brightness = attributes.get("brightness")
        # Home Assistant reports brightness on a 0–255 scale.
        if brightness is None or abs(brightness - round(settings["brightness_pct"] * 255 / 100)) > 3:
            return False
    if "color_temp_kelvin" in settings:
        kelvin = attributes.get("color_temp_kelvin")
        if kelvin is None or abs(kelvin - settings["color_temp_kelvin"]) > 100:
            return False
    if "rgb_color" in settings:
        observed = attributes.get("hs_color")
        if not observed:
            return False
        h, s, _ = colorsys.rgb_to_hsv(*(channel / 255 for channel in settings["rgb_color"]))
        # A lamp may report a slightly different hue after converting to its native color mode.
        hue_error = abs((observed[0] - h * 360 + 180) % 360 - 180)
        if abs(observed[1] - s * 100) > 18 or (s > 0.1 and hue_error > 18):
            return False
    return True


class LightSelection(str):
    """Текст для инструмента и варианты для локального голосового диалога."""

    def __new__(cls, lights):
        names = [light["attributes"].get("friendly_name") or light["entity_id"] for light in lights]
        counts = Counter(map(normalize, names))
        question = "Уточните, какую лампу выбрать. " + ", ".join(
            f"номер {position} — {name}" for position, name in enumerate(names, 1)
        ) + ". Назовите имя или номер."
        prompt = super().__new__(cls, question)
        prompt.choices = {}
        for position, (light, name) in enumerate(zip(lights, names), 1):
            entity = light["entity_id"]
            prompt.choices[str(position)] = prompt.choices[f"номер {position}"] = entity
            key = normalize(name)
            if counts[key] == 1 and key not in prompt.choices:
                prompt.choices[key] = entity
        return prompt


class HomeAssistant:
    def __init__(self, cfg: dict):
        self.url = cfg["url"].rstrip("/")
        self.token = os.getenv("HOME_ASSISTANT_TOKEN")
        self.light_entity = cfg.get("light_entity")
        self.temperature_entity = cfg.get("temperature_entity")

    def _call(self, path: str, *, payload: dict | None = None):
        response = requests.request(
            "GET" if payload is None else "POST", f"{self.url}/api/{path}",
            headers={"Authorization": f"Bearer {self.token}"},
            json=payload, timeout=4, allow_redirects=False,
        )
        response.raise_for_status()
        return response.json()

    def temperature(self) -> str | None:
        if not self.token or not _SENSOR.fullmatch(self.temperature_entity or ""):
            return None
        try:
            reading = self._call(f"states/{self.temperature_entity}")
            value = float(reading["state"])
            if reading["attributes"].get("unit_of_measurement") != "°C" or not math.isfinite(value):
                return None
            degrees = f"{value:g}".replace(".", ",")
            return f"Последнее показание датчика в комнате — {degrees} °C."
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return None

    def set_light(
        self, state: str, name: str | None = None, *, rgb_color: list[int] | None = None,
        color_temp_kelvin: int | None = None, brightness_pct: int | None = None,
        brightness_step_pct: int | None = None,
    ) -> str:
        if state not in ("on", "off"):
            return ToolFailure("Укажите, включить или выключить свет.")
        if name is not None and not isinstance(name, str):
            return ToolFailure("Укажите название лампы.")
        adjustments = (rgb_color, color_temp_kelvin, brightness_pct, brightness_step_pct)
        if state == "off" and any(value is not None for value in adjustments):
            return ToolFailure("Цвет и яркость можно менять только при включённом свете.")
        if rgb_color is not None and (
            not isinstance(rgb_color, list) or len(rgb_color) != 3
            or any(type(channel) is not int or not 0 <= channel <= 255 for channel in rgb_color)
            or not any(rgb_color)
        ):
            return ToolFailure("Для цвета нужны три значения RGB от 0 до 255 и хотя бы одно ненулевое значение.")
        if color_temp_kelvin is not None:
            if rgb_color is not None:
                return ToolFailure("Выберите цвет или температуру белого света.")
            if type(color_temp_kelvin) is not int or not 1000 <= color_temp_kelvin <= 20000:
                return ToolFailure("Укажите цветовую температуру в кельвинах.")
        if brightness_pct is not None:
            if type(brightness_pct) is not int or not 1 <= brightness_pct <= 100:
                return ToolFailure("Яркость можно установить от 1 до 100 процентов.")
            if brightness_step_pct is not None:
                return ToolFailure("Укажите нужную яркость или изменение яркости.")
        if brightness_step_pct is not None and (
            type(brightness_step_pct) is not int or not 0 < abs(brightness_step_pct) <= 100
        ):
            return ToolFailure("Яркость можно изменить на один–сто процентных пунктов.")
        if not self.token:
            return ToolFailure("Для управления светом ещё нужно подключить Home Assistant.")
        try:
            if self.light_entity:
                if not _LIGHT.fullmatch(self.light_entity):
                    return ToolFailure("В конфигурации указан неверный идентификатор лампы.")
                lights = [self._call(f"states/{self.light_entity}")]
            else:
                lights = [light for light in self._call("states") if _LIGHT.fullmatch(light["entity_id"])]
            if not lights:
                return ToolFailure("Home Assistant не нашёл доступных ламп.")
            if name:
                candidates = [light for light in lights if normalize(name) in (
                    normalize(light["entity_id"]), normalize(light["attributes"].get("friendly_name", "")),
                )]
            else:
                candidates = lights
            if len(candidates) != 1:
                return LightSelection(lights)
            light = candidates[0]
            if light["state"] in ("unknown", "unavailable"):
                return ToolFailure("Эта лампа сейчас недоступна.")
            attributes = light["attributes"]
            modes = set(attributes.get("supported_color_modes") or [])
            settings = {}
            if rgb_color is not None:
                if modes and not modes.intersection(_COLOR_MODES):
                    return ToolFailure("Эта лампа не поддерживает цветной свет.")
                settings["rgb_color"] = rgb_color
            if color_temp_kelvin is not None:
                if modes and "color_temp" not in modes:
                    return ToolFailure("Эта лампа не поддерживает настройку температуры белого света.")
                minimum = attributes.get("min_color_temp_kelvin", color_temp_kelvin)
                maximum = attributes.get("max_color_temp_kelvin", color_temp_kelvin)
                settings["color_temp_kelvin"] = min(maximum, max(minimum, color_temp_kelvin))
            if brightness_pct is not None or brightness_step_pct is not None:
                if modes and not modes.intersection(_DIMMABLE_MODES):
                    return ToolFailure("Эта лампа не поддерживает регулировку яркости.")
                if brightness_step_pct is not None:
                    current = attributes.get("brightness") if light["state"] == "on" else 0
                    if current is None:
                        return ToolFailure("Лампа не сообщила свою текущую яркость.")
                    if light["state"] == "off" and brightness_step_pct < 0:
                        return ToolFailure("Лампа уже выключена.")
                    brightness_pct = min(100, max(1, round(current * 100 / 255) + brightness_step_pct))
                settings["brightness_pct"] = brightness_pct
            if not _light_matches(light, state, settings):
                entity = light["entity_id"]
                check_cancelled()
                self._call(f"services/light/turn_{state}", payload={"entity_id": entity, **settings})
                for delay in (0, 0.4, 0.8):
                    time.sleep(delay)
                    light = self._call(f"states/{entity}")
                    if _light_matches(light, state, settings):
                        break
                else:
                    return ToolFailure("Home Assistant принял команду, но лампа пока не подтвердила все настройки.")
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return ToolFailure("Не удалось выполнить команду через Home Assistant.")
        changes = []
        if "rgb_color" in settings:
            changes.append("Цвет лампы установлен.")
        if "color_temp_kelvin" in settings:
            changes.append(f"Температура белого света — {light['attributes']['color_temp_kelvin']} кельвинов.")
        if "brightness_pct" in settings:
            confirmed = round(light["attributes"]["brightness"] * 100 / 255)
            changes.append(f"Яркость лампы — {confirmed} процентов.")
        if changes:
            return " ".join(changes)
        return "Лампа включена." if state == "on" else "Лампа выключена."

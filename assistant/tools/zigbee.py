"""Локальные устройства Zigbee2MQTT через штатные клиенты Mosquitto."""
from __future__ import annotations

import json
import math
import subprocess


class ZigbeeHome:
    def __init__(self, cfg: dict):
        self.host = cfg["host"]
        self.base = cfg.get("base_topic", "zigbee2mqtt").rstrip("/")
        self.sensor = cfg.get("temperature_sensor")

    def _read(self, suffix: str):
        output = subprocess.check_output(
            ["mosquitto_sub", "-h", self.host, "-W", "3", "-C", "1", "-t", f"{self.base}/{suffix}"],
            text=True, timeout=4, stderr=subprocess.DEVNULL,
        )
        return json.loads(output)

    def temperature(self) -> str | None:
        if not self.sensor:
            return None
        try:
            value = self._read(self.sensor)["temperature"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Invalid temperature")
        except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError):
            return None
        degrees = f"{value:g}".replace(".", ",")
        return f"Последнее показание датчика в комнате — {degrees} °C."

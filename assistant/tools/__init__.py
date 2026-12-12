"""Инструменты: их вызывает и быстрый роутер (без LLM), и сама модель через tool use."""
from __future__ import annotations

import datetime as dt
import logging
import platform
import subprocess
import threading
import time

from ..cancellation import Interrupted, check_cancelled
from typing import Callable
from zoneinfo import ZoneInfo

from ..textutil import plural
from . import calc, currency, weather, wiki
from .home_assistant import HomeAssistant
from .music_assistant import MusicAssistant
from .zigbee import ZigbeeHome
from .result import ToolFailure

log = logging.getLogger(__name__)

_MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
           "сентября", "октября", "ноября", "декабря"]
_WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
_ORD = ["первое", "второе", "третье", "четвёртое", "пятое", "шестое", "седьмое", "восьмое", "девятое",
        "десятое", "одиннадцатое", "двенадцатое", "тринадцатое", "четырнадцатое", "пятнадцатое",
        "шестнадцатое", "семнадцатое", "восемнадцатое", "девятнадцатое", "двадцатое"]


def _day_ordinal(d: int) -> str:
    if d <= 20:
        return _ORD[d - 1]
    if d == 30:
        return "тридцатое"
    return f"{'двадцать' if d < 30 else 'тридцать'} {_ORD[d % 10 - 1]}"


def duration_phrase(seconds: int) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append(f"{h} {plural(h, ('час', 'часа', 'часов'))}")
    if m:
        parts.append(f"{m} {plural(m, ('минуту', 'минуты', 'минут'))}")
    if s:
        parts.append(f"{s} {plural(s, ('секунду', 'секунды', 'секунд'))}")
    return " ".join(parts) or "0 секунд"


class Toolbox:
    # Результаты этих инструментов устаревают — ответы с ними не кладём в долгий кэш
    VOLATILE = {"get_weather", "get_currency_rates", "get_datetime", "set_timer", "remember_fact", "set_volume",
                "web_search", "get_room_temperature", "set_light", "play_music"}

    def __init__(self, cfg: dict, store, notify: Callable[[str], bool | None] | None = None):
        self.cfg = cfg
        self.store = store
        self.notify = notify or (lambda text: False)
        self.tz = ZoneInfo(cfg["assistant"]["timezone"])
        self._timer_lock = threading.RLock()
        self._timers: dict[int, threading.Timer] = {}
        if notify is not None:
            for row in store.timers():
                self._schedule(*row)
        zigbee = cfg.get("zigbee", {})
        self.zigbee = ZigbeeHome(zigbee) if zigbee.get("host") else None
        home = cfg.get("home_assistant", {})
        self.home = HomeAssistant(home) if home.get("url") else None
        self.music = MusicAssistant(cfg.get("music_assistant", {}))

    @property
    def room_temperature_available(self) -> bool:
        return bool(self.zigbee or (self.home and self.home.temperature_entity))

    # ---------- реализации ----------

    def get_weather(self, city: str | None = None, day: int = 0) -> str:
        city = city or self.cfg["assistant"]["city"]
        place = weather.geocode(city, self.store)
        if not place:
            return f"Не знаю город «{city}»."
        data = weather.forecast(place, self.store, self.cfg["cache"]["weather_ttl_minutes"] * 60)
        return weather.describe(place, data, max(0, min(int(day), 2)))

    def get_room_temperature(self) -> str:
        reading = self.home.temperature() if self.home else None
        if not reading and self.zigbee:
            reading = self.zigbee.temperature()
        return reading or "Датчик в комнате сейчас не передаёт температуру."

    def set_light(
        self, state: str, name: str | None = None, *, rgb_color: list[int] | None = None,
        color_temp_kelvin: int | None = None, brightness_pct: int | None = None,
        brightness_step_pct: int | None = None,
    ) -> str:
        return self.home.set_light(
            state, name, rgb_color=rgb_color, color_temp_kelvin=color_temp_kelvin,
            brightness_pct=brightness_pct, brightness_step_pct=brightness_step_pct,
        )

    def get_currency_rates(self, currencies: list[str] | None = None, amount: float = 1) -> str:
        data = currency.rates(self.store, self.cfg["cache"]["currency_ttl_minutes"] * 60)
        codes = [c.upper() for c in (currencies or [])]
        return currency.describe(codes, data, amount or 1)

    def calculate(self, expression: str) -> str:
        expr = calc.spoken_to_expr(expression) or expression
        try:
            return calc.fmt(calc.evaluate(expr))
        except ZeroDivisionError:
            return "На ноль делить нельзя."
        except Exception:
            return "Не смог посчитать это выражение."

    def get_datetime(self) -> str:
        now = dt.datetime.now(self.tz)
        return (f"{_WEEKDAYS[now.weekday()]}, {now.day} {_MONTHS[now.month - 1]} {now.year} года, "
                f"{now:%H:%M}, часовой пояс {self.cfg['assistant']['timezone']}")

    def time_phrase(self) -> str:
        now = dt.datetime.now(self.tz)
        return (f"Сейчас {now.hour} {plural(now.hour, ('час', 'часа', 'часов'))} "
                f"{now.minute} {plural(now.minute, ('минута', 'минуты', 'минут'))}.")

    def date_phrase(self) -> str:
        now = dt.datetime.now(self.tz)
        return f"Сегодня {_WEEKDAYS[now.weekday()]}, {_day_ordinal(now.day)} {_MONTHS[now.month - 1]}."

    def set_timer(self, seconds: int, label: str = "") -> str:
        seconds = int(seconds)
        if seconds <= 0 or seconds > 24 * 3600:
            return ToolFailure("Таймер можно поставить от секунды до суток.")
        what = f"«{label}»" if label else f"на {duration_phrase(seconds)}"
        with self._timer_lock:
            check_cancelled()
            deadline = time.time() + seconds
            timer_id = self.store.add_timer(deadline, what)
            try:
                self._schedule(timer_id, deadline, what)
            except RuntimeError:
                self.store.remove_timer(timer_id)
                self._timers.pop(timer_id, None)
                log.exception("Не удалось запустить таймер")
                return ToolFailure("Не удалось поставить таймер.")
        return f"Поставил таймер {what}."

    def _schedule(self, timer_id: int, deadline: float, label: str, *, delay: float = 0, attempt: int = 0) -> None:
        def fire():
            with self._timer_lock:
                if self._timers.get(timer_id) is not timer:
                    return
                remaining = self.store.claim_timer(timer_id)
                if remaining is None:
                    self._timers.pop(timer_id, None)
                    return
                if remaining:
                    self._schedule(timer_id, deadline, label, delay=remaining, attempt=attempt)
                    return
            try:
                if self.notify(f"Время вышло! Таймер {label}.") is False:
                    raise RuntimeError("Озвучка не завершена")
            except Exception:
                log.exception("Не удалось доставить уведомление таймера")
                with self._timer_lock:
                    if self._timers.get(timer_id) is timer:
                        self.store.release_timer(timer_id)
                        if attempt < 3:
                            self._schedule(timer_id, deadline, label, delay=30 * 2**attempt, attempt=attempt + 1)
                        else:
                            self._timers.pop(timer_id, None)  # запись останется до перезапуска
            else:
                with self._timer_lock:
                    self.store.remove_timer(timer_id)
                    self._timers.pop(timer_id, None)

        timer = threading.Timer(max(delay, deadline - time.time()), fire)
        timer.daemon = True
        self._timers[timer_id] = timer
        timer.start()

    def cancel_timer(self, timer_id: int) -> bool:
        with self._timer_lock:
            check_cancelled()
            removed = self.store.remove_timer(timer_id)
            timer = self._timers.pop(timer_id, None)
            if timer:
                timer.cancel()
            return removed

    def cancel_timers(self) -> str:
        with self._timer_lock:
            check_cancelled()
            count = self.store.remove_all_timers()
            for timer in self._timers.values():
                timer.cancel()
            self._timers.clear()
        return "Отменил все таймеры." if count else "Активных таймеров нет."

    def remember_fact(self, fact: str) -> str:
        check_cancelled()
        self.store.add_fact(fact)
        return "Запомнил."

    def play_music(self, query: str) -> str:
        if not query.strip():
            return "Какой трек включить? Назови исполнителя и название."
        text, started = self.music.play(query.strip())
        return text if started else ToolFailure(text)

    def search_wikipedia(self, query: str) -> str:
        return wiki.search(query, self.store)

    def web_search(self, query: str) -> str:
        from . import websearch  # импорт здесь: без поиска пакет ddgs не нужен

        return websearch.search(query, self.store)

    def set_volume(self, level: int | None = None, delta: int | None = None) -> str:
        check_cancelled()
        control = self.cfg["tts"].get("mixer_control", "Master")
        try:
            if platform.system() == "Darwin":
                if level is None:
                    cur = int(subprocess.check_output(["osascript", "-e", "output volume of (get volume settings)"]))
                    level = cur + (delta or 0)
                level = max(0, min(100, level))
                check_cancelled()
                subprocess.run(["osascript", "-e", f"set volume output volume {level}"], check=True)
            else:
                arg = f"{max(0, min(100, level))}%" if level is not None else f"{abs(delta or 10)}%{'+' if (delta or 0) >= 0 else '-'}"
                check_cancelled()
                subprocess.run(["amixer", "-q", "sset", control, arg], check=True)
        except Interrupted:
            raise
        except Exception:
            return ToolFailure("Не получилось поменять громкость.")
        return f"Громкость {level} процентов." if level is not None else ("Сделал громче." if (delta or 0) > 0 else "Сделал тише.")

    # ---------- описание для Claude ----------

    def definitions(self) -> list[dict]:
        """Схемы для API. Порядок фиксирован — иначе сломается кэш промпта."""
        tools = [
            {
                "name": "get_weather",
                "description": "Текущая погода или прогноз на сегодня/завтра/послезавтра. Возвращает готовую фразу.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "Город в именительном падеже. Пусто — город пользователя."},
                        "day": {"type": "integer", "description": "0 — сейчас/сегодня, 1 — завтра, 2 — послезавтра."},
                    },
                },
            },
            {
                "name": "get_currency_rates",
                "description": "Официальный курс валют ЦБ РФ к рублю.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "currencies": {"type": "array", "items": {"type": "string"}, "description": "Коды ISO: USD, EUR, CNY…"},
                        "amount": {"type": "number", "description": "Сумма в валюте, по умолчанию 1."},
                    },
                },
            },
            {
                "name": "calculate",
                "description": "Точно вычисляет арифметическое выражение (+ - * / ** sqrt). Используй вместо счёта в уме.",
                "input_schema": {
                    "type": "object",
                    "properties": {"expression": {"type": "string", "description": "Например: (25*4)/3"}},
                    "required": ["expression"],
                },
            },
            {
                "name": "get_datetime",
                "description": "Текущие дата, день недели и время пользователя.",
                "input_schema": {"type": "object", "properties": {}},
            },
            {
                "name": "set_timer",
                "description": "Ставит таймер или напоминание; по истечении ассистент скажет об этом вслух.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "seconds": {"type": "integer", "description": "Через сколько секунд сработать."},
                        "label": {"type": "string", "description": "О чём напомнить (необязательно)."},
                    },
                    "required": ["seconds"],
                },
            },
            {
                "name": "remember_fact",
                "description": "Сохраняет в долговременную память то, что пользователь сам сказал о себе (имя, предпочтения, планы). Только его слова, без догадок.",
                "input_schema": {
                    "type": "object",
                    "properties": {"fact": {"type": "string", "description": "Короткий факт, например «пользователя зовут Аня»."}},
                    "required": ["fact"],
                },
            },
            {
                "name": "search_wikipedia",
                "description": "Ищет справку в русской Википедии. Используй для фактов о людях, местах, событиях, если не уверен.",
                "input_schema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
            {
                "name": "set_volume",
                "description": "Меняет громкость динамика: level — абсолютная 0..100, или delta — на сколько изменить.",
                "input_schema": {
                    "type": "object",
                    "properties": {"level": {"type": "integer"}, "delta": {"type": "integer"}},
                },
            },
        ]
        if self.music.configured:
            tools.append({
                "name": "play_music",
                "description": (
                    "По просьбе пользователя ищет и включает конкретный трек через Music Assistant. "
                    "Передай название и исполнителя, если пользователь его назвал. "
                    "Если непонятно, какой трек включить, уточни. Сообщай результат инструмента."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            })
        if self.room_temperature_available:
            tools.append({
                "name": "get_room_temperature",
                "description": "Возвращает последнее показание комнатного датчика температуры. Для улицы используй get_weather.",
                "input_schema": {"type": "object", "properties": {}},
            })
        if self.home:
            tools.append({
                "name": "set_light",
                "description": (
                    "По прямой просьбе пользователя включает и выключает лампу, меняет её цвет, яркость "
                    "или температуру белого света. Для регулировок передавай state=on и только заданные параметры. "
                    "При просьбе «выключи» или яркости ноль передавай state=off без параметров регулировки. "
                    "При неопределённости спроси, какую лампу выбрать. Сообщай только подтверждённые настройки."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "state": {"type": "string", "enum": ["on", "off"]},
                        "name": {"type": "string", "description": "Точное имя лампы в Home Assistant, если оно известно."},
                        "rgb_color": {
                            "type": "array", "minItems": 3, "maxItems": 3,
                            "items": {"type": "integer", "minimum": 0, "maximum": 255},
                            "description": "Цвет [красный, зелёный, синий]. Например, красный свет — [255, 0, 0].",
                        },
                        "color_temp_kelvin": {
                            "type": "integer", "minimum": 1000, "maximum": 20000,
                            "description": "Белый свет в кельвинах. Тёплый — 2700, нейтральный — 4000, холодный — 6500. Без rgb_color.",
                        },
                        "brightness_pct": {
                            "type": "integer", "minimum": 1, "maximum": 100,
                            "description": "Яркость от 1 до 100 процентов. Без brightness_step_pct.",
                        },
                        "brightness_step_pct": {
                            "type": "integer", "minimum": -100, "maximum": 100,
                            "description": "Изменение яркости в процентных пунктах. Для «ярче» +15, для «тусклее» −15, если число не указано.",
                        },
                    },
                    "required": ["state"],
                },
            })
        llm = self.cfg["llm"]
        if llm.get("web_search") and llm.get("web_search_backend") == "ddgs":
            tools.append({
                "name": "web_search",
                "description": "Поиск в интернете: новости, недавние события, цены, расписания — всё, что могло измениться.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Короткий поисковый запрос."},
                    },
                    "required": ["query"],
                },
            })
        return tools

    def run(self, name: str, args: dict) -> str:
        func = getattr(self, name, None)
        if name not in {d["name"] for d in self.definitions()} or func is None:
            return f"Неизвестный инструмент {name}."
        try:
            check_cancelled()
            result = func(**(args or {}))
            return result if isinstance(result, str) else str(result)
        except Interrupted:
            raise
        except TypeError as e:
            return ToolFailure(f"Неверные аргументы: {e}")
        except Exception as e:  # сеть упала и т.п. — модель сама извинится
            return ToolFailure(f"Ошибка инструмента: {e}")



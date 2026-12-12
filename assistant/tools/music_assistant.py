"""Поиск и управление воспроизведением через API Music Assistant."""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from difflib import SequenceMatcher

import requests

from ..cancellation import check_cancelled

log = logging.getLogger(__name__)

_PLAY = re.compile(
    r"(?:(?:а\s+)?(?:пожалуйста|давай|можешь|можно|не могла бы)\b[,\s]+)?"
    r"(?:включи(?:ть)?|поставь|поставить|сыграй|сыграть|проиграй|проиграть)"
    r"[,\s]+(.+)",
    re.I,
)
_MUSIC_PREFIX = re.compile(r"(?:трек|песню|композицию|музыку)(?:\s+|$)", re.I)
_UNRELATED = re.compile(
    r"^(?:режим|таймер|будильник|напоминание|кондиционер|вентилятор|телевизор|розетку|обогреватель)\b"
)
_MUSIC_STOP = re.compile(r"(?:стоп|выключи|останови) (?:музыку|музыка|трек|воспроизведение)")


def music_request(raw: str, *, configured: bool, home_request: bool) -> str | None:
    """Пустая строка означает явную команду без названия трека."""
    command = _PLAY.fullmatch(raw.strip().rstrip(".!?"))
    if not command:
        return None
    query = re.sub(r"^(?:пожалуйста|мне)\b[,\s]+", "", command[1], flags=re.I)
    query = re.sub(r"[,\s]+пожалуйста$", "", query, flags=re.I).strip()
    prefix = _MUSIC_PREFIX.match(query)
    if prefix:
        return query[prefix.end():].strip(" «»\"")
    if configured and not home_request and not _UNRELATED.search(query.casefold()):
        return query.strip(" «»\"")
    return None


def is_music_stop(normalized: str) -> bool:
    return bool(_MUSIC_STOP.fullmatch(normalized))


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))


def _match(tracks: list[dict], query: str) -> dict | None:
    requested = _words(query)
    if not requested:
        return None
    match = None
    for track in tracks:
        if not track.get("uri") or not track.get("name") or track.get("available") is False:
            continue
        title = _words(track["name"])
        artists = [_words(item["name"]) for item in track.get("artists", [])]
        if requested == title or any(requested in (artist + title, title + artist) for artist in artists):
            return track
        for artist in artists:
            if match is None and set(requested) <= set(title + artist) and set(requested) & set(title):
                match = track
    return match


def _similarity(request: list[str], candidate: list[str], *, minimum: float) -> float:
    left = "".join(request)
    right = "".join(candidate)
    if min(len(left), len(right)) < 5:
        return 0.0
    score = SequenceMatcher(None, left, right, autojunk=False).ratio()
    return score if score >= minimum else 0.0


def _fuzzy_match(tracks: list[dict], query: str) -> dict | None:
    requested = _words(query)
    matches = {}
    for track in tracks:
        if not track.get("uri") or not track.get("name") or track.get("available") is False:
            continue
        title = _words(track["name"])
        artists = [_words(item["name"]) for item in track.get("artists", [])]
        score = _similarity(requested, title, minimum=0.8)
        for artist in filter(None, artists):
            size = len(artist)
            if requested[:size] == artist:
                score = max(score, _similarity(requested[size:], title, minimum=0.65))
            if requested[-size:] == artist:
                score = max(score, _similarity(requested[:-size], title, minimum=0.65))
        if score:
            # Один трек может вернуться из библиотеки и из каталога провайдера.
            identity = (tuple(title), tuple(sorted(map(tuple, artists))))
            matches.setdefault(identity, (score, track))
    ranked = sorted(matches.values(), key=lambda match: match[0], reverse=True)
    if ranked and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.08):
        return ranked[0][1]
    return None


class MusicAssistant:
    def __init__(self, cfg: dict):
        self.url = (cfg.get("url") or "").rstrip("/")
        self.player_id = cfg.get("player_id")
        self.token = os.getenv("MUSIC_ASSISTANT_TOKEN")
        self.providers = cfg.get("providers") or []
        aliases = cfg.get("search_aliases") or {}
        self.aliases = {word.casefold(): value for word, value in aliases.items()}
        self.alias_pattern = (
            re.compile(r"\b(?:" + "|".join(re.escape(word) for word in self.aliases) + r")\b", re.I)
            if self.aliases else None
        )
        self._playback_lock = threading.Lock()
        self._playback_until = 0.0
        self._check_playback_at = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.url and self.player_id and self.token)

    def playback_overlaps(self, started: float) -> bool:
        return started < self._playback_until

    def refresh_playback(self, now: float) -> None:
        if not self._playback_lock.acquire(blocking=False):
            return
        try:
            if self._playback_until != float("inf") or now < self._check_playback_at:
                return
            next_check = self._check_playback_at = now + 3
        finally:
            self._playback_lock.release()

        def check_queue():
            try:
                queue = self._call("player_queues/get", {"queue_id": self.player_id}, (0.5, 1))
                if isinstance(queue, dict) and queue.get("state") in {"idle", "paused", "stopped"}:
                    with self._playback_lock:
                        if self._check_playback_at == next_check and self._playback_until == float("inf"):
                            self._playback_until = time.monotonic() + 1
            except (requests.RequestException, ValueError):
                # Until the player confirms silence, keep recognition local.
                log.debug("Не удалось проверить очередь Music Assistant", exc_info=True)

        threading.Thread(target=check_queue, daemon=True).start()

    def _call(self, command: str, args: dict, timeout: tuple[float, float]):
        response = requests.post(
            f"{self.url}/api",
            headers={"Authorization": f"Bearer {self.token}"},
            json={"message_id": command, "command": command, "args": args},
            timeout=timeout, allow_redirects=False,
        )
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict):
            if "error_code" in payload:
                raise ValueError(f"Music Assistant отклонил команду {command}")
            if "result" in payload:
                return payload["result"]
        return payload

    def play(self, query: str) -> tuple[str, bool]:
        if not self.configured:
            return "Для музыки нужно подключить Music Assistant и выбрать плеер.", False
        if self.alias_pattern:
            query = self.alias_pattern.sub(lambda match: self.aliases[match[0].casefold()], query)
        try:
            check_cancelled()
            args = {"search_query": query, "media_types": ["track"], "limit": 10}
            if self.providers:
                args["providers"] = self.providers
            results = self._call("music/search", args, (2, 8))
            candidates = results["tracks"]
            track = _match(candidates, query) or _fuzzy_match(candidates, query)
            words = _words(query)
            if track is None and len(words) > 1:
                for term in dict.fromkeys((words[0], words[-1])):
                    if len(term) < 4:
                        continue
                    check_cancelled()
                    results = self._call("music/search", {**args, "search_query": term, "limit": 20}, (2, 4))
                    candidates += results["tracks"]
                track = _match(candidates, query) or _fuzzy_match(candidates, query)
            if not track:
                return f"Не нашла трек «{query}». Назови исполнителя и название.", False
            with self._playback_lock:
                check_cancelled()
                try:
                    self._call("player_queues/play_media", {
                        "queue_id": self.player_id, "media": track["uri"], "option": "replace",
                    }, (2, 8))
                except Exception:
                    # Сервер мог принять команду до разрыва связи.
                    self._playback_until = float("inf")
                    self._check_playback_at = time.monotonic() + 3
                    raise
                self._playback_until = float("inf")
                self._check_playback_at = time.monotonic() + 3
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            log.warning("Не удалось запустить трек через Music Assistant (%s)", type(exc).__name__)
            return "Не удалось запустить трек через Music Assistant.", False
        artists = ", ".join(item["name"] for item in track.get("artists", []))
        label = f"{artists} — {track['name']}" if artists else track["name"]
        return f"Включаю {label}.", True

    def stop(self) -> bool:
        if not self.configured:
            return False
        try:
            with self._playback_lock:
                self._call("players/cmd/stop", {"player_id": self.player_id}, (1, 2))
                self._playback_until = time.monotonic() + 1
        except (requests.RequestException, ValueError) as exc:
            log.warning("Не удалось остановить Music Assistant (%s)", type(exc).__name__)
            return False
        return True

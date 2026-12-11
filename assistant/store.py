"""Одна SQLite-база на всё: кэш ответов, кэш инструментов, память о пользователе, статистика расходов."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    query TEXT PRIMARY KEY, answer TEXT NOT NULL, model TEXT, created REAL NOT NULL, expires REAL NOT NULL, hits INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY, value TEXT NOT NULL, expires REAL
);
CREATE TABLE IF NOT EXISTS timers (id INTEGER PRIMARY KEY AUTOINCREMENT, deadline REAL NOT NULL, label TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS voice_timings (
    ts REAL NOT NULL, endpoint_ms INTEGER, asr_ms INTEGER, first_audio_ms INTEGER, stop_ms INTEGER
);
CREATE INDEX IF NOT EXISTS voice_timings_ts ON voice_timings (ts);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, fact TEXT NOT NULL UNIQUE, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, query TEXT, layer TEXT NOT NULL, model TEXT,
    input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0,
    cache_read INTEGER DEFAULT 0, cache_write INTEGER DEFAULT 0, cost_usd REAL DEFAULT 0, latency_ms INTEGER DEFAULT 0
);
"""

@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read += other.cache_read
        self.cache_write += other.cache_write


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL;")
        self._db.execute("PRAGMA synchronous=NORMAL;")
        self._db.execute("PRAGMA busy_timeout=10000;")
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()

    def _exec(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self._lock:
            cur = self._db.execute(sql, args)
            self._db.commit()
            return cur.fetchall()

    # ---------- кэш ответов LLM ----------

    def get_answer(self, query: str) -> str | None:
        now = time.time()
        rows = self._exec("SELECT answer FROM answers WHERE query = ? AND expires > ?", (query, now))
        if rows:
            self._exec("UPDATE answers SET hits = hits + 1 WHERE query = ?", (query,))
            return rows[0][0]
        return None

    def put_answer(self, query: str, answer: str, model: str, ttl_seconds: float) -> None:
        now = time.time()
        self._exec(
            "INSERT OR REPLACE INTO answers (query, answer, model, created, expires) VALUES (?, ?, ?, ?, ?)",
            (query, answer, model, now, now + ttl_seconds),
        )

    def clear_answers(self) -> int:
        n = self._exec("SELECT COUNT(*) FROM answers")[0][0]
        self._exec("DELETE FROM answers")
        return n

    # ---------- key-value кэш для инструментов (погода, курсы, геокодинг) ----------

    def kv_get(self, key: str):
        rows = self._exec("SELECT value, expires FROM kv WHERE key = ?", (key,))
        if rows and (rows[0][1] is None or rows[0][1] > time.time()):
            return json.loads(rows[0][0])
        return None

    def kv_put(self, key: str, value, ttl_seconds: float | None = None) -> None:
        expires = time.time() + ttl_seconds if ttl_seconds else None
        self._exec(
            "INSERT OR REPLACE INTO kv (key, value, expires) VALUES (?, ?, ?)",
            (key, json.dumps(value, ensure_ascii=False), expires),
        )

    # ---------- память о пользователе ----------

    def add_fact(self, fact: str) -> None:
        self._exec("INSERT OR IGNORE INTO facts (fact, created) VALUES (?, ?)", (fact.strip(), time.time()))

    def facts(self) -> list[str]:
        return [r[0] for r in self._exec("SELECT fact FROM facts ORDER BY id")]

    def forget_facts(self, needle: str | None = None) -> int:
        if needle:
            rows = self._exec("SELECT id FROM facts WHERE fact LIKE ?", (f"%{needle}%",))
            self._exec("DELETE FROM facts WHERE fact LIKE ?", (f"%{needle}%",))
            return len(rows)
        n = len(self.facts())
        self._exec("DELETE FROM facts")
        return n

    def add_timer(self, deadline: float, label: str) -> int:
        with self._lock, self._db:
            return self._db.execute("INSERT INTO timers(deadline, label) VALUES (?, ?)", (deadline, label)).lastrowid

    def timers(self) -> list[tuple]:
        return self._exec("SELECT id, deadline, label FROM timers ORDER BY deadline, id")

    def remove_timer(self, timer_id: int) -> bool:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM timers WHERE id=?", (timer_id,)).rowcount == 1

    def remove_all_timers(self) -> int:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM timers").rowcount

    # ---------- статистика ----------

    def log_request(self, query: str | None, layer: str, model: str | None, usage: Usage, cost: float, latency_ms: int) -> None:
        self._exec(
            "INSERT INTO requests (ts, query, layer, model, input_tokens, output_tokens, cache_read, cache_write,"
            " cost_usd, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (time.time(), query, layer, model, usage.input_tokens, usage.output_tokens,
             usage.cache_read, usage.cache_write, cost, latency_ms),
        )

    def expire_transcripts(self, days: float) -> None:
        self._exec("UPDATE requests SET query=NULL WHERE query IS NOT NULL AND ts < ?",
                   (time.time() - days * 86400,))

    def log_voice_timings(self, endpoint_ms, asr_ms, first_audio_ms, stop_ms) -> None:
        now = time.time()
        with self._lock, self._db:
            self._db.execute("INSERT INTO voice_timings VALUES (?, ?, ?, ?, ?)",
                             (now, endpoint_ms, asr_ms, first_audio_ms, stop_ms))
            self._db.execute("DELETE FROM voice_timings WHERE ts < ?", (now - 30 * 86400,))

    def recent_voice_timings(self, since: float) -> list[tuple]:
        return self._exec("SELECT endpoint_ms, asr_ms, first_audio_ms, stop_ms FROM voice_timings WHERE ts >= ?",
                          (since,))

    def spent_today(self) -> float:
        lt = time.localtime()
        midnight = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
        return self._exec("SELECT COALESCE(SUM(cost_usd), 0) FROM requests WHERE ts >= ?", (midnight,))[0][0]

    def layer_stats(self, since: float = 0) -> list[tuple]:
        return self._exec(
            "SELECT layer, COUNT(*), COALESCE(SUM(cost_usd), 0), COALESCE(AVG(latency_ms), 0),"
            " COALESCE(SUM(input_tokens + cache_read + cache_write), 0), COALESCE(SUM(output_tokens), 0)"
            " FROM requests WHERE ts >= ? GROUP BY layer ORDER BY COUNT(*) DESC",
            (since,),
        )

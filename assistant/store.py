"""Одна SQLite-база на всё: кэш ответов, кэш инструментов, память о пользователе, статистика расходов."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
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
CREATE TABLE IF NOT EXISTS timer_leases (id INTEGER PRIMARY KEY, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS reservations (id INTEGER PRIMARY KEY AUTOINCREMENT, cost REAL NOT NULL, expires REAL NOT NULL);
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
CREATE INDEX IF NOT EXISTS requests_ts ON requests (ts);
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
        self._last_cleanup = None
        self._db.create_function("fold", 1, lambda s: s.casefold().replace("ё", "е"))

    def _exec(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self._lock, self._db:
            cur = self._db.execute(sql, args)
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

    def increment(self, key: str, amount: float, limit: float = 0) -> bool:
        """Проверка лимита и изменение счётчика одной транзакцией между процессами."""
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            now = time.time()
            row = self._db.execute("SELECT value FROM kv WHERE key=? AND (expires IS NULL OR expires>?)",
                                   (key, now)).fetchone()
            total = (json.loads(row[0]) if row else 0) + amount
            if limit and total > limit:
                return False
            self._db.execute("INSERT OR REPLACE INTO kv VALUES (?,?,?)",
                             (key, json.dumps(max(total, 0)), now + 40 * 86400))
            return True

    # ---------- память о пользователе ----------

    def add_fact(self, fact: str) -> None:
        self._exec("INSERT OR IGNORE INTO facts (fact, created) VALUES (?, ?)", (fact.strip(), time.time()))

    def facts(self) -> list[str]:
        return [r[0] for r in self._exec("SELECT fact FROM facts ORDER BY id")]

    def forget_facts(self, needle: str | None = None) -> int:
        with self._lock, self._db:
            if needle is None:
                count = self._db.execute("DELETE FROM facts").rowcount
            elif needle.strip():
                count = self._db.execute("DELETE FROM facts WHERE instr(fold(fact), fold(?)) > 0",
                                         (needle,)).rowcount
            else:
                return 0
            self._db.execute("DELETE FROM answers")
            self._db.execute("INSERT OR REPLACE INTO kv VALUES ('forgot_at', ?, NULL)", (str(time.time_ns()),))
            return count

    def add_timer(self, deadline: float, label: str) -> int:
        with self._lock, self._db:
            return self._db.execute("INSERT INTO timers(deadline, label) VALUES (?, ?)", (deadline, label)).lastrowid

    def timers(self) -> list[tuple]:
        return self._exec("SELECT id, deadline, label FROM timers ORDER BY deadline, id")

    def claim_timer(self, timer_id: int) -> float | None:
        """None — отменён, 0 — захвачен, иначе время до конца чужой аренды."""
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            row = self._db.execute("SELECT expires FROM timers LEFT JOIN timer_leases USING(id) WHERE id=?",
                                   (timer_id,)).fetchone()
            if row is None:
                return None
            now = time.time()
            if row[0] and row[0] > now:
                return row[0] - now
            self._db.execute("INSERT OR REPLACE INTO timer_leases VALUES (?,?)", (timer_id, now + 180))
            return 0

    def release_timer(self, timer_id: int) -> None:
        self._exec("DELETE FROM timer_leases WHERE id=?", (timer_id,))

    def remove_timer(self, timer_id: int) -> bool:
        with self._lock, self._db:
            self._db.execute("DELETE FROM timer_leases WHERE id=?", (timer_id,))
            return self._db.execute("DELETE FROM timers WHERE id=?", (timer_id,)).rowcount == 1

    def remove_all_timers(self) -> int:
        with self._lock, self._db:
            self._db.execute("DELETE FROM timer_leases")
            return self._db.execute("DELETE FROM timers").rowcount

    # ---------- статистика ----------

    def log_request(self, query: str | None, layer: str, model: str | None, usage: Usage, cost: float, latency_ms: int) -> None:
        self._exec(
            "INSERT INTO requests (ts, query, layer, model, input_tokens, output_tokens, cache_read, cache_write,"
            " cost_usd, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (time.time(), query, layer, model, usage.input_tokens, usage.output_tokens,
             usage.cache_read, usage.cache_write, cost, latency_ms),
        )

    def maintain(self, days: float) -> None:
        now = time.time()
        if self._last_cleanup and self._last_cleanup[0] == days and now - self._last_cleanup[1] < 3600:
            return
        with self._lock, self._db:
            self._db.execute("DELETE FROM answers WHERE expires <= ?", (now,))
            self._db.execute("DELETE FROM kv WHERE expires <= ?", (now,))
            self._db.execute("DELETE FROM voice_timings WHERE ts < ?", (now - 30 * 86400,))
        self.expire_transcripts(max(0, days))
        self._last_cleanup = days, now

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

    @staticmethod
    def midnight() -> float:
        lt = time.localtime()
        return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))

    def spent_today(self) -> float:
        return self._exec("SELECT COALESCE(SUM(cost_usd), 0) FROM requests WHERE ts >= ?", (self.midnight(),))[0][0]

    @contextmanager
    def reserve_step(self, estimate: float, limit: float, ttl: float):
        with self._lock, self._db:
            now = time.time()
            self._db.execute("DELETE FROM reservations WHERE expires <= ?", (now,))
            spent = self._db.execute("SELECT COALESCE(SUM(cost_usd),0) FROM requests WHERE ts>=?",
                                     (self.midnight(),)).fetchone()[0]
            reserved = self._db.execute("SELECT COALESCE(SUM(cost),0) FROM reservations").fetchone()[0]
            token = None
            if spent + reserved + estimate <= limit:
                token = self._db.execute("INSERT INTO reservations(cost,expires) VALUES (?,?)",
                                         (estimate, now + ttl)).lastrowid
        try:
            yield token is not None
        finally:
            if token is not None:
                self._exec("DELETE FROM reservations WHERE id=?", (token,))

    def record_step(self, request_id: int | None, model: str, usage: Usage, cost: float) -> int:
        with self._lock, self._db:
            if request_id is None:
                request_id = self._db.execute("INSERT INTO requests(ts,layer) VALUES (?, 'llm:interrupted')",
                                              (time.time(),)).lastrowid
            self._db.execute(
                "UPDATE requests SET model=?, input_tokens=input_tokens+?, output_tokens=output_tokens+?, "
                "cache_read=cache_read+?, cache_write=cache_write+?, cost_usd=cost_usd+? WHERE id=?",
                (model, usage.input_tokens, usage.output_tokens, usage.cache_read, usage.cache_write, cost, request_id))
            return request_id

    def finish_request(self, request_id: int, query: str | None, layer: str, latency_ms: int):
        self._exec("UPDATE requests SET query=?, layer=?, latency_ms=? WHERE id=?",
                   (query, layer, latency_ms, request_id))

    def layer_stats(self, since: float = 0) -> list[tuple]:
        return self._exec(
            "SELECT layer, COUNT(*), COALESCE(SUM(cost_usd), 0), COALESCE(AVG(latency_ms), 0),"
            " COALESCE(SUM(input_tokens + cache_read + cache_write), 0), COALESCE(SUM(output_tokens), 0)"
            " FROM requests WHERE ts >= ? GROUP BY layer ORDER BY COUNT(*) DESC",
            (since,),
        )

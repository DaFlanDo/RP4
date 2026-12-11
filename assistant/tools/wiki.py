"""Справка из русской Википедии — бесплатная «база знаний» для модели."""
from __future__ import annotations

import requests

API = "https://ru.wikipedia.org/w/api.php"
UA = {"User-Agent": "RP4SMART voice assistant (https://github.com/)"}


def search(query: str, store, max_chars: int = 1200) -> str:
    key = f"wiki:{query.lower()}"
    cached = store.kv_get(key)
    if cached:
        return cached
    r = requests.get(
        API,
        params={"action": "query", "list": "search", "srsearch": query, "srlimit": 1, "format": "json"},
        headers=UA,
        timeout=8,
    )
    r.raise_for_status()
    hits = r.json().get("query", {}).get("search", [])
    if not hits:
        return "В Википедии ничего не нашлось."
    title = hits[0]["title"]
    r = requests.get(
        API,
        params={"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                "titles": title, "format": "json", "redirects": 1},
        headers=UA,
        timeout=8,
    )
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    extract = next(iter(pages.values()), {}).get("extract", "")
    text = f"{title}: {extract[:max_chars]}"
    store.kv_put(key, text, ttl_seconds=7 * 86400)
    return text

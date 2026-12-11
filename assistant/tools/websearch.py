"""Поиск в интернете через ddgs: без ключа и без оплаты, модели уходят только короткие фрагменты страниц."""
from __future__ import annotations

from ddgs import DDGS
from ddgs.exceptions import DDGSException

_BACKENDS = ("yandex", "auto")  # список через запятую ddgs не тянет: каждый вызов пуст
_MAX_RESULTS = 5
_MAX_SNIPPET = 500  # модели нужна конкретика для выжимки; на вопрос это доли цента
_TTL_SECONDS = 30 * 60


def search(query: str, store) -> str:
    key = f"search:{query.lower()}"
    cached = store.kv_get(key)
    if cached:
        return cached
    # Отдельный поиск новостей по-русски пуст и только тратит секунду; Яндекс лучше всего находит русское
    rows = []
    for backend in _BACKENDS:
        try:
            rows = DDGS(timeout=4).text(query, region="ru-ru", max_results=_MAX_RESULTS, backend=backend)
        except DDGSException as e:
            if "No results" not in str(e):
                raise
        if rows:
            break
    if not rows:
        return "Ничего не нашлось."
    lines = []
    for r in rows:
        lines.append(f"- {r.get('title', '')}: {(r.get('body') or '')[:_MAX_SNIPPET]}")
    text = "\n".join(lines)
    store.kv_put(key, text, _TTL_SECONDS)
    return text

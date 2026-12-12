"""Красивый вывод в консоль: какой слой ответил, сколько стоило, сколько заняло."""
from __future__ import annotations

import time
from math import ceil
from statistics import median

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()

_LAYER_STYLE = {
    "rule": ("ПРАВИЛО", "green"),
    "cache": ("КЭШ", "cyan"),
    "llm:fast": ("ОБЫЧНЫЙ", "yellow"),
    "llm:smart": ("СЛОЖНЫЙ", "magenta"),
    "llm:expert": ("ЭКСПЕРТ", "red"),
    "budget": ("ЛИМИТ", "red"),
    "error": ("ОШИБКА", "red"),
}


def _badge(layer: str) -> tuple[str, str]:
    base = layer.rstrip("↑")
    label, style = _LAYER_STYLE.get(base) or _LAYER_STYLE.get(base.split(":")[0], (base.upper(), "white"))
    if base.startswith("rule:"):
        label = f"ПРАВИЛО · {base.split(':', 1)[1]}"
    if layer.endswith("↑"):
        label += " ↑ эскалация"
    return label, style


def banner(name: str, mode: str) -> None:
    console.print(Panel.fit(
        Text.assemble((f"🍓 {name}", "bold red"), "  голосовой ассистент на Claude\n",
                      ("правила → кэш → Sonnet → Opus", "dim"), f"\nрежим: {mode}"),
        border_style="red"))


def user(text: str, source: str = "") -> None:
    console.print(Text.assemble(("🗣  ", ""), (text, "bold"), (f"  · {source}" if source else "", "dim")))


def reply(r) -> None:
    label, style = _badge(r.layer)
    if r.model:  # какая модель ответила, видно прямо в заголовке
        label = next((name.upper() for name in ("haiku", "sonnet", "opus", "fable") if name in r.model), label)
        label += " ↑ эскалация" if r.layer.endswith("↑") else ""
    meta = [f"{r.latency_ms} мс"]
    if r.model:
        meta.append(r.model)
    if r.usage and (r.usage.input_tokens or r.usage.output_tokens):
        meta.append(f"вход {r.usage.input_tokens + r.usage.cache_read + r.usage.cache_write}"
                    f" (из кэша {r.usage.cache_read}) / выход {r.usage.output_tokens} ток.")
    if r.cost:
        meta.append(f"${r.cost:.5f}")
    if r.tools_used:
        meta.append("🔧 " + ", ".join(dict.fromkeys(r.tools_used)))
    console.print(Panel(r.text or "…", title=f"[bold {style}]{label}[/]", title_align="left",
                        subtitle=" · ".join(meta), subtitle_align="right", border_style=style))


def status(text: str, style: str = "dim") -> None:
    console.print(f"[{style}]{text}[/]")


def stats(store) -> None:
    now = time.time()
    for title, since in (("Сегодня", store.midnight()), ("Всего", 0)):
        rows = store.layer_stats(since)
        table = Table(title=title, title_justify="left", header_style="bold")
        for col in ("Слой", "Запросов", "Стоимость $", "Средн. мс", "Вход ток.", "Выход ток."):
            table.add_column(col, justify="right" if col != "Слой" else "left")
        total_n = sum(r[1] for r in rows)
        llm_rows = [r for r in rows if r[0].startswith("llm")]
        llm_n = sum(r[1] for r in llm_rows)
        llm_cost = sum(r[2] for r in llm_rows)
        for layer, n, cost, lat, tin, tout in rows:
            label, style = _badge(layer)
            table.add_row(f"[{style}]{label}[/]", str(n), f"{cost:.4f}", f"{lat:.0f}", str(tin), str(tout))
        console.print(table)
        if title == "Всего":
            stt = store.kv_get("stt_seconds:" + time.strftime("%Y-%m")) or 0
            if stt:
                console.print(f"[dim]Распознавание Scribe в этом месяце: {stt / 60:.1f} мин ≈ ${stt / 3600 * 0.20:.3f}[/]")
        if total_n and llm_n:
            free = total_n - llm_n
            saved = free * llm_cost / llm_n
            console.print(f"[green]Без LLM обработано {free} из {total_n} ({100 * free / total_n:.0f}%),"
                          f" сэкономлено примерно ${saved:.4f}[/]\n")
    timings = store.recent_voice_timings(now - 86400)
    if timings:
        table = Table("Этап", "Замеров", "Медиана, мс", "95-й процентиль, мс", title="Голос за последние 24 часа")
        for label, column in zip(("Конец речи → готовая фраза", "Уточнение распознавания",
                                  "Конец речи → первый звук ответа", "Обнаружение «стоп» → приём команд"),
                                 zip(*timings)):
            values = sorted(value for value in column if value is not None)
            if values:
                n = len(values)
                table.add_row(label, str(n), f"{median(values):g}", str(values[ceil(n * .95) - 1]))
        console.print(table)

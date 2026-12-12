"""Русский текст: нормализация запросов, числа словами ↔ цифрами, подготовка к озвучке."""
from __future__ import annotations

import re

_UNITS = {
    "ноль": 0, "нуль": 0,
    "один": 1, "одна": 1, "одну": 1, "одно": 1, "раз": 1,
    "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
    "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11,
    "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
}
_TENS = {
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
}
_HUNDREDS = {
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
}
_SCALES = {
    "тысяча": 1000, "тысячи": 1000, "тысяч": 1000, "тысячу": 1000,
    "миллион": 10**6, "миллиона": 10**6, "миллионов": 10**6,
    "миллиард": 10**9, "миллиарда": 10**9, "миллиардов": 10**9,
}
_SPECIAL = {"полтора": 1.5, "полторы": 1.5, "пол": 0.5, "половина": 0.5, "половину": 0.5}
_NUMBER_WORDS = set(_UNITS) | set(_TENS) | set(_HUNDREDS) | set(_SCALES)
# «раз» как число — только в счёте, в запросах это почти всегда «ещё раз»
_NUMBER_WORDS.discard("раз")


def _parse_number_words(words: list[str]) -> int:
    total, current = 0, 0
    for w in words:
        if w in _SCALES:
            total += (current or 1) * _SCALES[w]
            current = 0
        else:
            current += _UNITS.get(w) or _TENS.get(w) or _HUNDREDS.get(w) or 0
    return total + current


def words_to_digits(text: str) -> str:
    """«двадцать пять умножить на четыре» → «25 умножить на 4». Vosk отдаёт числа словами."""
    tokens = text.split()
    out: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            out.append(str(_parse_number_words(buf)))
            buf.clear()

    for tok in tokens:
        if tok in _NUMBER_WORDS:
            # «двадцать пять» — одно число, а «пять пять» — два
            if buf and tok in _UNITS and buf[-1] in _UNITS:
                flush()
            buf.append(tok)
        elif tok in _SPECIAL and not buf:
            out.append(str(_SPECIAL[tok]))
        else:
            flush()
            out.append(tok)
    flush()
    return " ".join(out)


_PUNCT_RE = re.compile(r"[^\w\s\-+*/.,%()]", re.UNICODE)
_FILLERS = ("пожалуйста", "скажи мне", "подскажи", "слушай", "ну", "а ну", "окей", "ок")


def normalize(text: str) -> str:
    """Нижний регистр, ё→е, без лишней пунктуации и вежливых слов, числа — цифрами."""
    t = text.lower().replace("ё", "е").strip()
    t = _PUNCT_RE.sub(" ", t)
    t = re.sub(r"(?<!\d)[.,](?!\d)", " ", t)
    for filler in _FILLERS:
        t = re.sub(rf"\b{filler}\b", " ", t)
    t = re.sub(r"^\s*(скажи|скажите|подскажи|подскажите)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return words_to_digits(t)


_DURATION_UNIT = r"(?:секунд(?:а|у|ы)?|минут(?:а|у|ы)?|час(?:а|ов)?)"
_DURATION_PART = rf"(?:\d+(?:[.,]\d+)? +)?{_DURATION_UNIT}\b"
_DURATION = re.compile(rf"(?:(?:на|через) )?(?P<value>пол ?часа\b|{_DURATION_PART}(?: (?:и )?{_DURATION_PART})*)")
_DURATION_TERMS = re.compile(rf"(?:(\d+(?:[.,]\d+)?) +)?({_DURATION_UNIT})\b")


def duration_prefix(text: str) -> tuple[int, str] | None:
    """Длительность в начале нормализованной фразы и её оставшийся текст."""
    match = _DURATION.match(text)
    if not match:
        return None
    value = match["value"]
    if value.startswith("пол"):
        seconds = 1800
    else:
        seconds = int(sum(
            float((amount or "1").replace(",", ".")) * {"сек": 1, "мин": 60, "час": 3600}[unit[:3]]
            for amount, unit in _DURATION_TERMS.findall(value)
        ))
    return seconds, text[match.end():].strip(" ,.!?")


def plural(n: float, forms: tuple[str, str, str]) -> str:
    """plural(5, ("градус", "градуса", "градусов")) → «градусов»."""
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return forms[0]
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return forms[1]
    return forms[2]


def signed(n: float) -> str:
    """Температура «как говорят»: плюс 5, минус 3, ноль."""
    n = round(n)
    if n == 0:
        return "0"
    return f"плюс {n}" if n > 0 else f"минус {abs(n)}"


# ---------- Подготовка текста к озвучке ----------

_FEMININE = r"(минут\w*|секунд\w*|копейк\w*|копеек|тысяч\w*|недел\w*|ночь|штук\w*|чашк\w*)"


def _num_to_words(match: re.Match) -> str:
    raw = match.group(0).replace(",", ".")
    try:
        from num2words import num2words
    except ImportError:
        return raw
    try:
        value = float(raw) if "." in raw else int(raw)
        return num2words(value, lang="ru")
    except Exception:
        return raw


def for_speech(text: str) -> str:
    """Убирает разметку и превращает числа в слова, чтобы TTS не спотыкался."""
    t = re.sub(r"https?://\S+", "", text)
    t = re.sub(r"[*_#`>|~]", "", t)
    t = re.sub(r"^\s*[-•]\s*", "", t, flags=re.MULTILINE)
    t = t.replace("°C", " градусов").replace("°", " градусов")
    t = t.replace("%", " процентов").replace("м/с", "метров в секунду")
    t = t.replace("₽", " рублей").replace("$", " долларов").replace("€", " евро")
    t = re.sub(r"(?<=\d) (?=\d{3}\b)", "", t)  # 10 000 → 10000
    t = re.sub(r"(?<![\w.,])-(?=\d)", "минус ", t)
    t = re.sub(r"\d+(?:[.,]\d+)?", _num_to_words, t)
    # согласование рода: «один минута» → «одна минута», «два копейки» → «две копейки»
    t = re.sub(rf"\bодин {_FEMININE}", lambda m: ("одну " if m.group(1).endswith("у") else "одна ") + m.group(1), t)
    t = re.sub(rf"\bдва {_FEMININE}", r"две \1", t)
    return re.sub(r"\s+", " ", t).strip()

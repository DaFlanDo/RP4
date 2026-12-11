"""Курсы валют ЦБ РФ (официальный XML, без ключа)."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import requests

from ..textutil import plural

CBR_URL = "https://www.cbr.ru/scripts/XML_daily.asp"

CURRENCY_WORDS = {
    "USD": ("доллар", "долл"), "EUR": ("евро",), "CNY": ("юан",), "GBP": ("фунт",),
    "JPY": ("иен", "йен"), "TRY": ("лир",), "KZT": ("тенге",), "BYN": ("белорусск",),
    "CHF": ("франк",), "AED": ("дирхам",), "UAH": ("гривн",),
}
_NAMES = {
    "USD": ("доллар", "доллара", "долларов"), "EUR": ("евро", "евро", "евро"),
    "CNY": ("юань", "юаня", "юаней"), "GBP": ("фунт", "фунта", "фунтов"), "JPY": ("иена", "иены", "иен"),
    "TRY": ("лира", "лиры", "лир"), "KZT": ("тенге", "тенге", "тенге"),
    "BYN": ("белорусский рубль", "белорусских рубля", "белорусских рублей"),
    "CHF": ("франк", "франка", "франков"), "AED": ("дирхам", "дирхама", "дирхамов"),
    "UAH": ("гривна", "гривны", "гривен"),
}


def detect_codes(text: str) -> list[str]:
    return [code for code, stems in CURRENCY_WORDS.items() if any(s in text for s in stems)]


def rates(store, ttl_seconds: float) -> dict:
    cached = store.kv_get("cbr:rates")
    if cached:
        return cached
    r = requests.get(CBR_URL, timeout=8, headers={"User-Agent": "RP4SMART voice assistant"})
    r.raise_for_status()
    root = ET.fromstring(r.content)  # XML сам объявляет windows-1251
    out = {"date": root.attrib.get("Date", "")}
    for v in root.findall("Valute"):
        code = v.findtext("CharCode")
        nominal = int(v.findtext("Nominal"))
        value = float(v.findtext("Value").replace(",", "."))
        out[code] = value / nominal
    store.kv_put("cbr:rates", out, ttl_seconds)
    return out


def rubles_phrase(value: float) -> str:
    rub = int(value)
    kop = round((value - rub) * 100)
    if kop == 100:
        rub, kop = rub + 1, 0
    text = f"{rub} {plural(rub, ('рубль', 'рубля', 'рублей'))}"
    if kop and rub < 1000:
        text += f" {kop} {plural(kop, ('копейка', 'копейки', 'копеек'))}"
    return text


def describe(codes: list[str], data: dict, amount: float = 1) -> str:
    parts = []
    for code in codes or ["USD", "EUR"]:
        if code not in data:
            continue
        name = _NAMES[code][0] if amount == 1 else f"{amount:g} {plural(amount, _NAMES[code])}"
        parts.append(f"{name} — {rubles_phrase(data[code] * amount)}")
    if not parts:
        return "Не нашёл такую валюту в курсах ЦБ."
    return "По курсу ЦБ " + ", ".join(parts) + "."

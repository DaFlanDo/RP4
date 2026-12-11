"""Загрузка config.yaml + .env с разумными значениями по умолчанию."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # python-dotenv не обязателен
    pass


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Читает config.example.yaml как базу и накладывает поверх config.yaml пользователя."""
    cfg = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))
    user_path = Path(path) if path else ROOT / "config.yaml"
    if user_path.exists():
        cfg = _deep_merge(cfg, yaml.safe_load(user_path.read_text(encoding="utf-8")) or {})
    return cfg


def resolve_path(p: str) -> Path:
    """Относительные пути в конфиге считаются от корня проекта."""
    path = Path(p).expanduser()
    return path if path.is_absolute() else ROOT / path

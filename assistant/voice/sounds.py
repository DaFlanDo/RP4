"""Звуки-сигналы. Основные — студийные файлы assets/sounds/*.wav (scripts/make_sounds.py);
если файла нет, звук синтезируется на лету, чтобы ассистент не остался немым."""
from __future__ import annotations

import functools
import logging
import random
import wave

from ..config import ROOT

log = logging.getLogger(__name__)
RATE = 22050

# Пентатоника (до мажор): любые две ноты из неё звучат приятно, поэтому «думаю» можно каждый раз чуть менять
_PENTATONIC = [523.25, 587.33, 659.25, 783.99, 880.00, 1046.50]
_THINKING_PATTERNS = [(0, 2, 4), (1, 3, 5), (2, 4, 3), (0, 3, 2), (4, 2, 5), (1, 4, 2)]


def _tone(freqs: list[float], dur: float = 0.09, volume: float = 0.25):
    import numpy as np

    parts = []
    for f in freqs:
        t = np.linspace(0, dur, int(RATE * dur), endpoint=False)
        wave = np.sin(2 * np.pi * f * t) * np.hanning(len(t))
        parts.append(wave)
    return (np.concatenate(parts) * volume * 32767).astype(np.int16)


def _bell(freqs: list[float], step: float = 0.13, ring: float = 0.7, volume: float = 0.12):
    """Мягкий колокольчик: обертоны быстро гаснут, ноты наслаиваются, как капли."""
    import numpy as np

    total = int(RATE * (step * (len(freqs) - 1) + ring))
    out = np.zeros(total)
    t = np.arange(int(RATE * ring)) / RATE
    attack = np.minimum(1.0, t / 0.004)  # без щелчка в начале
    for i, f in enumerate(freqs):
        note = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2.01 * f * t) * np.exp(-t * 9)
                + 0.12 * np.sin(2 * np.pi * 3.02 * f * t) * np.exp(-t * 14))
        note *= attack * np.exp(-t * 5.5)
        start = int(RATE * step * i)
        out[start:start + len(note)] += note
    out /= max(1.0, np.abs(out).max())
    return (out * volume * 32767).astype(np.int16)


def render(kind: str, variant: int | None = None):
    if kind == "thinking":
        pattern = _THINKING_PATTERNS[(variant if variant is not None else random.randrange(6)) % len(_THINKING_PATTERNS)]
        return _bell([_PENTATONIC[i] for i in pattern], step=0.14, volume=0.10)
    return {
        "wake": _tone([660, 880]),        # «слушаю»
        "done": _tone([880, 660]),        # «понял»
        "error": _tone([300, 220], 0.15),
        "sleep": _bell([783.99, 587.33], step=0.16, volume=0.09),  # разговор закончен, снова нужно «малина»
    }[kind]


ASSETS = ROOT / "assets/sounds"


@functools.lru_cache(maxsize=None)
def asset(kind: str):
    """(звук, частота) из assets/sounds или None."""
    import numpy as np

    path = ASSETS / f"{kind}.wav"
    if not path.exists():
        return None
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16), w.getframerate()


def play(kind: str, device=None, variant: int | None = None) -> None:
    try:
        from . import audio as playback

        audio, rate = asset(kind) or (render(kind, variant), RATE)
        playback.play(audio, rate, device)
    except Exception as e:  # звук не критичен
        log.debug("Не удалось проиграть сигнал: %s", e)

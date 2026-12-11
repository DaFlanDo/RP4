"""Пока модель думает: сначала тихие колокольчики, потом живая фраза-подхват, как у человека («Секунду…»)."""
from __future__ import annotations

import random
import time

SEARCH_PHRASES = ["Сейчас поищу.", "Секунду, смотрю в интернете.", "Ищу, что пишут."]
THINK_PHRASES = ["Секунду.", "Сейчас подумаю.", "Так, минутку.", "Дайте подумать."]
LONG_PHRASES = ["Ещё чуть-чуть.", "Почти готово.", "Уже заканчиваю."]
ALL_PHRASES = SEARCH_PHRASES + THINK_PHRASES + LONG_PHRASES

THINK_AFTER = 4.0   # обычный вопрос: фраза, только если ответ задерживается заметно
LONG_AFTER = 12.0


class WaitingCue:
    """Вызывается SpeechStream с номером сигнала; сам решает, что прозвучит: колокольчик или фраза."""

    def __init__(self, speaker, device=None, searching: bool = False, phrases: bool = True, rng=None):
        self.speaker = speaker
        self.device = device
        self.searching = searching
        self.phrases = phrases
        self.rng = rng or random.Random()
        self.start = time.monotonic()
        self.spoken: list[str] = []

    def _say(self, options: list[str]) -> None:
        phrase = self.rng.choice(options)
        self.spoken.append(phrase)
        self.speaker.say(phrase)

    def __call__(self, n: int) -> None:
        elapsed = time.monotonic() - self.start
        if self.phrases:
            if self.searching and not self.spoken:
                return self._say(SEARCH_PHRASES)  # поиск точно долгий — честно говорим сразу
            if not self.spoken and elapsed >= THINK_AFTER:
                return self._say(THINK_PHRASES)
            if len(self.spoken) == 1 and elapsed >= LONG_AFTER:
                return self._say(LONG_PHRASES)
        self.speaker.cue("thinking", self.device, variant=n)

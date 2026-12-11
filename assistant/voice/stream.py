"""Озвучка потока: текст приходит кусками, а говорим законченными предложениями, не дожидаясь конца ответа."""
from __future__ import annotations

import queue
import re
import threading
from contextvars import copy_context

from ..cancellation import Interrupted, is_cancelled
from .audio import first_audio

# Конец предложения: знак препинания и пробел. Короткие обрывки («т. е.», «г. Москва») копим дальше.
_BOUNDARY = re.compile(r"[.!?…]+[»\")]*\s+|\n+")
_MIN_SENTENCE = 15


def split_ready(buffer: str) -> tuple[list[str], str]:
    """Возвращает готовые предложения и остаток, который ещё может продолжиться."""
    sentences, start = [], 0
    for m in _BOUNDARY.finditer(buffer):
        if m.end() - start >= _MIN_SENTENCE:
            sentences.append(buffer[start:m.end()].strip())
            start = m.end()
    return sentences, buffer[start:]


class SpeechStream:
    """feed() можно звать из потока запроса: фразы произносит отдельный поток, запрос не ждёт синтеза."""

    def __init__(self, speaker, cue=None, cue_after: float = 0.0, cue_every: float = 3.0, on_sentence=None, on_audio=None):
        self.on_audio = on_audio
        self.speaker = speaker
        self.on_sentence = on_sentence  # узнать, что сейчас звучит
        self.cancelled = False
        self.fed = False  # модель прислала текст: он либо сказан, либо в очереди
        self._buffer = ""
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._started = threading.Event()  # пошёл первый текст — сигнал «думаю» больше не нужен
        self._worker = threading.Thread(target=copy_context().run, args=(self._run,), daemon=True)
        self._worker.start()
        self._cue_thread = None
        if cue and cue_after > 0:
            self._cue_thread = threading.Thread(target=copy_context().run, args=(self._cue_loop, cue, cue_after, cue_every), daemon=True)
            self._cue_thread.start()

    def feed(self, text: str) -> None:
        if self.cancelled:
            raise Interrupted  # обрываем и поток ответа модели: дальше его никто не услышит
        self.fed = True
        self._started.set()
        self._buffer += text
        sentences, self._buffer = split_ready(self._buffer)
        for s in sentences:
            self._queue.put(s)

    def cancel(self) -> None:
        """Перебили: несказанные фразы выбрасываем, текущую останавливает сам динамик."""
        self.cancelled = True
        self._started.set()
        # The worker skips cancelled sentences. Never remove the finish sentinel.

    def stop_cue(self, *, wait: bool = False) -> None:
        """Останавливает сигналы ожидания, при необходимости дожидается текущего."""
        self._started.set()
        if wait and self._cue_thread:
            self._cue_thread.join()

    def finish(self) -> None:
        """Договаривает остаток и ждёт конца речи."""
        self._started.set()
        if self._buffer.strip() and not self.cancelled:
            self._queue.put(self._buffer.strip())
            self._buffer = ""
        self._queue.put(None)
        self._worker.join()
        if self._cue_thread:
            self._cue_thread.join()

    def _run(self) -> None:
        first_audio.set(self.on_audio)
        while (sentence := self._queue.get()) is not None:
            if self.cancelled or is_cancelled():
                continue
            if self.on_sentence:
                self.on_sentence(sentence)
            self.speaker.say(sentence)

    def _cue_loop(self, cue, after: float, every: float) -> None:
        wait, n = after, 0
        while not self._started.wait(wait):
            cue(n)  # номер сигнала: можно чередовать звуки и вставить фразу
            wait, n = every, n + 1

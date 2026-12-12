"""Распознавание речи офлайн через Vosk: микрофон слушается постоянно, но в облако ничего не уходит."""
from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
from collections import deque
from contextlib import closing, nullcontext
from dataclasses import dataclass
from typing import Iterator

from ..config import resolve_path
from ..textutil import normalize
from . import audio
from .conversation import PAUSE_WORD, STOP_WORDS, wake_prefix
from .trace import emit
from .wake import PorcupineWake, report_detection

log = logging.getLogger(__name__)


@dataclass
class Utterance:
    text: str            # черновик Vosk: хватает, чтобы заметить слово-обращение
    audio: bytes         # звук всей фразы для точной расшифровки
    started: float = 0.0  # когда человек начал говорить: по нему решаем, успел ли он в окно разговора

    word_spans: tuple[tuple[str, int, int], ...] = ()  # (word, start byte, end byte) relative to audio
    ended: float = 0.0
    wake_offset: int | None = None  # position of the Porcupine hit in this audio
    interruption: bool = False

    def command_audio(self, skip_words: int, *, local: bool = False) -> bytes:
        if [word for word, _, _ in self.word_spans] != self.text.split():
            return b""
        if not 0 <= skip_words < len(self.word_spans):
            return b""
        start = self.word_spans[skip_words][1]
        end = self.word_spans[-1][2]
        if local and 0 <= start < end <= len(self.audio):
            # Вторая локальная модель может услышать слова, пропущенные Vosk.
            return self.audio[start:]
        if self.wake_offset is not None and skip_words > 0:
            # Для облака не выходим за метку последнего слова даже при Porcupine.
            boundary = self.word_spans[skip_words - 1][2]
            return self.audio[boundary:end] if 0 < boundary <= start < end <= len(self.audio) else b""
        return self.audio[start:end] if 0 <= start < end <= len(self.audio) else b""

    def wake_audio(self, words: int, rate: int) -> bytes:
        """Only the opening words are sent to the local second-pass recognizer."""
        if not 0 < words <= len(self.word_spans) or not self.command_audio(0):
            return b""
        start = self.word_spans[0][1]
        end = self.word_spans[words - 1][2]
        if not start < end <= start + 3 * rate * 2:
            return b""
        pad = 2 * round(rate * 0.12)
        next_word = self.word_spans[words][1] if words < len(self.word_spans) else len(self.audio)
        clip = self.audio[max(0, start - pad):min(end + pad, next_word)]
        return clip

    def words_after_wake(self, rate: int) -> str:
        # A detection can arrive after the next word has already started.
        # Keep a small overlap and use these words only as local fallback text.
        if self.wake_offset is None:
            return ""
        boundary = self.wake_offset - round(0.16 * rate) * 2
        words = self.word_spans
        if [word for word, _, _ in words] != self.text.split():
            return ""
        return " ".join(word for word, start, end in words if max(0, boundary) <= start < end <= len(self.audio))


class PhraseAssembler:
    """Склеивает фразу из кусков: Vosk обрывает её на паузе в полсекунды, а человек думает дольше.

    Закончена ли мысль, решает judge(звук) → вероятность (модель Smart Turn по интонации): если да —
    фраза уходит через complete_pause секунд тишины, если нет — ждём до unfinished_pause.
    Без модели ждём fallback_pause. После отдельного обращения wake_pause даёт время продолжить команду.
    """

    MAX_SECONDS = 30.0
    PREROLL = 1.0  # секунда звука до первого слова: Vosk замечает речь с опозданием, а GigaAM нужно начало

    def __init__(self, judge=None, complete_pause: float = 0.3, unfinished_pause: float = 3.0,
                 fallback_pause: float = 1.0, immediate: set[str] | None = None, rate: int = 16000,
                 *, wake_pause: float = 0.0, weather_pause: float = 0.0,
                 preroll_seconds: float = PREROLL):
        self.preroll_bytes = int(preroll_seconds * rate) * 2
        self.judge = judge
        self.complete_pause = complete_pause
        self.unfinished_pause = unfinished_pause
        self.fallback_pause = fallback_pause
        self.immediate = immediate or set()
        self.wake_pause = wake_pause
        self.weather_pause = weather_pause
        self.rate = rate
        self.clear()

    def clear(self) -> None:
        self.parts: list[str] = []
        self.audio = bytearray()
        self.last_speech = 0.0
        self.segment_end = 0.0
        self.noise_floor = 35.0
        self.voice_until = 0.0
        self.started = 0.0
        self.wait = self.fallback_pause
        self.finished: float | None = None  # вероятность конца мысли для последнего куска

    def _decide(self) -> None:
        """Зовётся на каждом законченном куске: решаем, сколько ещё ждать продолжения."""
        if self.judge is None:
            self.wait = self.fallback_pause
            return
        try:
            self.finished = self.judge(bytes(self.audio))
            emit("Конец фразы", "Smart Turn", f"вероятность={self.finished:.2f}")
        except Exception:
            log.exception("Модель конца фразы не сработала")
            self.finished, self.wait = None, self.fallback_pause
            return
        self.wait = self.complete_pause if self.finished >= 0.5 else self.unfinished_pause

    def _speech_resumed(self, data: bytes) -> bool:
        """Энергия кадров по 20 мс. Порог привязан к фону паузы после сегмента."""
        import numpy as np

        size = max(1, self.rate // 50)
        count = len(data) // (2 * size)
        if not count:
            return False
        frames = np.frombuffer(data, dtype="<i2", count=count * size).astype(np.float32).reshape(-1, size)
        levels = frames.std(axis=1)
        active = levels > max(45, 3 * self.noise_floor)
        self.noise_floor = 0.8 * self.noise_floor + 0.2 * float(levels.min())
        return bool(active.any()) if count == 1 else bool((active[1:] & active[:-1]).any())

    def feed(self, data: bytes, final: str | None, partial: str, now: float, *,
             acoustic_wake: bool = False) -> Utterance | None:
        """data — очередной кусок звука; final — текст, если Vosk закончил кусок; partial — что слышно сейчас."""
        if not acoustic_wake and not self.parts and not partial and not final:
            self.audio = (self.audio + data)[-self.preroll_bytes:]  # тишина до речи: держим только хвост
            return None
        if not self.parts and not self.started:
            self.started = now
        self.audio += data
        if partial:
            self.last_speech = now  # человек ещё говорит
        if final:
            self.segment_end = now
            self.voice_until = 0.0
            self.parts.append(final)
            self.last_speech = now
            if " ".join(self.parts) in self.immediate:
                self.wait = 0.0 if acoustic_wake else self.wake_pause
            else:
                self._decide()
                if re.search(r"\bпогода(?: (?:в|во|сегодня|завтра|сейчас))?$", final):
                    self.wait = max(self.wait, self.weather_pause)
        elif self.parts and not partial and self._speech_resumed(data):
            # Короткая отсрочка до первого partial, с ограничением для постоянного шума.
            self.voice_until = min(now + 0.8, self.segment_end + self.wait + 1.5)
        if not self.parts:
            if now - self.started >= self.MAX_SECONDS or len(self.audio) > self.MAX_SECONDS * self.rate * 2 + self.preroll_bytes:
                self.clear()
            return None
        if now >= max(self.last_speech + self.wait, self.voice_until) or now - self.started >= self.MAX_SECONDS:
            return self.finish()
        return None

    def finish(self) -> Utterance:
        utterance = Utterance(" ".join(self.parts), bytes(self.audio), self.started)
        self.clear()
        return utterance


class StopDetector:
    """Ловит стоп-слово поверх голоса ассистента.

    Vosk со списком слов быстро замечает кандидата, но часто принимает за «стоп» саму речь из динамика;
    GigaAM перепроверяет последние полторы секунды. Без GigaAM — полный словарь Vosk: реже ошибается, но хуже слышит.
    """

    WINDOW = 1.5        # секунд звука для проверки
    MIN_INTERVAL = 0.8  # не чаще — бережём процессор Pi 4

    def __init__(self, model, rate: int, words: list[str], verify=None, *, phrases_only: bool = False):
        from vosk import KaldiRecognizer

        self.words = list(words)
        self.rate = rate
        self.verify = verify  # verify(pcm) -> текст; обычно GigaAM
        self.phrases_only = phrases_only
        grammar = json.dumps(self.words + ["[unk]"], ensure_ascii=False)
        if verify or phrases_only:
            self._make = lambda: KaldiRecognizer(model, rate, grammar)
        else:
            self._make = lambda: KaldiRecognizer(model, rate)
        self.reset()

    def reset(self) -> None:
        self.rec = self._make()
        self._audio = bytearray()
        self._last_check = 0.0

    def _match(self, text: str) -> str | None:
        """Слово по основе: GigaAM может услышать «хватит» как «хвати»."""
        from .conversation import stem

        for token in text.lower().replace("ё", "е").split():
            for word in self.words:
                if token.startswith(stem(word)):
                    return word
        return None

    def feed(self, data: bytes) -> str | None:
        self._audio += data
        del self._audio[:-int(self.WINDOW * self.rate) * 2]
        if self.rec.AcceptWaveform(data):
            text = json.loads(self.rec.Result()).get("text", "")
        else:
            text = json.loads(self.rec.PartialResult()).get("partial", "")
        if self.phrases_only:
            candidate = text if text in self.words else None
        else:
            candidate = next((w for w in text.split() if w in self.words), None)
        if not candidate:
            return None
        is_wake = not self.phrases_only and candidate not in (*STOP_WORDS, PAUSE_WORD)
        if is_wake and not wake_prefix(text, [candidate]):
            return None
        if self.verify is None:
            return candidate
        now = time.monotonic()
        if now - self._last_check < self.MIN_INTERVAL:
            return None
        self._last_check = now
        try:
            verified = self.verify(bytes(self._audio))
            if self.phrases_only:
                return candidate if candidate in normalize(verified) else None
            if is_wake:
                return candidate if wake_prefix(verified, [candidate]) else None
            return candidate if self._match(verified) == candidate else None
        except Exception:
            log.exception("Не удалось проверить стоп-слово")
            return None


class Listener:
    BLOCKSIZE = 4000

    def __init__(self, model_path: str, sample_rate: int = 16000, device=None,
                 assembler: "PhraseAssembler | None" = None, *, retain_interruptions: bool = False):
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        path = resolve_path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Нет модели Vosk: {path}. Запустите scripts/download_models.sh")
        self.model = Model(str(path))
        self.model_name = path.name
        self.rate = sample_rate
        self.blocksize = self.BLOCKSIZE
        self.device = device
        self._make_rec = lambda: KaldiRecognizer(self.model, self.rate)
        self.rec = self._make_rec()
        self._reset_timings()
        self._q: queue.Queue[tuple[bytes, float]] = queue.Queue(maxsize=200)
        self._capture_lock = threading.Lock()
        self._preroll = deque(maxlen=max(1, 3 * sample_rate // self.BLOCKSIZE)) if retain_interruptions else None
        self._interruption: deque[tuple[bytes, float]] | None = None
        self.muted = False
        self.partial = ""
        self.dropped_blocks = 0
        self.heard_signal = False  # без доступа к микрофону macOS отдаёт чистые нули
        self.assembler = assembler or PhraseAssembler(rate=sample_rate)
        self._stop_q: queue.Queue[tuple[int, bytes]] | None = None
        self._stop_detector: StopDetector | None = None
        self._addressed_stop: StopDetector | None = None
        self.wake_gate = None
        self.wake = None
        self._wake_pending: tuple[float, int] | None = None
        self._replay_until = float("-inf")
        self._allow_acoustic_wake = None
        self._stop_listening = False
        self._generation = 0
        self.music_active = True

    def verify_malina(self, pcm: bytes) -> bool:
        """Дополнительная проверка только спорного имени перед справочным вопросом."""
        from vosk import KaldiRecognizer

        grammar = ["малина", "марина", "машина", "алина", "малины", "малину", "[unk]"]
        try:
            rec = KaldiRecognizer(self.model, self.rate, json.dumps(grammar, ensure_ascii=False))
            rec.SetWords(True)
            rec.AcceptWaveform(pcm)
            result = json.loads(rec.FinalResult()).get("result") or []
            if result:
                emit("Проверка обращения", "Vosk, ограниченный словарь", result[0]["word"])
            return bool(result and result[0]["word"] == "малина" and result[0].get("conf", 0) >= 0.85)
        except Exception:
            log.warning("Дополнительная проверка имени недоступна", exc_info=True)
            return False

    def enable_porcupine(self, detector: PorcupineWake, allow_activation) -> None:
        self.wake = detector
        self._allow_acoustic_wake = allow_activation
        self.blocksize = detector.engine.frame_length
        if self._preroll is not None:
            self._preroll = deque(maxlen=max(1, 3 * self.rate // self.blocksize))

    @property
    def porcupine_primary(self) -> bool:
        return bool(self.wake and self.wake.engine is not None and self.wake.primary)

    def _reset_timings(self) -> None:
        self._bytes_seen = 0
        self._words = []
        if hasattr(self.rec, "SetWords"):
            self.rec.SetWords(True)

    def enable_stop_words(self, words: list[str], on_word, verify=None, addressed_stop: list[str] | None = None) -> None:
        """Пока ассистент говорит, микрофон слушает только эти слова и зовёт on_word(слово)."""
        self._stop_detector = StopDetector(self.model, self.rate, words, verify)
        if addressed_stop:
            self._addressed_stop = StopDetector(self.model, self.rate, addressed_stop, verify, phrases_only=True)
        self._stop_q = queue.Queue(maxsize=12)
        self._on_stop_word = on_word
        threading.Thread(target=self._stop_loop, daemon=True).start()

    def _stop_loop(self) -> None:
        previous = None
        while True:
            generation, data = self._stop_q.get()
            if generation != self._generation or not self._stop_listening:
                continue
            if generation != previous:
                self._stop_detector.reset()
                previous = generation
            callback = self._on_stop_word
            word = self._stop_detector.feed(data)
            if word and generation == self._generation and self._stop_listening:
                callback(word)

    def _callback(self, indata, frames, time_info, status) -> None:
        data = bytes(indata)
        if getattr(status, "input_overflow", False):
            self.dropped_blocks += 1
        captured_at = time.monotonic()
        if time_info is not None:
            captured_at -= max(0, time_info.currentTime - time_info.inputBufferAdcTime - frames / self.rate)
        if not self.heard_signal and any(data):
            self.heard_signal = True
        with self._capture_lock:
            try:
                if not self.muted:
                    self._q.put_nowait((data, captured_at))
                    return
                saved = self._interruption if self._interruption is not None else self._preroll
                if saved is not None:
                    saved.append((data, captured_at))
                if self._stop_listening:
                    try:
                        self._stop_q.put_nowait((self._generation, data))
                    except queue.Full:
                        try:
                            self._stop_q.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            self._stop_q.put_nowait((self._generation, data))
                        except queue.Full:
                            pass
            except queue.Full:
                self.dropped_blocks += 1

    def mute(self, on_word=None, *, listen_for_stop=True) -> None:
        """Во время ответа отслеживаем слова перебивания и сохраняем недавний звук при AEC."""
        with self._capture_lock:
            if on_word is not None:
                self._on_stop_word = on_word
            self._generation += 1
            self._stop_listening = listen_for_stop and self._stop_detector is not None
            if self._stop_listening:
                with self._stop_q.mutex:
                    self._stop_q.queue.clear()
            if self._preroll is not None:
                self._preroll.clear()
            self._interruption = None
            self.muted = True

    def keep_interruption(self) -> None:
        """Сохраняет обращение и уже произнесённые слова новой команды."""
        with self._capture_lock:
            if self.muted and self._preroll is not None and self._interruption is None:
                self._interruption = deque(self._preroll, maxlen=self._q.maxsize)

    def unmute(self) -> None:
        rec = self._make_rec()
        if self._addressed_stop:
            self._addressed_stop.reset()
        with self._capture_lock:
            with self._q.mutex:
                self._q.queue.clear()
            for block in self._interruption or ():
                self._q.put_nowait(block)
            self._replay_until = self._interruption[-1][1] if self._interruption else float("-inf")
            self._interruption = None
            self.rec = rec
            self._reset_timings()
            self.partial = ""
            self.assembler.clear()
            self._wake_pending = None
            self._stop_listening = False
            self.muted = False

    @property
    def speaking(self) -> bool:
        """Человек сейчас говорит или фраза ещё собирается — окно разговора закрывать нельзя."""
        return bool(self.partial or self.assembler.parts or self.assembler.started)

    def process(self, data: bytes, now: float) -> Utterance | None:
        """Один кусок звука с микрофона → готовая фраза или None. Отдельно от микрофона, чтобы проверять на записях."""
        if self.music_active and self._addressed_stop and (command := self._addressed_stop.feed(data)):
            self.unmute()
            return Utterance(command, b"", now, ended=now)
        self._bytes_seen += len(data)
        if self.wake and self.wake.engine is not None and now > self._replay_until:
            hit_at = self.wake.feed(data, now)
            if hit_at is not None:
                report_detection("Porcupine", hit_at)
                if self.porcupine_primary and self._wake_pending is None and self._allow_acoustic_wake(hit_at):
                    offset = self._bytes_seen - round((now - hit_at) * self.rate) * 2
                    self._wake_pending = hit_at, offset
        final = None
        if self.rec.AcceptWaveform(data):
            result = json.loads(self.rec.Result())
            final = result.get("text", "").strip()
            if final:
                emit("Слышит", f"Vosk / {self.model_name}", final)
            self._words.extend(result.get("result", []))
            self.partial = ""
        else:
            self.partial = json.loads(self.rec.PartialResult()).get("partial", "")
        # In standby Vosk checks the prefix locally. Keep only a short preroll
        # while it resolves partials; do not run Smart Turn on room conversation.
        if not self._wake_pending and self.wake_gate and not self.assembler.parts and not self.wake_gate(final or self.partial):
            if final:
                emit("Пропуск", "Vosk", "нет допустимого обращения")
                self.assembler.clear()
            self._words.clear()
            self.assembler.feed(data, None, "", now)
            return None
        utterance = self.assembler.feed(data, final, self.partial, now, acoustic_wake=self._wake_pending is not None)
        if self._wake_pending and utterance is None:
            elapsed = now - self._wake_pending[0]
            if (elapsed >= 1.4 and not self.partial and not self.assembler.parts) or elapsed >= self.assembler.MAX_SECONDS:
                utterance = self.assembler.finish()
        if utterance:
            emit("Границы", "Vosk", f"буфер={len(utterance.audio) / (2 * self.rate):.2f} с, "
                 f"потеряно блоков={self.dropped_blocks}")
            offset = self._bytes_seen - len(utterance.audio)
            if self._wake_pending:
                utterance.wake_offset = max(0, self._wake_pending[1] - offset)
                self._wake_pending = None
            utterance.interruption = utterance.started <= self._replay_until
            utterance.word_spans = tuple((w["word"], round(w["start"] * self.rate) * 2 - offset,
                                          round(w["end"] * self.rate) * 2 - offset) for w in self._words)
            self._words.clear()
            if utterance.word_spans and utterance.command_audio(0):
                tail = len(utterance.audio) - utterance.word_spans[-1][2]
                utterance.ended = now - tail / (2 * self.rate)
        return utterance

    def utterances(self, tick: float = 0.5) -> Iterator[Utterance | None]:
        """Отдаёт распознанные фразы; раз в `tick` секунд — None, чтобы вызывающий код мог проверить таймауты."""
        with closing(self.wake) if self.wake else nullcontext(), \
                audio.capture(self.rate, self.blocksize, self.device, self._callback) as process:
            last_tick = last_frame = time.monotonic()
            while True:
                try:
                    data, captured_at = self._q.get(timeout=tick)
                    last_frame = time.monotonic()
                except queue.Empty:
                    if process is not None:
                        if process.poll() is not None:
                            raise RuntimeError(f"Поток микрофона PulseAudio завершился, код {process.returncode}")
                        if not self.muted and time.monotonic() - last_frame > 8.0:
                            raise RuntimeError("Поток микрофона PulseAudio завис (>8 с без данных)")
                    yield None
                    last_tick = time.monotonic()
                    continue
                if self.muted:
                    continue
                utterance = self.process(data, captured_at)
                if utterance:
                    yield utterance
                if time.monotonic() - last_tick > tick:
                    last_tick = time.monotonic()
                    yield None

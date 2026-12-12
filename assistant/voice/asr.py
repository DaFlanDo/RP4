"""Точное распознавание команды. Работает только на фразе после «малина»: «малину» ловит Vosk офлайн.

Основной вариант — ElevenLabs Scribe (облако): лучше всех разбирает русский вперемешку с английским
(PlayStation, iPhone, ChatGPT), ставит знаки препинания и пишет числа цифрами. Запасной — GigaAM без интернета.
"""
from __future__ import annotations

import io
import logging
import os
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from .conversation import wake_prefix
from .trace import emit

from ..config import resolve_path

log = logging.getLogger(__name__)


class CommandRecognizer:
    def __init__(self, folder: str, sample_rate: int = 16000, threads: int = 3):
        import sherpa_onnx

        path = resolve_path(folder)
        if not (path / "model.int8.onnx").exists():
            raise FileNotFoundError(f"Нет модели GigaAM: {path}. Запустите scripts/download_models.sh")
        self.rate = sample_rate
        self.model_label = f"GigaAM / {path.name}"
        self._lock = threading.Lock()  # команду и стоп-слово проверяют из разных потоков
        self._rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(path / "model.int8.onnx"), tokens=str(path / "tokens.txt"), num_threads=threads)

    def transcribe(self, pcm: bytes) -> str:
        import numpy as np

        with self._lock:
            stream = self._rec.create_stream()
            stream.accept_waveform(self.rate, np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768)
            self._rec.decode_stream(stream)
            return stream.result.text.strip()


class ScribeRecognizer:
    """ElevenLabs Scribe: $0.20 за час звука, команда в 5 секунд — около $0.0003."""

    def __init__(self, model: str = "scribe_v3", sample_rate: int = 16000, keyterms: list[str] | None = None,
                 store=None, client=None):
        self.model = model
        self.model_label = f"ElevenLabs Scribe / {model}"
        self.rate = sample_rate
        self.keyterms = keyterms or []  # подсказка редких слов: +$0.05 за час
        self.store = store
        if client is None:
            import httpx
            from elevenlabs.client import ElevenLabs

            key = os.environ.get("ELEVEN_LABS_API_KEY") or os.environ.get("ELEVENLABS_API_KEY")
            if not key:
                raise ValueError("нет ELEVEN_LABS_API_KEY в .env")
            proxy = os.environ.get("ELEVENLABS_PROXY_URL") or None
            client = ElevenLabs(api_key=key, httpx_client=httpx.Client(
                timeout=httpx.Timeout(4.0, connect=2.5 if proxy else 2.0), proxy=proxy, trust_env=proxy is None,
            ))
        self.client = client

    def _wav(self, pcm: bytes) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.rate)
            w.writeframes(pcm)
        return buf.getvalue()

    def transcribe(self, pcm: bytes) -> str:
        extra = {"keyterms": self.keyterms} if self.keyterms else {}
        result = self.client.speech_to_text.convert(
            model_id=self.model, file=("command.wav", self._wav(pcm), "audio/wav"), language_code="ru",
            tag_audio_events=False, request_options={"max_retries": 0}, **extra)
        if self.store is not None:  # учёт для статистики: распознавание оплачивается по секундам звука
            key = "stt_seconds:" + time.strftime("%Y-%m")
            self.store.increment(key, len(pcm) / 2 / self.rate)
        return result.text.strip()


class HybridRecognizer:
    """Сначала облако; нет сети, ошибка или ответ дольше timeout секунд — офлайн-модель."""

    def __init__(self, primary, fallback=None, timeout: float = 3.0):
        self.primary = primary
        self.fallback = fallback
        self.timeout = timeout
        self.last_source = ""
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="stt")
        self._failures = 0
        self._skip_until = 0.0

    def transcribe(self, pcm: bytes) -> str:
        return self.transcribe_with_model(pcm)[0]

    def transcribe_with_model(self, pcm: bytes, local_pcm: bytes | None = None) -> tuple[str, str]:
        now = time.monotonic()
        if self.fallback is None or now >= self._skip_until:
            future = self._pool.submit(self.primary.transcribe, pcm)
            try:
                text = future.result(timeout=self.timeout)
                self._failures = 0
                if text:
                    self.last_source = "Scribe"
                    return text, getattr(self.primary, "model_label", "ElevenLabs Scribe")
            except FutureTimeout:
                future.cancel()
                self._failures += 1
                if self._failures >= 2 and self.fallback is not None:
                    self._skip_until = time.monotonic() + 60.0
                log.warning("Облачное распознавание не ответило за %.1f с", self.timeout)
            except Exception as e:
                self._failures += 1
                if self._failures >= 2 and self.fallback is not None:
                    self._skip_until = time.monotonic() + 60.0
                log.warning("Облачное распознавание недоступно (%s)", e)
        if self.fallback is None:
            raise RuntimeError("нет запасного распознавания")
        self.last_source = "GigaAM"
        return self.fallback.transcribe(local_pcm or pcm), getattr(self.fallback, "model_label", "GigaAM")


def strip_wake(text: str, wake_words: list[str]) -> str:
    prefix = wake_prefix(text, wake_words)
    return (text[prefix.end():] if prefix else text).strip(" ,.!?")


def refine_command(recognizer, pcm: bytes, rough: str, wake_words: list[str], *, trace_stage: str = "",
                   local_pcm: bytes | None = None) -> str:
    """Лучшая расшифровка команды; если точная модель недоступна или ничего не услышала — черновик Vosk."""
    if recognizer is not None:
        try:
            if isinstance(recognizer, HybridRecognizer):
                text, model = recognizer.transcribe_with_model(pcm, local_pcm)
            else:
                text = recognizer.transcribe(pcm)
                model = getattr(recognizer, "model_label", type(recognizer).__name__)
            text = strip_wake(text, wake_words)
            if text:
                if trace_stage:
                    emit(trace_stage, model, text)
                return text
        except Exception:
            log.exception("Ошибка точного распознавания, беру расшифровку Vosk")
    if trace_stage and rough:
        emit(trace_stage, "Vosk", rough)
    return rough

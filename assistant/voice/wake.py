"""Потоковый детектор Porcupine для штатного потока микрофона."""
from __future__ import annotations

import logging
import os
import time
from struct import Struct

from ..config import resolve_path
from .trace import emit

log = logging.getLogger(__name__)


def report_detection(engine: str, captured_at: float | None = None) -> None:
    event = f"t={time.monotonic():.3f}"
    if captured_at is not None:
        event += f" кадр={captured_at:.3f}"
    log.info("Wake %s %s", engine, event)
    emit("Активация", engine, event)


class PorcupineWake:
    def __init__(self, engine, *, primary: bool):
        self.engine = engine
        self.primary = primary
        self.frame = Struct(f"<{engine.frame_length}h")
        self.rate = engine.sample_rate
        self.tail = b""
        self.last_capture = None

    @classmethod
    def load(cls, cfg: dict, rate: int) -> PorcupineWake | None:
        mode = cfg.get("mode", "vosk")
        if mode == "vosk":
            return None
        try:
            if mode not in {"compare", "porcupine"}:
                raise ValueError(f"неизвестный режим {mode!r}")
            access_key = os.environ.get("PICOVOICE_ACCESS_KEY", "").strip()
            if not access_key:
                raise ValueError("задайте PICOVOICE_ACCESS_KEY в .env")
            keyword = resolve_path(cfg["keyword_path"])
            model = resolve_path(cfg["model_path"])
            for path in (keyword, model):
                if not path.is_file():
                    raise FileNotFoundError(f"нет файла {path}")

            import pvporcupine

            engine = pvporcupine.create(
                access_key=access_key,
                keyword_paths=[str(keyword)],
                model_path=str(model),
                sensitivities=[float(cfg.get("sensitivity", 0.5))],
            )
            if engine.sample_rate != rate:
                required_rate = engine.sample_rate
                engine.delete()
                raise ValueError(f"Porcupine требуется {required_rate} Гц, микрофон настроен на {rate} Гц")
            log.info("Porcupine готов, режим %s", mode)
            return cls(engine, primary=mode == "porcupine")
        except Exception as exc:
            # Avoid logging SDK error contents, which may contain auth details.
            detail = str(exc) if type(exc) in (ValueError, FileNotFoundError, ModuleNotFoundError, KeyError) else type(exc).__name__
            log.warning("Porcupine недоступен (%s), активация через Vosk", detail)
            return None

    def feed(self, pcm: bytes, now: float) -> float | None:
        """Возвращает время конца кадра с первым срабатыванием в блоке."""
        try:
            block_seconds = len(pcm) / (2 * self.rate)
            if self.last_capture is not None and abs(now - self.last_capture - block_seconds) > 0.2:
                self.tail = b""
                # The SDK has no reset method. Flush context across interruptions
                # and dropped capture blocks.
                silence = (0,) * self.engine.frame_length
                for _ in range(self.rate // self.engine.frame_length):
                    self.engine.process(silence)
            self.last_capture = now
            data = self.tail + pcm
            hit_at = None
            for offset in range(0, len(data) - self.frame.size + 1, self.frame.size):
                index = self.engine.process(self.frame.unpack_from(data, offset))
                if index >= 0 and hit_at is None:
                    hit_at = now - (len(data) - offset - self.frame.size) / (2 * self.rate)
            self.tail = data[len(data) // self.frame.size * self.frame.size:]
            return hit_at
        except Exception as exc:
            log.warning("Porcupine остановился (%s), активация через Vosk", type(exc).__name__)
            self.close()
            return None

    def close(self) -> None:
        engine, self.engine = self.engine, None
        if engine is not None:
            try:
                engine.delete()
            except Exception:
                log.warning("Не удалось освободить Porcupine")

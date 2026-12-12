"""Синтез речи. Piper — быстрый офлайн-TTS с хорошими русскими голосами, на Pi 4 работает быстрее реального времени."""
from __future__ import annotations

import hashlib
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time

from ..cancellation import is_cancelled
from ..config import resolve_path
from ..textutil import for_speech
from . import audio as playback

log = logging.getLogger(__name__)


class Speaker:
    """Общий интерфейс: say(text) блокирует до конца фразы; is_speaking — чтобы микрофон не слушал сам себя."""

    def __init__(self):
        self._lock = threading.Lock()
        self.is_speaking = threading.Event()

    def say(self, text: str) -> bool:
        text = for_speech(text)
        if not text:
            return False
        with self._lock:
            if is_cancelled():
                return False
            self.is_speaking.set()
            try:
                self._say(text)
                return not is_cancelled()
            except Exception:
                log.exception("Ошибка синтеза речи")
                return False
            finally:
                self.is_speaking.clear()

    def stop(self) -> None:
        pass

    def cue(self, kind: str, device=None, variant: int | None = None) -> None:
        """Короткий сигнал не должен перебить речь: один и тот же звуковой выход."""
        from . import sounds

        with self._lock:
            if is_cancelled():
                return
            sounds.play(kind, device, variant)

    def prefetch(self, texts: list[str]) -> None:
        """Заранее подготовить частые фразы (облачному голосу — скачать в кэш). Локальным голосам не нужно."""

    def _say(self, text: str) -> None:
        raise NotImplementedError


class PiperSpeaker(Speaker):
    def __init__(self, model_path: str, length_scale: float = 1.0, device=None):
        super().__init__()
        from piper import PiperVoice, SynthesisConfig

        path = resolve_path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Нет голоса Piper: {path}. Запустите scripts/download_models.sh")
        self.voice = PiperVoice.load(str(path))
        self.syn_config = SynthesisConfig(length_scale=length_scale)
        self.device = device
        self._stop = threading.Event()
        import sounddevice  # noqa: F401  — проверяем звук сразу, а не на первой фразе

    def _say(self, text: str) -> None:
        import numpy as np

        self._stop.clear()
        # Синтезируем по предложениям и сразу играем — первая фраза звучит быстрее
        played = False
        for chunk in self.voice.synthesize(text, syn_config=self.syn_config):
            if self._stop.is_set():
                break
            audio = np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16)
            playback.play(audio, chunk.sample_rate, self.device)
            played = True
        if not played and not self._stop.is_set():
            raise RuntimeError("Piper не вернул звук")

    def stop(self) -> None:
        self._stop.set()
        playback.stop()


class SileroSpeaker(Speaker):
    RATE = 24000

    def __init__(self, cfg: dict, device, fallback: Speaker):
        super().__init__()
        import torch

        torch.set_num_threads(cfg.get("threads", 2))
        package = torch.package.PackageImporter(str(resolve_path(cfg["model"])))
        self.voice = package.load_pickle("tts_models", "model")
        self.voice.to(torch.device("cpu"))
        self.speaker = cfg["speaker"]
        self.device = device
        self.fallback = fallback
        self._stop = threading.Event()

    def _say(self, text: str) -> None:
        self._stop.clear()
        try:
            audio = self.voice.apply_tts(text=text, speaker=self.speaker, sample_rate=self.RATE)
        except Exception:
            log.exception("Silero не синтезировал фразу")
            if not self._stop.is_set():
                self.fallback._say(text)
            return
        if not self._stop.is_set():
            import numpy as np

            pcm = (np.clip(audio.detach().numpy(), -1.0, 1.0) * 32767).astype("<i2", copy=False).tobytes()
            step = self.RATE // 5 * 2  # ~200 ms interruptible chunks
            chunks = (pcm[i:i + step] for i in range(0, len(pcm), step))
            playback.play_chunks(chunks, self.RATE, self.device, self._stop.is_set)

    def stop(self) -> None:
        self._stop.set()
        self.fallback.stop()
        playback.stop()


class ElevenLabsSpeaker(Speaker):
    """Облачный голос: звук играет по мере прихода, готовые фразы берутся с диска, при сбое говорит запасной голос."""

    RATE = 24000
    DEAD_CODES = {401, 402, 403}  # ключ или тариф: до перезапуска повторять бессмысленно

    def __init__(self, cfg: dict, store, fallback: Speaker, client=None):
        super().__init__()
        self.voice_id = cfg["voice_id"]
        self.model_id = cfg["model_id"]
        self.device = cfg.get("output_device")
        self.limit = cfg.get("monthly_char_limit", 0)
        self.store = store
        self.fallback = fallback
        self.cache_dir = resolve_path(cfg.get("cache_dir", "data/tts_cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_limit = int(cfg.get("cache_max_mb", 128) * 1024 * 1024)
        self._cache_lock = threading.Lock()
        self._trim_cache()
        self.dead = False
        self._stop = threading.Event()
        self._downloads = threading.BoundedSemaphore(2)
        if client is None:
            import httpx
            from elevenlabs.client import ElevenLabs

            key = os.environ.get("ELEVEN_LABS_API_KEY") or os.environ.get("ELEVENLABS_API_KEY")
            if not key:
                raise ValueError("нет ELEVEN_LABS_API_KEY в .env")
            proxy = os.environ.get("ELEVENLABS_PROXY_URL") or None

            def require_audio(response: httpx.Response) -> None:
                content_type = response.headers.get("Content-Type", "").partition(";")[0].strip().lower()
                if response.is_success and not (content_type.startswith("audio/") or
                                                 content_type == "application/octet-stream"):
                    raise ValueError(f"ElevenLabs вернул неожиданный тип ответа ({content_type or 'без Content-Type'})")

            transport = httpx.Client(
                timeout=httpx.Timeout(25, connect=5 if proxy else 3),
                proxy=proxy,
                trust_env=proxy is None,
                event_hooks={"response": [require_audio]},
            )
            client = ElevenLabs(api_key=key, httpx_client=transport)
        self.client = client

    def _trim_cache(self):
        # Удаляем только файлы, имена которых созданы нашим _path.
        entries = []
        try:
            for path in self.cache_dir.glob("*.pcm"):
                if len(path.stem) != 64 or any(c not in "0123456789abcdef" for c in path.stem):
                    continue
                stat = path.stat()
                entries.append((stat.st_mtime_ns, path, stat.st_size))
            size = sum(item[2] for item in entries)
            for _, path, length in sorted(entries):
                if size <= self.cache_limit:
                    break
                path.unlink(missing_ok=True)
                size -= length
        except OSError:
            log.warning("Не удалось ограничить кэш озвучки", exc_info=True)

    def _cache_audio(self, path, audio):
        if not audio or len(audio) > self.cache_limit:
            return
        with self._cache_lock:
            try:
                with tempfile.NamedTemporaryFile(dir=self.cache_dir, delete=False) as tmp:
                    try:
                        tmp.write(audio)
                        tmp.flush()
                        os.replace(tmp.name, path)
                    finally:
                        if os.path.exists(tmp.name):
                            os.unlink(tmp.name)
                self._trim_cache()
            except OSError:
                log.warning("Не удалось сохранить кэш озвучки", exc_info=True)

    def _month_key(self) -> str:
        return "tts_chars:" + time.strftime("%Y-%m")

    def chars_used(self) -> int:
        return self.store.kv_get(self._month_key()) or 0

    def _path(self, text: str):
        digest = hashlib.sha256(f"{self.voice_id}|{self.model_id}|{text}".encode()).hexdigest()
        return self.cache_dir / f"{digest}.pcm"

    def prefetch(self, texts: list[str]) -> None:
        """Скачивает фразы в кэш без проигрывания. Заодно «будит» голос: первый запрос к нему идёт до 10–20 с."""
        for text in map(for_speech, texts):
            path = self._path(text)
            month = self._month_key()
            if path.exists() or self.dead or not self.store.increment(month, len(text), self.limit):
                continue
            try:
                audio = b"".join(self.client.text_to_speech.stream(
                    self.voice_id, text=text, model_id=self.model_id, output_format=f"pcm_{self.RATE}",
                    request_options={"max_retries": 0}))
            except Exception as e:
                self.store.increment(month, -len(text))
                log.info("Не удалось заранее скачать фразу (%s)", e)
                return
            self._cache_audio(path, audio)

    def _say(self, text: str) -> None:
        self._stop.clear()
        path = self._path(text)
        try:
            cached = path.read_bytes()
        except OSError:
            cached = None
        if cached:
            self._play(iter([cached]))
            return
        if self.dead:
            self.fallback._say(text)
            return
        audio = bytearray()
        complete = False
        closed = threading.Event()
        blocks = queue.Queue(maxsize=8)

        def enqueue(value):
            while not closed.is_set():
                try:
                    blocks.put(value, timeout=0.05)
                    return True
                except queue.Full:
                    pass
            return False

        def download():
            try:
                for block in self.client.text_to_speech.stream(
                    self.voice_id, text=text, model_id=self.model_id, output_format=f"pcm_{self.RATE}",
                    request_options={"max_retries": 0},
                ):
                    if not enqueue(block):
                        break
                enqueue(None)
            except Exception as exc:
                enqueue(exc)
            finally:
                self._downloads.release()

        def chunks():
            nonlocal complete
            while not self._stop.is_set() and not is_cancelled():
                try:
                    block = blocks.get(timeout=0.05)
                except queue.Empty:
                    continue
                if block is None:
                    complete = True
                    return
                if isinstance(block, Exception):
                    raise block
                audio.extend(block)
                yield block

        if not self._downloads.acquire(blocking=False):
            self.fallback._say(text)
            return
        month = self._month_key()
        try:
            reserved = self.store.increment(month, len(text), self.limit)
        except Exception:
            self._downloads.release()
            raise
        if not reserved:
            self._downloads.release()
            self.fallback._say(text)
            return
        try:
            threading.Thread(target=download, daemon=True).start()
        except RuntimeError:
            self._downloads.release()
            self.store.increment(month, -len(text))
            self.fallback._say(text)
            return
        try:
            self._play(chunks())
        except Exception as e:
            log.warning("ElevenLabs не ответил (%s), говорит запасной голос", e)
            if getattr(e, "status_code", None) in self.DEAD_CODES:
                self.dead = True
            if audio:
                raise  # частичное воспроизведение не подтверждает доставку
            self.store.increment(month, -len(text))
            if not is_cancelled():
                self.fallback._say(text)
            return
        finally:
            closed.set()
        if complete and not self._stop.is_set() and not is_cancelled():
            if audio:
                self._cache_audio(path, audio)
            else:
                self.fallback._say(text)

    def _play(self, chunks) -> None:
        playback.play_chunks(chunks, self.RATE, self.device, self._stop.is_set)

    def stop(self) -> None:
        self._stop.set()
        self.fallback.stop()
        playback.stop()


class CommandSpeaker(Speaker):
    """macOS `say` или `espeak-ng` — запасной вариант без моделей."""

    def __init__(self, cmd: list[str]):
        super().__init__()
        if not shutil.which(cmd[0]):
            raise FileNotFoundError(f"Не найдена программа {cmd[0]}")
        self.cmd = cmd
        self._proc: subprocess.Popen | None = None

    def _say(self, text: str) -> None:
        self._proc = subprocess.Popen(self.cmd + [text])
        playback.playback_started()
        if is_cancelled():
            self.stop()
        if self._proc.wait() and not is_cancelled():
            raise RuntimeError("Программа озвучки завершилась с ошибкой")

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()


class PrintSpeaker(Speaker):
    def say(self, text: str) -> bool:
        return False  # Текст уже показан в консоли.

    def _say(self, text: str) -> None:
        raise RuntimeError("Голосовой движок недоступен")


def make_speaker(cfg: dict, store=None) -> Speaker:
    t = cfg["tts"]
    engine = t.get("engine", "piper")
    try:
        if engine == "piper":
            return PiperSpeaker(t["piper_model"], t.get("length_scale", 1.0), t.get("output_device"))
        if engine == "silero":
            fallback = make_speaker({**cfg, "tts": {**t, "engine": "piper"}}, store=store)
            try:
                return SileroSpeaker(t["silero"], t.get("output_device"), fallback)
            except Exception as e:
                log.warning("Silero недоступен (%s), говорит Piper", e)
                return fallback
        if engine == "elevenlabs":
            eleven = t["elevenlabs"]
            fallback_engine = "silero" if eleven.get("fallback_engine") == "silero" else "piper"
            fallback = make_speaker({**cfg, "tts": {**t, "engine": fallback_engine}}, store=store)
            try:
                if store is None:
                    from ..store import Store

                    store = Store(resolve_path(cfg["cache"]["db_path"]))
                return ElevenLabsSpeaker({**eleven, "output_device": t.get("output_device")}, store, fallback)
            except Exception as e:
                log.warning("ElevenLabs недоступен (%s), использую запасной голос", e)
                return fallback
        if engine == "say":
            return CommandSpeaker(["say", "-v", "Milena"])
        if engine == "espeak":
            return CommandSpeaker(["espeak-ng", "-v", "ru", "-s", "160"])
    except Exception as e:
        log.warning("TTS «%s» недоступен (%s), озвучка отключена", engine, e)
    return PrintSpeaker()

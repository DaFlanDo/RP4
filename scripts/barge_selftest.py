"""Проверка стоп-слова без микрофона: голос ассистента играет «в динамике», поверх него человек говорит «стоп».

    .venv/bin/python scripts/barge_selftest.py

Без подавления эха микрофон слышит динамик громко, поэтому проверяем и ложные срабатывания на чистом эхе.
"""
from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assistant.voice.conversation import STOP_WORDS  # noqa: E402

RATE = 16000
CHUNK = 4000  # как у микрофона: 0,25 с


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
        rate = w.getframerate()
    return np.interp(np.arange(0, len(pcm), rate / RATE), np.arange(len(pcm)), pcm)


def piper_say(voice, text: str) -> np.ndarray:
    chunks = list(voice.synthesize(text))
    pcm = np.concatenate([np.frombuffer(c.audio_int16_bytes, dtype=np.int16) for c in chunks]).astype(np.float64)
    rate = chunks[0].sample_rate
    return np.interp(np.arange(0, len(pcm), rate / RATE), np.arange(len(pcm)), pcm)


def run(detector, audio: np.ndarray) -> tuple[str | None, float]:
    detector.reset()
    pcm = np.clip(audio, -32768, 32767).astype(np.int16).tobytes()
    for i in range(0, len(pcm), CHUNK * 2):
        word = detector.feed(pcm[i:i + CHUNK * 2])
        if word:
            return word, (i / 2) / RATE
    return None, -1.0


def main() -> None:
    from piper import PiperVoice
    from vosk import Model, SetLogLevel

    from assistant.config import load_config
    from assistant.voice.asr import CommandRecognizer
    from assistant.voice.stt import StopDetector

    SetLogLevel(-1)
    cfg = load_config()
    model = Model(str(ROOT / cfg["stt"]["model_path"]))
    verify = CommandRecognizer(cfg["stt"]["command_model"]).transcribe if cfg["stt"].get("command_model") else None
    detector = StopDetector(model, RATE, list(STOP_WORDS) + ["малина"], verify)
    detector.MIN_INTERVAL = 0  # в тесте звук идёт быстрее реального времени

    # «Динамик»: записанные ответы ассистента (ElevenLabs) — в них нет стоп-слов
    echoes = [load_wav(p) for p in sorted((ROOT / "samples/voices").glob("*.wav"))
              if not any(n in p.name for n in ("alisa", "kari", "artem"))]  # эти голоса — «пользователь»
    if not echoes:
        sys.exit("Нет samples/voices/*.wav — сначала сгенерируйте примеры голосов")
    # «Пользователь»: записи samples/barge/<слово>_<голос>.wav; без них — Piper, но он неразборчиво говорит «стоп»
    recorded = sorted((ROOT / "samples/barge").glob("*.wav"))
    voices = [] if recorded else [PiperVoice.load(str(p)) for p in sorted((ROOT / "models/piper").glob("*.onnx"))]

    false_hits = sum(run(detector, e)[0] is not None for e in echoes)
    print(f"Ложные срабатывания на чистом эхе: {false_hits} из {len(echoes)}")

    for echo_level in (0.1, 0.3, 0.7, 1.0):
        hits = total = 0
        delays = []
        for word in ("стоп", "хватит", "малина"):
            clips = [load_wav(p) for p in recorded if p.name.startswith(word + "_")] or [piper_say(v, word) for v in voices]
            for user in clips:
                for echo in echoes:
                    start = int(1.5 * RATE)
                    mix = np.concatenate([echo * echo_level, np.zeros(int(0.6 * RATE))])
                    end = min(len(mix), start + len(user))
                    mix[start:end] += user[:end - start]
                    found, at = run(detector, mix)
                    total += 1
                    if found == word or (found in STOP_WORDS and word in STOP_WORDS):
                        hits += 1
                        delays.append(at - 1.5)
        delay = f", срабатывает через {np.median(delays):.2f} с после начала слова" if delays else ""
        print(f"Эхо {int(echo_level * 100):3d}% от голоса: услышал {hits} из {total}{delay}")


if __name__ == "__main__":
    main()

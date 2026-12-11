"""Сравнение распознавания: Vosk и GigaAM на одних и тех же фразах (точность, скорость, память).

    .venv/bin/python scripts/stt_compare.py            # синтетические фразы Piper с шумом
    .venv/bin/python scripts/stt_compare.py --mic 5    # ваша речь с микрофона, 5 секунд на фразу

Запустите на самой Pi: скорость там и есть главный вопрос.
"""
from __future__ import annotations

import argparse
import json
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RATE = 16000
PHRASES = [
    "какая погода завтра в екатеринбурге",
    "поставь таймер на двадцать пять минут",
    "кто написал роман война и мир",
    "напомни через полчаса выключить плиту на кухне",
    "сколько будет триста сорок пять умножить на двенадцать",
    "почему грибоедов погиб в тегеране",
    "посоветуй что приготовить на ужин из курицы и риса",
    "какие последние новости про космические запуски",
    "запомни что я не люблю кинзу и острый перец",
    "объясни подробно как работает спутниковая навигация",
]


def rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def wer(ref: str, hyp: str) -> tuple[int, int]:
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[-1], len(r)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower().replace("ё", "е"))).strip()


def make_vosk():
    from vosk import KaldiRecognizer, Model, SetLogLevel

    SetLogLevel(-1)
    model = Model(str(ROOT / "models/vosk-model-small-ru-0.22"))

    def run(audio: np.ndarray) -> str:
        rec = KaldiRecognizer(model, RATE)
        rec.AcceptWaveform(audio.tobytes())
        return json.loads(rec.FinalResult()).get("text", "")
    return run


def make_gigaam(folder: Path, threads: int):
    import sherpa_onnx

    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(folder / "model.int8.onnx"), tokens=str(folder / "tokens.txt"), num_threads=threads)

    def run(audio: np.ndarray) -> str:
        stream = rec.create_stream()
        stream.accept_waveform(RATE, audio.astype(np.float32) / 32768)
        rec.decode_stream(stream)
        return stream.result.text
    return run


def piper_clips() -> list[tuple[str, str, np.ndarray]]:
    """(голос, эталон, звук 16 кГц): фразы всеми голосами Piper, чистые и с шумом около 15 дБ."""
    from piper import PiperVoice

    rng = np.random.default_rng(0)
    clips = []
    for path in sorted((ROOT / "models/piper").glob("*.onnx")):
        voice = PiperVoice.load(str(path))
        name = path.stem.split("-")[1]
        for text in PHRASES:
            chunks = list(voice.synthesize(text))
            pcm = np.concatenate([np.frombuffer(c.audio_int16_bytes, dtype=np.int16) for c in chunks]).astype(np.float64)
            rate = chunks[0].sample_rate
            pcm = np.interp(np.arange(0, len(pcm), rate / RATE), np.arange(len(pcm)), pcm)
            clips.append((f"{name}/чисто", text, pcm.astype(np.int16)))
            noise = rng.normal(0, np.sqrt(np.mean(pcm ** 2)) / 5.6, len(pcm))
            clips.append((f"{name}/шум", text, np.clip(pcm + noise, -32768, 32767).astype(np.int16)))
    return clips


def mic_clips(seconds: float) -> list[tuple[str, str, np.ndarray]]:
    import sounddevice as sd

    clips = []
    for text in PHRASES[:5]:
        input(f"\nНажмите Enter и скажите: «{text}» ")
        audio = sd.rec(int(seconds * RATE), samplerate=RATE, channels=1, dtype="int16", blocking=True)
        clips.append(("микрофон", text, audio[:, 0]))
    return clips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", type=float, help="записать свою речь: секунд на фразу")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()

    clips = mic_clips(args.mic) if args.mic else piper_clips()
    audio_seconds = sum(len(c[2]) for c in clips) / RATE
    print(f"Фраз: {len(clips)}, аудио: {audio_seconds:.0f} с, память до моделей: {rss_mb():.0f} МБ")

    engines = {"Vosk small": make_vosk}
    for folder in sorted((ROOT / "models").glob("sherpa-onnx-nemo-ctc-*giga-am*")):
        label = "GigaAM " + ("v3" if "v3" in folder.name else "v2")
        engines[label] = lambda folder=folder: make_gigaam(folder, args.threads)

    misses = []
    for label, factory in engines.items():
        t = time.monotonic()
        run = factory()
        load = time.monotonic() - t
        errors = words = 0
        noisy_errors = noisy_words = 0
        t = time.monotonic()
        for tag, ref, audio in clips:
            hyp = clean(run(audio))
            e, n = wer(ref, hyp)
            errors += e
            words += n
            if "шум" in tag:
                noisy_errors += e
                noisy_words += n
            if e and args.mic or (e and tag == "irina/шум"):
                misses.append(f"  {label:11} [{tag}] {ref!r} → {hyp!r}")
        spent = time.monotonic() - t
        noisy = f", с шумом {100 * noisy_errors / noisy_words:.1f}%" if noisy_words else ""
        print(f"{label:11} ошибок в словах {100 * errors / words:5.1f}%{noisy} | "
              f"секунда речи за {spent / audio_seconds:.3f} с | загрузка {load:.1f} с | пик памяти процесса {rss_mb():.0f} МБ")
    print("\nПримеры ошибок:")
    print("\n".join(misses[:24]) or "  нет")


if __name__ == "__main__":
    main()

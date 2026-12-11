"""Генерирует звуки ассистента через ElevenLabs Sound Effects (~8 кредитов за звук) и кладёт их в assets/sounds.

    .venv/bin/python scripts/make_sounds.py              # все наборы в samples/sfx для прослушивания
    .venv/bin/python scripts/make_sounds.py --use glass  # выбранный набор → assets/sounds (их и играет ассистент)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RATE = 24000
# Каждый сигнал: что он значит, длительность и громкость пика (dBFS). «Думаю» звучит часто — он самый тихий.
KINDS = {
    "wake": ("starting to listen, a short inviting rising gesture", 0.7, -14),
    "done": ("short soft confirmation tap, request received", 0.5, -16),
    "thinking": ("extremely subtle soft shimmer while processing, barely there, calm", 1.0, -26),
    "sleep": ("gentle falling two-note gesture, conversation finished, going idle", 0.8, -18),
    "error": ("soft low muted double tone, something went wrong, not alarming", 0.6, -16),
}
STYLES = {
    "glass": "clean glass bell and celesta, premium smart speaker interface sound, dry, modern",
    "wood": "soft wooden marimba and kalimba, warm and organic, cozy, close and dry",
    "synth": "warm analog synth pluck with a soft pad, minimal, like a modern operating system UI",
}


def generate(client, style: str, kind: str) -> np.ndarray:
    meaning, seconds, _ = KINDS[kind]
    prompt = f"{STYLES[style]}; {meaning}. Single short UI sound effect, no music, no voice, no background noise."
    pcm = b"".join(client.text_to_sound_effects.convert(
        text=prompt, duration_seconds=max(0.5, seconds), prompt_influence=0.7, output_format=f"pcm_{RATE}"))
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float64) / 32768


def polish(audio: np.ndarray, kind: str) -> np.ndarray:
    """Обрезает тишину, мягко гасит хвост и выравнивает громкость — чтобы наборы звучали ровно."""
    _, seconds, peak_db = KINDS[kind]
    loud = np.flatnonzero(np.abs(audio) > np.abs(audio).max() * 10 ** (-40 / 20))
    if len(loud):
        audio = audio[max(0, loud[0] - int(0.005 * RATE)): loud[-1] + 1]
    audio = audio[: int(seconds * 1.6 * RATE)]
    fade_in, fade_out = int(0.004 * RATE), min(len(audio) // 3, int(0.12 * RATE))
    audio[:fade_in] *= np.linspace(0, 1, fade_in)
    audio[-fade_out:] *= np.linspace(1, 0, fade_out) ** 2
    return audio / np.abs(audio).max() * 10 ** (peak_db / 20)


def save(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", choices=sorted(STYLES), help="сделать набор звуками ассистента")
    args = ap.parse_args()
    out = ROOT / "samples/sfx"
    if args.use:
        dest = ROOT / "assets/sounds"
        dest.mkdir(parents=True, exist_ok=True)
        for kind in KINDS:
            shutil.copy(out / args.use / f"{kind}.wav", dest / f"{kind}.wav")
        print(f"Набор «{args.use}» теперь звучит в ассистенте: {dest}")
        return

    from assistant.config import load_config
    from elevenlabs.client import ElevenLabs

    load_config()
    client = ElevenLabs(api_key=os.environ.get("ELEVEN_LABS_API_KEY") or os.environ["ELEVENLABS_API_KEY"], timeout=90)
    for style in STYLES:
        demo = []
        for kind in KINDS:
            path = out / style / f"{kind}.wav"
            if not path.exists():
                save(path, polish(generate(client, style, kind), kind))
            with wave.open(str(path)) as w:
                demo += [np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32767, np.zeros(int(0.7 * RATE))]
        save(out / f"demo_{style}.wav", np.concatenate(demo))  # все пять сигналов подряд: wake, done, thinking, sleep, error
        print(f"Набор «{style}»: {out / style}")


if __name__ == "__main__":
    main()

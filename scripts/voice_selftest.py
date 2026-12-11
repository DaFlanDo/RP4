"""Проверка голосового тракта без микрофона: Piper произносит фразу → Vosk её распознаёт → ассистент отвечает.

    .venv/bin/python scripts/voice_selftest.py            # молча
    .venv/bin/python scripts/voice_selftest.py --play     # с озвучкой ответов
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import ui  # noqa: E402
from assistant.config import load_config, resolve_path  # noqa: E402
from assistant.router import Assistant  # noqa: E402
from assistant.voice.asr import CommandRecognizer, refine_command  # noqa: E402

PHRASES = [
    "Малина, какая погода завтра в Казани?",
    "Малина, сколько будет двадцать пять умножить на четыре?",
    "Малина, поставь таймер на пять минут.",
    "Малина, какой курс доллара?",
    "Малина, который час?",
    "Малина, запомни, что я люблю чай с лимоном.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--play", action="store_true", help="проиграть ответы через динамик")
    args = ap.parse_args()

    import numpy as np
    from piper import PiperVoice
    from vosk import KaldiRecognizer, Model, SetLogLevel

    cfg = load_config()
    cfg["cache"]["db_path"] = str(Path(tempfile.mkdtemp()) / "selftest.db")  # настоящую память не трогаем
    SetLogLevel(-1)
    t0 = time.monotonic()
    voice = PiperVoice.load(str(resolve_path(cfg["tts"]["piper_model"])))
    model = Model(str(resolve_path(cfg["stt"]["model_path"])))
    ui.status(f"Модели загружены за {time.monotonic() - t0:.1f} с")

    recognizer = None
    if cfg["stt"].get("command_model"):
        recognizer = CommandRecognizer(cfg["stt"]["command_model"], 16000, cfg["stt"].get("command_threads", 3))
    speaker = None
    if args.play:
        from assistant.voice.tts import make_speaker
        speaker = make_speaker(cfg)
    assistant = Assistant(cfg)
    wake_re = re.compile(r"\b(" + "|".join(map(re.escape, cfg["assistant"]["wake_words"])) + r")\b")

    ok = 0
    for phrase in PHRASES:
        t0 = time.monotonic()
        chunks = list(voice.synthesize(phrase))
        audio = np.concatenate([np.frombuffer(c.audio_int16_bytes, dtype=np.int16) for c in chunks])
        rate = chunks[0].sample_rate
        t_tts = time.monotonic() - t0

        t0 = time.monotonic()
        rec = KaldiRecognizer(model, rate)  # Vosk сам пересчитывает частоту под модель
        pcm = audio.tobytes()
        for i in range(0, len(pcm), 8000):
            rec.AcceptWaveform(pcm[i:i + 8000])
        heard = json.loads(rec.FinalResult()).get("text", "")
        t_stt = time.monotonic() - t0

        m = wake_re.search(heard)
        command = heard[m.end():].strip() if m else ""
        ui.status(f"сказано:     {phrase}\nуслышано:    {heard!r}  (TTS {t_tts:.2f} с, STT {t_stt:.2f} с, "
                  f"аудио {len(audio) / rate:.1f} с)", "bold")
        if not command:
            ui.status("✗ wake-слово не распознано\n", "red")
            continue
        pcm16 = np.interp(np.arange(0, len(audio), rate / 16000), np.arange(len(audio)), audio).astype(np.int16).tobytes()
        t0 = time.monotonic()
        command = refine_command(recognizer, pcm16, command, cfg["assistant"]["wake_words"])
        ui.status(f"команда:     {command!r}  (GigaAM {time.monotonic() - t0:.2f} с)", "bold")
        reply = assistant.handle(command)
        ui.reply(reply)
        ok += reply.layer.startswith("rule")
        if speaker:
            speaker.say(reply.text)
    ui.status(f"Обработано правилами: {ok} из {len(PHRASES)}", "bold green" if ok == len(PHRASES) else "bold yellow")


if __name__ == "__main__":
    main()

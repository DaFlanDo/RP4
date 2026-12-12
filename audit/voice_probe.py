"""Локальная диагностика команды про Минск без микрофона, сети и записи звука."""
import argparse
from pathlib import Path
import sys

import numpy as np
from piper import PiperVoice

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant.config import load_config, resolve_path
from assistant.voice.asr import CommandRecognizer
from assistant.voice.conversation import wake_prefix, uncertain_wake_words
from assistant.voice import stt
from assistant.voice.stt import Listener, PhraseAssembler
from assistant.voice.turn import TurnDetector

RATE = 16000
WAKE = ["малина"]


def synth(voice, text):
    chunks = list(voice.synthesize(text))
    signal = np.concatenate([np.frombuffer(c.audio_int16_bytes, dtype="<i2") for c in chunks])
    pcm = np.interp(np.arange(0, len(signal), chunks[0].sample_rate / RATE), np.arange(len(signal)), signal)
    active = np.flatnonzero(abs(pcm) > 160)
    return pcm[max(0, active[0] - 160):active[-1] + 161]


def cases(voice):
    connected = synth(voice, "Малина, какая погода в Минске?")
    first = synth(voice, "Малина, какая погода?")
    last = synth(voice, "В Минске.")
    yield "слитно", connected
    for gap in (0.4, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0):
        yield f"пауза {gap}", np.concatenate([first, np.zeros(round(RATE * gap)), last])
    for gain in (0.2, 0.05, 0.02):
        yield f"хвост ×{gain}", np.concatenate([first, np.zeros(4000), last * gain])
    for snr in (15, 10, 5):
        sigma = np.sqrt(np.mean(connected ** 2)) * 10 ** (-snr / 20)
        yield f"шум {snr} дБ", connected + np.random.default_rng(42).normal(0, sigma, len(connected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--voices", nargs="+", default=["irina"])
    args = parser.parse_args()
    cfg = load_config(args.config)["stt"]
    judge = TurnDetector(cfg["turn_model"]).probability if cfg.get("turn_model") else None
    assembler = PhraseAssembler(judge, cfg["complete_pause_seconds"], cfg["unfinished_pause_seconds"],
                                cfg["end_pause_seconds"], set(WAKE), RATE, wake_pause=cfg["complete_pause_seconds"],
                                weather_pause=cfg.get("weather_pause_seconds", 1.6), preroll_seconds=3.0)
    listener = Listener(cfg["model_path"], RATE, assembler=assembler)
    local = CommandRecognizer(cfg["command_model"], RATE, cfg["command_threads"])
    listener.wake_gate = lambda t: wake_prefix(t, WAKE) or (cfg.get("wake_recovery", True)
                                                           and uncertain_wake_words(t, WAKE))
    finals = []
    stt.emit = lambda stage, model, text: finals.append(text) if stage == "Слышит" else None
    print("Паузы", assembler.complete_pause, assembler.unfinished_pause, assembler.fallback_pause)
    print("голос;условие;сегменты Vosk;фраза Listener;GigaAM по границам Vosk;GigaAM до конца буфера;GigaAM полный звук;хвост мс;проверка имени GigaAM")
    for name in args.voices:
        voice = PiperVoice.load(str(resolve_path(f"models/piper/ru_RU-{name}-medium.onnx")))
        for case, speech in cases(voice):
            listener.unmute()
            finals.clear()
            pcm = bytes(RATE * 2) + np.clip(speech, -32768, 32767).astype("<i2").tobytes() + bytes(5 * RATE * 2)
            step = listener.blocksize * 2
            reference = local.transcribe(pcm[:2 * (RATE + len(speech) + RATE // 4)])
            for pos in range(0, len(pcm) - step + 1, step):
                u = listener.process(pcm[pos:pos + step], 10 + (pos + step) / (RATE * 2))
                if u:
                    break
            clipped = extended = "-"
            tail = 0
            if u and wake_prefix(u.text, WAKE) and u.command_audio(1):
                clipped = local.transcribe(u.command_audio(1))
                extended = local.transcribe(u.audio[u.word_spans[1][1]:])
                tail = round((len(u.audio) - u.word_spans[-1][2]) / 32)
            check = "-"
            if u and not wake_prefix(u.text, WAKE):
                candidate = u.wake_audio(uncertain_wake_words(u.text, WAKE), RATE)
                check = local.transcribe(candidate) if candidate else "нет меток"
            print(name, case, " | ".join(finals), u.text if u else "—", clipped, extended, reference,
                  tail, check, sep=";", flush=True)


if __name__ == "__main__":
    main()

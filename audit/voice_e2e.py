"""Офлайн-проверка от синтетической речи до аргумента погоды. Запуск из корня проекта."""
import argparse
import io
import tempfile
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from piper import PiperVoice

from voice_probe import RATE, cases, synth
from assistant.__main__ import run_voice
from assistant.config import load_config, resolve_path
from assistant.router import Assistant
from assistant.voice import sounds, stt
from assistant.voice.tts import PrintSpeaker


def run(voices):
    cfg = load_config(Path(__file__).with_name("timing.yaml"))
    cfg["stt"].update(cloud=None, wake={"mode": "vosk"})
    cfg["assistant"].update(barge_in=False, followup_seconds=0)
    weather = Mock(return_value="Прогноз.")
    rows = []

    class Replay(stt.Listener):
        def utterances(self):
            for name in voices:
                voice = PiperVoice.load(str(resolve_path(f"models/piper/ru_RU-{name}-medium.onnx")))
                samples = list(cases(voice))
                for other in ("Марина", "Алина", "Машина"):
                    samples.append((other, synth(voice, f"{other}, какая погода в Минске?")))
                for case, speech in samples:
                    self.unmute()
                    weather.reset_mock()
                    pcm = bytes(RATE * 2) + np.clip(speech, -32768, 32767).astype("<i2").tobytes() + bytes(10 * RATE)
                    step = self.blocksize * 2
                    start = time.monotonic()
                    for pos in range(0, len(pcm) - step + 1, step):
                        phrase = self.process(pcm[pos:pos + step], start + (pos + step) / (RATE * 2))
                        if phrase:
                            yield phrase
                            break
                    city = weather.call_args.args[0] if weather.called else "-"
                    rows.append((name, case, phrase.text if phrase else "-", city))
                    yield stt.Utterance("малина стоп", b"", time.monotonic())

    with tempfile.TemporaryDirectory() as tmp:
        cfg["cache"]["db_path"] = str(Path(tmp) / "test.db")
        assistant = Assistant(cfg, client=Mock())
        assistant.toolbox.get_weather = weather
        with patch.object(stt, "Listener", Replay), patch.object(sounds, "play"), \
                patch("requests.sessions.Session.request", side_effect=RuntimeError("offline")), \
                redirect_stdout(io.StringIO()):
            run_voice(cfg, assistant, PrintSpeaker, threading.RLock(), {})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices", nargs="+", default=["irina"])
    args = parser.parse_args()
    print("голос;условие;фраза Listener;аргумент погоды")
    for row in run(args.voices):
        print(*row, sep=";")

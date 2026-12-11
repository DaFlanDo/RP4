import json
import struct
import sys
from types import SimpleNamespace

import pytest

from assistant.voice.stt import Listener, PhraseAssembler
from assistant.voice.wake import PorcupineWake


class FakePorcupine:
    sample_rate = 16000
    frame_length = 512

    def __init__(self):
        self.frames = []
        self.deleted = False

    def process(self, frame):
        self.frames.append(frame)
        return 0 if frame[0] == 42 else -1

    def delete(self):
        self.deleted = True


class FakeVosk:
    def AcceptWaveform(self, data):
        return struct.unpack_from("<h", data)[0] == 20

    def Result(self):
        return json.dumps({
            "text": "включи свет",
            "result": [
                {"word": "включи", "start": 0.020, "end": 0.064},
                {"word": "свет", "start": 0.064, "end": 0.088},
            ],
        })

    def PartialResult(self):
        return "{}"


def block(value, samples=512):
    return struct.pack(f"<{samples}h", *([value] * samples))


@pytest.mark.parametrize("primary", [False, True])
def test_porcupine_shares_capture_with_vosk_and_keeps_command(tmp_path, monkeypatch, primary):
    monkeypatch.setitem(sys.modules, "vosk", SimpleNamespace(
        Model=lambda _: object(), SetLogLevel=lambda _: None, KaldiRecognizer=lambda *_: FakeVosk(),
    ))
    detections = []
    monkeypatch.setattr("assistant.voice.stt.report_detection", lambda *args: detections.append(args))
    listener = Listener(str(tmp_path), assembler=PhraseAssembler(fallback_pause=0))
    listener.wake_gate = lambda _: False
    listener.enable_porcupine(PorcupineWake(FakePorcupine(), primary=primary), lambda _: True)

    wake_and_first_word = block(42)
    remainder = block(10)
    final = block(20)
    assert listener.process(wake_and_first_word, 1.032) is None
    assert listener.process(remainder, 1.064) is None
    utterance = listener.process(final, 1.096)

    assert detections == [("Porcupine", 1.032)]
    if primary:
        assert utterance.wake_offset == len(wake_and_first_word)
        assert utterance.audio == wake_and_first_word + remainder + final
        assert utterance.words_after_wake(listener.rate) == "включи свет"
    else:
        assert utterance is None


def test_porcupine_preserves_frame_split_and_falls_back_on_sdk_error(monkeypatch):
    engine = FakePorcupine()
    detector = PorcupineWake(engine, primary=True)
    assert detector.feed(block(42, 256), 1.016) is None
    assert detector.feed(block(43, 512), 1.048) == pytest.approx(1.032)
    assert engine.frames == [(42,) * 256 + (43,) * 256]

    def fail(_):
        raise RuntimeError("SDK error")

    monkeypatch.setattr(engine, "process", fail)
    assert detector.feed(block(43, 256), 1.064) is None
    assert engine.deleted and detector.engine is None

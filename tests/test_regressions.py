"""Проверки пограничных сценариев без устройств, платных API и пользовательской базы."""
import threading
import time
from unittest.mock import Mock

from assistant.config import load_config
from assistant.intents import IntentMatcher
from assistant.store import Store
from assistant.tools import Toolbox
from assistant.voice.audio import echo_cancellation_enabled
from assistant.voice.conversation import information_question, uncertain_wake_words, wake_prefix
from assistant.voice.stt import PhraseAssembler, Utterance
from assistant.voice.tts import ElevenLabsSpeaker


def test_recovery_requires_verification():
    names = ["малина"]
    assert wake_prefix("Ну, Малина, который час?", names)
    assert uncertain_wake_words("ма лина какая погода", names) == 2
    assert uncertain_wake_words("малины какая погода по минске", names) == 1
    assert uncertain_wake_words("машина едет домой", names) == 0
    assert uncertain_wake_words("малину я купил", names) == 0
    assert not wake_prefix("марина какая погода", names)
    assert not information_question("какая погода и включи свет")


def test_no_extra_background_for_cloud():
    spans = (("малина", 2, 6), ("погода", 6, 10))
    for offset in (None, 6):
        phrase = Utterance("малина погода", b"xxWAKETEXTCITY", word_spans=spans, wake_offset=offset)
        assert phrase.command_audio(1) == b"TEXT"
        assert phrase.command_audio(1, local=True) == b"TEXTCITY"
        assert phrase.command_audio(-1) == b""


def test_voice_resumes_before_vosk_partial():
    assembler = PhraseAssembler(fallback_pause=0.5)
    quiet = bytes(8000)
    sound = b"\x00\x10\x00\xf0" * 2000
    assert assembler.feed(quiet, "малина какая погода", "", 1) is None
    assert assembler.feed(quiet, None, "", 1.25) is None
    assert assembler.feed(sound, None, "", 1.5) is None
    assert assembler.feed(quiet, None, "", 1.75) is None
    assert assembler.feed(quiet, "в минске", "", 2) is None
    assert assembler.feed(quiet, None, "", 2.5).text.endswith("в минске")


def test_city_without_preposition_and_no_false_city():
    assert IntentMatcher._extract_city("какая погода минске") == "минске"
    for text in ("погода", "погода завтра", "погода сегодня", "погода сейчас"):
        assert not IntentMatcher._extract_city(text)


def test_auto_echo_requires_both_routes(monkeypatch):
    monkeypatch.setenv("PULSE_SOURCE", "rp4smart_aec_mic")
    monkeypatch.setenv("RP4SMART_PACAT", "/usr/bin/pacat")
    monkeypatch.delenv("PULSE_SINK", raising=False)
    assert not echo_cancellation_enabled("auto")
    monkeypatch.setenv("PULSE_SINK", "rp4smart_aec_speaker")
    assert echo_cancellation_enabled("auto")
    assert not echo_cancellation_enabled(False)


def test_two_processes_only_one_notification(tmp_path):
    cfg = load_config(tmp_path / "empty")
    path = tmp_path / "timer.db"
    db = Store(path)
    db.add_timer(time.time() + 360, "встреча")
    notify = Mock()
    first = Toolbox(cfg, db, notify)
    second = Toolbox(cfg, Store(path), notify)
    timers = [next(iter(t._timers.values())) for t in (first, second)]
    for timer in timers:
        timer.cancel()
    workers = [threading.Thread(target=timer.function) for timer in timers]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(2)
    assert not db.timers()
    notify.assert_called_once()
    first.cancel_timers()
    second.cancel_timers()


def test_reservations_release_even_on_exception(tmp_path):
    db = Store(tmp_path / "quota.db")
    second = Store(tmp_path / "quota.db")
    try:
        with db.reserve_step(0.7, 1, 60) as first:
            assert first
            with second.reserve_step(0.4, 1, 60) as other:
                assert not other
            raise TimeoutError
    except TimeoutError:
        pass
    with second.reserve_step(1, 1, 60) as released:
        assert released


def test_cache_size_limited_to_own_files(tmp_path):
    cfg = dict(voice_id="v", model_id="m", cache_dir=str(tmp_path), cache_max_mb=1)
    speaker = ElevenLabsSpeaker(cfg, Store(tmp_path / "usage.db"), Mock(), client=Mock())
    other = tmp_path / "other.pcm"
    other.write_bytes(b"untouched")
    for key in ["a", "b"]:
        speaker._cache_audio(speaker._path(key), bytes(800000))
    assert sum(p.stat().st_size for p in tmp_path.glob("*.pcm") if p != other) == 800000
    assert other.read_bytes() == b"untouched"


def test_cloud_fallback_uses_its_own_audio():
    from assistant.voice.asr import HybridRecognizer, refine_command

    cloud, local = Mock(), Mock()
    cloud.transcribe.side_effect = ConnectionError("offline")
    local.transcribe.return_value = "какая погода в минске"
    hybrid = HybridRecognizer(cloud, local)
    assert refine_command(hybrid, b"command", "", [], local_pcm=b"command+tail").endswith("минске")
    cloud.transcribe.assert_called_once_with(b"command")
    local.transcribe.assert_called_once_with(b"command+tail")


def test_late_wake_keeps_initial_audio():
    assembler = PhraseAssembler(fallback_pause=0, preroll_seconds=3)
    for i in range(8):
        assembler.feed(bytes([i + 1]) * 8000, None, "", 1 + i * 0.25)
    phrase = assembler.feed(bytes(8000), "мои на какая погода", "", 3.0)
    assert phrase.audio.startswith(b"\x01" * 8000)


def test_literal_fact_deletion_across_connections(tmp_path):
    store = Store(tmp_path / "facts.db")
    second = Store(tmp_path / "facts.db")
    store.add_fact("Я люблю Ёлки")
    store.add_fact("А_Б")
    assert second.forget_facts("елки") == 1
    assert store.facts() == ["А_Б"]
    assert store.kv_get("forgot_at") == second.kv_get("forgot_at")


def test_uncertain_city_requests_clarification():
    tools = Mock(home=None, room_temperature_available=False)
    matcher = IntentMatcher(tools, "Малина")
    assert matcher.match("какая погода видишь").intent == "weather_city"
    assert matcher.match("какая погода в ми").intent == "weather_city"
    tools.get_weather.assert_not_called()
    assert matcher.match("какая погода в тибете").intent == "weather"
    tools.get_weather.assert_called_once_with("тибете", 0)

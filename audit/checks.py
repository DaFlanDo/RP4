"""Дополнительные проверки аудита. Запуск из корня: python -m pytest -q audit/checks.py."""
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from assistant.config import load_config
from assistant.router import Assistant
from assistant.voice.tts import Speaker


@pytest.fixture
def app(tmp_path, monkeypatch):
    cfg = load_config(tmp_path / "empty.yaml")
    cfg["cache"]["db_path"] = str(tmp_path / "audit.db")
    cfg["llm"]["fallbacks"] = False
    client = Mock()
    client.with_options.return_value = client
    instance = Assistant(cfg, client=client)
    monkeypatch.setattr(instance.toolbox, "set_volume", Mock(return_value="Громкость изменена"))
    yield instance
    instance.toolbox.cancel_timers()


def response(text="Ответ", *, tool=None, args=None, searches=0):
    block = (SimpleNamespace(type="tool_use", id="call1", name=tool, input=args or {}) if tool
             else SimpleNamespace(type="text", text=text))
    usage = SimpleNamespace(input_tokens=100, output_tokens=20,
                            server_tool_use=SimpleNamespace(web_search_requests=searches))
    return SimpleNamespace(model="claude-sonnet-5-5", usage=usage, content=[block],
                           stop_reason="tool_use" if tool else "end_turn")


def test_failed_audio_keeps_timer(app):
    speaker = Speaker()
    speaker._say = Mock(side_effect=OSError("Нет звука"))
    tools = app.toolbox
    tools.notify = speaker.say
    tools.set_timer(600)
    timer_id = app.store.timers()[0][0]
    timer = tools._timers[timer_id]
    timer.cancel()
    timer.function()  # Вызываем обработчик синхронно, без ожидания
    speaker._say.assert_called_once()
    assert app.store.timers(), "Сбой озвучки привёл к удалению таймера"


def test_second_instance_can_cancel_timer(app):
    first = app.toolbox
    first.notify = Mock()
    first.set_timer(600)
    timer = next(iter(first._timers.values()))
    timer.cancel()
    second = Assistant(app.cfg, client=Mock())
    second.toolbox.cancel_timers()
    timer.function()
    first.notify.assert_not_called()


def test_forget_clears_outgoing_history(app):
    session = app.voice_session()
    session.handle("запомни что кота зовут Барсик")
    session.handle("забудь всё")
    assert app.store.facts() == []
    app._client.messages.create.return_value = response()
    session.handle("какая столица франции")
    messages = app._client.messages.create.call_args.kwargs["messages"]
    assert "барсик" not in str(messages).casefold()


def test_forget_invalidates_personal_answer(app):
    query = "что приготовить на ужин"
    app.voice_session().handle("запомни что люблю чечевицу")
    app._client.messages.create.side_effect = [response("Вы любите чечевицу."), response("Суп.")]
    assert app.voice_session().handle(query).text == "Вы любите чечевицу."
    app.voice_session().handle("забудь всё")
    assert app.store.facts() == []
    assert app.voice_session().handle(query).text == "Суп."


def test_forget_matches_literal_percent(app):
    app.handle("запомни что люблю чай")
    app.handle("забудь %")
    assert app.store.facts() == ["люблю чай"]


def test_completed_step_accounted_on_later_timeout(app):
    app._client.messages.create.side_effect = [response(tool="get_datetime"), TimeoutError()]
    app.handle("сколько дней до нового года")
    assert app._client.messages.create.call_count == 2
    assert app.store.spent_today() == pytest.approx(0.00006)


def test_no_extra_call_after_crossing_limit(app):
    app.cfg["llm"].update(daily_budget_usd=0.00004, hard_daily_limit_usd=0.00005)
    app._client.messages.create.side_effect = [response(tool="get_datetime"), response()]
    app.handle("сколько дней до нового года")
    assert app._client.messages.create.call_count <= 1


def test_server_search_not_cached(app):
    app._client.messages.create.return_value = response("Проверено поиском.", searches=1)
    reply = app.handle("сравни ноутбуки")
    assert reply.cost >= 0.01
    assert app.store.get_answer("сравни ноутбуки") is None


def test_no_success_confirmation_on_failed_tool(app):
    app._client.messages.create.side_effect = [
        response(tool="set_timer", args={"seconds": 0}), response("")]
    reply = app.handle("начни обратный отсчет")
    assert not app.store.timers()
    assert reply.text != "Готово."


def test_music_explanation_has_no_side_effects(app):
    music = app.toolbox.music
    music.url, music.player_id, music.token = "http://example.invalid", "test", "test"
    music.play = Mock(return_value=("Включаю", True))
    app._client.messages.create.side_effect = [
        response(tool="play_music", args={"query": "песня"}), response()]
    app.handle("как включить музыку")
    music.play.assert_not_called()


def test_music_timeout_preserves_local_recognition(app):
    music = app.toolbox.music
    music.url, music.player_id, music.token = "http://example.invalid", "test", "test"
    tracks = {"tracks": [{"name": "песня", "uri": "example:1", "artists": []}]}
    music._call = Mock(side_effect=[tracks, {}, tracks, requests.Timeout()])
    assert music.play("песня")[1]
    assert not music.play("песня")[1]
    assert music.playback_overlaps(time.monotonic())


def test_calculator_preserves_parentheses(app):
    assert app.handle("(2+3)*4").text == "Будет 20."


def test_repeat_after_clear_cache(app):
    message = app.handle("очисти кэш").text
    assert app.handle("повтори").text == message


def test_explicit_music_request_beats_weather(app):
    app.toolbox.get_weather = Mock(return_value="Прогноз")
    app.toolbox.music.play = Mock(return_value=("Включаю", True))
    reply = app.handle("включи песню Ветер")
    assert reply.layer == "rule:music"


def test_continuous_partial_has_limit():
    from assistant.voice.stt import PhraseAssembler
    assembler = PhraseAssembler()
    for i in range(1, 150):
        assembler.feed(bytes(8000), None, "малина", i * 0.25)
    assert len(assembler.audio) <= (assembler.MAX_SECONDS + assembler.PREROLL) * 32000


def test_stale_transcript_after_disabling_logging(app):
    app.cfg["assistant"]["transcript_days"] = 1
    app.handle("который час")
    app.store._exec("UPDATE requests SET ts=?", (time.time() - 3 * 86400,))
    app.cfg["assistant"]["transcript_days"] = 0
    app.handle("привет")
    assert app.store._exec("SELECT query FROM requests WHERE query IS NOT NULL") == []


def test_prefetch_and_speech_share_quota(app, tmp_path):
    import threading
    from assistant.voice.tts import ElevenLabsSpeaker

    started = threading.Event()
    release = threading.Event()
    sent = []

    def download(voice, *, text, **kwargs):
        sent.append(text)
        if text == "привет":
            started.set()
            release.wait(2)
        yield bytes(20)

    cfg = dict(app.cfg["tts"]["elevenlabs"], cache_dir=str(tmp_path), monthly_char_limit=8)
    client = Mock()
    client.text_to_speech.stream = download
    speaker = ElevenLabsSpeaker(cfg, app.store, Mock(), client=client)
    speaker._play = list
    worker = threading.Thread(target=speaker.prefetch, args=(["привет"],))
    worker.start()
    try:
        assert started.wait(1)
        speaker.say("пока")
    finally:
        release.set()
        worker.join(3)
    assert sum(map(len, sent)) <= 8


@pytest.mark.parametrize("name, tail", [("малинина", False), ("малина", True)])
def test_weather_request_reaches_minsk(app, monkeypatch, name, tail):
    """Только локальная модель. Слово «Минске» присутствует в звуке в обоих случаях."""
    import threading
    from assistant.__main__ import run_voice
    from assistant.voice import asr, sounds, stt
    from assistant.voice.tts import PrintSpeaker

    app.cfg["assistant"].update(barge_in=False, thinking_phrases=False)
    app.cfg["stt"].update(command_model="offline", cloud=None, turn_model=None)
    app.toolbox.get_weather = Mock(return_value="Прогноз для Минска")
    words = [name, "какая", "погода", "в", "минске"]
    if tail:
        words = words[:3]
    pcm = b"WAKEWHATWTHRIN  CITY"
    spans = tuple((w, i * 4, i * 4 + 4) for i, w in enumerate(words))
    phrase = stt.Utterance(" ".join(words), pcm, time.monotonic(), spans)

    def decode(data):
        result = []
        if b"WAKE" in data:
            result.append("малина")
        if b"WTHR" in data:
            result.append("какая погода")
        if b"CITY" in data:
            result.append("в минске")
        return " ".join(result)

    fake = Mock()
    fake.utterances.return_value = iter([phrase])
    monkeypatch.setattr(stt, "Listener", lambda *args, **kwargs: fake)
    monkeypatch.setattr(asr, "CommandRecognizer", lambda *args: SimpleNamespace(transcribe=decode))
    monkeypatch.setattr(asr, "emit", Mock())
    monkeypatch.setattr(sounds, "play", Mock())
    run_voice(app.cfg, app, PrintSpeaker, threading.RLock(), {})
    assert app.toolbox.get_weather.called, "После проверки имени команда пропала"
    assert app.toolbox.get_weather.call_args.args[0] in {"минске", "минск", "Минск"}

"""Тесты без сети и без трат: Claude заменён фейковым клиентом, погода и курсы — заглушками."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from assistant.config import load_config
from assistant.router import Assistant
from assistant.textutil import for_speech, normalize, plural, words_to_digits


# ---------- фейковый Claude ----------

def _usage(i=100, o=20, cr=0, cw=0):
    return NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=cr, cache_creation_input_tokens=cw,
              server_tool_use=None)


def text_resp(text, model="claude-haiku-5-5"):
    return NS(stop_reason="end_turn", model=model, usage=_usage(), content=[NS(type="text", text=text)])


def tool_resp(name, args, model="claude-haiku-5-5"):
    return NS(stop_reason="tool_use", model=model, usage=_usage(),
              content=[NS(type="tool_use", id=f"tu_{name}", name=name, input=args)])


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.messages = NS(create=self._create)
        self.beta = NS(messages=NS(create=self._create, stream=self._stream))
        self.messages.stream = self._stream
        self.options: list[dict] = []

    def with_options(self, **kw):
        self.options.append(kw)
        return self

    def _stream(self, **kw):
        resp = self._create(**kw)
        chunks = [b.text for b in resp.content if b.type == "text"]

        class Stream:
            text_stream = chunks

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                return resp
        return Stream()

    def _create(self, **kw):
        self.calls.append(kw)
        return self.responses.pop(0)


@pytest.fixture
def make(tmp_path):
    def _make(*responses):
        cfg = load_config(tmp_path / "none.yaml")
        cfg["cache"]["db_path"] = str(tmp_path / "test.db")
        client = FakeClient(*responses)
        cfg["llm"]["web_search_backend"] = "ddgs"  # без серверных инструментов, если тест не просит иного
        cfg["llm"]["tiers"]["fast"].update(model="claude-haiku-5-5", thinking="disabled")  # проверяем и передачу дальше
        a = Assistant(cfg, client=client)
        a.toolbox.get_weather = lambda city=None, day=0: f"погода:{city}:{day}"
        a.toolbox.get_currency_rates = lambda currencies=None, amount=1: f"курс:{','.join(currencies or [])}:{amount:g}"
        a.toolbox.set_volume = lambda level=None, delta=None: f"громкость:{level}:{delta}"
        return a, client
    return _make


# ---------- текст ----------

def test_words_to_digits():
    assert words_to_digits("двадцать пять умножить на четыре") == "25 умножить на 4"
    assert words_to_digits("таймер на сто двадцать секунд") == "таймер на 120 секунд"
    assert words_to_digits("две тысячи двадцать шесть") == "2026"
    assert words_to_digits("еще раз") == "еще раз"


def test_music_rules_choose_exact_track_and_stop_the_configured_player(make, monkeypatch):
    a, client = make()
    music = a.toolbox.music
    music.url, music.player_id, music.token = "http://127.0.0.1:8095", "living-room", "test"
    calls = []

    def call(command, args, timeout):
        calls.append((command, args))
        if command == "music/search":
            return {"tracks": [
                {"name": "Дежавю (Remix)", "artists": [{"name": "kizaru"}], "uri": "catalog://track/remix"},
                {"name": "Дежавю", "artists": [{"name": "kizaru"}], "uri": "catalog://track/original"},
            ]}

    monkeypatch.setattr(music, "_call", call)
    reply = a.handle("Включи Кизару Дежа вю!")
    assert reply.layer == "rule:music"
    assert reply.text == "Включаю kizaru — Дежавю."
    assert not reply.speak
    assert a.handle("стоп").layer == "rule:stop"
    assert not client.calls
    assert calls == [
        ("music/search", {"search_query": "kizaru дежавю", "media_types": ["track"], "limit": 10}),
        ("player_queues/play_media", {"queue_id": "living-room", "media": "catalog://track/original", "option": "replace"}),
        ("players/cmd/stop", {"player_id": "living-room"}),
    ]


def test_music_guard_ends_after_queue_is_idle(make, monkeypatch):
    from assistant.tools import music_assistant

    assistant, _ = make()
    music = assistant.toolbox.music
    music.url, music.player_id, music.token = "http://127.0.0.1:8095", "living-room", "test"
    now = [100.0]
    states = iter(("playing", "idle"))
    monkeypatch.setattr(music_assistant, "time", NS(monotonic=lambda: now[0]))
    monkeypatch.setattr(music_assistant.threading, "Thread", lambda target, daemon: NS(start=target))

    def call(command, args, timeout):
        if command == "music/search":
            return {"tracks": [{"name": "Дежавю", "uri": "catalog://track/test"}]}
        if command == "player_queues/get":
            assert args == {"queue_id": "living-room"}
            return {"state": next(states)}

    monkeypatch.setattr(music, "_call", call)
    assert music.play("Дежавю")[1]
    now[0] += 3
    music.refresh_playback(now[0])
    assert music.playback_overlaps(now[0])
    now[0] += 3
    music.refresh_playback(now[0])
    assert music.playback_overlaps(now[0])
    assert not music.playback_overlaps(now[0] + 1)


def test_music_rules_find_misheard_title_by_artist(make, monkeypatch):
    a, client = make()
    music = a.toolbox.music
    music.url, music.player_id, music.token = "http://127.0.0.1:8095", "living-room", "test"
    played = []

    def call(command, args, timeout):
        if command == "music/search":
            if args["search_query"] != "kizaru":
                return {"tracks": []}
            return {"tracks": [
                {"name": "Дежавю", "artists": [{"name": "Oxxxymiron"}], "uri": "catalog://track/other"},
                {"name": "Дежавю", "artists": [{"name": "kizaru"}], "uri": "catalog://track/requested"},
            ]}
        played.append(args["media"])

    monkeypatch.setattr(music, "_call", call)
    assert a.handle("Включи Кизару дежво").text == "Включаю kizaru — Дежавю."
    assert a.handle("Включи Кизару абракадабра").text.startswith("Не нашла трек")
    assert played == ["catalog://track/requested"]
    assert not client.calls


def test_music_rules_and_model_can_both_start_a_track(make, monkeypatch):
    a, client = make(
        tool_resp("play_music", {"query": "Кизару Дежавю"}),
        text_resp("Включаю Дежавю."),
    )
    music = a.toolbox.music
    music.url, music.player_id, music.token = "http://127.0.0.1:8095", "living-room", "test"
    played = []

    def play(query):
        played.append(query)
        return "Включаю Дежавю.", True

    monkeypatch.setattr(music, "play", play)
    assert a.handle("Можешь включить песню Кизару Дежавю?").layer == "rule:music"
    assert not client.calls
    reply = a.handle("Хочу послушать Дежавю Кизару")
    assert reply.tools_used == ["play_music"]
    assert played == ["Кизару Дежавю", "Кизару Дежавю"]
    assert a.store.get_answer("хочу послушать дежавю кизару") is None


def test_voice_accepts_followup_without_wake_word_after_reply():
    from assistant.voice.conversation import Conversation

    conversation = Conversation(["малина"], 12, followup_seconds=6)
    assert conversation.hear("малина который час", 1).kind == "command"
    conversation.answered(4, None)
    assert conversation.hear("какая погода", 11, started=9).kind == "command"
    conversation.answered(12, None)
    assert conversation.hear("что завтра", 19).kind == "ignore"
    assert conversation.hear("малина что завтра", 20).kind == "command"


def test_addressed_stop_is_distinct_from_ending_the_voice_conversation():
    from assistant.voice.conversation import Conversation

    conversation = Conversation(["малина"], 12)
    assert conversation.hear("стоп", 1).kind == "ignore"
    assert conversation.hear("Малина, стоп", 2).text == "стоп"
    assert conversation.hear("Малина, пока", 3).text == "пока"


def test_normalize_and_plural():
    assert normalize("Скажи, пожалуйста, который час?") == "который час"
    assert [plural(n, ("градус", "градуса", "градусов")) for n in (1, 2, 5, 11, 21, 104)] == \
        ["градус", "градуса", "градусов", "градусов", "градус", "градуса"]


def test_for_speech():
    s = for_speech("**Таймер** на 1 минуту, -5°C, 30%")
    assert "*" not in s and "одну минуту" in s and "минус пять" in s and "процентов" in s


# ---------- правила (слой 1) ----------

@pytest.mark.parametrize("query,layer,expected", [
    ("Который час?", "rule:time", "Сейчас"),
    ("какое сегодня число", "rule:date", "Сегодня"),
    ("сколько будет двадцать пять умножить на четыре", "rule:calc", "Будет 100."),
    ("посчитай 10 разделить на 4", "rule:calc", "Будет 2,5."),
    ("какая погода завтра в казани", "rule:weather", "погода:казани:1"),
    ("сколько градусов на улице", "rule:weather", "погода:Москва:0"),
    ("курс доллара", "rule:currency", "курс:USD:1"),
    ("сколько стоят сто евро", "rule:currency", "курс:EUR:100"),
    ("сделай погромче", "rule:volume", "громкость:None:10"),
    ("подбрось монетку", "rule:coin", ""),
    ("привет", "rule:greeting", ""),
])
def test_rules(make, query, layer, expected):
    a, client = make()
    r = a.handle(query)
    assert r.layer == layer and expected in r.text
    assert client.calls == []  # ни одного токена


def test_timer_with_label(make):
    a, _ = make()
    r = a.handle("напомни через десять минут выключить плиту")
    assert r.layer == "rule:timer" and "выключить плиту" in r.text
    assert a.handle("отмени таймеры").text == "Отменил таймер."


def test_weather_followup(make):
    a, client = make()
    a.handle("какая погода")
    assert a.handle("а завтра?").text == "погода:Москва:1"
    assert a.handle("а в питере").text == "погода:питере:1"
    assert client.calls == []


def test_memory(make):
    a, _ = make()
    a.handle("запомни, что я люблю кофе без сахара")
    assert "кофе без сахара" in a.handle("что ты обо мне помнишь").text


def test_word_problem_is_not_calc(make):
    a, client = make(text_resp("Через два часа."))
    r = a.handle("реши задачу поезд едет 60 км/ч сколько времени займут 120 км")
    assert r.layer.startswith("llm")


# ---------- кэш и LLM (слои 2-3) ----------

def test_llm_answer_is_cached(make):
    a, client = make(text_resp("Роман «Война и мир» написал Лев Толстой."), text_resp("Толстой."))
    r1 = a.handle("кто написал роман война и мир")
    assert r1.layer == "llm:fast" and r1.model == "claude-haiku-5-5" and r1.cost > 0
    r2 = a.handle("Кто написал роман «Война и мир»?")
    r3 = a.handle("кто написал война и мир роман")  # другой порядок слов
    assert r2.layer == "cache" and r3.layer.startswith("llm:") and len(client.calls) == 2


def test_prompt_structure_for_caching(make):
    a, client = make(text_resp("Ок."))
    a.handle("расскажи анекдот про программистов")
    call = client.calls[0]
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert len(call["system"]) == 1  # дата и факты — в сообщении, чтобы не сбивать кэш
    assert call["messages"][-2] == {"role": "user", "content": "расскажи анекдот про программистов"}
    assert call["messages"][-1]["role"] == "system" and "Сейчас" in call["messages"][-1]["content"]
    assert "temperature" not in call and call["output_config"]["effort"] == "low"
    assert [t["name"] for t in call["tools"]][-1] == "escalate"


def test_tool_loop_volatile_not_cached(make):
    a, client = make(tool_resp("get_datetime", {}), text_resp("До Нового года 63 дня."))
    r = a.handle("сколько дней осталось до нового года")
    assert r.tools_used == ["get_datetime"] and "63" in r.text
    second = client.calls[1]["messages"]
    assert second[-1]["content"][0]["type"] == "tool_result"
    a.handle("сколько дней осталось до нового года")
    assert len(client.calls) == 3  # не взято из кэша: ответ зависит от даты


def test_room_temperature_uses_claude_tool_instead_of_weather(make, monkeypatch):
    from assistant.tools.home_assistant import HomeAssistant

    a, client = make(tool_resp("get_room_temperature", {}), text_resp("Дома двадцать два градуса."))
    monkeypatch.setenv("HOME_ASSISTANT_TOKEN", "test-token")
    a.toolbox.home = HomeAssistant({"url": "http://127.0.0.1:8123", "temperature_entity": "sensor.room"})
    monkeypatch.setattr(a.toolbox.home, "_call", lambda path: {
        "state": "22.0", "attributes": {"unit_of_measurement": "°C"},
    })
    a.store.put_answer("какая сейчас температура", "Устаревший ответ.", "test", 120)

    assert a.handle("Какая сейчас температура?").tools_used == ["get_room_temperature"]
    result = client.calls[1]["messages"][-1]["content"][0]
    assert "22 °C" in result["content"]
    assert a.handle("Какая температура на улице?").layer == "rule:weather"


def test_home_assistant_light_checks_target_and_result(monkeypatch):
    from assistant.tools.home_assistant import HomeAssistant

    monkeypatch.setenv("HOME_ASSISTANT_TOKEN", "test-token")
    home = HomeAssistant({"url": "http://127.0.0.1:8123"})
    light = {"entity_id": "light.kitchen", "state": "off", "attributes": {"friendly_name": "Кухня"}}
    socket = {"entity_id": "switch.socket", "state": "off", "attributes": {"friendly_name": "Розетка"}}
    mutations = []

    def call(path, *, payload=None):
        if path == "states":
            return [light, socket]
        if payload:
            mutations.append((path, payload))
            light["state"] = "on"
        return light

    monkeypatch.setattr(home, "_call", call)
    assert "Уточните" in home.set_light("on", "Розетка")
    assert not mutations
    assert home.set_light("on") == "Лампа включена."
    assert mutations == [("services/light/turn_on", {"entity_id": "light.kitchen"})]


def test_warm_light_command_reaches_claude_instead_of_weather(make, monkeypatch):
    from assistant.tools.home_assistant import HomeAssistant

    args = {"state": "on", "color_temp_kelvin": 2700}
    a, client = make(tool_resp("set_light", args), text_resp("Включила тёплый свет."))
    a.toolbox.home = HomeAssistant({"url": "http://127.0.0.1:8123"})
    monkeypatch.setattr(a.toolbox.home, "set_light", lambda state, name, **settings:
                        f"{state} {settings['color_temp_kelvin']}")

    assert a.handle("Включи тёплый свет.").tools_used == ["set_light"]
    assert client.calls[1]["messages"][-1]["content"][0]["content"] == "on 2700"


def test_plain_light_power_command_uses_local_tool(make, monkeypatch):
    from assistant.tools.home_assistant import HomeAssistant

    a, client = make()
    a.toolbox.home = HomeAssistant({"url": "http://127.0.0.1:8123"})
    requests = []
    monkeypatch.setattr(a.toolbox.home, "set_light", lambda state, *args, **kwargs: requests.append(state) or state)

    assert a.handle("Выключи свет.").layer == "rule:light"
    assert a.handle("Включи лампочку.").layer == "rule:light"
    assert requests == ["off", "on"]
    assert not client.calls


def test_light_adjustments_check_reported_settings_when_already_on(monkeypatch):
    from assistant.tools.home_assistant import HomeAssistant

    monkeypatch.setenv("HOME_ASSISTANT_TOKEN", "test-token")
    home = HomeAssistant({"url": "http://127.0.0.1:8123", "light_entity": "light.kitchen"})
    updates = []
    light = {
        "entity_id": "light.kitchen", "state": "on",
        "attributes": {"supported_color_modes": ["hs"], "hs_color": [240, 100], "brightness": 128},
    }

    def call(path, *, payload=None):
        if payload:
            updates.append(payload)
        return light

    monkeypatch.setattr(home, "_call", call)
    monkeypatch.setattr("assistant.tools.home_assistant.time.sleep", lambda delay: None)
    assert "пока не подтвердила" in home.set_light("on", rgb_color=[255, 0, 0], brightness_step_pct=-10)
    assert updates == [{"entity_id": "light.kitchen", "rgb_color": [255, 0, 0], "brightness_pct": 40}]

    light["attributes"].update(hs_color=[358, 100], brightness=102)
    assert home.set_light("on", rgb_color=[255, 0, 0], brightness_pct=40) == (
        "Цвет лампы установлен. Яркость лампы — 40 процентов."
    )
    assert len(updates) == 1


def test_escalation_to_smart(make):
    a, client = make(tool_resp("escalate", {"reason": "сложно"}),
                     text_resp("Подробный ответ.", model="claude-sonnet-5-5"))
    r = a.handle("в чем смысл теоремы геделя о неполноте")
    assert r.layer == "llm:smart↑" and r.model == "claude-sonnet-5-5"
    assert client.calls[1]["model"] == "claude-sonnet-5-5"
    assert client.calls[1]["fallbacks"] == "default"
    assert all(t.get("name") != "escalate" for t in client.calls[1]["tools"])


def test_tier_choice(make):
    a, client = make(text_resp("Стих.", model="claude-sonnet-5-5"), text_resp("Ответ.", model="claude-opus-5-5"))
    assert a.handle("напиши стих про осень").layer == "llm:smart"
    assert a.handle("подумай хорошенько стоит ли учить rust").layer == "llm:expert"
    assert [c["model"] for c in client.calls] == ["claude-sonnet-5-5", "claude-opus-5-5"]


def test_budget_downgrade(make, monkeypatch):
    a, client = make(text_resp("Коротко."))
    monkeypatch.setattr(a.store, "spent_today", lambda: 0.5)
    assert a.handle("напиши стих про осень").layer == "llm:fast"
    monkeypatch.setattr(a.store, "spent_today", lambda: 5.0)
    assert a.handle("напиши ещё один").layer == "budget"


def test_history_is_text_only(make):
    a, client = make(text_resp("Меня зовут Малина."), text_resp("Вы спрашивали моё имя."))
    a.handle("расскажи о себе")
    a.handle("о чем я тебя спрашивал")
    msgs = client.calls[1]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "system"]
    assert all(isinstance(m["content"], str) for m in msgs)  # в истории только текст


# ---------- веб-поиск ----------

@pytest.fixture
def anthropic_search(make):
    def _make(*responses):
        a, client = make(*responses)
        a.cfg["llm"]["web_search_backend"] = "anthropic"
        return a, client
    return _make


def search_resp(model="claude-sonnet-5-5", stop="end_turn"):
    """Так выглядит ответ с поиском: блоки поиска + текст, разбитый на куски по цитатам."""
    return NS(stop_reason=stop, model=model, usage=_usage(i=3000, o=60), content=[
        NS(type="server_tool_use", id="srv_1", name="web_search", input={"query": "матч"}),
        NS(type="web_search_tool_result", tool_use_id="srv_1", content=[]),
        NS(type="text", text="Вчера «Зенит» "),
        NS(type="text", text="обыграл «Спартак» 2:1", citations=[NS(url="https://example.com")]),
        NS(type="text", text="."),
    ])


def test_fresh_question_goes_to_search_tier(anthropic_search):
    a, client = anthropic_search(search_resp())
    r = a.handle("кто выиграл вчерашний матч зенита")
    assert r.layer == "llm:smart" and r.text == "Вчера «Зенит» обыграл «Спартак» 2:1."
    call = client.calls[0]
    search = next(t for t in call["tools"] if t.get("type", "").startswith("web_search"))
    assert search["max_uses"] == 2 and search["user_location"]["city"] == "Москва"
    assert "web_search" in call["system"][0]["text"]
    a.handle("кто выиграл вчерашний матч зенита")
    assert len(client.calls) == 2  # свежие новости не кэшируются


def test_pause_turn_is_resumed(anthropic_search):
    a, client = anthropic_search(search_resp(stop="pause_turn"), text_resp("Готово.", model="claude-sonnet-5-5"))
    assert a.handle("какие последние новости про марс").text == "Готово."
    assert client.calls[1]["messages"][-1]["role"] == "assistant"


def test_haiku_escalates_fresh_questions(anthropic_search):
    a, client = anthropic_search(text_resp("Привет."))
    a.handle("расскажи анекдот про котов")
    system = client.calls[0]["system"][0]["text"]
    assert "веб-поиск" in system
    assert all(not t.get("type", "").startswith("web_search") for t in client.calls[0]["tools"])


def test_search_disabled(make):
    a, client = make(text_resp("Не знаю свежих новостей."))
    a.cfg["llm"]["web_search"] = False
    assert a.handle("какие последние новости про марс").layer == "llm:fast"
    call = client.calls[0]
    assert "веб-поиск" not in call["system"][0]["text"]
    assert all(not t.get("type", "").startswith("web_search") for t in call["tools"])


def test_own_search_on_cheap_tier(make, monkeypatch):
    from assistant.tools import websearch
    monkeypatch.setattr(websearch, "search", lambda q, store: f"найдено:{q}")
    a, client = make(tool_resp("web_search", {"query": "космос"}), text_resp("Запустили ракету."))
    r = a.handle("что интересного ты можешь сказать про марсоход")
    assert r.layer == "llm:fast" and r.tools_used == ["web_search"]  # хватает Haiku
    assert client.calls[1]["messages"][-1]["content"][0]["content"] == "найдено:космос"
    tools = client.calls[0]["tools"]
    assert any(t["name"] == "web_search" and "type" not in t for t in tools)


def test_fresh_question_is_searched_by_router(make, monkeypatch):
    from assistant.tools import websearch
    seen = []
    monkeypatch.setattr(websearch, "search", lambda q, store: seen.append(q) or "ракета взлетела")
    a, client = make(text_resp("Взлетела ракета."), text_resp("Интерстеллар."))
    r = a.handle("какие последние новости про космос")
    assert seen == ["какие последние новости про космос"] and r.tools_used == ["web_search"]
    assert "ракета взлетела" in client.calls[0]["messages"][-1]["content"]
    a.handle("посоветуй хороший фильм про космос")
    assert len(seen) == 1  # обычный вопрос без поиска


def test_search_failure_is_admitted(make, monkeypatch):
    from assistant.tools import websearch
    def boom(*a, **k):
        raise OSError("нет сети")
    monkeypatch.setattr(websearch, "search", boom)
    a, client = make(text_resp("Не могу проверить."))
    assert a.handle("кто выиграл вчерашний матч").layer == "llm:fast"
    assert "Поиск сейчас недоступен" in client.calls[0]["messages"][-1]["content"]


# ---------- задержка: поток и озвучка по предложениям ----------

class FakeSpeaker:
    def __init__(self):
        self.said = []

    def say(self, text):
        self.said.append(text)


def test_split_ready_keeps_incomplete_tail():
    from assistant.voice.stream import split_ready
    done, tail = split_ready("Сегодня хорошая погода. Завтра буд")
    assert done == ["Сегодня хорошая погода."] and tail == "Завтра буд"
    assert split_ready("Да. ") == ([], "Да. ")  # короткий обрывок ждёт продолжения
    assert split_ready("Температура 2,5 градуса") == ([], "Температура 2,5 градуса")


def test_speech_stream_speaks_sentences_in_order():
    from assistant.voice.stream import SpeechStream
    sp = FakeSpeaker()
    s = SpeechStream(sp)
    for chunk in ["Первое пред", "ложение тут. Втор", "ое предложение ", "без точки"]:
        s.feed(chunk)
    s.finish()
    assert sp.said == ["Первое предложение тут.", "Второе предложение без точки"]


def test_thinking_cue_stops_when_answer_starts():
    import time
    from assistant.voice.stream import SpeechStream
    cues = []
    s = SpeechStream(FakeSpeaker(), cue=lambda n: cues.append(n), cue_after=0.02, cue_every=0.02)
    time.sleep(0.09)
    s.feed("Ответ готов и он длинный. ")
    n = len(cues)
    time.sleep(0.06)
    s.finish()
    assert n >= 2 and len(cues) <= n + 1  # один сигнал мог уже выполняться в момент прихода текста


def test_no_cue_for_fast_answers():
    import time
    from assistant.voice.stream import SpeechStream
    cues = []
    s = SpeechStream(FakeSpeaker(), cue=lambda n: cues.append(n), cue_after=0.05)
    s.stop_cue()
    time.sleep(0.08)
    s.finish()
    assert cues == []


def test_light_command_speaks_only_confirmation(make, monkeypatch):
    from assistant.__main__ import respond
    from assistant.tools.home_assistant import HomeAssistant
    from assistant.voice import waiting

    call = tool_resp("set_light", {"state": "on", "rgb_color": [255, 0, 0]})
    call.content.insert(0, NS(type="text", text="Так, минутку. Сейчас изменю цвет. "))
    a, _ = make(call, text_resp("Включила красный свет."))
    a.toolbox.home = HomeAssistant({"url": "http://127.0.0.1:8123"})
    monkeypatch.setattr(a.toolbox.home, "set_light", lambda *args, **kwargs: "Цвет лампы установлен.")

    def unexpected_cue(*args, **kwargs):
        pytest.fail("A direct light command must not schedule a waiting cue")

    monkeypatch.setattr(waiting, "WaitingCue", unexpected_cue)
    speaker = FakeSpeaker()
    assert respond(a.cfg, a, speaker, "Включи красный свет.").tools_used == ["set_light"]
    assert speaker.said == ["Включила красный свет."]


def test_light_followup_waits_for_existing_cue_before_switching(make, monkeypatch):
    import threading

    from assistant.__main__ import respond
    from assistant.tools.home_assistant import HomeAssistant
    from assistant.voice import waiting
    from assistant.voice.stream import SpeechStream

    events = []
    started, release = threading.Event(), threading.Event()
    a, _ = make(tool_resp("set_light", {"state": "on"}), text_resp("Включила синий свет."))
    a.cfg["assistant"]["thinking_cue_seconds"] = 0.001
    a.toolbox.home = HomeAssistant({"url": "http://127.0.0.1:8123"})

    def cue(n):
        started.set()
        release.wait(1)
        events.append("cue finished")

    def set_light(*args, **kwargs):
        events.append("light changed")
        return "Цвет лампы установлен."

    create = a.brain._create

    def wait_for_cue(*args, **kwargs):
        assert started.wait(1)
        return create(*args, **kwargs)

    stop_cue = SpeechStream.stop_cue

    def release_cue(stream, *, wait=False):
        if wait:
            release.set()
        stop_cue(stream, wait=wait)

    monkeypatch.setattr(waiting, "WaitingCue", lambda *args, **kwargs: cue)
    monkeypatch.setattr(a.toolbox.home, "set_light", set_light)
    monkeypatch.setattr(a.brain, "_create", wait_for_cue)
    monkeypatch.setattr(SpeechStream, "stop_cue", release_cue)
    speaker = FakeSpeaker()
    respond(a.cfg, a, speaker, "А теперь синий.")
    assert events == ["cue finished", "light changed"]
    assert speaker.said == ["Включила синий свет."]


def test_streaming_reaches_on_text_with_tools(make):
    a, client = make(tool_resp("get_datetime", {}), text_resp("Сейчас вечер. "))
    chunks = []
    r = a.handle("в какое время суток лучше гулять", on_text=chunks.append)
    assert chunks == ["Сейчас вечер. "] and r.text == "Сейчас вечер."
    assert client.options[0]["timeout"] == 20 and client.options[0]["max_retries"] == 1


def test_rule_answer_does_not_stream(make):
    a, client = make()
    chunks = []
    assert a.handle("который час", on_text=chunks.append).layer == "rule:time" and chunks == []


def test_respond_speaks_rule_and_streamed_answer_once(make):
    from assistant.__main__ import respond
    a, _ = make(text_resp("Ответ модели достаточно длинный."))
    sp = FakeSpeaker()
    sp.cue = lambda *args: None
    respond(a.cfg, a, sp, "привет")
    assert len(sp.said) == 1  # правило озвучено целиком
    respond(a.cfg, a, sp, "посоветуй хороший фильм")
    assert sp.said[-1] == "Ответ модели достаточно длинный." and len(sp.said) == 2  # без повтора


def test_time_rule_does_not_hijack_questions(make):
    a, client = make(text_resp("Лучше утром."))
    assert a.handle("в какое время суток лучше гулять").layer == "llm:fast"
    assert a.handle("сколько сейчас времени").layer == "rule:time"


# ---------- ElevenLabs ----------

class FakeEleven:
    def __init__(self, error=None):
        self.calls = []
        self.error = error
        self.text_to_speech = NS(stream=self._stream)

    def _stream(self, voice_id, text, model_id, output_format, request_options=None):
        self.calls.append(text)
        if self.error:
            raise self.error
        yield b"\x01\x00\x02"
        yield b"\x00"


@pytest.fixture
def eleven(tmp_path):
    from assistant.store import Store
    from assistant.voice.tts import ElevenLabsSpeaker

    def _make(client, limit=0):
        fb = FakeSpeaker()
        fb._say = fb.say
        fb.stop = lambda: None
        cfg = {"voice_id": "v", "model_id": "m", "monthly_char_limit": limit, "cache_dir": str(tmp_path / "tts")}
        sp = ElevenLabsSpeaker(cfg, Store(tmp_path / "t.db"), fb, client=client)
        sp.played = []
        sp._play = lambda chunks: sp.played.append(b"".join(chunks))
        return sp, fb
    return _make


def test_eleven_second_time_comes_from_disk(eleven):
    client = FakeEleven()
    sp, fb = eleven(client)
    sp.say("Привет, мир")
    sp.say("Привет, мир")
    assert client.calls == ["Привет, мир"] and sp.played == [b"\x01\x00\x02\x00"] * 2
    assert sp.chars_used() == len("Привет, мир") and fb.said == []


def test_eleven_paid_plan_error_switches_to_fallback_for_good(eleven):
    err = Exception("нужен тариф")
    err.status_code = 402
    client = FakeEleven(err)
    sp, fb = eleven(client)
    sp.say("Первая фраза")
    sp.say("Вторая фраза")
    assert fb.said == ["Первая фраза", "Вторая фраза"] and len(client.calls) == 1


def test_eleven_network_error_retries_next_phrase(eleven):
    client = FakeEleven(ConnectionError("нет сети"))
    sp, fb = eleven(client)
    sp.say("Первая фраза")
    sp.say("Вторая фраза")
    assert len(fb.said) == 2 and len(client.calls) == 2 and sp.chars_used() == 0


def test_eleven_monthly_limit(eleven):
    client = FakeEleven()
    sp, fb = eleven(client, limit=10)
    sp.say("Короткая")
    sp.say("Слишком длинная фраза")
    assert client.calls == ["Короткая"] and fb.said == ["Слишком длинная фраза"]


# ---------- точное распознавание команды ----------

def test_strip_wake():
    from assistant.voice.asr import strip_wake
    wake = ["малина", "компьютер"]
    assert strip_wake("Малина, который час?", wake) == "который час"
    assert strip_wake("скажи малина какая погода", wake) == "какая погода"
    assert strip_wake("малино который час", wake + ["малино"]) == "который час"
    assert strip_wake("который час", wake) == "который час"
    assert strip_wake("малина", wake) == ""


def test_refine_command_falls_back_to_vosk():
    from assistant.voice.asr import refine_command
    wake = ["малина"]
    good = NS(transcribe=lambda pcm: "малина кто написал войну и мир")
    assert refine_command(good, b"", "кто написал вайну", wake) == "кто написал войну и мир"
    assert refine_command(None, b"", "черновик", wake) == "черновик"
    silent = NS(transcribe=lambda pcm: "малина")
    assert refine_command(silent, b"", "черновик", wake) == "черновик"
    def boom(pcm):
        raise RuntimeError("сбой")
    assert refine_command(NS(transcribe=boom), b"", "черновик", wake) == "черновик"


# ---------- провайдер: Haiku без текста и настройка размышлений ----------

def test_empty_haiku_answer_escalates(make):
    only_thinking = NS(stop_reason="max_tokens", model="claude-haiku-5-5", usage=_usage(),
                       content=[NS(type="thinking", thinking="...")])
    a, client = make(only_thinking, text_resp("Длинный рассказ.", model="claude-sonnet-5-5"))
    r = a.handle("расскажи историю про кота")
    assert r.layer == "llm:smart↑" and r.text == "Длинный рассказ."


def test_tier_thinking_setting(make):
    a, client = make(text_resp("Ок."), text_resp("Стих.", model="claude-sonnet-5-5"))
    a.handle("посоветуй хороший фильм")
    assert client.calls[0]["thinking"] == {"type": "disabled"}
    a.handle("напиши стих про осень")
    assert "thinking" not in client.calls[1]


def test_no_escalation_when_next_tier_is_same_model(make):
    a, client = make(text_resp("Ответ.", model="claude-sonnet-5-5"))
    a.cfg["llm"]["tiers"]["fast"] = dict(a.cfg["llm"]["tiers"]["smart"])
    r = a.handle("посоветуй хороший фильм")
    assert r.layer == "llm:fast" and r.model == "claude-sonnet-5-5"
    assert all(t.get("name") != "escalate" for t in client.calls[0]["tools"])
    assert "Ты — быстрая модель" not in client.calls[0]["system"][0]["text"]


def test_shipped_config_uses_sonnet_for_regular_questions():
    fast = load_config("/nonexistent.yaml")["llm"]["tiers"]["fast"]
    assert fast["model"] == "claude-sonnet-5-5" and "thinking" not in fast


# ---------- режим разговора и перебивание ----------

def test_conversation_window():
    from assistant.voice.conversation import Conversation
    c = Conversation(["малина"], 15)
    assert c.hear("какая погода", 0).kind == "ignore"           # без обращения и без разговора
    assert c.hear("малина какая погода", 0).text == "какая погода"
    assert c.hear("я сейчас по телефону", 10).kind == "ignore"
    assert c.hear("я купил компьютер вчера", 12).kind == "ignore"
    assert c.hear("малиновое варенье на столе", 12).kind == "ignore"
    assert c.hear("малина", 30).kind == "wake"
    assert c.hear("время", 31).text == "время"
    assert c.hear("я перезвоню", 32).kind == "ignore"


def test_clarification_is_typed_one_use_and_cancellable(make):
    from assistant.voice.conversation import Conversation
    c = Conversation(["малина"], 12)
    assistant, _ = make()
    question = assistant.handle("поставь таймер")
    c.open(10, question.clarification)
    assert c.hear("через пять минут перезвоню", 11).kind == "ignore"
    answer = c.hear("на пять минут", 12)
    assert answer.kind == "answer"
    assert assistant.handle(answer.text).layer == "rule:timer"
    assert c.hear("на пять минут", 13).kind == "ignore"
    c.open(20, question.clarification)
    assert c.hear("стоп", 21).kind == "stop"
    assert c.hear("пять минут", 22).kind == "ignore"
    assistant.toolbox.cancel_timers()


class StopSpeaker:
    def __init__(self):
        self.stopped = 0

    def stop(self):
        self.stopped += 1


def test_barge_in_stops_speech_and_queue():
    from assistant.voice.conversation import BargeIn
    from assistant.voice.stream import Interrupted, SpeechStream
    sp = StopSpeaker()
    b = BargeIn(sp, ["малина"])
    s = SpeechStream(FakeSpeaker())
    b.stream = s
    assert b.heard("стоп") and sp.stopped == 1 and s.cancelled
    with pytest.raises(Interrupted):
        s.feed("Ещё одно предложение. ")
    assert not b.heard("стоп")  # второй раз не срабатывает
    s.finish()


def test_echo_cancelled_barge_in_preserves_command_from_before_wake_detection(tmp_path, monkeypatch):
    import sys

    from assistant.voice.conversation import BargeIn
    from assistant.voice.stt import Listener

    monkeypatch.setitem(sys.modules, "vosk", NS(
        Model=lambda path: object(), KaldiRecognizer=lambda model, rate: object(), SetLogLevel=lambda level: None,
    ))
    listener = Listener(str(tmp_path), retain_interruptions=True)
    speaker = StopSpeaker()
    barge = BargeIn(speaker, ["малина"], on_wake=listener.keep_interruption)

    listener._callback(b"old", 0, None, None)
    listener.mute()
    listener._callback(b"wake", 0, None, None)
    listener._callback(b"command start", 0, None, None)
    assert barge.heard("малина") and speaker.stopped == 1
    listener._callback(b"command end", 0, None, None)
    listener.unmute()

    assert [audio for audio, _ in listener._q.queue] == [b"wake", b"command start", b"command end"]
    listener.mute()
    listener._callback(b"speaker echo", 0, None, None)
    listener.unmute()
    assert listener._q.empty()


def test_barge_in_ignores_own_words():
    from assistant.voice.conversation import BargeIn
    b = BargeIn(StopSpeaker(), ["малина"])
    b.speaking = "Меня зовут Малина, хватит вопросов."
    assert not b.heard("малина") and not b.heard("хватит")
    assert b.heard("стоп")


def test_respond_interrupted_mid_answer(make):
    from assistant.__main__ import respond
    from assistant.voice.conversation import BargeIn

    class TalkingSpeaker(FakeSpeaker):
        def cue(self, *a):
            pass

        def stop(self):
            pass

    sp = TalkingSpeaker()
    b = BargeIn(sp, ["малина"])
    a, client = make(text_resp("Первое предложение длинное. Второе предложение длинное. "))
    original = sp.say
    def say_then_interrupt(text):
        original(text)
        b.heard("стоп")
    sp.say = say_then_interrupt
    r = respond(a.cfg, a, sp, "расскажи что-нибудь интересное", b)
    assert sp.said == ["Первое предложение длинное."] and r.layer == "rule:stop" and not r.speak


def test_stop_detector_matches_by_stem():
    from assistant.voice.stt import StopDetector
    d = object.__new__(StopDetector)
    d.words = ["стоп", "хватит", "малина"]
    assert d._match("ну хвати уже") == "хватит"
    assert d._match("Малина, стоп") == "стоп" or d._match("Малина, стоп") == "малина"
    assert d._match("сегодня солнечно") is None


def test_addressed_stop_requires_the_wake_word_even_during_playback(tmp_path, monkeypatch):
    import json
    import sys

    from assistant.voice.stt import Listener

    heard = iter(("стоп", "малина", "малина стоп"))
    monkeypatch.setitem(sys.modules, "vosk", NS(
        Model=lambda path: object(),
        KaldiRecognizer=lambda *args: NS(
            AcceptWaveform=lambda data: True,
            Result=lambda: json.dumps({"text": next(heard)}),
        ),
        SetLogLevel=lambda level: None,
    ))
    listener = Listener(str(tmp_path))
    listener.enable_stop_words(["стоп", "малина"], lambda _: None, lambda _: "Малина, стоп", ["малина стоп"])
    detector = listener._addressed_stop
    assert detector.feed(b"a") is None
    assert detector.feed(b"b") is None
    utterance = listener.process(b"c", 1.0)
    assert utterance.text == "малина стоп"
    assert utterance.ended == 1.0


# ---------- пока модель думает ----------

class CueSpeaker(FakeSpeaker):
    def __init__(self):
        super().__init__()
        self.cues = []

    def cue(self, kind, device=None, variant=None):
        self.cues.append((kind, variant))


def test_waiting_cue_search_speaks_first(monkeypatch):
    import random
    from assistant.voice import waiting
    sp = CueSpeaker()
    w = waiting.WaitingCue(sp, searching=True, rng=random.Random(1))
    w(0)
    w(1)
    assert sp.said[0] in waiting.SEARCH_PHRASES and sp.cues == [("thinking", 1)]


def test_waiting_cue_regular_question_timeline(monkeypatch):
    import random
    from assistant.voice import waiting
    sp = CueSpeaker()
    w = waiting.WaitingCue(sp, rng=random.Random(1))
    clock = [w.start]
    monkeypatch.setattr(waiting.time, "monotonic", lambda: clock[0])
    for n, at in enumerate((1.5, 2.5, 4.5, 7.5, 12.5, 15.5)):
        clock[0] = w.start + at
        w(n)
    assert sp.cues == [("thinking", 0), ("thinking", 1), ("thinking", 3), ("thinking", 5)]
    assert sp.said[0] in waiting.THINK_PHRASES and sp.said[1] in waiting.LONG_PHRASES


def test_waiting_cue_without_phrases():
    from assistant.voice.waiting import WaitingCue
    sp = CueSpeaker()
    w = WaitingCue(sp, searching=True, phrases=False)
    w(0)
    assert sp.said == [] and sp.cues == [("thinking", 0)]


def test_needs_search(make):
    a, _ = make()
    assert a.needs_search("Кто выиграл вчерашний матч?")
    assert not a.needs_search("Почему небо голубое?")


def test_eleven_prefetch_caches_without_playing(eleven):
    client = FakeEleven()
    sp, fb = eleven(client)
    sp.prefetch(["Секунду.", "Секунду."])
    sp.say("Секунду.")
    assert client.calls == ["Секунду."] and sp.played == [b"\x01\x00\x02\x00"]


def test_thinking_sounds_are_pleasant_and_vary():
    import numpy as np
    from assistant.voice import sounds
    a, b = sounds.render("thinking", 0), sounds.render("thinking", 1)
    assert a.dtype == np.int16 and 0.5 < len(a) / sounds.RATE < 1.5
    assert np.abs(a).max() < 0.15 * 32767  # тихо
    assert not np.array_equal(a, b)        # каждый раз чуть по-другому


# ---------- паузы внутри фразы ----------

def _assembler(judge=None, **kw):
    from assistant.voice.stt import PhraseAssembler
    return PhraseAssembler(judge, complete_pause=0.25, unfinished_pause=3.0, fallback_pause=1.0, immediate={"малина"}, **kw)


def _run_timeline(asm, events, until):
    """events: {время: (final, partial)}; кусок звука — каждые 0,25 с."""
    out, t = [], 0.0
    while t <= until:
        final, partial = events.get(round(t, 2), (None, ""))
        u = asm.feed(b"\x00\x00", final, partial, t)
        if u:
            out.append((round(t, 2), u.text))
        t = round(t + 0.25, 2)
    return out


def test_pause_inside_phrase_is_glued():
    asm = _assembler()
    events = {0.5: (None, "поставь"), 1.0: ("поставь будильник", ""), 1.75: (None, "на семь"), 2.25: ("на семь утра", "")}
    assert _run_timeline(asm, events, 5) == [(3.25, "поставь будильник на семь утра")]


def test_model_says_unfinished_waits_longer():
    verdicts = iter([0.1, 0.9])  # «поставь будильник на…» — не закончено; «…семь утра» — закончено
    asm = _assembler(judge=lambda audio: next(verdicts))
    events = {1.0: ("поставь будильник на", ""), 3.0: (None, "семь"), 3.25: ("семь утра", "")}
    assert _run_timeline(asm, events, 6) == [(3.5, "поставь будильник на семь утра")]


def test_model_says_finished_answers_fast():
    asm = _assembler(judge=lambda audio: 0.95)
    assert _run_timeline(asm, {1.0: ("какая погода", "")}, 3) == [(1.25, "какая погода")]


def test_model_unfinished_gives_up_after_wait():
    asm = _assembler(judge=lambda audio: 0.1)
    assert _run_timeline(asm, {1.0: ("кто написал", "")}, 6) == [(4.0, "кто написал")]


def test_model_failure_falls_back_to_fixed_pause():
    def boom(audio):
        raise RuntimeError("сбой")
    asm = _assembler(judge=boom)
    assert _run_timeline(asm, {1.0: ("какая погода", "")}, 3) == [(2.0, "какая погода")]


def test_separate_questions_stay_separate():
    asm = _assembler()
    events = {1.0: ("какая погода", ""), 4.0: ("который час", "")}
    assert _run_timeline(asm, events, 6) == [(2.0, "какая погода"), (5.0, "который час")]


def test_wake_word_alone_is_immediate():
    asm = _assembler(judge=lambda audio: 0.0)
    assert _run_timeline(asm, {1.0: ("малина", "")}, 2) == [(1.0, "малина")]


def test_wake_pause_keeps_command_after_separate_vosk_segment():
    asm = _assembler(judge=lambda audio: 0.95, wake_pause=0.9)
    events = {1.0: ("малина", ""), 1.75: (None, "включи"), 2.5: ("включи музыку", "")}
    assert _run_timeline(asm, events, 3) == [(2.75, "малина включи музыку")]


def test_preroll_keeps_start_of_speech():
    asm = _assembler(rate=4)  # 1 с = 8 байт
    for i in range(10):
        asm.feed(bytes([i, i]), None, "", i * 0.25)
    assert len(asm.audio) == 8
    u = None
    asm.feed(b"\x09\x09", "привет", "", 3.0)
    u = asm.feed(b"", None, "", 4.5)
    assert u.text == "привет" and len(u.audio) == 10


def test_wake_word_forms_from_vosk():
    from assistant.voice.conversation import Conversation
    c = Conversation(["малина", "компьютер"], 15)
    assert c.hear("малины что ты думаешь о плейстейшен", 0).kind == "ignore"
    assert c.hear("малину я купил", 0).kind == "ignore"
    assert c.hear("скажи малина который час", 0).text == "который час"
    assert c.hear("купи мне малиновое варенье", 0).kind == "ignore"  # не в начале фразы
    assert c.hear("я съел малину вчера", 0).kind == "ignore"


# ---------- облачное распознавание ----------

class SlowOrBroken:
    def __init__(self, text=None, delay=0.0, error=None):
        self.text, self.delay, self.error, self.calls = text, delay, error, 0

    def transcribe(self, pcm):
        import time
        self.calls += 1
        time.sleep(self.delay)
        if self.error:
            raise self.error
        return self.text


def test_hybrid_uses_cloud_when_it_answers():
    from assistant.voice.asr import HybridRecognizer
    h = HybridRecognizer(SlowOrBroken("Малина, что ты думаешь о PlayStation 6?"), SlowOrBroken("малина плейстейшен"))
    assert h.transcribe(b"") == "Малина, что ты думаешь о PlayStation 6?" and h.last_source == "Scribe"


def test_hybrid_falls_back_on_error_and_timeout():
    from assistant.voice.asr import HybridRecognizer
    local = SlowOrBroken("малина который час")
    h = HybridRecognizer(SlowOrBroken(error=ConnectionError("нет сети")), local)
    assert h.transcribe(b"") == "малина который час" and h.last_source == "GigaAM"
    h = HybridRecognizer(SlowOrBroken("поздно", delay=0.3), local, timeout=0.05)
    assert h.transcribe(b"") == "малина который час"


def test_cloud_text_with_punctuation_becomes_command(make):
    from assistant.voice.asr import refine_command
    cloud = NS(transcribe=lambda pcm: "Слушай, Малина, поставь таймер на 5 минут.")
    command = refine_command(cloud, b"", "черновик", ["малина"])
    assert command == "поставь таймер на 5 минут"
    a, _ = make()
    assert a.handle(command).layer == "rule:timer"


def test_scribe_counts_seconds(tmp_path):
    from assistant.store import Store
    from assistant.voice.asr import ScribeRecognizer
    calls = []
    fake = NS(speech_to_text=NS(convert=lambda **kw: calls.append(kw) or NS(text=" Привет. ")))
    store = Store(tmp_path / "s.db")
    s = ScribeRecognizer(store=store, client=fake)
    assert s.transcribe(b"\x00\x00" * 16000) == "Привет."
    assert calls[0]["language_code"] == "ru" and "keyterms" not in calls[0]
    import time
    assert store.kv_get("stt_seconds:" + time.strftime("%Y-%m")) == 1.0


def test_phrase_started_in_window_counts_even_if_finished_after():
    """Начал говорить на 12-й секунде окна, договорил на 22-й — это нам, хоть окно и истекло."""
    from assistant.voice.conversation import Conversation
    c = Conversation(["малина"], 15)
    from assistant.dialog import Clarification
    c.open(0, Clarification(duration_command="поставь таймер на {seconds} секунд"))
    assert c.hear("на пять минут", 22, started=12).kind == "answer"
    c.open(30, Clarification(duration_command="поставь таймер на {seconds} секунд"))
    assert c.expired(46)
    assert c.hear("на пять минут", 47, started=46).kind == "ignore"


def test_listener_speaking_while_phrase_is_assembled():
    from assistant.voice.stt import Listener, PhraseAssembler
    lst = object.__new__(Listener)
    lst.partial, lst.assembler = "", PhraseAssembler()
    assert not lst.speaking
    lst.partial = "как ты"
    assert lst.speaking
    lst.partial = ""
    lst.assembler.feed(b"", "как ты думаешь", "", 1.0)
    assert lst.speaking  # пауза внутри фразы — человек ещё не договорил


def test_sound_assets_preferred_over_synth(tmp_path, monkeypatch):
    import wave
    import numpy as np
    from assistant.voice import sounds
    with wave.open(str(tmp_path / "wake.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(np.ones(100, dtype=np.int16).tobytes())
    monkeypatch.setattr(sounds, "ASSETS", tmp_path)
    sounds.asset.cache_clear()
    audio, rate = sounds.asset("wake")
    assert rate == 24000 and len(audio) == 100
    assert sounds.asset("sleep") is None  # нет файла — будет синтез
    sounds.asset.cache_clear()


def test_cancel_after_finish_enqueues_sentinel():
    import threading
    from assistant.voice.stream import SpeechStream

    speaking, release, finishing = threading.Event(), threading.Event(), threading.Event()
    def say(_):
        speaking.set()
        release.wait(2)

    stream = SpeechStream(NS(say=say))
    original = stream._queue.put
    def put(value):
        original(value)
        if value is None:
            finishing.set()
    stream._queue.put = put
    stream.feed("Это последнее предложение. ")
    assert speaking.wait(1)
    worker = threading.Thread(target=stream.finish, daemon=True)
    worker.start()
    assert finishing.wait(1)
    stream.cancel()
    release.set()
    worker.join(1)
    assert not worker.is_alive()


def test_restore_and_select_timers(tmp_path):
    import threading
    import time
    from assistant.store import Store
    from assistant.tools import Toolbox
    from assistant.intents import IntentMatcher

    cfg = load_config(tmp_path / "none")
    path = tmp_path / "timers.db"
    old = Store(path)
    old.add_timer(time.time() - 3, "встреча")
    expired = threading.Event()
    tools = Toolbox(cfg, Store(path), lambda text: expired.set() if "встреча" in text else None)
    assert expired.wait(1)
    with tools._timer_lock:
        restoring = list(tools._timers.values())
    for timer in restoring:
        timer.join(1)
    match = IntentMatcher(tools, "Малина").match
    match("поставь таймер на 5 минут")
    match("поставь таймер на 8 минут")
    assert match("как отменить таймер") is None
    assert match("не отмени таймер") is None
    assert match("как очистить кэш") is None
    first, second = old.timers()
    choice = match("отмени таймер").clarification
    assert choice.resolve("я тебе позвоню") is None
    assert match(choice.resolve(f"номер {second[0]}")).intent == "timer_cancel"
    assert old.timers() == [first]
    tools.cancel_timers()


def test_voice_loop_cancels_stalled_request_and_forgets_session(make, monkeypatch):
    import threading
    import time
    from assistant.__main__ import run_voice
    from assistant.voice import sounds, stt
    from assistant.voice.audio import playback_started
    from assistant.voice.stt import Utterance

    assistant, client = make(tool_resp("set_timer", {"seconds": 900}))
    cfg = assistant.cfg
    cfg["assistant"]["thinking_cue_seconds"] = 0
    cfg["stt"].update(command_model=None, turn_model=None, cloud=None)
    waiting, release, returned = threading.Event(), threading.Event(), threading.Event()
    seen, timings = [], []
    original = assistant.brain._create

    def stalled(*args, **kwargs):
        waiting.set()
        assert release.wait(2)
        return original(*args, **kwargs)
    monkeypatch.setattr(assistant.brain, "_create", stalled)
    create_session = assistant.voice_session
    def session():
        a = create_session()
        handle = a.handle
        def observed(text, **kw):
            seen.append(text)
            try:
                return handle(text, **kw)
            finally:
                if text == "расскажи историю":
                    returned.set()
        a.handle = observed
        return a
    monkeypatch.setattr(assistant, "voice_session", session)
    monkeypatch.setattr(sounds, "play", lambda *args: None)

    class Listener:
        def __init__(self, *args, **kw):
            pass
        def enable_stop_words(self, *args):
            pass
        def mute(self, callback):
            self.interrupt = callback
        def unmute(self):
            pass
        def utterances(self):
            def phrase(text):
                return Utterance(text, b"", time.monotonic() - 0.4, ended=time.monotonic() - 0.2)
            yield phrase("малина расскажи историю")
            yield phrase("я сейчас по телефону")
            yield phrase("малина поставь таймер")
            yield phrase("я тебе перезвоню через час")
            yield phrase("на пять минут")
            yield phrase("через пять минут")
            release.set()

    listener = Listener()
    monkeypatch.setattr(stt, "Listener", lambda *args, **kw: listener)
    def cancel():
        if waiting.wait(1):
            t = time.monotonic()
            listener.interrupt("стоп")
            timings.append(t)
    cancel_thread = threading.Thread(target=cancel, daemon=True)
    cancel_thread.start()
    speaker = FakeSpeaker()
    speaker.stop = lambda: None
    speaker.say = lambda _: playback_started()
    try:
        run_voice(cfg, assistant, lambda: speaker, threading.RLock(), {})
        assert returned.wait(1)
    finally:
        release.set()
    cancel_thread.join(1)
    assert timings and seen == ["расскажи историю", "поставь таймер", "поставь таймер на 300 секунд"]
    assert len(assistant.store.timers()) == 1
    assert assistant.store._exec("SELECT DISTINCT query FROM requests") == [(None,)]
    voice = assistant.store.recent_voice_timings(time.time() - 60)
    assert len(voice) == 3
    assert voice[0][2] is None and voice[0][3] is not None
    assert all(endpoint >= 190 and first_audio >= endpoint for endpoint, _, first_audio, _ in voice[1:])
    assert assistant.history == []
    assistant.toolbox.cancel_timers()


def test_command_audio_excludes_background_and_wake_word():
    from assistant.voice.stt import Utterance
    u = Utterance("малина время", b"xxWAKETIMEzz", word_spans=(("малина", 2, 6), ("время", 6, 10)))
    assert u.command_audio(1) == b"TIME"
    u.word_spans = ()
    assert u.command_audio(1) == b""


def test_model_choice_is_scoped_to_its_question(make):
    a, _ = make(tool_resp("ask_choice", {"question": "В каком городе?", "choices": ["Минск", "Брест"]}),
                text_resp("В Минске."))
    session = a.voice_session()
    reply = session.handle("где проходит выставка")
    assert reply.clarification.resolve("минск") == "Минск"
    assert reply.clarification.resolve("перезвоню из Минска") is None
    assert session.handle("Минск", continuation=True).text == "В Минске."
    assert a.voice_session().history == []


def test_stopped_cloud_tts_releases_speaker_before_network_returns(eleven):
    import threading

    waiting, release = threading.Event(), threading.Event()
    client = FakeEleven()
    original = client.text_to_speech.stream

    def stall(*args, **kwargs):
        if kwargs["text"] == "Первая фраза":
            waiting.set()
            release.wait(2)
        yield from original(*args, **kwargs)

    client.text_to_speech.stream = stall
    speaker, _ = eleven(client)
    thread = threading.Thread(target=speaker.say, args=("Первая фраза",), daemon=True)
    thread.start()
    try:
        assert waiting.wait(1)
        speaker.stop()
        thread.join(0.5)
        assert not thread.is_alive()
        speaker.say("Вторая фраза")
        assert speaker.played[-1] == b"\x01\x00\x02\x00"
    finally:
        release.set()


def test_chat_is_opt_in_and_has_idle_and_absolute_limits():
    from assistant.voice.conversation import Conversation

    conv = Conversation(["малина"], 12, chat_pause_seconds=20, chat_max_seconds=60)
    assert conv.hear("давай поговорим", 1).kind == "ignore"
    assert conv.hear("малина давай поговорим", 2).kind == "chat"
    conv.start_chat(3)
    conv.answered(3, None)
    assert conv.hear("что ты думаешь", 10).kind == "command"
    conv.answered(12, None)
    assert conv.expired(32)
    assert conv.hear("что ты думаешь", 33).kind == "ignore"

    conv.start_chat(40)
    for now in (40, 58, 76, 94):
        conv.answered(now, None)
        assert conv.hear("можешь подробнее", now + 1).kind == "command"
    conv.answered(96, None)
    assert conv.expired(100)
    assert conv.hear("почему", 101).kind == "ignore"

    conv.start_chat(110)
    conv.answered(110, None)
    assert conv.hear("малина закончим разговор", 111).kind == "stop"
    assert conv.hear("почему", 112).kind == "ignore"


def test_voice_context_expires_and_is_never_reused_from_cache(make, monkeypatch):
    from assistant import router

    assistant, client = make(text_resp("Первый ответ."), text_resp("Уточнение к разговору."))
    now = [1000]
    monkeypatch.setattr(router.time, "monotonic", lambda: now[0])
    voice = assistant.voice_session()
    assert voice.handle("почему снег белый").text == "Первый ответ."
    assert voice.handle("почему снег белый").text == "Уточнение к разговору."
    assert client.calls[-1]["messages"][0]["content"] == "почему снег белый"

    now[0] += voice.cfg["assistant"]["voice_context_seconds"] + 1
    assert voice.handle("повтори").text == "Я ещё ничего не говорил."


def test_voice_context_survives_wake_and_chat_mode_is_deliberate(make, monkeypatch):
    import threading
    import time
    from assistant.__main__ import run_voice
    from assistant.voice import sounds, stt
    from assistant.voice.stt import Utterance

    assistant, client = make()
    cfg = assistant.cfg
    cfg["assistant"].update(thinking_cue_seconds=0, barge_in=False)
    cfg["stt"].update(command_model=None, turn_model=None, cloud=None)
    monkeypatch.setattr(sounds, "play", lambda *args: None)

    class Listener:
        def __init__(self, *args, **kw):
            pass

        def mute(self, *args, **kw):
            pass

        def unmute(self):
            pass

        def utterances(self):
            for text in ("малина какая погода в минске", "а завтра", "малина а завтра",
                         "малина давай поговорим", "а послезавтра", "стоп", "а сегодня",
                         "малина какая погода в бресте", "малина", "а завтра"):
                yield Utterance(text, b"", time.monotonic())

    monkeypatch.setattr(stt, "Listener", Listener)
    speaker = FakeSpeaker()
    run_voice(cfg, assistant, lambda: speaker, threading.RLock(), {})
    assert speaker.said == [
        "погода:минске:0", "погода:минске:1",
        "Можно говорить без имени. Скажите «стоп», чтобы закончить.",
        "погода:минске:2", "погода:бресте:0", "погода:бресте:1",
    ]
    assert not client.calls


def test_voice_keeps_track_audio_out_of_scribe(make, monkeypatch):
    import threading
    import time
    from assistant.__main__ import run_voice
    from assistant.voice import asr, sounds, stt

    assistant, client = make()
    music = assistant.toolbox.music
    music.url, music.player_id, music.token = "http://127.0.0.1:8095", "living-room", "test"
    cfg = assistant.cfg
    cfg["assistant"].update(followup_seconds=6, barge_in=False)
    cfg["stt"].update(command_model="offline", turn_model=None, cloud="elevenlabs")
    cloud, local, calls = [], [], []

    def music_call(command, args, timeout):
        calls.append(command)
        if command == "music/search":
            return {"tracks": [{"name": "Рокет Инкассатор", "uri": "catalog://track/test"}]}

    def recognizer(log):
        def transcribe(pcm):
            text = pcm.decode()
            log.append(text)
            return text
        return NS(transcribe=transcribe)

    monkeypatch.setattr(music, "_call", music_call)
    monkeypatch.setattr(asr, "ScribeRecognizer", lambda *args, **kw: recognizer(cloud))
    monkeypatch.setattr(asr, "CommandRecognizer", lambda *args: recognizer(local))
    monkeypatch.setattr(sounds, "play", lambda *args: None)

    class Listener:
        def __init__(self, *args, **kw):
            pass

        def mute(self, *args, **kw):
            pass

        def unmute(self):
            pass

        def utterances(self):
            def phrase(text):
                spans, pcm = [], b""
                for word in text.split():
                    if pcm:
                        pcm += b" "
                    start = len(pcm)
                    pcm += word.encode()
                    spans.append((word, start, len(pcm)))
                return stt.Utterance(text, pcm, time.monotonic(), tuple(spans))

            yield phrase("малина давай поговорим")
            yield phrase("включи рокет инкассатор")
            assert not self.wake_gate("какая погода")
            yield phrase("какая погода")
            yield phrase("малина который час")
            yield phrase("малина стоп")
            assert not self.wake_gate("слова из трека")
            yield phrase("слова из трека")

    monkeypatch.setattr(stt, "Listener", Listener)
    speaker = FakeSpeaker()
    run_voice(cfg, assistant, lambda: speaker, threading.RLock(), {})
    assert cloud == ["включи рокет инкассатор"]
    assert local == ["который час"]
    assert calls == ["music/search", "player_queues/play_media", "players/cmd/stop"]
    assert len(speaker.said) == 2 and speaker.said[-1].startswith("Сейчас")
    assert not client.calls


def test_discussion_keeps_earlier_constraints_and_preserves_a_finished_turn(make):
    assistant, client = make(text_resp("Начнём с вариантов."), text_resp("Вот сравнение."))
    session = assistant.voice_session()
    assert session.handle("Давай обсудим переезд в Минск").discussion
    session._remember_turn("На аренду квартиры не больше 1800 рублей.", "Учту бюджет.")
    for i in range(16):
        session._remember_turn(f"Обсудим район номер {i}", f"Район {i} подходит.")
    discarded = session.fork_voice_turn()
    discarded._remember_turn("Случайная реплика", "Незавершённый ответ.")

    reply = session.fork_voice_turn().handle("Как проверить цены на аренду квартиры?")
    assert reply.text == "Вот сравнение."
    messages = [m["content"] for m in client.calls[-1]["messages"] if m["role"] == "user"]
    assert messages[0] == "Давай обсудим переезд в Минск"
    assert "На аренду квартиры не больше 1800 рублей." in messages
    assert "Случайная реплика" not in messages
    assert "Обсудим район номер 0" not in messages


def test_free_clarification_is_answered_in_discussion(make):
    from assistant.voice.conversation import Conversation

    assistant, client = make(tool_resp("ask_choice", {"question": "Какой у тебя бюджет?"}), text_resp("Поняла, тысяча."))
    question = assistant.voice_session().handle("Помоги выбрать ноутбук")
    assert question.discussion and question.clarification.free_text

    conv = Conversation(["малина"], 12)
    conv.answered(1, question.clarification)
    assert conv.hear("до тысячи", 2).kind == "ignore"
    assert conv.hear("малина до тысячи", 3).kind == "answer"
    conv.start_chat(4)
    conv.answered(4, question.clarification)
    assert conv.hear("до тысячи", 5).text == "до тысячи"


def test_light_selection_executes_original_settings_without_another_model_call(make, monkeypatch):
    from assistant.tools.home_assistant import HomeAssistant, LightSelection

    request = {"state": "on", "brightness_pct": 35, "rgb_color": [0, 0, 255]}
    assistant, client = make(tool_resp("set_light", request))
    assistant.toolbox.home = HomeAssistant({"url": "http://127.0.0.1:8123"})
    seen = []

    def light(state, name, **settings):
        seen.append((state, name, settings))
        if name is None:
            return LightSelection([{"entity_id": "light.office", "attributes": {"friendly_name": "Кабинет"}}])
        return "Цвет и яркость изменены."

    monkeypatch.setattr(assistant.toolbox.home, "set_light", light)
    first = assistant.handle("Сделай свет синим с яркостью 35 процентов.")
    choice = first.clarification.resolve("кабинет")
    assert assistant.handle(choice, continuation=first.clarification).text == "Цвет и яркость изменены."
    assert len(client.calls) == 1
    assert seen[0][2] == seen[1][2]
    assert seen[1][1] == "light.office"


def test_voice_loop_starts_discussion_but_finishes_a_timer(make, monkeypatch):
    import threading
    import time
    from assistant.__main__ import run_voice
    from assistant.voice import sounds, stt
    from assistant.voice.stt import Utterance

    assistant, client = make(text_resp("Начнём с цен."), text_resp("Брест дешевле."))
    cfg = assistant.cfg
    cfg["assistant"].update(thinking_cue_seconds=0, barge_in=False)
    cfg["stt"].update(command_model=None, turn_model=None, cloud=None)
    monkeypatch.setattr(sounds, "play", lambda *args: None)

    class Listener:
        def __init__(self, *args, **kw):
            pass

        def mute(self, *args, **kw):
            pass

        def unmute(self):
            pass

        def utterances(self):
            for text in ("малина поставь таймер на 5 минут", "я сейчас по телефону",
                         "малина давай обсудим города", "подожди", "а где дешевле", "стоп", "почему"):
                yield Utterance(text, b"", time.monotonic())

    monkeypatch.setattr(stt, "Listener", Listener)
    speaker = FakeSpeaker()
    try:
        run_voice(cfg, assistant, lambda: speaker, threading.RLock(), {})
        assert speaker.said == ["Поставил таймер на 5 минут.", "Начнём с цен.", "Брест дешевле."]
        assert len(client.calls) == 2
        assert {"role": "user", "content": "давай обсудим города"} in client.calls[1]["messages"]
    finally:
        assistant.toolbox.cancel_timers()


def test_tentative_wake_needs_confirmation_and_fresh_command(make, monkeypatch):
    import threading
    import time
    from assistant.__main__ import run_voice
    from assistant.voice import asr, sounds, stt
    from assistant.voice.stt import Utterance

    assistant, client = make()
    cfg = assistant.cfg
    cfg["assistant"].update(thinking_cue_seconds=0, barge_in=False)
    cfg["stt"].update(command_model="offline", turn_model=None, cloud=None)
    verified, cues = [], []

    def transcribe(pcm):
        verified.append(pcm)
        return "малина" if pcm.startswith(b"m") else "машина"

    monkeypatch.setattr(asr, "CommandRecognizer", lambda *args: NS(transcribe=transcribe))
    monkeypatch.setattr(sounds, "play", lambda kind, _: cues.append(kind))

    class Listener:
        def __init__(self, *args, **kw):
            pass

        def mute(self, *args, **kw):
            pass

        def unmute(self):
            pass

        def utterances(self):
            def phrase(word, pcm):
                transcript = word + " включи свет"
                assert bool(self.wake_gate(transcript)) == (word != "машина")
                return Utterance(transcript, pcm + b"others", time.monotonic(),
                                 ((word, 0, 4), ("включи", 4, 8), ("свет", 8, 10)))
            yield phrase("машина", b"nope")
            yield phrase("малинина", b"mike")
            yield Utterance("который час", b"", time.monotonic())

    monkeypatch.setattr(stt, "Listener", Listener)
    speaker = FakeSpeaker()
    run_voice(cfg, assistant, lambda: speaker, threading.RLock(), {})
    assert verified == [b"mike"]
    assert cues == ["wake", "done"]
    assert len(speaker.said) == 1 and speaker.said[0].startswith("Сейчас")
    assert client.calls == []


def test_porcupine_dispatches_contiguous_command_when_vosk_misses_name(make, monkeypatch):
    import threading
    import time
    from assistant.__main__ import run_voice
    from assistant.voice import asr, sounds, stt, wake
    from assistant.voice.stt import Utterance

    assistant, client = make()
    cfg = assistant.cfg
    cfg["assistant"].update(thinking_cue_seconds=0, barge_in=False)
    cfg["stt"].update(command_model="offline", turn_model=None, cloud=None)
    cues = []
    transcribed = []

    def transcribe(pcm):
        transcribed.append(pcm)
        return "малина который час"

    monkeypatch.setattr(asr, "CommandRecognizer", lambda *args: NS(transcribe=transcribe))
    monkeypatch.setattr(wake.PorcupineWake, "load", lambda *args: NS(primary=True))
    monkeypatch.setattr(sounds, "play", lambda kind, _: cues.append(kind))

    class Listener:
        porcupine_primary = True

        def enable_porcupine(self, detector, allow_activation):
            pass

        def mute(self, *args):
            pass

        def unmute(self):
            pass

        def utterances(self):
            yield Utterance("малина который час", b"", time.monotonic())
            yield Utterance("который час", b"full phrase", time.monotonic(), wake_offset=4)

    monkeypatch.setattr(stt, "Listener", lambda *args, **kwargs: Listener())
    speaker = FakeSpeaker()
    run_voice(cfg, assistant, lambda: speaker, threading.RLock(), {})
    assert transcribed == [b"full phrase"]
    assert cues == ["done"]
    assert len(speaker.said) == 1 and speaker.said[0].startswith("Сейчас")
    assert client.calls == []

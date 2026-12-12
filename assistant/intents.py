"""Слой 1: правила. Частые команды обрабатываются регулярками и инструментами — ноль токенов, ~мгновенно."""
from __future__ import annotations

from .cancellation import check_cancelled
from .dialog import Clarification

import random
import re
import time
from dataclasses import dataclass, field

from .textutil import duration_prefix, plural
from .tools.home_assistant import LightSelection
from .tools import Toolbox, currency

# Если это есть в вопросе — человеку нужно объяснение, а не сводка: отдаём модели
_EXPLAIN = re.compile(r"\b(почему|зачем|отчего|объясни|расскажи|как образ|как появ|что такое|в чем разница|сравни"
                      r"|надеть|одеться|посоветуй|стоит ли)")
_WEATHER = re.compile(r"погод|градус|температур|дожд|снег|зонт|холодно|тепло|жарко|прогноз|на улице|ветер\b|ветрен|осадк")
_INDOOR = re.compile(r"\b(дома|в комнате|в помещении|в квартире|по датчику|комнатн\w*|датчик\w*)\b")
_TEMPERATURE = re.compile(r"градус|температур|холодно|тепло|жарко")
_TEMPERATURE_WITHOUT_LOCATION = re.compile(
    r"(?:какая (?:(?:сейчас|текущая) )?температура(?: сейчас)?|сколько (?:сейчас )?градусов|температура)"
)
_LIGHT = re.compile(r"\b(свет(?:а|ом|у)?|люстр\w*|ламп\w*|освещени\w*|яркост\w*|(?:по)?ярче|(?:по)?тусклее)\b")
_LIGHT_POWER = re.compile(r"(включи|выключи|погаси) (свет|лампу|лампочку|освещение)(?: с названием (.+))?")
_NOT_CITY = {"городе", "моем", "нашем", "градусах", "среднем", "целом", "течение", "этом", "ближайшие", "выходные"}


def is_room_temperature_request(q: str) -> bool:
    return bool(_TEMPERATURE_WITHOUT_LOCATION.fullmatch(q) or (_TEMPERATURE.search(q) and _INDOOR.search(q)))


def is_light_request(q: str) -> bool:
    return bool(_LIGHT.search(q))


def is_home_request(q: str) -> bool:
    return is_light_request(q) or is_room_temperature_request(q)


@dataclass
class IntentResult:
    text: str
    intent: str
    speak: bool = True
    clarification: Clarification | None = None


@dataclass
class DialogContext:
    """Короткая память роутера: чтобы «а завтра?» после погоды тоже шло мимо LLM."""
    last_intent: str = ""
    last_args: dict = field(default_factory=dict)
    last_ts: float = 0.0
    last_answer: str = ""

    def recent(self, intent: str, seconds: float = 120) -> bool:
        return self.last_intent == intent and time.time() - self.last_ts < seconds


class IntentMatcher:
    def __init__(self, toolbox: Toolbox, assistant_name: str):
        self.tools = toolbox
        self.name = assistant_name
        self.ctx = DialogContext()

    def match(self, q: str) -> IntentResult | None:
        words = q.split()
        for handler in (self._control, self._smalltalk, self._time_date, self._memory, self._timer,
                        self._light_power, self._volume, self._calc, self._currency, self._weather,
                        self._followup, self._random):
            check_cancelled()
            res = handler(q, words)
            if res:
                if res.intent not in ("weather", "currency", "repeat"):
                    self._remember("")
                if res.intent not in ("repeat", "stop"):
                    self.ctx.last_answer = res.text
                return res
        self._remember("")
        return None

    def _remember(self, intent: str, **args) -> None:
        self.ctx.last_intent, self.ctx.last_args, self.ctx.last_ts = intent, args, time.time()

    # ---------- обработчики ----------

    def _control(self, q, words):
        if q in ("стоп", "хватит", "замолчи", "тихо", "отмена", "молчи", "все хватит"):
            return IntentResult("", "stop", speak=False)
        if re.fullmatch(r"(повтори|еще раз|что ты сказал[аи]?|не расслышал[а]?)( еще раз)?", q):
            return IntentResult(self.ctx.last_answer or "Я ещё ничего не говорил.", "repeat")
        if re.fullmatch(r"очисти кэш", q):
            return IntentResult("__clear_cache__", "clear_cache")
        return None

    def _smalltalk(self, q, words):
        if len(words) > 4:
            return None
        if re.fullmatch(r"(привет|здравствуй(те)?|добрый (день|вечер)|доброе утро|хай|приветик)( \w+)?", q):
            return IntentResult(random.choice(["Привет! Чем помочь?", "Здравствуйте! Слушаю.", "Привет!"]), "greeting")
        if re.fullmatch(r"(спасибо|благодарю|спасибо большое)( \w+)?", q):
            return IntentResult(random.choice(["Пожалуйста!", "Обращайтесь!", "Всегда рад помочь."]), "thanks")
        if re.fullmatch(r"(пока|до свидания|спокойной ночи)( \w+)?", q):
            return IntentResult("До встречи!", "bye")
        if re.search(r"что ты умеешь|что ты можешь|помощь|твои функции", q):
            return IntentResult(
                "Я подскажу погоду и курс валют, скажу время и дату, поставлю таймер, посчитаю, "
                "запомню что-нибудь о вас и отвечу на любые вопросы.", "help")
        if re.fullmatch(r"(как тебя зовут|кто ты|ты кто)", q):
            return IntentResult(f"Меня зовут {self.name}. Я ваш голосовой помощник.", "whoami")
        return None

    def _time_date(self, q, words):
        if len(words) > 6 or _EXPLAIN.search(q):
            return None
        if re.fullmatch(r"(а )?(который час|сколько (сейчас )?времени|сколько время|какое (сейчас )?время|время)( сейчас)?", q):
            self._remember("time")
            return IntentResult(self.tools.time_phrase(), "time")
        if re.fullmatch(r"(а )?(какое|какой|какая) (сегодня |сейчас )?(число|дата|день( недели)?)( сегодня)?", q):
            self._remember("date")
            return IntentResult(self.tools.date_phrase(), "date")
        return None

    def _memory(self, q, words):
        m = re.match(r"(?:запомни|запиши)(?: пожалуйста)?(?: что)? (.+)", q)
        if m:
            return IntentResult(self.tools.remember_fact(m.group(1)), "remember")
        if re.search(r"что ты (обо мне )?(помнишь|знаешь обо мне)|что ты запомнил", q):
            facts = self.tools.store.facts()
            if not facts:
                return IntentResult("Пока ничего о вас не помню. Скажите «запомни, что…».", "recall")
            return IntentResult("Я помню: " + "; ".join(facts) + ".", "recall")
        if re.fullmatch(r"забудь (все|всё)( обо мне)?", q):
            check_cancelled()
            n = self.tools.store.forget_facts()
            return IntentResult(f"Забыл {n} {plural(n, ('факт', 'факта', 'фактов'))}.", "forget")
        m = re.match(r"забудь(?: что| про)? (.+)", q)
        if m:
            check_cancelled()
            n = self.tools.store.forget_facts(m.group(1))
            return IntentResult("Забыл." if n else "Такого я не помню.", "forget")
        return None

    def _timer(self, q, words):
        if re.fullmatch(r"(?:(?:поставь|установи|запусти) (?:мне )?)?таймер(?: на)?|засеки", q):
            return IntentResult("На сколько поставить таймер?", "timer_duration",
                                clarification=Clarification(duration_command="поставь таймер на {seconds} секунд"))
        if re.fullmatch(r"напомни(?: мне)? через|разбуди(?: меня)?(?: через)?", q):
            return IntentResult("Через сколько напомнить?", "timer_duration",
                                clarification=Clarification(duration_command="напомни через {seconds} секунд"))
        cancel = re.fullmatch(r"(?:отмени|сбрось|выключи|удали) (все )?(?:таймеры?|напоминани[ея])(?: номер (\d+))?", q)
        if cancel:
            rows = self.tools.store.timers()
            if cancel[2]:
                removed = self.tools.cancel_timer(int(cancel[2]))
                return IntentResult("Отменил таймер." if removed else "Такого таймера нет.", "timer_cancel")
            if not rows or cancel[1]:
                return IntentResult(self.tools.cancel_timers(), "timer_cancel")
            if len(rows) == 1:
                removed = self.tools.cancel_timer(rows[0][0])
                return IntentResult("Отменил таймер." if removed else "Такого таймера нет.", "timer_cancel")
            choices = {str(id_): f"отмени таймер номер {id_}" for id_, _, _ in rows}
            choices.update({f"номер {key}": value for key, value in choices.items()})
            names = ", ".join(f"номер {id_} {label}" for id_, _, label in rows)
            return IntentResult(f"Какой таймер отменить? {names}. Назовите номер.", "timer_select",
                                clarification=Clarification(choices))
        command = re.fullmatch(r"(?:(?:поставь|установи|запусти) (?:мне )?таймер|таймер|засеки|"
                               r"напомни(?: мне)?|разбуди(?: меня)?) (.+)", q)
        if not command:
            return None
        duration = duration_prefix(command[1])
        if duration is None:
            return None  # «напомни, кто написал…» — вопрос
        seconds, label = duration
        label = re.sub(r"^(?:о том что|что|чтобы) ", "", label) if q.startswith("напомни") else ""
        return IntentResult(self.tools.set_timer(seconds, label), "timer")

    def _volume(self, q, words):
        if len(words) > 5:
            return None
        m = re.fullmatch(r"(?:установи |поставь )?громкость (?:на )?(\d+)", q)
        if m:
            return IntentResult(self.tools.set_volume(level=int(m.group(1))), "volume")
        if re.fullmatch(r"(?:сделай )?(?:по)?громче", q):
            return IntentResult(self.tools.set_volume(delta=10), "volume")
        if re.fullmatch(r"(?:сделай )?(?:по)?тише", q):
            return IntentResult(self.tools.set_volume(delta=-10), "volume")
        return None

    def _light_power(self, q, words):
        if not self.tools.home:
            return None
        command = _LIGHT_POWER.fullmatch(q)
        if command:
            state = "on" if command.group(1) == "включи" else "off"
            result = self.tools.set_light(state, command[3]) if command[3] else self.tools.set_light(state)
            if isinstance(result, LightSelection):
                choices = {name: f"{command[1]} свет с названием {entity}" for name, entity in result.choices.items()}
                return IntentResult(str(result), "light_select", clarification=Clarification(choices))
            return IntentResult(result, "light")
        return None

    def _calc(self, q, words):
        if not re.match(r"(сколько будет|посчитай|вычисли|сколько это|подсчитай|реши)\b", q) and not re.fullmatch(r"[\d\s.+\-*/()]+", q):
            return None
        from .tools import calc
        rest = re.sub(r"^(сколько будет|посчитай|вычисли|сколько это|подсчитай|реши)\s*", "", q)
        expr = calc.spoken_to_expr(rest)
        if not expr or calc.leftover_words(rest):
            return None
        result = self.tools.calculate(expr)
        if result[:1].isdigit() or result[:1] == "-":
            return IntentResult(f"Будет {result}.", "calc")
        return IntentResult(result, "calc")

    def _currency(self, q, words, codes=None, amount=None):
        codes = codes or currency.detect_codes(q)
        if not codes and "курс" not in q:
            return None
        if "курс" not in q and not re.search(r"сколько|стоит|в рублях|почем", q):
            return None
        if len(words) > 9 or _EXPLAIN.search(q):
            return None
        if amount is None:
            m = re.search(r"(\d+(?:\.\d+)?) \w*(?:доллар|евро|юан|фунт|иен|йен|лир|тенге|франк|дирхам|гривн)", q)
            amount = float(m.group(1)) if m else 1
        self._remember("currency", codes=codes, amount=amount)
        return IntentResult(self.tools.get_currency_rates(codes, amount), "currency")

    def _weather(self, q, words, city=None, day=None):
        if not _WEATHER.search(q) or _EXPLAIN.search(q) or len(words) > 10:
            return None
        if self.tools.home and is_light_request(q):
            return None
        if self.tools.room_temperature_available and is_room_temperature_request(q):
            return None
        if day is None:
            day = 2 if "послезавтра" in q else 1 if "завтра" in q else 0
        if city is None:
            city = self._extract_city(q)
            incomplete = city and (len(city) <= 2 or city in {"нем", "ней", "ним", "них", "миске", "иске", "минке"})
            # Без предлога глагол во втором лице часто оказывается обрывком шумной речи.
            verb = city and city.endswith(("ишь", "ешь", "ете", "ите")) and not re.search(r"\b(?:в|во) ", q)
            if incomplete or verb or q.endswith((" в", " во")):
                return IntentResult("В каком городе? Повторите вопрос с названием города.", "weather_city")
        place_text = city or self.tools.cfg["assistant"]["city"]
        self._remember("weather", city=city, day=day)
        try:
            if re.search(r"зонт|дожд|снег|осадк", q):
                from .tools import weather
                place = weather.geocode(place_text, self.tools.store)
                if not place:
                    return IntentResult(f"Не знаю город «{place_text}».", "weather")
                data = weather.forecast(place, self.tools.store, self.tools.cfg["cache"]["weather_ttl_minutes"] * 60)
                wet, snowy, prob = weather.will_precipitate(data, day)
                when = ["Сегодня", "Завтра", "Послезавтра"][day]
                if wet:
                    return IntentResult(f"{when} вероятность осадков {prob} {plural(prob, ('процент', 'процента', 'процентов'))}"
                                        f"{', возможен снег' if snowy else ''}. Зонт лучше взять.", "weather")
                return IntentResult(f"{when} осадков не ожидается, зонт не нужен. "
                                    + weather.describe(place, data, day), "weather")
            return IntentResult(self.tools.get_weather(place_text, day), "weather")
        except Exception:
            return IntentResult("Не получилось узнать погоду, проверьте интернет.", "weather")

    def _followup(self, q, words):
        """«а завтра?», «а в казани?», «а евро?» сразу после погоды/курса."""
        if len(words) > 5:
            return None
        weather_followup = q.startswith(("а ", "в ", "во ")) or q in {"сегодня", "завтра", "послезавтра"}
        if weather_followup and self.ctx.recent("weather"):
            args = dict(self.ctx.last_args)
            if "послезавтра" in q:
                args["day"] = 2
            elif "завтра" in q:
                args["day"] = 1
            elif "сегодня" in q or "сейчас" in q:
                args["day"] = 0
            city = self._extract_city(q)
            if city:
                args["city"] = city
            if args != self.ctx.last_args:
                return self._weather("погода", words, city=args.get("city"), day=args.get("day", 0))
        if q.startswith("а ") and self.ctx.recent("currency"):
            codes = currency.detect_codes(q)
            if codes:
                return self._currency("курс", words, codes=codes, amount=self.ctx.last_args.get("amount", 1))
        return None

    def _random(self, q, words):
        if re.search(r"подбрось монет|орел или решка|орёл или решка", q):
            return IntentResult(random.choice(["Орёл!", "Решка!"]), "coin")
        m = re.search(r"случайное число(?: от (\d+))? до (\d+)", q)
        if m:
            lo, hi = int(m.group(1) or 1), int(m.group(2))
            return IntentResult(f"Выпало {random.randint(min(lo, hi), max(lo, hi))}.", "random")
        return None

    @staticmethod
    def _extract_city(q: str) -> str | None:
        m = re.search(r"\b(?:в|во) ((?:нижнем|великом|ростове на|санкт) [а-я-]+|[а-я-]+)", q)
        if not m:
            # При тихом окончании ASR часто теряет короткое «в».
            m = re.search(r"\bпогода (?:сегодня |завтра |сейчас )?([а-я-]+)(?: сегодня| завтра)?$", q)
            if not m or m[1] in {"будет", "сейчас", "ожидается", "там", "тут", "дома", "снаружи",
                                  "ночью", "утром", "вечером", "днем", "на", "за", "теперь"}:
                return None
        city = m.group(1)
        if city in _NOT_CITY or city in ("завтра", "сегодня", "послезавтра"):
            return None
        return city

"""Обращение, одноразовое уточнение и перебивание."""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass

from rapidfuzz.fuzz import ratio

from ..dialog import Clarification
from ..textutil import normalize

STOP_WORDS = ("стоп", "хватит", "замолчи", "отмена")
PAUSE_WORD = "подожди"
END_PHRASES = (*STOP_WORDS, "отбой", "пока", "до свидания", "закончим разговор", "закончи разговор")
_CHAT_START = re.compile(r"(?:поговорим|давай (?:поговорим|поболтаем|пообщаемся)|"
                         r"начни разговор|включи режим разговора)"
                         r"(?P<topic> (?:о|об|про|на тему) .+)?")


def stem(word: str) -> str:
    """Основа слова для нестрогого сравнения: «хватит» → «хват», «малина» → «малин»."""
    return word[:4] if len(word) <= 5 else word[:5]


@dataclass
class Decision:
    kind: str           # ignore | wake | command | answer | stop | chat | reset
    text: str = ""


_WAKE_FILLERS = ("эй", "скажи", "слушай", "ну")
_WAKE_DISTRACTORS = {"машина", "малиновое"}


def wake_prefix(text: str, wake_words: list[str]):
    pattern = "|".join(re.escape(name) for name in wake_words if name)
    if pattern:
        return re.match(rf"^\s*(?:(?:эй|скажи|слушай|ну)[,\s]+)?(?:{pattern})(?![\w-])[,!.?\s]*", text, re.I)
    return None


def information_question(text: str) -> bool:
    """Разрешаем восстановить только однозначную справочную реплику."""
    return bool(re.fullmatch(
        r"(?:который час|сколько времени|какое сегодня число|"
        r"(?:какая )?(?:(?:сегодня|завтра|сейчас) )?погода"
        r"(?: (?:сегодня|завтра|послезавтра|сейчас))?(?: (?:в |во )?[а-я-]+)?"
        r"(?: (?:сегодня|завтра|послезавтра))?)", normalize(text)))


def possible_question(text: str) -> bool:
    # Vosk часто путает краткий предлог. Строгую проверку проходит результат GigaAM.
    return information_question(text) or bool(re.match(r"^(?:какая )?погода\b", text))


def uncertain_wake_words(text: str, wake_words: list[str]) -> int:
    """Return the doubtful prefix length for verification, never for activation."""
    words = text.lower().split()
    if not words or wake_prefix(text, wake_words):
        return 0
    index = int(words[0] in _WAKE_FILLERS)
    if index >= len(words):
        return 0
    word = words[index]
    # Падежные формы допускаем только для локальной перепроверки вопроса.
    if (word in {"малину", "малины"} and len(words) > index + 1
            and not possible_question(" ".join(words[index + 1:]))):
        return 0
    if index + 1 < len(words) and word + words[index + 1] in wake_words:
        return index + 2
    if (word.startswith("м") and "малина" in wake_words
            and word not in _WAKE_DISTRACTORS):
        # Искажённое или разбитое начало можно проверить локально перед вопросом.
        for length in (1, 2):
            end = index + length
            if possible_question(" ".join(words[end:])):
                return end
    if word in _WAKE_DISTRACTORS or len(word) < 4:
        return 0
    return index + 1 if any(
        len(name) >= 5 and (ratio(word, name) >= 70 or (word[-3:] == name[-3:] and ratio(word, name) >= 65))
        for name in wake_words
    ) else 0


class Conversation:
    def __init__(self, wake_words: list[str], window_seconds: float,
                 chat_pause_seconds: float = 35, chat_max_seconds: float = 1800, *,
                 followup_seconds: float = 0):
        self.wake_words = wake_words
        self.window = window_seconds
        self.until = 0.0
        self.clarification: Clarification | None = None
        self.chat_pause = chat_pause_seconds
        self.chat_max = chat_max_seconds
        self.chat_until = 0.0
        self.followup_seconds = followup_seconds

    def open(self, now: float, clarification: Clarification | None = None) -> None:
        self.clarification = clarification
        self.until = now + (self.window if clarification else 8)

    def close(self) -> None:
        self.until = 0.0
        self.clarification = None

    def start_chat(self, now: float) -> None:
        self.chat_until = now + self.chat_max

    def end_chat(self) -> None:
        self.close()
        self.chat_until = 0.0

    def answered(self, now: float, clarification: Clarification | None) -> None:
        self.close()
        if self.chat_until and now >= self.chat_until:
            self.end_chat()
            return
        if clarification:
            self.open(now, clarification)
        elif self.chat_until:
            self.until = min(now + self.chat_pause, self.chat_until)
        elif self.followup_seconds > 0:
            self.until = now + self.followup_seconds

    def hear(self, text: str, now: float, started: float | None = None) -> Decision:
        prefix = wake_prefix(text, self.wake_words)
        onset = started if started is not None else now
        pending = self.clarification if self.until and onset < self.until else None
        if self.chat_until and (onset >= self.chat_until or self.until and onset >= self.until):
            self.end_chat()
        if not prefix and (not self.until or onset >= self.until) and pending is None:
            return Decision("ignore")
        command = text[prefix.end():].strip() if prefix else text
        if not command:
            self.open(now)
            return Decision("wake")
        q = normalize(command)
        if q in END_PHRASES:
            self.end_chat()
            return Decision("stop", q)
        if q == PAUSE_WORD:
            return Decision("pause")
        if q in ("сменим тему", "начнем сначала", "новая тема"):
            self.close()
            return Decision("reset")
        if pending:
            answer = pending.resolve(command, allow_free_text=bool(prefix or self.chat_until))
            if answer is not None:
                self.close()
                return Decision("answer", answer)
            if not prefix:
                return Decision("ignore")
        chat_request = _CHAT_START.fullmatch(q)
        if (prefix or not self.chat_until) and chat_request:
            self.close()
            return Decision("chat", command if chat_request["topic"] else "")
        self.close()
        return Decision("command", command)

    def expired(self, now: float) -> bool:
        if self.until and now >= self.until:
            self.end_chat()
            return True
        return False


class BargeIn:
    """Перебивание во время речи: «стоп» — замолчать, «малина» — замолчать и слушать новую команду."""

    def __init__(self, speaker, wake_words: list[str], on_wake=None):
        self.speaker = speaker
        self.wake_words = wake_words
        self.on_wake = on_wake
        self.event = threading.Event()
        self.word = ""
        self.detected_at = 0.0
        self.stream = None   # текущая SpeechStream, чтобы выбросить ещё не сказанные фразы
        self.speaking = ""   # что сейчас произносится — своё же слово в динамике не считается командой

    @property
    def words(self) -> list[str]:
        return [*STOP_WORDS, PAUSE_WORD, *self.wake_words]

    def reset(self) -> None:
        self.event = threading.Event()
        self.word = ""

    def heard(self, word: str) -> bool:
        if self.event.is_set() or word not in self.words:
            return False
        if stem(word) in self.speaking.lower().replace("ё", "е"):
            return False  # микрофон слышит динамик: ассистент сам произнёс это слово
        if self.on_wake and word in self.wake_words:
            self.on_wake()
        self.word = word
        self.detected_at = time.monotonic()
        self.event.set()
        stream = self.stream
        if stream is not None:
            stream.cancel()
        self.speaker.stop()
        return True

"""Уточнения и подбор контекста для длинного голосового разговора."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .textutil import duration_prefix, normalize

_DISCUSSION = re.compile(
    r"^(?:давай (?:обсудим|разберем|подумаем|поговорим|сравним)|обсудим|объясни|посоветуй|сравни|"
    r"что ты думаешь|как ты думаешь|как считаешь|что скажешь|почему|зачем|"
    r"что выбрать|какие (?:есть )?варианты|"
    r"как (?:это |вообще )?(?:работает|устроен\w*)|помоги (?:мне )?(?:разобраться|выбрать|решить|спланировать))\b"
)


def opens_dialogue(text: str) -> bool:
    return bool(_DISCUSSION.search(text))


@dataclass
class Clarification:
    choices: dict[str, str] = field(default_factory=dict)
    duration_command: str | None = None
    use_history: bool = False
    free_text: bool = False
    light_settings: dict | None = None

    def resolve(self, text: str, *, allow_free_text: bool = True) -> str | None:
        q = normalize(text)
        if self.duration_command:
            duration = duration_prefix(q)
            if duration and not duration[1]:
                return self.duration_command.format(seconds=duration[0])
        if self.free_text and allow_free_text and q:
            return text.strip()
        return self.choices.get(q)


def voice_context(messages: list[dict], query: str, recent_exchanges: int) -> list[dict]:
    """Keep the opening, recent exchanges and relevant older exchanges in chronological order."""
    turns = list(zip(messages[::2], messages[1::2]))
    recent_start = max(0, len(turns) - recent_exchanges)
    if not recent_start:
        selected = turns
    else:
        terms = _terms(query)
        if not terms:
            terms = _terms(turns[-1][0]["content"])
        relevant = []
        for i, (user, reply) in enumerate(turns[1:recent_start], 1):
            overlap = len(terms & _terms(user["content"] + " " + reply["content"]))
            if overlap:
                relevant.append((overlap, i))
        indices = sorted(i for _, i in sorted(relevant, reverse=True)[:4])
        selected = [turns[0], *(turns[i] for i in indices), *turns[recent_start:]]
    return [{**message, "content": message["content"][:1800]} for turn in selected for message in turn]


def _terms(text: str) -> set[str]:
    return {word[:5] for word in re.findall(r"[а-яёa-z0-9]+", text.lower())
            if len(word) >= 5 and word not in {"который", "почему", "какой", "какая", "расскажи", "пожалуйста"}}

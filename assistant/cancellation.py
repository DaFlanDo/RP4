"""Сигнал отмены текущего голосового запроса (локален для потока команды)."""
from contextvars import ContextVar
from threading import Event


class Interrupted(Exception):
    pass


current_cancel: ContextVar[Event | None] = ContextVar("current_cancel", default=None)


def check_cancelled() -> None:
    if is_cancelled():
        raise Interrupted


def is_cancelled() -> bool:
    event = current_cancel.get()
    return event is not None and event.is_set()

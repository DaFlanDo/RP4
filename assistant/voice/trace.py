"""Live speech diagnostics for the local Raspberry Pi user."""
from __future__ import annotations

import os
import socket
import time
from pathlib import Path

_runtime = Path("/run/user") / str(os.getuid())
_address = _runtime / "rp4smart-voice.sock"
_max_message = 16_384


def emit(stage: str, model: str, text: str) -> None:
    try:
        if not _address.exists():
            return
        message = f"{time.strftime('%H:%M:%S')}  {stage} [{model}]  {text!r}"
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            sender.setblocking(False)
            sender.sendto(message.encode()[:_max_message], str(_address))
    except OSError:
        # A closed or slow terminal must never interrupt recognition.
        pass


def main() -> None:
    import fcntl

    try:
        with (_runtime / "rp4smart-voice.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Просмотр распознавания уже открыт.") from None
            _address.unlink(missing_ok=True)
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
                receiver.bind(str(_address))
                try:
                    print("Ожидаю распознавания. Для выхода нажмите Ctrl+C.", flush=True)
                    while True:
                        print(receiver.recv(_max_message).decode(errors="replace"), flush=True)
                finally:
                    _address.unlink(missing_ok=True)
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        raise SystemExit(f"Не удалось открыть просмотр распознавания: {exc}") from None


if __name__ == "__main__":
    main()

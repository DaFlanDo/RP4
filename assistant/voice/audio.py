"""Захват и воспроизведение через PulseAudio или PortAudio."""
from __future__ import annotations

import os
import signal
import subprocess
import threading
from contextlib import contextmanager
from contextvars import ContextVar

from ..cancellation import is_cancelled

first_audio = ContextVar("first_audio", default=None)


def playback_started():
    callback = first_audio.get()
    if callback:
        callback()
        first_audio.set(None)


_playbacks = set()
_playback_lock = threading.Lock()


def echo_cancellation_enabled(setting) -> bool:
    """Автоматически доверяем только паре AEC из штатного профиля PulseAudio."""
    if setting != "auto":
        return setting is True
    return bool(os.getenv("RP4SMART_PACAT") and os.getenv("PULSE_SOURCE") == "rp4smart_aec_mic"
                and os.getenv("PULSE_SINK") == "rp4smart_aec_speaker")


def _pulse_command(mode: str, rate: int, channels: int = 1) -> list[str]:
    latency = 120 if mode == "record" else 100
    return [
        os.environ["RP4SMART_PACAT"], f"--{mode}", "--raw", "--format=s16le",
        f"--channels={channels}", f"--rate={rate}", f"--latency-msec={latency}",
    ]


@contextmanager
def capture(rate: int, blocksize: int, device, callback):
    if not os.getenv("RP4SMART_PACAT"):
        import sounddevice as sd

        with sd.RawInputStream(samplerate=rate, blocksize=blocksize, dtype="int16",
                               channels=1, device=device, callback=callback):
            yield None
        return

    with subprocess.Popen(_pulse_command("record", rate), stdout=subprocess.PIPE) as process:
        def pump():
            try:
                while data := process.stdout.read(blocksize * 2):
                    callback(data, len(data) // 2, None, None)
            except (OSError, ValueError):
                pass

        worker = threading.Thread(target=pump, daemon=True)
        worker.start()
        try:
            yield process
        finally:
            process.terminate()
            try:
                if process.stdout is not None:
                    process.stdout.close()
            except OSError:
                pass
            worker.join(timeout=2.0)
            if process.poll() is None:
                process.kill()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass


def _play_pulse(chunks, rate: int, stopped=None, *, channels: int = 1, media: bool = False,
                on_write=playback_started) -> None:
    with subprocess.Popen(_pulse_command("playback", rate, channels), stdin=subprocess.PIPE) as process:
        with _playback_lock:
            if not media:
                _playbacks.add(process)
        try:
            try:
                for chunk in chunks:
                    if is_cancelled() or process.poll() is not None or (stopped and stopped()):
                        break
                    process.stdin.write(chunk)
                    if media:
                        process.stdin.flush()
                    on_write()
            except BrokenPipeError:
                pass
            finally:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            if media and stopped and stopped():
                process.terminate()
            result = process.wait()
            if result not in (0, -signal.SIGTERM):
                raise RuntimeError(f"Воспроизведение PulseAudio прервалось, код {result}")
        finally:
            with _playback_lock:
                _playbacks.discard(process)


def play(audio, rate: int, device=None) -> None:
    if os.getenv("RP4SMART_PACAT"):
        import numpy as np

        if np.issubdtype(audio.dtype, np.floating):
            audio = np.clip(audio, -1, 1) * 32767
        _play_pulse((audio.astype("<i2", copy=False).tobytes(),), rate)
        return

    import sounddevice as sd

    if is_cancelled():
        return
    playback_started()
    sd.play(audio, rate, device=device, blocking=True)


def output_format(device) -> tuple[int, int]:
    if os.getenv("RP4SMART_PACAT"):
        return 48000, 2
    import sounddevice as sd

    info = sd.query_devices(device, "output")
    return int(info["default_samplerate"]), min(2, info["max_output_channels"])


def play_chunks(chunks, rate: int, device, stopped, *, channels: int = 1, media: bool = False,
                on_write=playback_started) -> None:
    if os.getenv("RP4SMART_PACAT"):
        _play_pulse(chunks, rate, stopped, channels=channels, media=media, on_write=on_write)
        return

    import sounddevice as sd

    with sd.RawOutputStream(samplerate=rate, channels=channels, dtype="int16", device=device,
                            latency="low" if media else None) as out:
        tail = b""
        frame_bytes = 2 * channels
        for chunk in chunks:
            if is_cancelled() or stopped():
                break
            data = tail + chunk
            complete = len(data) - len(data) % frame_bytes
            block_bytes = max(1, rate // 50) * frame_bytes
            for offset in range(0, complete, block_bytes):
                if is_cancelled() or stopped():
                    out.abort()
                    return
                out.write(data[offset:min(offset + block_bytes, complete)])
                on_write()
            tail = data[complete:]
        if media and stopped():
            out.abort()


def stop() -> None:
    if os.getenv("RP4SMART_PACAT"):
        with _playback_lock:
            for process in _playbacks:
                process.terminate()
        return

    import sounddevice as sd

    sd.stop()

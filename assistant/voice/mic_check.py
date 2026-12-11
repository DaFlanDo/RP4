"""Play back five seconds from the Raspberry Pi assistant's microphone."""
from __future__ import annotations

import os
import shlex
import subprocess

from ..config import load_config
from .audio import _pulse_command


def main() -> None:
    try:
        settings = subprocess.check_output(
            ["systemctl", "--user", "show", "rp4smart.service", "-p", "Environment", "--value"],
            text=True, timeout=5,
        )
        service_env = dict(item.split("=", 1) for item in shlex.split(settings) if "=" in item)
        keys = ("LD_LIBRARY_PATH", "PULSE_SERVER", "PULSE_SOURCE", "PULSE_SINK", "RP4SMART_PACAT")
        for key in keys:
            if key in service_env:
                os.environ[key] = service_env[key]
        if not service_env.get("RP4SMART_PACAT") or not service_env.get("PULSE_SOURCE"):
            raise SystemExit("В службе rp4smart не настроен вход PulseAudio.")

        rate = load_config()["stt"]["sample_rate"]
        byte_count = 5 * rate * 2  # 5 seconds, mono PCM16
        print("Говори сейчас. Через пять секунд включу запись.", flush=True)
        with subprocess.Popen(_pulse_command("record", rate), stdout=subprocess.PIPE) as recorder:
            try:
                pcm = subprocess.check_output(["head", "-c", str(byte_count)], stdin=recorder.stdout, timeout=9)
            finally:
                recorder.terminate()
        if len(pcm) != byte_count:
            raise SystemExit("Запись с микрофона прервалась.")
        print("Воспроизвожу запись.", flush=True)
        subprocess.run(_pulse_command("playback", rate), input=pcm, check=True, timeout=12)
    except KeyboardInterrupt:
        pass
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Проверка микрофона не удалась: {exc}") from None


if __name__ == "__main__":
    main()

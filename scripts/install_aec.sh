#!/usr/bin/env bash
# Дополнительный профиль для отдельного PulseAudio с WebRTC AEC.
set -euo pipefail
cd "$(dirname "$0")/.."
project=$PWD
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

if [[ $project != "$HOME/RP4SMART" || ! -x .venv/bin/python ]]; then
    echo "Сначала выполните scripts/install_pi.sh в ~/RP4SMART." >&2
    exit 1
fi
if systemctl is-active --quiet rp4smart.service || systemctl is-enabled --quiet rp4smart.service ||
   systemctl --user is-active --quiet rp4smart-pm2.service; then
    echo "Сначала отключите прежний автозапуск. Нельзя запускать два ассистента одновременно." >&2
    exit 1
fi
for tool in pulseaudio pacat pactl arecord aplay; do
    command -v "$tool" >/dev/null || { echo "Не установлен $tool" >&2; exit 1; }
done
for card in $(sed -n 's/.*hw:CARD=\([a-zA-Z0-9_]*\),.*/\1/p' systemd/audio/asound.conf); do
    if [[ ! -e /proc/asound/$card ]]; then
        echo "Не найдена карта $card. Сверьте systemd/audio/asound.conf с arecord -l и aplay -l." >&2
        exit 1
    fi
done

mkdir -p "$unit_dir"
# Системный PulseAudio сам находит каталог модулей своей версии.
sed -e '/^Environment=LD_LIBRARY_PATH=/d' -e '/^Nice=/d' \
    -e "s|^ExecStart=[^ ]*|ExecStart=$(command -v pulseaudio)|" \
    -e 's/ --dl-search-path=[^ ]*//' systemd/rp4smart-audio.service > "$unit_dir/rp4smart-audio.service"
cat > "$unit_dir/rp4smart.service" <<EOF
[Unit]
Description=RP4SMART with WebRTC AEC
Requires=rp4smart-audio.service
After=rp4smart-audio.service
PartOf=rp4smart-audio.service

[Service]
WorkingDirectory=%h/RP4SMART
Environment=RP4SMART_PACAT=$(command -v pacat)
Environment=PULSE_SERVER=unix:%t/rp4smart-audio/native
Environment=PULSE_SOURCE=rp4smart_aec_mic
Environment=PULSE_SINK=rp4smart_aec_speaker
ExecStart=%h/RP4SMART/.venv/bin/python -m assistant
UMask=0077
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user restart rp4smart-audio.service
export PULSE_SERVER="unix:${XDG_RUNTIME_DIR:?}/rp4smart-audio/native"
for attempt in {1..20}; do
    if pactl list short sources 2>/dev/null | grep -qw rp4smart_aec_mic &&
       pactl list short sinks 2>/dev/null | grep -qw rp4smart_aec_speaker; then
        systemctl --user enable rp4smart.service
        systemctl --user restart rp4smart.service
        exit 0
    fi
    sleep 0.5
done
echo "Пара AEC не найдена. Проверьте journalctl --user -u rp4smart-audio.service" >&2
exit 1

#!/usr/bin/env bash
# Запуск Music Assistant и Snapclient на Raspberry Pi с установленной Малиной.
set -euo pipefail
cd "$(dirname "$0")/.."

image=ghcr.io/music-assistant/server:2.10.15
instance=rp4smart-music-assistant
player_service=rp4smart-snapclient.service
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

if ! systemctl --user is-active --quiet rp4smart-audio.service; then
    echo "Сначала настройте пользовательский профиль PulseAudio по инструкции в README.md." >&2
    exit 1
fi

sudo -v
if ! command -v snapclient >/dev/null; then
    sudo apt-get install -y --no-install-recommends docker.io docker-cli snapclient
    sudo systemctl disable --now snapclient.service
elif ! command -v docker >/dev/null; then
    sudo apt-get install -y --no-install-recommends docker.io docker-cli
fi

sudo systemctl start docker.service
if sudo docker container inspect "$instance" >/dev/null 2>&1; then
    sudo docker start "$instance" >/dev/null
else
    sudo docker run --detach --name "$instance" --network host --restart unless-stopped \
        --mount type=volume,source=rp4smart-music-assistant-data,target=/data "$image"
fi

mkdir -p "$unit_dir"
install -m 644 "systemd/$player_service" "$unit_dir/$player_service"
systemctl --user daemon-reload
systemctl --user enable --now "$player_service"
printf 'Music Assistant: http://%s.local:8095\n' "$(hostname)"

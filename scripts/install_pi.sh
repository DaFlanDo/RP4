#!/usr/bin/env bash
# Установка на Raspberry Pi 4 (Raspberry Pi OS Bookworm 64-bit).
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT=$(pwd)

echo "→ Системные пакеты"
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev libportaudio2 alsa-utils wget unzip bzip2

echo "→ Python-окружение"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-voice.txt

echo "→ Модели"
./scripts/download_models.sh

[ -f config.yaml ] || cp config.example.yaml config.yaml
[ -f .env ] || { cp .env.example .env; chmod 600 .env; }

echo "→ Сервис systemd"
sed -e "s|__PROJECT__|$PROJECT|g" -e "s|__USER__|$USER|g" systemd/rp4smart.service | sudo tee /etc/systemd/system/rp4smart.service >/dev/null
sudo systemctl daemon-reload

cat <<MSG

Готово! Дальше:
  1. Впишите ключ в $PROJECT/.env  (ANTHROPIC_API_KEY=...)
  2. Проверьте звук:      arecord -l ; aplay -l ; .venv/bin/python -m sounddevice
  3. Проверьте в тексте:  .venv/bin/python -m assistant --text
  4. Голосом:             .venv/bin/python -m assistant
  5. Выберите один профиль. Для WebRTC AEC см. README.md и scripts/install_aec.sh.
     Обычный автозапуск:          sudo systemctl enable --now rp4smart ; journalctl -u rp4smart -f
MSG

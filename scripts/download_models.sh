#!/usr/bin/env bash
# Скачивает офлайн-модели: Vosk (слово-обращение, ~45 МБ), GigaAM (команды, ~165 МБ) и голос Piper (запасной, ~60 МБ).
# Голос можно сменить: VOICE=ru_RU-denis-medium ./scripts/download_models.sh
# (есть irina, denis, dmitri, ruslan)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models/piper

# wget есть на Pi, на macOS — только curl
fetch() {
  if command -v wget >/dev/null; then wget -q --show-progress -O "$1" "$2"; else curl -fL --progress-bar -o "$1" "$2"; fi
}

VOSK=vosk-model-small-ru-0.22
if [ ! -d "models/$VOSK" ]; then
  echo "→ Vosk $VOSK"
  fetch "models/$VOSK.zip" "https://alphacephei.com/vosk/models/$VOSK.zip"
  unzip -q "models/$VOSK.zip" -d models && rm "models/$VOSK.zip"
fi

GIGAAM=sherpa-onnx-nemo-ctc-giga-am-v3-russian-2025-12-16
if [ ! -d "models/$GIGAAM" ]; then
  echo "→ GigaAM $GIGAAM (~165 МБ)"
  fetch "models/$GIGAAM.tar.bz2" "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$GIGAAM.tar.bz2"
  tar xjf "models/$GIGAAM.tar.bz2" -C models && rm "models/$GIGAAM.tar.bz2"
fi

TURN=models/smart-turn/smart-turn-v3.2-cpu.onnx
if [ ! -f "$TURN" ]; then
  echo "→ Smart Turn v3.2 (~9 МБ)"
  mkdir -p models/smart-turn
  fetch "$TURN" "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx"
fi

VOICE=${VOICE:-ru_RU-irina-medium}
NAME=$(echo "$VOICE" | cut -d- -f2)
QUALITY=$(echo "$VOICE" | cut -d- -f3)
BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/$NAME/$QUALITY"
for f in "$VOICE.onnx" "$VOICE.onnx.json"; do
  if [ ! -f "models/piper/$f" ]; then
    echo "→ Piper $f"
    fetch "models/piper/$f" "$BASE/$f"
  fi
done
echo "Готово. Модели в ./models"

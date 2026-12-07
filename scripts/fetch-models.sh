#!/bin/sh
# Download local KWS (wenetspeech-3.3M) and Silero VAD ONNX models into models/.
set -eu

FORCE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    -h|--help)
      echo "Usage: $0 [--force]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

MODELS_DIR=${MODELS_DIR:-models}
KWS_NAME="sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
KWS_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/${KWS_NAME}.tar.bz2"
VAD_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"

mkdir -p "$MODELS_DIR"

KWS_DIR="$MODELS_DIR/$KWS_NAME"
if [ "$FORCE" -eq 1 ] || [ ! -s "$KWS_DIR/tokens.txt" ]; then
  echo "Fetching $KWS_NAME..."
  KWS_ARCHIVE="$MODELS_DIR/${KWS_NAME}.tar.bz2.part"
  rm -f "$KWS_ARCHIVE"
  curl -fL --retry 3 --retry-delay 2 -o "$KWS_ARCHIVE" "$KWS_URL"
  rm -rf "$KWS_DIR"
  tar -xjf "$KWS_ARCHIVE" -C "$MODELS_DIR"
  rm -f "$KWS_ARCHIVE"
else
  echo "KWS model already present at $KWS_DIR (use --force to re-download)"
fi

VAD_PATH="$MODELS_DIR/silero_vad.onnx"
if [ "$FORCE" -eq 1 ] || [ ! -s "$VAD_PATH" ]; then
  echo "Fetching silero_vad.onnx..."
  VAD_PART="${VAD_PATH}.part"
  rm -f "$VAD_PART"
  curl -fL --retry 3 --retry-delay 2 -o "$VAD_PART" "$VAD_URL"
  mv "$VAD_PART" "$VAD_PATH"
else
  echo "Silero VAD model already present at $VAD_PATH (use --force to re-download)"
fi

[ -s "$KWS_DIR/tokens.txt" ] || { echo "Missing $KWS_DIR/tokens.txt" >&2; exit 1; }
[ -s "$VAD_PATH" ] || { echo "Missing $VAD_PATH" >&2; exit 1; }

find "$KWS_DIR" -maxdepth 1 -name 'encoder*.onnx' | grep -q . || { echo "Missing encoder onnx in $KWS_DIR" >&2; exit 1; }
find "$KWS_DIR" -maxdepth 1 -name 'decoder*.onnx' | grep -q . || { echo "Missing decoder onnx in $KWS_DIR" >&2; exit 1; }
find "$KWS_DIR" -maxdepth 1 -name 'joiner*.onnx' | grep -q . || { echo "Missing joiner onnx in $KWS_DIR" >&2; exit 1; }

echo "Models ready in $MODELS_DIR:"
ls -lh "$VAD_PATH" "$KWS_DIR"/*.onnx "$KWS_DIR/tokens.txt"

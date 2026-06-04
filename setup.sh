#!/usr/bin/env bash
# One-time setup / repair.
#
# The project already ships with a working virtualenv at .venv-transcribe
# (WhisperX + Torch/CUDA + SpeechBrain + sklearn/scipy). This script makes sure
# the two extra runtime deps (yt-dlp, opencv) are present and that all imports
# resolve. Run it once after cloning / moving the project.
set -euo pipefail
cd "$(dirname "$0")"

VENV=".venv-transcribe"
PY="$VENV/bin/python"

if [ ! -x "$PY" ] && ! "$PY" --version >/dev/null 2>&1; then
  echo "Creating virtualenv at $VENV ..."
  python3 -m venv "$VENV"
  echo "NOTE: a fresh venv needs the full stack. Installing (this is large):"
  "$PY" -m pip install --upgrade pip
  # Torch with CUDA — adjust the index URL to match your CUDA toolkit if needed.
  "$PY" -m pip install torch torchaudio torchvision
  "$PY" -m pip install whisperx speechbrain scikit-learn scipy numpy
fi

echo "Ensuring downloader + slide-detection deps ..."
"$PY" -m pip install --quiet --upgrade yt-dlp opencv-python-headless

echo "Verifying imports ..."
"$PY" - <<'PYEOF'
import importlib
mods = ["torch", "whisperx", "speechbrain", "sklearn", "scipy", "numpy",
        "yt_dlp", "cv2"]
for m in mods:
    importlib.import_module(m)
import torch
print("All imports OK.")
print("CUDA available:", torch.cuda.is_available())
PYEOF

echo
echo "Setup complete. Edit config.toml and download.txt, then run:  ./run.sh"

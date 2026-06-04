#!/usr/bin/env bash
# Convenience launcher. Use this so you never deal with the venv directly.
#   ./run.sh                 process download.txt
#   ./run.sh <url>           process a single URL/playlist
#   ./run.sh --list          preview what would be processed
set -euo pipefail
cd "$(dirname "$0")"
exec .venv-transcribe/bin/python run.py "$@"

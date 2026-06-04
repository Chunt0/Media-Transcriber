"""Load config.toml and merge it over built-in defaults.

Uses the stdlib `tomllib` (Python 3.11+) so no extra dependency is needed to
read the config. Unknown keys are kept; missing keys fall back to defaults.
"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, dict[str, Any]] = {
    "download": {
        "mode": "video",
        "output_dir": "output",
        "video_format": "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
        "audio_format": "bestaudio/best",
        "force": False,
        "keep_media": False,
    },
    "transcribe": {
        "model": "large-v3",
        "language": "",
        "batch_size": 16,
    },
    "diarization": {
        "mode": "auto",
        "max_speakers": 6,
    },
    "slides": {
        "enabled": True,
        "sample_interval": 1.0,
        "threshold": 0.12,
        "min_slide_duration": 2.0,
        "resize_width": 480,
    },
}


class Config:
    """Dotted-section access to merged config, e.g. cfg.download["mode"]."""

    def __init__(self, data: dict[str, Any]):
        self._data = data
        for section, values in data.items():
            setattr(self, section, values)

    def __getitem__(self, section: str) -> dict[str, Any]:
        return self._data[section]

    def as_dict(self) -> dict[str, Any]:
        return self._data


def _deep_merge(base: dict, override: dict) -> dict:
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path = "config.toml") -> Config:
    path = Path(path)
    user: dict[str, Any] = {}
    if path.exists():
        with open(path, "rb") as f:
            user = tomllib.load(f)
    return Config(_deep_merge(DEFAULTS, user))

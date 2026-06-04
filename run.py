#!/usr/bin/env python3
"""Media-Transcription — entry point.

Usage:
  python run.py                      process every URL in download.txt
  python run.py <url> [<url> ...]    process one or more URLs directly (ad hoc)
  python run.py --config my.toml     use a different config file
  python run.py --input other.txt    use a different URL list
  python run.py --force              re-process videos already finished
  python run.py --list               just list the videos that would be processed
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings
from pathlib import Path

# Quiet the noisy (but harmless) ML-library chatter so the progress output is
# readable. Set MEDIATOOL_VERBOSE=1 to see everything.
if not os.environ.get("MEDIATOOL_VERBOSE"):
    warnings.filterwarnings("ignore")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    # Sledgehammer: silence all INFO/DEBUG logging from every library (whisperx,
    # pyannote, lightning, ...) regardless of when they configure their loggers.
    # WARNING+ still surfaces so real problems aren't hidden.
    logging.disable(logging.INFO)

from mediatool import downloader
from mediatool.config import load_config
from mediatool.pipeline import run_batch


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download, transcribe, diarize and "
                                            "slice slide-deck videos into slides.")
    p.add_argument("urls", nargs="*", help="URLs to process instead of download.txt")
    p.add_argument("--config", default="config.toml", help="config file (default: config.toml)")
    p.add_argument("--input", default="download.txt", help="URL list file (default: download.txt)")
    p.add_argument("--force", action="store_true", help="re-process finished videos")
    p.add_argument("--list", action="store_true", help="list videos and exit")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.force:
        cfg.download["force"] = True

    # Single-instance lock: two runs sharing one output/ would download into the
    # same files and corrupt each other's partial downloads. Refuse to start a
    # second one.
    out_root = Path(cfg.download["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock_path = out_root / ".run.lock"
    lock_file = open(lock_path, "w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"Another run is already in progress (lock: {lock_path.resolve()}).\n"
              f"Wait for it to finish, or stop it before starting another.")
        return 1

    if args.urls:
        urls = args.urls
    else:
        urls = downloader.read_url_list(args.input)
        if not urls:
            print(f"No URLs found. Add some to {Path(args.input).resolve()} "
                  f"(one per line), or pass a URL on the command line.")
            return 1

    if args.list:
        print("Videos that would be processed:")
        for e in downloader.expand_urls(urls):
            tag = f"  [{e.playlist}]" if e.playlist else ""
            print(f"  - {e.title}{tag}")
        return 0

    run_batch(urls, cfg, single=bool(args.urls))
    return 0


if __name__ == "__main__":
    sys.exit(main())

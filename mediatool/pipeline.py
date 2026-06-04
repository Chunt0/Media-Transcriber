"""Orchestration: tie download -> transcribe -> slides -> report together,
for a single video and for a whole batch (resume-safe)."""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from . import downloader, report, slides as slides_mod
from .config import Config
from .downloader import VideoEntry
from .transcribe import Transcriber

DONE_MARKER = ".done"


def process_video(entry: VideoEntry, cfg: Config, transcriber: Transcriber,
                  out_root: Path) -> dict:
    """Run the full pipeline for one video. Returns a small status dict."""
    out_dir = out_root / entry.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / DONE_MARKER

    if marker.exists() and not cfg.download["force"]:
        return {"slug": entry.slug, "status": "skipped"}

    mode = cfg.download["mode"]
    print(f"  ↓ downloading ({mode}): {entry.title}", flush=True)
    media = downloader.download(
        entry, out_dir, mode=mode,
        video_format=cfg.download["video_format"],
        audio_format=cfg.download["audio_format"],
    )

    print("  ✎ transcribing ...", flush=True)
    tr = transcriber.transcribe(media)
    report.write_transcript_files(out_dir, entry.title, tr)
    print(f"    -> {tr['num_speakers']} speaker(s), {len(tr['turns'])} turns",
          flush=True)

    slide_list: list[dict] = []
    do_slides = mode == "video" and cfg.slides["enabled"]
    if do_slides:
        print("  ⌗ detecting slides ...", flush=True)
        try:
            slide_list = slides_mod.detect_slides(
                media, out_dir / "slides",
                sample_interval=cfg.slides["sample_interval"],
                threshold=cfg.slides["threshold"],
                min_slide_duration=cfg.slides["min_slide_duration"],
                resize_width=cfg.slides["resize_width"],
            )
            print(f"    -> {len(slide_list)} slides", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"    ! slide detection failed: {e}", flush=True)

    if slide_list:
        report.write_slide_report(out_dir, entry.title, tr, slide_list)
        report.write_combined_markdown(out_dir, entry.title, tr, slide_list)
    else:
        report.write_transcript_only_report(out_dir, entry.title, tr)

    if not cfg.download["keep_media"]:
        for f in out_dir.glob("media.*"):
            try:
                f.unlink()
            except OSError:
                pass

    marker.write_text(json.dumps({
        "id": entry.id, "title": entry.title, "url": entry.url,
        "mode": mode, "num_speakers": tr["num_speakers"],
        "num_slides": len(slide_list),
    }, indent=2))
    return {"slug": entry.slug, "status": "done", "slides": len(slide_list)}


def run_batch(urls: list[str], cfg: Config, *, single: bool = False) -> None:
    out_root = Path(cfg.download["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    print("Expanding URLs (playlists -> videos) ...")
    entries = downloader.expand_urls(urls)
    if not entries:
        print("No videos found. Check download.txt / the URL you passed.")
        return
    print(f"Found {len(entries)} video(s) to process.\n")

    transcriber = Transcriber(
        model=cfg.transcribe["model"],
        language=cfg.transcribe["language"],
        batch_size=cfg.transcribe["batch_size"],
        diarization=cfg.diarization["mode"],
        max_speakers=cfg.diarization["max_speakers"],
    )

    results = {"done": 0, "skipped": 0, "failed": 0}
    failures: list[tuple[str, str]] = []
    t0 = time.time()
    for i, entry in enumerate(entries, 1):
        print(f"[{i}/{len(entries)}] {entry.title}")
        try:
            res = process_video(entry, cfg, transcriber, out_root)
            results[res["status"]] += 1
            if res["status"] == "skipped":
                print("    (already done — skipping; set force=true to redo)")
        except KeyboardInterrupt:
            print("\nInterrupted. Re-run later to resume where you left off.")
            break
        except Exception as e:  # noqa: BLE001 - never let one video kill the batch
            results["failed"] += 1
            failures.append((entry.title, str(e)))
            print(f"    ! FAILED: {e}")
            traceback.print_exc()
        print()

    dt = int(time.time() - t0)
    print("=" * 60)
    print(f"Done in {dt // 60}m{dt % 60}s — "
          f"{results['done']} processed, {results['skipped']} skipped, "
          f"{results['failed']} failed.")
    if failures:
        print("\nFailures (re-run to retry these):")
        for title, err in failures:
            print(f"  - {title}: {err}")
    print(f"\nResults are in: {out_root.resolve()}")

"""Detect slide changes in a video and save one frame per slide.

Approach (robust for slide decks / screen recordings):
  - sample one frame every `sample_interval` seconds (slides change slowly)
  - downscale + grayscale + blur each sample
  - compare against the *current slide's* frame; when the mean pixel difference
    exceeds `threshold`, a new slide has appeared
  - `min_slide_duration` suppresses transient animations / build-in effects
  - save each detected slide as a full-resolution PNG and record its time range
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _prep(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, int(h * width / w)))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def detect_slides(video_path: str | Path, slides_dir: str | Path, *,
                  sample_interval: float = 1.0, threshold: float = 0.12,
                  min_slide_duration: float = 2.0, resize_width: int = 480) -> list[dict]:
    video_path = str(video_path)
    slides_dir = Path(slides_dir)
    slides_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total else 0.0
    step = max(1, int(round(fps * sample_interval)))

    slides: list[dict] = []
    ref = None              # prepped frame of the current (settled) slide
    prev = None             # previous sampled prepped frame
    last_change_t = -1e9
    # Once a change is detected we wait for the picture to stop moving before
    # saving, so crossfades/animations are captured fully settled, not mid-fade.
    stable_threshold = max(0.02, threshold * 0.35)
    max_settle_samples = 8  # give up waiting after this many samples
    in_transition = False
    pending_start = 0.0
    settle_count = 0

    def save_slide(frame_bgr: np.ndarray, start_t: float):
        idx = len(slides)
        name = f"slide_{idx:04d}.png"
        cv2.imwrite(str(slides_dir / name), frame_bgr)
        slides.append({"index": idx, "start": round(start_t, 3), "end": None,
                       "image": f"slides/{name}"})

    frame_no = 0
    while True:
        ok = cap.grab()              # cheap: advance without decoding
        if not ok:
            break
        if frame_no % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                t = frame_no / fps
                small = _prep(frame, resize_width)
                if ref is None:
                    save_slide(frame, t)
                    ref = small
                    last_change_t = t
                elif not in_transition:
                    diff = float(np.mean(cv2.absdiff(small, ref))) / 255.0
                    if diff > threshold and (t - last_change_t) >= min_slide_duration:
                        in_transition = True
                        pending_start = t      # when the new slide began appearing
                        settle_count = 0
                else:
                    # Waiting for the new slide to settle (stop changing).
                    moving = float(np.mean(cv2.absdiff(small, prev))) / 255.0
                    settle_count += 1
                    if moving < stable_threshold or settle_count >= max_settle_samples:
                        slides[-1]["end"] = round(pending_start, 3)
                        save_slide(frame, pending_start)
                        ref = small
                        last_change_t = t
                        in_transition = False
                prev = small
        frame_no += 1

    cap.release()
    if slides:
        slides[-1]["end"] = round(duration if duration else last_change_t, 3)
    for s in slides:
        s["duration"] = round((s["end"] or s["start"]) - s["start"], 3)
    return slides

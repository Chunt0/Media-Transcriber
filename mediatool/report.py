"""Write human- and machine-readable outputs for one processed video:

  transcript.txt   grouped by speaker turn with timestamps
  transcript.srt   subtitles
  transcript.json  full structured transcript (turns + segments)
  slides.json      slides with their time range + the text spoken during each
  report.md        the headline artifact: every slide image + its timestamp
                   range + the transcript spoken while it was on screen
"""
from __future__ import annotations

import json
from pathlib import Path


def fmt(t: float) -> str:
    t = float(t)
    h, m, s = int(t // 3600), int((t % 3600) // 60), int(t % 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def srt_ts(t: float) -> str:
    t = float(t)
    h, m, s = int(t // 3600), int((t % 3600) // 60), int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_transcript_files(out_dir: Path, title: str, tr: dict) -> None:
    multi = tr["num_speakers"] > 1
    base = out_dir / "transcript"

    with open(base.with_suffix(".txt"), "w") as f:
        f.write(f"Transcript: {title}\n")
        f.write(f"Language: {tr['language']} | Speakers: {tr['num_speakers']} | "
                f"Turns: {len(tr['turns'])}\n")
        f.write("=" * 72 + "\n\n")
        for t in tr["turns"]:
            label = f"{t['speaker']} " if multi else ""
            f.write(f"[{fmt(t['start'])} - {fmt(t['end'])}] {label}\n")
            f.write(t["text"].strip() + "\n\n")

    with open(base.with_suffix(".srt"), "w") as f:
        for i, s in enumerate(tr["segments"], 1):
            label = f"{s['speaker']}: " if multi else ""
            f.write(f"{i}\n{srt_ts(s['start'])} --> {srt_ts(s['end'])}\n"
                    f"{label}{s['text'].strip()}\n\n")

    with open(base.with_suffix(".json"), "w") as f:
        json.dump(tr, f, indent=2, default=str)


def _text_for_interval(segments: list[dict], start: float, end: float,
                       multi: bool) -> str:
    """Collect transcript text whose segments overlap [start, end)."""
    parts: list[str] = []
    last_spk = None
    for s in segments:
        if float(s["end"]) <= start or float(s["start"]) >= end:
            continue
        txt = s["text"].strip()
        if not txt:
            continue
        if multi and s.get("speaker") != last_spk:
            parts.append(f"\n**{s['speaker']}:** {txt}")
            last_spk = s["speaker"]
        else:
            parts.append(txt)
    return " ".join(parts).strip()


def write_slide_report(out_dir: Path, title: str, tr: dict,
                       slides: list[dict]) -> None:
    multi = tr["num_speakers"] > 1
    enriched = []
    for s in slides:
        text = _text_for_interval(tr["segments"], s["start"],
                                  s["end"] if s["end"] is not None else 1e12, multi)
        enriched.append({**s, "text": text})

    with open(out_dir / "slides.json", "w") as f:
        json.dump({"title": title, "language": tr["language"],
                   "num_speakers": tr["num_speakers"], "slides": enriched},
                  f, indent=2, default=str)

    with open(out_dir / "report.md", "w") as f:
        f.write(f"# {title}\n\n")
        f.write(f"_Language: {tr['language']} · Speakers: {tr['num_speakers']} · "
                f"Slides: {len(enriched)}_\n\n")
        f.write("---\n\n")
        for s in enriched:
            rng = f"{fmt(s['start'])} – {fmt(s['end']) if s['end'] is not None else '...'}"
            f.write(f"## Slide {s['index'] + 1} · [{rng}]\n\n")
            f.write(f"![Slide {s['index'] + 1}]({s['image']})\n\n")
            f.write((s["text"] or "_(no speech during this slide)_") + "\n\n")


def write_combined_markdown(out_dir: Path, title: str, tr: dict,
                            slides: list[dict]) -> None:
    """Transcript-first single file: the narration flows top-to-bottom in
    reading order, with each slide image dropped inline at the moment it
    appears. This is the easiest single artifact for a human — or an LLM — to
    read end to end. Written to `transcript_with_slides.md`.
    """
    multi = tr["num_speakers"] > 1
    segments = [s for s in tr["segments"] if s["text"].strip()]

    def slide_for(t: float) -> int:
        idx = 0
        for i, s in enumerate(slides):
            if t >= s["start"]:
                idx = i
            else:
                break
        return idx

    out: list[str] = [
        f"# {title}\n",
        f"_Language: {tr['language']} · Speakers: {tr['num_speakers']} · "
        f"Slides: {len(slides)} · Transcript + slides, in reading order_\n",
        "---\n",
    ]

    current = -1
    last_spk = None
    para: list[str] = []

    def flush():
        if para:
            out.append(" ".join(para).strip() + "\n")
            para.clear()

    for seg in segments:
        idx = slide_for(float(seg["start"]))
        if idx != current:
            flush()
            current = idx
            s = slides[idx]
            rng = f"{fmt(s['start'])} – {fmt(s['end']) if s['end'] is not None else '...'}"
            out.append(f"## Slide {idx + 1} · [{rng}]\n")
            out.append(f"![Slide {idx + 1}]({s['image']})\n")
            last_spk = None
        if multi and seg.get("speaker") != last_spk:
            flush()
            out.append(f"**{seg['speaker']}:**")
            last_spk = seg["speaker"]
        para.append(seg["text"].strip())
    flush()

    (out_dir / "transcript_with_slides.md").write_text("\n".join(out))


def write_transcript_only_report(out_dir: Path, title: str, tr: dict) -> None:
    """Audio mode (or video with no slides): a transcript-only report.md."""
    multi = tr["num_speakers"] > 1
    with open(out_dir / "report.md", "w") as f:
        f.write(f"# {title}\n\n")
        f.write(f"_Language: {tr['language']} · Speakers: {tr['num_speakers']} · "
                f"Turns: {len(tr['turns'])}_\n\n---\n\n")
        for t in tr["turns"]:
            label = f"**{t['speaker']}** " if multi else ""
            f.write(f"**[{fmt(t['start'])} – {fmt(t['end'])}]** {label}\n\n")
            f.write(t["text"].strip() + "\n\n")

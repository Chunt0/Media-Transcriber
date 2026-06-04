# Media-Transcription

Download YouTube videos & playlists, **transcribe** them (with optional speaker
detection), and — for slide-deck / screen-recording videos — automatically
**break each video into its slides**, each paired with its on-screen time range
and the transcript spoken while it was shown.

Built for batches: point it at a 200-video playlist, run one command, walk away.
It runs entirely **locally on your GPU** — no API keys, no per-minute costs.

---

## What you get per video

Everything lands in `output/<video-title>/`:

| File | What it is |
|------|------------|
| `transcript_with_slides.md` | **Best for reading / feeding to an LLM.** The full transcript flowing top-to-bottom, with each slide image dropped inline at the moment it appears. One self-contained file. (Video mode only.) |
| `report.md` | Slide-centric view: each slide image + its `[start – end]` time + the transcript spoken during it. (In audio mode: a clean timestamped transcript.) |
| `slides/slide_0000.png` … | One full-resolution frame per detected slide. |
| `slides.json` | Machine-readable: every slide with `start`, `end`, `duration`, `image`, and `text`. |
| `transcript.txt` | Human-readable transcript, grouped by speaker turn with timestamps. |
| `transcript.srt` | Subtitles. |
| `transcript.json` | Full structured transcript (turns + word-aligned segments). |
| `.done` | Marker so re-runs skip finished videos (resume-safe). |

---

## Quick start

```bash
# 1. (once) make sure dependencies are present
./setup.sh

# 2. put URLs — videos and/or playlists — in download.txt (one per line)
#    a sample playlist is already there.

# 3. choose video vs audio and other options in config.toml

# 4. go
./run.sh
```

That’s it. Results appear under `output/`. Re-running resumes where it left off.

> You do **not** need Claude Code or any editor to run this — `./run.sh` is the
> whole interface.

---

## Configuration (`config.toml`)

The file is commented; the knobs that matter most:

```toml
[download]
mode = "video"      # "video" = download video + extract slides
                    # "audio" = audio only, transcript only (faster)
keep_media = false  # false deletes the downloaded video/audio after the
                    # transcript + slides are extracted (saves disk). Set
                    # true to keep media.mp4 / media.* in each output folder.

[diarization]
mode = "off"        # "off"  = single narrator (default)
                    # "auto" = detect number of speakers
                    # "2"    = force an exact count (interviews/panels)

[slides]
threshold = 0.12          # lower = more sensitive (more slides)
min_slide_duration = 2.0  # ignore changes faster than this (animations)
sample_interval = 1.0     # seconds between sampled frames
```

### Tuning slide detection
- **Missing slides** (two slides merged into one): **lower** `threshold`
  (e.g. `0.08`) and/or **lower** `min_slide_duration`.
- **Too many slides** (animations/build-ins counted as slides): **raise**
  `threshold` (e.g. `0.18`) and/or **raise** `min_slide_duration`.
- For very fast decks, lower `sample_interval` to `0.5` for tighter timing.

---

## Usage

```bash
./run.sh                      # process every URL in download.txt
./run.sh <url> [<url> ...]    # process one or more URLs right now (ad hoc)
./run.sh --list               # preview what would be processed (no download)
./run.sh --force              # re-process videos already finished
./run.sh --input other.txt    # use a different URL list
./run.sh --config other.toml  # use a different config
```

**Adding more content later** is the whole point of being extensible: drop new
video or playlist links into `download.txt` (or pass them on the command line)
and run again. Already-finished videos are skipped automatically.

---

## How it works

```
download.txt ─▶ expand playlists ─▶ for each video:
                                        download (yt-dlp)
                                        transcribe + align   (WhisperX, GPU)
                                        detect speakers       (SpeechBrain ECAPA, if enabled)
                                        detect slide changes  (OpenCV)  ← video mode only
                                        write report.md / slides.json / transcript.*
```

- **Transcription:** WhisperX (`large-v3`) with wav2vec2 forced alignment for
  accurate word/segment timestamps.
- **Speaker detection:** ECAPA-TDNN embeddings per segment, clustered with a
  silhouette-based speaker-count estimate. Conservative by design so a lone
  narrator isn’t split into phantom speakers.
- **Slide detection:** samples a frame every `sample_interval`s, compares it to the
  current slide; a large enough change starts a new slide. Saves the full-res
  frame and records the time range.
- **Alignment:** the report maps each slide’s `[start, end)` window onto the
  transcript segments that overlap it.

### Project layout
```
config.toml            your settings
download.txt           input URLs
run.sh / run.py        entry point
setup.sh               installer / repair
mediatool/
  config.py            load config.toml + defaults
  downloader.py        yt-dlp: expand playlists, download per video
  transcribe.py        WhisperX + ECAPA diarization (models loaded once, reused)
  slides.py            OpenCV slide-change detection
  report.py            merge transcript + slides -> report.md / slides.json
  pipeline.py          per-video + batch orchestration (resume-safe)
audio/                 original reference scripts (transcribe.py, recluster.py)
```

---

## Requirements

- NVIDIA GPU (CUDA) strongly recommended — CPU works but is far slower.
- `ffmpeg` on PATH (used by WhisperX and yt-dlp).
- The bundled `.venv-transcribe` already contains the heavy stack
  (Torch/CUDA, WhisperX, SpeechBrain, scikit-learn). `./setup.sh` adds
  `yt-dlp` + `opencv` and verifies everything imports.

---

## Troubleshooting

- **`./run.sh: permission denied`** → `chmod +x run.sh setup.sh`.
- **A video failed** → the batch continues; the failure is listed at the end.
  Just re-run `./run.sh` to retry only the failed/unfinished ones.
- **Re-do a video from scratch** → delete its folder in `output/`, or run with
  `--force`.
- **`pip`/`yt-dlp` "required file not found"** → the venv was moved, so its
  console-script shebangs are stale. Always use `./run.sh` (which calls the
  venv’s `python` directly) instead of the venv’s scripts. `./setup.sh` also
  works because it invokes `python -m pip`.
- **Out of GPU memory** → lower `batch_size`, or use a smaller `model`
  (`medium` / `small`) in `config.toml`.
- **0 slides + `av1 ... doesn't support hardware accelerated decoding`** →
  the video came down as AV1, which OpenCV can't decode. The default
  `video_format` already prefers H.264 (avc1) to avoid this; if you changed it,
  keep an `avc1` preference. Delete the affected `output/` folder and re-run.
- **Too noisy / want to see library logs** → run with `MEDIATOOL_VERBOSE=1`,
  e.g. `MEDIATOOL_VERBOSE=1 ./run.sh`.

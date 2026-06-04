#!/usr/bin/env python3
"""
Transcribe an audio file with speaker turn detection (diarization).

Pipeline (all non-gated models):
  1. WhisperX (faster-whisper large-v3) transcription on GPU + VAD
  2. wav2vec2 forced alignment for accurate word/segment timestamps
  3. speechbrain ECAPA-TDNN speaker embeddings per segment
  4. Agglomerative clustering -> speaker label per segment (turn detection)
  5. Merge consecutive same-speaker segments into turns

Outputs (next to the audio file):
  <name>.txt    human-readable, grouped by speaker turn with timestamps
  <name>.srt    subtitles
  <name>.json   full structured result
"""
import os
import sys
import json
import gc

import numpy as np
import torch
import whisperx

AUDIO = sys.argv[1] if len(sys.argv) > 1 else "/home/chunt/media/audio/Software-Architect.wav"
MODEL_SIZE = os.environ.get("WHISPER_MODEL", "large-v3")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE = "float16" if DEVICE == "cuda" else "int8"
BATCH = 16
SR = 16000
# cosine-distance threshold for agglomerative clustering. Lower => more speakers.
CLUSTER_THRESHOLD = float(os.environ.get("CLUSTER_THRESHOLD", "0.55"))
# force a fixed number of speakers (overrides threshold) if set, e.g. NUM_SPEAKERS=2
NUM_SPEAKERS = int(os.environ["NUM_SPEAKERS"]) if os.environ.get("NUM_SPEAKERS") else None

base = os.path.splitext(AUDIO)[0]


def fmt(t):
    t = float(t); h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def srt_ts(t):
    t = float(t); h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ---------------------------------------------------------------- transcribe
print(f"[1/4] Whisper '{MODEL_SIZE}' on {DEVICE} ({COMPUTE}) ...", flush=True)
audio = whisperx.load_audio(AUDIO)
model = whisperx.load_model(MODEL_SIZE, DEVICE, compute_type=COMPUTE)
result = model.transcribe(audio, batch_size=BATCH)
lang = result["language"]
print(f"      language={lang}  raw_segments={len(result['segments'])}", flush=True)
del model
gc.collect(); torch.cuda.empty_cache()

# ---------------------------------------------------------------- align
print("[2/4] Aligning words ...", flush=True)
model_a, metadata = whisperx.load_align_model(language_code=lang, device=DEVICE)
result = whisperx.align(result["segments"], model_a, metadata, audio, DEVICE,
                        return_char_alignments=False)
del model_a
gc.collect(); torch.cuda.empty_cache()
segments = [s for s in result["segments"] if (s.get("text") or "").strip()]
print(f"      aligned_segments={len(segments)}", flush=True)

# ---------------------------------------------------------------- embed + cluster
print("[3/4] Speaker embeddings + clustering ...", flush=True)
from speechbrain.inference.speaker import EncoderClassifier
from sklearn.cluster import AgglomerativeClustering
from scipy.spatial.distance import pdist

encoder = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    run_opts={"device": DEVICE},
    savedir=os.path.join(os.path.dirname(base), ".ecapa_model"),
)

wav = torch.from_numpy(audio).float()  # whisperx audio is mono 16k float32
embs = []
MIN_LEN = int(0.6 * SR)  # pad very short segments to >=0.6s for a stable embedding
for s in segments:
    a = int(float(s["start"]) * SR)
    b = int(float(s["end"]) * SR)
    a = max(0, a); b = min(len(wav), max(b, a + 1))
    chunk = wav[a:b]
    if len(chunk) < MIN_LEN:  # center-pad short chunks
        pad = MIN_LEN - len(chunk)
        chunk = torch.nn.functional.pad(chunk, (pad // 2, pad - pad // 2))
    with torch.no_grad():
        e = encoder.encode_batch(chunk.unsqueeze(0).to(DEVICE))
    embs.append(e.squeeze().cpu().numpy())

embs = np.vstack(embs).astype(np.float64)
# L2-normalize so euclidean clustering ~ cosine
embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)

if len(embs) == 1:
    labels = np.array([0])
elif NUM_SPEAKERS:
    labels = AgglomerativeClustering(n_clusters=NUM_SPEAKERS, metric="cosine",
                                     linkage="average").fit_predict(embs)
else:
    # if the audio is essentially one voice, max pairwise cosine distance is small
    max_d = float(pdist(embs, metric="cosine").max()) if len(embs) > 1 else 0.0
    if max_d < CLUSTER_THRESHOLD:
        labels = np.zeros(len(embs), dtype=int)
    else:
        labels = AgglomerativeClustering(
            n_clusters=None, distance_threshold=CLUSTER_THRESHOLD,
            metric="cosine", linkage="average").fit_predict(embs)

for s, lab in zip(segments, labels):
    s["speaker_id"] = int(lab)
n_spk = len(set(int(x) for x in labels))
print(f"      speakers_detected={n_spk}", flush=True)

# ---------------------------------------------------------------- turns + output
print("[4/4] Writing outputs ...", flush=True)
turns = []
for s in segments:
    spk = s["speaker_id"]
    text = s["text"].strip()
    if turns and turns[-1]["speaker_id"] == spk:
        turns[-1]["text"] += " " + text
        turns[-1]["end"] = s["end"]
    else:
        turns.append({"speaker_id": spk, "start": s["start"], "end": s["end"], "text": text})

# friendly stable names by first appearance
order = {}
for t in turns:
    if t["speaker_id"] not in order:
        order[t["speaker_id"]] = f"Speaker {len(order) + 1}"

with open(base + ".txt", "w") as f:
    f.write(f"Transcript: {os.path.basename(AUDIO)}\n")
    f.write(f"Language: {lang} | Speakers detected: {n_spk} | Turns: {len(turns)}\n")
    f.write("=" * 72 + "\n\n")
    for t in turns:
        f.write(f"[{fmt(t['start'])} - {fmt(t['end'])}] {order[t['speaker_id']]}\n")
        f.write(t["text"].strip() + "\n\n")

with open(base + ".srt", "w") as f:
    for i, s in enumerate(segments, 1):
        f.write(f"{i}\n{srt_ts(s['start'])} --> {srt_ts(s['end'])}\n")
        f.write(f"{order[s['speaker_id']]}: {s['text'].strip()}\n\n")

with open(base + ".json", "w") as f:
    json.dump({"language": lang, "num_speakers": n_spk,
               "speaker_map": {str(k): v for k, v in order.items()},
               "turns": turns, "segments": segments}, f, indent=2, default=str)

print(f"\nDone: {len(turns)} turns, {n_spk} speakers.")
print(f"  {base}.txt\n  {base}.srt\n  {base}.json")

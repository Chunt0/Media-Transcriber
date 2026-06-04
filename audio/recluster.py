#!/usr/bin/env python3
"""
Re-cluster speakers from an existing transcript JSON (segments already have
timestamps + text). Robust diarization:
  - embed every segment with ECAPA
  - cluster only LONG anchor segments (>= MIN_ANCHOR s) to find speakers
  - choose speaker count by silhouette score over k = 1..MAX_SPK
  - assign EVERY segment to the nearest speaker centroid
Rewrites <base>.txt / .srt / .json in place.
"""
import os, sys, json
import numpy as np
import torch

BASE = sys.argv[1] if len(sys.argv) > 1 else "/home/chunt/media/audio/Software-Architect"
WAV = BASE + ".wav"
SR = 16000
MIN_ANCHOR = float(os.environ.get("MIN_ANCHOR", "2.0"))   # s, reliable embeddings
MAX_SPK = int(os.environ.get("MAX_SPK", "6"))
FORCE_K = int(os.environ["NUM_SPEAKERS"]) if os.environ.get("NUM_SPEAKERS") else None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

with open(BASE + ".json") as f:
    data = json.load(f)
segments = data["segments"]
lang = data.get("language", "en")

import whisperx
audio = torch.from_numpy(whisperx.load_audio(WAV)).float()

from speechbrain.inference.speaker import EncoderClassifier
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import pdist

enc = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    run_opts={"device": DEVICE},
    savedir=os.path.join(os.path.dirname(BASE), ".ecapa_model"))

MIN_LEN = int(0.6 * SR)
embs, durs = [], []
for s in segments:
    a = int(float(s["start"]) * SR); b = int(float(s["end"]) * SR)
    a = max(0, a); b = min(len(audio), max(b, a + 1))
    durs.append((b - a) / SR)
    chunk = audio[a:b]
    if len(chunk) < MIN_LEN:
        pad = MIN_LEN - len(chunk)
        chunk = torch.nn.functional.pad(chunk, (pad // 2, pad - pad // 2))
    with torch.no_grad():
        e = enc.encode_batch(chunk.unsqueeze(0).to(DEVICE))
    embs.append(e.squeeze().cpu().numpy())

embs = np.vstack(embs).astype(np.float64)
embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
durs = np.array(durs)

anchor_idx = np.where(durs >= MIN_ANCHOR)[0]
if len(anchor_idx) < 4:                       # not enough long segments; use all
    anchor_idx = np.arange(len(embs))
A = embs[anchor_idx]

# ---- choose number of speakers ----
def cluster(k, X):
    return AgglomerativeClustering(n_clusters=k, metric="cosine",
                                   linkage="average").fit_predict(X)

if FORCE_K:
    k_best = FORCE_K
elif len(A) < 2 or float(pdist(A, metric="cosine").max()) < 0.45:
    k_best = 1
else:
    scores = {}
    for k in range(2, min(MAX_SPK, len(A) - 1) + 1):
        lab = cluster(k, A)
        if len(set(lab)) < 2:
            continue
        scores[k] = silhouette_score(A, lab, metric="cosine")
    print("  silhouette by k:", {k: round(v, 3) for k, v in scores.items()})
    # pick the highest-scoring k; require a clear positive score, else 1 speaker
    k_best = max(scores, key=scores.get) if scores else 1
    if scores and scores[k_best] < 0.10:
        k_best = 1
print(f"  chosen speakers = {k_best}")

# ---- centroids from anchors, assign all segments to nearest ----
if k_best == 1:
    labels = np.zeros(len(embs), dtype=int)
else:
    alab = cluster(k_best, A)
    cents = np.vstack([A[alab == c].mean(0) for c in range(k_best)])
    cents /= (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9)
    labels = (embs @ cents.T).argmax(1)   # cosine sim -> nearest centroid

for s, l in zip(segments, labels):
    s["speaker_id"] = int(l)
n_spk = len(set(int(x) for x in labels))

# ---- turns + outputs ----
def fmt(t):
    t = float(t); h = int(t//3600); m = int((t%3600)//60); s = int(t%60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
def srt_ts(t):
    t = float(t); h=int(t//3600); m=int((t%3600)//60); s=int(t%60); ms=int(round((t-int(t))*1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

turns = []
for s in segments:
    spk = s["speaker_id"]; text = s["text"].strip()
    if turns and turns[-1]["speaker_id"] == spk:
        turns[-1]["text"] += " " + text; turns[-1]["end"] = s["end"]
    else:
        turns.append({"speaker_id": spk, "start": s["start"], "end": s["end"], "text": text})

order = {}
for t in turns:
    order.setdefault(t["speaker_id"], f"Speaker {len(order)+1}")

with open(BASE + ".txt", "w") as f:
    f.write(f"Transcript: {os.path.basename(BASE)}.wav\n")
    f.write(f"Language: {lang} | Speakers detected: {n_spk} | Turns: {len(turns)}\n")
    f.write("=" * 72 + "\n\n")
    for t in turns:
        f.write(f"[{fmt(t['start'])} - {fmt(t['end'])}] {order[t['speaker_id']]}\n")
        f.write(t["text"].strip() + "\n\n")

with open(BASE + ".srt", "w") as f:
    for i, s in enumerate(segments, 1):
        f.write(f"{i}\n{srt_ts(s['start'])} --> {srt_ts(s['end'])}\n{order[s['speaker_id']]}: {s['text'].strip()}\n\n")

with open(BASE + ".json", "w") as f:
    json.dump({"language": lang, "num_speakers": n_spk,
               "speaker_map": {str(k): v for k, v in order.items()},
               "turns": turns, "segments": segments}, f, indent=2, default=str)

print(f"Done: {len(turns)} turns, {n_spk} speakers -> {BASE}.txt")

"""Transcription + speaker diarization.

Pipeline (all non-gated, no API keys, runs locally on GPU):
  1. WhisperX (faster-whisper) transcription + VAD
  2. wav2vec2 forced alignment for accurate word/segment timestamps
  3. SpeechBrain ECAPA-TDNN speaker embeddings per segment
  4. Robust clustering -> speaker label per segment:
       - embed every segment
       - cluster only LONG "anchor" segments to find the speakers
       - pick speaker count by silhouette score (auto), or honor a forced count
       - assign every segment to the nearest speaker centroid

This is the proven logic from audio/transcribe.py + audio/recluster.py, wrapped
in a class so the heavy models load ONCE and are reused across many videos.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import torch


class Transcriber:
    def __init__(self, *, model: str = "large-v3", language: str = "",
                 batch_size: int = 16, diarization: str = "auto",
                 max_speakers: int = 6, model_cache_dir: str | Path | None = None):
        self.model_size = model
        self.language = language or None
        self.batch_size = batch_size
        self.diarization = str(diarization)
        self.max_speakers = max_speakers
        self.sr = 16000

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute = "float16" if self.device == "cuda" else "int8"
        # Where the ECAPA model is cached (download once, reuse forever).
        self._ecapa_dir = str(Path(model_cache_dir or Path.home() / ".cache" / "mediatool")
                              / "ecapa_model")

        self._whisper = None
        self._align_cache: dict[str, tuple] = {}
        self._encoder = None

    # ---------------------------------------------------------------- lazy models
    def _ensure_whisper(self):
        if self._whisper is None:
            import whisperx
            print(f"    loading whisper '{self.model_size}' on {self.device} "
                  f"({self.compute}) ...", flush=True)
            self._whisper = whisperx.load_model(
                self.model_size, self.device, compute_type=self.compute)
        return self._whisper

    def _get_align(self, lang: str):
        if lang not in self._align_cache:
            import whisperx
            self._align_cache[lang] = whisperx.load_align_model(
                language_code=lang, device=self.device)
        return self._align_cache[lang]

    def _ensure_encoder(self):
        if self._encoder is None:
            from speechbrain.inference.speaker import EncoderClassifier
            self._encoder = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": self.device},
                savedir=self._ecapa_dir,
            )
        return self._encoder

    # ---------------------------------------------------------------- main entry
    def transcribe(self, media_path: str | Path) -> dict:
        """Transcribe + diarize a media file (any audio/video container).

        Returns: {language, num_speakers, speaker_map, turns, segments}.
        """
        import whisperx
        media_path = str(media_path)

        audio = whisperx.load_audio(media_path)  # mono 16k float32 via ffmpeg

        model = self._ensure_whisper()
        result = model.transcribe(audio, batch_size=self.batch_size,
                                  language=self.language)
        lang = result["language"]

        model_a, metadata = self._get_align(lang)
        result = whisperx.align(result["segments"], model_a, metadata, audio,
                                self.device, return_char_alignments=False)
        segments = [s for s in result["segments"] if (s.get("text") or "").strip()]

        if self.device == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        self._diarize(audio, segments)
        return self._assemble(lang, segments)

    # ---------------------------------------------------------------- diarization
    def _diarize(self, audio: np.ndarray, segments: list[dict]) -> None:
        if not segments:
            return
        if self.diarization == "off" or len(segments) == 1:
            for s in segments:
                s["speaker_id"] = 0
            return

        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics import silhouette_score
        from scipy.spatial.distance import pdist

        enc = self._ensure_encoder()
        wav = torch.from_numpy(audio).float()
        min_len = int(0.6 * self.sr)  # pad very short segments for a stable embedding

        embs, durs = [], []
        for s in segments:
            a = max(0, int(float(s["start"]) * self.sr))
            b = min(len(wav), max(int(float(s["end"]) * self.sr), a + 1))
            durs.append((b - a) / self.sr)
            chunk = wav[a:b]
            if len(chunk) < min_len:
                pad = min_len - len(chunk)
                chunk = torch.nn.functional.pad(chunk, (pad // 2, pad - pad // 2))
            with torch.no_grad():
                e = enc.encode_batch(chunk.unsqueeze(0).to(self.device))
            embs.append(e.squeeze().cpu().numpy())

        embs = np.vstack(embs).astype(np.float64)
        embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
        durs = np.array(durs)

        # Cluster on reliable long segments ("anchors") only.
        anchor_idx = np.where(durs >= 2.0)[0]
        if len(anchor_idx) < 4:
            anchor_idx = np.arange(len(embs))
        A = embs[anchor_idx]

        def cluster(k, X):
            return AgglomerativeClustering(n_clusters=k, metric="cosine",
                                           linkage="average").fit_predict(X)

        forced = int(self.diarization) if self.diarization.isdigit() else None
        if forced:
            k_best = forced
        elif len(A) < 2 or float(pdist(A, metric="cosine").max()) < 0.55:
            # Voices never diverge much -> treat as a single speaker. The 0.55
            # gate is deliberately conservative so a lone narrator with natural
            # vocal variation isn't split into phantom speakers.
            k_best = 1
        else:
            scores = {}
            for k in range(2, min(self.max_speakers, len(A) - 1) + 1):
                lab = cluster(k, A)
                if len(set(lab)) < 2:
                    continue
                scores[k] = silhouette_score(A, lab, metric="cosine")
            k_best = max(scores, key=scores.get) if scores else 1
            if scores and scores[k_best] < 0.15:  # weak separation -> single speaker
                k_best = 1

        if k_best == 1:
            labels = np.zeros(len(embs), dtype=int)
        else:
            alab = cluster(k_best, A)
            cents = np.vstack([A[alab == c].mean(0) for c in range(k_best)])
            cents /= (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9)
            labels = (embs @ cents.T).argmax(1)

        for s, l in zip(segments, labels):
            s["speaker_id"] = int(l)

    # ---------------------------------------------------------------- assemble
    @staticmethod
    def _assemble(lang: str, segments: list[dict]) -> dict:
        for s in segments:
            s.setdefault("speaker_id", 0)
            s["text"] = (s.get("text") or "").strip()

        turns: list[dict] = []
        for s in segments:
            spk = s["speaker_id"]
            if turns and turns[-1]["speaker_id"] == spk:
                turns[-1]["text"] += " " + s["text"]
                turns[-1]["end"] = s["end"]
            else:
                turns.append({"speaker_id": spk, "start": s["start"],
                              "end": s["end"], "text": s["text"]})

        order: dict[int, str] = {}
        for t in turns:
            order.setdefault(t["speaker_id"], f"Speaker {len(order) + 1}")
        for t in turns:
            t["speaker"] = order[t["speaker_id"]]
        for s in segments:
            s["speaker"] = order[s["speaker_id"]]

        return {
            "language": lang,
            "num_speakers": len(order),
            "speaker_map": {str(k): v for k, v in order.items()},
            "turns": turns,
            "segments": segments,
        }

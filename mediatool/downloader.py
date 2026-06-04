"""yt-dlp wrapper: expand playlists into individual videos, then download each
video (or its audio) into its own output folder.

Nothing here is YouTube-specific beyond what yt-dlp supports, so any yt-dlp
compatible URL works — drop new links into download.txt and they Just Work.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from yt_dlp import YoutubeDL


@dataclass
class VideoEntry:
    """One concrete video to process."""
    id: str
    title: str
    url: str
    playlist: str | None = None  # source playlist title, if any

    @property
    def slug(self) -> str:
        """Filesystem-safe folder name, stable per video (id keeps it unique)."""
        base = re.sub(r"[^\w\s-]", "", self.title).strip()
        base = re.sub(r"[\s_-]+", "-", base)[:80].strip("-") or "video"
        return f"{base}-{self.id}"


def read_url_list(path: str | Path) -> list[str]:
    """Read download.txt: one URL per line, '#' comments and blanks ignored."""
    urls: list[str] = []
    p = Path(path)
    if not p.exists():
        return urls
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            urls.append(line)
    return urls


def expand_urls(urls: list[str]) -> list[VideoEntry]:
    """Turn a mix of single-video and playlist URLs into a flat video list.

    Uses extract_flat so playlists are listed (not downloaded) cheaply.
    """
    entries: list[VideoEntry] = []
    seen: set[str] = set()
    opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "skip_download": True,
    }
    with YoutubeDL(opts) as ydl:
        for url in urls:
            try:
                info = ydl.extract_info(url, download=False)
            except Exception as e:  # noqa: BLE001 - one bad URL must not abort the rest
                print(f"  ! could not read URL ({e}): {url}")
                continue
            if info is None:
                continue
            if info.get("_type") == "playlist" or "entries" in info:
                playlist_title = info.get("title")
                for item in info.get("entries", []):
                    if not item:
                        continue
                    vid = item.get("id")
                    if not vid or vid in seen:
                        continue
                    seen.add(vid)
                    entries.append(VideoEntry(
                        id=vid,
                        title=item.get("title") or vid,
                        url=item.get("url") or item.get("webpage_url") or vid,
                        playlist=playlist_title,
                    ))
            else:
                vid = info.get("id") or url
                if vid in seen:
                    continue
                seen.add(vid)
                entries.append(VideoEntry(
                    id=vid,
                    title=info.get("title") or vid,
                    url=info.get("webpage_url") or url,
                ))
    return entries


def download(entry: VideoEntry, dest_dir: Path, *, mode: str,
             video_format: str, audio_format: str) -> Path:
    """Download a single video/audio into dest_dir. Returns the media file path.

    Re-uses an already-downloaded file if present (yt-dlp won't re-fetch).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(dest_dir / "media.%(ext)s")

    if mode == "audio":
        fmt = audio_format
    else:
        fmt = video_format

    opts = {
        "outtmpl": outtmpl,
        "format": fmt,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "ignoreerrors": False,
        # In video mode, merge to mp4 when a separate audio+video had to be fetched.
        "merge_output_format": "mp4" if mode == "video" else None,
    }

    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(entry.url, download=True)
        path = Path(ydl.prepare_filename(info))
        # merge_output_format / extraction can change the extension after the fact.
        if not path.exists():
            for cand in dest_dir.glob("media.*"):
                if cand.suffix.lower() not in (".part", ".ytdl"):
                    path = cand
                    break
    return path

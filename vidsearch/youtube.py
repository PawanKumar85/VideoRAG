"""YouTube URL parsing and transcript fetching."""

from __future__ import annotations

import json
import urllib.request
from urllib.parse import parse_qs, quote, urlparse

from vidsearch.models import Segment


def extract_youtube_id(url: str) -> str:
    """Extract YouTube video ID from watch, short, embed, live, or youtu.be URLs."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()

    if host == "youtu.be" or host.endswith(".youtu.be"):
        return parsed.path.lstrip("/").split("/")[0]

    if "youtube.com" in host or "youtube-nocookie.com" in host:
        v = parse_qs(parsed.query).get("v", [""])[0]
        if v:
            return v
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
            return parts[1]

    return ""


def _fetch_youtube_title(url: str, fallback: str) -> str:
    try:
        oembed = f"https://www.youtube.com/oembed?url={quote(url, safe='')}&format=json"
        req = urllib.request.Request(oembed, headers={"User-Agent": "VideoRAG/1.0"})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("title"):
                return str(data["title"]).strip()
    except Exception:
        pass
    return fallback


def fetch_youtube_segments(url: str, video_id: str) -> tuple[str, list[Segment]]:
    """Fetch timestamped transcript segments for a YouTube video."""
    from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore[import-not-found]

    api = YouTubeTranscriptApi()
    try:
        transcript = api.fetch(video_id, languages=["en"])
    except Exception:
        try:
            transcript_list = api.list(video_id)
            transcript = transcript_list.find_transcript(
                [t.language_code for t in transcript_list]
            ).fetch()
        except Exception as exc:
            raise ValueError(f"No transcript available for YouTube video '{video_id}'") from exc

    segments = [
        Segment(
            start=float(t.start),
            end=float(t.start) + float(t.duration),
            text=str(t.text).strip(),
        )
        for t in transcript
        if str(t.text).strip()
    ]
    if not segments:
        raise ValueError(f"YouTube transcript for '{video_id}' is empty")

    title = _fetch_youtube_title(url, fallback=f"YouTube ({video_id})")
    return title, segments
